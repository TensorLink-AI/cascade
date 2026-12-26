"""The second encryption layer of lane B / lane D private entry uploads
(owner 2026-12-26: a lane B entry was copied out of the vault before it was
judged; the bucket had Hippius server-side encryption only, so anyone with the
vault S3 key, or Hippius itself, read plaintext).

The miner's CLI seals every file it uploads to the validator's X25519 entry
key; only the box holds the private half. The vault then holds ciphertext
only. Standard primitives, one library already locked (pycryptodome, a
dependency of ``bittensor``; nothing added to ``uv.lock``):

* per file: an ephemeral X25519 key; ``Z = X25519(ephemeral, entry key)``;
  the file key is ``HKDF-SHA256(Z, salt = ephemeral pub || entry pub,
  info = "cascade-entry/1 file key")`` (32 bytes);
* AES-256-GCM over fixed 1 MiB chunks (a 2.5 GB weights file streams and is
  never held in memory). Chunk ``i`` has nonce ``0^4 || i`` (u64, big endian;
  every file key is fresh, so nonces never repeat under a key) and AAD
  ``header || i || final`` (``final`` = 1 on the last chunk only), so chunks
  cannot be reordered, dropped, truncated at a chunk boundary or moved to
  another file;
* the header (76 bytes): ``"CSCENT" | version 1 | 0 | chunk size (u32 BE) |
  key id (sha256 of the entry public key) | ephemeral public key``.

A sealed file of ``n`` plaintext bytes is :func:`sealed_size` ``(n) =
76 + n + 16 * max(1, ceil(n / 1 MiB))`` bytes.

What stays the same: the manifest (lane D ``manifest.json``, lane B
``entry.json``) and the digest are over the PLAINTEXT files, so commitments,
reveals and digests are identical. Readers on the box decrypt on fetch
(:class:`UnsealingWriter`, used by the vault adapters) and re-hash the
plaintext exactly as before. A bad tag, a wrong key id or a truncation is
``decrypt_failed`` / ``wrong_entry_key`` (an :class:`EntryCryptError`), never
a crash. An object without the magic header is passed through unchanged (an
entry uploaded before the cutover).

The private key: 64 hex characters in a mode-0600 file named by
``$CASCADE_ENTRY_KEY_FILE`` (the ``CASCADE_VAULT_KEY_FILE`` pattern of
:mod:`cascade.funding.vault`). It is never printed, logged or sent to a pod;
the lane D eval pod gets one derived FILE key per file of the entry it
ingests, inside the grant (:meth:`EntryKey.file_key`).

Operator commands (``python -P -m cascade.shared.entry_crypt ...``):
``keygen --out PATH`` (writes the private key 0600; prints only the public
key and key id), ``public-key``, ``inspect FILE``, ``encrypt`` and
``decrypt``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import struct
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

SCHEME = "cascade-entry/1"
MAGIC = b"CSCENT"
VERSION = 1
# MAGIC | version | reserved (0) | chunk size | key id | ephemeral public key
_HEADER = struct.Struct(">6sBBI32s32s")
HEADER_BYTES = _HEADER.size
_PROBE = MAGIC + bytes((VERSION, 0))
CHUNK_BYTES = 1 << 20
TAG_BYTES = 16
KEY_BYTES = 32
KEY_FILE_ENV = "CASCADE_ENTRY_KEY_FILE"
# The submit header a sealed upload declares: ``cascade-entry/1:<key id>``.
UPLOAD_HEADER = "X-Entry-Encryption"
_HKDF_INFO = b"cascade-entry/1 file key"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

CODES = (
    "decrypt_failed",          # bad tag, truncation, malformed header: the bytes' fault
    "wrong_entry_key",         # sealed to another key id
    "not_sealed",              # no envelope where one is required
    "entry_key_unavailable",   # this process holds no private key (operator's side)
    "bad_entry_key",           # an unreadable / malformed key or key file
    "crypto_unavailable",      # pycryptodome missing
)
# The codes that are the uploaded bytes' fault (a miner's), not the operator's.
MINER_FAULT_CODES = ("decrypt_failed", "wrong_entry_key", "not_sealed")


class EntryCryptError(Exception):
    """A typed refusal; ``code`` is one of :data:`CODES`. Messages never
    carry key material."""

    def __init__(self, code: str, detail: str = ""):
        if code not in CODES:
            raise ValueError(f"unknown entry crypt code {code!r}")
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


# ── pycryptodome (imported lazily: the box guard and stdlib-only modules) ────


def require_crypto() -> None:
    """Fail with a clear message when pycryptodome is missing."""
    try:
        import Crypto.Cipher.AES  # noqa: F401
        import Crypto.Protocol.DH  # noqa: F401
        import Crypto.Protocol.KDF  # noqa: F401
        import Crypto.PublicKey.ECC  # noqa: F401
    except ImportError:
        raise EntryCryptError(
            "crypto_unavailable",
            "pycryptodome (the `Crypto` module, installed with bittensor) is missing: "
            "reinstall cascade (`pip install -e '.[hippius,chain]'` or `uv sync --frozen`)") \
            from None


def _ecc():
    require_crypto()
    from Crypto.PublicKey import ECC

    return ECC


def _x25519_public(raw: bytes):
    if len(raw) != KEY_BYTES:
        raise EntryCryptError("bad_entry_key", "an X25519 public key is 32 bytes")
    try:
        return _ecc().construct(curve="Curve25519", point_x=int.from_bytes(raw, "little"))
    except ValueError:
        raise EntryCryptError("bad_entry_key", "not a valid X25519 public key") from None


def _raw_public(key) -> bytes:
    return bytes(key.public_key().export_key(format="raw"))


def _agree(**kw) -> bytes:
    from Crypto.Protocol.DH import key_agreement

    try:
        z = key_agreement(kdf=lambda x: bytes(x), **kw)
    except ValueError:
        raise EntryCryptError("decrypt_failed", "X25519 agreement refused the key") from None
    if not any(z):
        raise EntryCryptError("decrypt_failed", "X25519 shared secret is zero")
    return z


def _file_key(z: bytes, eph_pub: bytes, entry_pub: bytes) -> bytes:
    from Crypto.Hash import SHA256
    from Crypto.Protocol.KDF import HKDF

    return bytes(HKDF(z, KEY_BYTES, eph_pub + entry_pub, SHA256, context=_HKDF_INFO))


# ── keys ─────────────────────────────────────────────────────────────────────


def key_id(public: bytes) -> str:
    """The key id: sha256 of the raw 32-byte public key (hex)."""
    return hashlib.sha256(bytes(public)).hexdigest()


def parse_public_key(text: str) -> bytes:
    """A pinned public key: 64 lowercase hex characters (``x25519:`` prefix
    allowed). The point itself is checked at first use."""
    s = str(text or "").strip()
    s = s.removeprefix("x25519:")
    if not _HEX64.fullmatch(s):
        raise EntryCryptError("bad_entry_key", "an entry public key is 64 lowercase hex "
                                               "characters (32 bytes, X25519)")
    return bytes.fromhex(s)


class EntryKey:
    """The validator's private entry key (the box only). ``repr`` and every
    message show the key id, never the key."""

    __slots__ = ("_priv", "public", "key_id")

    def __init__(self, secret: bytes):
        if len(secret) != KEY_BYTES:
            raise EntryCryptError("bad_entry_key", "an X25519 private key is 32 bytes")
        try:
            self._priv = _ecc().construct(curve="Curve25519", seed=bytes(secret))
        except ValueError:
            raise EntryCryptError("bad_entry_key", "not a valid X25519 private key") from None
        self.public = _raw_public(self._priv)
        self.key_id = key_id(self.public)

    def __repr__(self) -> str:
        return f"EntryKey(key_id={self.key_id[:16]}...)"

    @classmethod
    def generate(cls) -> tuple[EntryKey, bytes]:
        """A new key and its 32 secret bytes (written once by ``keygen``)."""
        k = _ecc().generate(curve="Curve25519")
        secret = bytes(k.seed)
        return cls(secret), secret

    def file_key(self, header: Header) -> bytes:
        """The AES key of one sealed file (its header's ephemeral key). This
        is what a lane D eval pod is given for one file of one entry."""
        if header.key_id != bytes.fromhex(self.key_id):
            raise EntryCryptError("wrong_entry_key", f"sealed to key {header.key_id.hex()[:16]}..., "
                                                     f"this box holds {self.key_id[:16]}...")
        z = _agree(static_priv=self._priv, eph_pub=_x25519_public(header.eph_pub))
        return _file_key(z, header.eph_pub, self.public)


def load_entry_key(path: str | os.PathLike) -> EntryKey:
    """The private key in ``path``: 64 hex characters, mode 0600 (a key file
    other users can read is refused, loudly)."""
    p = Path(path)
    try:
        st = p.stat()
        text = p.read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError) as e:
        raise EntryCryptError("bad_entry_key", f"{p}: unreadable ({type(e).__name__})") from None
    if stat.S_IMODE(st.st_mode) & 0o077:
        raise EntryCryptError("bad_entry_key", f"{p} must be mode 0600 (it is "
                                               f"{oct(stat.S_IMODE(st.st_mode))})")
    if not _HEX64.fullmatch(text):
        raise EntryCryptError("bad_entry_key", f"{p} must hold 64 lowercase hex characters")
    return EntryKey(bytes.fromhex(text))


_LOADED: dict[tuple, EntryKey] = {}


def box_entry_key(environ: Mapping[str, str] | None = None) -> EntryKey:
    """The key named by ``$CASCADE_ENTRY_KEY_FILE`` (loaded once per file
    version). ``entry_key_unavailable`` when the variable is unset."""
    env = os.environ if environ is None else environ
    path = env.get(KEY_FILE_ENV, "")
    if not path:
        raise EntryCryptError("entry_key_unavailable",
                              f"${KEY_FILE_ENV} is not set: this process cannot decrypt "
                              "sealed entries")
    try:
        st = os.stat(path)
        tag = (path, st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        raise EntryCryptError("entry_key_unavailable", f"${KEY_FILE_ENV} names no "
                                                       "readable file") from None
    key = _LOADED.get(tag)
    if key is None:
        key = load_entry_key(path)
        _LOADED.clear()
        _LOADED[tag] = key
    return key


def startup_check(log, environ: Mapping[str, str] | None = None) -> str | None:
    """One start-up log line for a box service: the key id it decrypts
    with, or why it cannot (never fatal: the weight loop keeps running and
    a sealed entry then fails closed). Returns the key id or None."""
    try:
        require_crypto()
    except EntryCryptError as e:
        log.error("entry_crypt_unavailable %s", e)
        return None
    try:
        key = box_entry_key(environ)
    except EntryCryptError as e:
        log.warning("entry_crypt_no_key %s: sealed lane B / lane D entries cannot be "
                    "decrypted by this process", e.code)
        return None
    log.info("entry_crypt_ready key_id=%s", key.key_id)
    return key.key_id


# ── the envelope ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Header:
    key_id: bytes
    eph_pub: bytes
    chunk: int = CHUNK_BYTES

    def to_bytes(self) -> bytes:
        return _HEADER.pack(MAGIC, VERSION, 0, self.chunk, self.key_id, self.eph_pub)

    @classmethod
    def parse(cls, raw: bytes) -> Header:
        raw = bytes(raw)
        if not is_sealed(raw):
            raise EntryCryptError("not_sealed", "no cascade-entry header")
        if len(raw) < HEADER_BYTES:
            raise EntryCryptError("decrypt_failed", "truncated header")
        _m, _v, _r, chunk, kid, eph = _HEADER.unpack(raw[:HEADER_BYTES])
        if chunk != CHUNK_BYTES:
            raise EntryCryptError("decrypt_failed", f"unsupported chunk size {chunk}")
        return cls(key_id=kid, eph_pub=eph, chunk=chunk)


def is_sealed(prefix: bytes) -> bool:
    """Does ``prefix`` (an object's first bytes) start a version-1 envelope?"""
    return bytes(prefix[:len(_PROBE)]) == _PROBE


def sealed_size(plain: int) -> int:
    """The sealed size of a ``plain``-byte file."""
    n = int(plain)
    if n < 0:
        raise ValueError("size must be >= 0")
    return HEADER_BYTES + n + TAG_BYTES * max(1, -(-n // CHUNK_BYTES))


def check_sealed_header(prefix: bytes, *, key_id_hex: str) -> Header:
    """The header of an uploaded object, refused unless it is sealed to
    ``key_id_hex`` (``not_sealed`` / ``wrong_entry_key`` / ``decrypt_failed``)."""
    h = Header.parse(prefix)
    if h.key_id.hex() != key_id_hex:
        raise EntryCryptError("wrong_entry_key", f"sealed to key {h.key_id.hex()[:16]}..., not "
                                                 f"{key_id_hex[:16]}...")
    return h


def _nonce(i: int) -> bytes:
    return b"\x00\x00\x00\x00" + int(i).to_bytes(8, "big")


def _aad(hb: bytes, i: int, final: bool) -> bytes:
    return hb + int(i).to_bytes(8, "big") + (b"\x01" if final else b"\x00")


def _seal_chunk(key: bytes, hb: bytes, i: int, final: bool, data: bytes) -> bytes:
    from Crypto.Cipher import AES

    c = AES.new(key, AES.MODE_GCM, nonce=_nonce(i), mac_len=TAG_BYTES)
    c.update(_aad(hb, i, final))
    ct, tag = c.encrypt_and_digest(bytes(data))
    return ct + tag


def _open_chunk(key: bytes, hb: bytes, i: int, final: bool, blob: bytes) -> bytes:
    from Crypto.Cipher import AES

    if len(blob) < TAG_BYTES:
        raise EntryCryptError("decrypt_failed", "truncated chunk")
    c = AES.new(key, AES.MODE_GCM, nonce=_nonce(i), mac_len=TAG_BYTES)
    c.update(_aad(hb, i, final))
    try:
        return c.decrypt_and_verify(blob[:-TAG_BYTES], blob[-TAG_BYTES:])
    except ValueError:
        raise EntryCryptError("decrypt_failed", f"chunk {i} fails its tag (tampered, "
                                                "truncated or reordered)") from None


class _Sealer:
    """One file's ephemeral key, header and file key (miner side)."""

    def __init__(self, entry_public: bytes):
        recipient = _x25519_public(bytes(entry_public))
        eph = _ecc().generate(curve="Curve25519")
        eph_pub = _raw_public(eph)
        z = _agree(eph_priv=eph, static_pub=recipient)
        self.header = Header(key_id=bytes.fromhex(key_id(entry_public)), eph_pub=eph_pub)
        self.hb = self.header.to_bytes()
        self.key = _file_key(z, eph_pub, bytes(entry_public))


def seal_file(src: str | os.PathLike, dst: str | os.PathLike, entry_public: bytes) -> int:
    """Seal ``src`` to ``dst`` (streamed, chunk by chunk); returns the sealed
    size. Refuses a source that changes size while it is read."""
    s = _Sealer(entry_public)
    size = os.path.getsize(src)
    n = max(1, -(-size // CHUNK_BYTES))
    with open(src, "rb") as f, open(dst, "wb") as o:
        o.write(s.hb)
        for i in range(n):
            want = min(CHUNK_BYTES, size - i * CHUNK_BYTES)
            data = f.read(want) if want else b""
            if len(data) != want:
                raise ValueError(f"{src} changed while it was encrypted")
            o.write(_seal_chunk(s.key, s.hb, i, i == n - 1, data))
        if f.read(1):
            raise ValueError(f"{src} changed while it was encrypted")
    got = os.path.getsize(dst)
    if got != sealed_size(size):
        raise ValueError(f"{dst}: sealed {got} bytes, expected {sealed_size(size)}")
    return got


def seal_bytes(data: bytes, entry_public: bytes) -> bytes:
    """``data`` sealed in memory (small files and tests)."""
    s = _Sealer(entry_public)
    data = bytes(data)
    n = max(1, -(-len(data) // CHUNK_BYTES))
    out = [s.hb]
    for i in range(n):
        out.append(_seal_chunk(s.key, s.hb, i, i == n - 1,
                               data[i * CHUNK_BYTES:(i + 1) * CHUNK_BYTES]))
    return b"".join(out)


KeySource = Callable[[Header], bytes]


def key_source(key: EntryKey | bytes | Callable[[], EntryKey] | None) -> KeySource:
    """A header -> file key function from an :class:`EntryKey`, one file
    key (32 bytes, a pod's grant) or a zero-argument loader (lazy: the box
    key is read only when a sealed object is met). ``None`` = the box key
    from ``$CASCADE_ENTRY_KEY_FILE``."""
    if key is None:
        return lambda h: box_entry_key().file_key(h)
    if isinstance(key, EntryKey):
        return key.file_key
    if isinstance(key, bytes | bytearray):
        fk = bytes(key)
        if len(fk) != KEY_BYTES:
            raise EntryCryptError("bad_entry_key", "a file key is 32 bytes")
        return lambda _h: fk
    if callable(key):
        return lambda h: key().file_key(h)
    raise TypeError(f"not an entry key source: {type(key).__name__}")


class UnsealingWriter:
    """A ``write``-sink taking an object's bytes as stored and writing the
    plaintext to ``out.write``. With ``passthrough`` (the default) an
    object that does not start with the envelope magic is forwarded
    unchanged (an entry uploaded before the cutover). :meth:`close` MUST be
    called at the end of the object: it opens the final chunk, so a
    truncated object is ``decrypt_failed`` there. At most two chunks are
    held in memory."""

    def __init__(self, out, keys: KeySource | EntryKey | bytes | None = None, *,
                 passthrough: bool = True):
        self._out = out
        self._keys = keys if (callable(keys) and not isinstance(keys, EntryKey)) \
            else key_source(keys)
        self._passthrough = passthrough
        self._buf = bytearray()
        self._mode = "probe"
        self._hb = b""
        self._key = b""
        self._i = 0
        self.sealed: bool | None = None

    def write(self, b) -> int:
        n = len(b)
        if self._mode == "plain":
            self._out.write(b)
            return n
        if self._mode == "done":
            raise EntryCryptError("decrypt_failed", "bytes after the end of the object")
        self._buf += b
        if self._mode == "probe":
            if len(self._buf) < len(_PROBE):
                return n
            if not is_sealed(self._buf):
                if not self._passthrough:
                    raise EntryCryptError("not_sealed", "the object has no cascade-entry header")
                self._mode, self.sealed = "plain", False
                self._out.write(bytes(self._buf))
                self._buf.clear()
                return n
            self._mode, self.sealed = "header", True
        if self._mode == "header":
            if len(self._buf) < HEADER_BYTES:
                return n
            header = Header.parse(bytes(self._buf[:HEADER_BYTES]))
            self._hb = header.to_bytes()
            self._key = self._keys(header)
            del self._buf[:HEADER_BYTES]
            self._mode = "body"
        step = CHUNK_BYTES + TAG_BYTES
        while len(self._buf) > step:     # more than one chunk left: this one is not the last
            blob = bytes(self._buf[:step])
            del self._buf[:step]
            self._out.write(_open_chunk(self._key, self._hb, self._i, False, blob))
            self._i += 1
        return n

    def close(self) -> None:
        mode, self._mode = self._mode, "done"
        if mode == "probe":                    # an object shorter than the magic
            if not self._passthrough:
                raise EntryCryptError("not_sealed", "the object has no cascade-entry header")
            self.sealed = False
            if self._buf:
                self._out.write(bytes(self._buf))
        elif mode == "header":
            raise EntryCryptError("decrypt_failed", "truncated header")
        elif mode == "body":
            blob, self._buf = bytes(self._buf), bytearray()
            self._out.write(_open_chunk(self._key, self._hb, self._i, True, blob))
        self._buf.clear()


def unseal_bytes(data: bytes, keys: KeySource | EntryKey | bytes | None = None, *,
                 passthrough: bool = True) -> bytes:
    """The plaintext of one stored object held in memory (``passthrough``:
    an object without the magic is returned as it is)."""
    data = bytes(data)
    if passthrough and not is_sealed(data):
        return data                       # a legacy / intake-written object: no copy
    out = bytearray()

    class _Sink:
        write = out.extend

    w = UnsealingWriter(_Sink(), keys, passthrough=passthrough)
    w.write(data)
    w.close()
    return bytes(out)


def unseal_file(src: str | os.PathLike, dst: str | os.PathLike,
                keys: KeySource | EntryKey | bytes | None = None) -> None:
    """Decrypt the sealed file ``src`` into ``dst`` (mode 0600; a partial
    output is removed on failure)."""
    dst = Path(dst)
    fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as o, open(src, "rb") as f:
            w = UnsealingWriter(o, keys, passthrough=False)
            while True:
                chunk = f.read(CHUNK_BYTES)
                if not chunk:
                    break
                w.write(chunk)
            w.close()
    except BaseException:
        dst.unlink(missing_ok=True)
        raise


# ── the intake's upload policy ───────────────────────────────────────────────


class PolicyRefusal(Exception):
    """An intake answer ``(status, code, message)`` from :class:`UploadPolicy`."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code, self.message = int(status), code, message


UPDATE_HINT = ("update the cascade CLI (`git pull` then `pip install -e '.[hippius,chain]'`) "
               "and submit again: it encrypts every file to the validator's entry key "
               "(`cascade entry-key`)")
POLICY_CODES = ("encryption_required", "entry_key_mismatch", "entry_key_unconfigured",
                "not_encrypted", "decrypt_failed", "entry_key_unavailable")


@dataclass(frozen=True)
class UploadPolicy:
    """What an intake accepts. ``public`` = the pinned entry public key
    (``[lane_d_ops] entry_pubkey``; None = not configured);
    ``allow_plaintext`` = ``[lane_d_ops] allow_plaintext_uploads`` (main-only
    emergency knob, default false). A new upload must be sealed to ``public``
    unless ``allow_plaintext``; with no key configured nothing new is taken
    (fail closed: ``entry_key_unconfigured``)."""

    public: bytes | None = None
    allow_plaintext: bool = False

    @classmethod
    def from_ops(cls, ops) -> UploadPolicy:
        text = str(getattr(ops, "entry_pubkey", "") or "")
        return cls(public=parse_public_key(text) if text else None,
                   allow_plaintext=bool(getattr(ops, "allow_plaintext_uploads", False)))

    @property
    def key_id(self) -> str | None:
        return key_id(self.public) if self.public is not None else None

    def declared(self, value: str | None) -> str | None:
        """The key id a submit declares (``X-Entry-Encryption``), or None for
        a plaintext upload this policy accepts; else a :class:`PolicyRefusal`."""
        v = str(value or "").strip()
        if not v:
            if self.allow_plaintext:
                return None
            if self.public is None:
                raise PolicyRefusal(503, "entry_key_unconfigured",
                                    "the operator has not configured the entry key; retry later")
            raise PolicyRefusal(400, "encryption_required",
                                "this intake takes encrypted uploads only: " + UPDATE_HINT)
        if self.public is None:
            raise PolicyRefusal(503, "entry_key_unconfigured",
                                "the operator has not configured the entry key; retry later")
        scheme, _, kid = v.partition(":")
        if scheme != SCHEME:
            raise PolicyRefusal(400, "encryption_required",
                                f"unknown encryption {scheme[:32]!r}; this intake takes "
                                f"{SCHEME}: " + UPDATE_HINT)
        if kid != self.key_id:
            raise PolicyRefusal(409, "entry_key_mismatch",
                                f"the upload is encrypted to key {kid[:16]}..., the intake's "
                                f"entry key is {self.key_id[:16]}...: " + UPDATE_HINT)
        return kid


def header_value(public: bytes) -> str:
    """The ``X-Entry-Encryption`` value of a submit sealed to ``public``."""
    return f"{SCHEME}:{key_id(public)}"


def sealed_record(key_id_hex: str, sizes: Mapping[str, int]) -> dict:
    """The queue's ``sealed`` field of a sealed entry: scheme, key id and
    each file's sealed (uploaded) size. ``headers`` is added at ready."""
    return {"scheme": SCHEME, "key_id": key_id_hex,
            "files": {n: sealed_size(int(s)) for n, s in sorted(sizes.items())}}


def read_head(storage, key: str, n: int = HEADER_BYTES) -> bytes:
    """An object's first ``n`` stored (raw) bytes: the storage's
    ``head_bytes`` when it has one (a ranged GET), else its whole ``get``
    (test fakes)."""
    head = getattr(storage, "head_bytes", None)
    if callable(head):
        return bytes(head(key, n))
    return bytes(storage.get(key))[:n]


# ── operator CLI ─────────────────────────────────────────────────────────────


def _cmd_keygen(args) -> int:
    out = Path(args.out)
    key, secret = EntryKey.generate()
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as f:
        f.write(secret.hex() + "\n")
    del secret
    print(f'entry_pubkey = "{key.public.hex()}"')
    print(f"key_id = {key.key_id}")
    return 0


def _cmd_public_key(args) -> int:
    key = load_entry_key(args.key) if args.key else box_entry_key()
    print(f'entry_pubkey = "{key.public.hex()}"')
    print(f"key_id = {key.key_id}")
    return 0


def _cmd_inspect(args) -> int:
    with open(args.file, "rb") as f:
        head = f.read(HEADER_BYTES)
    size = os.path.getsize(args.file)
    if not is_sealed(head):
        print(json.dumps({"sealed": False, "bytes": size}))
        return 0
    h = Header.parse(head)
    print(json.dumps({"sealed": True, "scheme": SCHEME, "key_id": h.key_id.hex(),
                      "chunk": h.chunk, "bytes": size}, sort_keys=True))
    return 0


def _cmd_encrypt(args) -> int:
    public = parse_public_key(args.pubkey)
    n = seal_file(args.src, args.dst, public)
    print(json.dumps({"key_id": key_id(public), "sealed_bytes": n}, sort_keys=True))
    return 0


def _cmd_decrypt(args) -> int:
    key = load_entry_key(args.key) if args.key else box_entry_key()
    unseal_file(args.src, args.dst, key)
    print(json.dumps({"key_id": key.key_id, "plain_bytes": os.path.getsize(args.dst)}))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -P -m cascade.shared.entry_crypt",
                                description="The lane B / lane D entry key (operators).")
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keygen", help="Write a new private entry key (mode 0600; refuses an "
                                      "existing file); prints only the public key and key id.")
    k.add_argument("--out", required=True, type=Path)
    k.set_defaults(func=_cmd_keygen)
    q = sub.add_parser("public-key", help="Print the public key and key id of a key file.")
    q.add_argument("--key", type=Path, default=None, help=f"default ${KEY_FILE_ENV}")
    q.set_defaults(func=_cmd_public_key)
    i = sub.add_parser("inspect", help="Is a file sealed, and to which key id.")
    i.add_argument("file", type=Path)
    i.set_defaults(func=_cmd_inspect)
    e = sub.add_parser("encrypt", help="Seal one file to a public key.")
    e.add_argument("--pubkey", required=True)
    e.add_argument("src", type=Path)
    e.add_argument("dst", type=Path)
    e.set_defaults(func=_cmd_encrypt)
    d = sub.add_parser("decrypt", help="Decrypt one sealed file (output mode 0600; refuses an "
                                       "existing output).")
    d.add_argument("--key", type=Path, default=None, help=f"default ${KEY_FILE_ENV}")
    d.add_argument("src", type=Path)
    d.add_argument("dst", type=Path)
    d.set_defaults(func=_cmd_decrypt)
    return p


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except EntryCryptError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except FileExistsError as e:
        print(f"error: {e.filename} exists; nothing written", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "CHUNK_BYTES", "CODES", "EntryCryptError", "EntryKey", "HEADER_BYTES", "Header",
    "KEY_FILE_ENV", "MINER_FAULT_CODES", "POLICY_CODES", "PolicyRefusal", "SCHEME",
    "UPLOAD_HEADER", "UnsealingWriter", "UploadPolicy", "box_entry_key", "check_sealed_header",
    "header_value", "is_sealed", "key_id", "key_source", "load_entry_key", "parse_public_key",
    "read_head", "require_crypto", "seal_bytes", "seal_file", "sealed_record", "sealed_size",
    "startup_check", "unseal_bytes", "unseal_file",
]
