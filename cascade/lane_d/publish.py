"""Lane D king publication (LANE_D_PLAN §11.1, W13).

A crowned lane D king leaves the private vault for its public mirrors, is
listed in the signed
``champions/lane_d/index.json`` and gets repo cards
``champions/lane_d/<digest>/{PROVENANCE.json, MODEL_CARD.md}``.

Which mirrors (owner 2026-12-01): ``[lane_d_ops] king_mirrors``, a subset of
:data:`MIRRORS` (the Hippius Hub, the R2 public bucket and the HF dataset
:data:`HF_MIRROR_REPO`), default :data:`DEFAULT_KING_MIRRORS` = the Hub only.
Publication, the read-back, the one-digest check, the takedown and the cards
use that set and nothing else: with the Hub only, nothing touches R2 or HF and
no check asks for them. The signed index entry names no mirror (its schema is
unchanged by the set).

Immutability (rev6.4 §1.2): Hippius offers no write-once storage mode, so
nothing here asks a mirror for one and nothing published claims one. A
king's bytes are pinned by

* the content-addressed path: every mirror key carries the digest as one
  ``/``-separated component (``lane-d-kings/<digest>/<file>``);
* the re-hash on every read (:func:`verify_mirrors`): ``manifest.json`` must
  hash to the digest in the path and every file to its manifest sha256, so an
  overwrite in place, even a consistent rewrite of weights and manifest,
  reads as ``digest_mismatch``;
* the signed digest in the index (and any further mirror configured).

A mirror client is any object with ``put(key, data)``, ``get(key)`` (raises
``KeyError`` when absent), ``list(prefix)`` (sorted keys), ``size(key)`` and
``delete(key)``. ``put`` takes a key and bytes and nothing else. A client (and
the vault) may also offer two optional streaming methods, and the production
ones do: ``put_file(key, path)`` stores the local file ``path`` and
``get_to(key, fileobj)`` writes the object to ``fileobj.write`` in chunks
(``KeyError`` when absent). Publication and every re-hash use them when they
are there, so a checkpoint is never held in memory: it goes from the vault to
a spool directory on disk, one file at a time and hashed as it streams, from
there to each mirror, and each read-back is hashed chunk by chunk
(:data:`cascade.lane_d.storage.STREAM_CHUNK_BYTES`). A client without them is
given and asked for whole files as bytes (test fakes, small local copies).

Takedown (rev5, B13): a licence or rights claim removes the configured Hub
and HF copies (:func:`takedown`); the vault, any R2 copy, the digest and the
verdict record stay, and the re-signed index marks the king ``takedown``.

Torch-free: stdlib plus the lane D intake helpers and the sr25519 verifier.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from . import storage as _storage
from .intake import (
    MANIFEST_OBJECT,
    VAULT_PREFIX,
    IntakeError,
    entry_prefix,
    manifest_digest,
)

# Every mirror a king MAY be published to; ``[lane_d_ops] king_mirrors``
# picks the ones it is (owner 2026-12-01: the Hippius Hub only by default).
MIRRORS = ("hub", "r2", "hf")
DEFAULT_KING_MIRRORS = ("hub",)
HF_MIRROR_REPO = "tensorlink-dev/cascade-lane-d-kings"
# Mirror key layout: ``<KINGS_PREFIX>/<digest>/<file>``.
KINGS_PREFIX = "lane-d-kings"
# The signed index: its path in the repo and its key in the public bucket.
INDEX_KEY = "champions/lane_d/index.json"
INDEX_SCHEMA = "lane-d-index/1"
CARDS_DIR = ("champions", "lane_d")
PROVENANCE_FILE = "PROVENANCE.json"
MODEL_CARD_FILE = "MODEL_CARD.md"
# §11.1: the fields every index entry carries, unchanged from the crowning.
KING_FIELDS = ("hotkey", "context", "digest", "crown_block", "lcb", "gate", "sentinel", "license")
# B13: the claims a takedown answers, and the mirrors it unpublishes.
TAKEDOWN_REASONS = ("licence", "rights")
TAKEDOWN_MIRRORS = ("hub", "hf")
_MIRROR_WORDS = {"hub": "the Hippius Hub", "r2": "the R2 public mirror",
                 "hf": f"the Hugging Face dataset `{HF_MIRROR_REPO}`"}
_MIRROR_SHORT = {"hub": "Hub", "r2": "R2", "hf": "HF"}

OK, MISSING, DIGEST_MISMATCH = "ok", "missing", "digest_mismatch"

# The spool of one publication: ``<spool dir>/laned-king-spool-*``, removed
# when the king is done or refused. The disk under it must hold the king's
# files, one mirror read-back and this much more.
SPOOL_PREFIX = "laned-king-spool-"
SPOOL_MARGIN_BYTES = 1 << 30

PUBLISH_CODES = (
    "mirror_missing", "mirror_digest_mismatch", "vault_digest_mismatch",
    "index_field_missing", "index_field_invalid", "index_duplicate_digest",
    "index_signature_invalid", "unknown_king", "takedown_reason_invalid",
    "takedown_incomplete", "spool_disk_low",
)

_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_SIGNATURE_RE = re.compile(r"[0-9a-f]{128}")


class PublishError(ValueError):
    """A refused publication step; ``code`` is one of :data:`PUBLISH_CODES`."""

    def __init__(self, code: str, detail: str = ""):
        if code not in PUBLISH_CODES:
            raise ValueError(f"unknown publish code {code!r}")
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


# An OCI distribution repository name: lowercase path components only. The
# Hippius registry (Harbor) answers 401 "un-recognized request" for ANY call on
# a name with an uppercase letter (live 2026-12-01: the first king publish
# failed on ``cascade/laned-king-c4096-5HpKLEju/manifests/main``), so a king's
# repo carries the lowercased hotkey prefix.
OCI_REPO_RE = re.compile(r"^[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*"
                         r"(?:/[a-z0-9]+(?:(?:[._]|__|-+)[a-z0-9]+)*)+$")


def hub_repo(ns: str, context: int, hotkey: str) -> str:
    """§11.1: the public Hub repository of a king,
    ``{ns}/laned-king-c{context}-{hotkey8}`` with ``hotkey8`` the LOWERCASED
    first 8 characters of the ss58 hotkey (an OCI repository name is lowercase).
    ``ValueError`` when the result is still not a valid OCI repository name."""
    repo = f"{ns}/laned-king-c{int(context)}-{str(hotkey)[:8].lower()}"
    if not OCI_REPO_RE.match(repo):
        raise ValueError(f"{repo!r} is not a valid OCI repository name (lowercase "
                         f"[a-z0-9] components separated by '.', '_', '__' or '-')")
    return repo


def king_mirror_names(names=None) -> tuple[str, ...]:
    """The mirrors kings are published to, in :data:`MIRRORS` order: ``names``
    (``[lane_d_ops] king_mirrors``), or :data:`DEFAULT_KING_MIRRORS` when
    ``None``. A non-empty list of unique names from :data:`MIRRORS`, else
    ``ValueError``."""
    if names is None:
        return DEFAULT_KING_MIRRORS
    if isinstance(names, str) or not isinstance(names, list | tuple):
        raise ValueError(f"king mirrors must be a list of names from {list(MIRRORS)}; "
                         f"got {names!r}")
    got = list(names)
    if not got or len(set(got)) != len(got) or any(n not in MIRRORS for n in got):
        raise ValueError(f"king mirrors must be a non-empty list of unique names from "
                         f"{list(MIRRORS)}; got {got!r}")
    return tuple(n for n in MIRRORS if n in got)


def takedown_mirror_names(names=None) -> tuple[str, ...]:
    """The configured mirrors a takedown unpublishes (those of
    :data:`TAKEDOWN_MIRRORS`; an R2 copy stays)."""
    return tuple(n for n in king_mirror_names(names) if n in TAKEDOWN_MIRRORS)


def _spoken(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def mirror_prefix(digest: str) -> str:
    """The mirror prefix of one king (trailing ``/``)."""
    if not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest):
        raise PublishError("index_field_invalid", f"digest {digest!r} is not 64 lowercase hex")
    return f"{KINGS_PREFIX}/{digest}/"


def canonical_json(obj) -> bytes:
    """``sort_keys``, compact separators, ASCII, no NaN (``ValueError``)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("utf-8")


@dataclass(frozen=True)
class EntryLayout:
    """How one lane's vault entry and its public mirror keys are laid out, so
    the spool / stream / read-back machinery here serves more than lane D
    (lane B kings, :mod:`cascade.laneb_arch.king_publish`, owner 2026-12-26).

    ``vault_prefix(hotkey, digest)`` is the entry's private vault prefix
    (``IntakeError`` on a bad identity), ``manifest_object`` the manifest's
    file name in it, ``digest_of(manifest)`` the content digest of a parsed
    manifest, ``size_field`` the per-file size key of ``manifest["files"]``
    and ``kings_prefix`` the first component of every public mirror key
    (``<kings_prefix>/<digest>/<file>``). :data:`LANE_D_LAYOUT` is lane D's,
    the default everywhere."""

    vault_prefix: Callable[[str, str], str]
    manifest_object: str
    digest_of: Callable[[Mapping], str]
    size_field: str
    kings_prefix: str

    def mirror_prefix(self, digest: str) -> str:
        """The mirror prefix of one king (trailing ``/``)."""
        if not isinstance(digest, str) or not _DIGEST_RE.fullmatch(digest):
            raise PublishError("index_field_invalid",
                               f"digest {digest!r} is not 64 lowercase hex")
        return f"{self.kings_prefix}/{digest}/"


LANE_D_LAYOUT = EntryLayout(vault_prefix=entry_prefix, manifest_object=MANIFEST_OBJECT,
                            digest_of=manifest_digest, size_field="size",
                            kings_prefix=KINGS_PREFIX)


# ── the vault entry and its re-hash ──────────────────────────────────────────


class _Overrun(Exception):
    """A stream longer than the size its manifest lists."""


class _Hashed:
    """A write-only sink: the sha256 and size of what passes through,
    forwarded to ``out`` when given. More than ``limit`` bytes is
    :class:`_Overrun` (a file is never read past its manifest size)."""

    def __init__(self, limit: int, out=None, size_field: str = "size"):
        self._sha = hashlib.sha256()
        self._size_field = size_field
        self._limit = int(limit)
        self._out = out
        self.size = 0

    def write(self, chunk) -> int:
        self.size += len(chunk)
        if self.size > self._limit:
            raise _Overrun
        self._sha.update(chunk)
        if self._out is not None:
            self._out.write(chunk)
        return len(chunk)

    def matches(self, meta: Mapping) -> bool:
        return (self._sha.hexdigest() == str(meta["sha256"])
                and self.size == int(meta[self._size_field]))


def _read_into(client, key: str, sink) -> None:
    """Object ``key`` into ``sink.write``: chunk by chunk when the client
    streams (``get_to``), else its whole ``get``. ``KeyError`` when absent."""
    get_to = getattr(client, "get_to", None)
    if callable(get_to):
        get_to(key, sink)
    else:
        sink.write(bytes(client.get(key)))


def _put_spooled(client, key: str, path: Path, size: int) -> None:
    """The spooled file ``path`` to ``key``: read from disk by the client
    (``put_file``) when it is larger than one chunk and the client streams,
    else one ``put`` of its bytes."""
    put_file = getattr(client, "put_file", None)
    if callable(put_file) and size > _storage.STREAM_CHUNK_BYTES:
        put_file(key, path)
    else:
        client.put(key, path.read_bytes())


def spool_bytes_needed(manifest: Mapping, layout: EntryLayout = LANE_D_LAYOUT) -> int:
    """Free disk the spool of this entry needs: every file, the largest one
    once more (a mirror read-back that downloads to disk) and
    :data:`SPOOL_MARGIN_BYTES`."""
    sizes = [int(meta[layout.size_field]) for meta in manifest["files"].values()]
    return sum(sizes) + max(sizes, default=0) + SPOOL_MARGIN_BYTES


def _vault_files(vault, hotkey: str, digest: str, spool: Path | None = None,
                 layout: EntryLayout = LANE_D_LAYOUT) -> tuple[bytes, dict, dict[str, Path]]:
    """``(manifest bytes, manifest, {name: spooled path})`` of a vault entry
    whose manifest hashes to ``digest`` and whose every file hashes to its
    manifest sha256 and size; ``PublishError("vault_digest_mismatch")``
    otherwise. Each file is hashed as it streams, one at a time. With
    ``spool`` (a directory) it is also written there, after a check that the
    disk has room (``spool_disk_low``, no file fetched); without it nothing
    is kept and the paths are empty."""
    mobj = layout.manifest_object
    try:
        prefix = layout.vault_prefix(hotkey, digest)
    except IntakeError as e:
        raise PublishError("vault_digest_mismatch", str(e)) from None
    try:
        raw = bytes(vault.get(prefix + mobj))
        manifest = json.loads(raw.decode("utf-8"))
        if layout.digest_of(manifest) != digest:
            raise PublishError("vault_digest_mismatch",
                               f"{prefix}{mobj} does not hash to {digest}")
    except KeyError:
        raise PublishError("vault_digest_mismatch", f"no {prefix}{mobj}") from None
    except (UnicodeDecodeError, ValueError) as e:
        if isinstance(e, PublishError):
            raise
        raise PublishError("vault_digest_mismatch", f"unreadable manifest: {e}") from None
    if spool is not None:
        need, free = spool_bytes_needed(manifest, layout), shutil.disk_usage(spool).free
        if free < need:
            raise PublishError("spool_disk_low",
                               f"{spool} has {free} bytes free, king {digest} needs {need} "
                               f"(its files, one read-back and {SPOOL_MARGIN_BYTES} spare)")
    paths: dict[str, Path] = {}
    for i, (name, meta) in enumerate(sorted(manifest["files"].items())):
        try:
            if spool is None:
                sink = _Hashed(meta[layout.size_field], size_field=layout.size_field)
                _read_into(vault, prefix + name, sink)
            else:
                paths[name] = spool / f"{i:04d}"
                with open(paths[name], "wb") as out:
                    sink = _Hashed(meta[layout.size_field], out, layout.size_field)
                    _read_into(vault, prefix + name, sink)
        except KeyError:
            raise PublishError("vault_digest_mismatch", f"no {prefix}{name}") from None
        except _Overrun:
            raise PublishError("vault_digest_mismatch",
                               f"{prefix}{name} fails its re-hash") from None
        if not sink.matches(meta):
            raise PublishError("vault_digest_mismatch", f"{prefix}{name} fails its re-hash")
    return raw, manifest, paths


def _vault_hotkey(vault, digest: str) -> str | None:
    """The hotkey whose vault entry is ``digest`` (``lane-d/<hk>/<digest>/``)."""
    for key in vault.list(f"{VAULT_PREFIX}/"):
        parts = key.split("/")
        if len(parts) >= 4 and parts[2] == digest:
            return parts[1]
    return None


# ── mirrors ──────────────────────────────────────────────────────────────────


def _verify_one(digest: str, mirror, layout: EntryLayout = LANE_D_LAYOUT) -> str:
    """One mirror's verdict on ``digest``, re-read and re-hashed now (each
    file chunk by chunk when the mirror streams)."""
    prefix = layout.mirror_prefix(digest)
    try:
        raw = bytes(mirror.get(prefix + layout.manifest_object))
    except KeyError:
        return MISSING
    try:
        manifest = json.loads(raw.decode("utf-8"))
        if layout.digest_of(manifest) != digest:
            return DIGEST_MISMATCH
        files = manifest["files"]
    except (UnicodeDecodeError, ValueError, KeyError, TypeError):
        return DIGEST_MISMATCH
    for name, meta in sorted(files.items()):
        sink = _Hashed(meta[layout.size_field], size_field=layout.size_field)
        try:
            _read_into(mirror, prefix + name, sink)
        except KeyError:
            return MISSING
        except _Overrun:
            return DIGEST_MISMATCH
        if not sink.matches(meta):
            return DIGEST_MISMATCH
    return OK


def verify_mirrors(digest: str, mirrors: Mapping,
                   layout: EntryLayout = LANE_D_LAYOUT) -> dict[str, str]:
    """``name -> "ok" | "missing" | "digest_mismatch"`` for every given
    mirror, re-reading and re-hashing the bytes on each call."""
    return {name: _verify_one(digest, client, layout) for name, client in mirrors.items()}


def publish_king(*, hotkey: str, digest: str, vault, mirrors: Mapping,
                 alert: Callable[[dict], object],
                 spool_dir: str | os.PathLike | None = None,
                 king_mirrors=None, layout: EntryLayout = LANE_D_LAYOUT) -> dict:
    """Copy the vault entry ``lane-d/<hotkey>/<digest>/`` to the king mirrors
    (``king_mirrors``, :func:`king_mirror_names`: the Hub only by default)
    under ``lane-d-kings/<digest>/`` and read each of them back. A client in
    ``mirrors`` outside that set is never called.

    The vault entry is re-hashed first (``vault_digest_mismatch``, alerted,
    nothing written); every king mirror is required (``mirror_missing``,
    nothing written); a mirror that reads back other bytes is alerted and
    refused (``mirror_digest_mismatch``). A mirror that already holds the
    king intact is not rewritten. The vault is only read.

    The entry is spooled to a fresh ``laned-king-spool-*`` directory under
    ``spool_dir`` (default: the system temp directory) and sent to the mirrors
    from there; that directory is removed before this returns or raises. A
    disk without room for it is refused first (``spool_disk_low``, nothing
    fetched, nothing written). ``layout`` (:class:`EntryLayout`, default lane
    D's) names the vault prefix, manifest and mirror keys."""
    names = king_mirror_names(king_mirrors)
    absent = [name for name in names if name not in mirrors]
    if absent:
        raise PublishError("mirror_missing",
                           f"publishing needs every king mirror {list(names)}; missing {absent}")
    spool = Path(tempfile.mkdtemp(prefix=SPOOL_PREFIX, dir=spool_dir))
    try:
        return _publish_spooled(hotkey, digest, vault, {n: mirrors[n] for n in names}, alert,
                                spool, layout)
    finally:
        shutil.rmtree(spool, ignore_errors=True)


def _publish_spooled(hotkey: str, digest: str, vault, mirrors: Mapping,
                     alert: Callable[[dict], object], spool: Path,
                     layout: EntryLayout = LANE_D_LAYOUT) -> dict:
    try:
        raw_manifest, manifest, files = _vault_files(vault, hotkey, digest, spool, layout)
    except PublishError as e:
        if e.code == "vault_digest_mismatch":
            alert({"code": e.code, "digest": digest, "hotkey": hotkey, "detail": e.detail})
        raise
    prefix = layout.mirror_prefix(digest)
    for client in mirrors.values():
        if _verify_one(digest, client, layout) == OK:
            continue
        for fname in sorted(files):
            _put_spooled(client, prefix + fname, files[fname],
                         int(manifest["files"][fname][layout.size_field]))
        client.put(prefix + layout.manifest_object, raw_manifest)
    verdicts = {name: _verify_one(digest, client, layout) for name, client in mirrors.items()}
    bad = [name for name, v in verdicts.items() if v != OK]
    for name in bad:
        alert({"code": "mirror_digest_mismatch", "mirror": name, "digest": digest,
               "hotkey": hotkey, "verdict": verdicts[name]})
    if bad:
        raise PublishError("mirror_digest_mismatch",
                           f"read-back of {digest} failed on {bad}: {verdicts}")
    return {"digest": digest, "mirrors": verdicts, "files": len(manifest["files"])}


# ── the signed index ─────────────────────────────────────────────────────────


def _int(value, field: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise PublishError("index_field_invalid", f"{field} {value!r} is not an int >= {minimum}")
    return value


def _check_king(king) -> dict:
    """A deep copy of one index entry, checked (§11.1 fields present and
    well formed)."""
    if not isinstance(king, Mapping):
        raise PublishError("index_field_invalid", f"a king entry is {type(king).__name__}")
    missing = [f for f in KING_FIELDS if f not in king]
    if missing:
        raise PublishError("index_field_missing", f"king entry lacks {missing}")
    entry = copy.deepcopy(dict(king))
    if not isinstance(entry["hotkey"], str) or not entry["hotkey"] or "/" in entry["hotkey"]:
        raise PublishError("index_field_invalid", f"hotkey {entry['hotkey']!r}")
    if not isinstance(entry["digest"], str) or not _DIGEST_RE.fullmatch(entry["digest"]):
        raise PublishError("index_field_invalid",
                           f"digest {entry['digest']!r} is not 64 lowercase hex")
    _int(entry["context"], "context", minimum=1)
    _int(entry["crown_block"], "crown_block", minimum=0)
    lcb = entry["lcb"]
    if isinstance(lcb, bool) or not isinstance(lcb, int | float) or not math.isfinite(lcb):
        raise PublishError("index_field_invalid", f"lcb {lcb!r} is not a finite number")
    if not isinstance(entry["gate"], Mapping):
        raise PublishError("index_field_invalid", "gate is not an object")
    sentinel = entry["sentinel"]
    if not isinstance(sentinel, Mapping):
        raise PublishError("index_field_invalid", "sentinel is not an object")
    if "suite" not in sentinel:
        raise PublishError("index_field_missing", "sentinel lacks its suite")
    if not isinstance(sentinel["suite"], str) or not sentinel["suite"]:
        raise PublishError("index_field_invalid", f"sentinel suite {sentinel['suite']!r}")
    if not isinstance(entry["license"], str) or not entry["license"]:
        raise PublishError("index_field_invalid", f"license {entry['license']!r}")
    if "takedown" in entry:
        td = entry["takedown"]
        if (not isinstance(td, Mapping) or td.get("reason") not in TAKEDOWN_REASONS
                or isinstance(td.get("block"), bool) or not isinstance(td.get("block"), int)):
            raise PublishError("index_field_invalid", f"takedown {td!r}")
    return entry


def _checked_kings(kings) -> list[dict]:
    if not isinstance(kings, list | tuple):
        raise PublishError("index_field_invalid", "kings is not a list")
    entries = [_check_king(k) for k in kings]
    seen: set[str] = set()
    for e in entries:
        if e["digest"] in seen:
            raise PublishError("index_duplicate_digest",
                               f"{e['digest']} appears twice (one digest, one identity)")
        seen.add(e["digest"])
    entries.sort(key=lambda e: (e["crown_block"], e["digest"]))
    return entries


def _signature_hex(sig) -> str:
    if isinstance(sig, bytes | bytearray):
        out = bytes(sig).hex()
    else:
        text = str(sig)
        out = bytes.fromhex(text[2:] if text[:2] in ("0x", "0X") else text).hex()
    if not _SIGNATURE_RE.fullmatch(out):
        raise ValueError(f"the signer produced {len(out) // 2} signature bytes, want 64 (sr25519)")
    return out


def index_body(index: Mapping) -> bytes:
    """The signed bytes: the index without ``signature`` (``signer`` inside)."""
    return canonical_json({k: v for k, v in index.items() if k != "signature"})


def build_index(kings, signer) -> dict:
    """The signed ``champions/lane_d/index.json`` over ``kings`` (each with
    every :data:`KING_FIELDS` field), ordered by crown block then digest.
    ``signer`` is a keypair (``.ss58_address``, ``.sign``) or a wallet whose
    ``hotkey`` is one. The input is not mutated."""
    key = getattr(signer, "hotkey", signer)
    index = {"schema": INDEX_SCHEMA, "kings": _checked_kings(kings),
             "signer": str(key.ss58_address)}
    index["signature"] = _signature_hex(key.sign(index_body(index)))
    return index


def verify_index(index, signer_ss58: str) -> bool:
    """True only for a well-formed index signed by ``signer_ss58`` (sr25519
    over :func:`index_body`). Any other input is ``False``; a verifier that
    cannot run raises ``SignatureVerifierUnavailable``."""
    if not isinstance(index, Mapping) or not isinstance(signer_ss58, str) or not signer_ss58:
        return False
    sig = index.get("signature")
    if (index.get("schema") != INDEX_SCHEMA or index.get("signer") != signer_ss58
            or not isinstance(sig, str) or not _SIGNATURE_RE.fullmatch(sig)):
        return False
    try:
        _checked_kings(index.get("kings"))
        body = index_body(index)
    except (TypeError, ValueError):
        return False
    from ..shared.sr25519 import verify_hotkey

    return verify_hotkey(signer_ss58, body, sig)


def index_bytes(index: Mapping) -> bytes:
    """The published form of the index (sorted keys, indented, newline)."""
    return (json.dumps(index, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)
            + "\n").encode("utf-8")


def publish_index(index: Mapping, store, signer_ss58: str) -> str:
    """Put a verified index at :data:`INDEX_KEY` of ``store`` (the public
    bucket client); returns the key. An index that does not verify under
    ``signer_ss58`` is refused (``index_signature_invalid``)."""
    if not verify_index(index, signer_ss58):
        raise PublishError("index_signature_invalid", f"index does not verify under {signer_ss58}")
    store.put(INDEX_KEY, index_bytes(index))
    return INDEX_KEY


# ── repo cards (laned-king-sync.yml) ─────────────────────────────────────────


def provenance(king: Mapping, king_mirrors=None) -> dict:
    """``PROVENANCE.json`` of one index entry (``hf_repo`` only when the HF
    dataset is a king mirror)."""
    out = {f: copy.deepcopy(king[f]) for f in KING_FIELDS}
    if "hf" in king_mirror_names(king_mirrors):
        out["hf_repo"] = HF_MIRROR_REPO
    out["mirror_path"] = mirror_prefix(king["digest"])
    if "takedown" in king:
        out["takedown"] = copy.deepcopy(king["takedown"])
    for extra in ("hub_ref",):
        if extra in king:
            out[extra] = copy.deepcopy(king[extra])
    return out


def model_card(king: Mapping, king_mirrors=None) -> str:
    """``MODEL_CARD.md`` of one index entry, naming the king mirrors only."""
    names = king_mirror_names(king_mirrors)
    where = _spoken([_MIRROR_WORDS[n] for n in names])
    down = [_MIRROR_SHORT[n] for n in takedown_mirror_names(names)]
    gone = f" from the {_spoken(down)} mirror{'s' if len(down) > 1 else ''}" if down else ""
    digest = king["digest"]
    sentinel = king["sentinel"]
    lines = [
        f"# cascade lane D king `{digest[:12]}`",
        "",
        f"- Digest: `{digest}`",
        f"- Licence: {king['license']}",
        f"- Hotkey: `{king['hotkey']}`",
        f"- Context: {king['context']}",
        f"- Crown block: {king['crown_block']}",
        f"- LCB: {king['lcb']!r}",
        f"- Sentinel suite: {sentinel['suite']}",
        "",
        "## Where the weights are",
        "",
        f"The checkpoint is not in git. Its files are published under `{mirror_prefix(digest)}`"
        f" on {where}.",
        "",
        "## Checking a copy",
        "",
        "The digest is the sha256 of the canonical `manifest.json` (sorted keys, compact "
        "separators). A copy is genuine when its `manifest.json` hashes to the digest above "
        "and every file hashes to the sha256 its manifest lists. Check this on every "
        "download; the path names the digest, so any other bytes fail the check.",
        "",
    ]
    td = king.get("takedown")
    if isinstance(td, Mapping):
        lines += [
            "## Takedown",
            "",
            f"Unpublished{gone} at block {td['block']} after a "
            f"{td['reason']} claim. The digest and the verdict record stay in the signed index.",
            "",
        ]
    return "\n".join(lines)


def _write_if_changed(path: Path, data: bytes) -> bool:
    if path.is_file() and path.read_bytes() == data:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.part-{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return True


def sync_cards(repo_root, index, signer_ss58: str, king_mirrors=None) -> list[Path]:
    """Write the signed index and every king's cards under
    ``<repo_root>/champions/lane_d/``; returns the paths written (files whose
    bytes changed). ``index is None`` (lane D unarmed, nothing published)
    writes nothing. An index that does not verify under ``signer_ss58`` is
    refused (``index_signature_invalid``) before anything is written. The
    cards name the ``king_mirrors`` (:func:`king_mirror_names`)."""
    names = king_mirror_names(king_mirrors)
    if index is None:
        return []
    if not verify_index(index, signer_ss58):
        raise PublishError("index_signature_invalid", f"index does not verify under {signer_ss58}")
    root = Path(repo_root).joinpath(*CARDS_DIR)
    planned: list[tuple[Path, bytes]] = [(root / "index.json", index_bytes(index))]
    for king in index["kings"]:
        d = root / king["digest"]
        planned.append((d / PROVENANCE_FILE, index_bytes(provenance(king, names))))
        planned.append((d / MODEL_CARD_FILE, model_card(king, names).encode("utf-8")))
    return [path for path, data in planned if _write_if_changed(path, data)]


# ── one digest, one identity ─────────────────────────────────────────────────


def check_one_digest(*, index, report, vault, mirrors: Mapping,
                     king_mirrors=None) -> list[str]:
    """§11.1: the report's crowned digest, the index, the vault and the king
    mirrors (``king_mirrors``, :func:`king_mirror_names`; a client in
    ``mirrors`` outside the set is not read) must agree. Read-only (vault and mirror ``get``/``list`` only,
    ``get_to`` where offered: files are hashed as they stream, none is kept).
    Returns problem codes; ``[]`` means everything agrees. The report's
    signature is the caller's check (``verify_report``)."""
    names = king_mirror_names(king_mirrors)
    crowned = report.get("crowned") if isinstance(report, Mapping) else None
    if crowned is None:
        return ["report_no_crown"]
    problems: list[str] = []
    kings = index.get("kings") if isinstance(index, Mapping) else None
    entry = next((k for k in kings or () if isinstance(k, Mapping) and k.get("digest") == crowned),
                 None)
    if entry is None:
        problems.append("index_missing")
    elif entry.get("crown_block") != report.get("boundary"):
        problems.append("crown_block_mismatch")
    if not isinstance(crowned, str) or not _DIGEST_RE.fullmatch(crowned):
        return [*problems, "vault_digest_mismatch", *(f"{m}_{MISSING}" for m in names)]
    hotkey = entry.get("hotkey") if entry is not None else _vault_hotkey(vault, crowned)
    try:
        if not isinstance(hotkey, str):
            raise PublishError("vault_digest_mismatch", f"no vault entry for {crowned}")
        _vault_files(vault, hotkey, crowned)
    except PublishError:
        problems.append("vault_digest_mismatch")
    taken_down = entry is not None and isinstance(entry.get("takedown"), Mapping)
    for name in names:
        client = mirrors.get(name)
        verdict = _verify_one(crowned, client) if client is not None else MISSING
        if verdict == MISSING and taken_down and name in TAKEDOWN_MIRRORS:
            continue
        if verdict != OK:
            problems.append(f"{name}_{verdict}")
    return problems


# ── production: the index entry of a crowned report, the publish request ────

# The record the validator's settlement step leaves for the king-publish job
# when a lane D crowning settles (cascade.validator.lane_d_wiring).
PUBLISH_REQUEST_SCHEMA = "laned_king_publish_request/1"
PUBLISH_REQUESTS_DIR = "lane_d_publish_requests"
# The sentinel entry of a king crowned in an era whose sentinel is not armed.
SENTINEL_NOT_ARMED = {"suite": "none", "status": "not_armed"}


def publish_request_path(state_path, boundary: int) -> Path:
    """``<state dir>/lane_d_publish_requests/<boundary>.json``."""
    return Path(state_path).parent / PUBLISH_REQUESTS_DIR / f"{int(boundary)}.json"


def publish_request(report: Mapping, sentinel_record: Mapping | None) -> dict:
    """The publish request of one crowned settlement: the boundary, the
    crowned digest and the era's sentinel record for the king (``None``
    when the era's sentinel is not armed or the sweep published nothing)."""
    crowned = report.get("crowned")
    if not isinstance(crowned, str) or not _DIGEST_RE.fullmatch(crowned):
        raise PublishError("index_field_invalid", f"report crowned {crowned!r}")
    return {"schema": PUBLISH_REQUEST_SCHEMA, "boundary": int(report["boundary"]),
            "digest": crowned,
            "sentinel": None if sentinel_record is None else copy.deepcopy(dict(sentinel_record))}


def sentinel_entry(report: Mapping, record: Mapping | None) -> dict:
    """The index ``sentinel`` of a crowned report: :data:`SENTINEL_NOT_ARMED`
    when the settlement's gate names no sentinel, else the era's sentinel
    record for this king (suite, status, the king's numbers). A record for
    another king, boundary or suite is refused."""
    gate = report.get("gate") if isinstance(report.get("gate"), Mapping) else {}
    suite = gate.get("sentinel")
    if suite is None:
        return dict(SENTINEL_NOT_ARMED)
    if not isinstance(record, Mapping):
        raise PublishError("index_field_missing",
                           f"settlement {report.get('boundary')}: the era's sentinel {suite!r} "
                           "is armed but no sentinel record was given")
    for field, want in (("king_digest", report.get("crowned")), ("suite", suite),
                        ("boundary", report.get("boundary"))):
        if record.get(field) != want:
            raise PublishError("index_field_invalid",
                               f"sentinel record {field} {record.get(field)!r} is not {want!r}")
    king = (record.get("models") or {}).get("king")
    return {"suite": str(suite), "status": str(record.get("status")),
            "king": copy.deepcopy(king) if isinstance(king, Mapping) else None}


def king_entry(report: Mapping, *, licence: str, sentinel: Mapping) -> dict:
    """The §11.1 index entry of a crowned lane D report, every field taken
    from the signed report (``licence`` from the intake's ready record,
    ``sentinel`` from :func:`sentinel_entry`). Deterministic in its inputs."""
    crowned = report.get("crowned")
    if not isinstance(crowned, str) or not _DIGEST_RE.fullmatch(crowned):
        raise PublishError("index_field_invalid", f"report crowned {crowned!r}")
    entry = next((e for e in report.get("entries") or () if isinstance(e, Mapping)
                  and e.get("digest") == crowned), None)
    if entry is None:
        raise PublishError("index_field_missing", f"the report lists no entry {crowned}")
    gate = report.get("gate")
    result = next((r for r in (gate or {}).get("results") or () if isinstance(r, Mapping)
                   and r.get("digest") == crowned and r.get("outcome") == "pass"), None)
    if not isinstance(gate, Mapping) or result is None:
        raise PublishError("index_field_missing", f"the report has no gate pass for {crowned}")
    verdict = next((v for v in report.get("verdicts") or () if isinstance(v, Mapping)
                    and v.get("digest") == crowned and v.get("outcome") == "crowned"), None)
    if verdict is not None:
        lcb = verdict.get("lcb")
    elif isinstance(result.get("held_from"), Mapping):        # a held clear crowned later
        lcb = result["held_from"].get("lcb")
    else:
        raise PublishError("index_field_missing", f"no crowning LCB for {crowned}")
    king = {"hotkey": entry.get("hotkey"), "context": entry.get("context"), "digest": crowned,
            "crown_block": report.get("boundary"),
            "lcb": float(lcb) if isinstance(lcb, int | float) and not isinstance(lcb, bool)
            else lcb,
            "gate": {"suite": gate.get("suite"), "block": gate.get("block"),
                     "sentinel": gate.get("sentinel"), **copy.deepcopy(dict(result))},
            "sentinel": copy.deepcopy(dict(sentinel)), "license": licence}
    return _check_king(king)


# ── takedown (rev5, B13) ─────────────────────────────────────────────────────


def takedown(index, *, digest: str, reason: str, block: int, mirrors: Mapping, signer,
             king_mirrors=None) -> dict:
    """Unpublish a king from the configured Hub and HF mirrors
    (:func:`takedown_mirror_names` of ``king_mirrors``: the Hub only by
    default) after a licence or rights claim and return the re-signed index
    whose entry gains ``"takedown": {"reason", "block"}``. The vault, any R2
    copy and every §11.1 field stay; a client in ``mirrors`` outside the set
    is never called. The input index is verified under ``signer`` first and
    never mutated; an unknown digest is refused (``unknown_king``) before any
    mirror changes."""
    names = takedown_mirror_names(king_mirrors)
    if not names:
        raise PublishError("takedown_incomplete",
                           f"no takedown mirror among the king mirrors "
                           f"{list(king_mirror_names(king_mirrors))}")
    if not reason:
        raise ValueError("takedown needs a reason ('licence' or 'rights')")
    if reason not in TAKEDOWN_REASONS:
        raise PublishError("takedown_reason_invalid",
                           f"reason {reason!r} is not one of {TAKEDOWN_REASONS}")
    if isinstance(block, bool) or not isinstance(block, int) or block < 0:
        raise PublishError("index_field_invalid", f"takedown block {block!r}")
    key = getattr(signer, "hotkey", signer)
    if not verify_index(index, str(key.ss58_address)):
        raise PublishError("index_signature_invalid",
                           f"the index does not verify under {key.ss58_address}")
    kings = copy.deepcopy(list(index["kings"]))
    entry = next((k for k in kings if k["digest"] == digest), None)
    if entry is None:
        raise PublishError("unknown_king", f"{digest!r} is not in the index")
    absent = [name for name in names if name not in mirrors]
    if absent:
        raise PublishError("mirror_missing", f"takedown needs the {absent} mirror(s)")
    prefix = mirror_prefix(digest)
    for name in names:
        client = mirrors[name]
        for k in client.list(prefix):
            client.delete(k)
    left = {name: mirrors[name].list(prefix) for name in names}
    if any(left.values()):
        raise PublishError("takedown_incomplete", f"objects remain under {prefix}: {left}")
    entry["takedown"] = {"reason": reason, "block": block}
    return build_index(kings, signer)


__all__ = ["DEFAULT_KING_MIRRORS", "EntryLayout", "HF_MIRROR_REPO", "LANE_D_LAYOUT", "INDEX_KEY", "INDEX_SCHEMA", "KINGS_PREFIX", "KING_FIELDS",
           "MIRRORS", "PUBLISH_CODES", "PUBLISH_REQUESTS_DIR", "PUBLISH_REQUEST_SCHEMA",
           "PublishError", "SENTINEL_NOT_ARMED", "SPOOL_MARGIN_BYTES", "SPOOL_PREFIX",
           "TAKEDOWN_MIRRORS", "TAKEDOWN_REASONS", "build_index", "check_one_digest",
           "hub_repo", "index_body", "index_bytes", "king_entry", "king_mirror_names",
           "mirror_prefix",
           "model_card", "provenance", "publish_index", "publish_king", "publish_request",
           "publish_request_path", "sentinel_entry", "spool_bytes_needed", "sync_cards",
           "takedown", "takedown_mirror_names", "verify_index", "verify_mirrors"]
