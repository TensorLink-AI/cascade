"""Lane B Track A PRIVATE intake (owner 2026-12-09: "intake private, like the
other lanes"). Box side, torch-free, stdlib only. It reuses lane D's private
vault intake pattern (:mod:`cascade.lane_d.intake` / :mod:`cascade.lane_d.
service`): the same :class:`~cascade.lane_d.storage.LaneDStorage` vault
interface, the same one-upload-path :class:`~cascade.lane_d.service.
GrantMinter`, sr25519-signed ``submit`` / ``ready`` with a fresh timestamp,
content addressing by the manifest digest, the object-list check without
downloading the weights, an atomically persisted queue that refuses to start
corrupt, and fail-closed 503s on storage / chain errors.

Miners submit TRAINED weights + their ``model/`` code + ``config.json`` (the
``laneb-arch/1`` or ``/2`` format, :mod:`.artifact`); we never train.

Privacy (nothing is publicly revealed before judging):

* the artifact lives ONLY under the private vault prefix
  ``lane-b-arch/<hotkey>/<digest>/`` (validator-readable; upload grants are
  returned in the submit answer only — never logged, never persisted);
* the on-chain commitment carries the entry DIGEST only
  (``cascade-laneb-arch:v1:<digest>``, :func:`commit_payload`): no location,
  no file name, no code hash — unlike lane D's payload it names no vault
  prefix;
* the public queue view (:meth:`ArchIntake.queue_view`) shows ``hotkey,
  digest, state, ready_block, reveal_block`` only (no files, no weights or
  code hash, no side inputs).

Flow: ``submit`` (signed ``entry.json``; format, files, context and side
inputs checked; one open entry per hotkey; a digest belongs to its first
submitter; weights already open under another hotkey are refused) ->
upload via grants -> ``ready`` (upload finalised, object list + sizes,
coldkey recorded, at most ``max_open_jobs_per_coldkey`` open entries per
coldkey) -> the miner reveals :func:`commit_payload` with the timelocked
commitment -> :meth:`ArchIntake.refresh` marks it ``revealed`` (block +
timestamp: lane B's ``T_E``) -> :meth:`ArchIntake.revealed_entries` fetches
it from the vault (every byte re-hashed) into the box cache as an
:class:`~cascade.laneb_arch.service.ArchEntry` -> judged ->
:meth:`ArchIntake.sync_from_ledger` closes it.

Sealed uploads (owner 2026-12-26: an entry was copied out of the vault before
it was judged; :mod:`cascade.shared.entry_crypt`): with a ``policy``
(production: ``[lane_d_ops] entry_pubkey``) a submit must declare
``X-Entry-Encryption: cascade-entry/1:<key id>`` (else
``encryption_required``: update the CLI) and the miner uploads every file
sealed to the validator's entry key. ``entry.json`` (written by this intake,
hashes and sizes only) and the digest stay plaintext; the grants and the
ready size check use the SEALED sizes (the row's ``sealed`` field), and ready
reads each object's header (``not_encrypted`` / ``entry_key_mismatch``). This
intake reads no uploaded file and holds no private key: the validator
decrypts on fetch (:func:`fetch_entry`, the vault adapter) and re-hashes the
plaintext. A row without ``sealed`` (submitted before the cutover) stays
plaintext.
"""

from __future__ import annotations

import abc
import copy
import hashlib
import json
import logging
import os
import re
import threading
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path, PurePosixPath

from ..lane_d.intake import IntakeError
from ..lane_d.service import GrantMinter
from ..lane_d.storage import LaneDStorage
from ..shared.entry_crypt import (
    MINER_FAULT_CODES,
    UPLOAD_HEADER,
    EntryCryptError,
    PolicyRefusal,
    UploadPolicy,
    check_sealed_header,
    read_head,
    sealed_record,
)
from .artifact import CONFIG_FILE, ENTRY_FILE, FORMATS, MODEL_DIR, WEIGHTS_FILE, canonical
from .config import ArchConfig

log = logging.getLogger("cascade.laneb_arch.intake")

VAULT_PREFIX = "lane-b-arch"
COMMIT_PREFIX = "cascade-laneb-arch:v1:"
_COMMIT_RE = re.compile(r"^cascade-laneb-arch:v1:(?P<d>[0-9a-f]{64})$")
QUEUE_FILENAME = "laneb_arch_intake_queue.json"
QUEUE_SCHEMA = "laneb-arch-intake-queue/1"
FRESHNESS_SECONDS = 300
DEFAULT_READY_TTL_BLOCKS = 7200
SUBMITTED, READY, REVEALED, READY_EXPIRED, CLOSED = (
    "submitted", "ready", "revealed", "ready_expired", "closed")
ENTRY_STATES = (SUBMITTED, READY, REVEALED, READY_EXPIRED, CLOSED)
OPEN_STATES = (READY, REVEALED)
ROW_FIELDS = ("hotkey", "digest", "state", "ready_block", "reveal_block")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_SS58 = re.compile(r"[1-9A-HJ-NP-Za-km-z]{40,60}")


class Refusal(Exception):
    """A typed answer (``status``, ``code``)."""

    def __init__(self, status: int, code: str, message: str = ""):
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code, self.message = int(status), code, message


class ArchReads(abc.ABC):
    """Chain reads of the intake. Any failure raises; never an answer."""

    @abc.abstractmethod
    def current_block(self) -> int: ...

    @abc.abstractmethod
    def coldkey_of(self, hotkey: str) -> str | None:
        """Owning coldkey, or None iff not registered on the netuid."""

    @abc.abstractmethod
    def uid_of(self, hotkey: str) -> int | None: ...

    @abc.abstractmethod
    def reveal(self, hotkey: str, digest: str) -> tuple[int, int] | None:
        """``(block, unix ts)`` of ``hotkey``'s revealed
        :func:`commit_payload` for ``digest``, else None."""


def entry_prefix(hotkey: str, digest: str) -> str:
    if not _SS58.fullmatch(str(hotkey)) or not _HEX64.fullmatch(str(digest)):
        raise IntakeError("bad_identity", f"hotkey={hotkey!r} digest={digest!r}")
    return f"{VAULT_PREFIX}/{hotkey}/{digest}/"


def commit_payload(digest: str) -> str:
    """The on-chain commitment: the digest only (no location)."""
    if not _HEX64.fullmatch(str(digest)):
        raise IntakeError("bad_digest", str(digest))
    return f"{COMMIT_PREFIX}{digest}"


def parse_commit_payload(payload: str) -> str | None:
    m = _COMMIT_RE.match(payload or "")
    return m.group("d") if m else None


def canonical_message(action: str, hotkey: str, digest: str, context, timestamp,
                      body: bytes) -> bytes:
    return (f"cascade-lane-b-arch-{action}:v1:{hotkey}:{digest}:{context}:{timestamp}:"
            f"{hashlib.sha256(bytes(body)).hexdigest()}").encode()


def parse_entry_manifest(body: bytes, cfg: ArchConfig, contexts) -> tuple[dict, str]:
    """``(manifest, digest)`` of a submitted ``entry.json``; the same file
    rules as :func:`.artifact.check_entry` that need no artifact bytes
    (format, context, file list, side inputs)."""
    try:
        m = json.loads(bytes(body).decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise Refusal(400, "bad_manifest", "entry.json is not JSON") from None
    if not isinstance(m, dict) or not isinstance(m.get("files"), dict) or not m["files"]:
        raise Refusal(400, "bad_manifest", "entry.json needs a non-empty files object")
    fmt = m.get("format")
    if fmt not in FORMATS:
        raise Refusal(400, "unknown_format", repr(fmt))
    ctx = m.get("context")
    if isinstance(ctx, bool) or not isinstance(ctx, int) or ctx not in tuple(contexts):
        raise Refusal(400, "context_not_armed", f"{ctx!r} not in {list(contexts)}")
    code = 0
    for rel, rec in m["files"].items():
        p = PurePosixPath(str(rel))
        if (not isinstance(rec, dict) or not isinstance(rec.get("sha256"), str)
                or not _HEX64.fullmatch(rec["sha256"]) or type(rec.get("bytes")) is not int
                or rec["bytes"] <= 0):
            raise Refusal(400, "bad_manifest", f"{rel!r}: needs sha256 + positive bytes")
        if p.is_absolute() or ".." in p.parts or any(x.startswith(".") for x in p.parts):
            raise Refusal(400, "bad_manifest", f"unsafe path {rel!r}")
        if rel in (WEIGHTS_FILE, CONFIG_FILE):
            continue
        if p.parts[0] != MODEL_DIR or p.suffix != ".py" or len(p.parts) > 3:
            raise Refusal(400, "file_not_allowed", f"{rel} (model/*.py, {WEIGHTS_FILE}, "
                                                   f"{CONFIG_FILE} only)")
        code += 1
    if WEIGHTS_FILE not in m["files"] or CONFIG_FILE not in m["files"] \
            or f"{MODEL_DIR}/__init__.py" not in m["files"]:
        raise Refusal(400, "file_not_allowed", "missing a required file")
    if code > cfg.code_max_files:
        raise Refusal(400, "file_too_large", f"{code} code files > {cfg.code_max_files}")
    if fmt == "laneb-arch/2":
        side = m.get("side_inputs")
        if not isinstance(side, list) or not side or \
                not set(side) <= set(cfg.side_inputs_allowed):
            raise Refusal(400, "side_inputs", f"side_inputs must be a non-empty subset of "
                                              f"{list(cfg.side_inputs_allowed)}")
    return m, hashlib.sha256(canonical(m)).hexdigest()


class ArchIntake:
    """The private lane B arch intake (logic + a thin WSGI wrapper)."""

    def __init__(self, *, storage: LaneDStorage, reads: ArchReads, minter: GrantMinter,
                 cfg: ArchConfig, contexts, state_dir, now: Callable[[], float],
                 verify_sig: Callable[[str, bytes, str], bool] | None = None,
                 ready_ttl_blocks: int = DEFAULT_READY_TTL_BLOCKS,
                 policy: UploadPolicy | None = None):
        if not isinstance(storage, LaneDStorage):
            raise TypeError("storage must be a LaneDStorage (the private vault)")
        if not isinstance(minter, GrantMinter):
            raise TypeError("minter must be a GrantMinter")
        self.storage, self.reads, self.minter, self.cfg = storage, reads, minter, cfg
        self.contexts = tuple(int(c) for c in contexts)
        self.state_dir = Path(state_dir)
        self.queue_path = self.state_dir / QUEUE_FILENAME
        self._now = now
        if verify_sig is None:
            from ..shared import sr25519

            verify_sig = sr25519.verify_hotkey
        self._verify = verify_sig
        self.ready_ttl_blocks = int(ready_ttl_blocks)
        # None = the pre-2026-12-26 plaintext intake (tests); intake_main passes
        # UploadPolicy.from_ops(ops), which fails closed without a key.
        self.policy = policy
        self._lock = threading.RLock()
        self._last_ts: dict[tuple[str, str], int] = {}
        self._entries: dict[str, dict] = self._load()

    # ── persistence (lane D pattern: atomic, refuse to start corrupt) ───────

    def _load(self) -> dict[str, dict]:
        if not self.queue_path.exists():
            return {}
        try:
            doc = json.loads(self.queue_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            raise RuntimeError(f"{self.queue_path} is unreadable; refusing to start") from None
        if not isinstance(doc, dict) or doc.get("schema") != QUEUE_SCHEMA \
                or not isinstance(doc.get("entries"), list):
            raise RuntimeError(f"{self.queue_path} is not a {QUEUE_SCHEMA} file")
        out = {}
        for r in doc["entries"]:
            if not isinstance(r, dict) or r.get("state") not in ENTRY_STATES \
                    or not isinstance(r.get("digest"), str) or not isinstance(r.get("hotkey"), str):
                raise RuntimeError(f"{self.queue_path} holds a malformed entry")
            out[r["digest"]] = r
        return out

    def _write(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"schema": QUEUE_SCHEMA,
                           "entries": [self._entries[k] for k in sorted(self._entries)]},
                          sort_keys=True, indent=1)
        tmp = self.queue_path.with_name(f".{self.queue_path.name}.tmp-{os.getpid()}")
        with open(tmp, "wb") as f:
            f.write(text.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.queue_path)

    def _commit(self, before: dict) -> None:
        try:
            self._write()
        except Exception as e:  # noqa: BLE001 — fail closed, roll back
            self._entries = before
            log.error("laneb_arch_intake_unavailable state write failed (%s)", type(e).__name__)
            raise Refusal(503, "state_unavailable", "the queue could not be persisted") from None

    def _chain(self, fn, *args):
        try:
            return fn(*args)
        except Exception as e:  # noqa: BLE001
            log.warning("laneb_arch_intake_unavailable chain read failed (%s)", type(e).__name__)
            raise Refusal(503, "chain_unavailable", "the chain read failed; retry") from None

    # ── signed requests ──────────────────────────────────────────────────────

    def _auth(self, action: str, hotkey: str, digest: str, context, timestamp, signature: str,
              body: bytes) -> None:
        if not _SS58.fullmatch(str(hotkey)):
            raise Refusal(400, "bad_hotkey", "not an ss58 address")
        if not _HEX64.fullmatch(str(digest)):
            raise Refusal(400, "bad_digest", "64 lowercase hex")
        ts = int(timestamp)
        if abs(ts - float(self._now())) > FRESHNESS_SECONDS:
            raise Refusal(400, "stale_timestamp", f"within {FRESHNESS_SECONDS} s")
        msg = canonical_message(action, hotkey, digest, context, timestamp, body)
        try:
            ok = bool(self._verify(hotkey, msg, signature))
        except Exception:  # noqa: BLE001
            raise Refusal(503, "signature_unavailable", "retry") from None
        if not ok:
            raise Refusal(400, "bad_signature", "the signature does not verify")
        last = self._last_ts.get((action, hotkey))
        if last is not None and ts <= last:
            raise Refusal(409, "replayed_timestamp", "timestamps must increase")
        self._last_ts[(action, hotkey)] = ts

    def submit(self, *, hotkey: str, digest: str, context: int, timestamp: int, signature: str,
               body: bytes, sealed_to: str = "") -> dict:
        with self._lock:
            self._auth("submit", hotkey, digest, context, timestamp, signature, body)
            kid = None
            if self.policy is not None:
                try:
                    kid = self.policy.declared(sealed_to)
                except PolicyRefusal as r:
                    raise Refusal(r.status, r.code, r.message) from None
            manifest, d = parse_entry_manifest(body, self.cfg, self.contexts)
            if d != digest:
                raise Refusal(400, "digest_mismatch", "entry.json does not hash to the digest")
            if int(manifest["context"]) != int(context):
                raise Refusal(400, "context_mismatch", "header vs entry.json")
            if self._chain(self.reads.coldkey_of, hotkey) is None:
                raise Refusal(403, "not_registered", "hotkey not registered")
            prev = self._entries.get(digest)
            if prev is not None and prev["hotkey"] != hotkey:
                raise Refusal(409, "digest_owned", "another hotkey submitted this digest")
            if prev is not None and prev["state"] == CLOSED:
                raise Refusal(409, "entry_closed", "already judged or closed")
            if any(r["hotkey"] == hotkey and r["state"] in OPEN_STATES and r["digest"] != digest
                   for r in self._entries.values()):
                raise Refusal(409, "hotkey_entry_open", "this hotkey already has an open entry")
            weights = manifest["files"][WEIGHTS_FILE]["sha256"]
            if any(r["state"] in OPEN_STATES and r.get("weights") == weights
                   and r["hotkey"] != hotkey for r in self._entries.values()):
                raise Refusal(409, "duplicate_weights", "these weights are an open entry")
            prefix = entry_prefix(hotkey, digest)
            try:
                self.storage.put(prefix + ENTRY_FILE, canonical(manifest))
            except Exception as e:  # noqa: BLE001
                log.warning("laneb_arch_intake_unavailable vault put (%s)", type(e).__name__)
                raise Refusal(503, "storage_unavailable", "retry") from None
            sizes = {n: int(r["bytes"]) for n, r in sorted(manifest["files"].items())}
            sealed = sealed_record(kid, sizes) if kid is not None else None
            try:
                grants = self.minter.mint(prefix, dict(sealed["files"]) if sealed else dict(sizes))
            except Exception as e:  # noqa: BLE001
                log.warning("laneb_arch_intake_unavailable grants (%s)", type(e).__name__)
                raise Refusal(503, "grants_unavailable", "retry") from None
            before = copy.deepcopy(self._entries)
            self._entries[digest] = {"hotkey": hotkey, "digest": digest, "state": SUBMITTED,
                                     "context": int(context), "files": sizes,
                                     "weights": weights, "coldkey_at_ready": None,
                                     "ready_block": None, "ready_expires_block": None,
                                     "reveal_block": None, "reveal_ts": None,
                                     "closed_reason": None,
                                     **({"sealed": sealed} if sealed else {})}
            self._commit(before)
            log.info("laneb_arch_intake_submit hotkey=%s digest=%s sealed=%s", hotkey, digest,
                     "yes" if sealed else "no")
            out = {"status": "granted", "digest": digest, "grants": grants}
            if sealed:
                out["sealed"] = {"scheme": sealed["scheme"], "key_id": sealed["key_id"],
                                 "files": sealed["files"]}
            return out

    def ready(self, *, hotkey: str, digest: str, context: int, timestamp: int, signature: str,
              body: bytes = b"{}") -> dict:
        with self._lock:
            self._auth("ready", hotkey, digest, context, timestamp, signature, body)
            rec = self._entries.get(digest)
            if rec is None or rec["hotkey"] != hotkey:
                raise Refusal(404, "unknown_entry", "no submitted entry for this hotkey + digest")
            if rec["state"] in OPEN_STATES:
                return self._ready_answer(rec)
            if rec["state"] != SUBMITTED:
                raise Refusal(409, f"entry_{rec['state']}", "")
            prefix = entry_prefix(hotkey, digest)
            sealed = rec.get("sealed")
            files = dict(sealed["files"]) if sealed else dict(rec["files"])
            try:
                self.minter.finalize(prefix, dict(files))
            except IntakeError as e:
                raise Refusal(409, "upload_incomplete", e.code) from None
            except Exception:  # noqa: BLE001
                raise Refusal(503, "grants_unavailable", "retry") from None
            self._check_objects(prefix, digest, files)
            headers = self._check_sealed(prefix, sealed) if sealed else None
            coldkey = self._chain(self.reads.coldkey_of, hotkey)
            if coldkey is None:
                raise Refusal(403, "not_registered", "hotkey not registered")
            n_open = sum(1 for r in self._entries.values()
                         if r["state"] in OPEN_STATES and r.get("coldkey_at_ready") == coldkey)
            if n_open >= int(self.cfg.max_open_jobs_per_coldkey):
                raise Refusal(409, "coldkey_cap_open", "this coldkey already has an open entry")
            block = int(self._chain(self.reads.current_block))
            before = copy.deepcopy(self._entries)
            if headers is not None:
                rec["sealed"] = {**sealed, "headers": headers}
            rec.update(state=READY, coldkey_at_ready=str(coldkey), ready_block=block,
                       ready_expires_block=block + self.ready_ttl_blocks)
            self._commit(before)
            return self._ready_answer(rec)

    @staticmethod
    def _ready_answer(rec: dict) -> dict:
        return {"status": "ready", "digest": rec["digest"],
                "commit_payload": commit_payload(rec["digest"]),
                "ready_block": rec["ready_block"],
                "ready_expires_block": rec["ready_expires_block"]}

    def _check_sealed(self, prefix: str, sealed: Mapping) -> dict[str, str]:
        """Each uploaded object's header (a ranged read), refused unless it is
        sealed to the row's key id; ``{name: header hex}``."""
        out = {}
        for name in sorted(sealed["files"]):
            try:
                raw = read_head(self.storage, prefix + name)
            except KeyError:
                raise Refusal(409, "missing_object", name) from None
            except Exception as e:  # noqa: BLE001 — never read as absent
                log.warning("laneb_arch_intake_unavailable vault read (%s)", type(e).__name__)
                raise Refusal(503, "storage_unavailable", "retry") from None
            try:
                h = check_sealed_header(raw, key_id_hex=str(sealed["key_id"]))
            except EntryCryptError as e:
                code = "entry_key_mismatch" if e.code == "wrong_entry_key" else "not_encrypted"
                raise Refusal(409, code, f"{name}: the uploaded object is not sealed to the "
                                         f"entry key ({e.code}); upload it with the current "
                                         "cascade CLI") from None
            out[name] = h.to_bytes().hex()
        return out

    def _check_objects(self, prefix: str, digest: str, files: Mapping[str, int]) -> None:
        """The object list and sizes against the stored entry.json (nothing
        but entry.json is read)."""
        try:
            try:
                raw = self.storage.get(prefix + ENTRY_FILE)
            except KeyError:
                raise Refusal(409, "missing_object", ENTRY_FILE) from None
            m = json.loads(bytes(raw).decode("utf-8"))
            if hashlib.sha256(canonical(m)).hexdigest() != digest:
                raise Refusal(409, "digest_mismatch", "stored entry.json")
            listed = set(self.storage.list(prefix))
            stray = sorted(listed - {prefix + n for n in files} - {prefix + ENTRY_FILE})
            if stray:
                raise Refusal(409, "stray_object", f"{len(stray)} object(s) outside entry.json")
            for name, size in sorted(files.items()):
                try:
                    got = int(self.storage.size(prefix + name))
                except KeyError:
                    raise Refusal(409, "missing_object", name) from None
                if got != int(size):
                    raise Refusal(409, "size_mismatch", f"{name}: {got} != {size}")
        except Refusal:
            raise
        except Exception as e:  # noqa: BLE001 — never read as absent
            log.warning("laneb_arch_intake_unavailable vault read (%s)", type(e).__name__)
            raise Refusal(503, "storage_unavailable", "retry") from None

    # ── reveal / views / close ───────────────────────────────────────────────

    def refresh(self) -> int:
        """READY -> REVEALED (reveal inside the TTL: block + timestamp) or
        READY_EXPIRED. A failed reveal read never expires an entry."""
        with self._lock:
            block = int(self._chain(self.reads.current_block))
            before = copy.deepcopy(self._entries)
            changed = False
            for rec in self._entries.values():
                if rec["state"] != READY:
                    continue
                try:
                    rv = self.reads.reveal(rec["hotkey"], rec["digest"])
                except Exception:  # noqa: BLE001
                    continue
                if rv is not None and int(rv[0]) <= int(rec["ready_expires_block"]):
                    rec.update(state=REVEALED, reveal_block=int(rv[0]), reveal_ts=int(rv[1]))
                    changed = True
                elif block > int(rec["ready_expires_block"]):
                    rec["state"] = READY_EXPIRED
                    changed = True
            if changed:
                self._commit(before)
            return block

    def queue_view(self) -> dict:
        """The PUBLIC view: no files, hashes, prefixes or grants."""
        with self._lock:
            return {"entries": [{k: r.get(k) for k in ROW_FIELDS}
                                for _d, r in sorted(self._entries.items())]}

    def close(self, digest: str, reason: str) -> None:
        with self._lock:
            rec = self._entries.get(digest)
            if rec is None or rec["state"] == CLOSED:
                return
            before = copy.deepcopy(self._entries)
            rec.update(state=CLOSED, closed_reason=str(reason))
            self._commit(before)

    def sync_from_ledger(self, arch_jobs: Mapping[str, Mapping],
                         crowned: Iterable[str] = ()) -> list[str]:
        """Close every open entry the arch ledger finished: refused, a folded
        LOSS, or a crown. Abandoned (our fault) / inconclusive stay open.

        A PASS that did not crown is never final (2026-12-26, miner report on
        6c976064): the row was folded stale (the king changed while it was
        judged) or out-ranked by a better pass in the same fold, so the entry
        stays open and is judged against the sitting king, as 1243358e and
        bf5eee40 were. ``crowned`` = every arch king's entry digest (the lane
        B state's ``wins`` + ``history``). An entry this rule closed before it
        existed (closed ``judged``, no loss / refusal / crown in the ledger,
        at least one such pass) is reopened (``revealed``).

        Owner 2026-12-26: an entry with a VOIDED verdict (``job["voided"]``:
        the king it lost to was vacated as derived from its private entry,
        :func:`.crown.void_victim`) is reopened as well, unless a verdict
        folded after the void (``folded_at > voided_at``) closes it again.

        Incident 2027-01-01 (#1163): an entry closed ``refused`` whose
        refusal the ledger reopened as OUR fault (``job["reopened"]``,
        :meth:`.jobs.Ledger.reopen_marker_refusals`) is reopened, unless the
        ledger holds another final verdict for it."""
        crowned = {str(d) for d in crowned}
        ours = {str(j["entry_digest"]) for j in arch_jobs.values()
                if not j.get("role") and j.get("reopened")}
        final: dict[str, str] = {}
        pending: set[str] = set()
        # owner 2026-12-26: an entry whose verdict against a king was voided
        # (the king was vacated as derived from it, crown.void_victim) is
        # reopened, unless a verdict folded after the void closes it again
        voided: dict[str, int] = {}
        for j in arch_jobs.values():
            if not j.get("role") and j.get("voided"):
                d = str(j["entry_digest"])
                voided[d] = max(voided.get(d, 0), int(j.get("voided_at") or 0))
        for j in arch_jobs.values():
            if j.get("role") or j.get("voided"):
                continue
            d, row = str(j["entry_digest"]), j.get("row") or {}
            if j["status"] == "refused":
                final[d] = "refused"
            elif j["status"] == "folded" and not row.get("inconclusive") and d in voided \
                    and int(j.get("folded_at") or 0) <= voided[d] and d not in crowned:
                pending.add(d)                # superseded by the void
            elif j["status"] == "folded" and not row.get("inconclusive"):
                if d in crowned:
                    final[d] = "crowned"
                elif j.get("stale") or row.get("passed"):
                    pending.add(d)            # not a verdict against the sitting king
                else:
                    final.setdefault(d, "judged")
        pending |= set(voided) - crowned
        out = []
        for d, why in sorted(final.items()):
            rec = self._entries.get(d)
            if rec is not None and rec["state"] in OPEN_STATES:
                self.close(d, why)
                out.append(d)
        for d in sorted(pending - set(final)):
            self.reopen(d)
        for d in sorted(ours - set(final)):
            self.reopen(d, reason="refused")
        return out

    def reopen(self, digest: str, *, reason: str = "judged") -> bool:
        """``closed`` (reason ``reason``) -> ``revealed``: an entry whose
        only folded verdicts are uncrowned passes (``judged``), or whose
        refusal was reopened as ours (``refused``, incident 2027-01-01)
        (:meth:`sync_from_ledger`). Anything else is left as it is. Returns
        whether it reopened."""
        with self._lock:
            rec = self._entries.get(digest)
            if (rec is None or rec["state"] != CLOSED or rec.get("closed_reason") != reason
                    or not rec.get("reveal_ts")):
                return False
            before = copy.deepcopy(self._entries)
            rec.update(state=REVEALED, closed_reason=None)
            self._commit(before)
        why = ("its refusal was ours (#1163 cache marker), re-judged" if reason == "refused"
               else "an uncrowned pass is not a final verdict")
        log.warning("laneb_arch_intake reopened %s (%s)", digest[:12], why)
        return True

    def revealed_entries(self, cache_dir) -> list:
        """The revealed, open entries as :class:`.service.ArchEntry`, fetched
        from the private vault into ``cache_dir/<digest>/`` (every file
        re-hashed against entry.json; a fetch failure skips the entry this
        settlement, logged)."""
        from .service import ArchEntry

        out = []
        for d, rec in sorted(self._entries.items()):
            if rec["state"] != REVEALED:
                continue
            try:
                path = fetch_entry(self.storage, rec["hotkey"], d, Path(cache_dir) / d)
                uid = self.reads.uid_of(rec["hotkey"])
            except Exception as e:  # noqa: BLE001
                log.warning("laneb_arch_intake fetch %s skipped (%s)", d[:12], type(e).__name__)
                continue
            if uid is None:
                continue
            out.append(ArchEntry(hotkey=rec["hotkey"], coldkey=str(rec["coldkey_at_ready"]),
                                 uid=int(uid), reveal_ts=int(rec["reveal_ts"]), entry_dir=path,
                                 entry_digest=d))
        return out


SUBMIT_PATH = "/v1/lane-b-arch/submit"
READY_PATH = "/v1/lane-b-arch/ready"
QUEUE_PATH = "/v1/lane-b-arch/queue"


class IntakeApp:
    """WSGI front for :class:`ArchIntake` (lane D's HTTP helpers and rate
    limiter reused). Headers as lane D: ``X-Miner-Hotkey``,
    ``X-Content-Digest``, ``X-Context-Length``, ``X-Timestamp``,
    ``X-Signature``; the body is ``entry.json`` (submit) or ``{}`` (ready)."""

    def __init__(self, intake: ArchIntake, *, per_ip_rpm: int = 60, per_hotkey_rpm: int = 20):
        from ..lane_d.service import RATE_LIMIT_MAX_KEYS, _RateLimiter

        self.intake = intake
        self.per_ip_rpm, self.per_hotkey_rpm = int(per_ip_rpm), int(per_hotkey_rpm)
        self._limiter = _RateLimiter(RATE_LIMIT_MAX_KEYS)

    def __call__(self, environ, start_response):
        from ..lane_d.service import _header, _read_body, _Refusal, _status_line, client_ip

        try:
            now = float(self.intake._now())
            if self._limiter.hit("ip", client_ip(environ), self.per_ip_rpm, now):
                raise Refusal(429, "rate_limited", "too many requests")
            path = str(environ.get("PATH_INFO", ""))
            method = str(environ.get("REQUEST_METHOD", "")).upper()
            if path == QUEUE_PATH and method == "GET":
                status, doc = 200, self.intake.queue_view()
            elif path in (SUBMIT_PATH, READY_PATH) and method == "POST":
                body = _read_body(environ)
                hk = _header(environ, "X-Miner-Hotkey")
                if self._limiter.hit("hotkey", hk, self.per_hotkey_rpm, now):
                    raise Refusal(429, "rate_limited", "too many requests for this hotkey")
                raw_ctx, raw_ts = _header(environ, "X-Context-Length"), _header(environ,
                                                                                "X-Timestamp")
                if not raw_ctx.isdigit() or not raw_ts.lstrip("-").isdigit():
                    raise Refusal(400, "bad_header", "X-Context-Length / X-Timestamp")
                kw = {"hotkey": hk, "digest": _header(environ, "X-Content-Digest"),
                      "context": int(raw_ctx), "timestamp": int(raw_ts),
                      "signature": _header(environ, "X-Signature"), "body": body}
                if path == SUBMIT_PATH:
                    status, doc = 201, self.intake.submit(
                        **kw, sealed_to=_header(environ, UPLOAD_HEADER))
                else:
                    status, doc = 200, self.intake.ready(**kw)
            else:
                raise Refusal(404, "not_found", "unknown route")
        except Refusal as r:
            status, doc = r.status, {"code": r.code, "message": r.message}
        except _Refusal as r:
            status, doc = r.status, {"code": r.code, "message": r.message}
        except Exception as e:  # noqa: BLE001 — a typed 500, never a traceback
            log.error("laneb_arch_intake_unavailable unhandled %s", type(e).__name__)
            status, doc = 500, {"code": "internal_error", "message": "internal error"}
        body = json.dumps(doc, sort_keys=True).encode("utf-8")
        start_response(_status_line(status), [("Content-Type", "application/json"),
                                              ("Content-Length", str(len(body))),
                                              ("Cache-Control", "no-store")])
        return [body]


class _HashSink:
    """A file writer that hashes and counts what passes through it."""

    def __init__(self, f) -> None:
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def write(self, b) -> int:
        self.h.update(b)
        self.n += len(b)
        return self.f.write(b)


REFUSED_SUFFIX = ".refused.json"


def fetch_entry(storage: LaneDStorage, hotkey: str, digest: str, dest) -> Path:
    """Download one entry from the private vault into ``dest`` (written
    atomically: a ``.part`` dir renamed on success). Every file is checked
    against entry.json's sha256 + size and entry.json against the digest.

    A sealed file (owner 2026-12-26) is decrypted on the way by the vault
    adapter with the box's entry key and its PLAINTEXT is hashed. A file
    that does not decrypt (bad tag, truncation, another key) raises
    ``IntakeError("decrypt_failed" | "wrong_entry_key")`` and leaves
    ``<dest>.refused.json`` so later settlements refuse it without
    downloading it again; a missing box key is ``entry_key_unavailable``
    (the operator's side: nothing is recorded, it is retried)."""
    dest = Path(dest)
    if (dest / ENTRY_FILE).is_file():
        return dest
    refused = dest.with_name(dest.name + REFUSED_SUFFIX)
    if refused.is_file():
        try:
            code = str(json.loads(refused.read_text(encoding="utf-8")).get("code"))
        except (OSError, ValueError, AttributeError):
            code = "decrypt_failed"
        raise IntakeError(code if code in MINER_FAULT_CODES else "decrypt_failed",
                          f"{digest[:12]} was refused at fetch")
    try:
        return _fetch_entry(storage, hotkey, digest, dest)
    except EntryCryptError as e:
        import shutil

        shutil.rmtree(dest.with_name(dest.name + ".part"), ignore_errors=True)
        if e.code in MINER_FAULT_CODES:
            refused.parent.mkdir(parents=True, exist_ok=True)
            refused.write_text(json.dumps({"code": e.code, "digest": digest}), encoding="utf-8")
            log.warning("laneb_arch_entry_refused %s hotkey=%s digest=%s", e.code, hotkey,
                        digest[:12])
        else:
            log.error("laneb_arch_entry_key_unavailable %s digest=%s", e.code, digest[:12])
        raise IntakeError(e.code, f"{digest[:12]}: {e.detail}") from None


def _fetch_entry(storage: LaneDStorage, hotkey: str, digest: str, dest: Path) -> Path:
    prefix = entry_prefix(hotkey, digest)
    raw = bytes(storage.get(prefix + ENTRY_FILE))
    m = json.loads(raw.decode("utf-8"))
    if hashlib.sha256(canonical(m)).hexdigest() != digest:
        raise IntakeError("digest_mismatch", "entry.json")
    part = dest.with_name(dest.name + ".part")
    if part.exists():
        import shutil

        shutil.rmtree(part)
    for rel, rec in m["files"].items():
        if ".." in PurePosixPath(rel).parts:
            raise IntakeError("bad_manifest", rel)
        out = part / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        # streamed to disk and hashed on the way (a weights file is ~2.5 GB:
        # never held in the box's memory)
        with open(out, "wb") as f:
            sink = _HashSink(f)
            if hasattr(storage, "get_to"):
                storage.get_to(prefix + rel, sink)       # decrypts a sealed file
            else:
                sink.write(bytes(storage.get(prefix + rel)))
        if sink.n != int(rec["bytes"]) or sink.h.hexdigest() != rec["sha256"]:
            raise IntakeError("digest_mismatch", rel)
    (part / ENTRY_FILE).write_bytes(canonical(m))
    part.replace(dest)
    return dest


__all__ = ["ArchIntake", "ArchReads", "IntakeApp", "COMMIT_PREFIX", "Refusal", "VAULT_PREFIX",
           "REFUSED_SUFFIX", "canonical_message", "commit_payload", "entry_prefix", "fetch_entry",
           "parse_commit_payload", "parse_entry_manifest"]
