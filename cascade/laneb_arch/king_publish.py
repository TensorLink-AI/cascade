"""Lane B (Track A, ``arch``) king publication (owner 2026-12-26: "We need
lane b kings public automatically on hippius with links via miner cli").

Every crowned lane B king, its miner code (``model/*.py``), ``config.json``,
``weights.safetensors`` and ``entry.json``, leaves the private vault
(``lane-b-arch/<hotkey>/<digest>/``) for a PUBLIC Hippius Hub repo and is
listed in a signed index, the lane D design (:mod:`cascade.lane_d.publish`)
with lane B's entry layout:

* **mirrors**: the lane D king mirrors (``[lane_d_ops] king_mirrors``,
  default the Hippius Hub only) that lane B can serve, :data:`LANE_B_MIRRORS`
  (the Hub and the R2 public mirror; the lane D HF dataset is lane D's own
  and is skipped). One public Hub model repo per king,
  ``{[storage] hub_namespace}/laneb-king-{hotkey8}-{digest12}``
  (:func:`hub_repo`), holding the entry's files at their entry paths, its
  ``entry.json`` and a ``README.md`` card. Mirror keys are
  ``lane-b-kings/<digest>/<file>``.
* **copy**: :func:`cascade.lane_d.publish.publish_king` with
  :data:`LAYOUT`: the entry is re-hashed against ``entry.json`` (and
  ``entry.json`` against the digest, the canonical-JSON sha256 of
  :func:`entry_digest`) as it streams to a spool directory on disk, sent to
  each mirror from there and read back and re-hashed chunk by chunk. A
  checkpoint is never held in memory; a disk with less free than the
  entry, one read-back and 1 GiB is refused before anything is fetched.
* **index**: ``champions/lane_b/index.json`` (:data:`INDEX_SCHEMA`) on the
  public manifest store, sr25519-signed by the main validator hotkey
  (``[manifest] validator_hotkey``, the lane D index signer), lists every
  crowned king (:data:`KING_FIELDS`) by crown block and names the sitting
  one (``sitting``: the digest in ``wins["arch"]``, ``null`` while the slot
  is vacant). A king the lineage rule vacated as derived from another
  miner's private entry (owner 2026-12-27) carries ``vacated``
  (:data:`OPTIONAL_KING_FIELDS`, the vacate reason): it stays listed for the
  record and is never offered as a public king (the lineage rule treats it
  as private to the entry it copied); a vacated king not yet published is
  never published. Beside it, ``champions/lane_b/<digest>/PROVENANCE.json``
  carries the index entry, the entry's file list (sha256 + bytes) and the
  public links.

Which kings: lane B's persisted state (``validator_state.db.lane_b.json``,
READ ONLY here): every ``arch`` win in ``LaneBState.history`` (every crown
is recorded there by the fold, :mod:`.crown`; bounded to the last 64 wins of
all lane B slots) plus the sitting ``wins["arch"]``. The crown block is the
win's ``merge_block`` (the settlement boundary that folded it). The index
only grows: a king evicted from the bounded history stays indexed.

Nothing here touches a signed settlement report, a receipt or
``champions/lane_d/``. Torch-free: stdlib, the lane D publication helpers
and the sr25519 verifier; the miner's ``cascade lane-b kings`` /
``pull-king`` (:mod:`cascade.miner.lane_b_kings`) import the index helpers.

Job: ``python -P -m cascade.laneb_arch.king_publish --state ... --index ...``
(idempotent; ``--dry-run`` writes nothing). Exit 0 done / nothing to do /
planned, 1 an input is invalid or a king failed (the kings that did publish
are indexed), 2 usage.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from ..lane_d.publish import (
    OCI_REPO_RE,
    EntryLayout,
    PublishError,
    _signature_hex,
    canonical_json,
    index_bytes,
)
from . import SLOT
from .artifact import CONFIG_FILE, ENTRY_FILE, MODEL_DIR, WEIGHTS_FILE, canonical
from .intake import entry_prefix

log = logging.getLogger("cascade.laneb_arch.king_publish")

EXIT_OK, EXIT_FAIL, EXIT_USAGE = 0, 1, 2

KINGS_PREFIX = "lane-b-kings"
INDEX_KEY = "champions/lane_b/index.json"
INDEX_SCHEMA = "lane-b-index/1"
CARDS_PREFIX = "champions/lane_b"
PROVENANCE_FILE = "PROVENANCE.json"
HUB_CARD_FILE = "README.md"
# Every index entry carries exactly these fields.
KING_FIELDS = ("digest", "hotkey", "uid", "crown_block", "round_id", "target_lcb",
               "bar_digest", "format", "context", "hub_repo")
# Index entry fields that may be present (owner 2026-12-27): ``vacated`` = why
# the king is NOT a public king (:data:`VACATED_DERIVED`).
OPTIONAL_KING_FIELDS = ("vacated",)
VACATED_DERIVED = "derived_from_private"   # crown.LINEAGE_VACATE
# The lane D king mirrors lane B serves (the HF dataset is lane D's own).
LANE_B_MIRRORS = ("hub", "r2")
HUB_ENDPOINT_DEFAULT = "https://hub.hippius.com"
MAX_ENTRY_BYTES = 1024 * 1024
MAX_CODE_DEPTH = 3

_HEX64 = re.compile(r"[0-9a-f]{64}")
_SIGNATURE_RE = re.compile(r"[0-9a-f]{128}")


def entry_digest(manifest) -> str:
    """A lane B entry digest: sha256 of the canonical ``entry.json``
    (:func:`cascade.laneb_arch.artifact.canonical`, the intake's rule)."""
    return hashlib.sha256(canonical(manifest)).hexdigest()


# Lane B's vault entry for the lane D spool / stream / read-back machinery.
LAYOUT = EntryLayout(vault_prefix=entry_prefix, manifest_object=ENTRY_FILE,
                     digest_of=entry_digest, size_field="bytes", kings_prefix=KINGS_PREFIX)


def mirror_prefix(digest: str) -> str:
    """``lane-b-kings/<digest>/``."""
    return LAYOUT.mirror_prefix(digest)


def hub_repo(namespace: str, hotkey: str, digest: str) -> str:
    """The public Hub repo of one lane B king,
    ``{namespace}/laneb-king-{hotkey8}-{digest12}`` (``hotkey8`` lowercased:
    an OCI repository name is lowercase; the digest makes it one repo per
    king even when a hotkey is crowned twice). ``ValueError`` when the
    result is not a valid repository name."""
    repo = f"{namespace}/laneb-king-{str(hotkey)[:8].lower()}-{str(digest)[:12]}"
    if not OCI_REPO_RE.match(repo):
        raise ValueError(f"{repo!r} is not a valid OCI repository name")
    return repo


def lane_b_mirror_names(king_mirrors) -> tuple[str, ...]:
    """The lane D king mirrors (``[lane_d_ops] king_mirrors``) lane B
    publishes to: those in :data:`LANE_B_MIRRORS`. ``ValueError`` when none
    is left."""
    names = tuple(n for n in king_mirrors if n in LANE_B_MIRRORS)
    if not names:
        raise ValueError(f"[lane_d_ops] king_mirrors {list(king_mirrors)} names no mirror lane "
                         f"B can publish to ({list(LANE_B_MIRRORS)})")
    return names


def entry_files(manifest) -> dict[str, dict]:
    """``{path: {"sha256", "bytes"}}`` of a lane B ``entry.json``, every path
    checked to be a lane B entry file (``config.json``, ``weights.safetensors``
    or ``model/**.py`` at most :data:`MAX_CODE_DEPTH` deep, no absolute, dot
    or ``..`` part). ``ValueError`` otherwise: a published or pulled entry
    can never write outside its folder."""
    files = manifest.get("files") if isinstance(manifest, Mapping) else None
    if not isinstance(files, Mapping) or not files:
        raise ValueError("entry.json lists no files")
    out: dict[str, dict] = {}
    for rel, rec in files.items():
        rel = str(rel)
        p = PurePosixPath(rel)
        if (not rel or "\\" in rel or p.is_absolute() or rel != p.as_posix()
                or any(x in ("", ".", "..") or x.startswith(".") for x in p.parts)):
            raise ValueError(f"entry.json lists an unsafe path {rel!r}")
        if rel not in (CONFIG_FILE, WEIGHTS_FILE) and (
                p.parts[0] != MODEL_DIR or p.suffix != ".py" or len(p.parts) > MAX_CODE_DEPTH):
            raise ValueError(f"entry.json lists {rel!r}, not a lane B entry file")
        if (not isinstance(rec, Mapping) or not isinstance(rec.get("sha256"), str)
                or not _HEX64.fullmatch(rec["sha256"]) or type(rec.get("bytes")) is not int
                or rec["bytes"] < 0):
            raise ValueError(f"entry.json: {rel!r} needs a sha256 and a byte count")
        out[rel] = {"sha256": rec["sha256"], "bytes": int(rec["bytes"])}
    for need in (CONFIG_FILE, WEIGHTS_FILE, f"{MODEL_DIR}/__init__.py"):
        if need not in out:
            raise ValueError(f"entry.json lacks {need}")
    return out


# ── which kings ──────────────────────────────────────────────────────────────


def crowned_kings(state) -> list[dict]:
    """Every crowned lane B ``arch`` king in ``state`` (a ``LaneBState``),
    oldest crown first: ``{digest, hotkey, uid, crown_block, round_id,
    target_lcb, bar_digest}`` from each ``arch`` win in the history plus the
    sitting win. A digest crowned more than once is listed at its first
    crown."""
    wins = [w for w in state.history if w.domain == SLOT]
    sitting = state.wins.get(SLOT)
    if sitting is not None:
        wins.append(sitting)
    out: dict[str, dict] = {}
    for w in sorted(wins, key=lambda w: (int(w.merge_block), str(w.round_id))):
        d = str(w.rebased_pointer or "")
        if not _HEX64.fullmatch(d) or d in out:
            continue
        out[d] = {"digest": d, "hotkey": str(w.hotkey), "uid": int(w.uid),
                  "crown_block": int(w.merge_block), "round_id": str(w.round_id),
                  "target_lcb": float(w.target_lcb), "bar_digest": str(w.king_pointer or "")}
    return list(out.values())


def vacated_kings(state) -> dict[str, str]:
    """``{digest: vacate reason}`` of the kings the lineage rule vacated as
    derived from private (the ledger's lineage vacate records)."""
    if getattr(state, "arch_jobs", None) is None:
        return {}
    from .jobs import Ledger

    return {d: VACATED_DERIVED for d in Ledger(state).lineage_vacated()}


def sitting_digest(state) -> str | None:
    """The digest of the sitting arch king, ``None`` while the slot is vacant."""
    w = state.wins.get(SLOT)
    d = str(getattr(w, "rebased_pointer", "") or "") if w is not None else ""
    return d if _HEX64.fullmatch(d) else None


def load_state(path):
    """The persisted lane B state (read only; a torn or empty file raises)."""
    from ..shared.lane_b import LaneBState

    return LaneBState.from_json(Path(path).read_text(encoding="utf-8"))


# ── the signed index ─────────────────────────────────────────────────────────


def _invalid(detail: str) -> PublishError:
    return PublishError("index_field_invalid", detail)


def check_king(king) -> dict:
    """A deep copy of one index entry, checked (every :data:`KING_FIELDS`
    field present and well formed, :data:`OPTIONAL_KING_FIELDS` well formed
    when present, nothing else)."""
    if not isinstance(king, Mapping):
        raise _invalid(f"a king entry is {type(king).__name__}")
    missing = [f for f in KING_FIELDS if f not in king]
    if missing:
        raise PublishError("index_field_missing", f"king entry lacks {missing}")
    extra = sorted(set(king) - set(KING_FIELDS) - set(OPTIONAL_KING_FIELDS))
    if extra:
        raise _invalid(f"king entry has unknown fields {extra}")
    e = copy.deepcopy(dict(king))
    if not isinstance(e["digest"], str) or not _HEX64.fullmatch(e["digest"]):
        raise _invalid(f"digest {e['digest']!r} is not 64 lowercase hex")
    if not isinstance(e["hotkey"], str) or not e["hotkey"] or "/" in e["hotkey"]:
        raise _invalid(f"hotkey {e['hotkey']!r}")
    for f in ("uid", "crown_block", "context"):
        if isinstance(e[f], bool) or not isinstance(e[f], int) or e[f] < 0:
            raise _invalid(f"{f} {e[f]!r} is not an int >= 0")
    lcb = e["target_lcb"]
    if isinstance(lcb, bool) or not isinstance(lcb, int | float) or not math.isfinite(lcb):
        raise _invalid(f"target_lcb {lcb!r} is not a finite number")
    for f in ("round_id", "format"):
        if not isinstance(e[f], str) or not e[f]:
            raise _invalid(f"{f} {e[f]!r}")
    if not isinstance(e["bar_digest"], str) or (e["bar_digest"]
                                                and not _HEX64.fullmatch(e["bar_digest"])):
        raise _invalid(f"bar_digest {e['bar_digest']!r}")
    if not isinstance(e["hub_repo"], str) or not OCI_REPO_RE.match(e["hub_repo"]):
        raise _invalid(f"hub_repo {e['hub_repo']!r}")
    if "vacated" in e and (not isinstance(e["vacated"], str)
                           or not re.fullmatch(r"[a-z_]{1,64}", e["vacated"])):
        raise _invalid(f"vacated {e['vacated']!r}")
    return e


def checked_kings(kings) -> list[dict]:
    if not isinstance(kings, list | tuple):
        raise _invalid("kings is not a list")
    out = [check_king(k) for k in kings]
    seen: set[str] = set()
    for k in out:
        if k["digest"] in seen:
            raise PublishError("index_duplicate_digest", f"{k['digest']} appears twice")
        seen.add(k["digest"])
    out.sort(key=lambda k: (k["crown_block"], k["digest"]))
    return out


def index_body(index: Mapping) -> bytes:
    """The signed bytes: the index without ``signature``."""
    return canonical_json({k: v for k, v in index.items() if k != "signature"})


def build_index(kings, signer, *, sitting: str | None) -> dict:
    """The signed ``champions/lane_b/index.json`` over ``kings``; ``sitting``
    must be one of them or ``None``. ``signer`` is a keypair or a wallet."""
    entries = checked_kings(kings)
    if sitting is not None and sitting not in {k["digest"] for k in entries}:
        raise _invalid(f"sitting king {sitting!r} is not an indexed king")
    key = getattr(signer, "hotkey", signer)
    index = {"schema": INDEX_SCHEMA, "kings": entries, "sitting": sitting,
             "signer": str(key.ss58_address)}
    index["signature"] = _signature_hex(key.sign(index_body(index)))
    return index


def verify_index(index, signer_ss58: str) -> bool:
    """True only for a well-formed lane B index signed by ``signer_ss58``.
    A verifier that cannot run raises ``SignatureVerifierUnavailable``."""
    if not isinstance(index, Mapping) or not isinstance(signer_ss58, str) or not signer_ss58:
        return False
    sig = index.get("signature")
    if (index.get("schema") != INDEX_SCHEMA or index.get("signer") != signer_ss58
            or not isinstance(sig, str) or not _SIGNATURE_RE.fullmatch(sig)
            or set(index) != {"schema", "kings", "sitting", "signer", "signature"}):
        return False
    try:
        kings = checked_kings(index.get("kings"))
        sitting = index.get("sitting")
        if sitting is not None and sitting not in {k["digest"] for k in kings}:
            return False
        body = index_body(index)
    except (TypeError, ValueError):
        return False
    from ..shared.sr25519 import verify_hotkey

    return verify_hotkey(signer_ss58, body, sig)


def king_entry(king: Mapping, manifest: Mapping, *, namespace: str) -> dict:
    """The index entry of one crowned king (:func:`crowned_kings` row) whose
    vault ``entry.json`` is ``manifest``."""
    if entry_digest(manifest) != king["digest"]:
        raise PublishError("vault_digest_mismatch",
                           f"entry.json does not hash to {king['digest']}")
    entry_files(manifest)
    return check_king({**{f: king[f] for f in ("digest", "hotkey", "uid", "crown_block",
                                               "round_id", "target_lcb", "bar_digest")},
                       "format": manifest.get("format"), "context": manifest.get("context"),
                       "hub_repo": hub_repo(namespace, king["hotkey"], king["digest"])})


# ── links and cards ──────────────────────────────────────────────────────────


def hub_url(repo: str, endpoint: str = HUB_ENDPOINT_DEFAULT) -> str:
    return f"{endpoint.rstrip('/')}/{repo}"


def hub_file_url(repo: str, name: str, endpoint: str = HUB_ENDPOINT_DEFAULT) -> str:
    """The anonymous download URL of one file (``huggingface_hub``'s
    ``resolve/main`` form, what ``hf_hub_download`` fetches)."""
    return f"{hub_url(repo, endpoint)}/resolve/main/{name}"


def store_base_url(storage) -> str:
    """The public manifest store's base URL (``[storage] s3_endpoint`` +
    ``manifest_bucket``)."""
    endpoint = str(getattr(storage, "s3_endpoint", "") or "https://s3.hippius.com")
    bucket = str(getattr(storage, "manifest_bucket", "") or "cascade-manifests")
    return f"{endpoint.rstrip('/')}/{bucket}"


def provenance_key(digest: str) -> str:
    mirror_prefix(digest)                               # validates the digest
    return f"{CARDS_PREFIX}/{digest}/{PROVENANCE_FILE}"


def links(king: Mapping, *, store_base: str, endpoint: str = HUB_ENDPOINT_DEFAULT) -> dict:
    """The public links of one index entry."""
    repo = str(king["hub_repo"])
    return {"hub": hub_url(repo, endpoint),
            "entry_json": hub_file_url(repo, ENTRY_FILE, endpoint),
            "weights": hub_file_url(repo, WEIGHTS_FILE, endpoint),
            "provenance": f"{store_base.rstrip('/')}/{provenance_key(str(king['digest']))}",
            "index": f"{store_base.rstrip('/')}/{INDEX_KEY}"}


def provenance(king: Mapping, manifest: Mapping, *, store_base: str,
               endpoint: str = HUB_ENDPOINT_DEFAULT) -> dict:
    """``champions/lane_b/<digest>/PROVENANCE.json``: the signed index entry,
    the entry's files and the public links."""
    return {"schema": "lane-b-king-provenance/1", "king": check_king(king),
            "files": entry_files(manifest), "mirror_path": mirror_prefix(str(king["digest"])),
            "links": links(king, store_base=store_base, endpoint=endpoint)}


def model_card(king: Mapping, manifest: Mapping) -> str:
    """The Hub repo's ``README.md``."""
    files = entry_files(manifest)
    lines = [
        f"# cascade lane B king `{king['digest'][:12]}`",
        "",
        "A crowned lane B (Model design, Track A) king of the cascade subnet: the miner's "
        "model code (`model/`), `config.json` and the trained `weights.safetensors`.",
        "",
        f"- Digest: `{king['digest']}`",
        f"- Hotkey: `{king['hotkey']}` (uid {king['uid']})",
        f"- Crown block: {king['crown_block']}",
        f"- Target LCB: {king['target_lcb']!r}",
        f"- Format: {king['format']}, context {king['context']}",
        "",
        "## Checking a copy",
        "",
        "The digest is the sha256 of the canonical `entry.json` (sorted keys, compact "
        "separators). A copy is genuine when its `entry.json` hashes to the digest above and "
        "every file hashes to the sha256 (and byte count) `entry.json` lists. "
        "`cascade lane-b pull-king --digest <digest>` checks all of it against the signed "
        f"index `{INDEX_KEY}`.",
        "",
        "The model code is miner-submitted: read it before you run it.",
        "",
        "## Files",
        "",
        *(f"- `{name}`: {meta['bytes']} bytes, sha256 `{meta['sha256']}`"
          for name, meta in sorted(files.items())),
        "",
    ]
    return "\n".join(lines)


# ── the live clients ─────────────────────────────────────────────────────────


def open_mirrors(cfg, king: Mapping, names, *, environ: Mapping[str, str] | None = None,
                 tmp_dir=None, hub_api=None, hub_read_api=None, r2_client=None) -> dict:
    """The mirror clients of ``names`` for one king (lazy: nothing is opened
    before a call). The Hub writer uses ``HIPPIUS_HF_TOKEN``, reads are
    anonymous; R2 uses ``BACKUP_S3_ACCESS_KEY`` / ``BACKUP_S3_SECRET_KEY``
    (:mod:`cascade.lane_d.mirrors`)."""
    from ..lane_d import mirrors as m

    env = os.environ if environ is None else environ
    out: dict = {}
    for name in names:
        if name == "hub":
            writer = hub_api if hub_api is not None else m._LazyApi(lambda: m._hub_api(env))
            reader = hub_read_api if hub_read_api is not None else (
                hub_api if hub_api is not None else m._LazyApi(lambda: m._hub_read_api(env)))
            out[name] = m.prefixed_repo_mirror(writer, repo_id=str(king["hub_repo"]),
                                               prefix=mirror_prefix(str(king["digest"])),
                                               tmp_dir=tmp_dir, read_api=reader)
        elif name == "r2":
            client = ((lambda: r2_client) if r2_client is not None
                      else m._lazy(lambda: m._r2_client(cfg.storage, env)))
            out[name] = m.S3Mirror(client, bucket=m.r2_bucket(cfg.storage))
        else:
            raise ValueError(f"lane B has no {name!r} king mirror")
    return out


# ── the job ──────────────────────────────────────────────────────────────────


class JobError(Exception):
    """An input is unreadable or invalid: exit 1."""


def _read_index(path: Path, signer_ss58: str) -> dict | None:
    if not path.exists():
        return None
    try:
        index = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise JobError(f"{path} is unreadable ({type(e).__name__})") from None
    if not verify_index(index, signer_ss58):
        raise JobError(f"{path} does not verify under {signer_ss58}; the job never re-signs "
                       "over an index it cannot verify")
    return index


def _fs_store(root):
    from ..lane_d.storage import FilesystemStorage

    return FilesystemStorage(root)


def _fs_mirrors(specs: list[str], names) -> dict:
    out = {}
    for spec in specs:
        name, sep, root = spec.partition("=")
        if not sep or name not in LANE_B_MIRRORS or not root:
            raise JobError(f"--mirror {spec!r}: want NAME=DIR, NAME one of {LANE_B_MIRRORS}")
        if name in names:
            out[name] = _fs_store(root)
    return out


def _read_manifest(vault, king: Mapping) -> dict:
    prefix = entry_prefix(king["hotkey"], king["digest"])
    try:
        raw = bytes(vault.get(prefix + ENTRY_FILE))
    except KeyError:
        raise PublishError("vault_digest_mismatch", f"no {prefix}{ENTRY_FILE}") from None
    if len(raw) > MAX_ENTRY_BYTES:
        raise PublishError("vault_digest_mismatch", f"{prefix}{ENTRY_FILE} is oversize")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise PublishError("vault_digest_mismatch", f"{prefix}{ENTRY_FILE} is not JSON") from None


def _signer(args):
    from ..shared.chain import open_wallet

    wallet = open_wallet(args.wallet_name, args.wallet_hotkey, args.wallet_path)
    key = getattr(wallet, "hotkey", wallet)
    if str(key.ss58_address) != args.signer_ss58:
        raise JobError(f"the wallet hotkey {key.ss58_address} is not the pinned index signer "
                       f"{args.signer_ss58}; nothing written")
    return wallet


def plan(args) -> tuple[dict | None, list[dict], str | None, dict[str, str]]:
    """``(local index, kings to publish, sitting digest, {vacated king:
    reason}``). A vacated king not yet indexed is never published. Read
    only."""
    index = _read_index(Path(args.index), args.signer_ss58)
    have = {k["digest"]: k for k in (index or {}).get("kings") or ()}
    try:
        state = load_state(args.state)
    except (OSError, UnicodeDecodeError, ValueError, TypeError) as e:
        raise JobError(f"lane B state {args.state} is unreadable ({type(e).__name__}: {e})") \
            from None
    vacated = vacated_kings(state)
    todo = []
    for king in crowned_kings(state):
        old = have.get(king["digest"])
        if old is None:
            if king["digest"] not in vacated:
                todo.append(king)
        elif old["crown_block"] != king["crown_block"]:
            raise JobError(f"king {king['digest'][:16]} is indexed at crown block "
                           f"{old['crown_block']}, the lane B state says {king['crown_block']}")
    return index, todo, sitting_digest(state), vacated


def king_publish(args) -> tuple[int, dict]:
    """The job: ``(exit code, JSON summary)``."""
    index, todo, sitting, vacated = plan(args)
    indexed = [k["digest"] for k in (index or {}).get("kings") or ()]
    # indexed kings vacated since they were indexed: marked (never unmarked)
    marks = sorted(k["digest"] for k in (index or {}).get("kings") or ()
                   if k["digest"] in vacated and k.get("vacated") != vacated[k["digest"]])
    out = {"job": "laneb-king-publish", "indexed": len(indexed), "sitting": sitting,
           "planned": [{k: v for k, v in king.items() if k in ("digest", "hotkey", "uid",
                                                                "crown_block")}
                       for king in todo],
           "vacated": marks}
    known = set(indexed) | {k["digest"] for k in todo}
    want_sitting = sitting if sitting in known else None
    resign = index is not None and (index.get("sitting") != want_sitting or bool(marks))
    if not todo and not resign:
        log.info("laneb_king_publish_current every crowned lane B king is in %s (%d kings)",
                 args.index, len(indexed))
        return EXIT_OK, {**out, "action": "current"}
    if args.dry_run:
        log.info("laneb_king_publish_planned would publish %d king(s) %s; sitting %s; "
                 "vacated %s", len(todo), [k["digest"][:16] for k in todo],
                 (sitting or "none")[:16], [d[:16] for d in marks])
        return EXIT_OK, {**out, "action": "planned"}

    from ..lane_d.publish import publish_king

    cfg = None
    if args.chain_toml is not None:
        from ..shared.config import load_chain_config

        cfg = load_chain_config(args.chain_toml)
    fs = bool(args.vault_dir and args.mirror and args.index_store_dir)
    if cfg is None and not fs:
        raise JobError("live publication needs --chain-toml (the [storage] names)")
    if cfg is not None:
        from ..shared.config.lane_d_ops import lane_d_ops_config

        try:
            names = lane_b_mirror_names(lane_d_ops_config(cfg).king_mirrors)
        except ValueError as e:
            raise JobError(str(e)) from None
    else:
        names = ("hub",)
    namespace = str(getattr(getattr(cfg, "storage", None), "hub_namespace", "") or "cascade")
    if args.vault_dir:
        vault = _fs_store(args.vault_dir)
    else:
        from ..lane_d.mirrors import open_live_vault

        vault = open_live_vault(cfg)
    store = _fs_store(args.index_store_dir) if args.index_store_dir else None
    if store is None:
        from ..lane_d.mirrors import open_index_store

        store = open_index_store(cfg)
    store_base = (store_base_url(cfg.storage) if cfg is not None
                  else f"file://{Path(args.index_store_dir).resolve()}")
    signer = _signer(args)
    spool = Path(args.spool_dir) if args.spool_dir is not None else Path(args.index).parent
    spool.mkdir(parents=True, exist_ok=True)

    def alert(doc: dict) -> None:
        log.error("laneb_king_publish_failed mirror alert %s", json.dumps(doc, sort_keys=True))

    published, failed, cards = [], [], []
    for king in todo:
        try:
            manifest = _read_manifest(vault, king)
            entry = king_entry(king, manifest, namespace=namespace)
            if args.mirror:
                mirrors = _fs_mirrors(args.mirror, names)
            else:
                mirrors = open_mirrors(cfg, entry, names, tmp_dir=spool)
            res = publish_king(hotkey=entry["hotkey"], digest=entry["digest"], vault=vault,
                               mirrors=mirrors, alert=alert, spool_dir=spool,
                               king_mirrors=names, layout=LAYOUT)
            if "hub" in mirrors:
                mirrors["hub"].put(mirror_prefix(entry["digest"]) + HUB_CARD_FILE,
                                   model_card(entry, manifest).encode("utf-8"))
        except (PublishError, ValueError, OSError) as e:
            log.error("laneb_king_publish_failed king %s: %s", king["digest"][:16], e)
            failed.append({"digest": king["digest"], "reason": str(e)})
            continue
        published.append({**res, "hub_repo": entry["hub_repo"]})
        cards.append((entry, manifest))
    kings = [{**k, "vacated": vacated[k["digest"]]} if k["digest"] in vacated else k
             for k in (*(index or {}).get("kings", ()), *(e for e, _ in cards))]
    have = {k["digest"] for k in kings}
    new_sitting = sitting if sitting in have else None
    if cards or (index is not None and (index.get("sitting") != new_sitting or marks)):
        for entry, manifest in cards:
            store.put(provenance_key(entry["digest"]),
                      index_bytes(provenance(entry, manifest, store_base=store_base)))
        new_index = build_index(kings, signer, sitting=new_sitting)
        if not verify_index(new_index, args.signer_ss58):
            raise JobError(f"the re-signed index does not verify under {args.signer_ss58}")
        store.put(INDEX_KEY, index_bytes(new_index))
        from ..shared.atomic import write_text_atomic

        write_text_atomic(Path(args.index), index_bytes(new_index).decode("utf-8"))
        log.warning("laneb_king_published %d king(s) on %s; index re-signed with %d king(s), "
                    "sitting %s, newly vacated %s", len(cards), list(names),
                    len(new_index["kings"]), (new_sitting or "none")[:16],
                    [d[:16] for d in marks])
    out = {**out, "action": "published", "published": published, "failed": failed}
    if failed:
        log.error("laneb_king_publish_failed %d of %d king(s) not published: %s", len(failed),
                  len(todo), [f["digest"][:16] for f in failed])
        return EXIT_FAIL, out
    return EXIT_OK, out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -P -m cascade.laneb_arch.king_publish",
        description="Publish every crowned lane B king (code + weights) to the public Hippius "
                    "Hub and re-sign champions/lane_b/index.json. Idempotent.")
    p.add_argument("--state", type=Path, required=True,
                   help="the validator's lane B state (validator_state.db.lane_b.json; read only)")
    p.add_argument("--index", type=Path, required=True,
                   help="the local copy of champions/lane_b/index.json (written after a publish)")
    p.add_argument("--signer-ss58", required=True,
                   help="the pinned index signer ([manifest] validator_hotkey)")
    p.add_argument("--chain-toml", type=Path, default=None,
                   help="the deployed chain.toml ([storage] names, [lane_d_ops] vault_bucket "
                        "and king_mirrors)")
    p.add_argument("--spool-dir", type=Path, default=None,
                   help="existing directory the king is spooled under while it is copied "
                        "(default: the directory of --index); needs the entry's size, one "
                        "read-back and 1 GiB free")
    p.add_argument("--vault-dir", type=Path, default=None,
                   help="filesystem vault (testnet / tests); default the live vault")
    p.add_argument("--mirror", action="append", default=[],
                   help="NAME=DIR filesystem mirror (testnet / tests); default the live mirrors")
    p.add_argument("--index-store-dir", type=Path, default=None,
                   help="filesystem public store (testnet / tests); default the manifest store")
    p.add_argument("--wallet-name", default=None)
    p.add_argument("--wallet-hotkey", default=None)
    p.add_argument("--wallet-path", default=None)
    p.add_argument("--dry-run", action="store_true", help="print the plan; write nothing")
    p.add_argument("--log-file", type=Path, default=None,
                   help="append log lines here (default stderr / the journal)")
    return p


def _configure_logging(log_file: Path | None) -> None:
    handler: logging.Handler = (logging.FileHandler(log_file) if log_file
                                else logging.StreamHandler(sys.stderr))
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.handlers[:] = [handler]
    log.setLevel(logging.INFO)
    log.propagate = False


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    _configure_logging(args.log_file)
    try:
        code, out = king_publish(args)
    except Exception as e:  # noqa: BLE001 — JobError, a wallet or signing error: exit 1
        log.error("laneb_king_publish_failed %s; the index is unchanged", e)
        print(json.dumps({"job": "laneb-king-publish", "action": "failed", "reason": str(e)},
                         sort_keys=True))
        return EXIT_FAIL
    print(json.dumps(out, sort_keys=True, default=str))
    return code


__all__ = ["CARDS_PREFIX", "HUB_CARD_FILE", "INDEX_KEY", "INDEX_SCHEMA", "KINGS_PREFIX",
           "KING_FIELDS", "LANE_B_MIRRORS", "LAYOUT", "OPTIONAL_KING_FIELDS", "PROVENANCE_FILE",
           "VACATED_DERIVED", "build_index",
           "check_king", "checked_kings", "crowned_kings", "entry_digest", "entry_files",
           "hub_file_url", "hub_repo", "hub_url", "king_entry", "king_publish",
           "lane_b_mirror_names", "links", "main", "mirror_prefix", "model_card",
           "open_mirrors", "provenance", "provenance_key", "sitting_digest", "store_base_url",
           "vacated_kings", "verify_index"]


if __name__ == "__main__":
    sys.exit(main())
