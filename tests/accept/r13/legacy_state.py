"""The first-seen state transfer BEFORE the segmented layout, verbatim.

``state_pull`` / ``state_push`` exactly as they were on main at 2549660f
(cascade/laned/elastic.py, the single-object ``records.jsonl`` / ``roots.jsonl``
/ ``quarantine.jsonl`` + ``HEAD.json`` layout). Only the relative imports are
made absolute. The segment tests use it as the OLD path for the equivalence
proof and as the older release a rollback goes back to. Never edit the code
below; it is the reference.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path

from cascade.laned.elastic import STATE_SUBDIR, ElasticError

# quarantine.jsonl (W6fs unreadable partitions) is newer than the first HEADs:
# a HEAD that does not name it restores it as empty (append-only from there).
FIRST_SEEN_FILES = ("records.jsonl", "roots.jsonl", "quarantine.jsonl")
PULLED_MARK = ".elastic_pulled.json"


def _state_key(prefix: str, *parts: str) -> str:
    return "/".join([prefix.strip("/"), STATE_SUBDIR, *parts])


def _head(store, prefix: str) -> dict | None:
    from cascade.pool.pool_d_publish import _get_json

    return _get_json(store, _state_key(prefix, "first_seen", "HEAD.json"))


PULLED_SCHEMA = "laned_elastic_pulled/2"
_EMPTY_SHA = hashlib.sha256(b"").hexdigest()
_SCAN_CHUNK = 1 << 20


def _scan(path: Path, prefix_len: int = 0) -> tuple[str | None, str, int]:
    """One streaming pass over ``path`` (a missing file reads as empty):
    ``(sha256 of its first prefix_len bytes or None when shorter, sha256 of
    the whole file, size)``. Never holds more than one chunk."""
    h = hashlib.sha256()
    n = 0
    pre = _EMPTY_SHA if prefix_len <= 0 else None
    if path.is_file():
        with open(path, "rb") as f:
            while True:
                want = _SCAN_CHUNK
                if pre is None:
                    want = min(want, prefix_len - n)
                chunk = f.read(want)
                if not chunk:
                    break
                h.update(chunk)
                n += len(chunk)
                if pre is None and n == prefix_len:
                    pre = h.copy().hexdigest()
    return pre, h.hexdigest(), n


def _head_sizes(head: Mapping | None) -> Mapping:
    sizes = (head or {}).get("sizes")
    return sizes if isinstance(sizes, Mapping) else {}


def _read_mark(mark: Path) -> tuple[dict | None, dict]:
    """The HEAD ``state-pull`` saw and the byte sizes it restored. A mark
    written before ``PULLED_SCHEMA`` is the bare HEAD (sizes unknown)."""
    doc = json.loads(mark.read_text(encoding="utf-8"))
    if isinstance(doc, dict) and doc.get("schema") == PULLED_SCHEMA:
        sizes = doc.get("sizes")
        return (doc.get("head") or None), (dict(sizes) if isinstance(sizes, Mapping) else {})
    return (doc or None), {}


def _object_size_or_none(store, key: str) -> int | None:
    from cascade.shared.hippius import ObjectNotFound

    try:
        return int(store.object_size(key))
    except ObjectNotFound:
        return None


def state_pull(store, *, prefix: str, log_dir: Path, prior_root: Path) -> dict:
    """Restore the first-seen log and every indexed snapshot's metadata.

    Each log file streams to a temp file next to it, is checked against the
    sha256 (and, when HEAD records it, the size) in ``HEAD.json``, is checked
    to extend any local copy (append-only), and only then replaces it. A
    local copy already equal to HEAD (a warm builder) is kept as is."""
    from cascade.shared.hippius import ObjectNotFound

    log_dir.mkdir(parents=True, exist_ok=True)
    head = _head(store, prefix)
    hsizes = _head_sizes(head)
    sizes: dict[str, int] = {}
    restored: list[str] = []
    kept: list[str] = []
    for name in FIRST_SEEN_FILES:
        local = log_dir / name
        key = _state_key(prefix, "first_seen", name)
        named = head is not None and name in head
        local_sha = local_size = local_pre = None
        hsize = hsizes.get(name) if named else None
        if local.is_file():
            local_pre, local_sha, local_size = _scan(local, int(hsize or 0))
        if (named and local_sha == head.get(name)
                and hsizes.get(name, local_size) == local_size
                and _object_size_or_none(store, key) == local_size):
            sizes[name] = int(local_size)
            kept.append(name)
            continue
        # A warm builder whose last build failed between `first_seen record`
        # and state-push holds a log AHEAD of HEAD (HEAD is its byte prefix):
        # keep it, the next state-push uploads the extension (state-pull now
        # runs before every build, 2026-11-27).
        if (hsize is not None and local_size is not None and local_size > int(hsize)
                and local_pre == head.get(name)
                and _object_size_or_none(store, key) == int(hsize)):
            sizes[name] = int(hsize)
            kept.append(name)
            continue
        tmp = log_dir / f".{name}.pull.tmp"
        try:
            try:
                got = store.get_file_sha(key, tmp)
            except ObjectNotFound:
                if named:
                    raise ElasticError("state_conflict",
                                       f"HEAD names {name} but it is missing") from None
                tmp.write_bytes(b"")
                got = {"sha256": _EMPTY_SHA, "size": 0}
            if head is not None and not named:
                # A HEAD older than this file: only an empty copy is consistent.
                if got["size"]:
                    raise ElasticError("state_conflict", f"{name} is in the bucket but "
                                                         f"HEAD.json does not name it")
            elif named and (got["sha256"] != head.get(name)
                            or hsizes.get(name, got["size"]) != got["size"]):
                raise ElasticError("state_conflict", f"{name} does not match HEAD.json")
            if local_size is not None:
                pre, _, _ = _scan(tmp, local_size)
                if pre != local_sha:
                    raise ElasticError("state_conflict", f"local {name} is not a prefix of "
                                                         f"the bucket copy (append-only)")
            os.replace(tmp, local)
        finally:
            tmp.unlink(missing_ok=True)
        sizes[name] = int(got["size"])
        restored.append(name)
    (log_dir / PULLED_MARK).write_text(
        json.dumps({"schema": PULLED_SCHEMA, "head": head, "sizes": sizes}, sort_keys=True),
        encoding="utf-8")
    from cascade.pool.pool_d_publish import _get_json, _index_key

    index = _get_json(store, _index_key(prefix)) or {"snapshots": []}
    got = []
    for ent in index.get("snapshots") or []:
        snap = str(ent["snapshot"])
        d = prior_root / snap
        dest = d / "metadata.json"
        if dest.is_file():          # a snapshot name never changes bytes (W6d)
            got.append(snap)
            continue
        try:
            data = store.get_bytes(_state_key(prefix, "prior", snap, "metadata.json"))
        except ObjectNotFound:
            continue
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / ".metadata.json.pull.tmp"
        tmp.write_bytes(data)
        os.replace(tmp, dest)       # never a torn file that a later pull would keep
        got.append(snap)
    return {"head": head, "prior": got, "restored": restored, "kept": kept}


def _bucket_copy(store, *, key: str, name: str, head: Mapping | None, pulled: Mapping,
                 log_dir: Path) -> tuple[str, int]:
    """``(sha256, size)`` of the bucket copy ``state-push`` must extend.

    Named in HEAD: HEAD's sha256 (``state-pull`` verified the bytes against
    it) and the size it restored (else HEAD's, else ``HeadObject``) -- no
    download. Not named (no HEAD yet, or a file newer than HEAD): an absent or
    empty object is empty; anything else streams down once to hash it."""
    from cascade.shared.hippius import ObjectNotFound

    if head is not None and name in head:
        size = pulled.get(name, _head_sizes(head).get(name))
        if size is None:
            size = _object_size_or_none(store, key)
            if size is None:
                raise ElasticError("state_conflict", f"HEAD names {name} but it is missing")
        return str(head[name]), int(size)
    size = _object_size_or_none(store, key)
    if not size:
        return _EMPTY_SHA, 0
    tmp = log_dir / f".{name}.remote.tmp"
    try:
        try:
            got = store.get_file_sha(key, tmp)
        except ObjectNotFound:
            return _EMPTY_SHA, 0
        return str(got["sha256"]), int(got["size"])
    finally:
        tmp.unlink(missing_ok=True)


def state_push(store, *, prefix: str, log_dir: Path, pool_d: Path | None) -> dict:
    """Upload the grown first-seen log (append-only, compare-and-swap on HEAD)
    and the new snapshot's metadata.json.

    Streaming throughout (the log is 20 GB and growing): one local pass per
    file proves the bucket copy is a byte prefix (its sha256 from HEAD against
    the sha256 of the local file's first ``size`` bytes) and hashes the whole
    file; the upload goes through the store's ``put_file_sha`` (multipart above
    one part) and must report the same sha256 and size, and the stored object
    must have that size. A file whose sha256 and size equal the bucket copy's
    is not re-uploaded. ``HEAD.json`` keeps ``{name: sha256}`` and gains
    ``sizes`` ({name: bytes}); it is written last, so a failed push leaves the
    previous HEAD and the next push retries."""
    mark = log_dir / PULLED_MARK
    if not mark.is_file():
        raise ElasticError("state_conflict", "state-pull never ran on this builder")
    seen, pulled = _read_mark(mark)
    head = _head(store, prefix)
    if (head or None) != seen:
        raise ElasticError("state_conflict", "the bucket HEAD moved since state-pull "
                                             "(another builder?)")
    plan = []
    for name in FIRST_SEEN_FILES:
        key = _state_key(prefix, "first_seen", name)
        path = log_dir / name
        prev_sha, prev_size = _bucket_copy(store, key=key, name=name, head=head,
                                           pulled=pulled, log_dir=log_dir)
        pre, sha, size = _scan(path, prev_size)
        if pre != prev_sha:
            raise ElasticError("state_conflict", f"{name}: the bucket copy is not a prefix "
                                                 f"of the local log (append-only)")
        plan.append((name, key, path, sha, size, sha == prev_sha and size == prev_size))
    uploaded, skipped = [], []
    new_head: dict = {}
    sizes: dict[str, int] = {}
    for name, key, path, sha, size, same in plan:
        new_head[name], sizes[name] = sha, size
        if same and _object_size_or_none(store, key) == size:
            skipped.append(name)
            continue
        if path.is_file():
            got = store.put_file_sha(key, path)
        else:
            store.put_bytes(key, b"")
            got = {"sha256": _EMPTY_SHA, "size": 0}
        if got["sha256"] != sha or int(got["size"]) != size:
            raise ElasticError("state_conflict", f"{name} changed during state-push "
                                                 f"(scanned {size} bytes, uploaded "
                                                 f"{got['size']})")
        stored = _object_size_or_none(store, key)
        if stored != size:
            raise ElasticError("state_conflict", f"{name}: the bucket holds {stored} bytes "
                                                 f"after uploading {size}")
        uploaded.append(name)
    new_head["sizes"] = sizes
    out = {"head": new_head, "uploaded": uploaded, "skipped": skipped}
    if pool_d is not None:
        meta = json.loads((pool_d / "metadata.json").read_text(encoding="utf-8"))
        snap = str(meta["snapshot"])
        store.put_bytes(_state_key(prefix, "prior", snap, "metadata.json"),
                        (pool_d / "metadata.json").read_bytes())
        out["prior"] = snap
    store.put_bytes(_state_key(prefix, "first_seen", "HEAD.json"),
                    json.dumps(new_head, sort_keys=True).encode())
    mark.write_text(json.dumps({"schema": PULLED_SCHEMA, "head": new_head, "sizes": sizes},
                               sort_keys=True), encoding="utf-8")
    return out
