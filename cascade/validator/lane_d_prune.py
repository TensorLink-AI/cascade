"""The lost entries' frozen-set prune (owner 2027-01-01; default OFF).

``lane_d_state.json`` reached ~180 MB, 169 MB of it ``entries[*].frozen_set``
(the W5b window set: ``window_ids``, ``embargo_ids`` and the ``sources``
map, 2-4 MB each), and 66 of its 76 entries are ``lost`` yet kept their
sets. The state is parsed several times per lane D step (the step's
``box_budget_exceeded``) and grows 2-4 MB per lost challenger.

A ``lost`` entry is never judged again: only an OPEN entry (``pending`` /
``hold``) has its set advanced (``lane_d._advance_member``) or intersected
(``lane_d._cohort_set``), and nothing moves ``lost`` back to an open status.
Its set is therefore dead weight. From ``[lane_d] state_prune_from_block``
on, every settlement (:func:`prune_lost_frozen_sets`, called once, just
before the posterior is saved):

1. writes each lost entry's set to the content-addressed archive beside the
   state, ``<state dir>/<state stem>_frozen_sets/<sha256>.json``, whose bytes
   are exactly :func:`frozen_set_bytes` (the canonical JSON the state itself
   uses) and whose name is their sha256 (written atomically and fsynced, and
   re-read, before the state that drops the set is written);
2. sets the entry's ``frozen_set`` to ``None`` (what every reader already
   handles: a new entry carries ``None``) and records the commitment
   ``frozen_set_sha256`` (that sha256) on the entry.

What the satellites see. No released checker (09f19baa, 890fe6d1, 0445a442)
reads a frozen set, and none recomputes a lane D state digest: a satellite
is given the signed report and the receipt record only
(``audit.main.fetch_lane_d_record``); it checks ``report_sha256`` against the
report body and re-derives the report. The optional state snapshot check
(``audit.lane_d_chain.check_state``, never fed by a satellite) compares only
``status`` / ``reason`` per entry. The report carries no frozen set (its
``entries`` rows are the entry's metadata, status and reason), so a pruned
settlement signs the same report fields; only the state digests change,
and they stay a consistent chain (each prior is the previous posterior).

The replay guarantee (:func:`hydrate`): the archive restores every pruned
set byte for byte, verified against the commitment, so a pruned state
re-hydrates to exactly the state the unarmed code writes at that settlement
(the entry records are equal; only the digest-chain fields that bind a
pruned prior, ``last_report.prior_state_sha256`` and the report's
``extensions.prior_state_sha256``, name the pruned chain).

Off (``state_prune_from_block = 0``, shipped): never imported by the
settlement, nothing written, the state byte-identical. Light imports only.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

from ..shared.atomic import write_text_atomic

# Statuses whose set is pruned: a judged loss (``lost_duel``, a folded
# ``gate_regression``) is final. Only what the owner approved.
PRUNE_STATUSES = ("lost",)
COMMIT_KEY = "frozen_set_sha256"
ARCHIVE_SUFFIX = "_frozen_sets"
_HEX = frozenset("0123456789abcdef")
log = logging.getLogger("cascade.validator.lane_d_prune")


class LaneDPruneError(ValueError):
    """An archive write, read or verification that failed (nothing pruned)."""


def prune_active(cfg, boundary: int) -> bool:
    """Does the settlement at ``boundary`` prune (``0 < from <= boundary``)?"""
    fb = int(getattr(cfg, "state_prune_from_block", 0) or 0)
    return fb > 0 and int(boundary) >= fb


def archive_dir(state_path) -> Path:
    """``<state dir>/<state stem>_frozen_sets`` (next to the state and its
    ``_reports`` directory, so it is snapshotted with them)."""
    p = Path(state_path)
    return p.parent / f"{p.stem}{ARCHIVE_SUFFIX}"


def frozen_set_bytes(frozen_set: dict) -> bytes:
    """The set's canonical JSON (the state file's own serialisation)."""
    from .lane_d_report import canonical_json

    return canonical_json(frozen_set)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_hex64(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and set(v) <= _HEX


def archive_path(state_path, sha: str) -> Path:
    if not _is_hex64(sha):
        raise LaneDPruneError(f"frozen-set commitment {sha!r} is not 64 lower-case hex")
    return archive_dir(state_path) / f"{sha}.json"


def prunable(state: dict) -> list[str]:
    """The digests whose set :func:`prune_lost_frozen_sets` would move, sorted."""
    return sorted(dg for dg, rec in (state.get("entries") or {}).items()
                  if isinstance(rec, dict) and rec.get("status") in PRUNE_STATUSES
                  and isinstance(rec.get("frozen_set"), dict))


def _write_archived(state_path, sha: str, data: bytes) -> None:
    """Content-addressed, idempotent: an existing file whose bytes hash to
    ``sha`` is kept; anything else there is replaced atomically. The bytes
    are re-read and checked before the caller drops the set."""
    path = archive_path(state_path, sha)
    try:
        ok = path.is_file() and _sha256(path.read_bytes()) == sha
    except OSError:
        ok = False
    if not ok:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, data.decode("ascii"))
    try:
        got = _sha256(path.read_bytes())
    except OSError as e:
        raise LaneDPruneError(f"{path}: the archived frozen set cannot be re-read ({e})") from e
    if got != sha:
        raise LaneDPruneError(f"{path}: the archived frozen set hashes to {got}, not {sha}")


def prune_lost_frozen_sets(state: dict, state_path, *, boundary: int | None = None
                           ) -> dict[str, str]:
    """Move every lost entry's ``frozen_set`` to the archive (see the module
    docstring): all archive files are written and verified first, then the
    entries are changed, so a failure leaves ``state`` untouched (a
    :class:`LaneDPruneError`; the settlement writes nothing). Returns
    ``{digest: sha256}`` of the entries pruned now. An entry already pruned
    (``frozen_set`` ``None``) is not touched. Deterministic: the same state
    gives the same posterior (a crash recovery re-derives it)."""
    todo = []
    for dg in prunable(state):
        data = frozen_set_bytes(state["entries"][dg]["frozen_set"])
        sha = _sha256(data)
        _write_archived(state_path, sha, data)
        del data
        todo.append((dg, sha))
    for dg, sha in todo:
        rec = state["entries"][dg]
        rec["frozen_set"] = None
        rec[COMMIT_KEY] = sha
    if todo:
        log.info("lane_d_state_prune settlement %s: %d lost entry frozen set(s) archived "
                 "under %s", boundary, len(todo), archive_dir(state_path))
    return dict(todo)


def load_archived(state_path, sha: str) -> dict:
    """The archived set committed to by ``sha``: its bytes must hash to it
    and be the canonical serialisation of a JSON object."""
    from .lane_d_state import _parse_object

    path = archive_path(state_path, sha)
    try:
        data = path.read_bytes()
    except OSError as e:
        raise LaneDPruneError(f"{path}: the archived frozen set is unreadable ({e})") from e
    if _sha256(data) != sha:
        raise LaneDPruneError(f"{path}: the archived frozen set does not hash to {sha}")
    try:
        obj = _parse_object(data, path)
    except ValueError as e:
        raise LaneDPruneError(f"{path}: {e}") from e
    if frozen_set_bytes(obj) != data:
        raise LaneDPruneError(f"{path}: the archived frozen set is not canonical")
    return obj


def pruned(state: dict) -> dict[str, str]:
    """``{digest: commitment}`` of every pruned entry in ``state``."""
    return {dg: rec[COMMIT_KEY] for dg, rec in sorted((state.get("entries") or {}).items())
            if isinstance(rec, dict) and COMMIT_KEY in rec}


def verify_archive(state: dict, state_path) -> list[str]:
    """Problems (empty: none): a pruned entry that still holds a set, or
    whose commitment has no readable archive file hashing to it."""
    out = []
    for dg, sha in pruned(state).items():
        if state["entries"][dg].get("frozen_set") is not None:
            out.append(f"{dg}: pruned but still holds a frozen set")
        try:
            load_archived(state_path, sha)
        except LaneDPruneError as e:
            out.append(f"{dg}: {e}")
    return out


def hydrate(state: dict, state_path) -> dict:
    """A copy of ``state`` with every pruned set restored from the archive
    and the commitment dropped: the entry records the unarmed code holds
    (the replay view). ``state`` is not changed."""
    out = copy.deepcopy(state)
    for dg, sha in pruned(state).items():
        rec = out["entries"][dg]
        rec["frozen_set"] = load_archived(state_path, sha)
        del rec[COMMIT_KEY]
    return out


# ── operator CLI (read-only toward the state) ───────────────────────────────


def _load(path: Path) -> dict:
    from .lane_d_state import load_state

    return load_state(path, {"digest": "0" * 64, "reveal_ts": 0})


def main(argv: list[str] | None = None) -> int:
    """``python -P -m cascade.validator.lane_d_prune {plan,verify,hydrate}``.

    * ``plan --state S``: what the first armed settlement would prune (counts
      and bytes), without writing anything;
    * ``verify --state S``: every commitment has its archive file (exit 1 on a
      problem);
    * ``hydrate --state S --out O``: write the replay view (:func:`hydrate`)
      to ``O`` (never the state path)."""
    ap = argparse.ArgumentParser(prog="python -P -m cascade.validator.lane_d_prune")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "verify", "hydrate"):
        sp = sub.add_parser(name)
        sp.add_argument("--state", type=Path, required=True)
        if name == "hydrate":
            sp.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    state = _load(a.state)
    if a.cmd == "plan":
        todo = prunable(state)
        sizes = [len(frozen_set_bytes(state["entries"][dg]["frozen_set"])) for dg in todo]
        print(json.dumps({"entries": len(state["entries"]), "prunable": len(todo),
                          "already_pruned": len(pruned(state)),
                          "archive_bytes": sum(sizes), "state_bytes": a.state.stat().st_size}))
        return 0
    if a.cmd == "verify":
        problems = verify_archive(state, a.state)
        for p in problems:
            print(f"problem: {p}", file=sys.stderr)
        print(json.dumps({"pruned": len(pruned(state)), "problems": len(problems)}))
        return 1 if problems else 0
    out = Path(a.out)
    if out.resolve() == Path(a.state).resolve():
        print("refused: --out is the state path", file=sys.stderr)
        return 2
    from .lane_d_state import save_state

    save_state(out, hydrate(state, a.state))
    os.chmod(out, 0o600)
    print(json.dumps({"out": str(out), "hydrated": len(pruned(state))}))
    return 0


__all__ = ["ARCHIVE_SUFFIX", "COMMIT_KEY", "PRUNE_STATUSES", "LaneDPruneError", "archive_dir",
           "archive_path", "frozen_set_bytes", "hydrate", "load_archived", "prunable",
           "prune_active", "prune_lost_frozen_sets", "pruned", "verify_archive"]


if __name__ == "__main__":
    raise SystemExit(main())
