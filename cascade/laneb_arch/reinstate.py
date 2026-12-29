"""A ONE-SHOT, owner-ordered, receipted restore of a lane B arch king
(owner 2026-12-29 ~04:15 UTC: "Put uid 209 back as lane B king ... yes do
that but hold challenger queue"). Box side, pure (no torch, no chain).

``[lane_b_arch] reinstate_king = "<64-hex entry digest>"`` (and an optional
``reinstate_reason``): at the next fold (:func:`.crown.fold`, before the
vacate check, applied while ``judging_paused`` stays on: a restore is not a
crown) the king's ORIGINAL crown record (``DomainWin`` from the lane B
history: hotkey, uid, round, ``merge_block``, ``target_lcb``) is put back
into the slot, the way the disguise retro restores a survivor
(:func:`.disguise.apply_in_fold`; this module does not import it, so a
release line without the disguise code can carry it). Rules:

* only into a VACANT slot: a sitting king is never vacated by this knob
  (the record is written ``refused`` and nothing changes);
* the king's ``batch_coupled`` bar faults settled before the fold are
  FORGIVEN (:func:`forgiven`; :meth:`.jobs.Ledger.bar_strikes` skips them):
  they are the routing-flip false positives the reinstate corrects
  (:mod:`.coupling`), so the restored king is not vacated again by them;
* idempotent: the record ``reinstate:<digest>`` (lane B's state, beside the
  job ledger; ``status = "refused"`` and empty digests, so every ledger walk
  skips it) is written once; a later fold with the knob still set does
  nothing. Challengers are not touched (no job is re-queued, un-charged or
  re-judged);
* the receipt carries one ``stale`` info row (``stale_reason =
  "owner_reinstate"``, ``reinstate`` = the record) and the state's held
  slot: the frozen 890fe6d1 checker sees a held slot and pays it in full
  from that settlement.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

from . import SLOT

log = logging.getLogger("cascade.laneb_arch.reinstate")

SCHEMA = "laneb-arch-reinstate/1"
ROLE = "reinstate"
PREFIX = "reinstate:"
REASON = "owner_reinstate"          # the info row's ``stale_reason``
FIELD = "reinstate"                 # the info row's record field
APPLIED, REFUSED = "applied", "refused"
DEFAULT_REASON = "reinstated: batch_coupled false positive (owner 2026-12-29)"
FORGIVE_CODE = "batch_coupled"


def record_key(digest: str) -> str:
    return PREFIX + str(digest)


def record(state, digest: str) -> dict | None:
    rec = (getattr(state, "arch_jobs", None) or {}).get(record_key(digest))
    return rec if isinstance(rec, dict) and rec.get("role") == ROLE else None


def forgiven(state, king_digest: str) -> set[str]:
    """Job keys whose bar fault an APPLIED reinstate of ``king_digest``
    forgave."""
    rec = record(state, king_digest)
    if rec is None or rec.get("state") != APPLIED:
        return set()
    return {str(k) for k in rec.get("forgiven") or ()}


def original_win(state, digest: str):
    """The king's ORIGINAL win: its newest crown in the lane B history."""
    got = [w for w in list(getattr(state, "history", []) or [])
           if w is not None and getattr(w, "domain", None) == SLOT
           and str(w.rebased_pointer) == str(digest)]
    return max(got, key=lambda w: (int(w.merge_block), str(w.round_id))) if got else None


def _forgivable(state, digest: str, boundary: int) -> list[str]:
    from .jobs import subject_of

    out = []
    for k, j in sorted((getattr(state, "arch_jobs", None) or {}).items()):
        if j.get("role") not in (None, "", "defence"):
            continue
        try:
            if subject_of(j) != digest:
                continue
        except KeyError:
            continue
        if (j.get("status") == "bar_fault" and str(j.get("error") or "") == FORGIVE_CODE
                and int(j.get("settlement") or 0) <= int(boundary)):
            out.append(k)
    return out


def _write(lane_state, digest: str, boundary: int, **fields) -> dict:
    rec = {"settlement": int(boundary), "entry_digest": "", "king_digest": "",
           "hotkey": "", "coldkey": "", "uid": 0, "reveal_ts": 0, "king_kind": "arch",
           "status": "refused", "attempts": 0, "stage": "", "error": "", "row": None,
           "pod": {}, "role": ROLE, "schema": SCHEMA, "digest": str(digest),
           "at": int(boundary), **fields}
    lane_state.arch_jobs[record_key(digest)] = rec
    return rec


def row_record(rec: Mapping) -> dict:
    """The receipt row's ``reinstate`` field (plain JSON)."""
    return {"schema": SCHEMA, "digest": rec.get("digest"), "reason": rec.get("reason"),
            "applied_at": rec.get("at"), "merge_block": rec.get("merge_block"),
            "round_id": rec.get("round_id"), "hotkey": rec.get("hotkey_crowned"),
            "uid": rec.get("uid_crowned"), "target_lcb": rec.get("target_lcb"),
            "forgiven": list(rec.get("forgiven") or [])}


def apply_in_fold(state, boundary: int, *, digest: str, reason: str = "") -> list[dict]:
    """The knob at the fold: restore ``digest``'s original crown into the
    vacant slot once. Returns the receipt rows (one ``stale`` info row when
    applied, else ``[]``)."""
    digest = str(digest or "")
    if not digest:
        return []
    if record(state, digest) is not None:
        return []                                     # one shot: done (or refused) before
    why = str(reason or "") or DEFAULT_REASON
    sit = state.wins.get(SLOT)
    cur = str(getattr(sit, "rebased_pointer", "") or "")
    if cur:
        _write(state, digest, boundary, state=REFUSED, reason=why,
               refused=("already sitting" if cur == digest
                        else f"slot held by {cur}: a reinstate never vacates a king"))
        log.warning("laneb_reinstate refused boundary=%d digest=%s: slot held by %s",
                    boundary, digest[:16], cur[:16])
        return []
    win = original_win(state, digest)
    if win is None:
        _write(state, digest, boundary, state=REFUSED, reason=why,
               refused="no crown of this digest in the lane B history")
        log.warning("laneb_reinstate refused boundary=%d digest=%s: no crown in history",
                    boundary, digest[:16])
        return []
    keys = _forgivable(state, digest, boundary)
    rec = _write(state, digest, boundary, state=APPLIED, reason=why, forgiven=keys,
                 merge_block=int(win.merge_block), round_id=str(win.round_id),
                 hotkey_crowned=str(win.hotkey), uid_crowned=int(win.uid),
                 target_lcb=float(win.target_lcb),
                 king_pointer=str(getattr(win, "king_pointer", "") or ""))
    state.wins[SLOT] = win
    log.warning("laneb_reinstate applied boundary=%d digest=%s hotkey=%s uid=%d merge_block=%d "
                "forgiven=%s", boundary, digest[:16], win.hotkey, int(win.uid),
                int(win.merge_block), keys)
    return [{"domain": SLOT, "stage": "stale", "passed": False, "hotkey": str(win.hotkey),
             "track": "arch", "stale_reason": REASON, "king_digest": digest,
             FIELD: row_record(rec)}]
