"""Fold judged Track A jobs into lane B's existing state: pure KOTH, one
winner, no decay (the frozen rev6.22 pay: a held slot pays share / 1 until
replaced).

At a settlement boundary ``B`` every judged, unfolded job (settlement <= B)
is folded together:

* a job whose ``king_digest`` is no longer the sitting bar (a crown landed
  after it was judged) becomes a ``stale``-stage row (frozen stages allow it;
  a stale row never passes);
* among the passing rows the best ``target_lcb`` wins (ties: earlier reveal,
  then entry digest) and becomes ``state.wins["arch"]`` with ``merge_block =
  B`` — so the frozen checker's "a win merged at THIS settlement is the best
  passing row, and its pay record's gain_lcb is that row's LCB" holds, and
  "a passing row while the slot is still paid to an older win" can never
  happen (any passing row crowns at B);
* every folded row is the receipt's lane B row for B.

Re-check (owner 2026-12-09): the sitting arch king is the CURRENT lane B
king; every settlement it is re-judged against the CURRENT lane D king (a
defence job, :mod:`.jobs`), and a challenger paired against it must beat
BOTH it and the current lane D king (``lcb_vs_arch`` / ``lcb_vs_lane_d``,
``target_lcb`` = the smaller). A king that LOSES its defence — the current
lane D king is better at the signed alpha (``lcb_lane_d_over_king > 0``) —
or cannot run in it is VACATED at the next fold, exactly like the existing
fault path (a ``stale`` row with ``vacated``; the slot burns until the next
crown; new entries pair against the lane D king). An inconclusive or
not-run defence holds the king. A challenger row judged against a lane D king
that has since changed is folded ``stale`` (never crowns).

Pinned reference (owner 2026-12-21, ``[lane_b_arch.reference]``): when the
validator's ``laneb_arch.toml`` pins a trained reference checkpoint, the
fold is called with its digest (``reference_digest``). The reference is
the bar while the slot is vacant (kind :data:`REFERENCE`), and there is NO
re-check against the lane D king: no lost defence vacates, a row's
``lane_d_digest`` is never compared, and a sitting arch king is beaten
on plain KOTH. A row judged under another reference (``reference_digest``
on the row) is folded ``stale``. Without a reference (``reference_digest =
""``) every rule above is unchanged.

Aug re-test (owner 2026-12-27, :mod:`.retest`): once ``aug_guard_mode`` is
``enforce`` the dispatcher re-tests the king earning then against the model
it beat and records the outcome in the run record. A failed king is vacated
here like any other (a ``stale`` row, ``vacated = "aug_retest_failed"``, the
numbers under ``aug_retest``); the newest earlier king that passed its own
re-test is put back with its ORIGINAL crown (``merge_block``), so the frozen
checker sees a held slot; none = the slot burns until the next crown. A
passed re-test leaves the throne alone and its numbers ride a ``stale`` info
row (``stale_reason = "aug_retest"``). While the outcome is decided but not
yet folded, :func:`sitting_bar` already names the king to be put back.

Track kings live ONLY in ``LaneBState.wins`` (a ``DomainWin``, single
target); the settlement state digest therefore carries the arch king exactly
as it carries any lane B slot.
"""

from __future__ import annotations

from ..shared.lane_b import DomainWin
from . import SLOT
from . import retest as R
from .config import ConsensusTerms
from .jobs import Ledger
from .stats import frozen_row_problem

LANE_D_KING = "lane_d"
ARCH_KING = "arch"
REFERENCE = "reference"         # the pinned reference is the bar (slot vacant)
LINEAGE_VACATE = "derived_from_private"   # lineage rule B (owner 2026-12-26)


def vacate_reason(state, *, strikes: int, recheck: bool = True) -> str | None:
    """Why the sitting arch king must be vacated (security audit 2026-12-08:
    a bar that faults must never block its challengers), else None: it could
    not run at all on a job (one is enough: it ran when it was crowned, on
    the same pinned stack), or it faulted on windows in ``strikes`` judged
    jobs, or (``recheck``, the lane D king rule) it lost a defence, or the
    lineage rule recorded it as derived from another coldkey's private entry
    (:data:`LINEAGE_VACATE`, owner 2026-12-26). With a pinned reference
    ``recheck`` is False: a defence never vacates."""
    w = state.wins.get(SLOT)
    if w is None or not w.rebased_pointer:
        return None
    led = Ledger(state)
    hard, soft = led.bar_strikes(str(w.rebased_pointer))
    if hard:
        return "king_could_not_run"
    if soft >= int(strikes):
        return f"king_window_faults_in_{soft}_jobs"
    if recheck and led.defence_lost(str(w.rebased_pointer)) is not None:
        return "lost_recheck_vs_lane_d"
    if led.lineage_vacate(str(w.rebased_pointer)) is not None:
        # owner 2026-12-26 (rule B, retrospective): the king carries another
        # coldkey's PRIVATE design + weights at its own reveal. The record is
        # written by the dispatcher (enforce + lineage_vacate_king); the fold
        # only reads it (cheap, deterministic). The frozen checker reads no
        # vacate reason: a stale row with any ``vacated`` string passes it.
        return LINEAGE_VACATE
    if R.vacates(state, str(w.rebased_pointer)):
        # owner 2026-12-27: the king failed its aug re-test (retest.decide)
        return R.VACATE
    return None


def effective_win(state, *, strikes: int, reference_digest: str = ""):
    """The arch king the next jobs are paired against as a ``DomainWin``:
    the sitting win, or (its aug re-test failed, the outcome not yet
    folded) the earlier king the fold puts back, else None (vacant)."""
    w = state.wins.get(SLOT)
    if w is None or not w.rebased_pointer:
        return None
    why = vacate_reason(state, strikes=strikes, recheck=not reference_digest)
    if why is None:
        return w
    return R.reinstate_win(state) if why == R.VACATE else None


VOIDED = "bar_vacated_derived_from_private"


def void_victim(state, *, king_digest: str, parent: str, boundary: int) -> list[str]:
    """Owner 2026-12-26 ("give 6c976064 its chance at the crown, through the
    rules"): when a king is vacated as derived from ``parent``'s private
    entry, ``parent``'s folded verdicts against THAT king are voided
    (``job["voided"]``, ``voided_at``): :meth:`.jobs.Ledger.entry_done` skips
    them and the intake reopens ``parent`` (``sync_from_ledger``), so it is
    planned against the bar in force as any open entry. Only ``parent``:
    other entries that lost to the king keep their verdicts. Receipts are not
    touched (a voided job was folded at an earlier settlement; nothing new
    is emitted for it). Returns the voided keys."""
    out = []
    if not parent or parent == king_digest:
        return out
    for key, j in sorted(state.arch_jobs.items()):
        if (not j.get("role") and j.get("entry_digest") == parent
                and j.get("king_digest") == king_digest and j.get("status") == "folded"
                and not j.get("voided")):
            j.update(voided=VOIDED, voided_at=int(boundary))
            out.append(key)
    return out


def sitting_bar(state, lane_d_king_digest: str, *, strikes: int = 3,
                reference_digest: str = "") -> tuple[str, str]:
    """``(king digest, kind)`` the next jobs are paired against: the arch
    king's entry digest, else (slot vacant, or a vacate is pending) the
    pinned reference when ``reference_digest`` is set, else the lane D
    king."""
    ref = str(reference_digest or "")
    w = effective_win(state, strikes=strikes, reference_digest=ref)
    if w is not None:
        return str(w.rebased_pointer), ARCH_KING
    if ref:
        return ref, REFERENCE
    return str(lane_d_king_digest), LANE_D_KING


def _apply_retest(state, boundary: int) -> dict:
    """The failed start king was just popped: put back the earlier king the
    run chose (its original win, crown block unchanged) and close the run."""
    rec = R.pending(state)
    back = R.reinstate_win(state)
    if back is not None:
        state.wins[SLOT] = back
    out = R.row_record(rec)
    R.mark(state, R.APPLIED, boundary=boundary)
    R.close_jobs(state, boundary)
    return out


def _retest_bookkeeping(state, boundary: int, rows: list) -> None:
    """A decided run that does not vacate: a passed start king gets its
    numbers on a ``stale`` info row (the throne is untouched); a failed one
    no longer sitting (a crown or another vacate came first) is ``moot``."""
    rec = R.pending(state)
    if rec is None:
        return
    if rec.get("outcome") == "passed":
        w = state.wins.get(SLOT)
        rows.append({"domain": SLOT, "stage": "stale", "passed": False,
                     "hotkey": str(rec.get("hotkey") or (w.hotkey if w else "")),
                     "track": "arch", "stale_reason": "aug_retest",
                     "king_digest": str(rec.get("king")), "aug_retest": R.row_record(rec)})
        R.mark(state, R.APPLIED, boundary=boundary)
        R.close_jobs(state, boundary)
        return
    w = state.wins.get(SLOT)
    if w is None or str(w.rebased_pointer) != str(rec.get("king")):
        R.mark(state, R.MOOT, boundary=boundary)
        R.close_jobs(state, boundary)


def fold(state, *, boundary: int, round_id: str, lane_d_king_digest: str,
         terms: ConsensusTerms, strikes: int = 3, reference_digest: str = "") -> list[dict]:
    """Fold every judged job into ``state`` at ``boundary``; returns the rows
    for this settlement's receipt (``[]`` when nothing was judged). The
    caller persists ``state`` atomically right after (crash between fold and
    persist = the fold is redone from the same ledger: identical result).
    ``reference_digest`` (the pinned reference, owner 2026-12-21) replaces
    the lane D king: ``lane_d_king_digest`` is then not read."""
    ref = str(reference_digest or "")
    led = Ledger(state)
    rows: list[dict] = []
    why = vacate_reason(state, strikes=strikes, recheck=not ref)
    if why is not None:
        rec = led.lineage_vacate(str(state.wins[SLOT].rebased_pointer)) \
            if why == LINEAGE_VACATE else None
        old = state.wins.pop(SLOT)
        rows.append({"domain": SLOT, "stage": "stale", "passed": False, "hotkey": old.hotkey,
                     "track": "arch", "vacated": why, "king_digest": old.rebased_pointer})
        if rec is not None:
            void_victim(state, king_digest=str(old.rebased_pointer),
                        parent=str(rec.get("parent") or ""), boundary=boundary)
        if why == R.VACATE:
            rows[-1]["aug_retest"] = _apply_retest(state, boundary)
    _retest_bookkeeping(state, boundary, rows)
    for key in led.defences_to_close(boundary):       # read by vacate_reason above
        led.folded(key, boundary)
    todo = led.to_fold(boundary)
    if not todo:
        return rows
    bar, _kind = sitting_bar(state, lane_d_king_digest, strikes=strikes, reference_digest=ref)
    best = None
    for key, job in todo:
        row = dict(job["row"])
        if job["king_digest"] != bar:
            row.update(stage="stale", passed=False, stale_reason="king changed since judged")
        elif ref:
            # pinned reference: no lane D re-check; only a row judged under
            # ANOTHER reference pin (or under the lane D king rule) is stale
            if row.get("reference_digest") != ref:
                row.update(stage="stale", passed=False,
                           stale_reason="reference changed since judged")
        elif row.get("reference_digest"):
            row.update(stage="stale", passed=False,
                       stale_reason="reference changed since judged")
        elif row.get("lane_d_digest") and row["lane_d_digest"] != lane_d_king_digest:
            row.update(stage="stale", passed=False,
                       stale_reason="lane D king changed since judged")
        why = frozen_row_problem(row, terms)
        if why is not None:
            raise ValueError(f"{key}: refusing to emit a row the frozen checker burns on: {why}")
        row["job_key"] = key
        rows.append(row)
        if row.get("passed"):
            rank = (-float(row["target_lcb"]), int(job["reveal_ts"]), job["entry_digest"])
            if best is None or rank < best[0]:
                best = (rank, key, job, row)
    if best is not None:
        _, key, job, row = best
        state.record(DomainWin(
            domain=SLOT, hotkey=str(job["hotkey"]), uid=int(job["uid"]), round_id=str(round_id),
            merge_block=int(boundary), gen_ref=str(row.get("code_hash", "")),
            target_lcb=float(row["target_lcb"]), rebased_pointer=str(job["entry_digest"]),
            king_pointer=str(job["king_digest"]), targets=(SLOT,)))
        for r in rows:
            r["crowned"] = r.get("job_key") == key      # a vacate / info row has none
    stale = {r["job_key"]: r.get("stale_reason") for r in rows
             if r.get("job_key") and r.get("stage") == "stale"}
    for key, _job in todo:
        led.folded(key, boundary, stale=stale.get(key))
    return rows
