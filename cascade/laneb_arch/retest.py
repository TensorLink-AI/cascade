"""The retrospective aug re-test of lane B kings (owner 2026-12-27): when
``[lane_b_arch] aug_guard_mode`` is ``enforce`` AND ``aug_retest_reference``
is set, the king earning at the first such settlement is re-tested ONCE, and
a king that fails is burned.

Owner 2026-12-28: every king is graded against ONE fixed reference
(``aug_retest_reference = "timestral-209m"``, mistralai/Timestral-209M,
:mod:`cascade.shared.retest_reference`) at ``aug_retest_bar`` (None =
``gain_margin``), not against the model it beat. The judge pod has no
reference runner yet (:meth:`.dispatch.Dispatcher._reference_bar`): a
configured re-test is planned and retried, never a fail, until it lands.
Item 1 below describes the job the reference sits in (the bar slot).

Rule (owner decisions, final):

1. The re-test is the king (entry slot) against its bar (``DomainWin.
   king_pointer``: the pinned reference, an earlier arch king, or the lane D
   king of the pre-reference rule) on a normal judge pod job with the aug
   windows: the augmentation guard's own combined LCB (:func:`.stats.
   aug_guard`, public half credited at ``min(public, aug / aug_credit_div)``)
   must reach ``gain_margin``. Only that rule decides; the frozen verdict is
   not re-run.
2. A failed king's share goes to ``burn_uid``: lane B pays ONE slot (pure
   KOTH), so the sitting king is the only king earning and a fail vacates it
   through the existing vacate path (:func:`.crown.vacate_reason`, reason
   :data:`VACATE`). Nothing is redistributed.
3. The throne goes back to the newest EARLIER king that passes its own
   re-test (earlier arch kings, newest crown first, each against the model
   IT beat, tested one at a time and only while every newer one failed);
   none passes = the slot reopens against the reference, as the 3ef32578
   lineage vacate did. An earlier king vacated for its own cause (it could
   not run, faulted ``bar_fault_strikes`` times, lost a re-check, was vacated
   as derived from private) is never a candidate. A reinstated king keeps
   its original crown (``merge_block``), so the frozen satellite checker
   sees a held slot (no passing row may name it at that settlement).
4. Once: the run record ``aug_retest:run`` (in lane B's state file, beside
   the job ledger) is written at the first ``enforce`` settlement and holds
   the outcome; it never runs again. A re-test that cannot be computed (a
   pod / eval-host / vault failure, floors short, too few aug windows, the
   bar's own fault, missing forecasts) leaves no result and is planned again
   at the next settlement; it is never a fail. The king's OWN fault (it
   cannot run, non-finite or malformed forecasts) is a fail, as it is for a
   challenger (a charged loss) and for a defence (the bar-fault vacate).
   While the walk is open the sitting king keeps the slot; a crown or
   another vacate in the meantime makes the run ``moot`` (the new king was
   judged under ``enforce``).

States of the run record: ``testing`` -> ``decided`` -> ``applied`` (by the
fold), or ``no_king`` / ``moot``. Box side, stdlib only.
"""

from __future__ import annotations

from collections.abc import Mapping

from . import SLOT
from .jobs import AUG_RETEST, Ledger, is_retest

RUN = "aug_retest_run"
RUN_KEY = "aug_retest:run"
VACATE = "aug_retest_failed"         # crown.vacate_reason / the stale row's ``vacated``
SCHEMA = "laneb-arch-aug-retest/1"
TESTING, DECIDED, APPLIED, NO_KING, MOOT = "testing", "decided", "applied", "no_king", "moot"


def run_record(state) -> dict | None:
    jobs = getattr(state, "arch_jobs", None) or {}
    rec = jobs.get(RUN_KEY)
    return rec if isinstance(rec, dict) and rec.get("role") == RUN else None


def start(state, *, settlement: int, king) -> dict:
    """The run record at the first ``enforce`` settlement (idempotent: an
    existing one is kept). ``king`` is the ``DomainWin`` earning then, or
    None (nothing earns: the run is ``no_king`` and done)."""
    rec = run_record(state)
    if rec is not None:
        return rec
    d = str(getattr(king, "rebased_pointer", "") or "") if king is not None else ""
    rec = {"settlement": int(settlement), "entry_digest": "", "king_digest": "",
           "hotkey": str(getattr(king, "hotkey", "") or ""), "coldkey": "",
           "uid": int(getattr(king, "uid", 0) or 0), "reveal_ts": 0, "king_kind": "arch",
           "status": "refused", "attempts": 0, "stage": "", "error": "", "row": None,
           "pod": {}, "role": RUN, "schema": SCHEMA, "king": d,
           "state": TESTING if d else NO_KING, "started_at": int(settlement)}
    state.arch_jobs[RUN_KEY] = rec
    return rec


def result(state, king_digest: str) -> dict | None:
    """The newest judged re-test row of ``king_digest`` (any settlement),
    else None (never re-tested, or every attempt could not be computed)."""
    best = None
    for _k, j in sorted(state.arch_jobs.items()):
        if (is_retest(j) and j.get("entry_digest") == king_digest
                and j.get("status") in ("judged", "folded") and isinstance(j.get("row"), dict)
                and (best is None or int(j["settlement"]) >= int(best["settlement"]))):
            best = j
    return None if best is None else dict(best["row"])


def own_cause(state, digest: str, *, strikes: int) -> str | None:
    """Why an earlier king may not sit again for a cause of its own (the
    vacate causes of :func:`.crown.vacate_reason`), else None."""
    led = Ledger(state)
    hard, soft = led.bar_strikes(digest)
    if hard:
        return "king_could_not_run"
    if soft >= int(strikes):
        return f"king_window_faults_in_{soft}_jobs"
    if led.defence_lost(digest) is not None:
        return "lost_recheck_vs_lane_d"
    if led.lineage_vacate(digest) is not None:
        return "derived_from_private"
    return None


def walk(state, king_digest: str, *, strikes: int) -> list:
    """The kings the run may re-test, in order: the king earning at the
    start, then every earlier arch king (history, newest crown first, one
    entry per digest) without a cause of its own."""
    wins = [w for w in getattr(state, "history", []) if w.domain == SLOT]
    sitting = state.wins.get(SLOT)
    if sitting is not None:
        wins.append(sitting)
    first = next((w for w in wins if str(w.rebased_pointer) == str(king_digest)), None)
    if first is None:
        return []
    out, seen = [first], {str(king_digest)}
    for w in sorted(wins, key=lambda w: (-int(w.merge_block), str(w.round_id))):
        d = str(w.rebased_pointer or "")
        if not d or d in seen or int(w.merge_block) >= int(first.merge_block):
            continue
        seen.add(d)
        if own_cause(state, d, strikes=strikes) is None:
            out.append(w)
    return out


def next_step(state, *, strikes: int) -> tuple:
    """``("test", win)``: re-test this king next; ``("decided", decision)``:
    the walk is complete; ``("done", record)``: nothing to do (no run, or
    the run is past ``testing``)."""
    rec = run_record(state)
    if rec is None or rec.get("state") != TESTING:
        return ("done", rec)
    failed = []
    for w in walk(state, str(rec["king"]), strikes=strikes):
        r = result(state, str(w.rebased_pointer))
        if r is None:
            return ("test", w)
        if r.get("passed"):
            return ("decided", {"failed": failed, "keep": w})
        failed.append(w)
    return ("decided", {"failed": failed, "keep": None})


def summary(state, digest: str) -> dict:
    """One king's re-test numbers for the run record and the receipt row."""
    r = result(state, digest) or {}
    g = r.get("guard") or {}
    return {"king": digest, "bar": r.get("bar_digest"), "passed": r.get("passed"),
            "settlement": r.get("settlement"), "aug_combined_lcb": g.get("aug_combined_lcb"),
            "x_public": g.get("x_public"), "x_aug": g.get("x_aug"),
            "credit": g.get("credit"), "credit_div": g.get("credit_div"),
            "n_aug": g.get("n_aug"), "reason": r.get("reason") or g.get("reason") or ""}


def decide(state, *, settlement: int, decision: Mapping) -> dict:
    """Write the walk's outcome into the run record (``decided``): ``passed``
    when the start king passed, else ``failed`` with the king to reinstate
    ("" = the slot reopens against the reference). The fold applies it."""
    rec = run_record(state)
    if rec is None or rec.get("state") != TESTING:
        raise ValueError("no aug re-test run is testing")
    keep = decision.get("keep")
    failed = [str(w.rebased_pointer) for w in decision.get("failed") or ()]
    keep_d = "" if keep is None else str(keep.rebased_pointer)
    outcome = "passed" if keep_d == str(rec["king"]) else "failed"
    rec.update(state=DECIDED, decided_at=int(settlement), outcome=outcome,
               failed=failed, reinstate="" if outcome == "passed" else keep_d,
               results=[summary(state, d) for d in failed + ([keep_d] if keep_d else [])])
    return rec


def pending(state) -> dict | None:
    """The decided, not yet applied run record, else None."""
    rec = run_record(state)
    return rec if rec is not None and rec.get("state") == DECIDED else None


def vacates(state, king_digest: str) -> bool:
    """A decided run that vacates ``king_digest`` (the start king failed)."""
    rec = pending(state)
    return (rec is not None and rec.get("outcome") == "failed"
            and str(rec.get("king")) == str(king_digest))


def reinstate_win(state):
    """The ``DomainWin`` a decided run puts back on the throne, else None."""
    rec = pending(state)
    d = str((rec or {}).get("reinstate") or "")
    if not d:
        return None
    wins = [w for w in getattr(state, "history", []) if w.domain == SLOT]
    got = [w for w in wins if str(w.rebased_pointer) == d]
    return max(got, key=lambda w: (int(w.merge_block), str(w.round_id))) if got else None


def mark(state, new_state: str, *, boundary: int, **extra) -> None:
    rec = run_record(state)
    if rec is not None:
        rec.update(state=new_state, **{f"{new_state}_at": int(boundary)}, **extra)


def close_jobs(state, boundary: int) -> None:
    """The run's judged re-test jobs are closed (``folded``) once it is
    applied: they never reach a receipt or the challenger fold."""
    for _k, j in sorted(state.arch_jobs.items()):
        if is_retest(j) and j.get("status") == "judged":
            j.update(status="folded", folded_at=int(boundary))


def row_record(rec: Mapping) -> dict:
    """The receipt row field ``aug_retest`` (finite numbers only)."""
    return {"schema": SCHEMA, "outcome": rec.get("outcome"), "king": rec.get("king"),
            "reinstated": rec.get("reinstate") or None, "failed": list(rec.get("failed") or []),
            "started_at": rec.get("started_at"), "decided_at": rec.get("decided_at"),
            "results": [dict(r) for r in rec.get("results") or []]}


__all__ = ["APPLIED", "AUG_RETEST", "DECIDED", "MOOT", "NO_KING", "RUN", "RUN_KEY", "SCHEMA",
           "TESTING", "VACATE", "decide", "next_step", "own_cause", "pending",
           "reinstate_win", "result", "run_record", "start", "summary", "vacates", "walk"]
