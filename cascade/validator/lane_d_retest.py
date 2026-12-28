"""The retrospective aug re-test of the lane D court (owner 2026-12-27 /
2026-12-28): when ``[lane_d] aug_guard_mode`` is ``enforce``, every king
earning in the court at the first such settlement (KING_D and the prior
kings) is re-tested ONCE against the model it beat; a king that fails is
burned. Main validator only; off / shadow: nothing (the run record is
never written).

Rule:

* Every court king is graded against ONE fixed reference model (owner
  2026-12-28: ``[lane_d] aug_retest_reference``, mistralai/Timestral-209M,
  pinned in :mod:`cascade.shared.retest_reference`), not against the model
  it beat. No reference configured: the re-test never starts, even under
  ``enforce``. The reference's scores ride the settlement's tables under
  :func:`reference_key` (live ``retest_rows``, public scores, aug replies);
  scoring it (once per window set, cached) is a separate step, and until
  its scores are there every pair is ``reference_unscored`` and retries.
* The pass rule is the live augmentation guard's own
  (:func:`~.lane_d_aug_guard.judge_pair`, ``would_clear``): the combined
  LCB with the public half credited at ``min(mean x_pub, mean x_aug /
  aug_credit_div)`` at or above ``[lane_d] aug_retest_bar`` (absent: the
  settlement's crown bar, the live guard's semantics), and a positive
  live gain and credit gain. The live half is the settlement's cohort
  windows (forward of every court king's reveal), scored for both models
  on the eval host (``retest_rows``); a settlement without a cohort cannot
  compute it and retries.
* What cannot be computed is retried at the next settlement, never a fail:
  no cohort, the BAR's forecasts missing or non-finite, no public scores,
  too few aug copies. The SUBJECT's own non-finite or missing-on-the-host
  public / live scores are its fault: a fail.
* A failed king is burned: its court slot is ``uid None``, ``burn_reason
  "deregistered"`` (the only uid-less miner slot the frozen satellite
  checkers derive, owner option (a) 2026-12-28), on every report while it
  sits in the court; the true reason and the numbers are the report's
  ``extensions["aug_retest"]`` (never consensus). The other court kings
  keep exactly their shares.
* KING_D failing: the throne goes back to the newest earlier court king
  that PASSED its own re-test (``king_after`` = that king, the failed king
  becomes the newest prior king, burned). Released satellites refuse that
  one report (``ld_crown``: lane D's share burns on them for that
  settlement only); the next report continues from the new KING_D and
  verifies. No passing earlier king: the throne is unchanged and KING_D's
  slot burns. Never the house (``ld_crown`` on every report). A crown at the
  settlement the outcome lands makes the swap moot (the failed king is then
  the newest prior king, burned).
* Once: the record ``state["aug_retest"]`` (``testing`` -> ``applied``, or
  ``no_king``) is written at the first ``enforce`` settlement; it is part
  of the state file (bound into every receipt's state digest), so a restart
  never re-runs it.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Mapping

import numpy as np

from .lane_d_aug import aug_mode

log = logging.getLogger("cascade.validator.lane_d_retest")

KEY = "aug_retest"                 # the state's run record
EXTENSION = "aug_retest"           # the report's (never consensus) record
SCHEMA = "lane-d-aug-retest/1"
REASON = "aug_retest_failed"       # the true reason (extensions only)
BURN_LABEL = "deregistered"        # what the frozen court derivation accepts
TESTING, APPLIED, NO_KING = "testing", "applied", "no_king"


def armed(cfg) -> bool:
    """``enforce`` AND a fixed reference configured (owner 2026-12-28)."""
    return aug_mode(cfg) == "enforce" and bool(getattr(cfg, "aug_retest_reference", ""))


def reference_key(cfg) -> str:
    """The key the reference's scores carry in the settlement's tables."""
    from ..shared.retest_reference import reference_id

    return reference_id(str(cfg.aug_retest_reference))


def record(state: Mapping) -> dict | None:
    rec = state.get(KEY) if isinstance(state, Mapping) else None
    return rec if isinstance(rec, dict) and rec.get("schema") == SCHEMA else None


def begin(state: dict, cfg, boundary: int, *, reward_prior_kings: int,
          quiet: bool = False) -> dict | None:
    """Write the run record at the first ``enforce`` settlement (idempotent;
    nothing when not ``enforce``): the court at that settlement, each king
    paired with the model it beat."""
    if not armed(cfg):
        return record(state)
    rec = record(state)
    if rec is not None:
        return rec
    king = state["king"]
    court = [] if king.get("house") else [dict(king)]
    court += [dict(p) for p in state.get("prior_kings") or []][:max(0, int(reward_prior_kings))]
    # owner 2026-12-28: every king is graded against ONE fixed reference
    # (not the model it beat); the swap / walk-back / burn mechanics are
    # unchanged
    ref = reference_key(cfg)
    pairs = [{"digest": str(k["digest"]), "hotkey": k.get("hotkey"), "bar": ref}
             for k in court]
    rec = {"schema": SCHEMA, "state": TESTING if court else NO_KING, "reference": ref,
           "started_at": int(boundary), "king": court[0]["digest"] if court else None,
           "court": pairs, "results": {}, "burned": {}}
    state[KEY] = rec
    if not quiet:
        log.warning("lane_d_aug_retest begin boundary=%d court=%s", boundary,
                    [p["digest"][:16] for p in pairs])
    return rec


def pending_pairs(state: Mapping) -> list[dict]:
    """The testable pairs still without a result (a testing run only)."""
    rec = record(state)
    if rec is None or rec.get("state") != TESTING:
        return []
    return [p for p in rec["court"] if p["bar"] and p["digest"] not in rec["results"]]


def pending_digests(state: Mapping) -> set[str]:
    """Every digest the eval host must score live, on the public half and
    on the aug copies for the pending pairs."""
    out: set[str] = set()
    for p in pending_pairs(state):
        out |= {p["digest"], p["bar"]}
    return out


def wanted_digests(state: Mapping, cfg) -> set[str]:
    """:func:`pending_digests`, or (``enforce`` and no run record yet: the
    flip settlement) those of the record :func:`begin` will write, so the
    eval host scores them at the flip itself."""
    if record(state) is not None or not armed(cfg):
        return pending_digests(state)
    probe = {"king": dict(state["king"]),
             "prior_kings": [dict(p) for p in state.get("prior_kings") or []]}
    begin(probe, cfg, 0, reward_prior_kings=int(cfg.reward_prior_kings), quiet=True)
    return pending_digests(probe)


# ── the pair judgement, from the settlement's own records ───────────────────


def live_table(judged: Mapping) -> dict[str, dict[str, tuple[float, float]]]:
    """``{digest: {window id: (crps, mase)}}`` over the signed rows and the
    eval host's ``retest_rows`` (both on the settlement's cohort windows)."""
    out: dict[str, dict] = {}
    for r in list(judged.get("rows") or []) + list(judged.get("retest_rows") or []):
        out.setdefault(str(r["digest"]), {}).setdefault(
            str(r["window_id"]), (float(r["crps"]), float(r["mase"])))
    return out


def _finite(v) -> bool:
    return all(math.isfinite(float(x)) and float(x) >= 0.0 for x in v)


def judge(pair: Mapping, *, judged: Mapping, pub: Mapping | None, pub_of: Callable,
          aug_in: Mapping | None, cfg, crown_bar: float, seed: str) -> dict:
    """One pair's result: ``{"status": "judged", "passed": bool, ...}``, or
    ``{"status": <why>}`` when it cannot be computed (retried)."""
    from .lane_d_aug_guard import _xs, judge_pair

    kd, dg = str(pair["bar"]), str(pair["digest"])
    if pub is None or not isinstance(aug_in, Mapping):
        return {"status": "no_public_or_aug"}
    live = live_table(judged)
    mine, bar = live.get(dg) or {}, live.get(kd) or {}
    ids = sorted(set(mine) & set(bar))
    if not bar:
        return {"status": "reference_unscored"}
    if not ids:
        return {"status": "no_live_windows"}
    if not all(_finite(bar[i]) for i in ids):
        return {"status": "bar_fault"}
    if not all(_finite(mine[i]) for i in ids):
        return {"status": "judged", "passed": False, "reason": "king_fault:live"}
    pm, pk = pub_of(dg), pub_of(kd)
    if pk is False or pk is None:
        return {"status": "bar_public_unscored"}
    if pm is False:
        return {"status": "judged", "passed": False, "reason": "king_fault:public"}
    win = judged.get("windows_out") or {}
    xl = _xs([bar[i][0] for i in ids], [bar[i][1] for i in ids], [mine[i][0] for i in ids],
             [mine[i][1] for i in ids], float(cfg.window_ratio_floor))
    cl = [str((win.get(i) or {}).get("source") or "live") for i in ids]
    bar_lcb = getattr(cfg, "aug_retest_bar", None)
    got = judge_pair(kd=kd, dg=dg, xl=np.asarray(xl), cl_live=cl, pub=pub, pub_of=pub_of,
                     aug_in=aug_in, cfg=cfg,
                     crown_bar=float(crown_bar if bar_lcb is None else bar_lcb),
                     seed=f"{seed}|aug_retest|{dg}")
    if got.get("status") != "judged":
        return {"status": str(got.get("status"))}
    return {"status": "judged", "passed": bool(got["would_clear"]), "bar": kd,
            "reason": "" if got["would_clear"] else REASON,
            **{k: _plain(got.get(k)) for k in ("lcb_aug", "lcb_check", "live_gain",
                                                "public_gain", "aug_gain", "credit_gain",
                                                "credit_div", "edge_retention", "n_live",
                                                "n_public", "n_aug", "margin")}}


def _plain(v):
    if v is None:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    f = float(v)
    return f if math.isfinite(f) else None


def evaluate(state: dict, *, boundary: int, judged: Mapping, pub, pub_of, aug_in, cfg,
             crown_bar: float, seed: str) -> list[dict]:
    """Judge every pending pair this settlement can compute and keep the
    results in the run record; returns this settlement's attempts (logged)."""
    rec = record(state)
    out = []
    for p in pending_pairs(state):
        try:
            r = judge(p, judged=judged, pub=pub, pub_of=pub_of, aug_in=aug_in, cfg=cfg,
                      crown_bar=crown_bar, seed=seed)
        except Exception as e:  # noqa: BLE001 — ours: retried next settlement
            r = {"status": f"error:{type(e).__name__}"}
        out.append({"digest": p["digest"], **r})
        if r.get("status") == "judged":
            rec["results"][p["digest"]] = {**r, "boundary": int(boundary)}
        _log(boundary, p, r)
    return out


def _log(boundary: int, p: Mapping, r: Mapping) -> None:
    if r.get("status") != "judged":
        log.warning("lane_d_aug_retest boundary=%d king=%s bar=%s status=%s (retried next "
                    "settlement)", boundary, p["digest"][:16], str(p["bar"])[:16], r["status"])
        return
    (log.info if r["passed"] else log.warning)(
        "lane_d_aug_retest boundary=%d king=%s bar=%s passed=%s lcb_aug=%s credit_gain=%s "
        "live_gain=%s edge_retention=%s n_aug=%s reason=%s", boundary, p["digest"][:16],
        str(p["bar"])[:16], r["passed"], r.get("lcb_aug"), r.get("credit_gain"),
        r.get("live_gain"), r.get("edge_retention"), r.get("n_aug"), r.get("reason") or "")


# ── applying the outcome (settle_lane_d, before the court is built) ─────────


def apply(state: dict, *, boundary: int, crowned: bool, reward_prior_kings: int) -> dict | None:
    """Once every testable pair has a result: burn the failed kings and, when
    KING_D failed and nothing was crowned at this settlement, put back the
    newest earlier court king that passed (module docstring). Returns the
    swap ``{"from", "to"}`` when the throne moved, else None."""
    rec = record(state)
    if rec is None or rec.get("state") != TESTING or pending_pairs(state):
        return None
    res = rec["results"]
    failed = [p["digest"] for p in rec["court"] if (res.get(p["digest"]) or {}).get("passed")
              is False]
    for d in failed:
        rec["burned"][d] = REASON
    swap = None
    king = state["king"]
    if (rec["king"] in failed and not crowned and not king.get("house")
            and str(king["digest"]) == rec["king"]):
        back = next((p for p in rec["court"][1:] if (res.get(p["digest"]) or {}).get("passed")),
                    None)
        prior = state.get("prior_kings") or []
        rec_back = None if back is None else next(
            (k for k in prior if str(k["digest"]) == back["digest"]), None)
        if rec_back is not None:
            old = {k: king[k] for k in ("digest", "hotkey", "house", "reveal_ts") if k in king}
            state["king"] = {"digest": rec_back["digest"], "hotkey": rec_back["hotkey"],
                             "house": False, "reveal_ts": int(rec_back["reveal_ts"]),
                             "since_boundary": int(boundary)}
            rest = [k for k in prior if str(k["digest"]) != rec_back["digest"]]
            state["prior_kings"] = ([old] + rest)[:max(0, int(reward_prior_kings))]
            swap = {"from": old["digest"], "to": rec_back["digest"]}
    rec.update(state=APPLIED, applied_at=int(boundary), failed=failed,
               swap=swap, reinstated=None if swap is None else swap["to"])
    log.warning("lane_d_aug_retest applied boundary=%d failed=%s swap=%s", boundary,
                [d[:16] for d in failed], swap)
    return swap


def before_apply(ext: Mapping, boundary: int) -> dict:
    """Recovery (a report persisted, its state not): the run record as it
    stood before :func:`apply` at ``boundary`` (its results kept), so the
    same deterministic apply re-derives the persisted king and court."""
    rec = json.loads(json.dumps(dict(ext)))
    if rec.get("applied_at") == int(boundary):
        for k in ("applied_at", "failed", "swap", "reinstated"):
            rec.pop(k, None)
        rec["state"] = TESTING
    return rec


def burned(state: Mapping) -> dict[str, str]:
    """``{digest: true reason}`` of every king whose court slot burns."""
    rec = record(state)
    return dict((rec or {}).get("burned") or {})


def extension(state: Mapping) -> dict | None:
    """The report's ``extensions["aug_retest"]`` (a plain copy of the run
    record), or None before the flip."""
    rec = record(state)
    if rec is None:
        return None
    return json.loads(json.dumps(rec, allow_nan=False))


__all__ = ["APPLIED", "BURN_LABEL", "EXTENSION", "KEY", "NO_KING", "REASON", "SCHEMA",
           "TESTING", "apply", "armed", "before_apply", "begin", "burned", "evaluate", "extension", "judge",
           "live_table", "pending_digests", "wanted_digests", "pending_pairs", "record"]
