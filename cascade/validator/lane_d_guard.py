"""Lane D old-window guard (owner 2026-12-07, settlement 9668700).

Why: 537ba5ab was crowned at 9668700 on live windows whose targets were
observed up to 48 h BEFORE its reveal (the "embargo" windows). Its sources
are public in real time, so those targets could be trained on: on the 1,020
signed live windows it gained +18.3 % on targets 18 h+ before its reveal and
lost 3.3 % on targets after it. A replay on random older windows showed the
same lean on any pre-reveal data (+2.4 % at 2-14 days, +1.5 % at 30-90 days,
+3.3 % at 90-180 days) against -5.1 % after the reveal. Old data is
trainable, so it can never be the score; the score is the live set judged
on targets after the reveal (``[lane_d] embargo_hours = 0``, the rev3 rule).
Old data is a GUARD: a challenger that is worse than KING_D (or the house)
on a broad random sample of old windows does not crown.

The rule: the guard set is drawn once per settlement from the newest pinned
snapshot, one candidate cut per series inside the history before its window
(univariate series only), with targets ending between ``guard_days`` and
``guard_min_age_hours`` before the boundary, ranked by
``sha256(seed, series)`` with at most ``guard_per_feed`` per feed, at most
``guard_windows`` in all. Every crowning candidate, KING_D and the house are
forecast on it; per reference and metric the candidate's paired LCB
(:func:`~cascade.eval.expert_lane.paired_geomean_lcb`, the §1.3b gate's own
statistic) must be ``>= -tau_public``. The gate's signed result for that
candidate carries the elementwise minimum of the bench suite's LCBs and the
guard's (:func:`merge_into_gate`), so the released ``paired_gate`` rule
re-derives the same outcome from the signed numbers: frozen satellites need
no update. The guard's own numbers go in the report's open ``extensions``.

Main-validator only: ``guard_*`` are not signed parameters and not overlay
keys. ``guard_windows = 0`` turns the guard off (the rule before).

Light imports only (numpy + the scorer's pure-numpy score): this module runs
on the box (merge) and on the lane D eval host (draw + forecasts).
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

GUARD_REFS = ("king_d", "house")
GUARD_METRICS = ("crps", "mase")
_SEED_TAG = "cascade|lane_d|old_window_guard|v1"
MIN_CONTEXT = 512
# the report extension holding the guard record (open, never consensus)
GUARD_EXTENSION = "old_window_guard"


def guard_on(cfg) -> bool:
    return int(getattr(cfg, "guard_windows", 0) or 0) > 0


def _rank(seed: str, key: str) -> str:
    return hashlib.sha256(f"{_SEED_TAG}\n{seed}\n{key}".encode()).hexdigest()


def _series_of(w: Mapping) -> str:
    sid = w.get("series_id")
    return str(sid) if sid else str(w["window_id"]).split(":", 1)[0]


def draw_guard_windows(pool: Mapping, cfg, *, boundary_ts: int, seed: str) -> list[dict]:
    """The settlement's guard windows from one snapshot (module docstring):
    ``[{"window_id", "feed", "history", "target", "seasonal_period", "t_end"}]``,
    deterministic in ``seed``. A history point's time is its window's first
    target time less whole steps (the target clock's median step): the cut
    only needs the age band, not exact times."""
    n_max = int(getattr(cfg, "guard_windows", 0) or 0)
    if n_max <= 0:
        return []
    h = int(cfg.horizon)
    hi = float(boundary_ts) - 3600.0 * float(cfg.guard_min_age_hours)
    lo = float(boundary_ts) - 86400.0 * float(cfg.guard_days)
    per_feed = int(cfg.guard_per_feed)
    best: dict[str, dict] = {}
    for w in pool.get("windows") or ():
        if not w.get("window_id"):
            continue
        sid = _series_of(w)
        if sid not in best or str(w["window_id"]) < str(best[sid]["window_id"]):
            best[sid] = w
    cands = []
    for sid in sorted(best, key=lambda s: _rank(seed, s)):
        w = best[sid]
        hist = np.asarray(w["history"], dtype=np.float64)
        ts = np.asarray(w.get("target_ts") if w.get("target_ts") is not None else [], dtype=np.int64)
        if hist.ndim != 1 or ts.size < 2:
            continue
        step = float(np.median(np.diff(ts)))
        if not (step > 0.0 and math.isfinite(step)):
            continue
        n = hist.size
        # history point j sits at ts[0] - (n - j) * step; a cut c targets [c, c + h)
        end_t = ts[0] - (n - (np.arange(n - h + 1) + h - 1)) * step
        ok = np.nonzero((end_t <= hi) & (end_t > lo))[0]
        ok = ok[ok >= MIN_CONTEXT]
        if not ok.size:
            continue
        r = int(_rank(seed, f"cut|{sid}"), 16)
        for k in range(min(4, ok.size)):
            c = int(ok[(r + k * 7919) % ok.size])
            tgt = hist[c:c + h]
            if tgt.size == h and np.isfinite(tgt).all() and float(np.abs(tgt).sum()) > 0.0:
                cands.append({"window_id": f"guard:{sid}:{int(end_t[c])}",
                              "feed": str(w.get("feed") or w.get("source") or sid),
                              "history": hist[:c], "target": tgt,
                              "seasonal_period": int(w.get("seasonal_period") or 1),
                              "t_end": int(end_t[c])})
                break
    out, feeds = [], defaultdict(int)
    for g in cands:
        if feeds[g["feed"]] >= per_feed:
            continue
        feeds[g["feed"]] += 1
        out.append(g)
        if len(out) >= n_max:
            break
    return out


def guard_scores(forecaster, digests: Sequence[str], need: Mapping[str, int],
                 windows: Sequence[Mapping], horizon: int) -> dict[str, tuple[list, list]]:
    """``{digest: (crps list, mase list)}`` on ``windows`` (one entry per
    window; ``nan`` where a window does not score). A digest without a
    context in ``need`` is left out; a forecaster failure propagates."""
    from ..eval.lane_d_scorer import score_window

    out = {}
    for dg in dict.fromkeys(digests):
        if dg not in need or not windows:
            continue
        arr = np.asarray(forecaster.forecast(dg, context=int(need[dg]), horizon=int(horizon),
                                             windows=[{"window_id": w["window_id"],
                                                       "history": w["history"]}
                                                      for w in windows]), dtype=np.float64)
        if arr.shape[0] != len(windows):
            raise ValueError(f"guard forecast of {dg[:12]}: {arr.shape[0]} rows for "
                             f"{len(windows)} windows")
        crps, mase = [], []
        for k, w in enumerate(windows):
            try:
                c, m = score_window(arr[k], w["target"], w["history"], w["seasonal_period"])
            except ValueError:
                c, m = float("nan"), float("nan")
            crps.append(float(c))
            mase.append(float(m))
        out[dg] = (crps, mase)
    return out


def guard_result(scores: Mapping[str, tuple], candidate: str, refs: Mapping[str, str], *,
                 alpha: float, B: int, seed: str) -> dict | None:
    """``{"lcb": {ref: {metric}}, "n", "gain"}`` of ``candidate`` against the
    references (``{"king_d": digest, "house": digest}``) on the windows every
    one of them scores (finite and positive), or ``None`` when a digest has
    no scores or no window is shared."""
    from ..eval.expert_lane import paired_geomean_lcb

    if candidate not in scores or any(d not in scores for d in refs.values()):
        return None
    cand = np.asarray(scores[candidate], dtype=np.float64)
    rows = {r: np.asarray(scores[d], dtype=np.float64) for r, d in refs.items()}
    ok = np.isfinite(cand).all(axis=0) & (cand > 0).all(axis=0)
    for v in rows.values():
        ok &= np.isfinite(v).all(axis=0) & (v > 0).all(axis=0)
    n = int(ok.sum())
    if n == 0:
        return None
    lcb, gain = {}, {}
    for r in GUARD_REFS:
        lcb[r], gain[r] = {}, {}
        for j, m in enumerate(GUARD_METRICS):
            k, c = rows[r][j][ok], cand[j][ok]
            lcb[r][m] = paired_geomean_lcb(k, c, alpha=float(alpha), B=int(B),
                                           seed=f"{_SEED_TAG}|{seed}|{m}")
            gain[r][m] = float(1.0 - math.exp(float(np.mean(np.log(c) - np.log(k)))))
    return {"lcb": lcb, "gain": gain, "n": n}


def compute_guard(forecaster, *, pool: Mapping, cfg, boundary_ts, seed: str,
                  candidates: Sequence[str], king_d: str, house: str,
                  need: Mapping[str, int]) -> dict | None:
    """The settlement's guard record (plain JSON): ``{"windows", "feeds",
    "results": {digest: guard_result | None}}``; ``None`` when the guard is
    off (the rule before). No boundary time: every candidate ``None`` (the
    box holds it)."""
    if not guard_on(cfg):
        return None
    if boundary_ts is None:
        return {"windows": 0, "feeds": 0, "results": {d: None for d in candidates}}
    if not candidates:
        return {"windows": 0, "feeds": 0, "results": {}}
    wins = draw_guard_windows(pool, cfg, boundary_ts=int(boundary_ts), seed=seed)
    digests = [*candidates, king_d, house]
    scores = guard_scores(forecaster, digests, need, wins, int(cfg.horizon))
    refs = {"king_d": king_d, "house": house}
    res = {dg: guard_result(scores, dg, refs, alpha=float(cfg.alpha), B=int(cfg.bootstrap_B),
                            seed=seed) for dg in candidates}
    return {"windows": len(wins), "feeds": len({w["feed"] for w in wins}), "results": res}


def merge_into_gate(result: dict, guard: Mapping | None, tau: float) -> dict:
    """One signed ``gate.results[]`` item with the guard folded in: a
    ``pass`` / ``gate_regression`` result's LCBs become the elementwise
    minimum of the suite's and the guard's, and its outcome and
    ``blocked_by`` are re-derived by the released rule (any LCB below
    ``-tau`` blocks that reference). ``bench_hold`` / ``checkpoint_fault``
    results and a missing guard are returned unchanged."""
    if guard is None or result.get("outcome") not in ("pass", "gate_regression") \
            or not isinstance(result.get("lcb"), dict):
        return result
    lcb = {r: {m: float(min(float(result["lcb"][r][m]), float(guard["lcb"][r][m])))
               for m in GUARD_METRICS} for r in GUARD_REFS}
    below = sorted(r for r in GUARD_REFS if any(lcb[r][m] < -float(tau) for m in GUARD_METRICS))
    return {**result, "lcb": lcb, "outcome": "gate_regression" if below else "pass",
            "blocked_by": below}


__all__ = ["GUARD_EXTENSION", "GUARD_METRICS", "GUARD_REFS", "compute_guard", "draw_guard_windows", "guard_on",
           "guard_result", "guard_scores", "merge_into_gate"]
