"""THE REAL-DATA GUARD (owner 2026-12-31, G1 "self-consistency against
Timestral"; ``disguise_real_guard`` = ``off`` | ``shadow`` | ``enforce`` in
lane B, ``off`` | ``shadow`` in lane D; default ``off``). On up to
``disguise_real_guard_k`` real (undisguised) public parents of the verdict's
copies, first in the block hash's order, the CHALLENGER only (never the
king: a memorising king cannot use it, and memorising the raw windows only
helps a model pass) is measured against Timestral-209M on the parent ITSELF
and on its disguised copies, in the duel's own Timestral units
(:func:`real_edge`: ``clip(y_T - y, +-log 2)``, ``y_T = 0``):

    delta(p) = mean edge over p's copies - edge on the raw window p

and the crown is blocked iff the one-sided LCB (alpha 0.05, the public half's
dataset-cluster bootstrap, :func:`cluster_lcb`) of ``mean delta`` exceeds
``disguise_real_guard_tau`` (:func:`real_guard`). The raw windows weigh
nothing in the duel: the disguised half's statistic and signed rows are the
same in every mode; ``enforce`` only ever turns a pass into a block; the
retro never uses it. Fewer than :data:`REAL_GUARD_MIN_CLUSTERS` clusters (lane
B: its public half's ``min_target_clusters``) is ``too_few``, never a block.
The king's own numbers are recorded (both lanes) as calibration for tau only
and never decide. LIMIT: a model both tuned to the disguises and memorising
the raw public windows keeps ``delta`` small; only a live check catches it.

Its own module (CI e2e box budget, 2026-12-31): the box's settlement step
imports :mod:`cascade.shared.disguise` on every settlement; this code is
imported only where the guard runs, so ``off`` compiles and allocates
nothing new on the box. Numpy only.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence

import numpy as np

from .disguise import X_CLIP, reference_ok, score_of, units

# ── the real-data guard (owner 2026-12-31; the module docstring) ───────────

REAL_GUARD_MODES = ("off", "shadow", "enforce")
REAL_GUARD_K = 1000                 # disguise_real_guard_k: raw parents (capped at those there)
REAL_GUARD_TAU = 0.05               # disguise_real_guard_tau: the block threshold
REAL_GUARD_ALPHA = 0.05             # the one-sided LCB's level
MAX_REAL_GUARD_K = 100_000
REAL_GUARD_MIN_N = 2                # fewer parents: not computed (never a block)
# audit of #1166 (MED): fewer distinct <source>|<family> clusters than this is
# not computed either (one cluster's bootstrap has no spread: LCB = mean).
# Lane B passes its public half's own floor (min_target_clusters); lane D has
# no public cluster floor and takes this one
REAL_GUARD_MIN_CLUSTERS = 10
REAL_GROUP = "raw"                  # the group label of a raw parent window on the eval host
REAL_GUARD_TAG = "disguise-real-guard/1"
REAL_GUARD_SCHEMA = "disguise-real-guard/1"


def check_real_guard_mode(v, *, allowed: Sequence[str] = REAL_GUARD_MODES) -> str:
    if v not in tuple(allowed):
        raise ValueError(f"disguise_real_guard must be one of {list(allowed)}; got {v!r}")
    return str(v)


def check_real_guard_k(v) -> int:
    if type(v) is not int or not 1 <= v <= MAX_REAL_GUARD_K:
        raise ValueError(f"disguise_real_guard_k must be an int in [1, {MAX_REAL_GUARD_K}]; "
                         f"got {v!r}")
    return int(v)


def check_real_guard_tau(v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) \
            or not 0.0 <= float(v) < 1.0:
        raise ValueError(f"disguise_real_guard_tau must be a number in [0, 1); got {v!r}")
    return float(v)


def real_guard_mode(cfg) -> str:
    """``disguise_real_guard`` (``off`` when the config predates it)."""
    return str(getattr(cfg, "disguise_real_guard", "off") or "off")


def real_guard_rank(block_hash: str, parent_id: str) -> str:
    """A parent's place in lane B's guard draw (lowest first):
    ``sha256("disguise-real-guard/1:<block hash>:<parent id>")``."""
    return hashlib.sha256(f"{REAL_GUARD_TAG}:{block_hash}:{parent_id}".encode()).hexdigest()


def real_edge(crps, mase, ref_crps, ref_mase) -> np.ndarray:
    """The challenger's edge over Timestral per window in the duel's units:
    ``clip(y_T - y, +-log 2)`` with ``y`` = :func:`units` (the floor's scale
    the challenger's own score, the only model on the window) and ``y_T = 0``
    (Timestral in its own units). NaN where the challenger's score is not
    finite, and where Timestral's is not usable (:func:`reference_ok`: not
    finite, or not > 0): such a window has no unit and leaves the guard."""
    c = np.asarray(crps, dtype=np.float64)
    m = np.asarray(mase, dtype=np.float64)
    ok = reference_ok(ref_crps, ref_mase)
    rc = np.where(ok, np.asarray(ref_crps, dtype=np.float64), 1.0)
    rm = np.where(ok, np.asarray(ref_mase, dtype=np.float64), 1.0)
    with np.errstate(invalid="ignore"):
        y = units(c, m, rc, rm, score_of(c, m))
        e = np.clip(-y, -X_CLIP, X_CLIP)
    return np.where(np.isfinite(c) & np.isfinite(m) & ok, e, np.nan)


def cluster_lcb(x, clusters, *, alpha: float, B: int, seed: str) -> float:
    """The one-sided studentised cluster-bootstrap LCB of ``mean x`` on the
    LINEAR scale: one ``(B, g)`` draw of the clusters from the generator the
    public half's bootstrap seeds (:func:`cascade.eval.bootstrap.
    parts_maxt_lcbs`, one part of weight 1; lane B's :func:`cascade.laneb_arch.
    stats.linear_lcb` is the same number), without the gain map."""
    from ..eval.bootstrap import _seed_to_int, cluster_codes

    x = np.asarray(x, dtype=np.float64)
    n = int(x.size)
    if n == 0:
        return float("nan")
    rng = np.random.default_rng(_seed_to_int(seed))
    codes = cluster_codes(list(clusters), n)
    g = int(codes.max()) + 1
    idx = rng.integers(0, g, size=(int(B), g))
    cnt = np.bincount(codes, minlength=g).astype(np.float64)
    bag_n = np.maximum(cnt[idx].sum(axis=1), 1.0)
    T = np.bincount(codes, weights=x, minlength=g)[idx].sum(axis=1) / bag_n
    t = float(x.sum() / n)
    se = max(float(np.std(T, ddof=1)), 1e-12)
    crit = float(np.quantile((t - T) / se, 1.0 - float(alpha)))
    return float(t - crit * se)


def real_guard(copy_edges: Mapping[str, Sequence[float]], raw_edges: Mapping[str, float],
               clusters: Mapping[str, str], order: Sequence[str], *, k: int, tau: float,
               mode: str, B: int, seed: str, alpha: float = REAL_GUARD_ALPHA,
               min_clusters: int | None = None) -> dict:
    """The guard's record for ONE challenger. ``copy_edges[p]``: its
    :func:`real_edge` on each of parent ``p``'s copies; ``raw_edges[p]``: on
    ``p`` itself; ``clusters[p]``: ``p``'s ``<source>|<family>``; ``order``:
    the parents in draw order. The first ``k`` parents of ``order`` with a
    finite raw edge and at least one finite copy edge are used. Returns
    ``{schema, mode, status, n, clusters, k, tau, alpha, delta, lcb, copy_edge,
    raw_edge, would_block}``: ``status`` ``judged`` or ``too_few`` (fewer than
    :data:`REAL_GUARD_MIN_N` parents or fewer than ``min_clusters`` distinct
    clusters, default :data:`REAL_GUARD_MIN_CLUSTERS`: never a block)."""
    use, deltas, ce, re_ = [], [], [], []
    for p in order:
        if len(use) >= int(k):
            break
        r = raw_edges.get(p)
        cs = [float(v) for v in (copy_edges.get(p) or ()) if math.isfinite(float(v))]
        if r is None or not math.isfinite(float(r)) or not cs or p not in clusters:
            continue
        use.append(p)
        ce.append(float(np.mean(cs)))
        re_.append(float(r))
        deltas.append(ce[-1] - re_[-1])
    mc = REAL_GUARD_MIN_CLUSTERS if min_clusters is None else max(1, int(min_clusters))
    out = {"schema": REAL_GUARD_SCHEMA, "mode": str(mode), "k": int(k), "tau": float(tau),
           "alpha": float(alpha), "n": len(use), "clusters": len({clusters[p] for p in use}),
           "min_clusters": mc, "delta": None, "lcb": None, "copy_edge": None,
           "raw_edge": None, "would_block": False}
    if len(use) < REAL_GUARD_MIN_N or out["clusters"] < mc:
        return {**out, "status": "too_few"}
    lcb = cluster_lcb(deltas, [clusters[p] for p in use], alpha=alpha, B=B, seed=seed)
    return {**out, "status": "judged", "delta": float(np.mean(deltas)), "lcb": lcb,
            "copy_edge": float(np.mean(ce)), "raw_edge": float(np.mean(re_)),
            "would_block": bool(math.isfinite(lcb) and lcb > float(tau))}


def real_guard_line(rec: Mapping) -> str:
    """The log line's fields of one guard record."""
    def r(v):
        return None if v is None else round(float(v), 5)

    return (f"mode={rec.get('mode')} status={rec.get('status')} n={rec.get('n')} "
            f"delta={r(rec.get('delta'))} lcb={r(rec.get('lcb'))} tau={rec.get('tau')} "
            f"would_block={rec.get('would_block')}")


__all__ = ["MAX_REAL_GUARD_K", "REAL_GROUP", "REAL_GUARD_ALPHA", "REAL_GUARD_K",
           "REAL_GUARD_MIN_CLUSTERS", "REAL_GUARD_MIN_N", "REAL_GUARD_MODES",
           "REAL_GUARD_SCHEMA", "REAL_GUARD_TAG", "REAL_GUARD_TAU", "check_real_guard_k",
           "check_real_guard_mode", "check_real_guard_tau", "cluster_lcb", "real_edge",
           "real_guard", "real_guard_line", "real_guard_mode", "real_guard_rank"]
