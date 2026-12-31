"""The disguised public half and the one-time retro chain replay, the parts
lanes B and D share (owner 2026-12-28 ~23:40 UTC: "we need to get rid of the
overfitting kings"). Numpy only.

THE RULE (both lanes, behind ``disguise_mode``; default ``off``):

* the PUBLIC half of a verdict is scored ONLY on disguised copies of public
  windows: the owner's 2026-12-26 families (:mod:`cascade.shared.aug_transforms`;
  default ``tsmix`` and ``tirex``, ``mvmix`` dropped by the owner 2026-12-29),
  one copy per family of EVERY scored public window (owner 2026-12-29;
  ``disguise_windows_per_family`` = :data:`ALL_WINDOWS`, a cap when > 0), every
  level from the window's history only, averaged per family, the challenger
  and its opponent paired on the same copy. The live half is unchanged;
* the LCB is the joint cluster bootstrap with every copy resampled with its
  parent's cluster; the halves are weighted by each lane's existing
  ``public_weight``;
* a crown needs ``LCB >= margin`` against the king (each lane's own margin
  and positivity rules);
* there is NO Timestral floor in the crown rule: a floor diagnostic against
  mistralai/Timestral-209M (:mod:`cascade.shared.retest_reference`) is only
  computed and recorded, so live floor data accumulates.

THE DUEL RULE (owner 2026-12-29 ~12:00-13:40 UTC; supersedes the per-window
statistic and the margin above; the "duel rule" comment block below has the
formula): the disguised half's per-window statistic is the difference in
Timestral units (Timestral scored on every copy; no separate cutoff), the bar
is :data:`DISGUISE_MARGIN` (3%) in both lanes, the half pools the public
families with ONE salted seed of private hidden transforms
(:mod:`cascade.shared.disguise_hidden`), every group at the same count, and
the one-time retro replays the chain on :data:`RETRO_SEEDS` seeds, a crown
standing on a majority (:func:`majority`).

Modes: ``off`` (nothing runs), ``shadow`` (computed, logged and written
beside the state every settlement; nothing signed, ordered or paid
changes), ``enforce`` (the verdicts use the rule, and at the first enforce
settlement the retro replay below runs once).

THE RETRO CHAIN REPLAY (:func:`walk`). Each lane's crown chain is replayed
from its start under the rule: on FRESH disguised windows (the settlement's
own), with each crown's ORIGINAL signed live half; a challenger dethrones
only if it beats the then-surviving king. Where a pair never duelled live,
its live half is CHAINED (:func:`chained_means`): the challenger's original
live mean plus the signed live means along the actual chain from the
surviving king to the challenger's actual opponent (the approximation of
the 2026-12-28 crown replay, recorded as such on every step). The
surviving king becomes king; every king with no passing crown is removed
and its share burned. A king's own crash is a failed step; an
infrastructure problem leaves the replay incomplete (retried next
settlement).

THE REAL-DATA GUARD (owner 2026-12-31, G1 "self-consistency against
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
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence

import numpy as np

DISGUISE_MODES = ("off", "shadow", "enforce")
DISGUISE_FAMILIES = ("tsmix", "tirex", "mvmix")
# owner 2026-12-29: "mvmix dropped" (both lanes' default)
DEFAULT_FAMILIES = ("tsmix", "tirex")
# owner 2026-12-29: every scored public window is disguised (one copy per
# family); ``disguise_windows_per_family`` > 0 is a cap, this value = all
ALL_WINDOWS = 0
# owner 2026-12-29 ~13:40 ("Yes to all", the GPU budget): the default cap per
# group (public family or hidden transform), drawn by parent rank from the
# boundary hash, the same windows for every model
DEFAULT_PER_FAMILY = 1000
MAX_WINDOWS_PER_FAMILY = 100_000
FLOOR_REFERENCES = ("", "timestral-209m")

# a step's outcome (``judge`` callbacks return one of these as ``status``)
JUDGED = "judged"       # computed: ``wins`` says whether the crown stands
CRASH = "crash"         # the challenger's own fault: the crown fails
RETRY = "retry"         # infrastructure: the replay is incomplete, retried

COMPLETE, INCOMPLETE = "complete", "incomplete"
LIVE_EXACT, LIVE_CHAINED = "exact", "chained"


# ── the duel rule (owner 2026-12-29 ~12:00-13:00 UTC, "Just make it 3%") ───────
#
# ONE rule, both lanes. On a disguised copy every model's per-window score is
# s = sqrt(CRPS * MASE); the per-window statistic is the difference in
# TIMESTRAL UNITS (mistralai/Timestral-209M scored on the same copy, the
# pinned :mod:`cascade.shared.retest_reference`):
#
#     x = clip((min(s_opponent, R s_T) - min(s_challenger, R s_T)) / s_T, +-log 2)
#
# R = :data:`RATIO_CAP` (a model more than 20x Timestral's score on a window
# counts as 20x: the encoding below never overflows, and it only matters when
# BOTH models are over ~19x, the clip having already bitten). The clip is
# +-log 2, lane D's per-window clamp at ``window_ratio_floor = 0.5``, so the
# frozen lane D satellite checker (09f19baa) re-derives the statistic from
# ENCODED public rows (:func:`encode`): crps = mase = exp(y), y =
# min(s / s_T, R) - 1, whose log-ratio IS the difference above. A copy whose
# Timestral score is not finite and positive is dropped from the half. The
# crown bar is :data:`DISGUISE_MARGIN` (3%) in both lanes, for duels after the
# flip and for the retro replay.
X_CLIP = math.log(2.0)
RATIO_CAP = 20.0
# owner review 2026-12-29: the unit is floored, d = max(s_T, REF_FLOOR * the
# BARS' score) (re-audit N1: the bars only, KING_D and the house; never a
# challenger or a third entrant), so a copy Timestral nails (s_T ~ 0) cannot
# turn a hair's difference into a full clip. 0.1 is lane B's base_floor
# (stats.py base_skill_x: denominator >= 0.1 x the bar's CRPS): the floor binds
# only when Timestral beats the bar by more than 10x on that copy.
REF_FLOOR = 0.1
DISGUISE_MARGIN = 0.03
# the hidden disguises: per settlement ONE seed of HIDDEN_K private
# transforms (the salted aug registry draw); the one-time retro replays the
# chain on RETRO_SEEDS seeds, a crown standing on a majority (>= 2/3)
HIDDEN_K = 4
RETRO_SEEDS = 3
MAX_HIDDEN_K = 16
MAX_RETRO_SEEDS = 9
_CRPS_FLOOR, _MASE_FLOOR = 1e-12, 1e-9
_HIDDEN_RE = re.compile(r"^h(\d{1,2})\.(\d{1,2})$")


def score_of(crps, mase) -> np.ndarray:
    """``s = sqrt(crps * mase)`` per window (lane D's floors)."""
    c = np.maximum(np.asarray(crps, dtype=np.float64), _CRPS_FLOOR)
    m = np.maximum(np.asarray(mase, dtype=np.float64), _MASE_FLOOR)
    return np.sqrt(c * m)


def reference_ok(ref_crps, ref_mase) -> np.ndarray:
    """Where the reference's score is usable (finite, both parts > 0)."""
    c = np.asarray(ref_crps, dtype=np.float64)
    m = np.asarray(ref_mase, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return np.isfinite(c) & np.isfinite(m) & (c > 0.0) & (m > 0.0)


def denominator(ref_crps, ref_mase, scale=None) -> np.ndarray:
    """The statistic's per-window unit: ``max(s_T, REF_FLOOR * scale)``
    (owner review 2026-12-29). ``scale``: the largest score of the models
    compared on that copy (:func:`pair_scale` for two models; lane D's
    signed half: every model with signed public rows on it, the only form a
    per-model row can carry). ``None``: no floor."""
    st = np.sqrt(np.asarray(ref_crps, dtype=np.float64) * np.asarray(ref_mase,
                                                                      dtype=np.float64))
    if scale is None:
        return st
    return np.fmax(st, REF_FLOOR * np.asarray(scale, dtype=np.float64))


def models_scale(scores: Sequence[tuple]) -> np.ndarray:
    """The largest score per window over several models' ``(crps, mase)``
    (NaN ignored): the floor's scale of lane D's signed half."""
    out = None
    for c, m in scores:
        s = score_of(c, m)
        out = s if out is None else np.fmax(out, s)
    if out is None:
        raise ValueError("no model to scale by")
    return out


def pair_scale(bar: tuple, mem: tuple) -> np.ndarray:
    """The floor's scale of one duel (re-audit N1, 2026-12-29): the BAR's
    score only (the opponent: KING_D, the house, lane B's bar), so no
    challenger and no third model can move anyone's unit; a bar that
    inflates its own score loses those copies at the clip. ``mem`` is
    accepted for the call shape and never read."""
    del mem
    return score_of(*bar)


def units(crps, mase, ref_crps, ref_mase, scale=None) -> np.ndarray:
    """``y = min(s / d, R) - 1`` with ``d`` = :func:`denominator`: a model's
    score in (floored) Timestral units, anchored at Timestral itself and
    capped, so ``exp(y)`` is always finite and above lane D's log floors."""
    s = score_of(crps, mase)
    return np.minimum(s / denominator(ref_crps, ref_mase, scale), RATIO_CAP) - 1.0


def encode(crps, mase, ref_crps, ref_mase, scale=None, *, blame: bool = False
           ) -> tuple[np.ndarray, np.ndarray]:
    """The signed public rows of a model on the copies (lane D enforce):
    ``crps = mase = exp(y)`` (:func:`units`), so a released checker's
    clamped log-ratio of two encoded rows is :func:`timestral_x`. ``blame``
    (a BAR: KING_D or the house; owner review 2026-12-29): a copy the bar
    did not score finitely is its own fault and is signed at the cap (``y =
    R - 1``), so every challenger wins that copy at the clip, exactly as lane
    B blames a bar fault; it never stops the lane."""
    y = units(crps, mase, ref_crps, ref_mase, scale)
    if blame:
        y = np.where(np.isfinite(y), y, RATIO_CAP - 1.0)
    e = np.exp(y)
    return e, e.copy()


def timestral_x(bar: tuple, mem: tuple, ref: tuple, scale=None) -> np.ndarray:
    """The per-window statistic (module comment): ``bar`` = the opponent's
    ``(crps, mase)``, ``mem`` = the challenger's, ``ref`` = Timestral's.
    Positive = the challenger better; a copy the BAR did not score is the
    bar's loss at the clip (:func:`encode` ``blame``). Computed FROM THE ENCODED ROWS with
    the released checker's own arithmetic (:func:`cascade.eval.bootstrap.
    clamped_log_ratios` at floor 0.5: ``log(exp(y))`` is not ``y`` to the
    last bit), so every verdict, shadow record and retro step of either lane
    is the number a satellite re-derives."""
    from ..eval.bootstrap import clamped_log_ratios

    sc = pair_scale(bar, mem) if scale is None else scale
    return clamped_log_ratios(*encode(*bar, *ref, sc, blame=True), *encode(*mem, *ref, sc),
                              floor=math.exp(-X_CLIP))


def encoded_rows_problems(report: Mapping) -> list[str]:
    """Our own audit (owner 2026-12-29 ~13:00): a lane D enforce report's
    encoded public rows must be its ``extensions["disguise"]`` real scores
    encoded (:func:`encode`). ``[]`` when the report has no encoded half."""
    ext = ((report.get("extensions") or {}).get("disguise") or {})
    real = ext.get("real") if isinstance(ext, Mapping) else None
    if not isinstance(real, Mapping):
        return []
    rows = ((report.get("public") or {}).get("rows") or [])
    ids = [str(w) for w in real.get("window_ids") or []]
    pos = {w: i for i, w in enumerate(ids)}
    ref = real.get("reference") or {}
    try:
        rc = np.asarray(ref["crps"], dtype=np.float64)
        rm = np.asarray(ref["mase"], dtype=np.float64)
        enc = {}
        got = {}
        for dg, m in (real.get("models") or {}).items():
            c = np.asarray([np.nan if v is None else v for v in m["crps"]], dtype=np.float64)
            k = np.asarray([np.nan if v is None else v for v in m["mase"]], dtype=np.float64)
            got[str(dg)] = (c, k)
        blamed = {str(d) for d in real.get("blamed") or ()}
        bars = [str(d) for d in real.get("bars") or real.get("blamed") or ()]
        sc = models_scale([got[d] for d in bars if d in got]) if any(
            d in got for d in bars) else None
        for dg, (c, k) in got.items():
            enc[dg] = encode(c, k, rc, rm, sc, blame=dg in blamed)
    except (KeyError, TypeError, ValueError) as e:
        return [f"disguise real scores unreadable ({type(e).__name__})"]
    out = []
    seen = 0
    present = {str(r.get("digest")) for r in rows}
    for r in rows:
        dg, wid = str(r.get("digest")), str(r.get("window_id"))
        if dg not in enc or wid not in pos:
            out.append(f"public row ({wid[:24]}, {dg[:12]}) has no real score")
            continue
        i = pos[wid]
        e = float(enc[dg][0][i])
        for k in ("crps", "mase"):
            got = r.get(k)
            if not (got is not None and math.isfinite(e) and math.isclose(
                    float(got), e, rel_tol=1e-12, abs_tol=0.0)):
                out.append(f"public row ({wid[:24]}, {dg[:12]}) {k} {got!r} is not the "
                           f"encoded real score {e!r}")
                break
        seen += 1
    want = len(ids) * len(present & set(enc))
    if seen != want:
        out.append(f"public rows cover {seen} of {want} encoded scores")
    return out[:8]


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


def majority(wins: Sequence[bool]) -> bool:
    """A crown stands on a majority of seeds: ``>= 2/3`` of them."""
    n = len(wins)
    return n > 0 and 3 * sum(bool(w) for w in wins) >= 2 * n


def hidden_label(seed: int, j: int) -> str:
    """A hidden copy's opaque family label: seed ``seed``'s ``j``-th drawn
    transform (never its name: P-labels only outside the private dir)."""
    return f"h{int(seed)}.{int(j)}"


def is_hidden(label) -> bool:
    return isinstance(label, str) and _HIDDEN_RE.match(label) is not None


def hidden_seed(label: str) -> int:
    m = _HIDDEN_RE.match(str(label))
    if m is None:
        raise ValueError(f"not a hidden copy label: {label!r}")
    return int(m.group(1))


def group_of(label: str) -> str:
    """A copy's group: its public family, or (owner 2026-12-29 ~13:40, "the
    same 1,000 each") its hidden transform's own label: every group, public
    or hidden, holds the same number of copies."""
    return str(label)


def check_margin(v, key: str = "disguise_margin") -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) \
            or not 0.0 <= float(v) < 1.0:
        raise ValueError(f"{key} must be a number in [0, 1); got {v!r}")
    return float(v)


def check_hidden_k(v) -> int:
    if type(v) is not int or not 0 <= v <= MAX_HIDDEN_K:
        raise ValueError(f"disguise_hidden_k must be an int in [0, {MAX_HIDDEN_K}]; got {v!r}")
    return int(v)


def check_retro_seeds(v) -> int:
    if type(v) is not int or not 1 <= v <= MAX_RETRO_SEEDS:
        raise ValueError(f"disguise_retro_seeds must be an int in [1, {MAX_RETRO_SEEDS}]; "
                         f"got {v!r}")
    return int(v)


def check_mode(mode) -> str:
    if mode not in DISGUISE_MODES:
        raise ValueError(f"disguise_mode must be one of {list(DISGUISE_MODES)}; got {mode!r}")
    return str(mode)


def check_families(fams) -> tuple[str, ...]:
    fams = tuple(fams) if isinstance(fams, (list, tuple)) else fams
    if not isinstance(fams, tuple) or not fams or len(set(fams)) != len(fams) \
            or any(f not in DISGUISE_FAMILIES for f in fams):
        raise ValueError(f"disguise_families must be a non-empty subset of "
                         f"{list(DISGUISE_FAMILIES)} without repeats; got {fams!r}")
    return tuple(str(f) for f in fams)


def check_floor_reference(ref) -> str:
    if not isinstance(ref, str) or ref not in FLOOR_REFERENCES:
        raise ValueError(f"disguise_floor_reference must be one of {list(FLOOR_REFERENCES)}; "
                         f"got {ref!r}")
    return ref


def equal_family_ids(ids_by_family: Mapping[str, Sequence[str]], families: Sequence[str],
                     *, rank: Callable[[str], object], min_per_family: int
                     ) -> dict[str, list[str]] | None:
    """The copies a verdict uses: per family the first ``n`` copy ids in
    ``rank`` order, ``n`` = the smallest family's count (so the mean over
    the pooled copies IS the per-family average, the form a frozen checker
    that only pools re-derives exactly). ``None`` when a family has fewer
    than ``min_per_family`` copies."""
    counts = [len(set(ids_by_family.get(f) or ())) for f in families]
    n = min(counts) if counts else 0
    if n < int(min_per_family) or n <= 0:
        return None
    return {f: sorted(set(ids_by_family[f]), key=lambda i: (rank(i), i))[:n] for f in families}


# ── the retro chain replay ──────────────────────────────────────────────────


def chained_means(crowns: Sequence[Mapping], *, genesis: str,
                  live_mean: Callable[[Mapping], float],
                  direct: Callable[[str], float | None] | None = None) -> dict[str, float]:
    """``{digest: R}``: each king's live mean against ``genesis`` along the
    ACTUAL chain (``R(genesis) = 0``, ``R(challenger) = R(opponent) +
    live_mean(crown)``, a digest crowned twice keeps its latest crown).
    ``direct(digest)``: a signed live mean of that king against ``genesis``
    measured directly (lane B: a job against the reference), which wins over
    the chain when it exists."""
    last: dict[str, Mapping] = {}
    for c in crowns:
        last[str(c["challenger"])] = c
    out: dict[str, float] = {str(genesis): 0.0}

    def r(dg: str, depth: int = 0) -> float:
        if dg in out:
            return out[dg]
        if depth > len(last) + 1:
            raise ValueError(f"the crown chain loops at {dg[:16]}")
        got = direct(dg) if direct is not None else None
        if got is not None:
            out[dg] = float(got)
            return out[dg]
        c = last.get(dg)
        if c is None:
            raise KeyError(f"{dg[:16]} is neither the genesis nor a crowned king")
        out[dg] = r(str(c["opponent"]), depth + 1) + float(live_mean(c))
        return out[dg]

    for dg in list(last):
        r(dg)
    return out


def chain_paths(crowns: Sequence[Mapping], *, genesis: str,
                direct: Callable[[str], object] | None = None) -> dict[str, frozenset]:
    """Owner review 2026-12-29 (the chained live half's variance): each
    king's set of measurements its chained mean :func:`chained_means` sums
    (its crown, its opponent's, ... up to the genesis or a DIRECT measure
    ``direct(digest)`` not None, keyed ``"direct:<digest>"``)."""
    last: dict[str, Mapping] = {}
    for c in crowns:
        last[str(c["challenger"])] = c
    out: dict[str, frozenset] = {str(genesis): frozenset()}

    def p(dg: str, depth: int = 0) -> frozenset:
        if dg in out:
            return out[dg]
        if depth > len(last) + 1:
            raise ValueError(f"the crown chain loops at {dg[:16]}")
        if direct is not None and direct(dg) is not None:
            out[dg] = frozenset({f"direct:{dg}"})
            return out[dg]
        c = last.get(dg)
        if c is None:
            raise KeyError(f"{dg[:16]} is neither the genesis nor a crowned king")
        out[dg] = p(str(c["opponent"]), depth + 1) | {dg}
        return out[dg]

    for dg in list(last):
        p(dg)
    return out


def cluster_var_of_mean(x, clusters) -> float:
    """The variance of ``mean(x)`` with windows correlated inside their source
    cluster (re-audit N7): ``sum_g (sum_{i in g} (x_i - mean))^2 / n^2``."""
    x = np.asarray(x, dtype=np.float64)
    n = int(x.size)
    if n < 2:
        return 0.0
    r = x - float(np.mean(x))
    tot: dict = {}
    for v, g in zip(r.tolist(), list(clusters), strict=True):
        tot[g] = tot.get(g, 0.0) + v
    return float(sum(v * v for v in tot.values()) / (n * n))


def shift_var(paths: Mapping[str, frozenset], var_of: Mapping[str, float], a: str,
              b: str) -> float:
    """The variance of ``R(a) - R(b)``: the measurements on one root path and
    not the other, assumed independent (each duel its own windows)."""
    return float(sum(float(var_of[k]) for k in paths[a] ^ paths[b]))


def widen_lcb(point: float, lcb: float, extra_sd: float, *, alpha: float) -> float:
    """A gain-scale LCB widened by an extra independent normal error of sd
    ``extra_sd`` on the log scale (the chained live half's own sampling
    error, added in quadrature to the bootstrap's)."""
    from statistics import NormalDist

    if extra_sd <= 0.0:
        return float(lcb)
    z = NormalDist().inv_cdf(1.0 - float(alpha))
    t_pt = -math.log1p(-float(point))
    t_lo = -math.log1p(-float(lcb))
    t_adj = t_pt - math.sqrt(max(0.0, t_pt - t_lo) ** 2 + (z * float(extra_sd)) ** 2)
    return float(-math.expm1(-t_adj))


def walk(crowns: Sequence[Mapping], *, genesis: str,
         judge: Callable[[Mapping, str], Mapping],
         vacates: Iterable[Mapping] = ()) -> dict:
    """Replay the crown chain (module docstring). ``crowns``: ``[{challenger,
    opponent, block, ...}]`` in chain order (``block`` = the crown block);
    ``judge(crown, king)`` judges the crown's challenger against the
    SURVIVING king ``king`` and returns ``{"status": JUDGED, "wins": bool,
    ...}``, ``{"status": CRASH, ...}`` (the challenger's own fault: a failed
    crown) or ``{"status": RETRY, "why": ...}`` (stop: incomplete).
    ``vacates``: ``[{block, digest, reason}]`` (lane B: a king vacated for a
    cause of its own); when the surviving king is vacated, the genesis bar
    returns from that block on (crowns at the same block come first).

    Returns ``{"state": COMPLETE | INCOMPLETE, "survivor", "steps",
    "passed": [...], "failed": [...], "why"?}``: ``passed`` are the digests
    with at least one standing crown, ``failed`` those with none (each
    once, chain order)."""
    items = [(int(c["block"]), 0, i, "crown", c) for i, c in enumerate(crowns)]
    items += [(int(v["block"]), 1, i, "vacate", v) for i, v in enumerate(vacates)]
    items.sort(key=lambda t: t[:3])
    survivor = str(genesis)
    steps: list[dict] = []
    stood: dict[str, bool] = {}
    for _b, _o, _i, kind, it in items:
        if kind == "vacate":
            if str(it["digest"]) == survivor and survivor != str(genesis):
                steps.append({"event": "vacate", "digest": survivor,
                              "reason": str(it.get("reason") or ""), "block": int(it["block"])})
                survivor = str(genesis)
            continue
        dg = str(it["challenger"])
        res = dict(judge(it, survivor))
        status = res.get("status")
        if status == RETRY:
            return {"state": INCOMPLETE, "survivor": None, "steps": steps,
                    "why": f"{dg[:16]} vs {survivor[:16]}: {res.get('why') or 'retry'}",
                    "passed": [], "failed": []}
        wins = bool(status == JUDGED and res.get("wins"))
        steps.append({"challenger": dg, "vs": survivor, "opponent": str(it["opponent"]),
                      "block": int(it["block"]), "status": str(status), "wins": wins,
                      **{k: v for k, v in res.items() if k not in ("status", "wins")}})
        stood[dg] = stood.get(dg, False) or wins
        if wins:
            survivor = dg
    order = []
    for c in crowns:
        d = str(c["challenger"])
        if d not in order:
            order.append(d)
    return {"state": COMPLETE, "survivor": survivor, "steps": steps,
            "passed": [d for d in order if stood.get(d)],
            "failed": [d for d in order if not stood.get(d)]}


__all__ = ["ALL_WINDOWS", "COMPLETE", "CRASH", "DEFAULT_FAMILIES", "DEFAULT_PER_FAMILY",
           "DISGUISE_FAMILIES", "DISGUISE_MARGIN", "DISGUISE_MODES", "FLOOR_REFERENCES",
           "HIDDEN_K", "INCOMPLETE", "JUDGED", "LIVE_CHAINED", "LIVE_EXACT", "MAX_HIDDEN_K",
           "MAX_REAL_GUARD_K", "MAX_RETRO_SEEDS", "MAX_WINDOWS_PER_FAMILY", "RATIO_CAP",
           "REAL_GROUP", "REAL_GUARD_ALPHA", "REAL_GUARD_K", "REAL_GUARD_MIN_CLUSTERS",
           "REAL_GUARD_MIN_N",
           "REAL_GUARD_MODES", "REAL_GUARD_SCHEMA", "REAL_GUARD_TAG", "REAL_GUARD_TAU",
           "REF_FLOOR", "RETRO_SEEDS",
           "RETRY", "X_CLIP", "chain_paths", "chained_means", "check_families",
           "check_floor_reference", "check_hidden_k", "check_margin", "check_mode",
           "check_real_guard_k", "check_real_guard_mode", "check_real_guard_tau",
           "check_retro_seeds", "cluster_lcb", "cluster_var_of_mean", "denominator", "encode",
           "encoded_rows_problems", "equal_family_ids", "group_of", "hidden_label", "hidden_seed",
           "is_hidden", "majority", "models_scale", "pair_scale", "real_edge", "real_guard",
           "real_guard_line", "real_guard_mode", "real_guard_rank", "reference_ok",
           "score_of", "shift_var", "timestral_x", "units", "walk", "widen_lcb"]
