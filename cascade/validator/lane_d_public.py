"""Lane D public windows: the per-settlement draw from the public sources,
reading the drawn series and their per-window scores (LANE_D_PLAN rev6.18
A1, A2, A4; F3, W5k).

Each settlement draws, per public source (``gift_eval_pretrain``,
``rmisc``; :data:`~cascade.eval.lane_d_public_index.PUBLIC_SOURCES`),
:data:`PUBLIC_WINDOWS_PER_SOURCE` (5000, A1) windows from that source's
index (W6p) and the settlement block hash. The draw (:func:`draw_public`,
pinned in ``tests/accept/w5k/README.md``) is a pure function of (block
hash, index, horizon):

1. **Slots.** A series of ``L`` points has ``k = max(0, (L - m) // h)``
   non-overlapping target slots, ``m`` = :data:`PUBLIC_MIN_HISTORY` history
   points before the first cut, ``h`` = ``[lane_d] horizon``. ``k = 0``
   series are never drawn.
2. **Cells** = ``(family, freq)`` (``"<family>|<freq>"``); year-split folders
   share one family (W6p :func:`~cascade.eval.lane_d_public_index.family_of`).
   Capacity = the cell's series with ``k >= 1`` (GiftEvalPretrain: one window
   per series) or ``Σ k`` (RMISC, ``multi_window``: a small folder with few
   long series gives several windows per series).
3. **Quota**: the live draw's even split (:func:`~cascade.validator.lane_d_draw.split_quota`,
   W5j, the same code): smallest-capacity cell first, scarce cells taken
   whole, the surplus re-split.
4. **Picks**, cells in key order, in rounds ``r = 1, 2, …`` (round 1 only
   without ``multi_window``): the round's pool is the cell's series holding
   exactly ``r - 1`` windows and ``k >= r``; they are ranked by
   ``H(":pick:", ordinal, r)`` (ties by ordinal) and the first
   ``remaining`` taken, each getting one cut ``c`` (the target is ``[c, c +
   h)``, the history everything before it):

   - one window per series (GiftEvalPretrain): ``c = m + H(":cut:",
     ordinal, 1) mod (L - h - m + 1)``, uniform in ``[m, L - h]``;
   - several (RMISC): the series' ``k`` slots sit at ``c_j = m + o + j·h``
     (``j < k``) with one random offset ``o = H(":offset:", ordinal, 0) mod
     (L - m - k·h + 1)``; round ``r`` takes the unused slot at index
     ``H(":slot:", ordinal, r) mod (#unused)`` (unused slots ascending).
     Targets never overlap and every slot is reachable, so a series yields
     exactly ``k`` windows; together the cuts cover ``[m, L - h]``.

   The cell ends when its quota is met or its pool is empty.
5. ``H(kind, ordinal, r) = int(sha256(f"{seed}:{kind}:{ordinal}:{r}"))``
   with ``seed = f"{boundary_block_hash}:lane_d_public:{source}"``. Hash
   ranking (not a numpy stream) keeps the draw independent of the numpy
   version, so any auditor re-derives it from the index alone.

The same window list serves KING_D, the house and every challenger (one draw
per settlement, never per entry). The box draws from the index alone (no
pyarrow, no data). :func:`read_public_windows` reads ONLY the drawn series
(where the mirror lives) and builds each window: history = the series before
the cut (at most :data:`PUBLIC_MAX_HISTORY` points), target = the next ``h``
points; a ``(C, L)`` series is one multichannel window with F2's channel
rule (:mod:`cascade.eval.lane_d_channels`: empty channels dropped, at most
``[generator] max_channels`` kept by the block hash).

Owner 2026-11-30 (the data rules, the same for every model): a missing
(non-finite) target point is MASKED, never a reason to drop: the scorers
average over the points that exist (:func:`~cascade.eval.crps.pinball_components`,
:func:`~cascade.eval.mase.mase`). A short history is used at its own length.

Owner 2026-12-01 ("it's meant to mask NaN"): a kept window's history is the
WHOLE history before the cut (at most :data:`PUBLIC_MAX_HISTORY` points,
leading columns with no finite value trimmed), its missing points left in as
NaN: the scorer fills them and passes them to the model as unobserved
(:func:`cascade.eval.lane_d_scorer.observed_rows`). The drop decisions below
are unchanged, byte for byte: they still read the finite suffix (so
``public.dropped``, and the judged set the checker re-derives from it, are
what they were), and the MASE scale is still the finite suffix's
(:func:`scale_history`). Only what the model receives inside a kept window
changed.
A window is dropped only when it cannot be scored at all: its target has no
finite point (``public_nonfinite_target``), its finite history suffix is
shorter than one model patch (:data:`PUBLIC_MIN_FINITE_HISTORY` points,
``public_short_history``), no channel can be scored (``public_no_channel``)
or no channel of its target has scale (``public_no_scale``: all zero, or
since 2026-12-28 all float32 denormals, :func:`cascade.eval.lane_d_scorer.
target_has_scale`). A channel of a
multichannel series whose target is entirely missing leaves with the empty
channels.

**The judged set** (:func:`keep_public`, owner 2026-11-30; it replaces the
equal-count cell balance on the public half, which judged 496 of 10,000
drawn windows): of the windows that survive the data rules, exactly
:data:`PUBLIC_KEEP_TOTAL` (5000) are judged, split between the sources in
proportion to their number of series (:func:`keep_quotas`, largest
remainder: GiftEvalPretrain 3,356,339 series and RMISC 241,950 give 4664 /
336). Inside a source the windows are ranked by ``sha256(<block
hash>:lane_d_public:keep:<window_id>)`` and the first ``quota`` kept; a
source short of its quota is filled from the other sources' next windows in
the same order. The windows left out are recorded as drops with reason
:data:`KEEP_DROP` (the signed report schema is closed and already carries
that reason, so every deployed checker reads the report unchanged).

**Proportional displacement** (owner 2027-01-02, "new datasets must not
disproportionately displace RMISC"; only with extra sources in force, i.e.
``fixed`` quotas, which the loader still refuses to arm): the extra sources
keep ``min(surviving, quota)`` windows each (a quota is a cap, never a
spare); the base sources first take the rule above over their own windows
with the extras off (the *reference*: GiftEvalPretrain short of its series
quota is filled by RMISC exactly as today), then the windows the extras
take are removed from every base source in proportion to its reference
count (largest remainder, ties by name), each dropping the last windows of
its own keep rank. So a base source loses at most one window more than its
proportional share, its kept set is a subset of its reference set, and
with every extra source empty the set is the reference exactly
(:func:`keep_plan`, :data:`KEEP_DISPLACEMENT`).

:func:`score_public_windows` scores each model's forecasts through F2's
per-window API (:func:`~cascade.eval.lane_d_scorer.score_window`) and
returns per-source per-window scores. Combining the halves is F4's.
"""

from __future__ import annotations

import hashlib
import heapq
from array import array
from collections.abc import Mapping

import numpy as np

from ..eval.lane_d_channels import apply_pick, channel_record, window_pick
from ..eval.lane_d_public_index import get_source, iter_index, load_manifest, read_series
from ..eval.seasonality import get_seasonality
from ..shared.lane_d_horizons import PATCH_POINTS
from .lane_d_draw import split_quota

PUBLIC_SCHEMA = "lane-d-public/1"
PUBLIC_SEED_TAG = "lane_d_public"
PUBLIC_WINDOWS_PER_SOURCE = 5000
PUBLIC_MIN_HISTORY = 128
PUBLIC_MAX_HISTORY = 131072
DROP_REASONS = ("public_nonfinite_target", "public_short_history", "public_no_channel",
                "public_no_scale")
# The signed report's reason for a surviving public window that is not judged
# (schema ``lane-d-report/1``, a closed enum). Owner 2026-11-27 it named the
# equal-count cell balance; owner 2026-11-30 it names the size rule
# (:func:`keep_public`). The data never decides it: only the block hash does.
BALANCE_DROP = "public_cell_balance"
KEEP_DROP = BALANCE_DROP
# Owner 2026-11-30: the public half judges exactly this many windows.
PUBLIC_KEEP_TOTAL = 5000
# owner 2027-01-02: the keep rule with extra (fixed-quota) sources in force;
# recorded in extensions.public_keep and echoed by the eval hosts
KEEP_DISPLACEMENT = "proportional"
PUBLIC_KEEP_SCHEMA = "lane-d-public-keep/1"
# The report's ``extensions`` key the rule is recorded under (logged; the
# judged set itself is the signed drawn-minus-dropped window list).
PUBLIC_KEEP_EXTENSION = "public_keep"
# A history's finite suffix must hold one model patch to be forecast at all.
PUBLIC_MIN_FINITE_HISTORY = PATCH_POINTS


def public_seed(boundary_block_hash: str, source: str) -> str:
    return f"{boundary_block_hash}:{PUBLIC_SEED_TAG}:{source}"


def keep_quotas(series: Mapping[str, int], total: int = PUBLIC_KEEP_TOTAL,
                fixed: Mapping[str, int] | None = None) -> dict[str, int]:
    """``total`` judged windows split between the sources in proportion to
    their number of series (largest remainder, ties by source name).

    ``fixed`` (owner 2027-01-02, the extra historical sources; ``None`` or
    empty = the rule above, byte for byte): ``{source: quota}`` of sources
    with a set quota (:func:`~cascade.eval.lane_d_public_extra.
    extra_fixed_quotas`); the other sources split ``total - sum(fixed)`` by
    their number of series as above."""
    if fixed:
        fx = {str(k): int(v) for k, v in fixed.items()}
        if set(fx) - {str(k) for k in series} or min(fx.values()) < 0 \
                or sum(fx.values()) > int(total):
            raise ValueError(f"keep_quotas: fixed quotas {fx!r} invalid for {dict(series)!r}")
        rest = {str(k): int(v) for k, v in series.items() if str(k) not in fx}
        out = dict(fx)
        if rest:
            out.update(keep_quotas(rest, int(total) - sum(fx.values())))
        return dict(sorted(out.items()))
    n = {str(k): int(v) for k, v in series.items()}
    whole = sum(n.values())
    if not n or min(n.values()) < 0 or whole <= 0 or int(total) < 0:
        raise ValueError(f"keep_quotas: series counts {n!r} / total {total!r} invalid")
    quota = {k: int(total) * v // whole for k, v in n.items()}
    left = int(total) - sum(quota.values())
    for k in sorted(n, key=lambda k: (-(int(total) * n[k] % whole), k))[:left]:
        quota[k] += 1
    return dict(sorted(quota.items()))


def _keep_rank(seed: str, window_id: str) -> tuple[str, str]:
    return hashlib.sha256(f"{seed}:{window_id}".encode()).hexdigest(), window_id


def _by_source(windows: list[dict], quota_sources) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = {}
    for w in windows:
        src = str(w["window_id"]).split(":", 1)[0]
        if src not in quota_sources:
            raise ValueError(f"keep_public: window {w['window_id']!r} is of no drawn source")
        by.setdefault(src, []).append(w)
    return by


def _series_keep(by: Mapping[str, list[dict]], seed: str, quota: Mapping[str, int],
                 total: int) -> set[str]:
    """The 2026-11-30 rule: each source its quota by keep rank, a short
    source filled from the other sources' next windows in the same order."""
    keep: set[str] = set()
    spare: list[str] = []
    for src in sorted(by):
        ranked = sorted((w["window_id"] for w in by[src]), key=lambda i: _keep_rank(seed, i))
        keep.update(ranked[:quota[src]])
        spare += ranked[quota[src]:]
    short = int(total) - len(keep)
    if short > 0:
        keep.update(sorted(spare, key=lambda i: _keep_rank(seed, i))[:short])
    return keep


def keep_plan(windows: list[dict], *, boundary_block_hash: str, series: Mapping[str, int],
              total: int = PUBLIC_KEEP_TOTAL, fixed: Mapping[str, int]) -> dict:
    """Owner 2027-01-02 (proportional displacement, module docstring): the
    per-source keep counts with extra sources in force. ``windows`` are the
    surviving drawn windows, ``fixed`` the extra sources' quotas (non-empty).
    ``{"reference": {base source: kept with the extras off}, "quota":
    {source: kept}}``; the base quotas never exceed the reference and sum to
    ``min(sum(reference), total - extras kept)``."""
    quota0 = keep_quotas(series, total, fixed)          # validates fixed
    fx = {str(k): int(v) for k, v in fixed.items()}
    by = _by_source(windows, quota0)
    base_series = {str(k): int(v) for k, v in series.items() if str(k) not in fx}
    ref = {k: 0 for k in base_series}
    if base_series and sum(base_series.values()) > 0:
        seed = public_seed(str(boundary_block_hash), "keep")
        base_by = {k: v for k, v in by.items() if k in base_series}
        for wid in _series_keep(base_by, seed, keep_quotas(base_series, total), total):
            ref[wid.split(":", 1)[0]] += 1
    extra = {k: min(len(by.get(k, ())), q) for k, q in fx.items()}
    room = min(sum(ref.values()), int(total) - sum(extra.values()))
    base = (keep_quotas(ref, room) if room > 0 and sum(ref.values()) > 0
            else {k: 0 for k in ref})
    return {"reference": dict(sorted(ref.items())),
            "quota": dict(sorted({**base, **extra}.items()))}


def keep_public(windows: list[dict], *, boundary_block_hash: str, series: Mapping[str, int],
                total: int = PUBLIC_KEEP_TOTAL,
                fixed: Mapping[str, int] | None = None) -> tuple[list[dict], list[dict]]:
    """Owner 2026-11-30: the public half's judged set. ``windows`` are the
    drawn windows that survived the data rules (``{window_id, ...}``, the
    source is the id's first field); ``series`` is every drawn source's
    number of series. Each source keeps its :func:`keep_quotas` share, its
    windows ranked by ``sha256(<block hash>:lane_d_public:keep:<window_id>)``;
    what a source cannot fill is taken from the other sources' next windows
    in the same order, so the set holds exactly ``total`` windows whenever
    that many survive (all of them otherwise).
    ``fixed`` (owner 2027-01-02): the extra sources' set quotas, each a CAP
    (their windows past it never fill another source's shortfall); the base
    sources are displaced in proportion to their keep with the extras off
    (:func:`keep_plan`). ``None`` = as before, byte for byte.
    ``(kept, [{window_id, reason: KEEP_DROP}])``, both by window id."""
    seed = public_seed(str(boundary_block_hash), "keep")
    if fixed:
        quota = keep_plan(windows, boundary_block_hash=boundary_block_hash, series=series,
                          total=total, fixed=fixed)["quota"]
        keep: set[str] = set()
        for src, ws in sorted(_by_source(windows, quota).items()):
            ranked = sorted((w["window_id"] for w in ws), key=lambda i: _keep_rank(seed, i))
            keep.update(ranked[:quota[src]])
    else:
        quota = keep_quotas(series, total)
        keep = _series_keep(_by_source(windows, quota), seed, quota, total)
    kept = sorted((w for w in windows if w["window_id"] in keep), key=lambda w: w["window_id"])
    gone = sorted(({"window_id": w["window_id"], "reason": KEEP_DROP} for w in windows
                   if w["window_id"] not in keep), key=lambda x: x["window_id"])
    return kept, gone


def keep_record(*, boundary_block_hash: str, series: Mapping[str, int], kept: list[dict],
                total: int = PUBLIC_KEEP_TOTAL, fixed: Mapping[str, int] | None = None,
                plan: Mapping | None = None) -> dict:
    """The rule as applied, for the report's ``extensions`` (plain JSON).
    ``fixed`` given (owner 2027-01-02) needs ``plan`` (:func:`keep_plan` over
    the same surviving windows) and adds ``"fixed"``, ``"displacement":
    KEEP_DISPLACEMENT`` and ``"reference"`` (the base sources' keep with the
    extras off); ``"quota"`` is then the plan's. Absent, the record is byte
    for byte as before."""
    got: dict[str, int] = {str(k): 0 for k in series}
    for w in kept:
        got[str(w["window_id"]).split(":", 1)[0]] += 1
    if fixed and plan is None:
        raise ValueError("keep_record: fixed quotas need the keep plan")
    rec = {"schema": PUBLIC_KEEP_SCHEMA, "total": int(total),
           "seed": public_seed(str(boundary_block_hash), "keep"),
           "series": {str(k): int(v) for k, v in sorted(series.items())},
           "quota": (dict(plan["quota"]) if fixed else keep_quotas(series, total)),
           "kept": dict(sorted(got.items())),
           "reason": KEEP_DROP}
    if fixed:
        rec["fixed"] = {str(k): int(v) for k, v in sorted(fixed.items())}
        rec["displacement"] = KEEP_DISPLACEMENT
        rec["reference"] = {str(k): int(v) for k, v in sorted(plan["reference"].items())}
    return rec


def draw_series(draws) -> dict[str, int] | None:
    """``{source: number of series}`` of a settlement's draws, or ``None``
    when a draw does not carry it (a draw made by an older release)."""
    out = {}
    for d in draws:
        n = d.get("n_series")
        if type(n) is not int or n < 0:
            return None
        out[str(d["source"])] = n
    return out or None


def series_slots(length: int, horizon: int, min_history: int) -> int:
    return max(0, (int(length) - int(min_history)) // int(horizon))


def _hint(seed: str, kind: str, ordinal: int, r: int) -> int:
    return int(hashlib.sha256(f"{seed}:{kind}:{ordinal}:{r}".encode()).hexdigest(), 16)


def pick_cut(seed: str, ordinal: int, r: int, length: int, horizon: int, min_history: int,
             multi: bool, used: list[int]) -> int:
    """The cut of series ``ordinal`` in round ``r`` (module docstring, step
    4). ``used``: the cuts already drawn from it (multi-window only)."""
    L, h, m = int(length), int(horizon), int(min_history)
    if not multi:
        return m + _hint(seed, "cut", ordinal, 1) % (L - h - m + 1)
    k = series_slots(L, h, m)
    o = _hint(seed, "offset", ordinal, 0) % (L - m - k * h + 1)
    taken = set(used)      # built ONCE: a long series has ~L/h slots (a million at 69M points)
    unused = [c for c in range(m + o, m + o + k * h, h) if c not in taken]
    return unused[_hint(seed, "slot", ordinal, r) % len(unused)]


def cell_of(row: Mapping) -> str:
    return f"{row['family']}|{row['freq']}"


def series_band(seed: str, row: Mapping, bands, *, min_history: int,
                max_horizon: int) -> tuple[str, int] | None:
    """Owner 2026-11-27: the series' drawn band and its ``h``: uniform over
    the GIFT-Eval bands of its ``freq`` that fit its length (at least one
    target slot after ``min_history``; the whole history is public, so every
    band that fits is allowed), by ``H(":band:", ordinal, 0)``; ``None``
    when none fits."""
    from ..shared.lane_d_horizons import bands_for

    fits = [(b, h) for b, h in bands_for(row["freq"], bands, max_horizon=max_horizon).items()
            if series_slots(row["length"], h, min_history) >= 1]
    if not fits:
        return None
    return fits[_hint(seed, "band", int(row["ordinal"]), 0) % len(fits)]


class _Cell:
    """One draw cell's members as compact columns (:func:`draw_public`)."""

    __slots__ = ("bands", "chans", "hs", "lens", "ords")

    def __init__(self):
        self.ords = array("q")
        self.lens = array("q")
        self.hs = array("q")
        self.bands = array("B")
        self.chans = array("q")

    def add(self, ordinal: int, length: int, h: int, band: int, chans: int = 1) -> None:
        self.ords.append(ordinal)
        self.lens.append(length)
        self.hs.append(h)
        self.bands.append(band)
        self.chans.append(chans)


# ── owner 2027-01-01: the storage-weighted draw (default off) ───────────────
#
# ``[lane_d] public_min_values_per_window = V > 0`` replaces step 4 (the picks)
# of the draw; slots, bands, cells, capacity, the split quota, the cuts and the
# window ids are the same code. Each series' expected number of drawn windows
# is its share of its cell's even-split quota (the deployed rule's
# expectation, ``b = quota * w / capacity``, ``w`` = its slots with
# ``multi_window``, else 1), capped at its stored size over ``V``:
#
#     pi = min(lam * b, w, length * channels / V),  sum(pi) = sum(quota)
#
# (``lam >= 1`` re-spreads what the cap removes over the other series; every
# cap when they cannot hold the quota). So no series is drawn more often than
# once per ``V`` of its stored values. The drawn series are a systematic
# sample of ``pi``: series ordered by the top 64 bits of ``H(":order:",
# ordinal, 0)`` (ties by ordinal), one start ``u = H(":start:", 0, 0) /
# 2**256``, a series taking as many windows as integers ``u + j`` fall in its
# stretch of the running sum (the running count capped at ``sum(quota)``); its
# cuts are rounds ``1 .. k`` of :func:`pick_cut`. The source's ``quota`` is then
# the drawn count per cell. Plain float64 in a fixed order (numpy cumsum / elementwise only), so any
# auditor re-derives it from the index alone.
PUBLIC_DRAW_EXTENSION = "public_draw"
PUBLIC_DRAW_SCHEMA = "lane-d-public-draw/1"
STORAGE_RULE = "storage_cap/1"


def storage_inclusion(base, ceiling, n: float) -> tuple[np.ndarray, float | None]:
    """``(pi, lam)``: ``pi = min(lam * base, ceiling)`` summing to ``n``
    (``base > 0``), solved exactly over the sorted breakpoints; every
    ``ceiling`` (``lam = None``) when they sum to at most ``n``."""
    b = np.asarray(base, dtype=np.float64)
    u = np.asarray(ceiling, dtype=np.float64)
    if b.size == 0 or float(n) <= 0.0:
        return np.zeros(b.size), None
    if float(np.cumsum(u)[-1]) <= float(n):
        return u.copy(), None
    t = u / b
    order = np.argsort(t, kind="stable")
    t = t[order]
    run = u[order]
    np.cumsum(run, out=run)                       # sequential: the same sums as a copy
    capped = np.empty_like(run)
    capped[0] = 0.0
    capped[1:] = run[:-1]
    del run
    rest = b[order]
    np.cumsum(rest[::-1], out=rest[::-1])
    del order
    capped -= float(n)
    capped /= rest                  # -(lam_j): (capped_j - n) / rest_j
    del rest
    capped = -capped
    j = int(np.argmax(capped <= t))
    lam = float(capped[j])
    del capped, t
    return np.minimum(lam * b, u), lam


def systematic_hits(pi, keys, ordinals, start: float, most, total: int | None = None
                    ) -> np.ndarray:
    """Windows per series of a systematic sample of ``pi`` in ``(keys,
    ordinals)`` order from ``start`` in ``[0, 1)``, never above ``most`` and
    (the running count capped at ``total``) never more than ``total`` in all."""
    order = np.lexsort((np.asarray(ordinals), np.asarray(keys)))
    run = np.cumsum(np.asarray(pi, dtype=np.float64)[order])
    hi = np.ceil(run - float(start))
    if total is not None:
        hi = np.minimum(hi, float(total))
    lo = np.concatenate([[0.0], hi[:-1]])
    out = np.zeros(len(order), dtype=np.int64)
    out[order] = (hi - lo).astype(np.int64)
    return np.minimum(out, np.asarray(most, dtype=np.int64))


# ── owner 2027-01-01: the balanced storage draw (default off) ──────────────
#
# On top of the storage rule (``public_min_values_per_window = V > 0``),
# ``[lane_d] public_freq_floor = f > 0`` with ``public_floor_min_values = Vf``
# (frequency floors; a pure function of the index: no state, no score): each
# frequency class of the source (GIFT-Eval base unit: sub-hourly, hourly,
# daily, weekly, monthly, quarterly, yearly; :data:`FREQ_CLASSES`) draws, in
# expectation, at least
#
#     F_c = min(f * n, sum_{i in c} min(w_i, L_i * C_i / Vf))
#
# windows: the floor is bounded by what the class can supply at one window
# per ``Vf`` stored values, so a tiny class is never drawn more densely than
# that (a bank of the whole class covers at most its ``F_c`` windows). A
# class under its floor takes exactly ``F_c``, spread by stored size
# (``pi_i = min(g * L_i * C_i, w_i, L_i * C_i / Vf)``, the fill with the
# lowest windows per stored value), and the other classes share the rest by
# the storage rule; repeated until no class is under its floor (at most one
# round per class). Classes falling under together are floored in the same
# round, so the result does not depend on class order.
#
# The picks are then the storage rule's systematic sample, unchanged.
BALANCE_RULE = "storage_balance/1"
FREQ_CLASSES = ("subhourly", "hourly", "daily", "weekly", "monthly", "quarterly", "yearly")
_BASE_CLASS = {"S": 0, "T": 0, "H": 1, "D": 2, "W": 3, "M": 4, "Q": 5, "A": 6}


def freq_class_id(freq) -> int:
    """The index in :data:`FREQ_CLASSES` of a ``freq`` (GIFT-Eval base
    unit), ``-1`` when it has none (never floored)."""
    from ..shared.lane_d_horizons import gift_base_freq

    return _BASE_CLASS.get(gift_base_freq(freq) or "", -1)


def class_floors(klass, most, size, n: float, *, floor_share: float,
                 floor_min_values: int) -> dict[int, float]:
    """``{class: F_c}`` (module comment above) for the classes present."""
    k = np.asarray(klass, dtype=np.int64)
    supply = np.minimum(np.asarray(most, dtype=np.float64),
                        np.asarray(size, dtype=np.float64) / float(floor_min_values))
    out = {}
    for c in sorted({int(x) for x in np.unique(k) if x >= 0}):
        out[c] = min(float(floor_share) * float(n), float(supply[k == c].sum()))
    return out


def balanced_inclusion(base, ceiling, size, most, klass, n: float, *, floor_share: float,
                       floor_min_values: int) -> tuple[np.ndarray, float | None, dict]:
    """``(pi, lam, floors)``: the storage rule's ``pi = min(lam * base,
    ceiling)`` with the frequency floors (module comment above); ``floors``
    = ``{class: F_c}`` of the classes that took their floor. ``base > 0``
    everywhere; ``most`` = ``w`` (the ceiling before the storage cap)."""
    b = np.asarray(base, dtype=np.float64)
    u = np.asarray(ceiling, dtype=np.float64)
    sz = np.asarray(size, dtype=np.float64)
    top = np.asarray(most, dtype=np.float64)
    k = np.asarray(klass, dtype=np.int64)
    want = class_floors(k, top, sz, n, floor_share=floor_share,
                        floor_min_values=floor_min_values)
    fmax = np.minimum(top, sz / float(floor_min_values))
    pi = np.zeros(b.size)
    floored: dict[int, float] = {}
    lam = None
    while True:
        fixed = np.isin(k, np.asarray(sorted(floored), dtype=np.int64))
        rest = max(0.0, float(n) - sum(floored.values()))
        free = ~fixed
        if free.any():
            got, lam = storage_inclusion(b[free], u[free], rest)
            pi[free] = got
            del got
        new = [c for c, f in want.items()
               if c not in floored and float(pi[k == c].sum()) < f * (1.0 - 1e-12)]
        if not new:
            break
        for c in new:
            sel = k == c
            pi[sel] = storage_inclusion(sz[sel], fmax[sel], want[c])[0]
            floored[c] = want[c]
    return pi, lam, floored


def _storage_picks(cells: dict, caps: dict, quota: dict, *, seed: str, multi: bool,
                   min_history: int, values_per_window: int, floor_share: float = 0.0,
                   floor_min_values: int = 0):
    """Step 4 under the storage rule (see above): ``(picks, picked, quota,
    record)`` in :func:`draw_public`'s shapes. Memory: GiftEvalPretrain has
    3.2M drawable series, so the cells' columns are moved into lean arrays
    (int32 / int16 / uint8 where the value fits) and emptied, and every
    temporary is freed as soon as it is used (the caller drops ``cells``)."""
    m, v = int(min_history), int(values_per_window)
    names = sorted(cells)
    target = int(sum(int(quota.get(k, 0)) for k in names))
    if not names:
        return {}, {}, dict(quota), {"rule": STORAGE_RULE, "min_values_per_window": v,
                                     "target": 0, "drawn": 0, "capped": 0, "lambda": None}
    n_all = sum(len(cells[k].ords) for k in names)
    o = np.empty(n_all, dtype=np.int32)
    L = np.empty(n_all, dtype=np.int64)
    hw = np.empty(n_all, dtype=np.int32)
    bid = np.empty(n_all, dtype=np.uint8)
    w = np.empty(n_all, dtype=np.int64)
    base = np.empty(n_all, dtype=np.float64)
    ceiling = np.empty(n_all, dtype=np.float64)
    cix = np.empty(n_all, dtype=np.int32)
    floors_on = float(floor_share or 0.0) > 0.0
    sizes = np.empty(n_all, dtype=np.float64) if floors_on else None
    klass = np.empty(n_all, dtype=np.int8) if floors_on else None
    at = 0
    for ci, name in enumerate(names):
        cell = cells[name]
        k = len(cell.ords)
        sl = slice(at, at + k)
        L[sl] = np.frombuffer(cell.lens, dtype=np.int64)
        hw[sl] = np.frombuffer(cell.hs, dtype=np.int64)
        o[sl] = np.frombuffer(cell.ords, dtype=np.int64)
        bid[sl] = np.frombuffer(cell.bands, dtype=np.uint8)
        w[sl] = np.maximum(0, (L[sl] - m) // hw[sl]) if multi else 1
        base[sl] = float(quota.get(name, 0)) * w[sl].astype(np.float64) \
            / float(max(1, int(caps[name])))
        size = L[sl].astype(np.float64) * np.maximum(1, np.frombuffer(cell.chans,
                                                                      dtype=np.int64))
        ceiling[sl] = np.minimum(w[sl].astype(np.float64), size / float(v))
        if floors_on:
            sizes[sl] = size
            klass[sl] = freq_class_id(name.rsplit("|", 1)[1])
        cix[sl] = ci
        for col in ("ords", "lens", "hs", "bands", "chans"):
            setattr(cell, col, array(getattr(cell, col).typecode))
        at += k
    live = base > 0.0
    lam = None
    floors: dict[int, float] = {}
    if floors_on:
        # the balanced draw's frequency floors (owner 2027-01-01, above)
        pi = np.zeros(n_all)
        if live.any():
            most = w[live].astype(np.float64)
            got, lam, floors = balanced_inclusion(
                base[live], ceiling[live], sizes[live], most, klass[live], target,
                floor_share=float(floor_share), floor_min_values=int(floor_min_values))
            pi[live] = got
            del got, most
    elif live.all():
        pi, lam = storage_inclusion(base, ceiling, target)
    else:
        pi = np.zeros(n_all)
        if live.any():
            got, lam = storage_inclusion(base[live], ceiling[live], target)
            pi[live] = got
            del got
    capped = int(np.sum((ceiling < w) & (pi >= ceiling) & live))
    by_class = None
    if floors_on:
        by_class = {FREQ_CLASSES[c]: round(float(pi[klass == c].sum()), 6)
                    for c in sorted({int(x) for x in np.unique(klass) if x >= 0})}
        del sizes, klass
    del base, ceiling, live
    keys = np.fromiter((_hint(seed, "order", int(x), 0) >> 192 for x in o),
                       dtype=np.uint64, count=n_all)
    start = _hint(seed, "start", 0, 0) / float(2 ** 256)
    hits = systematic_hits(pi, keys, o, start, w, total=target)
    del keys, pi, w
    picks: dict[int, list[int]] = {}
    picked: dict[int, tuple[int, int]] = {}
    drawn = np.zeros(len(names), dtype=np.int64)
    for i in np.flatnonzero(hits):
        oi, Li, hi_ = int(o[i]), int(L[i]), int(hw[i])
        for r in range(1, int(hits[i]) + 1):
            picks.setdefault(oi, []).append(
                pick_cut(seed, oi, r, Li, hi_, m, multi, picks.get(oi, [])))
        picked[oi] = (hi_, int(bid[i]))
        drawn[int(cix[i])] += int(hits[i])
    got_quota = {name: int(drawn[ci]) for ci, name in enumerate(names)}
    rec = {"rule": STORAGE_RULE, "min_values_per_window": v, "target": target,
           "drawn": int(hits.sum()), "capped": capped, "lambda": lam}
    if floors_on:
        rec["rule"] = BALANCE_RULE
        rec["freq_floor"] = float(floor_share)
        rec["floor_min_values"] = int(floor_min_values)
        rec["floors"] = {FREQ_CLASSES[c]: round(f, 6) for c, f in sorted(floors.items())}
        rec["expected_by_class"] = by_class
    return picks, picked, got_quota, rec


def draw_public(index_dir, *, source: str, boundary_block_hash: str, horizon: int,
                n_windows: int = PUBLIC_WINDOWS_PER_SOURCE,
                min_history: int = PUBLIC_MIN_HISTORY, bands=None,
                max_horizon: int = 2048, min_values_per_window: int = 0,
                freq_floor: float = 0.0, floor_min_values: int = 0) -> dict:
    """The settlement's public draw for ``source`` from its index at
    ``index_dir`` (two streaming passes: cells, then the drawn rows). Plain
    JSON; ``windows`` sorted by ``window_id``.

    ``bands`` (owner 2026-11-27; ``None`` = every window at ``horizon``):
    each series first draws its band (:func:`series_band`); its slots,
    capacity and cuts then use that band's ``h`` (the record's ``horizon``
    stays ``[lane_d] horizon``; each window carries its ``h`` and ``band``).

    ``min_values_per_window`` (owner 2027-01-01, ``[lane_d]
    public_min_values_per_window``; 0 = off, the draw byte for byte as
    before): the storage-weighted picks (:func:`_storage_picks`); the draw
    then also carries ``storage`` (the rule as applied, never signed).

    ``freq_floor`` / ``floor_min_values`` (owner 2027-01-01, ``[lane_d]
    public_freq_floor`` / ``public_floor_min_values``; 0 = off): the balanced
    storage draw's frequency floors (:func:`balanced_inclusion`), only with
    the storage rule on."""
    if float(freq_floor) > 0.0 and int(min_values_per_window) <= 0:
        raise ValueError("draw_public: the balanced draw needs min_values_per_window > 0")
    if float(freq_floor) > 0.0 and int(floor_min_values) < 1:
        raise ValueError("draw_public: freq_floor needs floor_min_values >= 1")
    spec = get_source(source)
    if spec is None:
        raise ValueError(f"draw_public: {source!r} is not a pinned source")
    manifest = load_manifest(index_dir)
    if manifest["source"] != source:
        raise ValueError(f"{index_dir}: index of {manifest['source']!r}, not {source!r}")
    h, m, multi = int(horizon), int(min_history), bool(spec.multi_window)
    seed = public_seed(str(boundary_block_hash), source)
    # 2026-12-26 (memory, the lane D step's box_budget_exceeded): each cell's
    # members are compact columns (ordinal, length, h, band), not a tuple and
    # a dict entry per series: GiftEvalPretrain's 3,356,339 rows held ~1.2 GB
    # of Python objects per draw, twice per settlement. Same draw: the index
    # streams in ordinal order (iter_index checks it), so a cell's members are
    # already sorted, and each round's ranking keeps only the ``remaining``
    # first (heapq.nsmallest is sorted(...)[:remaining], ties included).
    cells: dict[str, _Cell] = {}
    band_names: list[str] = []
    band_ids: dict[str, int] = {}
    n_series = 0
    for row in iter_index(index_dir):
        n_series += 1
        band, hw = None, h
        if bands:
            got = series_band(seed, row, bands, min_history=m, max_horizon=int(max_horizon))
            if got is None:
                continue
            band, hw = got
        if series_slots(row["length"], hw, m) >= 1:
            cell = cells.get(cell_of(row))
            if cell is None:
                cell = cells[cell_of(row)] = _Cell()
            if band is not None and band not in band_ids:
                band_ids[band] = len(band_names)
                band_names.append(band)
            cell.add(int(row["ordinal"]), int(row["length"]), int(hw),
                     0 if band is None else band_ids[band],
                     int(row.get("n_channels", 1) or 1))

    caps = {c: (sum(series_slots(L, hw, m) for L, hw in zip(cell.lens, cell.hs, strict=True))
                if multi else len(cell.ords)) for c, cell in cells.items()}
    quota = split_quota(caps, int(n_windows))
    picks: dict[int, list[int]] = {}
    picked: dict[int, tuple[int, int]] = {}       # ordinal -> (h, band id)
    storage = None
    if int(min_values_per_window) > 0:
        picks, picked, quota, storage = _storage_picks(
            cells, caps, quota, seed=seed, multi=multi, min_history=m,
            values_per_window=int(min_values_per_window), floor_share=float(freq_floor),
            floor_min_values=int(floor_min_values))
    for name in (sorted(cells) if storage is None else ()):
        cell = cells[name]
        remaining, r = int(quota.get(name, 0)), 1
        while remaining > 0:
            pool = (i for i, (o, L, hw) in enumerate(zip(cell.ords, cell.lens, cell.hs,
                                                         strict=True))
                    if len(picks.get(o, ())) == r - 1 and series_slots(L, hw, m) >= r)
            ranked = heapq.nsmallest(
                remaining, pool, key=lambda i, r=r, cell=cell: (
                    _hint(seed, "pick", cell.ords[i], r), cell.ords[i]))
            if not ranked:
                break
            for i in ranked:
                o, L, hw = cell.ords[i], cell.lens[i], cell.hs[i]
                cut = pick_cut(seed, o, r, L, hw, m, multi, picks.get(o, []))
                picks.setdefault(o, []).append(cut)
                picked[o] = (hw, cell.bands[i])
                remaining -= 1
            if not multi:
                break
            r += 1
    del cells
    windows = []
    for row in iter_index(index_dir):
        o = int(row["ordinal"])
        for cut in picks.get(o, ()):
            hw, bid = picked[o]
            windows.append({"window_id": f"{source}:{row['series_id']}:{cut}:h{hw}",
                            "ordinal": o, "series_id": row["series_id"],
                            "dataset": row["dataset"], "family": row["family"],
                            "freq": row["freq"], "cut": int(cut), "h": hw,
                            "length": int(row["length"]), "n_channels": int(row["n_channels"]),
                            **({"band": band_names[bid]} if bands else {})})
    windows.sort(key=lambda w: w["window_id"])
    return {"source": source, "repo": spec.repo, "revision": spec.revision,
            "index_sha256": manifest["index_sha256"], "files_sha256": manifest["files_sha256"],
            "seed": seed, "boundary_block_hash": str(boundary_block_hash),
            "n_windows": int(n_windows), "horizon": h, "min_history": m,
            "multi_window": multi, "capacity": dict(sorted(caps.items())),
            "quota": dict(sorted(quota.items())), "windows": windows,
            # owner 2026-11-30: the source's size, the keep rule's weight
            # (every index row; never part of the signed draw record)
            "n_series": n_series,
            **({"storage": storage} if storage is not None else {})}


def draw_rule_record(draws: list[dict]) -> dict | None:
    """The storage rule as applied, for the report's ``extensions``
    (:data:`PUBLIC_DRAW_EXTENSION`; plain JSON, never consensus), or
    ``None`` when no draw used it."""
    got = {str(d["source"]): dict(d["storage"]) for d in draws if d.get("storage")}
    if not got:
        return None
    vs = sorted({int(r["min_values_per_window"]) for r in got.values()})
    out = {"schema": PUBLIC_DRAW_SCHEMA, "rule": STORAGE_RULE,
           "min_values_per_window": vs[0] if len(vs) == 1 else vs,
           "sources": dict(sorted(got.items()))}
    bal = [r for r in got.values() if r.get("rule") == BALANCE_RULE]
    if bal:
        # owner 2027-01-01: the balanced storage draw's knobs (the same for
        # every source: one [lane_d] config)
        out["rule"] = BALANCE_RULE
        for k in ("freq_floor", "floor_min_values"):
            out[k] = bal[0][k]
    return out


def public_record(draws: list[dict], dropped: Mapping[str, list[dict]] | None = None) -> dict:
    """The signed report's ``public`` block (W7a): per source the pinned
    revision, ``index_sha256``, ``files_sha256``, the draw parameters and the
    drawn window ids (with their cell, cut and series length, so the audit
    re-derives the draw from the index), plus the windows dropped at read
    time (``{window_id, reason}``)."""
    keep = ("window_id", "ordinal", "family", "freq", "cut", "h", "length", "band")
    out = []
    for d in sorted(draws, key=lambda d: d["source"]):
        out.append({**{k: d[k] for k in ("source", "repo", "revision", "index_sha256",
                                          "files_sha256", "seed", "n_windows", "horizon",
                                          "min_history", "multi_window", "capacity", "quota")},
                    "windows": [{k: w[k] for k in keep if k in w} for w in d["windows"]],
                    "dropped": sorted((dict(x) for x in (dropped or {}).get(d["source"], [])),
                                      key=lambda x: x["window_id"])})
    return {"schema": PUBLIC_SCHEMA, "sources": out}


def seasonal_period(freq: str) -> int:
    f = str(freq)
    p = get_seasonality(f)
    if p == 1 and f[-1:].islower() and f[-1:] in "hdwts":
        p = get_seasonality(f[:-1] + f[-1].upper())
    return int(p)


def _finite_suffix(hist: np.ndarray) -> int:
    """Start index of the longest all-finite suffix (over every channel)."""
    ok = np.isfinite(hist).all(axis=0)
    bad = np.flatnonzero(~ok)
    return int(bad[-1]) + 1 if bad.size else 0


def _first_observed(hist: np.ndarray) -> int:
    """Index of the first column holding a finite value (in any channel)."""
    seen = np.flatnonzero(np.isfinite(hist).any(axis=0))
    return int(seen[0]) if seen.size else int(hist.shape[1])


def scale_history(history) -> np.ndarray:
    """The finite suffix of a window history: what the MASE scale is
    computed on (the pre-2026-12-01 window history, so MASE is unchanged)."""
    h = np.asarray(history, dtype=np.float64)
    h2 = h.reshape(1, -1) if h.ndim == 1 else h
    out = h2[:, _finite_suffix(h2):]
    return out[0] if h.ndim == 1 else out


def build_window(series: np.ndarray, w: Mapping, *, block_hash: str | None, max_channels: int,
                 min_history: int = PUBLIC_MIN_FINITE_HISTORY) -> tuple[dict | None, str | None]:
    """One drawn window from its ``(C, L)`` series: ``(window, None)`` or
    ``(None, drop reason)``. Deterministic in (data, block hash).

    Owner 2026-11-30: the target keeps its missing points (the scorers mask
    them) and the history is its finite suffix at whatever length it has, as
    long as it holds ``min_history`` points (one model patch).

    Owner 2026-12-01: that rule still decides the drop, but a kept window
    carries its whole history (NaN included, leading all-missing columns
    trimmed); the scorer masks the missing points."""
    a = np.asarray(series, dtype=np.float64)
    a = a.reshape(1, -1) if a.ndim == 1 else a
    cut, h = int(w["cut"]), int(w["h"])
    hist = a[:, max(0, cut - PUBLIC_MAX_HISTORY):cut]
    tgt = a[:, cut:cut + h]
    base = {"window_id": w["window_id"], "series_id": w["series_id"],
            "source": str(w["window_id"]).split(":", 1)[0], "family": w["family"],
            "freq": w["freq"], "seasonal_period": seasonal_period(w["freq"])}
    if tgt.shape[1] != h:
        return None, "public_nonfinite_target"
    rec = None
    if a.shape[0] >= 2:
        # A channel with no target point at all cannot be scored: it leaves
        # with the empty channels (F2's rule reads the history), unless that
        # is every channel (then the window has no target).
        dead = ~np.isfinite(tgt).any(axis=1)
        if dead.any() and not dead.all():
            hist = hist.copy()
            hist[dead] = np.nan
        pick = window_pick({**base, "history": hist, "target": tgt}, block_hash, max_channels)
        if pick is None or not pick.scorable:
            return None, "public_no_channel"
        sliced = apply_pick({**base, "history": hist, "target": tgt}, pick)
        if sliced is None:
            return None, "public_no_channel"
        rec = channel_record(pick)
        hist = np.atleast_2d(sliced["history"])
        tgt = np.atleast_2d(sliced["target"])
    seen = np.isfinite(tgt)
    if not seen.any():
        return None, "public_nonfinite_target"
    if hist.shape[1] - _finite_suffix(hist) < int(min_history):
        return None, "public_short_history"
    hist = hist[:, _first_observed(hist):]
    # owner 2026-12-28: "no scale" is lane D's one zero-target rule (all
    # zero, or all float32 denormals: target_has_scale) on every channel.
    from ..eval.lane_d_scorer import target_has_scale

    if not (np.where(seen, np.abs(tgt), 0.0).sum(axis=1) > 0).any() \
            or not target_has_scale(tgt).any():
        return None, "public_no_scale"
    uni = hist.shape[0] == 1
    return {**base, "history": hist[0].copy() if uni else hist.copy(),
            "target": tgt[0].copy() if uni else tgt.copy(), "channels": rec}, None


def _ordered_map(fn, items: list, workers: int):
    """``fn`` over ``items`` on at most ``workers`` threads, yielded in
    ``items`` order with at most ``2 * workers`` results in flight (bounded
    memory). The first exception cancels what has not started and is
    raised."""
    if workers <= 1 or len(items) <= 1:
        for x in items:
            yield fn(x)
        return
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    ex = ThreadPoolExecutor(max_workers=int(workers))
    pending: deque = deque()
    it = iter(items)
    try:
        for x in it:
            pending.append(ex.submit(fn, x))
            if len(pending) >= 2 * int(workers):
                break
        while pending:
            got = pending.popleft().result()
            for x in it:
                pending.append(ex.submit(fn, x))
                break
            yield got
    finally:
        for f in pending:
            f.cancel()
        ex.shutdown(wait=True, cancel_futures=True)


def read_public_windows(draw: dict, *, index_dir, data_root=None, block_hash: str | None,
                        max_channels: int, reader=None,
                        workers: int = 1) -> tuple[list[dict], list[dict]]:
    """Read ONLY the drawn series of ``draw`` and build its windows:
    ``(windows, dropped)``, both in ``window_id`` order. The series come
    from ``reader(row) -> (C, L)`` when given (the Hippius mirror,
    :meth:`cascade.eval.lane_d_public_mirror.PublicMirror.reader`), else
    from the local mirror at ``data_root``. Needs ``pyarrow`` (the eval host
    / builder, never the box). ``index_dir`` is the source's index (the one
    ``draw`` was drawn from). ``workers > 1`` reads that many series at once
    (a bounded thread pool; the result is identical to the serial read: the
    windows, the drops and their order depend on the data only)."""
    if reader is None and data_root is None:
        raise ValueError("read_public_windows: a data_root or a reader is required")
    source = draw["source"]
    by_series: dict[str, list[dict]] = {}
    for w in draw["windows"]:
        by_series.setdefault(w["series_id"], []).append(w)
    rows = {}
    want = {int(w["ordinal"]) for w in draw["windows"]}
    if load_manifest(index_dir)["index_sha256"] != draw["index_sha256"]:
        raise ValueError(f"{index_dir}: not the index the draw was made from")
    for row in iter_index(index_dir):
        if int(row["ordinal"]) in want:
            rows[row["series_id"]] = row
    windows, dropped = [], []
    sids = sorted(by_series)

    def load(sid):
        # The windows are cut ON the reader thread and only they leave it: a
        # series can be 550 MB (rmisc), and the ordered map keeps 2 x workers
        # results in flight — whole series there peaked the eval host at
        # 37 GB (settlement 9608400). Same windows, same drops, same order.
        row = rows[sid]
        series = (reader(row) if reader is not None
                  else read_series(data_root, row, source=source))
        return [build_window(series, w, block_hash=block_hash, max_channels=max_channels)
                for w in by_series[sid]]

    for sid, built in zip(sids, _ordered_map(load, sids, int(workers)), strict=True):
        for w, (win, why) in zip(by_series[sid], built, strict=True):
            if win is None:
                dropped.append({"window_id": w["window_id"], "reason": why})
            else:
                windows.append(win)
    windows.sort(key=lambda w: w["window_id"])
    dropped.sort(key=lambda d: d["window_id"])
    return windows, dropped


def score_public_windows(windows: list[dict], forecasts: Mapping[str, Mapping]) -> dict:
    """Per-source per-window scores through F2's per-window API:
    ``{digest: {source: [{window_id, family, crps, mase}]}}`` (windows in
    ``window_id`` order). Every digest must forecast every window (the same
    windows for KING_D, the house and every challenger); a missing or
    malformed forecast is a ``ValueError``."""
    from ..eval.lane_d_scorer import score_window

    out: dict[str, dict[str, list[dict]]] = {}
    ordered = sorted(windows, key=lambda w: w["window_id"])
    for dg in sorted(forecasts):
        fc = forecasts[dg]
        per: dict[str, list[dict]] = {}
        for w in ordered:
            if w["window_id"] not in fc:
                raise ValueError(f"{dg}: no forecast for public window {w['window_id']}")
            crps, mase = score_window(np.asarray(fc[w["window_id"]], dtype=np.float64),
                                      w["target"], scale_history(w["history"]),
                                      int(w["seasonal_period"]))
            per.setdefault(w["source"], []).append(
                {"window_id": w["window_id"], "family": w["family"], "crps": float(crps),
                 "mase": float(mase)})
        out[dg] = per
    return out


__all__ = ["BALANCE_DROP", "DROP_REASONS", "KEEP_DROP", "PUBLIC_DRAW_EXTENSION",
           "PUBLIC_DRAW_SCHEMA", "PUBLIC_KEEP_EXTENSION", "STORAGE_RULE",
           "BALANCE_RULE", "FREQ_CLASSES", "balanced_inclusion", "class_floors",
           "freq_class_id",
           "draw_rule_record", "storage_inclusion", "systematic_hits",
           "PUBLIC_KEEP_SCHEMA", "PUBLIC_KEEP_TOTAL", "PUBLIC_MAX_HISTORY",
           "PUBLIC_MIN_FINITE_HISTORY", "PUBLIC_MIN_HISTORY", "PUBLIC_SCHEMA",
           "PUBLIC_SEED_TAG", "PUBLIC_WINDOWS_PER_SOURCE", "build_window", "cell_of",
           "draw_public", "draw_series", "KEEP_DISPLACEMENT", "keep_plan", "keep_public",
           "keep_quotas", "keep_record",
           "pick_cut", "public_record", "public_seed", "read_public_windows", "scale_history",
           "series_band", "score_public_windows", "seasonal_period", "series_slots"]
