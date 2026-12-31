"""Lane B Track A paired judging and the single-target verdict row (box
side, numpy only; targets, baseline and scoring never leave the box).

Statistic (the lane D one, reused): per window the clamped log-ratio of the
geomean score ``sqrt(crps * mase)`` of the bar (sitting arch king, else the
lane D king) over the entry (``cascade.eval.bootstrap.clamped_log_ratios``),
the cluster bootstrap by source with the studentised LCB
(``parts_maxt_lcbs``, one member, one part), on the gain scale
``1 - exp(-L)``.

BASE-MODEL SCORE (owner 2026-12-09, ``statistic = "base_skill"``): per window
``x = 0.5 * clip((crps_bar - crps_ent) / max(crps_base, base_floor * crps_bar))
+ 0.5 * clip(mase_bar - mase_ent)`` (both terms clipped to ``± base_clip``):
the CRPS gain in units of the pinned base model's CRPS on that window, and the
MASE gain in units of seasonal-naive error (MASE is already naive-scaled, so
it is never divided again). The gain scale is linear (``mean x``; the LCB is
the same cluster bootstrap, studentised, without the ``1 - exp(-L)`` map), so
``gain_margin`` 0.03 reads "3 % of the base model's error". The bar fault
rule is unchanged (``x = +base_clip``). The base model is ours: a non-finite
base forecast is a hard fail (retried), never a dropped window.

* GAIN (owner 2026-12-12) is the COMBINED statistic ``(1 - w) live + w
  public`` with ``w = [lane_b_arch] public_weight`` (0.75): ``target_lcb``
  is its two-part cluster-bootstrap LCB (:func:`combined_stat`, lane D
  rev6.18 A3's rule); the entry passes iff ``target_lcb >= gain_margin``
  (signed ``[lane_b] gain_margin``, 0.03) with a positive combined point
  gain. ``w = 0`` is the earlier live-only rule. The live half's own LCB is
  reported as ``live_lcb``;
* the PUBLIC half is ALSO a guard: its own LCB must be ``>= -tau_public``
  (the frozen satellite rule checks it);
* below ``min_target_windows`` windows / ``min_target_clusters`` sources the
  row is inconclusive (never passes);
* BLAME: the entry's own fault (NaN / inf, malformed output, timeout,
  build, MoE rule, caps) is a CHARGED LOSS (a conclusive failing row, never
  retried); a bar fault on a window counts as the bar losing that window at
  the clamp floor; "nobody judged" is never an outcome;
* HARD FAILS (no verdict row; our side, retried): ``n = 0`` live windows, an
  empty or partial public suite, an unscorable shape from the pod.

WINDOWS AS LANE D JUDGES THEM (owner 2026-12-11): every window is scored at
its own horizon ``h`` (lane D's GIFT bands, :func:`window_h`) over every
kept channel (a ``(C, h, 9)`` forecast of a ``(C, h)`` target through lane
D's ``score_window``: per-channel CRPS / MASE, then the channel mean), its
missing target points masked by lane D's scorers. Forecasts are ragged
(:func:`window_shapes`) and travel flat (:func:`pack` / :func:`unpack`).

AUGMENTATION GUARD (owner 2026-12-26, ``aug_guard_mode``; :func:`aug_guard`,
:mod:`.augment`): the verdict's own per-window statistic on augmented copies
of withheld public series; the public half is credited at ``min(public,
aug / aug_credit_div)`` in an extra combined LCB that must also reach
``gain_margin``. Main-only; it only ever turns a pass into a fail.

The row is a frozen-format SINGLE-TARGET lane B verdict row (no
``targets`` / ``gain_bar`` keys), so the frozen 890fe6d1
``_lane_b_row_verdict`` checks exactly ``passed => target_lcb >=
gain_margin and every guard / public LCB >= -tau``. :func:`frozen_row_problem`
re-runs that rule locally before a row is ever emitted.
"""

from __future__ import annotations

import contextlib
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from . import SLOT
from .config import ConsensusTerms

N_LEVELS = 9


class JobFailed(RuntimeError):
    """A hard fail: nothing is judged, nothing is paid; the job is retried
    (bounded by ``max_attempts``). ``code`` is stable for cascade-ops."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class HalfScores:
    """Per-window clamped log-ratios ``x`` (positive = the entry better) on
    the windows that could be scored, their clusters, the windows dropped
    (target without scale: nobody's fault) and the bar's window faults."""

    x: np.ndarray
    clusters: list
    dropped: int
    bar_faults: int
    statistic: str = "log_ratio"


STATISTICS = ("log_ratio", "base_skill")
# owner 2026-12-29 ~13:00: the disguised half's statistic (never a config
# value: the live and plain public halves keep ``statistic``)
TIMESTRAL = "timestral"


def window_h(w: Mapping, default: int | None = None) -> int:
    """A window's own horizon: its ``h`` (lane D's GIFT band rule, every
    band window carries one), else ``default`` (the fixed ``horizon`` rule
    of a pool loaded without bands)."""
    h = w.get("h", default)
    if h is None:
        raise ValueError(f"window {w.get('window_id')!r} has no h and no default horizon")
    return int(h)


def forecast_shape(history, h: int) -> tuple[int, ...]:
    """The forecast a window is scored from, as lane D's
    (:func:`cascade.eval.lane_d_channels.forecast_shape`): ``(h, 9)`` for a
    univariate history, ``(C, h, 9)`` for a ``(C, L)`` one (C >= 2). The
    row count is lane D's own :func:`~cascade.eval.lane_d_scorer.forecast_rows`."""
    from ..eval.lane_d_scorer import forecast_rows

    rows = forecast_rows([history])[0]
    return (int(h), N_LEVELS) if rows == 1 else (rows, int(h), N_LEVELS)


def window_shapes(windows: Sequence[Mapping], default_h: int | None = None
                  ) -> list[tuple[int, ...]]:
    return [_window_shape(w, default_h) for w in windows]


def _window_shape(w: Mapping, default_h: int | None) -> tuple[int, ...]:
    """:func:`forecast_shape` of one window; a spilled window
    (:class:`.pod_scores.SpilledRecord`) carries its row count, so its
    history is never read just for the shape."""
    rows = getattr(w, "forecast_rows", None)
    h = window_h(w, default_h)
    if rows is None:
        return forecast_shape(w["history"], h)
    return (int(h), N_LEVELS) if int(rows) == 1 else (int(rows), int(h), N_LEVELS)


class _Scorer:
    """One window's ``score_window`` of any forecast (:func:`score_half`):
    from the active verified pod table (:mod:`.pod_scores`) when it holds
    this window, scale flag and forecast bytes; else computed here exactly as
    before, the history (scaled for a public half) and the target read once,
    when first needed. ``ValueError`` as ``score_window``."""

    __slots__ = ("_w", "_h", "_public", "_args")

    def __init__(self, w: Mapping, h: int, public: bool) -> None:
        self._w, self._h, self._public, self._args = w, int(h), bool(public), None

    def __call__(self, q):
        from .pod_scores import current

        tab = current()
        if tab is not None:
            hit = tab.lookup(self._w, self._public, q)
            if hit is not None:
                return hit
        from ..eval.lane_d_scorer import score_window

        tgt, hist, sp = self.args()
        return score_window(_cut(q, tgt.shape[-1]), tgt, hist, sp)

    def args(self):
        if self._args is None:
            w = self._w
            hist = w["history"]
            if self._public:
                from ..validator.lane_d_public import scale_history

                hist = scale_history(hist)
            tgt = np.asarray(w["target"], dtype=np.float64)[..., :self._h]
            self._args = (tgt, hist, int(w["seasonal_period"]))
        return self._args


def pack(qs) -> np.ndarray:
    """Ragged per-window forecasts -> ONE ``(R, 9)`` float64 array (the
    ``forecasts.npz`` layout, ``laneb-arch-reply/2``): every window's
    ``(h, 9)`` or ``(C, h, 9)`` block flattened row-major (channel-major),
    in window order; ``R = sum C_i * h_i``. The box knows every window's
    shape (it built the request), so the flat array carries no index."""
    blocks = [np.asarray(q, dtype=np.float64).reshape(-1, N_LEVELS) for q in qs]
    return np.concatenate(blocks, axis=0) if blocks else np.zeros((0, N_LEVELS))


def unpack(flat, shapes: Sequence[tuple[int, ...]]) -> list[np.ndarray] | None:
    """:func:`pack` inverted for ``shapes``; ``None`` when ``flat`` does not
    hold exactly those blocks."""
    try:
        a = np.asarray(flat, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    sizes = [int(np.prod(s[:-1])) for s in shapes]
    if a.ndim != 2 or a.shape[1] != N_LEVELS or a.shape[0] != sum(sizes):
        return None
    out, at = [], 0
    for s, k in zip(shapes, sizes, strict=True):
        out.append(a[at:at + k].reshape(s))
        at += k
    return out


class LazyRows(Sequence):
    """One model's flat :func:`pack` forecasts in a STORED npz member, read
    per window from the file (``os.pread``) instead of all at once (owner
    2026-12-29, ``public_source = "lane_d_cut"``: ~5,000 public windows plus
    their aug / disguised copies, several models; box memory). ``q[i]`` is
    a fresh ``shapes[i]`` float64 array each time, the bytes :func:`unpack`
    would view. :meth:`open` returns None when the member is not a stored
    C-order ``(sum C_i * h_i, 9)`` float64 array (the caller then reads it
    whole, as before)."""

    def __init__(self, fd, offset: int, shapes, spans) -> None:
        self._fd, self._off = fd, int(offset)
        self._shapes = [tuple(int(x) for x in sh) for sh in shapes]
        self._spans = list(spans)

    @classmethod
    def open(cls, path, member: str, shapes) -> LazyRows | None:
        import struct
        import zipfile

        from numpy.lib import format as npf

        shapes = [tuple(int(x) for x in sh) for sh in shapes]
        with zipfile.ZipFile(path) as zf:
            try:
                zi = zf.getinfo(f"{member}.npy")
            except KeyError:
                return None
            if zi.compress_type != zipfile.ZIP_STORED:
                return None
            with zf.open(zi) as fh:
                ver = npf.read_magic(fh)
                read = npf.read_array_header_1_0 if ver == (1, 0) else npf.read_array_header_2_0
                shape, fortran, dtype = read(fh)
                head = fh.tell()
        sizes = [int(np.prod(sh[:-1])) for sh in shapes]
        if fortran or np.dtype(dtype) != np.dtype("<f8") or len(shape) != 2 \
                or shape[1] != N_LEVELS or shape[0] != sum(sizes):
            return None
        fd = _Fd(os.open(str(path), os.O_RDONLY))
        n_name, n_extra = struct.unpack("<HH", os.pread(fd.fd, 30, zi.header_offset)[26:30])
        ends = np.cumsum(sizes).tolist()
        spans = list(zip([0, *ends[:-1]], ends, strict=True))
        return cls(fd, zi.header_offset + 30 + n_name + n_extra + head, shapes, spans)

    def __len__(self) -> int:
        return len(self._shapes)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        a, b = self._spans[i]
        width = N_LEVELS * 8
        raw = os.pread(self._fd.fd, (b - a) * width, self._off + a * width)
        if len(raw) != (b - a) * width:
            raise OSError("forecasts.npz: short read")
        return np.frombuffer(raw, dtype="<f8").reshape(self._shapes[i]).copy()

    def shapes(self) -> list[tuple[int, ...]]:
        return list(self._shapes)

    def take(self, idx) -> LazyRows:
        """The windows at ``idx``, still lazy (nothing is read)."""
        idx = [int(i) for i in idx]
        return LazyRows(self._fd, self._off, [self._shapes[i] for i in idx],
                        [self._spans[i] for i in idx])


class _Fd:
    """The forecast file, closed once every view of it is gone."""

    def __init__(self, fd: int) -> None:
        self.fd = fd

    def __del__(self):
        with contextlib.suppress(OSError):
            os.close(self.fd)


class LazyPick(Sequence):
    """The windows at ``idx`` of a lazy per-window sequence ``base`` (one with
    ``shapes()``, e.g. :class:`dispatch._Chunks` over several
    :class:`LazyRows`), still lazy: ``q[i]`` reads ``base[idx[i]]`` when used
    (2026-12-30: the retro's reference forecasts were materialised per family,
    one family's worth of every copy's forecast in box memory)."""

    lazy_rows = True

    def __init__(self, base, idx) -> None:
        self._base = base
        self._idx = [int(i) for i in idx]

    def __len__(self) -> int:
        return len(self._idx)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        return self._base[self._idx[int(i)]]

    def shapes(self) -> list[tuple[int, ...]]:
        sh = self._base.shapes()
        return [tuple(sh[i]) for i in self._idx]

    def take(self, idx) -> LazyPick:
        return LazyPick(self._base, [self._idx[int(i)] for i in idx])


def is_lazy(q) -> bool:
    """A per-window sequence read on use (:class:`LazyRows`, :class:`LazyPick`
    or any sequence that declares ``lazy_rows``): never materialised here."""
    return isinstance(q, LazyRows) or bool(getattr(q, "lazy_rows", False))


def take(q, idx):
    """``[q[i] for i in idx]``; a lazy ``q`` stays lazy (nothing is read)."""
    if is_lazy(q):
        return q.take(idx)
    return [q[i] for i in idx]


def _windowed(fc, shapes) -> list[np.ndarray] | None:
    """``fc`` as per-window arrays of ``shapes``: a sequence of per-window
    arrays (a stacked ``(n, h, 9)`` array is one), or the flat
    :func:`pack` layout. ``None`` when it does not fit. A lazy ``fc``
    (:class:`LazyRows`) is returned as is when its shapes are ``shapes``
    (each window is read when used)."""
    if is_lazy(fc):
        return fc if [tuple(int(x) for x in s) for s in fc.shapes()] == \
            [tuple(int(x) for x in s) for s in shapes] else None
    if isinstance(fc, np.ndarray) and fc.ndim == 2:
        return unpack(fc, shapes)
    try:
        if len(fc) != len(shapes):
            return None
        out = [np.asarray(q, dtype=np.float64) for q in fc]
    except (TypeError, ValueError):
        return None
    if any(q.shape != tuple(s) for q, s in zip(out, shapes, strict=True)):
        return None
    return out


def check_shape(fc, shapes: Sequence[tuple[int, ...]], what: str) -> list[np.ndarray]:
    a = _windowed(fc, shapes)
    if a is None:
        raise JobFailed("forecast_malformed", f"{what}: not the {len(shapes)} windows' shapes")
    return a


def entry_forecast_problem(fc, shapes: Sequence[tuple[int, ...]]) -> str | None:
    """Why the ENTRY's own forecasts are unusable (a charged loss), else
    None. Never a retry: an entry that emits NaN / inf or malformed output
    when the regime looks bad for it must not get a fresh draw. ``shapes``:
    every window's :func:`forecast_shape` (its own ``h`` and channels)."""
    a = _windowed(fc, shapes)
    if a is None:
        return "forecast_malformed"
    if not all(np.isfinite(q).all() for q in a):
        return "forecast_nonfinite"
    return None


def _cut(q: np.ndarray, n: int) -> np.ndarray:
    """A ``(h, 9)`` / ``(C, h, 9)`` forecast cut to a target of ``n`` steps."""
    return q[..., :int(n), :]


def base_skill_x(c0: float, m0: float, c1: float, m1: float, cb: float, *,
                 base_floor: float, clip: float) -> float:
    """One window's base-model score (module docstring): bar ``(c0, m0)``,
    entry ``(c1, m1)``, base CRPS ``cb``. Positive = the entry better."""
    den = max(float(cb), float(base_floor) * float(c0), 1e-12)
    t_crps = min(max((float(c0) - float(c1)) / den, -clip), clip)
    t_mase = min(max(float(m0) - float(m1), -clip), clip)
    return 0.5 * t_crps + 0.5 * t_mase


def score_half(windows: Sequence[Mapping], fc_bar, fc_ent, *, public: bool, floor: float,
               horizon: int | None = None, fc_base=None, statistic: str = "log_ratio",
               base_floor: float = 0.1, base_clip: float = 2.0) -> HalfScores:
    """Paired per-window log-ratios, each window scored as lane D scores it
    (owner 2026-12-11): at its OWN horizon ``h`` (:func:`window_h`;
    ``horizon`` is only the fixed-rule default) over every kept channel
    (``(C, h, 9)`` forecast of a ``(C, h)`` target: lane D's
    ``score_window`` multichannel mean), NaN target points MASKED by the
    lane D scorers (never a reason to drop). ``fc_*``: per-window arrays
    (:func:`window_shapes`) or the flat :func:`pack` layout.

    BLAME (security audit 2026-12-08): a window where the BAR's forecast is
    non-finite or unscorable counts as the bar losing it at the clamp floor
    (``x = +log(1/floor)``), so a bar that faults on chosen windows only
    helps its challengers. The entry's forecasts must already be clean
    (:func:`entry_forecast_problem`)."""
    from ..eval.bootstrap import clamped_log_ratios

    n = len(windows)
    if n == 0:
        raise JobFailed("no_windows", "public" if public else "live")
    if statistic not in (*STATISTICS, TIMESTRAL):
        raise ValueError(f"statistic {statistic!r} not in {STATISTICS + (TIMESTRAL,)}")
    shapes = window_shapes(windows, horizon)
    a = check_shape(fc_bar, shapes, "bar")
    b = check_shape(fc_ent, shapes, "entry")
    if not all(np.isfinite(q).all() for q in b):
        raise ValueError("score_half needs the entry's clean forecasts")
    if statistic == TIMESTRAL:
        return _timestral_half(windows, shapes, a, b, fc_base, public=public)
    base = statistic == "base_skill"
    if base:
        if fc_base is None:
            raise JobFailed("base_forecast_missing", "public" if public else "live")
        z = check_shape(fc_base, shapes, "base")
        if not all(np.isfinite(q).all() for q in z):
            raise JobFailed("base_forecast_nonfinite", "the pinned base model")
        if not 0.0 < float(base_floor) <= 1.0 or not float(base_clip) > 0.0:
            raise ValueError("base_floor must be in (0, 1] and base_clip > 0")
    lim = float(base_clip) if base else math.log(1.0 / float(floor))
    xs, cl = [], []
    dropped = faults = 0
    for i, w in enumerate(windows):
        sw = _Scorer(w, shapes[i][-2], public)
        try:
            c1, m1 = sw(b[i])
        except ValueError:
            dropped += 1                 # the target has no scale: nobody's fault
            continue
        bar_ok = bool(np.isfinite(a[i]).all())
        if bar_ok:
            try:
                c0, m0 = sw(a[i])
                bar_ok = math.isfinite(c0) and math.isfinite(m0)
            except ValueError:
                bar_ok = False
        if not (math.isfinite(c1) and math.isfinite(m1)):
            raise JobFailed("score_nonfinite", str(w.get("window_id")))
        if bar_ok and base:
            try:
                cb, _ = sw(z[i])
            except ValueError as e:
                raise JobFailed("base_forecast_unscorable", str(w.get("window_id"))) from e
            xs.append(base_skill_x(c0, m0, c1, m1, cb, base_floor=base_floor, clip=lim))
        elif bar_ok:
            xs.append(float(clamped_log_ratios([c0], [m0], [c1], [m1], floor=floor)[0]))
        else:
            faults += 1
            xs.append(lim)
        src = str(w.get("source") or "")
        cl.append(f"{src}|{w.get('family', '')}" if public else src)
    return HalfScores(np.asarray(xs, dtype=np.float64), cl, dropped, faults, statistic)


def _timestral_half(windows, shapes, a, b, fc_ref, *, public: bool) -> HalfScores:
    """Owner 2026-12-29 ~13:00 (the duel rule, both lanes): the disguised
    copies' per-window statistic in TIMESTRAL units
    (:func:`cascade.shared.disguise.timestral_x`), the reference's forecasts
    ``fc_ref`` scored exactly as the bar's and the entry's. A copy whose
    reference score is not finite and positive is DROPPED (nobody's fault);
    a bar fault counts as the bar losing it at the clip (``+log 2``)."""
    from ..shared import disguise as SD

    if fc_ref is None:
        raise JobFailed("reference_forecast_missing", "public" if public else "live")
    z = check_shape(fc_ref, shapes, "reference")
    xs, cl = [], []
    dropped = faults = 0
    for i, w in enumerate(windows):
        sw = _Scorer(w, shapes[i][-2], public)
        try:
            c1, m1 = sw(b[i])
        except ValueError:
            dropped += 1                 # the target has no scale: nobody's fault
            continue
        if not (math.isfinite(c1) and math.isfinite(m1)):
            raise JobFailed("score_nonfinite", str(w.get("window_id")))
        zi = z[i]
        try:
            ct, mt = sw(zi) if np.isfinite(zi).all() else (float("nan"), float("nan"))
        except ValueError:
            ct = mt = float("nan")
        if not bool(SD.reference_ok([ct], [mt])[0]):
            dropped += 1                 # no reference score: the copy leaves the half
            continue
        bar_ok = bool(np.isfinite(a[i]).all())
        if bar_ok:
            try:
                c0, m0 = sw(a[i])
                bar_ok = math.isfinite(c0) and math.isfinite(m0)
            except ValueError:
                bar_ok = False
        if bar_ok:
            xs.append(float(SD.timestral_x(([c0], [m0]), ([c1], [m1]), ([ct], [mt]))[0]))
        else:
            faults += 1
            xs.append(SD.X_CLIP)
        src = str(w.get("source") or "")
        cl.append(f"{src}|{w.get('family', '')}" if public else src)
    return HalfScores(np.asarray(xs, dtype=np.float64), cl, dropped, faults, TIMESTRAL)


def half_stat(h: HalfScores, *, alpha: float, B: int, seed: str
              ) -> tuple[float, float, int, int]:
    """``(lcb, point gain, n, clusters)`` of the entry over the bar."""
    from ..eval.bootstrap import log_gain, parts_maxt_lcbs

    n = int(h.x.size)
    if n == 0:
        return float("nan"), float("nan"), 0, 0
    if h.statistic == "base_skill":
        lcb = linear_lcb(h.x, h.clusters, alpha=alpha, B=B, seed=seed)
        return lcb, float(np.mean(h.x)), n, len(set(h.clusters))
    lcb = parts_maxt_lcbs([([h.x], list(h.clusters), 1.0)], alpha=alpha, B=B, seed=seed)[0]
    return float(lcb), log_gain(float(np.mean(h.x))), n, len(set(h.clusters))


def linear_lcb(x: np.ndarray, clusters: list, *, alpha: float, B: int, seed: str) -> float:
    """The studentised cluster-bootstrap LCB of ``mean x`` on the LINEAR
    scale: the one-member, one-part case of ``parts_maxt_lcbs`` (the same
    seeded cluster draw) without the ``1 - exp(-T)`` map."""
    return parts_linear_lcb([(x, clusters, 1.0)], alpha=alpha, B=B, seed=seed)


def parts_linear_lcb(parts, *, alpha: float, B: int, seed: str) -> float:
    """The weighted multi-part form of :func:`linear_lcb` (owner 2026-12-12,
    lane B's combined live + public statistic): ``parts`` is ``[(x,
    clusters, w)]`` in a fixed order; each replicate resamples clusters
    WITHIN each part (one ``(B, g_p)`` draw per part, parts in order, from
    one generator seeded by ``seed``) and combines ``T = sum_p w_p M_p``.
    One part of weight 1 is exactly :func:`linear_lcb`'s draw. A part with
    ``w == 0`` or no windows is left out (no draw)."""
    from ..eval.bootstrap import _seed_to_int, cluster_codes

    used = [(np.asarray(x, dtype=np.float64), list(c), float(w)) for x, c, w in parts
            if float(w) > 0.0 and np.asarray(x).size > 0]
    if not used:
        return float("nan")
    rng = np.random.default_rng(_seed_to_int(seed))
    T = np.zeros(int(B))
    t = 0.0
    for x, clusters, w in used:
        n = x.size
        codes = cluster_codes(clusters, n)
        g = int(codes.max()) + 1
        idx = rng.integers(0, g, size=(int(B), g))
        cnt = np.bincount(codes, minlength=g).astype(np.float64)
        bag_n = np.maximum(cnt[idx].sum(axis=1), 1.0)
        s_c = np.bincount(codes, weights=x, minlength=g)
        T += w * (s_c[idx].sum(axis=1) / bag_n)
        t += w * float(x.sum() / n)
    se = max(float(np.std(T, ddof=1)), 1e-12)
    crit = float(np.quantile((t - T) / se, 1.0 - alpha))
    return float(t - crit * se)


def combined_stat(live: HalfScores, public: HalfScores, w: float, *, alpha: float, B: int,
                  seed: str) -> tuple[float, float]:
    """``(lcb, point gain)`` of the combined statistic ``(1 - w) live + w
    public`` (owner 2026-12-12): the two-part cluster bootstrap of
    :func:`parts_linear_lcb` (``base_skill``) or lane D's
    :func:`~cascade.eval.bootstrap.parts_maxt_lcbs` (log ratios)."""
    from ..eval.bootstrap import log_gain, parts_maxt_lcbs

    wl, wp = 1.0 - float(w), float(w)
    m = wl * float(np.mean(live.x)) + wp * float(np.mean(public.x))
    if live.statistic == "base_skill":
        lcb = parts_linear_lcb([(live.x, live.clusters, wl), (public.x, public.clusters, wp)],
                               alpha=alpha, B=B, seed=seed)
        return float(lcb), m
    lcb = parts_maxt_lcbs([([live.x], list(live.clusters), wl),
                           ([public.x], list(public.clusters), wp)],
                          alpha=alpha, B=B, seed=seed)[0]
    return float(lcb), log_gain(m)


@dataclass(frozen=True)
class Verdict:
    passed: bool
    target_lcb: float | None
    live_gain: float | None
    public_lcb: float | None
    public_gain: float | None
    n_live: int
    n_live_clusters: int
    n_public: int
    inconclusive: str
    guard_reason: str
    bar_faults: int = 0
    live_lcb: float | None = None       # the live half alone (target_lcb is the combined LCB)
    public_weight: float = 0.0


def crown_alpha(terms: ConsensusTerms, job: Mapping | None) -> float | None:
    """The crown LCB's level for ``job`` (owner 2026-12-31, the multiple-
    testing correction): ``alpha / m`` with the ``m`` its plan stamped
    (``job["multiplicity"]``, :func:`.service.stamp_multiplicity`); ``None``
    (the signed ``alpha``, byte-identical) when the job carries none or
    ``m = 1``. Only the crown LCB reads it: the guards keep ``alpha``."""
    rec = (job or {}).get("multiplicity") if isinstance(job, Mapping) else None
    if not isinstance(rec, Mapping):
        return None
    m = int(rec.get("m") or 1)
    return None if m <= 1 else float(terms.alpha) / m


def judge(live: HalfScores, public: HalfScores, terms: ConsensusTerms, *,
          seed: str, public_expected: int, public_weight: float = 0.0,
          live_guard_tau: float | None = None,
          crown_alpha: float | None = None) -> Verdict:
    """The arch verdict (module docstring). Raises :class:`JobFailed` on
    ``n = 0`` live windows or an empty / partial public suite.
    ``crown_alpha`` (owner 2026-12-31): the level of the CROWN LCB only (the
    combined LCB that must clear ``gain_margin``; ``alpha / m``); ``None`` =
    the signed ``alpha``. The live / public guards keep the signed alpha."""
    if live.x.size == 0:
        raise JobFailed("no_live_windows", "n = 0 after scoring")
    n_pub = int(public.x.size) + int(public.dropped)
    if n_pub == 0:
        raise JobFailed("public_suite_empty")
    if n_pub != int(public_expected):
        raise JobFailed("public_suite_partial", f"{n_pub} of {public_expected}")
    lcb, gain, n, k = half_stat(live, alpha=terms.alpha, B=terms.bootstrap_B,
                                seed=f"{seed}|live")
    plcb, pgain, pn, _ = half_stat(public, alpha=terms.alpha, B=terms.bootstrap_B,
                                   seed=f"{seed}|public")
    faults = int(live.bar_faults) + int(public.bar_faults)
    if pn == 0:
        raise JobFailed("public_suite_empty", "every public window dropped")
    if n < terms.min_target_windows or k < terms.min_target_clusters:
        return Verdict(False, None, None, None, None, n, k, pn,
                       f"floors: {n} windows / {k} sources < {terms.min_target_windows} / "
                       f"{terms.min_target_clusters}", "", faults)
    guard_ok = plcb >= -terms.tau_public
    guard_reason = "" if guard_ok else f"public LCB {plcb:.4f} < -{terms.tau_public}"
    if live_guard_tau is not None and float(live_guard_tau) >= 0.0 \
            and not lcb >= -float(live_guard_tau):
        # main-only live guard (ArchConfig.live_guard_tau): never a pass on a
        # live loss, whatever the public half says
        guard_ok = False
        live_reason = f"live LCB {lcb:.4f} < -{float(live_guard_tau)}"
        guard_reason = f"{guard_reason}; {live_reason}" if guard_reason else live_reason
    w = float(public_weight)
    ca = float(terms.alpha) if crown_alpha is None else float(crown_alpha)
    if w > 0.0:
        clcb, cgain = combined_stat(live, public, w, alpha=ca, B=terms.bootstrap_B,
                                    seed=f"{seed}|combined")
    elif crown_alpha is None:
        clcb, cgain = lcb, gain
    else:
        # live-only rule: the crown LCB is the live half's at alpha / m (the
        # same seeded draw); the live guard keeps ``lcb`` at the signed alpha
        clcb, cgain, _n, _k = half_stat(live, alpha=ca, B=terms.bootstrap_B,
                                        seed=f"{seed}|live")
    passed = bool(clcb >= terms.gain_margin and cgain > 0.0 and guard_ok)
    return Verdict(passed, float(clcb), float(gain), float(plcb), float(pgain), n, k, pn, "",
                   guard_reason, faults, live_lcb=float(lcb), public_weight=w)


def judge_both(v_arch: Verdict, v_lane_d: Verdict) -> tuple[Verdict, dict]:
    """Owner 2026-12-09: a challenger paired against the sitting arch king
    (the current lane B king) must ALSO beat the current lane D king on the
    same windows. Passes iff both verdicts pass; ``target_lcb`` is the
    smaller LCB (so the frozen ``passed => target_lcb >= gain_margin`` holds
    for the binding comparison); inconclusive if either is; the public guard
    is the weaker of the two. Returns ``(verdict, additive row fields)``."""
    extra = {"lcb_vs_arch": v_arch.target_lcb, "lcb_vs_lane_d": v_lane_d.target_lcb,
             "gain_vs_arch": v_arch.live_gain, "gain_vs_lane_d": v_lane_d.live_gain}
    if v_arch.inconclusive or v_lane_d.inconclusive:
        why = v_arch.inconclusive or f"vs lane D: {v_lane_d.inconclusive}"
        return Verdict(False, None, None, None, None, v_arch.n_live, v_arch.n_live_clusters,
                       v_arch.n_public, why, "", v_arch.bar_faults), extra
    pick = v_arch if float(v_arch.target_lcb) <= float(v_lane_d.target_lcb) else v_lane_d
    plcb = min(float(v_arch.public_lcb), float(v_lane_d.public_lcb))
    reason = v_arch.guard_reason or (f"vs lane D: {v_lane_d.guard_reason}"
                                     if v_lane_d.guard_reason else "")
    return Verdict(bool(v_arch.passed and v_lane_d.passed), float(pick.target_lcb),
                   float(pick.live_gain), plcb, float(pick.public_gain), v_arch.n_live,
                   v_arch.n_live_clusters, v_arch.n_public, "", reason,
                   int(v_arch.bar_faults), live_lcb=pick.live_lcb,
                   public_weight=v_arch.public_weight), extra


def defence_verdict(live: HalfScores, terms: ConsensusTerms, *, seed: str) -> dict:
    """The arch king's re-check against the current lane D king. ``live``
    is scored with the KING in the bar position and the lane D king in the
    entry position (``x > 0`` = the lane D king better; a king window fault
    counts as the king losing that window). The king LOSES iff the floors
    hold and the lane D king is better at the signed alpha: ``LCB > 0``.
    Floors short = inconclusive (the king holds)."""
    if live.x.size == 0:
        raise JobFailed("no_live_windows", "defence: n = 0 after scoring")
    lcb, gain, n, k = half_stat(live, alpha=terms.alpha, B=terms.bootstrap_B, seed=f"{seed}|def")
    if n < terms.min_target_windows or k < terms.min_target_clusters:
        return {"defence": True, "lost": False, "inconclusive": f"floors: {n} / {k}",
                "lcb_lane_d_over_king": None, "n_live": n, "n_live_clusters": k,
                "bar_faults": int(live.bar_faults)}
    return {"defence": True, "lost": bool(lcb > 0.0), "inconclusive": "",
            "lcb_lane_d_over_king": float(lcb), "gain_lane_d_over_king": float(gain),
            "n_live": n, "n_live_clusters": k, "bar_faults": int(live.bar_faults)}


def entry_fault_verdict(code: str) -> Verdict:
    """A CHARGED LOSS: the entry's own fault (build, MoE rule, its NaN /
    inf / malformed output, timeout, wall or memory cap). Conclusive, never
    passes, never retried."""
    return Verdict(False, None, None, None, None, 0, 0, 0, "", f"entry_fault:{code}", 0)


def verdict_row(v: Verdict, *, hotkey: str, uid: int, provenance: Mapping) -> dict:
    """The receipt's single-target lane B verdict row for slot ``arch``."""
    row = {
        "domain": SLOT, "stage": "verdict", "hotkey": str(hotkey), "uid": int(uid),
        "passed": bool(v.passed),
        "target_lcb": v.target_lcb,
        "guard_lcbs": {},
        "public_lcbs": {} if v.public_lcb is None else {"public": float(v.public_lcb)},
        "guard_reason": v.guard_reason,
        "inconclusive": v.inconclusive,
        "track": "arch",
        "live_gain": v.live_gain, "public_gain": v.public_gain,
        "n_live": v.n_live, "n_live_clusters": v.n_live_clusters, "n_public": v.n_public,
        "bar_faults": v.bar_faults,
        "live_lcb": v.live_lcb, "public_weight": v.public_weight,
    }
    for k, val in provenance.items():
        if k in row:
            raise ValueError(f"provenance key {k!r} collides with a verdict field")
        row[k] = val
    return row


# ── augmentation guard ("edge retention", owner 2026-12-26) ─────────────────
#
# Red-team revision (2026-12-26): the per-window statistic is the VERDICT's
# own (score_half; base_skill = 0.5 CRPS term + 0.5 MASE term, clip
# +- base_clip), so a model cannot hide a memorised future in the median
# behind wide quantiles. The public half is CREDITED at
#     credit = min(mean x_public, mean x_aug / aug_credit_div)
# and the guard's statistic is the combined (1 - w) live + w credit, its LCB
# from ONE joint cluster draw (the public and aug windows share the public
# half's dataset clusters). A pass needs aug_combined_lcb >= gain_margin on
# top of the frozen verdict: sandbagging the public half lowers the credit,
# never raises it. Main-only and pass-blocking only: the signed row's fields
# and its frozen-derivable verdict are untouched (frozen_row_problem holds).

AUG_MODES = ("off", "shadow", "enforce")
AUG_SCHEMA = "laneb-arch-aug/1"


def _codebook(groups: Sequence[Sequence]) -> list[np.ndarray]:
    """Shared cluster codes across one draw group's members (first seen,
    member order): ``[codes of member m]``."""
    book: dict = {}
    out = []
    for clusters in groups:
        out.append(np.asarray([book.setdefault(c, len(book)) for c in clusters],
                              dtype=np.int64))
    return out


def joint_boot(groups: Sequence[Sequence[tuple]], *, B: int, seed: str
               ) -> list[list[tuple[float, np.ndarray]]]:
    """The joint cluster bootstrap: ``groups`` is ``[[(x, clusters), ...],
    ...]`` in a fixed order. ONE ``(B, g)`` cluster draw per GROUP (one
    generator seeded by ``seed``, groups in order) over the group's shared
    codebook; every member of a group is resampled with the SAME clusters.
    Returns, per member, ``(point mean, (B,) replicate means)``. A replicate
    that draws no window of a member takes that member's point mean. A
    one-member group is exactly :func:`parts_linear_lcb`'s draw."""
    from ..eval.bootstrap import _seed_to_int

    rng = np.random.default_rng(_seed_to_int(seed))
    out = []
    for members in groups:
        xs = [np.asarray(x, dtype=np.float64) for x, _c in members]
        codes = _codebook([list(c) for _x, c in members])
        g = max(int(c.max()) + 1 for c in codes)
        idx = rng.integers(0, g, size=(int(B), g))
        res = []
        for x, c in zip(xs, codes, strict=True):
            if x.size == 0:
                res.append((float("nan"), np.full(int(B), np.nan)))
                continue
            cnt = np.bincount(c, minlength=g).astype(np.float64)[idx].sum(axis=1)
            s = np.bincount(c, weights=x, minlength=g)[idx].sum(axis=1)
            t = float(x.mean())
            res.append((t, np.where(cnt > 0, s / np.maximum(cnt, 1.0), t)))
        out.append(res)
    return out


def studentised_lcb(t: float, T: np.ndarray, alpha: float) -> float:
    """``parts_linear_lcb``'s studentised bootstrap bound of a point ``t``
    from its replicates ``T``."""
    se = max(float(np.std(T, ddof=1)), 1e-12)
    crit = float(np.quantile((t - T) / se, 1.0 - float(alpha)))
    return float(t - crit * se)


def joint_linear_lcb(groups, weights, *, alpha: float, B: int, seed: str) -> float:
    """The LCB of ``sum w_gm mean(x_gm)`` with SIGNED weights (negative ones
    kept, unlike :func:`parts_linear_lcb`), every group one joint draw."""
    boot = joint_boot(groups, B=B, seed=seed)
    t, T = 0.0, np.zeros(int(B))
    for res, ws in zip(boot, weights, strict=True):
        for (tm, Tm), w in zip(res, ws, strict=True):
            t += float(w) * tm
            T = T + float(w) * Tm
    return studentised_lcb(t, T, alpha)


def aug_credit_lcb(live: HalfScores, public: HalfScores, aug: HalfScores, *, w: float,
                   div: float, alpha: float, B: int, seed: str) -> tuple[float, float, float]:
    """``(lcb, point, credit)`` of ``(1 - w) live + w min(public, aug / div)``:
    the live half one draw, the public and aug halves ONE joint draw over
    the public half's dataset clusters (each replicate takes the min of its
    own resampled means)."""
    boot = joint_boot([[(live.x, live.clusters)],
                       [(public.x, public.clusters), (aug.x, aug.clusters)]], B=B, seed=seed)
    (tl, Tl), = boot[0]
    (tp, Tp), (ta, Ta) = boot[1]
    w = float(w)
    credit = min(tp, ta / float(div))
    t = (1.0 - w) * tl + w * credit
    T = (1.0 - w) * Tl + w * np.minimum(Tp, Ta / float(div))
    return studentised_lcb(t, T, alpha), float(t), float(credit)


@dataclass(frozen=True)
class AugGuard:
    """One model's edge retention against one bar. ``ok`` = its
    ``aug_combined_lcb >= gain_margin``."""

    mode: str
    ok: bool
    aug_combined_lcb: float
    aug_combined_gain: float
    x_public: float                  # mean x over the public half (the "full" x)
    x_aug: float                     # mean x over the aug windows
    credit: float                    # min(x_public, x_aug / div)
    d: float                         # x_aug - x_public
    d_paired: float | None           # the same, paired by dataset cluster
    n_aug: int
    n_public: int
    div: float
    by_family: dict                  # {family label: [n, mean x]}
    by_transform: dict               # {transform: [n, mean x]} (= by_family, one per copy)
    reason: str = ""

    def row(self) -> dict:
        """The row field (finite floats only: a receipt never carries NaN)."""
        def f(v):
            return float(v) if v is not None and math.isfinite(float(v)) else None
        return {"schema": AUG_SCHEMA, "mode": self.mode, "ok": bool(self.ok),
                "aug_combined_lcb": f(self.aug_combined_lcb),
                "aug_combined_gain": f(self.aug_combined_gain),
                "x_public": f(self.x_public), "x_aug": f(self.x_aug), "credit": f(self.credit),
                "retention": f(self.x_aug / self.x_public) if self.x_public else None,
                "d": f(self.d), "d_paired": f(self.d_paired), "n_aug": int(self.n_aug),
                "n_public": int(self.n_public), "credit_div": float(self.div),
                "by_family": {k: [int(n), f(m)] for k, (n, m) in sorted(self.by_family.items())},
                "by_transform": {k: [int(n), f(m)]
                                 for k, (n, m) in sorted(self.by_transform.items())},
                "reason": self.reason}


def _paired(public: HalfScores, aug: HalfScores) -> float | None:
    """Mean over the dataset clusters present in both halves of
    ``mean x_aug - mean x_public`` (the twins are withheld, so pairing is
    by dataset)."""
    def means(h):
        acc: dict = {}
        for c, x in zip(h.clusters, h.x, strict=True):
            acc.setdefault(c, []).append(float(x))
        return {c: float(np.mean(v)) for c, v in acc.items()}
    mp, ma = means(public), means(aug)
    both = sorted(set(mp) & set(ma))
    return float(np.mean([ma[c] - mp[c] for c in both])) if both else None


def aug_guard(live: HalfScores, public: HalfScores, aug: HalfScores, families: Sequence[str],
              terms: ConsensusTerms, *, w: float, div: float, seed: str, min_windows: int,
              mode: str = "shadow") -> AugGuard:
    """The guard (module comment above). ``families``: each aug window's
    family label (``"tsmix"``, ``"tirex"``, ``"mvmix"``; a ``+``-joined
    label counts once per transform in ``by_transform``), aligned with
    ``aug.x``. Fewer than
    ``min_windows`` aug windows is :class:`JobFailed` ``aug_short`` (ours:
    retried, never charged)."""
    if aug.x.size < int(min_windows):
        raise JobFailed("aug_short", f"{aug.x.size} usable aug windows < {int(min_windows)}")
    if public.x.size == 0 or live.x.size == 0:
        raise JobFailed("aug_short", "no scorable public / live window")
    lcb, gain, credit = aug_credit_lcb(live, public, aug, w=w, div=div, alpha=terms.alpha,
                                       B=terms.bootstrap_B, seed=seed)
    xp, xa = float(np.mean(public.x)), float(np.mean(aug.x))
    fam: dict = {}
    tr: dict = {}
    for lab, x in zip(families, aug.x, strict=True):
        fam.setdefault(str(lab), []).append(float(x))
        for t in str(lab).split("+"):
            tr.setdefault(t, []).append(float(x))
    ok = bool(lcb >= terms.gain_margin)
    reason = "" if ok else (f"aug combined LCB {lcb:.4f} < {terms.gain_margin} (public "
                            f"{xp:.4f}, aug {xa:.4f}, credit {credit:.4f})")
    return AugGuard(mode, ok, lcb, gain, xp, xa, credit, xa - xp, _paired(public, aug),
                    int(aug.x.size), int(public.x.size), float(div),
                    {k: (len(v), float(np.mean(v))) for k, v in fam.items()},
                    {k: (len(v), float(np.mean(v))) for k, v in tr.items()}, reason)


def apply_aug_guard(v: Verdict, guards: Sequence[AugGuard], mode: str) -> Verdict:
    """``enforce``: a pass with any failing guard (one per bar the entry
    must beat) becomes a fail, the reason appended to ``guard_reason``.
    ``shadow`` / ``off``: ``v`` unchanged. Only ever blocks a pass, so the
    frozen ``passed =>`` rule still holds on the row."""
    bad = [g for g in guards if not g.ok]
    if mode != "enforce" or not bad or not v.passed:
        return v
    why = "; ".join(g.reason for g in bad)
    return replace(v, passed=False,
                   guard_reason=f"{v.guard_reason}; {why}" if v.guard_reason else why)


def frozen_row_problem(row: Mapping, terms: ConsensusTerms) -> str | None:
    """The frozen 890fe6d1 single-target rule, restated (G2 runs the real
    frozen code; this keeps the main validator from ever emitting a row the
    satellites would burn on)."""
    if "targets" in row or "gain_bar" in row:
        return "arch rows must be single-target rows"
    if row.get("domain") != SLOT or row.get("stage") not in ("verdict", "stale"):
        return "arch row must be a verdict- or stale-stage row for slot 'arch'"
    if not row.get("passed"):
        return None
    if row.get("stage") != "verdict":
        return "only a verdict-stage row may pass"
    lcb = row.get("target_lcb")
    if lcb is None or not math.isfinite(float(lcb)) or float(lcb) < terms.gain_margin:
        return f"passed with target_lcb {lcb!r} below {terms.gain_margin}"
    if any(float(x) < -terms.tau_domain for x in (row.get("guard_lcbs") or {}).values()):
        return "passed below a guard"
    if any(float(x) < -terms.tau_public for x in (row.get("public_lcbs") or {}).values()):
        return "passed below a public guard"
    if SLOT in (row.get("guard_lcbs") or {}):
        return "the slot is also a guard"
    return None
