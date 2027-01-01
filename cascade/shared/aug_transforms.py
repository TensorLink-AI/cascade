"""The augmentation guard's transforms, lanes B and D (owner 2026-12-28:
"implement the original augmentation design"). Numpy only.

These are the three transforms of the owner-approved 2026-12-26 lane B
memorisation test v2 (OPSLOG 2026-12-26 13:58 UTC), taken VERBATIM from its
builder ``disguise2.py`` (sha256 ``c74c7e5d322274c1...``; its manifests list
every draw). Each is applied ON ITS OWN to the WHOLE series (history and
target alike: the truth is the transformed series), and each is its own
family, scored per family. No stacking and no affine map: the 12-26 manifests
have neither. Each family's parameters and its citation are in
:data:`PARAMS`, as the 12-26 manifests record them:

``tsmix``
    TSMixup, Ansari et al. 2024, "Chronos: Learning the Language of Time
    Series" (TMLR), Algorithm 1. ``k ~ U{1, ..., K}`` with ``K = 3``. The
    ``k`` series are mean-scaled (``x / mean|x|`` over the observed points,
    Chronos' scaling) and combined with weights ``lambda ~ Dirichlet(1.5)``.
    Component 0 is the series itself. The other ``k - 1`` are distinct
    random OTHER PUBLIC series of the SAME dataset / config and the same
    dimensionality. Components are END-aligned. A point is NaN where any
    component is NaN or does not reach back that far. The mix is mapped back
    to the series' own ``mean|x|``. Multivariate series are mixed variate by
    variate. ``k = 1`` leaves the series as it is, as in Chronos.
``tirex``
    The TiRex pre-training augmentations, Auer et al. 2025 (arXiv
    2505.23719). They are drawn per variate, each with its own probability,
    in this order:

    * Amplitude Modulation (``p = 0.5``): multiply by a piecewise-linear
      trend with ``n ~ U{0..5}`` interior change points at uniform
      positions and knot amplitudes ``~ N(1, 1)``.
    * Censor Augmentation (``p = 0.5``): clip above OR below (50/50) at the
      empirical quantile ``q ~ U(0, 1)`` of the observed values.
    * Spike Injection (``p = 0.05``): sparse periodic spikes. The period is
      ``P ~ U{10..min(512, T)}`` and the phase ``~ U{0..P-1}``. The kernel
      is tophat, RBF or linear (1/3 each) over the phase distance, with
      width ``~ U(0.05 pi, 0.2 pi)`` rad and height ``~ U(0.5, 3)`` x the
      observed std. The spikes are added.
``mvmix``
    The Chronos-2 cotemporaneous multivariatizer, Ansari et al. 2025 (arXiv
    2510.15821). It applies to MULTIVARIATE series only. Each variate is
    z-scored on its observed points, with NaN set to 0 for the mix. Then
    ``Y = A X`` with ``A ~ N(0, 1)^{V x V}`` and unit-L2 rows. With
    ``p = 0.5`` a mild nonlinearity ``y + 0.1 (y^2 - 1)`` is added. Each
    output variate is re-standardised and mapped back to the ORIGINAL
    variate's mean / std. A point is NaN where that variate was NaN.
    Univariate series are left as they are.

THE LEVELS (owner 2026-12-29, the target-leakage fix). Every data-dependent
level (the tsmix mean scales, the tirex censor quantile, the spike std, the
mvmix z-score and re-standardisation) was computed over the whole series on
12-26. In a scored copy the "series" is one window, its history and target
concatenated, so a level computed over the whole window lets the disguised
HISTORY carry information about the TARGET. Every scorer of copies
(:func:`make_copy` with ``levels="history"``, the default: the aug guard, the
adaptive guard's public transforms and the disguised public half of both
lanes) therefore computes every level from the HISTORY only (the first
``hist_len`` points; a ``tsmix`` partner's from its points that land in the
history, end-aligned). The transformed history is then a function of the
history alone (and the draws), whatever the target is; a ``tsmix`` partner
whose own target is longer than the copy's is cut to its history plus the
copy's horizon, so no partner TARGET point lands in the copy's history
either (audit 2026-12-29, :func:`_partner`). ``levels="whole"``
(``hist_len=None`` on the per-series functions) is the 12-26 build exactly,
kept for the offline manifest replay.

:func:`tsmix`, :func:`tirex` and :func:`mvmix` are disguise2.py's per-series
loop bodies, unchanged. They make the same draws from the same generator
state, in the same order. ``tests/unit/test_aug_transforms.py`` replays the
12-26 manifests through them bit for bit.

The guard (:func:`make_copy`) differs from the 12-26 dataset build in three
places only:

* one generator per copy, seeded per settlement by the caller, instead of
  one per config dir;
* a copy that comes out unchanged (``tsmix`` ``k = 1``, or a ``tirex`` draw
  with no op) is REDRAWN from the same stream, because a copy equal to its
  parent is not a disguise;
* a window that is not scorable is redrawn (:func:`aug_problem`);
* the levels come from the history only (``levels="history"``, above).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

FAMILIES = ("tsmix", "tirex", "mvmix")
LEVELS = ("history", "whole")
K_MAX, ALPHA = 3, 1.5
TIREX_P_AMP, TIREX_P_CENSOR, TIREX_P_SPIKE = 0.5, 0.5, 0.05
MVMIX_P_NONLIN = 0.5

# the 12-26 manifests' "params" blocks, verbatim (schema cascade-disguised-gift/2)
PARAMS = {
    "tsmix": {"K": K_MAX, "alpha": ALPHA, "scaling": "mean |x| (Chronos)",
              "citation": "Ansari et al. 2024, Chronos (TMLR), Algorithm 1 TSMixup"},
    "tirex": {"order": ["amplitude_modulation", "censor", "spike_injection"],
              "amplitude_modulation": {"p": TIREX_P_AMP, "change_points": "U{0..5}",
                                       "amplitudes": "N(1, 1)", "shape": "piecewise linear"},
              "censor": {"p": TIREX_P_CENSOR, "quantile": "U(0, 1)",
                         "direction": "upper/lower 50/50"},
              "spike_injection": {"p": TIREX_P_SPIKE, "period": "U{10..min(512, T)}",
                                  "kernel": ["tophat", "rbf", "linear"],
                                  "width_rad": [0.05, 0.2], "width_unit": "pi",
                                  "height": "U(0.5, 3) x observed std"},
              "per": "variate",
              "citation": "Auer et al. 2025, TiRex, arXiv 2505.23719 (pre-training "
                          "augmentations); parameters as specified by the owner"},
    "mvmix": {"A": "N(0,1)^{VxV}, unit-L2 rows", "nonlinearity": "p=0.5, y + 0.1(y^2-1)",
              "scope": "multivariate configs only; univariate unchanged (control)",
              "citation": "Ansari et al. 2025, Chronos-2, arXiv 2510.15821 "
                          "(cotemporaneous multivariatizer)"},
}
# the builder these transforms are taken from (OPSLOG 2026-12-26 13:58 UTC)
SOURCE_SCRIPT_SHA256 = "c74c7e5d322274c13da197de5bd5f142e4924467f04ed88bbf23f6c97b09b0dc"


# ── disguise2.py, verbatim ──────────────────────────────────────────────────


def obs_std(a: np.ndarray) -> np.ndarray:
    """Per-variate observed std ``(V,)``; 0 when < 2 finite points."""
    out = np.zeros(a.shape[0])
    for v in range(a.shape[0]):
        f = a[v][np.isfinite(a[v])]
        out[v] = float(f.std()) if f.size >= 2 else 0.0
    return out


def mean_abs(a: np.ndarray) -> np.ndarray:
    """Per-variate mean ``|x|`` over the observed points (1 when 0 / none)."""
    out = np.ones(a.shape[0])
    for v in range(a.shape[0]):
        f = np.abs(a[v][np.isfinite(a[v])])
        m = float(f.mean()) if f.size else 0.0
        out[v] = m if m > 0 else 1.0
    return out


def _head(x: np.ndarray, n: int | None) -> np.ndarray:
    """The level-defining part of ``x`` (last axis): all of it when ``n`` is
    None (12-26), else its first ``max(n, 0)`` points."""
    return x if n is None else x[..., :max(int(n), 0)]


def tsmix(a: np.ndarray, pool: Sequence[np.ndarray], rng: np.random.Generator,
          hist_len: int | None = None) -> tuple[np.ndarray, dict]:
    """One series ``a`` ``(V, T)`` under TSMixup with partners drawn from
    ``pool`` (the OTHER series of its dataset with the same ``V``, in a fixed
    order). Returns ``(y, rec)``, where ``rec`` is ``{"k", "partners" (pool
    indices), "weights" (self first)}`` and ``"no_partner"`` is set when the
    pool is empty. ``k = 1`` returns ``a`` itself. ``hist_len`` (the module
    docstring): every mean scale from the points that land in the first
    ``hist_len`` columns (a partner end-aligned); None = the whole series."""
    k = int(rng.integers(1, K_MAX + 1))
    if not len(pool) or k == 1:
        rec = {"k": k, "partners": [], "weights": [1.0]} if len(pool) else \
            {"k": 1, "partners": [], "weights": [1.0], "no_partner": True}
        return a, rec
    k_eff = min(k, len(pool) + 1)
    partners = [int(x) for x in rng.choice(len(pool), size=k_eff - 1, replace=False)]
    lam = rng.dirichlet([ALPHA] * k_eff)
    T = a.shape[1]
    h = None if hist_len is None else T - int(hist_len)
    comps = [a] + [_partner(pool, j, h) for j in partners]
    y = np.zeros(a.shape)
    for c, w in zip(comps, lam, strict=True):
        L = min(T, c.shape[1])
        seg = np.full(a.shape, np.nan)
        seg[:, T - L:] = c[:, c.shape[1] - L:] / mean_abs(
            _head(c, None if h is None else c.shape[1] - h))[:, None]
        y = y + w * seg
    y = y * mean_abs(_head(a, hist_len))[:, None]
    return y, {"k": k_eff, "partners": partners, "weights": [float(x) for x in lam]}


def _partner(pool: Sequence[np.ndarray], j: int, h: int | None) -> np.ndarray:
    """Partner ``j``'s series for a copy whose target is its last ``h``
    points (``None``: ``levels="whole"``, the partner's whole series as on
    12-26). Audit 2026-12-29 (finding 6), history levels only: a partner whose
    own target is LONGER than ``h`` is cut to its history plus its first
    ``h`` target points (:meth:`WindowPool.series`), so end-aligned only its
    HISTORY lands in the copy's history region (and so in the mean scale) and
    its first ``h`` target points land in the copy's target. A partner whose
    target is no longer than ``h`` is used whole: end-aligned, its target
    lands inside the copy's target already. A plain sequence of arrays (no
    cut known) is used as given."""
    if h is not None and hasattr(pool, "series"):
        return np.asarray(pool.series(int(j), int(h)), dtype=np.float64)
    return np.asarray(pool[j], dtype=np.float64)


def amplitude_mod(x: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    T = x.size
    n = int(rng.integers(0, 6))
    pos = np.sort(rng.integers(1, max(2, T - 1), size=n)) if n and T > 2 else np.zeros(0, int)
    knots = np.concatenate([[0], pos, [T - 1]]).astype(np.float64)
    amps = rng.normal(1.0, 1.0, size=knots.size)
    keep = np.concatenate([[True], np.diff(knots) > 0])
    knots, amps = knots[keep], amps[keep]
    trend = np.interp(np.arange(T), knots, amps) if knots.size > 1 else np.full(T, amps[0])
    return x * trend, {"knots": [int(k) for k in knots], "amps": [float(a) for a in amps]}


def censor(x: np.ndarray, rng: np.random.Generator, hist_len: int | None = None
           ) -> tuple[np.ndarray, dict]:
    hx = _head(x, hist_len)
    f = hx[np.isfinite(hx)]
    q = float(rng.uniform(0.0, 1.0))
    up = bool(rng.random() < 0.5)
    if f.size == 0:
        return x.copy(), {"q": q, "upper": up, "thr": None}
    thr = float(np.quantile(f, q))
    y = np.where(np.isfinite(x), np.minimum(x, thr) if up else np.maximum(x, thr), np.nan)
    return y, {"q": q, "upper": up, "thr": thr}


def spikes(x: np.ndarray, rng: np.random.Generator, hist_len: int | None = None
           ) -> tuple[np.ndarray, dict]:
    T = x.size
    hi = max(10, min(512, T))
    P = int(rng.integers(10, hi + 1))
    off = int(rng.integers(0, P))
    kern = str(rng.choice(["tophat", "rbf", "linear"]))
    width = float(rng.uniform(0.05 * np.pi, 0.2 * np.pi))
    hx = _head(x, hist_len)
    f = hx[np.isfinite(hx)]
    sd = float(f.std()) if f.size >= 2 else 1.0
    height = float(rng.uniform(0.5, 3.0)) * (sd if sd > 0 else 1.0)
    phase = 2 * np.pi * (((np.arange(T) - off) % P) / P)
    d = np.minimum(phase, 2 * np.pi - phase)
    inside = d < width
    if kern == "tophat":
        k = inside.astype(np.float64)
    elif kern == "linear":
        k = np.where(inside, 1.0 - d / width, 0.0)
    else:
        k = np.where(inside, np.exp(-0.5 * (d / (width / 2.0)) ** 2), 0.0)
    return x + height * k, {"P": P, "off": off, "kernel": kern, "width": width,
                            "height": height}


def tirex(a: np.ndarray, rng: np.random.Generator, hist_len: int | None = None
          ) -> tuple[np.ndarray, list[dict]]:
    """One series ``a`` ``(V, T)`` under the TiRex augmentations, drawn per
    variate. Returns ``(y, [ops of variate v])``, where an empty dict means
    no op on that variate. ``hist_len``: the censor quantile and the spike
    std from the first ``hist_len`` points (None = the whole series)."""
    y = a.copy()
    rv = []
    for v in range(a.shape[0]):
        ops: dict = {}
        if rng.random() < TIREX_P_AMP:
            y[v], ops["amp"] = amplitude_mod(y[v], rng)
        if rng.random() < TIREX_P_CENSOR:
            y[v], ops["censor"] = censor(y[v], rng, hist_len)
        if rng.random() < TIREX_P_SPIKE:
            y[v], ops["spike"] = spikes(y[v], rng, hist_len)
        rv.append(ops)
    return y, rv


def mvmix(a: np.ndarray, rng: np.random.Generator, hist_len: int | None = None
          ) -> tuple[np.ndarray, dict | str]:
    """One series ``a`` ``(V, T)`` under the multivariatizer. Returns
    ``(y, {"A", "nonlin"})``. A univariate series comes back unchanged with
    the record ``"univariate: unchanged"``, and no draw is made.
    ``hist_len``: the z-score and the re-standardisation from the first
    ``hist_len`` points (None = the whole series)."""
    V = a.shape[0]
    if V < 2:
        return a, "univariate: unchanged"
    fin = np.isfinite(a)
    ha, hf = _head(a, hist_len), _head(fin, hist_len)
    mu = np.array([ha[v][hf[v]].mean() if hf[v].any() else 0.0 for v in range(V)])
    sd = obs_std(ha)
    sd1 = np.where(sd > 0, sd, 1.0)
    z = np.where(fin, (a - mu[:, None]) / sd1[:, None], 0.0)
    A = rng.normal(0.0, 1.0, size=(V, V))
    A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    y = A @ z
    nonlin = bool(rng.random() < MVMIX_P_NONLIN)
    if nonlin:
        y = y + 0.1 * (y ** 2 - 1.0)
    hy = _head(y, hist_len)
    ym = hy.mean(axis=1, keepdims=True) if hy.shape[1] else np.zeros((V, 1))
    ys = hy.std(axis=1, keepdims=True) if hy.shape[1] else np.ones((V, 1))
    y = (y - ym) / np.where(ys > 0, ys, 1.0)
    y = y * sd1[:, None] + mu[:, None]
    y = np.where(fin, y, np.nan)
    return y, {"A": [[float(x) for x in row] for row in A], "nonlin": nonlin}


# ── the guard's copies of a window ──────────────────────────────────────────


def window_series(w: Mapping, h: int | None = None, max_history: int | None = None
                  ) -> tuple[np.ndarray, int] | None:
    """``(S, L)``: ``w``'s history (its last ``max_history`` points) and its
    first ``h`` target points (all of them when ``h`` is None), concatenated
    as one ``(C, L + h)`` series, where ``L`` is the history length. Returns
    None when the window is malformed."""
    hist = np.asarray(w["history"], dtype=np.float64)
    tgt = np.asarray(w["target"], dtype=np.float64)
    hist = hist.reshape(1, -1) if hist.ndim == 1 else hist
    tgt = tgt.reshape(1, -1) if tgt.ndim == 1 else tgt
    if max_history is not None:
        hist = hist[:, -int(max_history):]
    hh = tgt.shape[1] if h is None else int(h)
    if tgt.shape[1] < hh or hh < 1 or tgt.shape[0] != hist.shape[0] or hist.shape[1] == 0:
        return None
    return np.concatenate([hist, tgt[:, :hh]], axis=1), int(hist.shape[1])


def channels(w: Mapping) -> int | None:
    """``w``'s channel count, or None when :func:`window_series` would
    refuse it (shape checks only, nothing is copied)."""
    hs, ts = np.shape(w["history"]), np.shape(w["target"])
    if len(hs) not in (1, 2) or len(ts) != len(hs) or hs[-1] == 0 or ts[-1] == 0:
        return None
    if len(hs) == 2 and hs[0] != ts[0]:
        return None
    return 1 if len(hs) == 1 else int(hs[0])


class WindowPool(Sequence):
    """The ``tsmix`` partner pool of one parent: windows whose whole series
    (:func:`window_series`, history cut to ``max_history``) is built only
    when a draw picks it."""

    def __init__(self, windows: Sequence[Mapping], max_history: int | None = None):
        self._w = list(windows)
        self._mh = max_history

    def __len__(self) -> int:
        return len(self._w)

    def __getitem__(self, j):
        return window_series(self._w[int(j)], None, self._mh)[0]

    def series(self, j: int, h: int) -> np.ndarray:
        """Partner ``j``'s history and at most its first ``h`` target points
        (audit 2026-12-29, finding 6: :func:`_partner`)."""
        w = self._w[int(j)]
        hb = int(np.shape(w["target"])[-1])
        return window_series(w, max(1, min(int(h), hb)), self._mh)[0]


def _first_observed(a: np.ndarray) -> int:
    seen = np.flatnonzero(np.isfinite(a).any(axis=0))
    return int(seen[0]) if seen.size else int(a.shape[1])


def _finite_suffix_len(a: np.ndarray) -> int:
    bad = np.flatnonzero(~np.isfinite(a).all(axis=0))
    return int(a.shape[1] - (bad[-1] + 1)) if bad.size else int(a.shape[1])


def aug_problem(out: np.ndarray, S: np.ndarray, L: int, min_finite_history: int) -> str | None:
    """Why a transformed ``(C, L + h)`` copy is redrawn, else None. The
    reasons are the public half's own data rules (a target with a finite
    point and scale, no dead target channel, a finite history suffix of at
    least ``min_finite_history``), plus an unchanged copy or a constant
    target."""
    if out.shape == S.shape and np.allclose(out, S, rtol=1e-9, atol=0.0, equal_nan=True):
        return "unchanged"
    hist, tgt = out[:, :L], out[:, L:]
    seen = np.isfinite(tgt)
    if not seen.any() or not (np.where(seen, np.abs(tgt), 0.0).sum(axis=1) > 0).any():
        return "target_unscorable"
    if tgt.shape[0] >= 2 and not seen.any(axis=1).all():
        return "target_unscorable"            # a dead channel (build_window drops those)
    if _finite_suffix_len(hist) < int(min_finite_history):
        return "history_short"
    flat = [r[np.isfinite(r)] for r in tgt]
    if all(v.size == 0 or float(np.ptp(v)) == 0.0 for v in flat):
        return "target_constant"
    return None


def history_problem(out: np.ndarray, S: np.ndarray, L: int, min_finite_history: int
                    ) -> str | None:
    """``levels="history"``: why a draw is REDRAWN, from the history alone
    (so the draw a copy keeps never depends on the target): its history
    equals the parent's (the model would see the parent's input) or its
    finite history suffix is shorter than ``min_finite_history``."""
    hist = out[:, :L]
    if hist.shape == S[:, :L].shape and np.allclose(hist, S[:, :L], rtol=1e-9, atol=0.0,
                                                     equal_nan=True):
        return "unchanged"
    if _finite_suffix_len(hist) < int(min_finite_history):
        return "history_short"
    return None


# audit 2026-12-29 (finding 8): a copy whose target is near zero against its
# history (tsmix cancellation, amplitude knots near 0) has an exploding CRPS
# (divided by sum |y|) and only adds clamp-saturating noise; dropped when
# mean |target| < TARGET_SCALE_EPS x mean |history| (finite points; history
# levels only: the whole-window 12-26 build is unchanged)
TARGET_SCALE_EPS = 1e-3


def target_problem(out: np.ndarray, L: int) -> str | None:
    """``levels="history"``: why a kept draw gives NO copy (never redrawn:
    a redraw on the target would make the kept history depend on it): the
    public half's own target rules (a finite point and scale, no dead
    channel), and a target scale below :data:`TARGET_SCALE_EPS` x the
    history's (``target_near_zero``, model-independent). A CONSTANT target is
    kept here (the 12-26 guard redrew it): a flat truth is a legitimate TiRex
    censor outcome, and keying the copy on it would key the copy on the
    target (synthetic trending windows lost 10-28 % of their tirex copies to
    that rule)."""
    tgt = out[:, L:]
    seen = np.isfinite(tgt)
    if not seen.any() or not (np.where(seen, np.abs(tgt), 0.0).sum(axis=1) > 0).any():
        return "target_unscorable"
    if tgt.shape[0] >= 2 and not seen.any(axis=1).all():
        return "target_unscorable"
    hist = out[:, :L]
    hf = hist[np.isfinite(hist)]
    if hf.size and float(np.mean(np.abs(tgt[seen]))) < TARGET_SCALE_EPS * float(
            np.mean(np.abs(hf))):
        return "target_near_zero"
    return None


def copy_problem(X: np.ndarray, S: np.ndarray, L: int, min_finite_history: int,
                 levels: str) -> tuple[str, str] | None:
    """``(action, why)`` for one draw ``X`` of a copy, else None (keep it).
    ``action`` is ``"redraw"`` or ``"drop"`` (no copy of this parent).
    ``levels="whole"``: :func:`aug_problem`, always a redraw (12-26).
    ``levels="history"``: :func:`history_problem` redraws,
    :func:`target_problem` drops."""
    if levels == "whole":
        why = aug_problem(X, S, L, min_finite_history)
        return None if why is None else ("redraw", why)
    why = history_problem(X, S, L, min_finite_history)
    if why is not None:
        return "redraw", why
    why = target_problem(X, L)
    return None if why is None else ("drop", why)


def applies(family: str, S: np.ndarray, n_pool: int) -> bool:
    """Whether ``family`` can disguise a ``(C, N)`` series: ``tsmix`` needs
    a partner, ``mvmix`` needs ``C >= 2``, and ``tirex`` always applies."""
    if family == "tsmix":
        return n_pool > 0
    if family == "mvmix":
        return S.shape[0] >= 2
    if family == "tirex":
        return True
    raise ValueError(f"unknown augmentation family {family!r}")


def family_order(families: Sequence[str], rng: np.random.Generator) -> list[str]:
    """The order in which one parent tries its families, a seeded
    permutation of ``families``. A parent gets ONE copy, from the first
    family that applies and yields one, so the families share the parents
    at random and a parent is never shown under two disguises."""
    fams = [str(f) for f in families]
    return [fams[int(i)] for i in rng.permutation(len(fams))]


def apply(family: str, S: np.ndarray, rng: np.random.Generator,
          pool: Sequence[np.ndarray] = (), hist_len: int | None = None
          ) -> tuple[np.ndarray, object]:
    """One draw of ``family`` on the whole series ``S``: ``(X, rec)``, every
    level from the first ``hist_len`` points (None: the whole series)."""
    if family == "tsmix":
        return tsmix(S, pool, rng, hist_len)
    if family == "tirex":
        return tirex(S, rng, hist_len)
    if family == "mvmix":
        return mvmix(S, rng, hist_len)
    raise ValueError(f"unknown augmentation family {family!r}")


def level_len(levels: str, L: int) -> int | None:
    """The ``hist_len`` of ``levels`` for a cut at ``L`` (``ValueError`` on
    anything but :data:`LEVELS`)."""
    if levels not in LEVELS:
        raise ValueError(f"levels must be one of {list(LEVELS)}; got {levels!r}")
    return int(L) if levels == "history" else None


def make_copy(family: str, S: np.ndarray, L: int, rng: np.random.Generator,
              pool: Sequence[np.ndarray] = (), *, min_finite_history: int, max_draws: int,
              levels: str = "history", trace: list | None = None
              ) -> tuple[np.ndarray, np.ndarray, object] | None:
    """One ``family`` copy of the ``(C, L + h)`` series ``S``. Returns
    ``(history, target, rec)``, with leading all-NaN history columns trimmed
    as ``lane_d_public.build_window`` trims them, or None when ``max_draws``
    draws from ``rng`` all fail :func:`aug_problem`. ``pool`` holds the
    ``tsmix`` partners (whole ``(C, *)`` series). ``levels`` (the module
    docstring): ``"history"`` (every scorer: the levels come from the
    history and a draw is redrawn on the history only, so a kept copy's
    history does not depend on the target; :func:`copy_problem`) or
    ``"whole"`` (the 12-26 build). ``trace`` (None in the callers that do
    not need it): gets ``("eligible", bool)``, then one ``(action, why)``
    per attempt (``redraw`` / ``drop`` / ``keep``) and ``("exhausted", "")``
    when the draws ran out; :func:`dropped` reads it. The decisions are the
    same with or without it."""
    hl = level_len(levels, L)
    if not applies(family, S, len(pool)):
        if trace is not None:
            trace.append(("eligible", False))
        return None
    if trace is not None:
        trace.append(("eligible", True))
    for _ in range(int(max_draws)):
        X, rec = apply(family, S, rng, pool, hl)
        bad = copy_problem(X, S, L, min_finite_history, levels)
        if bad is not None:
            if trace is not None:
                trace.append((str(bad[0]), str(bad[1])))
            if bad[0] == "drop":
                return None
            continue
        if trace is not None:
            trace.append(("keep", ""))
        hist = X[:, :L]
        return hist[:, _first_observed(hist):].copy(), X[:, L:].copy(), rec
    if trace is not None:
        trace.append(("exhausted", ""))
    return None


def dropped(trace: Sequence) -> bool:
    """Whether a :func:`make_copy` trace ended on a TARGET-check drop (review
    P0 follow-up, 2027-01-01): the builders then end that parent's copy and
    use up the slot, never trying another family or parent in its place."""
    return bool(trace) and trace[-1][0] == "drop"


__all__ = ["ALPHA", "FAMILIES", "K_MAX", "LEVELS", "PARAMS", "SOURCE_SCRIPT_SHA256",
           "TARGET_SCALE_EPS", "WindowPool",
           "amplitude_mod", "applies", "apply", "aug_problem", "censor", "channels",
           "copy_problem", "dropped", "family_order", "history_problem", "level_len",
           "make_copy",
           "mean_abs", "mvmix", "obs_std", "spikes", "target_problem", "tirex", "tsmix",
           "window_series"]
