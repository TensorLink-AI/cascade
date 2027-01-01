"""Joint multivariate forecasts for the public benchmarks (``observed_mask/3``).

Owner 2026-11-30: "proper multivariate scoring". Under the bench method
``observed_mask/3`` (``observed.METHOD``) a multivariate series (target_dim
> 1) is forecast JOINTLY: all its channels go to the model together as ONE
``(C, L)`` multichannel history, the model's variate axis, as the model is
trained (``[generator] max_channels`` = 32) and as lane D scores a ``(C, L)``
window (``cascade/eval/lane_d_scorer.forecast_quantiles``). It is then scored
over all its variates by the benchmark's own metric convention (the suites
say how). A univariate series is forecast exactly as before: same batches,
same calls, bit-identical.

Channel cap: a series with more than :data:`MAX_JOINT_CHANNELS` channels is
cut into ``ceil(V / 32)`` contiguous groups of near-equal size in channel
index order (:func:`channel_groups`; 33 → 17 + 16, 100 → 25 × 4). Each group
is one joint forecast; the channels come back in their original order, so
EVERY variate is forecast and scored. Deterministic and model-independent
(no seed, unlike lane D's hashed pick: a benchmark must score every variate,
lane D may drop some).

Wrappers: a joint forecast needs ``forecast_quantiles_joint`` (the sidecar's
``ObservedMaskWrapper``, i.e. every ``cascade_pyramid`` checkpoint). A wrapper
without it (another architecture) forecasts each channel on its own, in the
same flattened order and batches the per-variate path always used; that is
logged once per process.

Pure numpy at import (no gluonts, no torch): the core repo's tests load it by
path.
"""

from __future__ import annotations

import logging
import math

import numpy as np

from .quantiles import forecast_on_grid, quantile_indices

log = logging.getLogger("cascade_benchmark.multivariate")

# == observed.MAX_JOINT_CHANNELS (``[generator] max_channels``); kept here so
# this module imports nothing heavier than numpy.
MAX_JOINT_CHANNELS = 32

_FALLBACK_LOGGED: set[str] = set()


def impute_history(history: np.ndarray) -> np.ndarray:
    """Fill missing values in a 1-D history before it reaches the wrapper:
    forward-fill, then back-fill the leading gap, and an all-missing series
    becomes zeros. ``±inf`` counts as missing. A gap-free history is returned
    as-is (same object — the common case costs one ``isfinite`` pass).
    """
    x = np.asarray(history, dtype=np.float64)
    finite = np.isfinite(x)
    if finite.all():
        return x
    if not finite.any():
        return np.zeros_like(x)
    idx = np.where(finite, np.arange(x.size), -1)
    np.maximum.accumulate(idx, out=idx)            # last finite index so far
    out = np.where(idx >= 0, x[np.maximum(idx, 0)], np.nan)
    first = int(np.argmax(finite))                  # back-fill the leading gap
    out[:first] = x[first]
    return out


def channel_groups(n_channels: int, cap: int = MAX_JOINT_CHANNELS) -> list[np.ndarray]:
    """The joint-forecast channel groups of a ``n_channels``-variate series:
    one group when it fits under ``cap``, else ``ceil(n / cap)`` contiguous,
    near-equal groups in index order (``np.array_split``)."""
    n, cap = int(n_channels), int(cap)
    if n < 1 or cap < 1:
        raise ValueError(f"channel_groups needs n_channels >= 1 and cap >= 1; got {n}, {cap}")
    return [g.astype(np.int64) for g in np.array_split(np.arange(n), math.ceil(n / cap))]


def supports_joint(wrapper) -> bool:
    return callable(getattr(wrapper, "forecast_quantiles_joint", None))


def joint_quantiles_on_grid(wrapper, windows, horizon: int, target) -> np.ndarray:
    """``(B, C, horizon, len(target))``: ``wrapper.forecast_quantiles_joint``
    of ``B`` ``(C, L)`` windows (one C), reduced to the ``target`` levels
    exactly (never interpolated, as :func:`quantiles.forecast_on_grid`)."""
    source = getattr(wrapper, "quantile_levels", None)
    indices = quantile_indices(source, target)
    if indices is None:
        raise ValueError("wrapper does not contain every required benchmark quantile")
    out = np.asarray(wrapper.forecast_quantiles_joint(windows, horizon), dtype=np.float64)
    c = int(np.shape(windows[0])[0]) if len(windows) else 0
    expected = (len(windows), c, int(horizon), len(source))
    if out.shape != expected:
        raise ValueError(f"wrapper.forecast_quantiles_joint returned {out.shape}; "
                         f"expected {expected}")
    return out[..., indices]


def _as_window(w) -> np.ndarray:
    a = np.asarray(w, dtype=np.float64)
    if a.ndim == 2 and a.shape[0] == 1:
        return a.reshape(-1)
    if a.ndim not in (1, 2):
        raise ValueError(f"a history is (L,) or (C, L); got {a.shape}")
    return a


def forecast_windows(wrapper, windows, horizon: int, target, *, batch_size: int) -> list:
    """One ``(C, horizon, len(target))`` forecast per window (``C = 1`` for a
    univariate window).

    ``windows``: 1-D ``(L,)`` (or ``(1, L)``) univariate histories and 2-D
    ``(C, L)`` multivariate ones, already in the form the wrapper takes (raw
    for a ``handles_missing`` wrapper, imputed otherwise). Univariate windows
    are forecast through ``forecast_quantiles_batch`` in order, ``batch_size``
    per call, exactly as the univariate suites always batched them. A
    multivariate window is cut into :func:`channel_groups`; groups of one size
    are batched ``max(1, batch_size // C)`` windows per joint call (about
    ``batch_size`` channel rows, the univariate batch's token count). Without
    a joint head every channel is a univariate row: one flattened stream in
    window order, ``batch_size`` rows per call (the per-variate path)."""
    h = int(horizon)
    bs = max(1, int(batch_size))
    ws = [_as_window(w) for w in windows]
    out: list = [None] * len(ws)
    joint = supports_joint(wrapper)
    if not joint and any(w.ndim == 2 for w in ws):
        name = type(wrapper).__name__
        if name not in _FALLBACK_LOGGED:
            _FALLBACK_LOGGED.add(name)
            log.warning("multivariate: %s has no joint head (forecast_quantiles_joint); "
                        "each variate is forecast on its own", name)
    # univariate rows (every row of every window without a joint head)
    rows: list[np.ndarray] = []
    owner: list[tuple[int, int]] = []          # (window, channel) of each row
    for i, w in enumerate(ws):
        if w.ndim == 1:
            rows.append(w)
            owner.append((i, 0))
            out[i] = np.empty((1, h, len(target)), dtype=np.float64)
        elif not joint:
            out[i] = np.empty((w.shape[0], h, len(target)), dtype=np.float64)
            for c in range(w.shape[0]):
                rows.append(w[c])
                owner.append((i, c))
    for s in range(0, len(rows), bs):
        q = forecast_on_grid(wrapper, rows[s:s + bs], h, target)
        for j, (i, c) in enumerate(owner[s:s + bs]):
            out[i][c] = q[j]
    if not joint:
        return out
    # joint groups, batched by group size in window order
    by_size: dict[int, list[tuple[int, np.ndarray]]] = {}
    for i, w in enumerate(ws):
        if w.ndim != 2:
            continue
        out[i] = np.empty((w.shape[0], h, len(target)), dtype=np.float64)
        for g in channel_groups(w.shape[0]):
            by_size.setdefault(len(g), []).append((i, g))
    for c, jobs in sorted(by_size.items()):
        per_call = max(1, bs // c)
        for s in range(0, len(jobs), per_call):
            chunk = jobs[s:s + per_call]
            q = joint_quantiles_on_grid(wrapper, [ws[i][g] for i, g in chunk], h, target)
            for j, (i, g) in enumerate(chunk):
                out[i][g] = q[j]
    return out
