"""The public-bench forecast of a lane B (Track A) entry, run INSIDE the
judge-pod sandbox (``sandbox_child`` op ``bench``; :mod:`.bench_entry` drives
it). Pure numpy at import time; torch is imported lazily by the shared
:class:`~cascade.eval.pad_mask.ObservedMaskWrapper` methods it reuses.

Owner 2026-12-26 ("I want the full gift score not a subsample"; "NO
same-value padding"): an entry is scored on the WHOLE public suites with the
official harness and aggregation (``benchmarks/``), so its CRPS / MASE
compare with the lane D king's bench. The lane D king bench runs the sidecar
under ``observed_mask/3`` (``cascade.eval.lane_d_bench_sweep``): the pinned
pyramid wrapper wrapped in ``ObservedMaskWrapper``. The entry gets the same
convention from the SAME code (``ObservedMaskWrapper._prep`` /
``_parameters`` / ``forecast_quantiles_batch`` / ``forecast_quantiles_joint``,
``pad_mask.observed_context`` / ``leading_pad_points`` /
``leading_pad_patches``):

* the sidecar hands the RAW history (the client advertises
  ``handles_missing``: the sidecar's ``impute_history`` forward / back fill is
  never applied to a lane B entry);
* left padding and non-finite points hold ``FILL_VALUE`` (0.0) AND are
  UNOBSERVED in the model's input mask; the scaler (``causal_standardize``)
  counts observed points only; a patch more than half missing is unobserved
  as a whole; the forecast horizon is masked;
* a multivariate ``(C, L)`` series is forecast JOINTLY (one model input),
  each channel with its own mask and scaler;
* the 9 benchmark levels are picked out of the head's grid by exact match
  (``lane_d_scorer.level_indices``), never interpolated.

**Leading padding is never an attention key** (``observed_mask/2+``). The
lane D king bench enforces it with a hook on the released pyramid attention
(``LeadingPadKeys``, hash-pinned); a lane B entry may replace attention
(``moe_rule``), so that hook cannot be trusted to reach its keys. Instead:

* ``pad_keys = "native"``: an entry whose ``forward`` takes ``pad_mask`` runs
  at its full declared context with the padding patches passed as
  ``pad_mask`` (the lane D convention exactly, the padding mask kept apart
  from the observed mask);
* ``pad_keys = "trimmed"`` (every other entry): a patch that is ENTIRELY left
  padding is not given to the model at all. The input is the history padded
  only up to its own patch boundary (``ceil(n / patch) * patch`` points,
  capped at the context), so no token of the input is whole padding and no
  attention of any architecture can use one as a key. The remaining partial
  boundary patch's padding points are 0.0 + unobserved as above, and a
  missing value (NaN) is never treated as padding. Windows are grouped by
  that input length (one forward per length).

Batches are cut into micro-batches of at most
``lane_d_scorer.MAX_FORWARD_TOKENS`` patch tokens (#785, the same rule as the
lane B judge); in exact arithmetic a window's forecast is independent of its
batch (the lane B singleton audit enforces it for every entry).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..eval.pad_mask import COUNT_KEYS, ObservedMaskWrapper, takes_pad_mask

PAD_KEYS_MODES = ("native", "trimmed")


class EntryObservedMask(ObservedMaskWrapper):
    """:class:`ObservedMaskWrapper` over a built lane B entry model (the
    sandbox child's ``(pm, cfg, model)``) at input length ``context``.

    ``ObservedMaskWrapper.__init__`` is deliberately NOT called: it insists
    on the pinned pyramid wrapper and installs the attention hook, neither of
    which applies to miner code. Every forecasting method is the shared
    class's, unchanged. ``pad_keys`` is on only for a native ``pad_mask``
    forward; otherwise the caller trims whole-padding patches
    (:func:`input_length`) so none exist."""

    def __init__(self, pm, model, *, context: int, patch_size: int, device: str) -> None:
        self.native_pad = bool(takes_pad_mask(model))
        self.pad_keys = self.native_pad
        self.pad_hook = None
        self.inner = None
        self.m = pm
        self.side_t = None
        # an entry with side inputs gets ``side=`` on every model call (the
        # judge's call convention, sandbox_child._forward_side); the side
        # tensors of the current micro-batch are set by bench_quantiles
        self.model = _SideCall(model, self)
        self.device = device
        levels = list(pm.QUANTILE_LEVELS)
        self.cfg = SimpleNamespace(context_length=int(context), patch_size=int(patch_size),
                                   num_quantiles=len(levels))
        self.quantile_levels = levels
        self.counts = dict.fromkeys(COUNT_KEYS, 0)

    @property
    def pad_keys_mode(self) -> str:
        return "native" if self.native_pad else "trimmed"


class _SideCall:
    """``model(...)`` with ``side=owner.side_t`` added when it is set."""

    def __init__(self, model, owner) -> None:
        self.model = model
        self.owner = owner

    def __call__(self, *args, **kw):
        if self.owner.side_t is not None:
            kw["side"] = self.owner.side_t
        return self.model(*args, **kw)


def window_kind(histories) -> int:
    """``0`` for a batch of 1-D histories, ``C`` for a batch of ``(C, L)``
    windows of one ``C``. ``ValueError`` for an empty or mixed batch."""
    shapes = [np.shape(h) for h in histories]
    if not shapes:
        raise ValueError("bench batch is empty")
    if all(len(s) == 1 for s in shapes):
        return 0
    if all(len(s) == 2 for s in shapes) and len({s[0] for s in shapes}) == 1 \
            and int(shapes[0][0]) >= 1:
        return int(shapes[0][0])
    raise ValueError(f"bench batch mixes shapes {sorted(set(shapes))[:4]}: one call takes "
                     "1-D histories or (C, L) windows of one C")


def input_length(n_points: int, context: int, patch_size: int, *, native: bool) -> int:
    """The model input length of a history of ``n_points``: the full
    ``context`` for a native ``pad_mask`` entry, else the history padded up
    to its own patch boundary only (no whole-padding patch), at least one
    patch and at most ``context``."""
    ctx, ps = int(context), int(patch_size)
    if native:
        return ctx
    return min(ctx, max(ps, -(-int(n_points) // ps) * ps))


def chunk_size(length: int, horizon: int, patch_size: int, channels: int,
               max_tokens: int) -> int:
    """Windows per model forward: ``lane_d_scorer.forward_batch_size`` at
    the model input length."""
    from ..eval.lane_d_scorer import forward_batch_size

    return forward_batch_size(int(length), int(horizon), int(patch_size),
                              channels=max(1, int(channels)), max_tokens=int(max_tokens))


def bench_quantiles(pm, cfg, model, histories, *, context: int, horizon: int, device: str,
                    contexts=None, wrapper_factory=None, max_tokens: int | None = None,
                    side_inputs=(), side: dict | None = None,
                    side_tensors=None) -> tuple[np.ndarray, dict]:
    """``(q, info)``: ``q`` is ``(B, horizon, 9)`` for 1-D histories or
    ``(B, C, horizon, 9)`` for ``(C, L)`` windows, at the benchmark levels
    (0.1 .. 0.9), in input order; ``info`` = ``{"pad_keys": mode, "counts":
    {...}}``. ``wrapper_factory(length)`` replaces :class:`EntryObservedMask`
    at input length ``length`` (tests). ``side_inputs`` / ``side``: the
    entry's declared channels and the batch's window-aligned side arrays;
    each micro-batch's model call gets its windows' tensors
    (``sandbox_child._side_tensors``, or ``side_tensors`` in tests)."""
    from ..eval import lane_d_scorer as S

    ctx = S.declared_context(context, S.SCORER_CONTEXTS if contexts is None else contexts)
    h = S._checked_horizon(horizon)
    ps = int(cfg.patch_size)
    ws = [np.asarray(x, dtype=np.float64) for x in histories]
    c = window_kind(ws)

    def make(length: int):
        if wrapper_factory is not None:
            return wrapper_factory(length)
        return EntryObservedMask(pm, model, context=length, patch_size=ps, device=device)

    native = bool(takes_pad_mask(model)) if wrapper_factory is None else \
        make(ctx).pad_keys_mode == "native"
    groups: dict[int, list[int]] = {}
    for i, w in enumerate(ws):
        groups.setdefault(input_length(w.shape[-1], ctx, ps, native=native), []).append(i)
    tokens = S.MAX_FORWARD_TOKENS if max_tokens is None else int(max_tokens)
    out: list = [None] * len(ws)
    mode, counts = ("native" if native else "trimmed"), dict.fromkeys(COUNT_KEYS, 0)
    for length in sorted(groups):
        w = make(length)
        idx = groups[length]
        picks = np.asarray(S.level_indices(w.quantile_levels), dtype=np.int64)
        step = chunk_size(length, h, ps, c or 1, tokens)
        for s in range(0, len(idx), step):
            part = [ws[i] for i in idx[s:s + step]]
            if side_inputs:
                if side_tensors is None:
                    from .sandbox_child import _side_tensors as side_tensors
                n_future = -(-h // ps) * ps
                w.side_t = side_tensors(tuple(side_inputs), side or {}, idx[s:s + step],
                                        length, n_future, device)
            if c:
                q = np.asarray(w.forecast_quantiles_joint(part, h), dtype=np.float64)
                want = (len(part), c, h, len(w.quantile_levels))
            else:
                q = np.asarray(w.forecast_quantiles_batch(part, h), dtype=np.float64)
                want = (len(part), h, len(w.quantile_levels))
            if q.shape != want:
                raise ValueError(f"bench forecast shape {q.shape}, expected {want}")
            for j, i in enumerate(idx[s:s + step]):
                out[i] = q[j][..., picks]
        mode = getattr(w, "pad_keys_mode", mode)
        for k, v in dict(getattr(w, "counts", {}) or {}).items():
            counts[k] = counts.get(k, 0) + int(v)
    return np.stack(out), {"pad_keys": mode, "counts": counts}


__all__ = ["EntryObservedMask", "PAD_KEYS_MODES", "bench_quantiles", "chunk_size",
           "input_length", "window_kind"]
