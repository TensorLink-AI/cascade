"""Adapt a trained cascade checkpoint to the gluonts ``Predictor`` interface.

Every cascade checkpoint ships a ``forecast_wrapper.py``. CPM-era checkpoints
expose the quantile head directly::

    Wrapper(checkpoint_dir, device).forecast_quantiles_batch(histories, horizon)
        -> np.ndarray of shape (B, horizon, num_q)   # levels in .quantile_levels

which is what the benchmark metrics actually consume — MASE/MAE read the 0.5
quantile and CRPS (``mean_weighted_sum_quantile_loss``) reads the full 9-level
grid — so we emit gluonts ``QuantileForecast`` objects straight from the head:
no Monte-Carlo sampling, and the forward passes are batched across series
(``batch_size``), which is what makes full GIFT-Eval/BOOM sweeps tractable.

Older checkpoints only expose the validator contract::

    Wrapper(checkpoint_dir, device).forecast(history_1d, horizon, num_samples)
        -> np.ndarray of shape (1, num_samples, horizon)

for those we fall back to the original per-series ``SampleForecast`` path.

Multivariate entries (``(V, T)`` targets): under the bench method
``observed_mask/3`` (``observed.joint_multivariate``) the gluonts suites keep
GIFT-Eval / BOOM's multivariate series whole (``suites/_common.py``) and each
one is forecast JOINTLY, its V channels one ``(C, L)`` model input, at most
32 per input (``multivariate.forecast_windows``). The forecast is gluonts'
multivariate ``QuantileForecast`` ``(num_q, h, V)``. Under an older method
(an audit re-sweep) the suites univariate-ize upstream and a multivariate
entry, if one reaches here, is forecast one variate at a time and stacked.

Missing values: 23 of GIFT-Eval's 97 configs (electricity, bitbrains,
kdd_cup_2018, car_parts, restaurant, hierarchical_sales, temperature_rain,
jena_weather hourly long) carry NaN in the history — the ``_with_missing``
sets by design, the others as late-start padding. The cascade wrapper is the
validator's trusted inference path and the private pool has no gaps, so it
propagates NaN → a NaN forecast → gluonts raises ``Forecast contains NaN
values`` → the whole config is dropped. A
``cascade_pyramid`` checkpoint follows GIFT-Eval's own convention
(``observed.py``: the GluonTS observed mask. Left padding and NaN are
unobserved, and the scaler reads observed points only). The pinned wrapper
file stays byte-identical to what the validator scores with. Any other
architecture still gets ``impute_history``: forward-fill, then back-fill,
and an all-missing series becomes zeros.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from gluonts.dataset import Dataset
from gluonts.dataset.field_names import FieldName
from gluonts.model.forecast import Forecast, QuantileForecast, SampleForecast
from gluonts.model.predictor import Predictor

from .multivariate import forecast_windows, impute_history  # noqa: F401 — re-exported
from .observed import adapt, joint_multivariate
from .quantiles import forecast_on_grid, quantile_indices

# The grid the gluonts metrics are configured with (suites/_common.py's
# QUANTILE_LEVELS — kept local because the suites import this module).
_METRIC_QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _load_wrapper(checkpoint_dir: Path, device: str):
    """Import ``forecast_wrapper.Wrapper`` from the checkpoint and instantiate it.

    Mirrors ``cascade.validator.evaluator.load_forecaster`` — the wrapper is
    owner-produced and trusted, so no sandboxing is applied.
    """
    wrapper_py = checkpoint_dir / "forecast_wrapper.py"
    if not wrapper_py.is_file():
        raise FileNotFoundError(f"missing forecast_wrapper.py in {checkpoint_dir}")
    spec = importlib.util.spec_from_file_location("cascade_bench_wrapper", wrapper_py)
    if spec is None or spec.loader is None:
        raise ImportError("could not load forecast_wrapper spec")
    module = importlib.util.module_from_spec(spec)
    sys.modules["cascade_bench_wrapper"] = module
    spec.loader.exec_module(module)
    Wrapper = getattr(module, "Wrapper", None)
    if Wrapper is None:
        raise AttributeError("forecast_wrapper.py defines no `Wrapper` class")
    # cascade_pyramid: GIFT-Eval / GluonTS observed mask (observed.py); any
    # other architecture is returned as loaded.
    return adapt(Wrapper(str(checkpoint_dir), device=device))


# One loaded wrapper per (checkpoint, device) per process. The GIFT-Eval / BOOM
# path used to build a fresh ``CheckpointPredictor`` — re-importing the wrapper
# and reloading the weights — for every one of its ~100 / ~2,800 configs; a
# sweep worker now loads each checkpoint once. Reuse is numerically inert for
# cascade's wrappers: they are stateless after ``__init__`` (``eval()`` mode,
# ``no_grad``; the quantile head is deterministic and the sample path seeds a
# fresh generator per window from the history bytes), so the Nth call returns
# what a freshly loaded wrapper would. A wrapper that kept RNG state across
# calls would not be — the validator only ever benches the release's own
# byte-pinned wrapper (``cascade.eval.checkpoint_guard``).
_WRAPPER_CACHE: dict[tuple[str, str], object] = {}


def _cache_key(checkpoint_dir, device: str) -> tuple[str, str]:
    return str(Path(checkpoint_dir).resolve()), str(device)


def load_wrapper_cached(checkpoint_dir, device: str = "cpu"):
    """:func:`_load_wrapper`, memoised per ``(resolved checkpoint dir, device)``
    for the life of the process. A load that raises is not cached (the next
    caller retries and sees the same error)."""
    key = _cache_key(checkpoint_dir, device)
    hit = _WRAPPER_CACHE.get(key)
    if hit is None:
        hit = _WRAPPER_CACHE[key] = _load_wrapper(Path(checkpoint_dir), device)
    return hit


def clear_wrapper_cache() -> None:
    """Drop every cached wrapper (tests; a long-lived caller between sweeps)."""
    _WRAPPER_CACHE.clear()


class CheckpointPredictor(Predictor):
    """gluonts predictor backed by a cascade checkpoint's forecast wrapper."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        prediction_length: int,
        *,
        num_samples: int = 100,
        device: str = "cpu",
        batch_size: int = 64,
    ) -> None:
        super().__init__(prediction_length=prediction_length)
        self.num_samples = int(num_samples)
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self._wrapper = load_wrapper_cached(checkpoint_dir, device)
        # A wrapper that advertises ``handles_missing = True`` takes the raw
        # history and turns non-finite entries into its own observation mask
        # (the CPM mask channel); everything else gets ``impute_history``.
        self._handles_missing = bool(getattr(self._wrapper, "handles_missing", False))
        levels = getattr(self._wrapper, "quantile_levels", None)
        # A richer head is comparable when it contains every metric level.
        # Missing levels still use the existing sample path; no interpolation.
        self._use_quantiles = (hasattr(self._wrapper, "forecast_quantiles_batch")
            and quantile_indices(levels, _METRIC_QUANTILE_LEVELS) is not None)
        if self._use_quantiles:
            self._forecast_keys = [f"{float(v):g}" for v in _METRIC_QUANTILE_LEVELS]
        # observed_mask/3: a multivariate entry is one joint forecast
        self._joint = joint_multivariate()

    def predict(self, dataset: Dataset, **kwargs) -> Iterator[Forecast]:
        if self._use_quantiles:
            yield from self._predict_quantiles(dataset)
        else:
            yield from self._predict_samples(dataset)

    # ── quantile-head path (CPM checkpoints): batched, no sampling ────────────

    def _predict_quantiles(self, dataset: Dataset) -> Iterator[QuantileForecast]:
        pending: list[tuple] = []  # (start, item_id, ndim, n_time, [histories])
        n_series = 0
        for entry in dataset:
            target = np.asarray(entry[FieldName.TARGET], dtype=np.float64)
            histories = [target] if target.ndim == 1 else list(target)
            if not self._handles_missing:
                histories = [impute_history(h) for h in histories]
            pending.append(
                (entry[FieldName.START], entry.get(FieldName.ITEM_ID),
                 target.ndim, target.shape[-1], histories)
            )
            n_series += len(histories)
            if n_series >= self.batch_size:
                yield from self._flush_quantiles(pending)
                pending, n_series = [], 0
        if pending:
            yield from self._flush_quantiles(pending)

    def _flush_quantiles(self, pending: list[tuple]) -> Iterator[QuantileForecast]:
        h = self.prediction_length
        if self._joint and any(ndim != 1 for _, _, ndim, _, _ in pending):
            # observed_mask/3: each multivariate entry is ONE (V, T) window
            windows = [hs[0] if ndim == 1 else np.stack(hs) for _, _, ndim, _, hs in pending]
            fc = forecast_windows(self._wrapper, windows, h, _METRIC_QUANTILE_LEVELS,
                                  batch_size=self.batch_size)
            for (start, item_id, ndim, n_time, _hs), q in zip(pending, fc, strict=True):
                # q (V, h, num_q) -> univariate (num_q, h) / multivariate (num_q, h, V)
                arrays = q[0].T if ndim == 1 else np.transpose(q, (2, 1, 0))
                yield QuantileForecast(
                    forecast_arrays=arrays,
                    forecast_keys=self._forecast_keys,
                    start_date=start + n_time,
                    item_id=item_id,
                )
            return
        histories = [h for *_, hs in pending for h in hs]
        q = forecast_on_grid(self._wrapper, histories, h, _METRIC_QUANTILE_LEVELS)
        i = 0
        for start, item_id, ndim, n_time, hs in pending:
            rows = q[i : i + len(hs)]
            i += len(hs)
            # univariate (num_q, h); gluonts multivariate layout (num_q, h, num_variates)
            arrays = rows[0].T if ndim == 1 else np.stack([r.T for r in rows], axis=-1)
            yield QuantileForecast(
                forecast_arrays=arrays,
                forecast_keys=self._forecast_keys,
                start_date=start + n_time,
                item_id=item_id,
            )

    # ── legacy sample path (pre-CPM checkpoints) ──────────────────────────────

    def _forecast_1d(self, history: np.ndarray, horizon: int) -> np.ndarray:
        """Return samples of shape ``(num_samples, horizon)`` for one series."""
        if not self._handles_missing:
            history = impute_history(history)
        out = np.asarray(
            self._wrapper.forecast(history, horizon, self.num_samples), dtype=np.float64
        )
        # The wrapper contract is (1, num_samples, horizon); drop the batch axis.
        if out.shape != (1, self.num_samples, horizon):
            raise ValueError(
                f"wrapper.forecast returned {out.shape}; "
                f"expected (1, {self.num_samples}, {horizon})"
            )
        return out[0]

    def _predict_samples(self, dataset: Dataset) -> Iterator[SampleForecast]:
        for entry in dataset:
            target = np.asarray(entry[FieldName.TARGET], dtype=np.float64)
            start = entry[FieldName.START]
            item_id = entry.get(FieldName.ITEM_ID)
            h = self.prediction_length

            if target.ndim == 1:
                samples = self._forecast_1d(target, h)  # (num_samples, h)
            else:
                # Multivariate: (num_variates, time). Forecast each variate
                # independently and stack to gluonts' (num_samples, h, dim).
                per_variate = [self._forecast_1d(target[v], h) for v in range(target.shape[0])]
                samples = np.stack(per_variate, axis=-1)  # (num_samples, h, dim)

            yield SampleForecast(
                samples=samples, start_date=start + target.shape[-1], item_id=item_id
            )
