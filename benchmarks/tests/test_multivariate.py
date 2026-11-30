"""observed_mask/3 through real gluonts (no torch, no network): a multivariate
GIFT-Eval / BOOM entry is ONE joint forecast, emitted as gluonts' multivariate
``QuantileForecast``, and ``evaluate_model(axis=None)`` scores it over every
(series, variate, step) — the same pooled terms the univariate split scored,
so the vendored Seasonal-Naive baselines still normalise it."""

from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd
import pytest
from cascade_benchmark.predictor import CheckpointPredictor, clear_wrapper_cache
from cascade_benchmark.suites._common import QUANTILE_LEVELS
from gluonts.dataset.common import ListDataset
from gluonts.dataset.split import split
from gluonts.ev.metrics import MAE, MASE, MeanWeightedSumQuantileLoss
from gluonts.model import evaluate_model

WRAPPER = textwrap.dedent(
    """
    import json
    from pathlib import Path

    import numpy as np

    Z = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]) - 0.5

    class Wrapper:
        quantile_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        handles_missing = True

        def __init__(self, checkpoint_dir, device="cpu"):
            self.cross = float(json.loads((Path(checkpoint_dir) / "config.json").read_text())["cross"])

        @staticmethod
        def _own(h):
            return float(np.nanmean(np.asarray(h, dtype=np.float64)[-6:]))

        def forecast_quantiles_batch(self, histories, horizon):
            return np.stack([np.tile(self._own(h) + Z, (horizon, 1)) for h in histories])

        def forecast_quantiles_joint(self, windows, horizon):
            out = []
            for w in windows:
                own = np.array([self._own(r) for r in w])
                out.append([np.tile(o + self.cross * own.mean() + Z, (horizon, 1)) for o in own])
            return np.asarray(out)
    """
)

H = 6


def _ckpt(tmp_path, cross: float) -> str:
    d = tmp_path / f"ckpt-{cross}"
    d.mkdir()
    (d / "forecast_wrapper.py").write_text(WRAPPER)
    (d / "config.json").write_text(f'{{"cross": {cross}}}')
    return str(d)


def _data(multivariate: bool):
    rng = np.random.default_rng(0)
    series = [np.cumsum(rng.standard_normal((3, 80)), axis=1) + 20 * (1 + np.arange(3))[:, None]
              for _ in range(4)]
    start = pd.Period("2020-01-01", freq="h")
    if multivariate:
        entries = [{"start": start, "target": s, "item_id": f"s{i}"} for i, s in enumerate(series)]
        ds = ListDataset(entries, freq="h", one_dim_target=False)
    else:
        entries = [{"start": start, "target": row, "item_id": f"s{i}/{v}"}
                   for i, s in enumerate(series) for v, row in enumerate(s)]
        ds = ListDataset(entries, freq="h")
    _, gen = split(ds, offset=-H)
    return gen.generate_instances(prediction_length=H, windows=1)


def _score(ckpt: str, test_data) -> dict:
    pred = CheckpointPredictor(ckpt, prediction_length=H, batch_size=64)
    res = evaluate_model(pred, test_data=test_data,
                         metrics=[MASE(), MAE(), MeanWeightedSumQuantileLoss(
                             quantile_levels=list(QUANTILE_LEVELS))],
                         batch_size=512, axis=None, mask_invalid_label=True,
                         allow_nan_forecast=False, seasonality=1)
    return {"MASE": float(res["MASE[0.5]"][0]), "MAE": float(res["MAE[0.5]"][0]),
            "CRPS": float(res["mean_weighted_sum_quantile_loss"][0])}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("CASCADE_BENCH_METHOD", "observed_mask/3")
    clear_wrapper_cache()
    yield
    clear_wrapper_cache()


def test_multivariate_scoring_pools_the_univariate_terms(tmp_path):
    # no cross-channel term: the joint forecast equals the per-variate one, so
    # the multivariate evaluation must equal the univariate split's exactly
    ckpt = _ckpt(tmp_path, 0.0)
    mv, uni = _score(ckpt, _data(True)), _score(ckpt, _data(False))
    for k in ("MASE", "MAE", "CRPS"):
        assert mv[k] == pytest.approx(uni[k], rel=1e-12), k


def test_multivariate_entries_are_forecast_jointly(tmp_path):
    joint = CheckpointPredictor(_ckpt(tmp_path, 0.5), prediction_length=H)
    fcs = list(joint.predict(_data(True).input))
    assert len(fcs) == 4 and fcs[0].forecast_array.shape == (9, H, 3)
    entry = next(iter(_data(True).input))
    own = np.array([float(np.mean(r[-6:])) for r in entry["target"]])
    np.testing.assert_allclose(fcs[0].quantile(0.5)[0], own + 0.5 * own.mean())


def test_older_methods_keep_the_per_variate_forecast(tmp_path, monkeypatch):
    monkeypatch.setenv("CASCADE_BENCH_METHOD", "observed_mask/2")
    pred = CheckpointPredictor(_ckpt(tmp_path, 0.5), prediction_length=H)
    fc = next(iter(pred.predict(_data(True).input)))
    entry = next(iter(_data(True).input))
    own = np.array([float(np.mean(r[-6:])) for r in entry["target"]])
    np.testing.assert_allclose(fc.quantile(0.5)[0], own)
