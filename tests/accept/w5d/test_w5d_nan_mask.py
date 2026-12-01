"""Lane D masks missing history values (owner 2026-12-01: "it's meant to mask
NaN"; README "Missing values are masked").

The scorer (live and public judging, ``cascade lane-d test``, the T7 and
env-qual runs: every lane D forecast through
:func:`cascade.eval.lane_d_scorer.forecast_quantiles`) fills a non-finite
history point with 0.0 and passes it to the model as UNOBSERVED in the point
mask it already takes for the horizon (the scaler and the stem read it). The
torch-free tests pin the numpy mask construction and the pre-load rules; the
``torch`` ones (CI only, never on the box) pin that the mask reaches the
model call and that an all-finite input is unchanged.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from .helpers import HORIZON, LAUNCH_CONTEXTS, PATCH, series

torch_mark = pytest.mark.torch


@pytest.fixture
def no_torch(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "safetensors.torch", None)


def _observed_rows():
    import cascade.eval.lane_d_scorer as scorer

    fn = getattr(scorer, "observed_rows", None)
    assert callable(fn), ("lane_d_scorer.observed_rows(rows, patch_size) builds the "
                          "(values, observed) pair the model call masks with")
    return fn


def _config_dir(tmp_path):
    d = tmp_path / "ckpt"
    d.mkdir()
    (d / "config.json").write_text(f'{{"moe": {{"patch_size": {PATCH}}}}}', encoding="utf-8")
    return d


# ── torch-free: the mask construction ────────────────────────────────────────


def test_a_nan_point_is_filled_and_unobserved():
    fn = _observed_rows()
    row = series(4 * PATCH, seed=1)
    row[5] = np.nan
    row[70] = np.inf
    values, observed = fn(row[None], PATCH)
    assert values.shape == observed.shape == (1, 4 * PATCH)
    assert np.isfinite(values).all(), "every non-finite point is filled"
    assert values[0, 5] == 0.0 and values[0, 70] == 0.0, "the fill is the inert 0.0"
    assert not observed[0, 5] and not observed[0, 70], "a missing point is unobserved"
    assert observed[0].sum() == 4 * PATCH - 2, "scattered NaN stays per point"
    keep = np.isfinite(row)
    assert np.array_equal(values[0, keep], row[keep]), "observed values are untouched"


def test_a_mostly_missing_patch_is_unobserved_as_a_whole():
    fn = _observed_rows()
    row = series(3 * PATCH, seed=2)
    row[PATCH:PATCH + PATCH // 2 + 1] = np.nan          # > half of patch 1
    values, observed = fn(row[None], PATCH)
    assert not observed[0, PATCH:2 * PATCH].any(), "the patch's real points go too"
    assert (values[0, PATCH:2 * PATCH] == 0.0).all()
    assert observed[0, :PATCH].all() and observed[0, 2 * PATCH:].all()


def test_an_all_finite_input_is_its_own_values_and_fully_observed():
    fn = _observed_rows()
    rows = np.stack([series(2 * PATCH, seed=s) for s in range(3)])
    values, observed = fn(rows, PATCH)
    assert np.array_equal(values, rows) and observed.all()
    multi = np.stack([rows, rows + 1.0])                  # (B, C, L)
    multi[1, 2, 7] = np.nan
    values, observed = fn(multi, PATCH)
    assert values.shape == observed.shape == multi.shape
    assert not observed[1, 2, 7] and observed.sum() == multi.size - 1, "per channel"


def test_a_nan_history_is_masked_not_refused(no_torch, tmp_path):
    """A NaN in a history no longer refuses the window: it gets past every
    pre-load check and reaches the model load (``import torch`` is blocked
    here, so the load is where it stops)."""
    from cascade.eval.lane_d_scorer import forecast_quantiles

    h = series(4 * PATCH, seed=3)
    h[10] = np.nan
    d = _config_dir(tmp_path)
    try:
        forecast_quantiles(d, [h], context=4096, horizon=HORIZON, contexts=LAUNCH_CONTEXTS)
    except ImportError:
        pass                                              # past the history checks
    except ValueError as e:
        raise AssertionError(f"a NaN history point was refused ({e}); it must be masked") from e


def test_a_history_with_nothing_observed_is_refused_before_loading(no_torch, tmp_path):
    from cascade.eval.lane_d_scorer import forecast_quantiles

    d = _config_dir(tmp_path)
    with pytest.raises(ValueError, match="no finite"):
        forecast_quantiles(d, [np.full(4 * PATCH, np.nan)], context=4096, horizon=HORIZON)
    tail = np.concatenate([series(PATCH, seed=4), np.full(4096, np.nan)])
    with pytest.raises(ValueError, match="no finite"):   # nothing in the model input
        forecast_quantiles(d, [tail], context=4096, horizon=HORIZON)


# ── torch (CI only): the mask reaches the model ──────────────────────────────


@pytest.fixture
def entry(tmp_path_factory):
    import torch

    from .test_w5d_scorer import _checkpoints

    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield _checkpoints(str(tmp_path_factory.getbasetemp() / "w5d_ckpts"))["entry"]
    finally:
        torch.set_num_threads(threads)


@torch_mark
def test_the_observed_mask_reaches_the_model_call(entry, monkeypatch):
    _observed_rows()  # the seam exists (fails on base by assertion)
    from cascade.eval.lane_d_scorer import forecast_quantiles
    from cascade.trainer import pyramid_model as pm

    masks = []
    orig = pm.CascadeMoEModel.forward

    def spy(self, patches, mask=None, *a, **k):
        masks.append(None if mask is None else mask.detach().clone())
        return orig(self, patches, mask, *a, **k)

    monkeypatch.setattr(pm.CascadeMoEModel, "forward", spy)
    h = series(4 * PATCH, seed=5)
    h[[3, 40]] = np.nan
    q = forecast_quantiles(entry, [h], context=4096, horizon=HORIZON)
    assert np.isfinite(q).all()
    (mask,) = masks
    flat = mask.reshape(-1)
    assert bool(flat[3]) and bool(flat[40]), "the NaN points are masked in the model call"
    assert int(flat[:4 * PATCH].sum()) == 2, "the observed points are not"
    assert bool(flat[4 * PATCH:].all()), "the horizon stays masked"


@torch_mark
def test_an_all_finite_forecast_is_unchanged_and_the_fill_value_is_inert(entry):
    _observed_rows()  # the seam exists (fails on base by assertion)
    from cascade.eval.lane_d_scorer import forecast_quantiles

    h = series(4 * PATCH, seed=6)
    base = forecast_quantiles(entry, [h], context=4096, horizon=HORIZON)
    again = forecast_quantiles(entry, [h.copy()], context=4096, horizon=HORIZON)
    assert np.array_equal(base, again)
    a, b = h.copy(), h.copy()
    a[17], b[17] = np.nan, -np.inf
    qa = forecast_quantiles(entry, [a], context=4096, horizon=HORIZON)
    qb = forecast_quantiles(entry, [b], context=4096, horizon=HORIZON)
    assert np.array_equal(qa, qb), "NaN and inf are the same unobserved point"
    c = h.copy()
    c[17] = 0.0
    assert not np.array_equal(qa, forecast_quantiles(entry, [c], context=4096,
                                                     horizon=HORIZON)), (
        "a masked point must not score like an observed 0.0")


@torch_mark
def test_the_scorer_masks_exactly_as_the_shared_observed_mask_wrapper(tmp_path_factory):
    """One rule, not a new one: on a full-context history (nothing to pad)
    with NaN, the scorer's forecast equals ``pad_mask.ObservedMaskWrapper``
    around the checkpoint's byte-pinned wrapper (the bench sidecar's
    ``observed_mask/3`` path) at the nine scoring levels."""
    import importlib.util
    import json

    import torch

    from cascade.eval.lane_d_scorer import SCORING_LEVELS, forecast_quantiles, level_indices
    from cascade.eval.pad_mask import ObservedMaskWrapper

    from .test_w5d_scorer import _checkpoints

    house = _checkpoints(str(tmp_path_factory.getbasetemp() / "w5d_ckpts"))["house"]
    ctx = int(json.loads((house / "config.json").read_text())["moe"]["context_length"])
    h = series(ctx, seed=7)
    h[[11, 500, 501, ctx - 40]] = np.nan
    h[64:64 + PATCH // 2 + 3] = np.nan                    # one mostly-missing patch
    spec = importlib.util.spec_from_file_location("w5d_pinned_wrapper",
                                                  house / "forecast_wrapper.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        wrapped = ObservedMaskWrapper(mod.Wrapper(str(house)), pad_keys=True)
        want = wrapped.forecast_quantiles_batch([h], HORIZON)[0]
        try:
            got = forecast_quantiles(house, [h], context=ctx, horizon=HORIZON)[0]
        except ValueError as e:
            raise AssertionError(f"the scorer refused a NaN history ({e})") from e
    finally:
        torch.set_num_threads(threads)
    picks = level_indices(wrapped.quantile_levels, SCORING_LEVELS)
    assert np.allclose(got, want[:, picks], rtol=1e-5, atol=1e-5), (
        "the lane D scorer's mask is the shared observed-mask rule")
