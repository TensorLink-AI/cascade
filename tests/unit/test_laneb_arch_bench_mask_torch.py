"""The in-sandbox bench forecast of a lane B entry MASKS missing points and
left padding (owner 2026-12-26: filled AND masked into the model input, the
lane D king bench's observed_mask/3 convention), and forecasts a
multivariate window jointly. Needs torch (CI's full suite); skipped in the
torch-free lane B job and never run on the validator box."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cascade.laneb_arch.bench_mask import EntryObservedMask, bench_quantiles  # noqa: E402

pytestmark = pytest.mark.requires_torch


class RecordingModel(torch.nn.Module):
    """A miner-shaped model: ``model(z, mask=, with_parameters=True)``,
    returns zero head parameters and records what it was given."""

    def __init__(self, pm):
        super().__init__()
        self.pm = pm
        self.seen = []

    def forward(self, patches, mask=None, with_parameters=True):
        self.seen.append((patches.detach().clone(), mask.detach().clone()))
        b, c, p, ps = patches.shape
        return patches.new_zeros(b, c, p, ps, self.pm.HEAD_CHANNELS)


@pytest.fixture
def pm():
    from cascade.trainer import pyramid_model

    return pyramid_model


def test_nan_and_left_padding_are_filled_and_masked(pm):
    model = RecordingModel(pm)
    cfg = pm.CascadeMoEConfig(patch_size=32)
    hist = np.arange(1.0, 101.0)
    hist[[10, 50, 51]] = np.nan                       # scattered gaps
    hist[64:96] = np.nan                              # a whole missing patch (real points)
    q, info = bench_quantiles(pm, cfg, model, [hist], context=4096, horizon=40, device="cpu")
    assert q.shape == (1, 40, 9) and np.isfinite(q).all()
    # no pad_mask arg: whole-padding patches are never given to the model
    assert info["pad_keys"] == "trimmed"
    z, mask = model.seen[0]
    flat_z, flat_m = z.reshape(-1), mask.reshape(-1).bool()
    L = 128                                           # 100 points -> its own patch boundary
    pad = L - hist.size
    # the left padding is 0.0 and MASKED (unobserved), never a copied value
    assert flat_m[:pad].all() and (flat_z[:pad] == 0).all()
    real = np.arange(hist.size) + pad
    nan_at = real[~np.isfinite(hist)]
    # every NaN point is MASKED (unobserved), not just filled ...
    assert flat_m[torch.as_tensor(nan_at)].all()
    # ... and filled: no NaN ever reaches the model
    assert torch.isfinite(z).all() and (flat_z[torch.as_tensor(nan_at)] == 0).all()
    # the last patch (points 96..127 = history 68..99) is 28/32 missing: more
    # than half, so it is unobserved as a WHOLE (its 4 finite points too)
    assert flat_m[96:128].all()
    # every other finite point is observed
    ok_at = real[np.isfinite(hist) & (real < 96)]
    assert not flat_m[torch.as_tensor(ok_at)].any()
    # the horizon is masked too (2 patches of 32 after the context)
    assert flat_m[L:].all() and flat_m.numel() == L + 64


def test_a_multivariate_window_is_one_joint_model_input(pm):
    model = RecordingModel(pm)
    cfg = pm.CascadeMoEConfig(patch_size=32)
    x = np.random.default_rng(0).normal(size=(3, 200))
    x[2, 5] = np.nan
    q, _ = bench_quantiles(pm, cfg, model, [x, x + 1.0], context=4096, horizon=16, device="cpu")
    assert q.shape == (2, 3, 16, 9)
    z, mask = model.seen[0]
    assert tuple(z.shape[:2]) == (2, 3)               # B windows x C variates, one forward
    # 200 points -> a 224-point input: 24 pad points, the NaN at 24 + 5 masked
    flat = mask[0].reshape(3, -1).bool()
    assert flat.shape[-1] == 224 + 32 and flat[:, :24].all()
    assert bool(flat[2, 24 + 5]) and not bool(flat[1, 223]) and not bool(flat[2, 24 + 6])


def test_a_native_pad_mask_entry_gets_the_rule(pm):
    class Native(RecordingModel):
        def forward(self, patches, mask=None, with_parameters=True, pad_mask=None):
            self.pad = pad_mask
            return super().forward(patches, mask=mask, with_parameters=with_parameters)

    m = Native(pm)
    w = EntryObservedMask(pm, m, context=4096, patch_size=32, device="cpu")
    assert w.pad_keys_mode == "native"
    w.forecast_quantiles_batch([np.ones(64)], 8)
    assert m.pad is not None and bool(m.pad[0, 0, 0]) and not bool(m.pad[0, 0, -1])
    # through the bench op: the full declared context, the padding patches as pad_mask
    m2 = Native(pm)
    q, info = bench_quantiles(pm, pm.CascadeMoEConfig(patch_size=32), m2, [np.ones(64)],
                              context=4096, horizon=8, device="cpu")
    assert info["pad_keys"] == "native" and q.shape == (1, 8, 9)
    z, mask = m2.seen[0]
    assert z.shape[-2] == 4096 // 32 + 1 and int(m2.pad.sum()) == 4096 // 32 - 2
