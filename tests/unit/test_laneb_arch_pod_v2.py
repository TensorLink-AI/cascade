"""Lane B v2 owner decisions 2026-12-09 — the TORCH parts. POD ONLY: loads
torch and builds small pyramid models, so it is skipped unless
``CASCADE_LANEB_POD=1`` (never run on the 7 GB validator box). Run on the
judge pod image (torch 2.4.1+cu124):

    CASCADE_LANEB_POD=1 python -P -m pytest tests/unit/test_laneb_arch_pod_v2.py -q

Covers: moe_rule rule 5 on the real base (DilatedConvEmbed passes, a
replaced embedding passes, a stacked expert bank outside the MoE refused);
the side-aware forecast recipe (calendar aligned to the model input, only
declared channels); the singleton audit catching a batch-coupled model;
torch.export with side inputs; the pinned encoders (only when the pinned
files are staged at $CASCADE_LANEB_ENCODERS).
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = [
    pytest.mark.requires_torch,
    pytest.mark.skipif(os.environ.get("CASCADE_LANEB_POD") != "1",
                       reason="pod-only (torch); set CASCADE_LANEB_POD=1 on the judge pod"),
]


def _small():
    from cascade.trainer import pyramid_model as pm

    cfg = pm.CascadeMoEConfig(d_model=128, num_heads=2, num_layers=4, dense_ffn=276,
                              moe_blocks=(1, 2), experts_per_layer=(16, 16), num_experts=16,
                              top_k=2, expert_hidden=23, shared_hidden=92,
                              variate_blocks=(3,), conv_channels=16, context_length=4096)
    return pm, cfg


def _wrap(pm, cfg, extra=None):
    import torch
    from torch import nn

    class Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = pm.CascadeMoEModel(cfg)
            if extra == "bank":
                self.bank = nn.Parameter(torch.zeros(4, cfg.d_model, cfg.expert_hidden))
            if extra == "conv2d_embed":
                self.inner.conv_embed = nn.Sequential()       # replaced embedding
                self.embed2d = nn.Conv2d(1, 4, (3, 3))

        def forward(self, patches, mask=None, with_parameters=True, side=None):
            return self.inner(patches, mask=mask, with_parameters=with_parameters)

    return Wrap()


def test_rule5_passes_the_base_embedding_and_refuses_a_bank():
    from cascade.laneb_arch import moe_rule

    pm, cfg = _small()
    snap = moe_rule.snapshot(pm)
    rep = moe_rule.check_build(_wrap(pm, cfg), pm, snap, cfg, 10 ** 9)
    assert rep["n_moe"] == 2
    moe_rule.check_build(_wrap(pm, cfg, "conv2d_embed"), pm, snap, cfg, 10 ** 9)
    with pytest.raises(moe_rule.MoERuleViolation, match="experts_outside_moe"):
        moe_rule.check_build(_wrap(pm, cfg, "bank"), pm, snap, cfg, 10 ** 9)


class _SideProbe:
    """A fake model recording its side tensors and returning zeros params."""

    def __init__(self, inner):
        self.inner, self.seen = inner, []

    def __call__(self, z, mask=None, with_parameters=True, side=None):
        self.seen.append({k: tuple(v.shape) for k, v in (side or {}).items()})
        return self.inner(z, mask=mask, with_parameters=with_parameters)


def test_side_forecast_aligns_calendar_and_ships_declared_channels_only():
    import torch

    from cascade.laneb_arch.sandbox_child import forecast_loaded

    pm, cfg = _small()
    torch.manual_seed(0)
    probe = _SideProbe(pm.CascadeMoEModel(cfg).eval())
    hists = [np.sin(np.arange(300) / 5.0) for _ in range(3)]
    side = {"anchor_ts": np.array([1_796_547_600] * 3), "step_s": np.array([3600] * 3),
            "graph": np.zeros((3, 48), np.float32), "text": np.zeros((3, 384), np.float32)}
    q = forecast_loaded(pm, cfg, probe, hists, context=4096, contexts=(4096,), horizon=16,
                        device="cpu", side_inputs=("calendar/1", "graph/1"), side=side)
    assert q.shape == (3, 16, 9) and np.isfinite(q).all()
    shapes = probe.seen[0]
    assert set(shapes) == {"calendar/1", "graph/1"}            # text not declared: not sent
    b, steps, f = shapes["calendar/1"]
    assert b == 3 and f == 9 and steps == 288 + 32             # model input + future patch


def test_the_singleton_audit_catches_batch_coupling():
    import torch

    from cascade.laneb_arch.pod_job import audit_problem
    from cascade.laneb_arch.sandbox_child import forecast_loaded

    pm, cfg = _small()
    base = pm.CascadeMoEModel(cfg).eval()

    class Coupled(torch.nn.Module):
        def forward(self, z, mask=None, with_parameters=True):
            p = base(z, mask=mask, with_parameters=with_parameters)
            return p + p.mean(dim=0, keepdim=True) * 0.1        # mixes the batch axis

    hists = [np.sin(np.arange(300) / (3.0 + i)) for i in range(4)]
    for model, coupled in ((base, False), (Coupled(), True)):
        qb = forecast_loaded(pm, cfg, model, hists, context=4096, contexts=(4096,), horizon=16,
                             device="cpu")
        q1 = forecast_loaded(pm, cfg, model, hists[:1], context=4096, contexts=(4096,),
                             horizon=16, device="cpu")
        d = audit_problem(qb[0], q1[0], 1e-4)
        assert (d > 1e-4) is coupled


def test_export_with_side_inputs():
    import torch

    from cascade.laneb_arch import moe_rule

    pm, cfg = _small()
    m = _wrap(pm, cfg).eval()
    z = torch.zeros(1, 1, 10, cfg.patch_size)
    mask = torch.zeros(1, 1, 10, cfg.patch_size, dtype=torch.bool)
    side = {"calendar/1": torch.zeros(1, 320, 9)}
    graph, consts = moe_rule.export_graph(m, pm, z, mask, side=side)
    assert graph and isinstance(consts, dict)


def test_pinned_encoders_run_deterministically(tmp_path):
    import json
    import shutil

    from cascade.laneb_arch import encoders
    from cascade.laneb_arch.config import ArchConfig, effective_pins
    from cascade.laneb_arch.pod_job import ENCODER_CACHE, _stage_encoders
    from cascade.laneb_arch.side import TEXT, VISION, encoder_pin_problems

    pins = effective_pins(ArchConfig())
    if any(encoder_pin_problems(c, pins[c]) for c in (TEXT, VISION)):
        pytest.skip("encoder pins are still TODO (pin them on the pod first)")
    side = {"channels": [TEXT, VISION], "pins": {c: pins[c] for c in (TEXT, VISION)},
            "text": ["domain: nature; freq: H", "domain: econ; freq: D"], "device": "cpu",
            "anchor_ts": [0, 0], "step_s": [0, 0], "cohort": [-1, -1]}
    d = tmp_path / "enc"
    d.mkdir()
    (d / "side.json").write_text(json.dumps(side))
    np.savez(d / "histories.npz", h0=np.arange(400.0), h1=np.sin(np.arange(400.0)))
    from pathlib import Path

    _stage_encoders(side, d, Path(ENCODER_CACHE))
    a = encoders.run({"n": 2}, str(d))
    b = encoders.run({"n": 2}, str(d))
    assert a["text"].shape == (2, pins[TEXT]["dim"]) and a["vision"].shape[0] == 2
    assert np.array_equal(a["text"], b["text"]) and np.array_equal(a["vision"], b["vision"])
    shutil.rmtree(d)


def test_verifier_supplies_the_repo_nonpersistent_buffers():
    """2026-12-10 e2e: rotary inv_freq / zeta are graph state but never in
    weights.safetensors; the verifier takes them from the repo module."""
    import torch

    from cascade.laneb_arch.verify import repo_nonpersistent_buffers

    pm, cfg = _small()
    got = repo_nonpersistent_buffers(pm, cfg)
    assert set(got) == {"inv_freq", "zeta"}
    m = pm.CascadeMoEModel(cfg)
    ref = {k.rsplit(".", 1)[-1]: v for k, v in m.named_buffers() if k.endswith(("inv_freq", "zeta"))}
    assert all(torch.equal(got[k], ref[k]) for k in got)
    assert not any(k.endswith(("inv_freq", "zeta")) for k in m.state_dict())   # not saved
