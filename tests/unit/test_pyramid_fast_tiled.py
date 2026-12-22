"""The #1106 speed kernels compute the same objective as the reference paths
(within float rounding; bit-equality was dropped by the owner 2026-12-22).

CPU only (CI): the tiled dispatch and the cuDNN conv are CUDA-gated in
training, so their functions are called directly here. Includes the
bf16-autocast backward tests every custom autograd Function needs (#974).
"""
from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from cascade.trainer import pyramid_fast as pf
from cascade.trainer.pyramid_model import (
    HEAD_CHANNELS,
    CascadeMoEConfig,
    MoEFFN,
    quantiles,
    sample_copula_paths,
)


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tiny_layer(num_experts=32, top_k=4, dtype=torch.float64):
    cfg = CascadeMoEConfig(d_model=32, num_heads=4, head_dim=8, num_layers=3, dense_ffn=48,
                           expert_hidden=4, shared_hidden=16, num_experts=num_experts,
                           experts_per_layer=(num_experts,), moe_blocks=(1,), variate_blocks=(2,),
                           context_length=128, top_k=top_k)
    return MoEFFN(cfg, num_experts).to(dtype)


# ── _UniqueGather / _TileWeights: bf16-autocast backward (#974) ──────────────


def test_unique_gather_bf16_autocast_backward_is_the_index_select_gradient():
    torch.manual_seed(0)
    src = torch.randn(40, 8, requires_grad=True)
    index = torch.randperm(40)[:25]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h = src @ torch.eye(8)                          # bf16 under autocast
        out = pf._UniqueGather.apply(h, index)
        assert out.dtype == torch.bfloat16
        loss = (out.float() * torch.arange(8.0)).sum()
    loss.backward()
    ref_src = src.detach().clone().requires_grad_(True)
    (ref_src.index_select(0, index) * torch.arange(8.0)).sum().backward()
    torch.testing.assert_close(src.grad, ref_src.grad, rtol=1e-2, atol=1e-2)


def test_tile_weights_bf16_autocast_backward_accumulates_in_fp32():
    torch.manual_seed(1)
    w = torch.randn(6, 5, 3, requires_grad=True)
    tiles = torch.tensor([0, 0, 1, 3, 3, 3, 5, 5])        # sorted, repeated experts
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = pf._TileWeights.apply(w, tiles, torch.bfloat16)
        assert got.dtype == torch.bfloat16
        loss = got.float().square().sum()
    loss.backward()
    assert w.grad.dtype == torch.float32
    ref_w = w.detach().clone().requires_grad_(True)
    ref_w.index_select(0, tiles).to(torch.bfloat16).float().square().sum().backward()
    torch.testing.assert_close(w.grad, ref_w.grad, rtol=1e-2, atol=1e-2)
    assert torch.count_nonzero(w.grad[[2, 4]]) == 0      # experts without a tile get none


# ── tiled dispatch == the per-expert reference ───────────────────────────────


def _reference_routed_sum(layer, x):
    idx, w, _, _ = layer.route(x)
    out = torch.zeros_like(x)
    for k in range(idx.shape[1]):
        for e in idx[:, k].unique().tolist():
            rows = (idx[:, k] == e).nonzero().squeeze(1)
            y = F.gelu(x[rows] @ layer.w_in[e]) @ layer.w_out[e]
            out = out.index_add(0, rows, y * w[rows, k, None].to(y.dtype))
    return out


@pytest.mark.parametrize("skew", [0.0, 3.0, 50.0])     # balanced, skewed, collapsed router
@pytest.mark.parametrize("tile", [4, 16])
def test_tiled_dispatch_is_the_per_expert_reference(skew, tile, monkeypatch):
    monkeypatch.setattr(pf, "EXPERT_TILE_ROWS", tile)
    torch.manual_seed(0)
    layer = tiny_layer()
    with torch.no_grad():
        layer.route_bias[0], layer.route_bias[1] = skew, skew / 2
    x = torch.randn(64, 32, dtype=torch.float64, requires_grad=True)
    idx, w, _, _ = layer.route(x)
    got, counts = pf.tiled_experts(layer, x, idx, w)
    assert torch.equal(counts, torch.bincount(idx.reshape(-1), minlength=layer.num_experts))
    ref = _reference_routed_sum(layer, x)
    torch.testing.assert_close(got, ref, rtol=1e-10, atol=1e-12)
    g = torch.randn_like(got)
    gx, gin, gout = torch.autograd.grad(got, (x, layer.w_in, layer.w_out), g)
    rx, rin, rout = torch.autograd.grad(ref, (x, layer.w_in, layer.w_out), g)
    for a, b in ((gx, rx), (gin, rin), (gout, rout)):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-11)


def test_tiled_dispatch_bf16_autocast_backward():
    torch.manual_seed(2)
    layer = tiny_layer(dtype=torch.float32)
    x = torch.randn(64, 32, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        idx, w, _, _ = layer.route(x)
        y, _ = pf.tiled_experts(layer, x.to(torch.bfloat16), idx, w)
        loss = y.float().square().mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert layer.w_in.grad.dtype == torch.float32 and torch.isfinite(layer.w_in.grad).all()


def test_tiled_eligibility_is_cuda_only_and_capped():
    layer = tiny_layer()
    assert not pf.tiled_eligible(layer, 64 * 4, "cpu")
    assert pf.tiled_eligible(layer, 64 * 4, "cuda:0")
    assert not pf.tiled_eligible(layer, 10**12, "cuda:0")   # gathered tile weights too big


# ── head: fast quantiles / copula == reference ───────────────────────────────


@pytest.mark.parametrize("grouped", [False, True])
def test_fast_quantiles_and_copula_are_the_reference(grouped):
    torch.manual_seed(3)
    params = torch.randn(2, 3, 5, 32, HEAD_CHANNELS, requires_grad=True)
    groups = torch.tensor([[0, 1, 1], [0, 0, 2]]) if grouped else None
    parts = pf.head_parts(params)
    q = pf.fast_quantiles(parts)
    torch.testing.assert_close(q, quantiles(params), rtol=1e-5, atol=1e-5)
    g1 = torch.Generator().manual_seed(9)
    g2 = torch.Generator().manual_seed(9)
    got = pf.fast_copula_paths(parts, q, 4, generator=g1, groups=groups)
    ref = sample_copula_paths(params, 4, generator=g2, groups=groups)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)
    assert torch.equal(g1.get_state(), g2.get_state())      # same draws, same order
    (got.square().mean() + q.mean()).backward()
    assert params.grad is not None and torch.isfinite(params.grad).all()


def test_head_parts_refuse_a_wrong_head():
    with pytest.raises(ValueError):
        pf.head_parts(torch.zeros(2, HEAD_CHANNELS + 1))


# ── stacked NorMuon == the per-param step ────────────────────────────────────


def _per_param_step(params, grads, lr):
    """The pre-#1106 PyramidOptimizer.step_muon, one param at a time."""
    from cascade.trainer.pyramid_optimizer import orthogonalise

    out = []
    for p, g in zip(params, grads, strict=True):
        p = p.detach().clone()
        grad = g.mT if p.ndim == 3 else g
        view = p.mT if p.ndim == 3 else p
        momentum = torch.zeros_like(grad).lerp_(grad, 0.04)
        update = orthogonalise(grad * 0.04 + momentum * 0.96).to(grad.dtype)
        norm = update.norm(dim=(-2, -1), keepdim=True)
        variance = torch.zeros_like(update[..., :1]).lerp_(update.square().mean(-1, keepdim=True), 0.001)
        update = update / (variance.sqrt() + 1e-10)
        update = update * (norm / (update.norm(dim=(-2, -1), keepdim=True) + 1e-10))
        update = update * max(1, grad.shape[-2] / grad.shape[-1]) ** 0.5
        view.mul_(1 - lr * 2e-8).add_(update, alpha=-lr)
        out.append(p)
    return out


def test_stacked_normuon_step_matches_the_per_param_step():
    from cascade.trainer.pyramid_optimizer import PyramidOptimizer

    torch.manual_seed(4)
    shapes = [(6, 4), (6, 4), (3, 4, 6), (5, 7), (2, 4, 6)]   # shared stepped shapes + a loner
    params = [torch.nn.Parameter(torch.randn(*s)) for s in shapes]
    grads = [torch.randn(*s) for s in shapes]
    want = _per_param_step(params, grads, lr=0.01)
    opt = PyramidOptimizer(params, [], lr=0.01, weight_decay=2e-8, momentum=0.96, beta2=0.999)
    for p, g in zip(params, grads, strict=True):
        p.grad = g.clone()
    opt.step_muon(0.01)
    for p, w in zip(params, want, strict=True):
        torch.testing.assert_close(p.detach(), w, rtol=2e-3, atol=1e-3)
    for p in params:                                   # per-param state keeps its shape
        gshape = tuple(p.mT.shape) if p.ndim == 3 else tuple(p.shape)
        assert tuple(opt._bufs[p].shape) == gshape
        assert tuple(opt._row_v[p].shape) == (*gshape[:-1], 1)
