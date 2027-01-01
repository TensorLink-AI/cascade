"""The verifier's materialised state (:mod:`cascade.laneb_arch.materialise`;
external-screen hardening, default off). torch-backed (CPU, tiny modules):
runs in CI, never on the validator box."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cascade.laneb_arch import materialise as MT  # noqa: E402


def _unlifted(model, x):
    ep = torch.export.export(model, (x,), strict=False)
    return ep.module(), ep


def _stored(ep):
    return frozenset(ep.graph_signature.parameters) | frozenset(ep.graph_signature.buffers)


def _hash(n, seed):
    i = torch.arange(n, dtype=torch.int64)
    h = (i + seed) * (-7046029254386353131)
    h = h ^ (h >> 29)
    return ((h >> 40) & 0xFFFFFF).to(torch.float32) / float(1 << 24)


class Plain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(64, 80))
        self.v = torch.nn.Parameter(torch.randn(80, 16))

    def forward(self, x):
        return (x @ self.w) @ self.v.reshape(80, 16)


class Masked(torch.nn.Module):
    """Stored S = W + N(seed); the forward subtracts the in-graph N."""

    def __init__(self, w):
        super().__init__()
        self.s = torch.nn.Parameter(w + 5.0 * _hash(w.numel(), 3).reshape(w.shape))

    def forward(self, x):
        n = 5.0 * _hash(self.s.numel(), 3).reshape(self.s.shape)
        return x @ (self.s - n)


class Chunked(torch.nn.Module):
    """A matrix stored as small flat chunks, re-assembled in the graph."""

    def __init__(self, w):
        super().__init__()
        f = w.reshape(-1)
        self.parts = torch.nn.ParameterList([torch.nn.Parameter(f[i:i + 1000].clone())
                                             for i in range(0, f.numel(), 1000)])
        self.shape = tuple(w.shape)

    def forward(self, x):
        return x @ torch.cat(list(self.parts)).reshape(self.shape)


def test_a_plain_model_returns_nothing():
    m = Plain()
    mod, ep = _unlifted(m, torch.randn(2, 64))
    out, rep = MT.derived_state(mod, _stored(ep), max_elems=10 ** 7)
    assert out == {} and rep["stored_views"] >= 2


def test_a_seeded_mask_reversed_in_the_graph_yields_the_weights():
    w = torch.randn(64, 96) * 0.05
    m = Masked(w)
    mod, ep = _unlifted(m, torch.randn(2, 64))
    out, _rep = MT.derived_state(mod, _stored(ep), max_elems=10 ** 7)
    got = [a for a in out.values() if a.shape == (64, 96)]
    assert got and np.abs(got[0] - w.numpy()).max() < 1e-5


def test_chunks_reassembled_in_the_graph_yield_the_whole_matrix():
    w = torch.randn(64, 96)
    m = Chunked(w)
    mod, ep = _unlifted(m, torch.randn(2, 64))
    out, _rep = MT.derived_state(mod, _stored(ep), max_elems=10 ** 7)
    got = [a for a in out.values() if a.size == w.numel()]
    assert got and np.array_equal(got[0].reshape(w.shape), w.numpy())


def test_the_cap_raises():
    m = Masked(torch.randn(64, 96))
    mod, ep = _unlifted(m, torch.randn(2, 64))
    with pytest.raises(MT.MaterialiseError):
        MT.derived_state(mod, _stored(ep), max_elems=100)


def test_random_ops_are_never_input_independent():
    assert MT.is_random(torch.ops.aten.randn.default)
    assert MT.is_random(torch.ops.aten.native_dropout.default)
    assert not MT.is_random(torch.ops.aten.mm.default)
    assert MT.opname(torch.ops.aten.view.default) == "aten.view"


def test_write_safetensors_round_trips(tmp_path):
    from cascade.laneb_arch.lineage import tensor_index

    a = {"n.x": np.arange(12, dtype=np.float32).reshape(3, 4), MT.POOL_NAME: np.ones(5, np.float32)}
    MT.write_safetensors(tmp_path / "m.safetensors", a)
    idx = tensor_index(tmp_path / "m.safetensors")
    assert idx["n.x"][1] == (3, 4) and idx[MT.POOL_NAME][1] == (5,)
