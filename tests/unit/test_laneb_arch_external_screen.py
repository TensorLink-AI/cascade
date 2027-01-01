"""Lane B intake screen for external pretrained weights (2027-01-01 design
audit; default off). Torch-free: synthetic safetensors written with numpy,
the registry tensor store fed from local files (never the network)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.laneb_arch import dispatch as D
from cascade.laneb_arch import external_screen as X
from cascade.laneb_arch.config import ArchConfig, Timing, config_problems, load_arch_config
from cascade.laneb_arch.events import event_line
from cascade.laneb_arch.jobs import Ledger, job_key
from cascade.laneb_arch.lineage import tensor_index
from cascade.laneb_arch.service import ArchEntry, _faulted, recent_fault_hotkeys
from cascade.shared.lane_b import LaneBState

REF = "f" * 64
# a small "public checkpoint": 5 layers + embedding, ~0.25M elements
EXT_SHAPES = {f"transformer.layers.{i}.w{j}": s for i in range(5)
              for j, s in enumerate(((192, 96), (96, 160), (288, 96)))}   # w2 = fused QKV
EXT_SHAPES |= {"embed.weight": (256, 64), "norm.scale": (4096,), "rope.mask": (64, 64)}


# ── synthetic checkpoints ───────────────────────────────────────────────────


def _raw(a, dtype: str) -> bytes:
    a = np.asarray(a)
    if dtype == "BF16":
        return (a.astype("<f4").view(np.uint32) >> 16).astype("<u2").tobytes()
    return a.astype({"F32": "<f4", "F16": "<f2", "I8": "i1", "F64": "<f8"}[dtype]).tobytes()


def _write_st(path: Path, tensors: dict) -> list[tuple]:
    """Write safetensors (a value may be ``(array, dtype)``; default F32);
    returns ``[(name, shape, abs offset, raw)]``."""
    header, blobs, off, spans = {}, [], 0, []
    for name in sorted(tensors):
        v = tensors[name]
        arr, dt = v if isinstance(v, tuple) else (v, "F32")
        raw = _raw(arr, dt)
        header[name] = {"dtype": dt, "shape": list(np.shape(arr)),
                        "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        spans.append((name, off, raw))
        off += len(raw)
    h = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    base = 8 + len(h)
    return [(n, header[n]["shape"], base + o, r) for n, o, r in spans]


def _trained(rng, shape, scale: float, spikes=None) -> np.ndarray:
    """A "trained" matrix: a full-rank random bulk plus a few strong
    directions (``spikes``: their strengths), Frobenius norm ``scale *
    sqrt(numel)``."""
    m, n = shape
    s = np.asarray(spikes if spikes is not None else 2.0 + 4.0 * rng.random(6))
    u, _ = np.linalg.qr(rng.standard_normal((m, s.size)))
    v, _ = np.linalg.qr(rng.standard_normal((n, s.size)))
    a = rng.standard_normal(shape) / math.sqrt(max(m, n)) + (u * s) @ v.T
    return (a * scale * math.sqrt(m * n) / np.linalg.norm(a)).astype(np.float32)


def _ext_weights(seed: int, scale: float = 0.05) -> dict:
    rng = np.random.default_rng(seed)
    w = {k: _trained(rng, s, scale) if len(s) == 2 else
         (scale * rng.standard_normal(s)).astype(np.float32) for k, s in EXT_SHAPES.items()}
    w["norm.scale"] = np.ones(4096, np.float32)                    # constant: never a match
    w["rope.mask"] = np.tril(np.ones((64, 64), np.float32))       # two values: an init pattern
    return w


class _Files:
    """The range reader over local files (``url`` -> path)."""

    def __init__(self):
        self.paths: dict[str, Path] = {}
        self.calls = 0

    def __call__(self, url: str, start: int, count: int) -> bytes:
        self.calls += 1
        with open(self.paths[url], "rb") as f:
            f.seek(start)
            return f.read(count)


def _registry(tmp: Path, models: dict[str, dict], files: _Files) -> X.Registry:
    doc = {"schema": X.REGISTRY_SCHEMA, "models": [], "code": {
        "packages": {"timestral": {"ids": sorted(f"tsx_ident_{i:02d}" for i in range(12))}},
        "names": ["Timestral", "Mistral AI", "Chronos"]}}
    for repo, w in models.items():
        p = tmp / "ext" / repo.replace("/", "__") / "model.safetensors"
        spans = _write_st(p, w)
        rows = [r for r in (X.registry_row(n, "F32", s, o, raw) for n, s, o, raw in spans) if r]
        m = {"repo": repo, "revision": "a" * 40, "file": "model.safetensors",
             "float_elems": int(sum(np.size(v) for v in w.values())), "tensors": rows}
        doc["models"].append(m)
        files.paths[X.model_url(m)] = p
    rp = tmp / "registry.json"
    rp.write_text(json.dumps(doc))
    return X.load_registry(rp)


def _rel(a: np.ndarray, d: float, rng) -> np.ndarray:
    """``a`` moved by exactly ``d`` relative L2 (a fine-tune)."""
    n = rng.standard_normal(a.shape)
    n *= d * np.linalg.norm(a) / np.linalg.norm(n)
    return (a + n).astype(np.float32)


def _entry(root: Path, name: str, side: dict, *, code: str = "", notice: str = "",
           extra: dict | None = None) -> Path:
    """A lane B entry: a small independent trunk + ``side.*`` tensors."""
    rng = np.random.default_rng(abs(hash(name)) % 2 ** 32)
    w = {"blocks.0.attn.w": (0.05 * rng.standard_normal((256, 256))).astype(np.float32),
         "head.proj.weight": (0.05 * rng.standard_normal((672, 256))).astype(np.float32)}
    w |= {f"side.{k}": v for k, v in side.items()}
    w |= extra or {}
    d = root / name
    _write_st(d / "weights.safetensors", w)
    (d / "model").mkdir(parents=True, exist_ok=True)
    (d / "model" / "__init__.py").write_text(code or "def build_model(config, pyramid):\n"
                                             "    return pyramid.CascadeMoEModel(None)\n")
    if notice:
        (d / "model" / "NOTICE.py").write_text(notice)
    (d / "config.json").write_text(json.dumps({"moe": {"patch_size": 32, "num_quantiles": 21}}))
    return d


@pytest.fixture
def world(tmp_path):
    files = _Files()
    ext = _ext_weights(1)
    reg = _registry(tmp_path, {"pub/Tiny-5M": ext, "pub/Other": _ext_weights(2, 0.07)}, files)
    store = X.TensorStore(tmp_path / "cache", fetch=files)
    return SimpleNamespace(root=tmp_path, ext=ext, reg=reg, store=store, files=files)


def _side_copy(ext: dict, d: float, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    return {k: (_rel(v, d, rng) if "layers" in k or k == "embed.weight" else v)
            for k, v in ext.items()}


# ── rule 1 ──────────────────────────────────────────────────────────────────

LAYERS = [k for k in EXT_SHAPES if "layers" in k] + ["embed.weight"]


def _kinds(v) -> set:
    return {(r["kind"], r["metric"]) for r in v.weights["matches"]}


def test_a_fine_tune_at_d_0_1_is_caught(world):
    e = _entry(world.root, "e1", _side_copy(world.ext, 0.1))
    v = X.screen_entry(e, world.reg, world.store)
    assert v.flagged and v.verdict == "external_weights"
    m = v.weights["models"]["pub/Tiny-5M"]
    assert m["ext_share"] >= X.MODEL_SHARE and m["kinds"] == {"same": len(LAYERS)}
    assert "model_share:pub/Tiny-5M" in v.weights["why"]
    assert all(abs(r["d"] - 0.1) < 1e-3 for r in v.weights["matches"])
    rec = v.record(mode="shadow")
    assert rec["verdict"] == "external_weights" and not rec["refused"] and rec["code"] == ""
    json.dumps(rec, allow_nan=False)


def test_a_perturbed_copy_at_d_0_25_and_a_resubmission_under_a_new_digest(world):
    side = _side_copy(world.ext, 0.25, seed=21)
    a = X.screen_entry(_entry(world.root, "n1", side), world.reg, world.store)
    # the same weights again, renamed, in a new entry (a new digest)
    b = X.screen_entry(_entry(world.root, "n2", {f"renamed_{i}": side[k]
                                                  for i, k in enumerate(LAYERS)}),
                       world.reg, world.store)
    assert a.flagged and b.flagged
    assert all(r["d"] <= 0.2501 for r in a.weights["matches"])


def test_an_independent_model_at_d_about_1_is_not_flagged(world):
    rng = np.random.default_rng(99)
    side = {}
    for k, a in world.ext.items():                       # same shapes, norms within 1%
        g = rng.standard_normal(a.shape)
        side[k] = (g * 1.01 * np.linalg.norm(a) / np.linalg.norm(g)).astype(np.float32)
        side[k + ".trained"] = _trained(rng, a.shape, 0.05) if a.ndim == 2 else side[k]
    v = X.screen_entry(_entry(world.root, "e2", side), world.reg, world.store)
    assert not v.flagged and v.verdict == "clear"
    assert v.weights["matched_entry_elems"] == 0
    assert v.weights["candidates"] > 0                   # same shapes: compared
    near = v.weights["nearest_unmatched"]
    assert near["d"] > 0.9 and near["scaled"] > 0.9 and near["rows"] > 0.9


def test_constant_and_initialised_tensors_are_ignored(world):
    side = {"norm.scale": np.ones(4096, np.float32),
            "rope.mask": np.tril(np.ones((64, 64), np.float32)),
            "zeros": np.zeros((192, 96), np.float32),
            "rows": np.tile(world.ext["transformer.layers.0.w0"][:1], (192, 1))}
    v = X.screen_entry(_entry(world.root, "e3", side), world.reg, world.store)
    assert not v.flagged and v.weights["matched_entry_elems"] == 0
    names = {r[0] for m in json.loads((world.root / "registry.json").read_text())["models"]
             for r in m["tensors"]}
    assert "norm.scale" not in names and "rope.mask" not in names   # never in the registry
    assert X.trivial(np.ones(10)) and X.trivial(np.tril(np.ones((8, 8))))
    assert not X.trivial(np.arange(10.0))


def test_a_transposed_copy_is_caught(world):
    rng = np.random.default_rng(3)
    side = {k + ".T": _rel(world.ext[k].T.copy(), 0.1, rng) for k in LAYERS}
    v = X.screen_entry(_entry(world.root, "e4", side), world.reg, world.store)
    assert v.flagged and {k for k, _m in _kinds(v)} == {"transposed"}
    # a SQUARE matrix transposed keeps its shape: the transposed view is tried too
    files = _Files()
    sq = {f"s{i}": _trained(rng, (128, 128), 0.05) for i in range(3)}
    reg = _registry(world.root / "sq", {"pub/Sq": sq}, files)
    side = {k: _rel(a.T.copy(), 0.05, rng) for k, a in sq.items()}
    v = X.screen_entry(_entry(world.root, "sqT", side), reg,
                       X.TensorStore(world.root / "sqc", fetch=files))
    assert v.flagged and {k for k, _m in _kinds(v)} == {"transposed"}


def test_a_permuted_copy_is_caught_by_the_spectrum_and_the_recovered_permutation(world):
    rng = np.random.default_rng(4)
    side = {}
    for k in LAYERS:
        a = world.ext[k]
        p = a[rng.permutation(a.shape[0])][:, rng.permutation(a.shape[1])]
        side[k] = _rel(p, 0.01, rng)
    v = X.screen_entry(_entry(world.root, "e5", side), world.reg, world.store)
    assert v.flagged and _kinds(v) == {("same", "permuted")}
    assert all(r["d"] < 0.05 and r["spectral"] <= X.SPECTRAL_TOL for r in v.weights["matches"])


def test_an_independent_matrix_with_the_same_spectrum_is_not_a_permutation(world):
    """The spectrum only selects: U' diag(s) V'^T has EXACTLY the spectrum of
    the public matrix and no permutation brings it close (what the real
    honest entries showed: unrelated attention matrices within 0.02)."""
    rng = np.random.default_rng(12)
    side = {}
    for k in LAYERS:
        a = world.ext[k]
        _u, sv, _vt = np.linalg.svd(a.astype(np.float64), full_matrices=False)
        q1, _ = np.linalg.qr(rng.standard_normal((a.shape[0], sv.size)))
        q2, _ = np.linalg.qr(rng.standard_normal((a.shape[1], sv.size)))
        side[k] = ((q1 * sv) @ q2.T).astype(np.float32)
    v = X.screen_entry(_entry(world.root, "e5b", side), world.reg, world.store)
    assert not v.flagged and v.weights["matched_entry_elems"] == 0
    assert v.weights["nearest_unmatched"]["permuted"] > 0.5


@pytest.mark.parametrize("dtype", ["BF16", "F16", "F64"])
def test_a_reduced_or_widened_precision_copy_is_caught(world, dtype):
    side = {k: (world.ext[k], dtype) for k in LAYERS}
    v = X.screen_entry(_entry(world.root, f"p{dtype}", side), world.reg, world.store)
    assert v.flagged and all(r["d"] < 0.01 for r in v.weights["matches"])


def test_an_int8_copy_quantised_per_row_is_caught(world):
    side, scales = {}, {}
    for k in LAYERS:
        a = world.ext[k]
        s_ = np.abs(a).max(1, keepdims=True) / 127.0
        side[k] = (np.round(a / s_), "I8")
        scales[k + ".scale"] = s_.astype(np.float32)          # tiny: below MIN_ELEMS
    v = X.screen_entry(_entry(world.root, "q8", side | scales), world.reg, world.store)
    assert v.flagged and {m for _k, m in _kinds(v)} <= {"rows", "scaled"}


def test_a_scaled_and_a_negated_copy_are_caught(world):
    side = {k + ".x3": (3.0 * world.ext[k]).astype(np.float32) for k in LAYERS[:8]}
    side |= {k + ".neg": (-world.ext[k]).astype(np.float32) for k in LAYERS[8:]}
    v = X.screen_entry(_entry(world.root, "sc", side), world.reg, world.store)
    assert v.flagged and {m for _k, m in _kinds(v)} <= {"scaled", "rows", "cols"}


def test_reshaped_and_flattened_copies_are_caught(world):
    side = {}
    for i, k in enumerate(LAYERS):
        a = _rel(world.ext[k], 0.05, np.random.default_rng(i))
        side[k] = a.reshape(-1) if i % 2 else a.reshape(a.shape[0] // 2, a.shape[1] * 2)
    v = X.screen_entry(_entry(world.root, "rs", side), world.reg, world.store)
    assert v.flagged and {k for k, _m in _kinds(v)} == {"reshaped"}


def test_a_fused_weight_split_across_differently_named_tensors_is_caught(world):
    rng = np.random.default_rng(8)
    side = {}
    for i in range(5):
        qkv = _rel(world.ext[f"transformer.layers.{i}.w2"], 0.1, rng)
        for j, part in enumerate(np.split(qkv, 3, 0)):        # q, k, v (96 x 96 each)
            side[f"attn{i}.{'qkv'[j]}_proj"] = part
        w0 = _rel(world.ext[f"transformer.layers.{i}.w0"], 0.1, rng)
        side[f"mlp{i}.a"], side[f"mlp{i}.b"] = np.split(w0, 2, 1)   # column halves
        side[f"w1_{i}"] = _rel(world.ext[f"transformer.layers.{i}.w1"], 0.1, rng)
    v = X.screen_entry(_entry(world.root, "sp", side), world.reg, world.store)
    assert v.flagged
    kinds = {k for k, _m in _kinds(v)}
    assert "split" in kinds
    splits = [r for r in v.weights["matches"] if r["kind"] == "split"]
    assert {r["block"][:2] for r in splits} == {"r3", "c2"}


def test_layers_stacked_into_one_tensor_are_caught(world):
    rng = np.random.default_rng(9)
    side = {"bank_w0": np.stack([_rel(world.ext[f"transformer.layers.{i}.w0"], 0.1, rng)
                                 for i in range(4)]),           # (4, 192, 96)
            "bank_w1": np.concatenate([_rel(world.ext[f"transformer.layers.{i}.w1"], 0.1, rng)
                                       for i in range(4)], 1),  # (96, 640)
            "bank_w2": np.concatenate([_rel(world.ext[f"transformer.layers.{i}.w2"], 0.1, rng)
                                       for i in range(4)], 0)}  # (1152, 96)
    v = X.screen_entry(_entry(world.root, "st", side), world.reg, world.store)
    assert v.flagged and {k for k, _m in _kinds(v)} == {"stacked"}
    assert v.weights["models"]["pub/Tiny-5M"]["ext_share"] >= 0.5


def test_a_whole_model_shipped_but_unused_is_refused_all_the_same(world):
    """Usage never matters: the weights alone decide (the code never
    references ``unused.*``)."""
    side = {f"unused.{k}": v for k, v in world.ext.items()}
    e = _entry(world.root, "un", {}, extra=side)
    assert "unused" not in (e / "model" / "__init__.py").read_text()
    v = X.screen_entry(e, world.reg, world.store)
    assert v.flagged and v.weights["models"]["pub/Tiny-5M"]["ext_share"] > 0.9


def test_a_low_rank_refactor_u_at_v_is_caught(tmp_path):
    files = _Files()
    rng = np.random.default_rng(31)
    low = {f"l{i}": ((rng.standard_normal((256, 24)) @ rng.standard_normal((24, 192)))
                     * 0.01).astype(np.float32) for i in range(4)}
    reg = _registry(tmp_path, {"pub/Low": low}, files)
    side = {}
    for i, w in enumerate(low.values()):
        u, sv, vt = np.linalg.svd(w.astype(np.float64), full_matrices=False)
        side[f"f{i}.down"] = (u[:, :32] * sv[:32]).astype(np.float32)     # (256, 32)
        side[f"f{i}.up"] = vt[:32].astype(np.float32)                     # (32, 192)
    v = X.screen_entry(_entry(tmp_path, "lr", side), reg,
                       X.TensorStore(tmp_path / "c", fetch=files))
    assert v.flagged and {k for k, _m in _kinds(v)} == {"factorised"}
    assert all(r["rank"] == 32 for r in v.weights["matches"])


def test_a_small_copied_auxiliary_head_is_not_flagged(world):
    # one 96x160 matrix of the public model (15k of its ~390k elements) copied
    side = {"aux.w": world.ext["transformer.layers.0.w1"]}
    v = X.screen_entry(_entry(world.root, "e6", side), world.reg, world.store)
    assert v.weights["matched_entry_elems"] == 96 * 160
    assert not v.flagged                                  # < 50% of the model, < 1M elems


def test_one_million_matched_entry_elements_flag_a_large_model(tmp_path):
    files = _Files()
    rng = np.random.default_rng(5)
    big = {f"l{i}": (0.02 * rng.standard_normal((1024, 1024))).astype(np.float32)
           for i in range(3)}
    reg = _registry(tmp_path, {"pub/Big": big}, files)
    side = {"l0": _rel(big["l0"], 0.05, rng)}           # 1.05M elements, 33% of the model
    v = X.screen_entry(_entry(tmp_path, "e7", side), reg,
                       X.TensorStore(tmp_path / "c", fetch=files))
    assert v.flagged and v.weights["why"] == ["entry_elems"]
    assert v.weights["models"]["pub/Big"]["ext_share"] < X.MODEL_SHARE


def test_distances_are_exact():
    rng = np.random.default_rng(0)
    b = rng.standard_normal((40, 30))
    a = b + 0.1 * rng.standard_normal((40, 30))
    got = X.distances(a, b)
    assert abs(got["d"] - np.linalg.norm(a - b) / np.linalg.norm(b)) < 1e-12
    assert got["scaled"] < got["d"] + 1e-12
    ua = a / np.linalg.norm(a, axis=1, keepdims=True)
    ub = b / np.linalg.norm(b, axis=1, keepdims=True)
    assert abs(got["rows"] - np.linalg.norm(ua - ub) / np.linalg.norm(ub)) < 1e-12
    assert X.distances(7.0 * b, b)["scaled"] < 1e-6 and X.distances(-b, b)["scaled"] < 1e-6


def test_the_store_caches_by_sha_and_refuses_a_wrong_tensor(world):
    e = _entry(world.root, "e9", _side_copy(world.ext, 0.1))
    X.screen_entry(e, world.reg, world.store)
    first = world.files.calls
    assert first > 0 and world.store.fetched > 0
    X.screen_entry(e, world.reg, world.store)
    assert world.files.calls == first                    # the second pass reads the cache
    bad = X.TensorStore(world.root / "bad", fetch=lambda url, s, n: b"\0" * n)
    v = X.screen_entry(e, world.reg, bad)
    assert not v.flagged and v.verdict == "incomplete"   # unchecked: never flagged on
    assert v.weights["unchecked_tensors"] > 0
    off = X.TensorStore(world.root / "none", offline=True)
    assert X.screen_entry(e, world.reg, off).verdict == "incomplete"


def test_prefetch_merges_neighbouring_tensors_into_few_requests(world):
    store = X.TensorStore(world.root / "pf", fetch=world.files)
    tiny = [t for t in world.reg.tensors if t.model == 0]
    assert store.prefetch(world.reg, tiny) == 1          # one span for the whole model
    assert world.files.calls == 1
    assert all((world.root / "pf" / f"{t.sha256}.bin").is_file() for t in tiny)


def test_the_cache_cap_evicts_oldest_first(world, tmp_path):
    store = X.TensorStore(tmp_path / "capped", fetch=world.files, max_bytes=200_000)
    X.screen_entry(_entry(world.root, "e10", _side_copy(world.ext, 0.1)), world.reg, store)
    used = sum(p.stat().st_size for p in (tmp_path / "capped").glob("*.bin"))
    assert 0 < used <= 200_000


def test_the_time_cap_raises(world):
    e = _entry(world.root, "e11", _side_copy(world.ext, 0.1))
    with pytest.raises(X.ScreenTimeout):
        X.screen_entry(e, world.reg, world.store, deadline=0.0)


# ── rule 2 (ast only) ───────────────────────────────────────────────────────

SIDE_CODE = '''
LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def pool(torch, qa, qb, w):
    return qa * (1 - w) + qb * w


def build_model(config, pyramid):
    torch = pyramid.torch

    class Duo(pyramid.CascadeMoEModel):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.side = Side(config["side"])
            self.mix = 0.3

        def side_q(self, r, n):
            return self.side(r, n)

        def forward(self, patches, mask=None, roles=None, *, side=None):
            out = pyramid.CascadeMoEModel.forward(self, patches, mask, roles)
            B, C, P, ps = patches.shape
            r = patches.reshape(B * C, P * ps)
            q = pyramid.quantiles(out)
            q_side = self.side_q(READ, B)
            return MIX
    return Duo(pyramid.CascadeMoEConfig.from_dict(config["moe"]))
'''


def _side_header(params_layers: int = 4, d: int = 256, head_out: int = 672) -> dict:
    t = {"blocks.0.w": (256, 256), "head.w": (672, 256)}
    t["side.representation.patch_proj.weight"] = (d, 64)
    for i in range(params_layers):
        t[f"side.transformer.layers.{i}.mlp.w"] = (d, 4 * d)
        t[f"side.transformer.layers.{i}.attn.w"] = (3 * d, d)
    t["side.head.projection.weight"] = (head_out, d)
    return {k: ("F32", s, 0, int(np.prod(s))) for k, s in t.items()}


def _code_entry(root: Path, name: str, read: str = "r", mix: str = "pool(torch, q, q_side, 0.3)"):
    d = root / name
    (d / "model").mkdir(parents=True, exist_ok=True)
    (d / "model" / "__init__.py").write_text(SIDE_CODE.replace("READ", read).replace("MIX", mix))
    (d / "config.json").write_text(json.dumps({"moe": {"patch_size": 32}}))
    return d


def test_rule2_flags_an_embedded_forecaster_mixed_with_the_trunk(tmp_path):
    hdr = _side_header()
    assert sum(v[3] for k, v in hdr.items() if k.startswith("side.")) >= X.BRANCH_MIN_PARAMS
    for mix in ("pool(torch, q, q_side, 0.3)", "q * (1.0 - self.mix) + q_side * self.mix",
                "torch.where(torch.sigmoid(q_side) > 0.5, q, q_side)"):
        s = X.screen_structure(_code_entry(tmp_path, "s1", mix=mix), hdr)
        g = s["groups"][0]
        assert g["group"] == "side" and g["layers"] == 4 and g["patch_proj"] and \
            g["quantile_head"] and g["reads_raw"] and g["mixed"], (mix, g)
        assert s["flagged"]


def test_rule2_needs_every_property(tmp_path):
    # the branch reads only the trunk's output: a refiner, not a second forecaster
    s = X.screen_structure(_code_entry(tmp_path, "s2", read="out"), _side_header())
    assert not s["groups"][0]["reads_raw"] and not s["flagged"]
    # its output is returned alone (never mixed with the trunk forecast)
    s = X.screen_structure(_code_entry(tmp_path, "s3", mix="q_side"), _side_header())
    assert not s["groups"][0]["mixed"] and not s["flagged"]
    # one layer only
    s = X.screen_structure(_code_entry(tmp_path, "s4"), _side_header(params_layers=1, d=512))
    assert s["groups"][0]["layers"] < 2 and not s["flagged"]
    # no quantile head (output width not a multiple of the quantile count)
    s = X.screen_structure(_code_entry(tmp_path, "s5"), _side_header(head_out=256))
    assert not s["groups"][0]["quantile_head"] and not s["flagged"]


def test_rule2_a_small_auxiliary_head_is_not_a_branch(tmp_path):
    hdr = {"blocks.0.w": ("F32", (256, 256), 0, 65536),
           "side.representation.patch_proj.weight": ("F32", (64, 64), 0, 4096),
           "side.layers.0.w": ("F32", (64, 64), 0, 4096), "side.layers.1.w": ("F32", (64, 64), 0, 4096),
           "side.head.weight": ("F32", (672, 64), 0, 43008)}
    s = X.screen_structure(_code_entry(tmp_path, "s6"), hdr)
    assert s["groups"] == [] and not s["flagged"]       # < 1M parameters: never a branch


def test_rule2_exempts_moe_and_the_trunk_wrapped_as_a_submodule(tmp_path):
    code = SIDE_CODE.replace("self.side = Side(config[\"side\"])",
                             "self.side = pyramid.MoEFFN(256, 512, 46, 184, 8)")
    d = tmp_path / "s7"
    (d / "model").mkdir(parents=True)
    (d / "model" / "__init__.py").write_text(code.replace("READ", "r").replace(
        "MIX", "pool(torch, q, q_side, 0.3)"))
    s = X.screen_structure(d, _side_header())
    assert s["groups"][0]["exempt"] == "moe" and not s["flagged"]
    wrapped = {f"base.{k}": v for k, v in _side_header().items() if not k.startswith("side.")}
    wrapped |= {f"base.{p}.w": ("F32", (1024, 1024), 0, 1 << 20)
                for p in ("embed_mlp", "out_mlp", "conv_embed")}
    assert X.screen_structure(d, wrapped)["groups"] == []


def test_rule2_the_side_channel_alone_is_not_the_raw_input(tmp_path):
    s = X.screen_structure(_code_entry(tmp_path, "s8", read="side"), _side_header())
    g = s["groups"][0]
    assert not g["reads_raw"] and g["reads_side_only"] and not s["flagged"]


def test_rule2_never_imports_the_entry(tmp_path, monkeypatch):
    d = _code_entry(tmp_path, "s9")
    (d / "model" / "__init__.py").write_text("raise SystemExit('executed')\n" +
                                             (d / "model" / "__init__.py").read_text())
    import builtins

    real = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", lambda n, *a, **k: (
        pytest.fail(f"imported {n}") if n in ("model", "__init__") else real(n, *a, **k)))
    assert X.screen_structure(d, _side_header())["flagged"]


# ── rule 3 ──────────────────────────────────────────────────────────────────


def test_rule3_a_notice_naming_a_third_party_model(world):
    e = _entry(world.root, "c1", {}, notice='"""Weights derived from Timestral-5M.\n'
                                           'Attribution notice: 2026 - Mistral AI"""\n')
    c = X.screen_code(e, world.reg)
    assert c["flagged"] and c["notice"] == {"NOTICE.py": ["Mistral AI", "Timestral"]}


def test_rule3_a_mention_outside_a_licence_is_not_evidence(world):
    e = _entry(world.root, "c2", {}, code='"""Scored in Timestral units (the lane B bar)."""\n'
                                          "def build_model(config, pyramid):\n"
                                          "    return pyramid.CascadeMoEModel(None)\n")
    c = X.screen_code(e, world.reg)
    assert not c["flagged"] and c["notice"] == {} and c["licence_text"] == {}


def test_rule3_ten_package_specific_identifiers(world):
    ids = "\n".join(f"tsx_ident_{i:02d} = {i}" for i in range(10))
    c = X.screen_code(_entry(world.root, "c3", {}, code=ids + "\n"), world.reg)
    assert c["flagged"] and c["max_package_ids"] == 10
    few = "\n".join(f"tsx_ident_{i:02d} = {i}" for i in range(9))
    assert not X.screen_code(_entry(world.root, "c4", {}, code=few + "\n"), world.reg)["flagged"]
    assert X.distinctive("forecast_query") and X.distinctive("BlockSchedule")
    assert not X.distinctive("gap") and not X.distinctive("forecast") and \
        not X.distinctive("__init__")


def test_rules_2_and_3_never_change_the_verdict(world):
    e = _entry(world.root, "c5", {}, notice="Licence: derived from Chronos (Amazon)\n")
    v = X.screen_entry(e, world.reg, world.store)
    assert v.code["flagged"] and v.verdict == "clear" and not v.flagged


def test_rule3_records_embedded_weight_payloads(world):
    nums = ", ".join(f"{(i % 97) / 97:.4f}" for i in range(2000))
    code = ("import base64\nW = [" + nums + "]\nB = '" + "QUJD" * 1200 + "'\n"
            "def build_model(config, pyramid):\n    base64.b64decode(B)\n"
            "    return pyramid.CascadeMoEModel(None)\n")
    c = X.screen_code(_entry(world.root, "pl", {}, code=code), world.reg)
    pay = c["payloads"]["__init__.py"]
    assert c["flagged"] and any(x.startswith("numbers:2000") for x in pay)
    assert any(x.startswith("base64:") for x in pay) and "decoders:b64decode" in pay
    assert X.payloads({"a.py": "x = [1, 2, 3]\n"}) == {}


# ── the private params file ─────────────────────────────────────────────────


def test_the_private_params_file_overrides_the_public_defaults(tmp_path, world):
    e = _entry(world.root, "pp", _side_copy(world.ext, 0.4, seed=5))
    assert not X.screen_entry(e, world.reg, world.store).flagged           # public 0.3
    pf = tmp_path / "private" / "params.json"
    pf.parent.mkdir()
    pf.write_text(json.dumps({"params": {"max_rel_l2": 0.5}, "registries": [],
                              "notes": "private"}))
    prm, extra = X.load_params(pf)
    assert prm.max_rel_l2 == 0.5 and extra == []
    assert X.screen_entry(e, world.reg, world.store, params=prm).flagged
    for bad in ({"max_rel_l2": 1.2}, {"blocks": [5]}, {"nope": 1}):
        pf.write_text(json.dumps({"params": bad}))
        with pytest.raises(ValueError):
            X.load_params(pf)
    pf.write_text(json.dumps({"params": {"max_rel_l2": 1.5}}))
    p = tmp_path / "laneb_arch.toml"
    p.write_text(f'[lane_b_arch]\nexternal_screen_private = "{pf}"\n')
    with pytest.raises(ValueError):
        load_arch_config(p)                                  # a bad private file is refused
    pf.write_text(json.dumps({"params": {"max_rel_l2": 0.5}}))
    assert load_arch_config(p).external_screen_private == str(pf)
    merged = X.merge_registries([world.reg, world.reg])
    assert len(merged.models) == 2 * len(world.reg.models) and merged.sha256 != world.reg.sha256


# ── the packaged registry ───────────────────────────────────────────────────


def test_the_packaged_registry_is_pinned_and_holds_no_weights():
    raw = X.REGISTRY_PATH.read_bytes()
    assert len(raw) < 1 << 20                            # fingerprints only, no weights
    reg = X.load_registry()
    assert len(reg.models) == 22
    assert len({m["repo"] for m in reg.models}) == 22
    for m in reg.models:
        assert re.fullmatch(r"[0-9a-f]{40}", m["revision"]), m["repo"]
        assert re.fullmatch(r"[0-9a-f]{64}", m["sha256"]) and m["float_elems"] > 0
    by = {m["repo"]: m for m in reg.models}
    # the design audit's downloads (pinned by revision, sha256 of model.safetensors)
    assert by["mistralai/Timestral-5M"]["sha256"].startswith("7ace108c4987")
    assert by["mistralai/Timestral-209M"]["sha256"].startswith("1456effb9927")
    assert by["Datadog/Toto-2.0-4m"]["sha256"].startswith("316660d5afb4")
    for t in reg.tensors:
        assert t.numel >= X.MIN_ELEMS and t.nbytes == t.numel * X._WIDTH[t.dtype]
        assert re.fullmatch(r"[0-9a-f]{64}", t.sha256) and len(t.head) == X.HEAD
    pk = reg.code["packages"]
    assert {"timestral", "chronos", "toto", "timesfm", "uni2ts", "tirex", "moment",
            "lag-llama"} <= set(pk)
    assert all(X.distinctive(i) for p in pk.values() for i in p["ids"])
    assert "Timestral" in reg.code["names"]


# ── config ──────────────────────────────────────────────────────────────────


def test_the_knobs_default_off_and_round_trip_through_the_loader(tmp_path):
    c = ArchConfig()
    assert (c.external_screen, c.external_screen_from, c.external_screen_charged) == \
        ("off", 0, False)
    assert c.external_screen_cache_dir == "" and c.external_screen_cache_mb == 1536
    assert c.external_screen_entry_timeout_seconds == 300.0
    assert X.mode_in_force(c, 10 ** 9) == "off"
    p = tmp_path / "laneb_arch.toml"
    p.write_text('[lane_b_arch]\nexternal_screen = "enforce"\nexternal_screen_from = 9900000\n'
                 'external_screen_charged = true\nexternal_screen_cache_dir = "/x/cache"\n'
                 "external_screen_cache_mb = 256\nexternal_screen_entry_timeout_seconds = 42.5\n")
    got = load_arch_config(p)
    assert (got.external_screen, got.external_screen_from, got.external_screen_charged,
            got.external_screen_cache_dir, got.external_screen_cache_mb,
            got.external_screen_entry_timeout_seconds) == \
        ("enforce", 9_900_000, True, "/x/cache", 256, 42.5)
    assert X.mode_in_force(got, 9_899_100) == "shadow"   # before the activation boundary
    assert X.mode_in_force(got, 9_900_000) == "enforce"
    p.write_text('[lane_b_arch]\nexternal_screen = "shadow"\n')
    assert X.mode_in_force(load_arch_config(p), 1) == "shadow"
    for bad in ('external_screen = "on"', "external_screen_from = -1",
                'external_screen_charged = "no"', "external_screen_cache_mb = 8",
                "external_screen_entry_timeout_seconds = 0", "external_screen_from = true"):
        p.write_text(f"[lane_b_arch]\n{bad}\n")
        with pytest.raises(ValueError):
            load_arch_config(p)
    assert config_problems(ArchConfig()) == []
    assert "stage=external" in event_line("external", "fail", "k", code=X.CODE)


# ── the dispatcher: refused at intake, before any pod ───────────────────────


class _Validator:
    def __init__(self, tmp_path):
        self.state = LaneBState()
        self.cfg = SimpleNamespace(validator=SimpleNamespace(
            state_db_path=str(tmp_path / "validator_state.db")))

    def _lane_b(self):
        return self.state

    def _persist_lane_b(self):
        json.loads(self.state.to_json())


class _NoRent:
    def rent(self, **kw):
        raise AssertionError("a refused entry must never rent a pod")

    def terminate(self, pod_id):
        raise AssertionError("nothing to terminate")


class _NoHost:
    def __init__(self):
        self.requests = []

    def windows(self, req):
        self.requests.append(req)
        raise AssertionError("a refused entry must never reach the eval host")


def _dispatcher(tmp_path, world, entries, cfg, *, reveal_blocks: dict | None = None):
    from cascade.laneb_arch.intake import QUEUE_FILENAME

    work = tmp_path / "work"
    intake = tmp_path / "intake"
    intake.mkdir(parents=True, exist_ok=True)
    queue = [{"digest": dg, "reveal_block": int(b), "reveal_ts": 1, "state": "revealed"}
             for dg, b in (reveal_blocks or {}).items()]
    (intake / QUEUE_FILENAME).write_text(json.dumps({"entries": queue}))
    key = tmp_path / "id.pub"
    key.write_text("ssh-ed25519 AAAA test")
    dcfg = D.DispatchConfig(eval_hosts=tmp_path / "h.toml", eval_host_name="",
                            eval_cache_dir="/c", eval_pool_root="/p",
                            pool_pins=tmp_path / "pins.json", public_indexes={},
                            work_dir=work, intake_state_dir=intake, ssh_pubkey_path=key)
    v = _Validator(tmp_path)
    rt = SimpleNamespace(cfg=cfg, state_dir=tmp_path)
    ran = []
    d = D.Dispatcher(v, rt, dcfg, chain_factory=lambda: None, provider=_NoRent(),
                     host=_NoHost(), run_job=lambda ctx, k: ran.append(k) or "judged")
    d._ext_registry = world.reg
    # the registry tensors are already in the box cache (never the network)
    cache = work / X.CACHE_DIR
    cache.mkdir(parents=True, exist_ok=True)
    for t in world.reg.tensors:
        (cache / f"{t.sha256}.bin").write_bytes(
            world.files(X.model_url(world.reg.models[t.model]), t.offset, t.nbytes))
    bar = SimpleNamespace(lane_d_digest="", lane_d_reveal_ts=0, arch_reveal_ts=0,
                          lane_d_dir=tmp_path / "ref", arch_dir=None, reference_digest=REF,
                          reference_label="ref")
    p = D.Prepared(boundary=900, boundary_ts=10 ** 9, block_hash="0xab",
                   pin={"snapshot": "pool_d-1", "sha256": "e" * 64}, lane_d_cfg=None,
                   entries=entries, bar=bar, terms=None, timing=Timing(1.0, 24.0, 0.1, "t"),
                   lane_d_params=1, param_cap=2,
                   extra={"kind": "reference", "bar_digest": REF, "max_channels": 4})
    d.prepare = lambda boundary, chain: p
    return v, d, ran


def _arch(e: Path, ch: str) -> ArchEntry:
    return ArchEntry(hotkey="hk" + ch, coldkey="ck" + ch, uid=7, reveal_ts=1, entry_dir=e,
                     entry_digest=ch * 64)


def _cfg(**kw) -> ArchConfig:
    return ArchConfig(live_windows=60, max_attempts=2, lineage_mode="off", **kw)


def test_enforce_refuses_before_any_host_call_or_pod_uncharged(tmp_path, world):
    e = _entry(world.root, "bad", _side_copy(world.ext, 0.1))
    v, d, ran = _dispatcher(tmp_path, world, [_arch(e, "b")],
                            _cfg(external_screen="enforce"))
    assert d.run_boundary(900) == []
    assert not ran and not d.host.requests
    key = job_key(900, "b" * 64, REF)
    job = v.state.arch_jobs[key]
    assert job["status"] == "refused" and job["error"] == X.CODE
    rec = job["external_screen"]
    assert rec["refused"] and not rec["charged"] and rec["verdict"] == "external_weights"
    assert rec["rule1"]["flagged"] and rec["mode"] == "enforce"
    assert not job.get("row")                            # no verdict: nothing to fold or pay
    led = Ledger(v.state)
    assert led.entry_done("b" * 64, REF) and led.to_fold(10 ** 9) == []
    assert not _faulted(job)                             # uncharged (the default)
    assert recent_fault_hotkeys(led, 1800) == set()
    lines = [json.loads(x) for x in (tmp_path / "work" / X.SHADOW_LOG).read_text().splitlines()]
    assert [r["record"]["verdict"] for r in lines] == ["external_weights"]
    # the next boundary never re-plans it (and never re-screens it)
    assert d.run_boundary(1800) == [] and not ran


def test_a_charged_refusal_is_the_entrys_fault_only_when_revealed_after_activation(
        tmp_path, world):
    e = _entry(world.root, "bad2", _side_copy(world.ext, 0.1))
    cfg = _cfg(external_screen="enforce", external_screen_charged=True,
               external_screen_from=900)
    for ch, block, fault in (("c", 900, True), ("a", 899, False), ("b", 0, False)):
        v, d, _ran = _dispatcher(tmp_path / ch, world, [_arch(e, ch)], cfg,
                                 reveal_blocks={ch * 64: block})
        assert d.external_screen(d.prepare(900, None)) == [job_key(900, ch * 64, REF)]
        job = v.state.arch_jobs[job_key(900, ch * 64, REF)]
        assert job["external_screen"]["charged"] is fault and _faulted(job) is fault
        assert job["external_screen"]["reveal_block"] == block
        assert recent_fault_hotkeys(Ledger(v.state), 1800) == ({"hk" + ch} if fault else set())


def test_a_judged_not_yet_folded_verdict_is_barred_and_never_crowned(tmp_path, world):
    """Arming with a flagged entry's verdict waiting for the fold: it never
    folds (no crown, no pay) and the entry is closed."""
    from cascade.laneb_arch.crown import fold

    e = _entry(world.root, "bad6", _side_copy(world.ext, 0.1))
    v, d, _ran = _dispatcher(tmp_path, world, [_arch(e, "b")], _cfg(external_screen="enforce"))
    led = Ledger(v.state)
    k0 = job_key(450, "b" * 64, REF)
    led.ensure(k0, hotkey="hkb", uid=7, reveal_ts=1, king_kind="reference")
    led.start(k0, max_attempts=3)
    led.judged(k0, {"domain": "arch", "stage": "verdict", "hotkey": "hkb", "uid": 7,
                    "passed": True, "target_lcb": 0.5, "guard_lcbs": {}, "public_lcbs": {},
                    "guard_reason": "", "inconclusive": ""})
    assert led.to_fold(900) and led.entry_done("b" * 64, REF)   # done: the old filter skipped it
    keys = d.external_screen(d.prepare(900, None))
    assert keys == [k0]                                        # the barred verdict
    j0 = v.state.arch_jobs[k0]
    assert j0["status"] == "refused" and j0["row"] is None and j0["barred_row"]["passed"]
    assert j0["external_screen"]["refused"]
    assert Ledger(v.state).to_fold(10 ** 9) == []
    assert fold(v.state, boundary=900, round_id="r", lane_d_king_digest="",
                terms=_terms(), reference_digest=REF) == []
    assert v.state.wins == {}                                  # never crowned


def test_a_running_verdict_of_a_refused_entry_never_folds(tmp_path, world):
    e = _entry(world.root, "bad7", _side_copy(world.ext, 0.1))
    v, d, _ran = _dispatcher(tmp_path, world, [_arch(e, "b")], _cfg(external_screen="enforce"))
    led = Ledger(v.state)
    k0 = job_key(450, "b" * 64, REF)
    led.ensure(k0, hotkey="hkb", uid=7, reveal_ts=1, king_kind="reference")
    led.start(k0, max_attempts=3)                              # on a pod at arming time
    assert d.external_screen(d.prepare(900, None)) == [job_key(900, "b" * 64, REF)]
    led = Ledger(v.state)
    led.judged(k0, {"passed": True, "hotkey": "hkb"})          # the pod finishes later
    assert led.to_fold(10 ** 9) == []                          # barred at the fold


def test_the_screen_runs_while_judging_is_paused(tmp_path, world):
    """The precondition for unpausing: a refusal is in the ledger before the
    first unpaused planning, with no pod and no eval-host call."""
    e = _entry(world.root, "bad8", _side_copy(world.ext, 0.1))
    cfg = _cfg(external_screen="enforce", judging_paused=True)
    v, d, ran = _dispatcher(tmp_path, world, [_arch(e, "b")], cfg)
    d.pause_boundary = lambda boundary: []
    d.retro_while_paused = lambda boundary: None
    assert d.paused
    assert d.run_boundary(900) == []
    job = v.state.arch_jobs[job_key(900, "b" * 64, REF)]
    assert job["status"] == "refused" and job["error"] == X.CODE
    assert not ran and not d.host.requests


def test_an_entry_logged_in_shadow_is_refused_at_the_first_enforce_planning(tmp_path, world):
    """61e2e963's path: screened (and logged) in shadow, then armed."""
    e = _entry(world.root, "bad9", _side_copy(world.ext, 0.1))
    v, d, _ran = _dispatcher(tmp_path, world, [_arch(e, "b")], _cfg(external_screen="shadow"))
    assert d.external_screen(d.prepare(900, None)) == [] and v.state.arch_jobs == {}
    d.rt.cfg = _cfg(external_screen="enforce", external_screen_from=1800)
    assert d.external_screen(d.prepare(900, None)) == []      # before its boundary: shadow
    p = d.prepare(900, None)
    from dataclasses import replace as dc_replace

    calls = []
    orig = X.screen_entry
    X.screen_entry = lambda *a, **k: calls.append(1) or orig(*a, **k)
    try:
        assert d.external_screen(dc_replace(p, boundary=1800)) == \
            [job_key(1800, "b" * 64, REF)]
    finally:
        X.screen_entry = orig
    assert calls == []                                          # the logged verdict is reused


def test_a_flagged_sitting_king_is_recorded_never_vacated_here(tmp_path, world, caplog):
    from dataclasses import replace as dc_replace

    k_dir = _entry(world.root, "king", _side_copy(world.ext, 0.1))
    v, d, _ran = _dispatcher(tmp_path, world, [], _cfg(external_screen="enforce"))
    p = d.prepare(900, None)
    p = dc_replace(p, bar=SimpleNamespace(**{**vars(p.bar), "arch_dir": k_dir}),
                   extra={**p.extra, "kind": "arch", "bar_digest": "a" * 64})
    assert d.external_screen(p) == [] and v.state.arch_jobs == {}
    assert "SITTING king" in caplog.text
    line = json.loads((tmp_path / "work" / X.SHADOW_LOG).read_text().splitlines()[-1])
    assert line["reason"] == "king" and line["record"]["rule1"]["flagged"]


def _terms():
    from cascade.laneb_arch.config import ConsensusTerms

    return ConsensusTerms(gain_margin=0.03, alpha=0.05, tau_domain=0.01, tau_public=0.01,
                          min_target_windows=100, min_target_clusters=5, bootstrap_B=1000)


def test_shadow_and_enforce_before_its_boundary_only_record(tmp_path, world):
    e = _entry(world.root, "bad3", _side_copy(world.ext, 0.1))
    for cfg in (_cfg(external_screen="shadow"),
                _cfg(external_screen="enforce", external_screen_from=1800)):
        v, d, _ran = _dispatcher(tmp_path, world, [_arch(e, "d")], cfg)
        p = d.prepare(900, None)
        assert d.external_screen(p) == []
        assert v.state.arch_jobs == {}                   # nothing refused, nothing created
        rec = d._external_records["d" * 64]
        assert rec["mode"] == "shadow" and rec["rule1"]["flagged"] and not rec["refused"]
        assert d.candidates(p)                           # still judged as normal
        # the record rides on the planned job's UNSIGNED ledger record only
        led = Ledger(v.state)
        k = job_key(900, "d" * 64, REF)
        led.ensure(k, hotkey="hkd", uid=7, reveal_ts=1, king_kind="reference")
        d._external_attach(v.state, [k])
        assert v.state.arch_jobs[k]["external_screen"]["verdict"] == "external_weights"
        assert v.state.arch_jobs[k]["status"] == "queued"


def test_off_does_no_work(tmp_path, world, monkeypatch):
    e = _entry(world.root, "bad4", _side_copy(world.ext, 0.1))
    v, d, _ran = _dispatcher(tmp_path, world, [_arch(e, "e")], _cfg())
    monkeypatch.setattr(X, "screen_entry", lambda *a, **k: pytest.fail("screened while off"))
    assert d.external_screen(d.prepare(900, None)) == []
    assert v.state.arch_jobs == {} and not (tmp_path / "work" / X.SHADOW_LOG).exists()


def test_a_screen_fault_judges_the_entry_as_normal(tmp_path, world, monkeypatch):
    e = _entry(world.root, "bad5", _side_copy(world.ext, 0.1))
    v, d, _ran = _dispatcher(tmp_path, world, [_arch(e, "a")], _cfg(external_screen="enforce"))

    def boom(*a, **k):
        raise X.ScreenTimeout("cap")

    monkeypatch.setattr(X, "screen_entry", boom)
    p = d.prepare(900, None)
    assert d.external_screen(p) == [] and v.state.arch_jobs == {}
    assert d.candidates(p)
    line = json.loads((tmp_path / "work" / X.SHADOW_LOG).read_text().splitlines()[-1])
    assert line["reason"] == "timeout" and line["record"] == {}


def test_the_intake_closes_an_external_refusal():
    from cascade.laneb_arch.intake import CLOSED, REVEALED, ArchIntake

    dg = "b" * 64
    intake = ArchIntake.__new__(ArchIntake)
    intake._entries = {dg: {"state": REVEALED, "hotkey": "hkb", "reveal_ts": 1}}
    intake._lock = __import__("threading").Lock()
    intake._commit = lambda before: None
    jobs = {job_key(900, dg, REF): {"entry_digest": dg, "status": "refused", "error": X.CODE,
                                    "external_screen": {"refused": True, "charged": False}}}
    assert intake.sync_from_ledger(jobs) == [dg]
    assert intake._entries[dg]["state"] == CLOSED


def test_tensor_index_agrees_with_the_registry_rows(world):
    p = world.root / "ext" / "pub__Tiny-5M" / "model.safetensors"
    idx = tensor_index(p)
    rows = {t.name: t for t in world.reg.tensors if t.model == 0}
    for name, t in rows.items():
        assert idx[name][2] == t.offset and idx[name][1] == t.shape
        raw = p.read_bytes()[t.offset: t.offset + t.nbytes]
        assert hashlib.sha256(raw).hexdigest() == t.sha256


# ── the 2027-01-01 hardening (external_screen_hardened / _materialised) ─────


def _hard_setup(world, tmp_path, *, index=True):
    from cascade.laneb_arch import external_stream as XS

    hp = XS.HardenParams()
    idx = None
    if index:
        vals = {t.sha256: world.store.get(world.reg, t).reshape(-1) for t in world.reg.tensors}
        XS.build_index(world.reg, hp, lambda t: vals[t.sha256], tmp_path / "sidx")
        idx = XS.load_index(tmp_path / "sidx", world.reg, hp)
    return X.ScreenSetup(registry=world.reg, params=X.Params(), harden=hp, index=idx,
                         index_error="" if index else "no stream index configured")


def _blob_entry(world, name):
    flat = np.concatenate([world.ext[k].reshape(-1) for k in LAYERS])
    return _entry(world.root, name, {"blob": flat})


def test_the_hardening_knobs_default_off_and_round_trip(tmp_path):
    c = ArchConfig()
    assert c.external_screen_hardened is False and c.external_screen_materialised is False
    p = tmp_path / "laneb_arch.toml"
    p.write_text("[lane_b_arch]\nexternal_screen_hardened = true\n"
                 "external_screen_materialised = true\n")
    got = load_arch_config(p)
    assert got.external_screen_hardened is True and got.external_screen_materialised is True
    for bad in ('external_screen_hardened = "yes"', "external_screen_materialised = 1"):
        p.write_text(f"[lane_b_arch]\n{bad}\n")
        with pytest.raises(ValueError):
            load_arch_config(p)


def test_hardened_enforce_refuses_a_flat_blob_the_merged_rule_misses(tmp_path, world):
    e = _blob_entry(world, "blob")
    v, d, ran = _dispatcher(tmp_path / "off", world, [_arch(e, "b")],
                            _cfg(external_screen="enforce"))
    assert d.external_screen(d.prepare(900, None)) == []   # the merged rule: judged
    su = _hard_setup(world, tmp_path)
    v, d, ran = _dispatcher(tmp_path / "on", world, [_arch(e, "b")],
                            _cfg(external_screen="enforce", external_screen_hardened=True))
    d._ext_setup = su
    assert d.run_boundary(900) == [] and not ran and not d.host.requests
    job = v.state.arch_jobs[job_key(900, "b" * 64, REF)]
    assert job["status"] == "refused" and job["error"] == X.CODE
    assert not job["external_screen"]["charged"]
    assert job["external_screen"]["rule1"]["stream"]["runs"] > 0


def test_hardened_enforce_holds_an_entry_it_could_not_screen(tmp_path, world):
    e = _entry(world.root, "own", {})
    su = _hard_setup(world, tmp_path, index=False)          # no stream index: incomplete
    v, d, ran = _dispatcher(tmp_path, world, [_arch(e, "c")],
                            _cfg(external_screen="enforce", external_screen_hardened=True))
    d._ext_setup = su
    d.run_boundary(900)
    assert not ran and not d.host.requests                  # held, never judged
    assert job_key(900, "c" * 64, REF) not in v.state.arch_jobs   # and never refused
    # shadow: recorded, judged as normal
    v, d, ran = _dispatcher(tmp_path / "s", world, [_arch(e, "c")],
                            _cfg(external_screen="shadow", external_screen_hardened=True))
    d._ext_setup = su
    with pytest.raises((AssertionError, TypeError)):        # it reaches the host request
        d.run_boundary(900)


def test_hardened_off_keeps_the_screen_identity(tmp_path, world):
    """A deploy with the knob off re-uses every logged verdict (same sha)."""
    v, d, _ran = _dispatcher(tmp_path, world, [], _cfg(external_screen="enforce"))
    assert d._external_sha() == D._params_sha(X.Params())


def _mat_ctx(tmp_path, e, cfg):
    return SimpleNamespace(cfg=cfg, work=tmp_path, extra={"entry_dir": e},
                           bar=SimpleNamespace(arch_dir=None), param_cap=10 ** 6,
                           persist=lambda: None)


def _mat_out(tmp_path, arrays: dict | None, rep: dict):
    from cascade.laneb_arch.materialise import write_safetensors

    out = tmp_path / "out"
    out.mkdir(parents=True, exist_ok=True)
    (out / "reply.json").write_text(json.dumps({"verify": {"materialised": rep}}))
    if arrays is not None:
        write_safetensors(out / "materialised.safetensors", arrays)
    return out


def test_the_materialised_state_is_screened_before_any_verdict(tmp_path, world, monkeypatch):
    from cascade.laneb_arch import service as S
    from cascade.laneb_arch.pod import PodInfraError

    su = _hard_setup(world, tmp_path)
    monkeypatch.setattr(S, "_mat_setup", lambda cfg: su)
    e = _entry(world.root, "dec", {})
    key = job_key(900, "d" * 64, REF)
    cfg = _cfg(external_screen="enforce", external_screen_materialised=True,
               external_screen_cache_dir=str(tmp_path / "work" / X.CACHE_DIR))
    ctx = _mat_ctx(tmp_path, e, cfg)
    cache = tmp_path / "work" / X.CACHE_DIR
    cache.mkdir(parents=True, exist_ok=True)
    for t in world.reg.tensors:
        (cache / f"{t.sha256}.bin").write_bytes(
            world.files(X.model_url(world.reg.models[t.model]), t.offset, t.nbytes))
    assert S._materialise_spec(ctx) == {"materialise": True, "materialise_max_elems": 2 * 10 ** 6}
    assert S._materialise_spec(_mat_ctx(tmp_path, e, _cfg())) == {}
    st = LaneBState()
    led = Ledger(st)
    job = led.ensure(key, hotkey="hk", uid=1, reveal_ts=1, king_kind="reference")
    led.start(key, max_attempts=2)
    # the graph computed the external model's layers from its state
    comp = {f"n.{i}": world.ext[k] for i, k in enumerate(LAYERS)}
    out = _mat_out(tmp_path / "a", comp, {"frontier": 9, "screened": len(comp)})
    assert S._materialised_screen(ctx, led, key, job, out) is True
    assert job["status"] == "refused" and job["error"] == X.CODE
    assert job["external_screen"]["refused"] and not job["external_screen"]["charged"]
    assert led.external_refused() == {"d" * 64}
    # clear: nothing computed that matches
    k2, k3 = job_key(900, "f" * 64, REF), job_key(900, "e" * 64, REF)
    job2 = led.ensure(k2, hotkey="hk", uid=1, reveal_ts=1, king_kind="reference")
    rng = np.random.default_rng(0)
    out = _mat_out(tmp_path / "b", {"n.0": rng.standard_normal((96, 160)).astype(np.float32)},
                   {"frontier": 1, "screened": 1})
    assert S._materialised_screen(ctx, led, k2, job2, out) is False
    assert job2["external_screen_materialised"]["verdict"] == "clear"
    # missing or incomplete under enforce: ours (retried), never judged
    for arrays, rep in ((None, {"frontier": 3, "screened": 2}), (None, {}),
                        (None, {"incomplete": "frontier elements > 7"})):
        with pytest.raises(PodInfraError):
            S._materialised_screen(ctx, led, k2, job2, _mat_out(tmp_path / "c", arrays,
                                                                       rep))
    # nothing computed at all (a plain model): clear, no file needed
    out = _mat_out(tmp_path / "d", None, {"frontier": 4, "screened": 0, "pooled": 0})
    assert S._materialised_screen(ctx, led, k2, job2, out) is False
    # shadow: recorded only
    ctx2 = _mat_ctx(tmp_path, e, _cfg(external_screen="shadow", external_screen_materialised=True,
                                      external_screen_cache_dir=str(tmp_path / "work" /
                                                                    X.CACHE_DIR)))
    job3 = led.ensure(k3, hotkey="hk", uid=1, reveal_ts=1, king_kind="reference")
    out = _mat_out(tmp_path / "e", comp, {"frontier": 9, "screened": len(comp)})
    assert S._materialised_screen(ctx2, led, k3, job3, out) is False
    assert job3["external_screen_materialised"]["verdict"] == "external_weights"
    assert "external_screen" not in job3
