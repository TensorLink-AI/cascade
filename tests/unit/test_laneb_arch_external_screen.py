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
              for j, s in enumerate(((192, 96), (96, 160)))}
EXT_SHAPES |= {"embed.weight": (256, 64), "norm.scale": (4096,), "rope.mask": (64, 64)}


# ── synthetic checkpoints ───────────────────────────────────────────────────


def _write_st(path: Path, tensors: dict) -> list[tuple]:
    """Write F32 safetensors; returns ``[(name, shape, abs offset, raw)]``."""
    header, blobs, off, spans = {}, [], 0, []
    for name in sorted(tensors):
        raw = np.asarray(tensors[name], dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(np.shape(tensors[name])),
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


def test_a_fine_tune_at_d_0_1_is_caught(world):
    e = _entry(world.root, "e1", _side_copy(world.ext, 0.1))
    v = X.screen_entry(e, world.reg, world.store)
    assert v.flagged and v.verdict == "external_weights"
    m = v.weights["models"]["pub/Tiny-5M"]
    assert m["ext_share"] >= X.MODEL_SHARE and m["direct"] == 11
    assert "model_share:pub/Tiny-5M" in v.weights["why"]
    assert all(abs(r["d"] - 0.1) < 1e-3 for r in v.weights["matches"])
    rec = v.record(mode="shadow")
    assert rec["verdict"] == "external_weights" and not rec["refused"] and rec["code"] == ""
    json.dumps(rec, allow_nan=False)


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
    assert v.weights["candidates"] > 0                   # same shapes and norms: compared
    assert v.weights["min_unmatched_d"] > 1.0            # ~sqrt(2): independent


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
    side = {k + ".T": _rel(v.T.copy(), 0.1, rng) for k, v in world.ext.items()
            if "layers" in k or k == "embed.weight"}
    v = X.screen_entry(_entry(world.root, "e4", side), world.reg, world.store)
    assert v.flagged
    assert all(r["transposed"] and r["kind"] == "direct" for r in v.weights["matches"])


def test_a_permuted_copy_is_caught_by_the_spectrum(world):
    rng = np.random.default_rng(4)
    side = {}
    for k, a in world.ext.items():
        if "layers" in k or k == "embed.weight":
            p = a[rng.permutation(a.shape[0])][:, rng.permutation(a.shape[1])]
            side[k] = _rel(p, 0.01, rng)
    v = X.screen_entry(_entry(world.root, "e5", side), world.reg, world.store)
    assert v.flagged
    kinds = {r["kind"] for r in v.weights["matches"]}
    assert kinds == {"permuted"}
    assert all(r["d"] < 0.05 for r in v.weights["matches"])  # d under the recovered permutation


def test_an_independent_matrix_with_the_same_spectrum_is_not_a_permutation(world):
    """The spectrum only selects: U' diag(s) V'^T has EXACTLY the spectrum of
    the public matrix and is not a copy of it."""
    rng = np.random.default_rng(12)
    side = {}
    for k, a in world.ext.items():
        if a.ndim != 2 or k == "rope.mask":
            continue
        u, sv, vt = np.linalg.svd(a.astype(np.float64), full_matrices=False)
        q1, _ = np.linalg.qr(rng.standard_normal((a.shape[0], sv.size)))
        q2, _ = np.linalg.qr(rng.standard_normal((a.shape[1], sv.size)))
        side[k] = ((q1 * sv) @ q2.T).astype(np.float32)
    v = X.screen_entry(_entry(world.root, "e5b", side), world.reg, world.store)
    assert not v.flagged and v.weights["matched_entry_elems"] == 0
    assert X.perm_distance(side["embed.weight"].astype(np.float64),
                           world.ext["embed.weight"].astype(np.float64)) > 0.5


def test_a_small_copied_auxiliary_head_is_not_flagged(world):
    # one 96x160 matrix of the public model (15k of its ~250k elements) copied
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


def test_the_norm_prefilter_never_fetches_a_far_tensor(world):
    side = {k: (10.0 * v).astype(np.float32) for k, v in world.ext.items() if "layers" in k}
    v = X.screen_entry(_entry(world.root, "e8", side), world.reg, world.store)
    assert not v.flagged and v.weights["candidates"] == 0 and world.files.calls == 0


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
    assert c.external_screen_cache_dir == "" and c.external_screen_cache_mb == 512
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


def _dispatcher(tmp_path, world, entries, cfg):
    from cascade.laneb_arch.intake import QUEUE_FILENAME

    work = tmp_path / "work"
    intake = tmp_path / "intake"
    intake.mkdir(parents=True, exist_ok=True)
    (intake / QUEUE_FILENAME).write_text(json.dumps({"entries": []}))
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


def test_a_charged_refusal_is_the_entrys_fault(tmp_path, world):
    e = _entry(world.root, "bad2", _side_copy(world.ext, 0.1))
    v, d, _ran = _dispatcher(tmp_path, world, [_arch(e, "c")],
                             _cfg(external_screen="enforce", external_screen_charged=True))
    assert d.external_screen(d.prepare(900, None)) == [job_key(900, "c" * 64, REF)]
    job = v.state.arch_jobs[job_key(900, "c" * 64, REF)]
    assert job["external_screen"]["charged"] and _faulted(job)
    assert recent_fault_hotkeys(Ledger(v.state), 1800) == {"hkc"}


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
