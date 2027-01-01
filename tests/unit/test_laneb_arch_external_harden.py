"""Lane B external-weights screen HARDENING (``external_screen_hardened``,
``external_screen_materialised``; default off). Torch-free: synthetic
safetensors written with numpy, the registry store fed from local files."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from cascade.laneb_arch import external_screen as X
from cascade.laneb_arch import external_stream as XS

HP = XS.HardenParams()


def _raw(a, dtype: str) -> bytes:
    a = np.asarray(a)
    if dtype == "BF16":
        return (a.astype("<f4").view(np.uint32) >> 16).astype("<u2").tobytes()
    return a.astype({"F32": "<f4", "F16": "<f2", "I8": "i1"}[dtype]).tobytes()


def _write_st(path: Path, tensors: dict) -> list[tuple]:
    header, blobs, off, spans = {}, [], 0, []
    for name in tensors:                       # insertion order = file order
        v = tensors[name]
        arr, dt = v if isinstance(v, tuple) else (v, "F32")
        raw = _raw(arr, dt)
        header[name] = {"dtype": dt, "shape": list(np.shape(arr)),
                        "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        spans.append((name, off, raw, dt))
        off += len(raw)
    h = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    base = 8 + len(h)
    return [(n, header[n]["shape"], base + o, r, dt) for n, o, r, dt in spans]


class _Files:
    def __init__(self):
        self.paths: dict[str, Path] = {}

    def __call__(self, url: str, start: int, count: int) -> bytes:
        with open(self.paths[url], "rb") as f:
            f.seek(start)
            return f.read(count)


def _trained(rng, shape, scale=0.05):
    m, n = shape
    s = 2.0 + 4.0 * rng.random(6)
    u, _ = np.linalg.qr(rng.standard_normal((m, 6)))
    v, _ = np.linalg.qr(rng.standard_normal((n, 6)))
    a = rng.standard_normal(shape) / math.sqrt(max(m, n)) + (u * s) @ v.T
    return (a * scale * math.sqrt(m * n) / np.linalg.norm(a)).astype(np.float32)


EXT = {f"layers.{i}.w{j}": s for i in range(4) for j, s in enumerate(((160, 96), (96, 224)))}
EXT |= {"embed.weight": (200, 64)}


def _ext(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {k: _trained(rng, s) for k, s in EXT.items()}


@pytest.fixture
def world(tmp_path):
    files = _Files()
    ext = _ext(1)
    p = tmp_path / "ext" / "model.safetensors"
    spans = _write_st(p, ext)
    rows = [r for r in (X.registry_row(n, dt, s, o, raw) for n, s, o, raw, dt in spans) if r]
    m = {"repo": "pub/model", "revision": "a" * 40, "file": "model.safetensors",
         "float_elems": int(sum(v.size for v in ext.values())), "tensors": rows}
    files.paths[X.model_url(m)] = p
    rp = tmp_path / "registry.json"
    rp.write_text(json.dumps({"schema": X.REGISTRY_SCHEMA, "models": [m], "code": {}}))
    reg = X.load_registry(rp)
    store = X.TensorStore(tmp_path / "cache", fetch=files)
    vals = {t.sha256: store.get(reg, t).reshape(-1) for t in reg.tensors}
    XS.build_index(reg, HP, lambda t: vals[t.sha256], tmp_path / "idx")
    idx = XS.load_index(tmp_path / "idx", reg, HP)
    return {"reg": reg, "store": store, "idx": idx, "ext": ext, "tmp": tmp_path,
            "params": X.Params(max_rel_l2=0.5)}


def _screen(world, tensors: dict, *, harden=True) -> dict:
    d = world["tmp"] / f"e{len(list(world['tmp'].glob('e*')))}"
    _write_st(d / "weights.safetensors", tensors)
    return X.screen_weights(d / "weights.safetensors", world["reg"], world["store"],
                            params=world["params"], harden=HP if harden else None,
                            stream_index=world["idx"] if harden else None)


def _share(r: dict) -> float:
    return (r["models"].get("pub/model") or {}).get("ext_share", 0.0)


def _flat(ext: dict) -> np.ndarray:
    return np.concatenate([v.reshape(-1) for v in ext.values()])


# ── the stream matcher ──────────────────────────────────────────────────────


def test_keys_are_scale_and_sign_invariant_and_drop_empty_windows():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(5000)
    p1, h1 = XS.anchors(x, 16, 4, 1)
    p2, h2 = XS.anchors(-3.5 * x, 16, 4, 1)
    assert p1.size > 100 and np.array_equal(p1, p2) and np.array_equal(h1, h2)
    z = np.zeros(5000)
    z[::50] = 1.0
    assert XS.anchors(z, 16, 4, 1)[0].size == 0
    assert XS.anchors(np.ones(100), 16, 4, 1)[0].size == 0


def test_chunked_anchors_equal_one_pass():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(20_000)
    a = XS.anchors(x, HP.k, HP.levels, 2)
    b = XS.chunked_anchors(lambda s, e: x[s:e], x.size, HP, 2, chunk=777)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.mark.parametrize("pieces", [5, 7, 13])
def test_many_way_splits_are_caught(world, pieces):
    t = {f"p.{k}.{j}": part for k, v in world["ext"].items()
         for j, part in enumerate(np.array_split(v, pieces, axis=0))}
    r = _screen(world, t)
    assert r["flagged"] and _share(r) > 0.9
    assert not _screen(world, t, harden=False)["flagged"]      # the one-to-one rules miss it


def test_an_uneven_split_small_chunks_and_one_flat_blob_are_caught(world):
    ext = world["ext"]
    uneven = {}
    for k, v in ext.items():
        cut = v.shape[0] // 2 + 1
        uneven[f"{k}.a"], uneven[f"{k}.b"] = v[:cut], v[cut:]
    flat = _flat(ext)
    chunks = {f"c{j}": flat[j:j + 1000] for j in range(0, flat.size, 1000)}
    for t in (uneven, chunks, {"blob": flat}):
        r = _screen(world, t)
        assert r["flagged"] and _share(r) > 0.9, r["why"]


def test_reordered_reshaped_transposed_and_column_pieces_are_caught(world):
    ext = world["ext"]
    rng = np.random.default_rng(3)
    t = {}
    for i, k in enumerate(rng.permutation(list(ext))):
        v = ext[k]
        if i % 3 == 0:
            t[f"x{i}"] = np.ascontiguousarray(v.T)                  # transposed
        elif i % 3 == 1:
            c = v.shape[1] // 2 + 3                                  # uneven column split
            t[f"x{i}a"], t[f"x{i}b"] = v[:, :c].copy(), v[:, c:].copy()
        else:
            t[f"x{i}"] = v.reshape(-1, 8)
    r = _screen(world, t)
    assert r["flagged"] and _share(r) > 0.9


def test_dtype_scale_and_small_noise_pieces_are_caught(world):
    flat = _flat(world["ext"])
    rng = np.random.default_rng(4)
    cuts = np.sort(rng.choice(flat.size, 40, replace=False))
    parts = np.split(flat, cuts)
    t = {}
    for j, p in enumerate(parts):
        p = p * (0.25 + j % 5) * (-1) ** j                           # rescaled, negated
        if j % 2:
            p = p + 0.02 * p.std() * rng.standard_normal(p.size)    # 2% noise
        t[f"q{j}"] = (p, "BF16" if j % 3 == 0 else "F16" if j % 3 == 1 else "F32")
    r = _screen(world, t)
    assert r["flagged"] and _share(r) > 0.8


def test_bf16_values_packed_two_to_a_float32_are_caught(world):
    flat = _flat(world["ext"])
    bits = (flat.astype("<f4").view(np.uint32) >> 16).astype("<u2")
    if bits.size % 2:
        bits = np.append(bits, np.uint16(0))
    packed = bits.view("<f4")                                       # raw bytes, two per element
    r = _screen(world, {"blob": packed.reshape(-1, 64)})
    assert r["flagged"] and _share(r) > 0.9


def test_an_independent_model_is_not_matched(world):
    other = _ext(2)
    flat = _flat(other)
    t = {"blob": flat, **{f"o.{k}": v for k, v in other.items()}}
    r = _screen(world, t)
    assert not r["flagged"] and r["stream"]["runs"] == 0 and _share(r) == 0.0


def test_a_short_shared_run_is_not_a_model(world):
    """A few hundred copied values (a shared table) never flag a model."""
    rng = np.random.default_rng(5)
    own = rng.standard_normal(200_000).astype(np.float32) * 0.05
    own[1000:1400] = _flat(world["ext"])[5000:5400]
    r = _screen(world, {"own": own})
    assert not r["flagged"] and r["matched_entry_elems"] <= 400 + HP.block


def test_a_rotated_copy_is_caught_by_its_singular_values(world):
    rng = np.random.default_rng(6)
    t = {}
    for k, v in world["ext"].items():
        q, _ = np.linalg.qr(rng.standard_normal((v.shape[0], v.shape[0])))
        t[k] = (q @ v).astype(np.float32)                           # an orthogonal mix
    r = _screen(world, t)
    assert r["flagged"]
    assert {m["kind"] for m in r["matches"]} == {"rotated"}
    assert not _screen(world, t, harden=False)["flagged"]


def test_a_flat_spectrum_never_decides_a_rotation(world):
    rng = np.random.default_rng(7)
    q, _ = np.linalg.qr(rng.standard_normal((96, 96)))
    assert not X._informative_spectrum(np.ones(96) / math.sqrt(96))
    s = X._spectrum(q)
    assert not X._informative_spectrum(s)


def test_the_two_term_residual_is_exact(world):
    rng = np.random.default_rng(8)
    W = world["ext"]["layers.0.w0"].astype(np.float64)
    N = 30.0 * W.std() * rng.standard_normal(W.shape)
    S = W + N
    reg = world["reg"]
    get = lambda t: world["store"].get(reg, t).reshape(t.shape2d)      # noqa: E731
    hits = XS.pair_matches({"mask": N}, {"stored": S}, reg, get, 0.05, budget=10_000)
    assert hits and hits[0]["ext"].name == "layers.0.w0" and hits[0]["d"] < 1e-5
    other = rng.standard_normal(W.shape)
    assert not XS.pair_matches({"mask": N}, {"stored": other}, reg, get, 0.5, budget=10_000)


def test_an_index_for_another_registry_or_key_is_refused(world, tmp_path):
    with pytest.raises(ValueError, match="params"):
        XS.load_index(world["tmp"] / "idx", world["reg"], XS.HardenParams(levels=5))


def test_harden_params_validate():
    assert not XS.HardenParams().problems()
    assert XS.HardenParams(keep=3).problems()
    assert XS.HardenParams(min_run=20).problems()
    with pytest.raises(ValueError):
        XS.load_harden({"nope": 1})


def test_the_extended_registry_is_pinned_holds_no_weights_and_adds_new_models():
    import re

    base = X.load_registry()
    ext = X.load_registry(X.EXT_REGISTRY_PATH)
    assert ext.models and not {m["repo"] for m in ext.models} & {m["repo"] for m in base.models}
    for m in ext.models:
        assert re.fullmatch(r"[0-9a-f]{40}", m["revision"]) and re.fullmatch(r"[0-9a-f]{64}",
                                                                            m["sha256"])
        assert m["float_elems"] > 0
    assert all(len(t.head) == X.HEAD for t in ext.tensors)
    assert X.EXT_REGISTRY_PATH.stat().st_size < 4 << 20          # fingerprints, not weights
    merged = X.merge_registries([base, ext])
    assert len(merged.models) == len(base.models) + len(ext.models)


def test_screen_setup_without_an_index_reports_it(tmp_path):
    p = tmp_path / "params.json"
    p.write_text(json.dumps({"params": {"max_rel_l2": 0.5}, "harden": {"index": "nope"}}))
    su = X.screen_setup(p, hardened=True)
    assert su.index is None and su.index_error and su.harden.index == str(tmp_path / "nope")
    assert len(su.registry.models) > len(X.load_registry().models)
    plain = X.screen_setup(p, hardened=False)
    assert plain.harden is None and plain.params.max_rel_l2 == 0.5
    assert su.sha() != plain.sha()


def test_large_extended_models_skip_the_one_to_one_matches_only():
    su = X.screen_setup(None, hardened=True)
    big = {i for i, m in enumerate(su.registry.models)
           if i >= len(X.load_registry().models) and m["float_elems"] > su.harden.large_elems}
    assert su.registry.no_align == frozenset(big) and big
    assert not {t.model for ts in su.registry.by_numel().values() for t in ts} & big
    plain = X.screen_setup(None, hardened=False)
    assert plain.registry.no_align == frozenset()


def test_a_weakly_correlated_pair_is_left_to_the_one_to_one_rule(world):
    rng = np.random.default_rng(9)
    W = world["ext"]["layers.0.w0"].astype(np.float64)
    N = 0.3 * W.std() * rng.standard_normal(W.shape)         # small mask: S itself is close
    reg = world["reg"]
    get = lambda t: world["store"].get(reg, t).reshape(t.shape2d)      # noqa: E731
    assert XS.pair_matches({"mask": N}, {"stored": W + N}, reg, get, 0.5, budget=10_000)
    assert not XS.pair_matches({"mask": N}, {"stored": W + N}, reg, get, 0.5, budget=10_000,
                               min_cos=0.45)
    assert X.distances(W + N, W)["scaled"] < 0.45                # and rule 1 catches S alone


def test_smooth_tables_never_count_as_runs():
    t = np.arange(4096, dtype=np.float64)
    assert XS.roughness(np.sin(t / 50.0)) < 0.1
    assert XS.roughness(np.random.default_rng(0).standard_normal(4096)) > 1.2


def test_smooth_windows_make_no_entry_keys_and_a_capped_pass_is_incomplete(world):
    t = np.arange(20_000, dtype=np.float64)
    assert XS.anchors(np.sin(t / 40.0), HP.k, HP.levels, 1, min_rough=HP.min_rough)[0].size == 0
    assert XS.anchors(np.sin(t / 40.0), HP.k, HP.levels, 1)[0].size > 0
    flat = _flat(world["ext"])
    d = world["tmp"] / "capped"
    _write_st(d / "weights.safetensors", {"blob": flat})
    r = X.screen_weights(d / "weights.safetensors", world["reg"], world["store"],
                         params=world["params"], harden=XS.HardenParams(max_seeds=5),
                         stream_index=world["idx"])
    assert r["stream"]["capped"] and r["unchecked_tensors"] >= 1
