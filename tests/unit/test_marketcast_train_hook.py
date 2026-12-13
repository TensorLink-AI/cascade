"""DEC-CA-0069 MarketCast recipe train hooks (``train.py``; gate off by
default): the static checks and refusals (intake, miner CLI, leg start), the
pickle-free job hand-off, the generator relay, the harvest checks, the
parent's leg with a stubbed child, and the LIVE sealed-child sandbox (fresh
namespaces, chroot, nobody, no network) with a torch-free stand-in child.

TORCH-FREE: nothing here imports torch. The GPU tests (the real child loop,
the six-hook recipe, golden no-hook equivalence) live in
``test_marketcast_train_hook_gpu.py`` and run on a GPU pod."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.pool import marketcast as P
from cascade.shared import sandbox_policy as SP
from cascade.shared.config.marketcast import MarketCastConfig, parse_marketcast
from cascade.shared.marketcast_recipe import (
    MarketCastRecipe,
    dataclass_from_json,
    dataclass_to_json,
    parse_marketcast_recipe,
    train_py_problem,
)
from cascade.trainer import train_hook as H

T0 = int(datetime(2025, 1, 1, tzinfo=UTC).timestamp())
DAY = 86400
MC = parse_marketcast({
    "suites": ["returns", "vol"], "assets": {"crypto": ["BTC", "ETH"]},
    "frequencies": {"returns": ["1m", "5m"], "vol": ["5m"]},
    "horizons": {"returns": ["1m", "5m"], "vol": ["5m"]}, "max_steps": 1000,
})


def _recipe(**over):
    r = {"target": "mkt:returns",
         "data": {"assets": {"crypto": ["BTC", "ETH"]}, "class_weights": {"crypto": 1.0},
                  "frequencies": ["1m", "5m"], "start": "2025-01-01", "end": "2025-01-02"},
         "context_length": 128, "horizon_mix": {"1m": 1.0, "5m": 1.0},
         "covariates": ["volume", "calendar"],
         "augmentations": [{"name": "jitter", "p": 0.5, "params": {"sigma": 0.01}}],
         "objective": {"suite_weights": {"returns": 1.0, "vol": 0.5}, "coverage_penalty": 0.1},
         "optimizer": {"lr": 1e-3, "schedule": "cosine", "warmup_fraction": 0.1, "steps": 6,
                       "batch": 4, "weight_decay": 0.0, "clip": 1.0, "ema_decay": 0.9},
         "trainable": {"scope": "lora", "lora_rank": 2}, "synthetic_fraction": 0.0}
    r.update(over)
    return r


# a generic example of the six hooks (never executed here)
SIX_HOOKS = '''
import copy, math
import numpy as np
import torch

def param_groups(model, info):
    return [{"params": [p for p in model.parameters()], "lr": 1e-4}]

def optimizer(groups, info):
    return torch.optim.AdamW(groups)

def mask(context, target, rng, info):
    return context, target

def loss(pred, target, context, info):
    return pred.float().mean()

def on_step(step, model, opt, info):
    pass

def on_end(model, info):
    pass
'''


def _cfg():
    from dataclasses import replace

    from cascade.shared.config import load_chain_config

    return replace(load_chain_config("chain.toml"), marketcast=MC)


# ── train.py static check ───────────────────────────────────────────────────


def test_train_py_problem_parses_never_executes():
    assert train_py_problem(SIX_HOOKS) == ""
    assert train_py_problem("def loss(p, t, c, i):\n    return p.sum()\n") == ""
    # module-level helpers / constants are fine
    assert train_py_problem("K = 3\ndef _h():\n    pass\ndef on_end(m, i):\n    pass\n") == ""
    assert "does not parse" in train_py_problem("def loss(:\n")
    assert "defines none" in train_py_problem("X = 1\ndef helper():\n    pass\n")
    assert "not UTF-8" in train_py_problem(b"\xff\xfe def loss(): pass")
    assert "bytes >" in train_py_problem("#" * (256 * 1024 + 1) + "\ndef loss(): pass\n")
    # nested names are not the module API
    assert "defines none" in train_py_problem("class K:\n    def loss(self):\n        pass\n")
    # never executed: a module body that would exit is only parsed
    assert train_py_problem("raise SystemExit(1)\ndef loss(p, t, c, i):\n    pass\n") == ""


def test_job_handoff_is_exact_and_pickle_free():
    rc = parse_marketcast_recipe(_recipe(), MC)
    assert dataclass_from_json(MarketCastRecipe, dataclass_to_json(rc)) == rc
    assert dataclass_from_json(MarketCastConfig, dataclass_to_json(MC)) == MC
    live = _cfg().marketcast
    assert dataclass_from_json(MarketCastConfig, dataclass_to_json(live)) == live


def test_gate_is_trainer_local_and_off_by_default():
    assert H.train_hook_enabled({}) is False
    assert H.train_hook_enabled({H.TRAIN_HOOK_ENV: "0"}) is False
    assert H.train_hook_enabled({H.TRAIN_HOOK_ENV: "1"}) is True


# ── the trainer intake (before anything is rented) ──────────────────────────


def _tree(tmp_path, train_py: str | None = SIX_HOOKS, recipe=None) -> Path:
    d = tmp_path / "tree"
    d.mkdir(exist_ok=True)
    (d / "marketcast.json").write_text(json.dumps(recipe or _recipe()))
    if train_py is not None:
        (d / "train.py").write_text(train_py)
    return d


def test_no_train_py_is_unchanged(tmp_path):
    from dataclasses import asdict

    from cascade.trainer.marketcast_runner import MktLegRecipe, read_mkt_recipe

    d = _tree(tmp_path, None)
    for allow in (None, False, True):
        r = read_mkt_recipe(d, _cfg(), target="mkt:returns", allow_train_hook=allow)
        assert type(r) is MktLegRecipe
        assert "train_hook_sha256" not in json.loads(r.to_json())
        assert "train_hook_sha256" not in asdict(r)


def test_gate_off_refuses_a_train_py(tmp_path, monkeypatch):
    from cascade.trainer.finetune import RecipeError
    from cascade.trainer.marketcast_runner import read_mkt_recipe

    d = _tree(tmp_path)
    monkeypatch.delenv(H.TRAIN_HOOK_ENV, raising=False)
    for allow in (None, False):
        with pytest.raises(RecipeError, match="train hooks are not enabled"):
            read_mkt_recipe(d, _cfg(), target="mkt:returns", allow_train_hook=allow)
    monkeypatch.setenv(H.TRAIN_HOOK_ENV, "1")
    r = read_mkt_recipe(d, _cfg(), target="mkt:returns")          # the env gate
    assert r.train_hook_sha256 == H.hook_sha256(d)


def test_gate_on_stamps_the_scanned_bytes(tmp_path):
    from cascade.trainer.marketcast_runner import read_mkt_recipe

    d = _tree(tmp_path)
    r = read_mkt_recipe(d, _cfg(), target="mkt:returns", allow_train_hook=True)
    assert type(r).__name__ == "MktHookLegRecipe"
    assert r.train_hook_sha256 == hashlib.sha256(SIX_HOOKS.encode()).hexdigest()
    assert json.loads(r.to_json())["train_hook_sha256"] == r.train_hook_sha256


@pytest.mark.parametrize("src,match", [
    ("def loss(:\n", "does not parse"),
    ("X = 1\n", "defines none"),
    ("import socket\n" + SIX_HOOKS, "blocked import socket"),
    ("import subprocess\n" + SIX_HOOKS, "blocked import subprocess"),
])
def test_off_spec_train_py_is_refused_at_intake(tmp_path, src, match):
    from cascade.trainer.finetune import RecipeError
    from cascade.trainer.marketcast_runner import read_mkt_recipe

    d = _tree(tmp_path, src)
    with pytest.raises(RecipeError, match=match):
        read_mkt_recipe(d, _cfg(), target="mkt:returns", allow_train_hook=True)


def test_symlinks_and_helper_imports_are_refused(tmp_path):
    from cascade.trainer.finetune import RecipeError
    from cascade.trainer.marketcast_runner import read_mkt_recipe

    d = _tree(tmp_path, None)
    (tmp_path / "elsewhere.py").write_text(SIX_HOOKS)
    (d / "train.py").symlink_to(tmp_path / "elsewhere.py")
    with pytest.raises(RecipeError, match="regular file"):
        read_mkt_recipe(d, _cfg(), target="mkt:returns", allow_train_hook=True)
    (d / "train.py").unlink()
    (d / "train.py").write_text(SIX_HOOKS)
    blocked = tuple(_cfg().static_guard.blocked)
    assert "requests" in blocked
    (d / "helper.py").write_text("import requests\n")
    with pytest.raises(RecipeError, match="helper.py"):
        read_mkt_recipe(d, _cfg(), target="mkt:returns", allow_train_hook=True)


def test_train_py_only_tree_is_embargo_scanned(tmp_path):
    from cascade.trainer.finetune import RecipeError
    from cascade.trainer.marketcast_runner import read_mkt_recipe

    d = _tree(tmp_path)
    seen = []

    def scan(tree, *, train_time):
        seen.append(tree)
        return {"result": "clean" if tree is not None else "no_generator"}

    r = read_mkt_recipe(d, _cfg(), target="mkt:returns", train_time=T0 + 40 * DAY,
                        embargo_scan=scan, allow_train_hook=True)
    assert seen == [d] and dict(r.embargo_scan)["result"] == "clean"

    def embedded(tree, *, train_time):
        return {"result": "embedded", "window_id": "w"}

    with pytest.raises(RecipeError, match="embargo_series_embedded"):
        read_mkt_recipe(d, _cfg(), target="mkt:returns", train_time=T0 + 40 * DAY,
                        embargo_scan=embedded, allow_train_hook=True)


def test_miner_check_validates_train_py_statically(tmp_path):
    from dataclasses import replace

    from cascade.miner.lane_c import recipe_error

    cfg = _cfg()
    cfg = replace(cfg, lane_c=replace(cfg.lane_c, targets=("mkt:returns",)),
                  marketcast=replace(MC, from_block=7200))
    d = _tree(tmp_path)
    assert recipe_error(cfg, d, "mkt:returns") is None
    (d / "train.py").write_text("X = 1\n")
    assert "defines none" in (recipe_error(cfg, d, "mkt:returns") or "")


def test_local_lane_c_test_refuses_a_train_py(tmp_path):
    from cascade.miner.lane_tests import test_lane_c as run_lane_c_test

    d = _tree(tmp_path)
    args = SimpleNamespace(repo_dir=d, target="mkt:returns")
    with pytest.raises((ValueError, ImportError)) as e:
        run_lane_c_test(args, _cfg())
    if isinstance(e.value, ValueError):
        assert "does not run train hooks" in str(e.value)


def test_leg_start_refuses_a_train_py_the_leg_would_ignore(tmp_path):
    from cascade.trainer.marketcast_leg import MktLegError
    from cascade.trainer.worker import _refuse_unused_train_py

    _refuse_unused_train_py(tmp_path, False)            # no train.py: fine
    (tmp_path / "train.py").write_text(SIX_HOOKS)
    with pytest.raises(MktLegError, match="refusing rather than ignoring"):
        _refuse_unused_train_py(tmp_path, False)
    _refuse_unused_train_py(tmp_path, True)             # a hook leg runs it


# ── embargo + digests ───────────────────────────────────────────────────────


def _snap(tmp_path, minutes=600, name="s"):
    rng = np.random.default_rng(1)
    c = 100.0 * np.exp(np.cumsum(rng.normal(0, 1e-3, minutes)))
    bars = {("crypto", "BTC"): {"open": c, "high": c, "low": c, "close": c,
                                "volume": np.ones(minutes)}}
    P.write_snapshot(tmp_path / name, t0=T0, minutes=minutes, bars=bars,
                     sources={"crypto": "hyperliquid"}, anchor_block=0, anchor_time=float(T0))
    return P.load_snapshot(tmp_path / name, verify_signature=False)


def test_snapshot_clip_assertion(tmp_path):
    snap = _snap(tmp_path)
    H.assert_snapshot_clipped(snap, T0 + 600 * 60)
    with pytest.raises(H.TrainHookInfraError, match=H.EMBARGO_MARKER):
        H.assert_snapshot_clipped(snap, T0 + 599 * 60)
    snap.meta["end"] = T0                       # even with a lying declared end
    with pytest.raises(H.TrainHookInfraError, match="bars/crypto/BTC"):
        H.assert_snapshot_clipped(snap, T0 + 300 * 60)


def test_sample_time_assertion():
    H.assert_times_before([T0, np.nan, T0 + 60], T0 + 60)     # NaN = synthetic
    with pytest.raises(H.TrainHookInfraError, match=H.EMBARGO_MARKER):
        H.assert_times_before([T0, T0 + 61], T0 + 60)


def test_sampler_times_lie_inside_the_training_span(tmp_path):
    from cascade.trainer.marketcast_leg import MktSampler, training_span

    snap = _snap(tmp_path, minutes=2880)
    rc = parse_marketcast_recipe(_recipe(covariates=[]), MC)
    s = MktSampler(rc, MC, snap, seed=3)
    s.track_times = True
    _t0, t1 = training_span(rc, T0 + 9 * DAY)
    for _ in range(5):
        b = s.batch(4)
        assert len(s.last_samples) == b.contexts.shape[0] == s.last_t_end.size
        assert (s.last_t_end <= T0 + 2880 * 60).all() and (s.last_t_end <= t1).all()
    s2 = MktSampler(rc, MC, snap, seed=3)
    s2.batch(4)
    assert s2.last_t_end is None                  # off by default: nothing recorded


def test_digests_bind_every_part():
    base = H.hook_data_digest("snap", T0, "sha", "in")
    assert len({base, H.hook_data_digest("snap2", T0, "sha", "in"),
                H.hook_data_digest("snap", T0 + 1, "sha", "in"),
                H.hook_data_digest("snap", T0, "sha2", "in"),
                H.hook_data_digest("snap", T0, "sha", "in2")}) == 5
    assert H.hooked_recipe_digest("r", "a") != H.hooked_recipe_digest("r", "b")
    assert H.hooked_recipe_digest("r", "a") != "r"


def test_relay_frames_roundtrip_and_bounds():
    a, b = np.arange(12.0).reshape(3, 4), np.array([1.0, np.nan, 3.0])
    blob = H.encode_series(a) + H.encode_series(b)
    pos = [0]

    def read_exact(n):
        if pos[0] + n > len(blob):
            raise EOFError
        pos[0] += n
        return blob[pos[0] - n:pos[0]]

    np.testing.assert_array_equal(H.decode_series(read_exact), a)
    np.testing.assert_array_equal(H.decode_series(read_exact), b)
    with pytest.raises(EOFError):
        H.decode_series(read_exact)
    with pytest.raises(ValueError):
        H.encode_series(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="magic"):
        H.decode_series(lambda n: b"XXXX" + bytes(n - 4))


# ── harvest: the child's weights, verified without torch ────────────────────


def _st(path: Path, tensors: dict, dtype: str = "F32") -> None:
    """A safetensors file written with numpy (the format, not the library)."""
    np_dt = {"F32": "<f4", "F64": "<f8", "F16": "<f2"}[dtype]
    hdr, blobs, off = {}, [], 0
    for k, v in tensors.items():
        b = np.ascontiguousarray(np.asarray(v, dtype=np_dt)).tobytes()
        hdr[k] = {"dtype": dtype, "shape": list(np.shape(v)), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blobs))


BASE_T = {"a.weight": np.ones((4, 3)), "b.bias": np.zeros(5)}


def _base(tmp_path) -> Path:
    d = tmp_path / "base"
    _st(d / "model.safetensors", BASE_T)
    (d / "config.json").write_text('{"arch": "toy"}')
    return d


def test_harvest_accepts_only_the_exact_base_structure(tmp_path):
    base = _base(tmp_path)
    good = tmp_path / "o" / "model.safetensors"
    _st(good, {k: v + 0.5 for k, v in BASE_T.items()})
    assert H.harvest_problem(good, base) == ""
    extra = tmp_path / "x" / "model.safetensors"
    _st(extra, {**BASE_T, "aux.weight": np.ones(2)})
    assert "not the base architecture" in H.harvest_problem(extra, base)
    shape = tmp_path / "s" / "model.safetensors"
    _st(shape, {"a.weight": np.ones((3, 4)), "b.bias": np.zeros(5)})
    assert "not the base architecture" in H.harvest_problem(shape, base)
    f64 = tmp_path / "d" / "model.safetensors"
    _st(f64, BASE_T, dtype="F64")
    assert "not the base architecture" in H.harvest_problem(f64, base)
    nan = tmp_path / "n" / "model.safetensors"
    _st(nan, {"a.weight": np.full((4, 3), np.nan), "b.bias": np.zeros(5)})
    assert "not finite" in H.harvest_problem(nan, base)
    assert "no model.safetensors" in H.harvest_problem(tmp_path / "missing.st", base)
    junk = tmp_path / "j" / "model.safetensors"
    junk.parent.mkdir()
    junk.write_bytes(b"\x00" * 64)
    assert H.harvest_problem(junk, base) != ""
    big = tmp_path / "b" / "model.safetensors"
    _st(big, {**BASE_T, "pad": np.zeros(4096)})
    assert "larger than twice" in H.harvest_problem(big, base) or \
        "not the base architecture" in H.harvest_problem(big, base)


def test_summary_is_validated():
    ok = {"steps": 3, "final_loss": 0.5, "seconds": 1.0, "synthetic_samples": 0,
          "real_samples": 12, "input_digest": "a" * 64}
    assert H.validate_summary(ok)["steps"] == 3
    for bad in ({}, {**ok, "steps": "x"}, {**ok, "input_digest": "zz"}, {**ok, "steps": -1}):
        with pytest.raises(H.TrainHookMinerError, match="no valid summary"):
            H.validate_summary(bad)


def test_read_child_json_is_bounded(tmp_path):
    p = tmp_path / "e.json"
    p.write_text(json.dumps({"stage": "loss"}))
    assert H.read_child_json(p) == {"stage": "loss"}
    p.write_text("x" * (H.SUMMARY_MAX_BYTES + 1))
    assert H.read_child_json(p) == {}
    p.write_text("[1]")
    assert H.read_child_json(p) == {}


# ── the sandbox spec + policy (no launch) ───────────────────────────────────


def test_child_env_is_the_allowlist(monkeypatch):
    for k in ("HF_TOKEN", "HIPPIUS_S3_SECRET_KEY", "WANDB_API_KEY", "BT_WALLET_PASSWORD",
              "AWS_SECRET_ACCESS_KEY", "SSH_AUTH_SOCK", "LIUM_API_KEY"):
        monkeypatch.setenv(k, "secret-value")
    for gpu in (False, True):
        env = H.child_env(gpu=gpu)
        assert "secret-value" not in json.dumps(env)
        assert env["HOME"] == "/tmp" and "PYTHONPATH" not in env
    assert H.child_env(gpu=False)["CUDA_VISIBLE_DEVICES"] == ""


def test_child_spec_binds(tmp_path):
    spec = H.child_spec(root=tmp_path / "r", job=tmp_path / "j", snap=tmp_path / "s",
                        out=tmp_path / "o", limits=H.ChildLimits(), env={"PATH": "/bin"},
                        exec_argv=["/bin/true"], gpu=False, status_fd=9, canaries=["/root/.ssh"])
    binds = {d: (s, ro) for s, d, ro in spec["binds"]}
    assert binds["/job"] == (str(tmp_path / "j"), True)
    assert binds["/snap"] == (str(tmp_path / "s"), True)
    assert binds["/out"] == (str(tmp_path / "o"), False)
    assert all(ro for d, (_s, ro) in binds.items() if d != "/out")
    assert H.cascade_package_dir() in binds and "/sys" not in binds
    assert H.cascade_root() not in binds
    assert not any(d.startswith("/dev/nvidia") for d in spec["devices"])
    assert spec["uid"] == H.NOBODY and spec["limits"]["mem_mb"] == 0
    gspec = H.child_spec(root=tmp_path / "r", job=tmp_path / "j", snap=tmp_path / "s",
                         out=tmp_path / "o", limits=H.ChildLimits(), env={}, exec_argv=["x"],
                         gpu=True, status_fd=9, canaries=[])
    assert "/sys" in {d for _s, d, _ro in gspec["binds"]}


def test_limits_scale_with_the_leg():
    a, b = H.ChildLimits.for_leg(600), H.ChildLimits.for_leg(7200)
    assert b.wall_seconds > a.wall_seconds >= 600 and b.cpu_seconds > a.cpu_seconds
    assert a.mem_mb == 0 and a.scope_mb >= 1024


def test_isolation_problem_fails_closed():
    assert "not root" in H.isolation_problem(euid=1000)
    assert "unshare" in H.isolation_problem(euid=0, unshare="")
    assert "unavailable" in H.isolation_problem(euid=0, unshare="/usr/bin/unshare",
                                                probe=lambda argv: False)
    assert H.isolation_problem(euid=0, unshare="/usr/bin/unshare", probe=lambda argv: True) == ""


def test_launcher_refuses_without_namespaces_or_with_secrets(tmp_path):
    kw = {"job": tmp_path, "snap": tmp_path, "out": tmp_path, "work": tmp_path,
          "limits": H.ChildLimits(), "gpu": False}
    with pytest.raises(H.TrainHookInfraError, match=H.ISOLATION_MARKER):
        H.launch_child(**kw, _isolation=lambda: "network / mount / pid namespaces unavailable")
    SP.mark_holds_secrets("the trainer wallet")
    try:
        with pytest.raises(SP.SandboxPolicyError, match="trainer wallet"):
            H.launch_child(**kw, _isolation=lambda: "")
    finally:
        SP.clear_holds_secrets()
    with pytest.raises(SP.SandboxPolicyError, match="in-process"):
        SP.require_train_hook_sandbox("t", in_process=True)


def test_the_parent_never_imports_train_py():
    """The worker / trainer / parent modules never import the miner's
    module; only the sealed child does."""
    root = Path(H.__file__).parent
    for name in ("train_hook.py", "worker.py", "marketcast_runner.py", "marketcast_leg.py"):
        src = (root / name).read_text(encoding="utf-8")
        assert "spec_from_file_location" not in src, name
    assert "spec_from_file_location" in (root / "mkt_child.py").read_text(encoding="utf-8")


# ── the parent's leg with a stubbed child ───────────────────────────────────


def _fake_launch(base: Path, *, weights=None, raises=None, seen=None):
    def launch(*, job, snap, out, work, limits, gpu, synthetic=None):
        if seen is not None:
            seen.update(job=job, snap=snap, out=out, gpu=gpu, synthetic=synthetic,
                        jobj=json.loads((job / "job.json").read_text()))
        if raises is not None:
            raise raises
        _st(out / "model.safetensors", weights if weights is not None else
            {k: v + 1.0 for k, v in BASE_T.items()})
        return H.validate_summary({"steps": 6, "final_loss": 0.25, "seconds": 2.0,
                                   "synthetic_samples": 0, "real_samples": 24,
                                   "input_digest": "b" * 64})
    return launch


def test_run_hook_leg_stages_verifies_and_exports(tmp_path):
    from cascade.eval import timestral_adapter as TA
    from cascade.trainer.marketcast_leg import recipe_digest

    base = _base(tmp_path)
    tree = _tree(tmp_path)
    snap = _snap(tmp_path, minutes=2880)
    rc = parse_marketcast_recipe(_recipe(), MC)
    sha = H.hook_sha256(tree)
    seen: dict = {}
    res = H.run_hook_leg(recipe=rc, recipe_json=_recipe(), mc=MC, base_dir=base, train_snap=snap,
                         snap_dir=tmp_path / "s", tree=tree, hook_sha=sha,
                         cutoff=T0 + 2880 * 60, out_dir=tmp_path / "ckpt", seed=7,
                         max_seconds=60, work=tmp_path / "w", meta_extra={"hotkey": "hk-test"},
                         device="cpu", launch=_fake_launch(base, seen=seen))
    # the child's job: exact recipe / table, the tree, read-only
    assert dataclass_from_json(MarketCastRecipe, seen["jobj"]["recipe"]) == rc
    assert dataclass_from_json(MarketCastConfig, seen["jobj"]["mc"]) == MC
    assert (seen["job"] / "tree" / "train.py").read_text() == SIX_HOOKS
    assert (seen["job"] / "base" / "model.safetensors").is_file()
    assert oct(os.stat(seen["job"] / "job.json").st_mode & 0o777) == "0o444"
    # the parent's export: verified weights + base config + parent meta
    ck = tmp_path / "ckpt"
    assert res["checkpoint_sha256"] == TA.sha256_file(ck / "model.safetensors")
    assert (ck / "config.json").read_text() == '{"arch": "toy"}'
    meta = TA.read_meta(ck)
    assert meta["train_hook"]["train_py_sha256"] == sha and meta["hotkey"] == "hk-test"
    assert res["data_digest"] == meta["data_digest"] == H.hook_data_digest(
        snap.digest, T0 + 2880 * 60, sha, "b" * 64)
    assert res["recipe_digest"] == H.hooked_recipe_digest(recipe_digest(rc), sha)
    from cascade.shared.marketcast_recipe import meta_problem

    assert meta_problem(meta, MC) == ""          # the additive block passes the meta rule


@pytest.mark.parametrize("weights,match", [
    ({**BASE_T, "extra.buf": np.ones(1)}, "not the base architecture"),
    ({"a.weight": np.full((4, 3), np.inf), "b.bias": np.zeros(5)}, "not finite"),
])
def test_run_hook_leg_refuses_a_bad_export_as_the_miners(tmp_path, weights, match):
    base = _base(tmp_path)
    tree = _tree(tmp_path)
    snap = _snap(tmp_path, minutes=2880)
    with pytest.raises(H.TrainHookMinerError, match=match):
        H.run_hook_leg(recipe=parse_marketcast_recipe(_recipe(), MC), recipe_json=_recipe(),
                       mc=MC, base_dir=base, train_snap=snap, snap_dir=tmp_path / "s", tree=tree,
                       hook_sha=H.hook_sha256(tree), cutoff=T0 + 2880 * 60,
                       out_dir=tmp_path / "ckpt", seed=7, max_seconds=60, work=tmp_path / "w",
                       device="cpu", launch=_fake_launch(base, weights=weights))
    assert not (tmp_path / "ckpt" / "model.safetensors").exists()


def test_run_hook_leg_refuses_unscanned_bytes_and_unclipped_data(tmp_path):
    base = _base(tmp_path)
    tree = _tree(tmp_path)
    snap = _snap(tmp_path, minutes=2880)
    kw = {"recipe": parse_marketcast_recipe(_recipe(), MC), "recipe_json": _recipe(), "mc": MC,
          "base_dir": base, "train_snap": snap, "snap_dir": tmp_path / "s", "tree": tree,
          "out_dir": tmp_path / "ckpt", "seed": 7, "max_seconds": 60, "work": tmp_path / "w",
          "device": "cpu", "launch": _fake_launch(base)}
    with pytest.raises(H.TrainHookInfraError, match="scanned"):
        H.run_hook_leg(**kw, hook_sha="0" * 64, cutoff=T0 + 2880 * 60)
    with pytest.raises(H.TrainHookInfraError, match=H.EMBARGO_MARKER):
        H.run_hook_leg(**kw, hook_sha=H.hook_sha256(tree), cutoff=T0 + 100 * 60)


def _worker_args(tmp_path, train_time, **wrap_extra):
    return SimpleNamespace(local_only=True, warm_start_ref=MC.base_ref,
                           recipe_json=json.dumps({"marketcast": _recipe(),
                                                   "has_generator": False,
                                                   "train_time": train_time, **wrap_extra}),
                           work_root=tmp_path / "w", hotkey="hk-test", uid=4, block=123,
                           base_seed=9, gen_ref="m/r@sha256:" + "a" * 64)


def _post(url, body):
    if body["type"] == "fundingHistory":
        return []
    s, e = body["req"]["startTime"], body["req"]["endTime"]
    rng = np.random.default_rng(abs(hash(body["req"]["coin"])) % 1000)
    n = min(3000, (e - s) // 60000 + 1)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, n)))
    return [{"t": s + 60000 * i, "o": str(x), "h": str(x * 1.001), "l": str(x * 0.999),
             "c": str(x), "v": "1.5"} for i, x in enumerate(c)
            if s + 60000 * i < (T0 + 3000 * 60) * 1000]


@pytest.mark.parametrize("outcome,rc", [("ok", 0), ("miner", 3), ("infra", 1)])
def test_worker_hook_leg_fault_split(tmp_path, capsys, outcome, rc):
    from dataclasses import replace

    from cascade.shared.config import load_chain_config
    from cascade.trainer import worker as W

    cfg = replace(load_chain_config("chain.toml"), marketcast=replace(MC, from_block=7200))
    base = _base(tmp_path)
    src = _tree(tmp_path)
    sha = H.hook_sha256(src)
    args = _worker_args(tmp_path, float(T0 + 40 * DAY), train_hook_sha256=sha)
    log = SimpleNamespace(error=lambda *a, **k: None, info=lambda *a, **k: None,
                          warning=lambda *a, **k: None, exception=lambda *a, **k: None)
    raises = {"ok": None, "miner": H.TrainHookMinerError("train.py failed in loss: boom"),
              "infra": H.TrainHookInfraError(f"{H.ISOLATION_MARKER}: x")}[outcome]
    seen: dict = {}

    def tree_fn(d):
        import shutil

        shutil.copytree(src, d)

    got = W.run_mkt_worker(args, cfg, log, post=_post, get=lambda u: [],
                           base_loader=lambda: (None, base), hook_tree_fn=tree_fn,
                           hook_launch=_fake_launch(base, raises=raises, seen=seen))
    assert got == rc
    if outcome == "ok":
        out = capsys.readouterr().out
        receipt = json.loads(out.split(W.RECEIPT_SENTINEL, 1)[1])
        assert receipt["marketcast"]["data_digest"] == receipt["corpus_digest"]
        assert seen["snap"] == Path(args.work_root) / "_mkt_train"


def test_worker_refuses_a_tampered_tree_at_leg_start(tmp_path):
    from dataclasses import replace

    from cascade.shared.config import load_chain_config
    from cascade.trainer import worker as W

    cfg = replace(load_chain_config("chain.toml"), marketcast=replace(MC, from_block=7200))
    base = _base(tmp_path)
    src = _tree(tmp_path, "X = 1\n")             # off-spec bytes: no hook defined
    args = _worker_args(tmp_path, float(T0 + 40 * DAY), train_hook_sha256=H.hook_sha256(src))
    log = SimpleNamespace(error=lambda *a, **k: None, info=lambda *a, **k: None,
                          warning=lambda *a, **k: None, exception=lambda *a, **k: None)

    def tree_fn(d):
        import shutil

        shutil.copytree(src, d)

    assert W.run_mkt_worker(args, cfg, log, post=_post, get=lambda u: [],
                            base_loader=lambda: (None, base), hook_tree_fn=tree_fn,
                            hook_launch=_fake_launch(base)) == 3


# ── LIVE: the sealed child's sandbox (root + namespaces; torch-free) ────────


live = pytest.mark.skipif(H.isolation_problem() != "",
                          reason="needs root + network/mount/pid namespaces")

# a torch-free stand-in for cascade.trainer.mkt_child: checks the sandbox
# from the inside, reports READY like the real child, relays, writes outputs
PROBE = r'''
import json, os, resource, socket, sys
sfd, rfd = int(sys.argv[1]), int(sys.argv[2])
mode = sys.argv[3]
bad = []
if os.getuid() != 65534: bad.append("uid")
try:
    socket.create_connection(("1.1.1.1", 443), timeout=3); bad.append("net")
except OSError:
    pass
for p in json.loads(sys.argv[4]):
    if os.path.lexists(p): bad.append("canary:" + p)
for k in ("HF_TOKEN", "HIPPIUS_S3_SECRET_KEY"):
    if k in os.environ: bad.append("env:" + k)
try:
    open("/job/x", "w"); bad.append("job-writable")
except OSError:
    pass
try:
    open("/snap/x", "w"); bad.append("snap-writable")
except OSError:
    pass
if not os.path.isfile("/job/job.json"): bad.append("no-job")
if not os.path.isdir("/snap"): bad.append("no-snap")
if resource.getrlimit(resource.RLIMIT_CORE)[1] != 0: bad.append("core")
if any(n.startswith("nvidia") for n in os.listdir("/dev")): bad.append("gpu-dev")
if mode == "setup-fail":
    os.write(sfd, b"FAIL cuda missing\n"); sys.exit(97)
os.write(sfd, b"READY\n"); os.close(sfd)
n = 0
if rfd >= 0:
    f = os.fdopen(rfd, "rb")
    while True:
        h = f.read(8)
        if len(h) < 8: break
        nd = int.from_bytes(h[4:], "little")
        shape = [int.from_bytes(f.read(8), "little") for _ in range(nd)]
        k = 1
        for s in shape: k *= s
        f.read(8 * k); n += 1
        if n >= 5: break
if mode == "miner-fail":
    json.dump({"stage": "on_step", "error": "ValueError: boom"}, open("/out/error.json", "w"))
    sys.exit(3)
if mode == "hang":
    import time; time.sleep(600)
json.dump({"steps": n, "final_loss": float(len(bad)), "seconds": 0.0, "synthetic_samples": n,
           "real_samples": 0, "input_digest": "c" * 64, "bad": bad},
          open("/out/summary.json", "w"))
'''


def _live_dirs(tmp_path):
    job, snap, out = tmp_path / "job", tmp_path / "snapd", tmp_path / "out"
    job.mkdir()
    (job / "job.json").write_text("{}")
    os.chmod(job / "job.json", 0o444)
    os.chmod(job, 0o555)
    snap.mkdir()
    out.mkdir(mode=0o700)
    os.chown(out, H.NOBODY, H.NOBODY)
    work = tmp_path / "work"
    work.mkdir()
    return job, snap, out, work


def _launch(tmp_path, mode, *, synthetic=None, limits=None):
    job, snap, out, work = _live_dirs(tmp_path)
    canary = tmp_path / "canary_secret"
    canary.write_text("secret")
    canaries = [*H.default_canaries(work), str(canary)]

    def _exec(sfd, rfd):
        return [sys.executable, "-I", "-c", PROBE, str(sfd), str(rfd), mode,
                json.dumps(canaries)]

    return H.launch_child(job=job, snap=snap, out=out, work=work,
                          limits=limits or H.ChildLimits(cpu_seconds=120, boot_seconds=60,
                                                         wall_seconds=60),
                          gpu=False, synthetic=synthetic, canaries=canaries, _exec=_exec), out


@live
def test_live_child_isolation_holds(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-value")
    summary, out = _launch(tmp_path, "ok")
    bad = json.loads((out / "summary.json").read_text())["bad"]
    assert bad == [] and summary["final_loss"] == 0.0


@live
def test_live_relay_streams_generator_series(tmp_path):
    series = iter([np.arange(10.0) + i for i in range(10**6)])
    summary, _ = _launch(tmp_path, "ok", synthetic=series)
    assert summary["steps"] == 5


@live
def test_live_fault_split(tmp_path):
    for d in ("a", "b", "c"):
        (tmp_path / d).mkdir()
    with pytest.raises(H.TrainHookInfraError, match="child setup: FAIL cuda missing"):
        _launch(tmp_path / "a", "setup-fail")
    with pytest.raises(H.TrainHookMinerError, match="failed in on_step: ValueError: boom"):
        _launch(tmp_path / "b", "miner-fail")
    with pytest.raises(H.TrainHookMinerError, match="wall clock"):
        _launch(tmp_path / "c", "hang",
                limits=H.ChildLimits(cpu_seconds=60, boot_seconds=60, wall_seconds=3))



@live
def test_live_child_boots_from_a_relative_work_root(tmp_path, monkeypatch):
    """2026-12-13 06:57: the worker's default ``--work-root ./_train_work``
    made job / snap / out relative; the boot (cwd = the private stage dir)
    skipped their binds and refused "/job/job.json is not visible"."""
    monkeypatch.chdir(tmp_path)
    rel = Path("_train_work")
    rel.mkdir()
    summary, out = _launch(rel, "ok")
    assert json.loads((out / "summary.json").read_text())["bad"] == []


def test_child_spec_binds_job_snap_out_by_absolute_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = H.child_spec(root=tmp_path / "r", job=Path("w/job"), snap=Path("w/snap"),
                        out=Path("w/out"), limits=H.ChildLimits(), env={"PATH": "/bin"},
                        exec_argv=["/bin/true"], gpu=False, status_fd=9, canaries=[])
    got = {d: s for s, d, _ro in spec["binds"] if d in ("/job", "/snap", "/out")}
    assert got == {"/job": str(tmp_path / "w/job"), "/snap": str(tmp_path / "w/snap"),
                   "/out": str(tmp_path / "w/out")}
    assert sorted(spec["required"]) == sorted(got.values())


def test_boot_refuses_a_missing_required_bind(tmp_path):
    from cascade.trainer import train_hook_boot as B

    spec = {"root": str(tmp_path / "r"), "binds": [[str(tmp_path / "nope"), "/job", True]],
            "required": [str(tmp_path / "nope")], "devices": [], "tmp_mb": 1}
    calls = []
    B_mount = B._mount
    try:
        B._mount = lambda *a, **k: calls.append(a)
        with pytest.raises(RuntimeError, match="does not exist"):
            B.build_root(spec)
    finally:
        B._mount = B_mount


def test_sandbox_root_never_lands_on_fuse():
    assert H.fs_type("/proc") == "proc"
    d = H.root_parent()
    assert d in ("/run", "/tmp", "/var/tmp") and not H.fs_type(d).startswith("fuse")


def test_child_spec_hides_a_work_dir_nested_in_the_code_root(tmp_path):
    """Pod layout (2026-12-13, the first live hook leg): the image workdir
    holds both the ``cascade`` package and the parent's ``_train_work``. No
    bind may expose the work dir (or anything else under the code root but
    the package and the interpreter) inside the sandbox."""
    root = Path(H.cascade_root())
    work = root / "_train_work" / "_hook_leg_wk_x"
    spec = H.child_spec(root=tmp_path / "r", job=tmp_path / "j", snap=tmp_path / "s",
                        out=tmp_path / "o", limits=H.ChildLimits(), env={"PATH": "/bin"},
                        exec_argv=["/bin/true"], gpu=True, status_fd=9,
                        canaries=H.default_canaries(work))
    for _src, dst, _ro in spec["binds"]:
        d = dst.rstrip("/") or "/"
        assert not (str(work) == d or str(work).startswith(d + "/")), dst
    assert str(work.resolve()) in spec["canaries"]
