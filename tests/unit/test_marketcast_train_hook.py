"""The optional MarketCast miner train hook (``train.py``, local-only, off by
default): the recipe gate, the embargo scan of a train.py-only tree, the
sandbox (fail-closed, scrubbed env, rlimits, no network, no files), the
embargo clip assertions and the data digest. TORCH-FREE: nothing here imports
torch (the torch-backed loop tests live in
``test_marketcast_train_hook_torch.py``, run on a GPU pod)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from cascade.pool import marketcast as P
from cascade.shared import sandbox_policy as SP
from cascade.shared.config.marketcast import parse_marketcast
from cascade.shared.marketcast_recipe import parse_marketcast_recipe, recipe_fields
from cascade.trainer import train_hook as H
from cascade.trainer.train_hook_child import FrameError, decode_frame, encode_frame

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


HOOK = {"version": 1}


# ── recipe parse: off = identical; gate; unknown keys ───────────────────────


def test_hook_absent_parses_and_digests_identically():
    from cascade.trainer.marketcast_leg import recipe_digest

    a = parse_marketcast_recipe(_recipe(), MC)
    b = parse_marketcast_recipe(_recipe(), MC, allow_train_hook=True)
    assert a == b and a.train_hook == 0
    assert "train_hook" not in recipe_fields(a)
    assert recipe_digest(a) == recipe_digest(b)
    # the pinned pre-hook digest of this recipe (asdict without the field)
    import hashlib
    from dataclasses import asdict

    d = asdict(a)
    d.pop("train_hook")
    d.pop("synthetic_channels")
    d.pop("eval_context")
    assert recipe_digest(a) == hashlib.sha256(
        json.dumps(d, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_gate_off_refuses_the_key_exactly_as_an_unknown_key():
    with pytest.raises(ValueError, match="unknown keys") as gate_off:
        parse_marketcast_recipe(_recipe(train_hook=HOOK), MC)
    with pytest.raises(ValueError, match="unknown keys") as other:
        parse_marketcast_recipe(_recipe(bogus=1), MC)
    # the allowed list in the message is the pre-hook one
    assert "train_hook'" not in str(gate_off.value).split("allowed")[1]
    assert str(gate_off.value).split("allowed")[1] == str(other.value).split("allowed")[1]


def test_gate_on_admits_a_valid_hook_only():
    from cascade.trainer.marketcast_leg import recipe_digest

    rc = parse_marketcast_recipe(_recipe(train_hook=HOOK), MC, allow_train_hook=True,
                                 has_train_hook=True)
    assert rc.train_hook == 1 and recipe_fields(rc)["train_hook"] == 1
    assert recipe_digest(rc) != recipe_digest(parse_marketcast_recipe(_recipe(), MC))
    with pytest.raises(ValueError, match=r"needs a train\.py"):
        parse_marketcast_recipe(_recipe(train_hook=HOOK), MC, allow_train_hook=True)
    for bad in ({"version": 2}, {"version": True}, {}, {"version": 1, "x": 1}, 1, "yes"):
        with pytest.raises(ValueError):
            parse_marketcast_recipe(_recipe(train_hook=bad), MC, allow_train_hook=True,
                                    has_train_hook=True)


def test_gate_is_trainer_local_and_off_by_default():
    assert H.train_hook_enabled({}) is False
    assert H.train_hook_enabled({H.TRAIN_HOOK_ENV: "0"}) is False
    assert H.train_hook_enabled({H.TRAIN_HOOK_ENV: "1"}) is True


def test_leg_recipe_json_unchanged_without_a_hook():
    from dataclasses import asdict, fields

    from cascade.trainer.marketcast_runner import MktHookLegRecipe, MktLegRecipe

    r = MktLegRecipe(target="mkt:returns", payload=json.dumps(_recipe()), has_generator=False)
    assert "train_hook_sha256" not in json.loads(r.to_json())
    # the driver's finished-leg state stores asdict(recipe): no new key without a hook
    assert "train_hook_sha256" not in asdict(r)
    assert "train_hook_sha256" not in {f.name for f in fields(MktLegRecipe)}
    r2 = MktHookLegRecipe(target="mkt:returns", payload=json.dumps(_recipe()),
                          has_generator=False, train_hook_sha256="ab" * 32)
    assert json.loads(r2.to_json())["train_hook_sha256"] == "ab" * 32


# ── the trainer read: scan gap closed, gate, static check ───────────────────


def _cfg():
    from dataclasses import replace

    from cascade.shared.config import load_chain_config

    return replace(load_chain_config("chain.toml"), marketcast=MC)


SAFE_HOOK = "import numpy as np\n\ndef loss_and_grad(pred, target, context, info):\n" \
            "    return float(np.mean(pred)), np.full(pred.shape, 1.0 / pred.size)\n"


def test_train_py_only_tree_is_embargo_scanned(tmp_path):
    from cascade.trainer.marketcast_runner import read_mkt_recipe

    d = tmp_path / "tree"
    d.mkdir()
    (d / "marketcast.json").write_text(json.dumps(_recipe()))
    seen = []

    def scan(tree, *, train_time):
        seen.append(tree)
        return {"result": "clean" if tree is not None else "no_generator"}

    r = read_mkt_recipe(d, _cfg(), target="mkt:returns", train_time=T0 + 9 * DAY,
                        embargo_scan=scan, allow_train_hook=False)
    assert seen == [None] and dict(r.embargo_scan)["result"] == "no_generator"
    (d / "marketcast.json").write_text(json.dumps(_recipe(train_hook=HOOK)))
    (d / "train.py").write_text(SAFE_HOOK)
    r = read_mkt_recipe(d, _cfg(), target="mkt:returns", train_time=T0 + 9 * DAY,
                        embargo_scan=scan, allow_train_hook=True)
    # scanned although it ships no generator; the receipt value is an existing one
    assert seen[-1] == d and dict(r.embargo_scan)["result"] == "clean"
    assert type(r).__name__ == "MktHookLegRecipe"

    def embedded(tree, *, train_time):
        return {"result": "embedded", "window_id": "w"}

    from cascade.trainer.finetune import RecipeError
    with pytest.raises(RecipeError, match="embargo_series_embedded"):
        read_mkt_recipe(d, _cfg(), target="mkt:returns", train_time=T0 + 9 * DAY,
                        embargo_scan=embedded, allow_train_hook=True)


def test_read_recipe_gate_and_static_check(tmp_path):
    from cascade.trainer.finetune import RecipeError
    from cascade.trainer.marketcast_runner import read_mkt_recipe

    d = tmp_path / "tree"
    d.mkdir()
    (d / "marketcast.json").write_text(json.dumps(_recipe(train_hook=HOOK)))
    (d / "train.py").write_text(SAFE_HOOK)
    with pytest.raises(RecipeError, match="train hooks are not enabled"):
        read_mkt_recipe(d, _cfg(), target="mkt:returns", allow_train_hook=False)
    r = read_mkt_recipe(d, _cfg(), target="mkt:returns", allow_train_hook=True)
    assert type(r).__name__ == "MktHookLegRecipe" and r.train_hook_sha256 == H.hook_sha256(d)
    assert json.loads(r.to_json())["train_hook_sha256"] == r.train_hook_sha256
    (d / "train.py").write_text("import socket\n" + SAFE_HOOK)
    with pytest.raises(RecipeError, match="blocked import socket"):
        read_mkt_recipe(d, _cfg(), target="mkt:returns", allow_train_hook=True)
    (d / "train.py").write_text(SAFE_HOOK)
    (d / "helper.py").write_text("import subprocess\n")
    with pytest.raises(RecipeError, match="helper.py"):
        read_mkt_recipe(d, _cfg(), target="mkt:returns", allow_train_hook=True)


# ── off-spec train.py: refused, never silently ignored (owner 2026-12-12) ───


def test_parse_refuses_train_py_without_the_key_or_with_the_gate_off():
    with pytest.raises(ValueError, match="train.py present but marketcast.json has no "
                                         "train_hook key"):
        parse_marketcast_recipe(_recipe(), MC, allow_train_hook=True, has_train_hook=True)
    for rec in (_recipe(), _recipe(train_hook=HOOK)):
        with pytest.raises(ValueError, match="train hooks are not enabled"):
            parse_marketcast_recipe(rec, MC, has_train_hook=True)
    # no train.py: unchanged
    assert parse_marketcast_recipe(_recipe(), MC).train_hook == 0


@pytest.mark.parametrize("name", ["param_groups", "optimizer", "mask", "on_step", "on_end"])
def test_unsupported_hook_names_are_refused_statically(name):
    from cascade.shared.marketcast_recipe import train_py_problem

    why = train_py_problem(SAFE_HOOK + f"\ndef {name}(*a):\n    raise SystemExit\n")
    assert name in why and "loss_and_grad" in why and "transform" in why
    # a module-level binding counts too; the check never executes the source
    assert name in train_py_problem(SAFE_HOOK + f"\n{name} = lambda *a: None\n")
    assert train_py_problem(SAFE_HOOK) == ""
    assert train_py_problem(SAFE_HOOK + "\ndef transform(c, t, i):\n    return c, t\n") == ""
    # nested / method names are not the module API
    assert train_py_problem(SAFE_HOOK + "\nclass K:\n    def optimizer(self): pass\n") == ""
    assert "does not parse" in train_py_problem("def loss(:\n")


def test_read_recipe_refuses_off_spec_train_py_before_any_rental(tmp_path):
    from cascade.trainer.finetune import RecipeError
    from cascade.trainer.marketcast_runner import read_mkt_recipe

    d = tmp_path / "tree"
    d.mkdir()
    (d / "marketcast.json").write_text(json.dumps(_recipe()))
    (d / "train.py").write_text(SAFE_HOOK)
    with pytest.raises(RecipeError, match="no train_hook key"):
        read_mkt_recipe(d, _cfg(), target="mkt:returns", allow_train_hook=True)
    with pytest.raises(RecipeError, match="train hooks are not enabled"):
        read_mkt_recipe(d, _cfg(), target="mkt:returns", allow_train_hook=False)
    (d / "marketcast.json").write_text(json.dumps(_recipe(train_hook=HOOK)))
    (d / "train.py").write_text(SAFE_HOOK + "\ndef on_step(step, model, opt, info):\n    pass\n")
    with pytest.raises(RecipeError, match=r"unsupported hook\(s\) \['on_step'\]"):
        read_mkt_recipe(d, _cfg(), target="mkt:returns", allow_train_hook=True)
    (d / "train.py").unlink()
    (d / "train.py").symlink_to(tmp_path / "elsewhere.py")
    with pytest.raises(RecipeError, match="symlink"):
        read_mkt_recipe(d, _cfg(), target="mkt:returns", allow_train_hook=True)


def test_miner_check_validates_the_hook_spec(tmp_path):
    from cascade.miner.lane_c import recipe_error

    cfg = _cfg()
    targets = tuple(getattr(getattr(cfg, "lane_c", None), "targets", ()) or ())
    if "mkt:returns" not in targets:
        pytest.skip("chain.toml has no mkt:returns lane-C target")
    d = tmp_path / "tree"
    d.mkdir()
    (d / "marketcast.json").write_text(json.dumps(_recipe()))
    (d / "train.py").write_text(SAFE_HOOK)
    assert "no train_hook key" in (recipe_error(cfg, d, "mkt:returns") or "")
    (d / "train.py").write_text(SAFE_HOOK + "\ndef mask(c, t, rng, info):\n    return c, t\n")
    (d / "marketcast.json").write_text(json.dumps(_recipe(train_hook=HOOK)))
    assert "unsupported hook" in (recipe_error(cfg, d, "mkt:returns") or "")


def test_leg_start_refuses_a_train_py_the_leg_would_ignore(tmp_path):
    from cascade.trainer.marketcast_leg import MktLegError
    from cascade.trainer.worker import _refuse_unused_train_py

    rc = parse_marketcast_recipe(_recipe(), MC)
    _refuse_unused_train_py(tmp_path, rc)            # no train.py: fine
    (tmp_path / "train.py").write_text(SAFE_HOOK)
    with pytest.raises(MktLegError, match="refusing rather than ignoring"):
        _refuse_unused_train_py(tmp_path, rc)
    hooked = parse_marketcast_recipe(_recipe(train_hook=HOOK), MC, allow_train_hook=True,
                                     has_train_hook=True)
    _refuse_unused_train_py(tmp_path, hooked)        # the hook leg runs it


# ── sandbox policy + fail-closed launcher ───────────────────────────────────


def test_policy_never_in_process_never_with_secrets(tmp_path):
    with pytest.raises(SP.SandboxPolicyError, match="in-process"):
        SP.require_train_hook_sandbox("t", in_process=True)
    SP.require_train_hook_sandbox("t")
    SP.mark_holds_secrets("the trainer wallet")
    try:
        with pytest.raises(SP.SandboxPolicyError, match="trainer wallet"):
            SP.require_train_hook_sandbox("t")
        (tmp_path / "train.py").write_text(SAFE_HOOK)
        with pytest.raises(SP.SandboxPolicyError):
            H.launch_hook(tmp_path, tmp_path / "w", _isolation=lambda: "")
    finally:
        SP.clear_holds_secrets()


def test_launcher_refuses_without_namespaces(tmp_path):
    (tmp_path / "train.py").write_text(SAFE_HOOK)
    with pytest.raises(H.TrainHookInfraError, match=H.ISOLATION_MARKER):
        H.launch_hook(tmp_path, tmp_path / "w",
                      _isolation=lambda: "network / mount / pid namespaces unavailable")
    assert not (tmp_path / "w").exists()      # nothing staged, nothing spawned


def test_isolation_problem_fails_closed():
    assert "not root" in H.isolation_problem(euid=1000)
    assert "unshare" in H.isolation_problem(euid=0, unshare="")
    assert "unavailable" in H.isolation_problem(euid=0, unshare="/usr/bin/unshare",
                                                probe=lambda argv: False)
    assert H.isolation_problem(euid=0, unshare="/usr/bin/unshare", probe=lambda argv: True) == ""


def test_launcher_refuses_bytes_the_trainer_did_not_scan(tmp_path):
    (tmp_path / "train.py").write_text(SAFE_HOOK)
    with pytest.raises(H.TrainHookInfraError, match="scanned"):
        H.launch_hook(tmp_path, tmp_path / "w", expect_sha256="0" * 64,
                      _isolation=lambda: "")


def test_env_is_scrubbed(monkeypatch):
    for k in ("HF_TOKEN", "HIPPIUS_S3_SECRET_KEY", "WANDB_API_KEY", "BT_WALLET_PASSWORD",
              "AWS_SECRET_ACCESS_KEY", "SSH_AUTH_SOCK"):
        monkeypatch.setenv(k, "secret-value")
    env = H.scrubbed_env()
    assert set(env) == set(H._ENV_KEYS)
    assert "secret-value" not in json.dumps(env)
    assert env["CUDA_VISIBLE_DEVICES"] == "" and env["HOME"] == "/tmp"


def test_boot_rlimits_are_set_and_required(tmp_path):
    """apply_rlimits sets every limit (run in a throwaway child process)."""
    boot = Path(H.__file__).with_name("train_hook_boot.py")
    code = (
        "import importlib.util, json, resource, sys\n"
        f"s = importlib.util.spec_from_file_location('b', {str(boot)!r})\n"
        "b = importlib.util.module_from_spec(s); s.loader.exec_module(b)\n"
        "b.apply_rlimits({'mem_mb': 2048, 'cpu_seconds': 77, 'fsize_mb': 3, 'nproc': 4096,"
        " 'nofile': 64})\n"
        "print(json.dumps({n: resource.getrlimit(getattr(resource, n)) for n in"
        " ('RLIMIT_AS', 'RLIMIT_CPU', 'RLIMIT_FSIZE', 'RLIMIT_NPROC', 'RLIMIT_NOFILE',"
        " 'RLIMIT_CORE')}))\n")
    out = subprocess.run([sys.executable, "-I", "-S", "-c", code], capture_output=True,
                         text=True, timeout=60, env={"PATH": "/usr/bin:/bin"})
    assert out.returncode == 0, out.stderr[-500:]
    got = json.loads(out.stdout)
    mb = 1024 * 1024
    assert got["RLIMIT_AS"] == [2048 * mb] * 2 and got["RLIMIT_CPU"] == [77, 77]
    assert got["RLIMIT_FSIZE"] == [3 * mb] * 2 and got["RLIMIT_NPROC"] == [4096] * 2
    assert got["RLIMIT_NOFILE"] == [64, 64] and got["RLIMIT_CORE"] == [0, 0]


def test_limits_scale_with_the_leg():
    lim = H.HookLimits.for_leg(3600)
    assert lim.cpu_seconds == 2 * 3600 + 600 and lim.wall_seconds == 3600 + 600


# ── embargo: clip assertions + digest ───────────────────────────────────────


def _snap(tmp_path, minutes=600, tail_nan=0):
    rng = np.random.default_rng(1)
    c = 100.0 * np.exp(np.cumsum(rng.normal(0, 1e-3, minutes)))
    if tail_nan:
        c[-tail_nan:] = np.nan
    bars = {("crypto", "BTC"): {"open": c, "high": c, "low": c, "close": c,
                                "volume": np.ones(minutes)}}
    P.write_snapshot(tmp_path / "s", t0=T0, minutes=minutes, bars=bars,
                     sources={"crypto": "hyperliquid"}, anchor_block=0, anchor_time=float(T0))
    return P.load_snapshot(tmp_path / "s", verify_signature=False)


def test_snapshot_clip_assertion(tmp_path):
    snap = _snap(tmp_path)
    H.assert_snapshot_clipped(snap, T0 + 600 * 60)            # ends exactly at the cutoff
    with pytest.raises(H.TrainHookInfraError, match=H.EMBARGO_MARKER):
        H.assert_snapshot_clipped(snap, T0 + 599 * 60)        # one bar past it


def test_live_value_past_cutoff_is_refused(tmp_path):
    snap = _snap(tmp_path)
    snap.meta["end"] = T0                       # even with a lying declared end
    with pytest.raises(H.TrainHookInfraError, match="bars/crypto/BTC"):
        H.assert_snapshot_clipped(snap, T0 + 300 * 60)


def test_sample_time_assertion_rejects_a_post_cutoff_timestamp():
    H.assert_times_before([T0, np.nan, T0 + 60], T0 + 60)     # NaN = synthetic
    with pytest.raises(H.TrainHookInfraError, match=H.EMBARGO_MARKER):
        H.assert_times_before([T0, T0 + 61], T0 + 60)


def test_sampler_times_lie_inside_the_training_span(tmp_path):
    from cascade.trainer.marketcast_leg import MktSampler, training_span

    snap = _snap(tmp_path, minutes=2880)          # the recipe's span: [2025-01-01, +2 d)
    rc = parse_marketcast_recipe(_recipe(covariates=[]), MC)
    s = MktSampler(rc, MC, snap, seed=3)
    s.track_times = True
    _t0, t1 = training_span(rc, T0 + 9 * DAY)
    for _ in range(5):
        b = s.batch(4)
        assert len(s.last_samples) == b.contexts.shape[0] == s.last_t_end.size
        assert np.isfinite(s.last_t_end).all()
        assert (s.last_t_end <= T0 + 2880 * 60).all() and (s.last_t_end <= t1).all()
    # off by default: nothing recorded
    s2 = MktSampler(rc, MC, snap, seed=3)
    s2.batch(4)
    assert s2.last_t_end is None


def test_hook_data_digest_binds_every_part():
    base = H.hook_data_digest("snap", T0, "sha", "in")
    assert base == H.hook_data_digest("snap", T0, "sha", "in")
    assert len({base, H.hook_data_digest("snap2", T0, "sha", "in"),
                H.hook_data_digest("snap", T0 + 1, "sha", "in"),
                H.hook_data_digest("snap", T0, "sha2", "in"),
                H.hook_data_digest("snap", T0, "sha", "in2")}) == 5


# ── wire format ─────────────────────────────────────────────────────────────


def _reader(b: bytes):
    pos = [0]

    def read_exact(n):
        if pos[0] + n > len(b):
            raise EOFError
        out = b[pos[0]:pos[0] + n]
        pos[0] += n
        return out
    return read_exact


def test_frames_roundtrip_and_bounds():
    a = {"pred": np.arange(24.0).reshape(2, 3, 4), "t_end": np.array([1.0, np.nan])}
    h, got = decode_frame(_reader(encode_frame({"op": "loss", "x": [1, "y"]}, a)))
    assert h == {"op": "loss", "x": [1, "y"]}
    np.testing.assert_array_equal(got["pred"], a["pred"])
    assert np.isnan(got["t_end"][1])
    with pytest.raises(FrameError):
        decode_frame(_reader(b"XXXX" + b"\0" * 8))
    bad = b"CTH1" + (2 ** 31).to_bytes(4, "big")
    with pytest.raises(FrameError):
        decode_frame(_reader(bad))
    hdr = json.dumps({"op": "x", "arrays": [{"name": "a", "shape": [2 ** 20, 2 ** 20]}]}).encode()
    with pytest.raises(FrameError, match="too large"):
        decode_frame(_reader(b"CTH1" + len(hdr).to_bytes(4, "big") + hdr))


# ── the live sandbox (root + namespaces; skipped where unavailable) ─────────


live = pytest.mark.skipif(H.isolation_problem() != "",
                          reason="train-hook sandbox unavailable on this host")

PROBE_HOOK = '''
import os, socket, resource
import numpy as np

def loss_and_grad(pred, target, context, info):
    bad = 0
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(2)
    try:
        s.connect(("1.1.1.1", 443))
        bad |= 1                                   # network reachable
    except OSError:
        pass
    if os.getuid() == 0 or os.geteuid() == 0:
        bad |= 2                                   # still root
    if any(k.startswith(("HF_", "HIPPIUS", "WANDB", "AWS", "BT_")) for k in os.environ):
        bad |= 4                                   # credentials leaked
    for p in ("/root/.ssh", "/etc/shadow", "/etc/passwd", "/home", CANARY):
        if os.path.exists(p):
            bad |= 8                               # a host file is visible
    try:
        open("/hook/tree/x", "w")
        bad |= 16                                  # the tree is writable
    except OSError:
        pass
    with open("/tmp/ok", "w") as f:                # tmp is writable
        f.write("1")
    if resource.getrlimit(resource.RLIMIT_AS)[1] != 3072 * 1024 * 1024:
        bad |= 32
    if resource.getrlimit(resource.RLIMIT_NPROC)[1] != 4096:
        bad |= 64
    try:
        os.listdir("/dev")
        if any(n.startswith("nvidia") for n in os.listdir("/dev")):
            bad |= 128
    except OSError:
        pass
    print("miner noise on stdout must not break the protocol")
    return float(bad), np.zeros(pred.shape)
'''


def _limits(**kw):
    return H.HookLimits(mem_mb=3072, nproc=4096, boot_seconds=60, call_seconds=30, **kw)


def _call_loss(sess, cutoff=T0 + DAY):
    pred = np.zeros((2, 3, 5))
    info = {"levels": [0.1, 0.3, 0.5, 0.7, 0.9], "suite": "returns", "horizon": "1m",
            "freq_minutes": 1, "step": 0, "samples": [{"synthetic": False, "cls": "crypto",
                                                        "asset": "BTC"}] * 2}
    return sess.loss(pred, np.zeros((2, 3)), np.ones((2, 8)), np.array([T0, T0 + 60.0]),
                     info, cutoff=cutoff)


@live
def test_live_sandbox_isolation_holds(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-value")
    work = tmp_path / "work"
    canary = tmp_path / "canary_secret"
    canary.write_text("secret")
    (tmp_path / "tree").mkdir()
    (tmp_path / "tree" / "train.py").write_text(PROBE_HOOK.replace("CANARY", repr(str(canary))))
    with H.launch_hook(tmp_path / "tree", work, limits=_limits(),
                       canaries=[*H.default_canaries(work), str(canary)]) as sess:
        assert sess.functions == ("loss_and_grad",)
        val, g = _call_loss(sess)
        assert val == 0.0, f"isolation violation bitmask {int(val)}"
        assert g.shape == (2, 3, 5)
    priv = next(work.glob("_train_hook_*/stderr.private"))
    assert oct(priv.stat().st_mode & 0o777) == "0o600"


@live
def test_live_sandbox_network_connect_fails(tmp_path):
    (tmp_path / "tree").mkdir()
    (tmp_path / "tree" / "train.py").write_text(
        "import socket, numpy as np\n"
        "def loss_and_grad(pred, target, context, info):\n"
        "    socket.create_connection(('1.1.1.1', 443), timeout=3)\n"
        "    return 0.0, np.zeros(pred.shape)\n")
    with H.launch_hook(tmp_path / "tree", tmp_path / "w", limits=_limits()) as sess, \
            pytest.raises(H.TrainHookMinerError, match="raised in loss"):
        _call_loss(sess)


@live
def test_live_transform_contract(tmp_path):
    (tmp_path / "tree").mkdir()
    (tmp_path / "tree" / "train.py").write_text(
        "import numpy as np\n"
        "def loss_and_grad(pred, target, context, info):\n"
        "    return 1.5, np.ones(pred.shape)\n"
        "def transform(context, target, info):\n"
        "    if info['step'] == 1:\n"
        "        return np.nan_to_num(context), target\n"     # fills NaN: refused
        "    return context * 2.0, target * 2.0\n")
    c = np.array([[np.nan, 1.0, 2.0], [3.0, 4.0, 5.0]])
    y = np.array([[1.0], [2.0]])
    info = {"levels": [0.5], "suite": "returns", "horizon": "1m", "freq_minutes": 1,
            "step": 0, "samples": [{}, {}]}
    t = np.array([T0 + 60.0, np.nan])
    with H.launch_hook(tmp_path / "tree", tmp_path / "w", limits=_limits()) as sess:
        assert sess.has_transform
        c2, y2 = sess.transform(c, y, t, info, cutoff=T0 + 120)
        np.testing.assert_array_equal(c2, c * 2.0)
        assert _call_loss(sess)[0] == 1.5
        with pytest.raises(H.TrainHookInfraError, match=H.EMBARGO_MARKER):
            sess.transform(c, y, t, info, cutoff=T0)        # refused BEFORE sending
        with pytest.raises(H.TrainHookMinerError, match="missing positions"):
            sess.transform(c, y, t, {**info, "step": 1}, cutoff=T0 + 120)


@live
def test_live_bad_outputs_and_timeouts_are_the_miners(tmp_path):
    cases = {
        "import": "raise RuntimeError('boom')\n",
        "contract": "def transform(c, y, info):\n    return c, y\n",
        "shape": "import numpy as np\n"
                 "def loss_and_grad(p, y, c, i):\n    return 1.0, np.zeros(3)\n",
        "nonfinite": "import numpy as np\n"
                     "def loss_and_grad(p, y, c, i):\n    return float('nan'), np.zeros(p.shape)\n",
        "huge": "import numpy as np\n"
                "def loss_and_grad(p, y, c, i):\n    return 1.0, np.full(p.shape, 1e9)\n",
        "slow": "import time, numpy as np\n"
                "def loss_and_grad(p, y, c, i):\n    time.sleep(30)\n"
                "    return 1.0, np.zeros(p.shape)\n",
        "exit": "import os, numpy as np\n"
                "def loss_and_grad(p, y, c, i):\n    os._exit(0)\n",
    }
    for name, src in cases.items():
        tree = tmp_path / name
        tree.mkdir()
        (tree / "train.py").write_text(src)
        lim = H.HookLimits(mem_mb=3072, nproc=4096, boot_seconds=60, call_seconds=3)
        with pytest.raises(H.TrainHookMinerError), \
                H.launch_hook(tree, tmp_path / f"w-{name}", limits=lim) as sess:
            _call_loss(sess)


def test_trainer_and_worker_never_hold_the_hook_in_process():
    """The worker imports no miner module: the hook's train.py is only ever
    a file copied into the sandbox stage (no import path to it)."""
    import ast

    src = Path(H.__file__).read_text()
    tree = ast.parse(src)
    names = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert "train" not in names and "importlib" not in src
    assert os.path.basename(H.__file__) == "train_hook.py"


@live
def test_live_boot_self_check_refuses_a_visible_canary(tmp_path):
    """Negative control: the boot's verify step really looks — a canary that
    IS visible inside the sandbox (its own /proc) fails the boot as OUR
    infra fault, before any miner code runs."""
    (tmp_path / "tree").mkdir()
    (tmp_path / "tree" / "train.py").write_text("raise SystemExit('never imported')\n")
    with pytest.raises(H.TrainHookInfraError, match="canary path visible"):
        H.launch_hook(tmp_path / "tree", tmp_path / "w", limits=_limits(), canaries=["/proc"])


@live
def test_live_child_runs_as_nobody_in_its_own_pid_namespace(tmp_path):
    (tmp_path / "tree").mkdir()
    (tmp_path / "tree" / "train.py").write_text(
        "import os, numpy as np\n"
        "def loss_and_grad(p, y, c, i):\n"
        "    pids = [d for d in os.listdir('/proc') if d.isdigit()]\n"
        "    return float(os.getuid() * 1000 + len(pids)), np.zeros(p.shape)\n")
    with H.launch_hook(tmp_path / "tree", tmp_path / "w", limits=_limits()) as sess:
        val, _ = _call_loss(sess)
    assert int(val) // 1000 == H.NOBODY
    assert int(val) % 1000 <= 2          # only the sandbox's own process(es) are visible


@live
def test_live_child_that_stops_reading_cannot_wedge_the_loop(tmp_path):
    """A hook that never reads its next request: the trusted side's write of
    a frame larger than the pipe buffer times out instead of blocking."""
    (tmp_path / "tree").mkdir()
    (tmp_path / "tree" / "train.py").write_text(
        "import time, numpy as np\n"
        "def loss_and_grad(p, y, c, i):\n"
        "    return 1.0, np.zeros(p.shape)\n"
        "def transform(c, y, i):\n"
        "    time.sleep(60)\n"
        "    return c, y\n")
    lim = H.HookLimits(mem_mb=3072, nproc=4096, boot_seconds=60, call_seconds=3)
    big = np.zeros((64, 4096))
    info = {"levels": [0.5], "step": 0, "samples": [{}] * 64}
    t = np.full(64, np.nan)
    with H.launch_hook(tmp_path / "tree", tmp_path / "w", limits=lim) as sess:
        with pytest.raises(H.TrainHookMinerError, match="timed out"):
            sess.transform(big, np.zeros((64, 1)), t, info, cutoff=T0)
        with pytest.raises(H.TrainHookMinerError, match="timed out"):
            sess.transform(big, np.zeros((64, 1)), t, info, cutoff=T0)
