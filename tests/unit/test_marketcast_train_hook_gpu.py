"""DEC-CA-0069 train hooks — the torch / GPU half (NEVER on the 7 GB prod box).

Run on a GPU pod (``bash run_gpu_tests.sh`` from the owner's runner bundle):

* golden: a recipe without ``train.py`` trains byte-identically to main's
  ``finetune`` (``CASCADE_GOLDEN_LEG`` = main's ``marketcast_leg.py``);
* equivalence: a ``loss`` hook that re-implements the built-in loss gives the
  same weights;
* the six hooks on a toy model: ``param_groups`` building state that
  ``loss`` uses, a Muon-style ``optimizer``, ``mask``, an ``on_step`` that
  owns the schedule, ``on_end`` applying a running average; contract
  violations are the miner's;
* the sealed child end to end on the real pinned Timestral base (root +
  namespaces + CUDA): a six-hook recipe trains and exports; the child has no
  network / secrets / host files but has the GPU; a bad exported structure
  and a raising hook are the miner's faults.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cascade.shared.marketcast_recipe import parse_marketcast_recipe  # noqa: E402
from cascade.trainer import marketcast_leg as L  # noqa: E402
from cascade.trainer import train_hook as H  # noqa: E402
from tests.unit.test_marketcast_trainer import (  # noqa: E402
    MC,
    T0,
    TIMESTRAL_KNOTS,
    _fwd,
    _recipe,
    _Toy,
    _train_snap,
)

CUDA = torch.cuda.is_available()


def _clock():
    t = iter(range(10**7))
    return lambda: float(next(t))


def _run(hooks=None, *, tmp_path, recipe=None, seed=0, fin=L.finetune, sampler_cls=L.MktSampler):
    torch.manual_seed(seed)
    snap = _train_snap(tmp_path)
    rc = recipe or parse_marketcast_recipe(_recipe(), MC)
    m = _Toy()
    res = fin(m, _fwd(m), sampler_cls(rc, MC, snap, seed=1), rc, levels=TIMESTRAL_KNOTS,
              max_seconds=1e9, clock=_clock(), **({"hooks": hooks} if hooks is not None else {}))
    return res, m


def _hooks(fns, rc=None, cutoff=T0 + 10**7):
    rc = rc or parse_marketcast_recipe(_recipe(), MC)
    return L.TrainHooks(fns, recipe_json=_recipe(), total_steps=rc.steps, levels=TIMESTRAL_KNOTS,
                        cutoff=cutoff, seed=1)


# ── golden: no train.py = main, byte for byte ──────────────────────────────


def test_golden_no_hook_leg_is_byte_identical_to_main(tmp_path):
    path = os.environ.get("CASCADE_GOLDEN_LEG", "")
    if not path:
        pytest.skip("CASCADE_GOLDEN_LEG (main's marketcast_leg.py) not set")
    spec = importlib.util.spec_from_file_location("cascade.trainer._golden_leg", path)
    gold = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = gold         # dataclasses resolve their module here
    try:
        spec.loader.exec_module(gold)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    for scope in ({"scope": "lora", "lora_rank": 2}, {"scope": "full"}):
        rc = parse_marketcast_recipe(_recipe(trainable=scope), MC)
        r_new, m_new = _run(tmp_path=tmp_path / scope["scope"], recipe=rc)
        r_old, m_old = _run(tmp_path=tmp_path / (scope["scope"] + "_g"), recipe=rc,
                            fin=gold.finetune, sampler_cls=gold.MktSampler)
        assert (r_new.steps, r_new.final_loss, r_new.real_samples) == \
            (r_old.steps, r_old.final_loss, r_old.real_samples)
        sd_new, sd_old = m_new.state_dict(), m_old.state_dict()
        assert set(sd_new) == set(sd_old)
        for k in sd_new:
            assert torch.equal(sd_new[k], sd_old[k]), k


def test_loss_hook_reimplementing_the_builtin_gives_the_same_weights(tmp_path):
    rc = parse_marketcast_recipe(_recipe(), MC)

    def loss(pred, target, context, info):
        return L.quantile_loss(pred, target, context, info["levels"], rc.quantile_weights,
                               rc.coverage_penalty, freq_minutes=info["freq_minutes"] or None)

    _r0, m0 = _run(tmp_path=tmp_path / "a")
    _r1, m1 = _run(_hooks({"loss": loss}), tmp_path=tmp_path / "b")
    for (k, a), b in zip(m0.state_dict().items(), m1.state_dict().values(), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6, msg=k)


# ── the six hooks (a generic example) ──────────────────────────────────────


def _ns5(g):
    a, b, c = 3.4445, -4.775, 2.0315
    x = g.float()
    tr = x.shape[0] > x.shape[1]
    if tr:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(5):
        aa = x @ x.T
        x = a * x + (b * aa + c * aa @ aa) @ x
    return (x.T if tr else x).to(g.dtype)


class _Muon(torch.optim.Optimizer):
    """Muon-style: orthogonalised momentum for 2-D weights, Adam for the rest."""

    def __init__(self, groups):
        super().__init__(groups, {"lr": 1e-3, "momentum": 0.95, "muon": False})

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if g["muon"] and p.ndim == 2:
                    buf = st.setdefault("m", torch.zeros_like(p))
                    buf.mul_(g["momentum"]).add_(p.grad)
                    p.add_(_ns5(buf), alpha=-g["lr"])
                else:
                    m = st.setdefault("m", torch.zeros_like(p))
                    v = st.setdefault("v", torch.zeros_like(p))
                    m.mul_(0.9).add_(p.grad, alpha=0.1)
                    v.mul_(0.99).addcmul_(p.grad, p.grad, value=0.01)
                    p.add_(m / (v.sqrt() + 1e-8), alpha=-g["lr"])


def _six(calls: dict):
    def param_groups(model, info):
        calls["param_groups"] = info["total_steps"]
        for p in model.parameters():
            p.requires_grad_(True)
        last = list(model.parameters())[-1]
        st = {"loss_scale": 0.5, "tracked": last, "avg": last.detach().clone(), "n": 1}
        model._rt = st
        param_groups.state = st
        mats = [p for p in model.parameters() if p.ndim == 2]
        rest = [p for p in model.parameters() if p.ndim != 2]
        return [{"params": mats, "lr": 2e-3, "base_lr": 2e-3, "muon": True},
                {"params": rest, "lr": 1e-3, "base_lr": 1e-3, "muon": False}]

    def optimizer(groups, info):
        calls["optimizer"] = len(groups)
        return _Muon(groups)

    def mask(context, target, rng, info):
        assert isinstance(rng, np.random.Generator)
        calls["mask"] = calls.get("mask", 0) + 1
        t = target.copy()
        t[:, -1] = np.nan                              # drop the last target step
        return context, t

    def loss(pred, target, context, info):
        st = param_groups.state                         # state built in param_groups
        assert len(info["samples"]) == pred.shape[0] and info["recipe"]["target"]
        calls["loss"] = calls.get("loss", 0) + 1
        base = L.quantile_loss(pred, target, context, info["levels"], [1.0] * pred.shape[-1])
        return st["loss_scale"] * base

    def on_step(step, model, opt, info):
        calls.setdefault("on_step", []).append(step)
        frac = (step + 1) / info["total_steps"]
        for g in opt.param_groups:                       # the miner owns the schedule
            g["lr"] = g["base_lr"] * (1.0 - frac)
        st = model._rt                                   # a running average of one tensor
        st["avg"] = (st["avg"] * st["n"] + st["tracked"].detach()) / (st["n"] + 1)
        st["n"] += 1
        calls["lrs"] = [g["lr"] for g in opt.param_groups]

    def on_end(model, info):
        st = model._rt
        with torch.no_grad():
            st["tracked"].copy_(st["avg"])
        calls["avg"] = st["avg"].clone()
        del model._rt

    return {"param_groups": param_groups, "optimizer": optimizer, "mask": mask, "loss": loss,
            "on_step": on_step, "on_end": on_end}


def test_six_hooks_on_a_toy_model(tmp_path):
    rc = parse_marketcast_recipe(_recipe(trainable={"scope": "full"},
                                         optimizer={"lr": 1e-3, "schedule": "cosine",
                                                    "warmup_fraction": 0.1, "steps": 6,
                                                    "batch": 4, "weight_decay": 0.0,
                                                    "clip": 1.0}), MC)
    calls: dict = {}
    hooks = _hooks(_six(calls), rc)
    res, m = _run(hooks, tmp_path=tmp_path, recipe=rc)
    assert res.steps == 6 and np.isfinite(res.final_loss)
    assert calls["param_groups"] == 6 and calls["optimizer"] == 2
    assert calls["mask"] == 6 and calls["loss"] >= 6 and calls["on_step"] == list(range(6))
    assert calls["lrs"] == [0.0, 0.0]                  # on_step's schedule, not the recipe's
    assert torch.equal(list(m.parameters())[-1].detach(), calls["avg"])   # on_end applied
    assert len(hooks.input_digest) == 64 and hooks.stage == "train"


@pytest.mark.parametrize("fns,match", [
    ({"param_groups": lambda m, i: "nope"}, "param_groups must return"),
    ({"optimizer": lambda g, i: object()}, "torch.optim.Optimizer"),
    ({"mask": lambda c, t, r, i: (c[:, :-1], t)}, "changed the batch shape"),
    ({"loss": lambda p, t, c, i: p.mean(dim=0)}, "0-dim"),
    ({"loss": lambda p, t, c, i: p.mean() * float("nan")}, "non-finite"),
    ({"loss": lambda p, t, c, i: torch.tensor(1.0)}, "does not depend"),
])
def test_hook_contract_violations_are_the_miners(tmp_path, fns, match):
    with pytest.raises(L.MktLegError, match=match) as e:
        _run(_hooks(fns), tmp_path=tmp_path)
    assert not isinstance(e.value, L.MktNonFiniteTraining)


def test_hooks_refuse_a_post_cutoff_batch(tmp_path):
    with pytest.raises(H.TrainHookInfraError, match=H.EMBARGO_MARKER):
        _run(_hooks({"loss": lambda p, t, c, i: p.mean()}, cutoff=T0), tmp_path=tmp_path)


# ── the sealed child, end to end, on the real base (root + CUDA) ───────────


needs_child = pytest.mark.skipif(not CUDA or H.isolation_problem() != "",
                                 reason="needs CUDA + root + network/mount/pid namespaces")

SIX_HOOK_EXAMPLE = r'''
import math
import numpy as np
import torch

def _ns5(g):
    a, b, c = 3.4445, -4.775, 2.0315
    x = g.float()
    tr = x.shape[0] > x.shape[1]
    if tr:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(5):
        aa = x @ x.T
        x = a * x + (b * aa + c * aa @ aa) @ x
    return (x.T if tr else x).to(g.dtype)

class Muon(torch.optim.Optimizer):
    def __init__(self, groups):
        super().__init__(groups, {"lr": 1e-4, "momentum": 0.95, "muon": False})
    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                m = st.setdefault("m", torch.zeros_like(p))
                if g["muon"] and p.ndim == 2:
                    m.mul_(g["momentum"]).add_(p.grad)
                    p.add_(_ns5(m), alpha=-g["lr"])
                else:
                    m.mul_(0.9).add_(p.grad, alpha=0.1)
                    p.add_(m.sign(), alpha=-g["lr"])

def param_groups(model, info):
    PG_PROBE()
    for p in model.parameters():
        p.requires_grad_(True)
    layers = list(model.transformer.layers)
    deep = {id(p) for l in layers[len(layers) // 2:] for p in l.parameters()}
    mats = [p for p in model.parameters() if p.ndim == 2 and id(p) in deep]
    rest = [p for p in model.parameters() if not (p.ndim == 2 and id(p) in deep)]
    last = list(model.parameters())[-1]
    model._rt = {"loss_scale": 1.0, "tracked": last, "avg": last.detach().clone(), "n": 1}
    param_groups.state = model._rt
    return [{"params": mats, "lr": 2e-5, "base_lr": 2e-5, "muon": True},
            {"params": rest, "lr": 1e-5, "base_lr": 1e-5, "muon": False}]

def optimizer(groups, info):
    return Muon(groups)

def mask(context, target, rng, info):
    c = context.copy()
    drop = rng.random(c.shape) < 0.01
    c[drop] = np.nan
    return c, target

def loss(pred, target, context, info):
    LOSS_PROBE()
    st = param_groups.state
    y = torch.as_tensor(target, dtype=pred.dtype, device=pred.device)
    q = torch.as_tensor(info["levels"], dtype=pred.dtype, device=pred.device)
    ok = torch.isfinite(y)
    d = torch.where(ok, y, torch.zeros_like(y))[..., None] - pred
    pin = torch.maximum(q * d, (q - 1) * d) * ok[..., None]
    return st["loss_scale"] * pin.sum() / ok.sum().clamp_min(1)

def on_step(step, model, opt, info):
    f = 0.5 * (1 + math.cos(math.pi * (step + 1) / info["total_steps"]))
    for g in opt.param_groups:
        g["lr"] = g["base_lr"] * f
    st = model._rt
    st["avg"] = (st["avg"] * st["n"] + st["tracked"].detach()) / (st["n"] + 1)
    st["n"] += 1

def on_end(model, info):
    with torch.no_grad():
        model._rt["tracked"].copy_(model._rt["avg"])
    END_PROBE(model)
    del model._rt
'''

NO_PROBE = {"PG_PROBE()": "pass", "LOSS_PROBE()": "pass", "END_PROBE(model)": "pass"}


def _six_hook_example(**probes) -> str:
    src = SIX_HOOK_EXAMPLE
    for k, v in {**NO_PROBE, **probes}.items():
        src = src.replace(k, v)
    return src


def _child_leg(tmp_path, train_py: str):
    from cascade.eval.timestral_adapter import resolve_pinned_base

    base_dir = resolve_pinned_base(MC.base_ref, MC.base_sha256, cache_dir=tmp_path / "_hf")
    tree = tmp_path / "tree"
    tree.mkdir()
    rj = _recipe(covariates=[], trainable={"scope": "full"},
                 optimizer={"lr": 1e-4, "schedule": "constant", "warmup_fraction": 0.0,
                            "steps": 6, "batch": 4, "weight_decay": 0.0, "clip": 1.0})
    (tree / "marketcast.json").write_text(json.dumps(rj))
    (tree / "train.py").write_text(train_py)
    assert H.static_problem(tree) == ""
    snap = _train_snap(tmp_path)
    rc = parse_marketcast_recipe(rj, MC)
    return H.run_hook_leg(recipe=rc, recipe_json=rj, mc=MC, base_dir=base_dir, train_snap=snap,
                          snap_dir=tmp_path / "train", tree=tree, hook_sha=H.hook_sha256(tree),
                          cutoff=T0 + 3000 * 60, out_dir=tmp_path / "ckpt", seed=3,
                          max_seconds=600, work=tmp_path / "w", device="cuda"), base_dir


@needs_child
def test_child_trains_a_six_hook_recipe_on_the_real_base(tmp_path):
    from cascade.eval import timestral_adapter as TA

    res, base_dir = _child_leg(tmp_path, _six_hook_example())
    ck = tmp_path / "ckpt"
    assert res["steps"] == 6 and np.isfinite(res["final_loss"])
    assert TA.same_structure(Path(base_dir) / TA.WEIGHTS_FILE, ck / TA.WEIGHTS_FILE) == []
    assert TA.sha256_file(ck / TA.WEIGHTS_FILE) != TA.sha256_file(Path(base_dir) / TA.WEIGHTS_FILE)
    meta = TA.read_meta(ck)
    assert meta["train_hook"]["train_py_sha256"] == H.hook_sha256(tmp_path / "tree")
    # the exported checkpoint loads and forecasts
    fc = TA.TimestralQuantileForecaster.from_dir(ck, device="cuda")
    q = fc.forecast_batch(np.cumsum(np.ones((2, 256)), axis=1), 8)
    assert q.shape[:2] == (2, 8) and np.isfinite(q).all()


@needs_child
def test_child_has_the_gpu_but_no_network_secrets_or_host_files(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-value")
    src = _six_hook_example(**{"PG_PROBE()": "_isolation_probe()"}) + r'''
def _isolation_probe():
    import os
    socket = __import__("so" + "cket")          # past the static check: the sandbox holds
    try:
        socket.create_connection(("1.1.1.1", 443), timeout=3)
    except OSError:
        pass
    else:
        raise RuntimeError("ISOLATION BREACH: network")
    for p in ("/root/.ssh", "/etc/shadow", "/home", "/var/lib"):
        if os.path.exists(p):
            raise RuntimeError("ISOLATION BREACH: " + p)
    if "HF_TOKEN" in os.environ or os.getuid() == 0:
        raise RuntimeError("ISOLATION BREACH: env/uid")
    try:
        open("/job/tree/train.py", "a")
    except OSError:
        pass
    else:
        raise RuntimeError("ISOLATION BREACH: job writable")
    if not torch.cuda.is_available():
        raise RuntimeError("no GPU in the child")
'''
    res, _ = _child_leg(tmp_path, src)
    assert res["steps"] == 6


@needs_child
def test_child_bad_exported_structure_is_the_miners(tmp_path):
    src = _six_hook_example(**{"END_PROBE(model)":
                       "model.register_buffer('smuggled', torch.ones(3, device='cuda'))"})
    with pytest.raises(H.TrainHookMinerError, match="not the base architecture"):
        _child_leg(tmp_path, src)


@needs_child
def test_child_hook_exception_is_the_miners(tmp_path):
    src = _six_hook_example(**{"LOSS_PROBE()": "raise ValueError('miner bug')"})
    with pytest.raises(H.TrainHookMinerError, match="failed in loss: ValueError: miner bug"):
        _child_leg(tmp_path, src)
