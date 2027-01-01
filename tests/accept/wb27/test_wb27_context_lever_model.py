"""2026-11-30: the lane B ``context_length`` lever above 4096 failed every
funded leg on the pod (miner 5HovCzms, ``{"context_length": 8192}``, 8xH100):
``train_pyramid`` verified the BASE checkpoint against the LEG contract, and
``checkpoint_guard._model_for_contract`` -> ``CascadeMoEConfig.from_contract``
refused it (``context_length must equal 4096``). The trainer's harvest guard
(same leg contract) would have refused the trained checkpoint too.

The lever is a training window, not a weight shape (xPos per forward pass,
no positional table; README "Levers"): the leg builds, checks and ships the
4096 model config. ``pyramid_model.py`` is byte-pinned (base_arch_digest)
and untouched; the 4096 lock and every other locked field stay strict.

Torch-free: the REAL ``CascadeMoEConfig`` is exec'd from pyramid_model.py's
source (a stdlib dataclass); torch is a stub, never imported.
"""

from __future__ import annotations
import __future__

import ast
import contextlib
import sys
import types
from dataclasses import dataclass, replace

import pytest

from . import helpers as h

LEVER_CONTEXTS = (8192, 16384, 32768)


def _pyramid_config_cls(module):
    """``CascadeMoEConfig`` exactly as pyramid_model.py defines it, exec'd
    into ``module`` (registered in sys.modules: dataclass needs it)."""
    path = h.REPO / "cascade" / "trainer" / "pyramid_model.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body
                if isinstance(n, ast.ClassDef) and n.name == "CascadeMoEConfig")
    module.__dict__.update(dataclass=dataclass, NUM_QUANTILES=21, COPULA_RANK=1)
    code = compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, module.__dict__)  # noqa: S102 — repo source, not miner bytes
    return module.CascadeMoEConfig


def _leg(base, ctx):
    from cascade.shared.config.lane_b import lane_b_leg_contract

    lv = h.levers()
    return lv.apply_levers(lane_b_leg_contract(base), lv.LegLevers(context_length=ctx))


@pytest.fixture()
def guard(monkeypatch):
    """checkpoint_guard with the pinned config class and stub torch/model."""
    fake_model = types.ModuleType("cascade.trainer.pyramid_model")
    monkeypatch.setitem(sys.modules, "cascade.trainer.pyramid_model", fake_model)
    cls = _pyramid_config_cls(fake_model)
    fake_model.CascadeMoEModel = lambda cfg: ("model", cfg)
    fake_torch = types.ModuleType("torch")
    fake_torch.device = lambda _name: contextlib.nullcontext()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    with h.torch_blocked():
        import cascade.eval.checkpoint_guard as cg
        import cascade.trainer  # noqa: F401 — the parent package, torch-free

    return cg, cls


def _require_model_contract():
    """The lever's model contract mapping (an assertion, not an ImportError,
    on a release without it)."""
    import importlib

    mod = importlib.import_module("cascade.shared.lane_b_levers")
    assert hasattr(mod, "model_contract"), "lane_b_levers.model_contract is missing"
    return mod.model_contract


def test_base_contract_is_a_4096_pyramid():
    _require_model_contract()
    base = h.base_contract()
    assert base.base_arch == "cascade_pyramid" and base.context_length == 4096


@pytest.mark.parametrize("ctx", LEVER_CONTEXTS)
def test_guard_builds_the_4096_model_for_a_lever_leg(guard, ctx):
    """The base check on the pod and the trainer's harvest check both run
    ``verify_checkpoint(dir, leg_contract)``: its model config must be the
    base contract's (what the validators build), not a refusal."""
    cg, cls = guard
    base = h.base_contract()
    leg = _leg(base, ctx)
    assert leg.context_length == ctx            # the leg still trains at ctx
    try:
        _, key, got = cg._model_for_contract_inner(leg)
    except ValueError as e:
        got, key = e, None
    assert not isinstance(got, ValueError), f"lever context {ctx} refused: {got}"
    assert key == "moe"
    assert got == cls.from_contract(base).to_dict()
    assert got["context_length"] == 4096


@pytest.mark.parametrize("ctx", (6144, 65536, 2048))
def test_guard_still_refuses_an_off_lever_context(guard, ctx):
    _require_model_contract()
    cg, _ = guard
    leg = replace(_leg(h.base_contract(), 4096), context_length=ctx)
    with pytest.raises(ValueError, match="context_length must equal 4096"):
        cg._model_for_contract_inner(leg)


@pytest.mark.parametrize("field,value", [("d_model", 1024), ("patch_size", 16),
                                         ("num_layers", 12), ("cpm_c_max", 8)])
def test_guard_keeps_every_other_locked_field_strict(guard, field, value):
    _require_model_contract()
    cg, _ = guard
    leg = replace(_leg(h.base_contract(), 8192), **{field: value})
    with pytest.raises(ValueError, match=f"{field} must equal"):
        cg._model_for_contract_inner(leg)


def test_model_contract_maps_only_the_lever_context():
    lv = h.levers()
    assert hasattr(lv, "model_contract"), "lane_b_levers.model_contract is missing"
    base = h.base_contract()
    assert lv.model_contract(base) is base               # lane A: unchanged
    leg = _leg(base, 8192)
    assert lv.model_contract(leg) == replace(leg, context_length=4096)


def test_trainer_checks_the_base_checkpoint_at_the_model_contract():
    """train_pyramid: the model config and the base checkpoint's guard use the
    SAME 4096 contract (the base check on the leg contract was the bug)."""
    tree = ast.parse(h.trainer_path().read_text(encoding="utf-8"))
    fn = next(n for n in tree.body
              if isinstance(n, ast.FunctionDef) and n.name == "train_pyramid")
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "verify_checkpoint"]
    assert calls, "train_pyramid no longer verifies its base checkpoint"
    cfg_calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr == "from_contract"]
    assert len(cfg_calls) == 1
    cfg_arg = ast.unparse(cfg_calls[0].args[0])
    for c in calls:
        got = ast.unparse(c.args[1])
        assert got != "contract", "the base checkpoint is verified against the LEG contract"
        assert got == cfg_arg, f"base check on {got!r}, model config on {cfg_arg!r}"


@pytest.mark.parametrize("ctx", (4096, *LEVER_CONTEXTS))
def test_pre_rent_model_check_passes_every_lever_context(ctx):
    lv = h.levers()
    assert hasattr(lv, "model_contract_refusal"), "no pre-rent model check"
    base = h.base_contract()
    assert lv.model_contract_refusal(base, _leg(base, ctx)) is None


@pytest.mark.parametrize("change", [{"context_length": 6144}, {"patch_size": 16},
                                    {"d_model": 1024}, {"horizon": 128}])
def test_pre_rent_model_check_refuses_an_unbuildable_leg(change):
    lv = h.levers()
    assert hasattr(lv, "model_contract_refusal"), "no pre-rent model check"
    base = h.base_contract()
    why = lv.model_contract_refusal(base, replace(_leg(base, 8192), **change))
    assert why and next(iter(change)) in why


def test_lane_b_dispatch_runs_the_model_check_before_any_rent():
    src = (h.REPO / "cascade" / "trainer" / "lane_b_driver.py").read_text(encoding="utf-8")
    levers_at = src.index("contract = apply_spec_levers(self.r.cfg.lane_b, contract, spec")
    check_at = src.find("model_contract_refusal(base, contract)", levers_at)
    assert check_at > 0, "the lane B dispatch never checks the leg's model contract"
    rent_at = src.find("self.r.train_one(", levers_at)
    funded_at = src.find("_run_funded_leg", levers_at)
    firsts = [i for i in (rent_at, funded_at) if i > 0]
    assert not firsts or check_at < min(firsts)
