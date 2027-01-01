"""Lane C general training extensions (owner 2026-12-12) — the torch half
(NEVER on the 7 GB prod box; run with the GPU runner bundle).

* defaults train byte-identically (no-hook AND hooked legs vs main's
  ``finetune`` when ``CASCADE_GOLDEN_LEG`` is set; explicit defaults always);
* ``optimizer.accum_steps``: k sampler batches, each loss / k, one step;
* ``optimizer.decay_to = "base"``: decoupled decay toward the start weights,
  adapters toward 0; a no-op at ``weight_decay = 0``;
* the ``forward`` hook: an identity hook is the built-in leg; contract
  violations are the miner's; ``info["base_params"]`` is the start;
* :func:`eval_forward_block` is the verdict's forecast
  (:meth:`TimestralQuantileForecaster.forecast_batch`) and differentiable.
"""

from __future__ import annotations

import copy
import importlib.util
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cascade.eval import timestral_adapter as TA  # noqa: E402
from cascade.shared.marketcast_recipe import parse_marketcast_recipe  # noqa: E402
from cascade.trainer import marketcast_leg as L  # noqa: E402
from tests.unit.test_marketcast_train_hook_gpu import _clock, _hooks, _run  # noqa: E402
from tests.unit.test_marketcast_trainer import (  # noqa: E402
    MC,
    TIMESTRAL_KNOTS,
    _fwd,
    _recipe,
    _Toy,
    _train_snap,
)


def _rc(trainable=None, **opt):
    r = copy.deepcopy(_recipe(**({"trainable": trainable} if trainable else {})))
    r["optimizer"].update(opt)
    return parse_marketcast_recipe(r, MC)


def _same(m0, m1, exact=True):
    for (k, a), b in zip(m0.state_dict().items(), m1.state_dict().values(), strict=True):
        if exact:
            assert torch.equal(a, b), k
        else:
            torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6, msg=k)


# ── defaults = today ────────────────────────────────────────────────────────


def test_explicit_defaults_are_byte_identical(tmp_path):
    for scope in ({"scope": "lora", "lora_rank": 2}, {"scope": "full"}):
        _r0, m0 = _run(tmp_path=tmp_path / f"a{scope['scope']}", recipe=_rc(scope))
        _r1, m1 = _run(tmp_path=tmp_path / f"b{scope['scope']}",
                       recipe=_rc(scope, accum_steps=1, decay_to="zero"))
        _same(m0, m1)


def test_golden_hooked_leg_is_byte_identical_to_main(tmp_path):
    path = os.environ.get("CASCADE_GOLDEN_LEG", "")
    if not path:
        pytest.skip("CASCADE_GOLDEN_LEG (main's marketcast_leg.py) not set")
    spec = importlib.util.spec_from_file_location("cascade.trainer._golden_leg2", path)
    gold = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = gold
    spec.loader.exec_module(gold)
    rc = _rc()

    def loss(pred, target, context, info):
        return L.quantile_loss(pred, target, context, info["levels"], rc.quantile_weights,
                               rc.coverage_penalty, freq_minutes=info["freq_minutes"] or None)

    def mk(mod):
        return mod.TrainHooks({"loss": loss}, recipe_json=_recipe(), total_steps=rc.steps,
                              levels=TIMESTRAL_KNOTS, cutoff=10**12, seed=1)

    _r0, m0 = _run(mk(L), tmp_path=tmp_path / "new", recipe=rc)
    _r1, m1 = _run(mk(gold), tmp_path=tmp_path / "old", recipe=rc, fin=gold.finetune,
                   sampler_cls=gold.MktSampler)
    _same(m0, m1)


# ── accum_steps ─────────────────────────────────────────────────────────────


def test_accum_steps_draws_k_batches_and_steps_once_on_their_mean(tmp_path):
    k, lr = 3, 1e-2
    rc = _rc({"scope": "full"}, accum_steps=k, steps=1, clip=10.0, ema_decay=0.0)
    snap = _train_snap(tmp_path)

    def optimizer(groups, info):
        return torch.optim.SGD(groups, lr=lr)

    def on_step(step, model, opt, info):          # the miner owns the (flat) schedule
        on_step.info = info

    torch.manual_seed(0)
    m = _Toy()
    start = {n: p.detach().clone() for n, p in m.named_parameters()}
    smp = L.MktSampler(rc, MC, snap, seed=1)
    res = L.finetune(m, _fwd(m), smp, rc, levels=TIMESTRAL_KNOTS, max_seconds=1e9,
                     clock=_clock(), hooks=_hooks({"optimizer": optimizer, "on_step": on_step},
                                                  rc))
    assert res.steps == 1
    assert res.real_samples + res.synthetic_samples == k * rc.batch
    assert on_step.info["step"] == 0

    # the expected update: the mean gradient of the same k batches
    torch.manual_seed(0)
    ref = _Toy()
    ref.load_state_dict({n: v for n, v in start.items()})
    s2 = L.MktSampler(rc, MC, snap, seed=1)
    s2.track_times = True                      # as on a hook leg
    sn = getattr(MC, "crps_scale", "seasonal_naive") == "seasonal_naive"
    total = None
    for _ in range(k):
        b = s2.batch(rc.batch)
        pred = _fwd(ref)(b.contexts, b.steps, b.past, b.known)
        part = L.quantile_loss(pred, b.targets, b.contexts, TIMESTRAL_KNOTS,
                               rc.quantile_weights, rc.coverage_penalty,
                               freq_minutes=(b.freq_minutes or None) if sn else None) / k
        total = part if total is None else total + part
    total.backward()
    gn = torch.nn.utils.clip_grad_norm_(list(ref.parameters()), 10.0)
    assert float(gn) < 10.0
    with torch.no_grad():
        for p in ref.parameters():
            p.sub_(p.grad, alpha=lr)
    _same(m, ref, exact=False)


def test_accum_steps_counts_optimizer_steps(tmp_path):
    r1, _ = _run(tmp_path=tmp_path / "a", recipe=_rc(steps=4))
    r2, _ = _run(tmp_path=tmp_path / "b", recipe=_rc(steps=4, accum_steps=2))
    assert r1.steps == r2.steps == 4
    assert r2.real_samples + r2.synthetic_samples == 2 * (r1.real_samples + r1.synthetic_samples)


# ── decay_to ────────────────────────────────────────────────────────────────


def test_decay_toward_start_is_adamw_decay_on_the_offset():
    a = torch.nn.Parameter(torch.tensor([2.0, -1.0]))
    b = torch.nn.Parameter(torch.tensor([3.0]))
    c = torch.nn.Parameter(torch.tensor([5.0]))
    for p in (a, b):
        p.grad = torch.ones_like(p)
    opt = torch.optim.SGD([{"params": [a, b, c], "lr": 0.1}], lr=0.1)
    opt.param_groups[0]["anchor_decay"] = 0.5
    anchor = {id(a): torch.tensor([1.0, 1.0])}
    L._decay_toward_start(opt, anchor)
    f = 0.05
    torch.testing.assert_close(a.detach(), torch.tensor([2.0 - f * 1.0, -1.0 - f * -2.0]))
    torch.testing.assert_close(b.detach(), torch.tensor([3.0 * (1 - f)]))      # no start: to 0
    assert float(c) == 5.0                                                      # no grad: skipped


def test_decay_to_base_is_a_no_op_without_weight_decay(tmp_path):
    for scope in ({"scope": "lora", "lora_rank": 2}, {"scope": "full"}):
        _r0, m0 = _run(tmp_path=tmp_path / f"a{scope['scope']}",
                       recipe=_rc(scope, weight_decay=0.0))
        _r1, m1 = _run(tmp_path=tmp_path / f"b{scope['scope']}",
                       recipe=_rc(scope, weight_decay=0.0, decay_to="base"))
        _same(m0, m1)


def test_decay_to_base_keeps_weights_nearer_the_start(tmp_path):
    torch.manual_seed(0)
    start = {n: p.detach().clone() for n, p in _Toy().named_parameters()}

    def dist(m):
        return sum(float((p.detach() - start[n]).square().sum())
                   for n, p in m.named_parameters())

    kw = {"weight_decay": 1.0, "ema_decay": 0.0, "steps": 8}
    _r0, m0 = _run(tmp_path=tmp_path / "zero", recipe=_rc({"scope": "full"}, **kw))
    _r1, m1 = _run(tmp_path=tmp_path / "base", recipe=_rc({"scope": "full"}, decay_to="base",
                                                          **kw))
    assert dist(m1) < dist(m0)


def test_decay_to_base_refuses_a_hook_optimizer(tmp_path):
    def optimizer(groups, info):
        return torch.optim.SGD(groups, lr=1e-3)

    rc = _rc(decay_to="base", weight_decay=0.1)
    with pytest.raises(L.MktLegError, match="decay_to"):
        _run(_hooks({"optimizer": optimizer}, rc), tmp_path=tmp_path, recipe=rc)


# ── the forward hook + base_params ──────────────────────────────────────────


def test_identity_forward_hook_is_the_builtin_leg(tmp_path):
    seen = {}

    def forward(fwd, context, steps, past, known, info):
        seen.setdefault("info", info)
        return fwd(context, steps, past, known)

    _r0, m0 = _run(tmp_path=tmp_path / "a")
    _r1, m1 = _run(_hooks({"forward": forward}), tmp_path=tmp_path / "b")
    _same(m0, m1, exact=False)        # the hook path builds AdamW over one param group
    info = seen["info"]
    assert info["eval_forward"] is None                  # the toy leg binds none
    torch.manual_seed(0)
    names = {n for n, _ in _Toy().named_parameters()}
    assert set(info["base_params"]) == names
    with pytest.raises(TypeError):
        info["base_params"]["head.weight"] = None


def test_base_params_anchor_an_l2_sp_loss(tmp_path):
    def param_groups(model, info):
        return [{"params": [p for p in model.parameters() if p.requires_grad]}]

    def loss(pred, target, context, info):
        base = L.quantile_loss(pred, target, context, info["levels"], (1.0,) * len(info["levels"]),
                               0.0)
        return base + 0.0 * sum(v.sum() for v in info["base_params"].values())

    rc = _rc({"scope": "full"})
    _r, m = _run(_hooks({"param_groups": param_groups, "loss": loss}, rc), tmp_path=tmp_path,
                 recipe=rc)
    assert all(torch.isfinite(p).all() for p in m.parameters())


@pytest.mark.parametrize("bad,match", [
    (lambda fwd, c, s, p, k, i: fwd(c, s, p, k)[:-1], "forward must return"),
    (lambda fwd, c, s, p, k, i: fwd(c, s, p, k).detach(), "no gradient"),
    (lambda fwd, c, s, p, k, i: np.zeros((len(c), s, 3)), "forward must return"),
])
def test_forward_hook_contract_violations_are_the_miners(tmp_path, bad, match):
    with pytest.raises(L.MktLegError, match=match):
        _run(_hooks({"forward": bad}), tmp_path=tmp_path)


# ── eval_forward_block = the verdict's forecast, differentiable ─────────────


def _tiny_fc():
    pytest.importorskip("timestral")
    from timestral.config import TimestralConfig
    from timestral.forecaster import TimestralForecaster
    from timestral.model import TimestralModel

    torch.manual_seed(0)
    config = TimestralConfig(patch_size=4, d_model=16, num_heads=2, mlp_hidden_dim=32,
                             block_schedule=("time", "time", "variate"),
                             quantile_knots=(0.1, 0.5, 0.9), block_size=4, context_length=64)
    return TimestralForecaster(TimestralModel(config))


@pytest.mark.parametrize("horizon", [4, 11, 12])
@pytest.mark.parametrize("covariates", ["none", "continuous", "binary"])
@pytest.mark.parametrize("nonneg", [False, True])
def test_eval_forward_block_matches_the_verdicts_forecast(horizon, covariates, nonneg):
    fc = _tiny_fc()
    rng = np.random.default_rng(0)
    contexts = rng.normal(size=(3, 64)).cumsum(-1)
    if nonneg:
        contexts[:2] = np.abs(contexts[:2])           # rows 0, 1 non-negative; row 2 mixed
    contexts[0, :7] = np.nan
    past = known = None
    if covariates != "none":
        past = rng.normal(size=(3, 1, 64))
        past[0, :1, :10] = np.nan
        known = rng.normal(size=(3, 1, 64 + horizon))
        if covariates == "binary":
            known = (known > 0).astype(np.float64)     # a 0 / 1 flag row: the adapter's path
    want = TA.TimestralQuantileForecaster(fc).forecast_batch(
        contexts, horizon, past_covariates=past, future_covariates=known)
    got = TA.eval_forward_block(fc, contexts, horizon, past_covariates=past,
                                known_covariates=known)
    np.testing.assert_allclose(got.detach().cpu().numpy().astype(np.float64), want,
                               rtol=1e-6, atol=1e-6)
    got.square().mean().backward()
    grads = [p.grad for p in fc.model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
