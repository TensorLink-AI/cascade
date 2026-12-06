"""MarketCast train hook — the TORCH-backed loop (GPU pod / dev box only;
never run on the prod validator box). The hook is faked in-process here (a
stand-in with the :class:`~cascade.trainer.train_hook.HookSession`
interface) to check the trusted loop's arithmetic; the real sandbox is
covered torch-free in ``test_marketcast_train_hook.py``."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cascade.shared.marketcast_recipe import parse_marketcast_recipe  # noqa: E402
from cascade.trainer import marketcast_leg as L  # noqa: E402
from cascade.trainer import train_hook as H  # noqa: E402
from tests.unit.test_marketcast_train_hook import (  # noqa: E402
    DAY,
    HOOK,
    MC,
    T0,
    _recipe,
    _snap,
)


class FakeHook:
    """The loss is the built-in pinball (computed in numpy, gradient by
    torch here) — so a hook leg must train exactly like the built-in leg up
    to float64 vs model-dtype rounding."""

    def __init__(self, transform=None) -> None:
        self.functions = ("loss_and_grad",) + (("transform",) if transform else ())
        self._t = transform
        self.noted = 0
        self.calls = 0
        self.input_digest = "fake"

    @property
    def has_transform(self):
        return self._t is not None

    def note_batch(self, c, y, t_end, info, *, cutoff):
        H.assert_times_before(t_end, cutoff)
        self.noted += 1

    def transform(self, c, y, t_end, info, *, cutoff):
        H.assert_times_before(t_end, cutoff)
        return self._t(c, y)

    def loss(self, pred, target, context, t_end, info, *, cutoff):
        H.assert_times_before(t_end, cutoff)
        self.calls += 1
        p = torch.tensor(pred, dtype=torch.float64, requires_grad=True)
        val = L.quantile_loss(p, target, context, info["levels"], [1.0] * len(info["levels"]))
        val.backward()
        return float(val.detach()), p.grad.numpy()


def test_hook_part_backprops_exactly_the_hook_gradient():
    pred = torch.randn(2, 3, 4, dtype=torch.float32, requires_grad=True)
    g = np.random.default_rng(0).normal(size=(2, 3, 4))

    class G:
        has_transform = False

        def loss(self, p, y, c, t, info, *, cutoff):
            return 7.25, g

    b = L.Batch("returns", "1m", 3, np.ones((2, 8)), np.zeros((2, 3)), None, None, 0, 1)
    part = L._hook_part(G(), pred, b, 0, 2, np.array([T0, T0]), {"samples": [{}, {}]},
                        T0 + 60, 0)
    assert float(part) == pytest.approx(7.25)
    part.backward()
    np.testing.assert_allclose(pred.grad.numpy(), g.astype(np.float32), rtol=1e-6)


def test_nonfinite_forecast_fault_split():
    pred = torch.full((1, 1, 1), float("nan"))
    b = L.Batch("returns", "1m", 1, np.ones((1, 8)), np.zeros((1, 1)), None, None, 0, 1)

    class NoT:
        has_transform = False

    class WithT:
        has_transform = True

    with pytest.raises(L.MktNonFiniteTraining):
        L._hook_part(NoT(), pred, b, 0, 1, np.array([T0]), {"samples": [{}]}, T0 + 60, 0)
    with pytest.raises(L.MktLegError):
        L._hook_part(WithT(), pred, b, 0, 1, np.array([T0]), {"samples": [{}]}, T0 + 60, 0)


def _tiny_model():
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(8, 3 * 21)

    return M()


def test_finetune_with_a_hook_matches_the_builtin_loss(tmp_path):
    snap = _snap(tmp_path, minutes=2880)
    rc = parse_marketcast_recipe(_recipe(covariates=[], augmentations=[],
                                         objective={"suite_weights": {"returns": 1.0}},
                                         optimizer={"lr": 1e-3, "schedule": "constant",
                                                    "warmup_fraction": 0.0, "steps": 3,
                                                    "batch": 4, "weight_decay": 0.0,
                                                    "clip": 1.0}, trainable={"scope": "full"},
                                         train_hook=HOOK), MC,
                                 allow_train_hook=True, has_train_hook=True)
    levels = tuple(MC.quantile_knots)

    def run(hook):
        torch.manual_seed(0)
        lin = torch.nn.Linear(8, len(levels))
        model = torch.nn.Module()
        model.lin = lin

        def fwd(ctx, steps, past, known):
            x = torch.nan_to_num(torch.as_tensor(ctx, dtype=torch.float32)[:, -8:])
            return model.lin(x)[:, None, :].expand(-1, steps, -1)

        import cascade.eval.timestral_adapter as TA
        orig = TA.select_trainable
        TA.select_trainable = lambda m, *a, **k: list(m.parameters())
        try:
            s = L.MktSampler(rc, MC, snap, seed=1)
            kw = {"hook": hook, "hook_cutoff": T0 + 2 * DAY} if hook is not None else {}
            r = L.finetune(model, fwd, s, rc, levels=levels, max_seconds=60, **kw)
        finally:
            TA.select_trainable = orig
        return r, [p.detach().clone() for p in model.parameters()]

    hook = FakeHook()
    r_hook, w_hook = run(hook)
    assert hook.noted == 3 and hook.calls >= 3 and r_hook.steps == 3
    r_ref, w_ref = run(None)
    for a, b in zip(w_hook, w_ref, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_finetune_refuses_a_hook_without_a_cutoff(tmp_path):
    snap = _snap(tmp_path, minutes=2880)
    rc = parse_marketcast_recipe(_recipe(covariates=[]), MC)
    with pytest.raises(ValueError, match="cutoff"):
        L.finetune(torch.nn.Linear(1, 1), None, L.MktSampler(rc, MC, snap, seed=1), rc,
                   levels=(0.5,), max_seconds=1, hook=FakeHook())


def test_run_mkt_leg_hook_digest_and_meta(tmp_path, monkeypatch):
    """With a hook: the snapshot is clip-checked, data_digest is the hook
    digest and the meta carries the additive train_hook block; without one
    nothing changes."""
    import cascade.eval.timestral_adapter as TA

    snap = _snap(tmp_path, minutes=2880)
    rc = parse_marketcast_recipe(_recipe(covariates=[]), MC)
    seen = {}

    def fake_finetune(*a, **k):
        seen.update(k)
        return L.FinetuneResult(1, 0.5, 0.1, 0, 4)

    def fake_export(model, out_dir, *, base_dir, meta):
        seen["meta"] = meta
        return "c" * 64

    monkeypatch.setattr(L, "finetune", fake_finetune)
    monkeypatch.setattr(TA, "export_checkpoint", fake_export)
    fc = type("F", (), {"model": torch.nn.Linear(1, 1)})()
    res = L.run_mkt_leg(recipe=rc, mc=MC, base_dir=tmp_path, base_fc_inner=fc,
                        train_snap=snap, out_dir=tmp_path / "o", seed=1, max_seconds=1)
    assert res["data_digest"] == snap.digest and "train_hook" not in seen["meta"]
    assert "hook" not in seen
    hook = FakeHook()
    res = L.run_mkt_leg(recipe=rc, mc=MC, base_dir=tmp_path, base_fc_inner=fc,
                        train_snap=snap, out_dir=tmp_path / "o", seed=1, max_seconds=1,
                        hook=hook, hook_cutoff=T0 + 2 * DAY, hook_sha256="ab" * 32)
    assert res["data_digest"] == H.hook_data_digest(snap.digest, T0 + 2 * DAY, "ab" * 32,
                                                    "fake")
    assert seen["meta"]["train_hook"]["train_py_sha256"] == "ab" * 32
    with pytest.raises(H.TrainHookInfraError):
        L.run_mkt_leg(recipe=rc, mc=MC, base_dir=tmp_path, base_fc_inner=fc,
                      train_snap=snap, out_dir=tmp_path / "o", seed=1, max_seconds=1,
                      hook=hook, hook_cutoff=T0 + DAY, hook_sha256="ab" * 32)
