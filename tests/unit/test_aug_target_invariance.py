"""The END-TO-END target-invariance check of the private augmentation
registry (review P0, 2027-01-01): the 12-29 leak test compared one draw and
skipped a trial when either draw failed, while the production builder
(:func:`cascade.shared.aug_registry.build_copies` -> ``make_copy``) REDRAWS
from the same generator. A transform whose failures or generator use depend
on the target passed it and still leaked. Toy registry only
(``aug_private_fixture.write_private_invariance``). Numpy only."""

from __future__ import annotations

import numpy as np
import pytest

from cascade.shared import aug_registry as R
from cascade.shared import aug_transforms as T
from cascade.shared.aug_honest import EntryRule

from .aug_private_fixture import (
    INVARIANT_NAMES,
    LEAKY_NAMES,
    write_private,
    write_private_invariance,
)


def _old_single_draw_leaks(t: R.Transform, trials: int = 64, seed: int = 20261229) -> bool:
    """The 12-29 test as it was on main before this change (one draw per
    side, a trial skipped when either draw fails): kept HERE only, to show
    what it missed."""
    rng = np.random.default_rng(seed)
    ran = 0
    for k in range(trials):
        C = max(int(t.min_channels), 1 + int(rng.integers(0, 3)))
        h = int(rng.integers(1, 97))
        N = max(int(rng.integers(128, 1025)), int(t.min_length)) + h
        L = N - h
        tt = np.arange(N, dtype=np.float64)
        shape = int(rng.integers(0, 3))
        base = (np.sin(2 * np.pi * tt / float(rng.integers(5, 60))) if shape == 0 else
                np.cumsum(rng.normal(0, 1, N)) if shape == 1 else
                np.exp(np.sin(tt / 17.0)) * (1 + tt / N))
        S = (float(rng.uniform(-5, 50)) + float(rng.uniform(0.5, 5.0)) * base[None, :]
             * np.arange(1, C + 1)[:, None] + rng.normal(0, 0.5, (C, N)))
        miss = rng.random((C, L)) < float(rng.uniform(0.0, 0.3))
        S[:, :L][miss] = np.nan
        S2 = S.copy()
        S2[:, L:] = S[:, L:][:, ::-1] * float(rng.uniform(-3, 3)) + float(rng.uniform(-9, 9)) \
            + rng.normal(0, 2.0, (C, h))
        pool = pool2 = ()
        if t.needs_pool:
            parts = []
            for j in range(3):
                hp = int(rng.integers(1, 2 * h + 2))
                y = 10.0 + rng.normal(0, 1.0, (C, L + hp))
                parts.append({"window_id": f"p{j}", "history": y[:, :L], "target": y[:, L:]})
            parts2 = [{**w, "target": np.asarray(w["target"]) * -2.0 + 30.0} for w in parts]
            pool, pool2 = T.WindowPool(parts), T.WindowPool(parts2)
        X1, _ = R.apply_checked(t, S, np.random.default_rng(1000 + k), pool, L)
        X2, _ = R.apply_checked(t, S2, np.random.default_rng(1000 + k), pool2, L)
        if X1 is None or X2 is None:
            continue
        ran += 1
        if not np.array_equal(X1[:, :L], X2[:, :L], equal_nan=True):
            return True
    return ran == 0


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    return R.load_private(write_private_invariance(tmp_path_factory.mktemp("inv") / "p"))


def _raw(name):
    """The toy transform as DECLARED (the registry demotes the leaky ones)."""
    import importlib.util

    from . import aug_private_fixture as F

    spec = importlib.util.spec_from_loader("_inv_toy", loader=None)
    mod = importlib.util.module_from_spec(spec)
    exec(F.INVARIANCE_PLUGIN, mod.__dict__)  # noqa: S102 — the repo's own toy fixture
    d = {x["name"]: x for x in mod.TRANSFORMS}[name]
    return R.Transform(name=name, origin="private", fn=d["fn"],
                       needs_pool=bool(d.get("needs_pool")), history_levels=True)


def _window(i, Y, L, sid=None):
    return {"window_id": f"d:{i}", "series_id": sid or f"s{i}", "source": "d", "family": "f",
            "seasonal_period": 1, "history": Y[:, :L], "target": Y[:, L:]}


def _build(t, parents, partners, *, trace=None, n_per=1, mfh=32):
    return R.build_copies(parents, transforms=[{"name": t.name, "seed": "c" * 64}],
                          registry_of={t.name: t}, seed="d" * 64, n_per=n_per,
                          horizon_of=lambda w: int(np.shape(w["target"])[-1]),
                          max_history=None, min_finite_history=mfh, max_draws=16,
                          dataset_key=lambda w: ("d",), series_id=lambda w: w["series_id"],
                          partners=partners, label="t", levels="history", trace=trace)


# ── the blind spot is real ───────────────────────────────────────────────────


@pytest.mark.parametrize("name", LEAKY_NAMES)
def test_each_blind_spot_toy_passes_the_old_test_but_its_built_copy_moves(name):
    t = _raw(name)
    assert not _old_single_draw_leaks(t), "the toy must sit in the old test's blind spot"
    assert R.target_invariance(t), "the end-to-end check must catch it"
    assert R.leaks_target(t)


def test_the_production_builder_really_moves_a_blind_spot_copy():
    # leak_raise through build_copies: the same parent, seed and history,
    # only the target substituted, gives a DIFFERENT kept history
    t = _raw("leak_raise")
    moved = 0
    for k in range(60):
        g = np.random.default_rng(k)
        L, h = 300, 24
        Y = 20 + np.cumsum(g.normal(0, 1, (1, L + h)), axis=1)
        Y2 = Y.copy()
        Y2[:, L:] += g.uniform(-15, 15)
        a = _build(t, [_window(k, Y, L)], [_window(k, Y, L)])
        b = _build(t, [_window(k, Y2, L)], [_window(k, Y2, L)])
        if a and b and not np.array_equal(a[0]["history"], b[0]["history"], equal_nan=True):
            moved += 1
    assert moved > 0


# ── honest transforms and composed recipes pass ──────────────────────────────


@pytest.mark.parametrize("name", INVARIANT_NAMES)
def test_honest_single_maps_and_composed_recipes_are_invariant(name):
    assert R.target_invariance(_raw(name)) == []


@pytest.mark.parametrize("name", sorted(R.PUBLIC))
def test_the_public_families_are_invariant_end_to_end(name):
    assert R.target_invariance(R.PUBLIC[name]) == []


def test_the_existing_toy_registry_stays_admitted(tmp_path):
    reg = R.load_private(write_private(tmp_path / "p"))
    assert reg.leaky == ()
    assert R.disguise_pool(reg, EntryRule()) == ["borrow", "flip", "offset", "scale_noise",
                                                 "trend"]


# ── admission uses the end-to-end check ─────────────────────────────────────


def test_admission_demotes_every_blind_spot_transform(toy):
    assert toy.leaky == LEAKY_NAMES
    for n in LEAKY_NAMES:
        assert not toy.transforms[n].history_levels
    for n in INVARIANT_NAMES:
        assert toy.transforms[n].history_levels
    assert R.admitted(toy, EntryRule()) == sorted((*INVARIANT_NAMES, *LEAKY_NAMES))
    assert R.disguise_pool(toy, EntryRule()) == list(INVARIANT_NAMES)


def test_a_history_level_build_refuses_a_demoted_transform(toy):
    reg = R.registry(toy.root)
    rng = np.random.default_rng(0)
    Y = 10 + rng.normal(0, 1, (1, 324))
    for n in LEAKY_NAMES:
        with pytest.raises(R.PrivateDirError):
            _build(reg[n], [_window(0, Y, 300)], [_window(0, Y, 300)])


# ── the rules, one by one ────────────────────────────────────────────────────


def test_a_target_check_may_drop_a_copy_never_redraw_it():
    # the same draw kept on one target, dropped (an all-zero target) on
    # another: allowed; every earlier decision identical
    def mul(S, rng, pool=(), hist_len=None):
        a = float(rng.uniform(0.5, 2.0))
        return S * a, {"a": a}

    t = R.Transform(name="toy_mul", origin="private", fn=mul, history_levels=True)
    rng = np.random.default_rng(3)
    L, h = 300, 24
    Y = 50 + rng.normal(0, 1, (1, L + h))
    Y2 = Y.copy()
    Y2[:, L:] = 0.0
    runs = []
    for series in (Y, Y2):
        calls, trace = [], []
        tt = R._traced(t, L, calls)
        ws = [_window(0, series, L)]
        runs.append((_build(tt, ws, ws, trace=trace), trace, calls))
    assert runs[0][1][0][2][-1] == ("keep", "")
    assert runs[1][1][0][2][-1] == ("drop", "target_unscorable")
    assert runs[0][0] and not runs[1][0]
    assert R._invariance_diff(runs[0], runs[1]) is None


def test_a_target_keyed_redraw_is_an_attempts_violation():
    t = _raw("leak_inf")
    assert "attempts" in R.target_invariance(t)


def test_target_keyed_generator_use_and_partner_reads_are_caught():
    assert R.target_invariance(_raw("leak_rng"))
    assert "partners" in R.target_invariance(_raw("leak_partner"))


def test_a_transform_that_never_builds_fails_closed():
    def never(S, rng, pool=(), hist_len=None):
        raise ValueError("no")

    t = R.Transform(name="toy_never", origin="private", fn=never, history_levels=True)
    assert R.target_invariance(t, trials=4) == ["no_copy"]


def test_the_check_is_deterministic():
    t = _raw("leak_rng")
    assert R.target_invariance(t, trials=16) == R.target_invariance(t, trials=16)


# ── the trace never changes what production builds ──────────────────────────


def test_the_trace_hook_changes_nothing(tmp_path):
    reg = R.registry(str(write_private(tmp_path / "p")))
    rng = np.random.default_rng(7)
    ws = [_window(i, 10 + rng.normal(0, 1, (1, 324)), 300) for i in range(8)]
    for n in ("borrow", "flip", "scale_noise", "trend"):
        a = _build(reg[n], ws, ws, n_per=8)
        tr: list = []
        b = _build(reg[n], ws, ws, n_per=8, trace=tr)
        assert [w["window_id"] for w in a] == [w["window_id"] for w in b]
        for x, y in zip(a, b, strict=True):
            assert np.array_equal(x["history"], y["history"], equal_nan=True)
            assert np.array_equal(x["target"], y["target"], equal_nan=True)
        assert tr and all(ev[0] == ("eligible", True) for _p, _n, ev in tr)


def test_make_copy_trace_names_each_decision():
    calls = {"n": 0}

    def flaky(S, rng, pool=(), hist_len=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("first")
        if calls["n"] == 2:
            return S.copy(), {}                    # unchanged: a history redraw
        return S * float(rng.uniform(1.5, 2.0)), {}

    t = R.Transform(name="toy_flaky", origin="private", fn=flaky, history_levels=True)
    rng = np.random.default_rng(0)
    S = 10 + rng.normal(0, 1, (1, 324))
    tr: list = []
    assert R.make_copy(t, S, 300, np.random.default_rng(1), (), min_finite_history=32,
                       max_draws=16, trace=tr) is not None
    assert tr == [("eligible", True), ("failed", "raised ValueError"),
                  ("redraw", "unchanged"), ("keep", "")]


def test_the_check_covers_both_lanes_copy_rules():
    from cascade.laneb_arch import augment as LB
    from cascade.validator import lane_d_aug as LD

    assert {LD.MIN_FINITE_HISTORY, LB.MIN_FINITE_HISTORY} <= set(R.LEAK_TEST_MIN_FINITE_HISTORY)
    assert LD.MAX_DRAWS == LB.MAX_DRAWS == R.LEAK_TEST_MAX_DRAWS
