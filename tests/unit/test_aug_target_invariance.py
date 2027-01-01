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


# ── multi-transform builds (review P0 follow-up, 2027-01-01) ─────────────────
#
# build_copies used to move a parent whose draw was DROPPED on its target to
# the next transform, so which transform disguised a parent depended on the
# parent's target. A target-check drop now ends that parent's copy for the
# seed and uses the transform's slot.


def _mul(S, rng, pool=(), hist_len=None):
    a = float(rng.uniform(0.5, 2.0))
    return S * a, {"a": a}


def _add(S, rng, pool=(), hist_len=None):
    sd = np.nanstd(S[:, :int(hist_len)])
    return S + sd * float(rng.uniform(0.2, 0.5)), {}


def _pair():
    a = R.Transform(name="toy_a", origin="private", fn=_mul, history_levels=True)
    b = R.Transform(name="toy_b", origin="private", fn=_add, history_levels=True)
    return {"toy_a": a, "toy_b": b}


def _multi(reg, parents, *, n_per, trace=None):
    return R.build_copies(parents, transforms=[{"name": "toy_a", "seed": "a" * 64},
                                               {"name": "toy_b", "seed": "b" * 64}],
                          registry_of=reg, seed="c" * 64, n_per=n_per,
                          horizon_of=lambda w: int(np.shape(w["target"])[-1]),
                          max_history=None, min_finite_history=32, max_draws=16,
                          dataset_key=lambda w: ("d",), series_id=lambda w: w["series_id"],
                          label="t", levels="history", trace=trace)


def test_a_target_drop_ends_the_parents_copy_never_the_next_transform():
    reg = _pair()
    L, h = 300, 24
    Y = 50 + np.random.default_rng(0).normal(0, 1, (1, L + h))
    Y0 = Y.copy()
    Y0[:, L:] = 0.0
    assert [w["aug_family"] for w in _multi(reg, [_window(0, Y, L)], n_per=1)] == ["toy_a"]
    tr: list = []
    assert _multi(reg, [_window(0, Y0, L)], n_per=1, trace=tr) == []   # was ["toy_b"]
    assert [(n, ev[-1][0]) for _p, n, ev in tr] == [("toy_a", "drop")]


def test_a_drop_uses_its_slot_so_later_parents_keep_their_transform():
    reg = _pair()
    L, h = 300, 24
    rng = np.random.default_rng(1)
    ys = [50 + rng.normal(0, 1, (1, L + h)) for _ in range(8)]
    base = _multi(reg, [_window(i, y, L) for i, y in enumerate(ys)], n_per=4)
    fam = {w["parent"]: w["aug_family"] for w in base}
    zs = [y.copy() for y in ys]
    for i in (0, 3, 5):
        zs[i][:, L:] = 0.0
    sub = _multi(reg, [_window(i, y, L) for i, y in enumerate(zs)], n_per=4)
    got = {w["parent"]: w["aug_family"] for w in sub}
    assert set(got) <= set(fam)
    assert all(got[p] == fam[p] for p in got)                  # never a different transform
    assert any(fam[f"d:{i}"] == "toy_a" and f"d:{i}" not in got for i in (0, 3, 5))
    for w, v in zip(sorted(sub, key=lambda w: w["parent"]),
                    sorted([w for w in base if w["parent"] in got], key=lambda w: w["parent"]),
                    strict=True):
        assert np.array_equal(w["history"], v["history"], equal_nan=True)


def test_a_history_determined_miss_still_moves_on():
    reg = _pair()
    reg["toy_a"] = R.Transform(name="toy_a", origin="private", fn=_mul, history_levels=True,
                               min_length=10_000)                  # never applies
    L, h = 300, 24
    Y = 50 + np.random.default_rng(2).normal(0, 1, (1, L + h))
    assert [w["aug_family"] for w in _multi(reg, [_window(0, Y, L)], n_per=1)] == ["toy_b"]


def test_the_multi_transform_check_catches_the_old_fallthrough(monkeypatch):
    # the pre-fix builder (a drop moved on to the next transform) fails the
    # multi-transform check on an honest pair; the fixed one passes
    ts = list(_pair().values())
    assert R.target_invariance_set(ts, trials=16) == []
    fixed = R.build_copies

    def old(parents, **kw):
        out = []
        for p in parents:
            for d in kw["transforms"]:
                got = fixed([p], **{**kw, "transforms": [d], "n_per": 1})
                if got:
                    out += got
                    break
        return out

    monkeypatch.setattr(R, "build_copies", old)
    assert "assignment" in R.target_invariance_set(ts, trials=16)


def test_multi_transform_builds_of_honest_toys_and_recipes_are_invariant():
    ts = [_raw(n) for n in INVARIANT_NAMES]
    assert R.target_invariance_set(ts) == []
    assert R.target_invariance_set([R.PUBLIC["tsmix"], R.PUBLIC["tirex"], _raw("inv_mul")],
                                   trials=16) == []


def test_a_leaky_member_fails_the_multi_transform_check():
    assert R.target_invariance_set([_raw("inv_scale"), _raw("leak_raise")], trials=16)


def _copies_by_parent(wins):
    out = {}
    for w in wins:
        assert w["parent"] not in out                  # one copy per parent per seed
        out[w["parent"]] = w
    return out


def _zeroed(ws, every=2):
    out = []
    for i, w in enumerate(ws):
        w = dict(w)
        if i % every == 1:
            w["target"] = np.zeros_like(np.asarray(w["target"], dtype=np.float64))
        out.append(w)
    return out


def _check_lane(base, sub):
    a, b = _copies_by_parent(base), _copies_by_parent(sub)
    assert set(b) <= set(a)
    for p, w in b.items():
        assert w["aug_family"] == a[p]["aug_family"] and w["window_id"] == a[p]["window_id"]
        assert np.array_equal(np.asarray(w["history"]), np.asarray(a[p]["history"]),
                              equal_nan=True)
    assert set(a) - set(b)                             # some zeroed parents were dropped


def test_lane_d_hidden_copies_never_move_to_another_transform(tmp_path):
    from cascade.shared.config.lane_d import parse_lane_d
    from cascade.validator import lane_d_disguise as LD

    from .aug_private_fixture import SALT
    from .test_disguise_public_draw import _parents

    d = write_private_invariance(tmp_path / "p").resolve()
    cfg = parse_lane_d({"public_weight": 0.5, "disguise_mode": "enforce",
                        "disguise_families": ["tsmix", "tirex"], "disguise_hidden_k": 4,
                        "aug_private_dir": str(d)})
    from cascade.shared import disguise_hidden as HD

    h, why = HD.plan(cfg, block_hash="0x" + "1" * 64, seeds=1, lane="lane_d",
                     env={R.SALT_ENV: SALT})
    assert why == ""
    ps = _parents()
    kw = {"block_hash": "0x" + "1" * 64, "per_family": 0, "families": (),
          "max_history": 4096, "hidden": h}
    _check_lane(LD.build_disguised_windows(ps, **kw),
                LD.build_disguised_windows(_zeroed(ps), **kw))


def test_lane_b_hidden_copies_never_move_to_another_transform(tmp_path):
    from dataclasses import replace

    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch.config import ArchConfig
    from cascade.shared import disguise as D
    from cascade.shared import disguise_hidden as HD

    from .aug_private_fixture import SALT
    from .test_disguise_public_draw import _pubwin

    d = write_private_invariance(tmp_path / "p").resolve()
    cfg = replace(ArchConfig(), aug_private_dir=str(d), disguise_hidden_k=4)
    h, why = HD.plan(cfg, block_hash="0x" + "2" * 64, seeds=1, lane="lane_b",
                     env={R.SALT_ENV: SALT})
    assert why == ""
    rng = np.random.default_rng(4)
    pool = [_pubwin(i, rng) for i in range(80)]
    kw = {"taken": set(), "seed": 7, "block_hash": "0x" + "2" * 64, "settlement": 900,
          "families": (), "per_family": D.ALL_WINDOWS, "horizon": 16, "hidden": h}
    _check_lane(DR.build_windows(pool, **kw), DR.build_windows(_zeroed(pool), **kw))


# ── the public-family builders (review P0 follow-up 2, 2027-01-01) ───────────
#
# The same rule as build_copies: a target-check drop ends that parent's copy
# and uses up the slot, never the next family and never a later parent.
# ``T.dropped`` patched to False restores the old behaviour, which the check
# catches.

HB = "0x" + "5" * 64


def _ld_parents(rng, n=24):
    out = []
    for i in range(n):
        t = np.arange(400 + 32, dtype=np.float64)
        y = 20 + 3 * np.sin(2 * np.pi * t / 24.0 + i) + rng.normal(0, 0.5, t.size)
        src = "gift_eval_pretrain" if i % 2 else "rmisc"
        out.append({"window_id": f"{src}:s{i}:400:h32", "series_id": f"s{i}", "source": src,
                    "family": f"fam{i % 2}", "freq": "H", "seasonal_period": 24,
                    "history": y[:400], "target": y[400:]})
    return out


def _lb_parents(rng, n=24):
    out = []
    for i in range(n):
        t = np.arange(600 + 16, dtype=np.float64)
        s = 10 + np.sin(t / 9.0 + i) + rng.normal(0, 0.1, t.size)
        out.append({"window_id": f"time:u{i}:500:h16", "source": "time",
                    "family": f"ds{i % 2}", "series_id": f"u{i}", "history": s[:600],
                    "target": s[600:], "seasonal_period": 1, "h": 16})
    return out


def _ld_disguise(ws):
    from cascade.validator import lane_d_disguise as LD

    return LD.build_disguised_windows(ws, block_hash=HB, per_family=8,
                                      families=("tsmix", "tirex"), max_history=4096)


def _ld_aug(ws):
    from cascade.validator import lane_d_aug as LA

    return LA.build_aug_windows(ws, block_hash=HB, n=8, families=("tsmix", "tirex"),
                                max_history=4096)


def _lb_aug(ws):
    from cascade.laneb_arch import augment as AU

    return AU.augment_windows(ws, ws, block_hash=HB, settlement=900,
                              families=("tsmix", "tirex"), limit=8)


PUBLIC_BUILDERS = [(_ld_disguise, _ld_parents), (_ld_aug, _ld_parents), (_lb_aug, _lb_parents)]


@pytest.mark.parametrize("build,parents", PUBLIC_BUILDERS,
                         ids=["lane_d_disguise", "lane_d_aug", "lane_b_augment"])
def test_public_family_builders_never_move_a_copy_on_a_target_drop(build, parents):
    assert R.builder_invariance(build, parents) == []


@pytest.mark.parametrize("build,parents", PUBLIC_BUILDERS,
                         ids=["lane_d_disguise", "lane_d_aug", "lane_b_augment"])
def test_the_builder_check_catches_the_old_fallthrough(build, parents, monkeypatch):
    monkeypatch.setattr(T, "dropped", lambda ev: False)          # the pre-fix behaviour
    assert "assignment" in R.builder_invariance(build, parents)


def test_the_builder_check_holds_for_the_registry_builder_too():
    reg = _pair()

    def build(ws):
        return _multi(reg, ws, n_per=3)

    def parents(rng):
        L, h = 300, 24
        return [_window(i, 50 + rng.normal(0, 1, (1, L + h)), L) for i in range(8)]

    assert R.builder_invariance(build, parents) == []


def test_make_copy_public_trace_and_dropped():
    rng = np.random.default_rng(0)
    S = 10 + rng.normal(0, 1, (1, 324))
    tr: list = []
    assert T.make_copy("tirex", S, 300, np.random.default_rng(1), (), min_finite_history=32,
                       max_draws=16, trace=tr) is not None
    assert tr[0] == ("eligible", True) and tr[-1] == ("keep", "") and not T.dropped(tr)
    S0 = S.copy()
    S0[:, 300:] = np.nan                                         # an unscorable target
    tr = []
    assert T.make_copy("tirex", S0, 300, np.random.default_rng(1), (), min_finite_history=32,
                       max_draws=16, trace=tr) is None
    assert T.dropped(tr)
    a = T.make_copy("tsmix", S, 300, np.random.default_rng(2), (), min_finite_history=32,
                    max_draws=16, trace=(tr := []))
    assert a is None and tr == [("eligible", False)] and not T.dropped(tr)
