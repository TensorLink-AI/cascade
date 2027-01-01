"""The adaptive augmentation guard's registry (owner 2026-12-28): the private
plugin loader, the entry test (the outside honest panel, cascade/shared/
aug_honest.py), the salt and the salted draw, the copy builder. Numpy only."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from cascade.shared import aug_registry as R
from cascade.shared import aug_transforms as T

from .aug_private_fixture import SALT, write_private

SALT_B = bytes.fromhex(SALT)


def _win(i, C=1, n=300, h=32, src="gift", fam="a", nan=True):
    rng = np.random.default_rng(i)
    t = np.arange(n + h, dtype=np.float64)
    x = 10 + 2 * np.sin(2 * np.pi * t / 24)[None, :] + rng.normal(0, .3, (C, n + h)) + 0.01 * t
    if nan:
        x[:, 7] = np.nan
    return {"window_id": f"{src}:{fam}/{i}", "series_id": f"{src}-{fam}-{i}", "source": src,
            "family": fam, "seasonal_period": 24,
            "history": x[:, :n] if C > 1 else x[0, :n], "target": x[:, n:] if C > 1 else x[0, n:]}


def test_public_registry_is_the_12_26_transforms_bit_for_bit():
    w = _win(1)
    S, L = T.window_series(w)
    for name in T.FAMILIES:
        t = R.PUBLIC[name]
        assert t.origin == "public"
        pool = [T.window_series(_win(2))[0]] if name == "tsmix" else ()
        a = t.fn(S, np.random.default_rng(5), pool)
        b = T.apply(name, S, np.random.default_rng(5), pool)
        assert np.array_equal(a[0], b[0], equal_nan=True)
    assert R.PUBLIC["mvmix"].min_channels == 2 and R.PUBLIC["tsmix"].needs_pool
    assert R.registry(None) == R.PUBLIC


def test_private_dir_loads_and_is_hashed(tmp_path):
    d = write_private(tmp_path / "p")
    reg = R.load_private(d)
    assert sorted(reg.transforms) == ["boom", "borrow", "flip", "offset", "scale_noise", "trend"]
    assert all(t.origin == "private" for t in reg.transforms.values())
    assert reg.transforms["borrow"].needs_pool
    assert reg.sha256 == R.dir_sha256(d) and len(reg.sha256) == 64
    allr = R.registry(str(d))
    assert set(R.PUBLIC) <= set(allr)
    # a changed file changes the hash (box vs eval host check)
    (d / "toys.py").write_text((d / "toys.py").read_text() + "\n# edit\n")
    assert R.dir_sha256(d) != reg.sha256


@pytest.mark.parametrize("bad", ["group_writable", "file_world_writable", "public_name",
                                 "bad_name", "no_list", "dup", "manifest", "symlink"])
def test_private_dir_refusals(tmp_path, bad):
    d = write_private(tmp_path / "p")
    p = d / "toys.py"
    if bad == "group_writable":
        os.chmod(d, 0o770)
    elif bad == "file_world_writable":
        os.chmod(p, 0o666)
    elif bad == "public_name":
        p.write_text(p.read_text().replace('"name": "flip"', '"name": "tsmix"'))
    elif bad == "bad_name":
        p.write_text(p.read_text().replace('"name": "flip"', '"name": "Flip!"'))
    elif bad == "no_list":
        p.write_text("X = 1\n")
    elif bad == "dup":
        (d / "more.py").write_text(p.read_text())
        os.chmod(d / "more.py", 0o600)
    elif bad == "manifest":
        (d / "manifest.json").write_text(json.dumps({"schema": "x"}))
    elif bad == "symlink":
        (d / "link.py").symlink_to(p)
    with pytest.raises(R.PrivateDirError):
        R.load_private(d)


def test_entry_test_admits_only_passers(tmp_path):
    from cascade.shared.aug_honest import EntryRule

    reg = R.load_private(write_private(tmp_path / "p"))
    assert R.admitted(reg, EntryRule()) == ["borrow", "flip", "offset", "scale_noise", "trend"]
    assert R.admitted(reg, EntryRule(min_cuts=3)) == []          # the rule is the knobs
    assert R.admitted(reg, EntryRule(min_full_cuts=2)) == []
    ok = reg.manifest["transforms"]["flip"]
    assert R.entry_passes(ok, EntryRule())
    # a #1150 (v1) mean-CRPS entry test never admits
    v1 = {"entry_test": {"models": {"a": {"n": 60, "crps_parent": 1.0, "crps_aug": 1.0}}}}
    assert not R.entry_passes(v1, EntryRule())
    assert not R.entry_passes(None, EntryRule())
    assert not R.entry_passes({"entry_test": None}, EntryRule())


def test_salt_from_env_never_in_the_error():
    with pytest.raises(R.SaltError) as e:
        R.load_salt({})
    with pytest.raises(R.SaltError) as e2:
        R.load_salt({R.SALT_ENV: "shortsecretvalue"})
    assert "shortsecretvalue" not in str(e2.value) and R.SALT_ENV in str(e.value)
    assert R.load_salt({R.SALT_ENV: SALT}) == SALT_B
    assert R.load_salt({R.SALT_ENV: "x" * 40}) == b"x" * 40
    assert len(R.salt_id(SALT_B)) == 12 and SALT not in R.salt_id(SALT_B)


def test_the_draw_is_salted_and_deterministic():
    pool = [f"t{i}" for i in range(20)]
    a = R.draw_transforms(SALT_B, tag="x", block_hash="0x1", pool=pool, k=4)
    assert a == R.draw_transforms(SALT_B, tag="x", block_hash="0x1", pool=list(reversed(pool)),
                                  k=4)
    assert len(set(a)) == 4
    other = R.draw_transforms(b"y" * 32, tag="x", block_hash="0x1", pool=pool, k=4)
    nxt = R.draw_transforms(SALT_B, tag="x", block_hash="0x2", pool=pool, k=4)
    assert a != other or a != nxt
    assert len(R.draw_transforms(SALT_B, tag="x", block_hash="0x1", pool=pool[:2], k=4)) == 2
    s1 = R.transform_seed(SALT_B, tag="x", block_hash="0x1", name="t1")
    assert len(s1) == 64 and s1 != R.transform_seed(SALT_B, tag="x", block_hash="0x2", name="t1")


def _ts(names, sets=None):
    return [{"name": n, "set": (sets or {}).get(n, "main"),
             "seed": R.transform_seed(SALT_B, tag="t", block_hash="0xb", name=n)} for n in names]


def _build(parents, names, d, n_per=5, **kw):
    return R.build_copies(parents, transforms=_ts(names), registry_of=R.registry(str(d)),
                          seed="cd" * 32, n_per=n_per, horizon_of=lambda p: None,
                          max_history=4096, min_finite_history=32, max_draws=16,
                          dataset_key=lambda w: (w["source"], w["family"]),
                          series_id=lambda w: w["series_id"], **kw)


def test_copies_one_per_parent_whole_window_truth_exact(tmp_path):
    d = write_private(tmp_path / "p")
    parents = [_win(i) for i in range(30)] + [_win(100 + i, C=2) for i in range(10)]
    names = ["scale_noise", "offset", "flip", "trend", "borrow", "mvmix"]
    # the framework's whole-window mechanics (levels="whole", the 12-26 build)
    out = _build(parents, names, d, levels="whole")
    again = _build(parents, names, d, levels="whole")          # deterministic
    assert [w["window_id"] for w in out] == [w["window_id"] for w in again]
    assert all(np.array_equal(a["target"], b["target"], equal_nan=True)
               and np.array_equal(a["history"], b["history"], equal_nan=True)
               for a, b in zip(out, again, strict=True))
    by = {}
    for w in out:
        by.setdefault(w["aug_family"], []).append(w)
    assert {k: len(v) for k, v in by.items()} == {n: 5 for n in names}
    assert len({w["parent"] for w in out}) == len(out)          # no parent twice
    P = {p["window_id"]: p for p in parents}
    for w in by["offset"]:
        p = P[w["parent"]]
        S, L = T.window_series(p)
        X = np.concatenate([np.atleast_2d(w["history"]), np.atleast_2d(w["target"])], axis=1)
        delta = X - S
        # ONE map over the whole series: the history and the target moved alike
        assert np.allclose(np.nanmax(delta, axis=1), np.nanmin(delta, axis=1))
        assert np.isnan(X[:, 7]).all()                          # missing stays missing
    for w in by["mvmix"]:
        assert np.ndim(w["history"]) == 2
    assert all(w["window_id"] == f"augx|{w['parent']}|{w['aug_family']}" for w in out)


def test_a_broken_or_inapplicable_transform_yields_no_copy(tmp_path):
    d = write_private(tmp_path / "p")
    parents = [_win(i) for i in range(10)]
    assert _build(parents, ["boom"], d, levels="whole") == []
    assert _build(parents, ["mvmix"], d, levels="whole") == []   # univariate only
    one = [_win(1, src="s", fam="solo")]
    assert _build(one, ["borrow"], d, levels="whole") == []      # no partner
    with pytest.raises(ValueError):
        _build(parents, ["nope"], d)


def test_apply_checked_enforces_the_nan_rule():
    S = np.array([[1.0, np.nan, 3.0, 4.0]])
    t = R.Transform(name="fill", origin="private", fn=lambda S, rng, pool: (
        np.nan_to_num(S, nan=9.0), {}))
    X, _ = R.apply_checked(t, S, np.random.default_rng(0))
    assert np.isnan(X[0, 1]) and X[0, 0] == 1.0
    t2 = R.Transform(name="inf", origin="private", fn=lambda S, rng, pool: (S * np.inf, {}))
    assert R.apply_checked(t2, S, np.random.default_rng(0))[0] is None
    t3 = R.Transform(name="shape", origin="private", fn=lambda S, rng, pool: (S[:, :2], {}))
    assert R.apply_checked(t3, S, np.random.default_rng(0)) == (None, "shape")


# ── owner 2026-12-29: the levels come from the history (aug_transforms) ────


def test_public_copies_keep_their_history_when_only_the_target_changes():
    """R.make_copy (the adaptive guard's builder) with the scorers' default
    levels="history": a public transform's copy history does not move when
    only the parent's target does."""
    made = 0
    for i in range(20):
        w = _win(i, nan=False)
        w2 = {**w, "target": np.asarray(w["target"]) * 40.0 - 7.0}
        S, L = T.window_series(w)
        S2, _ = T.window_series(w2)
        for name in ("tsmix", "tirex"):
            t = R.PUBLIC[name]
            pool = [T.window_series(_win(100 + i, nan=False))[0]] if t.needs_pool else ()
            a = R.make_copy(t, S, L, np.random.default_rng(i), pool, min_finite_history=32,
                            max_draws=16)
            b = R.make_copy(t, S2, L, np.random.default_rng(i), pool, min_finite_history=32,
                            max_draws=16)
            if a is None or b is None:
                continue
            made += 1
            assert np.array_equal(a[0], b[0], equal_nan=True), (name, i)
    assert made >= 30


def test_a_private_transform_gets_the_cut_only_when_it_declares_history_levels():
    S = np.arange(1.0, 41.0)[None, :]
    seen = {}

    def fn(S, rng, pool, hist_len=None):
        seen["hist_len"] = hist_len
        return S * 2.0, {}

    old = R.Transform(name="old", origin="private", fn=lambda S, rng, pool: (S * 2.0, {}))
    new = R.Transform(name="new", origin="private", fn=fn, history_levels=True)
    assert R.make_copy(old, S, 30, np.random.default_rng(0), min_finite_history=8,
                       max_draws=2) is not None                  # called as before
    assert R.make_copy(new, S, 30, np.random.default_rng(0), min_finite_history=8,
                       max_draws=2) is not None and seen["hist_len"] == 30
    R.make_copy(new, S, 30, np.random.default_rng(0), min_finite_history=8, max_draws=2,
                levels="whole")
    assert seen["hist_len"] is None
    assert R.PUBLIC["tirex"].history_levels and not old.history_levels
