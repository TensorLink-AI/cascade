"""The disguise duel rule (owner 2026-12-29 ~12:00-13:40 UTC; cascade/shared/
disguise.py, disguise_hidden.py, aug_registry.py, validator/lane_d_disguise.py,
laneb_arch/disguise.py): one rule in both lanes, the per-window statistic in
Timestral units, a 3% bar, hidden private disguises (synthetic dummy
transforms here; P-labels only outside the private dir), a 3-seed majority
retro, and the review fixes. Torch-free."""

from __future__ import annotations

import json
import math
import os
import tomllib
from pathlib import Path

import numpy as np
import pytest

from cascade.eval.bootstrap import clamped_log_ratios
from cascade.shared import aug_registry as R
from cascade.shared import disguise as D
from cascade.shared import disguise_hidden as HD
from cascade.validator import lane_d_disguise as LD

REPO = Path(__file__).resolve().parents[2]
HASH = "0x" + "77" * 32


# ── the statistic ───────────────────────────────────────────────────────────


def _rows(rng, n, lo=0.5, hi=2.0):
    s = rng.uniform(lo, hi, n)
    return s, s * rng.uniform(0.8, 1.2, n)


def test_the_statistic_is_the_floored_timestral_difference_clipped_at_log_2():
    rng = np.random.default_rng(1)
    bar, mem, ref = _rows(rng, 400), _rows(rng, 400), _rows(rng, 400, 0.2, 3.0)
    x = D.timestral_x(bar, mem, ref)
    so, sc, st = (np.sqrt(a * b) for a, b in (bar, mem, ref))
    d = np.maximum(st, D.REF_FLOOR * np.maximum(so, sc))
    want = np.clip(np.minimum(so / d, D.RATIO_CAP) - np.minimum(sc / d, D.RATIO_CAP),
                   -math.log(2), math.log(2))
    assert np.allclose(x, want, rtol=0, atol=1e-12)
    assert math.log(2.0) == D.X_CLIP and np.abs(x).max() <= D.X_CLIP
    # antisymmetric
    assert np.allclose(D.timestral_x(mem, bar, ref), -x, atol=1e-12)


def test_the_encoded_rows_give_the_released_checkers_arithmetic_bit_for_bit():
    """The frozen checker re-derives clamped_log_ratios(encoded bar, encoded
    member, floor 0.5): the statistic is defined through exactly that."""
    rng = np.random.default_rng(2)
    bar, mem, ref = _rows(rng, 300), _rows(rng, 300), _rows(rng, 300)
    sc = D.models_scale([bar, mem])
    eb, em = D.encode(*bar, *ref, sc), D.encode(*mem, *ref, sc)
    assert np.array_equal(D.timestral_x(bar, mem, ref, sc),
                          clamped_log_ratios(*eb, *em, floor=0.5))
    # every encoded value is finite and above the checker's log floors
    for e in (*eb, *em):
        assert np.all(np.isfinite(e)) and e.min() >= math.exp(-1) - 1e-15
    # near-perfect Timestral: the floor caps the unit (no hair-trigger clip)
    tiny = (np.full(300, 1e-12), np.full(300, 1e-9))
    x = D.timestral_x(bar, (bar[0] * 1.001, bar[1] * 1.001), tiny)
    assert np.abs(x).max() < 0.02


def test_a_bars_unscored_copy_is_its_loss_at_the_clip():
    bar = (np.array([1.0, np.nan, 1.0]), np.array([1.0, np.nan, 1.0]))
    mem = (np.array([1.0, 2.0, 0.9]), np.array([1.0, 2.0, 0.9]))
    ref = (np.ones(3), np.ones(3))
    x = D.timestral_x(bar, mem, ref)
    assert x[0] == 0.0 and x[1] == pytest.approx(D.X_CLIP) and x[2] > 0


def test_majority_is_two_of_three():
    assert D.majority([True, True, False]) and not D.majority([True, False, False])
    assert D.majority([True]) and not D.majority([]) and not D.majority([False])


def test_the_chained_live_variance_sums_the_chain_and_widens_the_lcb():
    crowns = [{"challenger": "a", "opponent": "g"}, {"challenger": "b", "opponent": "a"},
              {"challenger": "c", "opponent": "b"}]
    paths = D.chain_paths(crowns, genesis="g")
    var = {"a": 0.01, "b": 0.04, "c": 0.09}
    assert D.shift_var(paths, var, "b", "a") == pytest.approx(0.04)
    assert D.shift_var(paths, var, "c", "a") == pytest.approx(0.13)
    assert D.widen_lcb(0.05, 0.03, 0.0, alpha=0.05) == 0.03
    w = D.widen_lcb(0.05, 0.03, 0.02, alpha=0.05)
    assert w < 0.03
    paths = D.chain_paths(crowns, genesis="g", direct=lambda d: 0.1 if d == "b" else None)
    assert paths["c"] == {"c", "direct:b"}


# ── config ──────────────────────────────────────────────────────────────────


RULE = {"disguise_margin": 0.03, "disguise_hidden_k": 3, "disguise_retro_seeds": 5,
        "disguise_retro_shadow_every": 4, "disguise_retro_max_attempts": 6,
        "disguise_windows_per_family": 700, "disguise_retro_max_boundaries": 6}


def test_lane_d_knobs_parse_through_the_chain_loader_and_round_trip():
    from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d
    from cascade.shared.config.loader import load_chain_config
    from cascade.validator.lane_d import _params, lane_d_config_from_record, lane_d_config_record

    d = LaneDConfig()
    assert (d.disguise_margin, d.disguise_hidden_k, d.disguise_retro_seeds,
            d.disguise_retro_shadow_every, d.disguise_retro_max_attempts,
            d.disguise_windows_per_family) == (0.03, 4, 3, 0, 8, 1000)
    raw = tomllib.loads((REPO / "chain.toml").read_text(encoding="utf-8"))
    raw.setdefault("lane_d", {}).update({**RULE, "disguise_mode": "shadow"})
    ld = load_chain_config(raw=raw).lane_d
    assert {k: getattr(ld, k) for k in RULE} == RULE
    # main-only: out of the judge request and the signed params
    off = parse_lane_d({"public_weight": 0.5})
    on = parse_lane_d({"public_weight": 0.5, **RULE, "disguise_mode": "enforce"})
    assert lane_d_config_record(off) == lane_d_config_record(on)
    assert lane_d_config_from_record(lane_d_config_record(on)) == off
    assert _params(off) == _params(on)


@pytest.mark.parametrize("bad", [{"disguise_margin": 1.0}, {"disguise_hidden_k": 99},
                                 {"disguise_retro_seeds": 0},
                                 {"disguise_retro_max_attempts": 0},
                                 {"disguise_retro_max_boundaries": 0},
                                 {"disguise_retro_shadow_every": -1},
                                 {"disguise_mode": "shadow", "disguise_floor_reference": ""}])
def test_lane_d_bad_rule_knobs_are_refused(bad):
    from cascade.shared.config.lane_d import parse_lane_d

    with pytest.raises(ValueError, match="disguise_"):
        parse_lane_d({"public_weight": 0.5, **bad})


def test_lane_b_knobs_parse_from_the_file_and_round_trip(tmp_path):
    from cascade.laneb_arch.config import ArchConfig, load_arch_config

    c = ArchConfig()
    assert (c.disguise_margin, c.disguise_hidden_k, c.disguise_retro_seeds,
            c.disguise_retro_max_attempts, c.disguise_windows_per_family) == (0.03, 4, 3, 8, 1000)
    raw = {k: v for k, v in RULE.items() if k != "disguise_retro_shadow_every"}
    p = tmp_path / "laneb_arch.toml"
    p.write_text("[lane_b_arch]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in raw.items()))
    got = load_arch_config(p)
    assert {k: getattr(got, k) for k in raw} == raw
    p.write_text("[lane_b_arch]\n" + "".join(f"{k} = {json.dumps(getattr(got, k))}\n"
                                             for k in raw))
    assert load_arch_config(p) == got
    for bad in ({"disguise_margin": -0.1}, {"disguise_hidden_k": -1},
                {"disguise_retro_seeds": 10}, {"disguise_retro_max_boundaries": 0},
                {"disguise_mode": "shadow", "disguise_floor_reference": ""}):
        p.write_text("[lane_b_arch]\n" + "".join(f"{k} = {json.dumps(v)}\n"
                                                 for k, v in bad.items()))
        with pytest.raises(ValueError):
            load_arch_config(p)


def test_the_effective_bar_and_clip_must_be_the_rules():
    from cascade.shared.config.lane_d import parse_lane_d

    flat = parse_lane_d({"public_weight": 0.5, "d_margin": 0.03, "d_margin_start": 0.03})
    assert LD.bar_problem(flat, 0) is None and LD.bar_problem(flat, 50) is None
    decay = parse_lane_d({"public_weight": 0.5})          # 0.03 -> 0.01 over 32
    assert LD.bar_problem(decay, 0) is None and "crown bar" in LD.bar_problem(decay, 5)
    wide = parse_lane_d({"public_weight": 0.5, "d_margin": 0.03, "d_margin_start": 0.03,
                         "window_ratio_floor": 0.4})
    assert "window_ratio_floor" in LD.bar_problem(wide, 0)


# ── the registry: history-only, the leak test, the hidden draws ─────────────


def _hist_levels(S, rng, pool=(), hist_len=None):
    L = int(hist_len)
    m = np.nanmean(S[:, :L], axis=1, keepdims=True)
    return S * rng.uniform(0.8, 1.2) + 0.1 * m, {"k": "scale"}


def _leaky(S, rng, pool=(), hist_len=None):
    m = np.nanmean(S, axis=1, keepdims=True)              # the WHOLE window: leaks
    return S - m * rng.uniform(0.1, 0.2), {"k": "centre"}


def test_the_leak_test_catches_a_whole_window_level_and_admits_history_levels():
    good = R.Transform(name="dummy_a", origin="private", fn=_hist_levels, history_levels=True)
    bad = R.Transform(name="dummy_b", origin="private", fn=_leaky, history_levels=True)
    assert not R.leaks_target(good) and R.leaks_target(bad)


def test_a_history_level_build_refuses_a_transform_that_is_not_history_only():
    t = R.Transform(name="dummy_c", origin="private", fn=_hist_levels, history_levels=False)
    with pytest.raises(R.PrivateDirError, match="#0"):
        R.history_only({"dummy_c": t}, ["dummy_c"])
    rng = np.random.default_rng(0)
    p = {"window_id": "w0", "history": rng.normal(10, 1, 300), "target": rng.normal(10, 1, 24),
         "source": "s", "family": "f", "seasonal_period": 1}
    with pytest.raises(R.PrivateDirError):
        R.build_copies([p], transforms=[{"name": "dummy_c", "seed": "a" * 64}],
                       registry_of={"dummy_c": t}, seed="b" * 64, n_per=1,
                       horizon_of=lambda w: 24, max_history=None, min_finite_history=16,
                       max_draws=4, dataset_key=lambda w: ("s", "f"),
                       series_id=lambda w: w["window_id"], levels="history")


PLUGIN = '''
import numpy as np


def good(S, rng, pool=(), hist_len=None):
    L = int(hist_len)
    m = np.nanmean(S[:, :L], axis=1, keepdims=True)
    return S * rng.uniform(0.8, 1.2) + 0.1 * m, {}


def good2(S, rng, pool=(), hist_len=None):
    L = int(hist_len)
    sd = np.nanstd(S[:, :L], axis=1, keepdims=True)
    return S + sd * rng.uniform(0.1, 0.3), {}


def leaky(S, rng, pool=(), hist_len=None):
    return S - np.nanmean(S, axis=1, keepdims=True) * rng.uniform(0.1, 0.2), {}


def boom(S, rng, pool=()):
    raise RuntimeError("secretwarp exploded")


TRANSFORMS = [
    {"name": "secretwarp", "fn": good, "history_levels": True},
    {"name": "secretshift", "fn": good2, "history_levels": True},
    {"name": "secretleak", "fn": leaky, "history_levels": True},
    {"name": "secretold", "fn": boom},
]
'''


def _private(tmp_path) -> Path:
    d = tmp_path / "private"
    d.mkdir(mode=0o755)
    os.chmod(d, 0o755)
    f = d / "dummies.py"
    f.write_text(PLUGIN)
    os.chmod(f, 0o644)
    man = d / R.MANIFEST_NAME
    man.write_text(json.dumps({"schema": R.MANIFEST_SCHEMA, "transforms": {
        "secretwarp": {"label": "P90"}, "secretshift": {"label": "P91"}}}))
    os.chmod(man, 0o644)
    return d


def test_the_registry_demotes_a_leaky_declaration_and_labels_never_name(tmp_path):
    reg = R.load_private(_private(tmp_path))
    assert reg.leaky == ("secretleak",)
    assert not reg.transforms["secretleak"].history_levels
    assert reg.transforms["secretwarp"].history_levels
    assert R.public_label("secretwarp") == "P90"
    assert R.public_label("secretleak").startswith("x") and "secret" not in \
        R.public_label("secretleak")
    assert R.scrub_names("secretwarp failed near secretshift") == "P90 failed near P91"
    assert R.public_label("tsmix") == "tsmix"


def test_the_hidden_draw_takes_only_admitted_history_only_transforms(tmp_path, monkeypatch):
    reg = R.load_private(_private(tmp_path))
    monkeypatch.setattr(R, "admitted", lambda reg_, rule: sorted(reg_.transforms))
    pool = R.disguise_pool(reg, None)
    assert pool == ["secretshift", "secretwarp"]          # the leaky and the old one never
    salt = b"s" * 40
    a = R.hidden_draws(salt, tag="t", block_hash=HASH, pool=pool, k=2, seeds=3)
    assert a == R.hidden_draws(salt, tag="t", block_hash=HASH, pool=pool, k=2, seeds=3)
    assert [s["index"] for s in a] == [0, 1, 2] and len({s["seed"] for s in a}) == 3
    assert a != R.hidden_draws(b"z" * 40, tag="t", block_hash=HASH, pool=pool, k=2, seeds=3)


def _parents(n=40):
    out = []
    for i in range(n):
        rng = np.random.default_rng(i)
        t = np.arange(400 + 64, dtype=np.float64)
        y = 20 + 3 * np.sin(2 * np.pi * t / 24.0) + rng.normal(0, 0.5, t.size)
        src = "gift_eval_pretrain" if i % 2 else "rmisc"
        out.append({"window_id": f"{src}:s{i}:400:h64", "series_id": f"s{i}", "source": src,
                    "family": f"fam{i % 3}", "freq": "H", "seasonal_period": 24,
                    "history": y[:400], "target": y[400:]})
    return out


def _spec(d, seeds=1, names=("secretwarp", "secretshift")):
    reg = R.load_private(d)
    return {"private_dir": str(d), "registry_sha256": reg.sha256, "k": len(names),
            "seeds": [{"index": i, "seed": f"{i + 1:064x}",
                       "transforms": [{"name": n, "seed": f"{j + 7:064x}", "set": "main"}
                                      for j, n in enumerate(names)]} for i in range(seeds)]}


def test_the_hidden_copies_are_opaque_one_per_parent_per_seed(tmp_path):
    d = _private(tmp_path)
    h = HD.check_spec(_spec(d, seeds=2))
    wins = LD.build_disguised_windows(_parents(), block_hash=HASH, per_family=10,
                                      families=("tirex",), max_history=4096, hidden=h)
    hid = [w for w in wins if D.is_hidden(w["aug_family"])]
    assert {w["aug_family"] for w in hid} == {"h0.0", "h0.1", "h1.0", "h1.1"}
    assert all(sum(1 for w in hid if w["aug_family"] == g) == 10
               for g in ("h0.0", "h0.1", "h1.0", "h1.1"))
    for seed in (0, 1):
        ps = [w["parent"] for w in hid if D.hidden_seed(w["aug_family"]) == seed]
        assert len(ps) == len(set(ps))                          # one per parent per seed
    blob = json.dumps([{k: v for k, v in w.items() if k not in ("history", "target")}
                       for w in wins])
    assert "secret" not in blob                                  # no private name
    # a transform not history-only is refused, and the error names no transform
    with pytest.raises(HD.HiddenBuildError) as e:
        LD.build_disguised_windows(_parents(), block_hash=HASH, per_family=5,
                                   families=("tirex",), max_history=4096,
                                   hidden=_spec(d, names=("secretwarp", "secretleak")))
    assert "secret" not in str(e.value)
    # another registry on the host: refused
    with pytest.raises(HD.HiddenBuildError, match="aug_registry_mismatch"):
        LD.build_disguised_windows(_parents(), block_hash=HASH, per_family=5,
                                   families=("tirex",), max_history=4096,
                                   hidden={**h, "registry_sha256": "0" * 64})


def test_the_box_plan_fails_closed_and_scrubs_its_reason(tmp_path, monkeypatch):
    from types import SimpleNamespace

    cfg = SimpleNamespace(disguise_hidden_k=2, aug_private_dir="")
    assert HD.plan(cfg, block_hash=HASH, seeds=1, lane="lane_d") == (None, "no aug_private_dir")
    cfg = SimpleNamespace(disguise_hidden_k=2, aug_private_dir=str(_private(tmp_path)))
    got, why = HD.plan(cfg, block_hash=HASH, seeds=1, lane="lane_d", env={})
    assert got is None and why == "salt_unavailable"
    from cascade.shared import aug_honest

    monkeypatch.setattr(aug_honest.EntryRule, "of", classmethod(lambda cls, c: None))
    monkeypatch.setattr(R, "admitted", lambda reg_, rule: [])
    got, why = HD.plan(cfg, block_hash=HASH, seeds=1, lane="lane_d",
                       env={R.SALT_ENV: "ab" * 32})
    assert got is None and "hidden pool short" in why and "secret" not in why
    # re-audit N5: fewer eligible transforms than k fails closed (never a smaller k)
    monkeypatch.setattr(R, "admitted", lambda reg_, rule: ["secretwarp"])
    got, why = HD.plan(cfg, block_hash=HASH, seeds=1, lane="lane_d",
                       env={R.SALT_ENV: "ab" * 32})
    assert got is None and why.startswith("hidden pool short: 1 eligible")
    monkeypatch.setattr(R, "admitted", lambda reg_, rule: sorted(reg_.transforms))
    got, why = HD.plan(cfg, block_hash=HASH, seeds=3, lane="lane_d",
                       env={R.SALT_ENV: "ab" * 32})
    assert why == "" and HD.seed_count(got) == 3 and HD.commitment(got)
    assert HD.check_spec(json.loads(json.dumps(got))) == got


# ── lane D: the half, the decode, the freeze, the crown index ───────────────


def _pub(n=20):
    wins = [{"window_id": f"rmisc:s{i}:400:h64", "source": "rmisc", "family": f"fam{i % 2}",
             "freq": "H"} for i in range(n)]
    draws = [{"source": "rmisc", "windows": [{"window_id": w["window_id"], "family": w["family"],
                                              "freq": "H", "cut": 400, "h": 64, "length": 999}
                                             for w in wins]}]
    from cascade.validator.lane_d_public import public_record

    return {"draws": draws, "dropped": {"rmisc": []}, "windows": wins, "scores": {},
            "record": public_record, "balanced": set(), "cells": None, "keep": None,
            "_pos": {w["window_id"]: i for i, w in enumerate(wins)}}


def _cfg(**kw):
    from cascade.shared.config.lane_d import parse_lane_d

    return parse_lane_d({"public_weight": 0.5, "disguise_mode": "enforce",
                         "disguise_min_per_family": 3, "disguise_windows_per_family": 50,
                         "disguise_hidden_k": 2, "d_margin": 0.03, "d_margin_start": 0.03,
                         **kw})


def _dis(pub, levels, labels=("h0.0", "h0.1"), ref=1.0, ref_nan=(), hidden=None):
    cfg = _cfg()
    replies = {}
    levels = {**levels, LD.floor_digest(cfg): ref}
    for dg, lv in levels.items():
        rows = []
        for w in pub["windows"]:
            for f in ("tsmix", "tirex", *labels):
                v = None if lv is None else lv * (1 + 0.01 * pub["_pos"][w["window_id"]])
                if dg == LD.floor_digest(cfg) and w["window_id"] in ref_nan:
                    v = None
                rows.append({"window_id": LD.copy_id(w["window_id"], f),
                             "parent": w["window_id"], "source": w["source"],
                             "family": w["family"], "aug_family": f, "crps": v, "mase": v})
        replies[dg] = {"ok": True, "rows": rows}
    spec = {"hidden": hidden if hidden is not None else {
        "registry_sha256": "c" * 64, "seeds": [{"index": 0, "transforms": [{}, {}]}]}}
    return {"spec": spec, "replies": replies, "errors": {}}


def test_the_half_pools_equal_groups_drops_copies_without_a_reference_and_decodes():
    from cascade.validator.lane_d import _public_arrays

    pub = _pub()
    dis = _dis(pub, {"k": 1.0, "e": 0.9, "h": 2.0},
               ref_nan=(pub["windows"][3]["window_id"],))
    dp = LD.disguised_pub(pub, dis, cfg=_cfg(), block_hash=HASH, digests=["e", "h", "k"],
                          bars=("k", "h"))
    fam = dp["disguise"]["families"]
    assert set(fam) == {"tsmix", "tirex", "h0.0", "h0.1"} and set(fam.values()) == {19}
    assert all(pub["windows"][3]["window_id"] not in c["window_id"] for c in dp["_copies"])
    c, m = _public_arrays(dp, "e")
    assert np.array_equal(c, m)                         # encoded: crps = mase = exp(y)
    rep = {"public": {"rows": [{"digest": dg, "window_id": r["window_id"], "crps": r["crps"],
                                "mase": r["mase"]}
                               for dg, per in dp["scores"].items() for rows in per.values()
                               for r in rows]},
           "extensions": {"disguise": LD.extension_record(dp, _cfg())}}
    assert LD.decode_problems(rep) == []
    rep["public"]["rows"][5]["mase"] *= 1.000001
    assert LD.decode_problems(rep)
    # the guards read the REAL scores
    rc, _rm = _public_arrays(dp["_real_view"], "e")
    assert rc.min() == pytest.approx(0.9)
    # no hidden draw while hidden_k > 0: refused, never public-only
    from cascade.validator.lane_d import LaneDPublicError

    nohid = {**dis, "spec": {"hidden": None}}
    with pytest.raises(LaneDPublicError, match="hidden"):
        LD.disguised_pub(pub, nohid, cfg=_cfg(), block_hash=HASH, digests=["e", "k"])


def test_a_bar_with_no_copy_scores_is_signed_as_its_loss_not_refused():
    from cascade.validator.lane_d import _public_arrays

    pub = _pub()
    dp = LD.disguised_pub(pub, _dis(pub, {"k": None, "e": 1.0}), cfg=_cfg(), block_hash=HASH,
                          digests=["e", "k"], bars=("k",))
    k, e = _public_arrays(dp, "k"), _public_arrays(dp, "e")
    assert isinstance(k, tuple) and np.all(np.isfinite(k[0]))
    x = clamped_log_ratios(*k, *e, floor=0.5)
    assert np.allclose(x, D.X_CLIP)
    assert dp["_blamed"] == {"k": len(dp["_copies"])}
    # a member's own fault stays its fault
    dp2 = LD.disguised_pub(pub, _dis(pub, {"k": 1.0, "e": None}), cfg=_cfg(), block_hash=HASH,
                           digests=["e", "k"], bars=("k",))
    assert _public_arrays(dp2, "e") is False


def test_the_registry_is_frozen_for_the_retro():
    st = {}
    cfg = _cfg()
    LD.begin(st, cfg, 10)
    assert LD.freeze_problem(st, cfg, {"hidden": {"registry_sha256": "a" * 64}}) is None
    assert LD.record(st)["registry_sha256"] == "a" * 64
    assert LD.freeze_problem(st, cfg, {"hidden": {"registry_sha256": "a" * 64}}) is None
    assert "changed mid-retro" in LD.freeze_problem(st, cfg,
                                                    {"hidden": {"registry_sha256": "b" * 64}})
    assert LD.freeze_problem(st, cfg, {"hidden": None}) == "no hidden draw"


def test_every_past_and_future_retro_record_schema_is_accepted():
    """Owner review 2026-12-29 (the schema trap): an applied record under any
    schema of the family keeps the retro applied and its slots burned."""
    cfg = _cfg()
    for schema in ("lane-d-disguise-retro/1", "lane-d-disguise-retro/7"):
        st = {LD.RETRO_KEY: {"schema": schema, "state": LD.APPLIED, "burned": {"K": "x"}}}
        assert LD.record(st) is not None and not LD.pending(st, cfg)
        assert LD.burned(st) == {"K": "x"}
    assert LD.record({LD.RETRO_KEY: {"schema": "other/1"}}) is None


def _crown_report(b, ch, kd, held=None):
    wids = ["w0", "w1", "w2"]
    rep = {"boundary": b, "crowned": ch,
           "king_before": {"digest": kd, "house": kd == "h" * 64, "hotkey": None},
           "king_after": {"digest": ch, "hotkey": "hk", "reveal_ts": 7},
           "verdicts": [{"digest": ch, "king_digest": kd, "cohort": 0, "cleared": True,
                         "lcb": 0.05}],
           "cohorts": [{"index": 0, "window_ids": wids}],
           "rows": [{"cohort": 0, "digest": d, "window_id": w, "crps": 1.0, "mase": 1.0}
                    for d in (kd, ch) for w in wids],
           "windows": [{"window_id": w, "source": "s"} for w in wids],
           "crown_bar": {"margin": 0.03, "tenure": 1}, "params": {"public_weight": 0.5},
           "gate": {"results": [{"digest": ch, **({"held_from": {"boundary": held}}
                                                  if held else {})}]}}
    if held:
        rep["verdicts"] = []
    return rep


def test_the_crown_index_rescans_and_never_skips_a_crown_on_a_read_error(tmp_path):
    state = tmp_path / "lane_d_state.json"
    rd = tmp_path / "lane_d_state_reports"
    rd.mkdir()
    H, A, B = "h" * 64, "a" * 64, "b" * 64
    (rd / "lane_d_report_100.json").write_text(json.dumps(_crown_report(100, A, H)))
    # B's crown was held from a duel report that is not there yet (a read error)
    (rd / "lane_d_report_300.json").write_text(json.dumps(_crown_report(300, B, A, held=200)))
    idx = LD.crown_index(state)
    assert [c["challenger"] for c in idx["crowns"]] == [A] and idx["unreadable"] == [300]
    assert idx["through"] == 100                          # not advanced past the read error
    assert "unreadable" in LD.replay_problem(idx, B)
    duel = _crown_report(200, B, A)
    duel["crowned"] = None
    (rd / "lane_d_report_200.json").write_text(json.dumps(duel))
    idx = LD.crown_index(state)
    assert [c["challenger"] for c in idx["crowns"]] == [A, B] and idx["unreadable"] == []
    assert LD.replay_problem(idx, B) is None
    assert "not in the crown chain" in LD.replay_problem(idx, "z" * 64)


def _replay_case(levels_by_seed):
    """A one-crown chain house -> K, K's live half a clear edge, the public
    copies neutral; ``levels_by_seed[j]``: K's hidden level on seed j (the
    house at 1.0, Timestral 1.0)."""
    pub = _pub(30)
    H, K = "h" * 64, "k" * 64
    rng = np.random.default_rng(3)
    bar = rng.uniform(1.0, 2.0, 200)
    crown = {"challenger": K, "opponent": H, "block": 5, "duel": 5, "margin": 0.03,
             "signed_lcb": 0.05, "clusters": [f"c{i % 20}" for i in range(200)],
             "bar": [bar.tolist(), bar.tolist()], "chal": [(bar * 0.8).tolist()] * 2}
    idx = {"genesis": H, "crowns": [crown]}
    labels = [D.hidden_label(j, i) for j in range(len(levels_by_seed)) for i in range(2)]
    dis = _dis(pub, {H: 1.0, K: 1.0}, labels=labels, hidden={
        "registry_sha256": "c" * 64,
        "seeds": [{"index": j, "transforms": [{}, {}]} for j in range(len(levels_by_seed))]})
    for r in dis["replies"][K]["rows"]:
        if D.is_hidden(r["aug_family"]):
            r["crps"] = r["mase"] = levels_by_seed[D.hidden_seed(r["aug_family"])]
    cfg = _cfg(disguise_windows_per_family=30, bootstrap_B=200)
    copies, why = LD.select_copies(dis, [H, K], cfg=cfg, block_hash=HASH,
                                   pub={**pub, "_pos": pub["_pos"]})
    assert copies is not None, why
    return LD.replay(idx, dis_in=dis, copies=copies, cfg=cfg, boundary=9), K


@pytest.mark.parametrize("levels, stands", [((0.5, 0.5, 3.0), True), ((0.5, 3.0, 3.0), False)])
def test_the_retro_crown_stands_on_two_of_three_seeds(levels, stands):
    out, K = _replay_case(levels)
    (step,) = out["steps"]
    assert step["n_seeds"] == 3 and [r["wins"] for r in step["seeds"]] == [
        lv < 1.0 for lv in levels]
    assert step["wins"] is stands and out["n_seeds"] == 3 and step["margin"] == 0.03
    assert (out["survivor"] == K) is stands


def test_the_shadow_retro_runs_once_then_every_n(tmp_path):
    state = tmp_path / "lane_d_state.json"
    cfg = _cfg(disguise_mode="shadow", disguise_retro_shadow_every=0)
    assert LD.shadow_retro_wanted(state, cfg, 100)
    LD.shadow_retro_mark(state, 100, complete=False)
    assert LD.shadow_retro_wanted(state, cfg, 200)            # retried until complete
    LD.shadow_retro_mark(state, 200, complete=True)
    assert LD.shadow_retro_wanted(state, cfg, 200)            # a re-call of that settlement
    assert not LD.shadow_retro_wanted(state, cfg, 300)        # 0: never again
    every = _cfg(disguise_mode="shadow", disguise_retro_shadow_every=2)
    LD.shadow_retro_mark(state, 300, complete=False)
    assert not LD.shadow_retro_wanted(state, every, 400)
    LD.shadow_retro_mark(state, 400, complete=False)
    assert LD.shadow_retro_wanted(state, every, 500)
    assert LD.retro_seeds({}, every, state_path=state, boundary=500) == 3
    assert LD.retro_seeds({}, cfg, state_path=state, boundary=500) == 1


# ── lane B: the 3% bar, the reference, one disguise per parent ──────────────


def _half(x, n_cl=10):
    from cascade.laneb_arch.stats import HalfScores

    x = np.asarray(x, dtype=np.float64)
    return HalfScores(x, [f"c{i % n_cl}" for i in range(x.size)], 0, 0, "timestral")


def test_lane_b_rows_between_one_and_three_percent_are_signed_failing():
    """The frozen 890fe6d1 rule is ``passed => LCB >= gain_margin (1%)``; the
    rule's bar is 3%, so a row in [1%, 3%) passes neither."""
    from cascade.laneb_arch.config import ConsensusTerms
    from cascade.laneb_arch.disguise import judge_disguised

    terms = ConsensusTerms(gain_margin=0.01, alpha=0.05, tau_domain=0.01, tau_public=0.05,
                           min_target_windows=20, min_target_clusters=4, bootstrap_B=400)
    rng = np.random.default_rng(5)
    live = _half(0.02 + rng.normal(0, 0.002, 300))
    fams = {"tsmix": _half(0.02 + rng.normal(0, 0.002, 200)),
            "tirex": _half(0.02 + rng.normal(0, 0.002, 200))}
    v, st = judge_disguised(live, fams, terms, seed="s", public_weight=0.5,
                            families=("tsmix", "tirex"), margin=0.03)
    assert 0.01 <= v.target_lcb < 0.03 and v.passed is False
    v1, _ = judge_disguised(live, fams, terms, seed="s", public_weight=0.5,
                            families=("tsmix", "tirex"), margin=None)
    assert v1.passed is True                                 # the old bar would pass it
    for vv in (v, v1):
        assert not vv.passed or vv.target_lcb >= terms.gain_margin


def test_lane_b_scores_copies_in_timestral_units_and_drops_a_copy_without_a_reference():
    from cascade.laneb_arch.stats import score_half

    rng = np.random.default_rng(9)
    lev = np.linspace(0.1, 0.9, 9)
    wins, bar, ent, ref = [], [], [], []
    for i in range(30):
        tgt = 10 + rng.normal(0, 1, 16)
        wins.append({"window_id": f"dis|p{i}|tsmix", "history": 10 + rng.normal(0, 1, 64),
                     "target": tgt, "seasonal_period": 1, "h": 16, "source": "s",
                     "family": "f"})
        bar.append((tgt + rng.normal(0, 1.0, 16))[:, None] + (lev - .5))
        ent.append((tgt + rng.normal(0, 0.3, 16))[:, None] + (lev - .5))
        ref.append((tgt + rng.normal(0, 0.6, 16))[:, None] + (lev - .5))
    ref[4] = np.full_like(ref[4], np.nan)
    h = score_half(wins, bar, ent, public=True, floor=0.5, horizon=16, statistic="timestral",
                   fc_base=ref)
    assert h.x.size == 29 and h.dropped == 1 and h.statistic == "timestral"
    assert np.abs(h.x).max() <= D.X_CLIP and float(np.mean(h.x)) > 0


def test_lane_b_shows_each_parent_under_one_disguise_only():
    from cascade.laneb_arch import disguise as DR

    rng = np.random.default_rng(1)
    pool = []
    for i in range(60):
        t = np.arange(200 + 16, dtype=np.float64)
        y = 10 + np.sin(t / 5.0 + i) + rng.normal(0, .1, t.size)
        pool.append({"window_id": f"gift:s{i}:200:h16", "series_id": f"s{i}",
                     "source": "gift", "family": f"d{i % 3}", "freq": "H", "h": 16,
                     "seasonal_period": 1, "history": y[:200], "target": y[200:]})
    out = DR.build_windows(pool, taken=set(), seed=7, block_hash=HASH, settlement=900,
                           families=("tsmix", "tirex"), per_family=15, horizon=16)
    parents = [w["parent"] for w in out]
    assert len(parents) == len(set(parents))
    assert DR.family_counts(out, ("tsmix", "tirex")) == {"tsmix": 15, "tirex": 15}


def test_lane_b_decide_refuses_a_survivor_with_nothing_to_restore():
    from cascade.laneb_arch import disguise as DR
    from cascade.shared.lane_b import LaneBState

    st = LaneBState()
    DR.begin(st, settlement=900, genesis="r" * 64)
    with pytest.raises(ValueError, match="no original win"):
        DR.decide(st, settlement=900, outcome={"survivor": "x" * 64, "failed": [],
                                              "passed": ["x" * 64], "steps": []})
    rec = DR.decide(st, settlement=900, outcome={"survivor": "r" * 64, "failed": ["x" * 64],
                                                "passed": [], "steps": []})
    assert rec["state"] == DR.DECIDED and rec["reinstate"] == ""


def test_lane_b_retro_only_fails_a_crown_for_a_king_that_cannot_run():
    from cascade.laneb_arch.dispatch import RETRO_CANNOT_RUN

    assert {"weights_malformed", "missing_file", "no_build_model"} <= RETRO_CANNOT_RUN
    assert not {"context_not_armed", "param_cap", "static_guard",
                "side_inputs"} & RETRO_CANNOT_RUN


def test_the_reference_host_forecasts_every_window_in_order(tmp_path):
    from cascade.laneb_arch.host_reference import forecast_file, request_items
    from cascade.laneb_arch.service import savez_streamed
    from cascade.laneb_arch.stats import LazyRows, window_shapes

    rng = np.random.default_rng(2)
    wins = [{"history": rng.normal(5, 1, 100), "h": 8, "target": np.zeros(8)},
            {"history": rng.normal(5, 1, (2, 90)), "h": 12, "target": np.zeros((2, 12))},
            {"history": rng.normal(5, 1, 70), "h": 8, "target": np.zeros(8)}]
    inp, out = tmp_path / "in.npz", tmp_path / "out.npz"
    savez_streamed(inp, request_items(wins, [8, 12, 8], "timestral-209m"))

    def fake(rows, hz):
        return np.stack([np.repeat(np.full((hz, 1), float(r[-1])), 9, axis=1) for r in rows])

    rep = forecast_file(inp, out, device="cpu", forecast=fake)
    assert rep["ok"] and rep["windows"] == 3
    q = LazyRows.open(out, "ref_q", window_shapes(wins, 8))
    assert q is not None and [np.shape(q[i]) for i in range(3)] == [(8, 9), (2, 12, 9), (8, 9)]
    assert np.allclose(q[1][1], wins[1]["history"][1, -1])
    assert np.allclose(q[2], wins[2]["history"][-1])
