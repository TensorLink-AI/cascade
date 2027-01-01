"""The adaptive guard's OUTSIDE honest panel (a configurable list of pinned
outside foundation models) and its outlier-proof statistics (owner
2026-12-28 21:40 "Ok to all", ~23:10 "a configurable list of pinned
outside models"; cascade/shared/aug_panel.py, aug_honest.py). Numpy only."""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from cascade.shared import aug_honest as H
from cascade.shared import aug_panel as AP

REPO = Path(__file__).resolve().parents[2]
C3, TS, T2 = AP.CHRONOS_3, AP.TIMESTRAL, "toto2-test"
TOTO = {"name": T2, "repo": "Datadog/toto2-test", "revision": "ab" * 20,
        "weights_sha256": "cd" * 32, "runs_on": "offline", "arch": "toto2",
        "aliases": ["toto2"]}


# ── the panel as configuration ──────────────────────────────────────────────


def test_the_default_panel_is_the_two_pinned_outside_models():
    assert [m.name for m in AP.DEFAULT_PANEL] == [C3, TS]
    toml = tomllib.loads((REPO / "deploy" / "laneb_arch.mainnet.toml").read_text())
    base = toml["lane_b_arch"]["base_model"]
    c3 = AP.BUILTIN[C3]
    assert (c3.repo, c3.revision) == (base["repo"], base["revision"])
    assert c3.weights_sha256 == base["files"]["model.safetensors"]
    assert c3.runs_on == "lane_b_judge"
    ts = AP.BUILTIN[TS]
    assert ts.repo == "mistralai/Timestral-209M" and ts.revision.startswith("9874d252")
    assert ts.weights_sha256.startswith("1456effb") and ts.runs_on == "lane_d_eval_host"
    for m in AP.DEFAULT_PANEL:
        assert AP.panel_of_id(AP.panel_id(m), AP.DEFAULT_PANEL) == m
        assert AP.panel_id(m).startswith("honest:")
    assert AP.panel_of_id("b0d4f8e4" * 8, AP.DEFAULT_PANEL) is None


def test_a_panel_is_names_or_pin_tables_and_never_ours():
    p = AP.resolve(["timestral-209m", "chronos-3", TOTO])
    assert [m.name for m in p] == [TS, C3, T2] and p[2].aliases == ("toto2",)
    assert AP.stems(p)["toto2"] == T2 and AP.stems(p)["chronos3"] == C3
    assert AP.resolve(None) == AP.DEFAULT_PANEL
    for bad in (["chronos-3"],                                         # one model
                ["chronos-3", "chronos-3"],                            # repeated
                ["chronos-3", "toto9"],                                # unknown name
                ["chronos-3", {**TOTO, "name": "house"}],              # ours
                ["chronos-3", {**TOTO, "revision": "main"}],           # unpinned
                ["chronos-3", {**TOTO, "weights_sha256": "x"}],
                ["chronos-3", {**TOTO, "runs_on": "anywhere"}],
                ["chronos-3", {**TOTO, "extra": 1}],
                ["chronos-3", {**TOTO, "aliases": ["ref"]}],
                ["chronos-3", 3]):
        with pytest.raises(ValueError):
            AP.resolve(bad)
    assert AP.HonestModel(**{**TOTO, "aliases": ()}).pin()["revision"] == "ab" * 20


# ── the statistics ──────────────────────────────────────────────────────────


def test_clamped_is_the_guards_own_edge_statistic():
    from cascade.eval.bootstrap import clamped_log_ratios

    rng = np.random.default_rng(0)
    a, b, c, d = (rng.lognormal(0, 2, 200) for _ in range(4))
    assert np.allclose(H.clamped(a, b, c, d), clamped_log_ratios(a, b, c, d, floor=0.5))
    assert np.abs(H.clamped(a, b, c, d)).max() <= math.log(2) + 1e-12


def test_one_outlier_window_cannot_rule_the_robust_move():
    """12-28: one window (CRPS 62, 35% of the house's mean) moved the house's
    mean CRPS 40-55% under any transform."""
    n = 300
    pc = np.full(n, 0.5)
    cc = pc * 1.02
    cc_out = cc.copy()
    cc_out[0] = 62.0
    m0 = H.robust_move(pc, pc, cc, cc)
    m1 = H.robust_move(pc, pc, cc_out, cc_out)
    assert abs(m1 - m0) <= math.log(2) / n + 1e-9
    assert cc_out.mean() / pc.mean() - 1 > 0.4            # what the #1150 statistic saw


def _side(pc, cc):
    pc, cc = np.asarray(pc, float), np.asarray(cc, float)
    return {"pc": pc, "pm": pc, "cc": cc, "cm": cc}


def test_pair_edge_and_cut_record_cover_every_pair():
    rng = np.random.default_rng(1)
    base = rng.uniform(0.3, 0.6, 200)
    worse = _side(base, base * 1.3)
    better = _side(base * 0.95, base * 1.3 * 0.95)      # 5% better on both, a hard disguise
    e = H.pair_edge(better, worse)
    assert e["edge_parent"] == pytest.approx(0.05) and e["edge_copy"] == pytest.approx(0.05)
    assert e["retention"] == pytest.approx(1.0) and e["se_copy"] is not None
    rec = H.cut_record({C3: better, TS: worse, T2: _side(base * 0.9, base * 1.3 * 0.9)})
    assert rec["models"][C3]["move"] == pytest.approx(-0.3)          # 30% harder for all
    assert sorted(rec["pairs"]) == [f"{C3}|{TS}", f"{C3}|{T2}", f"{TS}|{T2}"]
    assert rec["pairs"][f"{C3}|{TS}"]["edge_parent"] == pytest.approx(0.05)
    assert rec["pairs"][f"{TS}|{T2}"]["edge_parent"] < 0             # sorted names, signed
    assert H.cut_record({TS: worse})["pairs"] == {}


# ── admission ───────────────────────────────────────────────────────────────


def _test(cuts):
    return {"schema": H.ENTRY_SCHEMA, "panel": [C3, TS], "cuts": cuts}


def _p(ep=0.03, ec=0.028, se=0.008):
    return {"n": 300, "edge_parent": ep, "se_parent": se, "edge_copy": ec, "se_copy": se}


def _full(ep=0.03, ec=0.028, se=0.008, m3=-0.05, mt=-0.06, n=300, extra=None):
    out = {"models": {C3: {"n": n, "move": m3}, TS: {"n": n, "move": mt}},
           "pairs": {f"{C3}|{TS}": _p(ep, ec, se)}}
    if extra:
        out["models"][T2] = {"n": n, "move": extra["move"]}
        out["pairs"][f"{C3}|{T2}"] = extra["c3"]
        out["pairs"][f"{TS}|{T2}"] = extra["ts"]
    return out


def _ts(mt=-0.07, n=300):
    return {"models": {TS: {"n": n, "move": mt}}, "pairs": {}}


def test_entry_verdict_fair_hard_and_unfair():
    rule = H.EntryRule()
    assert H.entry_verdict(_test({"A": _full(), "B": _ts()}), rule)["pass"]
    hard = _test({"A": _full(m3=-0.21, mt=-0.19, ec=0.003, se=0.007), "B": _ts(mt=-0.22)})
    assert H.entry_verdict(hard, rule)["pass"]                # hard, relationship kept
    jump = H.entry_verdict(_test({"A": _full(ec=0.09), "B": _ts()}), rule)
    assert not jump["pass"] and "pair edge moved" in jump["why"][0]
    flip = H.entry_verdict(_test({"A": _full(ec=-0.03, se=0.008), "B": _ts()}), rule)
    assert not flip["pass"] and any("order lost" in w for w in flip["why"])
    tie = H.entry_verdict(_test({"A": _full(ec=-0.01, se=0.008), "B": _ts()}), rule)
    assert tie["pass"]                                    # a tie within 2 SE is not reversed
    # no order on the parents (a tie there): only the edge move is checked
    assert H.entry_verdict(_test({"A": _full(ep=0.005, ec=-0.03, se=0.008), "B": _ts()}),
                           rule)["pass"]
    unst = H.entry_verdict(_test({"A": _full(mt=-0.02), "B": _ts(mt=-0.2)}), rule)
    assert not unst["pass"] and unst["spread"][TS] == pytest.approx(0.18)


def test_the_rule_holds_for_every_panel_model_that_has_scores():
    toto_ok = {"move": -0.06, "c3": _p(0.02, 0.021), "ts": _p(-0.01, -0.008)}
    toto_bad = {"move": -0.06, "c3": _p(0.02, 0.10), "ts": _p(-0.01, -0.009)}
    with3 = H.EntryRule(panel=(C3, TS, T2))
    ok = _test({"A": _full(extra=toto_ok), "B": _ts()})
    bad = _test({"A": _full(extra=toto_bad), "B": _ts()})
    v = H.entry_verdict(ok, with3)
    assert v["pass"] and v["models"] == sorted([C3, TS, T2])
    vb = H.entry_verdict(bad, with3)
    assert not vb["pass"] and any(f"{C3}|{T2}" in w for w in vb["why"])
    # a model outside the configured panel never counts, fair or not
    assert H.entry_verdict(bad, H.EntryRule())["pass"]
    # a panel model with no scores does not block: the rule holds for those that have them
    assert H.entry_verdict(_test({"A": _full(), "B": _ts()}), with3)["pass"]
    # a third model's scores make a cut "full" by themselves
    only_ts_t2 = {"models": {TS: {"n": 300, "move": -0.07}, T2: {"n": 300, "move": -0.06}},
                  "pairs": {f"{TS}|{T2}": _p(-0.01, -0.008)}}
    assert H.entry_verdict(_test({"A": _ts(), "B": only_ts_t2}), with3)["pass"]


def test_entry_verdict_needs_the_cuts_and_the_copies():
    rule = H.EntryRule()
    one = H.entry_verdict(_test({"A": _full()}), rule)
    assert not one["pass"] and one["cuts"] == 1
    no_full = H.entry_verdict(_test({"A": _ts(), "B": _ts()}), rule)
    assert not no_full["pass"] and no_full["full_cuts"] == 0
    assert not H.entry_verdict(_test({"A": _full(), "B": _full()}),
                               H.EntryRule(min_full_cuts=3))["pass"]
    assert H.entry_verdict(_test({"A": _full(), "B": _full()}),
                           H.EntryRule(min_full_cuts=2))["pass"]
    short = H.entry_verdict(_test({"A": _full(n=30), "B": _ts()}), rule)
    assert not short["pass"] and any("short" in w for w in short["why"])
    ours = _test({"A": {"models": {"house": {"n": 300, "move": 0.0},
                                   "d71f": {"n": 300, "move": 0.0}}}, "B": _ts()})
    assert not H.entry_verdict(ours, rule)["pass"]
    assert not H.entry_verdict({"models": {}}, rule)["pass"]       # a v1 test
    assert not H.entry_verdict(None, rule)["pass"]


def test_entry_rule_reads_the_knobs():
    from cascade.shared.config.lane_d import parse_lane_d

    cfg = parse_lane_d({"public_weight": 0.8, "aug_entry_edge_move": 0.04,
                        "aug_entry_stability": 0.2, "aug_entry_min_cuts": 3,
                        "aug_entry_min_full_cuts": 2,
                        "aug_honest_panel": ["chronos-3", "timestral-209m", TOTO]})
    assert H.EntryRule.of(cfg) == H.EntryRule(edge_move=0.04, stability=0.2, min_cuts=3,
                                              min_full_cuts=2, panel=(C3, TS, T2))
    assert H.EntryRule.of(parse_lane_d({"public_weight": 0.8})) == H.EntryRule()
