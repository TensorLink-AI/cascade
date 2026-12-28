"""The adaptive guard's OUTSIDE honest panel and its outlier-proof statistics
(owner 2026-12-28 21:40, "Ok to all"; cascade/shared/aug_honest.py). Numpy
only."""

from __future__ import annotations

import math
import tomllib
from pathlib import Path

import numpy as np
import pytest

from cascade.shared import aug_honest as H

REPO = Path(__file__).resolve().parents[2]
C3, TS = H.CHRONOS_3, H.TIMESTRAL


def test_the_panel_is_the_two_outside_models_at_their_pins():
    assert H.ORDER == (C3, TS) and set(H.PANEL) == {C3, TS}
    toml = tomllib.loads((REPO / "deploy" / "laneb_arch.mainnet.toml").read_text())
    base = toml["lane_b_arch"]["base_model"]
    assert H.PANEL[C3]["repo"] == base["repo"] and H.PANEL[C3]["revision"] == base["revision"]
    assert {k: v["sha256"] for k, v in H.PANEL[C3]["files"].items()} == dict(base["files"])
    assert H.PANEL[TS]["repo"] == "mistralai/Timestral-209M"
    assert H.PANEL[TS]["revision"].startswith("9874d252")
    assert H.PANEL[TS]["files"]["model.safetensors"]["sha256"].startswith("1456effb")
    assert H.LANE_D_HOST_PANEL == (TS,)                 # Chronos-3 needs the lane B image
    for n in H.PANEL:
        assert H.panel_of_id(H.panel_id(n)) == n and H.panel_id(n).startswith("honest:")
    assert H.panel_of_id("b0d4f8e4" * 8) is None and H.panel_of_id(None) is None
    with pytest.raises(ValueError):
        H.panel_id("house")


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


def test_pair_edge_and_cut_record():
    rng = np.random.default_rng(1)
    base = rng.uniform(0.3, 0.6, 200)
    worse = _side(base, base * 1.3)
    better = _side(base * 0.95, base * 1.3 * 0.95)      # 5% better on both, a hard disguise
    e = H.pair_edge(better, worse)
    assert e["edge_parent"] == pytest.approx(0.05) and e["edge_copy"] == pytest.approx(0.05)
    assert e["retention"] == pytest.approx(1.0) and e["se_copy"] is not None
    rec = H.cut_record({C3: better, TS: worse})
    assert rec["models"][C3]["move"] == pytest.approx(-0.3)          # 30% harder for both
    assert rec["models"][TS]["move"] == pytest.approx(-0.3)
    assert rec["pair"]["n"] == 200
    assert H.cut_record({TS: worse})["pair"] is None


def _test(cuts):
    return {"schema": H.ENTRY_SCHEMA, "panel": list(H.ORDER), "cuts": cuts}


def _full(ep=0.03, ec=0.028, se=0.008, m3=-0.05, mt=-0.06, n=300):
    return {"models": {C3: {"n": n, "move": m3}, TS: {"n": n, "move": mt}},
            "pair": {"n": n, "edge_parent": ep, "edge_copy": ec, "se_copy": se}}


def _ts(mt=-0.07, n=300):
    return {"models": {TS: {"n": n, "move": mt}}, "pair": None}


def test_entry_verdict_fair_hard_and_unfair():
    rule = H.EntryRule()
    assert H.entry_verdict(_test({"A": _full(), "B": _ts()}), rule)["pass"]
    # hard but fair: both models lose 20%, their relationship holds -> admitted
    hard = _test({"A": _full(m3=-0.21, mt=-0.19, ec=0.003, se=0.007), "B": _ts(mt=-0.22)})
    assert H.entry_verdict(hard, rule)["pass"]
    # unfair: the pair's edge jumps, or the order reverses beyond the noise
    jump = H.entry_verdict(_test({"A": _full(ec=0.09), "B": _ts()}), rule)
    assert not jump["pass"] and "pair edge moved" in jump["why"][0]
    flip = H.entry_verdict(_test({"A": _full(ec=-0.03, se=0.008), "B": _ts()}), rule)
    assert not flip["pass"] and any("order lost" in w for w in flip["why"])
    tie = H.entry_verdict(_test({"A": _full(ec=-0.01, se=0.008), "B": _ts()}), rule)
    assert tie["pass"]                                    # a tie within 2 SE is not reversed
    # unstable across cuts
    unst = H.entry_verdict(_test({"A": _full(mt=-0.02), "B": _ts(mt=-0.2)}), rule)
    assert not unst["pass"] and unst["spread"][TS] == pytest.approx(0.18)


def test_entry_verdict_needs_the_cuts_and_the_copies():
    rule = H.EntryRule()
    one = H.entry_verdict(_test({"A": _full()}), rule)
    assert not one["pass"] and one["cuts"] == 1
    no_full = H.entry_verdict(_test({"A": _ts(), "B": _ts()}), rule)
    assert not no_full["pass"] and no_full["full_cuts"] == 0
    assert any("chronos-3 never scored" in w for w in no_full["why"])
    assert not H.entry_verdict(_test({"A": _full(), "B": _full()}),
                               H.EntryRule(min_full_cuts=3))["pass"]
    assert H.entry_verdict(_test({"A": _full(), "B": _full()}),
                           H.EntryRule(min_full_cuts=2))["pass"]
    short = H.entry_verdict(_test({"A": _full(n=30), "B": _ts()}), rule)
    assert not short["pass"] and any("short" in w for w in short["why"])
    # our models never count: a house / king file in a cut is not a panel model
    ours = _test({"A": {"models": {"house": {"n": 300, "move": 0.0},
                                   "d71f": {"n": 300, "move": 0.0}}}, "B": _ts()})
    assert not H.entry_verdict(ours, rule)["pass"]
    assert not H.entry_verdict({"models": {}}, rule)["pass"]       # a v1 test
    assert not H.entry_verdict(None, rule)["pass"]


def test_entry_rule_reads_the_knobs():
    from cascade.shared.config.lane_d import parse_lane_d

    cfg = parse_lane_d({"public_weight": 0.8, "aug_entry_edge_move": 0.04,
                        "aug_entry_stability": 0.2, "aug_entry_min_cuts": 3,
                        "aug_entry_min_full_cuts": 2})
    assert H.EntryRule.of(cfg) == H.EntryRule(edge_move=0.04, stability=0.2, min_cuts=3,
                                              min_full_cuts=2)
    assert H.EntryRule.of(parse_lane_d({"public_weight": 0.8})) == H.EntryRule()
