"""Owner 2027-01-01 (spec change: crown integrity WITH enforcement): the
shared rules (cascade/shared/crown_integrity.py): parsing, the activation
boundaries, each mechanism's disposition, LOFO point reversal vs
confidence-only, the confirmation outcome and the operational failure
table. Numpy only; no model, no private transform."""

from __future__ import annotations

import json
import tomllib

import numpy as np
import pytest

from cascade.shared import crown_integrity as CI

VAL = {"validation_sha256": "ab" * 32}
ENF = {**VAL, "coverage_mode": "enforce", "exposure_mode": "enforce", "lofo_mode": "enforce",
       "advantage_mode": "enforce", "confirm_mode": "enforce"}


def _p(d, where="x"):
    return CI.parse_integrity({**VAL, **d}, where)


def _cov(n=800, parents=800, clusters=40, groups=("tsmix", "h0.0", "h0.1")):
    return {"groups": {g: {"valid": n, "retained": n, "parents": parents, "clusters": clusters,
                           "bands": {"short": n // 2, "long": n - n // 2}} for g in groups}}


def _exp(src=0.4, cl=0.1):
    return {"source": {"max": src, "argmax": "a"}, "cluster": {"max": cl, "argmax": "a|x"}}


def _lofo(by, pts, base=0.05):
    return {"base_lcb": base, "base_point": base + 0.03, "by_group": dict(by),
            "by_group_point": dict(pts)}


def _adv(src=0.3, cl=0.2):
    return {"source": {"max": src}, "cluster": {"max": cl}}


# ── parsing ────────────────────────────────────────────────────────────────


def test_absent_table_is_all_off():
    c = CI.parse_integrity(None, "lane_d")
    assert c == CI.IntegrityConfig() and not c.on()
    assert all(c.mode_at(m, 10**9) == "off" for m in CI.MECHANISMS)


@pytest.mark.parametrize("bad, msg", [
    ({"coverage_mode": "on"}, "coverage_mode must be one of"),
    ({"min_retained": 0}, "min_retained must be an integer"),
    ({"min_parents": True}, "min_parents must be an integer"),
    ({"max_source_copy_share": 1.5}, "max_source_copy_share must be a number"),
    ({"lofo_point_action": "maybe"}, "lofo_point_action must be one of"),
    ({"confirm_unavailable_action": "pass"}, "confirm_unavailable_action must be one of"),
    ({"nope": 1}, "unknown keys"),
    ({"lofo_mode": "enforce"}, "confirm_mode must be \"enforce\""),
    ({"lofo_mode": "enforce", "lofo_from": 100, "confirm_mode": "enforce",
      "confirm_from": 200}, "confirm_from 200 is after"),
])
def test_bad_tables_are_refused(bad, msg):
    with pytest.raises(ValueError, match=msg):
        CI.parse_integrity(bad, "lane_b_arch")


def test_activation_boundary_is_replayable():
    c = _p({"coverage_mode": "enforce", "coverage_from": 9_846_000,
                            "lofo_mode": "shadow"}, "lane_d")
    assert c.mode_at("coverage", 9_845_999) == "shadow"
    assert c.mode_at("coverage", 9_846_000) == "enforce"
    assert c.mode_at("coverage", None) == "shadow"
    assert c.mode_at("lofo", 0) == "shadow" and c.mode_at("exposure", 10**9) == "off"
    # the same inputs give the same disposition on every replay
    a1 = CI.assess(c, settlement=9_846_000, bar=0.03, passed=True, coverage=_cov(n=50))
    a2 = CI.assess(c, settlement=9_846_000, bar=0.03, passed=True, coverage=_cov(n=50))
    assert a1 == a2 and a1["action"] == CI.INCONCLUSIVE
    before = CI.assess(c, settlement=9_845_100, bar=0.03, passed=True, coverage=_cov(n=50))
    assert before["action"] == CI.PASS and before["would"] == CI.INCONCLUSIVE


def test_the_loaders_parse_and_round_trip(tmp_path):
    from cascade.laneb_arch.config import config_problems, load_arch_config
    from cascade.shared.config.lane_d import parse_lane_d
    from cascade.shared.config.loader import load_chain_config
    from cascade.validator.lane_d import lane_d_config_from_record, lane_d_config_record

    tab = {**ENF, "coverage_from": 9_846_000, "min_retained": 300, "lofo_from": 9_846_000,
           "confirm_from": 9_846_000, "advantage_from": 9_846_000, "exposure_from": 9_846_000,
           "lofo_point_action": "block", "confirm_k": 3}
    p = tmp_path / "laneb_arch.toml"
    body = "".join(f"{k} = {json.dumps(v)}\n" for k, v in tab.items())
    p.write_text("[lane_b_arch]\ndisguise_mode = \"enforce\"\ndisguise_hidden_k = 4\n"
                 "[lane_b_arch.integrity]\n" + body)
    got = load_arch_config(p)
    assert got.integrity == CI.parse_integrity(tab, "x") and got.integrity.min_retained == 300
    assert not [x for x in config_problems(got) if "integrity" in x]
    p.write_text("[lane_b_arch]\n[lane_b_arch.integrity]\nlofo_mode = \"enforce\"\n"
                 f"validation_sha256 = \"{'ab' * 32}\"\n")
    with pytest.raises(ValueError, match="confirm_mode"):
        load_arch_config(p)
    # lane D: through the chain loader, never in the judge record / signed params
    from pathlib import Path

    raw = tomllib.loads((Path(__file__).resolve().parents[2] / "chain.toml").read_text())
    raw.setdefault("lane_d", {})["integrity"] = dict(tab)
    ld = load_chain_config(raw=raw).lane_d
    assert ld.integrity.confirm_k == 3 and ld.integrity.mode_at("lofo", 9_846_000) == "enforce"
    off = parse_lane_d({"public_weight": 0.5})
    on = parse_lane_d({"public_weight": 0.5, "integrity": dict(tab)})
    assert off.integrity is None
    assert lane_d_config_record(off) == lane_d_config_record(on)
    assert lane_d_config_from_record(lane_d_config_record(on)) == off
    with pytest.raises(ValueError, match=r"\[lane_d.integrity\]"):
        parse_lane_d({"public_weight": 0.5, "integrity": {"coverage_mode": "yes"}})


# ── the mechanisms ─────────────────────────────────────────────────────────


def test_coverage_and_exposure_are_inconclusive_for_any_verdict():
    c = _p({"coverage_mode": "enforce", "exposure_mode": "enforce",
                            "min_bands": 2}, "x")
    ok = CI.assess(c, settlement=1, bar=0.03, passed=True, coverage=_cov(), exposure_=_exp())
    assert ok["action"] == CI.PASS and ok["checks"]["coverage"]["status"] == "ok"
    for kw, why in (({"coverage": _cov(n=150)}, "retained 150 < 200"),
                    ({"coverage": _cov(parents=10)}, "parents 10 < 200"),
                    ({"coverage": _cov(clusters=2)}, "clusters 2 < 5"),
                    ({"exposure_": _exp(src=0.95)}, "one source holds 0.950"),
                    ({"exposure_": _exp(cl=0.5)}, "one cluster holds 0.500")):
        args = {"coverage": _cov(), "exposure_": _exp(), **kw}
        a = CI.assess(c, settlement=1, bar=0.03, passed=True, **args)
        assert a["action"] == CI.INCONCLUSIVE, (kw, a)
        assert any(why in r for r in a["reasons"]), a["reasons"]
        # a failing verdict stays a fail, but the draw is still inconclusive
        assert CI.assess(c, settlement=1, bar=0.03, passed=False, **args)["action"] == \
            CI.INCONCLUSIVE
    one = {"groups": {"g": {"retained": 900, "parents": 900, "clusters": 9,
                            "bands": {"short": 900}}}}
    assert "horizon bands 1 < 2" in CI.assess(c, settlement=1, bar=0.03, passed=True,
                                              coverage=one, exposure_=_exp())["reasons"][0]


def test_lofo_point_reversal_vs_confidence_only():
    c = _p({"lofo_mode": "enforce", "confirm_mode": "enforce",
                            "lofo_point_action": "block",
                            "lofo_confidence_action": "confirm"}, "x")
    stable = _lofo({"a": 0.045, "b": 0.04}, {"a": 0.07, "b": 0.06})
    assert CI.assess(c, settlement=1, bar=0.03, passed=True, lofo=stable)["action"] == CI.PASS
    conf = _lofo({"a": 0.02, "b": 0.04}, {"a": 0.05, "b": 0.06})
    a = CI.assess(c, settlement=1, bar=0.03, passed=True, lofo=conf)
    assert a["action"] == CI.CONFIRM and a["implicated"] == ["a"]
    assert a["checks"]["lofo"]["kinds"]["confidence"] == ["a"]
    rev = _lofo({"a": -0.01, "b": 0.04}, {"a": 0.02, "b": 0.06})       # point < bar
    a = CI.assess(c, settlement=1, bar=0.03, passed=True, lofo=rev)
    assert a["action"] == CI.BLOCK and a["checks"]["lofo"]["kinds"]["point_reversal"] == ["a"]
    neg = _lofo({"a": -0.05, "b": 0.04}, {"a": -0.01, "b": 0.06})      # point <= 0
    assert CI.assess(c, settlement=1, bar=0.03, passed=True, lofo=neg)["action"] == CI.BLOCK
    # the drop fraction (0 = off)
    d = CI.with_(c, lofo_max_drop_frac=0.3, lofo_drop_action="confirm")
    frac = _lofo({"a": 0.031, "b": 0.045}, {"a": 0.06, "b": 0.07}, base=0.05)
    a = CI.assess(d, settlement=1, bar=0.03, passed=True, lofo=frac)
    assert a["action"] == CI.CONFIRM and a["checks"]["lofo"]["kinds"]["drop"] == ["a"]
    # a LOFO that could not be computed is inconclusive under enforce, never a pass
    bad = CI.assess(c, settlement=1, bar=0.03, passed=True, lofo={"error": "x"})
    assert bad["action"] == CI.INCONCLUSIVE
    assert CI.assess(c, settlement=1, bar=0.03, passed=True,
                     lofo=_lofo({"a": None}, {"a": None}))["action"] == CI.INCONCLUSIVE
    # a failing verdict: LOFO not applicable
    assert CI.assess(c, settlement=1, bar=0.03, passed=False, lofo=rev)["action"] == CI.PASS


def test_advantage_concentration():
    c = _p({"advantage_mode": "enforce", "advantage_action": "block"}, "x")
    assert CI.assess(c, settlement=1, bar=0.03, passed=True, advantage=_adv())["action"] == \
        CI.PASS
    a = CI.assess(c, settlement=1, bar=0.03, passed=True, advantage=_adv(src=1.2))
    assert a["action"] == CI.BLOCK and "one source contributes 1.200" in a["reasons"][0]
    a = CI.assess(c, settlement=1, bar=0.03, passed=True, advantage=_adv(cl=0.7))
    assert a["action"] == CI.BLOCK
    assert CI.assess(c, settlement=1, bar=0.03, passed=True, advantage=None)["action"] == \
        CI.INCONCLUSIVE


def test_edge_shares_and_exposure_math():
    x = np.array([0.1, 0.1, 0.0, -0.05])
    a = np.full(4, 0.25)
    got = CI.edge_shares(a, x, ["s1", "s1", "s2", "s3"])
    assert got["point"] == pytest.approx(0.0375)
    assert got["shares"]["s1"] == pytest.approx(0.05 / 0.0375) and got["argmax"] == "s1"
    assert CI.edge_shares(a, -x, ["a"] * 4)["shares"] is None       # no edge: nothing to share
    rows = [{"parent": f"p{i % 3}", "source": "a" if i < 6 else "b", "cluster": f"c{i % 2}"}
            for i in range(10)]
    e = CI.exposure(rows)
    assert e["source"]["copies"] == {"a": 0.6, "b": 0.4}
    # every parent appears under both sources: each holds all the parents
    assert e["source"]["parents"] == {"a": 1.0, "b": 1.0} and e["source"]["max"] == 1.0
    assert e["cluster"]["copies"] == {"c0": 0.5, "c1": 0.5}


def test_precedence_and_shadow():
    c = _p({"coverage_mode": "enforce", "lofo_mode": "shadow",
                            "confirm_mode": "shadow"}, "x")
    a = CI.assess(c, settlement=1, bar=0.03, passed=True, coverage=_cov(),
                  lofo=_lofo({"a": 0.0, "b": 0.05}, {"a": 0.02, "b": 0.06}))
    # LOFO in shadow: recorded (would), never acting
    assert a["action"] == CI.PASS and a["would"] == CI.CONFIRM
    c2 = _p(ENF, "x")
    a = CI.assess(c2, settlement=1, bar=0.03, passed=True, coverage=_cov(n=10),
                  exposure_=_exp(), advantage=_adv(src=0.9),
                  lofo=_lofo({"a": 0.0, "b": 0.05}, {"a": 0.02, "b": 0.06}))
    assert a["action"] == CI.INCONCLUSIVE           # inconclusive > block > confirm


# ── the confirmation ───────────────────────────────────────────────────────


def test_confirmation_outcomes_stand():
    c = _p({"lofo_mode": "enforce", "confirm_mode": "enforce"}, "x")
    a = CI.assess(c, settlement=1, bar=0.03, passed=True,
                  lofo=_lofo({"a": 0.02, "b": 0.05}, {"a": 0.05, "b": 0.06}))
    assert a["action"] == CI.CONFIRM
    ok = CI.confirm_outcome(c, a, settlement=1, bar=0.03,
                            confirm={"lcb": 0.035, "point": 0.06, "groups": 3})
    assert ok["action"] == CI.PASS and ok["confirm"]["status"] == "passed"
    no = CI.confirm_outcome(c, a, settlement=1, bar=0.03,
                            confirm={"lcb": 0.02, "point": 0.06, "groups": 3})
    assert no["action"] == CI.BLOCK and no["confirm"]["status"] == "failed"
    for conf in (None, {"error": "pod"}, {"lcb": 0.5, "point": 0.6, "groups": 1}):
        un = CI.confirm_outcome(c, a, settlement=1, bar=0.03, confirm=conf)
        assert un["action"] == CI.INCONCLUSIVE and un["confirm"]["status"] == "unavailable"
    blk = CI.with_(c, confirm_unavailable_action="block")
    assert CI.confirm_outcome(blk, a, settlement=1, bar=0.03, confirm=None)["action"] == CI.BLOCK


def test_the_failure_table_never_passes():
    assert CI.failure_disposition("eval_host_unreachable") == CI.RETRY
    assert CI.failure_disposition("confirm_pod_failure") == CI.RETRY
    assert CI.failure_disposition("compute_failure") == CI.INCONCLUSIVE
    assert CI.failure_disposition("confirm_failed") == CI.CHARGED
    assert CI.failure_disposition("something new") == CI.INCONCLUSIVE
    assert set(CI.FAILURES.values()) <= {CI.RETRY, CI.INCONCLUSIVE, CI.CHARGED}
    assert CI.PASS not in CI.FAILURES.values()


def test_summary_line_has_no_names():
    c = _p({"coverage_mode": "enforce"}, "x")
    a = CI.assess(c, settlement=1, bar=0.03, passed=True, coverage=_cov(n=5))
    line = CI.summary_line(a)
    assert "action=inconclusive" in line and "coverage:e:fail" in line


# ── the lanes' disposition plumbing ────────────────────────────────────────


def _failed(mech, why, action, **extra):
    return {mech: {"mode": "enforce", "status": "fail", "why": list(why), "action": action,
                   **extra}}


def test_lane_b_apply_integrity_and_the_inconclusive_cap():
    from cascade.laneb_arch.disguise import apply_integrity
    from cascade.laneb_arch.stats import Verdict

    v = Verdict(True, 0.05, 0.04, 0.02, 0.03, 900, 12, 4000, "", "", 0, live_lcb=0.01,
                public_weight=0.5)
    keep, code = apply_integrity(v, {"action": "pass"}, prior_inconclusive=0, cap=3)
    assert keep is v and code == ""
    lofo = _failed("lofo", ["point_reversal: ['h3.1']"], "block",
                   kinds={"point_reversal": ["h3.1"], "confidence": [], "drop": []})
    blk, code = apply_integrity(v, {"action": "block", "checks": lofo,
                                    "reasons": ["lofo: point_reversal: ['h3.1']"]},
                                prior_inconclusive=0, cap=3)
    assert not blk.passed and blk.target_lcb == 0.05 and code == "integrity_block"
    assert blk.guard_reason == "integrity: lofo_point" and blk.inconclusive == ""
    cov = _failed("coverage", ["group h2.1: retained 12 < 30"], "inconclusive")
    a = {"action": "inconclusive", "checks": cov,
         "reasons": ["coverage: group h2.1: retained 12 < 30"]}
    inc, code = apply_integrity(v, a, prior_inconclusive=2, cap=3)
    assert not inc.passed and inc.target_lcb is None and code == "integrity_inconclusive"
    assert inc.inconclusive == "integrity: coverage" and inc.n_live == 900
    cap, code = apply_integrity(v, a, prior_inconclusive=3, cap=3)
    assert code == "integrity_block" and cap.guard_reason == "integrity: inconclusive_cap,coverage"
    for x in (blk, inc, cap):
        assert not CI.HIDDEN_LABEL_RE.search(x.guard_reason + x.inconclusive)


def test_public_reason_is_typed_codes_only():
    """Owner 2027-01-01 (leak fix): the signed / miner-visible integrity text
    is a closed vocabulary of typed codes: no hidden group label, family name
    or per-group count, whatever the (unsigned) reasons hold."""
    c = _p({**ENF, "lofo_point_action": "block", "advantage_action": "block",
            "min_retained": 30, "max_cluster_edge_share": 0.1})
    cov = _cov(groups=("tsmix", "h2.1", "h0.0"))
    cov["groups"]["h2.1"]["retained"] = 12
    a = CI.assess(c, settlement=10, bar=0.03, passed=True, coverage=cov, exposure_=_exp(),
                  lofo={"base_lcb": 0.05, "by_group": {"h3.1": 0.01, "tsmix": 0.04},
                        "by_group_point": {"h3.1": -0.01, "tsmix": 0.05}},
                  advantage={"source": {"max": 0.2}, "cluster": {"max": 0.9}})
    assert any("h2.1" in r for r in a["reasons"]) and any("h3.1" in r for r in a["reasons"])
    assert CI.reason_codes(a) == ["coverage", "lofo_point", "advantage"]
    text = CI.public_reason(a)
    assert text == "integrity: coverage,lofo_point,advantage"
    assert not CI.HIDDEN_LABEL_RE.search(text) and "tsmix" not in text and "12" not in text
    # not computed / the assessment failed / an unresolved or failed confirmation
    nc = CI.assess(c, settlement=10, bar=0.03, passed=True, coverage=None, exposure_=_exp(),
                   lofo={"error": "x"}, advantage=None)
    assert CI.reason_codes(nc) == ["inconclusive:coverage", "inconclusive:lofo",
                                   "inconclusive:advantage"]
    assert CI.reason_codes({"error": "boom h1.2"}) == ["inconclusive:compute"]
    assert CI.reason_codes({"action": "inconclusive", "checks": {},
                            "reasons": ["compute_failure: KeyError"]}) == \
        ["inconclusive:compute"]
    assert CI.reason_codes({"action": "confirm", "checks": {}}) == ["inconclusive:confirm"]
    drop = {"action": "block", "checks": _failed(
        "lofo", ["drop: ['h0.0']"], "confirm",
        kinds={"point_reversal": [], "confidence": [], "drop": ["h0.0"]}),
        "confirm": {"status": "failed", "action": "block", "excluded": ["h1.0"]}}
    assert CI.public_reason(drop) == "integrity: lofo_drop,confirm"
    un = {**drop, "action": "inconclusive",
          "confirm": {"status": "unavailable", "action": "inconclusive", "why": "1 < 2 h9.9"}}
    assert CI.public_reason(un) == "integrity: lofo_drop,inconclusive:confirm"
    rg = {"action": "block", "checks": _failed("real_guard", ["real-data guard LCB"], "block")}
    assert CI.public_reason(rg) == "integrity: real_guard"
    # a shadow check's failure never names the enforced disposition
    sh = {"action": "block", "checks": {
        **_failed("advantage", ["one cluster"], "block"),
        "coverage": {"mode": "shadow", "status": "fail", "why": ["group h2.1"],
                     "action": "inconclusive"}}}
    assert CI.public_reason(sh) == "integrity: advantage"
    assert set(CI.reason_codes(a)) <= CI.REASON_CODES


def test_lane_d_folds_hold_requeue_cap_and_the_unsigned_block(monkeypatch, tmp_path):
    import cascade.validator.lane_d as L
    from cascade.shared.config.lane_d import parse_lane_d
    from cascade.validator import lane_d_disguise as LD
    from cascade.validator import lane_d_integrity as LI

    cfg = parse_lane_d({"public_weight": 0.5, "disguise_mode": "enforce",
                        "integrity": {**VAL, "coverage_mode": "enforce",
                                      "inconclusive_cap": 2}})
    A, B, C, H = "a" * 64, "b" * 64, "c" * 64, "d" * 64
    monkeypatch.setattr(LI, "integrity_assessments", lambda **k: {
        A: {"action": "inconclusive", "checks": {}, "implicated": [], "reasons": ["cov"]},
        B: {"action": "inconclusive", "checks": {}, "implicated": [], "reasons": ["cov"]},
        C: {"error": "boom"}})
    state = {"entries": {A: {}, B: {"integrity_holds": 2}, C: {}, H: {"integrity_block": True}}}
    cands = [{"digest": d, "held": False, "house": False} for d in (A, B, C)] + \
        [{"digest": H, "held": True, "house": False}]
    folds, requeue, blocked = L._integrity_folds(cfg, state, cands, {}, {}, {}, 0.03, 100,
                                                 "0x" + "1" * 64, tmp_path / "state.json")
    assert folds[A] is None and requeue == {A: 1, C: 1}          # an error = inconclusive
    assert folds[B] == L.INTEGRITY_BLOCK_FOLD and B in blocked   # the cap: a block
    assert folds[H] == L.INTEGRITY_BLOCK_FOLD                    # a marked hold stays blocked
    rec = json.loads((LD.record_dir(tmp_path / "state.json") / "integrity-100.json")
                     .read_text())
    assert set(rec["candidates"]) == {A, B, C}
    assert L._merge_folds({A: {"folded": {"crps": 0.1, "mase": 0.2}}}, folds)[A] is None
    m = L._merge_folds({B: {"folded": {"crps": 0.1, "mase": -2.0}}}, {B: L.INTEGRITY_BLOCK_FOLD})
    assert m[B] == {"folded": {"crps": -1.0, "mase": -2.0}}


def test_box_cost_of_a_confirmation_statistic_at_live_sizes():
    """The box cost of the heaviest enforced step per near verdict: lane B's
    confirmation statistic (the full B = 10,000, 4 groups x 630 copies, 3,000
    live windows) and lane D's (the verdict's max-T over a 3-member cohort,
    2,000 live windows + 4 x 750 confirmation copies, B = 10,000)."""
    import time
    import tracemalloc
    from dataclasses import replace

    from cascade.laneb_arch.disguise import disguised_stat
    from cascade.laneb_arch.stats import HalfScores
    from cascade.shared.config.lane_d import parse_lane_d
    from cascade.validator.lane_d import judge_cohort

    rng = np.random.default_rng(3)
    live = HalfScores(rng.normal(0.05, 0.2, 3000), [f"l{i % 40}" for i in range(3000)], 0, 0,
                      "timestral")
    cf = {f"c{j}": HalfScores(rng.normal(0.04, 0.2, 630), [f"d{i % 60}" for i in range(630)],
                              0, 0, "timestral") for j in range(4)}
    tracemalloc.start()
    t0 = time.process_time()
    st = disguised_stat(live, cf, w=0.5, alpha=0.05, B=10_000, seed="c")
    cpu_b = time.process_time() - t0
    _c, peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert np.isfinite(st["lcb"])
    cfg = replace(parse_lane_d({"public_weight": 0.5}), bootstrap_B=10_000)

    def sc(n, lv):
        return (np.abs(rng.normal(lv, 0.1, n)) + 0.01, np.abs(rng.normal(lv, 0.1, n)) + 0.01)

    king, mem = sc(2000, 1.0), [sc(2000, 0.95) for _ in range(3)]
    pk, pm = sc(3000, 1.0), [sc(3000, 0.95) for _ in range(3)]
    pub = {"anchor": pk, "members": pm, "clusters": [f"s{i % 4}|f{i % 31}" for i in range(3000)],
           "sources": [f"s{i % 4}" for i in range(3000)], "cells": None}
    tracemalloc.start()
    t0 = time.process_time()
    res = judge_cohort(king, mem, clusters=[f"l{i % 40}" for i in range(2000)], cfg=cfg,
                       seed="s|confirm", public=pub, bar=0.03)
    cpu_d = time.process_time() - t0
    _c, peak_d = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(res) == 3
    assert peak_b < 256 * 2**20 and peak_d < 256 * 2**20, (peak_b, peak_d)
    print(f"confirmation statistic: lane B cpu {cpu_b:.2f} s peak {peak_b / 2**20:.1f} MB; "
          f"lane D cpu {cpu_d:.2f} s peak {peak_d / 2**20:.1f} MB")


def test_no_enforce_without_a_passed_validation_record():
    with pytest.raises(ValueError, match="validation_sha256"):
        CI.parse_integrity({"coverage_mode": "enforce"}, "lane_d")
    with pytest.raises(ValueError, match="sha256 hex"):
        CI.parse_integrity({"coverage_mode": "shadow", "validation_sha256": "xyz"}, "lane_d")
    assert CI.parse_integrity({"coverage_mode": "shadow"}, "lane_d").coverage_mode == "shadow"
    ok = CI.parse_integrity({"coverage_mode": "enforce", "validation_sha256": "cd" * 32}, "x")
    assert ok.mode_at("coverage", 1) == "enforce"


# ── fail closed (go/no-go validation 2027-01-01, failure_probe.json) ───────

# the modules that emit a real-data guard status (record or top level)
_GUARD_EMITTERS = (("cascade/shared/disguise_real_guard.py", None),
                   ("cascade/validator/lane_d_real_guard.py", None),
                   ("cascade/laneb_arch/service.py", ("real_guard", "_guard_stat")))


def _emitted_guard_statuses() -> set[str]:
    """Every literal ``status`` the guard code can emit, read from the
    SOURCE (dict literals ``{"status": "<x>"}`` and ``status="<x>"``
    keywords), so a status added later is in this set without editing the
    test."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    out: set[str] = set()
    for rel, funcs in _GUARD_EMITTERS:
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        scopes = [tree] if funcs is None else [
            n for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in funcs]
        assert scopes, rel
        for scope in scopes:
            for n in ast.walk(scope):
                if isinstance(n, ast.Dict):
                    for k, v in zip(n.keys, n.values, strict=True):
                        if isinstance(k, ast.Constant) and k.value == "status" \
                                and isinstance(v, ast.Constant) and isinstance(v.value, str):
                            out.add(v.value)
                elif isinstance(n, ast.keyword) and n.arg == "status" \
                        and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
                    out.add(n.value.value)
    return out


def _judged(lcb=0.01, wb=False):
    return {"status": "judged", "lcb": lcb, "tau": 0.05, "would_block": wb, "n": 300}


def test_real_guard_every_emitted_status_fails_closed():
    """Bug 1 (FAIL-OPEN): the top-level lane D statuses no_raw_parents /
    reference_unscored passed under enforce. The disposition is an
    allow-list: judged decides by its LCB, too_few passes (the guard's own
    rule; an open owner decision), EVERY other status is INCONCLUSIVE."""
    emitted = _emitted_guard_statuses()
    # the scan sees the statuses the code emits today (both lanes)
    assert {"judged", "too_few", "no_raw_parents", "reference_unscored", "unscored", "error",
            "not_computed"} <= emitted, emitted
    assert set(CI.REAL_GUARD_DECIDED) == {"judged", "too_few"}
    for st in sorted(emitted | {"", "brand_new_status"}):
        reasons, act = CI.real_guard_problems({"status": st, "would_block": False})
        if st == "judged":
            assert act == CI.INCONCLUSIVE          # judged without a finite LCB
        elif st == "too_few":
            assert (reasons, act) == ([], CI.PASS)
        else:
            assert act == CI.INCONCLUSIVE and reasons, st
            assert CI.real_guard_problems({"status": st, "would_block": True})[1] == \
                CI.INCONCLUSIVE, st
    for rec in (None, {}, {"would_block": False}, {"status": None}, "judged", ["judged"]):
        assert CI.real_guard_problems(rec)[1] == CI.INCONCLUSIVE, rec
    assert CI.real_guard_problems(_judged())[1] == CI.PASS
    assert CI.real_guard_problems(_judged(0.09, True))[1] == CI.BLOCK
    for bad in (_judged(float("nan")), _judged(None), _judged(float("inf"), True),
                {**_judged(), "would_block": None}, {**_judged(), "would_block": "yes"}):
        assert CI.real_guard_problems(bad)[1] == CI.INCONCLUSIVE, bad
    # through assess under enforce: never a pass, never a block (uncharged)
    c = _p({"real_guard_mode": "enforce"})
    for st in sorted(emitted - set(CI.REAL_GUARD_DECIDED) | {"brand_new_status"}):
        a = CI.assess(c, settlement=1, bar=0.03, passed=True, real_guard={"status": st})
        assert a["action"] == CI.INCONCLUSIVE and a["checks"]["real_guard"]["status"] == \
            "fail", st
    assert CI.assess(c, settlement=1, bar=0.03, passed=True, real_guard=None)["action"] == \
        CI.INCONCLUSIVE
    assert CI.assess(c, settlement=1, bar=0.03, passed=True,
                     real_guard={"status": "too_few"})["action"] == CI.PASS
    # shadow: would only, never acting
    s = _p({"real_guard_mode": "shadow"})
    a = CI.assess(s, settlement=1, bar=0.03, passed=True, real_guard={"status": "no_raw_parents"})
    assert a["action"] == CI.PASS and a["would"] == CI.INCONCLUSIVE


def _lane_d_guard_cfg():
    from cascade.shared.config.lane_d import parse_lane_d

    return parse_lane_d({"public_weight": 0.5, "disguise_mode": "enforce",
                         "disguise_real_guard": "shadow",
                         "integrity": {**VAL, "real_guard_mode": "enforce",
                                       "inconclusive_cap": 3}})


@pytest.mark.parametrize("top", ["no_raw_parents", "reference_unscored", "error",
                                 "brand_new_status"])
def test_lane_d_top_level_guard_status_is_a_bench_hold_requeue(monkeypatch, tmp_path, top):
    """End to end on lane D's own plumbing (integrity_assessments +
    _integrity_folds): a top-level guard status other than judged is a hold
    (fold None: the gate signs bench_hold) and a re-queue, uncharged."""
    import cascade.validator.lane_d as L
    from cascade.validator import lane_d_real_guard as RG

    cfg = _lane_d_guard_cfg()
    D, K = "a" * 64, "k" * 64
    monkeypatch.setattr(RG, "real_guard_records", lambda **k: {"status": top})
    judged = {"verdicts": [{"digest": D, "cleared": True, "lcb": 0.08}],
              "cohorts": [{"index": 0, "members": [D], "king_digest": K, "window_ids": []}],
              "rows": []}
    state = {"king": {"digest": K}, "entries": {D: {}}}
    cands = [{"digest": D, "held": False, "house": False}]
    folds, requeue, blocked = L._integrity_folds(cfg, state, cands, judged,
                                                 {"_copies": [], "scores": {}}, {}, 0.03, 100,
                                                 "0x" + "1" * 64, tmp_path / "state.json")
    assert folds == {D: None} and requeue == {D: 1} and not blocked
    from cascade.validator import lane_d_disguise as LD

    rec = json.loads((LD.record_dir(tmp_path / "state.json") / "integrity-100.json")
                     .read_text())["candidates"][D]
    assert "error" not in rec                       # the guard's own path, not compute_failure
    assert rec["action"] == CI.INCONCLUSIVE and rec["checks"]["real_guard"]["status"] == "fail"
    assert rec["applied"].startswith("inconclusive 1/3")
    # a judged guard that passes stays a pass; one that would block is a block
    for models, want in (({D: _judged()}, CI.PASS), ({D: _judged(0.09, True)}, CI.BLOCK),
                         ({}, CI.INCONCLUSIVE)):
        monkeypatch.setattr(RG, "real_guard_records",
                            lambda models=models, **k: {"status": "judged", "models": models})
        folds, requeue, blocked = L._integrity_folds(
            cfg, state, cands, judged, {"_copies": [], "scores": {}}, {}, 0.03, 100,
            "0x" + "1" * 64, tmp_path / "state.json")
        got = CI.BLOCK if D in blocked else (CI.INCONCLUSIVE if D in requeue else CI.PASS)
        assert got == want, models


def test_empty_advantage_record_is_inconclusive_not_a_block():
    """Bug 2: a non-None but EMPTY advantage record was charged as
    advantage_action (block). Not computed is INCONCLUSIVE."""
    c = _p({"advantage_mode": "enforce", "advantage_action": "block"})
    for adv in ({}, {"source": {}}, {"source": {"max": 0.3}}, {"cluster": {"max": 0.2}},
                {"source": {"max": None}, "cluster": {"max": None}},
                {"source": {"max": float("nan")}, "cluster": {"max": 0.1}},
                {"source": None, "cluster": {"max": 0.1}}, {"source": {"max": "0.3"},
                                                             "cluster": {"max": 0.1}},
                # edge_shares of a non-positive point: nothing to decompose
                {"source": {"point": -0.1, "shares": None, "max": None, "argmax": None},
                 "cluster": {"point": -0.1, "shares": None, "max": None, "argmax": None}}):
        a = CI.assess(c, settlement=1, bar=0.03, passed=True, advantage=adv)
        assert a["action"] == CI.INCONCLUSIVE, adv
        assert a["checks"]["advantage"]["action"] == CI.INCONCLUSIVE
        assert CI.advantage_disposition(adv, c)[1] == CI.INCONCLUSIVE
    # a computed concentration still takes advantage_action
    assert CI.advantage_disposition(_adv(src=1.2), c)[1] == CI.BLOCK
    assert CI.advantage_disposition(_adv(), c) == ([], CI.PASS)
    # lane B applies it as an inconclusive row, uncharged
    from cascade.laneb_arch.disguise import apply_integrity
    from cascade.laneb_arch.stats import Verdict

    v = Verdict(True, 0.05, 0.04, 0.02, 0.03, 900, 12, 4000, "", "", 0)
    out, code = apply_integrity(v, CI.assess(c, settlement=1, bar=0.03, passed=True,
                                             advantage={}), prior_inconclusive=0, cap=3)
    assert code == "integrity_inconclusive" and out.target_lcb is None and not out.passed


def test_no_mechanism_fails_open_on_an_absent_or_malformed_record():
    """The audit of every mechanism (same pattern: unknown / absent -> pass)."""
    c = _p({**ENF, "real_guard_mode": "enforce", "lofo_max_drop_frac": 0.3,
            "lofo_drop_action": "confirm"})
    good = {"coverage": _cov(), "exposure_": _exp(),
            "lofo": _lofo({"a": 0.045, "b": 0.04}, {"a": 0.07, "b": 0.06}),
            "advantage": _adv(), "real_guard": _judged()}
    assert CI.assess(c, settlement=1, bar=0.03, passed=True, **good)["action"] == CI.PASS
    bad = {"exposure_": [{}, {"source": {"max": 0.1}}, {"source": {"max": None, "argmax": "a"},
                                                        "cluster": {"max": 0.1, "argmax": "x"}},
                         {"source": {"max": float("nan"), "argmax": "a"},
                          "cluster": {"max": 0.1, "argmax": "x"}},
                         CI.exposure([])],                      # no kept copy at all
           "lofo": [{}, _lofo({}, {}), {"base_lcb": 0.05},
                    _lofo({"a": float("nan"), "b": 0.04}, {"a": 0.07, "b": 0.06}),
                    _lofo({"a": 0.045}, {"a": float("nan")}),
                    {**_lofo({"a": 0.045}, {"a": 0.07}), "base_lcb": None},  # drop on, no base
                    _lofo({"a": 0.045}, {"a": 0.07}, base=float("nan"))],
           "coverage": [{}, {"groups": {}}, {"error": "x"}]}
    for key, recs in bad.items():
        for r in recs:
            a = CI.assess(c, settlement=1, bar=0.03, passed=True, **{**good, key: r})
            assert a["action"] == CI.INCONCLUSIVE, (key, r, a["reasons"])
    # the confirmation: no finite LCB / point is unavailable, never a charged failure
    lc = _p({"lofo_mode": "enforce", "confirm_mode": "enforce"})
    a = CI.assess(lc, settlement=1, bar=0.03, passed=True,
                  lofo=_lofo({"a": 0.02, "b": 0.05}, {"a": 0.05, "b": 0.06}))
    assert a["action"] == CI.CONFIRM
    for conf in ({"groups": 3}, {"lcb": None, "point": 0.06, "groups": 3},
                 {"lcb": 0.04, "groups": 3}, {"lcb": float("nan"), "point": 0.06, "groups": 3},
                 {"lcb": 0.04, "point": float("nan"), "groups": 3}):
        out = CI.confirm_outcome(lc, a, settlement=1, bar=0.03, confirm=conf)
        assert out["action"] == CI.INCONCLUSIVE and out["confirm"]["status"] == "unavailable", \
            conf
    # an absent / unknown action under enforce is inconclusive (both lanes)
    for act in (None, "", "confirm", "weird"):
        assert CI.enforced_action(act, enforced=True) == CI.INCONCLUSIVE
    assert CI.enforced_action(None, enforced=False) == CI.PASS
    assert CI.enforced_action("confirm", enforced=False) == CI.INCONCLUSIVE
    for act in (CI.PASS, CI.BLOCK, CI.INCONCLUSIVE):
        assert CI.enforced_action(act, enforced=True) == act
    from cascade.laneb_arch.disguise import apply_integrity
    from cascade.laneb_arch.stats import Verdict

    v = Verdict(True, 0.05, 0.04, 0.02, 0.03, 900, 12, 4000, "", "", 0)
    for act in (None, "confirm", "weird"):
        out, code = apply_integrity(v, {"action": act, "reasons": ["x"]},
                                    prior_inconclusive=0, cap=3)
        assert code == "integrity_inconclusive" and not out.passed, act


def _lane_b_dis(monkeypatch, *, guard_rec, prior=0, cap=3):
    """A minimal lane B ``_Disguise`` whose guard record is ``guard_rec``
    (the stat patched), under ``disguise_real_guard = "enforce"``."""
    from types import SimpleNamespace

    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch import service as S

    d = object.__new__(S._Disguise)
    cfg = SimpleNamespace(disguise_real_guard="enforce", disguise_real_guard_k=1000,
                          disguise_real_guard_tau=0.05, disguise_mode="enforce",
                          public_source="lane_d_cut",
                          integrity=CI.IntegrityConfig(inconclusive_cap=cap))
    d.DR, d.key, d.job = DR, "job-1", {"hotkey": "h", "entry_digest": "e" * 64}
    d.ctx = SimpleNamespace(cfg=cfg)
    d.wins, d.gwins = ([1], [1]) if guard_rec is not None else ([], [])
    d.ent_q = d.ref_q = d.gref_q = object()
    monkeypatch.setattr(S._Disguise, "_guard_stat", lambda self, *a, **k: dict(guard_rec or {}))
    monkeypatch.setattr(S._Disguise, "_prior_inconclusive", lambda self: prior)
    return d


def test_lane_b_guard_not_judged_is_an_inconclusive_row(monkeypatch):
    """Lane B's own enforced guard (disguise_real_guard = "enforce"): the
    same allow-list. not_computed (no raw parents) was a pass; it is an
    inconclusive row through the #1175 path, the cap-th a block."""
    from cascade.laneb_arch.stats import Verdict

    v = Verdict(True, 0.05, 0.04, 0.02, 0.03, 900, 12, 4000, "", "", 0)
    d = _lane_b_dis(monkeypatch, guard_rec=None)                  # no raw parents
    out = d.real_guard(v)
    assert d.guard["status"] == "not_computed"
    assert not out.passed and out.target_lcb is None
    assert out.inconclusive == "integrity: inconclusive:real_guard"
    assert d.guard["applied"] == "integrity_inconclusive"
    d = _lane_b_dis(monkeypatch, guard_rec=None, prior=3, cap=3)  # the cap: a block
    out = d.real_guard(v)
    assert not out.passed and "inconclusive_cap" in out.guard_reason
    for rec, want in (({**_judged(), "status": "judged"}, "pass"),
                      ({**_judged(0.09, True)}, "block"),
                      ({"status": "too_few", "would_block": False, "lcb": None}, "pass"),
                      ({**_judged(float("nan"))}, "inconclusive"),
                      ({"status": "brand_new_status", "would_block": False}, "inconclusive")):
        d = _lane_b_dis(monkeypatch, guard_rec=rec)
        out = d.real_guard(v)
        got = "pass" if out is v else ("inconclusive" if out.target_lcb is None else "block")
        assert got == want, rec
        if want == "block":
            assert d.guard["blocked"] and "real-data guard: LCB 0.0900" in out.guard_reason
    # a failing verdict is never touched; shadow never acts
    f = Verdict(False, 0.01, 0.04, 0.02, 0.03, 900, 12, 4000, "", "", 0)
    assert _lane_b_dis(monkeypatch, guard_rec=None).real_guard(f) is f
    d = _lane_b_dis(monkeypatch, guard_rec=None)
    d.ctx.cfg.disguise_real_guard = "shadow"
    assert d.real_guard(v) is v
