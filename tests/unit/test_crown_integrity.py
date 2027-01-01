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
