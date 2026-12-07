"""Lane D fresh-only score + old-window guard (owner 2026-12-07; README.md).

Settlement 9668700: 537ba5ab cleared KING_D c6d4b61f by +4.95 % on live
windows that were mostly targets observed BEFORE its reveal (+18.3 % there,
-3.3 % on targets after it). These tests pin (1) that ``embargo_hours = 0``
with a forward margin judges only post-reveal targets and that the frozen
satellite checker pays such a report, and (2) the old-window guard: its draw,
its statistic and its fold into the gate's signed LCBs, which the frozen
checker's own rule re-derives.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from tests.accept.w_hz.helpers import (
    BAND_RAW,
    BOUNDARY_1,
    CHALLENGER_UID,
    HASH_A,
    HOUR,
    LIVE_ONLY,
    MINUTE,
    REPO,
    T0,
    band_cfg,
    band_series,
    entry,
    feeds_for,
    fixture_key,
    forecasts,
    house,
    old_tree,
    run_old_checker,
    settle,
    write_band_pool,
)

RELEASED = ("890fe6d1", "0445a442")
# Owner 2026-12-07 ("add 24 hour delay from when someone gets eval too, so
# there [are] more live windows"): eval_delay_hours 6 -> 24 (overlay key).
FRESH = {"embargo_hours": 0.0, "forward_margin_hours": 1.0, "eval_delay_hours": 24.0,
         "min_fresh_window_share": 0.2, "max_windows_per_settlement": 5000}
# the seq 13 [lane_d] values (the fixtures keep their small window floor)
SEQ13 = {**FRESH, "min_windows": 300}
DAY = 86_400


def _has(release: str) -> None:
    got = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{release}^{{commit}}"],
                         capture_output=True, text=True)
    assert got.returncode == 0, f"release {release} is not in this clone: {got.stderr}"


# ── 1. fresh-only live set (overlay keys, no code change) ───────────────────


def _fleet(tag, start, n=24):
    return [band_series(f"{tag}-s{i % 4}-{i}", f"src{i % 4}", freq="min", step=MINUTE,
                        region=736, start=start + i * 7, bound=start) for i in range(n)]


def _fresh_report(tmp_path, **over):
    """Bob (T0 + 14 h) with fleet one BEFORE his reveal (inside 48 h: an
    embargo window under the deployed rule) and fleet two after it."""
    from cascade.validator.lane_d import load_pool_for

    cfg = band_cfg(**{**FRESH, **over})
    t_bob = T0 + 14 * HOUR
    bob, h = entry("bob", reveal_ts=t_bob), house()
    one, two = _fleet("one", T0 + HOUR), _fleet("two", t_bob + 2 * HOUR)
    d = write_band_pool(tmp_path / "pool", one + two, feeds=feeds_for(one + two, 48.0),
                        snapshot="fresh")
    p = load_pool_for(d, cfg)
    fc = forecasts([p], [bob["digest"]], h["digest"])
    out = settle(cfg, BOUNDARY_1, d, [bob], h, fc, {bob["hotkey"]: CHALLENGER_UID},
                 tmp_path / "state.json", HASH_A)
    return out.report, bob, t_bob


def test_embargo_zero_judges_only_targets_after_the_reveal_and_margin(tmp_path):
    rep, bob, t_bob = _fresh_report(tmp_path)
    cohorts = [c for c in rep["cohorts"] if bob["digest"] in c["members"]]
    assert len(cohorts) == 1, "Bob was not judged on the post-reveal fleet"
    win = {w["window_id"]: w for w in rep["windows"]}
    ids = cohorts[0]["window_ids"]
    assert ids and all(int(win[i]["min_target_ts"]) > t_bob + HOUR for i in ids), \
        "a judged live window's target is not after the reveal + forward margin"
    assert not any(win[i]["embargo_window"] for i in ids)
    assert all(float(win[i]["embargo_hours"]) == 0.0 for i in ids)


def test_the_deployed_embargo_still_admits_pre_reveal_targets(tmp_path):
    """The contrast (the 9668700 defect): at 48 h the pre-reveal fleet is in."""
    rep, bob, t_bob = _fresh_report(tmp_path, embargo_hours=48.0, forward_margin_hours=0.0)
    win = {w["window_id"]: w for w in rep["windows"]}
    ids = [i for c in rep["cohorts"] if bob["digest"] in c["members"] for i in c["window_ids"]]
    assert any(int(win[i]["min_target_ts"]) < t_bob for i in ids)


@pytest.mark.parametrize("release", RELEASED)
def test_the_released_checker_pays_a_fresh_only_report(tmp_path, release):
    """Frozen satellites read embargo_hours / forward_margin_hours /
    eval_delay_hours / min_windows from the overlay: no burn, no finding on a
    report judged under them (eval delay 24 h)."""
    rep, *_ = _fresh_report(tmp_path)
    _has(release)
    tree = old_tree(tmp_path, release)
    raw = {**BAND_RAW, **LIVE_ONLY, **FRESH}
    res = run_old_checker(tree, rep, raw, fixture_key("signer").ss58_address, tmp_path)
    assert res["transient"] == "", res
    assert res["burn"] is None, res
    assert res["findings"] == [], res


def test_an_entry_is_first_judged_24_hours_after_its_reveal():
    from cascade.validator.lane_d import _judging_start_skip

    cfg = band_cfg(**FRESH)
    assert cfg.eval_delay_hours == 24.0
    delay = 3600.0 * cfg.eval_delay_hours
    t = T0
    assert _judging_start_skip(t + 23 * HOUR, t, None, delay) == "before_eval_delay"
    assert _judging_start_skip(t + 24 * HOUR, t, None, delay) is None


@pytest.mark.parametrize("release", RELEASED)
def test_the_released_config_loader_takes_the_seq13_lane_d_keys(tmp_path, release):
    """The frozen satellites parse the seq 13 [lane_d] keys (eval_delay_hours
    24, embargo 0, margin 1, min_windows 300) as their own config."""
    _has(release)
    tree = old_tree(tmp_path, release)
    code = ("import json,sys; sys.path.insert(0, sys.argv[1]); import cascade; "
            "assert cascade.__file__.startswith(sys.argv[1]); "
            "from cascade.shared.config.lane_d import parse_lane_d; "
            "c = parse_lane_d(json.loads(sys.argv[2]), era_blocks_at=lambda _b: 3600); "
            "print(json.dumps([c.eval_delay_hours, c.embargo_hours, c.forward_margin_hours, "
            "c.min_windows]))")
    raw = {**BAND_RAW, **LIVE_ONLY, **SEQ13}
    out = subprocess.run([sys.executable, "-I", "-c", code, str(tree), json.dumps(raw)],
                         capture_output=True, text=True, cwd=str(tmp_path))
    assert out.returncode == 0, out.stderr[-2000:]
    assert json.loads(out.stdout.strip().splitlines()[-1]) == [24.0, 0.0, 1.0, 300]


def test_the_overlay_bounds_admit_the_seq13_lane_d_keys():
    """The owner's publish tool (plan_overlay) runs these envelopes."""
    from cascade.shared.netconfig_bounds import value_refusals

    keys = ("embargo_hours", "forward_margin_hours", "min_windows", "eval_delay_hours")
    assert value_refusals({"lane_d": {k: SEQ13[k] for k in keys}}) == []


# ── 2. the old-window guard ─────────────────────────────────────────────────


def _cfg(**over):
    from cascade.shared.config.lane_d import parse_lane_d

    raw = {**BAND_RAW, **LIVE_ONLY, "guard_windows": 50, "guard_days": 120.0,
           "guard_min_age_hours": 48.0, "guard_per_feed": 3, **over}
    return parse_lane_d(raw, era_blocks_at=lambda _b: 3600)


def _pool(n_series=30, n_feeds=6, hist_n=6000, step=3600, end_ts=T0):
    rng = np.random.default_rng(3)
    ws = []
    for i in range(n_series):
        h = 20 + np.sin(np.arange(hist_n) * 2 * np.pi / 24) + rng.normal(0, 0.1, hist_n)
        ts = np.asarray([end_ts + k * step for k in range(64)], dtype=np.int64)
        ws.append({"window_id": f"s{i}~f{i % n_feeds}.c0:{int(ts[0])}:h64", "series_id": f"s{i}",
                   "feed": f"f{i % n_feeds}", "source": f"f{i % n_feeds}", "history": h,
                   "target_ts": ts, "seasonal_period": 24})
    return {"windows": ws}


def test_guard_knobs_parse_default_off_and_round_trip_the_judge_request():
    from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d
    from cascade.validator.lane_d import lane_d_config_from_record, lane_d_config_record

    assert LaneDConfig().guard_windows == 0, "the guard must default off (the rule before)"
    base = parse_lane_d({**BAND_RAW, **LIVE_ONLY}, era_blocks_at=lambda _b: 3600)
    assert base.guard_windows == 0
    cfg = _cfg()
    assert (cfg.guard_windows, cfg.guard_days, cfg.guard_min_age_hours, cfg.guard_per_feed) == \
        (50, 120.0, 48.0, 3)
    assert lane_d_config_from_record(lane_d_config_record(cfg)) == cfg
    with pytest.raises(ValueError):
        _cfg(guard_min_age_hours=24.0 * 200)


def test_guard_params_are_not_signed_parameters():
    from cascade.validator.lane_d import _params

    assert not any(k.startswith("guard") for k in _params(_cfg()))


def test_guard_draw_is_deterministic_old_capped_and_univariate():
    from cascade.validator.lane_d_guard import draw_guard_windows

    cfg, pool = _cfg(), _pool()
    pool["windows"].append({**pool["windows"][0], "window_id": "mc:1:h64", "series_id": "mc",
                            "history": np.ones((2, 6000))})
    bts = T0 + 6 * HOUR
    a = draw_guard_windows(pool, cfg, boundary_ts=bts, seed="x")
    b = draw_guard_windows(pool, cfg, boundary_ts=bts, seed="x")
    assert [w["window_id"] for w in a] == [w["window_id"] for w in b]
    assert a and len(a) <= cfg.guard_windows
    assert [w["window_id"] for w in draw_guard_windows(pool, cfg, boundary_ts=bts, seed="y")] \
        != [w["window_id"] for w in a]
    feeds = [w["feed"] for w in a]
    assert max(feeds.count(f) for f in set(feeds)) <= cfg.guard_per_feed
    for w in a:
        assert bts - cfg.guard_days * DAY < w["t_end"] <= bts - cfg.guard_min_age_hours * HOUR
        assert w["target"].shape == (64,) and w["history"].ndim == 1
        assert w["history"].size >= 512
    assert not any(w["window_id"].startswith("guard:mc:") for w in a), "multichannel drawn"
    assert draw_guard_windows(pool, _cfg(guard_windows=0), boundary_ts=bts, seed="x") == []


class _Forecaster:
    """Forecasts each history's last value, shifted by a per-digest bias."""

    def __init__(self, bias):
        self.bias, self.calls = bias, []

    def forecast(self, digest, *, context, horizon, windows):
        self.calls.append(digest)
        levels = np.linspace(-1, 1, 9)
        out = []
        for w in windows:
            last = float(np.asarray(w["history"])[-1]) + self.bias[digest]
            out.append(np.tile(last + 0.2 * levels, (horizon, 1)))
        return np.stack(out)


K, H, GOOD, BAD = "k" * 64, "h" * 64, "a" * 64, "b" * 64


def _guard(bias):
    from cascade.validator.lane_d_guard import compute_guard

    fc = _Forecaster(bias)
    g = compute_guard(fc, pool=_pool(), cfg=_cfg(), boundary_ts=T0 + 6 * HOUR, seed="s",
                      candidates=[GOOD, BAD], king_d=K, house=H,
                      need={K: 4096, H: 4096, GOOD: 4096, BAD: 4096})
    return g, fc


def test_guard_blocks_a_candidate_worse_than_the_king_on_old_windows():
    g, fc = _guard({K: 0.0, H: 0.0, GOOD: 0.0, BAD: 3.0})
    assert g["windows"] > 0 and set(g["results"]) == {GOOD, BAD}
    assert sorted(set(fc.calls)) == sorted({K, H, GOOD, BAD})
    bad, good = g["results"][BAD], g["results"][GOOD]
    assert all(bad["lcb"][r][m] < -0.01 for r in ("king_d", "house") for m in ("crps", "mase"))
    assert all(good["lcb"][r][m] >= -0.01 for r in ("king_d", "house") for m in ("crps", "mase"))
    json.dumps(g)  # plain JSON: it travels in the settle reply and the report


def test_guard_without_scores_is_none():
    from cascade.validator.lane_d_guard import compute_guard

    g = compute_guard(_Forecaster({K: 0.0, H: 0.0, GOOD: 0.0}), pool=_pool(), cfg=_cfg(),
                      boundary_ts=T0 + 6 * HOUR, seed="s", candidates=[GOOD], king_d=K,
                      house=H, need={K: 4096, GOOD: 4096})          # no house context
    assert g["results"] == {GOOD: None}


def _res(outcome="pass", v=0.02):
    return {"digest": GOOD, "outcome": outcome,
            "lcb": {r: {"crps": v, "mase": v} for r in ("king_d", "house")},
            "blocked_by": [], "session": "s1"}


def test_merge_takes_the_worst_lcb_and_rederives_the_outcome():
    from cascade.validator.lane_d_guard import merge_into_gate

    bad = {"lcb": {"king_d": {"crps": -0.05, "mase": 0.01}, "house": {"crps": 0.03, "mase": 0.04}}}
    got = merge_into_gate(_res(), bad, 0.01)
    assert got["outcome"] == "gate_regression" and got["blocked_by"] == ["king_d"]
    assert got["lcb"]["king_d"] == {"crps": -0.05, "mase": 0.01}
    assert got["lcb"]["house"] == {"crps": 0.02, "mase": 0.02}
    ok = {"lcb": {r: {"crps": 0.5, "mase": 0.5} for r in ("king_d", "house")}}
    assert merge_into_gate(_res(), ok, 0.01) == _res()
    hold = {"digest": GOOD, "outcome": "bench_hold", "lcb": None, "blocked_by": [],
            "session": "s1"}
    assert merge_into_gate(hold, bad, 0.01) == hold
    assert merge_into_gate(_res(), None, 0.01) == _res()


class _Bench:
    session_id = "s1"

    def paired(self, dg, king, house_d, *, suites):
        return {"r": dg}, {"r": king}, {"r": house_d}


def _gate(monkeypatch, guard):
    import cascade.validator.lane_d as L
    from cascade.shared.config.lane_d import LaneDConfig

    monkeypatch.setattr(L, "paired_gate", lambda *a, **k: {
        "outcome": "pass", "session": "s1", "blocked_by": [],
        "lcb": {r: {"crps": 0.02, "mase": 0.02} for r in ("king_d", "house")}})
    state = {"king": {"digest": K}, "house": {"digest": H}}
    cands = [{"digest": GOOD, "lcb": 0.05, "reveal_ts": 1, "held": False, "house": False}]
    return L._run_gate(cands, state, LaneDConfig(), 100, "0x" + "1" * 64, None, _Bench(),
                       {}, guard=guard)


def test_run_gate_folds_the_guard_in(monkeypatch):
    bad = {"lcb": {r: {"crps": -0.2, "mase": -0.2} for r in ("king_d", "house")}}
    rec, out = _gate(monkeypatch, {"results": {GOOD: bad}})
    assert out == {GOOD: "gate_regression"}
    assert rec["results"][0]["blocked_by"] == ["house", "king_d"]
    rec, out = _gate(monkeypatch, None)
    assert out == {GOOD: "pass"}, "no guard record (in-process path): the gate as before"


def test_run_gate_holds_a_candidate_the_guard_could_not_judge(monkeypatch):
    rec, out = _gate(monkeypatch, {"results": {GOOD: None}})
    assert out == {GOOD: "bench_hold"}
    assert rec["results"][0]["lcb"] is None and rec["results"][0]["blocked_by"] == []
    rec, out = _gate(monkeypatch, {"results": {}, "error": "no guard in the reply"})
    assert out == {GOOD: "bench_hold"}


_OLD_RULE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import cascade
assert cascade.__file__.startswith(sys.argv[1]), cascade.__file__
from cascade.audit.lane_d import _result_problem
print(json.dumps([_result_problem(i, r, 0.01) for i, r in enumerate(json.loads(sys.argv[2]))]))
"""


@pytest.mark.parametrize("release", RELEASED)
def test_the_released_gate_rule_rederives_every_merged_outcome(tmp_path, release):
    """The frozen checker's own ``paired_gate`` re-derivation agrees with the
    merged results (pass, regression on either ref, hold): no ld_crown burn."""
    from cascade.validator.lane_d import _gate_result
    from cascade.validator.lane_d_guard import merge_into_gate

    _has(release)
    tree = old_tree(tmp_path, release)
    guards = [{"lcb": {r: {"crps": c, "mase": m} for r, (c, m) in g.items()}} for g in (
        {"king_d": (0.3, 0.3), "house": (0.3, 0.3)},
        {"king_d": (-0.02, 0.3), "house": (0.3, 0.3)},
        {"king_d": (0.3, 0.3), "house": (0.3, -0.011)},
        {"king_d": (-0.5, -0.5), "house": (-0.5, -0.5)})]
    results = [merge_into_gate(_res(), g, 0.01) for g in guards]
    results.append(_gate_result({"outcome": "bench_hold", "session": "s1"}, GOOD))
    assert [r["outcome"] for r in results] == ["pass", "gate_regression", "gate_regression",
                                               "gate_regression", "bench_hold"]
    out = subprocess.run([sys.executable, "-I", "-c", _OLD_RULE, str(tree), json.dumps(results)],
                         capture_output=True, text=True, cwd=str(tmp_path))
    assert out.returncode == 0, out.stderr[-2000:]
    assert json.loads(out.stdout.strip().splitlines()[-1]) == [None] * len(results)


# ── 3. offloaded end to end: the eval host computes it, the box applies it ──


def test_offloaded_guard_failure_holds_the_crown(tmp_path):
    """W-OFFBOX rig with the guard on: W8c's table forecaster cannot forecast
    the guard's windows (or the fixture's short histories give none), so the
    guard cannot judge the candidate on the eval host and the box holds it
    (bench_hold), recording the guard in the open extension. With the guard
    off (the default) the same rig crowns (w_offbox identity test)."""
    import dataclasses

    from cascade.validator.lane_d_guard import GUARD_EXTENSION
    from cascade.validator.lane_d_wiring import report_key
    from tests.accept.w_offbox import helpers as h

    fx = h.w8b.fixture(tmp_path / "fx")
    off = h.w8c.Rig(tmp_path / "off", fx=fx)
    off.cfg = dataclasses.replace(off.cfg, lane_d=dataclasses.replace(off.cfg.lane_d,
                                                                      guard_windows=50))
    h.offloaded(off, h.copy_pins(fx, tmp_path / "host_pool"))
    store = h.w8b.Store()
    h.step(off, store)(h.B1)
    rep = json.loads(store.objects[report_key(h.B1)])
    assert rep["crowned"] is None, "a candidate the guard could not judge crowned"
    assert [r["outcome"] for r in rep["gate"]["results"]] == ["bench_hold"]
    ext = rep["extensions"][GUARD_EXTENSION]
    assert ext["results"] == {fx["x"]: None}
