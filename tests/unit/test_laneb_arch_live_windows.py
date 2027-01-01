"""Lane B's own live windows (owner 2026-12-28, "lane B: more live target
windows"): a shorter short band (32 points for sub-daily series), a looser
over-lag limit, lane B's own unfiltered pool. Lane B only: lane D's pool,
its pins and its ``[lane_d]`` terms are untouched. Torch-free."""

from __future__ import annotations

import dataclasses
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.laneb_arch.config import (
    DEFAULT_LIVE_MAX_MIRROR_LAG_HOURS,
    DEFAULT_LIVE_SHORT_HORIZONS,
    ArchConfig,
    load_arch_config,
)
from cascade.laneb_arch.windows import (
    draw,
    eligible_live,
    live_candidates_from_pool,
    live_rules_needed,
    live_rules_record,
    load_live_pool,
    parse_live_rules,
    series_key,
)
from cascade.validator.lane_d_forward import window_reason

BH = "0x" + "ab" * 32


def _pool(tmp_path, *, lag=1.0, extra=()):
    """A band pool_d/1 snapshot (lane D's W-HZ fixture): minutely series
    (bands 64 / 480 / 736) whose whole region follows ``bound``, plus
    ``extra`` series; every feed at mirror lag ``lag``."""
    from tests.accept.w_hz import helpers as hz

    bound = hz.T0 + 6 * hz.HOUR
    fleet = hz.minute_fleet(bound=bound, sources=2, per_source=3) + list(extra)
    feeds = hz.feeds_for(fleet)
    for f in feeds.values():
        f["mirror_lag_hours"] = lag
    d = hz.write_band_pool(tmp_path / "pool", fleet, feeds=feeds)
    return d, hz.band_cfg(), bound


# ── knobs: defaults, loader parse, round trip ───────────────────────────────


def test_the_owner_defaults():
    c = ArchConfig()
    assert c.live_short_horizons == {"subdaily": 32, "daily": 32} == DEFAULT_LIVE_SHORT_HORIZONS
    assert c.live_max_mirror_lag_hours == 168.0 == DEFAULT_LIVE_MAX_MIRROR_LAG_HOURS
    assert c.live_pool_pins == "" and c.live_pool_root == ""
    assert c.live_windows == 2000                     # the draw size is unchanged


def test_every_new_knob_is_parsed_from_laneb_arch_toml(tmp_path):
    """The defect class: a dataclass field the loader never parses silently
    no-ops. Every knob set in TOML must come back from load_arch_config."""
    p = tmp_path / "laneb_arch.toml"
    p.write_text("[lane_b_arch]\n"
                 "live_short_horizons = { subdaily = 64, daily = 32, weekly = 64 }\n"
                 "live_max_mirror_lag_hours = 48.5\n"
                 'live_pool_pins = "/root/cascade-state/lane-b/pool_b_pins.json"\n'
                 'live_pool_root = "/root/lane_d_pool_d/pool_b"\n')
    c = load_arch_config(p)
    assert c.live_short_horizons == {"subdaily": 64, "daily": 32, "weekly": 64}
    assert isinstance(c.live_short_horizons, dict)
    assert c.live_max_mirror_lag_hours == 48.5
    assert c.live_pool_pins == "/root/cascade-state/lane-b/pool_b_pins.json"
    assert c.live_pool_root == "/root/lane_d_pool_d/pool_b"
    # round trip: the loaded config is the same object as one built by hand
    assert c == ArchConfig(live_short_horizons={"subdaily": 64, "daily": 32, "weekly": 64},
                           live_max_mirror_lag_hours=48.5,
                           live_pool_pins="/root/cascade-state/lane-b/pool_b_pins.json",
                           live_pool_root="/root/lane_d_pool_d/pool_b")
    p.write_text("[lane_b_arch]\nlive_short_horizons = {}\n")
    assert load_arch_config(p).live_short_horizons == {}


@pytest.mark.parametrize("body,why", [
    ("live_short_horizons = { hourly = 32 }", "unknown frequency classes"),
    ("live_short_horizons = { subdaily = 16 }", "multiple of 32"),
    ("live_short_horizons = { subdaily = 48 }", "multiple of 32"),
    ("live_short_horizons = { subdaily = true }", "multiple of 32"),
    ("live_short_horizons = 32", "must be a table"),
    ("live_max_mirror_lag_hours = 0", "live_max_mirror_lag_hours"),
    ("live_max_mirror_lag_hours = inf", "live_max_mirror_lag_hours"),
    ('live_pool_pins = "/x/pins.json"', "set together"),
    ('live_pool_root = "/x"', "set together"),
    ('live_pool_pins = "pins.json"\nlive_pool_root = "/x"', "absolute"),
    ('live_pool_pins = "/a/pins.json"\nlive_pool_root = "/x/../y"', "absolute"),
    ("live_lag = 1", "unknown keys"),
])
def test_bad_knobs_are_refused(tmp_path, body, why):
    p = tmp_path / "laneb_arch.toml"
    p.write_text(f"[lane_b_arch]\n{body}\n")
    with pytest.raises(ValueError, match=why):
        load_arch_config(p)


def test_the_live_rules_record_and_when_it_is_sent():
    from tests.accept.w_hz import helpers as hz

    d = hz.band_cfg()
    rec = live_rules_record(ArchConfig(), d)
    assert rec == {"schema": "laneb-live-rules/1",
                   "short_horizons": {"daily": 32, "subdaily": 32},
                   "max_mirror_lag_hours": 168.0}
    assert parse_live_rules(json.loads(json.dumps(rec))) == ({"daily": 32, "subdaily": 32}, 168.0)
    assert live_rules_needed(rec, d)
    # lane D's own rules: nothing is sent (an older eval host serves it as before)
    same = live_rules_record(ArchConfig(live_short_horizons={},
                                        live_max_mirror_lag_hours=d.max_mirror_lag_hours), d)
    assert not live_rules_needed(same, d)
    for bad in ({**rec, "schema": "x"}, {**rec, "extra": 1},
                {**rec, "short_horizons": {"subdaily": 40}},
                {**rec, "max_mirror_lag_hours": -1}, None):
        with pytest.raises(ValueError):
            parse_live_rules(bad)


# ── the shorter short band ──────────────────────────────────────────────────


def test_sub_daily_short_windows_are_cut_at_32_points(tmp_path):
    d, cfg, _bound = _pool(tmp_path)
    old, _ = load_live_pool(d, cfg, block_hash=BH, max_channels=32)
    new, picks = load_live_pool(d, cfg, block_hash=BH, max_channels=32,
                                short_horizons={"subdaily": 32, "daily": 32})
    by_old = {(w["series_id"], w["band"]): w for w in old["windows"]}
    assert {w["h"] for w in old["windows"]} == {64, 480, 736}
    assert {w["h"] for w in new["windows"]} == {32, 480, 736}
    assert len(new["windows"]) == len(old["windows"])
    for w in new["windows"]:
        o = by_old[(w["series_id"], w["band"])]
        if w["band"] != "short":
            assert w["window_id"] == o["window_id"] and w["h"] == o["h"]   # untouched
            continue
        assert w["h"] == 32 and np.shape(w["target"])[-1] == 32
        assert w["window_id"] == f"{w['series_id']}:{int(w['target_ts'][0])}:h32"
        assert w["window_id"] != o["window_id"]
        # the newest 32 points: target, clocks and end are the 64-window's tail
        np.testing.assert_array_equal(w["target"], o["target"][..., 32:])
        np.testing.assert_array_equal(w["target_ts"], o["target_ts"][32:])
        np.testing.assert_array_equal(w["first_seen_ts"], o["first_seen_ts"][32:])
        assert w["end_ts"] == o["end_ts"]
        # history = every point before the new cut, at most history_length
        full = np.concatenate([o["history"], o["target"][..., :32]], axis=-1)
        np.testing.assert_array_equal(w["history"], full[..., -16384:])
        assert np.shape(w["history"])[-1] <= 16384
        assert window_reason(w, new["feeds"], 0.0, cfg) is None    # its clocks are whole
    # lane D's load is byte for byte what it was (lane D never sees the override)
    again, _ = load_live_pool(d, cfg, block_hash=BH, max_channels=32)
    assert [w["window_id"] for w in again["windows"]] == [w["window_id"] for w in old["windows"]]
    cands = live_candidates_from_pool(new, None, picks)
    assert {c["h"] for c in cands if c["band"] == "short"} == {32}


def test_a_daily_short_window_keeps_its_32_points(tmp_path):
    from tests.accept.w_hz import helpers as hz

    bound = hz.T0 + 6 * hz.HOUR
    daily = hz.band_series("hz-D-0", "srcD", freq="D", step=hz.DAY, region=480,
                           start=bound + hz.HOUR, bound=bound)
    d, cfg, _ = _pool(tmp_path, extra=[daily])
    old, _ = load_live_pool(d, cfg, block_hash=BH, max_channels=32)
    new, _ = load_live_pool(d, cfg, block_hash=BH, max_channels=32,
                            short_horizons={"subdaily": 32, "daily": 32})
    def ids(p):
        return sorted(w["window_id"] for w in p["windows"] if w["series_id"] == "hz-D-0")

    assert ids(old) == ids(new)                       # GIFT's daily short band is already 32
    assert {w["h"] for w in new["windows"] if w["series_id"] == "hz-D-0"} == {32, 320, 480}


def test_shorter_windows_qualify_sooner(tmp_path):
    """The point of the change: the newest 32 points are after a bound the
    64-point window is not."""
    from tests.accept.w_hz import helpers as hz

    d, cfg, bound = _pool(tmp_path)
    old, _ = load_live_pool(d, cfg, block_hash=BH, max_channels=32)
    new, picks = load_live_pool(d, cfg, block_hash=BH, max_channels=32,
                                short_horizons={"subdaily": 32})
    # a bound 40 minutes into every series' newest 64 points (the fleet's region
    # starts <= 35 s apart, so 40 minutes is inside every 64-point target)
    end = min(int(w["end_ts"]) for w in old["windows"])
    te = end - 40 * hz.MINUTE - 3600                 # bound = te + 1 h
    s0 = [[te + 3600 + 60, te]]                      # a snapshot just after the bound
    for p in (old, new):
        p["windows"] = [{**w, "frontier": s0} for w in p["windows"]]
    got_old = eligible_live(old, t_entry=te, t_king=None, forward_margin_hours=1.0,
                            lane_d_cfg=cfg)
    got_new = eligible_live(new, t_entry=te, t_king=None, forward_margin_hours=1.0,
                            lane_d_cfg=cfg, picks=picks)
    assert got_old == []
    assert got_new and {c["h"] for c in got_new} == {32}
    assert len({series_key(c) for c in got_new}) == 6


# ── the looser over-lag limit; every other window rule kept ─────────────────


def test_the_lag_limit_is_the_only_rule_lane_b_loosens(tmp_path):
    d, cfg, bound = _pool(tmp_path, lag=50.0)
    pool, picks = load_live_pool(d, cfg, block_hash=BH, max_channels=32,
                                 short_horizons={"subdaily": 32})
    te = bound - 3600
    kw = dict(t_entry=te, t_king=None, forward_margin_hours=1.0, lane_d_cfg=cfg, picks=picks)
    assert eligible_live(pool, **kw) == []                          # lane D's 6 h: over_lag
    assert {window_reason(w, pool["feeds"], bound, cfg) for w in pool["windows"]} == {"over_lag"}
    ok = eligible_live(pool, **kw, max_mirror_lag_hours=168.0)
    assert len(ok) == len(pool["windows"])
    assert eligible_live(pool, **kw, max_mirror_lag_hours=49.0) == []
    assert cfg.max_mirror_lag_hours == 6.0                          # lane D's cfg untouched


def _bad(w, **kw):
    return {**w, **kw}


def test_a_window_with_any_target_point_first_seen_before_the_bound_is_refused(tmp_path):
    """KEEP (owner 2026-12-28): the safety of the looser lag rule is the
    per-point clock rule. One target point first seen at or before the bound
    refuses the window, at any lag limit; so do the other window rules."""
    d, cfg, bound = _pool(tmp_path, lag=50.0)
    pool, picks = load_live_pool(d, cfg, block_hash=BH, max_channels=32,
                                 short_horizons={"subdaily": 32})
    feeds = pool["feeds"]
    loose = dataclasses.replace(cfg, max_mirror_lag_hours=1e9)
    w = next(x for x in pool["windows"] if x["band"] == "short")
    assert window_reason(w, feeds, bound, loose) is None
    cases = {}
    for i in (0, 15, 31):                         # first, middle and last point
        seen = np.array(w["first_seen_ts"], copy=True)
        seen[i] = int(bound)                      # first seen AT the bound (strict >)
        cases[f"seen_at_{i}"] = (_bad(w, first_seen_ts=seen), "publish_ahead")
        seen2 = np.array(w["first_seen_ts"], copy=True)
        seen2[i] = int(bound) - 3600
        cases[f"seen_before_{i}"] = (_bad(w, first_seen_ts=seen2), "publish_ahead")
    ts = np.array(w["target_ts"], copy=True)
    ts[0] = int(bound) - 60
    cases["data_before"] = (_bad(w, target_ts=ts), "late_mirror")
    both_ts, both_seen = np.array(w["target_ts"], copy=True), np.array(w["first_seen_ts"], copy=True)
    both_ts[3], both_seen[3] = int(bound) - 60, int(bound) - 30
    cases["both_before"] = (_bad(w, target_ts=both_ts, first_seen_ts=both_seen), "before_margin")
    cases["short_clock"] = (_bad(w, target_ts=w["target_ts"][1:]), "missing_clock")
    cases["unlisted"] = (_bad(w, feed="nope", source="nope"), "unlisted_feed")
    cases["no_frontier"] = (_bad(w, frontier=None), "absent_from_s0")
    cases["backfill"] = (_bad(w, frontier=[[bound + 60, int(w["target_ts"][-1])]]), "backfill")
    fp = {**feeds, w["feed"]: {**feeds[w["feed"]], "forecast_product": True}}
    for name, (x, why) in cases.items():
        assert window_reason(x, feeds, bound, loose) == why, name
        sub = {"windows": [x], "feeds": feeds}
        assert eligible_live(sub, t_entry=bound - 3600, t_king=None, forward_margin_hours=1.0,
                             lane_d_cfg=cfg, max_mirror_lag_hours=1e9) == [], name
    assert window_reason(w, fp, bound, loose) == "forecast_product"
    assert eligible_live({"windows": [w], "feeds": fp}, t_entry=bound - 3600, t_king=None,
                         forward_margin_hours=1.0, lane_d_cfg=cfg,
                         max_mirror_lag_hours=1e9) == []
    # one window per series per job is untouched (REVIEW lesson 1)
    el = eligible_live(pool, t_entry=bound - 3600, t_king=None, forward_margin_hours=1.0,
                       lane_d_cfg=cfg, picks=picks, max_mirror_lag_hours=168.0)
    got = draw(el, 2000, seed=5, per_source_cap=1.0)
    assert len({series_key(c) for c in got}) == len(got) == 6


# ── the eval host applies and echoes the rules; the box checks the echo ─────


def _serve(tmp_path, d, cfg, *, rules, jobs, extra=None):
    from cascade.laneb_arch import host_windows as H
    from cascade.validator.lane_d import lane_d_config_record, load_pool_for

    pin = load_pool_for(d, cfg)["sha256"]
    req = {"schema": H.REQUEST_SCHEMA, "snapshot": "pool_d-1", "pool_sha256": pin,
           "lane_d": lane_d_config_record(cfg), "max_channels": 32, "block_hash": BH,
           "live_windows": 2000, "jobs": jobs, "public": None}
    if rules is not None:
        req["live_rules"] = rules
    req.update(extra or {})
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    link = root / "pool_d-1"
    if not link.exists():
        link.symlink_to(d)
    reply = json.loads(json.dumps(H.serve(json.dumps(req).encode(), pool_root=root,
                                          out=tmp_path / "o.npz")))
    return req, reply


def test_the_eval_host_cuts_lane_b_windows_with_the_live_rules(tmp_path):
    from cascade.laneb_arch.dispatch import DispatchError, check_live_rules_echo, job_windows

    d, cfg, bound = _pool(tmp_path, lag=50.0)
    jobs = [{"key": "k1", "settlement": 900, "entry_digest": "e" * 64, "king_digest": "k" * 64,
             "t_entry": bound - 3600, "t_king": None, "forward_margin_hours": 1.0,
             "per_source_cap": 1.0}]
    rules = live_rules_record(ArchConfig(), cfg)
    req, reply = _serve(tmp_path, d, cfg, rules=rules, jobs=jobs)
    assert reply["ok"] and reply["live_rules"] == rules
    check_live_rules_echo(req, reply)
    with np.load(tmp_path / "o.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    ws = job_windows(reply, arrays, "k1")
    drawn = [w for w in ws if "history" in w]
    assert len(drawn) == 6 and all(int(w["h"]) in (32, 480, 736) for w in drawn)
    # lane D's rules (no live_rules): over_lag at 6 h, nothing eligible, no echo
    req0, plain = _serve(tmp_path, d, cfg, rules=None, jobs=jobs)
    assert plain["ok"] and "live_rules" not in plain and plain["jobs"]["k1"]["stubs"] == []
    check_live_rules_echo(req0, plain)
    # an eval host that ignores the rules (its release predates them) is refused
    with pytest.raises(DispatchError, match="live rules"):
        check_live_rules_echo(req, plain)
    with pytest.raises(DispatchError):
        check_live_rules_echo(req, {**reply, "live_rules": {**rules, "max_mirror_lag_hours": 6}})
    with pytest.raises(ValueError, match="multiple of 32"):
        _serve(tmp_path, d, cfg, rules={**rules, "short_horizons": {"subdaily": 7}}, jobs=jobs)


def test_the_box_sends_the_rules_only_when_they_differ_from_lane_d():
    from cascade.laneb_arch.dispatch import Dispatcher
    from tests.accept.w_hz import helpers as hz

    cfg = hz.band_cfg()
    p = SimpleNamespace(lane_d_cfg=cfg, block_hash=BH,
                        pin={"snapshot": "pool_d-x", "sha256": "f" * 64},
                        extra={"max_channels": 32})
    jobs = [{"key": "k1", "entry_digest": "e" * 64}]
    fake = SimpleNamespace(cfg=SimpleNamespace(public_indexes={}),
                           rt=SimpleNamespace(cfg=ArchConfig()))
    req = Dispatcher.host_request(fake, p, jobs)
    assert req["live_rules"] == live_rules_record(ArchConfig(), cfg)
    fake.rt.cfg = ArchConfig(live_short_horizons={}, live_max_mirror_lag_hours=6.0)
    assert "live_rules" not in Dispatcher.host_request(fake, p, jobs)
    fake.rt.cfg = ArchConfig(live_short_horizons={})
    assert Dispatcher.host_request(fake, p, jobs)["live_rules"]["short_horizons"] == {}


def test_lane_b_s_own_pool_replaces_lane_d_s_pins_and_root(tmp_path, monkeypatch):
    """Both knobs set: the dispatcher reads lane B's pins and asks the eval
    host for that root; lane D's inputs file is read as before."""
    from cascade.laneb_arch import dispatch as D

    inputs = tmp_path / "lane_d_inputs.toml"
    inputs.write_text('eval_hosts = "/h.toml"\neval_cache_dir = "/c"\n'
                      'eval_pool_root = "/root/lane_d_pool_d/pool_d"\n'
                      'pool_pins = "/s/pool_d_pins.json"\n')
    base = D.load_dispatch_config(inputs, state_dir=tmp_path)
    assert base.eval_pool_root == "/root/lane_d_pool_d/pool_d"
    cfg = ArchConfig(live_pool_pins="/s/pool_b_pins.json",
                     live_pool_root="/root/lane_d_pool_d/pool_b")
    seen = {}

    class Stop(Exception):
        pass

    def fake_load(path, *, state_dir, overrides):
        seen.update(overrides)
        raise Stop

    monkeypatch.setattr(D, "load_dispatch_config", fake_load)
    v = SimpleNamespace(_laneb_arch_runtime=lambda: SimpleNamespace(cfg=cfg,
                                                                    state_dir=tmp_path),
                        cfg=None)
    assert D.build_dispatcher(v, chain_factory=lambda: None, lane_d_inputs=inputs) is None
    assert seen["pool_pins"] == Path("/s/pool_b_pins.json")
    assert seen["eval_pool_root"] == "/root/lane_d_pool_d/pool_b"
    seen.clear()
    v2 = SimpleNamespace(_laneb_arch_runtime=lambda: SimpleNamespace(cfg=ArchConfig(),
                                                                     state_dir=tmp_path),
                         cfg=None)
    D.build_dispatcher(v2, chain_factory=lambda: None, lane_d_inputs=inputs)
    assert "pool_pins" not in seen and "eval_pool_root" not in seen


def test_the_row_carries_the_live_rules():
    from cascade.laneb_arch.service import _provenance

    rules = {**live_rules_record(ArchConfig(), SimpleNamespace(max_mirror_lag_hours=6.0)),
             "pool": "lane_b"}
    ctx = SimpleNamespace(cfg=ArchConfig(), pool_sha256="a" * 64,
                          bar=SimpleNamespace(lane_d_digest="d" * 64, reference_digest=""),
                          param_cap=1, lane_d_params=1, extra={"live_rules": rules})
    job = {"settlement": 900, "entry_digest": "e" * 64, "king_digest": "k" * 64,
           "king_kind": "lane_d", "pins": {}}
    art = SimpleNamespace(format_id="f", code_hash="c" * 64)
    row = _provenance(ctx, "key", job, art, {}, {}, {})
    assert row["live_rules"] == rules
    ctx.extra = {}
    assert "live_rules" not in _provenance(ctx, "key", job, art, {}, {}, {})


# ── the builder's lane B pool (none of lane D's build flags, own priors) ─────


def _builder(**kw):
    from cascade.laned import elastic as m

    return m, replace(m.BuilderConfig(), build_args=("--lane-d-only-flag", "0.2",
                                                     "--lane-d-other-flag", "x"), **kw)


def test_the_builder_builds_lane_b_s_pool_after_lane_d_is_out():
    m, b = _builder(laneb_pool_prefix="pool_b", laneb_build_args=("--mv-pack", "--jobs", "8"))
    s = m.builder_run_script(b, as_of_ts=1_798_448_400, now_ts=1_798_448_700,
                             started_ts=1_798_448_700)
    lines = s.split("\n")
    i_push = next(i for i, x in enumerate(lines) if "elastic state-push" in x)
    i_b = next(i for i, x in enumerate(lines) if x == "step laneb_pool")
    assert i_push < i_b < lines.index("step done")
    lane_d = next(x for x in lines if "cascade.pool.pool_d_build" in x and "out_pool_b" not in x)
    lane_b = next(x for x in lines if "cascade.pool.pool_d_build" in x and "out_pool_b" in x)
    assert "--lane-d-only-flag" in lane_d and "--lane-d-other-flag" in lane_d
    # lane B's build: none of lane D's build_args, its own args, its own priors
    assert "--lane-d-only-flag" not in lane_b and "--lane-d-other-flag" not in lane_b
    assert "--mv-pack --jobs 8" in lane_b and '"${bprior[@]}"' in lane_b
    assert "--prefix pool_b" in lane_b and "/prior_pool_b/pool_d-1798448400" in lane_b
    assert "tail -n +57" in lane_b                          # the newest 56 priors kept
    assert "pool_b: WARN" in lane_b                          # never fails the run
    off = m.builder_run_script(m.BuilderConfig(), as_of_ts=1, now_ts=2, started_ts=2)
    assert "laneb_pool" not in off and "pool_b" not in off


def test_a_failed_lane_b_build_only_warns(tmp_path):
    m, b = _builder(laneb_pool_prefix="pool_b", work_root=str(tmp_path / "w"))
    lines = m.builder_run_script(b, as_of_ts=1_798_448_400, now_ts=1, started_ts=1).split("\n")
    i = lines.index("step laneb_pool")
    frag = lines[i + 1:lines.index("step done")]
    for rc, want in ((1, "pool_b: WARN"), (0, "published under pool_b")):
        stub = tmp_path / f"py{rc}"
        stub.write_text(f"#!/bin/bash\nfor a in \"$@\"; do [ \"$a\" = --out ] && o=1 && continue; "
                        f"[ -n \"$o\" ] && mkdir -p \"$a\" && echo '{{}}' > \"$a/metadata.json\" "
                        f"&& o=; done\nexit {rc}\n")
        stub.chmod(0o755)
        script = "\n".join(["set -euo pipefail", "step() { :; }",
                            *(x.replace(".venv/bin/python -P -m", str(stub)) for x in frag)])
        r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
        assert r.returncode == 0 and want in r.stderr, r.stderr
    assert (tmp_path / "w" / "prior_pool_b" / "pool_d-1798448400" / "metadata.json").is_file()


@pytest.mark.parametrize("body", ['laneb_pool_prefix = "pool_d"', 'laneb_pool_prefix = "a/b"',
                                  'laneb_pool_prefix = "Pool"', "laneb_prior_keep = 0"])
def test_builder_lane_b_knobs_are_checked(tmp_path, body):
    from cascade.laned import elastic as m

    p = tmp_path / "e.toml"
    p.write_text(f'schema = "laned_elastic/1"\n[pool_d_builder]\n{body}\n')
    with pytest.raises(m.ElasticError):
        m.load_config(p)


def test_builder_lane_b_knobs_are_parsed(tmp_path):
    from cascade.laned import elastic as m

    p = tmp_path / "e.toml"
    p.write_text('schema = "laned_elastic/1"\n[pool_d_builder]\nlaneb_pool_prefix = "pool_b"\n'
                 'laneb_build_args = ["--mv-pack", "--jobs", "8"]\nlaneb_prior_keep = 12\n')
    b = m.load_config(p).builder
    assert (b.laneb_pool_prefix, b.laneb_build_args, b.laneb_prior_keep) == \
        ("pool_b", ("--mv-pack", "--jobs", "8"), 12)
    d = m.BuilderConfig()
    assert (d.laneb_pool_prefix, d.laneb_build_args, d.laneb_prior_keep) == ("", (), 56)


def test_the_eval_host_plans_on_stubs_and_serves_one_jobs_windows(tmp_path):
    """2026-12-28 (box memory): a ``stubs_only`` plan request gets the stubs,
    ``drawn_n`` and the echo, and no drawn array; the per-job fetch (the same
    request, that job only) gets that job's drawn windows in full, and the
    box's re-draw from them is the plan's."""
    from cascade.laneb_arch.dispatch import job_fetch_request, job_stubs, job_windows
    from cascade.laneb_arch.service import live_draw
    from cascade.laneb_arch.windows import window_ids_sha256

    d, cfg, bound = _pool(tmp_path, lag=50.0)
    jobs = [{"key": k, "settlement": 900, "entry_digest": c * 64, "king_digest": "k" * 64,
             "t_entry": bound - 3600, "t_king": None, "forward_margin_hours": 1.0,
             "per_source_cap": 1.0} for k, c in (("k1", "e"), ("k2", "f"))]
    rules = live_rules_record(ArchConfig(), cfg)
    req, plan = _serve(tmp_path, d, cfg, rules=rules, jobs=jobs, extra={"stubs_only": True})
    assert plan["ok"] and plan["stubs_only"] is True and plan["arrays"] == 0
    assert all(plan["jobs"][k]["drawn"] == [] and plan["jobs"][k]["drawn_n"] == 6
               for k in ("k1", "k2"))
    stubs = job_stubs(plan, "k1")
    assert len(stubs) >= 6 and all(set(s) == {"window_id", "source", "series_id",
                                              "pool_series_id"} for s in stubs)
    tm = SimpleNamespace(live_windows=2000)

    def ids(ws):
        from cascade.laneb_arch.config import Timing

        return window_ids_sha256(live_draw(ws, tm, settlement=900, block_hash=BH,
                                           entry_digest="e" * 64, king_digest="k" * 64,
                                           timing=Timing(1.0, 0.0, 1.0, "t")))

    one = job_fetch_request(req, "k1")
    root = tmp_path / "root"
    reply = json.loads(json.dumps(H_serve(one, root, tmp_path / "one.npz")))
    assert reply["ok"] and "stubs_only" not in reply and list(reply["jobs"]) == ["k1"]
    assert reply["live_rules"] == rules and reply["public"] == []
    with np.load(tmp_path / "one.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    full = job_windows(reply, arrays, "k1")
    assert [s["window_id"] for s in full] == [s["window_id"] for s in stubs]
    assert ids(full) == ids(stubs)
    assert sum("history" in w for w in full) == 6


def H_serve(req, root, out):
    from cascade.laneb_arch import host_windows as H

    return H.serve(json.dumps(req).encode(), pool_root=root, out=out)
