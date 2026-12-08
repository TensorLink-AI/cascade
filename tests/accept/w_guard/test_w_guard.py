"""Lane D fresh-only score + eval pool guard (owner 2026-12-07; README.md).

Settlement 9668700: 537ba5ab cleared KING_D c6d4b61f by +4.95 % on live
windows that were mostly targets observed BEFORE its reveal (+18.3 % there,
-3.3 % on targets after it). These tests pin (1) that ``embargo_hours = 0``
with a forward margin judges only post-reveal targets and that the frozen
satellite checker pays such a report, and (2) the guard on the prior cascade
eval pool ("from beginning to up to 2 weeks ago ... better on average and not
regressed on the lcb"): its draw, transfer, statistic and its fold into the
gate's signed LCBs, which the frozen checker's own rule re-derives.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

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


# ── 2. the eval pool guard ──────────────────────────────────────────────────

CUTOFF = 9_587_260          # the last block of 25 Nov 2026 UTC (the default)
BOUNDARY = 9_668_700


def _cfg(**over):
    from cascade.shared.config.lane_d import parse_lane_d

    raw = {**BAND_RAW, **LIVE_ONLY, "guard_windows": 30, "guard_per_feed": 3,
           "bootstrap_B": 300, **over}
    return parse_lane_d(raw, era_blocks_at=lambda _b: 3600)


def _eval_pool(root, blocks, n_feeds=12, per_feed=3, length=1200):
    """Eval pool snapshots ``snapshot-<block>-<sha12>/``: one ``.npy`` per
    series (last 64 points the target) and a ``metadata.json``."""
    rng = np.random.default_rng(5)
    for b in blocks:
        d = root / f"snapshot-{b}-{b:012x}"
        d.mkdir(parents=True)
        meta = {}
        for f in range(n_feeds):
            for k in range(per_feed):
                stem = f"tsforge__feed{f}__S_{k}"
                t = np.arange(length)
                a = 20 + np.sin(2 * np.pi * t / 24) + rng.normal(0, 0.1, length)
                np.save(d / f"{stem}.npy", a.astype(np.float32))
                meta[stem] = {"source": f"feed{f}", "seasonal_period": 24, "freq": "H"}
        np.save(d / "tsforge__multi__X.npy", np.ones((2, length), dtype=np.float32))
        (d / "metadata.json").write_text(json.dumps(meta))
    return root


OLD = [8_622_922, 9_000_000, CUTOFF]
RECENT = [CUTOFF + 1, 9_587_700, 9_590_400, BOUNDARY - 900]


def test_guard_knobs_parse_default_off_and_round_trip_the_judge_request():
    from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d
    from cascade.validator.lane_d import _params, lane_d_config_from_record, lane_d_config_record

    assert LaneDConfig().guard_windows == 0, "the guard must default off (the rule before)"
    assert LaneDConfig().guard_pool_max_block == CUTOFF, "the last block of 25 Nov"
    assert parse_lane_d({**BAND_RAW, **LIVE_ONLY}, era_blocks_at=lambda _b: 3600) \
        .guard_windows == 0
    cfg = _cfg()
    assert (cfg.guard_windows, cfg.guard_pool_max_block, cfg.guard_per_feed) == (30, CUTOFF, 3)
    assert not hasattr(cfg, "guard_min_age_hours"), "the rolling two-week cutoff is gone"
    assert lane_d_config_from_record(lane_d_config_record(cfg)) == cfg
    assert not any(k.startswith("guard") for k in _params(cfg)), "never a signed parameter"


def test_the_cutoff_is_fixed_not_rolling():
    from cascade.validator.lane_d_guard import max_guard_block

    for b in (BOUNDARY, BOUNDARY + 10**6):
        assert max_guard_block(b, _cfg()) == CUTOFF
    assert max_guard_block(9_000_000, _cfg()) == 9_000_000, "never later than the boundary"
    assert max_guard_block(BOUNDARY, _cfg(guard_pool_max_block=9_000_000)) == 9_000_000


def test_the_draw_uses_snapshots_up_to_the_cutoff_and_never_after(tmp_path):
    from cascade.validator.lane_d_guard import build_guard_bundle, draw_guard_set

    root = _eval_pool(tmp_path / "pool", OLD + RECENT)
    cfg = _cfg()
    picks = draw_guard_set(root, boundary=BOUNDARY, block_hash="0xaa", cfg=cfg)
    snaps = {int(s.split("-")[1]) for s, _, _ in picks}
    assert snaps == set(OLD), snaps
    assert not snaps & set(RECENT), "a snapshot after the cutoff was drawn"
    # a much later boundary draws from the same fixed set
    later = draw_guard_set(root, boundary=BOUNDARY + 10**6, block_hash="0xaa", cfg=cfg)
    assert {int(s.split("-")[1]) for s, _, _ in later} == set(OLD)
    again = draw_guard_set(root, boundary=BOUNDARY, block_hash="0xaa", cfg=cfg)
    assert again == picks, "the draw is not deterministic"
    assert draw_guard_set(root, boundary=BOUNDARY, block_hash="0xbb", cfg=cfg) != picks
    data, wins = build_guard_bundle(root, picks, cfg, max_points=16384 + 64)
    assert len(wins) == cfg.guard_windows
    feeds = [w["feed"] for w in wins]
    assert max(feeds.count(f) for f in set(feeds)) <= cfg.guard_per_feed
    assert not any("multi" in w["id"] for w in wins), "a multichannel array was drawn"
    assert all(w["sp"] == 24 for w in wins)


def _pack(root, out, max_points=16384 + 64, **kw):
    from cascade.validator.lane_d_guard import pack_bundle

    return pack_bundle(root, out, boundary=BOUNDARY, block_hash="0xaa", cfg=_cfg(**kw),
                       max_points=max_points)


def test_the_archive_host_packs_one_sha_named_bundle_sized_to_the_armed_context(tmp_path):
    import hashlib

    root = _eval_pool(tmp_path / "pool", OLD, length=40_000)
    meta = _pack(root, tmp_path / "bundles", max_points=8192 + 64)
    data = Path(meta["path"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == meta["sha256"] and meta["bytes"] == len(data)
    assert len(meta["windows"]) == 30
    assert all(w["n"] == 8192 + 64 for w in meta["windows"]), "cut to max(armed) + horizon"
    big = _pack(root, tmp_path / "b2", max_points=131072 + 64)
    assert all(w["n"] == 40_000 for w in big["windows"]), "never longer than the archive"
    assert [w["id"] for w in big["windows"]] == [w["id"] for w in meta["windows"]]
    json.dumps(meta)
    young = _eval_pool(tmp_path / "young", RECENT)
    assert _pack(young, tmp_path / "b3")["path"] is None, "nothing after the cutoff is packed"


def test_pack_main_prints_one_json_line(tmp_path, capsys):
    from cascade.validator.lane_d_guard import pack_main

    root = _eval_pool(tmp_path / "pool", OLD)
    rc = pack_main(["pack", "--root", str(root), "--out-dir", str(tmp_path / "out"),
                    "--boundary", str(BOUNDARY), "--block-hash", "0xaa", "--windows", "30",
                    "--per-feed", "3", "--max-block", str(CUTOFF), "--horizon", "64",
                    "--max-points", str(16384 + 64)])
    got = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 0 and len(got["windows"]) == 30 and got["path"].endswith(".npz")


def test_prepare_guard_relays_the_packed_bundle_and_fails_closed(tmp_path):
    from cascade.validator.lane_d_guard import prepare_guard

    root = _eval_pool(tmp_path / "pool", OLD)
    relayed = []
    req = prepare_guard(pack=lambda: _pack(root, tmp_path / "out"),
                        relay=lambda meta: relayed.append(meta["path"]))
    assert len(relayed) == 1 and set(req) == {"sha256", "windows"}
    assert "error" in prepare_guard(pack=None, relay=None)

    def boom(*a):
        raise RuntimeError("builder VM unreachable")

    assert "unreachable" in prepare_guard(pack=boom, relay=lambda m: None)["error"]
    assert "unreachable" in prepare_guard(pack=lambda: _pack(root, tmp_path / "o2"),
                                          relay=boom)["error"]
    young = _eval_pool(tmp_path / "young", RECENT)
    assert "error" in prepare_guard(pack=lambda: _pack(young, tmp_path / "o3"),
                                    relay=lambda m: None)


def test_guard_vm_runs_the_pack_niced_on_the_archive_host(tmp_path):
    from types import SimpleNamespace

    from cascade.validator.lane_d_inputs import GuardVM

    hosts = tmp_path / "vm.toml"
    hosts.write_text('[[host]]\nname = "builder"\nhost = "198.51.100.7"\nuser = "shadeform"\n'
                     'workdir = "/home/shadeform/guard_pool"\n'
                     'remote_python = "/home/shadeform/cascade/.venv/bin/python"\n'
                     'pinned_host_key = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIGuardVmTestKey"\n'
                     'ssh_options = ["StrictHostKeyChecking=accept-new"]\n')
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout=b'{"sha256": "x", "windows": []}\n',
                               stderr=b"")

    vm = GuardVM(hosts, "/home/shadeform/guard_pool", run=run)
    got = vm.pack(boundary=BOUNDARY, block_hash="0xaa", cfg=_cfg(), max_points=16448)
    assert got == {"sha256": "x", "windows": []}
    cmd = calls[0][-1]
    assert "nice -n 19" in cmd and "ionice -c3" in cmd and "cascade.validator.lane_d_guard" in cmd
    assert f"--max-block {CUTOFF}" in cmd and "--max-points 16448" in cmd
    assert vm.cat_argv("/home/shadeform/guard_pool/bundles/a.npz")[-1].startswith("cat ")
    argv = calls[0]
    # audit 2026-12-08: the pin makes ssh strict; ssh takes the FIRST value, so
    # the hosts file's accept-new can never loosen it
    first = next(argv[i + 1] for i, x in enumerate(argv)
                 if x == "-o" and argv[i + 1].startswith("StrictHostKeyChecking="))
    assert first == "StrictHostKeyChecking=yes"
    with pytest.raises(RuntimeError):
        vm.cat_argv("/etc/passwd")


def test_the_relay_pipes_the_archive_bytes_into_guard_put(tmp_path, monkeypatch):
    """The box streams VM -> eval host as one OS pipe (here both ends local)."""
    import hashlib
    from types import SimpleNamespace

    import cascade.trainer.remote as remote
    from cascade.validator.lane_d_inputs import SSHEvalHost

    data = b"guard bundle bytes" * 1000
    src = tmp_path / "bundle.npz"
    src.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(remote, "build_ssh_argv", lambda host, cmd: ["sh", "-c", cmd])
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    host = SimpleNamespace(name="pod", workdir=str(tmp_path), remote_python=sys.executable,
                           cuda_device=None)
    eh = SSHEvalHost.__new__(SSHEvalHost)
    eh._host, eh.cache_dir, eh.timeout_s = host, str(tmp_path / "cache"), 120.0
    eh.put_guard_stream(["cat", str(src)], sha)
    assert (tmp_path / "cache" / "guard" / f"{sha}.npz").read_bytes() == data
    with pytest.raises(RuntimeError):
        eh.put_guard_stream(["cat", str(src)], "0" * 64)


def test_the_host_caches_only_bytes_that_hash_to_their_name(tmp_path, monkeypatch):
    import hashlib
    import io

    from cascade.eval import lane_d_forecasts
    from cascade.validator.lane_d_guard import store_bundle

    with pytest.raises(ValueError):
        store_bundle(tmp_path / "g", b"abc", "0" * 64)
    data = b"bundle"
    sha = hashlib.sha256(data).hexdigest()

    class _In:
        buffer = io.BytesIO(data)

    monkeypatch.setattr(sys, "stdin", _In)
    assert lane_d_forecasts.main(["guard-put", "--cache-dir", str(tmp_path), "--sha256", sha]) == 0
    assert (tmp_path / "guard" / f"{sha}.npz").read_bytes() == data


class _Forecaster:
    """Forecasts each history's last value, shifted by a per-digest bias."""

    def __init__(self, bias, cache_dir=None):
        self.bias, self.calls, self.cache_dir = bias, [], cache_dir

    def forecast(self, digest, *, context, horizon, windows):
        self.calls.append(digest)
        levels = np.linspace(-1, 1, 9)
        out = []
        for w in windows:
            last = float(np.asarray(w["history"])[-1]) + self.bias[digest]
            out.append(np.tile(last + 0.2 * levels, (horizon, 1)))
        return np.stack(out)


K, H, GOOD, BAD = "k" * 64, "h" * 64, "a" * 64, "b" * 64


def _guard(tmp_path, bias, cands=(GOOD, BAD)):
    from cascade.validator.lane_d_guard import (
        GUARD_SUBDIR,
        compute_guard,
        prepare_guard,
        store_bundle,
    )

    root = _eval_pool(tmp_path / "pool", OLD)
    gdir = tmp_path / "cache" / GUARD_SUBDIR
    req = prepare_guard(pack=lambda: _pack(root, tmp_path / "vm"),
                        relay=lambda m: store_bundle(gdir, Path(m["path"]).read_bytes(),
                                                     m["sha256"]))
    fc = _Forecaster(bias)
    need = {d: 4096 for d in (K, *cands)}
    return compute_guard(fc, guard_dir=gdir, guard=req, cfg=_cfg(), seed="s",
                         candidates=list(cands), king_d=K, need=need), fc


def test_guard_rule_better_on_average_and_not_regressed_on_the_lcb(tmp_path):
    g, fc = _guard(tmp_path, {K: 0.6, GOOD: 0.0, BAD: 1.5})
    assert g["windows"] == 30 and set(g["results"]) == {GOOD, BAD}
    assert sorted(set(fc.calls)) == sorted({K, GOOD, BAD}), "KING_D is the reference"
    good, bad = g["results"][GOOD], g["results"][BAD]
    assert good["better_on_average"] and good["mean_log_ratio"] > 0 and good["lcb_ok"]
    assert not bad["better_on_average"] and bad["mean_log_ratio"] < 0 and not bad["lcb_ok"]
    assert all(v < -0.01 for v in bad["lcb"].values())
    # LCB, mean and the folded value are all recorded, nothing hidden
    assert set(good) >= {"lcb", "mean_log_ratio", "mean_gain", "folded"}
    assert all(v >= -0.01 for v in good["folded"].values())
    assert all(v < -0.01 for v in bad["folded"].values())
    json.dumps(g)  # plain JSON: it travels in the settle reply and the report


def test_guard_holds_when_the_bundle_is_missing_or_unscoreable(tmp_path):
    from cascade.validator.lane_d_guard import compute_guard

    fc = _Forecaster({K: 0.0, GOOD: 0.0})
    for req in (None, {"error": "put failed"}, {"sha256": "0" * 64, "windows": []}):
        g = compute_guard(fc, guard_dir=tmp_path, guard=req, cfg=_cfg(), seed="s",
                          candidates=[GOOD], king_d=K, need={K: 4096, GOOD: 4096})
        assert g["results"] == {GOOD: None} and g["error"]
    assert compute_guard(fc, guard_dir=tmp_path, guard=None, cfg=_cfg(guard_windows=0),
                         seed="s", candidates=[GOOD], king_d=K, need={}) is None


def _res(outcome="pass", v=0.02):
    return {"digest": GOOD, "outcome": outcome,
            "lcb": {r: {"crps": v, "mase": v} for r in ("king_d", "house")},
            "blocked_by": [], "session": "s1"}


def _g(c, m, mean_gain=0.05, tau=0.01):
    from cascade.validator.lane_d_guard import folded_values

    lcb = {"crps": c, "mase": m}
    return {"lcb": lcb, "mean_gain": mean_gain, "better_on_average": mean_gain > 0,
            "folded": folded_values(lcb, mean_gain, tau)}


def test_merge_folds_the_king_lcbs_and_leaves_the_house_alone():
    from cascade.validator.lane_d_guard import merge_into_gate

    got = merge_into_gate(_res(), _g(-0.05, 0.01), 0.01)
    assert got["outcome"] == "gate_regression" and got["blocked_by"] == ["king_d"]
    assert got["lcb"]["king_d"] == {"crps": -0.05, "mase": 0.01}
    assert got["lcb"]["house"] == {"crps": 0.02, "mase": 0.02}
    assert merge_into_gate(_res(), _g(0.5, 0.5), 0.01) == _res()
    hold = {"digest": GOOD, "outcome": "bench_hold", "lcb": None, "blocked_by": [],
            "session": "s1"}
    assert merge_into_gate(hold, _g(-0.5, -0.5), 0.01) == hold
    assert merge_into_gate(_res(), None, 0.01) == _res()


def test_better_on_average_is_enforced_through_the_folded_value():
    """Owner ("better on average ... no satellite updates"): mean gain <= 0
    blocks even with the LCB above -tau; mean gain > 0 with the LCB above -tau
    passes; the folded value is below -tau exactly then."""
    from cascade.validator.lane_d_guard import folded_values, merge_into_gate

    for mean_gain in (0.0, -0.001, -0.2):
        got = merge_into_gate(_res(), _g(0.0, -0.005, mean_gain=mean_gain), 0.01)
        assert got["outcome"] == "gate_regression" and got["blocked_by"] == ["king_d"]
    for mean_gain in (1e-6, 0.03):
        assert merge_into_gate(_res(), _g(0.0, -0.005, mean_gain=mean_gain), 0.01) \
            ["outcome"] == "pass"
    f = folded_values({"crps": 0.5, "mase": -0.009}, 0.02, 0.01)
    assert f == {"crps": 0.02 - 0.01 - 1e-9, "mase": -0.009}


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
    rec, out = _gate(monkeypatch, {"results": {GOOD: _g(-0.2, -0.2)}})
    assert out == {GOOD: "gate_regression"} and rec["results"][0]["blocked_by"] == ["king_d"]
    rec, out = _gate(monkeypatch, None)
    assert out == {GOOD: "pass"}, "no guard record (in-process path): the gate as before"


def test_run_gate_holds_a_candidate_the_guard_could_not_score(monkeypatch):
    rec, out = _gate(monkeypatch, {"results": {GOOD: None}})
    assert out == {GOOD: "bench_hold"}
    assert rec["results"][0]["lcb"] is None and rec["results"][0]["blocked_by"] == []
    rec, out = _gate(monkeypatch, {"results": {}, "error": "no guard in the reply"})
    assert out == {GOOD: "bench_hold"}


def test_the_settle_request_names_the_bundle():
    from cascade.validator.lane_d_inputs import HostJudge

    g = {"sha256": "a" * 64, "windows": [{"id": "snapshot-1-000000000001/s", "feed": "f",
                                           "sp": 24}]}
    j = HostJudge(object(), boundary=1, pins=[], need={}, bars=frozenset(), cap=1,
                  bound_lo=None, block_hash="0x1", pinned={}, armed=[], score_ns=None, guard=g)
    assert j.request["guard"] == g
    j2 = HostJudge(object(), boundary=1, pins=[], need={}, bars=frozenset(), cap=1,
                   bound_lo=None, block_hash="0x1", pinned={}, armed=[], score_ns=None)
    assert "guard" not in j2.request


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
    merged results (pass, LCB regression, mean <= 0, hold): no ld_crown burn,
    no satellite update."""
    from cascade.validator.lane_d import _gate_result
    from cascade.validator.lane_d_guard import merge_into_gate

    _has(release)
    tree = old_tree(tmp_path, release)
    guards = [_g(0.3, 0.3), _g(-0.02, 0.3), _g(0.3, -0.011), _g(-0.5, -0.5),
              _g(0.0, 0.0, mean_gain=-0.001),        # not better on average, LCB fine
              _g(-0.005, 0.0, mean_gain=0.0),        # mean exactly 0
              _g(-0.005, -0.009, mean_gain=0.001)]   # better on average, LCB fine
    results = [merge_into_gate(_res(), g, 0.01) for g in guards]
    results.append(_gate_result({"outcome": "bench_hold", "session": "s1"}, GOOD))
    assert [r["outcome"] for r in results] == ["pass", "gate_regression", "gate_regression",
                                               "gate_regression", "gate_regression",
                                               "gate_regression", "pass", "bench_hold"]
    out = subprocess.run([sys.executable, "-I", "-c", _OLD_RULE, str(tree), json.dumps(results)],
                         capture_output=True, text=True, cwd=str(tmp_path))
    assert out.returncode == 0, out.stderr[-2000:]
    assert json.loads(out.stdout.strip().splitlines()[-1]) == [None] * len(results)


# ── 3. offloaded end to end: the eval host computes it, the box applies it ──


def test_offloaded_guard_without_a_bundle_holds_the_crown(tmp_path):
    """W-OFFBOX rig with the guard on and no eval pool root on the box: no
    bundle reaches the host, so the guard cannot score the candidate and the
    box holds it (bench_hold), recording why in the open extension. With the
    guard off (the default) the same rig crowns (w_offbox identity test)."""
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
    assert rep["crowned"] is None, "a candidate the guard could not score crowned"
    assert [r["outcome"] for r in rep["gate"]["results"]] == ["bench_hold"]
    ext = rep["extensions"][GUARD_EXTENSION]
    assert ext["results"] == {fx["x"]: None} and ext["error"]


def test_each_model_is_forecast_at_its_own_declared_context(tmp_path):
    """Owner 22:4x: a 4096 entry sees the last 4096 points, an 8192 / 16384
    one up to that; the same window history goes to every model."""
    from cascade.validator.lane_d_guard import guard_scores

    seen = {}

    class _Ctx(_Forecaster):
        def forecast(self, digest, *, context, horizon, windows):
            seen[digest] = (context, [len(w["history"]) for w in windows])
            return super().forecast(digest, context=context, horizon=horizon, windows=windows)

    wins = [{"window_id": f"w{i}", "history": np.arange(n, dtype=float) + 1.0,
             "target": np.ones(64), "seasonal_period": 1, "feed": "f"}
            for i, n in enumerate((3000, 9000, 20000))]
    guard_scores(_Ctx({K: 0.0, GOOD: 0.0, BAD: 0.0}), [K, GOOD, BAD],
                 {K: 4096, GOOD: 8192, BAD: 16384}, wins, 64)
    assert {d: c for d, (c, _) in seen.items()} == {K: 4096, GOOD: 8192, BAD: 16384}
    assert len({tuple(h) for _, h in seen.values()}) == 1, "models got different windows"


# ── audit 2026-12-08 fixes ──────────────────────────────────────────────────


def test_guard_vm_refuses_an_archive_host_without_a_pinned_key(tmp_path):
    from cascade.trainer.remote import load_hosts
    from cascade.validator.lane_d_inputs import GuardVM

    hosts = tmp_path / "vm.toml"
    hosts.write_text('[[host]]\nname = "b"\nhost = "198.51.100.7"\nuser = "s"\n'
                     'ssh_options = ["StrictHostKeyChecking=yes"]\n')
    assert load_hosts(hosts)[0].pinned_host_key == ""
    with pytest.raises(RuntimeError, match="pinned_host_key"):
        GuardVM(hosts, "/x", run=lambda *a, **k: None).pack(
            boundary=1, block_hash="0x1", cfg=_cfg(), max_points=16448)


class _Flaky(_Forecaster):
    """Raises for some digests, returns a malformed array for others."""

    def __init__(self, bias, raise_for=(), short_for=()):
        super().__init__(bias)
        self.raise_for, self.short_for = set(raise_for), set(short_for)

    def forecast(self, digest, *, context, horizon, windows):
        if digest in self.raise_for:
            raise RuntimeError("CUDA error: device-side assert")
        arr = super().forecast(digest, context=context, horizon=horizon, windows=windows)
        return arr[:-1] if digest in self.short_for else arr


def _guard_with(tmp_path, fc, cands=(GOOD, BAD)):
    from cascade.validator.lane_d_guard import (
        GUARD_SUBDIR,
        compute_guard,
        prepare_guard,
        store_bundle,
    )

    root = _eval_pool(tmp_path / "pool", OLD)
    gdir = tmp_path / "cache" / GUARD_SUBDIR
    req = prepare_guard(pack=lambda: _pack(root, tmp_path / "vm"),
                        relay=lambda m: store_bundle(gdir, Path(m["path"]).read_bytes(),
                                                     m["sha256"]))
    return compute_guard(fc, guard_dir=gdir, guard=req, cfg=_cfg(), seed="s",
                         candidates=list(cands), king_d=K,
                         need={d: 4096 for d in (K, *cands)})


def test_one_candidates_forecast_failure_holds_only_that_candidate(tmp_path):
    for flaky in (dict(raise_for={BAD}), dict(short_for={BAD})):
        g = _guard_with(tmp_path / str(len(flaky)) / next(iter(flaky)),
                        _Flaky({K: 0.6, GOOD: 0.0, BAD: 0.0}, **flaky))
        assert g["results"][GOOD] is not None and g["results"][GOOD]["better_on_average"]
        assert g["results"][BAD] is None and BAD in g["errors"]
        assert "king_error" not in g


def test_king_forecast_failure_holds_all_and_pages_crit(tmp_path, caplog):
    import logging

    from cascade.validator.lane_d import page_guard_king

    g = _guard_with(tmp_path, _Flaky({K: 0.0, GOOD: 0.0, BAD: 0.0}, raise_for={K}))
    assert g["results"] == {GOOD: None, BAD: None} and "CUDA error" in g["king_error"]
    with caplog.at_level(logging.CRITICAL):
        line = page_guard_king(g, 9675900)
    assert line.startswith("PERMANENT FAULT [guard_king_unscored] lane D guard, settlement 9675900")
    assert "owner paged" in line and any(r.levelno == logging.CRITICAL for r in caplog.records)
    assert page_guard_king({"results": {}}, 1) == ""
    json.dumps(g)


def test_non_finite_statistics_hold_never_pass(monkeypatch):
    from cascade.validator.lane_d_guard import folded_values, guard_result, guard_usable

    nan = float("nan")
    with pytest.raises(ValueError):
        folded_values({"crps": nan, "mase": 0.1}, 0.05, 0.01)
    with pytest.raises(ValueError):
        folded_values({"crps": 0.1, "mase": 0.1}, nan, 0.01)
    assert not guard_usable({"folded": {"crps": nan, "mase": 0.1}})
    assert not guard_usable(None) and not guard_usable({"lcb": {}})
    assert guard_usable(_g(0.1, 0.1))
    import cascade.eval.expert_lane as el
    monkeypatch.setattr(el, "paired_geomean_lcb", lambda *a, **k: nan)
    scores = {K: ([1.0, 1.1, 0.9], [1.0, 1.0, 1.0]), GOOD: ([0.9, 1.0, 0.8], [0.9, 0.9, 0.9])}
    assert guard_result(scores, GOOD, K, ["f", "f", "g"], _cfg(), "s") is None


def test_run_gate_holds_a_non_finite_guard(monkeypatch):
    nan = float("nan")
    rec, out = _gate(monkeypatch, {"results": {GOOD: {"folded": {"crps": nan, "mase": nan}}}})
    assert out == {GOOD: "bench_hold"}


def test_in_process_settlement_with_the_guard_on_records_why_candidates_hold(tmp_path):
    """No guard host in-process (an inputs file without eval_pool_root): the
    guard record says so and no candidate can pass the gate on it."""
    from cascade.validator.lane_d_guard import GUARD_EXTENSION

    rep, *_ = _fresh_report(tmp_path, guard_windows=50)
    ext = rep["extensions"][GUARD_EXTENSION]
    assert ext["results"] == {} and "in-process" in ext["error"]
    if rep.get("gate"):
        assert all(r["outcome"] != "pass" for r in rep["gate"]["results"])
    assert rep["crowned"] is None


def test_guard_put_streams_under_a_byte_cap(tmp_path):
    import hashlib
    import io

    from cascade.validator.lane_d_guard import store_bundle_stream

    data = b"x" * (3 << 20)
    sha = hashlib.sha256(data).hexdigest()
    path, n = store_bundle_stream(tmp_path / "g", io.BytesIO(data), sha, chunk=1 << 16)
    assert n == len(data) and path.read_bytes() == data
    with pytest.raises(ValueError, match="cap"):
        store_bundle_stream(tmp_path / "h", io.BytesIO(data), sha, max_bytes=1 << 20)
    with pytest.raises(ValueError):
        store_bundle_stream(tmp_path / "i", io.BytesIO(data), "0" * 64)
    assert not list((tmp_path / "h").iterdir()) and not list((tmp_path / "i").iterdir())


def test_run_capped_bounds_stdout_and_drains_stderr():
    from cascade.validator.lane_d_inputs import run_capped

    got = run_capped(["sh", "-c", "head -c 400000 /dev/zero >&2; echo '{\"ok\": 1}'"],
                     timeout=60, stderr_cap=1000)
    assert got.returncode == 0 and got.stdout.strip() == b'{"ok": 1}' and len(got.stderr) == 1000
    with pytest.raises(RuntimeError, match="cap"):
        run_capped(["sh", "-c", "head -c 200000 /dev/zero"], timeout=60, stdout_cap=1000)
