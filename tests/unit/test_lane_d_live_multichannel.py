"""Owner 2026-12-12 ("live pool should have multivariate too"): with
``[lane_d] live_multichannel`` a live ``pool_d/1`` panel (stored per
channel) is judged as ONE ``(C, L)`` window; off, the loader is byte for
byte the per-channel rule. Torch-free: tiny synthetic snapshots only."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import random
import zipfile

import numpy as np
import pytest

from cascade.audit import lane_d as audit
from cascade.eval.lane_d_channels import channel_record
from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d
from cascade.shared.lane_d_panels import merge_frontier, panel_candidates, panel_series_id
from cascade.validator import lane_d
from cascade.validator.lane_d_forward import RefusalReason, _s0_end, window_reason

H = 64
DAY = 86_400
T0 = 1_800_000_000
FEEDS = {"feedA": {"mirror_lag_hours": 1.0, "forecast_product": False, "embargo_hours": 0.0},
         "feedU": {"mirror_lag_hours": 1.0, "forecast_product": False, "embargo_hours": 0.0}}


def _npz(path, arrays: dict) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k in sorted(arrays):
            b = io.BytesIO()
            np.save(b, np.asarray(arrays[k]))
            z.writestr(f"{k}.npy", b.getvalue())
    path.write_bytes(buf.getvalue())


def _rec(sid, *, psid=None, ch=None, feed="feedA", src="clusterA", ts=None, seen=None,
         frontier=None, freq="D", region=None):
    ts = ts if ts is not None else [T0 + i * DAY for i in range(H)]
    seen = seen if seen is not None else [t + 3600 for t in ts]
    r = {"series_id": sid, "source": src, "feed": feed, "freq": freq, "seasonal_period": 7,
         "target_ts": ts, "first_seen_ts": seen, "end_ts": ts[-1],
         "frontier": [[T0 - 1800, T0 - DAY]] if frontier is None else frontier}
    if psid is not None:
        r.update({"pool_series_id": psid, "channel": ch, "column": f"col{ch}", "panel": {}})
    if region is not None:
        r["target_points"] = region
    return r


def _write(d, recs, hists, tgts, clocks=None):
    d.mkdir(parents=True, exist_ok=True)
    meta = {"schema": "pool_d/1", "snapshot": "pool_d-test", "horizon": H,
            "history_length": 16384, "feeds": FEEDS, "series": recs,
            "first_seen_roots": []}
    _npz(d / "hist.npz", hists)
    _npz(d / "tgt.npz", tgts)
    if clocks is not None:
        _npz(d / "clk.npz", clocks)
        meta["clocks"] = {"file": "clk.npz",
                          "sha256": hashlib.sha256((d / "clk.npz").read_bytes()).hexdigest()}
    (d / "metadata.json").write_text(json.dumps(meta, sort_keys=True))
    return d


PFX = "base1~srcx"
PANEL = [f"{PFX}.c{k}" for k in range(3)]
BAD = [f"base2~srcx.c{k}" for k in range(2)]


def _fixed_pool(tmp_path, *, seen_shift=None, frontiers=None):
    rng = np.random.default_rng(0)
    recs, hists, tgts = [], {}, {}
    for k, sid in enumerate(PANEL):
        seen = None
        if seen_shift is not None and k == seen_shift[0]:
            seen = [T0 + i * DAY + seen_shift[1] for i in range(H)]
        fr = None if frontiers is None else frontiers[k]
        recs.append(_rec(sid, psid="panel1", ch=k, seen=seen, frontier=fr))
        hists[sid] = rng.normal(size=200 + 10 * k).astype(np.float32)   # unequal lengths
        tgts[sid] = rng.normal(size=H).astype(np.float32)
    for k, sid in enumerate(BAD):                    # misaligned target clocks
        ts = [T0 + i * DAY + k for i in range(H)]
        recs.append(_rec(sid, psid="panel2", ch=k, ts=ts))
        hists[sid] = rng.normal(size=150).astype(np.float32)
        tgts[sid] = rng.normal(size=H).astype(np.float32)
    recs.append(_rec("uni~srcy.c0", psid="panel3", ch=0, feed="feedU", src="clusterU"))
    hists["uni~srcy.c0"] = rng.normal(size=120).astype(np.float32)
    tgts["uni~srcy.c0"] = rng.normal(size=H).astype(np.float32)
    recs.sort(key=lambda r: r["series_id"])
    return _write(tmp_path / "pool", recs, hists, tgts), hists, tgts


def _cfg(**kw):
    return dataclasses.replace(LaneDConfig(), horizon=H, horizon_bands=(), embargo_hours=0.0,
                               **kw)


# ── the knob ────────────────────────────────────────────────────────────────


def test_knob_default_off_parsed_and_round_trips():
    assert LaneDConfig().live_multichannel is False
    assert parse_lane_d({}).live_multichannel is False
    on = parse_lane_d({"live_multichannel": True})
    assert on.live_multichannel is True
    assert parse_lane_d({"live_multichannel": False}).live_multichannel is False
    with pytest.raises(ValueError, match="live_multichannel"):
        parse_lane_d({"live_multichannel": "yes"})
    # the judge request carries it to the eval host, exactly
    rec = lane_d.lane_d_config_record(on)
    assert rec["live_multichannel"] is True
    assert lane_d.lane_d_config_from_record(rec).live_multichannel is True
    # never a signed report parameter
    assert "live_multichannel" not in lane_d._params(on)



def test_shipped_tables():
    """Mainnet's chain.toml matches live scoring (on since 2026-12-12), so
    ``cascade lane-d test`` previews a multichannel panel as one ``(C, L)``
    window; testnet stays off."""
    from cascade.shared.config import load_chain_config

    assert load_chain_config("chain.toml").lane_d.live_multichannel is True
    assert load_chain_config("chain.testnet.toml").lane_d.live_multichannel is False


# ── the loader ──────────────────────────────────────────────────────────────


def test_off_is_per_channel_and_on_groups_the_aligned_panel(tmp_path):
    d, hists, tgts = _fixed_pool(tmp_path)
    off = lane_d.load_pool_for(d, _cfg())
    on = lane_d.load_pool_for(d, _cfg(live_multichannel=True))
    assert off["sha256"] == on["sha256"]               # the content address is untouched
    assert lane_d.load_pool(d, H)["windows"][0]["window_id"] == off["windows"][0]["window_id"]
    off_ids = {w["window_id"] for w in off["windows"]}
    assert {f"{s}:{T0}:h{H}" for s in PANEL} <= off_ids
    gid = panel_series_id(PFX, [0, 1, 2])
    assert gid == f"{PFX}.mc0-1-2"
    by = {w["window_id"]: w for w in on["windows"]}
    pw = by[f"{gid}:{T0}:h{H}"]
    assert pw["window_id"] not in off_ids
    assert pw["series_id"] == gid and pw["source"] == "clusterA" and pw["feed"] == "feedA"
    assert pw["history"].shape == (3, 200) and pw["target"].shape == (3, H)
    for k, sid in enumerate(PANEL):                    # right-aligned common span
        np.testing.assert_array_equal(pw["history"][k], hists[sid][-200:].astype(np.float64))
        np.testing.assert_array_equal(pw["target"][k], tgts[sid].astype(np.float64))
    # the panel replaces its channels; the misaligned panel and the
    # univariate series keep today's windows, unchanged
    assert not {f"{s}:{T0}:h{H}" for s in PANEL} & set(by)
    keep = [w for w in off["windows"] if not w["series_id"].startswith(PFX)]
    assert [w["window_id"] for w in on["windows"] if w["window_id"] != pw["window_id"]] == \
        [w["window_id"] for w in keep]
    assert len(on["windows"]) == len(off["windows"]) - 2


def test_panel_eligible_only_if_every_channel_is(tmp_path):
    # channel 1 was first seen a day before its data time: publish_ahead
    d, _, _ = _fixed_pool(tmp_path, seen_shift=(1, -DAY))
    cfg = _cfg(live_multichannel=True)
    bound = float(T0 - 3600)
    off = lane_d.load_pool_for(d, _cfg())
    reasons = {w["series_id"]: window_reason(w, FEEDS, bound, cfg, embargo=True)
               for w in off["windows"] if w["series_id"] in PANEL}
    assert reasons[PANEL[0]] is None and reasons[PANEL[1]] is RefusalReason.PUBLISH_AHEAD
    pw = next(w for w in lane_d.load_pool_for(d, cfg)["windows"] if ".mc" in w["series_id"])
    assert window_reason(pw, FEEDS, bound, cfg, embargo=True) is RefusalReason.PUBLISH_AHEAD
    assert min(pw["first_seen_ts"]) == T0 - DAY


def test_panel_absent_from_s0_when_one_channel_is(tmp_path):
    fr = [[[T0 - DAY, T0 - 2 * DAY]], [], [[T0 - DAY, T0 - 2 * DAY]]]
    d, _, _ = _fixed_pool(tmp_path, frontiers=fr)
    cfg = _cfg(live_multichannel=True)
    pw = next(w for w in lane_d.load_pool_for(d, cfg)["windows"] if ".mc" in w["series_id"])
    assert window_reason(pw, FEEDS, float(T0 - 2 * DAY - 7200), cfg,
                         embargo=True) is RefusalReason.ABSENT_FROM_S0


def test_merge_frontier_is_the_latest_channel_s0_at_every_bound():
    rnd = random.Random(7)
    for _ in range(300):
        fs = [[(rnd.randrange(0, 40), rnd.randrange(0, 60)) for _ in range(rnd.randrange(0, 5))]
              for _ in range(rnd.randrange(2, 5))]
        merged = merge_frontier(fs)
        for b in range(-2, 45):
            ends = [_s0_end(f, b) for f in fs]
            want = None if any(e is None for e in ends) else max(ends)
            assert _s0_end(merged, b) == want, (fs, b)
    assert merge_frontier([[(1, 2)], None]) is None


def test_band_rule_groups_on_the_common_region(tmp_path):
    rng = np.random.default_rng(1)
    region = [96, 80]                                  # unequal regions, common tail 80
    ts_full = [T0 + i * DAY for i in range(96)]
    recs, hists, tgts, clocks = [], {}, {}, {}
    for k in range(2):
        sid = f"{PFX}.c{k}"
        r = region[k]
        reg_ts = ts_full[-r:]
        reg_seen = [t + 3600 + (k * 60 if i % 2 else 0) for i, t in enumerate(reg_ts)]
        recs.append(_rec(sid, psid="panel1", ch=k, ts=ts_full[-H:], seen=reg_seen[-H:],
                         region=r))
        hists[sid] = rng.normal(size=300).astype(np.float32)
        tgts[sid] = rng.normal(size=H).astype(np.float32)
        clocks[sid] = np.asarray([reg_ts, reg_seen], dtype=np.int64)
    d = _write(tmp_path / "band", recs, hists, tgts, clocks)
    cfg = dataclasses.replace(LaneDConfig(), horizon=H, horizon_bands=("short",),
                              band_slots=2, embargo_hours=0.0, live_multichannel=True)
    off = lane_d.load_pool_for(d, dataclasses.replace(cfg, live_multichannel=False))
    on = lane_d.load_pool_for(d, cfg)
    gid = panel_series_id(PFX, [0, 1])
    assert all(w["series_id"] == gid for w in on["windows"])
    assert len(on["windows"]) == 2                     # short = 32 on "D": 2 slots
    for w in on["windows"]:
        h = w["h"]
        assert w["history"].shape[0] == 2 and w["target"].shape == (2, h)
        assert w["window_id"] == f"{gid}:{int(w['target_ts'][0])}:h{h}"
        per = [x for x in off["windows"] if x["target_ts"][0] == w["target_ts"][0]]
        assert len(per) == 2
        np.testing.assert_array_equal(w["first_seen_ts"],
                                      np.minimum(per[0]["first_seen_ts"],
                                                 per[1]["first_seen_ts"]))
        for k, x in enumerate(sorted(per, key=lambda x: x["series_id"])):
            np.testing.assert_array_equal(w["target"][k], x["target"])
            n = w["history"].shape[1]
            np.testing.assert_array_equal(w["history"][k], x["history"][-n:])


# ── downstream: channel pick, report record, audit ──────────────────────────


def test_pick_record_and_audit_accept_the_panel_window(tmp_path):
    d, _, _ = _fixed_pool(tmp_path)
    cfg = _cfg(live_multichannel=True)
    pool = lane_d.load_pool_for(d, cfg)
    picks = lane_d._pick_channels([pool], "0x" + "ab" * 32, 32)
    pw = next(w for w in pool["windows"] if ".mc" in w["series_id"])
    assert set(picks) == {pw["window_id"]}              # only the panel is multichannel
    rec = channel_record(picks[pw["window_id"]])
    assert rec["series_id"] == pw["series_id"] and rec["n_channels_raw"] == 3
    assert rec["channels"] == [0, 1, 2]
    from cascade.validator.lane_d_report import _check_window_channels
    _check_window_channels({"windows": [{"window_id": pw["window_id"], **rec}]})

    meta = json.loads((d / "metadata.json").read_text())
    recs = audit._panel_records(d, meta, cfg)
    s = recs[pw["window_id"]]
    assert s["channel_series"] == PANEL
    assert audit.window_refusal(s, FEEDS, float(T0 - 3600), cfg) is None
    with np.load(d / "hist.npz") as z:
        assert audit._snapshot_channels_problem(z, s, {"window_id": pw["window_id"],
                                                       **rec}) is None
    # off: the audit builds no panel record (today's checks, unchanged)
    assert len(panel_candidates(meta["series"])) == 1   # the misaligned panel never groups


# ── end to end: a settled report with live panels, our audit and the
#    deployed (frozen) checkers ─────────────────────────────────────────────

_CHECK = r"""
import json, sys, types
sys.path.insert(0, sys.argv[1])
import cascade
assert cascade.__file__.startswith(sys.argv[1]), cascade.__file__
try:
    import bittensor.sp_core  # noqa: F401
except Exception:  # the box venv (bittensor 10.5): its sr25519 Keypair, same scheme
    import bittensor
    shim = types.ModuleType("bittensor.sp_core")
    shim.Keypair = bittensor.Keypair
    sys.modules["bittensor.sp_core"] = shim
from cascade.shared.config.lane_d import parse_lane_d
from cascade.audit.lane_d import lane_d_findings
raw = json.loads(sys.argv[3])
cfg = parse_lane_d(raw, era_blocks_at=lambda _b: int(sys.argv[5]))
report = json.loads(open(sys.argv[2]).read())
f = lane_d_findings(report, cfg, signer_hotkey=sys.argv[4], max_channels=32)
print(json.dumps({"burn": f.burn, "transient": f.transient,
                  "codes": sorted({c for c, _ in f.findings})}))
"""


def _mv_forecasts(pools, challengers, house_dg):
    from tests.accept.w_hz.helpers import _quantiles

    fc = {d: {} for d in [*challengers, house_dg]}
    rng = np.random.default_rng(11)
    for p in pools:
        for w in p["windows"]:
            y = np.asarray(w["target"], dtype=np.float64)
            sd = float(np.std(y)) or 1.0
            for d in challengers:
                fc[d][w["window_id"]] = _quantiles(y + rng.normal(0, 0.05 * sd, y.shape),
                                                   0.3 * sd)
            fc[house_dg][w["window_id"]] = _quantiles(y + 3.0 * sd, 0.3 * sd)
    return fc


def _panel_settlement(tmp_path, on: bool):
    from tests.accept.w_hz import helpers as hz

    bound = hz.T0 + 7 * hz.HOUR
    fleet = hz.minute_fleet(bound=bound, sources=4, per_source=4)
    for j in range(3):                                 # three 3-channel live panels
        for k in range(3):
            s = hz.band_series(f"pnl{j}~srcz.c{k}", f"src{j}", freq="min", step=hz.MINUTE,
                               region=736, start=bound + hz.HOUR + 1000 + j * 7, bound=bound)
            s["rec"].update({"pool_series_id": f"panel-{j}", "channel": k,
                             "column": f"col{k}", "panel": {}})
            fleet.append(s)
    d = hz.write_band_pool(tmp_path / "pool", fleet, feeds=hz.feeds_for(fleet))
    over = {"max_windows_per_settlement": 500}
    cfg = dataclasses.replace(hz.band_cfg(**over), live_multichannel=on)
    e, h = hz.entry("alice"), hz.house()
    pool = lane_d.load_pool_for(d, cfg)
    fc = _mv_forecasts([pool], [e["digest"]], h["digest"])
    out = hz.settle(cfg, hz.BOUNDARY_1, d, [e], h, fc, {e["hotkey"]: hz.CHALLENGER_UID},
                    tmp_path / "state.json", hz.HASH_A, max_channels=32)
    assert out.report is not None
    return out.report, d, cfg, over


def _run_checker(tree, rep, raw, tmp_path):
    import subprocess
    import sys

    from tests.accept.w_hz import helpers as hz

    p = tmp_path / "report.json"
    p.write_text(json.dumps(rep))
    got = subprocess.run([sys.executable, "-I", "-c", _CHECK, str(tree), str(p), json.dumps(raw),
                          hz.fixture_key("signer").ss58_address, str(hz.ERA)],
                         capture_output=True, text=True, cwd=str(tmp_path))
    assert got.returncode == 0, got.stderr[-2000:]
    return json.loads(got.stdout.strip().splitlines()[-1])


def test_a_panel_report_keeps_the_format_and_our_audit_passes_it(tmp_path, monkeypatch):
    from cascade.validator.lane_d_report import validate_report
    from tests.accept.w_hz import helpers as hz

    rep, d, cfg, _ = _panel_settlement(tmp_path / "on", True)
    off, _, _, _ = _panel_settlement(tmp_path / "off", False)
    validate_report(rep)
    assert set(rep) == set(off) and set(rep["params"]) == set(off["params"])
    assert rep["params"] == off["params"]
    panel = [w for w in rep["windows"] if ".mc" in w["window_id"]]
    assert panel, "fixture: no live panel window was judged"
    for w in panel:
        assert w["n_channels_raw"] == 3 and w["channels"] == [0, 1, 2]
        assert w["series_id"] == w["window_id"].split(":", 1)[0]
    assert not any(".mc" in w["window_id"] for w in off["windows"])
    from cascade.validator.lane_d_report import CHANNEL_FIELDS

    # the released optional per-window channel record (rev6.18 A4), nothing new
    assert {k for w in rep["windows"] for k in w} == \
        {k for w in off["windows"] for k in w} | set(CHANNEL_FIELDS)
    # our audit, with the snapshot: no finding the knob-off report lacks
    import types

    try:
        import bittensor.sp_core  # noqa: F401
    except Exception:
        # the box venv (bittensor 10.5): its sr25519 Keypair, for this test only
        import sys

        import bittensor
        shim = types.ModuleType("bittensor.sp_core")
        shim.Keypair = bittensor.Keypair
        monkeypatch.setitem(sys.modules, "bittensor.sp_core", shim)
    signer = hz.fixture_key("signer").ss58_address
    got = audit.lane_d_findings(rep, cfg, signer_hotkey=signer, pool_dirs=[d], max_channels=32)
    assert got.transient == "" and got.burn is None, got.findings
    assert got.findings == [], got.findings


@pytest.mark.parametrize("release", ["09f19baa", "890fe6d1", "0445a442"])
def test_the_deployed_checkers_pay_a_panel_report(tmp_path, release):
    """Frozen satellites: no burn, and no finding the knob-off report does
    not also get (the report format is unchanged; only its content is)."""
    import subprocess

    from tests.accept.w_hz import helpers as hz

    got = subprocess.run(["git", "-C", str(hz.REPO), "cat-file", "-e", f"{release}^{{commit}}"],
                         capture_output=True)
    if got.returncode != 0:
        pytest.skip(f"release {release} is not in this clone")
    rep, _, _, over = _panel_settlement(tmp_path / "on", True)
    off, _, _, _ = _panel_settlement(tmp_path / "off", False)
    tree = hz.old_tree(tmp_path, release)
    raw = hz.old_raw(**over) if release == "09f19baa" else {**hz.BAND_RAW, **hz.LIVE_ONLY, **over}
    a = _run_checker(tree, rep, raw, tmp_path)
    b = _run_checker(tree, off, raw, tmp_path)
    assert a["transient"] == "" and a["burn"] is None, a
    assert set(a["codes"]) <= set(b["codes"]), (a, b)
