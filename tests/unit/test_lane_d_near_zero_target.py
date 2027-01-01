"""Owner 2026-12-28 ("Fix it"): a target channel whose scale is effectively
zero is a zero-target channel.

The dry-run of 2026-12-28 found rmisc WADI windows (e.g.
``rmisc:WADI/0:113921:h608``, 32 channels) whose raw channel 79 holds only
float32 denormals: ``Σ|y| = 3.4e-38`` over 608 non-zero points. The scorer
masked a channel only at ``Σ|y| == 0``, so every model's CRPS on those
windows was ``2·pinball / 3.4e-38`` ~ 1e34-1e36 (the aug guard's
``crps_parent`` means ~1e32). Now a row whose mean ``|y|`` over its observed
points is at most float32's smallest normal (``ZERO_TARGET_SCALE``) gets the
exact-zero treatment everywhere lane D decides "no scale": the multichannel
CRPS mask, the univariate ``ValueError``, the public ``public_no_scale`` drop
and the live ``_usable`` rule.

Consensus: the deployed (frozen) lane D checkers only verify the signed rows
(finite, non-negative) and re-derive the verdict from them; none re-scores a
forecast. The end-to-end test below settles a report with a WADI-like live
panel window, a WADI-like public row and a new ``public_no_scale`` drop, and
runs the frozen checkers on it. Torch-free: tiny synthetic data only."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys

import numpy as np
import pytest

from cascade.eval import lane_d_scorer as sc
from cascade.eval.crps import pinball_components, wql_per_window

TINY = float(np.finfo(np.float32).tiny)
# WADI channel 79's scale: Σ|y| 3.4e-38 over 608 points (mean ~5.6e-41)
DENORMAL = np.float32(3.4e-38 / 608)


def _q(center: np.ndarray, spread: float) -> np.ndarray:
    from statistics import NormalDist

    z = [NormalDist().inv_cdf(lv) for lv in sc.SCORING_LEVELS]
    return np.stack([center + spread * k for k in z], axis=-1)


def _window(c: int = 3, h: int = 64, dead: tuple[int, ...] = (1,), seed: int = 0):
    """A ``(c, h)`` window whose ``dead`` channels are WADI-like (history and
    target all float32 denormals) and the model's forecast of it (normal
    magnitude everywhere, as a real model gives on the dead channel)."""
    rng = np.random.default_rng(seed)
    hist = (20.0 + rng.normal(0, 1.0, (c, 300))).astype(np.float32).astype(np.float64)
    y = (20.0 + rng.normal(0, 1.0, (c, h))).astype(np.float32).astype(np.float64)
    for k in dead:
        hist[k] = np.full(300, DENORMAL, np.float32)
        y[k] = np.full(h, DENORMAL, np.float32)
    med = np.where(np.isin(np.arange(c), dead)[:, None], rng.normal(0, 1e-3, (c, h)),
                   y + rng.normal(0, 0.1, (c, h)))
    q = np.stack([_q(med[k], 0.3 if k not in dead else 1e-3) for k in range(c)])
    return q, y, hist


def _old_crps(q, y) -> float:
    """The pre-2026-12-28 multichannel CRPS (mask at Σ|y| == 0 only)."""
    qloss, abs_t = pinball_components(np.transpose(q, (2, 0, 1)), y, sc.SCORING_LEVELS)
    wql, valid = wql_per_window(qloss, abs_t)
    return float(wql[valid].mean())


# ── the rule ────────────────────────────────────────────────────────────────


def test_the_threshold_is_float32_tiny_per_observed_point():
    assert sc.ZERO_TARGET_SCALE == TINY
    assert DENORMAL != 0 and abs(float(DENORMAL)) < TINY          # a float32 denormal
    y = np.stack([np.zeros(8), np.full(8, float(DENORMAL)), np.full(8, 1e-30),
                  np.full(8, np.nan), np.r_[np.full(4, np.nan), np.full(4, 2.0)]])
    assert sc.target_has_scale(y).tolist() == [False, False, True, False, True]
    assert sc.target_has_scale(np.full(5, float(DENORMAL))).tolist() == [False]
    assert sc.target_has_scale(np.r_[np.zeros(4), 1.0]).tolist() == [True]
    # mean |y| over the OBSERVED points: exactly at the bound is no scale
    assert sc.target_has_scale(np.full(4, TINY)).tolist() == [False]
    assert sc.target_has_scale(np.full(4, 2 * TINY)).tolist() == [True]


# ── the scorer ──────────────────────────────────────────────────────────────


def test_a_denormal_channel_is_masked_like_a_zero_channel():
    q, y, hist = _window()
    assert _old_crps(q, y) > 1e30, "fixture: the old mask lets the denormal channel in"
    crps, mase = sc.score_window(q, y, hist, 1)
    assert np.isfinite(crps) and np.isfinite(mase) and 0 < crps < 1.0
    zero = y.copy()
    zero[1] = 0.0
    crps0, mase0 = sc.score_window(q, zero, hist, 1)
    assert crps == crps0, "the denormal channel must score as the exactly-zero one"
    assert mase == pytest.approx(mase0, rel=1e-12)
    # = the mean of the channels with scale, each scored as a univariate window
    alone = [sc.score_window(q[k], y[k], hist[k], 1)[0] for k in (0, 2)]
    assert crps == pytest.approx(float(np.mean(alone)), rel=1e-12)


def test_a_wadi_sized_window_scores_finite():
    """32 channels at h608, one dead (index 29 of the window, as WADI/0)."""
    q, y, hist = _window(c=32, h=608, dead=(29,), seed=3)
    assert _old_crps(q, y) > 1e30
    crps, mase = sc.score_window(q, y, hist, 1)
    assert 0 < crps < 1.0 and np.isfinite(mase)


def test_windows_without_a_near_zero_channel_score_bit_for_bit_as_before():
    for seed in range(5):
        q, y, hist = _window(dead=(), seed=seed)
        assert sc.score_window(q, y, hist, 1)[0] == _old_crps(q, y)
        q1, y1, h1 = q[0], y[0], hist[0]
        qloss, abs_t = pinball_components(q1.T[:, None, :], y1[None, :], sc.SCORING_LEVELS)
        assert sc.score_window(q1, y1, h1, 1)[0] == float(2.0 * qloss[0].mean() / abs_t[0])
    # an exactly-zero channel: masked as before, the same number
    q, y, hist = _window(dead=(), seed=9)
    y[2] = 0.0
    assert sc.score_window(q, y, hist, 1)[0] == _old_crps(q, y)
    # a tiny but NORMAL-scale channel keeps its score (scale invariance)
    small = y * 1e-30
    got = sc.score_window(q * 1e-30, small, hist * 1e-30, 1)[0]
    assert got == pytest.approx(_old_crps(q, y), rel=1e-9)


def test_all_channels_near_zero_is_unscorable_like_all_zero():
    q, y, hist = _window(dead=(0, 1, 2))
    with pytest.raises(ValueError, match="no scale"):
        sc.score_window(q, y, hist, 1)
    with pytest.raises(ValueError, match="no scale"):
        sc.score_window(q, np.zeros_like(y), hist, 1)
    # univariate: a denormal target is the all-zero target
    with pytest.raises(ValueError, match="no scale"):
        sc.score_window(q[0], y[0], hist[0], 1)
    with pytest.raises(ValueError, match="no scale"):
        sc.score_window(q[0], np.zeros(y.shape[1]), hist[0], 1)


# ── the window rules ────────────────────────────────────────────────────────


def _public_w(h: int = 64) -> dict:
    return {"window_id": f"rmisc:WADI/0:400:h{h}", "series_id": "WADI/0", "family": "misc",
            "freq": "S", "cut": 400, "h": h}


def test_public_build_window_drops_an_all_denormal_target_and_keeps_wadi():
    from cascade.validator.lane_d_public import DROP_REASONS, build_window

    rng = np.random.default_rng(1)
    a = (20.0 + rng.normal(0, 1.0, (3, 600))).astype(np.float32)
    a[1] = DENORMAL                                 # one dead channel: kept, masked
    win, why = build_window(a, _public_w(), block_hash="0x" + "ab" * 32, max_channels=32)
    assert why is None and win is not None
    assert sc.target_has_scale(win["target"]).tolist() == [True, False, True]
    dead = np.full((3, 600), DENORMAL, np.float32)  # every channel dead: no scale
    win, why = build_window(dead, _public_w(), block_hash="0x" + "ab" * 32, max_channels=32)
    assert win is None and why == "public_no_scale" and why in DROP_REASONS
    uni = np.full(600, DENORMAL, np.float32)
    assert build_window(uni, _public_w(), block_hash=None, max_channels=32) == \
        (None, "public_no_scale")


def test_live_usable_refuses_a_denormal_target():
    from cascade.validator import lane_d

    t = np.full(64, float(DENORMAL))
    assert not lane_d._usable({"target": t}, 64)
    assert lane_d._usable({"target": np.r_[t[:-1], 1.0]}, 64)
    panel = np.stack([t, np.linspace(1, 2, 64)])
    assert lane_d._usable({"target": panel}, 64)
    assert not lane_d._usable({"target": np.stack([t, t])}, 64)


def test_cut_cache_schema_moved_with_the_drop_rule():
    from cascade.eval.lane_d_public_cut import CUT_SCHEMA

    assert CUT_SCHEMA == "lane-d-public-cut/3"


# ── end to end: a report with WADI-like windows, our audit and the frozen
#    checkers other validators run ─────────────────────────────────────────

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

PUB = {"public_weight": 0.5, "window_ratio_floor": 0.5}


def _forecasts(pools, challengers, house_dg):
    """Per window: a scaled row forecast near its target, a no-scale row
    forecast near 0 at normal magnitude (what a real model gives there)."""
    from tests.accept.w_hz.helpers import _quantiles

    fc = {d: {} for d in [*challengers, house_dg]}
    rng = np.random.default_rng(11)
    for p in pools:
        for w in p["windows"]:
            y = np.asarray(w["target"], dtype=np.float64)
            rows = y.reshape(1, -1) if y.ndim == 1 else y
            ok = sc.target_has_scale(rows)
            for d, off in [*((c, 0.0) for c in challengers), (house_dg, 3.0)]:
                out = []
                for k, r in enumerate(rows):
                    if ok[k]:
                        sd = float(np.std(r)) or 1.0
                        out.append(_quantiles(r + off * sd + rng.normal(0, 0.05 * sd, r.size),
                                              0.3 * sd))
                    else:
                        out.append(_quantiles(rng.normal(0, 1e-3, r.size), 1e-3))
                fc[d][w["window_id"]] = out[0] if y.ndim == 1 else np.stack(out)
    return fc


def _public_inputs(monkeypatch, digests) -> dict:
    """Two public sources from in-memory index rows; each drawn window's
    rows are the FIXED scorer on a WADI-like window, and one window per
    source is dropped ``public_no_scale`` (all channels denormal)."""
    import cascade.validator.lane_d_public as lp
    from cascade.eval.lane_d_public_index import PUBLIC_SOURCES
    from tests.accept.w_hz import helpers as hz

    rows = {src: [{"ordinal": i, "series_id": f"{src}-s{i}", "dataset": f"ds{i % 3}",
                   "family": f"fam{i % 3}", "freq": "H", "length": 3000 + 37 * i,
                   "n_channels": 1} for i in range(40)] for src in PUBLIC_SOURCES}
    monkeypatch.setattr(lp, "iter_index", lambda d: iter(rows[str(d)]))
    monkeypatch.setattr(lp, "load_manifest", lambda d: {"source": str(d),
                                                        "index_sha256": "a" * 64,
                                                        "files_sha256": "b" * 64})
    cfg = hz.band_cfg(**PUB)
    draws = [lp.draw_public(src, source=src, boundary_block_hash=hz.HASH_A, horizon=64,
                            bands=cfg.horizon_bands, max_horizon=cfg.max_horizon)
             for src in sorted(PUBLIC_SOURCES)]
    dead = np.full((3, 600), DENORMAL, np.float32)
    assert lp.build_window(dead, _public_w(), block_hash=hz.HASH_A, max_channels=32)[1] == \
        "public_no_scale"
    scores = {dg: {} for dg in digests}
    dropped = {}
    for d in draws:
        ws = sorted(d["windows"], key=lambda w: w["window_id"])
        dropped[d["source"]] = [{"window_id": ws[0]["window_id"], "reason": "public_no_scale"}]
        for i, w in enumerate(ws[1:]):
            q, y, hist = _window(dead=(1,), seed=i)
            for j, dg in enumerate(digests):
                crps, mase = sc.score_window(q * (1.0 + 0.3 * j), y, hist, 1)
                scores[dg].setdefault(d["source"], []).append(
                    {"window_id": w["window_id"], "family": w["family"], "crps": crps,
                     "mase": mase})
    return {"public_indexes": {src: src for src in PUBLIC_SOURCES},
            "public_scores": {"scores": scores, "dropped": dropped}}


def _settlement(tmp_path, monkeypatch, *, denormal: bool):
    from cascade.validator import lane_d
    from tests.accept.w_hz import helpers as hz

    bound = hz.T0 + 7 * hz.HOUR
    fleet = hz.minute_fleet(bound=bound, sources=4, per_source=4)
    for j in range(3):                                 # three 3-channel live panels
        for k in range(3):
            s = hz.band_series(f"pnl{j}~srcz.c{k}", f"src{j}", freq="min", step=hz.MINUTE,
                               region=736, start=bound + hz.HOUR + 1000 + j * 7, bound=bound)
            s["rec"].update({"pool_series_id": f"panel-{j}", "channel": k,
                             "column": f"col{k}", "panel": {}})
            if denormal and k == 1:                    # WADI channel 79: all denormal
                s["hist"] = np.full_like(s["hist"], DENORMAL)
                s["tgt"] = np.full_like(s["tgt"], DENORMAL)
            fleet.append(s)
    d = hz.write_band_pool(tmp_path / "pool", fleet, feeds=hz.feeds_for(fleet))
    over = {"max_windows_per_settlement": 500, **PUB}
    cfg = dataclasses.replace(hz.band_cfg(**over), live_multichannel=True)
    e, h = hz.entry("alice"), hz.house()
    pool = lane_d.load_pool_for(d, cfg)
    fc = _forecasts([pool], [e["digest"]], h["digest"])
    extra = _public_inputs(monkeypatch, [e["digest"], h["digest"]])
    out = hz.settle(cfg, hz.BOUNDARY_1, d, [e], h, fc, {e["hotkey"]: hz.CHALLENGER_UID},
                    tmp_path / "state.json", hz.HASH_A, max_channels=32, **extra)
    assert out.report is not None
    return out.report, d, cfg, over, pool, fc


def _run_checker(tree, rep, raw, tmp_path):
    from tests.accept.w_hz import helpers as hz

    p = tmp_path / "report.json"
    p.write_text(json.dumps(rep))
    got = subprocess.run([sys.executable, "-I", "-c", _CHECK, str(tree), str(p), json.dumps(raw),
                          hz.fixture_key("signer").ss58_address, str(hz.ERA)],
                         capture_output=True, text=True, cwd=str(tmp_path))
    assert got.returncode == 0, got.stderr[-2000:]
    return json.loads(got.stdout.strip().splitlines()[-1])


def _check_report(rep, pool, fc):
    panel = [w for w in rep["windows"] if ".mc" in w["window_id"]]
    assert panel, "fixture: no live panel window was judged"
    wads = [w for w in pool["windows"] if w["window_id"] in {p["window_id"] for p in panel}
            and not sc.target_has_scale(np.asarray(w["target"])).all()]
    assert wads, "fixture: no judged panel window carries a denormal channel"
    for w in wads:                       # the old mask would have scored it ~1e34+
        for dg in fc:
            assert _old_crps(np.asarray(fc[dg][w["window_id"]]), np.asarray(w["target"])) > 1e30
    for r in [*rep["rows"], *rep["public"]["rows"]]:
        assert np.isfinite(r["crps"]) and 0 <= r["crps"] < 10.0, r
    drops = {x["reason"] for s in rep["public"]["sources"] for x in s["dropped"]}
    assert "public_no_scale" in drops


def test_our_audit_passes_a_report_with_wadi_like_windows(tmp_path, monkeypatch):
    from cascade.audit import lane_d as audit
    from cascade.validator.lane_d_report import validate_report
    from tests.accept.w_hz import helpers as hz

    rep, d, cfg, _, pool, fc = _settlement(tmp_path, monkeypatch, denormal=True)
    validate_report(rep)
    _check_report(rep, pool, fc)
    try:
        import bittensor.sp_core  # noqa: F401
    except Exception:
        import types

        import bittensor
        shim = types.ModuleType("bittensor.sp_core")
        shim.Keypair = bittensor.Keypair
        monkeypatch.setitem(sys.modules, "bittensor.sp_core", shim)
    got = audit.lane_d_findings(rep, cfg, signer_hotkey=hz.fixture_key("signer").ss58_address,
                                pool_dirs=[d], max_channels=32)
    assert got.transient == "" and got.burn is None, got.findings
    assert {c for c, _ in got.findings} <= {"ld_public_index"}, got.findings


@pytest.mark.parametrize("release", ["09f19baa", "890fe6d1", "0445a442"])
def test_the_frozen_checkers_pay_a_report_with_wadi_like_windows(tmp_path, monkeypatch,
                                                                  release):
    """Satellites never update: the deployed lane D checkers verify the
    signed rows only (none re-scores a forecast), so the fixed scores and
    the new ``public_no_scale`` drop pass with no burn and no finding the
    same settlement without denormal channels does not also get."""
    from tests.accept.w_hz import helpers as hz

    got = subprocess.run(["git", "-C", str(hz.REPO), "cat-file", "-e", f"{release}^{{commit}}"],
                         capture_output=True)
    if got.returncode != 0:
        pytest.skip(f"release {release} is not in this clone")
    rep, _, _, over, pool, fc = _settlement(tmp_path / "on", monkeypatch, denormal=True)
    _check_report(rep, pool, fc)
    base, _, _, _, _, _ = _settlement(tmp_path / "off", monkeypatch, denormal=False)
    tree = hz.old_tree(tmp_path, release)
    raw = hz.old_raw(**over) if release == "09f19baa" else {**hz.BAND_RAW, **hz.LIVE_ONLY,
                                                            **over}
    a = _run_checker(tree, rep, raw, tmp_path)
    b = _run_checker(tree, base, raw, tmp_path)
    assert a["transient"] == "" and a["burn"] is None, a
    assert set(a["codes"]) <= set(b["codes"]), (a, b)
