"""Lane B v2 inherits lane D's live panels (owner 2026-12-12, "live pool
should have multivariate too"; ``[lane_d] live_multichannel``): a live
``pool_d/1`` panel stored per channel reaches lane B as ONE ``(C, L)``
candidate, keeps its ``pool_series_id`` as the series key (one window per
series per job) and carries lane D's channel record. Torch-free."""

from __future__ import annotations

import dataclasses

import numpy as np

from cascade.laneb_arch.windows import (
    draw,
    eligible_live,
    live_candidates_from_pool,
    load_live_pool,
    series_key,
    series_meta,
)


def _panel_pool(tmp_path):
    from tests.accept.w_hz import helpers as hz

    bound = hz.T0 + 6 * hz.HOUR
    fleet = hz.minute_fleet(bound=bound, sources=2, per_source=2)
    for k in range(3):
        s = hz.band_series(f"pnl~srcz.c{k}", "src0", freq="min", step=hz.MINUTE, region=736,
                           start=bound + hz.HOUR + 500, bound=bound)
        s["rec"].update({"pool_series_id": "panel-0", "channel": k, "column": f"col{k}",
                         "panel": {}, "domain": "energy"})
        fleet.append(s)
    d = hz.write_band_pool(tmp_path / "pool", fleet, feeds=hz.feeds_for(fleet))
    return d, hz.band_cfg(), bound


def test_a_live_panel_is_one_multichannel_candidate_per_band(tmp_path):
    d, cfg, bound = _panel_pool(tmp_path)
    on = dataclasses.replace(cfg, live_multichannel=True)
    bh = "0x" + "ab" * 32
    pool_off, _ = load_live_pool(d, cfg, block_hash=bh, max_channels=32)
    pool, picks = load_live_pool(d, on, block_hash=bh, max_channels=32)
    meta = series_meta(d)
    gid = "pnl~srcz.mc0-1-2"
    assert meta[gid]["pool_series_id"] == "panel-0"
    assert meta[gid]["column"] == "col0, col1, col2" and meta[gid]["domain"] == "energy"

    off = live_candidates_from_pool(pool_off, meta, {})
    assert sum(c["series_id"].startswith("pnl~srcz.c") for c in off) == 9   # 3 ch x 3 bands
    cands = live_candidates_from_pool(pool, meta, picks)
    mine = [c for c in cands if c["series_id"] == gid]
    assert len(mine) == 3 and not any(c["series_id"].startswith("pnl~srcz.c") for c in cands)
    for c in mine:
        assert c["history"].shape[0] == 3 and c["target"].shape == (3, c["h"])
        assert c["channels"]["series_id"] == gid and c["channels"]["channels"] == [0, 1, 2]
        assert c["pool_series_id"] == "panel-0" and series_key(c) == "p:panel-0"
    # the univariate fleet is unchanged
    assert {c["window_id"] for c in cands if c["series_id"] != gid} == \
        {c["window_id"] for c in off if not c["series_id"].startswith("pnl~")}

    # lane B's eligibility and its one-window-per-series draw see ONE series
    el = eligible_live(pool, t_entry=bound - 3600, t_king=None, forward_margin_hours=1.0,
                       lane_d_cfg=on, picks=picks)
    assert sum(c["series_id"] == gid for c in el) == 3
    got = draw(el, 50, seed=3, per_source_cap=1.0)
    assert len({series_key(w) for w in got}) == len(got)
    assert sum(series_key(w) == "p:panel-0" for w in got) <= 1
    assert np.isfinite(np.asarray(mine[0]["target"])).all()
