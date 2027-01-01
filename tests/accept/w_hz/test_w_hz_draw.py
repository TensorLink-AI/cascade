"""W-HZ: the band draw (owner 2026-11-27): one seeded draw per cohort from
the boundary block hash, the band and cut of every window the hash's, no
target overlap inside a series across bands, and every (frequency class,
band) cell keeping what it drew (owner 2026-11-30: no cut to equal counts,
no cell left out). Contract: README.md."""

from __future__ import annotations

import random

from .helpers import HASH_A, HASH_B, band_cfg, need

DRAW = "cascade.validator.lane_d_draw"


def _cands(n_series=12, sources=4, *, embargo_every=0):
    """Per series one candidate per band, all ending at the series' newest
    point (``band_slots = 1``): they overlap, so a series gives one window."""
    out = []
    for i in range(n_series):
        end = 1_800_000_000 + i * 7
        for band, h in (("short", 64), ("medium", 480), ("long", 736)):
            out.append({"window_id": f"s{i}:{end - (h - 1) * 60}:h{h}", "series_id": f"s{i}",
                        "source": f"src{i % sources}", "freq": "min", "band": band, "h": h,
                        "t0": end - (h - 1) * 60, "t1": end,
                        "embargo_window": bool(embargo_every and i % embargo_every == 0)})
    return out


def test_the_draw_is_the_block_hashes_and_order_free():
    d = need(DRAW, "draw_band_windows")
    cfg = band_cfg(min_windows=3, min_clusters=2)
    c = _cands()
    a = d.draw_band_windows(c, boundary_block_hash=HASH_A, cfg=cfg)
    shuffled = list(c)
    random.Random(3).shuffle(shuffled)
    assert a == d.draw_band_windows(shuffled, boundary_block_hash=HASH_A, cfg=cfg)
    b = d.draw_band_windows(c, boundary_block_hash=HASH_B, cfg=cfg)
    assert [w["window_id"] for w in a["windows"]] != [w["window_id"] for w in b["windows"]]
    assert a["seed"] == f"{HASH_A}:lane_d_windows"


def test_no_two_windows_of_a_series_overlap_across_bands():
    d = need(DRAW, "draw_band_windows")
    cfg = band_cfg(min_windows=3, min_clusters=2)
    got = d.draw_band_windows(_cands(), boundary_block_hash=HASH_A, cfg=cfg)
    by: dict[str, list] = {}
    for w in got["windows"]:
        for a, b in by.get(w["series_id"], []):
            assert w["t1"] < a or b < w["t0"], w["window_id"]
        by.setdefault(w["series_id"], []).append((w["t0"], w["t1"]))


def _one_band(first, n, band, h, sources=4):
    """``n`` series that have a candidate in one band only."""
    out = []
    for i in range(first, first + n):
        end = 1_800_000_000 + i * 7
        out.append({"window_id": f"s{i}:{end - (h - 1) * 60}:h{h}", "series_id": f"s{i}",
                    "source": f"src{i % sources}", "freq": "min", "band": band, "h": h,
                    "t0": end - (h - 1) * 60, "t1": end, "embargo_window": False})
    return out


def test_every_cell_keeps_what_it_drew():
    """Owner 2026-11-30: the live cells are not cut to equal counts and no
    cell is left out. Ten series with a short candidate only, five with a
    medium one, two with a long one (below ``min_cell_windows``): no two
    candidates overlap, no source is over its share and none is an embargo
    window, so all 17 are judged."""
    d = need(DRAW, "draw_band_windows")
    cfg = band_cfg(min_windows=3, min_clusters=2, min_cell_windows=3)
    cands = [*_one_band(0, 10, "short", 64), *_one_band(10, 5, "medium", 480),
             *_one_band(15, 2, "long", 736)]
    got = d.draw_band_windows(cands, boundary_block_hash=HASH_A, cfg=cfg)
    assert sorted(w["window_id"] for w in got["windows"]) == sorted(
        c["window_id"] for c in cands), "a drawn window was left out"
    assert got["cells"] == {"subdaily|long": 2, "subdaily|medium": 5, "subdaily|short": 10}
    assert not got.get("cells_dropped") and got["meets_floors"] is True
    assert got["deferred"] is None and got["short_reason"] is None
    # where every candidate of a series overlaps its others, a series gives
    # one window, and the cells count the judged windows
    got = d.draw_band_windows(_cands(n_series=15), boundary_block_hash=HASH_A, cfg=cfg)
    counts = {}
    for w in got["windows"]:
        counts[w["cell"]] = counts.get(w["cell"], 0) + 1
    assert counts == got["cells"]
    assert set(counts) == {"subdaily|short", "subdaily|medium", "subdaily|long"}
    assert len(got["windows"]) == 15 == len({w["series_id"] for w in got["windows"]})


def test_fresh_windows_are_drawn_first_and_the_fresh_share_holds():
    d = need(DRAW, "draw_band_windows")
    cfg = band_cfg(min_windows=3, min_clusters=2, min_fresh_window_share=0.75)
    got = d.draw_band_windows(_cands(n_series=24, embargo_every=2),
                              boundary_block_hash=HASH_A, cfg=cfg)
    n = len(got["windows"])
    assert n and got["fresh_windows"] >= 0.75 * n
    assert len({w["cell"] for w in got["windows"]}) == len(got["cells"])
    assert sum(got["cells"].values()) == n


def test_a_budget_below_the_floor_draws_nothing():
    d = need(DRAW, "draw_band_windows")
    got = d.draw_band_windows(_cands(), boundary_block_hash=HASH_A, cfg=band_cfg(), budget=2)
    assert got["windows"] == [] and got["deferred"] == "window_budget"


# ── seen windows fill the draw up to the budget (owner 2026-11-30) ──────────


def _seen_cands(n_series, sources=4, *, tag="z"):
    """Seen candidates: one window per series (the settlement picks one band
    per series before the draw), bands in turn."""
    out = []
    for i in range(n_series):
        end = 1_790_000_000 + i * 7
        band, h = (("short", 64), ("medium", 480), ("long", 736))[i % 3]
        out.append({"window_id": f"{tag}{i}:{end - (h - 1) * 60}:h{h}", "series_id": f"{tag}{i}",
                    "source": f"src{i % sources}", "freq": "min", "band": band, "h": h,
                    "t0": end - (h - 1) * 60, "t1": end, "embargo_window": False,
                    "seen": True})
    return out


def _n_seen(got: dict) -> int:
    """The draw's count of seen windows (an assertion, not a KeyError, on a
    draw that has no seen fill)."""
    assert "seen_windows" in got, "the draw reports no seen_windows (seen fill not built)"
    return got["seen_windows"]


def test_seen_windows_fill_the_draw_and_the_unseen_share_holds():
    """Like lane A, the live half judges windows over every series of the
    pool; the unseen ones (newer than the entry) are drawn first and are at
    least ``min_unseen_window_share`` of what is judged."""
    d = need(DRAW, "draw_band_windows")
    cfg = band_cfg(min_windows=3, min_clusters=2, min_unseen_window_share=0.2)
    unseen = _cands(n_series=8)
    got = d.draw_band_windows([*unseen, *_seen_cands(80)], boundary_block_hash=HASH_A, cfg=cfg)
    ws = got["windows"]
    n_seen = sum(1 for w in ws if w.get("seen"))
    assert _n_seen(got) == n_seen == 32, "8 unseen windows carry at most 32 seen"
    assert len(ws) == 40 and got["fresh_windows"] == 8 and got["embargo_windows"] == 0
    assert {w["series_id"] for w in ws if not w.get("seen")} == {f"s{i}" for i in range(8)}
    assert {w["band"] for w in ws if w.get("seen")} == {"short", "medium", "long"}
    assert sum(got["cells"].values()) == len(ws) and got["meets_floors"]
    # the budget bounds the fill when the unseen windows could carry more
    full = d.draw_band_windows([*_cands(n_series=24), *_seen_cands(80)],
                               boundary_block_hash=HASH_A, cfg=cfg)
    assert len(full["windows"]) == cfg.max_windows_per_settlement == 60
    assert _n_seen(full) == 36 and full["fresh_windows"] == 24
    again = d.draw_band_windows(list(reversed([*_cands(n_series=24), *_seen_cands(80)])),
                                boundary_block_hash=HASH_A, cfg=cfg)
    assert [w["window_id"] for w in again["windows"]] == [w["window_id"] for w in full["windows"]]
    other = d.draw_band_windows([*_cands(n_series=24), *_seen_cands(80)],
                                boundary_block_hash=HASH_B, cfg=cfg)
    assert {w["window_id"] for w in other["windows"]} != {w["window_id"] for w in full["windows"]}


def test_seen_windows_count_toward_the_signed_fresh_share():
    """The signed ``min_fresh_window_share`` is counted over every window that
    is not an embargo window, the seen ones included (the released report
    format), so no forward-only minimum cuts the embargo windows and the
    draw fills the budget (owner 2026-11-30)."""
    d = need(DRAW, "draw_band_windows")
    cfg = band_cfg(min_windows=3, min_clusters=2, min_unseen_window_share=0.2,
                   min_fresh_window_share=0.5)
    fresh = _cands(n_series=6)
    emb = [{**c, "window_id": "e" + c["window_id"], "series_id": "e" + c["series_id"],
            "embargo_window": True} for c in _cands(n_series=30)]
    got = d.draw_band_windows([*fresh, *emb, *_seen_cands(80)],
                              boundary_block_hash=HASH_A, cfg=cfg)
    assert got["fresh_windows"] == 6 and got["embargo_windows"] == 30
    assert _n_seen(got) == 24 and len(got["windows"]) == 60
    # without enough seen windows the signed share still cuts the embargo ones
    few = d.draw_band_windows([*fresh, *emb, *_seen_cands(4)],
                              boundary_block_hash=HASH_A, cfg=cfg)
    assert (few["fresh_windows"], _n_seen(few), few["embargo_windows"]) == (6, 4, 10)


def test_seen_candidates_never_displace_or_repeat_an_unseen_series():
    d = need(DRAW, "draw_band_windows")
    cfg = band_cfg(min_windows=3, min_clusters=2, min_unseen_window_share=0.2)
    unseen = _cands(n_series=12)
    alone = d.draw_band_windows(unseen, boundary_block_hash=HASH_A, cfg=cfg)
    assert _n_seen(alone) == 0
    # seen candidates of the SAME series, overlapping the unseen targets
    same = [{**c, "window_id": c["window_id"] + ":seen", "seen": True, "embargo_window": False}
            for c in unseen]
    got = d.draw_band_windows([*unseen, *same, *_seen_cands(30)],
                              boundary_block_hash=HASH_A, cfg=cfg)
    kept = [w for w in got["windows"] if not w.get("seen")]
    assert [w["window_id"] for w in kept] == [w["window_id"] for w in alone["windows"]], \
        "the unseen part of the draw changed when seen candidates joined"
    assert not any(w["window_id"].endswith(":seen") for w in got["windows"]), \
        "a series judged on an unseen window was drawn again as seen"
    assert _n_seen(got) == 30


def test_without_the_unseen_share_no_seen_window_is_judged():
    """``min_unseen_window_share = 1`` (the default) is the rule as it was."""
    d = need(DRAW, "draw_band_windows")
    cfg = band_cfg(min_windows=3, min_clusters=2)
    assert getattr(cfg, "min_unseen_window_share", None) == 1.0, \
        "[lane_d] min_unseen_window_share is not parsed"
    unseen = _cands(n_series=12)
    alone = d.draw_band_windows(unseen, boundary_block_hash=HASH_A, cfg=cfg)
    got = d.draw_band_windows([*unseen, *_seen_cands(30)], boundary_block_hash=HASH_A, cfg=cfg)
    assert _n_seen(got) == 0
    assert [w["window_id"] for w in got["windows"]] == [w["window_id"] for w in alone["windows"]]


def test_the_unseen_share_is_parsed_and_bounded_and_not_an_overlay_key():
    import pytest

    from cascade.shared.config.lane_d import parse_lane_d
    from cascade.shared.lane_d_horizons import seen_on

    from .helpers import BAND_RAW, ERA, LIVE_ONLY

    def parse(**over):
        return parse_lane_d({**BAND_RAW, **LIVE_ONLY, **over}, era_blocks_at=lambda _b: ERA)

    assert parse().min_unseen_window_share == 1.0 and not seen_on(parse())
    cfg = parse(min_unseen_window_share=0.2)
    assert cfg.min_unseen_window_share == 0.2 and seen_on(cfg)
    for bad in (0.0, -0.1, 1.5):
        with pytest.raises(Exception, match="min_unseen_window_share"):
            parse(min_unseen_window_share=bad)
    from cascade.shared.netconfig_bounds import BOUNDS

    # only the main validator reads it: it is in no signed overlay, so no
    # other validator has to know the key
    assert ("lane_d", "min_unseen_window_share") not in BOUNDS
