"""Long history in the lane D private pool (W6-S8; plan §1.7 as amended
2026-11-29), through the real builder on a small forge mirror.

A 131072 build holds the same series as a 16384 build of the same mirror, with
the same refusals, the same targets and target clocks and byte-identical
newest 16384 history values; only the history in front of them is longer. An
old dead stretch shortens the extension and never drops the series, and under
horizon bands the builder keeps the slack that lets the window at the region's
earliest cut reach ``history_length``. The 16384 builds here are the same
builder at ``history_length = 16384``: without bands that is byte for byte
what the builder stored before W6-S8; with bands it also keeps the slack.

The numpy-only contract tests are ``tests/accept/w6_s8/``; this file needs
pandas / pyarrow (the forge mirror is parquet).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("yaml")

from cascade.pool import first_seen as fs  # noqa: E402

T0 = 1_795_132_800            # 2026-11-20 00:00 UTC, a 3 h period boundary
P = fs.PERIOD_SECONDS
HOUR = 3600
AS_OF = T0 + P
H = 64
OLD = 16_384
BANDS = ("short", "medium", "long")
REGION = 736                  # the hourly long band: the stored target region
SLACK = REGION - H
BAND_LENGTH = 32_768          # a band build short enough for the fixture to fill
# feed -> hourly points on the mirror
FEEDS = {"long": 40_000, "holes": 40_000, "recent_gaps": 20_000, "small": 3_000}
HOLE = slice(8_000, 16_000)   # an old dead stretch, in front of the newest 16448
HOLES_EXTENSION = 40_000 - (OLD + H) - HOLE.stop     # the clean points after it


def _values(feed: str) -> np.ndarray:
    n = FEEDS[feed]
    rng = np.random.default_rng(sum(map(ord, feed)))
    v = 40.0 + 6.0 * np.sin(2 * np.pi * np.arange(n) / 24.0) + rng.normal(0, 0.5, n)
    if feed == "holes":
        v[HOLE] = np.nan
    if feed == "recent_gaps":
        v[-12_000:-7_000] = np.nan           # 5000 of the newest 16384 history points
    return v


def _forge(root: Path) -> Path:
    import pandas as pd
    import yaml

    catalog = [{"id": f, "domain": "energy", "frequency": "PT1H", "source_family": f"fx:{f}"}
               for f in FEEDS]
    root.mkdir(parents=True, exist_ok=True)
    (root / "sources.yaml").write_text(yaml.safe_dump(catalog), encoding="utf-8")
    for feed, n in FEEDS.items():
        d = root / "data" / feed
        d.mkdir(parents=True, exist_ok=True)
        stamps = [dt.datetime.fromtimestamp(T0 - HOUR * (n - i), tz=dt.UTC).isoformat()
                  for i in range(n)]
        pd.DataFrame({"timestamp": stamps, "v": _values(feed)}).to_parquet(
            d / "2026-11-19.parquet")
    return root


def _selection(b):
    from cascade.pool.pool_d_select import PoolDSelection, SelectedSeries, pool_d_series_id

    series = []
    for feed in FEEDS:
        key = (f"tsforge:{feed}", b._series_base(feed, {}), 0)
        series.append(SelectedSeries(key=key, pool_series_id=f"p-{key[1]}",
                                     pool_d_series_id=pool_d_series_id(key), feed=feed,
                                     cluster=f"fx:{feed}", channel=0, n_channels=1,
                                     freq="H", domain="x"))
    return PoolDSelection(series=tuple(series), refused=())


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """One mirror, four builds: 131072 and 16384 without bands, 32768 and
    16384 with bands."""
    from cascade.pool import pool_d_build as b

    base = tmp_path_factory.mktemp("long_history")
    root = _forge(base / "forge")
    log = fs.FirstSeenLog(root / "first_seen")
    log.record(root, now_ts=T0 + 600)
    log.commit(now_ts=AS_OF)
    selection = _selection(b)
    cfgs = {"new": b.PoolDBuildConfig(),
            "old": b.PoolDBuildConfig(history_length=OLD),
            "band_new": b.PoolDBuildConfig(history_length=BAND_LENGTH, horizon_bands=BANDS),
            "band_old": b.PoolDBuildConfig(history_length=OLD, horizon_bands=BANDS)}
    out = {"b": b, "ids": {s.feed: s.pool_d_series_id for s in selection.series}}
    for name, cfg in cfgs.items():
        out[name] = base / name
        out[name + "_summary"] = b.build_pool_d(
            forge_dir=root, selection=selection, first_seen_dir=root / "first_seen",
            as_of_ts=AS_OF, out_dir=out[name], cfg=cfg)
    return out


def _meta(d: Path) -> dict:
    return json.loads((d / "metadata.json").read_text(encoding="utf-8"))


def _hist(d: Path) -> dict[str, np.ndarray]:
    with np.load(d / "hist.npz") as z:
        return {k: np.array(z[k]) for k in z.files}


def _without_lengths(meta: dict) -> dict:
    """The metadata minus the two things a longer history may change."""
    out = {k: v for k, v in meta.items() if k not in ("history_length", "clocks")}
    out["series"] = [{k: v for k, v in s.items() if k != "history_len"} for s in meta["series"]]
    return out


@pytest.mark.parametrize("pair", [("new", "old"), ("band_new", "band_old")])
def test_membership_targets_and_newest_16384_match_the_16384_build(world, pair):
    b, ids = world["b"], world["ids"]
    new, old = world[pair[0]], world[pair[1]]
    assert world[pair[0] + "_summary"].refused == world[pair[1] + "_summary"].refused
    assert world[pair[0] + "_summary"].refused == {ids["recent_gaps"]: "too_much_missing"}
    m_new, m_old = _meta(new), _meta(old)
    assert m_old["history_length"] == OLD
    assert m_new["history_length"] == (b.HISTORY_LENGTH if pair[0] == "new" else BAND_LENGTH)
    assert b.HISTORY_LENGTH == 131_072
    assert {s["series_id"] for s in m_new["series"]} == {ids[f] for f in
                                                         ("long", "holes", "small")}
    # same series, targets, target clocks, frontier, feeds, refusals and roots
    assert _without_lengths(m_new) == _without_lengths(m_old)
    assert (new / "tgt.npz").read_bytes() == (old / "tgt.npz").read_bytes()
    if pair[0] == "band_new":
        assert (new / "clk.npz").read_bytes() == (old / "clk.npz").read_bytes()
        assert m_new["clocks"] == m_old["clocks"]
    h_new, h_old = _hist(new), _hist(old)
    assert set(h_new) == set(h_old)
    slack = SLACK if pair[0] == "band_new" else 0
    for sid, kept in h_old.items():
        assert kept.size <= OLD + slack and h_new[sid].dtype == np.float32
        assert h_new[sid][-kept.size:].tobytes() == kept.tobytes(), sid
    assert b.validate_pool_d(new) == []


def test_history_reaches_as_far_back_as_the_series_allows(world):
    ids, m = world["ids"], {s["series_id"]: s for s in _meta(world["new"])["series"]}
    hist = _hist(world["new"])
    # every older point of a clean series (it has fewer than 131072)
    long = _values("long")
    assert m[ids["long"]]["history_len"] == FEEDS["long"] - H
    np.testing.assert_array_equal(hist[ids["long"]], long[:-H].astype(np.float32))
    # the dead stretch ends the extension; the series stays
    holes = _values("holes")
    assert m[ids["holes"]]["history_len"] == OLD + HOLES_EXTENSION
    np.testing.assert_array_equal(hist[ids["holes"]],
                                  holes[HOLE.stop:-H].astype(np.float32))
    # a short series keeps what it has
    assert m[ids["small"]]["history_len"] == FEEDS["small"] - H
    for sid, s in m.items():
        assert hist[sid].shape == (s["history_len"],) and np.isfinite(hist[sid]).all()


def test_band_build_keeps_the_slack_for_the_earliest_cut(world):
    """Stored history = history_length + (region - horizon), so the short,
    medium and long windows of one series all receive ``history_length``
    points (and those of the 16384 band build all receive 16384)."""
    from cascade.validator.lane_d import load_pool

    b, ids = world["b"], world["ids"]
    m_new = {s["series_id"]: s for s in _meta(world["band_new"])["series"]}
    m_old = {s["series_id"]: s for s in _meta(world["band_old"])["series"]}
    assert m_new[ids["long"]]["target_points"] == REGION
    assert m_new[ids["long"]]["history_len"] == BAND_LENGTH + SLACK
    assert m_old[ids["long"]]["history_len"] == OLD + SLACK
    assert m_new[ids["holes"]]["history_len"] == OLD + HOLES_EXTENSION
    new = load_pool(world["band_new"], H, BANDS, max_horizon=2048, slots=1)
    old = load_pool(world["band_old"], H, BANDS, max_horizon=2048, slots=1)
    assert new["sha256"] == b.snapshot_sha256(world["band_new"])
    assert [w["window_id"] for w in new["windows"]] == [w["window_id"] for w in old["windows"]]
    got = {(w["window_id"].split(":")[0], w["band"]): w["history"].shape[-1]
           for w in new["windows"]}
    assert {got[ids["long"], band] for band in BANDS} == {BAND_LENGTH}
    assert {w["history"].shape[-1] for w in old["windows"]
            if w["window_id"].startswith(ids["long"] + ":")} == {OLD}
    assert got[ids["holes"], "short"] == OLD + HOLES_EXTENSION
    assert got[ids["holes"], "long"] == OLD + HOLES_EXTENSION - SLACK
    for wn, wo in zip(new["windows"], old["windows"], strict=True):
        np.testing.assert_array_equal(wn["target"], wo["target"])
        n = wo["history"].shape[-1]
        np.testing.assert_array_equal(wn["history"][..., -n:], wo["history"])


def test_readiness_counts_come_from_the_built_pool(world):
    b, ids = world["b"], world["ids"]
    meta = _meta(world["band_new"])
    doc = b.readiness_doc(meta, [4096, 131_072, 16_384, 32_768])
    assert doc == {"schema": "laned_readiness/1", "rungs": [
        {"context": 4096, "series": 2, "sources": 2},       # long, holes (small: 2936 - 672)
        {"context": 16_384, "series": 2, "sources": 2},
        {"context": 32_768, "series": 1, "sources": 1},     # long only
        {"context": 131_072, "series": 0, "sources": 0},
    ]}
    assert ids["small"] in {s["series_id"] for s in meta["series"]}
