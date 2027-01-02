"""W6b + owner 2027-01-02 ("missing-history mask, default off"): with
``history_mask`` (CLI ``--history-mask``) the builder writes ``hmask.npz``,
the runs of every stored history point that was missing before its past-only
fill (the membership cut's and the long-history extension's), bound by its
sha256 in metadata.json. Without it the snapshot is byte for byte as before;
with it ``hist.npz`` / ``tgt.npz`` are the same bytes (only the file saying
which values were filled is added), and a target with a gap is still
refused (``target_gap``). Needs the forge readers (pandas / pyarrow): CI.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from tests.accept.w6b.helpers import (
    AS1,
    CATALOG,
    CTX_A,
    FIVE_MIN,
    LANE_A_CFG,
    T0,
    _write,
    by_id,
    forge_mirror,
    forge_source,
    hourly_ts,
    iso,
    meta,
    mods,
    no_fetch,
    signal,
    tree_sha,
)

pytest.importorskip("pandas")

N_SHORT = 600
N_LONG = 17_000                     # > 16384 + 64: the extension is read too
SHORT_GAPS = [(100, 110), (400, 401)]
LONG_GAPS = [(50, 60), (16_000, 16_003)]
HOLES = "tsforge__holes~holes.c0"
HOLES_LONG = "tsforge__holes_long~holes_long.c0"
CAT = [*CATALOG,
       {"id": "holes", "domain": "retail", "frequency": "PT1H",
        "source_family": "fixture:holes"},
       {"id": "holes_long", "domain": "nature", "frequency": "PT5M",
        "source_family": "fixture:holeslong"}]


def _with_gaps(n: int, gaps, seed: int, period: float) -> np.ndarray:
    v = signal(n, seed, period)
    for a, b in gaps:
        v[a:b] = np.nan
    return v


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    b, sel, fs = mods()
    base = tmp_path_factory.mktemp("w6b_hmask")
    root = forge_mirror(base / "forge", CAT)
    day = "2026-11-19"
    _write(root, "holes", day, {"timestamp": [iso(t) for t in hourly_ts(N_SHORT)],
                                "x": _with_gaps(N_SHORT, SHORT_GAPS, 7, 24.0)})
    _write(root, "holes_long", day, {
        "timestamp": [iso(T0 - FIVE_MIN * (N_LONG - i)) for i in range(N_LONG)],
        "y": _with_gaps(N_LONG, LONG_GAPS, 9, 288.0)})
    log = fs.FirstSeenLog(root / "first_seen")
    log.record(root, now_ts=T0 + 600)
    log.commit(now_ts=AS1)
    _s, selection = sel.build_pool_with_selection(
        [forge_source(root)], base / "pool", CTX_A, LANE_A_CFG, fetch=no_fetch)
    kw = {"forge_dir": root, "selection": selection, "first_seen_dir": root / "first_seen",
          "as_of_ts": AS1}
    off = b.build_pool_d(**kw, out_dir=base / "off")
    on = b.build_pool_d(**kw, out_dir=base / "on",
                        cfg=dataclasses.replace(b.PoolDBuildConfig(), history_mask=True))
    return {"b": b, "root": root, "selection": selection, "off": base / "off",
            "on": base / "on", "s_off": off, "s_on": on, "kw": kw}


def test_off_writes_no_mask_and_on_adds_only_the_mask(built):
    b = built["b"]
    off, on = tree_sha(built["off"]), tree_sha(built["on"])
    assert sorted(off) == ["hist.npz", "metadata.json", "tgt.npz"]
    assert sorted(on) == ["hist.npz", "hmask.npz", "metadata.json", "tgt.npz"]
    assert on["hist.npz"] == off["hist.npz"] and on["tgt.npz"] == off["tgt.npz"]
    m_off, m_on = meta(built["off"]), meta(built["on"])
    rec = m_on.pop("history_mask")
    assert m_on == m_off
    assert rec["file"] == b.HMASK_FILE and rec["encoding"] == b.HMASK_ENCODING
    assert b.validate_pool_d(built["on"]) == []
    assert built["s_on"].sha256 != built["s_off"].sha256        # metadata binds the file


def test_runs_are_the_raw_missing_points(built):
    b = built["b"]
    ids = by_id(meta(built["on"]))
    assert HOLES in ids and HOLES_LONG in ids
    with np.load(built["on"] / "hmask.npz") as hm, np.load(built["on"] / "hist.npz") as hist:
        assert set(hm.files) == {HOLES, HOLES_LONG}
        for sid, n_raw, gaps in ((HOLES, N_SHORT, SHORT_GAPS), (HOLES_LONG, N_LONG, LONG_GAPS)):
            n = int(ids[sid]["history_len"])
            assert hist[sid].shape == (n,) and np.isfinite(hist[sid]).all()
            raw_missing = np.zeros(n_raw, dtype=bool)
            for a, c in gaps:
                raw_missing[a:c] = True
            # the stored history is the raw series' tail before its 64 targets
            want = raw_missing[:n_raw - 64][-n:]
            assert (b.history_missing(hm[sid], n) == want).all(), sid
            assert want.any()


def test_rebuild_is_byte_identical_and_jobs_invariant(built, tmp_path):
    b = built["b"]
    cfg = dataclasses.replace(b.PoolDBuildConfig(), history_mask=True)
    b.build_pool_d(**built["kw"], out_dir=tmp_path / "again", cfg=cfg, jobs=2)
    assert tree_sha(tmp_path / "again") == tree_sha(built["on"])


def test_target_gap_still_refused(built):
    refused = dict(map(tuple, meta(built["on"])["refused"]))
    assert refused["tsforge__gappy~gappy.c0"] == "target_gap"


def test_loader_side_map(built):
    from cascade.validator.lane_d import HISTORY_MISSING_KEY, load_pool

    plain = load_pool(built["on"], 64)
    assert HISTORY_MISSING_KEY not in plain
    masked = load_pool(built["on"], 64, history_mask=True)
    side = masked[HISTORY_MISSING_KEY]
    assert {wid.split(":")[0] for wid in side} == {HOLES, HOLES_LONG}
    for w in masked["windows"]:
        if w["window_id"] in side:
            assert side[w["window_id"]].shape == np.shape(w["history"])


def test_cli_flag(built, tmp_path):
    b = built["b"]
    from cascade.pool import builder

    lane_a = tmp_path / "lane_a"
    builder.build_pool([forge_source(built["root"])], lane_a, CTX_A, LANE_A_CFG, fetch=no_fetch)
    common = ["--forge-dir", str(built["root"]),
              "--first-seen-dir", str(built["root"] / "first_seen"),
              "--lane-a-pool", str(lane_a), "--as-of-ts", str(AS1),
              "--lane-a-selection", "replay"]
    assert b.main([*common, "--out", str(tmp_path / "c_off")]) == 0
    assert b.main([*common, "--out", str(tmp_path / "c_on"), "--history-mask"]) == 0
    assert not (tmp_path / "c_off" / "hmask.npz").exists()
    assert (tmp_path / "c_on" / "hmask.npz").exists()
    assert json.loads((tmp_path / "c_on" / "metadata.json").read_text())["history_mask"]
