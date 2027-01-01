"""W6b: the pool_d build in worker processes (`--jobs`, 2026-11-29).

One build of the live pool walked ~2,600 feeds on one core of a 14-core
builder and filled most of the 3 h slot. `jobs` > 1 builds whole feeds in
forked workers and merges the results in sorted feed order, so the snapshot
is byte-identical for every `jobs`; a worker's typed error is the build's
error and a dead worker fails the build before anything is written.
"""

from __future__ import annotations

import os

import pytest

from .helpers import (
    AS1,
    AS2,
    CTX_A,
    LANE_A_AS_OF,
    LANE_A_CFG,
    T0,
    build_world,
    forge_mirror,
    forge_source,
    meta,
    mods,
    no_fetch,
    tree_sha,
)
from .test_w6b_pool_d import _cli, _lane_a_snapshot

CORRUPT = b"PAR1" + b"\x00" * 64          # parquet magic, no footer


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("w6b_par"))


def _workers(b) -> None:
    """The build has a per-feed worker step: without it there is no `jobs`."""
    assert hasattr(b, "_build_feed"), "the pool_d build has no per-feed worker step (no --jobs)"


def _build(world, out, *, jobs, as_of=AS1, **kw):
    b, _sel, _fs = mods()
    _workers(b)
    return b.build_pool_d(forge_dir=world["root"], selection=world["selection"],
                          first_seen_dir=world["root"] / "first_seen", as_of_ts=as_of,
                          out_dir=out, jobs=jobs, **kw)


def _feeds(world) -> list[str]:
    return sorted({s.feed for s in world["selection"].series})


@pytest.mark.parametrize("jobs", [2, 3, 64])
def test_snapshot_bytes_do_not_depend_on_jobs(world, tmp_path, jobs):
    """`jobs` above the feed count is capped; every value gives the serial
    bytes, for a first snapshot and for one with a prior snapshot."""
    s1 = _build(world, tmp_path / "d1", jobs=jobs)
    assert tree_sha(tmp_path / "d1") == tree_sha(world["d1"])
    assert (s1.sha256, s1.n_series, s1.n_feeds, s1.refused) == (
        world["s1"].sha256, world["s1"].n_series, world["s1"].n_feeds, world["s1"].refused)
    s2 = _build(world, tmp_path / "d2", jobs=jobs, as_of=AS2, prior_dirs=[world["d1"]])
    assert tree_sha(tmp_path / "d2") == tree_sha(world["d2"])
    assert s2.sha256 == world["s2"].sha256
    assert meta(tmp_path / "d2")["first_seen_roots"] == meta(world["d2"])["first_seen_roots"]


def test_band_clocks_do_not_depend_on_jobs(world, tmp_path):
    """The shipped [lane_d] band rule adds `clk.npz`; it is merged the same."""
    from cascade.shared.config import load_chain_config

    b, _sel, _fs = mods()
    cfg = b.PoolDBuildConfig.from_lane_d(load_chain_config().lane_d)
    assert cfg.horizon_bands
    _build(world, tmp_path / "serial", jobs=1, as_of=AS2, prior_dirs=[world["d1"]], cfg=cfg)
    _build(world, tmp_path / "par", jobs=3, as_of=AS2, prior_dirs=[world["d1"]], cfg=cfg)
    got = tree_sha(tmp_path / "par")
    assert "clk.npz" in got and got == tree_sha(tmp_path / "serial")


def test_unreadable_and_quarantined_partitions_merge_the_same(tmp_path, capfd):
    """A quarantined partition and one that went unreadable after the record
    step: the workers report them (on the real stderr, so `capfd`: a forked
    worker's writes never reach a `capsys` buffer) and the metadata lists
    them as serial does."""
    b, sel, fs = mods()
    _workers(b)
    root = forge_mirror(tmp_path / "forge")
    (root / "data" / "air_temp" / "2026-11-20.parquet").write_bytes(CORRUPT)
    log = fs.FirstSeenLog(root / "first_seen")
    log.record(root, now_ts=T0 + 600)
    log.commit(now_ts=AS1)
    _summary, selection = sel.build_pool_with_selection(
        [forge_source(root)], tmp_path / "pool", CTX_A, LANE_A_CFG, fetch=no_fetch)
    (root / "data" / "fx_fwd" / f"{LANE_A_AS_OF.isoformat()}.parquet").write_bytes(CORRUPT)
    kw = dict(forge_dir=root, selection=selection, first_seen_dir=root / "first_seen",
              as_of_ts=AS1)
    s = b.build_pool_d(out_dir=tmp_path / "serial", jobs=1, **kw)
    assert "skipping unreadable partition data/fx_fwd/" in capfd.readouterr().err
    p = b.build_pool_d(out_dir=tmp_path / "par", jobs=3, **kw)
    assert "skipping unreadable partition data/fx_fwd/" in capfd.readouterr().err
    assert tree_sha(tmp_path / "par") == tree_sha(tmp_path / "serial")
    m = meta(tmp_path / "par")
    assert m["quarantine"] and [u[0] for u in m["unreadable_partitions"]] == ["fx_fwd"]
    assert (p.sha256, p.unreadable, p.quarantine, p.refused) == (
        s.sha256, s.unreadable, s.quarantine, s.refused)


def test_feeds_are_built_in_worker_processes(world, tmp_path, monkeypatch):
    b, _sel, _fs = mods()
    real = b._build_feed
    pids = tmp_path / "pids"
    pids.mkdir()

    def traced(shared, feed):
        (pids / feed).write_text(str(os.getpid()))
        return real(shared, feed)

    monkeypatch.setattr(b, "_build_feed", traced)
    _build(world, tmp_path / "serial", jobs=1)
    assert sorted(p.name for p in pids.iterdir()) == _feeds(world)
    assert {p.read_text() for p in pids.iterdir()} == {str(os.getpid())}
    _build(world, tmp_path / "par", jobs=2)
    seen = {p.read_text() for p in pids.iterdir()}
    assert str(os.getpid()) not in seen and 1 <= len(seen) <= 2
    assert tree_sha(tmp_path / "par") == tree_sha(tmp_path / "serial")


@pytest.mark.parametrize("jobs", [1, 2])
def test_a_feed_error_is_the_build_error(world, tmp_path, monkeypatch, jobs):
    """The same typed error as the serial build, and nothing is written."""
    b, _sel, _fs = mods()
    real, bad = b._build_feed, _feeds(world)[1]

    def boom(shared, feed):
        if feed == bad:
            raise ValueError(f"log_corrupt: {feed}")
        return real(shared, feed)

    monkeypatch.setattr(b, "_build_feed", boom)
    with pytest.raises(ValueError, match=f"log_corrupt: {bad}"):
        _build(world, tmp_path / "out", jobs=jobs)
    assert not (tmp_path / "out").exists() and b._SHARED is None


def test_a_dead_worker_fails_the_build_closed(world, tmp_path, monkeypatch):
    """An OOM-killed worker: `feed_worker_died` (the CLI's exit 2), nothing
    written, and the next build in the same process still works."""
    b, _sel, _fs = mods()
    real, bad = b._build_feed, _feeds(world)[-1]

    def die(shared, feed):
        if feed == bad:
            os._exit(9)
        return real(shared, feed)

    monkeypatch.setattr(b, "_build_feed", die)
    with pytest.raises(OSError, match="feed_worker_died"):
        _build(world, tmp_path / "out", jobs=2)
    assert not (tmp_path / "out").exists() and b._SHARED is None
    monkeypatch.setattr(b, "_build_feed", real)
    _build(world, tmp_path / "out", jobs=2)
    assert tree_sha(tmp_path / "out") == tree_sha(world["d1"])


def test_cli_jobs(world, tmp_path, capsys):
    """`--jobs 3` writes the bytes of the default (1); 0 is refused."""
    b, _sel, _fs = mods()
    _workers(b)
    lane_a = _lane_a_snapshot(world, tmp_path)
    rc, _ev = _cli(world, tmp_path, lane_a)
    assert rc == 0
    capsys.readouterr()
    args = ["--forge-dir", str(world["root"]),
            "--first-seen-dir", str(world["root"] / "first_seen"),
            "--lane-a-pool", str(lane_a), "--out", str(tmp_path / "cli3"),
            "--as-of-ts", str(AS2), "--prior-dir", str(world["d1"]),
            "--max-panel-series-per-feed", "5", "--lane-a-selection", "replay"]
    assert b.main([*args, "--jobs", "3"]) == 0
    assert "(jobs=3)" in capsys.readouterr().err
    assert tree_sha(tmp_path / "cli3") == tree_sha(tmp_path / "cli")
    with pytest.raises(SystemExit) as e:
        b.main([*args, "--jobs", "0"])
    assert e.value.code == 2
