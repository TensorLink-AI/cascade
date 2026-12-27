"""Lane B v2 Track A: the public half from the benchmark suites (owner
2026-12-23, ``[lane_b_arch] public_suites``; cascade.laneb_arch.bench_public).

Torch-free. The draw / keep / window tests run on any box; the reader tests
write small GIFT-Eval-style Arrow folders and a fev parquet task and need
pyarrow (skipped where it is not installed; CI's full suite has it)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.laneb_arch import bench_public as BP
from cascade.laneb_arch.config import ArchConfig, load_arch_config
from cascade.validator.lane_d_public import PUBLIC_MIN_HISTORY

BH = "0x" + "cd" * 32


def _cfg():
    from tests.accept.w_hz import helpers as hz

    return hz.band_cfg()


def _index():
    def rows(ds, n, length, ch, freq):
        return [{"dataset": ds, "row": i, "length": length + 7 * i, "n_channels": ch,
                 "freq": freq} for i in range(n)]

    return {"gift": rows("electricity/H", 40, 3000, 1, "H") + rows("m4_daily/D", 30, 1500, 1, "D")
            + rows("solar/10T", 2, 9000, 1, "10T"),
            "boom": rows("ds-1-10S", 25, 6000, 3, "10S") + rows("ds-2-30T", 25, 5000, 1, "30T"),
            "time": rows("SG_PM25/H", 40, 2500, 2, "H"),
            "fev": rows("ETT_15T", 30, 5000, 1, "15T") + rows("hospital", 5, 90, 1, "M")}


def _series(suite, dataset, row, length, ch):
    t = np.arange(length, dtype=np.float64)
    k = len(dataset) + int(row) + 1
    return np.stack([10 + c + np.sin(t / (5 + k + c)) for c in range(ch)])


def _reader(index):
    def read(suite, dataset, rows):
        meta = {(s["dataset"], s["row"]): s for s in index[suite]}
        return {r: _series(suite, dataset, r, meta[(dataset, r)]["length"],
                           meta[(dataset, r)]["n_channels"]) for r in rows}
    return read


def _windows(index=None, bh=BH, n_keep=80, suites=("gift", "boom", "time", "fev"), read=None):
    index = index or _index()
    return BP.bench_windows(index, read or _reader(index), block_hash=bh, suites=suites,
                            n_keep=n_keep, lane_d_cfg=_cfg(), max_channels=32)


# ── the draw ────────────────────────────────────────────────────────────────


def test_suite_shares_split_equally():
    assert BP.suite_shares(["time", "gift", "boom", "fev"], 600) == \
        {"boom": 150, "fev": 150, "gift": 150, "time": 150}
    assert BP.suite_shares(["gift", "boom", "time"], 10) == {"boom": 4, "gift": 3, "time": 3}
    with pytest.raises(ValueError):
        BP.suite_shares([], 10)


def test_draw_is_deterministic_balanced_and_rotates_with_the_block_hash():
    idx = _index()
    cfg = _cfg()
    shares = BP.suite_shares(list(idx), 40)
    kw = dict(shares=shares, horizon=int(cfg.horizon), bands=tuple(cfg.horizon_bands),
              max_horizon=int(cfg.max_horizon))
    a = BP.draw_bench(idx, block_hash=BH, **kw)
    assert a == BP.draw_bench(idx, block_hash=BH, **kw)
    per = {s: sum(1 for w in a if w["suite"] == s) for s in idx}
    assert per == {s: BP.OVERSAMPLE * shares[s] for s in idx}      # oversampled per suite
    # balanced inside a suite: every dataset of gift is drawn
    assert {w["dataset"] for w in a if w["suite"] == "gift"} == \
        {"electricity/H", "m4_daily/D", "solar/10T"}
    for w in a:
        assert PUBLIC_MIN_HISTORY <= w["cut"] <= w["length"] - w["h"]
        assert w["band"] in ("short", "medium", "long")
        assert w["window_id"] == f"{w['suite']}:{w['series_id']}:{w['cut']}:h{w['h']}"
    assert len({w["series_id"] + w["suite"] for w in a}) == len(a)  # one window per series
    assert len({w["h"] for w in a}) > 1                               # per-window GIFT bands
    b = BP.draw_bench(idx, block_hash="0x" + "ee" * 32, **kw)
    assert [w["window_id"] for w in b] != [w["window_id"] for w in a]


def test_bands_off_is_lane_d_s_fixed_horizon():
    idx = _index()
    a = BP.draw_bench(idx, block_hash=BH, shares=BP.suite_shares(list(idx), 20), horizon=64)
    assert {w["h"] for w in a} == {64} and not any("band" in w for w in a)


def test_bench_windows_keep_n_keep_balanced_by_lane_d_s_window_rule():
    a = _windows()
    assert len(a) == 80 and a == sorted(a, key=lambda w: w["window_id"])
    assert {s: sum(1 for w in a if w["source"] == s) for s in ("boom", "fev", "gift", "time")} \
        == {"boom": 20, "fev": 20, "gift": 20, "time": 20}
    assert any(np.ndim(w["history"]) == 2 for w in a)         # multichannel BOOM / TIME
    for w in a:
        assert np.shape(w["target"])[-1] == w["h"] and w["band"]
        assert w["pool_series_id"] == f"{w['source']}:{w['series_id']}"
        assert w["family"] == w["series_id"].split("#", 1)[0]   # cluster = suite|dataset
        assert w["seasonal_period"] >= 1
        assert {"window_id", "source", "series_id", "family", "freq", "history", "target",
                "channels", "seasonal_period", "h", "pool_series_id"} <= set(w)
    b = _windows(bh="0x" + "ee" * 32)
    assert [w["window_id"] for w in b] != [w["window_id"] for w in a]


def test_a_suite_short_of_its_share_is_filled_from_the_others():
    idx = _index()
    base = _reader(idx)

    def read(suite, dataset, rows):
        got = base(suite, dataset, rows)
        if suite == "fev":            # every fev target missing: lane D drops them all
            got = {r: np.full_like(v, np.nan) for r, v in got.items()}
        return got

    a = _windows(idx, read=read)
    assert len(a) == 80 and not any(w["source"] == "fev" for w in a)


def test_the_job_draw_takes_the_whole_public_half():
    """service.run_job draws ``public_windows`` from the candidates with
    per_source_cap 1.0 and one window per series: the bench candidates hold
    exactly that many distinct series, so the job judges all of them."""
    from cascade.laneb_arch.windows import draw

    a = _windows()
    got = draw(a, 80, seed=7, per_source_cap=1.0, taken=set())
    assert sorted(w["window_id"] for w in got) == [w["window_id"] for w in a]


# ── the config knob ─────────────────────────────────────────────────────────


def test_public_suites_round_trip_through_the_loader(tmp_path):
    p = tmp_path / "laneb_arch.toml"
    p.write_text('[lane_b_arch]\npublic_suites = ["gift", "boom", "time", "fev"]\n'
                 'public_bench_root = "/workspace/bench"\n')
    c = load_arch_config(p)
    assert c.public_suites == ("gift", "boom", "time", "fev")
    assert c.public_bench_root == "/workspace/bench"
    d = load_arch_config(tmp_path / "absent.toml")
    assert d.public_suites == () and d.public_bench_root == BP.DEFAULT_BENCH_ROOT
    for bad, why in (('public_suites = ["gift", "rmisc"]', "unknown suites"),
                     ('public_suites = ["gift", "gift"]', "twice"),
                     ('public_suites = "gift"', "list of suite names"),
                     ('public_bench_root = "data/bench"', "absolute"),
                     ('public_bench_root = "/data/../etc"', "absolute")):
        p.write_text(f"[lane_b_arch]\n{bad}\n")
        with pytest.raises(ValueError, match=why):
            load_arch_config(p)


def test_dispatcher_asks_the_eval_host_for_the_bench_draw():
    from cascade.laneb_arch.dispatch import Dispatcher

    cfg = _cfg()
    p = SimpleNamespace(lane_d_cfg=cfg, block_hash=BH, pin={"snapshot": "pool_d-x",
                                                            "sha256": "f" * 64},
                        extra={"max_channels": 32})
    jobs = [{"key": "k1", "entry_digest": "e" * 64}]
    fake = SimpleNamespace(cfg=SimpleNamespace(public_indexes={"rmisc": "/x"}),
                           rt=SimpleNamespace(cfg=ArchConfig(public_suites=("time", "gift"))))
    req = Dispatcher.host_request(fake, p, jobs)
    assert req["public"] == {"suites": ["gift", "time"], "root": "/data/bench",
                             "n_keep": ArchConfig().public_windows}
    # a defence-only boundary needs no public half
    assert Dispatcher.host_request(fake, p, [{"key": "d", "defence": True}])["public"] is None


# ── the reader (pyarrow) ────────────────────────────────────────────────────


def _hf_dataset(d: Path, targets, freq):
    pa = pytest.importorskip("pyarrow")
    d.mkdir(parents=True, exist_ok=True)
    nested = np.ndim(targets[0]) == 2
    ttype = pa.list_(pa.list_(pa.float32())) if nested else pa.list_(pa.float32())
    vals = [[list(map(float, c)) for c in t] if nested else list(map(float, t)) for t in targets]
    tab = pa.table({"item_id": [f"i{k}" for k in range(len(targets))],
                    "start": ["2020-01-01"] * len(targets),
                    "freq": [freq] * len(targets),
                    "target": pa.array(vals, type=ttype)})
    with pa.OSFile(str(d / "data-00000-of-00001.arrow"), "wb") as f, \
            pa.ipc.new_stream(f, tab.schema) as w:
        w.write_table(tab)
    (d / "dataset_info.json").write_text("{}")
    (d / "state.json").write_text("{}")


def _bench_root(tmp_path):
    pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("yaml")
    import pyarrow as pa

    root = tmp_path / "bench"
    rng = np.random.default_rng(0)
    t = np.arange(3000)
    _hf_dataset(root / "gift-eval" / "electricity" / "H",
                [10 + np.sin(t / (5 + k)) for k in range(12)], "H")
    _hf_dataset(root / "gift-eval" / "m4_daily",
                [5 + np.cos(np.arange(900 + 10 * k) / 7) for k in range(12)], "D")
    _hf_dataset(root / "boom" / "ds-1-10S",
                [np.stack([3 + np.sin(t / (3 + c + k)) for c in range(3)]) for k in range(12)],
                "10S")
    _hf_dataset(root / "time" / "SG_PM25" / "H",
                [20 + rng.normal(size=2500) for _ in range(12)], "H")
    for s, rev in (("gift-eval", "a" * 40), ("boom", "b" * 40), ("time", "c" * 40)):
        (root / s / "_cascade_revision.json").write_text(
            json.dumps({"repo": s, "revision": rev, "patterns": None}))
    fev = root / "fev"
    (fev / "fev_datasets" / "ETT" / "15T").mkdir(parents=True)
    pf = fev / "fev_datasets" / "ETT" / "15T" / "train-00000-of-00001.parquet"
    ts = (np.datetime64("2020-01-01T00:00:00") + np.arange(4000) * np.timedelta64(15, "m"))
    pq.write_table(pa.table({
        "id": [f"s{k}" for k in range(12)],
        "timestamp": [ts.astype("datetime64[s]").tolist() for _ in range(12)],
        "OT": [list(map(float, 1 + np.sin(np.arange(4000) / (9 + k)))) for k in range(12)],
        "HUFL": [list(map(float, 2 + np.cos(np.arange(4000) / (4 + k)))) for k in range(12)]}),
        pf)
    sha = hashlib.sha256(pf.read_bytes()).hexdigest()
    (fev / "manifest.json").write_text(json.dumps({"datasets": [
        {"path": "/data/bench/fev/fev_datasets/ETT/15T/train-00000-of-00001.parquet",
         "sha256": sha}]}))
    (fev / "tasks.yaml").write_text(
        "tasks:\n"
        "- dataset_path: /data/bench/fev/fev_datasets/ETT/15T/train-00000-of-00001.parquet\n"
        "  horizon: 96\n  target: OT\n  task_name: ETT_15T\n"
        "- dataset_path: /data/bench/fev/fev_datasets/ETT/15T/train-00000-of-00001.parquet\n"
        "  horizon: 192\n  target: OT\n  task_name: ETT_15T_long\n"
        "- dataset_path: /data/bench/fev/fev_datasets/ETT/15T/train-00000-of-00001.parquet\n"
        "  horizon: 96\n  target: [OT, HUFL]\n  task_name: ETT_15T_multi\n")
    return root


def test_scan_and_read_the_suite_files(tmp_path):
    root = _bench_root(tmp_path)
    g = BP.scan_suite(root, "gift")
    assert [s["dataset"] for s in g][:1] == ["electricity/H"] and len(g) == 24
    assert {(s["length"], s["n_channels"], s["freq"]) for s in g
            if s["dataset"] == "electricity/H"} == {(3000, 1, "H")}
    assert [s["length"] for s in g if s["dataset"] == "m4_daily"] == \
        [900 + 10 * k for k in range(12)]
    b = BP.scan_suite(root, "boom")
    assert {(s["length"], s["n_channels"]) for s in b} == {(3000, 3)}
    f = BP.scan_suite(root, "fev")
    assert sorted({s["dataset"] for s in f}) == ["ETT_15T", "ETT_15T_multi"]  # dup task folded
    assert {(s["length"], s["freq"]) for s in f} == {(4000, "15T")}
    assert {s["n_channels"] for s in f if s["dataset"] == "ETT_15T_multi"} == {2}
    got = BP.read_rows(root, "boom", "ds-1-10S", [3])
    t = np.arange(3000)
    assert got[3].shape == (3, 3000)
    assert np.allclose(got[3][1], (3 + np.sin(t / (3 + 1 + 3))).astype(np.float32))
    m = BP.read_rows(root, "fev", "ETT_15T_multi", [2])[2]
    assert m.shape == (2, 4000) and np.allclose(m[0], 1 + np.sin(np.arange(4000) / 11))
    with pytest.raises(ValueError, match="out of range"):
        BP.read_rows(root, "gift", "m4_daily", [99])


def test_public_windows_from_suites_end_to_end(tmp_path):
    root = _bench_root(tmp_path)
    ws, revs = BP.public_windows_from_suites(root, ["gift", "boom", "time", "fev"],
                                             block_hash=BH, lane_d_cfg=_cfg(), max_channels=32,
                                             n_keep=24)
    pick = BP.drawn_suite(BH, ["gift", "boom", "time", "fev"])
    assert len(ws) == 24 and {w["source"] for w in ws} == {pick}
    assert set(revs) == {pick}
    assert (revs[pick] == "a" * 40) if pick != "fev" else (len(revs[pick]) == 64)
    for w in ws:
        assert np.shape(w["target"])[-1] == w["h"]
    from cascade.laneb_arch.windows import public_candidates

    again = public_candidates({}, block_hash=BH, lane_d_cfg=_cfg(), max_channels=32, n_keep=24,
                              suites=["fev", "time", "boom", "gift"], bench_root=root)
    assert [w["window_id"] for w in again] == [w["window_id"] for w in ws]


def test_missing_or_tampered_bench_data_refuses(tmp_path):
    root = _bench_root(tmp_path)
    assert set(BP.suite_revisions(root, ["gift", "fev"])) == {"gift", "fev"}
    with pytest.raises(ValueError, match="unknown"):
        BP.suite_revisions(root, ["rmisc"])
    (root / "time" / "_cascade_revision.json").write_text(
        json.dumps({"repo": "t", "revision": "partial-x", "patterns": None}))
    with pytest.raises(ValueError, match="'time'"):
        BP.suite_revisions(root, ["time"])
    pf = next((root / "fev").rglob("*.parquet"))
    pf.write_bytes(pf.read_bytes() + b"x")
    with pytest.raises(ValueError, match="'fev'"):
        BP.suite_revisions(root, ["fev"])
    with pytest.raises(ValueError, match="'boom'"):
        BP.suite_revisions(tmp_path / "nowhere", ["boom"])


def test_one_suite_per_settlement_rotates_over_all_four():
    suites = ["gift", "boom", "time", "fev"]
    picks = [BP.drawn_suite(f"0x{i:064x}", suites) for i in range(400)]
    assert set(picks) == set(suites)                       # every suite gets its turns
    assert all(picks.count(s) > 60 for s in suites)        # roughly uniform
    assert BP.drawn_suite(BH, suites) == BP.drawn_suite(BH, list(reversed(suites)))
    assert BP.drawn_suite(BH, ["time"]) == "time"
    with pytest.raises(ValueError):
        BP.drawn_suite(BH, [])


def test_every_configured_suite_is_checked_even_when_not_drawn(tmp_path):
    root = _bench_root(tmp_path)
    suites = ["gift", "boom", "time", "fev"]
    pick = BP.drawn_suite(BH, suites)
    other = next(s for s in sorted(suites) if s != pick)
    import shutil
    shutil.rmtree(Path(root) / BP.SUITES[other])
    with pytest.raises((ValueError, OSError)):
        BP.public_windows_from_suites(root, suites, block_hash=BH, lane_d_cfg=_cfg(),
                                      max_channels=32, n_keep=24)


# ── the augmentation guard's parents (owner 2026-12-27) ─────────────────────


def test_aug_suites_are_the_configured_suites_not_drawn():
    for suites in (["boom", "time"], ["gift", "boom", "time", "fev"]):
        for i in range(20):
            bh = f"0x{i:064x}"
            pick = BP.drawn_suite(bh, suites)
            assert BP.aug_suites(bh, suites) == sorted(s for s in suites if s != pick)
    assert BP.aug_suites(BH, ["time"]) == [] and BP.aug_suites(BH, []) == []
    assert BP.aug_block_seed(BH) == f"{BH}:laneb-arch-bench-aug/1"


@pytest.fixture
def fake_bench(monkeypatch, tmp_path):
    """The suite data of :func:`_index` behind bench_public's reader (no
    pyarrow needed): ``(root, index)``."""
    index = _index()
    read = _reader(index)
    monkeypatch.setattr(BP, "suite_revisions",
                        lambda root, suites: {s: s[0] * 40 for s in sorted(set(suites))})
    monkeypatch.setattr(BP, "suite_units", lambda root, suite: ())
    monkeypatch.setattr(BP, "scan_suite", lambda root, suite, units=None: index[suite])
    monkeypatch.setattr(BP, "read_rows",
                        lambda root, suite, dataset, rows, units=None: read(suite, dataset, rows))
    return tmp_path / "bench", index


def test_aug_parents_come_from_the_suites_the_settlement_did_not_draw(fake_bench):
    root, _index_ = fake_bench
    kw = {"block_hash": BH, "lane_d_cfg": _cfg(), "max_channels": 32}
    for suites in (["boom", "time"], ["gift", "boom", "time", "fev"]):
        pick = BP.drawn_suite(BH, suites)
        others = BP.aug_suites(BH, suites)
        pub, prev = BP.public_windows_from_suites(root, suites, n_keep=24, **kw)
        aug, revs = BP.aug_windows_from_suites(root, suites, n_keep=30, **kw)
        assert len(aug) == 30 and {w["source"] for w in aug} <= set(others)
        assert pick not in {w["source"] for w in aug} and set(revs) == set(others)
        assert not {w["pool_series_id"] for w in aug} & {w["pool_series_id"] for w in pub}
        again, _ = BP.aug_windows_from_suites(root, list(reversed(suites)), n_keep=30, **kw)
        assert [w["window_id"] for w in again] == [w["window_id"] for w in aug]
        # the scored half is exactly what it was without the guard
        assert [w["window_id"] for w in pub] == [w["window_id"] for w in
                                                 BP.public_windows_from_suites(
                                                     root, suites, n_keep=24, **kw)[0]]
        for w in aug:
            assert np.shape(w["target"])[-1] == w["h"]
    assert BP.aug_windows_from_suites(root, ["time"], n_keep=8, **kw) == ([], {})
    assert BP.aug_windows_from_suites(root, ["boom", "time"], n_keep=0, **kw) == ([], {})


def test_the_eval_host_serves_the_aug_parents(tmp_path, monkeypatch, fake_bench):
    from cascade.laneb_arch import host_windows as H
    from cascade.laneb_arch import windows as W
    from cascade.laneb_arch.dispatch import aug_public_windows, public_windows
    from cascade.validator.lane_d import lane_d_config_record

    root, _index_ = fake_bench
    monkeypatch.setattr(W, "load_live_pool", lambda *a, **k: ({"sha256": "f" * 64}, {}))
    monkeypatch.setattr(W, "series_meta", lambda d: {})
    monkeypatch.setattr(H, "cut_jobs", lambda *a, **k: {})
    suites = ["boom", "time"]

    def serve(**pub):
        req = {"schema": H.REQUEST_SCHEMA, "snapshot": "pool_d-x", "pool_sha256": "f" * 64,
               "lane_d": lane_d_config_record(_cfg()), "max_channels": 32, "block_hash": BH,
               "live_windows": 4, "jobs": [],
               "public": {"suites": suites, "root": str(root), "n_keep": 24, **pub}}
        out = tmp_path / "o.npz"
        reply = json.loads(json.dumps(H.serve(json.dumps(req).encode(), pool_root=tmp_path,
                                              out=out)))
        with np.load(out, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        assert len(arrays) == reply["arrays"]
        return reply, arrays

    reply, arrays = serve(aug_n_keep=8)
    pick, other = BP.drawn_suite(BH, suites), BP.aug_suites(BH, suites)
    pub, aug = public_windows(reply, arrays), aug_public_windows(reply, arrays)
    assert {w["source"] for w in pub} == {pick} and len(pub) == 24
    assert {w["source"] for w in aug} == set(other) and len(aug) == 8
    assert set(reply["aug_revisions"]) == set(other) and set(reply["public_revisions"]) == {pick}
    plain, parr = serve()
    assert "aug_public" not in plain and aug_public_windows(plain, parr) == []
    assert [w["window_id"] for w in public_windows(plain, parr)] == [w["window_id"] for w in pub]


def test_dispatcher_asks_for_aug_parents_from_the_other_suites():
    from dataclasses import replace

    import cascade.laneb_arch.config as C
    from cascade.laneb_arch.dispatch import Dispatcher

    p = SimpleNamespace(lane_d_cfg=_cfg(), block_hash=BH, pin={"snapshot": "pool_d-x",
                                                               "sha256": "f" * 64},
                        extra={"max_channels": 32})
    jobs = [{"key": "k1", "entry_digest": "e" * 64}]
    old = C.AUG_MIN_PUBLIC
    try:
        C.AUG_MIN_PUBLIC = 16
        cfg = replace(ArchConfig(public_suites=("time", "boom")), aug_guard_mode="shadow")
        one = replace(cfg, public_suites=("time",))
    finally:
        C.AUG_MIN_PUBLIC = old
    fake = SimpleNamespace(cfg=SimpleNamespace(public_indexes={}),
                           rt=SimpleNamespace(cfg=cfg))
    assert Dispatcher.host_request(fake, p, jobs)["public"] == {
        "suites": ["boom", "time"], "root": "/data/bench", "n_keep": cfg.public_windows,
        "aug_n_keep": cfg.aug_windows}
    fake.rt.cfg = one
    assert Dispatcher.host_request(fake, p, jobs)["public"] == {
        "suites": ["time"], "root": "/data/bench",
        "n_keep": cfg.public_windows + cfg.aug_windows}
