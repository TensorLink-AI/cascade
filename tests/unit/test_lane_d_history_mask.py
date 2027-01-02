"""Owner 2027-01-02 ("Build the missing-history mask improvement, default off"):
pool_d records which stored history points it filled (``hmask.npz``,
``pool_d_build --history-mask``), and from ``[lane_d] history_mask_from_block``
the lane D live forecast input carries them as missing (NaN), which the
scorer's observed mask (``cascade.eval.pad_mask.observed_context``, the public
half's path) masks. Torch-free: tiny synthetic snapshots only.

* off (the shipped 0): the loaded windows and the pinned forecast windows are
  byte for byte main's (GOLDEN, computed on main 455af273 before the change),
  with or without an ``hmask.npz`` in the snapshot;
* on: exactly the filled points are NaN, on univariate, band and panel
  windows; the scoring windows (MASE scale, targets) never change; a window
  that would lose every observed point in its last patch keeps its filled
  input (``kept_filled``);
* the file: runs encoding, sha256 bound in metadata, validate_pool_d, the
  split / join round trip (tampered or missing member refused);
* the knob: parsed, refused below 0, release-only, not in the judge record;
  the settle request carries it only when active and the box refuses a reply
  without the echo (an eval host on an older release).
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from cascade.pool.pool_d_build import (
    HMASK_ENCODING,
    HMASK_FILE,
    _runs_problem,
    history_missing,
    history_missing_runs,
    validate_pool_d,
)
from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d

H = 64
DAY = 86_400
T0 = 1_800_000_000
N_HIST = 600
FEEDS = {"feedA": {"mirror_lag_hours": 1.0, "forecast_product": False, "embargo_hours": 0.0}}
PFX = "base1~srcx"
PANEL = [f"{PFX}.c{k}" for k in range(3)]
# raw missing runs per series (what the builder saw before its fill)
GAPS = {"u1": [(10, 14), (300, 301), (590, 593)], "u2": [],
        "u3": [(N_HIST - 40, N_HIST)],            # the last patch entirely missing
        PANEL[1]: [(100, 130), (599, 600)]}
RAW = {"from_block": 900, "share": 0.25, "takes_from": "lane_a", "remainder": "burn",
       "horizon": H, "public_weight": 0.0, "window_ratio_floor": 1e-9}

# sha256 of the pinned forecast windows and of the loaded windows, computed on
# main 455af273 (before the mask existed) by _digests() over _pool(mask=False)
# and _pool(mask=True) (main's loader ignores a history_mask record: equal).
GOLDEN_ALL = {
    "bands": {"loaded": "bbc6806706e29e931912d89d186b3e38f71843fbacdbeb35e0a611f126370d93",
              "pinned": "8661a863783a297b2840eeaafb56fc1e46cbdcb557f4767ef09446893f069d26"},
    "bands_mc": {"loaded": "1a2910e15c9e4fd7e39b1d251770ba66b513af92ace6346bc5542ea318ff22ac",
                 "pinned": "236bbe941b33171bab8ffc45c6c2925f59dd138d8a9ac0a7ccf9b14fcd66c3d5"},
    "fixed": {"loaded": "f83921c9d76a65295d3997ad1a6dee790329c76d54b88d03c866f560c9ca6395",
              "pinned": "7cb93bcb1de1e3a2290fedd29e0a19c9c869e06423045dd77d5b8211c2b36c96"},
    "fixed_mc": {"loaded": "8877fc8674fc491d987970be7b3d9bdbe5f4f2e3a3405e6c589c382b8e6e79da",
                 "pinned": "57adf355fc8fcf5724c771bace95a472a21e7deba9aa0d56b220b64c129ef8cc"},
}


def _npz(path, arrays: dict) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for k in sorted(arrays):
            b = io.BytesIO()
            np.save(b, np.asarray(arrays[k]))
            z.writestr(f"{k}.npy", b.getvalue())
    path.write_bytes(buf.getvalue())


def _raw_values(sid: str, n: int) -> np.ndarray:
    rng = np.random.default_rng(int(hashlib.sha256(sid.encode()).hexdigest()[:8], 16))
    t = np.arange(n, dtype=np.float64)
    return 20.0 + 3.0 * np.sin(2 * np.pi * t / 7) + rng.normal(0, 0.5, n)


def _filled(raw: np.ndarray) -> np.ndarray:
    from cascade.pool.builder import _interp_channel

    out, _ = _interp_channel(raw.astype(np.float64))
    return out


def _pool(tmp, *, mask: bool, bands: bool = False, name: str = "p"):
    """A snapshot of three univariate series and one 3-channel panel, every
    history filled as the builder fills it; ``mask``: with ``hmask.npz``."""
    d = tmp / name
    d.mkdir(parents=True, exist_ok=True)
    ts = [T0 + (N_HIST + i) * DAY for i in range(H)]
    recs, hists, tgts, clk, runs = [], {}, {}, {}, {}
    for sid in ("u1", "u2", "u3", *PANEL):
        raw = _raw_values(sid, N_HIST + H)
        for a, b in GAPS.get(sid, []):
            raw[a:b] = np.nan
        hists[sid] = _filled(raw[:N_HIST]).astype(np.float32)
        tgts[sid] = raw[N_HIST:].astype(np.float32)
        r = history_missing_runs(raw[:N_HIST])
        if r.size:
            runs[sid] = r
        rec = {"series_id": sid, "source": "clusterA", "feed": "feedA", "freq": "D",
               "seasonal_period": 7, "target_ts": ts, "first_seen_ts": [t + 3600 for t in ts],
               "first_target_ts": ts[0], "end_ts": ts[-1],
               "frontier": [[T0 - 1800, T0 - DAY]],
               "history_len": N_HIST}
        if sid in PANEL:
            k = PANEL.index(sid)
            rec.update({"pool_series_id": "base1", "channel": k, "column": f"col{k}",
                        "panel": {}})
        if bands:
            rec["target_points"] = H
            clk[sid] = np.asarray([ts, [t + 3600 for t in ts]], dtype=np.int64)
        recs.append(rec)
    meta = {"schema": "pool_d/1", "snapshot": "pool_d-test", "horizon": H,
            "history_length": 16384, "feeds": FEEDS, "series": recs, "first_seen_roots": [],
            "as_of_ts": ts[-1] + 7200, "embargo_hours_global": 48.0}
    _npz(d / "hist.npz", hists)
    _npz(d / "tgt.npz", tgts)
    if bands:
        _npz(d / "clk.npz", clk)
        meta["clocks"] = {"file": "clk.npz",
                          "sha256": hashlib.sha256((d / "clk.npz").read_bytes()).hexdigest()}
        meta["horizon_bands"] = ["short", "medium", "long"]
        meta["max_horizon"] = 2048
    if mask:
        _npz(d / HMASK_FILE, runs)
        meta["history_mask"] = {"file": HMASK_FILE, "encoding": HMASK_ENCODING,
                                "sha256": hashlib.sha256(
                                    (d / HMASK_FILE).read_bytes()).hexdigest()}
    (d / "metadata.json").write_text(json.dumps(meta, sort_keys=True))
    return d


def _cfg(*, bands: bool, multi: bool, **over):
    raw = {**RAW, "horizon_bands": ["short", "medium", "long"] if bands else [],
           "live_multichannel": multi, **over}
    return parse_lane_d(raw, era_blocks_at=lambda _b: 900)


def _digest_windows(ws) -> str:
    h = hashlib.sha256()
    for w in ws:
        a = np.ascontiguousarray(np.asarray(w["history"], dtype=np.float64))
        h.update(json.dumps([w["window_id"], w.get("h"), list(a.shape)]).encode())
        h.update(a.tobytes())
        if "target" in w:
            t = np.ascontiguousarray(np.asarray(w["target"], dtype=np.float64))
            h.update(t.tobytes())
    return h.hexdigest()


CASES = {"fixed": (False, False), "fixed_mc": (False, True), "bands": (True, False),
         "bands_mc": (True, True)}


def _digests(tmp, mask_file: bool) -> dict:
    """``{case: {"pinned", "loaded"}}``: the off path (no history_mask kwarg
    anywhere: main's signatures)."""
    from cascade.validator.lane_d import load_pool_for
    from cascade.validator.lane_d_inputs import pinned_windows

    out = {}
    for case, (bands, multi) in CASES.items():
        d = _pool(tmp, mask=mask_file, bands=bands, name=f"{case}-{mask_file}")
        cfg = _cfg(bands=bands, multi=multi)
        pool = load_pool_for(d, cfg)
        ws, _ = pinned_windows([pool], cfg, 32, None)
        out[case] = {"pinned": _digest_windows(ws), "loaded": _digest_windows(pool["windows"])}
    return out


# ── the runs encoding ───────────────────────────────────────────────────────
def test_runs_round_trip_and_validation():
    raw = np.arange(20, dtype=np.float64)
    raw[[0, 1, 5, 9, 10, 11, 19]] = np.nan
    raw[7] = np.inf
    runs = history_missing_runs(raw)
    assert runs.dtype == np.int32 and runs.tolist() == [[0, 2], [5, 6], [7, 8], [9, 12],
                                                         [19, 20]]
    assert (history_missing(runs, 20) == ~np.isfinite(raw)).all()
    assert history_missing_runs(np.ones(5)).shape == (0, 2)
    assert _runs_problem(runs, 20) is None
    assert _runs_problem(runs, 19)                               # outside the history
    assert _runs_problem(runs.astype(np.int64), 20)              # not int32
    assert _runs_problem(np.zeros((0, 2), np.int32), 20)         # empty member
    assert _runs_problem(np.asarray([[5, 6], [6, 8]], np.int32), 20)   # not maximal
    assert _runs_problem(np.asarray([[5, 5]], np.int32), 20)     # empty run


# ── knob off: byte for byte main ────────────────────────────────────────────
@pytest.mark.parametrize("mask_file", [False, True])
def test_off_is_byte_for_byte_main(tmp_path, mask_file):
    got = _digests(tmp_path, mask_file)
    assert got == GOLDEN_ALL, got


def test_loaded_with_mask_but_knob_inactive_is_unchanged(tmp_path):
    """history_mask_from_block set (the pools load the side map) but the
    settlement is before it: the pinned windows are still main's."""
    from cascade.validator.lane_d import HISTORY_MISSING_KEY, load_pool_for
    from cascade.validator.lane_d_inputs import pinned_windows

    for case, (bands, multi) in CASES.items():
        d = _pool(tmp_path, mask=True, bands=bands, name=case)
        cfg = _cfg(bands=bands, multi=multi, history_mask_from_block=1800)
        pool = load_pool_for(d, cfg, history_mask=True)
        assert pool[HISTORY_MISSING_KEY]
        ws, _ = pinned_windows([pool], cfg, 32, None, history_mask=False)
        assert _digest_windows(ws) == GOLDEN_ALL[case]["pinned"]
        assert _digest_windows(pool["windows"]) == GOLDEN_ALL[case]["loaded"]
        assert all(HISTORY_MISSING_KEY not in w for w in pool["windows"])


# ── knob on ─────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("case", sorted(CASES))
def test_on_masks_exactly_the_filled_points(tmp_path, case):
    from cascade.validator.lane_d import load_pool_for
    from cascade.validator.lane_d_inputs import pinned_windows

    bands, multi = CASES[case]
    d = _pool(tmp_path, mask=True, bands=bands)
    cfg = _cfg(bands=bands, multi=multi, history_mask_from_block=900)
    pool = load_pool_for(d, cfg, history_mask=True)
    before = _digest_windows(pool["windows"])
    off, _ = pinned_windows([pool], cfg, 32, None)
    st: dict = {}
    on, _ = pinned_windows([pool], cfg, 32, None, history_mask=True, mask_stats=st)
    assert _digest_windows(pool["windows"]) == before          # scoring windows untouched
    assert [w["window_id"] for w in on] == [w["window_id"] for w in off]
    n_masked = 0
    for a, b in zip(off, on, strict=True):
        ha, hb = np.asarray(a["history"]), np.asarray(b["history"])
        assert ha.shape == hb.shape and np.isfinite(ha).all()
        nan = ~np.isfinite(hb)
        # finite points are the filled history's, bit for bit
        assert (hb[~nan] == ha[~nan]).all()
        if nan.any():
            n_masked += 1
        wid = a["window_id"]
        if wid.startswith("u3"):
            if ha.shape[-1] == N_HIST:
                assert not nan.any()                            # kept filled (guard)
            else:                                               # a band cut in the region
                assert (nan == _want("u3", ha.shape[-1])).all()
        elif wid.startswith("u2"):
            assert not nan.any()
        elif wid.startswith("u1"):
            assert (nan == _want("u1", ha.shape[-1])).all()
        elif multi and ha.ndim == 2:
            # the panel: only channel 1 has gaps
            assert not nan[0].any() and not nan[2].any()
            assert (nan[1] == _want(PANEL[1], ha.shape[-1])).all()
        elif wid.startswith(PANEL[1]):
            assert (nan == _want(PANEL[1], ha.shape[-1])).all()
        else:
            assert not nan.any()
    assert st["masked"] == n_masked > 0 and st["kept_filled"] >= (0 if bands else 1)
    assert st["missing_points"] > 0


def _want(sid: str, n: int) -> np.ndarray:
    """The filled points of ``sid`` over a window history of ``n`` points:
    every history starts at the stored history's first point (the fixture's
    histories are shorter than any context), a band window's runs into the
    region (never missing)."""
    full = np.zeros(N_HIST + H, dtype=bool)
    for a, b in GAPS[sid]:
        full[a:b] = True
    return full[:n]


def test_on_with_a_snapshot_without_mask_changes_nothing(tmp_path):
    from cascade.validator.lane_d import HISTORY_MISSING_KEY, load_pool_for
    from cascade.validator.lane_d_inputs import pinned_windows

    d = _pool(tmp_path, mask=False)
    cfg = _cfg(bands=False, multi=False, history_mask_from_block=900)
    pool = load_pool_for(d, cfg, history_mask=True)
    assert pool[HISTORY_MISSING_KEY] == {}
    st: dict = {}
    on, _ = pinned_windows([pool], cfg, 32, None, history_mask=True, mask_stats=st)
    assert _digest_windows(on) == GOLDEN_ALL["fixed"]["pinned"]
    assert st == {"masked": 0, "kept_filled": 0, "missing_points": 0}


def test_masked_input_reaches_the_observed_mask():
    """The scorer's own numpy half: a NaN history point is filled and
    unobserved (the input mask), as the public half's NaN is."""
    from cascade.eval.lane_d_scorer import observed_rows
    from cascade.validator.lane_d_inputs import masked_history

    h = np.arange(64, dtype=np.float64) + 1.0
    m = np.zeros(64, bool)
    m[[3, 4, 40]] = True
    x = masked_history(h, m)
    values, seen = observed_rows(x[None, :], 32)
    assert (~seen[0] == m).all() and (values[0][m] == 0.0).all()
    assert (values[0][~m] == h[~m]).all()
    # a last patch with nothing observed: refused (the caller keeps it filled)
    m2 = np.zeros(64, bool)
    m2[-32:] = True
    assert masked_history(h, m2) is None
    with pytest.raises(ValueError):
        masked_history(h, m[:10])


# ── the file: validate, split / join ────────────────────────────────────────
def test_validate_pool_d_checks_the_mask_file(tmp_path):
    d = _pool(tmp_path, mask=True)
    assert not [p for p in validate_pool_d(d) if HMASK_FILE in p or "history_mask" in p]
    raw = bytearray((d / HMASK_FILE).read_bytes())
    raw[-1] ^= 1
    (d / HMASK_FILE).write_bytes(bytes(raw))
    assert any("history_mask.sha256" in p for p in validate_pool_d(d))
    from cascade.validator.lane_d import load_pool

    with pytest.raises(ValueError, match="history_mask"):
        load_pool(d, H, history_mask=True)
    # knob off never opens the file
    assert load_pool(d, H)["windows"]


def test_validate_refuses_runs_outside_the_history(tmp_path):
    d = _pool(tmp_path, mask=True)
    meta = json.loads((d / "metadata.json").read_text())
    _npz(d / HMASK_FILE, {"u1": np.asarray([[590, N_HIST + 5]], np.int32),
                          "nope": np.asarray([[1, 2]], np.int32)})
    meta["history_mask"]["sha256"] = hashlib.sha256((d / HMASK_FILE).read_bytes()).hexdigest()
    (d / "metadata.json").write_text(json.dumps(meta, sort_keys=True))
    probs = validate_pool_d(d)
    assert any("'u1'" in p and "outside" in p for p in probs)
    assert any("'nope'" in p for p in probs)


def test_split_join_round_trip_with_mask(tmp_path):
    from cascade.pool.pool_d_build import snapshot_sha256
    from cascade.pool.pool_d_split import SplitError, _write_tar, join_split, split_pool_d

    for bands in (False, True):
        d = _pool(tmp_path, mask=True, bands=bands, name=f"s{bands}")
        if validate_pool_d(d):
            pytest.skip("the tiny fixture is not a full builder snapshot")
        res = split_pool_d(d, tmp_path / f"tars{bands}")
        j = join_split(res.hist_tar, res.tgt_tar, tmp_path / f"j{bands}")
        assert (j / HMASK_FILE).read_bytes() == (d / HMASK_FILE).read_bytes()
        assert snapshot_sha256(j) == snapshot_sha256(d)
        # the tgt tar without the mask member: refused
        import tarfile

        with tarfile.open(res.tgt_tar) as tf:
            members = {m.name: tf.extractfile(m).read() for m in tf.getmembers()}
        members.pop(HMASK_FILE)
        bad = tmp_path / f"bad{bands}.tar"
        _write_tar(bad, members)
        with pytest.raises(SplitError):
            join_split(res.hist_tar, bad, tmp_path / f"jb{bands}")


# ── the knob ────────────────────────────────────────────────────────────────
def test_knob_parse_release_only_and_judge_record():
    from cascade.shared.netconfig_bounds import RELEASE_ONLY_KEYS
    from cascade.validator.lane_d import lane_d_config_from_record, lane_d_config_record
    from cascade.validator.lane_d_inputs import history_mask_active

    assert LaneDConfig().history_mask_from_block == 0
    assert _cfg(bands=False, multi=False).history_mask_from_block == 0
    cfg = _cfg(bands=False, multi=False, history_mask_from_block=9_900_000)
    assert cfg.history_mask_from_block == 9_900_000
    for bad in (-1, 1.5, True, "9"):
        with pytest.raises(ValueError):
            _cfg(bands=False, multi=False, history_mask_from_block=bad)
    assert ("lane_d", "history_mask_from_block") in RELEASE_ONLY_KEYS
    rec = lane_d_config_record(cfg)
    assert "history_mask_from_block" not in rec
    assert lane_d_config_from_record(rec).history_mask_from_block == 0
    assert not history_mask_active(LaneDConfig(), 10**9)
    assert not history_mask_active(cfg, 9_899_999)
    assert history_mask_active(cfg, 9_900_000) and history_mask_active(cfg, 9_900_900)
    assert not history_mask_active(cfg, None)


def test_shipped_configs_leave_it_off():
    import tomllib
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    for f in ("chain.toml", "chain.testnet.toml"):
        ld = tomllib.loads((repo / f).read_text())["lane_d"]
        assert int(ld.get("history_mask_from_block", 0)) == 0, f


class _Host:
    def __init__(self, echo):
        self.echo = echo
        self.requests = []

    def settle(self, request):
        self.requests.append(json.loads(json.dumps(request)))
        shas = [p["sha256"] for p in request["pins"]]
        reply = {"schema": "lane-d-settle-reply/1", "ok": True, "snapshots": shas,
                 "judged": {"seed": f"lane-d/1:900:{shas[-1]}",
                            "pool_rec": {"snapshots": [{"sha256": shas[-1]}]}},
                 "channel_block_hash": None, "guard": None}
        if self.echo is not None:
            reply["history_mask"] = self.echo
        return reply


def _judge(host, **kw):
    from cascade.validator.lane_d_inputs import HostJudge

    return HostJudge(host, boundary=900, pins=[{"snapshot": "pool_d-1", "sha256": "a" * 64}],
                     need={"d" * 64: 4096}, bars=frozenset(), cap=32, bound_lo=None,
                     block_hash="0x" + "b" * 64, pinned={"king_d": "k", "house": "h"},
                     armed=[4096], score_ns=None, **kw)


def test_settle_request_carries_the_flag_only_when_on_and_needs_the_echo():
    from cascade.validator.lane_d_inputs import LaneDInputsError

    off = _judge(_Host(None))
    assert "history_mask" not in off.request
    assert _judge(_Host(None), history_mask=False).request == off.request
    off({"boundary": 900})
    assert off.history_mask_stats is None
    echo = {"masked": 3, "kept_filled": 1, "missing_points": 40}
    on = _judge(_Host(echo), history_mask=True)
    assert on.request["history_mask"] is True
    assert {k: v for k, v in on.request.items() if k != "history_mask"} == off.request
    on({"boundary": 900})
    assert on.history_mask_stats == echo
    # an eval host on a release without the mask ignores the flag: refused
    old = _judge(_Host(None), history_mask=True)
    with pytest.raises(LaneDInputsError, match="history mask"):
        old({"boundary": 900})
    bad = _judge(_Host({"masked": "3"}), history_mask=True)
    with pytest.raises(LaneDInputsError):
        bad({"boundary": 900})


def test_serve_settle_echoes_only_when_asked(monkeypatch):
    from cascade.eval import lane_d_settle as S

    seen = {}

    def fake(req, *, pool_root, forecaster, score_cache=None, mask_stats=None):
        seen["mask"] = req.get("history_mask")
        if mask_stats is not None and req.get("history_mask") is True:
            mask_stats.update({"masked": 2, "kept_filled": 0, "missing_points": 7})
        return {"seed": "s"}, None, ["a" * 64], 5, None

    monkeypatch.setattr(S, "settle_pool_phase", fake)
    monkeypatch.setattr(S, "_check_request", lambda req: None)
    base = {"schema": "x", "need": {}}
    r0 = S.serve_settle(json.dumps(base).encode(), pool_root="/x", forecaster=None)
    assert "history_mask" not in r0
    r1 = S.serve_settle(json.dumps({**base, "history_mask": True}).encode(), pool_root="/x",
                        forecaster=None)
    assert r1["history_mask"] == {"masked": 2, "kept_filled": 0, "missing_points": 7}
    assert {k: v for k, v in r1.items() if k != "history_mask"} == r0


def test_builder_config_default_off():
    from cascade.pool.pool_d_build import PoolDBuildConfig

    assert PoolDBuildConfig().history_mask is False
    assert dataclasses.replace(PoolDBuildConfig(), history_mask=True).history_mask is True

