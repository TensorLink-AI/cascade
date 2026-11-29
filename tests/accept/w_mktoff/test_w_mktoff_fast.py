"""W-MKTOFF speed-up (owner 2026-11-28 20:35 "didn't we make sure it could
happen faster"; 20:41: the pod judge of round 7488676168881524362 at 42 GB
RSS on a 60 GB pod, GPU idle, still building rows after 65 min).

The judge now (1) builds each asset's whole-series covariate sources once
per snapshot, (2) computes the session flags vectorised and a chunk's rows
on a thread pool, (3) STREAMS the rows — validated up front, built per chunk
of whole forecast batches while the previous chunk is forecast, at most two
chunks alive — and (4) uploads the snapshot as one compressed archive.
Every published byte is the reference path's: :mod:`legacy_judge` is the
row path as it was (origin/main 4ad95c08), and each test compares against
it. No torch, no pod.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from tests.accept.w_mktoff import helpers as H
from tests.accept.w_mktoff import legacy_judge as L


class Rec:
    """A forecaster recording every batch it is given (inputs as bytes) and
    an event log shared with the row builder."""

    def __init__(self, fc, log, name):
        self.fc, self.log, self.name = fc, log, name
        self.quantile_levels = fc.quantile_levels
        self.calls = []

    def forecast_batch(self, ctx, horizon, *, past_covariates=None, future_covariates=None):
        self.log.append(("fc", self.name, int(np.asarray(ctx).shape[0])))
        self.calls.append(tuple(None if a is None else np.asarray(a).tobytes()
                                for a in (ctx, past_covariates, future_covariates))
                          + (int(horizon),))
        return self.fc.forecast_batch(ctx, horizon, past_covariates=past_covariates,
                                      future_covariates=future_covariates)


def _judge(fn, snap, mc, covs, *, log, batch):
    from cascade.validator.marketcast import MktFault

    base = Rec(H.Fc(3.0), log, "base")
    ft = Rec(H.Fc(1.0), log, "ft")

    def load_ft(pointer):
        if pointer == "fault":
            raise MktFault("x")
        return ft, covs

    e = H.entry("alice", 7)
    rows, data = fn(e, phase="judge", after=float(H.T0), snap=snap, mc=mc, base_fc=base,
                    load_ft=load_ft, base_cache={}, round_id="7001", batch=batch, ft_cache={})
    return rows, data, base.calls, ft.calls


COVS = ("calendar", "session", "events", "cross_asset", "volume", "cross_eth")


def _mc():
    from cascade.shared.config.marketcast import parse_marketcast

    return parse_marketcast( {"from_block": H.EB, "suites": ["returns"], "assets": {"crypto": list(H.ASSETS)},
           "frequencies": {"returns": ["1m", "5m"]}, "horizons": {"returns": ["1m", "5m"]},
           "eval_context_length": 256, "windows_per_cell": 40, "backtest_windows_per_cell": 12,
           "min_windows": 10, "min_clusters": 2, "start_margin_seconds": 60,
           "verdict_wait_blocks": 2 * H.EB, "max_infra_deferrals": 2, "min_time_blocks": 2,
           "min_dollar_volume_24h": 0.0, "forward_horizons": ["1m", "5m"],
           "covariates": list(COVS),
           "event_times": [datetime.fromtimestamp(H.T0 + 3600 * k, tz=UTC).isoformat()
                           for k in range(0, 200, 7)]})


def test_streamed_rows_are_the_reference_bytes_and_memory_bounded(tmp_path, monkeypatch):
    """compute_entry_rows: the rows, the sidecar and EVERY forecaster batch
    (context, past and known covariate arrays, byte for byte) equal the
    all-at-once reference; with a tiny rows budget the judge forecasts while
    it builds — never more than two chunks of rows ahead of the forecasts
    (the reference built every window's rows before its first forecast)."""
    from cascade.pool import marketcast as P
    from cascade.validator import marketcast as M

    snap = H.snapshot(tmp_path / "snap", minutes=6000)
    mc = _mc()
    log_old: list = []
    old = _judge(L.legacy_compute_entry_rows, snap, mc, COVS, log=log_old, batch=4)
    assert old[0].windows and not old[0].fault and len(old[0].windows) > 40

    log: list = []
    built = [0]
    orig = P.window_covariates
    lock = threading.Lock()

    def spy(*a, **k):
        with lock:
            built[0] += 1
            log.append(("row", None, 1))
        return orig(*a, **k)

    monkeypatch.setattr(P, "window_covariates", spy)
    monkeypatch.setenv("CASCADE_MKT_JUDGE_ROWS_BYTES", "1")       # one batch per chunk
    snap2 = H.snapshot(tmp_path / "snap2", minutes=6000)
    new = _judge(M.compute_entry_rows, snap2, mc, COVS, log=log, batch=4)
    assert new[0] == old[0]
    assert new[1] == old[1], "sidecar bytes differ"
    assert new[2] == old[2], "the base saw other batches"
    assert new[3] == old[3], "the fine-tune saw other batches"
    # streaming: rows built before each fine-tune batch stay within 2 chunks
    # (+1: the validation pass builds the first window's rows once)
    rows_done = ft_done = 0
    worst = 0
    for kind, who, n in log:
        if kind == "row":
            rows_done += n
        elif who == "ft":
            worst = max(worst, rows_done - ft_done)
            ft_done += n
    assert worst <= 2 * 4 + 1 + 4, f"{worst} rows alive ahead of the forecasts"


def test_a_covariate_fault_is_decided_before_any_forecast(tmp_path):
    """A window the fine-tune's covariates cannot be given (a cross market
    on another grid length) faults the entry exactly as the reference does,
    before the first forecast."""
    from cascade.validator import marketcast as M

    snap = H.snapshot(tmp_path / "snap", minutes=6000)
    mc = _mc()
    bad = ("calendar", "not_a_covariate")
    log_old: list = []
    log_new: list = []
    old = _judge(L.legacy_compute_entry_rows, snap, mc, bad, log=log_old, batch=4)
    new = _judge(M.compute_entry_rows, snap, mc, bad, log=log_new, batch=4)
    assert old[0].fault and new[0] == old[0] and new[1] is old[1] is None
    assert [x for x in log_new if x[0] == "fc"] == [x for x in log_old if x[0] == "fc"] == []


def test_whole_series_sources_are_built_once_per_snapshot(tmp_path, monkeypatch):
    """window_covariates: rows identical to the reference for every window;
    the asset's whole-history volume / cross-market series are computed once
    per (bank, frequency) — the reference recomputed them for every window."""
    from cascade.pool import marketcast as P

    snap = H.snapshot(tmp_path / "snap", minutes=6000)
    mc = _mc()
    ws = P.target_windows(snap, mc, "returns", after=float(H.T0))
    assert len(ws) > 40
    ref = [L.legacy_window_covariates(snap, w, COVS, context_length=256,
                                      event_times=mc.event_times) for w in ws]
    calls = [0]
    orig = P.suite_series

    def count(*a, **k):
        calls[0] += 1
        return orig(*a, **k)

    monkeypatch.setattr(P, "suite_series", count)
    fresh = H.snapshot(tmp_path / "snap2", minutes=6000)
    ws2 = P.target_windows(fresh, mc, "returns", after=float(H.T0))
    calls[0] = 0
    got = [P.window_covariates(fresh, w, COVS, context_length=256,
                               event_times=mc.event_times) for w in ws2]
    for (p0, k0), (p1, k1) in zip(ref, got, strict=True):
        assert p0.tobytes() == p1.tobytes() and k0.tobytes() == k1.tobytes()
    banks = {(w.asset, w.freq_minutes) for w in ws2}
    # per bank: liquidity + cross_asset (BTC) + cross_eth (ETH) returns
    assert calls[0] <= 3 * len(banks), (calls[0], len(ws2))


def test_session_flags_vectorised_bit_identical(monkeypatch):
    """session_rows: equal to the per-element reference over ~12 years of
    minutes around every DST switch (and random instants); no per-element
    datetime work (the reference built three datetimes per block)."""
    from cascade.eval import marketcast as E

    rng = np.random.default_rng(3)
    ts = [rng.uniform(1.5e9, 1.95e9, 20_000).round()]
    for y in range(2019, 2032):
        for m, d in ((3, 1), (11, 1)):
            b = datetime(y, m, d, tzinfo=UTC).timestamp()
            ts.append(b + 60.0 * np.arange(0, 14 * 24 * 60, 7))
    t = np.concatenate(ts)
    ref = L.legacy_session_rows(t)
    n = [0]
    orig = E._us_eastern_offset_hours

    def count(x):
        n[0] += 1
        return orig(x)

    monkeypatch.setattr(E, "_us_eastern_offset_hours", count)
    got = E.session_rows(t)
    assert got.tobytes() == ref.tobytes()
    assert n[0] == 0, f"{n[0]} per-element offset calls"
    for chunk in (t[:1], t[5:6], t[100:4000], np.empty(0)):
        assert E.session_rows(chunk).tobytes() == L.legacy_session_rows(chunk).tobytes()


def test_report_bytes_equal_the_reference_path(tmp_path, monkeypatch, pod_cov_baseline):
    """The whole round (every branch of the fixture: covariates, none, a
    near-duplicate reference, the holder pairing, faults, an infra
    deferral) judged on the pod with a one-batch rows budget publishes the
    reference path's report and sidecars, byte for byte."""
    from cascade.validator import marketcast as M

    snap = H.snapshot(tmp_path / "snap")
    v, old, sess = H.rig(tmp_path / "old", snap, on_pod=False)
    monkeypatch.setattr(M, "compute_entry_rows", L.legacy_compute_entry_rows)
    monkeypatch.setattr(M, "reference_quantiles", L.legacy_reference_quantiles)
    try:
        assert v._mkt_publish_round(H.item(), holders=H.holders()) is True
    finally:
        sess.close()
    monkeypatch.undo()
    monkeypatch.setenv("CASCADE_MKT_JUDGE_ROWS_BYTES", "1")
    v, new, sess = H.rig(tmp_path / "new", snap, on_pod=True)
    try:
        assert v._mkt_publish_round(H.item(), holders=H.holders()) is True
    finally:
        sess.close()
    assert old.puts and new.puts == old.puts
    for k in old.puts:
        assert new.objs[k] == old.objs[k], k


def test_snapshot_crosses_as_one_compressed_archive(tmp_path):
    """The snapshot upload sends ONE gzip archive (not scp -r of the
    directory: 454 MB took 354 s on 2026-11-28); the pod's copy is the
    box's, file for file, byte for byte; a second round on the same pod
    uploads nothing (cached by digest)."""
    from cascade.validator.mkt_offload import cache_root_of

    archive = ".tgz"

    snap = H.snapshot(tmp_path / "snap")
    v, store, sess = H.rig(tmp_path / "r", snap)
    sent = []
    orig = sess.run

    def run(argv, timeout):
        if argv[0] == "scp":
            sent.append(argv)
        return orig(argv, timeout)

    sess.run = run
    try:
        assert v._mkt_publish_round(H.item(), holders=H.holders()) is True
        snaps = [a for a in sent if any(x.endswith(archive) for x in a)]
        assert len(snaps) == 1, sent
        assert all(not Path(x).is_dir() for a in sent for x in a[1:-1]
                   if not x.startswith("-") and Path(x).exists())
        root = Path(cache_root_of(sess.host))
        pod = next(p for p in root.iterdir() if p.name.startswith("snap-"))
        mine = {p.relative_to(snap.root): p.read_bytes()
                for p in Path(snap.root).rglob("*") if p.is_file()}
        theirs = {p.relative_to(pod): p.read_bytes() for p in pod.rglob("*")
                  if p.is_file() and not p.name.startswith(".cascade_snapshot")}
        assert theirs == mine
        sent.clear()
        store.objs.clear()
        store.puts.clear()
        assert v._mkt_publish_round(H.item(), holders=H.holders()) is True
        assert not [a for a in sent if any(x.endswith(archive) for x in a)]
    finally:
        sess.close()


@pytest.mark.parametrize("avail_kb,expect", [(60 * 1024 * 1024, 8 << 30),
                                             (16 * 1024 * 1024, 4 << 30),
                                             (512 * 1024, 256 << 20)])
def test_rows_budget_follows_the_hosts_memory(monkeypatch, avail_kb, expect):
    import builtins
    import io

    from cascade.validator import marketcast as M

    real = builtins.open

    def fake(path, *a, **k):
        if str(path) == "/proc/meminfo":
            return io.StringIO(f"MemTotal: 1 kB\nMemAvailable: {avail_kb} kB\n")
        return real(path, *a, **k)

    monkeypatch.delenv("CASCADE_MKT_JUDGE_ROWS_BYTES", raising=False)
    monkeypatch.setattr(builtins, "open", fake)
    budget = getattr(M, "judge_rows_budget_bytes", None)
    assert callable(budget), "the judge has no memory-derived rows budget"
    assert budget() == expect
