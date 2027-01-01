"""W8c (plan rev6.18 A3, F4): the live settlement's public half is wired.

At ``[lane_d] public_weight > 0`` the inputs source draws the public sources
from the box's ``public_indexes`` and the boundary block hash, asks the eval
host for every needed digest's per-window public scores (the host reads the
drawn series from its own public mirror: ``public`` request), and returns
them as ``LaneDInputs.public_indexes`` / ``public_scores``, which W8b passes
to ``settle_lane_d``. Fail closed: no indexes, a host failure or drops that
differ between digests are ``public_unavailable``; a miner's own fault is
NaN on every public window (the settlement closes it). Contract: README.md
"Public half (rev6.18 F4)".
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tests.accept.w7a import helpers as w7a
from tests.accept.w8b import helpers as w8b

from . import helpers as h


def _pub():
    from tests.accept.w7a import pub

    assert hasattr(pub, "index_only"), (
        "F4 (rev6.18 A3): tests/accept/w7a/pub.py has no index-only public fixture")
    return pub


def _codes():
    m = h.inputs_mod()
    assert "public_unavailable" in m.INPUTS_ERROR_CODES, (
        "F4: the inputs source has no public_unavailable code (the public half is unwired)")
    return m


class PublicHost(h.EvalHost):
    """The fake eval host plus the F4 ``public_scores`` request."""

    def __init__(self, fx, indexes, *, fault=None, drop_for=None):
        super().__init__(fx)
        self.indexes = indexes
        self.public_calls: list[dict] = []
        self.fault = fault
        self.drop_for = drop_for

    def public_scores(self, digest, *, context, horizon, draws, block_hash, max_channels,
                      keep=None):
        self.public_calls.append({"digest": digest, "context": context, "horizon": horizon,
                                  "draws": draws, "block_hash": block_hash,
                                  "max_channels": max_channels, "keep": keep})
        if digest == self.fault:
            raise h.forecasts_mod().LaneDForecastError("forecast_malformed", "w8c public")
        dropped = {}
        if self.drop_for == digest:
            d0 = draws[0]
            dropped = {d0["source"]: [{"window_id": d0["windows"][0]["window_id"],
                                       "reason": "public_no_scale"}]}
        got = _pub().public_scores(self.indexes, block_hash, [digest], horizon=horizon,
                                   dropped=dropped)
        return {"scores": got["scores"][digest], "dropped": got["dropped"]}


def _block_hash(block: int) -> str:
    """The boundary hash W8b's step reads too (one chain)."""
    return w8b.block_hash(block)


def _rig(tmp_path, **host):
    _codes()
    pub = _pub()
    rig = h.Rig(tmp_path)
    rig.cfg = replace(rig.cfg, lane_d=w7a.lane_d_cfg(public_weight=0.5, window_ratio_floor=0.5))
    rig.reader.block_hash = _block_hash
    indexes = pub.index_only(tmp_path / "public")
    rig.eval_host = PublicHost(rig.fx, indexes, **host)
    rig.source = rig.build(public_indexes=indexes)
    return rig, indexes


def test_the_source_returns_the_public_half_for_every_needed_digest(tmp_path):
    from cascade.validator.lane_d_public import draw_public

    rig, indexes = _rig(tmp_path)
    got = rig.source(h.B1)
    assert got.public_indexes is not None and sorted(got.public_indexes) == sorted(indexes)
    asked = {c["digest"] for c in rig.eval_host.public_calls}
    assert asked == set(got.forecasts), "every needed digest is scored on the public half"
    bh = _block_hash(h.B1)
    want = [draw_public(indexes[s], source=s, boundary_block_hash=bh, horizon=h.HORIZON)
            for s in sorted(indexes)]
    for c in rig.eval_host.public_calls:
        assert c["block_hash"] == bh and c["draws"] == want, "the host gets the box's draw"
    for dg, per in got.public_scores["scores"].items():
        n = sum(len(per[s]) for s in per)
        assert n == sum(len(d["windows"]) for d in want), dg


def test_the_settlement_runs_on_the_public_half(tmp_path):
    """W8b's step passes the public half through to settle_lane_d."""
    rig, _ = _rig(tmp_path)
    step = rig.step()
    s = step(h.B1)
    assert s is not None and "public" in s.report, "the settled report has no public half"
    assert s.report["params"]["public_weight"] == 0.5
    assert all("public" in v["halves"] for v in s.report["verdicts"])


def test_no_public_indexes_is_public_unavailable(tmp_path):
    m = _codes()
    rig, _ = _rig(tmp_path)
    rig.source = rig.build()
    with pytest.raises(m.LaneDInputsError) as e:
        rig.source(h.B1)
    h.assert_inputs_error(e.value, "public_unavailable")


def test_a_miners_public_fault_is_nan_on_every_public_window(tmp_path):
    rig0 = h.Rig(tmp_path / "probe")
    x = rig0.fx["x"]
    rig, _ = _rig(tmp_path / "r", fault=x)
    got = rig.source(h.B1)
    rows = [r for per in got.public_scores["scores"][x].values() for r in per]
    assert rows and all(np.isnan(r["crps"]) and np.isnan(r["mase"]) for r in rows)


def test_a_bars_public_fault_fails_closed(tmp_path):
    m = _codes()
    rig0 = h.Rig(tmp_path / "probe")
    rig, _ = _rig(tmp_path / "r", fault=rig0.fx["house"]["digest"])
    with pytest.raises(m.LaneDInputsError) as e:
        rig.source(h.B1)
    h.assert_inputs_error(e.value, "public_unavailable")


def test_drops_that_differ_between_digests_fail_closed(tmp_path):
    m = _codes()
    rig0 = h.Rig(tmp_path / "probe")
    rig, _ = _rig(tmp_path / "r", drop_for=rig0.fx["x"])
    with pytest.raises(m.LaneDInputsError) as e:
        rig.source(h.B1)
    h.assert_inputs_error(e.value, "public_unavailable")


def test_the_eval_host_scores_the_drawn_public_windows(tmp_path, monkeypatch):
    """The eval host's end: it reads the drawn series from its mirror (here a
    stand-in for the pyarrow reader), forecasts them at the entry's context
    and scores each window with the lane D per-window API."""
    fc = h.forecasts_mod()
    assert hasattr(fc, "public_scores_entry"), (
        "F4: cascade.eval.lane_d_forecasts has no public_scores_entry (the host's public end)")
    from cascade.eval.lane_d_scorer import score_window
    from cascade.validator import lane_d_public

    rng = np.random.default_rng(5)
    wins = [{"window_id": f"rmisc:s{i}:200:h8", "series_id": f"s{i}", "source": "rmisc",
             "family": "fam", "freq": "H", "seasonal_period": 24,
             "history": rng.random(300) + 1.0, "target": rng.random(8) + 1.0, "channels": None}
            for i in range(3)]

    def fake_read(draw, *, index_dir, data_root, block_hash, max_channels):
        assert str(index_dir).endswith("rmisc/index") and str(data_root).endswith("rmisc/data")
        return list(wins), [{"window_id": "rmisc:gone:0:h8", "reason": "public_short_history"}]

    monkeypatch.setattr(lane_d_public, "read_public_windows", fake_read)
    q = np.sort(rng.random((3, 8, 9)) + 1.0, axis=-1)
    seen = {}

    def forecast(ckpt, histories, *, context, horizon, contexts, device):
        seen["lens"] = [np.shape(x)[-1] for x in histories]
        return q

    class Cache:
        def get(self, digest):
            return tmp_path

    got = fc.public_scores_entry(Cache(), "d" * 64, [{"source": "rmisc", "windows": []}],
                                 public_root=tmp_path, context=128, horizon=8,
                                 contexts=(128,), block_hash=None, max_channels=32,
                                 forecast=forecast)
    assert seen["lens"] == [128, 128, 128], "each history is cut to the context"
    assert got["dropped"] == {"rmisc": [{"window_id": "rmisc:gone:0:h8",
                                         "reason": "public_short_history"}]}
    rows = got["scores"]["rmisc"]
    assert [r["window_id"] for r in rows] == [w["window_id"] for w in wins]
    for r, w, qq in zip(rows, wins, q, strict=True):
        c, m_ = score_window(qq, w["target"], w["history"], 24)
        assert np.isclose(r["crps"], c) and np.isclose(r["mase"], m_)


# ── the public half's size rule (owner 2026-11-30) ──────────────────────────


def _lp():
    from cascade.validator import lane_d_public

    assert hasattr(lane_d_public, "keep_public"), (
        "the public half has no size rule (owner 2026-11-30: exactly 5000 windows, split by "
        "the sources' number of series)")
    return lane_d_public


def test_the_host_is_asked_for_the_judged_set_only(tmp_path):
    """The box sends the size rule with the request (the total and each
    source's number of series), so the host forecasts the judged set and
    nothing else. A host on the release before the rule ignores the field."""
    lp = _lp()
    from cascade.eval.lane_d_public_index import iter_index

    rig, indexes = _rig(tmp_path)
    rig.source(h.B1)
    series = {s: sum(1 for _ in iter_index(indexes[s])) for s in sorted(indexes)}
    assert rig.eval_host.public_calls
    for c in rig.eval_host.public_calls:
        assert c["keep"] == {"schema": "lane-d-public-keep/1", "total": 5000,
                             "series": series}, c["keep"]
        assert lp.draw_series(c["draws"]) == series, "the counts are the draw's own"


def test_the_ssh_request_carries_the_size_rule(tmp_path):
    """SSHEvalHost.public_scores puts ``keep`` in the request it sends; a
    call without one sends no such field (the request an older box sends)."""
    _lp()
    import json
    from types import SimpleNamespace

    from cascade.eval.lane_d_forecasts import PUBLIC_REPLY_SCHEMA

    m = h.inputs_mod()
    hosts = tmp_path / "hosts.toml"
    hosts.write_text('[[host]]\nname = "laned-eval"\nhost = "10.0.0.9"\nstage = "final"\n',
                     encoding="utf-8")
    sent = []

    def run(argv, *, input, capture_output, timeout, check):
        if "hello" in argv[-1].split():
            out = json.dumps(h.hello())
        else:
            sent.append(json.loads(input.decode("utf-8")))
            out = json.dumps({"schema": PUBLIC_REPLY_SCHEMA, "ok": True, "scores": {},
                              "dropped": {}})
        return SimpleNamespace(returncode=0, stdout=out.encode(), stderr=b"")

    host = m.SSHEvalHost(hosts, cache_dir="/c", budget_bytes=10, contexts=h.CONTEXTS, run=run)
    host.hello()
    keep = {"schema": "lane-d-public-keep/1", "total": 5000,
            "series": {"gift_eval_pretrain": 22, "rmisc": 9}}
    args = {"context": 128, "horizon": 8, "draws": [], "block_hash": "0x00", "max_channels": 4}
    host.public_scores("d" * 64, **args, keep=keep)
    host.public_scores("d" * 64, **args)
    assert len(sent) == 2
    assert sent[0]["keep"] == keep and "keep" not in sent[1]


def _host_windows(n_gift: int, n_rmisc: int):
    rng = np.random.default_rng(11)
    return {src: [{"window_id": f"{src}:s{i}:200:h8", "series_id": f"s{i}", "source": src,
                   "family": "fam", "freq": "H", "seasonal_period": 24,
                   "history": rng.random(300) + 1.0, "target": rng.random(8) + 1.0,
                   "channels": None} for i in range(n)]
            for src, n in (("gift_eval_pretrain", n_gift), ("rmisc", n_rmisc))}


def test_the_eval_host_forecasts_only_the_judged_set(tmp_path, monkeypatch):
    lp = _lp()
    fc = h.forecasts_mod()
    wins = _host_windows(9, 7)
    gone = {"gift_eval_pretrain": [{"window_id": "gift_eval_pretrain:gone:0:h8",
                                    "reason": "public_short_history"}], "rmisc": []}

    def fake_read(draw, *, index_dir, data_root, block_hash, max_channels):
        return list(wins[draw["source"]]), list(gone[draw["source"]])

    monkeypatch.setattr(lp, "read_public_windows", fake_read)
    asked: list[int] = []

    def forecast(ckpt, histories, *, context, horizon, contexts, device):
        asked.append(len(histories))
        return np.sort(np.random.default_rng(3).random((len(histories), 8, 9)) + 1.0, axis=-1)

    class Cache:
        def get(self, digest):
            return tmp_path

    draws = [{"source": s, "windows": []} for s in sorted(wins)]
    bh = "0x" + "a1" * 32
    series = {"gift_eval_pretrain": 3, "rmisc": 1}

    def run(**kw):
        asked.clear()
        return fc.public_scores_entry(Cache(), "d" * 64, draws, public_root=tmp_path,
                                      context=128, horizon=8, contexts=(128,), block_hash=bh,
                                      max_channels=32, forecast=forecast, **kw)

    every = run()
    assert sum(asked) == 16, "without the rule (an older validator) every window is scored"
    got = run(keep={"total": 8, "series": series})
    assert sum(asked) == 8, "the host forecasts the judged set only"
    alive = [w for src in sorted(wins) for w in wins[src]]
    kept, _ = lp.keep_public(alive, boundary_block_hash=bh, series=series, total=8)
    want = sorted(w["window_id"] for w in kept)
    rows = [r for src in sorted(got["scores"]) for r in got["scores"][src]]
    assert sorted(r["window_id"] for r in rows) == want
    assert sum(r["window_id"].startswith("gift") for r in rows) == 6      # 3 : 1 of 8
    # the drops stay the data drops: the validator re-derives the set from them
    assert got["dropped"] == every["dropped"] == gone
    # a kept window's score is the score it has when every window is scored
    full = {r["window_id"]: r for src in every["scores"] for r in every["scores"][src]}
    assert all(set(r) == set(full[r["window_id"]]) for r in rows)


def test_a_malformed_size_rule_is_a_malformed_request():
    _lp()
    fc = h.forecasts_mod()
    assert hasattr(fc, "_keep_field"), "the host does not read the request's size rule"
    draws = [{"source": "gift_eval_pretrain"}, {"source": "rmisc"}]
    good = {"schema": "lane-d-public-keep/1", "total": 5000,
            "series": {"gift_eval_pretrain": 3_356_339, "rmisc": 241_950}}
    bh = "0x" + "a1" * 32
    assert fc._keep_field({"keep": good, "block_hash": bh}, draws) == {
        "total": 5000, "series": good["series"]}
    assert fc._keep_field({"block_hash": bh}, draws) is None, "an older validator sends none"
    for bad in ({**good, "schema": "lane-d-public-keep/2"}, {**good, "total": 0},
                {**good, "total": True}, {**good, "total": 5000.0},
                {**good, "series": {"rmisc": 5}},
                {**good, "series": {"gift_eval_pretrain": -1, "rmisc": 5}},
                {**good, "series": {"gift_eval_pretrain": 0, "rmisc": 0}},
                {**good, "series": {"gift_eval_pretrain": 1.5, "rmisc": 5}}, [good], "5000"):
        with pytest.raises(ValueError):
            fc._keep_field({"keep": bad, "block_hash": bh}, draws)
    with pytest.raises(ValueError):
        fc._keep_field({"keep": good, "block_hash": None}, draws)
