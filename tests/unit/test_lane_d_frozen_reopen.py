"""A frozen lane D set whose W5j draw misses the floors reopens and redraws
in the same settlement; union ids no loaded pool admits never count toward
the freeze floors. Pure python: the §1.3 verdicts and the draw are stubbed."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from cascade.validator import lane_d, lane_d_frozen
from cascade.validator.lane_d_frozen import advance_frozen_set


def _cfg(**kw):
    base = dict(min_windows=4, min_clusters=1, max_source_share=1.0,
                min_fresh_window_share=0.5, max_windows_per_settlement=100)
    base.update(kw)
    return SimpleNamespace(**base)


def _pool(name, ids, embargo=()):
    return {"sha256": name, "windows": [
        {"window_id": i, "source": "src", "_emb": i in embargo} for i in ids]}


@pytest.fixture(autouse=True)
def _verdicts(monkeypatch):
    def fake(pool, *, t_entry, t_king, cfg):
        for w in pool["windows"]:
            yield SimpleNamespace(eligible=True, embargo_window=w["_emb"], reason=None)
    monkeypatch.setattr(lane_d_frozen, "eligible_windows", fake)


def _frozen(ids, emb=()):
    ids = sorted(ids)
    out = {"frozen": True, "window_ids": ids, "sources": {i: "src" for i in ids},
           "set_sha256": lane_d_frozen.set_sha256(ids), "seed": "old", "t_max": 10}
    if emb:
        out["embargo_ids"] = sorted(emb)
    return out


def test_reopen_flag_grows_frozen_set():
    cfg = _cfg()
    prog = _frozen(["a", "b", "c", "d"])
    pools = [_pool("p1", ["a", "b", "c", "d"]), _pool("p2", ["e", "f"])]
    same = advance_frozen_set(prog, pools, t_entry=1, t_king=1, cfg=cfg, seed="s")
    assert same == prog
    out = advance_frozen_set(prog, pools, t_entry=1, t_king=1, cfg=cfg, seed="s", reopen=True)
    assert out["frozen"] and out["seed"] == "s"
    assert out["window_ids"] == ["a", "b", "c", "d", "e", "f"]


def test_absent_ids_do_not_count_to_floors_on_reopen():
    cfg = _cfg(min_fresh_window_share=0.0)
    # frozen on 4 ids, of which only "a" is admitted by a loaded pool
    prog = _frozen(["a", "x1", "x2", "x3"])
    out = advance_frozen_set(prog, [_pool("p", ["a"])], t_entry=1, t_king=1, cfg=cfg,
                             seed="s", reopen=True)
    assert not out["frozen"]
    assert out["window_ids"] == ["a", "x1", "x2", "x3"]  # the union is kept
    out = advance_frozen_set(out, [_pool("p", ["a", "b", "c", "d"])], t_entry=1, t_king=1,
                             cfg=cfg, seed="s", reopen=True)
    assert out["frozen"] and out["window_ids"] == ["a", "b", "c", "d"]


def _plan(monkeypatch, pools, rec, cfg, drawable, windows_out=None):
    """Run ``_cohort_plan`` for one miner member; the draw passes iff the
    member's frozen set holds ``drawable`` (a set of ids) entirely."""
    def cohort_set(pools_, members, bars, king_ts, recs, *a, **k):
        ids = set.intersection(*(set(recs[m]["frozen_set"]["window_ids"]) for m in members))
        return [({"window_id": i, "source": "src"}, {"sha256": "p"}, None)
                for i in sorted(ids)], {}
    monkeypatch.setattr(lane_d, "_cohort_set", cohort_set)
    monkeypatch.setattr(lane_d, "_seen_set", lambda *a, **k: [])
    monkeypatch.setattr(lane_d, "_same_record", lambda c, *a, **k: c)
    draws = []

    def drawn(picked, cfg_, bh, budget, seen=()):
        picked = picked[:max(0, int(budget))]
        ids = {w["window_id"] for w, _, _ in picked}
        draws.append(sorted(ids))
        return picked, {"n": len(ids)}, drawable <= ids
    monkeypatch.setattr(lane_d, "_drawn", drawn)
    monkeypatch.setattr(lane_d, "_window_record", lambda w, *a, **k: {"id": w["window_id"]})
    jobs = [("K", "first", ["m"], {"m": rec}, False)]
    steps = list(lane_d._cohort_plan(
        jobs, king_ts_of=lambda kd: 5, pools=pools, forecasts={"K": {}, "m": {}}, cfg=cfg,
        picks={}, block_hash="h", cap_seed="seed2", pub_ready=lambda d: True, pinned={},
        windows_out={} if windows_out is None else windows_out))
    return steps, draws


def test_short_draw_reopens_and_passes_with_newer_pool(monkeypatch):
    cfg = _cfg()
    rec = {"reveal_ts": 10, "frozen_set": _frozen(["a", "b", "c", "d"])}
    pools = [_pool("p1", ["a", "b", "c", "d"]), _pool("p2", ["e", "f", "g"])]
    steps, draws = _plan(monkeypatch, pools, rec, cfg, drawable={"e", "f"})
    assert [s[0] for s in steps] == ["cohort"]
    assert len(draws) == 2 and draws[1] == ["a", "b", "c", "d", "e", "f", "g"]
    fs = rec["frozen_set"]
    assert fs["frozen"] and fs["seed"] == "seed2" and fs["t_max"] == 10


def test_short_draw_no_new_windows_stays_pending_deterministic(monkeypatch):
    cfg = _cfg()
    pools = [_pool("p1", ["a", "b", "c", "d"])]
    outs = []
    for _ in range(2):
        rec = {"reveal_ts": 10, "frozen_set": _frozen(["a", "b", "c", "d"])}
        steps, draws = _plan(monkeypatch, pools, rec, cfg, drawable={"zz"})
        assert [(s[0], s[2]) for s in steps] == [("skip", "pending_floor")]
        assert len(draws) == 2  # one redraw, no loop
        outs.append(copy.deepcopy(rec["frozen_set"]))
    assert outs[0] == outs[1]
    assert outs[0]["frozen"] and outs[0]["seed"] == "seed2"


def test_budget_shortfall_does_not_reopen(monkeypatch):
    cfg = _cfg()
    prog = _frozen(["a", "b", "c", "d"])
    rec = {"reveal_ts": 10, "frozen_set": copy.deepcopy(prog)}
    pools = [_pool("p1", ["a", "b", "c", "d"]), _pool("p2", ["e"])]
    # earlier cohorts spent 98 of the 100-window settlement budget
    spent = {f"o{i:03d}": {} for i in range(98)}
    steps, _ = _plan(monkeypatch, pools, rec, cfg, drawable={"d"}, windows_out=spent)
    assert [(s[0], s[2]) for s in steps] == [("skip", "pending_floor")]
    assert rec["frozen_set"]["window_ids"] == prog["window_ids"]
