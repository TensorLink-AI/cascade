"""Owner 2026-12-03: miner entries revealed in the same settlement period
(``submission_period``) are ONE cohort on the windows they all share (the
intersection of their frozen sets), so the max-T band corrects across them;
the group is held together (all ``pending_floor``) until that overlap meets
the floors. Entries of different periods keep their own cohorts. Pure
python: eligibility, the draw and the window records are stubbed."""

from __future__ import annotations

from types import SimpleNamespace

from cascade.validator import lane_d, lane_d_frozen

P = lane_d.SETTLEMENT_PERIOD_BLOCKS


def _cfg(**kw):
    base = dict(min_windows=2, min_clusters=1, max_source_share=1.0,
                min_fresh_window_share=0.0, max_windows_per_settlement=100)
    base.update(kw)
    return SimpleNamespace(**base)


def _frozen(ids, frozen=True):
    ids = sorted(ids)
    return {"frozen": frozen, "window_ids": ids, "sources": {i: "src" for i in ids},
            "set_sha256": lane_d_frozen.set_sha256(ids), "seed": "old", "t_max": 10}


def _run(monkeypatch, jobs, *, need, floored=frozenset(), pub=lambda d: True):
    """``need``: the draw passes iff it holds at least ``need`` windows."""
    def advance(rec, *a, reopen=False, **k):
        return rec["frozen_set"]
    monkeypatch.setattr(lane_d, "_advance_member", advance)

    def cohort_set(pools_, members, bars, king_ts, recs, *a, **k):
        ids = set.intersection(*(set(recs[m]["frozen_set"]["window_ids"]) for m in members))
        return [({"window_id": i, "source": "src"}, {"sha256": "p"}, None)
                for i in sorted(ids)], {}
    monkeypatch.setattr(lane_d, "_cohort_set", cohort_set)
    monkeypatch.setattr(lane_d, "_seen_set", lambda *a, **k: [])
    monkeypatch.setattr(lane_d, "_same_record", lambda c, *a, **k: c)

    def drawn(picked, cfg_, bh, budget, seen=()):
        picked = picked[:max(0, int(budget))]
        return picked, {"n": len(picked)}, len(picked) >= need
    monkeypatch.setattr(lane_d, "_drawn", drawn)
    monkeypatch.setattr(lane_d, "_window_record", lambda w, *a, **k: {"id": w["window_id"]})
    forecasts = {"K": {}, **{j[2][0]: {} for j in jobs}}
    return list(lane_d._cohort_plan(
        jobs, king_ts_of=lambda kd: 5, pools=[], forecasts=forecasts, cfg=_cfg(), picks={},
        block_hash="h", cap_seed="seed", pub_ready=pub, pinned={}, windows_out={},
        floored=floored))


def _job(m, ids, block, stage="first", house=False, frozen=True):
    rec = {"reveal_ts": block * 12, "reveal_block": block, "frozen_set": _frozen(ids, frozen)}
    return ("K", stage, [m], {m: rec}, house)


def _cohorts(steps):
    return [(s[3], sorted(w["window_id"] for w, _, _ in s[11])) for s in steps if s[0] == "cohort"]


def _skips(steps):
    return [(s[1], s[2]) for s in steps if s[0] == "skip"]


def test_submission_period_is_by_reveal_block():
    assert lane_d.submission_period({"reveal_block": 10 * P + 1}) == 10
    assert lane_d.submission_period({"reveal_block": 11 * P}) == 10
    assert lane_d.submission_period({"reveal_block": 11 * P + 1}) == 11
    assert lane_d.submission_period({"reveal_ts": 3 * 3600}) == 0


def test_same_period_members_share_one_cohort_on_the_overlap(monkeypatch):
    b = 100 * P
    jobs = [_job("a", "pqrstu", b + 10), _job("b", "rstu", b + 300), _job("c", "stuv", b + 800)]
    steps = _run(monkeypatch, jobs, need=2)
    assert _cohorts(steps) == [(["a", "b", "c"], ["s", "t", "u"])]
    assert _skips(steps) == []


def test_short_overlap_holds_the_whole_group(monkeypatch):
    b = 100 * P
    jobs = [_job("a", "pqrstu", b + 10), _job("b", "rstu", b + 300), _job("c", "uvwx", b + 800)]
    steps = _run(monkeypatch, jobs, need=2)
    assert _cohorts(steps) == []
    assert _skips(steps) == [("a", "pending_floor"), ("b", "pending_floor"),
                             ("c", "pending_floor")]


def test_an_unfrozen_member_holds_its_group(monkeypatch):
    b = 100 * P
    jobs = [_job("a", "pqrs", b + 10), _job("b", "pqrs", b + 20, frozen=False)]
    steps = _run(monkeypatch, jobs, need=2)
    assert _cohorts(steps) == []
    assert sorted(_skips(steps)) == [("a", "pending_floor"), ("b", "pending_floor")]


def test_different_periods_keep_their_own_cohorts(monkeypatch):
    jobs = [_job("a", "pqrstu", 100 * P + 10), _job("b", "rstu", 101 * P + 10)]
    steps = _run(monkeypatch, jobs, need=2)
    assert _cohorts(steps) == [(["a"], ["p", "q", "r", "s", "t", "u"]),
                               (["b"], ["r", "s", "t", "u"])]


def test_an_older_period_group_does_not_wait_for_a_newer_one(monkeypatch):
    jobs = [_job("a", "pqrs", 100 * P + 10), _job("b", "pqrs", 100 * P + 20),
            _job("c", "wxyz", 101 * P + 10), _job("d", "zz", 101 * P + 20)]
    steps = _run(monkeypatch, jobs, need=2)
    assert _cohorts(steps) == [(["a", "b"], ["p", "q", "r", "s"])]
    assert sorted(_skips(steps)) == [("c", "pending_floor"), ("d", "pending_floor")]


def test_house_and_other_stage_stay_separate(monkeypatch):
    b = 100 * P
    jobs = [_job("a", "pqrs", b + 10), _job("b", "pqrst", b + 20, stage="confirm"),
            _job("h", "pqrs", b + 30, house=True)]
    steps = _run(monkeypatch, jobs, need=2)
    assert [c[0] for c in _cohorts(steps)] == [["a"], ["b"], ["h"]]
