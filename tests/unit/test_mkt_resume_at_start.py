"""A validator restart must not make lane C (MarketCast) wait for the next
settlement: the saved rounds that still lack a report are queued on the first
poll and the offloaded publish run starts at once (owner 2026-11-29 — a
restart at 00:02 left the judge idle until the 01:27 settlement)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from cascade.shared.lane_c import LaneCState
from cascade.validator.marketcast import MarketCastMixin, current_ctx

MAIN = "5MainValidatorHotkey"


class _Store:
    def __init__(self):
        self.objs = {}

    def get_text(self, key):
        from cascade.shared.hippius import ObjectNotFound

        if key not in self.objs:
            raise ObjectNotFound(key)
        return self.objs[key]


def _validator(monkeypatch, backlog, *, me=MAIN, hosts="mkt_hosts.toml", active=True):
    import cascade.shared.config as config

    monkeypatch.setattr(config, "effective_epoch_blocks", lambda rnd, b: 900)

    class V(MarketCastMixin):
        pass

    v = V()
    v.cfg = SimpleNamespace(
        round=None, lane_c=None,
        netconfig=SimpleNamespace(owner_hotkey=MAIN),
        marketcast=SimpleNamespace(active=lambda b: active))
    v.bench_signer = SimpleNamespace(hotkey=SimpleNamespace(ss58_address=me))
    v.mkt_eval_hosts = hosts
    st = LaneCState(mkt_backlog=list(backlog))
    v._lane_c = lambda: st
    v.store = _Store()
    v._mkt_store = lambda: v.store
    v.runs = []
    v._mkt_publish_remote = lambda todo, holders: v.runs.append(
        [i["round_id"] for i in todo]) or 0
    return v


def _item(rid, *, arbiter=""):
    return {"round_id": rid, "block": 9000, "created_block": 9001, "candidates": [{"x": 1}],
            "arbiter": arbiter, "age": 3}


def test_restart_starts_the_saved_rounds_at_once(monkeypatch):
    v = _validator(monkeypatch, [_item("R1"), _item("R2", arbiter="absent"), _item("R3")])
    v.store.objs[current_ctx(None).report_key("R3")] = "signed-report"   # already published
    assert v._mkt_resume_at_start(9100) == 1
    rec = v.__dict__["_mkt_pub_retry"]["mkt"]
    assert [i["round_id"] for i in rec["todo"]] == ["R1"]
    assert rec["until"] == 9900 and rec["retry_at"] == 0.0
    # the very next poll tick starts the run — no settlement needed
    assert v._mkt_retry_tick(9100)
    v.__dict__["_mkt_pub_thread"].join(5)
    assert v.runs == [["R1"]]
    # once per process: a later poll queues nothing again
    v.__dict__.pop("_mkt_pub_retry", None)
    assert v._mkt_resume_at_start(9101) == 0 and not v.__dict__.get("_mkt_pub_retry")


def test_the_saved_state_is_not_changed(monkeypatch):
    backlog = [_item("R1")]
    v = _validator(monkeypatch, backlog)
    assert v._mkt_resume_at_start(9100) == 1
    v.__dict__["_mkt_pub_retry"]["mkt"]["todo"][0]["candidates"].append("mutated")
    assert v._lane_c().mkt_backlog == [_item("R1")]


@pytest.mark.parametrize("kw", [{"me": "5SomeOtherValidator"}, {"hosts": None},
                                {"active": False}])
def test_only_the_main_validator_with_a_pod_resumes(monkeypatch, kw):
    v = _validator(monkeypatch, [_item("R1")], **kw)
    assert v._mkt_resume_at_start(9100) == 0
    assert not v.__dict__.get("_mkt_pub_retry")


def test_nothing_saved_queues_nothing(monkeypatch):
    v = _validator(monkeypatch, [])
    assert v._mkt_resume_at_start(9100) == 0
    assert not v.__dict__.get("_mkt_pub_retry")


def test_a_record_a_settlement_queued_first_is_kept(monkeypatch):
    v = _validator(monkeypatch, [_item("R1")])
    mine = {"todo": [_item("R9")], "holders": {}, "ctx": current_ctx(v.cfg), "attempt": 2,
            "retry_at": 5.0, "until": 9900}
    v.__dict__["_mkt_pub_retry"] = {"mkt": mine}
    assert v._mkt_resume_at_start(9100) == 0
    assert v.__dict__["_mkt_pub_retry"]["mkt"] is mine


def test_an_unreadable_state_never_raises(monkeypatch):
    v = _validator(monkeypatch, [_item("R1")])

    def boom():
        raise RuntimeError("state torn")

    v._lane_c = boom
    assert v._mkt_resume_at_start(9100) == 0
    assert v._mkt_resume_at_start(9100) == 0          # and it is not tried again


def test_the_first_poll_resumes_and_ticks():
    """The poll hook: the first poll queues the saved rounds and starts the
    run in the same pass; later polls read the head only while a record waits."""
    from cascade.validator.loop import ValidatorRunner

    calls = []

    class Fake:
        def _mkt_resume_at_start(self, head):
            calls.append(("resume", head))
            self.__dict__["_mkt_resume_done"] = True
            self.__dict__["_mkt_pub_retry"] = {"mkt": {}}
            return 1

        def _mkt_retry_tick(self, head):
            calls.append(("tick", head))
            self.__dict__["_mkt_pub_retry"] = {}
            return True

    heads = []

    def current_block():
        heads.append(1)
        return 9100

    f, client = Fake(), SimpleNamespace(current_block=current_block)
    ValidatorRunner._mkt_retry_poll(f, client)
    assert calls == [("resume", 9100), ("tick", 9100)] and len(heads) == 1
    ValidatorRunner._mkt_retry_poll(f, client)         # nothing waits: nothing is read
    assert len(calls) == 2 and len(heads) == 1


def test_the_resume_judges_under_the_adopted_overlay(monkeypatch):
    """2026-12-17: the resume took the BASE file's [marketcast] (48 windows /
    cell) while overlay #17 set 4 — the fold refused the rows' draw and the
    judge was re-run a settlement later. The resume uses cfg_at(head)."""
    v = _validator(monkeypatch, [_item("R1")])
    overlay_mc = SimpleNamespace(active=lambda b: True, backtest_windows_per_cell=4)
    seen = []

    def cfg_at(b):
        seen.append(b)
        return SimpleNamespace(round=None, lane_c=None, netconfig=v.cfg.netconfig,
                               marketcast=overlay_mc)

    v.cfg_at = cfg_at
    assert v._mkt_resume_at_start(9100) == 1
    assert seen == [9100]
    assert v.__dict__["_mkt_pub_retry"]["mkt"]["ctx"].mc is overlay_mc
