"""Lane B judging pause (owner 2026-12-28 ~23:55, "Pause lane B crowns"):
``[lane_b_arch] judging_paused``. Torch-free."""

from __future__ import annotations

import contextlib
from dataclasses import replace
from types import SimpleNamespace

import pytest

from cascade.laneb_arch import SLOT
from cascade.laneb_arch.config import ArchConfig, load_arch_config
from cascade.laneb_arch.crown import fold
from cascade.laneb_arch.jobs import Ledger, defence_key, job_key, lineage_key
from cascade.laneb_arch.runtime import ArchRuntime
from cascade.laneb_arch.service import ArchEntry, plan_jobs
from cascade.shared.lane_b import LaneBState
from tests.unit.test_laneb_arch_dispatch import _dispatcher, _entry, _job
from tests.unit.test_laneb_arch_reference import (
    KA,
    RD,
    REF_KEY,
    TERMS,
    _crowned,
    _judged,
    _lane_b_ns,
    _lost_defence,
    _ref_bar,
)
from tests.unit.test_laneb_arch_service import KD, _data

# ── the knob: default, loader parse, round trip, refusal ────────────────────


def test_default_is_off_and_the_loader_parses_it(tmp_path):
    assert ArchConfig().judging_paused is False
    p = tmp_path / "laneb_arch.toml"
    p.write_text("[lane_b_arch]\njudging_paused = true\n")
    assert load_arch_config(p).judging_paused is True
    p.write_text("[lane_b_arch]\njudging_paused = false\n")
    assert load_arch_config(p).judging_paused is False
    p.write_text("[lane_b_arch]\n")
    assert load_arch_config(p).judging_paused is False


def test_a_non_bool_is_refused(tmp_path):
    p = tmp_path / "laneb_arch.toml"
    p.write_text('[lane_b_arch]\njudging_paused = "yes"\n')
    with pytest.raises(ValueError, match="judging_paused"):
        load_arch_config(p)
    with pytest.raises(ValueError, match="judging_paused"):
        ArchConfig(judging_paused=1)


# ── planning ────────────────────────────────────────────────────────────────


def test_plan_jobs_plans_nothing_while_paused(tmp_path):
    live, _ = _data()
    e1 = ArchEntry("h1", "c1", 1, 1000, tmp_path, "1" * 64)
    kw = dict(settlement=9680400, boundary_ts=1000 + 25 * 3600, block_hash="0x1",
              bar=_ref_bar(tmp_path), terms=TERMS, live_for=lambda e, t: live,
              param_cap=1100, lane_d_params=1000, defence_live=live,
              king_hotkey="hkA", king_uid=3)
    from tests.unit.test_laneb_arch_service import CFG

    st = LaneBState()
    paused = replace(CFG, judging_paused=True)
    assert plan_jobs(st, [e1], cfg=paused, **kw) == [] and st.arch_jobs == {}
    # unpaused, the same call plans the job (the pause is the only difference)
    assert plan_jobs(st, [e1], cfg=CFG, **kw) == [job_key(9680400, "1" * 64, RD)]


# ── the ledger: open jobs abandoned as infra, entries stay open ─────────────


def test_pause_abandon_closes_open_jobs_uncharged_and_keeps_the_entry_open():
    st = LaneBState()
    led = Ledger(st)
    keys = {}
    for status, ch in (("queued", "1"), ("running", "2"), ("failed", "3"),
                       ("judged", "4"), ("folded", "5"), ("refused", "6")):
        k = job_key(900, ch * 64, RD)
        led.ensure(k, hotkey="hk" + ch, uid=1, reveal_ts=1, king_kind="reference")
        st.arch_jobs[k]["status"] = status
        keys[status] = k
    dk = defence_key(900, KA, KD)
    led.ensure(dk, hotkey="hkA", uid=3, reveal_ts=1, king_kind="lane_d")
    lk = lineage_key("7" * 64)
    led.record_lineage_vacate("7" * 64, settlement=900, hotkey="h", coldkey="c", uid=1,
                              reveal_ts=1, record={"parent": "8" * 64})
    out = led.pause_abandon()
    assert sorted(out) == sorted([keys["queued"], keys["running"], keys["failed"], dk])
    for s in ("queued", "running", "failed"):
        j = st.arch_jobs[keys[s]]
        assert j["status"] == "abandoned" and "judging_paused" in j["error"]
        assert not led.entry_done(j["entry_digest"], RD)            # still open
        assert led.open_for(hotkey=j["hotkey"]) == 0                  # not rate-limited
    assert st.arch_jobs[dk]["status"] == "abandoned"
    for s in ("judged", "folded", "refused"):
        assert st.arch_jobs[keys[s]]["status"] == s                   # untouched
    assert st.arch_jobs[lk]["status"] == "refused" and st.arch_jobs[lk]["vacate"]
    assert led.pause_abandon() == []                                   # idempotent


# ── the dispatcher: no plan, no rent, pods terminated ───────────────────────


def _paused(d):
    d.rt = SimpleNamespace(cfg=ArchConfig(live_windows=60, max_attempts=2,
                                          judging_paused=True), state_dir=d.rt.state_dir)
    return d


def test_a_paused_boundary_plans_rents_and_calls_nothing(tmp_path):
    def run_job(ctx, key):
        raise AssertionError("no job runs while paused")

    v, d = _dispatcher(tmp_path, [_entry(tmp_path, "a")], run_job=run_job)
    _paused(d)
    d.prepare = lambda *a: (_ for _ in ()).throw(AssertionError("no prepare"))
    d.chain_factory = lambda: (_ for _ in ()).throw(AssertionError("no chain read"))
    k = job_key(900, "b" * 64, RD)                          # planned before the pause
    _job(v.state, k, "queued")
    v.state.arch_jobs[k]["pod"] = {"pod_id": "pod-q", "host": "h", "port": 22}
    killed = []
    d.provider = SimpleNamespace(terminate=killed.append)
    assert d.run_boundary(900) == []
    assert v.state.arch_jobs[k]["status"] == "abandoned"
    assert killed == ["pod-q"] and v.state.arch_jobs[k]["pod"]["terminated"] is True
    assert d.host.requests == []                            # no eval-host call
    assert d.submit(1800)
    d._thread.join(5)
    assert d.last_done() == 1800                            # the boundary is done, not retried


def test_reconcile_abandons_the_running_job_and_terminates_its_pod(tmp_path):
    v, d = _dispatcher(tmp_path, [], run_job=None)
    _paused(d)
    k = job_key(900, "a" * 64, RD)
    _job(v.state, k, "running")
    v.state.arch_jobs[k]["pod"] = {"pod_id": "pod-1", "host": "h", "port": 22}
    q = job_key(900, "c" * 64, RD)
    _job(v.state, q, "queued")
    j = job_key(900, "e" * 64, RD)
    _job(v.state, j, "judged")
    killed = []
    d.provider = SimpleNamespace(terminate=killed.append)
    assert d.reconcile() == 1
    assert killed == ["pod-1"]
    assert v.state.arch_jobs[k]["status"] == "abandoned"
    assert "validator restarted" in v.state.arch_jobs[k]["error"]
    assert "judging_paused" in v.state.arch_jobs[k]["error"]
    assert v.state.arch_jobs[q]["status"] == "abandoned"
    assert v.state.arch_jobs[j]["status"] == "judged"        # a verdict is kept


def test_unpaused_reconcile_is_unchanged(tmp_path):
    v, d = _dispatcher(tmp_path, [], run_job=None)
    q = job_key(900, "c" * 64, KD)
    _job(v.state, q, "queued")
    d.provider = SimpleNamespace(terminate=lambda p: None)
    d.reconcile()
    assert v.state.arch_jobs[q]["status"] == "queued"


# ── the fold: no crown, rows stay judged, fold normally after unpause ───────


def test_a_paused_fold_crowns_nothing_and_holds_the_rows():
    st = LaneBState()                                        # vacant slot (burns)
    k = _judged(st, 900, "1" * 64, RD, {"reference_digest": RD})
    rows = fold(st, boundary=900, round_id="r9", lane_d_king_digest="", terms=TERMS,
                reference_digest=RD, paused=True)
    assert rows == [] and SLOT not in st.wins
    assert st.arch_jobs[k]["status"] == "judged" and "folded_at" not in st.arch_jobs[k]
    # a second paused fold changes nothing either
    assert fold(st, boundary=1800, round_id="r18", lane_d_king_digest="", terms=TERMS,
                reference_digest=RD, paused=True) == []
    # unpaused: the held row folds normally at the next boundary and crowns
    rows = fold(st, boundary=2700, round_id="r27", lane_d_king_digest="", terms=TERMS,
                reference_digest=RD)
    assert len(rows) == 1 and rows[0]["crowned"] and rows[0]["stage"] == "verdict"
    assert st.wins[SLOT].rebased_pointer == "1" * 64 and st.wins[SLOT].merge_block == 2700
    assert st.arch_jobs[k]["status"] == "folded"


def test_a_paused_fold_still_vacates_a_king_that_must_go():
    st = _crowned()
    _lost_defence(st, settlement=200)
    k = _judged(st, 300, "1" * 64, KD, {"lane_d_digest": KD})
    rows = fold(st, boundary=300, round_id="r3", lane_d_king_digest=KD, terms=TERMS,
                paused=True)
    assert [r.get("vacated") for r in rows] == ["lost_recheck_vs_lane_d"]
    assert rows[0]["stage"] == "stale" and not rows[0]["passed"]
    assert SLOT not in st.wins and st.arch_jobs[k]["status"] == "judged"
    # a sitting king that is not due a vacate keeps its slot
    st = _crowned()
    assert fold(st, boundary=300, round_id="r3", lane_d_king_digest=KD, terms=TERMS,
                paused=True) == [] and st.wins[SLOT].rebased_pointer == KA


def test_the_validator_fold_passes_the_pause(tmp_path, monkeypatch):
    from cascade.laneb_arch import config as C
    from cascade.validator.lane_b import LaneBMixin

    monkeypatch.setattr(C, "arch_slot_problems", lambda lane_b_cfg: [])

    class Stub(LaneBMixin):
        _lane_b_state = None

        def _settlement_cfg(self, block):
            return contextlib.nullcontext()

    s = Stub()
    s.cfg = SimpleNamespace(lane_b=_lane_b_ns(),
                            validator=SimpleNamespace(state_db_path=str(tmp_path / "v.db")))
    s._laneb_arch_rt = ArchRuntime(cfg=ArchConfig(reference=dict(REF_KEY), judging_paused=True),
                                   state_dir=tmp_path)
    st = s._lane_b()
    k = _judged(st, 900, "1" * 64, RD, {"reference_digest": RD})
    assert s._laneb_arch_fold("r1", 900) == []
    assert SLOT not in st.wins and st.arch_jobs[k]["status"] == "judged"
    s._laneb_arch_rt = ArchRuntime(cfg=ArchConfig(reference=dict(REF_KEY)), state_dir=tmp_path)
    rows = s._laneb_arch_fold("r2", 1800)
    assert len(rows) == 1 and rows[0]["crowned"] and st.wins[SLOT].king_pointer == RD
