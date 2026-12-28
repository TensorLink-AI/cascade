"""Lane B retrospective aug re-test (owner 2026-12-27, cascade/laneb_arch/
retest.py): at the enforce flip the king earning is re-tested ONCE against
the model it beat on the augmentation guard's rule; a failed king is
vacated (its share burns), the throne goes back to the newest earlier king
that passes, else the slot reopens vs the reference; anything that cannot
be computed is retried, never a fail; shadow / off change nothing
(torch-free, no network)."""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.laneb_arch import SLOT
from cascade.laneb_arch import dispatch as D
from cascade.laneb_arch import retest as R
from cascade.laneb_arch.config import ArchConfig, ConsensusTerms
from cascade.laneb_arch.crown import effective_win, fold, sitting_bar, vacate_reason
from cascade.laneb_arch.jobs import Ledger, job_key, retest_key
from cascade.laneb_arch.service import Bar, plan_retest, run_job
from cascade.shared.lane_b import DomainWin, LaneBState
from tests.unit.test_laneb_arch_service import _aug_ctx

REF = "9" * 64
TERMS = ConsensusTerms(gain_margin=0.03, alpha=0.05, tau_domain=0.01, tau_public=0.01,
                       min_target_windows=20, min_target_clusters=4, bootstrap_B=300)
K1, K2, K3 = "1" * 64, "2" * 64, "3" * 64


def _win(d, bar, block, hk):
    return DomainWin(domain=SLOT, hotkey=hk, uid=int(d[0]) + 10, round_id=f"r{block}",
                     merge_block=block, target_lcb=0.05, rebased_pointer=d, king_pointer=bar,
                     targets=(SLOT,))


def _lineage(n=3):
    """K1 beat the reference at 900, K2 beat K1 at 1800, K3 beat K2 at 2700."""
    st = LaneBState()
    for d, bar, b in ((K1, REF, 900), (K2, K1, 1800), (K3, K2, 2700))[:n]:
        st.record(_win(d, bar, b, "hk" + d[0]))
    return st


def _result(st, king, bar, passed, settlement=3600):
    led = Ledger(st)
    k = retest_key(settlement, king, bar)
    led.ensure(k, hotkey="hk", uid=1, reveal_ts=1, king_kind="arch")
    led.start(k, max_attempts=3)
    led.judged(k, {"aug_retest": True, "passed": passed, "reason": "", "king_digest": king,
                   "bar_digest": bar, "settlement": settlement,
                   "guard": {"aug_combined_lcb": 0.05 if passed else -0.02}})
    return k


def _fold(st, b=4500):
    return fold(st, boundary=b, round_id=f"r{b}", lane_d_king_digest="", terms=TERMS,
                reference_digest=REF)


# ── the ledger: a re-test job is never a challenger job ─────────────────────


def test_a_retest_job_never_folds_strikes_or_rate_limits():
    st = _lineage()
    k = retest_key(3600, K3, K2)
    led = Ledger(st)
    job = led.ensure(k, hotkey="hk3", uid=13, reveal_ts=1, king_kind="arch")
    assert job["role"] == "aug_retest" and job["entry_digest"] == K3 and job["king_digest"] == K2
    assert led.open_for(hotkey="hk3") == 0
    led.start(k, max_attempts=3)
    led.judged(k, {"aug_retest": True, "passed": False, "bar_faults": 4})
    assert led.to_fold(10 ** 9) == []
    assert led.bar_strikes(K2) == (0, 0) and not led.entry_done(K3, K2)
    R.start(st, settlement=3600, king=st.wins[SLOT])
    assert not led.entry_done("", "") and led.to_fold(10 ** 9) == []
    json.loads(st.to_json())                        # the state file still serialises


# ── the walk and the fold ───────────────────────────────────────────────────


def test_nothing_runs_without_the_run_record():
    st = _lineage()
    assert R.next_step(st, strikes=3) == ("done", None)
    assert vacate_reason(st, strikes=3, recheck=False) is None
    assert _fold(st) == [] and st.wins[SLOT].rebased_pointer == K3


def test_start_is_once_and_no_king_is_done():
    st = _lineage()
    rec = R.start(st, settlement=3600, king=st.wins[SLOT])
    assert rec["state"] == R.TESTING and rec["king"] == K3
    assert R.start(st, settlement=4500, king=None) is rec          # never rewritten
    empty = LaneBState()
    assert R.start(empty, settlement=3600, king=None)["state"] == R.NO_KING
    assert R.next_step(empty, strikes=3)[0] == "done"


def test_the_sitting_king_is_tested_first_then_earlier_kings_newest_first():
    st = _lineage()
    R.start(st, settlement=3600, king=st.wins[SLOT])
    step, w = R.next_step(st, strikes=3)
    assert step == "test" and w.rebased_pointer == K3 and w.king_pointer == K2
    _result(st, K3, K2, False)
    step, w = R.next_step(st, strikes=3)
    assert step == "test" and w.rebased_pointer == K2       # only because K3 failed
    _result(st, K2, K1, True)
    step, what = R.next_step(st, strikes=3)
    assert step == "decided" and what["keep"].rebased_pointer == K2
    assert [x.rebased_pointer for x in what["failed"]] == [K3]


def test_a_passing_sitting_king_keeps_the_throne_and_gets_an_info_row():
    st = _lineage()
    R.start(st, settlement=3600, king=st.wins[SLOT])
    _result(st, K3, K2, True)
    rec = R.decide(st, settlement=3600, decision=R.next_step(st, strikes=3)[1])
    assert rec["outcome"] == "passed" and rec["reinstate"] == ""
    assert sitting_bar(st, "", reference_digest=REF) == (K3, "arch")
    rows = _fold(st)
    assert [r["stale_reason"] for r in rows] == ["aug_retest"] and not rows[0]["passed"]
    assert rows[0]["aug_retest"]["outcome"] == "passed"
    assert st.wins[SLOT].rebased_pointer == K3 and R.run_record(st)["state"] == R.APPLIED
    assert _fold(st, 5400) == []                    # applied once
    assert all(j["status"] == "folded" for j in st.arch_jobs.values() if j.get("role")
               == "aug_retest")


def test_a_failed_king_is_vacated_and_the_newest_passing_earlier_king_returns():
    st = _lineage()
    R.start(st, settlement=3600, king=st.wins[SLOT])
    _result(st, K3, K2, False)
    _result(st, K2, K1, False)
    _result(st, K1, REF, True)
    rec = R.decide(st, settlement=3600, decision=R.next_step(st, strikes=3)[1])
    assert rec["outcome"] == "failed" and rec["reinstate"] == K1 and rec["failed"] == [K3, K2]
    # decided, not folded: the bar is already K1 (challengers pair against it)
    assert vacate_reason(st, strikes=3, recheck=False) == R.VACATE
    assert sitting_bar(st, "", reference_digest=REF) == (K1, "arch")
    assert effective_win(st, strikes=3, reference_digest=REF).rebased_pointer == K1
    rows = _fold(st)
    assert len(rows) == 1 and rows[0]["vacated"] == R.VACATE and rows[0]["king_digest"] == K3
    info = rows[0]["aug_retest"]
    assert info["reinstated"] == K1 and info["failed"] == [K3, K2]
    assert [r["passed"] for r in info["results"]] == [False, False, True]
    w = st.wins[SLOT]
    assert w.rebased_pointer == K1 and w.merge_block == 900      # its ORIGINAL crown
    assert vacate_reason(st, strikes=3, recheck=False) is None
    json.dumps(rows, allow_nan=False)


def test_every_king_failing_reopens_the_slot_against_the_reference():
    st = _lineage(2)
    R.start(st, settlement=3600, king=st.wins[SLOT])
    _result(st, K2, K1, False)
    _result(st, K1, REF, False)
    R.decide(st, settlement=3600, decision=R.next_step(st, strikes=3)[1])
    assert sitting_bar(st, "", reference_digest=REF) == (REF, "reference")
    rows = _fold(st)
    assert rows[0]["vacated"] == R.VACATE and rows[0]["aug_retest"]["reinstated"] is None
    assert SLOT not in st.wins


def test_an_earlier_king_vacated_for_its_own_cause_is_never_put_back():
    st = _lineage()
    led = Ledger(st)
    led.record_lineage_vacate(K2, settlement=2000, hotkey="hk2", coldkey="c", uid=12,
                              reveal_ts=1, record={"code": "derived_from_private", "parent": K1})
    k = job_key(1000, "4" * 64, K1)                  # K1 could not run as a bar
    led.ensure(k, hotkey="x", uid=1, reveal_ts=1, king_kind="arch")
    led.start(k, max_attempts=3)
    led.bar_faulted(k, "child_died")
    assert [w.rebased_pointer for w in R.walk(st, K3, strikes=3)] == [K3]


def test_a_crown_before_the_outcome_makes_the_run_moot():
    st = _lineage(2)
    R.start(st, settlement=3600, king=st.wins[SLOT])
    _result(st, K2, K1, False)
    _result(st, K1, REF, True)
    R.decide(st, settlement=3600, decision=R.next_step(st, strikes=3)[1])
    st.wins[SLOT] = _win(K3, K2, 4000, "hk3")        # crowned meanwhile (judged under enforce)
    assert _fold(st) == [] and R.run_record(st)["state"] == R.MOOT
    assert st.wins[SLOT].rebased_pointer == K3


def test_the_run_record_survives_a_restart():
    st = _lineage()
    R.start(st, settlement=3600, king=st.wins[SLOT])
    _result(st, K3, K2, False)
    back = LaneBState.from_json(st.to_json())
    step, w = R.next_step(back, strikes=3)
    assert step == "test" and w.rebased_pointer == K2


# ── the job: a king vs the model it beat, on the guard's rule ───────────────


def _retest_ctx(tmp_path, monkeypatch, *, memoriser=False, king_kind="lane_d", mode=None):
    ctx, _key, prov, _ = _aug_ctx(tmp_path, monkeypatch, mode="enforce", memoriser=memoriser,
                                  king_kind=king_kind)
    if mode is not None:
        real = ctx.transport

        def tr(pod):
            t = real(pod)
            t.mode = mode
            return t
        ctx.transport = tr
    bar = "9" * 64 if king_kind == "arch" else ctx.bar.lane_d_digest
    key = retest_key(9680400, "1" * 64, bar)
    Ledger(ctx.state).ensure(key, hotkey="hk", uid=5, reveal_ts=100, king_kind=king_kind)
    return ctx, key, prov


@pytest.mark.parametrize("king_kind", ["lane_d", "arch"])
def test_an_honest_king_passes_and_a_memoriser_fails(tmp_path, monkeypatch, king_kind):
    ctx, key, prov = _retest_ctx(tmp_path / "h", monkeypatch, king_kind=king_kind)
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["aug_retest"] is True and row["passed"] is True
    g = row["guard"]
    assert g["mode"] == "enforce" and g["aug_combined_lcb"] >= 0.03 and g["n_aug"] == 40
    assert g["credit"] == min(g["x_public"], g["x_aug"] / ctx.cfg.aug_credit_div)
    assert prov.terminated == ["pod0"] and Ledger(ctx.state).to_fold(10 ** 12) == []
    json.dumps(row, allow_nan=False)
    ctx, key, _ = _retest_ctx(tmp_path / "m", monkeypatch, memoriser=True, king_kind=king_kind)
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["passed"] is False and row["guard"]["aug_combined_lcb"] < 0.03
    assert "aug combined LCB" in row["reason"]


def test_the_kings_own_fault_is_a_fail(tmp_path, monkeypatch):
    for mode in ("entry_fault", "entry_nan"):
        ctx, key, _ = _retest_ctx(tmp_path / mode, monkeypatch, mode=mode)
        assert run_job(ctx, key) == "judged"
        row = Ledger(ctx.state).get(key)["row"]
        assert row["passed"] is False and row["reason"].startswith("king_fault:")


def test_what_cannot_be_computed_is_retried_never_a_fail(tmp_path, monkeypatch):
    # the bar's own fault, a pod fault, too few aug windows: no row, retried
    for mode in ("bar_fault", "infra"):
        ctx, key, _ = _retest_ctx(tmp_path / mode, monkeypatch, king_kind="arch", mode=mode)
        assert run_job(ctx, key) == "failed"
        job = Ledger(ctx.state).get(key)
        assert job["row"] is None and job["status"] == "failed"
        assert Ledger(ctx.state).bar_strikes("9" * 64) == (0, 0)
    ctx, key, prov = _retest_ctx(tmp_path / "short", monkeypatch)
    ctx.public = ctx.public[:24]                      # no parent left for the aug windows
    assert run_job(ctx, key) == "failed"
    assert Ledger(ctx.state).get(key)["error"].startswith("aug_short") and prov.rented == []


def test_a_refused_king_artifact_is_ours(tmp_path, monkeypatch):
    import cascade.laneb_arch.service as S
    from cascade.laneb_arch.artifact import ArtifactRefused

    ctx, key, prov = _retest_ctx(tmp_path, monkeypatch)

    def refuse(*a, **k):
        raise ArtifactRefused("format_unknown")

    monkeypatch.setattr(S, "check_entry", refuse)
    assert run_job(ctx, key) == "failed"
    assert Ledger(ctx.state).get(key)["status"] == "failed" and prov.rented == []


def test_plan_retest_waits_on_the_floors_and_pins_the_draw(tmp_path):
    from cascade.laneb_arch.windows import window_ids_sha256

    st = _lineage()
    rng = np.random.default_rng(0)
    cands = [{"window_id": f"l{i}", "source": f"s{i % 6}", "series_id": f"x{i}",
              "history": rng.normal(size=8), "target": rng.normal(size=4)} for i in range(60)]
    bar = Bar(lane_d_digest="", lane_d_dir=tmp_path, lane_d_context=4096, lane_d_reveal_ts=0,
              reference_digest=REF)
    cfg = ArchConfig(live_windows=60)
    kw = dict(settlement=3600, block_hash="0xab", king=st.wins[SLOT], bar_digest=K2,
              king_kind="arch", reveal_ts=5, bar=bar, cfg=cfg, terms=TERMS, param_cap=7,
              lane_d_params=3)
    assert plan_retest(st, live=cands[:5], **kw) is None and not st.arch_jobs
    key = plan_retest(st, live=cands, **kw)
    job = st.arch_jobs[key]
    assert key == retest_key(3600, K3, K2) and job["role"] == "aug_retest"
    assert job["pins"]["reference_digest"] == REF and job["pins"]["param_cap"] == 7
    from cascade.laneb_arch.service import live_draw

    ws = live_draw(cands, cfg, settlement=3600, block_hash="0xab", entry_digest=K3,
                   king_digest=K2)
    assert job["pins"]["window_ids_sha256"] == window_ids_sha256(ws)


# ── the dispatcher: dormant off enforce, once, before any challenger ────────


class _V:
    def __init__(self, tmp_path, st):
        self.state = st
        self.persisted = 0
        self.cfg = SimpleNamespace(validator=SimpleNamespace(
            state_db_path=str(tmp_path / "validator_state.db")))

    def _lane_b(self):
        return self.state

    def _persist_lane_b(self):
        json.loads(self.state.to_json())
        self.persisted += 1


def _disp(tmp_path, mode, st, ref="timestral-209m"):
    from tests.unit.test_laneb_arch_dispatch import _dcfg

    rt = SimpleNamespace(cfg=replace(ArchConfig(), aug_guard_mode="off") if mode == "off"
                         else SimpleNamespace(aug_guard_mode=mode, bar_fault_strikes=3,
                                              reference={}, aug_retest_reference=ref),
                         state_dir=tmp_path)
    v = _V(tmp_path, st)
    d = D.Dispatcher(v, rt, _dcfg(tmp_path), chain_factory=lambda: None,
                     provider=SimpleNamespace(), host=SimpleNamespace(), run_job=None)
    d._reference_digest = lambda: REF
    return v, d


@pytest.mark.parametrize("mode", ["off", "shadow"])
def test_off_and_shadow_are_dormant(tmp_path, mode):
    st = _lineage()
    v, d = _disp(tmp_path, mode, st)
    d.aug_retest_begin(4500)
    assert R.run_record(st) is None
    d._retest_one = lambda p, w: pytest.fail("no re-test off enforce")
    assert d.aug_retest(SimpleNamespace(boundary=4500)) is False and v.persisted == 0


def test_enforce_walks_once_and_records_the_outcome(tmp_path):
    st = _lineage()
    v, d = _disp(tmp_path, "enforce", st)
    d.aug_retest_begin(4500)
    rec = R.run_record(st)
    assert rec["state"] == R.TESTING and rec["king"] == K3 and v.persisted == 1
    verdicts = {K3: False, K2: None, K1: True}        # K2 cannot be computed at first
    tested = []

    def one(p, w):
        tested.append(w.rebased_pointer)
        ok = verdicts[w.rebased_pointer]
        if ok is None:
            return False
        _result(st, w.rebased_pointer, w.king_pointer, ok, p.boundary)
        return True

    d._retest_one = one
    assert d.aug_retest(SimpleNamespace(boundary=4500)) is False     # stopped at K2
    assert tested == [K3, K2] and rec["state"] == R.TESTING
    verdicts[K2] = False
    d.aug_retest_begin(5400)                          # a restart: the record is kept
    assert R.run_record(st)["started_at"] == 4500
    assert d.aug_retest(SimpleNamespace(boundary=5400)) is True       # the bar changed
    assert tested == [K3, K2, K2, K1]                 # K3 never re-run
    assert rec["state"] == R.DECIDED and rec["reinstate"] == K1
    assert d.aug_retest(SimpleNamespace(boundary=6300)) is False and tested[-1] == K1


def test_a_crown_during_the_walk_makes_it_moot(tmp_path):
    st = _lineage(2)
    v, d = _disp(tmp_path, "enforce", st)
    d.aug_retest_begin(4500)
    st.record(_win(K3, K2, 4500, "hk3"))
    d._retest_one = lambda p, w: pytest.fail("moot: nothing to test")
    assert d.aug_retest(SimpleNamespace(boundary=5400)) is False
    assert R.run_record(st)["state"] == R.MOOT


def test_enforce_without_a_reference_is_dormant(tmp_path):
    st = _lineage()
    v, d = _disp(tmp_path, "enforce", st, ref="")
    d.aug_retest_begin(4500)
    assert R.run_record(st) is None and v.persisted == 0
    d._retest_one = lambda p, w: pytest.fail("no re-test without a reference")
    assert d.aug_retest(SimpleNamespace(boundary=4500)) is False


def test_the_reference_has_no_judge_pod_runner_yet_so_it_retries(tmp_path):
    st = _lineage()
    v, d = _disp(tmp_path, "enforce", st)
    d.aug_retest_begin(4500)
    p = SimpleNamespace(boundary=4500)
    assert d._retest_one(p, st.wins[SLOT]) is False                   # retried, never a fail
    assert R.next_step(st, strikes=3)[0] == "test" and R.run_record(st)["state"] == R.TESTING


def test_the_lane_b_reference_and_bar_knobs_parse_and_round_trip(tmp_path):
    from cascade.laneb_arch.config import load_arch_config

    assert ArchConfig().aug_retest_reference == "" and ArchConfig().aug_retest_bar is None
    f = tmp_path / "laneb_arch.toml"
    f.write_text('[lane_b_arch]\naug_retest_reference = "timestral-209m"\n'
                 'aug_retest_bar = 0.05\n')
    c = load_arch_config(f)
    assert c.aug_retest_reference == "timestral-209m" and c.aug_retest_bar == 0.05
    for bad in ('aug_retest_reference = "chronos-3"', "aug_retest_bar = 2.5",
                'aug_retest_bar = "x"'):
        f.write_text(f"[lane_b_arch]\n{bad}\n")
        with pytest.raises(ValueError):
            load_arch_config(f)


def test_the_bar_knob_sets_the_pass_bar(tmp_path, monkeypatch):
    ctx, key, _ = _retest_ctx(tmp_path, monkeypatch)
    ctx.cfg = replace(ctx.cfg, aug_retest_bar=1.99)
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    assert row["guard"]["ok"] is True                    # it clears gain_margin ...
    assert row["passed"] is False and "aug_retest_bar 1.99" in row["reason"]   # ... not 1.99
