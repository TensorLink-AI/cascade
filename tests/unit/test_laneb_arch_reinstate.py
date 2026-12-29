"""The one-shot owner reinstate of a lane B arch king (owner 2026-12-29
~04:15 "Put uid 209 back as lane B king ... hold challenger queue",
:mod:`cascade.laneb_arch.reinstate`). Torch-free."""

from __future__ import annotations

import json

import pytest

from cascade.laneb_arch import SLOT
from cascade.laneb_arch import reinstate as RI
from cascade.laneb_arch.config import ArchConfig, load_arch_config
from cascade.laneb_arch.crown import fold, sitting_bar, vacate_reason
from cascade.laneb_arch.jobs import Ledger, job_key
from cascade.shared.lane_b import DomainWin, LaneBState
from cascade.shared.settlement_state import settlement_state, state_digest
from tests.unit.test_laneb_arch_reference import TERMS

K1, K2, REF = "1" * 64, "2" * 64, "9" * 64
E3, E4 = "3" * 64, "4" * 64
FOLD = dict(lane_d_king_digest="", terms=TERMS, reference_digest=REF)


def _win(digest, hotkey, uid, block, lcb):
    return DomainWin(domain=SLOT, hotkey=hotkey, uid=uid, round_id=f"r{block}",
                     merge_block=block, gen_ref="c", target_lcb=lcb, rebased_pointer=digest,
                     king_pointer=REF, targets=(SLOT,))


def _vacated_by_a_flip():
    """K1 crowned at 100 (uid 209); E3's job against it bar-faults
    batch_coupled (the old check) and the fold at 300 vacates K1."""
    st = LaneBState()
    st.record(_win(K1, "hk209", 209, 100, 0.16))
    led = Ledger(st)
    k = job_key(200, E3, K1)
    led.ensure(k, hotkey="hk3", uid=3, reveal_ts=5, king_kind="arch")
    led.start(k, max_attempts=3)
    led.bar_faulted(k, "batch_coupled")
    rows = fold(st, boundary=300, round_id="r300", **FOLD)
    assert rows[0]["vacated"] == "king_could_not_run" and SLOT not in st.wins
    return st, k


def _judged_vs(st, settlement, entry, king, passed=False, lcb=-0.01):
    led = Ledger(st)
    k = job_key(settlement, entry, king)
    led.ensure(k, hotkey="hk" + entry[0], uid=int(entry[0]), reveal_ts=5, king_kind="arch")
    led.start(k, max_attempts=3)
    led.judged(k, {"domain": SLOT, "stage": "verdict", "hotkey": "hk" + entry[0],
                   "uid": int(entry[0]), "passed": passed, "target_lcb": lcb, "guard_lcbs": {},
                   "public_lcbs": {"public": 0.0}, "reference_digest": REF})
    return k


# ── the knobs ───────────────────────────────────────────────────────────────


def test_knobs_default_off_parse_round_trip_and_refuse(tmp_path):
    c = ArchConfig()
    assert c.reinstate_king == "" and c.reinstate_reason == ""
    p = tmp_path / "laneb_arch.toml"
    p.write_text(f'[lane_b_arch]\njudging_paused = true\nreinstate_king = "{K1}"\n'
                 'reinstate_reason = "reinstated: batch_coupled false positive"\n')
    got = load_arch_config(p)
    assert got.reinstate_king == K1 and got.judging_paused is True
    assert got.reinstate_reason == "reinstated: batch_coupled false positive"
    p.write_text(f'[lane_b_arch]\njudging_paused = true\nreinstate_king = "{got.reinstate_king}"\n'
                 f'reinstate_reason = "{got.reinstate_reason}"\n')
    assert load_arch_config(p) == got
    for bad in ('reinstate_king = "1e4f581e"', "reinstate_king = 7",
                f'reinstate_king = "{("ab" * 32).upper()}"', f'reinstate_reason = "{"x" * 201}"'):
        p.write_text(f"[lane_b_arch]\n{bad}\n")
        with pytest.raises(ValueError, match="reinstate_"):
            load_arch_config(p)


# ── the restore ─────────────────────────────────────────────────────────────


def test_restores_the_original_crown_while_paused_once_and_forgives_the_flip():
    st, bad = _vacated_by_a_flip()
    held = _judged_vs(st, 300, E4, K1)                # judged vs K1, held by the pause
    rows = fold(st, boundary=400, round_id="r400", paused=True, reinstate=K1,
                reinstate_reason="", **FOLD)
    assert len(rows) == 1
    r = rows[0]
    assert r["stage"] == "stale" and r["passed"] is False and r["stale_reason"] == RI.REASON
    assert r["king_digest"] == K1 and r["hotkey"] == "hk209"
    assert r[RI.FIELD]["merge_block"] == 100 and r[RI.FIELD]["uid"] == 209
    assert r[RI.FIELD]["forgiven"] == [bad] and r[RI.FIELD]["reason"] == RI.DEFAULT_REASON
    json.dumps(rows, allow_nan=False)
    w = st.wins[SLOT]
    assert (w.rebased_pointer, w.hotkey, w.uid, w.merge_block, w.target_lcb) == (
        K1, "hk209", 209, 100, 0.16)
    # the forgiven flip no longer strikes: the restored king is the bar
    assert Ledger(st).bar_strikes(K1) == (0, 0)
    assert vacate_reason(st, strikes=3, recheck=False) is None
    assert sitting_bar(st, "", reference_digest=REF) == (K1, "arch")
    # the queue is held: the judged row stays judged, nothing re-queued / un-charged
    assert st.arch_jobs[held]["status"] == "judged"
    assert st.arch_jobs[bad]["status"] == "bar_fault" and st.arch_jobs[bad]["error"] == \
        "batch_coupled"
    rec = RI.record(st, K1)
    assert rec["state"] == RI.APPLIED and rec["status"] == "refused" and rec["at"] == 400
    # one shot: the knob still set at the next folds does nothing more
    assert fold(st, boundary=500, round_id="r500", paused=True, reinstate=K1, **FOLD) == []
    assert RI.record(st, K1)["at"] == 400 and st.wins[SLOT].rebased_pointer == K1


def test_the_record_is_skipped_by_every_ledger_walk():
    st, _ = _vacated_by_a_flip()
    fold(st, boundary=400, round_id="r400", paused=True, reinstate=K1, **FOLD)
    led = Ledger(st)
    assert led.to_fold(10 ** 9) == [] and led.open_for(hotkey="") == 0
    assert led.open_pods() == [] and not led.entry_done(K1, REF)
    assert led.pause_abandon() == []
    # the ledger never moves the settlement state digest; the restored win does
    champ = type("C", (), {"king_hotkey": "kingD", "former_kings": ()})()
    d0 = state_digest(settlement_state(champ, lane_b=st))
    st.arch_jobs.pop(RI.record_key(K1))
    assert state_digest(settlement_state(champ, lane_b=st)) == d0


def test_never_vacates_a_sitting_king_and_refuses_an_unknown_digest():
    st, _ = _vacated_by_a_flip()
    st.record(_win(K2, "hk2", 2, 350, 0.05))          # someone crowned since
    assert fold(st, boundary=400, round_id="r400", reinstate=K1, **FOLD) == []
    assert st.wins[SLOT].rebased_pointer == K2
    assert RI.record(st, K1)["state"] == RI.REFUSED and "slot held" in RI.record(st, K1)["refused"]
    st2 = LaneBState()
    assert fold(st2, boundary=400, round_id="r400", reinstate=K1, **FOLD) == []
    assert SLOT not in st2.wins and RI.record(st2, K1)["state"] == RI.REFUSED


def test_off_is_the_unchanged_fold():
    st, _ = _vacated_by_a_flip()
    assert fold(st, boundary=400, round_id="r400", paused=True, **FOLD) == []
    assert SLOT not in st.wins and RI.record(st, K1) is None


def test_after_unpause_a_held_row_folds_against_the_restored_king():
    st, _ = _vacated_by_a_flip()
    held = _judged_vs(st, 300, E4, K1)
    fold(st, boundary=400, round_id="r400", paused=True, reinstate=K1, **FOLD)
    rows = fold(st, boundary=500, round_id="r500", reinstate=K1, **FOLD)
    assert [r["job_key"] for r in rows] == [held] and rows[0]["stage"] == "verdict"
    assert st.wins[SLOT].rebased_pointer == K1
