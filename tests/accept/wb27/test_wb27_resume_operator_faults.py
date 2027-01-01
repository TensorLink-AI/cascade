"""2026-11-30 (live, lane B entry 5HovCzms): ``cascade-trainer
resume-operator-leg`` returned a PAUSED entry to the queue with its
``operator_requeues`` / ``operator_fault_cause`` reset but NOT its
``operator_faults``. The funded rent gate refuses a leg once
``operator_faults >= OPERATOR_FAULT_RETRIES`` ("the operator must fix the
cause before this leg rents again", ``operator_blocked``), so the resumed
entry was dispatched and skipped at once, forever. The owner's resume IS the
"cause fixed" signal: resuming the operator-fault pause also resets
``operator_faults``. The other parked states and the timed auto-resume keep
their counts. No torch, no network, no provider.
"""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest

from . import helpers as h

HK = h.HK
REF = h.REF


def _q():
    with h.torch_blocked():
        return importlib.import_module("cascade.funding.queue")


def _faulted(tmp_path, t, cls=None):
    """An entry with ``OPERATOR_FAULT_RETRIES`` operator-side losses that the
    operator-fault cap then PAUSED (the live entry's state)."""
    qm = _q()
    q = (cls or qm.FundedQueue)(tmp_path / "fq.json", clock=lambda: t[0])
    q.add(HK, REF, 10)
    for _ in range(qm.OPERATOR_FAULT_RETRIES):       # each loss flags it once
        assert q.set_operator_billed(HK, True)
        assert q.set_operator_billed(HK, False)
    assert q.get(HK).operator_faults == qm.OPERATOR_FAULT_RETRIES
    for block in range(1, qm.OPERATOR_FAULT_CAP + 1):
        t[0] = max(t[0], q.get(HK).not_before) + 1
        assert q.mark_in_flight(HK, REF, target_boundary=1, era_index=1, started_block=block)
        q.requeue(HK, error="x", error_class=qm.OPERATOR_FAULT_CLASS, burn_attempt=False)
    assert q.get(HK).status == qm.PAUSED_STATUS
    return qm, q


def _gate_refuses(entry, retries) -> bool:
    """The rent gate's operator-fault condition (``runner_funded_pods``)."""
    return int(getattr(entry, "operator_faults", 0) or 0) >= retries


@pytest.mark.parametrize("lane", ["a", "b"])
def test_resume_of_a_paused_entry_resets_operator_faults(tmp_path, lane):
    t = [1000.0]
    qm = _q()
    qm, q = _faulted(tmp_path, t, qm.LaneBQueue if lane == "b" else None)
    assert _gate_refuses(q.get(HK), qm.OPERATOR_FAULT_RETRIES)
    assert q.unpark(HK, expect_status=qm.PAUSED_STATUS, reason="cause fixed")
    e = q.get(HK)
    assert (e.status, e.operator_requeues, e.operator_faults) == ("queued", 0, 0)
    assert not _gate_refuses(e, qm.OPERATOR_FAULT_RETRIES)
    # persisted: a fresh reader (the trainer's next tick) sees the reset
    again = type(q)(q.path)
    assert again.get(HK).operator_faults == 0


def test_the_cli_resume_resets_operator_faults(tmp_path):
    t = [1000.0]
    qm, q = _faulted(tmp_path, t)
    q.path.rename(tmp_path / "funded_queue.json")
    with h.torch_blocked():
        cli = importlib.import_module("cascade.trainer.operator_legs_cli")
    assert cli.main(["resume-operator-leg", HK, "--work-root", str(tmp_path)]) == 0
    assert qm.FundedQueue(tmp_path / "funded_queue.json").get(HK).operator_faults == 0
    help_text = cli._parser()._subparsers._group_actions[0].choices[
        "resume-operator-leg"].format_help()
    assert "operator_faults" in help_text


def _requires_the_reset(tmp_path):
    """These keep-the-count cases only mean something next to the reset they
    contrast with: a resumed operator-fault pause clears operator_faults."""
    d = tmp_path / "reset"
    d.mkdir()
    test_resume_of_a_paused_entry_resets_operator_faults(d, "b")


def test_the_timed_auto_resume_keeps_operator_faults(tmp_path):
    _requires_the_reset(tmp_path)
    # nobody fixed anything: the losses still cap the miner-key rent
    t = [1000.0]
    qm = _q()
    q = qm.FundedQueue(tmp_path / "fq.json", clock=lambda: t[0],
                       operator_pause_resume_seconds=60.0)
    q.add(HK, REF, 10)
    for _ in range(qm.OPERATOR_FAULT_RETRIES):
        q.set_operator_billed(HK, True)
        q.set_operator_billed(HK, False)
    for block in range(1, qm.OPERATOR_FAULT_CAP + 1):
        t[0] = max(t[0], q.get(HK).not_before) + 1
        assert q.mark_in_flight(HK, REF, target_boundary=1, era_index=1, started_block=block)
        q.requeue(HK, error="x", error_class=qm.OPERATOR_FAULT_CLASS, burn_attempt=False)
    assert q.get(HK).status == qm.PAUSED_STATUS
    t[0] += 120.0
    assert q.resume_expired_pauses() == [HK]
    assert q.get(HK).operator_faults == qm.OPERATOR_FAULT_RETRIES


@pytest.mark.parametrize("status_name", ["PAUSED_SPEND_STATUS", "PAUSED_BUDGET_STATUS",
                                         "AWAITING_APPROVAL_STATUS"])
def test_other_parked_states_keep_operator_faults(tmp_path, status_name):
    _requires_the_reset(tmp_path)
    qm = _q()
    cls = {"PAUSED_SPEND_STATUS": qm.SPEND_CAP_CLASS, "PAUSED_BUDGET_STATUS": qm.BUDGET_CLASS,
           "AWAITING_APPROVAL_STATUS": qm.APPROVAL_CLASS}[status_name]
    q = qm.FundedQueue(tmp_path / "fq.json")
    q.add(HK, REF, 10)
    q.set_operator_billed(HK, True)
    q.set_operator_billed(HK, False)
    assert q.mark_in_flight(HK, REF, target_boundary=1, era_index=1, started_block=1)
    q.requeue(HK, error="parked", error_class=cls, burn_attempt=False)
    status = getattr(qm, status_name)
    assert q.get(HK).status == status
    assert q.unpark(HK, expect_status=status)
    assert q.get(HK).operator_faults == 1


def test_the_rent_gate_no_longer_refuses_a_resumed_entry(tmp_path, monkeypatch):
    """The real ``_rent_funded_host`` gate: refused (``operator_blocked``) at
    the cap; after the resume it reaches the payer rent again."""
    with h.torch_blocked():
        from cascade.trainer.loop import _FundedLegSkip
        from tests.unit.test_funded_expired_key_operator_rent import (
            _expired_runner,
            _reached_payer_rent,
        )
        from tests.unit.test_funded_pod_wiring import _challenger, _vault
    qm = _q()
    r, _ = _expired_runner(tmp_path, queue=False)
    r._leg_local_obj = SimpleNamespace(operator_rent_ok=False)   # no make-good
    _vault(tmp_path, HK)
    _Reached = _reached_payer_rent(monkeypatch)
    t = [1000.0]
    _qm, q = _faulted(tmp_path, t)
    r._funded_queue = lambda: q
    q.set_operator_billed(HK, True)        # the live entry: flagged, at the cap
    with pytest.raises(_FundedLegSkip):
        r._rent_funded_host("777", _challenger(HK, REF))
    assert r._funded_leg_failures[HK][2] == "operator_blocked"
    r._funded_leg_failures.clear()
    assert q.unpark(HK, expect_status=qm.PAUSED_STATUS, reason="cause fixed")
    assert q.get(HK).operator_billed       # the resume keeps the billing flag
    try:
        r._rent_funded_host("777", _challenger(HK, REF))
        reached = False
    except _Reached:
        reached = True
    except _FundedLegSkip:                 # base: still operator_blocked at the cap
        reached = False
    assert reached, r._funded_leg_failures.get(HK)
    assert HK not in r._funded_leg_failures
