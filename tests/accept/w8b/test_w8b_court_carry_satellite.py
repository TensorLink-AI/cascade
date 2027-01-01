"""The carried lane D court on the audit and satellite side (owner 2026-12-01).

Yuma pays a carried court only when more than half the stake carries it, so
the satellite path carries too. The main validator's receipt names the
earlier boundary whose published court its vector paid
(``lane_d_court_boundary``, drop-when-default: older receipts keep their
bytes); the audit reads the lane D record published at that boundary,
bounded by ``[lane_d] court_carry_max_settlements``, and still refuses a
vector that is not that court's. A satellite whose settlement's own report
is not yet published carries the newest published court within the same
bound, and switches to the own court once it is published. The signed lane
D report format is unchanged.

On main the receipt has no such field, the audit reads only the
settlement's own boundary and a satellite burns lane D's share in the gap.
"""

from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest

pytest.importorskip("bittensor.sp_core")

from . import test_w8b_satellite_lane_d as s  # noqa: E402

LANE_D_UID, PRIOR_UID, SHARE = s.LANE_D_UID, s.PRIOR_UID, s.SHARE
offline = s.offline


def _court_cfg(tmp_path):
    """The #913 court config with lane D armed four settlements before
    settlement 0, so the earlier boundaries a court is carried from judge."""
    from tests.unit.test_satellite_replay import BOUNDARIES

    cfg = s._court_cfg(tmp_path)
    arm = _carry_boundaries(cfg, BOUNDARIES[0], 4)[-1] - 1
    return replace(cfg, lane_d=replace(cfg.lane_d, from_block=arm))


def _has_field() -> None:
    from cascade.shared.receipt import RoundReceipt

    assert "lane_d_court_boundary" in RoundReceipt.__dataclass_fields__, \
        "RoundReceipt has no lane_d_court_boundary"


def _carry_boundaries(cfg, boundary, n):
    from cascade.shared.config import lane_d as ld_mod

    fn = getattr(ld_mod, "court_carry_boundaries", None)
    assert callable(fn), "court_carry_boundaries is missing"
    return fn(cfg.round, boundary, n)


def _settle(tmp_path, store, *, carried=None, court=(LANE_D_UID, PRIOR_UID)):
    """Settlement 0 whose recorded vector pays ``court`` in lane D's share,
    naming ``carried`` as the court's boundary when given."""
    from tests.unit.test_satellite_replay import HOTKEYS, make_settlement

    cfg = _court_cfg(tmp_path / "cfg")
    n = len(HOTKEYS)

    def tamper(rc):
        rc = replace(rc, weights=tuple(s._court_vector(cfg, rc.reward_uids, n, list(court))))
        return rc if carried is None else replace(rc, lane_d_court_boundary=int(carried))
    receipt, _ = make_settlement(cfg, store, 0, tamper=tamper)
    return cfg, receipt


def _main_cfg(cfg):
    from cascade.validator.satellite import pin_main_validator
    from tests.unit.test_satellite_replay import MAIN_KP

    return pin_main_validator(cfg, MAIN_KP.ss58_address)


def _record(store, boundary):
    return {"report": json.loads(store.get_text(f"lane-d/reports/lane_d_report_{boundary}.json")),
            "receipt": json.loads(store.get_text(
                f"lane-d/receipts/lane_d_receipt_{boundary}.json"))}


# ── the audit ───────────────────────────────────────────────────────────────


def test_audit_accepts_a_carried_court_receipt_and_rejects_a_wrong_one(tmp_path, offline):
    from cascade.audit.checks import FAIL, PASS, WARN, check_lane_d_pay, derive_weights, lane_d_pay
    from cascade.audit.main import fetch_lane_d_record
    from tests.unit.test_satellite_replay import BOUNDARIES, DictStore

    _has_field()
    store = DictStore()
    cfg0 = _court_cfg(tmp_path / "c0")
    prev, prev2, prev3 = _carry_boundaries(cfg0, BOUNDARIES[0], 3)
    s._publish_report(store, s._paying_report(cfg0, prev))
    s._publish_report(store, s._paying_report(cfg0, prev2))
    cfg, receipt = _settle(tmp_path / "ok", store, carried=prev)
    mcfg = _main_cfg(cfg)
    rec = fetch_lane_d_record(receipt, store)
    assert rec is not None and rec["report"]["boundary"] == prev, \
        "the audit did not read the record at the carried boundary"
    pay = lane_d_pay(receipt, mcfg, rec)
    assert pay.paid and pay.court == [LANE_D_UID, PRIOR_UID], pay.why
    vec, why = derive_weights(receipt, mcfg, lane_d=rec)
    assert why == "" and vec == pytest.approx(list(receipt.weights), abs=1e-12)
    row = check_lane_d_pay(receipt, mcfg, rec)
    assert row.status in (PASS, WARN) and "ld_verifier" not in row.detail, row.detail

    # a vector that is not the carried court's: lane D's share burns
    _, wrong = _settle(tmp_path / "wrong", DictStore(), carried=prev, court=(LANE_D_UID,))
    assert check_lane_d_pay(wrong, mcfg, rec).status == FAIL
    # the record of another boundary than the one named
    assert lane_d_pay(receipt, mcfg, _record(store, prev2)).code == "lane_d_boundary_mismatch"
    # a carried boundary past [lane_d] court_carry_max_settlements
    s._publish_report(store, s._paying_report(cfg0, prev3))
    _, old = _settle(tmp_path / "old", DictStore(), carried=prev3)
    assert lane_d_pay(old, mcfg, _record(store, prev3)).code == "lane_d_boundary_mismatch"
    # a receipt without the field still pays its own boundary's record only
    _, own = _settle(tmp_path / "own", DictStore())
    assert lane_d_pay(own, mcfg, rec).code == "lane_d_boundary_mismatch"


def test_a_carried_receipt_round_trips_and_verifies(tmp_path):
    from cascade.shared.receipt import dump_receipt, load_receipt, verify_receipt_signature
    from tests.unit.test_satellite_replay import BOUNDARIES, MAIN_KP, DictStore

    _has_field()
    cfg0 = _court_cfg(tmp_path / "c0")
    prev = _carry_boundaries(cfg0, BOUNDARIES[0], 1)[0]
    _, receipt = _settle(tmp_path / "r", DictStore(), carried=prev)
    back = load_receipt(dump_receipt(receipt))
    assert back.lane_d_court_boundary == prev
    assert verify_receipt_signature(back, MAIN_KP.ss58_address)


# ── the satellite ───────────────────────────────────────────────────────────


def test_satellite_follows_a_receipt_that_carried_the_court(tmp_path, offline):
    from tests.unit.test_satellite_replay import BOUNDARIES, DictStore, FakeClient, _runner

    _has_field()
    store = DictStore()
    cfg0 = _court_cfg(tmp_path / "c0")
    prev = _carry_boundaries(cfg0, BOUNDARIES[0], 1)[0]
    s._publish_report(store, s._paying_report(cfg0, prev))
    cfg, receipt = _settle(tmp_path, store, carried=prev)
    recorded = [float(w) for w in receipt.weights]
    runner = _runner(cfg, store, tmp_path / "sat")
    client = FakeClient(BOUNDARIES[0] + 300)
    doc = runner.poll(client)
    assert doc["last_failing_check"] == "", doc
    assert client.pushed[-1] == recorded, "the satellite did not pay the carried court"
    assert runner.state.lane_d_carried == prev

    # the settlement's own report is published: the satellite switches to it
    s._publish_report(store, s._paying_report(cfg0, BOUNDARIES[0]))
    runner.poll(FakeClient(BOUNDARIES[0] + 400))
    assert runner.state.lane_d_carried == 0, "the satellite never switched to the own court"
    assert runner.state.vector == pytest.approx(recorded, abs=1e-12)


def test_satellite_carries_the_previous_court_while_the_report_is_pending(tmp_path, offline):
    from tests.unit.test_satellite_replay import BOUNDARIES, DictStore, FakeClient, _runner

    store = DictStore()
    cfg0 = _court_cfg(tmp_path / "c0")
    prev = _carry_boundaries(cfg0, BOUNDARIES[0], 1)[0]
    s._publish_report(store, s._paying_report(cfg0, prev))
    cfg, receipt = _settle(tmp_path, store)           # the main paid the same court
    recorded = [float(w) for w in receipt.weights]
    runner = _runner(cfg, store, tmp_path / "sat")
    client = FakeClient(BOUNDARIES[0] + 300)
    doc = runner.poll(client)
    assert doc["last_failing_check"] == "", doc
    assert client.pushed[-1][LANE_D_UID] == pytest.approx(recorded[LANE_D_UID]), \
        "lane D's share burned while the settlement's report was pending"
    assert client.pushed[-1] == recorded


def test_satellite_burns_when_the_newest_court_is_past_the_bound(tmp_path, offline):
    import cascade.validator.satellite as sat_mod
    from tests.unit.test_satellite_replay import BOUNDARIES, DictStore, FakeClient, _runner

    assert callable(getattr(sat_mod, "_carried_lane_d_record", None)), \
        "the satellite has no carried-court path"
    store = DictStore()
    cfg0 = _court_cfg(tmp_path / "c0")
    prev3 = _carry_boundaries(cfg0, BOUNDARIES[0], 3)[2]
    s._publish_report(store, s._paying_report(cfg0, prev3))
    cfg, receipt = _settle(tmp_path, store)
    recorded = [float(w) for w in receipt.weights]
    burn = int(cfg.scoring.burn_uid)
    client = FakeClient(BOUNDARIES[0] + 300)
    doc = _runner(cfg, store, tmp_path / "sat").poll(client)
    assert doc["last_failing_check"] == "", doc       # lane D only, never the whole vector
    assert client.pushed[-1][LANE_D_UID] == pytest.approx(0.0, abs=1e-12)
    assert client.pushed[-1][burn] > recorded[burn]
    # the same court within a widened bound is carried
    cfg3 = replace(cfg, lane_d=replace(cfg.lane_d, court_carry_max_settlements=3))
    client3 = FakeClient(BOUNDARIES[0] + 300)
    _runner(cfg3, copy.deepcopy(store), tmp_path / "sat3").poll(client3)
    assert client3.pushed[-1] == recorded
