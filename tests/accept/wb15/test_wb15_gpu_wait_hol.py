"""WB15 follow-up (2026-11-30): a funded entry waiting for its miner-chosen
GPU never blocks the line (lane B head-of-line block).

Live symptom: entry 5DqkC6mW (reveal 9601782, 4xA100, no fallback) was the
senior claim, so every tick planned it first. It reserved its targets
(econ_fin, healthcare, transport, web_cloudops) and its declared rows, was
dispatched, found no 4xA100 and requeued ``no_capacity`` seconds later --
~1000 times. Entry 5HovCzms (reveal 9619582, 8xH100, rentable) shared
``transport`` and 7-9 rows per layer with it, so ``_start_declared`` skipped
it on ``has_capacity`` every tick and it was never dispatched.

Rule: an entry whose last attempt was requeued ``no_capacity`` on a GPU type
the miner chose with no fallback (``row_claims.waits_for_gpu``) is planned
after every other entry of the tick (declared and ESFT passes alike), so it
holds no target and no rows another entry can rent for now. It keeps its
claim order among the waiting entries, is neither charged nor dropped, and
still starts on any tick where nothing else claims its targets/rows.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
from types import SimpleNamespace

import pytest

from . import helpers as h
from .helpers import HK_A, HK_B, HK_C, HK_E, HK_F, ROWS_A, ROWS_B, ROWS_C


@pytest.fixture(autouse=True)
def _no_torch():
    with h.torch_blocked():
        yield


def _fund(sc, hotkey: str, reveal_block: int, rows=None, *, gpu: str = "",
          fallback: bool = False, domain: str = "energy") -> None:
    """``Scenario.fund`` with the miner's GPU choice headers (DEC-CA-0060)."""
    from cascade.shared.expert_manifest import format_expert_commit

    ref = h.ref_of(hotkey)
    sc.ops.rows = [r for r in sc.ops.rows if r.hotkey != hotkey]
    sc.ops.rows.append(SimpleNamespace(hotkey=hotkey, uid=len(sc.ops.rows) + 10,
                                       commit_block=int(reveal_block),
                                       payload=format_expert_commit(domain, ref)))
    sc.reveals[hotkey] = int(reveal_block)
    headers = {"X-Miner-Hotkey": hotkey, "X-Commit-Ref": ref, "X-Lane-B-Targets": domain,
               "X-Lium-Api-Key": "sk-" + hotkey[7:12]}
    if rows is not None:
        headers[h.HEADER] = json.dumps({str(k): v for k, v in rows.items()})
    if gpu:
        headers["X-Gpu-Type"] = gpu
        if fallback:
            headers["X-Gpu-Allow-Fallback"] = "1"
    sc.clock.t += 1.0
    status, body = sc.intake.lane_b_fund(headers)
    assert status == 202, (status, body)
    e = sc.fq.get(hotkey)
    assert (e.gpu, e.gpu_allow_fallback) == (gpu, bool(fallback and gpu)), e


def _one_leg_per_domain(sc) -> None:
    """The live ``legs_per_domain = 1`` (the shared scenario allows 4)."""
    from cascade.shared.config import parse_lane_b

    sc.lb = parse_lane_b({"from_block": 1, "domains": ["energy", "web"], "open_tokens": 100,
                          "routing_jaccard": 0.7, "legs_per_domain": 1,
                          "max_base_age_eras": 2})
    sc.cfg.lane_b = sc.lb


def _no_gpu(sc, hotkey: str) -> None:
    """The pod hands the leg back: no capacity for the chosen type."""
    from cascade.trainer.lane_c_driver import LegFailure

    sc.return_leg(hotkey, failure=LegFailure(
        "no 4xA100 capacity (miner-chosen GPU, no fallback) — requeued, nothing rented",
        miner_fault=False, error_class="no_capacity", burn=False))
    e = sc.fq.get(hotkey)
    assert e.status == "queued" and e.last_error_class == "no_capacity", e


def _assert_waiting_uncharged(sc, hotkey: str) -> None:
    e = sc.fq.get(hotkey)
    assert e.status == "queued", f"the GPU-waiting entry must stay queued, got {e.status!r}"
    assert e.attempts == 0, "a capacity wait is never a charged attempt"
    assert hotkey in {s.hotkey for s in sc.driver.queue.pending}, (
        "the GPU-waiting entry keeps its place in the driver queue")


# ── the predicate ────────────────────────────────────────────────────────────


def test_waits_for_gpu_only_for_a_chosen_type_without_fallback_after_no_capacity():
    from cascade.trainer.row_claims import waits_for_gpu

    def e(gpu="4xA100", fb=False, cls="no_capacity"):
        return SimpleNamespace(gpu=gpu, gpu_allow_fallback=fb, last_error_class=cls)

    assert waits_for_gpu(e())
    assert not waits_for_gpu(e(gpu=""))                 # no choice: any type rents
    assert not waits_for_gpu(e(fb=True))                # a fallback type rents
    assert not waits_for_gpu(e(cls=""))                 # never tried yet
    assert not waits_for_gpu(e(cls="operator_transient"))


def test_next_dispatchable_reserves_last_hotkeys_after_the_others():
    from cascade.trainer.expert_lane import LaneBQueue, LaneBSubmission

    lb1 = dataclasses.replace(h.lane_b_cfg(), legs_per_domain=1)
    q = LaneBQueue()
    for hk, cb in ((HK_A, 10), (HK_B, 20)):
        q.submit(LaneBSubmission(hotkey=hk, uid=1, gen_ref=h.ref_of(hk), domain="energy",
                                 commit_block=cb), lb1)
    assert [s.hotkey for s in q.next_dispatchable(lb1)] == [HK_A]
    assert "last" in inspect.signature(q.next_dispatchable).parameters, (
        "next_dispatchable takes the GPU-waiting hotkeys to reserve last")
    assert [s.hotkey for s in q.next_dispatchable(lb1, last={HK_A})] == [HK_B]


# ── declared rows (the live 5DqkC6mW / 5HovCzms shape) ───────────────────────


def test_gpu_waiting_senior_does_not_hold_overlapping_rows(tmp_path):
    sc = h.Scenario(tmp_path)
    _fund(sc, HK_A, 10, ROWS_A, gpu="4xA100")
    _fund(sc, HK_B, 20, ROWS_B, gpu="8xH100")
    started = sc.open_gate()
    assert [leg.sub.hotkey for leg in started] == [HK_A], "the senior is tried first"
    _no_gpu(sc, HK_A)
    started = sc.tick()
    assert [leg.sub.hotkey for leg in started] == [HK_B], (
        "the senior waits for its chosen GPU: the junior on overlapping rows must start, "
        f"got {[leg.sub.hotkey[:9] for leg in started]}")
    assert h.norm(started[0].selection) == ROWS_B
    _assert_waiting_uncharged(sc, HK_A)
    row = h.deferred_for(sc.status(), HK_A)
    assert row["deferred"] == h.ROWS_HELD and row["holder"]["hotkey"] == HK_B, row


def test_gpu_waiting_senior_does_not_hold_a_shared_target(tmp_path):
    sc = h.Scenario(tmp_path)
    _one_leg_per_domain(sc)
    _fund(sc, HK_A, 10, ROWS_A, gpu="4xA100")
    _fund(sc, HK_C, 30, ROWS_C, gpu="8xH100")           # disjoint rows, same target
    assert [leg.sub.hotkey for leg in sc.open_gate()] == [HK_A]
    _no_gpu(sc, HK_A)
    started = sc.tick()
    assert [leg.sub.hotkey for leg in started] == [HK_C], (
        "a GPU-waiting senior must not reserve the target's only slot")
    _assert_waiting_uncharged(sc, HK_A)


def test_gpu_waiting_esft_senior_does_not_hold_a_shared_target(tmp_path):
    sc = h.Scenario(tmp_path)
    _one_leg_per_domain(sc)
    _fund(sc, HK_A, 10, gpu="4xA100")
    _fund(sc, HK_B, 20, gpu="8xH100")
    assert [leg.sub.hotkey for leg in sc.open_gate()] == [HK_A]
    _no_gpu(sc, HK_A)
    started = sc.tick()
    assert [leg.sub.hotkey for leg in started] == [HK_B], (
        "the ESFT pass plans a GPU-waiting senior last too")
    _assert_waiting_uncharged(sc, HK_A)


# ── it keeps its place ───────────────────────────────────────────────────────


def test_gpu_waiting_entry_keeps_its_place_in_line(tmp_path):
    """The waiting entry is planned after the junior, starts again as soon as
    its target is free, and with nothing else queued it is tried every tick
    (it is never dropped or charged for waiting)."""
    sc = h.Scenario(tmp_path)
    _one_leg_per_domain(sc)
    _fund(sc, HK_A, 10, ROWS_A, gpu="4xA100")
    _fund(sc, HK_C, 30, ROWS_C, gpu="8xH100")
    sc.open_gate()
    _no_gpu(sc, HK_A)
    assert [leg.sub.hotkey for leg in sc.tick()] == [HK_C], (
        "the GPU-waiting senior is planned after the junior")
    _assert_waiting_uncharged(sc, HK_A)
    sc.return_leg(HK_C, pointer="miner/leg-c@sha256:" + "c" * 64)
    assert [leg.sub.hotkey for leg in sc.tick()] == [HK_A], (
        "the waiting entry starts again as soon as its target is free")
    _no_gpu(sc, HK_A)
    assert [leg.sub.hotkey for leg in sc.tick()] == [HK_A], (
        "alone on its target the waiting entry is tried every tick")


def test_only_a_gpu_wait_moves_back_a_fallback_senior_keeps_claim_order(tmp_path):
    """A senior whose capacity miss may fall back to another type keeps strict
    claim order; the same senior without fallback waits behind the junior."""
    fb = h.Scenario(tmp_path / "fallback")
    _fund(fb, HK_A, 10, ROWS_A, gpu="4xA100", fallback=True)
    _fund(fb, HK_B, 20, ROWS_B, gpu="8xH100")
    assert [leg.sub.hotkey for leg in fb.open_gate()] == [HK_A]
    _no_gpu(fb, HK_A)
    assert [leg.sub.hotkey for leg in fb.tick()] == [HK_A], "a fallback senior holds its place"
    assert h.deferred_for(fb.status(), HK_B)["holder"]["hotkey"] == HK_A

    sc = h.Scenario(tmp_path / "no-fallback")
    _fund(sc, HK_A, 10, ROWS_A, gpu="4xA100")
    _fund(sc, HK_B, 20, ROWS_B, gpu="8xH100")
    sc.open_gate()
    _no_gpu(sc, HK_A)
    assert [leg.sub.hotkey for leg in sc.tick()] == [HK_B], (
        "without fallback the senior waits for its GPU behind the junior")


# ── waiting entries take turns (2026-11-30 23:25 follow-up) ──────────────────
#
# Live: BOTH funded entries waited for their GPU (5DqkC6mW 4xA100, 5HovCzms
# 8xH100, sharing ``transport`` at legs_per_domain 1). Claim order among the
# waiting put 5DqkC6mW first every tick; it reserved ``transport``, requeued
# no_capacity seconds later, and 5HovCzms was never tried. Among waiting
# entries the least recently tried now goes first (``row_claims.wait_order``).


def _both_waiting(sc, *, esft: bool = False) -> None:
    """A (senior) and C (junior) share the only ``energy`` slot, both on a
    chosen GPU without fallback; A tried at t, C tried later at t+60."""
    _one_leg_per_domain(sc)
    _fund(sc, HK_A, 10, None if esft else ROWS_A, gpu="4xA100")
    _fund(sc, HK_C, 30, None if esft else ROWS_C, gpu="8xH100")
    assert [leg.sub.hotkey for leg in sc.open_gate()] == [HK_A]
    sc.clock.t += 60.0
    _no_gpu(sc, HK_A)
    assert [leg.sub.hotkey for leg in sc.tick()] == [HK_C], "C not yet waiting: it goes first"
    sc.clock.t += 60.0
    _no_gpu(sc, HK_C)


def test_wait_order_least_recently_tried_first_then_claim_order():
    import cascade.trainer.row_claims as rc

    assert hasattr(rc, "wait_order"), "row_claims.wait_order is missing (waiting entries not rotated)"
    wait_order = rc.wait_order

    def e(reveal, phase_at, last_active=0.0):
        return SimpleNamespace(reveal_block=reveal, phase_at=phase_at,
                               last_active=last_active, funded_at=1.0)

    funded = {HK_A: e(10, 500.0), HK_B: e(20, 100.0), HK_C: e(30, 100.0)}
    assert wait_order(funded, {HK_A, HK_B, HK_C}) == (HK_B, HK_C, HK_A), (
        "least recently tried first, claim order on a tie")
    assert wait_order(funded, {HK_A}) == (HK_A,)
    assert wait_order(funded, set()) == ()
    # a rows-held touch moves last_active, never the last-tried stamp
    funded[HK_B] = e(20, 100.0, last_active=900.0)
    assert wait_order(funded, {HK_A, HK_B}) == (HK_B, HK_A)


def test_next_dispatchable_orders_last_by_the_given_sequence():
    from cascade.trainer.expert_lane import LaneBQueue, LaneBSubmission

    lb1 = dataclasses.replace(h.lane_b_cfg(), legs_per_domain=1)
    q = LaneBQueue()
    for hk, cb in ((HK_A, 10), (HK_B, 20), (HK_C, 30)):
        q.submit(LaneBSubmission(hotkey=hk, uid=1, gen_ref=h.ref_of(hk), domain="energy",
                                 commit_block=cb), lb1)
    assert [s.hotkey for s in q.next_dispatchable(lb1, last=(HK_B, HK_A))] == [HK_C]
    assert [s.hotkey for s in q.next_dispatchable(lb1, last=(HK_B, HK_A, HK_C))] == [HK_B], (
        "the waiting entries reserve in the given (least recently tried) order")
    assert [s.hotkey for s in q.next_dispatchable(lb1, last={HK_B, HK_A, HK_C})] == [HK_A], (
        "a set keeps FIFO among the waiting (unchanged)")


@pytest.mark.parametrize("esft", [False, True], ids=["declared", "esft"])
def test_two_waiting_entries_sharing_a_target_take_turns(tmp_path, esft):
    sc = h.Scenario(tmp_path)
    _both_waiting(sc, esft=esft)
    # A was tried longer ago than C: A's turn
    assert [leg.sub.hotkey for leg in sc.tick()] == [HK_A], "the least recently tried first"
    sc.clock.t += 60.0
    _no_gpu(sc, HK_A)
    started = sc.tick()
    assert [leg.sub.hotkey for leg in started] == [HK_C], (
        "after the senior is tried, the junior waiting on the same target gets the next "
        f"tick (alternation), got {[leg.sub.hotkey[:9] for leg in started]}")
    sc.clock.t += 60.0
    _no_gpu(sc, HK_C)
    assert [leg.sub.hotkey for leg in sc.tick()] == [HK_A], "and back to the senior"
    _assert_waiting_uncharged(sc, HK_C)


def test_non_waiting_entries_still_first_in_claim_order(tmp_path):
    import cascade.trainer.row_claims as rc

    assert hasattr(rc, "wait_order"), "row_claims.wait_order is missing (waiting entries not rotated)"
    sc = h.Scenario(tmp_path)
    _both_waiting(sc)
    # two non-waiting entries on the same target: the senior of them wins the
    # slot over both waiting entries, exactly as before
    _fund(sc, HK_E, 40)
    _fund(sc, HK_F, 50)
    assert [leg.sub.hotkey for leg in sc.tick()] == [HK_E]
    sc.return_leg(HK_E, pointer="miner/leg-e@sha256:" + "e" * 64)
    assert [leg.sub.hotkey for leg in sc.tick()] == [HK_F]
