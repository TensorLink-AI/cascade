"""receipt-replay false FAIL (2026-12-28, round 3517812698573484770): a
warm-started MarketCast entry's ``init_pointer`` was u191's own 2026-12-17
king checkpoint, which the trainer legitimately accepted, but the audit held
only the lane-C manifest that carried the 12-27 entry, so the lineage read as
"in no trainer-signed MarketCast manifest". The audit now fetches the lane-C
manifest that produced the init (settlements from the public receipt index)
and verifies it with the same signature + train_time rule; an init absent from
a PARTIAL window is missing, never a FAIL. Torch-free."""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

import cascade.shared.lane_c_manifest as LM
from cascade.audit.checks import _mkt_init_lineage
from cascade.audit.main import (
    _absent_read,
    fetch_marketcast_inputs,
    fetch_mkt_lineage,
    receipt_index_rounds,
)
from cascade.shared.hippius import RECEIPT_INDEX_KEY
from cascade.shared.lane_c_manifest import (
    LaneCEntry,
    LaneCManifest,
    dump_lane_c_manifest,
    lane_c_manifest_key,
)
from cascade.shared.manifest import format_trained_pointer

EPOCH = 900
FLOOR = 9586800                         # [marketcast] from_block (an era boundary)
REF = "alice/recipe@sha256:" + "a" * 64


def _ptr(tag: str) -> str:
    return format_trained_pointer(f"cascade/ckpt-{tag}@sha256:"
                                  + hashlib.sha256(tag.encode()).hexdigest())


KING = _ptr("mkt-u191")                 # the sitting king's 12-17 checkpoint
CHAL = _ptr("mkt-u190")                 # the 12-27 entry warm-started from it


def _text(rid: str, ptr: str, train_time: float, init: str = "", sig: str = "sig") -> str:
    mc = {"train_time": train_time, **({"init_pointer": init} if init else {})}
    e = LaneCEntry(miner_hotkey="hk-" + rid, miner_uid=1, target="mkt:market",
                   recipe_ref=REF, trained_pointer=ptr, train_block=1, marketcast=mc)
    return dump_lane_c_manifest(LaneCManifest(
        round_id=rid, era_index=1, created_block=1, base_pointer=_ptr("king-a"),
        base_round_id=rid, pool_block=1, entries=(e,), signature=sig))


class _Store:
    """Lane-C manifests by round; an absent key answers like Hippius
    anonymously (AccessDenied); ``broken`` rounds raise an outage error."""

    def __init__(self, texts: dict, index_rows=(), broken=()):
        self.texts, self.rows, self.broken, self.reads = dict(texts), list(index_rows), \
            set(broken), []

    def get_text(self, key: str) -> str:
        self.reads.append(key)
        if key == RECEIPT_INDEX_KEY:
            return json.dumps({"rounds": self.rows})
        rid = key.removeprefix("lane_c/round-").removesuffix(".json")
        if rid in self.broken:
            raise ConnectionError("connect timeout")
        if key in self.texts:
            return self.texts[key]
        raise RuntimeError("anonymous (An error occurred (AccessDenied) when calling the "
                           "GetObject operation: Access Denied)")


ENTRY_ROUND, ENTRY_B = "12671432168198477890", 9817200
ORIGIN_ROUND, ORIGIN_B = "1110241419016020283", 9744300
TT_ORIGIN, TT_ENTRY = 1797525628.13, 1798402087.68


def _grid(lo: int = FLOOR, hi: int = ENTRY_B, skip=()):
    """``[(boundary, round_id)]`` of every settlement in [lo, hi] (the receipt
    index), the entry and origin rounds at their real boundaries."""
    out = []
    for b in range(lo, hi + 1, EPOCH):
        if b in skip:
            continue
        rid = {ENTRY_B: ENTRY_ROUND, ORIGIN_B: ORIGIN_ROUND}.get(b, f"r{b}")
        out.append((b, rid))
    return out


@pytest.fixture
def signed(monkeypatch):
    monkeypatch.setattr(LM, "verify_lane_c_manifest", lambda m, hk: m.signature == "sig")
    return SimpleNamespace(manifest=SimpleNamespace(trainer_hotkey="trainer"))


def _held():
    return {ENTRY_ROUND: _text(ENTRY_ROUND, CHAL, TT_ENTRY, init=KING)}


def _origin_store(**kw):
    return _Store({lane_c_manifest_key(ORIGIN_ROUND): _text(ORIGIN_ROUND, KING, TT_ORIGIN)},
                  **kw)


def test_regression_init_from_a_manifest_outside_the_held_window(signed):
    held = _held()
    # before: only the entry's own manifest held ⇒ no longer a FAIL (missing)
    assert _mkt_init_lineage(KING, TT_ENTRY, signed, held, {}) is None
    store = _origin_store()
    assert fetch_mkt_lineage(held, store, _grid(), boundary=ENTRY_B, floor_block=FLOOR,
                             epoch_blocks=EPOCH) is True
    assert ORIGIN_ROUND in held                      # the producing manifest, fetched
    # verified with the same signature + strictly-earlier train_time rule
    assert _mkt_init_lineage(KING, TT_ENTRY, signed, held, {}, complete=True) == ""
    # the walk stopped at the origin: newest first, never down to activation
    assert len(store.reads) == (ENTRY_B - ORIGIN_B) // EPOCH


def test_a_fetched_origin_still_needs_an_earlier_train_time_and_a_signature(signed):
    held = _held()
    store = _Store({lane_c_manifest_key(ORIGIN_ROUND): _text(ORIGIN_ROUND, KING, TT_ENTRY)})
    fetch_mkt_lineage(held, store, _grid(), boundary=ENTRY_B, floor_block=FLOOR,
                      epoch_blocks=EPOCH)
    assert "not before" in _mkt_init_lineage(KING, TT_ENTRY, signed, held, {}, complete=True)
    held = _held()
    store = _Store({lane_c_manifest_key(ORIGIN_ROUND): _text(ORIGIN_ROUND, KING, TT_ORIGIN,
                                                             sig="forged")})
    fetch_mkt_lineage(held, store, _grid(), boundary=ENTRY_B, floor_block=FLOOR,
                      epoch_blocks=EPOCH)
    # an unsigned origin settles nothing: not verified ("") — and with the
    # window complete, the init is in no SIGNED manifest ⇒ the real FAIL
    assert "no trainer-signed" in _mkt_init_lineage(KING, TT_ENTRY, signed, held, {},
                                                    complete=True)


def test_absent_from_the_whole_window_is_a_real_fail(signed):
    held = _held()
    store = _Store({})                               # every settlement: no such init
    assert fetch_mkt_lineage(held, store, _grid(), boundary=ENTRY_B, floor_block=FLOOR,
                             epoch_blocks=EPOCH) is True
    assert "no trainer-signed" in _mkt_init_lineage(KING, TT_ENTRY, signed, held, {},
                                                    complete=True)


@pytest.mark.parametrize("why", ["index-gap", "outage", "short-index", "limit", "no-index"])
def test_a_partial_window_never_claims_absence(signed, why):
    held = _held()
    rounds, store, limit = _grid(), _Store({}), 400
    if why == "index-gap":
        rounds = _grid(skip=(9700200,))
    elif why == "outage":
        store = _Store({}, broken={"r9700200"})
    elif why == "short-index":
        rounds = _grid(lo=FLOOR + 10 * EPOCH)        # index rolled past the activation
    elif why == "limit":
        limit = 5
    else:
        rounds = []
    complete = fetch_mkt_lineage(held, store, rounds, boundary=ENTRY_B, floor_block=FLOOR,
                                 epoch_blocks=EPOCH, limit=limit)
    assert complete is False
    assert _mkt_init_lineage(KING, TT_ENTRY, signed, held, {}, complete=complete) is None


def test_nothing_unresolved_reads_nothing():
    held = {ORIGIN_ROUND: _text(ORIGIN_ROUND, KING, TT_ORIGIN),
            **_held()}                               # origin already held
    calls = []
    assert fetch_mkt_lineage(held, _Store({}), lambda: calls.append(1) or [],
                             boundary=ENTRY_B, floor_block=FLOOR, epoch_blocks=EPOCH)
    assert calls == []                               # the index is never fetched
    no_init = {ENTRY_ROUND: _text(ENTRY_ROUND, CHAL, TT_ENTRY)}
    assert fetch_mkt_lineage(no_init, _Store({}), lambda: calls.append(1) or [],
                             boundary=ENTRY_B, floor_block=FLOOR, epoch_blocks=EPOCH)
    assert calls == []


def test_the_read_cache_is_shared_across_receipts():
    cache: dict = {}
    store = _origin_store()
    for _ in range(2):
        held = _held()
        assert fetch_mkt_lineage(held, store, _grid(), boundary=ENTRY_B, floor_block=FLOOR,
                                 epoch_blocks=EPOCH, cache=cache)
        assert ORIGIN_ROUND in held
    assert len(store.reads) == (ENTRY_B - ORIGIN_B) // EPOCH     # second receipt: no reads


def test_absent_reads_vs_outages():
    assert _absent_read(RuntimeError("An error occurred (AccessDenied) when calling GetObject"))
    assert _absent_read(FileNotFoundError("x"))
    assert not _absent_read(ConnectionError("connect timeout"))
    assert not _absent_read(ValueError("bad json"))


def test_receipt_index_rounds_parses_and_tolerates_junk():
    rows = [{"round_id": "a", "epoch_start_block": 9000}, {"round_id": "b"}, "junk",
            {"round_id": "c", "epoch_start_block": "nope"}]
    assert receipt_index_rounds(_Store({}, index_rows=rows)) == [(9000, "a")]

    class _Down:
        def get_text(self, key):
            raise ConnectionError("down")

    assert receipt_index_rounds(_Down()) == []


def test_fetch_marketcast_inputs_walks_the_receipt_index(signed):
    rows = [{"round_id": rid, "epoch_start_block": b} for b, rid in _grid()]
    store = _Store({lane_c_manifest_key(ENTRY_ROUND): _held()[ENTRY_ROUND],
                    lane_c_manifest_key(ORIGIN_ROUND): _text(ORIGIN_ROUND, KING, TT_ORIGIN)},
                   index_rows=rows)
    receipt = SimpleNamespace(epoch_start_block=ENTRY_B + EPOCH, lane_c=[
        {"target": "mkt:market", "mkt": {"entry_round": ENTRY_ROUND}}])
    cfg = SimpleNamespace(marketcast=SimpleNamespace(from_block=FLOOR),
                          round=SimpleNamespace(epoch_blocks=EPOCH, epoch_blocks_prev=0,
                                                epoch_activation_block=0))
    lineage: dict = {}
    out = fetch_marketcast_inputs(receipt, {}, store, cfg=cfg, lineage=lineage)
    assert set(out["lane_c_manifests"]) == {ENTRY_ROUND, ORIGIN_ROUND}
    assert out["lane_c_lineage_complete"] is True
    assert "rounds" in lineage and ORIGIN_ROUND in lineage["texts"]
    # without cfg (a caller that did not opt in): the old held set, never complete
    out = fetch_marketcast_inputs(receipt, {}, _Store(store.texts))
    assert set(out["lane_c_manifests"]) == {ENTRY_ROUND}
    assert out["lane_c_lineage_complete"] is False
