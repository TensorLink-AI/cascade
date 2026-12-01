"""Lane D's court is carried across the publish gap (owner 2026-12-01).

"Miners only stop getting paid when someone beats them." Mainnet: the
vector at a settlement boundary went out as ``{0: 1.0}`` (lane D's share
burned) until that boundary's lane D report was published, then
``{0: 0.95, 164: 0.05}``. Contract: while the boundary's report is not yet
known, the weight fold pays the court of the most recent PUBLISHED
settlement at most ``[lane_d] court_carry_max_settlements`` (default 2)
settlements back, records that boundary for the receipt
(``lane_d_court_boundary``), and switches to the boundary's own court as soon
as it is known. None ever published, or only older than the bound: burn.

On main the fold reads the exact boundary only: every carried case burns,
the knob does not exist and no carry boundary is recorded.
"""

from __future__ import annotations

import tomllib
from dataclasses import replace

import pytest

from . import helpers as h

B4 = h.ARM_BLOCK + 4 * h.SETTLEMENT


class PubStep:
    """A lane D step: ``courts`` known in memory, ``published`` loadable from
    the bucket (``load_published``), ``genesis`` the house-held ones."""

    def __init__(self, courts=None, published=None, genesis=()):
        self.courts = {int(b): list(c) for b, c in (courts or {}).items()}
        self.published = {int(b): list(c) for b, c in (published or {}).items()}
        self.genesis = set(genesis)
        self.loads: list[int] = []

    def __call__(self, boundary):
        return None

    def court_for(self, boundary):
        c = self.courts.get(int(boundary))
        return None if c is None else list(c)

    def genesis_for(self, boundary):
        return int(boundary) in self.courts and int(boundary) in self.genesis

    def load_published(self, boundary):
        self.loads.append(int(boundary))
        if int(boundary) in self.published:
            self.courts[int(boundary)] = list(self.published[int(boundary)])
        return int(boundary) in self.courts


def _cfg(tmp_path, **lane_d):
    cfg = h.chain_cfg(tmp_path / "v", lanes_bc=False)
    if lane_d:
        cfg = replace(cfg, lane_d=replace(cfg.lane_d, **lane_d))
    return cfg


def _push(r, block):
    r.lane_d_court_wait_s = 0.0
    chain = h.PollChain(block)
    r._reassert_weights_at_head(chain)
    return chain


def test_pending_report_pays_the_previous_published_court(tmp_path):
    cfg = _cfg(tmp_path)
    step = PubStep(courts={h.B2: [h.CHALLENGER_UID]})
    r = h.runner(cfg, step=step)
    chain = _push(r, h.B3 + 5)
    assert h.close(chain.last_vector(), h.want_vector(r, cfg, h.B3, [h.CHALLENGER_UID])), \
        "lane D's share burned while B3's report was pending (B2's court was published)"
    assert getattr(r, "_last_lane_d_carry", None) == h.B2, "the carried boundary is not recorded"


def test_a_restarted_node_carries_the_court_it_loads_from_the_bucket(tmp_path):
    cfg = _cfg(tmp_path)
    step = PubStep(published={h.B2: [h.CHALLENGER_UID]})
    r = h.runner(cfg, step=step)
    chain = _push(r, h.B3 + 5)
    assert h.close(chain.last_vector(), h.want_vector(r, cfg, h.B3, [h.CHALLENGER_UID]))
    assert step.loads[:2] == [h.B3, h.B2], step.loads
    assert getattr(r, "_last_lane_d_carry", None) == h.B2


def test_the_new_court_replaces_the_carried_one_once_published(tmp_path):
    cfg = _cfg(tmp_path)
    step = PubStep(courts={h.B2: [h.CHALLENGER_UID]})
    r = h.runner(cfg, step=step)
    chain = _push(r, h.B3 + 5)
    assert getattr(r, "_last_lane_d_carry", None) == h.B2
    step.courts[h.B3] = [h.OTHER_UID]
    chain.block = h.B3 + 5 + h.INTERVAL
    r._reassert_weights_at_head(chain)
    assert len(chain.pushes) == 2
    assert h.close(chain.last_vector(), h.want_vector(r, cfg, h.B3, [h.OTHER_UID]))
    assert getattr(r, "_last_lane_d_carry", "missing") is None, \
        "the vector paying B3's own court still records a carried boundary"


def test_no_published_settlement_ever_burns(tmp_path):
    cfg = _cfg(tmp_path)
    step = PubStep()
    r = h.runner(cfg, step=step)
    chain = _push(r, h.B3 + 5)
    assert h.close(chain.last_vector(), h.want_vector(r, cfg, h.B3, []))
    assert step.loads == [h.B3, h.B2, h.B1], \
        f"the fold did not look for a published court before burning: {step.loads}"
    assert getattr(r, "_last_lane_d_carry", "missing") is None


def test_a_court_older_than_the_bound_burns(tmp_path):
    step = PubStep(courts={h.B1: [h.CHALLENGER_UID]})
    cfg = _cfg(tmp_path / "two")
    r = h.runner(cfg, step=step)
    chain = _push(r, B4 + 5)                       # B1 is 3 settlements back
    assert h.close(chain.last_vector(), h.want_vector(r, cfg, B4, []))
    assert getattr(r, "_last_lane_d_carry", "missing") is None
    cfg3 = _cfg(tmp_path / "three", court_carry_max_settlements=3)
    r3 = h.runner(cfg3, step=PubStep(courts={h.B1: [h.CHALLENGER_UID]}))
    chain3 = _push(r3, B4 + 5)
    assert h.close(chain3.last_vector(), h.want_vector(r3, cfg3, B4, [h.CHALLENGER_UID])), \
        "[lane_d] court_carry_max_settlements = 3 did not carry B1's court"
    cfg0 = _cfg(tmp_path / "zero", court_carry_max_settlements=0)
    r0 = h.runner(cfg0, step=PubStep(courts={h.B2: [h.CHALLENGER_UID]}))
    assert h.close(_push(r0, h.B3 + 5).last_vector(), h.want_vector(r0, cfg0, h.B3, []))


def test_a_carried_genesis_settlement_carves_nothing(tmp_path):
    cfg = _cfg(tmp_path)
    r = h.runner(cfg, step=PubStep(courts={h.B2: [None]}, genesis={h.B2}))
    chain = _push(r, h.B3 + 5)
    off = replace(cfg, lane_d=replace(cfg.lane_d, from_block=0))
    want = h.runner(off)
    wchain = _push(want, h.B3 + 5)
    assert h.close(chain.last_vector(), wchain.last_vector())
    assert getattr(r, "_last_lane_d_carry", None) == h.B2


def test_court_carry_knob_parses_and_round_trips(tmp_path):
    from cascade.shared.config import lane_d as ld_mod
    from cascade.shared.config import parse_chain_config

    raw = tomllib.loads(h._shipped_raw())
    assert getattr(parse_chain_config(raw).lane_d, "court_carry_max_settlements", None) == 2
    raw.setdefault("lane_d", {})["court_carry_max_settlements"] = 5
    cfg = parse_chain_config(raw)
    assert getattr(cfg.lane_d, "court_carry_max_settlements", None) == 5, \
        "load_chain_config does not parse [lane_d] court_carry_max_settlements"
    for bad in (-1, 1.5, True, 65):
        raw["lane_d"]["court_carry_max_settlements"] = bad
        with pytest.raises(ValueError):
            parse_chain_config(raw)
    boundaries = getattr(ld_mod, "court_carry_boundaries", None)
    assert callable(boundaries), "court_carry_boundaries is missing"
    assert boundaries(cfg.round, h.B3, 2) == [h.B2, h.B1]
    assert boundaries(cfg.round, h.B3, 0) == []
    # the eval host's judge request never carries the weight-side knob
    from cascade.validator.lane_d import lane_d_config_from_record, lane_d_config_record

    rec = lane_d_config_record(cfg.lane_d)
    assert "court_carry_max_settlements" not in rec
    assert lane_d_config_from_record(rec).court_weights == cfg.lane_d.court_weights


def test_the_receipt_records_the_carried_boundary_drop_when_default():
    import json

    from cascade.shared.receipt import RoundReceipt, _receipt_from_obj

    names = set(RoundReceipt.__dataclass_fields__)
    assert "lane_d_court_boundary" in names, "RoundReceipt has no lane_d_court_boundary"
    base = dict(round_id="r", status="rejected", epoch_start_block=h.B3, epoch_block_hash="",
                base_seed=1, generation_seed=1, training_seed=1, manifest={},
                reject_reason="no_king_challenger_pair")
    plain = RoundReceipt(**base)
    assert "lane_d_court_boundary" not in json.loads(plain.canonical_body())
    carried = RoundReceipt(**base, lane_d_court_boundary=h.B2)
    body = json.loads(carried.canonical_body())
    assert body["lane_d_court_boundary"] == h.B2
    assert _receipt_from_obj(body).lane_d_court_boundary == h.B2
    with pytest.raises(ValueError):
        _receipt_from_obj({**body, "lane_d_court_boundary": "x"})
