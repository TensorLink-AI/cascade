"""Lane D's court reaches the settlement's OWN weight vector (2026-11-28).

Mainnet, settlement 9,607,500: the new manifest's vector was pushed at
19:29:28 with "lane D court at boundary 9607500: none published (lane D
share burns)"; the boundary's lane D step published its court at 19:30:27;
the next re-assert paid it at 20:06:01. Lane D's share burned for ~36 min of
every 3 h settlement, and again after every restart (the first re-assert ran
before the court was back in memory).

Contract (README.md "Weight timing"): one weight push per boundary waits,
bounded, for that boundary's step; a node holding no court reads the signed
settlement published at exactly that boundary; a court that arrives after
the push pulls the next re-assert forward to the chain's rate limit. Nothing
is ever carried forward from an older boundary."""

from __future__ import annotations

import json
import threading
import time

import pytest

from . import helpers as h

WAIT_S = 0.3                # the test's bound (production: LANE_D_COURT_WAIT_S)
RATE_LIMIT = 100            # weights.WEIGHTS_RATE_LIMIT_BLOCKS (netuid 91)


class SlowStep:
    """A lane D step whose court for a boundary exists only once its call
    for that boundary returned (``release`` lets it return)."""

    def __init__(self, court, *, published: bool = False):
        self.court = list(court)
        self.published = published       # a signed settlement is in the bucket
        self.release = threading.Event()
        self.started = threading.Event()
        self.calls: list[int] = []
        self.loads: list[int] = []
        self._courts: dict[int, list] = {}

    def __call__(self, boundary):
        self.calls.append(int(boundary))
        self.started.set()
        self.release.wait(h.HANG_S)
        self._courts[int(boundary)] = list(self.court)

    def court_for(self, boundary):
        return self._courts.get(int(boundary))

    def load_published(self, boundary):
        self.loads.append(int(boundary))
        if self.published:
            self._courts[int(boundary)] = list(self.court)
        return int(boundary) in self._courts


@pytest.fixture
def cleanup():
    hung = []
    yield hung.append
    for obj in hung:
        obj.release.set()


def _poll(r, chain, blocks) -> list[float]:
    """run_forever's order per poll: the head re-assert, the lane D tick,
    the lane D catch-up."""
    spent = []
    for b in blocks:
        chain.block = int(b)
        t0 = time.monotonic()
        r._reassert_weights_at_head(chain)
        r._lane_d_tick(chain)
        r._lane_d_catch_up(chain)
        spent.append(time.monotonic() - t0)
    return spent


def _paid(vec) -> bool:
    return vec[h.CHALLENGER_UID] == pytest.approx(0.25, rel=1e-12)


def test_the_first_vector_at_a_boundary_pays_the_court_the_step_publishes(tmp_path):
    """The real step, not yet submitted when the push runs (the poll loop
    submits it AFTER the weight step): the push submits it, waits for it and
    pays X in the settlement's own vector."""
    cfg = h.chain_cfg(tmp_path / "v")
    rig = h.Rig(tmp_path / "rig", cfg, h.fixture(tmp_path))
    rig.step(h.B1)
    r = h.runner(cfg, step=rig.step)
    chain = h.PollChain(h.B2)
    main = threading.get_ident()
    r._reassert_weights_at_head(chain)
    assert chain.push_blocks() == [h.B2]
    assert _paid(chain.last_vector()), "lane D's share burned in the settlement's own vector"
    assert h.close(chain.last_vector(), h.want_vector(r, cfg, h.B2, [h.CHALLENGER_UID]))
    assert {t for _, _, t in chain.pushes} == {main}
    assert rig.host.threads and main not in rig.host.threads, \
        "the bench ran on the poll thread"
    assert r._lane_d_worker.in_flight is None
    assert rig.published_report(h.B2)["crowned"] == rig.fx["x"]


def test_a_restarted_node_pays_from_the_signed_published_settlement(tmp_path):
    """After a restart the step holds no court. A node that cannot run the
    step in time (bound 0 here) still pays: the fold reads the settlement
    published at exactly this boundary, verified."""
    cfg = h.chain_cfg(tmp_path / "v")
    rig = h.Rig(tmp_path / "rig", cfg, h.fixture(tmp_path))
    rig.step(h.B1)
    rig.step(h.B2)
    objects = dict(rig.store.objects)
    swept = len(rig.host.calls)
    step = rig.restart()
    assert step.court_for(h.B2) is None, "fixture: the restart must lose the court"
    assert step.load_published(h.B3) is False, "a boundary with nothing published loaded"
    assert step.court_for(h.B3) is None
    assert step.load_published(h.B2) is True
    assert step.court_for(h.B2) == [h.CHALLENGER_UID]
    assert step.court_for(h.B3) is None, "B2's court was carried forward to B3"
    assert rig.store.objects == objects and len(rig.host.calls) == swept, \
        "reading the published settlement published or swept something"

    step = rig.restart()
    r = h.runner(cfg, step=step)
    r._lane_d_tick = lambda client: None        # the step never gets to run
    chain = h.PollChain(h.B2 + 5)
    r._reassert_weights_at_head(chain)
    assert _paid(chain.last_vector()), "the first vector after a restart burned lane D"


def test_an_edited_published_settlement_is_never_loaded(tmp_path):
    w = h.wiring()
    cfg = h.chain_cfg(tmp_path / "v")
    rig = h.Rig(tmp_path / "rig", cfg, h.fixture(tmp_path))
    rig.step(h.B1)
    rig.step(h.B2)
    rep = json.loads(rig.store.objects[w.report_key(h.B2)])
    rep["pay"]["court"][0]["uid"] = h.OTHER_UID
    rig.store.objects[w.report_key(h.B2)] = json.dumps(rep)
    step = rig.restart()
    assert step.load_published(h.B2) is False
    assert step.court_for(h.B2) is None, "an unverified court was loaded"
    rig.store.fail_get = lambda key: True
    assert step.load_published(h.B2) is False, "an unreadable bucket raised or loaded"


def test_a_hung_step_delays_one_push_per_boundary_by_at_most_the_bound(tmp_path, cleanup):
    cfg = h.chain_cfg(tmp_path / "v")
    step = SlowStep([h.CHALLENGER_UID])
    cleanup(step)
    r = h.runner(cfg, step=step)
    r.lane_d_court_wait_s = WAIT_S
    chain = h.PollChain(h.B2)
    spent = _poll(r, chain, h.polls(h.B2, h.B2 + 900))

    base = h.runner(cfg)
    bchain = h.PollChain(h.B2)
    h.drive(base, bchain, h.polls(h.B2, h.B2 + 900))
    assert chain.push_blocks() == bchain.push_blocks(), "a hung step moved the weight-set blocks"
    assert len(chain.push_blocks()) >= 4
    assert not any(_paid(vec) for _, vec, _ in chain.pushes)
    waited = [s for s in spent if s >= WAIT_S * 0.9]
    assert len(waited) == 1, f"{len(waited)} pushes waited on one boundary's hung step"
    assert max(spent) < WAIT_S + h.TICK_BUDGET_S
    assert step.calls == [h.B2] and step.loads, "the published settlement was never tried"


def test_a_court_that_arrives_after_the_push_is_paid_at_the_rate_limit(tmp_path, cleanup):
    """The step outlasts the bound: the push burns, the court arrives 30
    blocks later, and the next vector goes out 100 blocks after the first
    (the chain's rate limit; earlier is a silent no-op) instead of 180."""
    cfg = h.chain_cfg(tmp_path / "v")
    step = SlowStep([h.CHALLENGER_UID])
    cleanup(step)
    r = h.runner(cfg, step=step)
    r.lane_d_court_wait_s = 0.05
    chain = h.PollChain(h.B2)
    _poll(r, chain, h.polls(h.B2, h.B2 + 30))
    assert chain.push_blocks() == [h.B2] and not _paid(chain.last_vector())
    step.release.set()
    assert r._lane_d_worker.join(30)
    _poll(r, chain, h.polls(h.B2 + 30, h.B2 + 500))
    assert chain.push_blocks() == [h.B2, h.B2 + RATE_LIMIT, h.B2 + RATE_LIMIT + h.INTERVAL,
                                   h.B2 + RATE_LIMIT + 2 * h.INTERVAL]
    assert all(_paid(vec) for _, vec, _ in chain.pushes[1:])


def test_a_court_that_never_arrives_leaves_the_interval_alone(tmp_path, cleanup):
    """No early re-assert without a court, and an unpaid boundary is dropped
    at the next one (that settlement's own push decides)."""
    cfg = h.chain_cfg(tmp_path / "v")
    step = SlowStep([h.CHALLENGER_UID])
    cleanup(step)
    r = h.runner(cfg, step=step)
    r.lane_d_court_wait_s = 0.05
    chain = h.PollChain(h.B2)
    _poll(r, chain, h.polls(h.B2, h.B2 + 900))
    assert r._lane_d_unpaid == h.B2
    _poll(r, chain, h.polls(h.B2 + 900, h.B2 + 920))
    assert r._lane_d_unpaid in (None, h.B3)
    blocks = chain.push_blocks()
    assert all(b - a == h.INTERVAL for a, b in zip(blocks, blocks[1:], strict=False))


def test_a_step_already_published_is_not_waited_for_or_reloaded(tmp_path):
    cfg = h.chain_cfg(tmp_path / "v")
    step = SlowStep([h.CHALLENGER_UID])
    step._courts[h.B2] = [h.CHALLENGER_UID]
    r = h.runner(cfg, step=step)
    chain = h.PollChain(h.B2 + 5)
    t0 = time.monotonic()
    r._reassert_weights_at_head(chain)
    assert time.monotonic() - t0 < h.TICK_BUDGET_S
    assert _paid(chain.last_vector())
    assert step.calls == [] and step.loads == []
    assert r._lane_d_unpaid is None


def test_force_burn_and_unarmed_never_wait_or_load(tmp_path):
    for cfg in (h.chain_cfg(tmp_path / "a", armed=False),
                h.chain_cfg(tmp_path / "b", force_burn=True)):
        step = SlowStep([h.CHALLENGER_UID], published=True)
        r = h.runner(cfg, step=step)
        chain = h.PollChain(h.B2 + 5)
        r._reassert_weights_at_head(chain)
        assert step.calls == [] and step.loads == []
        assert chain.last_vector()[h.CHALLENGER_UID] == 0.0
