"""Held defers duels (owner 2026-12-01, "we don't need that"): a settlement
with a held gate candidate duels no new entry, so the eval host does no live
or public scoring of new entries there. Only the gate (bench) runs for the
held candidate.

The eval host's ``settle`` pool phase is still called once (the signed
report's ``pool`` record, the newest snapshot's name and first-seen roots,
comes from the host's copy of the pins; the box loads no ``pool_d``), but
with an EMPTY need: no forecast, no cohort. The public half asks KING_D
alone (its reply carries the read-time drops the signed public record names).

The chain is test_w_offbox_judged_only's, with Y past its judging start at
B2 (not at B1):
- B1: X (clears) and L (loses) are duelled; Y before its judging start; the
  bench is down, so X is held.
- B2: X is re-gated from its hold (crowned). Y is eligible but deferred
  (``pending_floor``): not forecast, not in the settle request.
- B3: Y is selected and forecast against KING_D X.

On main (before this rule) Y is forecast and duelled at B2, so every test
fails on an AssertionError.
"""

from __future__ import annotations

from . import helpers as h
from .test_w_offbox_judged_only import (
    B1,
    B2,
    B3,
    Y_REVEAL_BLOCK,
    _fixture,
    _report,
    _rig,
    _run,
    w8c,
)

# Y's T: past its judging start (T + 6 h) at B2, before it at B1.
Y_T_EARLY = w8c.fixture_boundary_ts(B2) - 6 * 3600 - 60


def _need_rule() -> None:
    import cascade.validator.lane_d as lane_d

    assert getattr(lane_d, "HELD_DEFER_REASON", None) == "pending_floor", \
        "lane_d.HELD_DEFER_REASON missing (held defers duels not built)"


def _early(rig):
    rig.reader.timestamps[Y_REVEAL_BLOCK] = Y_T_EARLY
    return rig


def _check_story(rig, fx) -> None:
    x, lo, y = fx["x"], fx["loser"]["digest"], fx["late"]["digest"]
    r1, r2, r3 = (_report(rig, b) for b in (B1, B2, B3))
    assert sorted(r1["judged"]) == sorted([x, lo]), r1["judged"]
    assert {"digest": y, "reason": "before_eval_delay"} in r1["skipped"]
    assert r2["crowned"] == x and [c["digest"] for c in r2["gate"]["results"]] == [x]
    assert r2["judged"] == [] and r2["cohorts"] == [] and r2["rows"] == [], \
        "B2 (a held candidate): no new entry is duelled"
    assert {"digest": y, "reason": "pending_floor"} in r2["skipped"], r2["skipped"]
    (ey,) = [e for e in r2["entries"] if e["digest"] == y]
    assert (ey["status"], ey["reason"]) == ("pending", "pending_floor")
    # B3: Y is selected and forecast against KING_D X (the forecast / need
    # assertions); on this fixture's windows its cohort may fall short of the
    # floors (pending_floor), as in test_w_offbox_judged_only.
    assert y in r3["judged"] or {"digest": y, "reason": "pending_floor"} in r3["skipped"]
    assert {v["king_digest"] for v in r3["verdicts"]} <= {x}


def test_held_settlement_forecasts_nothing_in_process(tmp_path):
    _need_rule()
    fx = _fixture(tmp_path / "fx")
    rig, _ = _rig(tmp_path / "v", fx)
    per = _run(_early(rig), (B1, B2, B3))
    _check_story(rig, fx)
    y = fx["late"]["digest"]
    assert per[B2] == [], f"B2 forecast {per[B2]}: a held settlement scores no new entry"
    # owner 2026-12-01 (floor before forecasts): on this fixture's windows Y
    # falls short of the floors at B3 (pending_floor), so nothing is forecast
    assert {"digest": y, "reason": "pending_floor"} in _report(rig, B3)["skipped"]
    assert per[B3] == [], per[B3]


def test_held_settlement_settle_request_has_no_members(tmp_path):
    """The eval host's settle pool phase: one call per settlement; at B2 its
    need is empty (no live forecast, no duel) and the host forecasts
    nothing."""
    _need_rule()
    fx = _fixture(tmp_path / "fx")
    rig, host = _rig(tmp_path / "v", fx, offload=True)
    _early(rig)
    calls = {}
    for b in (B1, B2, B3):
        n_req, n_fc = len(host.requests), len(rig.eval_host.calls)
        _run(rig, (b,))
        calls[b] = (len(host.requests) - n_req, len(rig.eval_host.calls) - n_fc)
    _check_story(rig, fx)
    need = {r["judge"]["boundary"]: sorted(r["need"]) for r in host.requests}
    assert calls[B2] == (1, 0), f"B2 settle/forecast calls {calls[B2]}: expected (1, 0)"
    assert need[B2] == [], f"B2 settle request needs {need[B2]}; expected nothing"
    # owner 2026-12-01: Y is below the floors at B3 (the host's floor
    # pre-check), so the settle request needs nothing
    assert need[B3] == [], need[B3]


def test_held_settlement_public_half_asks_king_d_alone(tmp_path):
    from tests.accept.w7a import pub
    from tests.accept.w8c.test_w8c_public import PublicHost

    _need_rule()
    root = tmp_path / "public"
    indexes = pub.index_only(root)
    fx = _fixture(tmp_path / "fx")
    rig, _ = _rig(tmp_path / "v", fx, public=lambda f: PublicHost(f, indexes))
    _early(rig)
    step = h.step(rig)
    asked = {}
    for b in (B1, B2, B3):
        rig.bench_host.down = (b == B1)
        before = len(rig.eval_host.public_calls)
        assert step(b) is not None, f"boundary {b} did not settle"
        asked[b] = sorted(c["digest"] for c in rig.eval_host.public_calls[before:])
    assert asked[B2] == [fx["house"]["digest"]], \
        f"B2 public half asked {asked[B2]}: KING_D alone (no new entry is scored)"
    assert "public" in _report(rig, B2)
    # owner 2026-12-01: Y below the floors at B3: KING_D alone again
    assert asked[B3] == [fx["x"]], asked[B3]
