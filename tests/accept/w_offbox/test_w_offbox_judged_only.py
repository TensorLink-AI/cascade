"""Owner 2026-12-01 ("it doesn't need live and public benchmark again"): the
lane D eval host forecasts only the digests the settlement duels.

Live 2026-12-01, settlement 9624600 spent 30+ min on the eval host forecasting
seven checkpoints (public, then live) although most were never judged: a held
gate candidate (re-gated from the bench, no duel), entries already ``lost``,
entries before their judging start (``before_eval_delay``). The inputs source
now runs the settlement's own selection first
(:func:`cascade.validator.lane_d.judged_digests`, on a copy of the state) and
asks the eval host for the duelled members plus KING_D (the house challenger
when its cohort runs); with nobody duelled it asks no live forecast and the
gate still runs. The public half keeps KING_D (its reply carries the read-time
drops the signed report records).

Consensus: the signed report, the posterior state and the published objects
are byte-identical to asking every needed digest (the pre-change behaviour,
reproduced here by handing the settlement the whole need), on a fixture with
a held candidate, a lost entry and an entry before its judging start, both
in-process and offloaded (W-OFFBOX).

The chain (W7a's synthetic chain with two entry digests, numpy only):
- B1: X (clears) and L (loses) are duelled against the house (KING_D); Y is
  listed but before its judging start. The bench is down: X is ``hold``.
- B2: X is re-gated from its hold (bench up: crowned), L is lost, Y still
  before its judging start: nobody is duelled.
- B3: Y is past its judging start and duelled against KING_D X; L lost.
"""

from __future__ import annotations

import json
from dataclasses import replace

from tests.accept.w7a import helpers as w7a

from . import helpers as h

w8c = h.w8c
B1, B2, B3 = h.B1, h.B2, h.B3
L_UID, Y_UID = 5, 8
Y_REVEAL_BLOCK = w7a.REVEAL_BLOCK + 1


def _require_plan() -> None:
    from cascade.validator import lane_d

    m = h.inputs_mod()
    assert hasattr(lane_d, "judged_digests"), \
        "owner 2026-12-01: lane_d.judged_digests (the duelled digests, before forecasts)"
    assert hasattr(m.LaneDInputsSource, "_judged"), \
        "owner 2026-12-01: LaneDInputsSource._judged (the forecast plan)"


def _fixture(tmp) -> dict:
    chain = w7a.build_chain(tmp / "chain", n_entries=2)
    x = w7a.entry(chain["digests"][0], "challenger", coldkey=w7a.coldkey())
    loser = w7a.entry(chain["loser"], "loser", coldkey=w7a.coldkey("coldkey-loser"))
    late = w7a.entry(chain["digests"][1], "late", coldkey=w7a.coldkey("coldkey-late"))
    late["reveal_block"] = Y_REVEAL_BLOCK
    return {"chain": chain, "entry": x, "x": x["digest"], "house": chain["house"],
            "loser": loser, "late": late, "uid_of": {x["hotkey"]: w8c.CHALLENGER_UID}}


# Y's T: before its judging start (T + 6 h) at B1 and B2, past it at B3.
Y_T = w8c.fixture_boundary_ts(B3) - 6 * 3600 - 60


class FlakyBench(h.w8b.BenchHost):
    """W8b's healthy bench pod, down (a pod error) while ``down``."""

    down = False

    def __call__(self, digests, suites):
        if self.down:
            self.calls.append((tuple(digests), tuple(suites)))
            raise ConnectionError("w-offbox judged-only: bench pod down")
        return super().__call__(digests, suites)


def _rig(tmp, fx, *, offload: bool = False, public=None):
    rig = w8c.Rig(tmp, fx=fx, entries=[fx["entry"], fx["loser"], fx["late"]])
    rig.reader.timestamps[Y_REVEAL_BLOCK] = Y_T
    rig.reader.hotkeys[L_UID] = fx["loser"]["hotkey"]
    rig.reader.hotkeys[Y_UID] = fx["late"]["hotkey"]
    rig.bench_host = FlakyBench(fx["house"]["digest"])
    rig.reader.block_hash = lambda b: h.w8b.block_hash(int(b))
    kw = {}
    if public is not None:
        rig.cfg = replace(rig.cfg, lane_d=w7a.lane_d_cfg(public_weight=0.5,
                                                         window_ratio_floor=0.5))
        rig.eval_host = public(rig.fx)
        kw["public_indexes"] = rig.eval_host.indexes
    rig.source = rig.build(**kw)
    host = None
    if offload:
        host = h.OffloadHost(rig.eval_host, h.copy_pins(fx, tmp / "host_pool"))
        rig.source = rig.build(eval_host=host, settle_on_host=True, **kw)
    return rig, host


def _ask_everything(rig) -> None:
    """The pre-change behaviour: every needed digest is forecast."""
    rig.source._judged = lambda b, need, *a, **k: (dict(need), dict(need))


def _run(rig, boundaries, store=None):
    """Settle ``boundaries`` in order; the eval host's live forecast digests
    per boundary (in-process: ``forecast`` calls)."""
    step = h.step(rig, store)
    per = {}
    for b in boundaries:
        rig.bench_host.down = (b == B1)
        before = len(rig.eval_host.calls)
        s = step(b)
        assert s is not None, f"boundary {b} did not settle"
        per[b] = sorted({c["digest"] for c in rig.eval_host.calls[before:]})
    return per


def _report(rig, b) -> dict:
    return json.loads(h.report_bytes(rig, b))


def _check_story(rig, fx) -> None:
    x, lo, y, house = fx["x"], fx["loser"]["digest"], fx["late"]["digest"], fx["house"]["digest"]
    r1, r2, r3 = (_report(rig, b) for b in (B1, B2, B3))
    assert sorted(r1["judged"]) == sorted([x, lo]), r1["judged"]
    assert {"digest": y, "reason": "before_eval_delay"} in r1["skipped"]
    assert r1["king_after"]["digest"] == house and r1["crowned"] is None
    assert r2["judged"] == [] and r2["crowned"] == x, "B2: X crowned from its hold, no duel"
    assert [c["digest"] for c in r2["gate"]["results"]] == [x], "the gate re-ran X's hold"
    assert {"digest": y, "reason": "before_eval_delay"} in r2["skipped"]
    assert y in r3["judged"] or {"digest": y, "reason": "pending_floor"} in r3["skipped"], \
        "B3: Y past its judging start is duelled"


def test_only_duelled_digests_are_forecast_in_process(tmp_path):
    """No live forecast of a held candidate, a lost entry or an entry before
    its judging start; an only-held settlement asks no forecast at all and
    still runs the gate."""
    _require_plan()
    fx = _fixture(tmp_path / "fx")
    rig, _ = _rig(tmp_path / "v", fx)
    per = _run(rig, (B1, B2, B3))
    _check_story(rig, fx)
    x, lo, y, house = fx["x"], fx["loser"]["digest"], fx["late"]["digest"], fx["house"]["digest"]
    assert per[B1] == sorted([x, lo, house]), \
        f"B1 forecast {per[B1]}: Y (before its judging start) must not be forecast"
    assert per[B2] == [], f"B2 (only a held candidate) forecast {per[B2]}; expected none"
    # owner 2026-12-01 (floor before forecasts): Y, the one member duelled at
    # B3, falls short of the floors on this fixture's windows (pending_floor),
    # so nothing is forecast live (the lost entry and the house never are)
    assert {"digest": y, "reason": "pending_floor"} in _report(rig, B3)["skipped"]
    assert per[B3] == [], f"B3 forecast {per[B3]}: Y is below the floors"


def test_offloaded_settle_request_needs_only_duelled_digests(tmp_path):
    """W-OFFBOX: the eval host's settle request names only the duelled
    digests and KING_D; empty when only a held candidate re-gates."""
    _require_plan()
    fx = _fixture(tmp_path / "fx")
    rig, host = _rig(tmp_path / "v", fx, offload=True)
    _run(rig, (B1, B2, B3))
    _check_story(rig, fx)
    x, lo, house = fx["x"], fx["loser"]["digest"], fx["house"]["digest"]
    need = {r["judge"]["boundary"]: sorted(r["need"]) for r in host.requests}
    assert need[B1] == sorted([x, lo, house]), need[B1]
    assert need[B2] == [], f"B2 settle request needs {need[B2]}; expected nothing"
    assert need[B3] == [], f"B3 settle request needs {need[B3]}: Y is below the floors"
    assert not rig.eval_host.calls or all(
        c["digest"] in need[B1] + need[B3] for c in rig.eval_host.calls)


def _identical(tmp_path, *, offload: bool, public=None):
    _require_plan()
    fx = _fixture(tmp_path / "fx")
    new, _ = _rig(tmp_path / "new", fx, offload=offload, public=public)
    ref, _ = _rig(tmp_path / "ref", fx, offload=offload, public=public)
    _ask_everything(ref)
    s_new, s_ref = h.w8b.Store(), h.w8b.Store()
    step_new, step_ref = h.step(new, s_new), h.step(ref, s_ref)
    for b in (B1, B2, B3):
        for rig in (new, ref):
            rig.bench_host.down = (b == B1)
        step_ref(b)
        step_new(b)
        assert h.report_bytes(new, b) == h.report_bytes(ref, b), \
            f"boundary {b}: the report is not byte-identical to forecasting every digest"
        assert new.state_path.read_bytes() == ref.state_path.read_bytes(), \
            f"boundary {b}: the posterior state differs"
    assert s_new.objects == s_ref.objects, "the published objects differ"
    _check_story(new, fx)
    return new, ref


def test_report_bytes_identical_in_process(tmp_path):
    new, ref = _identical(tmp_path, offload=False)
    assert len(new.eval_host.calls) < len(ref.eval_host.calls), \
        "the comparison must cover skipped forecasts (the reference asks more)"


def test_report_bytes_identical_offloaded(tmp_path):
    _identical(tmp_path, offload=True)


def test_public_half_asks_only_duelled_digests_and_king_d(tmp_path):
    """The public half: the duelled digests plus KING_D (whose reply carries
    the read-time drops the signed public record names); with nobody
    duelled, KING_D alone. Report bytes identical to asking every digest."""
    from tests.accept.w7a import pub
    from tests.accept.w8c.test_w8c_public import PublicHost

    def public(fx, root=tmp_path / "public"):
        if not root.exists():
            public.indexes = pub.index_only(root)
        return PublicHost(fx, public.indexes)

    new, ref = _identical(tmp_path, offload=False, public=public)
    fx = new.fx
    x, lo, house = fx["x"], fx["loser"]["digest"], fx["house"]["digest"]
    asked = [c["digest"] for c in new.eval_host.public_calls]
    assert sorted(asked) == sorted([x, lo, house, house, x]), \
        f"public half asked {asked}: B1 X, L, house; B2 KING_D alone; B3 KING_D alone " \
        "(Y below the floors, owner 2026-12-01)"
    assert len(ref.eval_host.public_calls) > len(asked)
    assert "public" in _report(new, B2), "the only-held settlement keeps its public record"
