"""W8b x owner 2026-12-01: lane D's public-bench gate for ALREADY-HELD
candidates starts on the bench host as soon as the settlement step starts,
beside the scoring phase (the eval host's pool / public forecasts), instead
of after it. Timing only: the signed report, the gate record, the bound bench
records, the receipt and the state are byte-identical to the sequential
path; a prefetch that fails (or does not match the gate's suites / contexts)
leaves the gate sweeping in order, exactly as before; no held candidate or no
bench host means no prefetch; new clears are still gated.

Real ``settle_lane_d`` runs on W7a's synthetic chain through the W8b rig. X
clears at B2 while the bench host is unreachable (``bench_hold``), so at B3
it is a held candidate re-gated without a duel. The bench host is a fake
(:class:`CtxHost`: W7a's healthy rows, the settlement's contexts, a
``contexts=`` override for the prefetch); the eval-host scoring is the
inputs call (:class:`PrefetchInputs`), which can block until a bench sweep is
observed. Nothing in PATHS is imported at module import time; a missing
feature on the base fails by assertion.
"""

from __future__ import annotations

import threading

import pytest

from . import helpers as h

CTX = 4096
WAIT_S = 5.0


class CtxHost(h.BenchHost):
    """The bench host with the settlement's contexts (``context_of``) and the
    ``contexts=`` override the prefetch sends. ``prefetch_fault``: ``raise``
    (the host is lost), ``partial`` (a suite missing from the reply)."""

    def __init__(self, house_digest: str):
        super().__init__(house_digest)
        self.contexts: dict[str, int] = {}
        self.prefetches: list[dict] = []
        self.gate_calls: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        self.seen = threading.Event()
        self.prefetch_fault: str | None = None
        self._busy = 0
        self._guard = threading.Lock()
        self.overlap = False

    def set_contexts(self, contexts):
        self.contexts = {str(d): int(c) for d, c in contexts.items()}

    def context_of(self, digest):
        return self.contexts.get(str(digest), CTX)

    def __call__(self, digests, suites, *, contexts=None):
        with self._guard:
            self._busy += 1
            self.overlap = self.overlap or self._busy > 1
        try:
            if contexts is None:
                self.gate_calls.append((tuple(digests), tuple(suites)))
            else:
                self.prefetches.append({"digests": tuple(digests), "suites": tuple(suites),
                                        "contexts": dict(contexts),
                                        "thread": threading.get_ident()})
            self.seen.set()
            if contexts is not None and self.prefetch_fault == "raise":
                raise ConnectionError("w8b: bench host lost during the prefetch")
            out = super().__call__(digests, suites)
            if contexts is not None and self.prefetch_fault == "partial":
                first = tuple(digests)[0]
                out[first].pop(tuple(suites)[0])
            return out
        finally:
            with self._guard:
                self._busy -= 1


class PrefetchInputs(h.Inputs):
    """The settlement inputs (the eval-host scoring), plus the source's
    ``gate_prefetch`` plan read from the rig's state. ``wait``: the scoring
    blocks until a bench sweep is observed (or ``WAIT_S``); ``plan``: offer
    the plan at all; ``plan_ctx``: contexts the plan names (else ``CTX``)."""

    def __init__(self, fx, host: CtxHost, cfg, state_path, *, plan: bool = True):
        super().__init__(fx)
        self.host, self.cfg, self.state_path = host, cfg, state_path
        self.plan = plan
        self.wait_at: set[int] = set()
        self.saw_bench: dict[int, bool] = {}
        self.plan_calls: list[int] = []
        self.plan_ctx: dict[str, int] = {}

    def __call__(self, boundary):
        if int(boundary) in self.wait_at:
            self.saw_bench[int(boundary)] = self.host.seen.wait(WAIT_S)
        out = super().__call__(boundary)
        # the source hands the bench host each digest's effective context
        self.host.set_contexts({d: CTX for d in (self.fx["x"], self.fx["house"]["digest"])})
        return out

    def gate_prefetch(self, boundary):
        self.plan_calls.append(int(boundary))
        if not self.plan or not self.state_path.is_file():
            return None
        from cascade.validator.lane_d import held_gate_digests
        from cascade.validator.lane_d_state import load_state

        state = load_state(self.state_path, dict(self.fx["chain"]["house"]))
        if int(state["boundary"]) >= int(boundary):
            return None
        held = held_gate_digests(state, self.cfg.lane_d, int(boundary))
        if not held:
            return None
        ds = []
        for d in held + [state["king"]["digest"], state["house"]["digest"]]:
            if d not in ds:
                ds.append(str(d))
        return {"digests": tuple(ds), "contexts": {d: self.plan_ctx.get(d, CTX) for d in ds}}


class PRig(h.Rig):
    """The W8b rig over :class:`CtxHost` and :class:`PrefetchInputs`."""

    def __init__(self, tmp, cfg, fx, *, plan: bool = True, bench: bool = True):
        host = CtxHost(fx["house"]["digest"])
        state_dir = tmp / "lane_d"
        inputs = PrefetchInputs(fx, host, cfg, state_dir / "lane_d_state.json", plan=plan)
        super().__init__(tmp, cfg, fx, host=host, inputs=inputs, bench=bench,
                         state_dir=state_dir)

    def hold_then_regate(self):
        """B1; B2 with the bench host unreachable (X held); B3 (X re-gated)."""
        self.step(h.B1)
        self.bench.fail = True
        self.step(h.B2)
        self.bench.fail = False
        return self.step(h.B3)


def _features():
    from cascade.validator import lane_d
    from cascade.validator.lane_d_bench import SweepSession

    assert hasattr(SweepSession, "prefetch"), "SweepSession has no prefetch (owner 2026-12-01)"
    assert hasattr(lane_d, "held_gate_digests"), "lane_d has no held_gate_digests"


def _x_held_at_b2(rig):
    rep = rig.published_report(h.B2)
    assert rep["crowned"] is None, "fixture: X must be held at B2 (bench unreachable)"
    assert rep.get("gate") is None or all(r["outcome"] == "bench_hold"
                                      for r in rep["gate"]["results"])


def _same_settlements(a, b, boundaries=(h.B1, h.B2, h.B3)):
    from cascade.validator.lane_d import bench_rows_dir

    for bd in boundaries:
        ra, rb = a.published_report(bd), b.published_report(bd)
        assert h.body_sha256(ra) == h.body_sha256(rb), f"report body differs at {bd}"
        assert ra.get("gate") == rb.get("gate"), f"gate record differs at {bd}"
        assert a.published_receipt(bd) == b.published_receipt(bd), f"receipt differs at {bd}"
    assert a.state_path.read_bytes() == b.state_path.read_bytes()
    assert h.dir_bytes(bench_rows_dir(a.state_path)) == h.dir_bytes(bench_rows_dir(b.state_path))


def test_the_held_gate_sweep_starts_before_the_scoring_finishes(tmp_path):
    cfg = h.chain_cfg(tmp_path / "v", sentinel=False)
    rig = PRig(tmp_path / "rig", cfg, h.fixture(tmp_path))
    rig.inputs.wait_at = {h.B3}
    rig.step(h.B1)
    rig.bench.fail = True
    rig.step(h.B2)
    _x_held_at_b2(rig)
    rig.bench.fail = False
    rig.host.seen.clear()
    main = threading.get_ident()
    rig.step(h.B3)
    assert rig.inputs.saw_bench.get(h.B3) is True, \
        "no bench sweep was started while the eval host was still scoring"
    assert rig.host.prefetches, "no prefetch call reached the bench host"
    pre = rig.host.prefetches[0]
    assert rig.fx["x"] in pre["digests"] and rig.fx["house"]["digest"] in pre["digests"]
    assert pre["thread"] != main, "the prefetch ran on the step's thread (blocking)"
    assert pre["contexts"] == {d: CTX for d in pre["digests"]}
    rep = rig.published_report(h.B3)
    assert rep["crowned"] == rig.fx["x"], "the held candidate was not crowned at its re-gate"
    assert not rig.host.overlap, "two sweeps ran on the bench host at once"


@pytest.mark.parametrize("sentinel", [False, True])
def test_report_bytes_identical_with_and_without_the_prefetch(tmp_path, sentinel):
    _features()
    cfg = h.chain_cfg(tmp_path / "v", sentinel=sentinel)
    fx = h.fixture(tmp_path)
    control = PRig(tmp_path / "control", cfg, fx, plan=False)
    rig = PRig(tmp_path / "rig", cfg, fx)
    control.hold_then_regate()
    rig.hold_then_regate()
    _x_held_at_b2(rig)
    assert control.host.prefetches == [], "the control rig prefetched"
    assert len(rig.host.prefetches) == 1, rig.host.prefetches
    suites = rig.host.prefetches[0]["suites"]
    gate = rig.published_report(h.B3)["gate"]
    want = (gate["suite"],) + ((h.era_sentinel(cfg, h.B3),) if sentinel else ())
    assert suites == want, "the prefetch did not sweep the gate's own suite draw"
    # the gate adopted the prefetched rows: X was not swept again for them
    assert not any(rig.fx["x"] in ds and ss == suites for ds, ss in rig.host.gate_calls), \
        rig.host.gate_calls
    assert rig.published_report(h.B3)["crowned"] == rig.fx["x"]
    _same_settlements(rig, control)


@pytest.mark.parametrize("fault", ["raise", "partial", "context"])
def test_a_failed_prefetch_falls_back_to_the_sequential_sweep(tmp_path, fault):
    _features()
    cfg = h.chain_cfg(tmp_path / "v", sentinel=False)
    fx = h.fixture(tmp_path)
    control = PRig(tmp_path / "control", cfg, fx, plan=False)
    rig = PRig(tmp_path / "rig", cfg, fx)
    if fault == "context":
        rig.inputs.plan_ctx = {fx["x"]: 2048}     # not the settlement's context
    else:
        rig.host.prefetch_fault = fault
    control.hold_then_regate()
    rig.hold_then_regate()
    assert len(rig.host.prefetches) == 1, "no prefetch was attempted"
    assert any(rig.fx["x"] in ds for ds, _ in rig.host.gate_calls), \
        "the gate did not sweep the held candidate itself after a failed prefetch"
    assert rig.published_report(h.B3)["crowned"] == rig.fx["x"]
    _same_settlements(rig, control)


def test_no_prefetch_without_a_held_candidate(tmp_path):
    _features()
    cfg = h.chain_cfg(tmp_path / "v", sentinel=False)
    rig = PRig(tmp_path / "rig", cfg, h.fixture(tmp_path))
    rig.step(h.B1)
    rig.step(h.B2)                      # X is a NEW clear: gated, crowned, no prefetch
    assert rig.published_report(h.B2)["crowned"] == rig.fx["x"], "the new clear was not gated"
    assert any(rig.fx["x"] in ds for ds, _ in rig.host.gate_calls)
    rig.step(h.B3)
    assert rig.host.prefetches == [], "a prefetch ran with no held candidate"
    assert h.B2 in rig.inputs.plan_calls, "the step never asked the source for a prefetch plan"


def test_no_prefetch_without_a_bench_host(tmp_path):
    _features()
    from cascade.validator.lane_d_inputs import LaneDInputsSource

    cfg = h.chain_cfg(tmp_path / "v", sentinel=False)
    rig = PRig(tmp_path / "rig", cfg, h.fixture(tmp_path), bench=False)
    rig.step(h.B1)
    rig.step(h.B2)
    rig.step(h.B3)
    assert rig.host.prefetches == [] and rig.host.gate_calls == []
    assert rig.inputs.plan_calls == [], "a plan was read with no bench configured"
    src = LaneDInputsSource.__new__(LaneDInputsSource)
    src._bench_host = None
    assert src.gate_prefetch(h.B3) is None


def test_held_gate_digests_names_the_settlements_held_candidates_without_mutating(tmp_path):
    _features()
    import copy

    from cascade.validator.lane_d import _held_candidates, held_gate_digests
    from cascade.validator.lane_d_state import load_state

    cfg = h.chain_cfg(tmp_path / "v", sentinel=False)
    rig = PRig(tmp_path / "rig", cfg, h.fixture(tmp_path), plan=False)
    rig.step(h.B1)
    rig.bench.fail = True
    rig.step(h.B2)
    state = load_state(rig.state_path, dict(rig.fx["chain"]["house"]))
    before = copy.deepcopy(state)
    got = held_gate_digests(state, cfg.lane_d, h.B3)
    assert state == before, "held_gate_digests changed the state"
    assert got == [rig.fx["x"]] == _held_candidates(copy.deepcopy(state))
    # a hold taken under another KING_D is not re-gated: not prefetched either
    other = copy.deepcopy(state)
    other["entries"][rig.fx["x"]]["gate_hold"]["king_d"] = "0" * 64
    assert held_gate_digests(other, cfg.lane_d, h.B3) == []


def test_new_clears_are_swept_beside_the_prefetched_held_rows():
    """Session level: a prefetch of a held H, KING_D and the house; the gate
    then sweeps only a NEW clear N (H, KING_D, the house come from the
    prefetch), and every record equals a sequential session's."""
    _features()
    from cascade.validator.lane_d_bench import SweepSession

    held, new, king, house = "aa" * 32, "bb" * 32, "cc" * 32, "dd" * 32
    suites = ("gift", "boom")

    def run(prefetch: bool):
        host = CtxHost(house)
        s = SweepSession("w8b-prefetch/1", host)
        if prefetch:
            s.prefetch([held, king, house], suites, contexts={held: CTX, king: CTX, house: CTX})
        recs = [s.paired(new, king, house, suites=suites), s.paired(held, king, house,
                                                                       suites=suites)]
        return host, recs

    host, recs = run(True)
    seq_host, seq = run(False)
    assert recs == seq
    assert host.gate_calls == [((new,), suites)], host.gate_calls
    assert seq_host.gate_calls == [((new, king, house), suites), ((held,), suites)]


def test_the_gate_waits_for_a_running_prefetch():
    """One sweep on the bench host at a time: the gate's paired call waits
    for the prefetch in flight, then adopts its rows."""
    _features()
    from cascade.validator.lane_d_bench import SweepSession

    held, king, house = "aa" * 32, "cc" * 32, "dd" * 32
    host = CtxHost(house)
    host.hang = True
    s = SweepSession("w8b-prefetch/2", host)
    t = threading.Thread(target=s.prefetch, args=([held, king, house], ("gift",)),
                         kwargs={"contexts": {held: CTX, king: CTX, house: CTX}})
    t.start()
    assert host.started.wait(WAIT_S)
    out = []
    g = threading.Thread(target=lambda: out.append(s.paired(held, king, house,
                                                            suites=("gift",))))
    g.start()
    g.join(0.3)
    assert g.is_alive(), "the gate swept while the prefetch was on the host"
    host.release.set()
    t.join(WAIT_S)
    g.join(WAIT_S)
    assert out and not host.overlap and host.gate_calls == []
