"""W8b x owner 2026-12-01 ("if someone is crowned [on lane D] we score
them"): when a settlement crowns a new KING_D, the production step (main
validator only) schedules ONE display-only full sweep of that king on all
four public suites (gift, boom, time, fev) on the lane D bench host, AFTER
the settlement is published, and publishes the result in the unsigned
``status/lane_d.json`` as ``king.bench`` in the shape ``cascade/website``
parses (flat ``gifteval_crps`` / ``gifteval_mase``, lane A's BenchScores key
convention). Never part of the gate, the crown, pay or the signed report: a
failed sweep leaves the settlement byte-identical and is retried at the next
settlement; the house is never benched.

Real ``settle_lane_d`` runs on W7a's synthetic chain through the W8b rig;
the full-bench host is a fake (:class:`FullHost`), the sweep runs inline.
Nothing in PATHS is imported at module import time; a missing feature on the
base fails by assertion.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import json

from . import helpers as h

KING_BENCH = "cascade.validator.lane_d_king_bench"
SIX = ("gifteval_crps", "gifteval_mase", "boom_crps", "boom_mase", "time_crps", "time_mase")
SIDE = {"gift": "gifteval", "boom": "boom", "time": "time", "fev": "fev"}


def kb_mod():
    assert importlib.util.find_spec(KING_BENCH) is not None, \
        "no lane D king full-bench module (cascade.validator.lane_d_king_bench)"
    return importlib.import_module(KING_BENCH)


def _takes_king_bench() -> None:
    params = inspect.signature(h.wiring().build_lane_d_step).parameters
    assert "king_bench" in params, "build_lane_d_step takes no king_bench"


class FullHost:
    """The lane D bench host's display-only full sweep (``sweep_full``):
    every suite ``ok`` with an ``aggregate`` pair, or a raise (``fail``)."""

    def __init__(self):
        self.calls: list[dict] = []
        self.fail = False

    def context_of(self, digest):
        return 4096

    def sweep_full(self, digests, suites, *, contexts=None, timeout_s=None):
        self.calls.append({"digests": tuple(digests), "suites": tuple(suites),
                           "contexts": dict(contexts or {}), "timeout_s": timeout_s})
        if self.fail:
            raise ConnectionError("w8b: bench host lost during the king's full sweep")
        out = {}
        for d in digests:
            out[d] = {s: {"status": "ok",
                          "rows": [{"item": f"{s}/i{i}", "crps": 0.5, "mase": 1.1}
                                   for i in range(3)],
                          "aggregate": {"status": "ok", "crps": 0.40 + 0.01 * k,
                                        "mase": 0.80 + 0.01 * k, "partial": False,
                                        "bench_method": "observed_mask/3",
                                        "data_revision": f"rev-{s}"}}
                      for k, s in enumerate(suites)}
        return out


class Clock:
    """Wall clock: one minute after the boundary's on-chain timestamp."""

    def __init__(self):
        self.t = float(h.boundary_ts(h.B1) + 60)

    def at(self, boundary):
        self.t = float(h.boundary_ts(boundary) + 60)

    def __call__(self):
        return self.t


class KBRig(h.Rig):
    """The W8b rig with a ``KingBench`` over :class:`FullHost` (inline)."""

    def __init__(self, tmp, cfg, fx, **kw):
        self.full = FullHost()
        self.clock = Clock()
        self.kb = None
        self._tmp = tmp
        super().__init__(tmp, cfg, fx, **kw)

    def build(self):
        _takes_king_bench()
        self.kb = kb_mod().KingBench(self.full, state_dir=self.state_dir,
                                     spawn=lambda fn: fn(), now=self.clock)
        return h.wiring().build_lane_d_step(
            self.cfg, state_dir=self.state_dir, signer=h.signer(),
            chain_factory=self.factory, store=self.store, inputs=self.inputs,
            bench=self.bench, king_bench=self.kb)

    def run(self, boundary):
        self.clock.at(boundary)
        return self.step(boundary)

    def status(self) -> dict:
        from cascade.validator.lane_d_status import LANE_D_STATUS_KEY

        return json.loads(self.store.objects[LANE_D_STATUS_KEY])


def _gift_pair(o):
    """``cascade/website`` giftPair(): flat gifteval_crps / gifteval_mase."""
    if not isinstance(o, dict):
        return None
    c, m = o.get("gifteval_crps"), o.get("gifteval_mase")
    ok = all(isinstance(v, float) and v > 0 for v in (c, m))
    return (c, m) if ok else None


def _website_king_bench(king):
    for k in ("bench", "public", "public_bench", "bench_scores"):
        g = _gift_pair(king.get(k))
        if g:
            return g
    return None


def test_a_crowning_schedules_one_suite_per_settlement_until_complete(tmp_path):
    cfg = h.chain_cfg(tmp_path / "v", sentinel=False)
    rig = KBRig(tmp_path / "rig", cfg, h.fixture(tmp_path))
    rig.run(h.B1)
    assert rig.full.calls == [], "the house was benched"
    rig.run(h.B2)
    assert rig.published_report(h.B2)["crowned"] == rig.fx["x"]
    assert len(rig.full.calls) == 1, rig.full.calls
    call = rig.full.calls[0]
    assert call["digests"] == (rig.fx["x"],)
    # live 2026-12-01: one suite per attempt, GIFT-Eval first
    assert call["suites"] == ("gift",), call["suites"]
    assert call["contexts"] == {rig.fx["x"]: 4096}
    # the allowance ends an hour before the next boundary (chain time)
    grid_s = 12 * h.SETTLEMENT
    assert call["timeout_s"] is not None and 0 < call["timeout_s"] <= grid_s - 3600 - 60 + 1
    rig.run(h.B3)
    rig.restart()
    for k in (1, 2, 3):
        rig.run(h.B3 + k * h.SETTLEMENT)
    assert [c["suites"] for c in rig.full.calls] == [("gift",), ("boom",), ("time",),
                                                      ("fev",)], rig.full.calls
    assert rig.status()["king"]["bench"]["complete"] is True
    # the gate's bench host never saw the full sweep
    assert all(set(s) != {"gift", "boom", "time", "fev"} for _, s in rig.host.calls)


def test_the_result_lands_in_status_king_bench_in_the_website_shape(tmp_path):
    cfg = h.chain_cfg(tmp_path / "v", sentinel=False)
    rig = KBRig(tmp_path / "rig", cfg, h.fixture(tmp_path))
    rig.run(h.B1)
    rig.run(h.B2)
    king = rig.status()["king"]
    assert king["digest"] == rig.fx["x"] and king["house"] is False
    bench = king.get("bench")
    assert isinstance(bench, dict), f"status king carries no bench: {king}"
    # GIFT-Eval alone already feeds the website's best-model panel
    assert _website_king_bench(king) == (0.40, 0.80)
    assert bench["complete"] is False
    for b in (h.B3, h.B3 + h.SETTLEMENT, h.B3 + 2 * h.SETTLEMENT):
        rig.run(b)
    bench = rig.status()["king"]["bench"]
    for k in SIX + ("fev_crps", "fev_mase"):
        assert isinstance(bench.get(k), float) and bench[k] > 0, k
    assert bench["digest"] == rig.fx["x"]
    assert bench["bench_method"] == "observed_mask/3"
    assert bench["data_revisions"] == {s: f"rev-{s}" for s in SIDE}
    assert isinstance(bench["as_of"], str) and bench["as_of"].endswith("Z")
    assert bench["complete"] is True
    stored = json.loads((rig.state_dir / "lane_d_king_bench" / f"{rig.fx['x']}.json")
                        .read_text())
    assert stored == bench
    # the next settlement's status still carries it (read from the store)
    rig.run(h.B3 + 3 * h.SETTLEMENT)
    assert rig.status()["king"]["bench"] == bench


def test_a_failed_sweep_leaves_the_settlement_alone_and_is_retried(tmp_path):
    cfg = h.chain_cfg(tmp_path / "v", sentinel=False)
    fx = h.fixture(tmp_path)
    control = h.Rig(tmp_path / "control", cfg, fx)
    rig = KBRig(tmp_path / "rig", cfg, fx)
    rig.full.fail = True
    for b in (h.B1, h.B2):
        control.step(b)
        s = rig.run(b)
    assert s is not None and len(rig.full.calls) == 1
    def body(r, b):   # the signed body (sr25519 signatures are randomised)
        return h.body_sha256(r.published_report(b))

    assert body(rig, h.B2) == body(control, h.B2)
    assert (rig.published_receipt(h.B2)["posterior_state_sha256"]
            == control.published_receipt(h.B2)["posterior_state_sha256"])
    assert "bench" not in rig.status()["king"]
    rig.full.fail = False
    rig.run(h.B3)
    assert len(rig.full.calls) == 2, "the failed king bench was not retried"
    assert _website_king_bench(rig.status()["king"]) == (0.40, 0.80)
    control.step(h.B3)
    assert body(rig, h.B3) == body(control, h.B3)


def test_no_bench_call_while_the_king_is_the_house(tmp_path):
    cfg = h.chain_cfg(tmp_path / "v", sentinel=False)
    fx = h.fixture(tmp_path)
    rig = KBRig(tmp_path / "rig", cfg, fx, inputs=h.Inputs(fx, entries=[]))
    for b in (h.B1, h.B2, h.B3):
        rig.run(b)
    assert rig.status()["king"]["house"] is True
    assert rig.full.calls == []
    assert "bench" not in rig.status()["king"]


def test_no_sweep_inside_the_hour_before_the_next_settlement(tmp_path):
    cfg = h.chain_cfg(tmp_path / "v", sentinel=False)
    rig = KBRig(tmp_path / "rig", cfg, h.fixture(tmp_path))
    rig.run(h.B1)
    rig.clock.at(h.B2)
    rig.clock.t += 12 * h.SETTLEMENT - 3600 - 60     # 50 min before the next boundary
    rig.step(h.B2)
    assert rig.published_report(h.B2)["crowned"] == rig.fx["x"]
    assert rig.full.calls == [], "the king bench started inside the pre-settlement hour"
    rig.run(h.B3)
    assert len(rig.full.calls) == 1
