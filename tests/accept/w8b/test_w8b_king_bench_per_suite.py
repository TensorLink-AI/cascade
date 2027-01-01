"""W8b x live 2026-12-01: the lane D king's display-only full public bench
swept all four suites in one call, outran its allowance (2484 s) and failed
``TimeoutExpired`` at every settlement. Now each attempt sweeps ONE missing
suite (gift, boom, time, fev: GIFT-Eval first, the dashboard reads it),
merges it into the stored record at once (``complete: false`` until all
four), publishes the partial record, resumes at the next missing suite at a
later attempt, never re-sweeps a complete record, and skips (retried next
settlement) when the allowance left is shorter than one suite's estimate
(``[lane_d] king_bench_suite_estimate_s``, default 1800 s). A failed suite
never loses the earlier ones. Display only.

:class:`KingBench` runs inline over a fake host; nothing in PATHS is
imported at module import time; a missing feature on the base fails by
assertion.
"""

from __future__ import annotations

import importlib
import inspect
import json
import tomllib

import pytest

from . import helpers as h

KING_BENCH = "cascade.validator.lane_d_king_bench"
X = "ab" * 32
ORDER = ("gift", "boom", "time", "fev")
DEADLINE = 1_000_000.0


class Host:
    """A lane D bench host: each suite ``ok`` with an aggregate pair; a suite
    in ``fail`` raises (a timeout), one in ``bad`` answers without one."""

    def __init__(self):
        self.calls: list[dict] = []
        self.fail: set[str] = set()
        self.bad: set[str] = set()

    def context_of(self, digest):
        return 4096

    def sweep_full(self, digests, suites, *, contexts=None, timeout_s=None):
        self.calls.append({"suites": tuple(suites), "timeout_s": timeout_s})
        if self.fail & set(suites):
            raise TimeoutError("w8b: the bench host ran out of allowance")
        out = {}
        for d in digests:
            out[d] = {}
            for s in suites:
                k = ORDER.index(s)
                agg = ({"status": "error", "crps": None, "mase": None, "partial": False}
                       if s in self.bad else
                       {"status": "ok", "crps": 0.40 + 0.01 * k, "mase": 0.80 + 0.01 * k,
                        "partial": False, "bench_method": "observed_mask/3",
                        "data_revision": f"rev-{s}"})
                out[d][s] = {"status": "ok", "rows": [{"item": f"{s}/i0", "crps": 0.5,
                                                       "mase": 1.1}], "aggregate": agg}
        return out


class Clock:
    def __init__(self, t: float = DEADLINE - 7000.0):
        self.t = t

    def __call__(self):
        return self.t


def _kb(tmp_path, host, clock=None, **kw):
    mod = importlib.import_module(KING_BENCH)
    params = inspect.signature(mod.KingBench).parameters
    assert "suite_estimate_s" in params, "KingBench takes no per-suite estimate"
    return mod.KingBench(host, state_dir=tmp_path, spawn=lambda fn: fn(),
                         now=clock or Clock(), **kw)


def _attempt(kb, done):
    return kb.schedule(digest=X, boundary=100, deadline_ts=DEADLINE, on_done=done.append)


def _stored(tmp_path):
    p = tmp_path / "lane_d_king_bench" / f"{X}.json"
    return json.loads(p.read_text()) if p.is_file() else None


def test_one_suite_per_attempt_gift_first_partial_stored_and_published(tmp_path):
    host = Host()
    kb = _kb(tmp_path, host)
    done: list[dict] = []
    assert _attempt(kb, done) is True
    assert [c["suites"] for c in host.calls] == [("gift",)], host.calls
    rec = _stored(tmp_path)
    assert rec is not None, "the gift suite was not stored"
    assert rec["complete"] is False
    assert (rec["gifteval_crps"], rec["gifteval_mase"]) == (0.40, 0.80)
    assert "boom_crps" not in rec and "fev_mase" not in rec
    assert done == [rec], "the partial record was not handed to the status republish"


def test_resumes_at_the_next_missing_suite_and_completes(tmp_path):
    host = Host()
    done: list[dict] = []
    for _ in range(4):
        # a fresh KingBench each time: the progress lives in the store
        assert _attempt(_kb(tmp_path, host), done) is True
    assert [c["suites"] for c in host.calls] == [(s,) for s in ORDER]
    rec = _stored(tmp_path)
    assert rec["complete"] is True
    assert rec["boom_crps"] == pytest.approx(0.41) and rec["fev_mase"] == pytest.approx(0.83)
    assert (rec["gifteval_crps"], rec["gifteval_mase"]) == (0.40, 0.80)
    assert rec["data_revisions"] == {s: f"rev-{s}" for s in ORDER}
    assert [d["complete"] for d in done] == [False, False, False, True]


def test_a_complete_record_is_never_swept_again(tmp_path):
    host = Host()
    kb = _kb(tmp_path, host)
    for _ in range(4):
        _attempt(kb, [])
    assert _stored(tmp_path)["complete"] is True
    assert kb.due(X) is False
    assert _attempt(kb, []) is False
    assert _attempt(_kb(tmp_path, host), []) is False
    assert len(host.calls) == 4, host.calls


def test_too_short_an_allowance_for_one_suite_skips(tmp_path):
    host = Host()
    est = 1800.0
    kb = _kb(tmp_path, host, Clock(DEADLINE - (est - 60.0)), suite_estimate_s=est)
    assert _attempt(kb, []) is False
    assert host.calls == [], "a suite started with less allowance than one suite needs"
    assert kb.due(X) is True, "a skipped king is no longer due"
    kb2 = _kb(tmp_path, host, Clock(DEADLINE - (est + 60.0)), suite_estimate_s=est)
    assert _attempt(kb2, []) is True
    call = host.calls[0]
    assert call["suites"] == ("gift",)
    # the allowance handed to the host (its on-host timeout -k) is the time left
    assert call["timeout_s"] == pytest.approx(est + 60.0)


def test_a_failed_suite_keeps_the_earlier_ones_and_is_retried(tmp_path):
    host = Host()
    kb = _kb(tmp_path, host)
    done: list[dict] = []
    _attempt(kb, done)
    host.fail = {"boom"}
    assert _attempt(kb, done) is True           # started; the sweep then fails
    rec = _stored(tmp_path)
    assert rec is not None and (rec["gifteval_crps"], rec["gifteval_mase"]) == (0.40, 0.80), \
        "the boom failure lost the stored gift suite"
    assert rec["complete"] is False and len(done) == 1
    host.fail = set()
    _attempt(kb, done)
    assert [c["suites"] for c in host.calls] == [("gift",), ("boom",), ("boom",)]
    assert _stored(tmp_path)["boom_crps"] == pytest.approx(0.41)


def test_a_suite_answering_without_aggregates_is_left_out_after_its_attempts(tmp_path):
    host = Host()
    host.bad = {"boom"}
    kb = _kb(tmp_path, host, max_attempts=2)
    for _ in range(5):
        _attempt(kb, [])
    assert [c["suites"] for c in host.calls] == [("gift",), ("boom",), ("boom",), ("time",),
                                                  ("fev",)], host.calls
    rec = _stored(tmp_path)
    assert rec["complete"] is False and "boom_crps" not in rec
    assert rec["fev_crps"] == pytest.approx(0.43)
    assert kb.due(X) is False


def test_the_suite_estimate_knob_parses_and_round_trips():
    from cascade.shared.config import parse_chain_config
    from cascade.validator.lane_d import lane_d_config_from_record, lane_d_config_record

    raw = tomllib.loads(h._shipped_raw())
    cfg = parse_chain_config(raw)
    assert getattr(cfg.lane_d, "king_bench_suite_estimate_s", None) == 1800.0, \
        "no [lane_d] king_bench_suite_estimate_s (default 1800)"
    raw.setdefault("lane_d", {})["king_bench_suite_estimate_s"] = 2400
    cfg = parse_chain_config(raw)
    assert cfg.lane_d.king_bench_suite_estimate_s == 2400.0, \
        "load_chain_config does not parse [lane_d] king_bench_suite_estimate_s"
    for bad in (-1, 0, True, "1800", 10 ** 6):
        raw["lane_d"]["king_bench_suite_estimate_s"] = bad
        with pytest.raises(ValueError):
            parse_chain_config(raw)
    # display only: never in the eval host's judge request
    rec = lane_d_config_record(cfg.lane_d)
    assert "king_bench_suite_estimate_s" not in rec
    assert lane_d_config_from_record(rec).king_bench_suite_estimate_s == 1800.0
