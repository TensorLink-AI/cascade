"""W5d / T7: context-variant measurements and their evidence verifier
(plan rev6 §4 T7, §1.6, §17.1 L4). Contract: README.md.

``scripts/laned/accept W5d --evidence evidence/t7.json`` exports the file as
``$LANED_EVIDENCE``. The ``test_evidence_*`` tests verify it with
:func:`helpers.evidence_problems` (schema ``laned_t7/1``): every ``fits``,
``armed``, ``identical`` and ``passed`` is re-derived from the recorded
numbers, so a hand-edited file fails. Without ``$LANED_EVIDENCE`` they SKIP
with a clear reason, so W5d reaches L3 before the pod run; L4 needs the
``--evidence`` run green on main. When it IS set, missing, malformed, CI-made
or hand-edited evidence fails hard.

The ``test_builder_*`` / ``test_verifier_*`` tests run offline: they build
evidence with ``cascade.eval.lane_d_t7`` from given numbers (no model, no
torch) and prove the verifier accepts it and rejects every tampering.
"""

from __future__ import annotations

import copy
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from .helpers import (
    ALL_CONTEXTS,
    CPU_PEAK_MEM_SOURCE,
    DECLARED_128K,
    HORIZON,
    LAUNCH_CONTEXTS,
    MAX_BUDGET_WALL_S,
    MIN_MODELS,
    PATCH,
    PINNED_TORCH,
    POD_PEAK_MEM_SOURCES,
    ROW_KEYS,
    T7_SCHEMA,
    TRAINED_CONTEXT,
    WP,
    ModelInputs,
    evidence_problems,
    pyramid_contract,
    series,
    tiny_checkpoint,
)

torch_mark = pytest.mark.torch

LAUNCH_HOST = "valpriv-4090"
GPU = "NVIDIA GeForce RTX 4090"
TOOL = {"git_sha": "1f" * 20, "git_dirty": False}
# Measured-looking numbers for the offline builder tests (inputs, not evidence).
WALL = {4096: 610.0, 8192: 1490.0, 16384: 4310.0}
MEM = {4096: 3.1, 8192: 7.4, 16384: 19.8}
# Plan D11 (rev6.18) / T7 (rev6.6): 32k–128k are measured on the eval host that
# scores lane D, like 4k–16k. The numbers are an unofficial probe on that host
# (RTX 4090, 24 GB; 5000 windows, 10 models): inputs to the offline builder,
# not evidence.
LONG_CONTEXTS = (32768, 65536, 131072)
LONG_WALL = {32768: 776.0, 65536: 1551.0, 131072: 3470.0}
LONG_MEM = 9.5
# Host names of every kind: the launch host, an arbitrary name, and the name
# the rev5 kit reserved for the long variants. None of them means anything.
HOST_NAMES = (LAUNCH_HOST, "eval-1", "valeval-laned", "some other pod")


CUDA_PEAK = POD_PEAK_MEM_SOURCES[0]
# RV3: the row builder records what actually ran. Fails on an assertion (not a
# TypeError) where lane_d_t7 predates the RV3 contract.
RV3_ROW_PARAMS = {"input_len", "history_min", "history_max", "peak_mem_source"}


def _t7():
    import cascade.eval.lane_d_t7 as t7

    return t7


def _rv3(t7):
    """The RV3 surface of lane_d_t7, asserted before it is called."""
    have = set(inspect.signature(t7.variant_row).parameters)
    assert have >= RV3_ROW_PARAMS, (
        f"variant_row must record what ran (RV3): missing parameters "
        f"{sorted(RV3_ROW_PARAMS - have)}")
    err = getattr(t7, "ShortHistoryError", None)
    assert isinstance(err, type) and issubclass(err, ValueError), (
        "lane_d_t7.ShortHistoryError (a ValueError) must exist: measure_variant and the "
        "row builder refuse histories shorter than the variant (RV3)")
    return t7


def _row(t7, *, host=LAUNCH_HOST, gpu=GPU, variant, wall_s, peak_mem_gb, budget,
         n_windows=2000, **over):
    kw = {"host": host, "gpu": gpu, "variant": variant, "input_len": variant,
          "history_min": variant, "history_max": 2 * variant, "wall_s": wall_s,
          "peak_mem_gb": peak_mem_gb, "peak_mem_source": CUDA_PEAK, "budget": budget,
          "n_models": MIN_MODELS, "n_windows": n_windows}
    return _rv3(t7).variant_row(**{**kw, **over})


def _accepted(build, what: str):
    """``build()``; a refusal by the kit is an assertion that carries its reason."""
    try:
        return build()
    except ValueError as e:
        raise AssertionError(f"{what}: refused: {e}") from e


def _long_row(t7, variant, *, host=LAUNCH_HOST, mem_gb=24.0, **over):
    """A 32k–128k row measured on ``host`` (default: the launch eval host)."""
    kw = {"host": host, "variant": variant, "wall_s": LONG_WALL[variant],
          "peak_mem_gb": LONG_MEM, "budget": t7.settlement_budget(mem_gb), "n_windows": 5000}
    return _accepted(lambda: _row(t7, **{**kw, **over}),
                     f"variant {variant} measured on host {host!r}")


def _rows(t7, wall=None, mem=None, variants=LAUNCH_CONTEXTS, host=LAUNCH_HOST):
    wall = {**WALL, **(wall or {})}
    mem = {**MEM, **(mem or {})}
    budget = t7.settlement_budget(24.0)
    return [_row(t7, host=host, variant=v, wall_s=wall[v], peak_mem_gb=mem[v], budget=budget)
            for v in variants]


def _fixture() -> dict:
    """Hand-written pod evidence (verifier-only: no lane_d_t7 involved), with
    the numbers chosen so every derived field is right."""
    budget = {"wall_s": MAX_BUDGET_WALL_S, "mem_gb": 24.0}
    rows = [{"host": LAUNCH_HOST, "gpu": GPU, "variant": v, "input_len": v,
             "history_min": v, "history_max": v + 4096, "wall_s": WALL[v],
             "peak_mem_gb": MEM[v], "peak_mem_source": CUDA_PEAK, "budget": dict(budget),
             "fits": True, "n_models": MIN_MODELS, "n_windows": 2000}
            for v in LAUNCH_CONTEXTS]
    return {"schema": T7_SCHEMA, "wp": WP, "source": "pod", "torch": PINNED_TORCH,
            "tool": dict(TOOL), "measured_at": "2026-11-22T10:00:00+00:00", "rows": rows,
            "short_window": {**_short(), "identical": True}, "armed": list(LAUNCH_CONTEXTS),
            "passed": True}


def _short(max_abs_diff=0.0):
    return {"base_context": TRAINED_CONTEXT, "declared_context": DECLARED_128K,
            "n_windows": 400, "max_abs_diff": max_abs_diff}


def _good(**kw) -> dict:
    t7 = _t7()
    rows = kw.pop("rows", None) or _rows(t7)
    return t7.build_evidence(rows, short_window=kw.pop("short_window", _short()), tool=dict(TOOL),
                             torch_version=kw.pop("torch_version", PINNED_TORCH),
                             source=kw.pop("source", "pod"))


def _evidence() -> dict:
    path = os.environ.get("LANED_EVIDENCE")
    if not path:
        pytest.skip("LANED_EVIDENCE is unset: no T7 evidence to verify yet. L4 needs "
                    "`scripts/laned/accept W5d --evidence evidence/t7.json` green on main "
                    "(the T7 pod run writes evidence/t7.json with cascade.eval.lane_d_t7; "
                    "see tests/accept/w5d/README.md)")
    p = Path(path)
    assert p.is_file(), f"LANED_EVIDENCE={path} does not exist"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise AssertionError(f"LANED_EVIDENCE={path} is not JSON: {e}") from None


# ── the pod's evidence ───────────────────────────────────────────────────────


def test_evidence_schema_and_rederived_numbers():
    problems = evidence_problems(_evidence())
    assert problems == [], "T7 evidence rejected:\n  " + "\n  ".join(problems)


def test_evidence_t7_gate_identical_short_windows_and_4096_fits():
    ev = _evidence()
    assert ev.get("short_window", {}).get("identical") is True, (
        "T7: a 4k model and its declared-128k copy must score identically on ≤ 4096-history "
        f"windows; got {ev.get('short_window')}")
    assert TRAINED_CONTEXT in ev.get("armed", []), ev.get("armed")
    assert ev.get("passed") is True, ev.get("passed")


# ── the builder (offline, no torch) ──────────────────────────────────────────


def test_builder_constants():
    t7 = _t7()
    assert t7.SCHEMA == T7_SCHEMA
    assert tuple(t7.LAUNCH_VARIANTS) == LAUNCH_CONTEXTS


def test_builder_has_no_host_name_rule():
    """Plan D11 (rev6.18) / T7 (rev6.6): nothing in the kit names a host. A
    variant is measured on whatever host scores lane D."""
    t7 = _t7()
    for name in ("S8_HOST", "MAX_LAUNCH_VARIANT"):
        assert not hasattr(t7, name), f"lane_d_t7.{name} is the rev5 host pin: remove it"
        assert name not in t7.__all__
    src = inspect.getsource(t7)
    assert "valeval-laned" not in src, "lane_d_t7 still names a host"


@pytest.mark.parametrize("host", HOST_NAMES)
@pytest.mark.parametrize("variant", LONG_CONTEXTS)
def test_builder_accepts_a_long_variant_on_any_host_name(variant, host):
    """A 32k/64k/128k row is accepted whatever the host is called, survives
    build_evidence as pod evidence, and is armed because its numbers fit."""
    t7 = _t7()
    r = _long_row(t7, variant, host=host)
    assert (r["host"], r["gpu"], r["variant"], r["input_len"]) == (host, GPU, variant, variant)
    assert r["peak_mem_source"] == CUDA_PEAK and r["fits"] is True, r
    ev = _accepted(lambda: _good(rows=[*_rows(t7), r]),
                   f"evidence with a {variant} row on {host!r}")
    assert ev["source"] == "pod"
    got = {x["variant"]: x for x in ev["rows"]}[variant]
    assert got["host"] == host and got["peak_mem_source"] == CUDA_PEAK and got["fits"] is True
    assert ev["armed"] == [*LAUNCH_CONTEXTS, variant] and ev["passed"] is True
    assert evidence_problems(ev, check_git=False) == []


@pytest.mark.parametrize("host", HOST_NAMES)
def test_builder_accepts_a_launch_variant_on_any_host_name(host):
    """The other direction of the old pin: 4k–16k rows on any host name."""
    t7 = _t7()
    ev = _accepted(lambda: _good(rows=_rows(t7, host=host)), f"launch rows on {host!r}")
    assert {r["host"] for r in ev["rows"]} == {host}
    assert ev["armed"] == list(LAUNCH_CONTEXTS) and ev["passed"] is True
    assert evidence_problems(ev, check_git=False) == []


def test_builder_all_six_variants_on_the_one_eval_host():
    t7 = _t7()
    rows = [*_rows(t7), *(_long_row(t7, v) for v in LONG_CONTEXTS)]
    ev = _accepted(lambda: _good(rows=rows), "all six variants on the launch eval host")
    assert [r["variant"] for r in ev["rows"]] == list(ALL_CONTEXTS)
    assert {(r["host"], r["gpu"]) for r in ev["rows"]} == {(LAUNCH_HOST, GPU)}
    assert ev["armed"] == list(ALL_CONTEXTS) and ev["passed"] is True
    assert evidence_problems(ev, check_git=False) == []
    json.dumps(ev)


@pytest.mark.parametrize("over", [{"wall_s": MAX_BUDGET_WALL_S + 1.0}, {"peak_mem_gb": 24.5}],
                         ids=["wall", "memory"])
@pytest.mark.parametrize("variant", LONG_CONTEXTS)
def test_builder_does_not_arm_a_long_variant_over_budget(variant, over):
    """A long variant is gated by its numbers alone: over the wall budget or
    over the host GPU's memory it is recorded with fits = False and not armed."""
    t7 = _t7()
    r = _long_row(t7, variant, **over)
    assert r["fits"] is False, r
    ev = _accepted(lambda: _good(rows=[*_rows(t7), r]), f"evidence with an over-budget {variant}")
    got = {x["variant"]: x for x in ev["rows"]}[variant]
    assert got["fits"] is False and variant not in ev["armed"]
    assert ev["armed"] == list(LAUNCH_CONTEXTS) and ev["passed"] is True
    assert evidence_problems(ev, check_git=False) == []
    # a hand edit that arms it anyway is caught by the verifier
    edited = copy.deepcopy(ev)
    for x in edited["rows"]:
        if x["variant"] == variant:
            x["fits"] = True
    edited["armed"] = sorted([*edited["armed"], variant])
    assert any(".fits" in p for p in evidence_problems(edited, check_git=False))


def test_builder_budget_is_half_a_settlement():
    t7 = _t7()
    b = t7.settlement_budget(24.0)
    assert b == {"wall_s": MAX_BUDGET_WALL_S, "mem_gb": 24.0}
    assert t7.settlement_budget(96.0, settlement_blocks=450)["wall_s"] == MAX_BUDGET_WALL_S / 2


def test_builder_row_fits_only_inside_wall_and_memory():
    t7 = _t7()
    budget = t7.settlement_budget(24.0)

    def row(wall, mem):
        return _row(t7, variant=8192, wall_s=wall, peak_mem_gb=mem, budget=budget, n_windows=10)

    r = row(1000.0, 10.0)
    assert r["fits"] is True and r["variant"] == 8192 and r["budget"] == budget
    assert set(r) == set(ROW_KEYS), sorted(set(r) ^ set(ROW_KEYS))
    assert row(MAX_BUDGET_WALL_S, 24.0)["fits"] is True
    assert row(MAX_BUDGET_WALL_S + 0.5, 10.0)["fits"] is False
    assert row(1000.0, 24.5)["fits"] is False


def test_builder_row_refuses_malformed_input():
    t7 = _rv3(_t7())
    budget = t7.settlement_budget(24.0)
    good = {"host": LAUNCH_HOST, "gpu": GPU, "variant": 4096, "input_len": 4096,
            "history_min": 4096, "history_max": 5000, "wall_s": 1.0, "peak_mem_gb": 1.0,
            "peak_mem_source": CUDA_PEAK, "budget": budget, "n_models": MIN_MODELS,
            "n_windows": 1}
    for bad in ({"variant": 12288, "input_len": 12288, "history_min": 12288,
                 "history_max": 12288},
                {"variant": 2048, "input_len": 2048, "history_min": 2048},
                {"n_models": MIN_MODELS - 1},
                {"n_windows": 0}, {"wall_s": 0.0}, {"peak_mem_gb": float("nan")},
                {"host": ""}, {"host": "   "}, {"host": None}, {"gpu": ""},
                {"variant": 32768, "input_len": 32768, "history_min": 32767,
                 "history_max": 32768},
                {"variant": 32768, "input_len": 16384, "history_min": 32768,
                 "history_max": 32768}):
        with pytest.raises(ValueError):
            t7.variant_row(**{**good, **bad})


def test_builder_row_records_the_input_that_ran():
    """RV3: a row carries the model input length and the history range."""
    t7 = _t7()
    budget = t7.settlement_budget(24.0)
    r = _row(t7, variant=16384, wall_s=4000.0, peak_mem_gb=19.0, budget=budget,
             history_min=16384, history_max=20000)
    assert (r["input_len"], r["history_min"], r["history_max"]) == (16384, 16384, 20000), r
    assert r["peak_mem_source"] == CUDA_PEAK, r


@pytest.mark.parametrize("over", [
    {"input_len": 4096},                       # an 8192 row whose model ran at 4096
    {"input_len": 8160},                       # one patch short of the variant
    {"input_len": 16384},                      # longer than the variant: impossible
    {"history_max": 8000, "history_min": 8192},  # max < min
])
def test_builder_row_refuses_an_input_that_is_not_the_variant(over):
    t7 = _t7()
    budget = t7.settlement_budget(24.0)
    with pytest.raises(ValueError):
        _row(t7, variant=8192, wall_s=1000.0, peak_mem_gb=7.0, budget=budget, **over)


@pytest.mark.parametrize("history_min", [64, 4096, 8191])
def test_builder_row_refuses_short_history_with_a_typed_error(history_min):
    """RV3: a variant row on windows shorter than the variant is never built
    (it would silently time a shorter model input)."""
    t7 = _rv3(_t7())
    budget = t7.settlement_budget(24.0)
    with pytest.raises(t7.ShortHistoryError):
        _row(t7, variant=8192, wall_s=1000.0, peak_mem_gb=7.0, budget=budget,
             history_min=history_min, history_max=9000)


@pytest.mark.parametrize("source", ["", "ru_maxrss", "cuda", None])
def test_builder_row_refuses_an_unknown_peak_mem_source(source):
    t7 = _t7()
    budget = t7.settlement_budget(24.0)
    with pytest.raises(ValueError):
        _row(t7, variant=4096, wall_s=600.0, peak_mem_gb=3.0, budget=budget,
             peak_mem_source=source)


def test_builder_pod_evidence_refuses_process_peak_rss():
    """RV3: CPU process-lifetime ru_maxrss is never a budget input."""
    t7 = _t7()
    budget = t7.settlement_budget(24.0)
    rows = _rows(t7)
    rows[0] = _row(t7, variant=4096, wall_s=600.0, peak_mem_gb=3.0, budget=budget,
                   peak_mem_source=CPU_PEAK_MEM_SOURCE)
    with pytest.raises(ValueError):
        t7.build_evidence(rows, short_window=_short(), tool=dict(TOOL),
                          torch_version=PINNED_TORCH, source="pod")
    ev = t7.build_evidence(rows, short_window=_short(), tool=dict(TOOL),
                           torch_version=PINNED_TORCH, source="ci")
    assert ev["rows"][0]["peak_mem_source"] == CPU_PEAK_MEM_SOURCE
    problems = evidence_problems(ev, check_git=False)
    assert any(p.startswith("rows[0].peak_mem_source") for p in problems), problems


@pytest.mark.parametrize("edit", [
    {"input_len": 4096},
    {"history_min": 4096},
    {"peak_mem_source": CPU_PEAK_MEM_SOURCE},
])
def test_builder_refuses_a_hand_edited_row(edit):
    """build_evidence re-checks rows it is handed, not only variant_row's output."""
    t7 = _t7()
    rows = _rows(t7)
    rows[1] = {**rows[1], **edit}
    with pytest.raises(ValueError):
        t7.build_evidence(rows, short_window=_short(), tool=dict(TOOL),
                          torch_version=PINNED_TORCH, source="pod")


def test_verifier_accepts_builder_evidence():
    ev = _good()
    assert ev["schema"] == T7_SCHEMA and ev["wp"] == WP and ev["source"] == "pod"
    assert [r["variant"] for r in ev["rows"]] == list(LAUNCH_CONTEXTS)
    assert ev["armed"] == list(LAUNCH_CONTEXTS)
    assert ev["short_window"]["identical"] is True
    assert ev["passed"] is True
    assert evidence_problems(ev, check_git=False) == []
    json.dumps(ev)


def test_builder_arms_only_variants_that_fit():
    t7 = _t7()
    ev = _good(rows=_rows(t7, wall={16384: MAX_BUDGET_WALL_S + 900.0}))
    assert ev["armed"] == [4096, 8192]
    assert [r["fits"] for r in ev["rows"]] == [True, True, False]
    assert ev["passed"] is True
    assert evidence_problems(ev, check_git=False) == []
    ev = _good(rows=_rows(t7, mem={8192: 30.0, 16384: 60.0}))
    assert ev["armed"] == [4096]


def test_builder_fails_when_short_windows_differ():
    ev = _good(short_window=_short(max_abs_diff=1.5e-7))
    assert ev["short_window"]["identical"] is False and ev["passed"] is False
    assert evidence_problems(ev, check_git=False) == []


def test_builder_fails_without_every_launch_variant_or_when_4096_does_not_fit():
    t7 = _t7()
    ev = _good(rows=_rows(t7, variants=(4096, 8192)))
    assert ev["passed"] is False
    assert any("launch variants" in p for p in evidence_problems(ev, check_git=False))
    ev = _good(rows=_rows(t7, wall={4096: MAX_BUDGET_WALL_S + 1.0}))
    assert ev["passed"] is False and 4096 not in ev["armed"]
    assert evidence_problems(ev, check_git=False) == []


def test_builder_with_long_rows_from_a_bigger_host():
    """A bigger host is needed only when a variant does not fit: its rows sit
    in the same document, each with its own host, gpu and budget."""
    t7 = _t7()
    budget = t7.settlement_budget(96.0)
    big = [_accepted(lambda v=v, w=w, m=m: _row(
               t7, host="bigger-eval-host", gpu="NVIDIA RTX PRO 6000", variant=v, wall_s=w,
               peak_mem_gb=m, budget=budget, n_windows=300), f"variant {v} on a bigger host")
           for v, w, m in ((32768, 3100.0, 41.0), (65536, 5300.0, 77.0), (131072, 9800.0, 140.0))]
    ev = _good(rows=_rows(t7) + big)
    assert ev["armed"] == [4096, 8192, 16384, 32768, 65536]
    assert evidence_problems(ev, check_git=False) == []


# ── the verifier rejects tampering ───────────────────────────────────────────


def _tampered(edit, base="builder") -> list[str]:
    ev = copy.deepcopy(_fixture() if base == "fixture" else _good())
    edit(ev)
    return evidence_problems(ev, check_git=False)


def test_verifier_accepts_the_fixture_evidence():
    assert evidence_problems(_fixture(), check_git=False) == []


def _drop(key, i=1):
    return lambda e: e["rows"][i].pop(key)


def _set(key, value, i=1):
    return lambda e: e["rows"][i].__setitem__(key, value)


# RV3: a variant row must have exercised its variant, and its memory must be
# the variant's own CUDA peak. rows[1] is the 8192 row.
RV3_EDITS = [
    (_drop("input_len"), "rows[1]: missing"),
    (_drop("history_min"), "rows[1]: missing"),
    (_drop("history_max"), "rows[1]: missing"),
    (_drop("peak_mem_source"), "rows[1]: missing"),
    (_set("input_len", 4096), "rows[1].input_len"),        # ran as a 4k model
    (_set("input_len", 8160), "rows[1].input_len"),
    (_set("input_len", 8192.0), "rows[1].input_len"),
    (_set("input_len", None), "rows[1].input_len"),
    (_set("history_min", 6000), "rows[1].history_min"),     # windows shorter than 8192
    (_set("history_min", 8191), "rows[1].history_min"),
    (_set("history_min", "8192"), "rows[1].history_min"),
    (_set("history_max", 8191), "rows[1].history_max"),     # below history_min
    (_set("peak_mem_source", CPU_PEAK_MEM_SOURCE), "rows[1].peak_mem_source"),
    (_set("peak_mem_source", "ru_maxrss"), "rows[1].peak_mem_source"),
    (_set("peak_mem_source", None), "rows[1].peak_mem_source"),
]


@pytest.mark.parametrize("edit, prefix", RV3_EDITS)
def test_verifier_rejects_a_row_that_did_not_exercise_its_variant(edit, prefix):
    """Verifier-only (the hand-written fixture; no lane_d_t7)."""
    problems = _tampered(edit, base="fixture")
    assert any(p.startswith(prefix) for p in problems), problems


@pytest.mark.parametrize("edit, prefix", RV3_EDITS)
def test_verifier_rejects_builder_evidence_that_did_not_exercise_its_variant(edit, prefix):
    problems = _tampered(edit)
    assert any(p.startswith(prefix) for p in problems), problems


@pytest.mark.parametrize("edit, prefix", [
    (lambda e: e.__setitem__("schema", "laned_t7/0"), "schema"),
    (lambda e: e.__setitem__("wp", "W0b"), "wp"),
    (lambda e: e.__setitem__("source", "ci"), "source"),
    (lambda e: e.__setitem__("torch", "2.5.0+cu124"), "torch"),
    (lambda e: e["tool"].__setitem__("git_dirty", True), "tool.git_dirty"),
    (lambda e: e["tool"].__setitem__("git_sha", "main"), "tool.git_sha"),
    (lambda e: e.__setitem__("measured_at", "yesterday"), "measured_at"),
    (lambda e: e.__setitem__("rows", []), "rows"),
    (lambda e: e["rows"][2].__setitem__("fits", False), "rows[2].fits"),
    (lambda e: e["rows"][1].__setitem__("wall_s", MAX_BUDGET_WALL_S * 2), "rows[1].fits"),
    (lambda e: e["rows"][0]["budget"].__setitem__("wall_s", 10800.0), "rows[0].budget"),
    (lambda e: e["rows"][2].__setitem__("host", ""), "rows[2].host"),
    (lambda e: e["rows"][2].__setitem__("gpu", " "), "rows[2].gpu"),
    (lambda e: e["rows"][0].__setitem__("n_models", 1), "rows[0].n_models"),
    (lambda e: e["rows"][0].__setitem__("variant", 12288), "rows[0].variant"),
    (lambda e: e["rows"].__setitem__(1, copy.deepcopy(e["rows"][0])), "rows"),
    (lambda e: e.__setitem__("armed", [4096, 8192, 16384, 32768]), "armed"),
    (lambda e: e["short_window"].__setitem__("max_abs_diff", 2e-6), "short_window.identical"),
    (lambda e: e["short_window"].__setitem__("declared_context", 16384), "short_window"),
    (lambda e: e.__setitem__("passed", False), "passed"),
])
@pytest.mark.parametrize("base", ["fixture", "builder"])
def test_verifier_rejects_a_hand_edit(edit, prefix, base):
    problems = _tampered(edit, base=base)
    assert any(p.startswith(prefix) for p in problems), problems


@pytest.mark.parametrize("host", HOST_NAMES)
@pytest.mark.parametrize("base", ["fixture", "builder"])
def test_verifier_has_no_host_name_rule(host, base):
    """Verifier side of D11 (rev6.18): any host name on any row verifies; a
    hand-written 32k row measured on the launch eval host verifies too."""
    assert _tampered(lambda e: [r.__setitem__("host", host) for r in e["rows"]], base=base) == []
    ev = _fixture()
    for v in LONG_CONTEXTS:
        ev["rows"].append({**ev["rows"][0], "host": host, "variant": v, "input_len": v,
                           "history_min": v, "history_max": v + 64,
                           "wall_s": LONG_WALL[v], "peak_mem_gb": LONG_MEM, "n_windows": 5000})
    ev["armed"] = list(ALL_CONTEXTS)
    assert evidence_problems(ev, check_git=False) == []


def test_verifier_rejects_a_hidden_failure():
    """A failing run edited to look passing: identical flipped, passed flipped."""
    ev = _good(short_window=_short(max_abs_diff=3e-5))
    assert ev["passed"] is False
    ev["short_window"]["identical"] = True
    ev["passed"] = True
    problems = evidence_problems(ev, check_git=False)
    assert any(p.startswith("short_window.identical") for p in problems), problems


def test_verifier_rejects_ci_made_evidence():
    ev = _good(source="ci")
    assert ev["source"] == "ci"
    assert any(p.startswith("source") for p in evidence_problems(ev, check_git=False))


def test_verifier_rejects_an_unknown_tool_sha():
    ev = _good()
    ev["tool"]["git_sha"] = "0123456789abcdef0123456789abcdef01234567"
    assert any("not a commit" in p for p in evidence_problems(ev, check_git=True))


# ── measurement helpers ──────────────────────────────────────────────────────


@pytest.mark.parametrize("context, lengths", [
    (8192, (8192, 9000, 4096)),        # one window would silently run at 4096
    (16384, (16383, 20000)),
    (4096, (64,)),
    (32768, (32767,)),
])
def test_measure_variant_refuses_short_history_before_loading(monkeypatch, tmp_path,
                                                              context, lengths):
    """RV3: never time a variant on windows the no-pad scorer would truncate
    below it. The refusal is typed and comes before torch or the checkpoint."""
    t7 = _rv3(_t7())
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(t7.ShortHistoryError):
        t7.measure_variant(tmp_path / "absent", [series(n, seed=n) for n in lengths],
                           context=context, horizon=HORIZON, host=LAUNCH_HOST, gpu=GPU,
                           n_models=MIN_MODELS, budget=t7.settlement_budget(24.0),
                           device="cuda:0")


def test_short_window_check_refuses_history_over_4096_before_loading(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "torch", None)
    t7 = _t7()
    with pytest.raises(ValueError):
        t7.short_window_check(tmp_path / "absent", [series(256, 0), series(4097, 1)],
                              horizon=HORIZON)


@torch_mark
def test_measure_variant_and_short_window_check_on_a_tiny_model(tmp_path):
    import torch

    t7 = _rv3(_t7())
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        ckpt = tiny_checkpoint(tmp_path / "entry", pyramid_contract(), seed=11,
                               median_shift=0.0, bf16=True)
        # RV3: every window reaches the variant, so the model really runs at 8192.
        hists = [series(n, seed=n) for n in (8192, 8200, 9000, 12000)]
        budget = t7.settlement_budget(24.0)
        with ModelInputs() as seen:
            row = t7.measure_variant(ckpt, hists, context=8192, horizon=HORIZON,
                                     host=LAUNCH_HOST, gpu="cpu", n_models=MIN_MODELS,
                                     budget=budget, device="cpu")
        short = [series(n, seed=n) for n in (64, 900, 4096)]
        sw = t7.short_window_check(ckpt, short, horizon=HORIZON)
    finally:
        torch.set_num_threads(threads)
    extra = (HORIZON + PATCH - 1) // PATCH
    assert seen.shapes and all(s[2] == 8192 // PATCH + extra for s in seen.shapes), seen.shapes
    assert sum(s[0] for s in seen.shapes) == len(hists), seen.shapes
    assert row["input_len"] == 8192, row
    assert (row["history_min"], row["history_max"]) == (8192, 12000), row
    # CPU: ru_maxrss is the process-lifetime peak, labelled and never a budget input.
    assert row["peak_mem_source"] == CPU_PEAK_MEM_SOURCE, row
    with pytest.raises(ValueError):
        t7.build_evidence([row], short_window=sw, tool=dict(TOOL),
                          torch_version=PINNED_TORCH, source="pod")
    assert row["variant"] == 8192 and row["n_windows"] == len(hists)
    assert row["n_models"] == MIN_MODELS and row["budget"] == budget
    assert np.isfinite(row["wall_s"]) and row["wall_s"] > 0
    assert np.isfinite(row["peak_mem_gb"]) and row["peak_mem_gb"] > 0
    assert row["fits"] is (row["wall_s"] <= budget["wall_s"]
                           and row["peak_mem_gb"] <= budget["mem_gb"])
    assert sw["base_context"] == TRAINED_CONTEXT and sw["declared_context"] == DECLARED_128K
    assert sw["n_windows"] == 3 and sw["max_abs_diff"] == 0.0 and sw["identical"] is True
    ev = t7.build_evidence(_rows(t7), short_window=sw, tool=dict(TOOL),
                           torch_version=PINNED_TORCH, source="pod")
    assert evidence_problems(ev, check_git=False) == []
