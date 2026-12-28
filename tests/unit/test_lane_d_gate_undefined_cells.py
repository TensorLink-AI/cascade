"""Lane D gate: a metric undefined on a window for EVERY model is excluded
alike, never a hold (2026-12-28).

Settlement 9817200 drew BOOM. The candidate, KING_D and the house each swept
7413 rows and the SAME 42 cells were null: BOOM series whose target (CRPS
denominator) or seasonal-error scale (MASE) is zero, e.g. ds-162-5T/Short/short
(both null) or ds-183-T/Short/short (CRPS null, MASE finite). DataDog's own
Seasonal-Naive baseline is null on exactly those 42 cells. The gate read the
references' nulls as a defect and held, so every BOOM draw held every
candidate (9649800, 9792900, 9817200, 9819900).

Torch-free: numpy bootstrap only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from types import SimpleNamespace

from cascade.audit.lane_d_chain import check_gate_rows
from cascade.validator.lane_d_bench import (
    classify_suite,
    paired_gate,
    sweep_record_text,
    undefined_cells,
)
from cascade.validator.lane_d_sentinel import _classify as sentinel_classify
from cascade.validator.lane_d_sentinel import _model as sentinel_model

SUITE = "boom"
SESSION = "lane-d-bench/9817200"
BOUNDARY = 9817200
BLOCK_HASH = "0x" + "cf9a7102" * 8
SEED = f"lane-d/1:gate:{BOUNDARY}:{BLOCK_HASH}"
ALPHA, TAU, B = 0.05, 0.01, 500
ROLES = ("candidate", "king_d", "house")
DIGESTS = {r: hashlib.sha256(f"undefined-cells {r}".encode()).hexdigest() for r in ROLES}
N = 60
BOTH_NULL = "ds-162-5T/Short/short"      # zero target AND zero scale
CRPS_NULL = "ds-183-T/Short/short"       # zero target, finite MASE
MASE_NULL = "ds-1641-30T/Short/short"    # finite CRPS, zero scale


def _records(factor: float = 1.0) -> tuple[dict, dict, dict]:
    base = random.Random("undefined-cells base")
    vals = [(math.exp(base.gauss(-0.7, 0.5)), math.exp(base.gauss(0.1, 0.3)))
            for _ in range(N)]
    out = []
    for role in ROLES:
        noise = random.Random(f"undefined-cells {role}")
        f = factor if role == "candidate" else 1.0
        rows = [{"item": f"ds-{i}-H/Short/short",
                 "crps": c * f * math.exp(noise.gauss(0, 0.01)),
                 "mase": m * f * math.exp(noise.gauss(0, 0.01))}
                for i, (c, m) in enumerate(vals)]
        rows += [{"item": BOTH_NULL, "crps": None, "mase": None},
                 {"item": CRPS_NULL, "crps": None, "mase": 0.03 * f},
                 {"item": MASE_NULL, "crps": 0.002 * f, "mase": None}]
        out.append({"session": SESSION, "digest": DIGESTS[role],
                    "suites": {SUITE: {"status": "ok", "rows": rows,
                                       "data_revision": "boom@r1"}}})
    return out[0], out[1], out[2]


def _gate(recs) -> dict:
    return paired_gate(*copy.deepcopy(recs), suite=SUITE, alpha=ALPHA, tau_public=TAU,
                       B=B, seed=SEED)


def _defined_only(recs) -> tuple[dict, dict, dict]:
    """The records without the three items that carry an undefined cell
    (their defined halves dropped too)."""
    out = copy.deepcopy(list(recs))
    for rec in out:
        rows = rec["suites"][SUITE]["rows"]
        keep = [r for r in rows if r["item"] not in (BOTH_NULL, CRPS_NULL, MASE_NULL)]
        rec["suites"][SUITE]["rows"] = keep
    return out[0], out[1], out[2]


def test_undefined_cells_are_the_cells_null_for_every_role():
    recs = _records()
    entries = [r["suites"][SUITE] for r in recs]
    assert undefined_cells(entries) == {(BOTH_NULL, "crps"), (BOTH_NULL, "mase"),
                                        (CRPS_NULL, "crps"), (MASE_NULL, "mase")}


def test_a_cell_null_for_every_role_is_not_a_hold_and_pairs_the_rest():
    recs = _records()
    cls = classify_suite(*copy.deepcopy(recs), suite=SUITE)
    assert cls["outcome"] == "ok" and cls["codes"] == {}, cls
    res = _gate(recs)
    assert res["outcome"] == "pass" and res["hold"] is False, res
    for ref in ("king_d", "house"):
        for m in ("crps", "mase"):
            assert math.isfinite(res["lcb"][ref][m]), res


def test_the_defined_half_of_a_row_still_counts():
    # CRPS_NULL's MASE and MASE_NULL's CRPS pair: the LCBs differ from a gate
    # that dropped those items whole.
    with_half = _gate(_records(factor=1.3))
    without = _gate(_defined_only(_records(factor=1.3)))
    assert with_half["outcome"] == without["outcome"] == "gate_regression"
    assert with_half["lcb"]["king_d"]["crps"] != without["lcb"]["king_d"]["crps"]
    assert with_half["lcb"]["king_d"]["mase"] != without["lcb"]["king_d"]["mase"]


def test_nan_and_inf_on_every_role_are_one_case_with_null():
    recs = _records()
    for rec, v in zip(recs, (float("nan"), None, float("inf")), strict=True):
        rec["suites"][SUITE]["rows"][-3]["crps"] = v
    assert _gate(recs)["lcb"] == _gate(_records())["lcb"]


def test_a_null_on_the_candidate_alone_is_still_its_fault():
    recs = _records()
    recs[0]["suites"][SUITE]["rows"][4]["mase"] = None
    res = _gate(recs)
    assert res["outcome"] == "checkpoint_fault" and res["code"] == "null_metric", res
    # and the defined half of an all-null-CRPS row, null on the candidate only
    recs = _records()
    recs[0]["suites"][SUITE]["rows"][-2]["mase"] = None
    res = _gate(recs)
    assert res["outcome"] == "checkpoint_fault" and res["code"] == "null_metric", res


def test_a_null_on_one_reference_alone_still_holds():
    recs = _records()
    recs[2]["suites"][SUITE]["rows"][4]["crps"] = None
    res = _gate(recs)
    assert res["outcome"] == "bench_hold" and res["codes"] == {"house": "null_metric"}, res


def test_a_reference_error_does_not_turn_undefined_cells_into_the_candidates_fault():
    recs = _records()
    recs[1]["suites"][SUITE] = {"status": "error", "rows": [], "detail": "boom"}
    cls = classify_suite(*recs, suite=SUITE)
    assert cls["outcome"] == "bench_hold" and cls["codes"] == {"king_d": "error"}, cls
    recs = _records()
    recs[0]["suites"][SUITE] = {"status": "error", "rows": [], "detail": "boom"}
    cls = classify_suite(*recs, suite=SUITE)
    assert cls["outcome"] == "checkpoint_fault" and cls["codes"] == {"candidate": "error"}


def test_a_metric_undefined_on_every_item_holds_as_no_shared_items():
    recs = _records()
    for rec in recs:
        for row in rec["suites"][SUITE]["rows"]:
            row["mase"] = None
    res = _gate(recs)
    assert res["outcome"] == "bench_hold" and res["code"] == "no_shared_items", res


def _report_and_rows(recs, res) -> tuple[dict, dict]:
    texts = {role: sweep_record_text(rec) for role, rec in zip(ROLES, recs, strict=True)}
    bound = {role: hashlib.sha256(t.encode("ascii")).hexdigest() for role, t in texts.items()}
    result = {"digest": DIGESTS["candidate"], "outcome": res["outcome"], "lcb": res["lcb"],
              "blocked_by": res.get("blocked_by", []), "session": SESSION, "rows": bound}
    report = {"boundary": BOUNDARY, "crowned": DIGESTS["candidate"],
              "king_before": {"digest": DIGESTS["king_d"]},
              "house": {"digest": DIGESTS["house"]},
              "gate": {"suite": SUITE, "block_hash": BLOCK_HASH, "results": [result]}}
    return report, {bound[r]: texts[r].encode("ascii") for r in ROLES}


def test_the_audit_re_derives_the_same_lcbs_from_the_bound_text():
    recs = _records()
    res = _gate(recs)
    report, rows = _report_and_rows(recs, res)
    cfg = SimpleNamespace(alpha=ALPHA, bootstrap_B=B)
    assert check_gate_rows(report, rows, cfg) == []
    # a null bound on one role only is a mismatch (the rule was not applied)
    bad = copy.deepcopy(list(recs))
    bad[2]["suites"][SUITE]["rows"][4]["crps"] = None
    report, rows = _report_and_rows(bad, res)
    assert check_gate_rows(report, rows, cfg) == ["gate.results[0].lcb"]


def test_the_sentinel_scores_around_undefined_cells():
    recs = _records()
    by_role = dict(zip(("king", "previous_king", "house"), recs, strict=True))
    codes = sentinel_classify(by_role, SUITE)
    assert codes == {}
    model, fault = sentinel_model(DIGESTS["candidate"], recs[0], SUITE, None)
    assert fault is None and model["status"] == "ok", (model, fault)
    assert json.loads(json.dumps(model, allow_nan=False)) == model


# ── end to end: the production step crowns, the frozen checker passes ───────


class _UndefinedCellsHost:
    """W8b's bench host with the same three cells null for every model on
    every suite (as BOOM's all-zero series)."""

    def __init__(self, host):
        self._host = host

    def __getattr__(self, name):
        return getattr(self._host, name)

    def __call__(self, digests, suites):
        out = self._host(digests, suites)
        for per_suite in out.values():
            for entry in per_suite.values():
                rows = entry.get("rows") or []
                if len(rows) > 3:
                    rows[0]["crps"] = rows[0]["mase"] = None
                    rows[1]["crps"] = None
                    rows[2]["mase"] = None
        return out


def test_a_settlement_on_undefined_cells_crowns_and_the_frozen_checker_passes_it(tmp_path):
    from tests.accept.w3b6b import helpers as w3b6b
    from tests.accept.w7a import helpers as w7a
    from tests.accept.w8b import helpers as w8b
    from tests.accept.w_hz.helpers import old_tree, run_old_checker

    clean, clean_rep = w3b6b.gated(tmp_path / "clean")
    cfg = w8b.chain_cfg(tmp_path / "null" / "v")
    host = _UndefinedCellsHost(w8b.BenchHost(w8b.fixture(tmp_path / "null")["house"]["digest"]))
    rig = w8b.Rig(tmp_path / "null", cfg, w8b.fixture(tmp_path / "null"), host=host)
    rig.step(w8b.B1)
    rig.step(w8b.B2)
    rep = json.loads(rig.report_file(w8b.B2).read_text(encoding="ascii"))

    (res,) = w3b6b.gate_results(rep)
    assert res["outcome"] == "pass" and rep["crowned"] == res["digest"], res
    assert rep["crowned"] == clean_rep["crowned"]
    # the main audit re-derives the four LCBs from the bound bytes
    rows = w3b6b.persisted_rows(rig)
    assert check_gate_rows(rep, rows, cfg.lane_d) == []
    assert any(b"null" in v for v in rows.values())
    # the frozen satellite checker (09f19baa): the same verdict as the clean run
    raw = {**w7a.ARMED, **w7a.LIVE_ONLY, **w7a.FIXED_HORIZON}
    signer = w8b.signer().ss58_address
    tree = old_tree(tmp_path)
    got = {}
    for k, r in (("clean", clean_rep), ("null", rep)):
        (tmp_path / f"chk-{k}").mkdir()
        got[k] = run_old_checker(tree, r, raw, signer, tmp_path / f"chk-{k}")
    for k, g in got.items():
        assert g["transient"] == "" and g["burn"] is None, (k, g)
    assert [c for c, _ in got["null"]["findings"]] == [c for c, _ in got["clean"]["findings"]]
