"""The lane D gate's undefined-cell rule (2026-12-28) and consensus.

BOOM has 42 rows whose CRPS or MASE is null for EVERY model (all-zero or
constant series); the gate now leaves those cells out for all roles alike
instead of holding (tests/unit/test_lane_d_gate_undefined_cells.py has the
rule). Nothing signed changes, so the OLD checker other validators run
(release 09f19baa's ``lane_d_findings``) must pass a report crowned on such
rows exactly as it passes a clean one. Here (not in tests/unit) because
``old_tree`` needs the release in git history. Numpy only."""

from __future__ import annotations

import json

from cascade.audit.lane_d_chain import check_gate_rows

from .helpers import old_tree, run_old_checker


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
