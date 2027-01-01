"""Held defers duels (owner 2026-12-01, "we don't need that"). A settlement
with a HELD gate candidate (a ``bench_hold``, re-gated without a duel) duels
NO new entry: held first means none could crown there. Every entry the queue
would have selected is skipped ``pending`` / ``pending_floor`` (an existing
reason), unjudged and uncharged: no forecast check, frozen set, cohort, row
or verdict. The next settlement duels it against whoever is king then (the
held candidate if it passed, else the old KING_D).

X clears at boundary 2 and is held (bench host down). Y readies after it and
is eligible at boundary 3. With no held candidate nothing changes (the report
bytes on main before held first, ``NO_HELD_REPORT_SHA256``).

Satellites never update: every report of the new rule is run through the
released validator lines' satellite checker (``git archive`` of
validator-release-laned-live 890fe6d1 and validator-release-laned-1201
15ae7e96) and must give zero problems and no burn.

On main (before this rule) Y is duelled at boundary 3, so every test here
fails on an AssertionError.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from .helpers import (
    ARM_BLOCK,
    ERA,
    HORIZON,
    MARGIN_H,
    entry_of,
    fixture_key,
    read_state,
    rows_of,
    skips_of,
    verdict_of,
)
from .test_w5g_held_first import _flow, _settle

REPO = Path(__file__).resolve().parents[3]
# The released validator lines (satellites never update), their satellite
# checker blob (cascade/audit/lane_d.py, the same file on both).
RELEASES = {"laned-live": ("890fe6d1c530eedccd4ee764547041e5c607c1ed",
                           "3a342edfaff625b53beb45f98ebbcd54773b841d"),
            "laned-1201": ("15ae7e961bd4973c00551b526614937a0becd18d",
                           "3a342edfaff625b53beb45f98ebbcd54773b841d")}


def _need_rule() -> None:
    """The rule's typed reason exists (so every test fails on the code
    before it by assertion, not an import error)."""
    import cascade.validator.lane_d as lane_d

    assert getattr(lane_d, "HELD_DEFER_REASON", None) == "pending_floor", \
        "lane_d.HELD_DEFER_REASON missing (held defers duels not built)"


def _deferred(f, report: dict, yd: str) -> None:
    """Y was not duelled: a typed ``pending_floor`` skip, its record untouched."""
    assert verdict_of(report, yd) is None, "a held settlement duels no new entry"
    assert rows_of(report, yd) == set(), "no live row for a deferred entry"
    assert report["judged"] == [] and report["cohorts"] == [] and report["rows"] == [], \
        "a held-only settlement is the gate alone (no cohort, row or verdict)"
    assert skips_of(report, yd) == ["pending_floor"], report["skipped"]
    e = entry_of(report, yd)
    assert (e["status"], e["reason"]) == ("pending", "pending_floor"), e
    rec = read_state(f.path)["entries"][yd]
    assert (rec["status"], rec["reason"]) == ("pending", "pending_floor"), rec
    assert rec["used_windows"] == [], "uncharged: no window is spent"
    assert rec.get("frozen_set") is None and not rec.get("gate_hold")
    assert all(s["digest"] != yd for s in report["pay"]["court"])
    assert all(r["digest"] != yd for r in report["gate"]["results"]), \
        "a deferred entry is never gated"


def test_held_settlement_duels_no_new_entry(tmp_path):
    _need_rule()
    f, y = _flow(tmp_path)
    x, h, yd = f.x["digest"], f.h0["digest"], y["digest"]
    report, host = _settle(f, 3, 3, [f.x, y], {x: 0.9, yd: 0.85, h: 1.0})
    _deferred(f, report, yd)
    assert report["crowned"] == x and read_state(f.path)["king"]["digest"] == x
    assert [r["digest"] for r in report["gate"]["results"]] == [x]
    assert yd not in host.swept_digests()


def test_deferred_entry_is_duelled_next_against_the_new_king(tmp_path):
    _need_rule()
    f, y = _flow(tmp_path)
    x, h, yd = f.x["digest"], f.h0["digest"], y["digest"]
    _settle(f, 3, 3, [f.x, y], {x: 0.9, yd: 0.85, h: 1.0})
    nxt, _ = _settle(f, 4, 4, [f.x, y], {yd: 0.85, x: 1.0, h: 1.0})
    v = verdict_of(nxt, yd)
    assert v is not None and v["stage"] == "first" and v["king_digest"] == x, v
    assert rows_of(nxt, yd), "duelled on the next settlement's windows"


@pytest.mark.parametrize("held_mode", ["regress", "fault"])
def test_held_fails_then_the_deferred_entry_duels_the_old_king(tmp_path, held_mode):
    _need_rule()
    f, y = _flow(tmp_path)
    x, h, yd = f.x["digest"], f.h0["digest"], y["digest"]
    spec = {"regress": {x: 1.10}, "fault": {x: "nan"}}[held_mode]
    report, _ = _settle(f, 3, 3, [f.x, y], {**spec, yd: 0.85, h: 1.0})
    outcomes = {r["digest"]: r["outcome"] for r in report["gate"]["results"]}
    assert outcomes == {x: {"regress": "gate_regression", "fault": "checkpoint_fault"}[
        held_mode]}, outcomes
    assert report["crowned"] is None and read_state(f.path)["king"]["digest"] == h
    _deferred(f, report, yd)
    nxt, host = _settle(f, 4, 4, [f.x, y], {yd: 0.85, h: 1.0})
    v = verdict_of(nxt, yd)
    assert v is not None and v["king_digest"] == h, v
    assert nxt["crowned"] == yd and yd in host.swept_digests()


def test_held_again_defers_again(tmp_path):
    _need_rule()
    f, y = _flow(tmp_path)
    x, h, yd = f.x["digest"], f.h0["digest"], y["digest"]
    report, _ = _settle(f, 3, 3, [f.x, y], {x: 0.9, yd: 0.85, h: 1.0}, down={x})
    assert {r["digest"]: r["outcome"] for r in report["gate"]["results"]} == {x: "bench_hold"}
    assert read_state(f.path)["entries"][x]["status"] == "hold"
    _deferred(f, report, yd)


def test_no_held_candidate_is_unchanged(tmp_path):
    """No held candidate: the new entries are duelled as before; the report
    bytes are main's before held first (test_w5g_held_first's fixture)."""
    _need_rule()
    from .test_w5g_held_first import test_no_held_candidate_keeps_max_t_order

    test_no_held_candidate_keeps_max_t_order(tmp_path)


# ── the released satellite checker (never updated) ──────────────────────────


_OLD_CHECK = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
import cascade
assert cascade.__file__.startswith(sys.argv[1]), cascade.__file__
from cascade.shared.config.lane_d import parse_lane_d
from cascade.audit.lane_d import lane_d_findings
raw = json.loads(sys.argv[3])
cfg = parse_lane_d(raw, era_blocks_at=lambda _b: int(sys.argv[5]))
report = json.loads(open(sys.argv[2]).read())
f = lane_d_findings(report, cfg, signer_hotkey=sys.argv[4])
print(json.dumps({"burn": f.burn, "alerts": f.alerts, "transient": f.transient,
                  "findings": f.findings}))
"""


def _old_tree(tmp: Path, which: str) -> Path:
    rel, blob = RELEASES[which]
    dest = tmp / f"old-{which}"
    if dest.exists():
        return dest
    got = subprocess.run(["git", "-C", str(REPO), "rev-parse", f"{rel}:cascade/audit/lane_d.py"],
                         capture_output=True, text=True)
    assert got.returncode == 0 and got.stdout.strip() == blob, \
        (f"the released checker {which} ({rel}) is not readable here", got.stdout, got.stderr)
    raw = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", rel, "cascade"],
                         check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        tf.extractall(dest, filter="data")
    return dest


def _old_findings(tmp: Path, which: str, report: dict, tag: str) -> dict:
    tree = _old_tree(tmp, which)
    raw = {"from_block": ARM_BLOCK, "share": 0.25, "takes_from": "lane_a", "remainder": "burn",
           "contexts": [4096, 8192, 16384], "horizon": HORIZON,
           "forward_margin_hours": MARGIN_H, "max_mirror_lag_hours": 6.0, "min_windows": 24,
           "min_clusters": 4, "bootstrap_B": 200, "public_weight": 0.0,
           "window_ratio_floor": 1e-9, "horizon_bands": []}
    path = tmp / f"report-{which}-{tag}.json"
    path.write_text(json.dumps(report))
    out = subprocess.run([sys.executable, "-I", "-c", _OLD_CHECK, str(tree), str(path),
                          json.dumps(raw), fixture_key("signer").ss58_address, str(ERA)],
                         capture_output=True, text=True, cwd=str(tmp))
    assert out.returncode == 0, f"the old checker crashed: {out.stderr[-2000:]}"
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("which", sorted(RELEASES))
@pytest.mark.parametrize("case", ["held_crowns", "held_fails", "held_again"])
def test_the_released_satellite_checker_accepts_held_defers(tmp_path, which, case):
    _need_rule()
    f, y = _flow(tmp_path / "flow")
    x, h, yd = f.x["digest"], f.h0["digest"], y["digest"]
    spec = {x: 1.10 if case == "held_fails" else 0.9, yd: 0.85, h: 1.0}
    report, _ = _settle(f, 3, 3, [f.x, y], spec, down={x} if case == "held_again" else ())
    _deferred(f, report, yd)
    # the next settlement duels the deferred entry (against X, or the house)
    nxt, _ = _settle(f, 4, 4, [f.x, y], {yd: 0.85, x: 1.0, h: 1.0})
    if case != "held_again":
        assert verdict_of(nxt, yd) is not None, "the deferred entry is duelled next"
    for n in (2, 3, 4):
        got = _old_findings(tmp_path, which, f.reports[n], f"{case}-{n}")
        assert got["transient"] == "", (n, got)
        assert got["burn"] is None, (n, got)
        assert got["findings"] == [], (n, got)
