"""A cohort's draw is charged against ``max_windows_per_settlement`` only for
windows no earlier cohort of the settlement judged (owner 2026-12-01).

Live case (settlement 9630000, 22:27 UTC): three members (5GHAPfhm,
5ELRsGeL, 5GhPUmHV) with frozen sets of 10-11k windows waited
``pending_floor``. The fresh share was not the cause (641 fresh windows of
5ELRsGeL allow a 3,205-window draw at 0.2): the three earlier cohorts had
judged 4,112 unique windows of 5,000, and the old rule charged a whole draw
against the 888 left, under ``min_windows`` 1,000 (``window_budget``), though
the later members' sets overlapped what had been judged.

Now a re-judged window costs nothing: the draw (same seed, same algorithm)
takes the full cap when its NEW windows fit what is left, else the largest
size whose new windows fit. The unique judged total stays within the cap,
which is what every released checker counts.
"""

from __future__ import annotations

import logging
import subprocess

import pytest

from tests.accept.w_hz.helpers import (
    BAND_RAW,
    BOUNDARY_1,
    CHALLENGER_UID,
    HASH_A,
    HOUR,
    LIVE_ONLY,
    MINUTE,
    REPO,
    T0,
    band_cfg,
    band_series,
    entry,
    feeds_for,
    fixture_key,
    forecasts,
    house,
    old_tree,
    run_old_checker,
    settle,
    write_band_pool,
)

from .helpers import BOUNDARY_1 as W5C_BOUNDARY
from .helpers import (
    T_A,
    T_B,
    T_C,
    band_start,
    group,
    lane_d_cfg,
    model_forecasts,
    read_state,
    skipped_reasons,
    uids,
    wids,
    write_pool,
)
from .helpers import entry as w5c_entry
from .helpers import house as w5c_house
from .helpers import settle as w5c_settle

# The released satellite checkers (satellites never update): the deployed
# validator release validator-release-laned-1201c and the live line.
RELEASED = ("86b3dba1", "890fe6d1")


def _bands():
    return (group("bandA", 2, band_start(T_A)), group("bandB", 2, band_start(T_B)),
            group("bandC", 6, band_start(T_C)))


def _run(tmp_path, records, members, *, skip=None, **over):
    cfg = lane_d_cfg(**over)
    h = w5c_house()
    pool = write_pool(tmp_path / "pool", records, "w5c-budget")
    skip = skip or {}
    fc = {h["digest"]: model_forecasts(records, "bad", "house")}
    for e in members:
        fc[e["digest"]] = model_forecasts(records, "good", e["digest"],
                                          skip=skip.get(e["digest"], ()))
    path = tmp_path / "state" / "lane_d_state.json"
    s = w5c_settle(cfg, W5C_BOUNDARY, pool, list(members), h, fc, uids(*members), path)
    return s, path


def _cohort(report, e) -> dict | None:
    got = [c for c in report["cohorts"] if e["digest"] in c["members"]]
    assert len(got) <= 1
    return got[0] if got else None


def test_later_members_are_judged_on_windows_an_earlier_cohort_judged(tmp_path):
    """max_windows_per_settlement 50: A (earliest) draws its 40 windows; B
    (32) and C (24) need no new window, so both are judged (on the base 10
    were left, under the 24-window floor, and both waited)."""
    a_band, b_band, c_band = _bands()
    A, B, C = (w5c_entry("alpha", reveal_ts=T_A), w5c_entry("bravo", reveal_ts=T_B),
               w5c_entry("charlie", reveal_ts=T_C))
    s, _ = _run(tmp_path, a_band + b_band + c_band, (A, B, C), max_windows_per_settlement=50)
    assert [c["members"] for c in s.report["cohorts"]] == \
        [[A["digest"]], [B["digest"]], [C["digest"]]], \
        "a later member was starved by windows an earlier cohort already judged"
    assert sorted(_cohort(s.report, B)["window_ids"]) == wids(b_band + c_band)
    assert sorted(_cohort(s.report, C)["window_ids"]) == wids(c_band)
    assert len({w["window_id"] for w in s.report["windows"]}) <= 50
    assert s.report["skipped"] == []


def _a_without_half_of_band_c():
    a_band, b_band, c_band = _bands()
    A, C = w5c_entry("alpha", reveal_ts=T_A), w5c_entry("charlie", reveal_ts=T_C)
    # A has no forecast on 12 of band C (3 per source): A is judged on 28
    # windows; C's 24 hold 12 A did not judge
    return a_band + b_band + c_band, A, C, wids(c_band[:12]), c_band


def test_only_new_windows_are_charged(tmp_path):
    """Cap 40: A judges 28, 12 are left; C needs 12 new windows (its other 12
    A judged), so C is judged on all 24 (on the base C's whole draw was
    charged against the 12 left, under the floor)."""
    records, A, C, gone, c_band = _a_without_half_of_band_c()
    s, _ = _run(tmp_path, records, (A, C), skip={A["digest"]: gone},
                max_windows_per_settlement=40)
    assert len(_cohort(s.report, A)["window_ids"]) == 28
    cc = _cohort(s.report, C)
    assert cc is not None, "the re-judged windows were charged against the budget"
    assert sorted(cc["window_ids"]) == wids(c_band)
    assert len({w["window_id"] for w in s.report["windows"]}) == 40


def test_below_the_floor_after_reuse_still_waits_and_is_logged(tmp_path, caplog):
    """Cap 30: A judges 28, 2 are left; C needs 12 new windows, and a draw
    with at most 2 new ones is under the 24-window floor: C waits
    ``pending_floor`` (the existing reason) and the validator logs the
    budget skip."""
    records, A, C, gone, _ = _a_without_half_of_band_c()
    with caplog.at_level(logging.INFO, logger="cascade.validator.lane_d"):
        s, path = _run(tmp_path, records, (A, C), skip={A["digest"]: gone},
                       max_windows_per_settlement=30)
    assert _cohort(s.report, C) is None
    assert skipped_reasons(s.report, C["digest"]) == ["pending_floor"]
    assert read_state(path)["entries"][C["digest"]]["reason"] == "pending_floor"
    assert len({w["window_id"] for w in s.report["windows"]}) <= 30
    msgs = [r.getMessage() for r in caplog.records]
    assert f"lane_d_budget_skip {C['digest']} budget_left=2 need=12" in msgs, msgs


def test_the_draw_shrinks_to_fit_the_new_windows_left():
    """The draw size is the largest whose new windows fit what is left:
    30 of 30 cap spent on 20 windows the cohort shares plus 10 others, so
    the cohort's draw keeps only re-judged windows (20)."""
    import cascade.validator.lane_d as lane_d

    fn = getattr(lane_d, "_drawn_in_budget", None)
    assert fn is not None, "no draw charged for new windows only"
    cfg = lane_d_cfg(max_windows_per_settlement=30, min_windows=8, min_clusters=4)
    cands = [({"window_id": f"w{i:02d}", "source": f"s{i % 4}"}, {}, None) for i in range(40)]
    out = {f"w{i:02d}": {} for i in range(20)} | {f"x{i}": {} for i in range(10)}
    ws, _, ok, used, need = fn(cands, cfg, None, out)
    assert [w["window_id"] for w, _, _ in ws] == [f"w{i:02d}" for i in range(20)]
    assert ok and used == 20 and need == 10


# ── six members: the old rule starved the last three ────────────────────────

SHARE, EMBARGO = 0.2, 48.0
OVER = {"min_fresh_window_share": SHARE, "embargo_hours": EMBARGO,
        "max_windows_per_settlement": 150, "min_windows": 56}


def _fleet(tag, start, n):
    return [band_series(f"{tag}-s{i % 4}-{i}", f"src{i % 4}", freq="min", step=MINUTE,
                        region=736, start=start + i * 7, bound=start) for i in range(n)]


def _six_member_report(tmp_path):
    """Six members 4 h apart, each with a small fleet of its own after its T
    and a common fleet after the last T. Each member draws ~64 windows,
    mostly shared: 147 unique of 382 judged. Under the old rule (cap 150,
    floor 56) the fourth member's draw got 55 and the last three waited."""
    from cascade.validator.lane_d import load_pool_for

    cfg = band_cfg(**OVER)
    ts = [T0 + i * 4 * HOUR for i in range(6)]
    es = [entry(f"six{i}", reveal_ts=t) for i, t in enumerate(ts)]
    h = house()
    fl = [s for i, t in enumerate(ts) for s in _fleet(f"own{i}", t + HOUR, 4)]
    fl += _fleet("common", ts[-1] + HOUR, 40)
    d = write_band_pool(tmp_path / "pool", fl, feeds=feeds_for(fl, EMBARGO), snapshot="six")
    p = load_pool_for(d, cfg)
    fc = forecasts([p], [e["digest"] for e in es], h["digest"])
    out = settle(cfg, BOUNDARY_1, d, es, h, fc,
                 {e["hotkey"]: CHALLENGER_UID + i for i, e in enumerate(es)},
                 tmp_path / "state.json", HASH_A)
    return out.report, es


def test_six_members_all_judged_within_the_cap(tmp_path):
    rep, es = _six_member_report(tmp_path)
    assert [c["members"] for c in rep["cohorts"]] == [[e["digest"]] for e in es], \
        "the later members were starved by re-judged windows"
    assert rep["skipped"] == []
    assert len({w["window_id"] for w in rep["windows"]}) <= OVER["max_windows_per_settlement"]
    for c in rep["cohorts"]:
        n = len(c["window_ids"])
        assert n >= OVER["min_windows"]
        assert c["fresh_windows"] >= SHARE * n


@pytest.mark.parametrize("release", RELEASED)
def test_the_released_checkers_pay_the_six_member_report(tmp_path, release):
    """Zero burns and zero findings from both released satellite checkers."""
    rep, _ = _six_member_report(tmp_path)
    assert len(rep["cohorts"]) == 6, "the old rule starved the last three members"
    got = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{release}^{{commit}}"],
                         capture_output=True, text=True)
    assert got.returncode == 0, f"release {release} is not in this clone: {got.stderr}"
    tree = old_tree(tmp_path, release)
    raw = {**BAND_RAW, **LIVE_ONLY, **OVER}
    res = run_old_checker(tree, rep, raw, fixture_key("signer").ss58_address, tmp_path)
    assert res["transient"] == "", res
    assert res["burn"] is None, res
    assert res["findings"] == [], res
    assert res["n_cohorts"] == 6 and res["n_rows"] == len(rep["rows"])
