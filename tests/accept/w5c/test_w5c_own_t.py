"""Each lane D member is judged from ITS OWN reveal (owner 2026-12-01: "it
shouldn't reset the window, it should only be from when they submitted").

Live case (settlement 9626400): six entries of one miner cohort; four froze.
The joint set over windows eligible for ALL of them (forward of the latest
T) met no floor, so the latest-T member was dropped ``pending_floor`` until
none was left: 61ab1757 (1,924 fresh windows of its own) was dropped because
its joint set with the older 7b11d440 held 2 fresh windows, and 7b11d440
alone had 84 fresh windows left (its other fresh ones were excluded as used
in its 9623700 duel), under the 20 % fresh share of a 1,000-window floor. Nobody
was judged.

Now each member is its own cohort, in reveal order, over the windows
eligible from its own T, within what is left of
``max_windows_per_settlement`` (earliest reveal first), with the floors per
member. A window a member was judged on before stays eligible (owner
2026-12-01: "Miners should be able to use the same windows; it should be
driven by cut-off"), and members share windows freely. The released satellite checkers (890fe6d1, 0445a442) pay
a report with several miner cohorts.
"""

from __future__ import annotations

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
    rows_of,
    skipped_reasons,
    uids,
    wids,
    write_pool,
)
from .helpers import entry as w5c_entry
from .helpers import house as w5c_house
from .helpers import settle as w5c_settle

# The lane D checkers the deployed validator releases carry (2026-12-01):
# validator-release-laned-live and validator-release-laned-1201b.
RELEASED = (("890fe6d1", "890fe6d1"), ("0445a442", "0445a442"))


# ── the w5c day-band pool (A: 40 own-T windows, B: 32, C: 24) ───────────────


def _bands(a=2, b=2, c=6):
    return (group("bandA", a, band_start(T_A)), group("bandB", b, band_start(T_B)),
            group("bandC", c, band_start(T_C)))


def _people():
    return (w5c_entry("alpha", reveal_ts=T_A), w5c_entry("bravo", reveal_ts=T_B),
            w5c_entry("charlie", reveal_ts=T_C))


def _run(tmp_path, records, members, *, skip=None, order=None, **over):
    cfg = lane_d_cfg(**over)
    h = w5c_house()
    pool = write_pool(tmp_path / "pool", records, "w5c-own-t")
    skip = skip or {}
    fc = {h["digest"]: model_forecasts(records, "bad", "house")}
    for e in members:
        fc[e["digest"]] = model_forecasts(records, "good", e["digest"],
                                          skip=skip.get(e["digest"], ()))
    path = tmp_path / "state" / "lane_d_state.json"
    s = w5c_settle(cfg, W5C_BOUNDARY, pool, list(order or members), h, fc, uids(*members),
                   path)
    return s, path, h


def _cohort(report, e) -> dict | None:
    got = [c for c in report["cohorts"] if e["digest"] in c["members"]]
    assert len(got) <= 1
    return got[0] if got else None


def test_an_older_member_is_judged_on_its_own_t_windows_despite_a_newer_one(tmp_path):
    """A (oldest) is judged on all 40 windows eligible from T_A, though B and
    C (newer, both judged) can use only 32 / 24 of them. On the base A was
    judged on the joint set forward of T_C (band C, 24 windows)."""
    a_band, b_band, c_band = _bands()
    A, B, C = _people()
    s, _, h = _run(tmp_path, a_band + b_band + c_band, (A, B, C))
    ca = _cohort(s.report, A)
    assert ca is not None and ca["members"] == [A["digest"]], \
        "the oldest member is not judged in a cohort of its own"
    assert ca["t_max"] == T_A, "the oldest member's set is bound by a newer member's T"
    assert sorted(ca["window_ids"]) == wids(a_band + b_band + c_band)
    assert rows_of(s.report, A["digest"]) == set(wids(a_band + b_band + c_band))
    assert {B["digest"], C["digest"]} <= set(s.report["judged"])


def test_a_newer_member_below_its_floor_does_not_shrink_the_older_ones(tmp_path):
    """C (newest) lacks forecasts on a third of band C: below the floor. A
    and B are each judged on their own-T set (on the base they were judged
    jointly, forward of T_B: 32 windows for A instead of 40)."""
    a_band, b_band, c_band = _bands()
    A, B, C = _people()
    s, path, _ = _run(tmp_path, a_band + b_band + c_band, (A, B, C),
                      skip={C["digest"]: wids(c_band[:8])})
    assert sorted(_cohort(s.report, A)["window_ids"]) == wids(a_band + b_band + c_band)
    assert sorted(_cohort(s.report, B)["window_ids"]) == wids(b_band + c_band)
    assert _cohort(s.report, C) is None
    assert skipped_reasons(s.report, C["digest"]) == ["pending_floor"]
    rec = read_state(path)["entries"][C["digest"]]
    assert (rec["status"], rec["reason"], rec["used_windows"]) == \
        ("pending", "pending_floor", [])


def test_an_older_member_below_its_floor_does_not_block_a_newer_one(tmp_path):
    """The live 9626400 shape: the OLDEST member (A) cannot meet the floors
    on its own (no forecasts outside band A: 8 windows), the newest (C) can
    (24). On the base the joint set failed, C (latest T) was dropped, then A
    failed alone: nobody was judged. Now C is judged on its own set."""
    a_band, b_band, c_band = _bands()
    A, _, C = _people()
    s, path, _ = _run(tmp_path, a_band + b_band + c_band, (A, C),
                      skip={A["digest"]: wids(b_band + c_band)})
    cc = _cohort(s.report, C)
    assert cc is not None, "an older member below its floor blocked a newer one"
    assert cc["members"] == [C["digest"]] and sorted(cc["window_ids"]) == wids(c_band)
    assert _cohort(s.report, A) is None
    assert skipped_reasons(s.report, A["digest"]) == ["pending_floor"]
    assert read_state(path)["entries"][A["digest"]]["used_windows"] == []


def test_cohorts_follow_reveal_order_not_digest_or_input_order(tmp_path):
    """Cohort indices, rows and verdicts follow T (digest order and input
    order both differ from it)."""
    a_band, b_band, c_band = _bands()
    A, B, C = _people()
    assert sorted(d["digest"] for d in (A, B, C)) != [A["digest"], B["digest"], C["digest"]]
    s, *_ = _run(tmp_path, a_band + b_band + c_band, (A, B, C), order=(C, A, B))
    by_index = sorted(s.report["cohorts"], key=lambda c: c["index"])
    assert [c["members"] for c in by_index] == [[A["digest"]], [B["digest"]], [C["digest"]]]
    assert [v["digest"] for v in s.report["verdicts"]] == [A["digest"], B["digest"], C["digest"]]
    assert [r["cohort"] for r in s.report["rows"]] == sorted(r["cohort"] for r in s.report["rows"])


def test_the_window_budget_is_shared_across_cohorts_earliest_reveal_first(tmp_path):
    """max_windows_per_settlement 50: A (earliest) draws its 40 windows; 10
    are left, under the 24-window floor, so B and C wait ``pending_floor``
    (on the base the joint cohort {A, B, C} was judged on band C)."""
    a_band, b_band, c_band = _bands()
    A, B, C = _people()
    s, path, _ = _run(tmp_path, a_band + b_band + c_band, (A, B, C),
                      max_windows_per_settlement=50)
    assert [c["members"] for c in s.report["cohorts"]] == [[A["digest"]]], \
        "the budget was not spent earliest reveal first"
    assert len({w["window_id"] for w in s.report["windows"]}) <= 50
    state = read_state(path)
    for e in (B, C):
        assert skipped_reasons(s.report, e["digest"]) == ["pending_floor"]
        assert state["entries"][e["digest"]]["used_windows"] == []


# ── windows are never spent: the cut-off alone decides (owner 2026-12-01) ──


def test_a_window_judged_in_an_earlier_duel_stays_eligible(tmp_path):
    """Owner 2026-12-01: "Miners should be able to use the same windows; it
    should be driven by cut-off." 7b11d440 at 9626400: 1,380 of its windows
    were judged in its 9623700 duel against the house king; on the base they
    were excluded against the new king, leaving 84 fresh. Now a window the
    member was judged on before (against any king) stays in its set."""
    from cascade.validator.lane_d import _cohort_set, load_pool_for

    a_band, b_band, c_band = _bands()
    records = a_band + b_band + c_band
    A = w5c_entry("alpha", reveal_ts=T_A)
    h = w5c_house()
    cfg = lane_d_cfg()
    pool = load_pool_for(write_pool(tmp_path / "pool", records, "w5c-reuse"), cfg)
    every = wids(records)
    used = every[: len(every) // 2]
    rec = {"reveal_ts": T_A, "used_windows": list(used),
           "frozen_set": {"frozen": True, "window_ids": list(every)}}
    fc = {h["digest"]: model_forecasts(records, "bad", "house"),
          A["digest"]: model_forecasts(records, "good", A["digest"])}
    got, _ = _cohort_set([pool], [A["digest"]], [h["digest"]], h["reveal_ts"],
                         {A["digest"]: rec}, fc, cfg, {}, {})
    ids = {w["window_id"] for w, _, _ in got}
    assert set(used) <= ids, "a window judged in an earlier duel was excluded (spent)"
    assert ids == set(every)


# ── the released satellite checkers pay several miner cohorts ───────────────

SHARE, EMBARGO = 0.2, 48.0
OVER = {"min_fresh_window_share": SHARE, "embargo_hours": EMBARGO,
        "max_windows_per_settlement": 5000}


def _fleet(tag, start, n=24):
    return [band_series(f"{tag}-s{i % 4}-{i}", f"src{i % 4}", freq="min", step=MINUTE,
                        region=736, start=start + i * 7, bound=start) for i in range(n)]


def _two_member_report(tmp_path):
    """Alice (T0) and Bob (T0 + 14 h). Fleet one lies between them: fresh for
    Alice, an embargo window for Bob (seen before his T, inside 48 h); fleet
    two follows Bob. Both clear the house."""
    from cascade.validator.lane_d import load_pool_for

    cfg = band_cfg(**OVER)
    t_bob = T0 + 14 * HOUR
    alice, bob, h = entry("alice", reveal_ts=T0), entry("bob", reveal_ts=t_bob), house()
    one, two = _fleet("one", T0 + HOUR), _fleet("two", t_bob + HOUR)
    d = write_band_pool(tmp_path / "pool", one + two, feeds=feeds_for(one + two, EMBARGO),
                        snapshot="own-t")
    p = load_pool_for(d, cfg)
    fc = forecasts([p], [alice["digest"], bob["digest"]], h["digest"])
    st = tmp_path / "state.json"
    out = settle(cfg, BOUNDARY_1, d, [alice, bob], h, fc,
                 {alice["hotkey"]: CHALLENGER_UID, bob["hotkey"]: CHALLENGER_UID + 1}, st,
                 HASH_A)
    return out.report, alice, bob


def test_fixture_two_miner_cohorts_with_own_t_bounds(tmp_path):
    rep, alice, bob = _two_member_report(tmp_path)
    assert [c["members"] for c in rep["cohorts"]] == [[alice["digest"]], [bob["digest"]]]
    assert [c["t_max"] for c in rep["cohorts"]] == [alice["reveal_ts"], bob["reveal_ts"]]
    a, b = (set(c["window_ids"]) for c in rep["cohorts"])
    assert a - b, "Alice was not judged on windows only her own T admits"
    assert a & b, "members may share windows"
    win = {w["window_id"]: w for w in rep["windows"]}
    # every window has one record, so one class across the cohorts judging it
    assert all(win[x]["embargo_window"] is False for x in a & b)


@pytest.mark.parametrize("release", [r for r, _ in RELEASED])
def test_the_released_checkers_pay_several_miner_cohorts(tmp_path, release):
    """No burn and no finding from the checker of either deployed release on
    a report with one cohort per member (different t_max)."""
    rep, *_ = _two_member_report(tmp_path)
    assert len(rep["cohorts"]) == 2
    got = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{release}^{{commit}}"],
                         capture_output=True, text=True)
    assert got.returncode == 0, f"release {release} is not in this clone: {got.stderr}"
    tree = old_tree(tmp_path, release)
    raw = {**BAND_RAW, **LIVE_ONLY, **OVER}
    res = run_old_checker(tree, rep, raw, fixture_key("signer").ss58_address, tmp_path)
    assert res["transient"] == "", res
    assert res["burn"] is None, res
    assert res["findings"] == [], res
    assert res["n_cohorts"] == 2 and res["n_rows"] == len(rep["rows"])


# ── owner 2026-12-03: one cohort per submission period ──────────────────────


def _same_period_report(tmp_path, only_bob=False):
    """Alice (T0) and Bob (T0 + 1 h): the same settlement period. Fleet one
    lies between them (Alice only); fleet two follows Bob (both).
    ``only_bob``: the same settlement with Bob alone."""
    from cascade.validator.lane_d import load_pool_for, submission_period

    cfg = band_cfg(**OVER)
    t_bob = T0 + HOUR
    alice, bob, h = entry("alice", reveal_ts=T0), entry("bob", reveal_ts=t_bob), house()
    assert submission_period(alice) == submission_period(bob)
    one, two = _fleet("one", T0 + HOUR // 4), _fleet("two", t_bob + HOUR)
    d = write_band_pool(tmp_path / "pool", one + two, feeds=feeds_for(one + two, EMBARGO),
                        snapshot="same-period")
    p = load_pool_for(d, cfg)
    es = [bob] if only_bob else [alice, bob]
    fc = forecasts([p], [e["digest"] for e in es], h["digest"])
    out = settle(cfg, BOUNDARY_1, d, es, h, fc,
                 {e["hotkey"]: CHALLENGER_UID + i for i, e in enumerate(es)},
                 tmp_path / "state.json", HASH_A)
    return out.report, alice, bob


def test_same_period_members_share_one_cohort_bounded_by_the_latest_t(tmp_path):
    rep, alice, bob = _same_period_report(tmp_path)
    assert [c["members"] for c in rep["cohorts"]] == [[alice["digest"], bob["digest"]]]
    assert [c["t_max"] for c in rep["cohorts"]] == [bob["reveal_ts"]]
    # the overlap is Bob's own set (Alice's cut-off is earlier): the joint
    # cohort is judged on exactly the windows Bob alone would be judged on
    alone, *_ = _same_period_report(tmp_path / "alone", only_bob=True)
    assert rep["cohorts"][0]["window_ids"] == alone["cohorts"][0]["window_ids"]
    assert {v["digest"] for v in rep["verdicts"]} == {alice["digest"], bob["digest"]}


@pytest.mark.parametrize("release", [r for r, _ in RELEASED])
def test_the_released_checkers_pay_a_same_period_cohort(tmp_path, release):
    """No burn and no finding from the checker of either deployed release on
    a report whose two miner members share one cohort (max-T across both)."""
    rep, *_ = _same_period_report(tmp_path)
    assert len(rep["cohorts"]) == 1 and len(rep["cohorts"][0]["members"]) == 2
    got = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{release}^{{commit}}"],
                         capture_output=True, text=True)
    assert got.returncode == 0, f"release {release} is not in this clone: {got.stderr}"
    tree = old_tree(tmp_path, release)
    raw = {**BAND_RAW, **LIVE_ONLY, **OVER}
    res = run_old_checker(tree, rep, raw, fixture_key("signer").ss58_address, tmp_path)
    assert res["transient"] == "", res
    assert res["burn"] is None, res
    assert res["findings"] == [], res
    assert res["n_cohorts"] == 1 and res["n_rows"] == len(rep["rows"])
