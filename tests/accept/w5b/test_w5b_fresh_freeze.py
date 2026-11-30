"""W5b x W5j: a set does not freeze while the draw cannot meet
``min_fresh_window_share`` on it (owner 2026-11-30, settlement 9620100).

Live case: entry 35dd3c91 met the floors from EMBARGO windows only (embargo
48 h since overlay seq 9), its set froze with 0 fresh windows, and every
draw failed ``fresh_share_short``; a frozen set never changes, so the entry
was never judged. Now such a set stays unfrozen (and a frozen one written by
older code reopens) until fresh windows join, and the released satellite
checkers still pay the report that follows.
"""

from __future__ import annotations

import json
import subprocess

import pytest

from tests.accept.w_hz.helpers import (
    BAND_RAW,
    BOUNDARY_1,
    CHALLENGER_UID,
    HASH_A,
    HASH_B,
    HOUR,
    LIVE_ONLY,
    REPO,
    SETTLEMENT,
    T0,
    band_cfg,
    band_series,
    entry,
    feeds_for,
    fixture_key,
    forecasts,
    house,
    minute_fleet,
    old_raw,
    old_tree,
    run_old_checker,
    settle,
    write_band_pool,
)

SHARE = 0.2
EMBARGO = 48.0
# The checker every deployed validator release carries (test_w_hz_settle).
DEPLOYED_CHECKER = ("75310262", "b944dc276f337638d4ed3403586060e44213a0cf")


def _cfg():
    return band_cfg(min_fresh_window_share=SHARE, embargo_hours=EMBARGO)


def _embargo_fleet(*, sources: int = 4, per_source: int = 6) -> list[dict]:
    """Minutely series whose whole region lies in (T - 48 h, T]: eligible
    under the 48 h embargo, fresh never (each fails the e = 0 rule)."""
    out = []
    for s in range(sources):
        for k in range(per_source):
            out.append(band_series(f"emb-s{s}-{k}", f"src{s}", freq="min", step=60,
                                   region=736, start=T0 - 24 * HOUR + (s * per_source + k) * 7,
                                   bound=T0))
    return out


def _pool(tmp_path, name, fleet):
    from cascade.validator.lane_d import load_pool_for

    d = write_band_pool(tmp_path / name, fleet, feeds=feeds_for(fleet, embargo=EMBARGO),
                        snapshot=name)
    return d, load_pool_for(d, _cfg())


def _state(path) -> dict:
    return json.loads(path.read_text())


def _rec(state: dict, e: dict) -> dict:
    return state["entries"][e["digest"]]


def _two_settlements(tmp_path):
    """Settlement 1: embargo windows only. Settlement 2: fresh windows join
    (a newer snapshot holds both fleets; the first stays retained)."""
    cfg, e, h = _cfg(), entry("alice"), house()
    emb = _embargo_fleet()
    d1, p1 = _pool(tmp_path, "s1", emb)
    fc = forecasts([p1], [e["digest"]], h["digest"])
    st = tmp_path / "state.json"
    out1 = settle(cfg, BOUNDARY_1, d1, [e], h, fc, {e["hotkey"]: CHALLENGER_UID}, st, HASH_A)
    s1 = _state(st)
    fresh = minute_fleet(bound=T0)
    d2, p2 = _pool(tmp_path, "s2", emb + fresh)
    fc2 = forecasts([p1, p2], [e["digest"]], h["digest"])
    out2 = settle(cfg, BOUNDARY_1 + SETTLEMENT, d2, [e], h, fc2,
                  {e["hotkey"]: CHALLENGER_UID}, st, HASH_B, prior_pool_dirs=[d1])
    return cfg, e, (out1, s1), (out2, _state(st)), (p1, p2)


def test_an_all_embargo_set_stays_unfrozen(tmp_path):
    """(a) The floors are met from embargo windows only: the set must not
    freeze (on the base it froze with 0 fresh windows and was stuck)."""
    from cascade.validator.lane_d_frozen import advance_frozen_set

    cfg = _cfg()
    _, p1 = _pool(tmp_path, "s1", _embargo_fleet())
    from cascade.validator.lane_d_forward import eligible_windows

    vs = [v for v in eligible_windows(p1, t_entry=T0, t_king=T0 - 2 * 86_400, cfg=cfg)
          if v.eligible]
    assert len(vs) >= cfg.min_windows and all(v.embargo_window for v in vs), \
        "fixture: the floors are met by embargo windows only"
    prog = advance_frozen_set(None, [p1], t_entry=T0, t_king=T0 - 2 * 86_400, cfg=cfg,
                              seed="s")
    assert prog["frozen"] is False, "an all-embargo set froze: the draw can never judge it"
    assert len(prog["window_ids"]) == len(vs)
    # Without the fresh share the same set freezes, as before.
    off = band_cfg(min_fresh_window_share=0.0, embargo_hours=EMBARGO)
    assert advance_frozen_set(None, [p1], t_entry=T0, t_king=T0 - 2 * 86_400, cfg=off,
                              seed="s")["frozen"] is True


def test_a_stuck_frozen_record_reopens_and_grows(tmp_path):
    """The live state: a record frozen by older code with 0 fresh windows
    reopens, keeps its windows and freezes once fresh windows join."""
    from cascade.validator.lane_d_frozen import advance_frozen_set, set_sha256

    cfg, kt = _cfg(), T0 - 2 * 86_400
    emb = _embargo_fleet()
    _, p1 = _pool(tmp_path, "s1", emb)
    ids = sorted(w["window_id"] for w in p1["windows"])
    stuck = {"frozen": True, "window_ids": ids,
             "sources": {w["window_id"]: w["source"] for w in p1["windows"]},
             "set_sha256": set_sha256(ids), "seed": "old"}
    again = advance_frozen_set(stuck, [p1], t_entry=T0, t_king=kt, cfg=cfg, seed="s")
    assert again["frozen"] is False and set(again["window_ids"]) == set(ids)
    _, p2 = _pool(tmp_path, "s2", emb + minute_fleet(bound=T0))
    grown = advance_frozen_set(again, [p1, p2], t_entry=T0, t_king=kt, cfg=cfg, seed="s2")
    assert grown["frozen"] is True
    # a frozen record the draw can serve is returned unchanged
    assert advance_frozen_set(grown, [p1, p2], t_entry=T0, t_king=kt, cfg=cfg,
                              seed="s3") == grown


def test_fresh_windows_join_then_the_set_freezes_and_the_draw_succeeds(tmp_path):
    """(b) End to end: pending_floor and unfrozen at settlement 1; fresh
    windows join at settlement 2, the set freezes and the entry is judged
    with at least the fresh share of its windows fresh."""
    cfg, e, (out1, s1), (out2, s2), _ = _two_settlements(tmp_path)
    r1 = _rec(s1, e)
    assert r1["status"] == "pending" and r1["reason"] == "pending_floor"
    assert r1["frozen_set"]["frozen"] is False
    r2 = _rec(s2, e)
    assert r2["frozen_set"]["frozen"] is True
    rep = out2.report
    assert rep is not None and rep["cohorts"], "the entry was not judged"
    judged = {w["window_id"] for w in rep["windows"]}
    assert judged and set(r2["used_windows"]) == judged
    fresh = [w for w in rep["windows"] if not w["embargo_window"]]
    assert len(fresh) >= SHARE * len(rep["windows"])
    assert len(rep["windows"]) >= cfg.min_windows


@pytest.mark.parametrize("release", ["pre-band", "deployed"])
def test_the_released_checker_pays_the_report(tmp_path, release):
    """(c) The released satellite checker (pre-band 09f19baa and the
    deployed 75310262) follows the report of the entry judged after its set
    reopened: no burn; the pre-band checker's only finding is the alert-class
    ``ld_embargo`` (it expects h = 64 on every window), the deployed one has
    none."""
    _, _, _, (out2, _), _ = _two_settlements(tmp_path)
    rep = out2.report
    assert rep is not None and rep["cohorts"], "fixture: the entry is judged at settlement 2"
    signer = fixture_key("signer").ss58_address
    over = {"min_fresh_window_share": SHARE, "embargo_hours": EMBARGO}
    if release == "pre-band":
        tree, raw, allowed = old_tree(tmp_path), old_raw(**over), {"ld_embargo"}
    else:
        rel, blob = DEPLOYED_CHECKER
        got = subprocess.run(["git", "-C", str(REPO), "rev-parse",
                              f"{rel}:cascade/audit/lane_d.py"], capture_output=True, text=True)
        assert got.returncode == 0 and got.stdout.strip() == blob, got
        tree, raw, allowed = old_tree(tmp_path, rel), {**BAND_RAW, **LIVE_ONLY, **over}, set()
    got = run_old_checker(tree, rep, raw, signer, tmp_path)
    assert got["transient"] == "", got
    assert got["burn"] is None, got
    assert {code for code, _ in got["findings"]} <= allowed, got
    assert got["n_rows"] == len(rep["rows"]) and got["n_cohorts"] == len(rep["cohorts"])


def test_the_embargo_class_carries_across_incremental_checks(tmp_path):
    """A check may see only the newest snapshot: the record keeps its
    embargo windows (``embargo_ids``), so windows from an older snapshot keep
    their class and a set with no embargo window keeps the record as before."""
    from cascade.validator.lane_d_frozen import advance_frozen_set, fresh_feasible

    cfg, kt = _cfg(), T0 - 2 * 86_400
    _, p1 = _pool(tmp_path, "s1", _embargo_fleet())
    _, p2 = _pool(tmp_path, "s2", minute_fleet(bound=T0))
    a = advance_frozen_set(None, [p1], t_entry=T0, t_king=kt, cfg=cfg, seed="s")
    assert a["frozen"] is False and a["embargo_ids"] == a["window_ids"]
    b = advance_frozen_set(json.loads(json.dumps(a)), [p2], t_entry=T0, t_king=kt, cfg=cfg,
                           seed="s2")
    assert b["frozen"] is True
    assert set(b["embargo_ids"]) == set(b["window_ids"]) & set(a["window_ids"])
    assert fresh_feasible(b["window_ids"], b["embargo_ids"], cfg)
    only_fresh = advance_frozen_set(None, [p2], t_entry=T0, t_king=kt, cfg=cfg, seed="s")
    assert only_fresh["frozen"] is True and "embargo_ids" not in only_fresh
