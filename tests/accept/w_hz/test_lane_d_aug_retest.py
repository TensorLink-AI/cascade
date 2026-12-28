"""Lane D retrospective aug re-test (owner 2026-12-27 / 2026-12-28,
cascade/validator/lane_d_retest.py) on band settlements, with the FROZEN
satellite checker (release 09f19baa) on every report:

* KING_D fails its re-test and the prior king it beat passes its own: that
  king goes back on the throne (the swap report: ``ld_crown`` on the frozen
  checker, that report only) and the next report verifies;
* KING_D fails and no earlier king can take the throne: nothing in the
  report changes but KING_D's court slot, burned as ``uid None`` /
  ``"deregistered"`` (the true reason in ``extensions``); that report and
  the next verify, only that slot burns and our court is the one the frozen
  checker derives;
* off / shadow: no record, every report as before; run once; the bar's
  missing scores and a settlement without a cohort retry, never fail.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.accept.w_hz.helpers import (
    BOUNDARY_1,
    HASH_A,
    HASH_B,
    HOUR,
    REPO,
    SETTLEMENT,
    T0,
    band_cfg,
    entry,
    feeds_for,
    fixture_key,
    house,
    minute_fleet,
    old_raw,
    old_tree,
    run_old_checker,
    settle,
    write_band_pool,
)

DAY = 24 * HOUR
BOUND = T0 + 7 * HOUR
B2 = BOUNDARY_1 + SETTLEMENT
PUB = {"public_weight": 0.5, "window_ratio_floor": 0.5}
AUG = {"aug_min_windows": 5, "aug_windows": 50, "aug_retest_reference": "timestral-209m"}
UID = {"alice": 6, "king": 7, "p0": 8, "p1": 9}


def _ref() -> str:
    from cascade.shared.retest_reference import reference_id

    return reference_id("timestral-209m")


def _has(release: str) -> None:
    import subprocess

    got = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{release}^{{commit}}"],
                         capture_output=True, text=True)
    assert got.returncode == 0, f"release {release} is not in this clone"


def _ents():
    e = {"alice": entry("alice")}
    for i, name in enumerate(("king", "p0", "p1")):
        e[name] = entry(name, reveal_ts=T0 - (i + 1) * DAY)
    return e


def _prior_state(path: Path, court: list[str]) -> None:
    """A state where ``court[0]`` holds KING_D and the rest are its prior
    kings (each beat the next), saved canonically before any report."""
    from cascade.validator.lane_d_state import STATE_SCHEMA, save_state

    e, h = _ents(), house()

    def rec(x):
        return {"coldkey_at_ready": x["coldkey_at_ready"], "confirm": None, "context": 4096,
                "hotkey": x["hotkey"], "ready_block": x["ready_block"], "reason": "crowned",
                "reveal_block": x["reveal_block"], "reveal_ts": x["reveal_ts"],
                "status": "crowned", "used_windows": [], "frozen_set": None}

    def king(x):
        return {"digest": x["digest"], "hotkey": x["hotkey"], "house": False,
                "reveal_ts": x["reveal_ts"]}

    st = {"schema": STATE_SCHEMA, "boundary": BOUNDARY_1 - SETTLEMENT,
          "house": {"digest": h["digest"], "reveal_ts": h["reveal_ts"]},
          "king": {**king(e[court[0]]), "since_boundary": BOUNDARY_1 - 4 * SETTLEMENT},
          "prior_kings": [king(e[n]) for n in court[1:]],
          "entries": {e[n]["digest"]: rec(e[n]) for n in court}, "king_tenure": 3}
    path.parent.mkdir(parents=True, exist_ok=True)
    save_state(path, st)


def _forecasts(pools, noise: dict, h: str) -> dict:
    """Every window's forecast per digest at ``noise[digest]`` target sds."""
    import numpy as np

    from tests.accept.w_hz.helpers import _quantiles

    fc = {d: {} for d in [*noise, h]}
    rng = np.random.default_rng(11)
    for p in pools:
        for w in p["windows"]:
            y = np.asarray(w["target"], dtype=np.float64)
            sd = float(np.std(y)) or 1.0
            for d, k in noise.items():
                fc[d][w["window_id"]] = _quantiles(y + rng.normal(0, k * sd, y.size), 0.3 * sd)
            fc[h][w["window_id"]] = _quantiles(y + 3.0 * sd, 0.3 * sd)
    return fc


def _public(monkeypatch, block_hash: str, level: dict, aug: dict | None, cfg) -> dict:
    """The public half (two in-memory sources) scored at ``level[digest]``
    and, with ``aug``, every digest's aug copies at ``aug[digest]`` x the
    parent's base score."""
    import cascade.validator.lane_d_public as lp
    from cascade.eval.lane_d_public_index import PUBLIC_SOURCES
    from cascade.validator import lane_d_aug as A

    rows = {src: [{"ordinal": i, "series_id": f"{src}-s{i}", "dataset": f"ds{i % 3}",
                   "family": f"fam{i % 3}", "freq": "H", "length": 3000 + 37 * i,
                   "n_channels": 1} for i in range(40)] for src in PUBLIC_SOURCES}
    monkeypatch.setattr(lp, "iter_index", lambda d: iter(rows[str(d)]))
    monkeypatch.setattr(lp, "load_manifest", lambda d: {"source": str(d),
                                                        "index_sha256": "a" * 64,
                                                        "files_sha256": "b" * 64})
    draws = [lp.draw_public(src, source=src, boundary_block_hash=block_hash, horizon=64,
                            bands=cfg.horizon_bands, max_horizon=cfg.max_horizon)
             for src in sorted(PUBLIC_SOURCES)]

    def base(wid: str) -> float:
        return 0.5 + (sum(map(ord, wid)) % 97) / 97.0

    scores = {dg: {d["source"]: [{"window_id": w["window_id"], "family": w["family"],
                                  "crps": base(w["window_id"]) * lv,
                                  "mase": base(w["window_id"]) * lv}
                                 for w in d["windows"]] for d in draws}
              for dg, lv in level.items()}
    out = {"scores": scores, "dropped": {d["source"]: [] for d in draws}}
    if aug is not None:
        replies = {}
        for dg, f in aug.items():
            rr = [{"window_id": f"aug|{w['window_id']}|tirex", "parent": w["window_id"],
                   "source": d["source"], "family": w["family"], "aug_family": "tirex",
                   "crps": base(w["window_id"]) * f, "mase": base(w["window_id"]) * f}
                  for d in draws for w in d["windows"]]
            replies[dg] = {"schema": A.AUG_REPLY_SCHEMA, "ok": True, "windows": len(rr),
                           "rows": rr}
        out["aug"] = {"spec": {"schema": A.AUG_REQUEST_SCHEMA}, "replies": replies,
                      "errors": {}}
    return {"public_indexes": {src: src for src in PUBLIC_SOURCES}, "public_scores": out}


def _run(tmp, monkeypatch, *, court, aug, mode="enforce", entries=("alice",),
         boundary=BOUNDARY_1, block_hash=HASH_A, write_state=True, ref=True, **over):
    from cascade.validator.lane_d import load_pool_for

    cfg = band_cfg(**PUB, **{**AUG, **over}, aug_guard_mode=mode)
    state = Path(tmp) / "state.json"
    if write_state:
        _prior_state(state, court)
    e, h = _ents(), house()
    fleet = minute_fleet(bound=BOUND, sources=4, per_source=6)
    d = write_band_pool(Path(tmp) / f"pool{boundary}", fleet, feeds=feeds_for(fleet))
    # the fixed reference (Timestral-209M's seat) is the weakest model here
    noise = {e["alice"]["digest"]: 0.05, e["king"]["digest"]: 0.05,
             e["p0"]["digest"]: 0.6, e["p1"]["digest"]: 0.9}
    level = {e["alice"]["digest"]: 1.0, e["king"]["digest"]: 1.0, e["p0"]["digest"]: 1.3,
             e["p1"]["digest"]: 1.5, h["digest"]: 2.0}
    if ref:
        noise[_ref()], level[_ref()] = 1.6, 2.0
    fc = _forecasts([load_pool_for(d, cfg)], noise, h["digest"])
    augf = None if aug is None else {dg: lv for dg, lv in level.items()}
    if augf is not None:
        augf.update({e[n]["digest"]: f for n, f in aug.items()})
    kw = _public(monkeypatch, block_hash, level, augf, cfg)
    uid_of = {e[n]["hotkey"]: u for n, u in UID.items()}
    out = settle(cfg, boundary, d, [e[n] for n in entries], h, fc, uid_of, state, block_hash,
                 **kw)
    assert out.report is not None
    return out, json.loads(state.read_text()), e


def _old(tmp, report) -> dict:
    _has("09f19baa")
    tree = old_tree(Path(tmp))
    return run_old_checker(tree, report, old_raw(**PUB), fixture_key("signer").ss58_address,
                           Path(tmp))


def _court(report):
    return [(s["digest"], s["uid"], s["burn_reason"]) for s in report["pay"]["court"]]


# memorisers keep no edge on the copies: their aug scores are WORSE than the
# reference's (its public / aug level is 2.0)
FAIL_KING = {"king": 2.2}
FAIL_P0 = {"p0": 2.2}


def test_a_failed_king_d_hands_the_throne_back_and_only_that_report_burns(tmp_path,
                                                                         monkeypatch):
    s1, st, e = _run(tmp_path, monkeypatch, court=["king", "p0", "p1"], aug=FAIL_KING)
    rep = s1.report
    K, P0, P1 = e["king"]["digest"], e["p0"]["digest"], e["p1"]["digest"]
    ext = rep["extensions"]["aug_retest"]
    assert ext["results"][K]["passed"] is False and ext["results"][K]["reason"] == \
        "aug_retest_failed"
    assert ext["results"][P0]["passed"] is True and ext["results"][P1]["passed"] is True
    assert ext["reference"] == _ref() and ext["results"][K]["bar"] == _ref()
    assert ext["swap"] == {"from": K, "to": P0} and ext["state"] == "applied"
    assert rep["king_before"]["digest"] == K and rep["king_after"]["digest"] == P0
    assert rep["crowned"] is None
    assert [p["digest"] for p in rep["prior_kings"]] == [K, P1]
    assert _court(rep) == [(P0, UID["p0"], None), (K, None, "deregistered"),
                           (P1, UID["p1"], None)]
    assert s1.pay["court_uids"] == [UID["p0"], None, UID["p1"]]
    got = _old(tmp_path / "o1", rep)
    assert got["burn"] is not None and got["burn"][0] == "ld_crown", got     # that report only
    # the next settlement continues from the new KING_D: it verifies
    s2, st2, _ = _run(tmp_path, monkeypatch, court=None, aug={}, entries=(), boundary=B2,
                      block_hash=HASH_B, write_state=False)
    rep2 = s2.report
    assert rep2["king_before"]["digest"] == P0 == rep2["king_after"]["digest"]
    assert _court(rep2) == _court(rep)                  # the slot stays burned, same label
    got = _old(tmp_path / "o2", rep2)
    assert got["burn"] is None and got["transient"] == "", got
    assert st2["aug_retest"]["state"] == "applied"      # once
    assert rep2["extensions"]["aug_retest"]["results"] == ext["results"]


def test_no_passing_earlier_king_burns_only_king_ds_slot(tmp_path, monkeypatch):
    s1, _st, e = _run(tmp_path, monkeypatch, court=["king"], aug=FAIL_KING)
    rep = s1.report
    K = e["king"]["digest"]
    ext = rep["extensions"]["aug_retest"]
    assert ext["results"][K]["passed"] is False
    assert ext["swap"] is None and ext["burned"] == {K: "aug_retest_failed"}
    assert rep["king_before"] == rep["king_after"] and rep["king_after"]["digest"] == K
    assert _court(rep) == [(K, None, "deregistered")]
    assert s1.pay["court_uids"] == [None]                # the vector pays the signed court
    got = _old(tmp_path / "o1", rep)
    assert got["burn"] is None and got["transient"] == "", got
    s2, _st2, _ = _run(tmp_path, monkeypatch, court=None, aug={}, entries=(), boundary=B2,
                       block_hash=HASH_B, write_state=False)
    assert _court(s2.report) == _court(rep)
    got = _old(tmp_path / "o2", s2.report)
    assert got["burn"] is None and got["transient"] == "", got


def test_a_prior_king_that_fails_burns_its_own_slot_and_the_throne_stays(tmp_path,
                                                                        monkeypatch):
    s1, _st, e = _run(tmp_path, monkeypatch, court=["king", "p0", "p1"], aug=FAIL_P0)
    rep = s1.report
    K, P0, P1 = e["king"]["digest"], e["p0"]["digest"], e["p1"]["digest"]
    ext = rep["extensions"]["aug_retest"]
    assert ext["results"][K]["passed"] is True and ext["results"][P0]["passed"] is False
    assert ext["results"][P1]["passed"] is True
    assert ext["swap"] is None and rep["king_after"]["digest"] == K
    assert _court(rep) == [(K, UID["king"], None), (P0, None, "deregistered"),
                           (P1, UID["p1"], None)]
    got = _old(tmp_path / "o1", rep)
    assert got["burn"] is None, got


@pytest.mark.parametrize("mode", ["off", "shadow"])
def test_off_and_shadow_change_nothing(tmp_path, monkeypatch, mode):
    s1, st, e = _run(tmp_path, monkeypatch, court=["king", "p0", "p1"], aug=FAIL_KING,
                     mode=mode)
    assert "aug_retest" not in st and "aug_retest" not in s1.report["extensions"]
    assert s1.report["king_after"]["digest"] == e["king"]["digest"]
    assert all(s["uid"] is not None for s in s1.report["pay"]["court"])


def test_what_cannot_be_computed_retries_never_fails(tmp_path, monkeypatch):
    # no cohort (nobody duelled): nothing to compute live, the run waits
    s1, st, e = _run(tmp_path / "a", monkeypatch, court=["king", "p0"], aug=FAIL_KING,
                     entries=())
    rec = st["aug_retest"]
    assert rec["state"] == "testing" and rec["results"] == {}
    assert all(s["uid"] is not None for s in s1.report["pay"]["court"])
    # the bar's aug scores missing: aug_short, retried
    s1, st, e = _run(tmp_path / "b", monkeypatch, court=["king", "p0"], aug=None)
    assert st["aug_retest"]["state"] == "testing" and st["aug_retest"]["results"] == {}


def test_the_bars_own_fault_retries_and_the_kings_own_fault_fails(tmp_path, monkeypatch):
    import cascade.validator.lane_d_retest as R

    real = R.live_table

    def nan_ref(judged):
        t = real(judged)
        t[_ref()] = {k: (float("nan"), v[1]) for k, v in t.get(_ref(), {}).items()}
        return t

    def nan_for(name):
        def table(judged):
            t = real(judged)
            dg = _ents()[name]["digest"]
            t[dg] = {k: (float("nan"), v[1]) for k, v in t.get(dg, {}).items()}
            return t
        return table

    monkeypatch.setattr(R, "live_table", nan_ref)                # the reference faults
    _s, st, e = _run(tmp_path / "bar", monkeypatch, court=["king", "p0"], aug=FAIL_KING)
    assert st["aug_retest"]["state"] == "testing" and st["aug_retest"]["results"] == {}
    monkeypatch.setattr(R, "live_table", nan_for("king"))        # the king faults
    _s, st, e = _run(tmp_path / "king", monkeypatch, court=["king", "p0"], aug={})
    r = st["aug_retest"]["results"][e["king"]["digest"]]
    assert r["passed"] is False and r["reason"] == "king_fault:live"


def test_the_main_follows_its_own_swap_report_after_a_restart(tmp_path, monkeypatch):
    """Our current checker refuses the swap report at the crown rule (the
    first burn, after the signature); the main still follows it."""
    from types import SimpleNamespace

    from cascade.audit.lane_d import lane_d_findings
    from cascade.shared.config.lane_d import parse_lane_d
    from cascade.validator.lane_d_wiring import _own_retest_swap
    from tests.accept.w_hz.helpers import BAND_RAW, ERA, LIVE_ONLY

    s1, _st, e = _run(tmp_path, monkeypatch, court=["king", "p0", "p1"], aug=FAIL_KING)
    rep = s1.report
    cfg = parse_lane_d({**BAND_RAW, **LIVE_ONLY, **PUB}, era_blocks_at=lambda _b: ERA)
    f = lane_d_findings(rep, cfg, signer_hotkey=fixture_key("signer").ss58_address)
    assert f.burn is not None and f.burn[0] == "ld_crown", f.findings
    pay = SimpleNamespace(court=[1], transient="", code="lane_d_report_unverified",
                          detail=f"{f.burn[0]}: {f.burn[1]}")
    assert _own_retest_swap(pay, rep, BOUNDARY_1)
    assert not _own_retest_swap(pay, rep, B2)                    # another boundary
    other = SimpleNamespace(**{**vars(pay), "detail": "ld_signature: bad"})
    assert not _own_retest_swap(other, rep, BOUNDARY_1)
    no_ext = {**rep, "extensions": {k: v for k, v in rep["extensions"].items()
                                    if k != "aug_retest"}}
    assert not _own_retest_swap(pay, no_ext, BOUNDARY_1)


def test_the_judge_record_takes_the_retest_rows_optionally():
    from cascade.validator.lane_d import JUDGE_RECORD_KEYS, remote_judge

    base = {"state": {}, "skipped": [], "held": [], "house_held": False, "seed": "s",
            "rows": [], "windows_out": {}, "cohorts": [], "verdicts": [], "draws": [],
            "candidates": [], "pub_scored": [], "pool_rec": {}}
    assert set(base) == set(JUDGE_RECORD_KEYS)
    import cascade.validator.lane_d as L

    real = L.judge_request
    L.judge_request = lambda phase: {}
    try:
        assert remote_judge(lambda req: dict(base), {}) == base           # an older host
        got = remote_judge(lambda req: {**base, "retest_rows": []}, {})
        assert got["retest_rows"] == []
        with pytest.raises(ValueError):
            remote_judge(lambda req: {**base, "retest_rows": {}}, {})
        with pytest.raises(ValueError):
            remote_judge(lambda req: {**base, "surprise": 1}, {})
    finally:
        L.judge_request = real


def test_the_eval_host_is_asked_for_the_court_kings_at_the_flip(tmp_path):
    from cascade.validator.lane_d_retest import begin, pending_digests, wanted_digests

    _prior_state(tmp_path / "s.json", ["king", "p0", "p1"])
    st = json.loads((tmp_path / "s.json").read_text())
    e = _ents()
    K, P0, P1 = (e[n]["digest"] for n in ("king", "p0", "p1"))
    assert wanted_digests(st, band_cfg(**PUB, aug_guard_mode="shadow")) == set()
    cfg = band_cfg(**PUB, **AUG, aug_guard_mode="enforce")
    assert wanted_digests(st, cfg) == {K, P0, P1, _ref()} and "aug_retest" not in st
    nr = band_cfg(**PUB, **{**AUG, "aug_retest_reference": ""}, aug_guard_mode="enforce")
    assert wanted_digests(st, nr) == set() and begin(st, nr, 1, reward_prior_kings=2) is None
    rec = begin(st, cfg, BOUNDARY_1, reward_prior_kings=2)
    assert [(p["digest"], p["bar"]) for p in rec["court"]] == [(K, _ref()), (P0, _ref()),
                                                              (P1, _ref())]
    assert pending_digests(st) == {K, P0, P1, _ref()}
    assert begin(st, cfg, B2, reward_prior_kings=2) is rec                 # once


def test_no_reference_scores_retry_and_the_bar_knob_raises_the_bar(tmp_path, monkeypatch):
    _s, st, _e = _run(tmp_path / "noref", monkeypatch, court=["king", "p0"], aug={}, ref=False)
    assert st["aug_retest"]["state"] == "testing" and st["aug_retest"]["results"] == {}
    _s, st, e = _run(tmp_path / "bar", monkeypatch, court=["king"], aug={}, aug_retest_bar=0.95)
    assert st["aug_retest"]["results"][e["king"]["digest"]]["passed"] is False


def test_the_reference_and_bar_knobs_parse_and_round_trip():
    from cascade.shared.config.lane_d import parse_lane_d
    from cascade.validator.lane_d import lane_d_config_from_record, lane_d_config_record
    from tests.accept.w_hz.helpers import BAND_RAW, ERA, LIVE_ONLY

    raw = {**BAND_RAW, **LIVE_ONLY}
    d = parse_lane_d(raw, era_blocks_at=lambda _b: ERA)
    assert d.aug_retest_reference == "" and d.aug_retest_bar is None
    c = parse_lane_d({**raw, "aug_retest_reference": "timestral-209m", "aug_retest_bar": 0.05},
                     era_blocks_at=lambda _b: ERA)
    assert c.aug_retest_reference == "timestral-209m" and c.aug_retest_bar == 0.05
    rec = lane_d_config_record(c)                    # main-only: never in the judge request
    assert "aug_retest_reference" not in rec and "aug_retest_bar" not in rec
    assert lane_d_config_from_record(rec).aug_retest_reference == ""
    for bad in ({"aug_retest_reference": "chronos"}, {"aug_retest_reference": 3},
                {"aug_retest_bar": 1.5}, {"aug_retest_bar": "x"}):
        with pytest.raises(ValueError):
            parse_lane_d({**raw, **bad}, era_blocks_at=lambda _b: ERA)


def test_the_reference_pin_is_exact():
    from cascade.shared.retest_reference import REFERENCES, reference_id

    pin = REFERENCES["timestral-209m"]
    assert pin["repo"] == "mistralai/Timestral-209M"
    assert pin["revision"] == "9874d252ab0aae16f7f7c999f98f98d6ad7d8365"
    assert pin["files"]["model.safetensors"] == {
        "sha256": "1456effb9927e3daa8c7234f10497e3424233869245a9c72b8ecebaf7ad2b7fa",
        "bytes": 837_271_648}
    assert len(pin["files"]["config.json"]["sha256"]) == 64
    assert reference_id("timestral-209m").startswith("reference:timestral-209m@9874d252ab0a")
    with pytest.raises(ValueError):
        reference_id("chronos-3")
