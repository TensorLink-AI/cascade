"""Lane D disguised public half, floor diagnostic and retro chain replay
(owner 2026-12-28 ~23:40 UTC; cascade/validator/lane_d_disguise.py,
cascade/shared/disguise.py). Torch-free: synthetic windows and scores."""

from __future__ import annotations

import dataclasses
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from cascade.shared import disguise as D
from cascade.validator import lane_d_aug as A
from cascade.validator import lane_d_disguise as LD

REPO = Path(__file__).resolve().parents[2]
HASH = "0x" + "44" * 32
KEYS = {"disguise_mode": "shadow", "disguise_windows_per_family": 120,
        "disguise_min_per_family": 30, "disguise_families": ("tsmix", "tirex"),
        "disguise_floor_reference": "timestral-209m", "disguise_floor_live": False,
        "disguise_margin": 0.03, "disguise_hidden_k": 0, "disguise_retro_seeds": 3}


# ── config ───────────────────────────────────────────────────────────────────


def test_the_defaults_are_off():
    from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d

    d = LaneDConfig()
    assert (d.disguise_mode, d.disguise_windows_per_family, d.disguise_min_per_family,
            d.disguise_families, d.disguise_floor_reference, d.disguise_floor_live) == (
        "off", D.DEFAULT_PER_FAMILY, 100, D.DEFAULT_FAMILIES, "timestral-209m", True)
    # owner 2026-12-29 ~13:40 (the GPU budget): 1,000 per group by default
    # owner 2026-12-29: mvmix dropped; every kept public window disguised (0 = all)
    assert D.DEFAULT_FAMILIES == ("tsmix", "tirex") and D.ALL_WINDOWS == 0
    cfg = parse_lane_d({"public_weight": 0.8})
    assert not LD.disguise_on(cfg) and LD.disguise_request(cfg, contexts=[4096]) is None
    # on, but no public half: nothing runs
    assert not LD.disguise_on(parse_lane_d({"public_weight": 0.0, "disguise_mode": "enforce",
                                            "disguise_hidden_k": 0}))


def test_every_knob_parses_through_the_chain_loader_and_round_trips():
    from cascade.shared.config.loader import load_chain_config

    raw = tomllib.loads((REPO / "chain.toml").read_text(encoding="utf-8"))
    raw.setdefault("lane_d", {}).update({k: list(v) if isinstance(v, tuple) else v
                                         for k, v in KEYS.items()})
    ld = load_chain_config(raw=raw).lane_d
    assert {k: getattr(ld, k) for k in KEYS} == KEYS
    for mode in D.DISGUISE_MODES:
        raw["lane_d"]["disguise_mode"] = mode
        assert load_chain_config(raw=raw).lane_d.disguise_mode == mode


@pytest.mark.parametrize("bad", [{"disguise_mode": "on"}, {"disguise_mode": 1},
                                 {"disguise_windows_per_family": -1},
                                 {"disguise_windows_per_family": 100_001},
                                 {"disguise_min_per_family": 0},
                                 {"disguise_min_per_family": 400,
                                  "disguise_windows_per_family": 300},
                                 # owner 2026-12-31: [] only beside a hidden draw
                                 {"disguise_families": [], "disguise_hidden_k": 0},
                                 {"disguise_families": ["x"]},
                                 {"disguise_families": ["tsmix", "tsmix"]},
                                 {"disguise_floor_reference": "chronos-3"},
                                 {"disguise_floor_live": "yes"},
                                 # owner 2026-12-29 ~13:00: the duel rule's knobs
                                 {"disguise_margin": 1.5}, {"disguise_margin": "3%"},
                                 {"disguise_hidden_k": -1}, {"disguise_hidden_k": 17},
                                 {"disguise_retro_seeds": 0}, {"disguise_retro_seeds": 2.0},
                                 {"disguise_mode": "shadow", "disguise_floor_reference": "",
                                  "disguise_hidden_k": 0},
                                 ])
def test_bad_keys_are_refused(bad):
    from cascade.shared.config.lane_d import parse_lane_d

    with pytest.raises(ValueError, match="disguise_"):
        parse_lane_d(bad)


def test_the_keys_stay_out_of_the_judge_request_and_the_signed_params():
    from cascade.shared.config.lane_d import parse_lane_d
    from cascade.validator.lane_d import _params, lane_d_config_from_record, lane_d_config_record

    off = parse_lane_d({"public_weight": 0.8})
    on = dataclasses.replace(off, **{**KEYS, "disguise_mode": "enforce"})
    assert lane_d_config_record(off) == lane_d_config_record(on)
    assert lane_d_config_from_record(lane_d_config_record(on)) == off
    assert _params(off) == _params(on)


# ── the copies ──────────────────────────────────────────────────────────────


def _parents(n=60):
    out = []
    for i in range(n):
        C = 2 if i % 3 == 2 else 1
        rng = np.random.default_rng(i)
        t = np.arange(400 + 64, dtype=np.float64)
        y = 20 + 3 * np.sin(2 * np.pi * t / 24.0)[None, :] * np.arange(1, C + 1)[:, None] \
            + rng.normal(0, 0.5, (C, t.size))
        hist, tgt = (y[0, :400], y[0, 400:]) if C == 1 else (y[:, :400], y[:, 400:])
        src = "gift_eval_pretrain" if i % 2 else "rmisc"
        out.append({"window_id": f"{src}:s{i}:400:h64", "series_id": f"s{i}", "source": src,
                    "family": f"fam{i % 3}", "freq": "H", "seasonal_period": 24,
                    "history": hist, "target": tgt})
    return out


def test_the_builder_makes_up_to_n_copies_per_family_deterministically():
    ps = _parents()
    a = LD.build_disguised_windows(ps, block_hash=HASH, per_family=8, families=D.DISGUISE_FAMILIES,
                                   max_history=4096)
    b = LD.build_disguised_windows(list(reversed(ps)), block_hash=HASH, per_family=8,
                                   families=D.DISGUISE_FAMILIES, max_history=4096)
    assert [w["window_id"] for w in a] == [w["window_id"] for w in b]
    n = {f: sum(1 for w in a if w["aug_family"] == f) for f in D.DISGUISE_FAMILIES}
    assert n == {"tsmix": 8, "tirex": 8, "mvmix": 8}
    for w in a:
        assert w["window_id"] == LD.copy_id(w["parent"], w["aug_family"])
        if w["aug_family"] == "mvmix":
            assert np.ndim(w["history"]) == 2                  # multivariate parents only
    # another block hash: other copies
    c = LD.build_disguised_windows(ps, block_hash="0x" + "55" * 32, per_family=8,
                                   families=D.DISGUISE_FAMILIES, max_history=4096)
    assert [w["window_id"] for w in c] != [w["window_id"] for w in a]


def test_per_family_zero_disguises_every_kept_public_window_once_per_family():
    """Owner 2026-12-29 "all scored public windows": 0 = every parent the
    family applies to, one copy each; the cap still applies when > 0."""
    ps = _parents(40)
    allw = LD.build_disguised_windows(ps, block_hash=HASH, per_family=D.ALL_WINDOWS,
                                      families=D.DEFAULT_FAMILIES, max_history=4096)
    n = {f: sum(1 for w in allw if w["aug_family"] == f) for f in D.DEFAULT_FAMILIES}
    assert n["tirex"] == len(ps)                             # tirex applies to every parent
    assert 0 < n["tsmix"] <= len(ps)
    assert len({(w["parent"], w["aug_family"]) for w in allw}) == len(allw)
    capped = LD.build_disguised_windows(ps, block_hash=HASH, per_family=7,
                                        families=D.DEFAULT_FAMILIES, max_history=4096)
    assert {f: sum(1 for w in capped if w["aug_family"] == f)
            for f in D.DEFAULT_FAMILIES} == {"tsmix": 7, "tirex": 7}


def test_a_copy_is_the_12_26_aug_guards_copy_of_that_parent_and_family():
    ps = _parents(30)
    old = {w["parent"]: w for w in A.build_aug_windows(ps, block_hash=HASH, n=30,
                                                        families=["tirex"], max_history=4096)}
    new = {w["parent"]: w for w in LD.build_disguised_windows(
        ps, block_hash=HASH, per_family=30, families=["tirex"], max_history=4096)}
    both = sorted(set(old) & set(new))
    assert both
    for p in both:
        assert np.array_equal(np.asarray(old[p]["target"]), np.asarray(new[p]["target"]),
                              equal_nan=True)


def test_the_spec_round_trips_through_the_eval_hosts_check():
    from cascade.shared.config.lane_d import parse_lane_d

    cfg = parse_lane_d({"public_weight": 0.8, "disguise_mode": "shadow",
                        "disguise_hidden_k": 0})
    spec = LD.host_spec(LD.disguise_request(cfg, contexts=[4096, 8192]))
    assert LD.check_disguise_request(json.loads(json.dumps(spec))) == spec
    assert [m.name for m in LD.spec_panel(spec)] == ["timestral-209m"]
    assert LD.floor_digest(cfg).startswith("honest:timestral-209m@9874d252ab0a")
    assert spec["schema"] == "lane-d-disguise-request/3" and spec["levels"] == "history"
    assert spec["hidden"] is None
    assert spec["per_family"] == 1000 and spec["families"] == ["tsmix", "tirex"]
    for bad in ({**spec, "schema": "x"}, {**spec, "schema": "lane-d-disguise-request/2"},
                {**spec, "hidden": {"private_dir": "rel", "registry_sha256": "a" * 64,
                                    "seeds": []}},
                {**spec, "per_family": -1}, {**spec, "levels": "whole2"},
                {k: v for k, v in spec.items() if k != "levels"},
                {**spec, "families": ["x"]}):
        with pytest.raises(ValueError):
            LD.check_disguise_request(bad)
    with pytest.raises(ValueError):
        A.check_aug_request(spec)            # an older host refuses it (never mis-scores it)


def test_equal_counts_make_the_pooled_mean_the_per_family_average():
    rank = {f"c{i}": i for i in range(30)}
    by = {"tsmix": [f"c{i}" for i in range(0, 12)], "tirex": [f"c{i}" for i in range(12, 20)],
          "mvmix": [f"c{i}" for i in range(20, 30)]}
    got = D.equal_family_ids(by, D.DISGUISE_FAMILIES, rank=rank.get, min_per_family=5)
    assert {f: len(v) for f, v in got.items()} == {"tsmix": 8, "tirex": 8, "mvmix": 8}
    assert got["tsmix"] == [f"c{i}" for i in range(8)]          # first by rank
    x = {c: float(np.sin(rank[c])) for c in rank}
    pooled = np.mean([x[c] for f in got for c in got[f]])
    per = np.mean([np.mean([x[c] for c in got[f]]) for f in got])
    assert pooled == pytest.approx(per, abs=1e-15)
    assert D.equal_family_ids(by, D.DISGUISE_FAMILIES, rank=rank.get, min_per_family=9) is None


# ── the box's disguised public half ─────────────────────────────────────────


def _pub(n=24):
    wins = [{"window_id": f"rmisc:s{i}:400:h64", "source": "rmisc", "family": f"fam{i % 2}",
             "freq": "H"} for i in range(n)]
    draws = [{"source": "rmisc", "repo": "r/r", "revision": "a" * 40, "index_sha256": "b" * 64,
              "files_sha256": "c" * 64, "seed": f"{HASH}:lane_d_public:rmisc",
              "n_windows": 5000, "horizon": 64, "min_history": 128, "multi_window": True,
              "capacity": {"fam0|H": n}, "quota": {"fam0|H": n},
              "windows": [{"window_id": w["window_id"], "ordinal": i, "family": w["family"],
                           "freq": "H", "cut": 400, "h": 64, "length": 1000}
                          for i, w in enumerate(wins)]}]
    from cascade.validator.lane_d_public import public_record

    return {"draws": draws, "dropped": {"rmisc": []}, "windows": wins, "scores": {},
            "record": public_record, "balanced": set(), "cells": None, "keep": None,
            "_pos": {w["window_id"]: i for i, w in enumerate(wins)}}


def _dis(pub, levels, fams=D.DISGUISE_FAMILIES, nan=(), ref=1.0):
    """Every digest's copy rows at ``levels[digest]`` x a per-parent base;
    the floor reference (the statistic's unit) at ``ref`` unless ``None``."""
    replies = {}
    if ref is not None:
        levels = {**levels, LD.floor_digest(_cfg()): ref}
    for dg, lv in levels.items():
        rows = []
        for w in pub["windows"]:
            for f in fams:
                v = None if dg in nan else lv * (1 + 0.01 * pub["_pos"][w["window_id"]])
                rows.append({"window_id": LD.copy_id(w["window_id"], f),
                             "parent": w["window_id"], "source": w["source"],
                             "family": w["family"], "aug_family": f, "crps": v, "mase": v})
        replies[dg] = {"ok": True, "rows": rows}
    return {"spec": {}, "replies": replies, "errors": {}}


def _cfg(**kw):
    from cascade.shared.config.lane_d import parse_lane_d

    return parse_lane_d({"public_weight": 0.8, "disguise_mode": "enforce",
                         "disguise_min_per_family": 5, "disguise_windows_per_family": 300,
                         "disguise_families": list(D.DISGUISE_FAMILIES),
                         "window_ratio_floor": 0.5, "disguise_hidden_k": 0, **kw})


def test_the_disguised_half_reads_as_a_public_half_and_signs_the_copies():
    from cascade.validator.lane_d import LaneDPublicError, _public_arrays

    pub = _pub()
    dis = _dis(pub, {"k": 1.0, "e": 0.9})
    dp = LD.disguised_pub(pub, dis, cfg=_cfg(), block_hash=HASH, digests=["e", "k"])
    assert len(dp["windows"]) == 3 * 24 and dp["disguise"]["per_family"] == 24
    c, m = _public_arrays(dp, "e")
    assert c.shape == (72,) and np.all(np.isfinite(c))
    rec = dp["record"](dp["draws"], dp["dropped"])
    s = rec["sources"][0]
    gone = {x["window_id"] for x in s["dropped"]}
    kept = [w["window_id"] for w in s["windows"] if w["window_id"] not in gone]
    assert kept == sorted(w["window_id"] for w in dp["windows"])
    assert all(x["reason"] == "public_cell_balance" for x in s["dropped"])
    # a copy carries its parent's draw fields; the report validator accepts it
    from cascade.validator.lane_d_report import _copy_problem

    drawn = {w["window_id"]: w for w in s["windows"] if not w["window_id"].startswith("aug|")}
    assert all(_copy_problem(w, drawn) is None for w in s["windows"]
               if w["window_id"].startswith("aug|"))
    assert _copy_problem({**s["windows"][0], "cut": 1}, drawn) is not None
    # a model's own NaN: False (checkpoint fault); a missing reply: refused
    dp2 = LD.disguised_pub(pub, _dis(pub, {"k": 1.0, "e": 0.9}, nan=("e",)), cfg=_cfg(),
                           block_hash=HASH, digests=["e", "k"])
    assert _public_arrays(dp2, "e") is False
    with pytest.raises(LaneDPublicError):
        LD.disguised_pub(pub, dis, cfg=_cfg(), block_hash=HASH, digests=["e", "k", "x"])
    with pytest.raises(LaneDPublicError):        # a family short of the floor
        LD.disguised_pub(pub, _dis(pub, {"k": 1, "e": 1}, fams=("tsmix", "tirex")),
                         cfg=_cfg(), block_hash=HASH, digests=["e", "k"])


def test_the_old_checkers_pooled_statistic_is_the_per_family_average():
    from cascade.eval.bootstrap import clamped_log_ratios
    from cascade.validator.lane_d import _public_arrays

    pub = _pub()
    dis = _dis(pub, {"k": 1.0, "e": 0.9})
    # make the families differ for e
    for r in dis["replies"]["e"]["rows"]:
        r["crps"] = r["mase"] = r["crps"] * {"tsmix": 1.0, "tirex": 1.2, "mvmix": 0.7}[
            r["aug_family"]]
    dp = LD.disguised_pub(pub, dis, cfg=_cfg(), block_hash=HASH, digests=["e", "k"])
    copies = dp["_copies"]
    k = LD.arrays(dis, "k", copies)
    e = LD.arrays(dis, "e", copies)
    r = LD.arrays(dis, LD.floor_digest(_cfg()), copies)
    # owner 2026-12-29 ~13:00: the Timestral-units statistic, which a
    # released checker re-derives BIT FOR BIT from the encoded signed rows
    x = D.timestral_x(k, e, r)
    assert np.array_equal(x, clamped_log_ratios(*_public_arrays(dp, "k"),
                                                *_public_arrays(dp, "e"), floor=0.5))
    per = np.mean([np.mean(x[[c["aug_family"] == f for c in copies]])
                   for f in D.DISGUISE_FAMILIES])
    assert float(np.mean(x)) == pytest.approx(per, abs=1e-12)


# ── the walk ────────────────────────────────────────────────────────────────


def _walk(edges, *, vacates=(), crash=(), retry=()):
    """crowns g->a->b->c; ``edges[(chal, king)]`` decides a step."""
    crowns = [{"challenger": "a", "opponent": "g", "block": 1},
              {"challenger": "b", "opponent": "a", "block": 2},
              {"challenger": "c", "opponent": "b", "block": 3}]

    def judge(c, king):
        if c["challenger"] in retry:
            return {"status": D.RETRY, "why": "x"}
        if c["challenger"] in crash:
            return {"status": D.CRASH}
        return {"status": D.JUDGED, "wins": edges.get((c["challenger"], king), False)}

    return D.walk(crowns, genesis="g", judge=judge, vacates=vacates)


def test_the_walk_keeps_the_surviving_king_and_lists_the_fallen():
    all_win = {("a", "g"): True, ("b", "a"): True, ("c", "b"): True}
    got = _walk(all_win)
    assert got["survivor"] == "c" and got["failed"] == [] and got["passed"] == ["a", "b", "c"]
    # b falls: c is judged against a (the surviving king), not b
    got = _walk({("a", "g"): True, ("c", "a"): False, ("c", "b"): True})
    assert [s["vs"] for s in got["steps"]] == ["g", "a", "a"]
    assert got["survivor"] == "a" and got["failed"] == ["b", "c"]
    # a crash fails the crown; a retry stops the replay
    got = _walk({**all_win, ("c", "a"): True}, crash=("b",))
    assert got["failed"] == ["b"] and got["steps"][1]["status"] == D.CRASH
    assert got["survivor"] == "c" and got["steps"][2]["vs"] == "a"
    got = _walk(all_win, retry=("c",))
    assert got["state"] == D.INCOMPLETE and got["survivor"] is None
    # a vacate of the surviving king brings the genesis bar back from then on
    got = _walk({("a", "g"): True, ("b", "g"): False, ("b", "a"): True, ("c", "g"): True},
                vacates=[{"block": 1, "digest": "a", "reason": "lineage"}])
    assert [s.get("vs") for s in got["steps"] if "vs" in s] == ["g", "g", "g"]
    assert got["survivor"] == "c" and got["failed"] == ["b"]


def test_chained_means_follow_the_actual_chain_and_prefer_a_direct_measure():
    crowns = [{"challenger": "a", "opponent": "g", "m": 0.1},
              {"challenger": "b", "opponent": "a", "m": 0.2},
              {"challenger": "c", "opponent": "b", "m": 0.05}]
    R = D.chained_means(crowns, genesis="g", live_mean=lambda c: c["m"])
    assert pytest.approx({"g": 0.0, "a": 0.1, "b": 0.3, "c": 0.35}) == R
    R = D.chained_means(crowns, genesis="g", live_mean=lambda c: c["m"],
                        direct=lambda d: 0.5 if d == "b" else None)
    assert R["b"] == 0.5 and R["c"] == pytest.approx(0.55)


# ── the run record and the court ─────────────────────────────────────────────


def _state():
    k = {"digest": "K" * 64, "hotkey": "hk", "house": False, "reveal_ts": 3}
    p0 = {"digest": "P" * 64, "hotkey": "hp0", "house": False, "reveal_ts": 2}
    p1 = {"digest": "Q" * 64, "hotkey": "hp1", "house": False, "reveal_ts": 1}
    return {"king": k, "prior_kings": [p0, p1], "entries": {}, "house": {"digest": "H" * 64}}


def test_apply_once_swaps_to_the_survivor_and_burns_the_fallen():
    st = _state()
    cfg = _cfg()
    rec = LD.begin(st, cfg, 10)
    assert LD.begin(st, cfg, 11) is rec and LD.pending(st, cfg)
    out = {"state": D.COMPLETE, "survivor": "P" * 64, "failed": ["K" * 64],
           "genesis": "H" * 64, "steps": []}
    LD.evaluate(st, outcome=out, boundary=10)
    swap = LD.apply(st, boundary=10, crowned=False, reward_prior_kings=2)
    assert swap == {"from": "K" * 64, "to": "P" * 64}
    assert st["king"]["digest"] == "P" * 64
    assert [p["digest"] for p in st["prior_kings"]] == ["K" * 64, "Q" * 64]
    assert LD.burned(st) == {"K" * 64: LD.REASON} and not LD.pending(st, cfg)
    assert LD.apply(st, boundary=11, crowned=False, reward_prior_kings=2) is None   # once
    # recovery: the record before apply re-derives the same court
    st2 = _state()
    st2[LD.RETRO_KEY] = LD.before_apply(LD.extension(st), 10)
    assert LD.apply(st2, boundary=10, crowned=False, reward_prior_kings=2) == swap
    assert st2["king"] == st["king"] and st2["prior_kings"] == st["prior_kings"]


def test_no_standing_crown_burns_king_ds_slot_and_never_crowns_the_house():
    st = _state()
    LD.begin(st, _cfg(), 10)
    LD.evaluate(st, outcome={"state": D.COMPLETE, "survivor": "H" * 64, "genesis": "H" * 64,
                             "failed": ["K" * 64, "P" * 64, "Q" * 64], "steps": []},
                boundary=10)
    assert LD.apply(st, boundary=10, crowned=False, reward_prior_kings=2) is None
    assert st["king"]["digest"] == "K" * 64 and not st["king"]["house"]
    assert set(LD.burned(st)) == {"K" * 64, "P" * 64, "Q" * 64}


def test_an_incomplete_replay_is_kept_as_an_attempt_and_retried():
    st = _state()
    LD.begin(st, _cfg(), 10)
    LD.evaluate(st, outcome={"state": D.INCOMPLETE, "why": "no scores"}, boundary=10)
    assert LD.apply(st, boundary=10, crowned=False, reward_prior_kings=2) is None
    assert LD.pending(st, _cfg()) and LD.record(st)["attempts"][-1]["why"] == "no scores"
    # shadow never writes the record
    st2 = _state()
    assert LD.begin(st2, _cfg(disguise_mode="shadow"), 10) is None and LD.RETRO_KEY not in st2


def test_the_court_burns_a_fallen_kings_slot_as_deregistered():
    from cascade.validator.lane_d import _court

    st = _state()
    st[LD.RETRO_KEY] = {"schema": LD.RETRO_SCHEMA, "state": LD.APPLIED,
                        "burned": {"P" * 64: LD.REASON}}
    slots = _court(st, _cfg(), {"hk": 1, "hp0": 2, "hp1": 3})
    assert [(s["uid"], s["burn_reason"]) for s in slots] == [(1, None), (None, "deregistered"),
                                                            (3, None)]


def test_would_court_reports_without_touching_the_state():
    st = _state()
    before = json.dumps(st, sort_keys=True)
    got = LD.would_court(st, {"state": D.COMPLETE, "survivor": "Q" * 64, "genesis": "H" * 64,
                              "failed": ["K" * 64, "P" * 64]}, 2)
    assert got["king"] == "Q" * 64 and got["burned"] == ["K" * 64, "P" * 64]
    assert got["court_paid"] == ["Q" * 64]
    assert json.dumps(st, sort_keys=True) == before


# ── the crown index from signed reports ─────────────────────────────────────


def _report(b, *, crowned=None, king_before, verdicts=(), cohorts=(), rows=(), windows=(),
            house=False, held=None):
    r = {"boundary": b, "crowned": crowned,
         "king_before": {"digest": king_before, "house": house, "hotkey": None,
                         "reveal_ts": 1},
         "king_after": {"digest": crowned or king_before, "hotkey": "hk", "reveal_ts": 7},
         "verdicts": list(verdicts), "cohorts": list(cohorts), "rows": list(rows),
         "windows": list(windows), "crown_bar": {"margin": 0.03, "tenure": 1},
         "params": {"public_weight": 0.8}}
    if crowned:
        r["gate"] = {"results": [{"digest": crowned, **({"held_from": {"boundary": held}}
                                                        if held else {})}]}
    return r


def test_the_crown_index_reads_each_crown_and_its_duel_once(tmp_path):
    state = tmp_path / "lane_d_state.json"
    rd = tmp_path / "lane_d_state_reports"
    rd.mkdir()
    H, C = "h" * 64, "c" * 64
    wids = [f"w{i}" for i in range(4)]
    duel = _report(100, king_before=H, house=True,
                   verdicts=[{"digest": C, "king_digest": H, "cohort": 0, "cleared": True,
                              "lcb": 0.04}],
                   cohorts=[{"index": 0, "window_ids": wids}],
                   rows=[{"cohort": 0, "digest": d, "window_id": w, "crps": 1.0, "mase": 1.0}
                         for d in (H, C) for w in wids],
                   windows=[{"window_id": w, "source": f"s{i}"} for i, w in enumerate(wids)])
    (rd / "lane_d_report_100.json").write_text(json.dumps(duel))
    (rd / "lane_d_report_200.json").write_text(json.dumps(_report(200, king_before=H,
                                                                  house=True)))
    (rd / "lane_d_report_300.json").write_text(json.dumps(
        _report(300, crowned=C, king_before=H, house=True, held=100)))
    idx = LD.crown_index(state)
    assert idx["genesis"] == H and idx["through"] == 300 and idx["unreadable"] == []
    (c,) = idx["crowns"]
    assert (c["challenger"], c["opponent"], c["block"], c["duel"]) == (C, H, 300, 100)
    assert c["clusters"] == ["s0", "s1", "s2", "s3"] and c["hotkey"] == "hk"
    assert LD.chain_digests(idx) == [H, C]
    # cached: a later call scans only newer reports
    (rd / "lane_d_report_100.json").write_text("not json")
    assert LD.crown_index(state)["crowns"] == idx["crowns"]


# ── the eval host and the box's request ─────────────────────────────────────


def _fake(rows, hz):
    return np.stack([np.repeat(np.full((hz, 1), float(r[-1])), 9, axis=1)
                     + np.linspace(-1, 1, 9)[None, :] for r in rows])


def test_the_eval_host_scores_the_disguise_spec_and_the_floor_reference(tmp_path):
    from cascade.shared.aug_panel import BUILTIN, TIMESTRAL
    from cascade.validator.lane_d_aug_adaptive import honest_forecaster

    cfg = _cfg(disguise_mode="shadow", disguise_windows_per_family=6,
               disguise_min_per_family=2)
    spec = LD.host_spec(LD.disguise_request(cfg, contexts=[4096]))
    ps = _parents(30)
    fc = honest_forecaster(BUILTIN[TIMESTRAL], device="cpu", forecast=_fake)
    body = A.aug_scores_entry(fc, parents_of=lambda: ps, spec=spec, block_hash=HASH,
                              key="d" * 64, context=256)
    assert body["ok"] and body["windows"] == 18
    assert body["info"]["families"] == {"tsmix": 6, "tirex": 6, "mvmix": 6}
    assert all(r["window_id"].startswith("aug|") and r["crps"] is not None for r in body["rows"])
    # serve_aug: the floor reference (an honest digest) is accepted on a disguise spec
    from cascade.eval.lane_d_forecasts import serve_aug

    meta = {"schema": A.AUG_COMMAND_SCHEMA, "digest": LD.floor_digest(cfg), "context": 4096,
            "horizon": 64, "contexts": [4096], "max_channels": 4, "block_hash": HASH,
            "draws": [{"source": "rmisc", "windows": []}], "pinned": {}, "grant": None,
            "aug": spec}
    got = serve_aug(json.dumps(meta).encode(), cache_dir=tmp_path / "ckpt", budget_bytes=2**30,
                    device="cpu", honest_forecast=_fake)
    # no cut cache here: refused for that reason, NOT as honest_unavailable
    assert got["ok"] is False and "honest_unavailable" not in str(got.get("detail"))


def test_the_floor_forecasts_never_refuse_the_settle(monkeypatch):
    from cascade.eval import lane_d_settle as S

    ws = [{"window_id": "w0", "history": np.arange(50.0), "h": 32},
          {"window_id": "w1", "history": np.arange(60.0)}]
    got = S._floor_forecasts({LD.floor_digest(_cfg()): 4096}, ws, horizon=64, device="cpu",
                             forecast=_fake)
    (fc,) = got.values()
    assert fc["w0"].shape == (32, 9) and fc["w1"].shape == (64, 9)
    assert S._floor_forecasts(None, ws, horizon=64, device="cpu") is None
    assert S._floor_forecasts({"honest:nope@x": 1}, ws, horizon=64, device="cpu") == {}


class _Host:
    def __init__(self, fail=None):
        self.asked, self.fail = [], dict(fail or {})

    def aug_scores(self, dg, **kw):
        self.asked.append((dg, kw["context"]))
        if dg in self.fail:
            return {"ok": False, "code": self.fail[dg], "detail": "x"}
        return {"ok": True, "rows": [{"window_id": "aug|p|tirex", "crps": 1.0, "mase": 1.0}],
                "windows": 1}


def _src(cfg, host):
    from types import SimpleNamespace

    from cascade.validator.lane_d_inputs import LaneDInputsSource

    src = LaneDInputsSource.__new__(LaneDInputsSource)
    src._eval_host = host
    src.cfg = SimpleNamespace(lane_d=cfg)
    return src


def test_the_box_asks_judged_models_first_and_refuses_only_under_enforce():
    from cascade.validator.lane_d_inputs import LaneDInputsError

    kw = dict(bars=frozenset({"k"}), horizon=64, draws=[], block_hash=HASH, cap=4, keep={})
    host = _Host(fail={"e": "checkpoint_refused", "x": "aug_failed"})
    src = _src(_cfg(disguise_mode="shadow"), host)
    rec = src._disguise_half({}, ["e", "k"], ["f"], {"e": 4096, "k": 8192, "f": 4096},
                             {"old": 16384, "x": 4096}, **kw)
    assert [d for d, _ in host.asked] == ["e", "k", "old", "x"] and ("old", 16384) in host.asked
    # an entry's own fault and a public-faulted entry: no finite score
    assert all(r["crps"] is None for r in rec["replies"]["e"]["rows"])
    assert all(r["crps"] is None for r in rec["replies"]["f"]["rows"])
    assert "x" in rec["errors"] and "x" not in rec["replies"]
    # enforce: a judged model's infrastructure failure refuses; an extra's never
    ref = {LD.floor_digest(_cfg()): 4096}
    src = _src(_cfg(), _Host(fail={"k": "aug_failed"}))
    with pytest.raises(LaneDInputsError, match="public_unavailable"):
        src._disguise_half({}, ["e", "k"], [], {"e": 4096, "k": 4096}, ref, **kw)
    src = _src(_cfg(), _Host(fail={"old": "aug_failed"}))
    assert "old" in src._disguise_half({}, ["e", "k"], [], {"e": 4096, "k": 4096},
                                       {"old": 4096, **ref}, **kw)["errors"]
    # owner 2026-12-29 ~13:00: the reference is the statistic's unit; under
    # enforce its loss refuses (infrastructure), never a model's fault
    src = _src(_cfg(), _Host(fail={LD.floor_digest(_cfg()): "aug_failed"}))
    with pytest.raises(LaneDInputsError, match="public_unavailable"):
        src._disguise_half({}, ["e", "k"], [], {"e": 4096, "k": 4096}, ref, **kw)


def test_a_recall_at_a_settled_boundary_scores_no_extra_model(monkeypatch):
    """Dry run 2026-12-29: a re-call at an already-settled boundary (a restart
    after the publish) re-scored the floor reference on the eval host and,
    under shadow, every crown-chain king (purged ones re-fetched). The
    persisted report is returned, so nothing extra is asked."""
    import cascade.validator.lane_d_disguise as LDm

    monkeypatch.setattr(LDm, "crown_index", lambda _p: {"genesis": "h" * 64, "crowns": [
        {"challenger": "c" * 64, "opponent": "h" * 64}]})
    src = _src(_cfg(disguise_mode="shadow"), _Host())
    src.state_path = "/nonexistent/state.json"
    state = {"boundary": 100, "house": {"digest": "h" * 64}, "entries": {}}
    house = {"digest": "h" * 64}
    fresh = src._disguise_extra(state, house, [4096], 101)
    assert LD.floor_digest(src.cfg.lane_d) in fresh
    assert src._disguise_extra(state, house, [4096], 100) == {}        # settled
    assert src._disguise_extra(state, house, [4096], 99) == {}
    assert src._floor_need()                                          # asked when fresh only
    # re-audit N3: the chain kings are the retro's own models (its pinned copies)
    monkeypatch.setattr(LDm, "retro_runs", lambda *a, **k: True)
    models, absent, _tries = src._retro_models(state, house, [4096], 101)
    assert "c" * 64 in models and absent == {}
    assert src._retro_models(state, house, [4096], 100) is None        # settled


def test_disguised_pub_keeps_the_drawn_half_when_nobody_is_judged():
    """Dry run 2026-12-29 (the blocker): an enforce settlement that duels
    nobody (production: the box forecasts only the duelled digests) keeps the
    drawn public half instead of refusing public_missing on every retry."""
    pub = _pub()
    dis = _dis(pub, {"k": 1.0})
    assert LD.disguised_pub(pub, dis, cfg=_cfg(), block_hash=HASH, digests=[]) is pub
    assert LD.disguised_pub(pub, None, cfg=_cfg(), block_hash=HASH, digests=[]) is pub
