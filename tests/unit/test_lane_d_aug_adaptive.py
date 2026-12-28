"""Lane D adaptive augmentation guard (owner 2026-12-28, "Build this";
cascade/validator/lane_d_aug_adaptive.py). Torch-free: a test-only private
transform directory, synthetic windows, a fake forecaster."""

from __future__ import annotations

import dataclasses
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from cascade.shared import aug_honest as H
from cascade.shared import aug_lifecycle as LC
from cascade.shared import aug_registry as R
from cascade.validator import lane_d_aug as A
from cascade.validator import lane_d_aug_adaptive as X

from .aug_private_fixture import SALT, write_private

REPO = Path(__file__).resolve().parents[2]
HASH = "0x" + "33" * 32
ENV = {R.SALT_ENV: SALT}
KEYS = {"aug_adaptive_mode": "shadow", "aug_private_dir": "/x/p", "aug_adaptive_draw": 3,
        "aug_adaptive_windows": 90, "aug_heldback_size": 2, "aug_reserve_size": 4,
        "aug_entry_edge_move": 0.04, "aug_entry_stability": 0.12, "aug_entry_min_cuts": 3,
        "aug_entry_min_full_cuts": 2, "aug_learned_rise": 0.3, "aug_broken_retention": 0.2,
        "aug_broken_settlements": 4, "aug_gaming_alert": 0.04}


# ── config ───────────────────────────────────────────────────────────────────


def test_the_defaults_are_off_and_change_nothing():
    from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d

    d = LaneDConfig()
    assert (d.aug_adaptive_mode, d.aug_private_dir, d.aug_adaptive_draw, d.aug_adaptive_windows,
            d.aug_heldback_size, d.aug_reserve_size, d.aug_entry_edge_move,
            d.aug_entry_stability, d.aug_entry_min_cuts, d.aug_entry_min_full_cuts,
            d.aug_learned_rise, d.aug_broken_retention, d.aug_broken_settlements,
            d.aug_gaming_alert) == ("off", "", 4, 600, 3, 6, 0.05, 0.10, 2, 1, 0.25, 0.25, 3,
                                    0.05)
    cfg = parse_lane_d({"public_weight": 0.8})
    assert not X.adaptive_on(cfg)
    assert X.adaptive_request(cfg, state_path="/nonexistent/s.json", block_hash=HASH,
                              boundary=1, king="k", contexts=[4096])[0] is None
    # shadow without a private dir runs nothing (and is not a config error)
    assert not X.adaptive_on(parse_lane_d({"public_weight": 0.8,
                                           "aug_adaptive_mode": "shadow"}))


def test_every_knob_parses_through_the_chain_loader_and_round_trips():
    from cascade.shared.config.loader import load_chain_config

    raw = tomllib.loads((REPO / "chain.toml").read_text(encoding="utf-8"))
    raw.setdefault("lane_d", {}).update(KEYS)
    ld = load_chain_config(raw=raw).lane_d
    assert {k: getattr(ld, k) for k in KEYS} == KEYS


@pytest.mark.parametrize("bad", [{"aug_adaptive_mode": "enforce"}, {"aug_adaptive_mode": "on"},
                                 {"aug_private_dir": "rel/dir"}, {"aug_private_dir": 3},
                                 {"aug_adaptive_draw": 0}, {"aug_adaptive_draw": 11},
                                 {"aug_adaptive_windows": 0}, {"aug_heldback_size": -1},
                                 {"aug_reserve_size": -1}, {"aug_reserve_size": 201},
                                 {"aug_entry_edge_move": 0.0}, {"aug_entry_edge_move": 1.5},
                                 {"aug_entry_stability": -0.1}, {"aug_entry_min_cuts": 0},
                                 {"aug_entry_min_full_cuts": 0}, {"aug_entry_min_cuts": 2.0},
                                 {"aug_learned_rise": 0}, {"aug_broken_retention": 0},
                                 {"aug_broken_retention": 1.5}, {"aug_broken_settlements": 0},
                                 {"aug_gaming_alert": 2.0}])
def test_bad_adaptive_keys_are_refused(bad):
    from cascade.shared.config.lane_d import parse_lane_d

    with pytest.raises(ValueError, match="aug_"):
        parse_lane_d(bad)


def test_the_adaptive_keys_stay_out_of_the_judge_request():
    from cascade.shared.config.lane_d import parse_lane_d
    from cascade.validator.lane_d import lane_d_config_from_record, lane_d_config_record

    off = parse_lane_d({"public_weight": 0.8})
    on = dataclasses.replace(off, **KEYS)
    assert lane_d_config_record(off) == lane_d_config_record(on)
    assert lane_d_config_from_record(lane_d_config_record(on)) == off


# ── the box's request ────────────────────────────────────────────────────────


def _cfg(tmp_path, **kw):
    from cascade.shared.config.lane_d import parse_lane_d

    d = write_private(tmp_path / "private")
    return parse_lane_d({"public_weight": 0.8, "aug_adaptive_mode": "shadow",
                         "aug_private_dir": str(d), "aug_adaptive_draw": 2,
                         "aug_adaptive_windows": 40, "aug_heldback_size": 2, **kw})


def test_the_request_is_salted_and_holds_no_salt(tmp_path):
    cfg = _cfg(tmp_path)
    st = tmp_path / "lane_d_state.json"
    spec, info = X.adaptive_request(cfg, state_path=st, block_hash=HASH, boundary=900,
                                    king="K1", contexts=[4096, 65536], env=ENV)
    assert X.check_adaptive_request(spec) is spec
    assert SALT not in json.dumps(spec) and SALT not in json.dumps(info)
    sets = [t["set"] for t in spec["transforms"]]
    assert sets.count("main") == 2 and sets.count("held_back") == 2 and info["surprise"]
    assert spec["registry_sha256"] == R.load_private(cfg.aug_private_dir).sha256
    assert spec["n_per"] == 10 and spec["max_history"] == A.AUG_MAX_HISTORY
    pool = LC.read_pool(LC.pool_path(st), "lane_d")
    assert sorted(pool["transforms"]) == ["borrow", "flip", "offset", "scale_noise", "trend"]
    assert "boom" not in pool["transforms"]                        # failed its entry test
    assert pool["kings"]["K1"]["surprise"]["status"] == "sent"      # recorded before sending
    assert [x["name"] for x in spec["honest"]] == [H.TIMESTRAL]       # the host panel's pins
    assert spec["honest"][0]["weights_sha256"] == H.BUILTIN[H.TIMESTRAL].weights_sha256
    assert info["honest"] == [H.panel_id(H.BUILTIN[H.TIMESTRAL])]
    again, info2 = X.adaptive_request(cfg, state_path=st, block_hash=HASH, boundary=900,
                                      king="K1", contexts=[4096, 65536], env=ENV)
    # deterministic, and the king's surprise is never sent twice
    assert again["transforms"] == [t for t in spec["transforms"] if t["set"] == "main"]
    assert not info2["surprise"]
    other, _ = X.adaptive_request(cfg, state_path=st, block_hash=HASH, boundary=900,
                                  king="K1", contexts=[4096], env={R.SALT_ENV: "cd" * 32})
    assert [t["seed"] for t in other["transforms"]] != [t["seed"] for t in again["transforms"]]


def test_an_empty_main_asks_nothing_and_says_why(tmp_path):
    cfg = _cfg(tmp_path)
    st = tmp_path / "lane_d_state.json"
    X.adaptive_request(cfg, state_path=st, block_hash=HASH, boundary=1, king=None,
                       contexts=[4096], env=ENV)
    pool = LC.read_pool(LC.pool_path(st), "lane_d")
    for t in pool["transforms"].values():
        if t["status"] == "main":
            t["status"] = "retired"
    LC.save_pool(LC.pool_path(st), pool)
    spec, info = X.adaptive_request(cfg, state_path=st, block_hash=HASH, boundary=2, king="K1",
                                    contexts=[4096], env=ENV)
    assert spec is None and info["reason"] == "main_empty" and "main_empty" in info["error"]
    pool = LC.read_pool(LC.pool_path(st), "lane_d")
    assert "K1" not in pool["kings"]                       # no surprise spent on nothing


def test_no_salt_or_a_bad_dir_asks_nothing(tmp_path, caplog):
    cfg = _cfg(tmp_path)
    st = tmp_path / "s.json"
    spec, info = X.adaptive_request(cfg, state_path=st, block_hash=HASH, boundary=1, king="K",
                                    contexts=[4096], env={})
    assert spec is None and "SaltError" in info["error"]
    bad = dataclasses.replace(cfg, aug_private_dir=str(tmp_path / "missing"))
    assert X.adaptive_request(bad, state_path=st, block_hash=HASH, boundary=1, king="K",
                              contexts=[4096], env=ENV)[0] is None
    assert not LC.pool_path(st).exists()


@pytest.mark.parametrize("bad", [{"schema": "x"}, {"tag": "x"}, {"windows": 0},
                                 {"n_per": "3"}, {"transforms": []},
                                 {"transforms": [{"name": "a", "set": "main", "seed": "z"}]},
                                 {"transforms": [{"name": "Bad", "set": "main",
                                                  "seed": "a" * 64}]},
                                 {"transforms": [{"name": "aa", "set": "live",
                                                  "seed": "a" * 64}]},
                                 {"seed": "x"}, {"private_dir": "rel"}])
def test_the_eval_host_refuses_a_bad_spec(tmp_path, bad):
    cfg = _cfg(tmp_path)
    spec, _ = X.adaptive_request(cfg, state_path=tmp_path / "s.json", block_hash=HASH,
                                 boundary=1, king=None, contexts=[4096], env=ENV)
    with pytest.raises(ValueError):
        X.check_adaptive_request({**spec, **bad})
    with pytest.raises(ValueError):
        A.check_aug_request(spec)                                  # never a 12-26 spec


# ── the eval host's copies ───────────────────────────────────────────────────


def _parents(k=60, n=500, h=48):
    out = []
    for i in range(k):
        rng = np.random.default_rng(i)
        C = 2 if i % 5 == 0 else 1
        t = np.arange(n + h, dtype=np.float64)
        y = 20 + 3 * np.sin(2 * np.pi * t / 24)[None, :] + rng.normal(0, .5, (C, n + h))
        out.append({"window_id": f"gift:ds{i % 3}/{i}", "series_id": f"s{i}",
                    "source": "gift", "family": f"ds{i % 3}", "freq": "H",
                    "seasonal_period": 24, "history": y[:, :n] if C > 1 else y[0, :n],
                    "target": y[:, n:] if C > 1 else y[0, n:]})
    return out


def _fc(cut, hz):
    return np.stack([np.repeat(np.full((hz, 1), float(np.atleast_2d(w["history"])[0, -1])), 9,
                               axis=1) + np.linspace(-1, 1, 9)[None, :] for w in cut])


def test_the_host_builds_the_copies_once_and_refuses_another_registry(tmp_path):
    from cascade.eval.lane_d_public_cut import CutCache

    cfg = _cfg(tmp_path)
    spec, _ = X.adaptive_request(cfg, state_path=tmp_path / "s.json", block_hash=HASH,
                                 boundary=1, king="K", contexts=[4096], env=ENV)
    uni = [p for p in _parents() if np.ndim(p["history"]) == 1]
    cache = CutCache(tmp_path / "cut", budget_bytes=2**30, min_free_bytes=0)
    calls = []

    def parents():
        calls.append(1)
        return uni

    one = X.adaptive_scores_entry(_fc, parents_of=parents, spec=spec, block_hash=HASH,
                                  key="k" * 64, context=256, cut_cache=cache)
    two = X.adaptive_scores_entry(_fc, parents_of=parents, spec=spec, block_hash=HASH,
                                  key="k" * 64, context=256, cut_cache=cache)
    assert calls == [1] and one["ok"] and two["info"]["cached"]
    names = {t["name"]: t["set"] for t in spec["transforms"]}
    assert set(one["info"]["transforms"]) == set(names)
    assert all(r["aug_set"] == names[r["aug_family"]] for r in one["rows"])
    assert all(r["crps"] is not None for r in one["rows"])
    assert len({r["parent"] for r in one["rows"]}) == len(one["rows"])
    (Path(cfg.aug_private_dir) / "toys.py").write_text(
        (Path(cfg.aug_private_dir) / "toys.py").read_text() + "\n# host differs\n")
    with pytest.raises(RuntimeError, match="aug_registry_mismatch"):
        X.build_adaptive_windows(uni, spec)


def test_serve_aug_routes_an_adaptive_spec_and_refuses_without_the_cut(tmp_path):
    from cascade.eval.lane_d_forecasts import serve_aug
    from cascade.eval.lane_d_public_cut import CutCache

    cfg = _cfg(tmp_path)
    spec, _ = X.adaptive_request(cfg, state_path=tmp_path / "s.json", block_hash=HASH,
                                 boundary=1, king="K", contexts=[4096], env=ENV)
    meta = {"schema": A.AUG_COMMAND_SCHEMA, "digest": "d" * 64, "context": 4096,
            "horizon": 64, "contexts": [4096], "max_channels": 4, "block_hash": HASH,
            "draws": [{"source": "rmisc", "windows": []}], "pinned": {}, "grant": None,
            "aug": spec}
    got = serve_aug(json.dumps(meta).encode(), cache_dir=tmp_path / "ckpt", budget_bytes=2**30,
                    device="cpu",
                    cut_cache=CutCache(tmp_path / "cut", budget_bytes=2**30, min_free_bytes=0))
    assert got["schema"] == A.AUG_REPLY_SCHEMA and got["ok"] is False
    assert "aug_no_cut" in got["detail"]
    with pytest.raises(ValueError):
        serve_aug(json.dumps({**meta, "aug": {**spec, "seed": "x"}}).encode(),
                  cache_dir=tmp_path / "ckpt", budget_bytes=2**30, device="cpu")


# ── the box's settlement step ───────────────────────────────────────────────


KING, HOUSE, CHAL = "k" * 64, "h" * 64, "c" * 64


def _pub(n=120):
    ids = [f"gift:ds/{i}" for i in range(n)]
    return {"_pos": {w: i for i, w in enumerate(ids)}, "windows": [
        {"window_id": w, "source": "gift", "family": "ds"} for w in ids]}, ids


HONEST = H.panel_id(H.BUILTIN[H.TIMESTRAL])


def _replies(ids, spec_ts, factor, *, base):
    """Each digest's adaptive rows: copies of the parents, ``crps = base x
    factor[(digest, transform)]``. The honest panel model's reply carries its
    own parents' scores."""
    out = {}
    for dg in (KING, HOUSE, CHAL, HONEST):
        rows = []
        for j, t in enumerate(spec_ts):
            for w in ids[j * 20:(j + 1) * 20]:
                f = factor.get((dg, t["name"]), 1.0)
                c = base[dg] * f
                rows.append({"window_id": f"augx|{w}|{t['name']}", "parent": w,
                             "source": "gift", "family": "ds", "aug_family": t["name"],
                             "aug_set": t["set"], "crps": c, "mase": c})
        out[dg] = {"ok": True, "rows": rows, "windows": len(rows)}
        if dg == HONEST:
            out[dg]["parents"] = [{"window_id": w, "crps": base[dg], "mase": base[dg]}
                                  for w in ids]
    return out


def _settle(tmp_path, cfg, factor, king=KING, boundary=900, block_hash=HASH):
    st = tmp_path / "lane_d_state.json"
    spec, info = X.adaptive_request(cfg, state_path=st, block_hash=block_hash,
                                    boundary=boundary, king=king, contexts=[4096], env=ENV)
    pub, ids = _pub()
    base = {KING: 0.40, HOUSE: 0.50, CHAL: 0.45, HONEST: 0.46}
    arr = {dg: (np.full(len(ids), b), np.full(len(ids), b)) for dg, b in base.items()
           if dg != HONEST}                       # the panel model has no public-half scores
    ps = {"aug_adaptive": {"spec": spec, "replies": _replies(ids, spec["transforms"], factor,
                                                             base=base),
                           "errors": {}, "info": info}}
    rec = X.settlement_adaptive(cfg=cfg, boundary=boundary, block_hash=block_hash,
                                judged={"rows": []}, pub=pub, pub_of=lambda dg: arr.get(dg),
                                public_scores=ps, king_d=king, house=HOUSE, state_path=st,
                                env=ENV, now=1000)
    return rec, spec, st


def test_a_new_king_gets_one_surprise_check_and_honest_kings_score_no_gaming(tmp_path):
    cfg = _cfg(tmp_path)
    rec, spec, st = _settle(tmp_path, cfg, {})
    assert rec["surprise"]["status"] == "judged" and abs(rec["surprise"]["gaming"]) < 1e-9
    assert rec["surprise"]["honest_gap"] == pytest.approx(0.0)
    held = [t["name"] for t in spec["transforms"] if t["set"] == "held_back"]
    pool = LC.read_pool(LC.pool_path(st), "lane_d")
    # 5 admitted, draw 2, held 2: reserve 1 < 2, so the used set is KEPT for the next king
    assert all(pool["transforms"][n]["status"] == "held_back" for n in held)
    assert any(e.get("alert") == "reserve_short" for e in rec["events"])
    assert pool["kings"][KING]["surprise"]["held"] == sorted(held)
    assert pool["kings"][KING]["surprise"]["status"] == "judged"
    # the honest panel model is its own role, paired with its own parents
    assert rec["models"][HONEST]["role"] == "honest"
    assert set(rec["honest"]) == {t["name"] for t in spec["transforms"]}
    assert all(v[H.TIMESTRAL]["retention"] == pytest.approx(1.0) for v in rec["honest"].values())
    kv = rec["king_vs_ref"]
    assert all(v["retention"] == pytest.approx(1.0) for v in kv.values())
    assert rec["models"][HOUSE]["role"] == "house"
    assert all(s["move"] == pytest.approx(0.0) for s in rec["models"][HOUSE]["transforms"]
               .values())
    out = json.loads((X.record_dir(st) / "900.json").read_text())
    assert out["table"] and "seed" not in json.dumps(out["spec"]) and SALT not in json.dumps(out)
    # the next settlement: no surprise for the same king
    spec2, info2 = X.adaptive_request(cfg, state_path=st, block_hash="0x" + "44" * 32,
                                      boundary=1800, king=KING, contexts=[4096], env=ENV)
    assert not info2["surprise"] and all(t["set"] == "main" for t in spec2["transforms"])


def test_a_king_tuned_to_the_live_set_shows_a_gaming_score_and_an_alert(tmp_path, caplog):
    cfg = _cfg(tmp_path)
    spec, _ = X.adaptive_request(cfg, state_path=tmp_path / "probe.json", block_hash=HASH,
                                 boundary=900, king=KING, contexts=[4096], env=ENV)
    held = [t["name"] for t in spec["transforms"] if t["set"] == "held_back"]
    # the king keeps its edge on the live (main) copies, loses it on the surprise set
    factor = {(KING, n): 1.5 for n in held}
    with caplog.at_level("WARNING", logger="cascade.validator.lane_d_aug_adaptive"):
        rec, _, st = _settle(tmp_path, cfg, factor)
    assert rec["surprise"]["gaming"] > 0.1
    assert any("lane_d_aug_adaptive_alert" in r.getMessage() and "gaming" in r.getMessage()
               for r in caplog.records)


def test_a_transform_that_breaks_the_outside_model_is_retired_after_k_settlements(tmp_path):
    cfg = _cfg(tmp_path, aug_heldback_size=0, aug_adaptive_draw=5)
    spec, _ = X.adaptive_request(cfg, state_path=tmp_path / "probe.json", block_hash=HASH,
                                 boundary=900, king=KING, contexts=[4096], env=ENV)
    bad = spec["transforms"][0]["name"]
    factor = {(HONEST, bad): 1.4}                 # Timestral falls below the house on it
    for i in range(2):
        rec, _, st = _settle(tmp_path, cfg, factor, boundary=900 * (i + 1))
        assert rec["flags"] == []
        assert rec["honest"][bad][H.TIMESTRAL]["retention"] < 0
    rec, _, st = _settle(tmp_path, cfg, factor, boundary=2700)
    assert [(f["transform"], f["kind"]) for f in rec["flags"]] == [(bad, "broken")]
    pool = LC.read_pool(LC.pool_path(st), "lane_d")
    assert pool["transforms"][bad]["status"] == "retired"
    assert any(e.get("alert") == "retired" for e in rec["events"])


def test_a_transform_that_only_moves_the_house_or_the_king_is_never_broken(tmp_path):
    """#1150's rule (the house's mean-CRPS move) retired every transform by
    settlement 3 on the 12-28 replay."""
    cfg = _cfg(tmp_path, aug_heldback_size=0, aug_adaptive_draw=5)
    factor = {(dg, n): 1.8 for dg in (HOUSE, KING, CHAL)
              for n in ("borrow", "flip", "offset", "scale_noise", "trend")}
    for i in range(6):
        rec, _, st = _settle(tmp_path, cfg, factor, boundary=900 * (i + 1))
        assert rec["flags"] == [] and not rec.get("honest_error")
    pool = LC.read_pool(LC.pool_path(st), "lane_d")
    assert not LC.names(pool, "retired")


def test_without_the_honest_panel_nothing_is_ever_broken(tmp_path):
    cfg = _cfg(tmp_path, aug_heldback_size=0, aug_adaptive_draw=5)
    st = tmp_path / "lane_d_state.json"
    pub, ids = _pub()
    for i in range(4):
        spec, info = X.adaptive_request(cfg, state_path=st, block_hash=HASH, boundary=900 * i,
                                        king=KING, contexts=[4096], env=ENV)
        rep = _replies(ids, spec["transforms"], {}, base={KING: .4, HOUSE: .5, CHAL: .45,
                                                          HONEST: .46})
        rep.pop(HONEST)
        arr = {dg: (np.full(len(ids), b), np.full(len(ids), b))
               for dg, b in {KING: .4, HOUSE: .5, CHAL: .45}.items()}
        rec = X.settlement_adaptive(cfg=cfg, boundary=900 * i, block_hash=HASH, judged={},
                                    pub=pub, pub_of=lambda dg, arr=arr: arr.get(dg),
                                    public_scores={"aug_adaptive": {
                                        "spec": spec, "replies": rep, "errors": {
                                            HONEST: "forecast_failed: honest_unavailable"},
                                        "info": info}},
                                    king_d=KING, house=HOUSE, state_path=st, env=ENV)
        assert rec["honest"] == {} and rec["honest_error"] and rec["flags"] == []


def test_the_eval_host_scores_an_honest_model_with_its_parents(tmp_path):
    from cascade.eval.lane_d_forecasts import serve_aug

    cfg = _cfg(tmp_path)
    spec, _ = X.adaptive_request(cfg, state_path=tmp_path / "s.json", block_hash=HASH,
                                 boundary=1, king=None, contexts=[4096], env=ENV)
    uni = [p for p in _parents() if np.ndim(p["history"]) == 1]
    calls = []

    def fake(rows, hz):
        calls.append(len(rows))
        return np.stack([np.repeat(np.full((hz, 1), float(r[-1])), 9, axis=1)
                         + np.linspace(-1, 1, 9)[None, :] for r in rows])

    fc = X.honest_forecaster(H.BUILTIN[H.TIMESTRAL], device="cpu", forecast=fake)
    body = X.adaptive_scores_entry(fc, parents_of=lambda: uni, spec=spec, block_hash=HASH,
                                   key="k" * 64, context=256, score_parents=True)
    assert body["ok"] and len(body["parents"]) == len({r["parent"] for r in body["rows"]})
    assert {p["window_id"] for p in body["parents"]} == {r["parent"] for r in body["rows"]}
    paired = X.honest_per_transform(body)
    assert sum(len(v) for v in paired.values()) == len(body["rows"])
    with pytest.raises(RuntimeError, match="honest_unavailable"):
        X.honest_forecaster(H.BUILTIN[H.CHRONOS_3], device="cpu", forecast=fake)
    toto = H.resolve(["chronos-3", {"name": "toto2-x", "repo": "Org/toto2-x",
                                    "revision": "ab" * 20, "weights_sha256": "cd" * 32,
                                    "runs_on": "lane_d_eval_host", "arch": "toto2"}])[1]
    with pytest.raises(RuntimeError, match="no lane D eval host runner"):
        X.honest_forecaster(toto, device="cpu")
    # serve_aug: an honest digest on a 12-26 (non-adaptive) spec is refused, never forecast
    meta = {"schema": A.AUG_COMMAND_SCHEMA, "digest": HONEST, "context": 4096, "horizon": 64,
            "contexts": [4096], "max_channels": 4, "block_hash": HASH,
            "draws": [{"source": "rmisc", "windows": []}], "pinned": {}, "grant": None,
            "aug": A.aug_request(dataclasses.replace(cfg, aug_guard_mode="shadow"),
                                 contexts=[4096])}
    got = serve_aug(json.dumps(meta).encode(), cache_dir=tmp_path / "ckpt", budget_bytes=2**30,
                    device="cpu", honest_forecast=fake)
    assert got["ok"] is False and "honest_unavailable" in got["detail"]


def test_off_or_missing_inputs_never_raise(tmp_path):
    from cascade.shared.config.lane_d import parse_lane_d

    off = parse_lane_d({"public_weight": 0.8})
    assert X.settlement_adaptive(cfg=off, boundary=1, block_hash=HASH, judged={}, pub=None,
                                 pub_of=lambda d: None, public_scores=None, king_d=KING,
                                 house=HOUSE, state_path=tmp_path / "s.json") is None
    cfg = _cfg(tmp_path)
    rec = X.settlement_adaptive(cfg=cfg, boundary=1, block_hash=HASH, judged={}, pub=None,
                                pub_of=lambda d: None, public_scores={}, king_d=KING,
                                house=HOUSE, state_path=tmp_path / "s.json")
    assert rec["error"]
    (tmp_path / "s_aug_pool.json").write_text("garbage")
    pub, _ids = _pub()
    rec = X.settlement_adaptive(cfg=cfg, boundary=2, block_hash=HASH, judged={}, pub=pub,
                                pub_of=lambda d: None, public_scores={}, king_d=KING,
                                house=HOUSE, state_path=tmp_path / "s.json")
    assert rec["error"].startswith("pool:")
    assert (tmp_path / "s_aug_pool.json").read_text() == "garbage"


def test_the_box_asks_the_adaptive_half_after_the_aug_half():
    """``_public``'s tail: the adaptive spec rides ``_aug_half`` (shadow; an
    eval host failure is that digest's error)."""
    from cascade.validator.lane_d_inputs import LaneDInputsSource

    class Host:
        def __init__(self):
            self.specs = []

        def aug_scores(self, dg, **kw):
            self.specs.append(kw["aug"]["schema"])
            return {"schema": A.AUG_REPLY_SCHEMA, "ok": True, "rows": [], "windows": 0}

    src = LaneDInputsSource.__new__(LaneDInputsSource)
    src._eval_host = Host()
    rec = src._aug_half({"schema": X.AUGX_REQUEST_SCHEMA}, ["a"], {"a": 4096}, horizon=64,
                        draws=[], block_hash=HASH, cap=4, keep={})
    assert rec["replies"]["a"]["ok"] and src._eval_host.specs == [X.AUGX_REQUEST_SCHEMA]


def test_the_panel_knob_parses_round_trips_and_picks_the_host_models(tmp_path):
    from cascade.shared.config.lane_d import parse_lane_d
    from cascade.shared.config.loader import load_chain_config
    from cascade.validator.lane_d import lane_d_config_from_record, lane_d_config_record

    toto = {"name": "toto2-x", "repo": "Org/toto2-x", "revision": "ab" * 20,
            "weights_sha256": "cd" * 32, "runs_on": "lane_d_eval_host", "arch": "toto2",
            "context": 2048}
    raw = tomllib.loads((REPO / "chain.toml").read_text(encoding="utf-8"))
    raw.setdefault("lane_d", {})["aug_honest_panel"] = ["chronos-3", "timestral-209m", toto]
    ld = load_chain_config(raw=raw).lane_d
    assert [m.name for m in ld.aug_honest_panel] == ["chronos-3", "timestral-209m", "toto2-x"]
    assert ld.aug_honest_panel[2].context == 2048
    assert [m.name for m in X.host_panel(ld)] == ["timestral-209m", "toto2-x"]
    assert len(X.honest_digests(ld)) == 2
    off = parse_lane_d({"public_weight": 0.8})
    assert off.aug_honest_panel == H.DEFAULT_PANEL
    # judge-skipped: the judge request never carries the panel
    assert lane_d_config_record(off) == lane_d_config_record(
        dataclasses.replace(off, aug_honest_panel=ld.aug_honest_panel))
    assert lane_d_config_from_record(lane_d_config_record(off)) == off
    for bad in (["chronos-3"], "chronos-3", ["chronos-3", {**toto, "revision": "main"}]):
        with pytest.raises(ValueError, match="aug_honest_panel"):
            parse_lane_d({"public_weight": 0.8, "aug_honest_panel": bad})
    # the eval host refuses a spec whose panel pin is malformed
    cfg = _cfg(tmp_path)
    spec, _ = X.adaptive_request(cfg, state_path=tmp_path / "s.json", block_hash=HASH,
                                 boundary=1, king=None, contexts=[4096], env=ENV)
    with pytest.raises(ValueError):
        X.check_adaptive_request({**spec, "honest": [{"name": "x"}]})
