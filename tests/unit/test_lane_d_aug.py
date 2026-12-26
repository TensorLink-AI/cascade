"""Lane D augmentation guard (owner 2026-12-26, "add the augment test to lane D
as well"; cascade/validator/lane_d_aug.py, lane_d_aug_guard.py).

Torch-free: synthetic windows, a fake forecaster, the index-only public half
of tests/accept/w7a and the band pool fixtures of tests/accept/w_hz."""

from __future__ import annotations

import dataclasses
import json
import tomllib
from pathlib import Path

import numpy as np
import pytest

from cascade.validator import lane_d_aug as A
from cascade.validator import lane_d_aug_guard as G

REPO = Path(__file__).resolve().parents[2]
HASH_1 = "0x" + "11" * 32
HASH_2 = "0x" + "22" * 32


# ── config: the knob, its loader parse and the round trip ───────────────────


def test_the_code_default_is_off_and_asks_nothing():
    from cascade.shared.config.lane_d import LaneDConfig, parse_lane_d

    assert LaneDConfig().aug_guard_mode == "off"
    cfg = parse_lane_d({"public_weight": 0.8})
    assert cfg.aug_guard_mode == "off" and not A.aug_on(cfg)
    assert A.aug_request(cfg, pin={"snapshot": "s", "sha256": "0" * 64},
                         boundary_ts=2_000_000_000, contexts=[4096]) is None


@pytest.mark.parametrize("mode", ["off", "shadow", "enforce"])
def test_the_chain_loader_parses_every_mode_and_round_trips(mode):
    """The deployed chain.toml arms it: a TOML [lane_d] table through the real
    loader lands every aug_* key on the config."""
    from cascade.shared.config.loader import load_chain_config

    raw = tomllib.loads((REPO / "chain.toml").read_text(encoding="utf-8"))
    raw.setdefault("lane_d", {}).update(
        {"aug_guard_mode": mode, "aug_windows": 800, "aug_families": ["tirex", "mix_live"],
         "aug_credit_div": 0.9, "aug_min_windows": 200})
    ld = load_chain_config(raw=raw).lane_d
    assert (ld.aug_guard_mode, ld.aug_windows, ld.aug_families, ld.aug_credit_div,
            ld.aug_min_windows) == (mode, 800, ("tirex", "mix_live"), 0.9, 200)


@pytest.mark.parametrize("bad", [{"aug_guard_mode": "on"}, {"aug_families": ["mvmix"]},
                                 {"aug_families": []}, {"aug_credit_div": 0.0},
                                 {"aug_credit_div": 1.5}, {"aug_windows": 0},
                                 {"aug_min_windows": 2000, "aug_windows": 1000},
                                 {"aug_families": ["tirex", "tirex"]}])
def test_bad_aug_keys_are_refused(bad):
    from cascade.shared.config.lane_d import parse_lane_d

    with pytest.raises(ValueError, match="aug_"):
        parse_lane_d(bad)


def test_the_aug_keys_stay_out_of_the_judge_request():
    """The eval host's judge request (and so its bytes) is the same in every
    mode: the aug knobs are box-side only."""
    from cascade.shared.config.lane_d import parse_lane_d
    from cascade.validator.lane_d import lane_d_config_from_record, lane_d_config_record

    off = parse_lane_d({"public_weight": 0.8})
    on = dataclasses.replace(off, aug_guard_mode="shadow", aug_windows=50)
    assert lane_d_config_record(off) == lane_d_config_record(on)
    assert not any(k.startswith("aug_") for k in lane_d_config_record(on))
    assert lane_d_config_from_record(lane_d_config_record(on)) == off


def test_the_aug_spec_bounds_freshness_by_the_judging_delay():
    from cascade.shared.config.lane_d import parse_lane_d

    cfg = parse_lane_d({"public_weight": 0.8, "aug_guard_mode": "shadow",
                        "eval_delay_hours": 24.0, "forward_margin_hours": 1.0})
    spec = A.aug_request(cfg, pin={"snapshot": "snap-1", "sha256": "a" * 64},
                         boundary_ts=1_000_000, contexts=[4096, 65536])
    assert spec["fresh_after_ts"] == 1_000_000 - 24 * 3600 + 3600
    assert spec["max_history"] == A.AUG_MAX_HISTORY
    assert A.check_aug_request(spec) is spec
    with pytest.raises(ValueError):
        A.check_aug_request({**spec, "pin": {"snapshot": "../x", "sha256": "a" * 64}})


# ── the aug windows ──────────────────────────────────────────────────────────


def _series(i: int, n: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1000 + i)
    t = np.arange(n + h, dtype=np.float64)
    y = 10.0 + 3.0 * np.sin(2 * np.pi * t / 24.0) + rng.normal(0, 0.3, n + h)
    return y[:n], y[n:]


def _parents(k: int = 40, n: int = 600, h: int = 64) -> list[dict]:
    out = []
    for i in range(k):
        hist, tgt = _series(i, n, h)
        src = "gift_eval_pretrain" if i % 3 else "rmisc"
        out.append({"window_id": f"{src}:s{i}:c{n}", "source": src, "family": f"fam{i % 4}",
                    "freq": "H", "seasonal_period": 24, "history": hist, "target": tgt})
    return out


def _partners(k: int = 10, n: int = 800, h: int = 128) -> list[dict]:
    out = []
    for i in range(k):
        hist, tgt = _series(500 + i, n, h)
        out.append({"window_id": f"live:p{i}", "history": hist * (1 + i), "target": tgt * (1 + i)})
    return out


def _build(block_hash: str, parents=None, partners=None, n: int = 30, **kw) -> list[dict]:
    return A.build_aug_windows(_parents() if parents is None else parents,
                               _partners() if partners is None else partners,
                               block_hash=block_hash, n=n,
                               families=list(kw.get("families", A.FAMILIES)),
                               max_history=kw.get("max_history", 4096))


def _same(a: list[dict], b: list[dict]) -> bool:
    return [w["window_id"] for w in a] == [w["window_id"] for w in b] and all(
        np.array_equal(x["history"], y["history"], equal_nan=True)
        and np.array_equal(x["target"], y["target"], equal_nan=True) for x, y in zip(a, b, strict=True))


def test_the_same_block_hash_gives_the_same_aug_windows():
    a, b = _build(HASH_1), _build(HASH_1)
    assert len(a) == 30 and _same(a, b)


def test_a_different_block_hash_gives_different_aug_windows():
    a, b = _build(HASH_1), _build(HASH_2)
    assert not _same(a, b)
    # even a parent both settlements copy gets a different copy
    pa = {w["parent"]: w for w in a}
    common = [w for w in b if w["parent"] in pa]
    assert common, "the two draws share no parent (raise n)"
    assert all(not np.allclose(w["target"], pa[w["parent"]]["target"]) for w in common)


def test_every_copy_is_changed_scorable_and_mixed_when_partners_exist():
    wins = _build(HASH_1, n=40)
    by_id = {p["window_id"]: p for p in _parents()}
    for w in wins:
        assert w["window_id"] == f"aug|{w['parent']}|{w['aug_family']}"
        assert "mix_live" in w["aug_family"].split("+")
        assert w["target"].shape == by_id[w["parent"]]["target"].shape
        assert np.isfinite(w["target"]).any()
        assert not np.allclose(w["target"], by_id[w["parent"]]["target"])
    assert {f for w in wins for f in w["aug_family"].split("+")} == set(A.FAMILIES)


def test_without_partners_no_copy_is_mixed():
    wins = _build(HASH_1, partners=[])
    assert wins and all("mix_live" not in w["aug_family"] for w in wins)


def test_a_partner_shorter_than_the_target_is_never_used():
    short = [{**p, "target": p["target"][:32]} for p in _partners()]
    wins = _build(HASH_1, partners=short)
    assert wins and all("mix_live" not in w["aug_family"] for w in wins)


def test_the_aug_history_never_reads_the_parent_target():
    """Every level comes from the history: one draw of a copy gives the same
    history whatever the parent's target holds (no target leaks into the
    model input; only whether a draw is scorable can depend on it)."""
    parts = _partners()
    n_ok = 0
    for i, p in enumerate(_parents()):
        other = {**p, "target": p["target"] * 1.5 + 3.0}
        for fams in (["mix_live"], ["tirex"], ["spikes"], ["spikes", "mix_live", "tirex"]):
            got = [A.transform(fams, w, 64, np.random.default_rng(i), parts, 4096)
                   for w in (p, other)]
            if got[0] is None or got[1] is None:
                continue
            n_ok += 1
            assert np.array_equal(got[0][0], got[1][0], equal_nan=True)
            assert not np.allclose(got[0][1], got[1][1])
    assert n_ok > 100


def test_the_partners_always_hold_at_least_half_the_mix():
    rng = np.random.default_rng(5)
    for _ in range(2000):
        k = int(rng.integers(1, 3))
        lam, ws = A.mix_weights(k, rng)
        assert 0.2 <= lam < 0.5 and len(ws) == k
        assert sum(ws) >= 0.5 - 1e-12 and abs(lam + sum(ws) - 1.0) < 1e-12


def test_the_tirex_envelope_has_three_knots_inside_the_target():
    rng = np.random.default_rng(9)
    for _ in range(500):
        N, L = 700, 600
        pos, vals = A.envelope_knots(N, L, rng)
        assert int(((pos >= L) & (pos <= N - 1)).sum()) >= A.ENV_TARGET_KNOTS
        assert np.all(np.diff(pos) >= 0) and np.all((vals >= 0.4) & (vals <= 1.6))
        # continuous: no two settlements share a knot position by construction
        assert len(set(np.round(pos[2:], 9))) == pos.size - 2


def test_the_history_is_cut_to_max_history():
    wins = _build(HASH_1, max_history=128)
    assert wins and all(np.shape(w["history"])[-1] <= 128 for w in wins)


def test_a_multichannel_parent_keeps_its_shape():
    p = _parents(1)[0]
    mv = {**p, "window_id": "rmisc:mv:1", "history": np.stack([p["history"], p["history"] * 2]),
          "target": np.stack([p["target"], p["target"] * 2])}
    wins = _build(HASH_1, parents=[mv], n=1)
    assert len(wins) == 1 and wins[0]["history"].shape[0] == 2
    assert wins[0]["target"].shape == (2, 64)


def test_fresh_partners_keep_only_targets_after_the_bound(tmp_path):
    from cascade.validator.lane_d import load_pool
    from tests.accept.w_hz.helpers import HOUR, MINUTE, band_series, feeds_for, write_band_pool

    bound = 1_790_000_000
    old = [band_series(f"old-{i}", "src0", freq="min", step=MINUTE, region=736,
                       start=bound - 20 * HOUR + i, bound=bound) for i in range(3)]
    new = [band_series(f"new-{i}", "src1", freq="min", step=MINUTE, region=736,
                       start=bound + HOUR + i, bound=bound) for i in range(3)]
    d = write_band_pool(tmp_path / "pool", old + new, feeds=feeds_for(old + new),
                        snapshot="snap-x")
    pool = {"horizon": 64, "bands": ["short", "medium", "long"], "max_horizon": 2048,
            "band_slots": 1}
    sha = load_pool(d, 64, ("short", "medium", "long"))["sha256"]
    spec = {"pin": {"snapshot": "snap-x", "sha256": sha}, "pool": pool,
            "fresh_after_ts": bound, "max_history": 4096}
    got, info = A.fresh_partners(d, spec)
    assert got and all(w["window_id"].startswith("new-") for w in got)
    assert info["partners"] == len(got) and info["sha256"] == sha
    with pytest.raises(ValueError, match="pinned"):
        A.fresh_partners(d, {**spec, "pin": {"snapshot": "snap-x", "sha256": "0" * 64}})


def test_the_eval_host_builds_once_and_scores_each_digest(tmp_path):
    """aug_scores_entry with a fake forecaster: the copies are cut once into
    the cut cache and reused (the parents are not read again)."""
    from cascade.eval.lane_d_public_cut import CutCache

    cache = CutCache(tmp_path / "cut", budget_bytes=2**30, min_free_bytes=0)
    spec = {"windows": 12, "families": list(A.FAMILIES), "max_history": 512,
            "pin": {"snapshot": "s", "sha256": "0" * 64}}
    calls = []

    def parents():
        calls.append(1)
        return _parents()

    def fc(cut, hz):
        # a centred forecast of each history's last value, (h, 9) per window
        return np.stack([np.repeat(np.full((hz, 1), float(np.asarray(w["history"])[-1])), 9,
                                   axis=1) + np.linspace(-1, 1, 9)[None, :] for w in cut])

    one = A.aug_scores_entry(fc, parents_of=parents, spec=spec, block_hash=HASH_1, key="k" * 64,
                             context=256, cut_cache=cache, pool_root=None)
    two = A.aug_scores_entry(fc, parents_of=parents, spec=spec, block_hash=HASH_1, key="k" * 64,
                             context=256, cut_cache=cache, pool_root=None)
    assert calls == [1], "the second digest re-read the parents"
    assert one["ok"] and one["windows"] == 12 and two["info"]["cached"] is True
    assert [r["window_id"] for r in one["rows"]] == [r["window_id"] for r in two["rows"]]
    assert all(r["crps"] is not None and r["crps"] >= 0 for r in one["rows"])
    assert json.loads(json.dumps(one)) == one


# ── the statistic ────────────────────────────────────────────────────────────


def test_the_check_lcb_is_the_verdicts_own_bootstrap():
    """Without the aug part the joint bootstrap IS parts_maxt_lcbs for one
    member: the same draw, the same LCB, bit for bit."""
    from cascade.eval.bootstrap import parts_maxt_lcbs

    rng = np.random.default_rng(3)
    xl, xp = rng.normal(0.05, 0.2, 300), rng.normal(0.04, 0.2, 500)
    cl, cp = [f"s{i % 7}" for i in range(300)], [f"g|f{i % 11}" for i in range(500)]
    xa = rng.normal(0.04, 0.2, 120)
    ca = [f"g|f{i % 11}" for i in range(120)]
    want = parts_maxt_lcbs([([xl], cl, 0.2), ([xp], cp, 0.8)], alpha=0.05, B=2000, seed="s")
    got = G.joint_lcbs(xl, cl, xp, cp, xa, ca, w=0.8, div=0.85, alpha=0.05, B=2000, seed="s")
    assert got["lcb_check"] == want[0]


def test_an_honest_edge_is_credited_and_a_memorised_one_is_not():
    rng = np.random.default_rng(4)
    xl = rng.normal(0.06, 0.1, 400)
    cl = [f"s{i % 9}" for i in range(400)]
    xp = rng.normal(0.30, 0.1, 2000)
    cp = [f"g|f{i % 20}" for i in range(2000)]
    ca = [f"g|f{i % 20}" for i in range(500)]
    honest = G.joint_lcbs(xl, cl, xp, cp, rng.normal(0.28, 0.1, 500), ca, w=0.8, div=0.85,
                          alpha=0.05, B=2000, seed="h")
    memo = G.joint_lcbs(xl, cl, xp, cp, rng.normal(0.0, 0.1, 500), ca, w=0.8, div=0.85,
                        alpha=0.05, B=2000, seed="h")
    assert honest["lcb_aug"] == pytest.approx(honest["lcb_check"], abs=0.01)
    assert memo["lcb_aug"] < 0.03 < memo["lcb_check"]


# ── the settlement: shadow changes nothing signed, enforce folds ────────────


def _aug_record(public_scores: dict, factor: dict, *, fam: str = "affine+tirex") -> dict:
    """Every scored digest's aug rows: one copy per kept public window, its
    scores the parent's times ``factor[digest]`` (default 1)."""
    replies = {}
    for dg, per in public_scores["scores"].items():
        rows = []
        for src, lst in per.items():
            for r in lst:
                f = factor.get(dg, 1.0)
                rows.append({"window_id": f"aug|{r['window_id']}|{fam}",
                             "parent": r["window_id"], "source": src, "family": r["family"],
                             "aug_family": fam, "crps": r["crps"] * f, "mase": r["mase"] * f})
        replies[dg] = {"schema": A.AUG_REPLY_SCHEMA, "ok": True, "windows": len(rows),
                       "rows": rows, "seconds": {"build": 1.0, "forecast": 2.0},
                       "info": {"partners": 3}}
    return {"spec": {"schema": A.AUG_REQUEST_SCHEMA}, "replies": replies, "errors": {}}


def _settle(tmp, monkeypatch, mode: str, *, chal_aug: float | None, public: float = 0.85):
    from tests.accept.w7a import helpers as w7a
    from tests.accept.w7a import pub

    real = getattr(w7a.lane_d_cfg, "_real", w7a.lane_d_cfg)

    def cfg(**o):
        return real(**o, aug_guard_mode=mode, aug_min_windows=5, aug_windows=50)

    cfg._real = real
    monkeypatch.setattr(w7a, "lane_d_cfg", cfg)
    probe = pub.settle_pub(Path(tmp) / "probe", mirrors=False)
    chal = probe["chain"]["digests"][0]

    def hook(scores):
        if chal_aug is not None:
            scores["aug"] = _aug_record(scores, {chal: chal_aug})

    run = pub.settle_pub(Path(tmp) / "run", mirrors=False, quality={chal: public},
                         scores_hook=hook)
    return run, chal


def _unsigned(obj):
    """``obj`` without its signatures (sr25519 signing is randomised: two
    signings of the same bytes differ; the signed BODY is what must match)."""
    if isinstance(obj, dict):
        return {k: _unsigned(v) for k, v in obj.items() if k != "signature"}
    if isinstance(obj, list):
        return [_unsigned(v) for v in obj]
    return json.loads(json.dumps(obj, sort_keys=True, default=str))


@pytest.mark.parametrize("chal_aug", [1.0, 1.2 / 0.85])
def test_shadow_leaves_cleared_and_every_signed_field_bit_identical(tmp_path, monkeypatch,
                                                                    chal_aug):
    """The same settlement off and in shadow (with aug scores that would and
    would not hold): the signed report, the receipt, every verdict's
    ``cleared`` and the posterior state are identical; only the shadow
    record beside the state is new."""
    off, chal = _settle(tmp_path / "off", monkeypatch, "off", chal_aug=chal_aug)
    sh, _ = _settle(tmp_path / "shadow", monkeypatch, "shadow", chal_aug=chal_aug)
    a, b = off["s1"], sh["s1"]
    assert _unsigned(a.report) == _unsigned(b.report)
    assert _unsigned(a.receipt) == _unsigned(b.receipt)
    assert [v["cleared"] for v in a.report["verdicts"]] == \
        [v["cleared"] for v in b.report["verdicts"]]
    assert _unsigned(json.loads(off["state"].read_text())) == \
        _unsigned(json.loads(sh["state"].read_text()))
    assert not G.record_dir(off["state"]).exists()
    rec = json.loads((G.record_dir(sh["state"]) / f"{a.report['boundary']}.json").read_text())
    assert rec["mode"] == "shadow" and rec["members"][chal]["status"] == "judged"


def test_shadow_records_what_it_would_hold(tmp_path, monkeypatch):
    run, chal = _settle(tmp_path, monkeypatch, "shadow", chal_aug=1.2 / 0.85)
    rep = run["s1"].report
    v = next(v for v in rep["verdicts"] if v["digest"] == chal)
    rec = json.loads((G.record_dir(run["state"]) / f"{rep['boundary']}.json").read_text())
    m = rec["members"][chal]
    assert m["status"] == "judged" and m["cleared"] is v["cleared"] is True
    assert m["lcb_check"] == v["lcb"], "the check LCB is not the verdict's own"
    assert m["would_clear"] is False and m["would_hold"] is True
    assert rep["crowned"] == chal, "shadow changed the crown"
    fam = rec["models"][chal]["families"]
    assert fam["all"]["n"] > 0 and fam["tirex"]["retention_crps"] == pytest.approx(0.85 / 1.2)
    assert fam["all"]["edge_retention"] < 0.0
    king = rec["members"][chal]["king_digest"]
    assert rec["models"][king]["role"] in ("king_d", "house")
    assert rec["models"][king]["families"]["all"]["retention_crps"] == pytest.approx(1.0)


def test_an_honest_challenger_would_clear_in_shadow(tmp_path, monkeypatch):
    run, chal = _settle(tmp_path, monkeypatch, "shadow", chal_aug=1.0)
    rep = run["s1"].report
    rec = json.loads((G.record_dir(run["state"]) / f"{rep['boundary']}.json").read_text())
    m = rec["members"][chal]
    assert m["would_clear"] is True and m["would_hold"] is False
    assert m["edge_retention"] == pytest.approx(1.0, abs=1e-9)


def test_enforce_folds_a_held_clear_into_the_gate(tmp_path, monkeypatch):
    run, chal = _settle(tmp_path, monkeypatch, "enforce", chal_aug=1.2 / 0.85)
    rep = run["s1"].report
    v = next(v for v in rep["verdicts"] if v["digest"] == chal)
    assert v["cleared"] is True, "enforce must not touch the verdict"
    res = next(r for r in rep["gate"]["results"] if r["digest"] == chal)
    assert res["outcome"] == "gate_regression" and res["blocked_by"] == ["king_d"]
    assert rep["crowned"] is None


def test_enforce_holds_a_clear_it_cannot_judge(tmp_path, monkeypatch):
    run, chal = _settle(tmp_path, monkeypatch, "enforce", chal_aug=None)
    rep = run["s1"].report
    res = next(r for r in rep["gate"]["results"] if r["digest"] == chal)
    assert res["outcome"] == "bench_hold" and rep["crowned"] is None


def test_shadow_without_aug_scores_still_settles(tmp_path, monkeypatch):
    run, chal = _settle(tmp_path, monkeypatch, "shadow", chal_aug=None)
    rep = run["s1"].report
    assert rep["crowned"] == chal
    rec = json.loads((G.record_dir(run["state"]) / f"{rep['boundary']}.json").read_text())
    assert "no aug scores" in rec["error"]


def test_the_aug_command_refuses_without_the_public_cut_and_never_recuts(tmp_path):
    """serve_aug parses the request and, with no cut public windows cached,
    answers ok=false (a shadow refusal) instead of cutting the draws again."""
    from cascade.eval.lane_d_forecasts import serve_aug
    from cascade.eval.lane_d_public_cut import CutCache

    spec = {"schema": A.AUG_REQUEST_SCHEMA, "tag": A.AUG_TAG, "windows": 5,
            "families": ["tirex"], "pin": {"snapshot": "s", "sha256": "0" * 64},
            "fresh_after_ts": 0, "max_history": 512,
            "pool": {"horizon": 64, "bands": [], "max_horizon": 2048, "band_slots": 1}}
    meta = {"schema": A.AUG_COMMAND_SCHEMA, "digest": "d" * 64, "context": 4096,
            "horizon": 64, "contexts": [4096], "max_channels": 4, "block_hash": HASH_1,
            "draws": [{"source": "rmisc", "windows": []}], "pinned": {}, "grant": None,
            "aug": spec}
    got = serve_aug(json.dumps(meta).encode(), cache_dir=tmp_path / "ckpt",
                    budget_bytes=2**30, device="cpu",
                    cut_cache=CutCache(tmp_path / "cut", budget_bytes=2**30, min_free_bytes=0))
    assert got["schema"] == A.AUG_REPLY_SCHEMA and got["ok"] is False
    assert "aug_no_cut" in got["detail"]
    with pytest.raises(ValueError):
        serve_aug(json.dumps({**meta, "aug": {**spec, "families": ["mvmix"]}}).encode(),
                  cache_dir=tmp_path / "ckpt", budget_bytes=2**30, device="cpu")


def test_the_box_records_an_eval_host_failure_and_carries_on():
    """_aug_half: a host that raises or refuses is that digest's error, never
    an exception (the public half and the settlement go on)."""
    from cascade.validator.lane_d_inputs import LaneDInputsSource

    class Host:
        def aug_scores(self, dg, **kw):
            if dg == "a":
                raise RuntimeError("ssh died")
            if dg == "b":
                return {"schema": A.AUG_REPLY_SCHEMA, "ok": False, "code": "aug_failed",
                        "detail": "x"}
            return {"schema": A.AUG_REPLY_SCHEMA, "ok": True, "rows": [], "windows": 0}

    src = LaneDInputsSource.__new__(LaneDInputsSource)
    src._eval_host = Host()
    rec = src._aug_half({"schema": A.AUG_REQUEST_SCHEMA}, ["a", "b", "c"],
                        {"a": 4096, "b": 4096, "c": 4096}, horizon=64, draws=[],
                        block_hash=HASH_1, cap=4, keep={})
    assert sorted(rec["errors"]) == ["a", "b"] and sorted(rec["replies"]) == ["c"]
