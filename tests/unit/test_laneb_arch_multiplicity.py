"""Lane B crown multiplicity (owner 2026-12-31, "lets add it"): a challenger's
crown LCB is taken at alpha / m, m = min(multiplicity_cap, distinct hotkeys
among the challenger jobs planned at its settlement boundary), m >= 1, decided
once at plan time and stored on the job. Guards keep the signed alpha; the
disguise retro never reads it; multiplicity_cap = 1 (default) is
byte-identical. Torch-free."""

from __future__ import annotations

import json
import logging
from dataclasses import replace

import numpy as np
import pytest

from cascade.laneb_arch import disguise as DR
from cascade.laneb_arch.config import ArchConfig, ConsensusTerms, load_arch_config
from cascade.laneb_arch.jobs import Ledger, defence_key, job_key
from cascade.laneb_arch.service import ArchEntry, Bar, plan_jobs, run_job, stamp_multiplicity
from cascade.laneb_arch.stats import (
    HalfScores,
    crown_alpha,
    frozen_row_problem,
    judge,
    verdict_row,
)
from cascade.shared.lane_b import LaneBState

from .test_laneb_arch_service import CFG, KD, TERMS, FakeProvider, _ctx, _data

S = 9680400
BTERMS = ConsensusTerms(gain_margin=0.03, alpha=0.05, tau_domain=0.01, tau_public=0.01,
                        min_target_windows=20, min_target_clusters=4, bootstrap_B=2000)
JOB_KEYS = {"settlement", "entry_digest", "king_digest", "hotkey", "coldkey", "uid",
            "reveal_ts", "king_kind", "status", "attempts", "stage", "error", "row", "pod",
            "pins"}


def _toml(d: dict) -> str:
    return "[lane_b_arch]\n" + "".join(f"{k} = {json.dumps(v)}\n" for k, v in d.items())


# ── the knob ────────────────────────────────────────────────────────────────


def test_default_is_off_and_the_knob_parses_and_round_trips(tmp_path):
    assert ArchConfig().multiplicity_cap == 1
    p = tmp_path / "laneb_arch.toml"
    p.write_text(_toml({"multiplicity_cap": 10, "max_open_jobs_per_hotkey": 2}))
    c = load_arch_config(p)
    assert c.multiplicity_cap == 10 and isinstance(c.multiplicity_cap, int)
    p2 = tmp_path / "again.toml"
    p2.write_text(_toml({"multiplicity_cap": c.multiplicity_cap}))
    assert load_arch_config(p2).multiplicity_cap == 10
    assert load_arch_config(tmp_path / "absent.toml").multiplicity_cap == 1


@pytest.mark.parametrize("bad", [0, -1, 65, 1.5, True, "10"])
def test_a_bad_cap_is_refused(tmp_path, bad):
    p = tmp_path / "laneb_arch.toml"
    p.write_text(_toml({"multiplicity_cap": bad}))
    with pytest.raises(ValueError, match="multiplicity_cap"):
        load_arch_config(p)


def test_an_unknown_key_beside_it_is_still_refused(tmp_path):
    p = tmp_path / "laneb_arch.toml"
    p.write_text(_toml({"multiplicity_cap": 10, "multiplicity_cpa": 10}))
    with pytest.raises(ValueError, match="unknown keys"):
        load_arch_config(p)


# ── m at plan time ──────────────────────────────────────────────────────────


def _bar(tmp_path):
    return Bar(lane_d_digest=KD, lane_d_dir=tmp_path, lane_d_context=4096, lane_d_reveal_ts=0)


def _entries(tmp_path, hotkeys):
    return [ArchEntry(hk, f"c{i}", i + 1, 1000 + i, tmp_path, f"{i + 1:x}" * 64)
            for i, hk in enumerate(hotkeys)]


def _plan(st, tmp_path, entries, cfg):
    live, _ = _data()
    return plan_jobs(st, entries, settlement=S, boundary_ts=1000 + 25 * 3600, block_hash="0x1",
                     bar=_bar(tmp_path), cfg=cfg, terms=TERMS, live_for=lambda e, t: live)


def test_cap_one_writes_nothing_byte_identical(tmp_path):
    st = LaneBState()
    keys = _plan(st, tmp_path, _entries(tmp_path, ["h1", "h2", "h3"]), CFG)
    assert len(keys) == 3
    for k in keys:
        assert set(Ledger(st).get(k)) == JOB_KEYS             # the record as before
        assert crown_alpha(TERMS, Ledger(st).get(k)) is None


def test_m_counts_distinct_hotkeys_and_the_cap_applies(tmp_path):
    cfg = replace(CFG, multiplicity_cap=10, max_open_jobs_per_hotkey=3,
                  max_open_jobs_per_coldkey=3)
    # five jobs from three hotkeys (one hotkey with three entries): m = 3
    st = LaneBState()
    ents = _entries(tmp_path, ["hA", "hA", "hA", "hB", "hC"])
    keys = _plan(st, tmp_path, ents, cfg)
    assert len(keys) == 5
    recs = [Ledger(st).get(k)["multiplicity"] for k in keys]
    assert all(r == {"m": 3, "alpha_eff": 0.05 / 3, "cap": 10, "hotkeys": 3} for r in recs)
    assert crown_alpha(TERMS, Ledger(st).get(keys[0])) == pytest.approx(0.05 / 3)
    # twelve hotkeys, cap 10: m = 10
    st = LaneBState()
    keys = _plan(st, tmp_path, _entries(tmp_path, [f"h{i}" for i in range(12)]), cfg)
    assert {Ledger(st).get(k)["multiplicity"]["m"] for k in keys} == {10}
    assert {Ledger(st).get(k)["multiplicity"]["hotkeys"] for k in keys} == {12}
    # one hotkey: m = 1 (alpha unchanged: crown_alpha is None)
    st = LaneBState()
    (k,) = _plan(st, tmp_path, _entries(tmp_path, ["solo"]), cfg)
    assert Ledger(st).get(k)["multiplicity"]["m"] == 1
    assert crown_alpha(TERMS, Ledger(st).get(k)) is None


def test_m_is_decided_once_a_retry_or_a_later_arrival_never_moves_it(tmp_path):
    cfg = replace(CFG, multiplicity_cap=10)
    st = LaneBState()
    ents = _entries(tmp_path, ["h1", "h2", "h3", "h4", "h5"])
    first = _plan(st, tmp_path, ents[:3], cfg)
    assert {Ledger(st).get(k)["multiplicity"]["m"] for k in first} == {3}
    # a dispatch retry of the same boundary with two late arrivals: the
    # re-attached jobs keep m = 3, the new ones take the boundary's m = 3
    again = _plan(st, tmp_path, ents, cfg)
    assert set(first) < set(again) and len(again) == 5
    assert {Ledger(st).get(k)["multiplicity"]["m"] for k in again} == {3}
    # a defence job is neither counted nor stamped
    dk = defence_key(S, "9" * 64, KD)
    Ledger(st).ensure(dk, hotkey="hK", uid=9, reveal_ts=1, king_kind="lane_d")
    assert stamp_multiplicity(Ledger(st), settlement=S, keys=[dk, *again], cfg=cfg,
                              terms=TERMS) == 3
    assert "multiplicity" not in Ledger(st).get(dk)
    # the next boundary decides its own m
    nxt = job_key(S + 900, "e" * 64, KD)
    Ledger(st).ensure(nxt, hotkey="hZ", uid=8, reveal_ts=1, king_kind="lane_d")
    assert stamp_multiplicity(Ledger(st), settlement=S + 900, keys=[nxt], cfg=cfg,
                              terms=TERMS) == 1


def test_an_infra_retry_judges_at_the_planned_m(tmp_path):
    ctx, key, _ = _ctx(tmp_path / "a", provider=FakeProvider(fail_rent=True))
    rec = {"m": 10, "alpha_eff": 0.005, "cap": 10, "hotkeys": 14}
    Ledger(ctx.state).get(key)["multiplicity"] = dict(rec)
    assert run_job(ctx, key) == "failed"                     # ours: retried
    ctx.provider = FakeProvider()
    assert run_job(ctx, key) == "judged"
    job = Ledger(ctx.state).get(key)
    assert job["multiplicity"] == rec
    ref, rkey, _ = _ctx(tmp_path / "b")
    Ledger(ref.state).get(rkey)["multiplicity"] = dict(rec)
    assert run_job(ref, rkey) == "judged"
    assert job["row"] == Ledger(ref.state).get(rkey)["row"]  # the same m, the same row


# ── the verdict ─────────────────────────────────────────────────────────────


def _half(rng, m, n, k, pre, sd=0.1):
    return HalfScores(rng.normal(m, sd, n), [f"{pre}{i % k}" for i in range(n)], 0, 0,
                      "base_skill")


def _plain(m, ca):
    rng = np.random.default_rng(1)
    lh, ph = _half(rng, m, 200, 20, "l"), _half(rng, m, 120, 12, "p")
    return judge(lh, ph, BTERMS, seed="b", public_expected=120, public_weight=0.8,
                 live_guard_tau=0.01, crown_alpha=ca)


def _disguised(m, ca):
    rng = np.random.default_rng(1)
    lh = _half(rng, m, 200, 20, "l")
    _half(rng, m, 120, 12, "p")
    fams = {f: _half(rng, m, 120, 12, "s|d") for f in ("tsmix", "tirex")}
    v, _st = DR.judge_disguised(lh, fams, BTERMS, seed="d", public_weight=0.8,
                                live_guard_tau=0.01, families=("tsmix", "tirex"),
                                min_per_family=50, margin=0.03, crown_alpha=ca)
    return v


@pytest.mark.parametrize("verdict,borderline,strong", [(_plain, 0.06, 0.10),
                                                       (_disguised, 0.04, 0.10)])
def test_borderline_passes_at_m1_fails_at_m10_a_strong_one_still_passes(verdict, borderline,
                                                                        strong):
    a10 = 0.05 / 10
    v1, v10 = verdict(borderline, None), verdict(borderline, a10)
    assert v1.passed and not v10.passed
    assert v10.target_lcb < 0.03 <= v1.target_lcb
    # the guards keep the signed alpha: their numbers do not move
    assert v10.live_lcb == v1.live_lcb and v10.public_lcb == v1.public_lcb
    assert v10.guard_reason == v1.guard_reason == ""
    s10 = verdict(strong, a10)
    assert s10.passed and s10.target_lcb >= 0.03
    # crown_alpha = alpha is the plain verdict exactly
    assert verdict(borderline, 0.05) == v1
    for v in (v1, v10, s10):
        row = verdict_row(v, hotkey="hk", uid=1, provenance={})
        assert frozen_row_problem(row, BTERMS) is None
        assert set(row) == set(verdict_row(v1, hotkey="hk", uid=1, provenance={}))


def test_the_live_only_rule_keeps_the_live_guard_at_alpha():
    rng = np.random.default_rng(2)
    lh, ph = _half(rng, 0.06, 200, 20, "l"), _half(rng, 0.06, 120, 12, "p")
    v1 = judge(lh, ph, BTERMS, seed="w0", public_expected=120, public_weight=0.0)
    v10 = judge(lh, ph, BTERMS, seed="w0", public_expected=120, public_weight=0.0,
                crown_alpha=0.005)
    assert v1.target_lcb == v1.live_lcb and v10.live_lcb == v1.live_lcb
    assert v10.target_lcb < v1.target_lcb


def test_crown_alpha_reads_only_the_planned_record():
    assert crown_alpha(TERMS, None) is None
    assert crown_alpha(TERMS, {}) is None
    assert crown_alpha(TERMS, {"multiplicity": {"m": 1}}) is None
    assert crown_alpha(TERMS, {"multiplicity": {"m": 4}}) == pytest.approx(0.0125)


def test_an_armed_cap_with_m_one_signs_the_off_row(tmp_path):
    rows = []
    for name, rec in (("off", None), ("m1", {"m": 1, "alpha_eff": 0.05, "cap": 10,
                                             "hotkeys": 1})):
        ctx, key, _ = _ctx(tmp_path / name)
        if rec:
            Ledger(ctx.state).get(key)["multiplicity"] = rec
        assert run_job(ctx, key) == "judged"
        rows.append(Ledger(ctx.state).get(key)["row"])
    assert json.dumps(rows[0], sort_keys=True) == json.dumps(rows[1], sort_keys=True)


def test_the_row_takes_the_stricter_crown_lcb_and_no_new_field(tmp_path):
    rows = {}
    for m in (1, 10):
        ctx, key, _ = _ctx(tmp_path / str(m))
        Ledger(ctx.state).get(key)["multiplicity"] = {"m": m, "alpha_eff": 0.05 / m,
                                                      "cap": 10, "hotkeys": m}
        assert run_job(ctx, key) == "judged"
        rows[m] = Ledger(ctx.state).get(key)["row"]
    assert rows[10]["target_lcb"] < rows[1]["target_lcb"]
    assert rows[10]["live_lcb"] == rows[1]["live_lcb"]
    assert rows[10]["public_lcbs"] == rows[1]["public_lcbs"]
    assert set(rows[10]) == set(rows[1])
    assert not [k for k in rows[10] if "multiplicity" in k or "alpha" in k]
    assert frozen_row_problem(rows[10], TERMS) is None


# ── the disguise record / log line and the retro ────────────────────────────


def test_enforce_records_m_and_alpha_eff_beside_the_state_and_in_the_log(tmp_path,
                                                                         monkeypatch, caplog):
    from .test_laneb_arch_disguise import _job_ctx

    got = {}
    for m in (None, 10):
        ctx, key, _ = _job_ctx(tmp_path / str(m), monkeypatch, mode="enforce")
        if m:
            Ledger(ctx.state).get(key)["multiplicity"] = {"m": m, "alpha_eff": 0.05 / m,
                                                          "cap": 10, "hotkeys": 12}
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="cascade.laneb_arch.disguise"):
            assert run_job(ctx, key) == "judged"
        rec = json.loads(next((tmp_path / str(m) / "state" / DR.SIDE_DIR / str(S))
                              .glob("*.json")).read_text())
        line = next(r.getMessage() for r in caplog.records
                    if r.getMessage().startswith("laneb_disguise "))
        got[m] = (Ledger(ctx.state).get(key)["row"], rec, line)
    row0, rec0, line0 = got[None]
    row10, rec10, line10 = got[10]
    assert "multiplicity" not in rec0 and " m=" not in line0       # off: as before
    assert rec10["multiplicity"] == {"m": 10, "alpha_eff": 0.005, "cap": 10, "hotkeys": 12}
    assert line10.endswith("m=10 alpha_eff=0.005")
    assert rec10["rule"]["target_lcb"] < rec0["rule"]["target_lcb"]
    assert row10["target_lcb"] == pytest.approx(rec10["rule"]["target_lcb"])
    assert row10["public_lcbs"] == row0["public_lcbs"] and row10["live_lcb"] == row0["live_lcb"]
    assert set(row10) == set(row0) and frozen_row_problem(row10, TERMS) is None


def test_the_retro_never_reads_the_multiplicity():
    from .test_laneb_arch_disguise import RCFG, _chain, _copies, _forecasts, _replay

    st, A, B, C = _chain()
    wins = _copies()
    base = _replay(st, wins, _forecasts(wins, A, B, C))
    st2, *_ = _chain()
    for j in st2.arch_jobs.values():
        j["multiplicity"] = {"m": 10, "alpha_eff": 0.005, "cap": 10, "hotkeys": 10}
    armed = _replay(st2, wins, _forecasts(wins, A, B, C), cfg=replace(RCFG, multiplicity_cap=10))
    assert json.dumps(armed, sort_keys=True, default=str) == \
        json.dumps(base, sort_keys=True, default=str)
