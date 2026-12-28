"""Lane B v2 Track A judging: blame, charged losses, the single-target row,
the job ledger (re-attach, never re-judge / re-pay), rate limits, KOTH fold,
stale rows and vacating a faulting king (box side, torch-free)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cascade.laneb_arch import SLOT
from cascade.laneb_arch.config import ConsensusTerms
from cascade.laneb_arch.crown import fold, sitting_bar, vacate_reason
from cascade.laneb_arch.jobs import Ledger, LedgerError, job_key
from cascade.laneb_arch.stats import (
    JobFailed,
    entry_fault_verdict,
    entry_forecast_problem,
    frozen_row_problem,
    judge,
    score_half,
    verdict_row,
    window_shapes,
)
from cascade.shared.lane_b import LaneBState

TERMS = ConsensusTerms(gain_margin=0.03, alpha=0.05, tau_domain=0.01, tau_public=0.01,
                       min_target_windows=20, min_target_clusters=4, bootstrap_B=400)
H = 16
LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
KD = "d" * 64
E1, E2, E3 = "1" * 64, "2" * 64, "3" * 64


def windows(n: int, *, sources: int = 6, seed: int = 0, public: bool = False):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        hist = 10 + np.sin(np.arange(256) / 7.0) + rng.normal(0, 0.1, 256)
        tgt = 10 + np.sin(np.arange(256, 256 + H) / 7.0) + rng.normal(0, 0.1, H)
        w = {"window_id": f"w{i}", "source": f"s{i % sources}", "history": hist,
             "target": tgt, "seasonal_period": 1}
        if public:
            w["family"] = "f"
        out.append(w)
    return out


def forecast(ws, noise: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q = np.empty((len(ws), H, 9))
    for i, w in enumerate(ws):
        med = np.asarray(w["target"]) + rng.normal(0, noise, H)
        q[i] = med[:, None] + (LEVELS - 0.5)[None, :] * 0.5
    return q


def test_a_clearly_better_entry_passes_and_the_row_is_frozen_clean():
    live, pub = windows(80), windows(30, public=True, seed=1)
    lh = score_half(live, forecast(live, 0.6, 1), forecast(live, 0.05, 2), horizon=H,
                    public=False, floor=0.5)
    ph = score_half(pub, forecast(pub, 0.3, 3), forecast(pub, 0.1, 4), horizon=H,
                    public=True, floor=0.5)
    v = judge(lh, ph, TERMS, seed="s", public_expected=30)
    assert v.passed and v.target_lcb >= 0.03 and v.public_lcb >= -0.01
    row = verdict_row(v, hotkey="hk", uid=3, provenance={"code_hash": "c" * 64})
    assert "targets" not in row and "gain_bar" not in row and row["domain"] == SLOT
    assert frozen_row_problem(row, TERMS) is None


def test_an_equal_entry_does_not_clear_the_margin():
    live, pub = windows(80), windows(30, public=True, seed=1)
    f = forecast(live, 0.3, 1)
    lh = score_half(live, f, f.copy(), horizon=H, public=False, floor=0.5)
    fp = forecast(pub, 0.3, 3)
    ph = score_half(pub, fp, fp.copy(), horizon=H, public=True, floor=0.5)
    v = judge(lh, ph, TERMS, seed="s", public_expected=30)
    assert not v.passed and abs(v.live_gain) < 1e-12


def test_the_public_half_is_a_guard_only():
    live, pub = windows(80), windows(30, public=True, seed=1)
    lh = score_half(live, forecast(live, 0.6, 1), forecast(live, 0.05, 2), horizon=H,
                    public=False, floor=0.5)
    ph = score_half(pub, forecast(pub, 0.05, 3), forecast(pub, 0.8, 4), horizon=H,
                    public=True, floor=0.5)
    v = judge(lh, ph, TERMS, seed="s", public_expected=30)
    assert not v.passed and v.guard_reason.startswith("public LCB")
    assert v.target_lcb >= 0.03                      # gain came from live only


def test_a_public_gain_with_a_live_loss_never_passes():
    """2026-12-26 live guard (ArchConfig.live_guard_tau): an entry far better
    on the public half but worse on live (the memorised-benchmark pattern)
    does not pass, though the combined LCB clears the margin; off (< 0) it
    would."""
    live, pub = windows(80), windows(30, public=True, seed=1)
    lh = score_half(live, forecast(live, 0.05, 1), forecast(live, 0.4, 2), horizon=H,
                    public=False, floor=0.5)                       # entry WORSE on live
    ph = score_half(pub, forecast(pub, 0.9, 3), forecast(pub, 0.02, 4), horizon=H,
                    public=True, floor=0.5)                        # far better on public
    on = judge(lh, ph, TERMS, seed="s", public_expected=30, public_weight=0.8,
               live_guard_tau=0.01)
    assert on.target_lcb >= 0.03 and on.live_lcb < -0.01
    assert not on.passed and "live LCB" in on.guard_reason
    off = judge(lh, ph, TERMS, seed="s", public_expected=30, public_weight=0.8,
                live_guard_tau=-1.0)
    assert off.passed and off.guard_reason == ""
    # a live gain is untouched by the guard
    lh2 = score_half(live, forecast(live, 0.6, 1), forecast(live, 0.05, 2), horizon=H,
                     public=False, floor=0.5)
    ok = judge(lh2, ph, TERMS, seed="s", public_expected=30, public_weight=0.8,
               live_guard_tau=0.01)
    assert ok.passed and ok.guard_reason == ""


def test_live_guard_knob_parses_and_validates(tmp_path):
    from cascade.laneb_arch.config import ArchConfig, config_problems, load_arch_config

    assert ArchConfig().live_guard_tau == 0.01
    p = tmp_path / "laneb_arch.toml"
    p.write_text("[lane_b_arch]\nlive_guard_tau = -1.0\n")
    c = load_arch_config(p)
    assert c.live_guard_tau == -1.0
    assert not [x for x in config_problems(c) if "live_guard_tau" in x]
    from dataclasses import replace
    with pytest.raises(ValueError, match="live_guard_tau"):
        replace(c, live_guard_tau=True)            # validated at construction


def test_floors_make_an_inconclusive_row():
    live, pub = windows(10, sources=2), windows(30, public=True, seed=1)
    lh = score_half(live, forecast(live, 0.6, 1), forecast(live, 0.05, 2), horizon=H,
                    public=False, floor=0.5)
    ph = score_half(pub, forecast(pub, 0.3, 3), forecast(pub, 0.1, 4), horizon=H,
                    public=True, floor=0.5)
    v = judge(lh, ph, TERMS, seed="s", public_expected=30)
    assert not v.passed and v.inconclusive.startswith("floors") and v.target_lcb is None


def test_a_bar_window_fault_is_the_bar_losing_that_window():
    """Security audit 2026-12-08 item 1: a king emitting NaN on chosen windows
    must only help its challengers, never block them."""
    live = windows(40)
    bar, ent = forecast(live, 0.1, 1), forecast(live, 0.1, 1)
    bar[[3, 17]] = np.nan
    lh = score_half(live, bar, ent, horizon=H, public=False, floor=0.5)
    assert lh.bar_faults == 2
    assert math.isclose(lh.x[3], math.log(2.0)) and math.isclose(lh.x[17], math.log(2.0))
    assert np.count_nonzero(lh.x) == 2               # the rest tie exactly


def test_an_entry_fault_is_a_charged_loss_never_a_retry():
    """Incentive audit: the entry's own NaN / malformed output closes it."""
    live = windows(5)
    ent = forecast(live, 0.1, 1)
    ent[0, 0, 0] = np.inf
    shapes = window_shapes(live, H)
    assert entry_forecast_problem(ent, shapes) == "forecast_nonfinite"
    assert entry_forecast_problem(ent[:4], shapes) == "forecast_malformed"
    v = entry_fault_verdict("forecast_nonfinite")
    row = verdict_row(v, hotkey="hk", uid=1, provenance={})
    assert row["passed"] is False and row["guard_reason"] == "entry_fault:forecast_nonfinite"
    assert row["inconclusive"] == "" and frozen_row_problem(row, TERMS) is None


def test_hard_fails_are_ours_only():
    live, pub = windows(40), windows(10, public=True)
    lh = score_half(live, forecast(live, 0.3, 1), forecast(live, 0.1, 2), horizon=H,
                    public=False, floor=0.5)
    ph = score_half(pub, forecast(pub, 0.3, 1), forecast(pub, 0.1, 2), horizon=H,
                    public=True, floor=0.5)
    with pytest.raises(JobFailed, match="public_suite_partial"):
        judge(lh, ph, TERMS, seed="s", public_expected=12)
    with pytest.raises(JobFailed, match="no_windows"):
        score_half([], np.zeros((0, H, 9)), np.zeros((0, H, 9)), horizon=H, public=False,
                   floor=0.5)


def test_frozen_rule_refuses_a_passing_row_below_the_bars():
    row = {"domain": SLOT, "stage": "verdict", "passed": True, "target_lcb": 0.02,
           "guard_lcbs": {}, "public_lcbs": {}}
    assert "below" in frozen_row_problem(row, TERMS)
    row.update(target_lcb=0.05, public_lcbs={"public": -0.02})
    assert "public" in frozen_row_problem(row, TERMS)
    row.update(public_lcbs={}, stage="stale")
    assert frozen_row_problem(row, TERMS) is not None
    row.update(targets=[SLOT])
    assert "single-target" in frozen_row_problem(row, TERMS)


# ── the ledger ──────────────────────────────────────────────────────────────


def _row(passed: bool, lcb: float | None, **kw):
    return {"domain": SLOT, "stage": "verdict", "passed": passed, "target_lcb": lcb,
            "guard_lcbs": {}, "public_lcbs": {"public": 0.0}, "guard_reason": "",
            "inconclusive": "", "bar_faults": 0, **kw}


def _judge(state, key, row, **ensure):
    led = Ledger(state)
    led.ensure(key, **{"hotkey": "hk", "uid": 1, "reveal_ts": 100, "king_kind": "lane_d",
                       **ensure})
    assert led.start(key, max_attempts=3)
    led.judged(key, row)


def test_job_keys_and_reattach():
    st = LaneBState()
    led = Ledger(st)
    k = job_key(9680400, E1, KD)
    a = led.ensure(k, hotkey="hk", uid=1, reveal_ts=5, king_kind="lane_d")
    assert led.ensure(k, hotkey="other", uid=2, reveal_ts=6, king_kind="arch") is a
    assert led.start(k, max_attempts=3) and led.start(k, max_attempts=3)   # re-attach
    assert led.get(k)["attempts"] == 1
    with pytest.raises(LedgerError):
        job_key(0, E1, KD)


def test_infra_failures_retry_then_abandon_and_never_pay():
    st = LaneBState()
    led = Ledger(st)
    k = job_key(9680400, E1, KD)
    led.ensure(k, hotkey="hk", uid=1, reveal_ts=5, king_kind="lane_d")
    for _ in range(2):
        assert led.start(k, max_attempts=2)
        led.fail(k, "ssh", max_attempts=2)
    assert led.get(k)["status"] == "abandoned"
    assert not led.start(k, max_attempts=2)
    assert led.to_fold(10 ** 9) == []


def test_a_judged_job_is_never_rejudged_or_refolded():
    st = LaneBState()
    k = job_key(9680400, E1, KD)
    _judge(st, k, _row(True, 0.05))
    led = Ledger(st)
    led.judged(k, _row(True, 0.05))                       # same row: idempotent
    with pytest.raises(LedgerError):
        led.judged(k, _row(False, 0.0))
    assert not led.start(k, max_attempts=3)
    fold(st, boundary=9680400, round_id="r1", lane_d_king_digest=KD, terms=TERMS)
    with pytest.raises(LedgerError):
        led.folded(k, 9680400)
    assert fold(st, boundary=9684000, round_id="r2", lane_d_king_digest=KD, terms=TERMS) == []


def test_state_round_trips_with_and_without_jobs():
    st = LaneBState()
    assert "arch_jobs" not in st.to_json()             # byte-identical while unused
    _judge(st, job_key(9680400, E1, KD), _row(False, 0.0))
    back = LaneBState.from_json(st.to_json())
    assert back.arch_jobs == st.arch_jobs


def test_rate_limit_counts_open_jobs_per_hotkey_and_coldkey():
    st = LaneBState()
    led = Ledger(st)
    led.ensure(job_key(9680400, E1, KD), hotkey="h1", coldkey="c1", uid=1, reveal_ts=1,
               king_kind="lane_d")
    assert led.open_for(hotkey="h1") == 1 and led.open_for(coldkey="c1") == 1
    assert led.open_for(hotkey="h2") == 0


# ── the fold (KOTH into lane B's existing state) ────────────────────────────


def test_the_best_passing_row_crowns_at_this_boundary():
    st = LaneBState()
    _judge(st, job_key(9680400, E1, KD), _row(True, 0.04, code_hash="a"), hotkey="h1")
    _judge(st, job_key(9680400, E2, KD), _row(True, 0.06, code_hash="b"), hotkey="h2",
           reveal_ts=200)
    _judge(st, job_key(9680400, E3, KD), _row(False, 0.01), hotkey="h3")
    rows = fold(st, boundary=9680400, round_id="r1", lane_d_king_digest=KD, terms=TERMS)
    assert len(rows) == 3 and sum(r["crowned"] for r in rows) == 1
    w = st.wins[SLOT]
    assert (w.hotkey, w.merge_block, w.target_lcb, w.rebased_pointer) == ("h2", 9680400, 0.06, E2)
    assert w.gen_ref == "b"
    assert sitting_bar(st, KD) == (E2, "arch")


def test_a_row_judged_against_a_replaced_king_is_stale_and_never_passes():
    st = LaneBState()
    _judge(st, job_key(9680400, E1, KD), _row(True, 0.05), hotkey="h1")
    fold(st, boundary=9680400, round_id="r1", lane_d_king_digest=KD, terms=TERMS)
    _judge(st, job_key(9680400, E2, KD), _row(True, 0.09), hotkey="h2")   # vs old bar
    rows = fold(st, boundary=9684000, round_id="r2", lane_d_king_digest=KD, terms=TERMS)
    assert rows[0]["stage"] == "stale" and rows[0]["passed"] is False
    assert st.wins[SLOT].hotkey == "h1"


def test_a_king_that_cannot_run_is_vacated_and_the_lane_d_king_is_the_bar():
    st = LaneBState()
    _judge(st, job_key(9680400, E1, KD), _row(True, 0.05), hotkey="h1")
    fold(st, boundary=9680400, round_id="r1", lane_d_king_digest=KD, terms=TERMS)
    led = Ledger(st)
    k = job_key(9684000, E2, E1)
    led.ensure(k, hotkey="h2", uid=2, reveal_ts=5, king_kind="arch")
    led.start(k, max_attempts=3)
    led.bar_faulted(k, "child_died")
    assert vacate_reason(st, strikes=3) == "king_could_not_run"
    assert sitting_bar(st, KD) == (KD, "lane_d")
    rows = fold(st, boundary=9684000, round_id="r2", lane_d_king_digest=KD, terms=TERMS)
    assert SLOT not in st.wins and rows[0]["vacated"] == "king_could_not_run"
    assert rows[0]["stage"] == "stale" and frozen_row_problem(rows[0], TERMS) is None


def test_repeated_window_faults_vacate_the_king():
    st = LaneBState()
    _judge(st, job_key(9680400, E1, KD), _row(True, 0.05), hotkey="h1")
    fold(st, boundary=9680400, round_id="r1", lane_d_king_digest=KD, terms=TERMS)
    for i, e in enumerate((E2, E3, "4" * 64)):
        _judge(st, job_key(9684000 + i, e, E1), _row(False, -0.1, bar_faults=1),
               hotkey=f"h{i}", king_kind="arch")
        assert (vacate_reason(st, strikes=3) is None) == (i < 2)


# ── base-model score (owner 2026-12-09) ──────────────────────────────────────

from cascade.laneb_arch.stats import base_skill_x, half_stat, linear_lcb  # noqa: E402


def test_base_skill_x_is_crps_gain_over_the_base_plus_raw_mase_gain():
    # CRPS 0.2 -> 0.1 over a base CRPS of 0.5: 0.2 of a base error; MASE 1.0 -> 0.9
    assert base_skill_x(0.2, 1.0, 0.1, 0.9, 0.5, base_floor=0.1, clip=2.0) == \
        pytest.approx(0.5 * 0.2 + 0.5 * 0.1)
    # a near-perfect base: the denominator is floored at base_floor x the bar's CRPS
    assert base_skill_x(0.2, 1.0, 0.1, 1.0, 1e-9, base_floor=0.1, clip=10.0) == \
        pytest.approx(0.5 * (0.1 / 0.02))
    # each term clipped
    assert base_skill_x(1.0, 9.0, 0.0, 0.0, 1e-9, base_floor=0.1, clip=2.0) == \
        pytest.approx(2.0)
    # the king does not move the denominator while the base is above the floor
    a = base_skill_x(0.20, 1.0, 0.18, 1.0, 0.5, base_floor=0.1, clip=2.0)
    b = base_skill_x(0.30, 1.0, 0.28, 1.0, 0.5, base_floor=0.1, clip=2.0)
    assert a == pytest.approx(b)


def test_linear_lcb_is_below_the_mean_and_tightens_with_more_windows():
    rng = np.random.default_rng(0)
    x = 0.05 + rng.normal(0, 0.02, 400)
    cl = [f"s{i % 20}" for i in range(400)]
    lcb = linear_lcb(x, cl, alpha=0.05, B=400, seed="t")
    assert lcb < float(np.mean(x)) and lcb > 0.03
    small = linear_lcb(x[:40], cl[:40], alpha=0.05, B=400, seed="t")
    assert small < lcb
    assert linear_lcb(x, cl, alpha=0.05, B=400, seed="t") == lcb        # seeded


def test_score_half_base_skill_judges_in_base_units():
    live, pub = windows(60), windows(24, seed=1, public=True)
    kw = dict(statistic="base_skill", base_floor=0.1, base_clip=2.0)
    lh = score_half(live, forecast(live, 0.6, 1), forecast(live, 0.05, 2), horizon=H,
                    public=False, floor=0.5, fc_base=forecast(live, 0.3, 5), **kw)
    ph = score_half(pub, forecast(pub, 0.3, 3), forecast(pub, 0.1, 4), horizon=H,
                    public=True, floor=0.5, fc_base=forecast(pub, 0.3, 6), **kw)
    assert lh.statistic == "base_skill" and (lh.x > 0).mean() > 0.9
    lcb, gain, n, k = half_stat(lh, alpha=0.05, B=400, seed="s")
    assert gain == pytest.approx(float(np.mean(lh.x))) and lcb < gain
    v = judge(lh, ph, TERMS, seed="s", public_expected=24)
    assert v.passed and v.target_lcb >= TERMS.gain_margin
    row = verdict_row(v, hotkey="hk", uid=1, provenance={"job_key": "k"})
    assert frozen_row_problem(row, TERMS) is None


def test_score_half_base_skill_blame_and_hard_fails():
    live = windows(30)
    bar, ent, base = forecast(live, 0.3, 1), forecast(live, 0.3, 2), forecast(live, 0.3, 3)
    kw = dict(statistic="base_skill", base_floor=0.1, base_clip=2.0)
    with pytest.raises(JobFailed) as e:
        score_half(live, bar, ent, horizon=H, public=False, floor=0.5, **kw)
    assert e.value.code == "base_forecast_missing"
    bad = base.copy()
    bad[3, 0, 0] = np.nan
    with pytest.raises(JobFailed) as e:
        score_half(live, bar, ent, horizon=H, public=False, floor=0.5, fc_base=bad, **kw)
    assert e.value.code == "base_forecast_nonfinite"
    fb = bar.copy()
    fb[0, 0, 0] = np.inf                    # a bar fault: the bar loses that window at the clip
    h = score_half(live, fb, ent, horizon=H, public=False, floor=0.5, fc_base=base, **kw)
    assert h.bar_faults == 1 and h.x[0] == pytest.approx(2.0)
    with pytest.raises(ValueError, match="statistic"):
        score_half(live, bar, ent, horizon=H, public=False, floor=0.5, statistic="nope")


# ── owner 2026-12-11: windows judged like lane D (per-window h, (C, L)) ──────


def _ragged(n: int, *, seed: int = 0, public: bool = False):
    """Windows at GIFT band horizons (32 / 480 / 64) and channel counts 1-3."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        h, c = (32, 480, 64)[i % 3], 1 + i % 3
        t0 = np.arange(512 + h) / 7.0
        rows = np.stack([10 + k + np.sin(t0 + k) + rng.normal(0, 0.1, t0.size)
                         for k in range(c)])
        hist, tgt = rows[:, :512], rows[:, 512:]
        if c == 1:
            hist, tgt = hist[0], tgt[0]
        w = {"window_id": f"r{i}", "source": f"s{i % 6}", "history": hist, "target": tgt,
             "h": h, "band": ("short", "long", "medium")[i % 3], "seasonal_period": 1}
        if public:
            w["family"] = "f"
        out.append(w)
    return out


def _fc(ws, noise: float, seed: int) -> list:
    rng = np.random.default_rng(seed)
    out = []
    for w in ws:
        t = np.asarray(w["target"], dtype=np.float64)
        med = np.where(np.isfinite(t), t, 10.0) + rng.normal(0, noise, t.shape)
        out.append(med[..., None] + (LEVELS - 0.5) * 0.5)
    return out


def test_ragged_shapes_pack_and_unpack():
    from cascade.laneb_arch.stats import pack, unpack

    ws = _ragged(6)
    shapes = window_shapes(ws)
    assert shapes[:3] == [(32, 9), (2, 480, 9), (3, 64, 9)]
    qs = _fc(ws, 0.1, 1)
    flat = pack(qs)
    assert flat.shape == (sum(int(np.prod(s[:-1])) for s in shapes), 9)
    back = unpack(flat, shapes)
    assert all(np.array_equal(a, b) for a, b in zip(back, qs, strict=True))
    assert unpack(flat[:-1], shapes) is None and unpack(flat[:, :8], shapes) is None
    assert entry_forecast_problem(flat, shapes) is None
    assert entry_forecast_problem(qs[:-1], shapes) == "forecast_malformed"
    bad = [q.copy() for q in qs]
    bad[1][1, 7, 3] = np.nan
    assert entry_forecast_problem(bad, shapes) == "forecast_nonfinite"


def test_ragged_multichannel_windows_score_each_at_its_own_h():
    from cascade.eval.lane_d_scorer import score_window

    live, pub = _ragged(60), _ragged(24, seed=1, public=True)
    lh = score_half(live, _fc(live, 0.6, 1), _fc(live, 0.05, 2), public=False, floor=0.5)
    ph = score_half(pub, _fc(pub, 0.3, 3), _fc(pub, 0.1, 4), public=True, floor=0.5)
    assert lh.x.size == 60 and ph.x.size == 24 and (lh.x > 0).mean() > 0.9
    v = judge(lh, ph, TERMS, seed="r", public_expected=24)
    assert v.passed and v.target_lcb >= 0.03
    # each window's x is lane D's own score_window on its (C, h) target
    bar, ent = _fc(live, 0.6, 1), _fc(live, 0.05, 2)
    w = live[1]
    c0, m0 = score_window(bar[1], w["target"], w["history"], 1)
    c1, m1 = score_window(ent[1], w["target"], w["history"], 1)
    from cascade.eval.bootstrap import clamped_log_ratios

    assert lh.x[1] == pytest.approx(float(clamped_log_ratios([c0], [m0], [c1], [m1],
                                                             floor=0.5)[0]))


def test_a_one_channel_window_scores_bit_identically_to_univariate():
    ws = windows(30)
    two_d = [{**w, "history": np.asarray(w["history"])[None, :], "h": H} for w in ws]
    from cascade.eval.lane_d_channels import apply_pick

    flat = [apply_pick(w, None) for w in two_d]          # lane D's (1, L) -> (L,) rule
    bar, ent = forecast(ws, 0.4, 1), forecast(ws, 0.1, 2)
    a = score_half(ws, bar, ent, horizon=H, public=False, floor=0.5)
    b = score_half(flat, list(bar), list(ent), public=False, floor=0.5)
    assert np.array_equal(a.x, b.x)


def test_nan_target_points_are_masked_never_dropped():
    ws = _ragged(30)
    for w in ws:
        t = np.array(w["target"], dtype=np.float64)
        t[..., 3:7] = np.nan                    # missing points inside every target
        w["target"] = t
    h = score_half(ws, _fc(ws, 0.6, 1), _fc(ws, 0.05, 2), public=False, floor=0.5)
    assert h.x.size == 30 and h.dropped == 0 and np.isfinite(h.x).all()


def test_a_bar_fault_on_a_multichannel_window_is_the_bar_losing_it():
    ws = _ragged(12)
    bar, ent = _fc(ws, 0.1, 1), _fc(ws, 0.1, 2)
    bar[2][1, 0, 0] = np.nan
    h = score_half(ws, bar, ent, public=False, floor=0.5)
    assert h.bar_faults == 1 and h.x[2] == pytest.approx(math.log(2.0))


# ── the combined live + public statistic (owner 2026-12-12: public 75 %) ──────


def _halves(live_noise=(0.6, 0.05), pub_noise=(0.3, 0.1)):
    live, pub = windows(80), windows(30, public=True, seed=1)
    lh = score_half(live, forecast(live, live_noise[0], 1), forecast(live, live_noise[1], 2),
                    horizon=H, public=False, floor=0.5)
    ph = score_half(pub, forecast(pub, pub_noise[0], 3), forecast(pub, pub_noise[1], 4),
                    horizon=H, public=True, floor=0.5)
    return lh, ph


def test_public_weight_zero_is_the_live_only_rule():
    from cascade.laneb_arch.stats import half_stat

    lh, ph = _halves()
    v = judge(lh, ph, TERMS, seed="s", public_expected=30, public_weight=0.0)
    lcb, gain, _, _ = half_stat(lh, alpha=TERMS.alpha, B=TERMS.bootstrap_B, seed="s|live")
    assert v.target_lcb == lcb and v.live_lcb == lcb and v.public_weight == 0.0
    assert judge(lh, ph, TERMS, seed="s", public_expected=30) == v     # the default


def test_target_lcb_is_the_weighted_combined_lcb():
    from cascade.laneb_arch.stats import combined_stat

    lh, ph = _halves()
    v = judge(lh, ph, TERMS, seed="s", public_expected=30, public_weight=0.75)
    clcb, cgain = combined_stat(lh, ph, 0.75, alpha=TERMS.alpha, B=TERMS.bootstrap_B,
                                seed="s|combined")
    assert v.target_lcb == clcb and v.public_weight == 0.75
    from cascade.eval.bootstrap import log_gain

    m = 0.25 * float(np.mean(lh.x)) + 0.75 * float(np.mean(ph.x))
    assert math.isclose(cgain, log_gain(m) if lh.statistic != "base_skill" else m)
    assert v.live_lcb != v.target_lcb
    row = verdict_row(v, hotkey="hk", uid=3, provenance={})
    assert row["target_lcb"] == clcb and row["public_weight"] == 0.75
    assert frozen_row_problem(row, TERMS) is None


def test_a_flat_public_half_dilutes_a_live_edge():
    """Live better, public a tie: 75 % public weight pulls the LCB down to
    the combined statistic (live-only would report the full live edge)."""
    live, pub = windows(80), windows(30, public=True, seed=1)
    lh = score_half(live, forecast(live, 0.35, 1), forecast(live, 0.3, 2), horizon=H,
                    public=False, floor=0.5)
    fp = forecast(pub, 0.3, 3)
    ph = score_half(pub, fp, fp.copy(), horizon=H, public=True, floor=0.5)
    v0 = judge(lh, ph, TERMS, seed="s", public_expected=30)
    v = judge(lh, ph, TERMS, seed="s", public_expected=30, public_weight=0.75)
    assert v.target_lcb < v0.target_lcb and v.live_lcb == v0.target_lcb


def test_the_public_guard_still_applies_under_the_combined_rule():
    lh, ph = _halves(pub_noise=(0.05, 0.8))
    v = judge(lh, ph, TERMS, seed="s", public_expected=30, public_weight=0.75)
    assert not v.passed and v.guard_reason.startswith("public LCB")


def test_one_part_of_weight_one_is_the_linear_lcb_draw():
    from cascade.laneb_arch.stats import linear_lcb, parts_linear_lcb

    rng = np.random.default_rng(3)
    x = rng.normal(0.02, 0.1, 200)
    cl = [f"s{i % 9}" for i in range(200)]
    a = parts_linear_lcb([(x, cl, 1.0)], alpha=0.05, B=500, seed="k")
    assert a == linear_lcb(x, cl, alpha=0.05, B=500, seed="k")
    assert parts_linear_lcb([(x, cl, 1.0), (x[:10], cl[:10], 0.0)], alpha=0.05, B=500,
                            seed="k") == a


def test_public_weight_knob_default_parse_and_bounds(tmp_path):
    from cascade.laneb_arch.config import ArchConfig, load_arch_config

    assert ArchConfig().public_weight == 0.75
    p = tmp_path / "laneb_arch.toml"
    p.write_text("[lane_b_arch]\npublic_weight = 0.5\n", encoding="utf-8")
    assert load_arch_config(p).public_weight == 0.5
    for bad in (1.0, -0.1, True):
        with pytest.raises(ValueError, match="public_weight"):
            ArchConfig(public_weight=bad)


# ── augmentation guard ("edge retention", owner 2026-12-26 + red team) ─────

def _half(x, clusters):
    from cascade.laneb_arch.stats import HalfScores

    return HalfScores(np.asarray(x, dtype=np.float64), list(clusters), 0, 0, "base_skill")


def _xs(rng, n, m, sd=0.15, k=30):
    z = rng.normal(0, sd, n)
    return z - z.mean() + m, [f"gift|d{i % k}" for i in range(n)]


def test_joint_bootstrap_one_member_is_the_linear_lcb_draw():
    from cascade.laneb_arch.stats import joint_linear_lcb, linear_lcb

    rng = np.random.default_rng(0)
    x, cl = _xs(rng, 300, 0.1)
    want = linear_lcb(x, cl, alpha=0.05, B=500, seed="k")
    assert joint_linear_lcb([[(x, cl)]], [[1.0]], alpha=0.05, B=500, seed="k") == want


def test_joint_bootstrap_keeps_negative_weights_and_draws_jointly():
    from cascade.laneb_arch.stats import joint_linear_lcb, parts_linear_lcb

    rng = np.random.default_rng(1)
    x, cl = _xs(rng, 300, 0.1)
    # the trap: parts_linear_lcb silently drops a part of weight <= 0
    assert parts_linear_lcb([(x, cl, 1.0), (x, cl, -1.0)], alpha=0.05, B=500, seed="k") == \
        parts_linear_lcb([(x, cl, 1.0)], alpha=0.05, B=500, seed="k")
    # one joint draw: x - x is exactly 0 in EVERY replicate, so its LCB is 0
    assert joint_linear_lcb([[(x, cl), (x, cl)]], [[1.0, -1.0]], alpha=0.05, B=500,
                            seed="k") == 0.0
    # independent draws of the same series do not cancel
    assert joint_linear_lcb([[(x, cl)], [(x, cl)]], [[1.0], [-1.0]], alpha=0.05, B=500,
                            seed="k") < -0.005
    # a constant series: LCB of -mean is exactly -c
    c = np.full(50, 0.3)
    assert joint_linear_lcb([[(c, cl[:50])]], [[-1.0]], alpha=0.05, B=200,
                            seed="k") == pytest.approx(-0.3, abs=1e-12)
    # signed weights: LCB(2a - b) of two constants
    a = np.full(40, 0.5)
    b = np.full(40, 0.2)
    assert joint_linear_lcb([[(a, cl[:40]), (b, cl[:40])]], [[2.0, -1.0]], alpha=0.05, B=200,
                            seed="k") == pytest.approx(0.8, abs=1e-12)


def test_joint_bootstrap_matches_the_normal_bound_on_iid_data():
    from cascade.laneb_arch.stats import joint_linear_lcb

    rng = np.random.default_rng(2)
    x = rng.normal(0.2, 1.0, 4000)
    lcb = joint_linear_lcb([[(x, [str(i) for i in range(x.size)])]], [[1.0]], alpha=0.05,
                           B=4000, seed="n")
    want = x.mean() - 1.645 * x.std(ddof=1) / math.sqrt(x.size)
    assert abs(lcb - want) < 0.15 * (x.mean() - want)


def test_a_member_missing_from_a_replicate_takes_its_point_mean():
    from cascade.laneb_arch.stats import joint_boot

    x = np.array([1.0, 2.0, 3.0])
    y = np.array([5.0])                                   # only in cluster "c"
    (res,) = joint_boot([[(x, ["a", "b", "c"]), (y, ["c"])]], B=300, seed="z")
    (tx, Tx), (ty, Ty) = res
    assert tx == 2.0 and ty == 5.0 and np.isfinite(Ty).all() and (Ty == 5.0).all()


def test_aug_credit_lcb_is_the_min_credit_combined_statistic():
    from cascade.laneb_arch.stats import aug_credit_lcb

    rng = np.random.default_rng(3)
    lv, pb, ag = _xs(rng, 400, 0.05), _xs(rng, 600, 0.30), _xs(rng, 300, 0.085)
    lcb, t, credit = aug_credit_lcb(_half(*lv), _half(*pb), _half(*ag), w=0.8, div=0.85,
                                    alpha=0.05, B=2000, seed="c")
    assert credit == pytest.approx(min(0.30, 0.085 / 0.85))
    assert t == pytest.approx(0.2 * 0.05 + 0.8 * credit) and lcb < t


def _guard(live, pub, aug, fams=None, **kw):
    from cascade.laneb_arch.stats import aug_guard

    fams = fams or ["tirex"] * len(aug[0])
    return aug_guard(_half(*live), _half(*pub), _half(*aug), fams, TERMS,
                     **{"w": 0.8, "div": 0.85, "seed": "g", "min_windows": 300, **kw})


@pytest.mark.parametrize("name,orig,aug,live", [
    # memtest numbers (2026-12-26): orig edge vs the reference, aug edges per family
    ("3ef32578 memoriser", 0.474, (0.322, 0.046, -0.092), 0.01),
    ("1243358e honest", 0.069, (0.071, 0.049, 0.064), 0.069),
    ("78605efd honest", 0.074, (0.065, 0.020, 0.067), 0.074),
    ("d71f honest", 0.106, (0.100, 0.102, 0.094), 0.106),
])
def test_memtest_pairs_get_the_credit_they_retain(name, orig, aug, live):
    rng = np.random.default_rng(4)
    xa = np.concatenate([_xs(rng, 267, m)[0] for m in aug])
    cl = [f"gift|d{i % 30}" for i in range(xa.size)]
    fams = [f for f in ("tsmix", "tirex", "mvmix") for _ in range(267)]   # the 12-26 families
    g = _guard(_xs(rng, 2000, live), _xs(rng, 2000, orig), (xa, cl), fams)
    assert g.credit == pytest.approx(min(orig, float(np.mean(aug)) / 0.85))
    if name.endswith("memoriser"):
        assert g.credit < 0.25 * orig                     # its public credit collapses
    else:
        assert g.credit >= 0.8 * orig and g.ok            # honest: (nearly) full credit
    assert g.by_family["tsmix"][0] == 267 and set(g.by_family) == set(fams)
    assert g.by_transform == g.by_family                  # one family per copy
    import json
    json.dumps(g.row(), allow_nan=False)


def test_a_sandbagging_memoriser_gains_nothing():
    rng = np.random.default_rng(5)
    live, aug = _xs(rng, 2000, 0.0), _xs(rng, 800, 0.0)
    out = [_guard(live, _xs(rng, 2000, m), aug) for m in (0.45, 0.2, 0.05, 0.02)]
    assert all(g.credit <= 1e-12 and not g.ok for g in out)
    lcbs = [g.aug_combined_lcb for g in out]
    assert max(lcbs) < 0.03                               # never a pass, however it sandbags


def test_the_median_memoriser_with_wide_quantiles_is_caught():
    """Red team: the memorised future in the median and wide quantiles. The
    CRPS term alone shows NO public edge (the old trip-wire never fires);
    the verdict's statistic (0.5 CRPS + 0.5 MASE) does, and its aug copies
    keep none of it."""
    from cascade.laneb_arch.stats import aug_guard

    def fc(ws, noise, spread, seed):
        rng = np.random.default_rng(seed)
        q = np.empty((len(ws), H, 9))
        for i, w in enumerate(ws):
            med = np.asarray(w["target"]) + rng.normal(0, noise, H)
            q[i] = med[:, None] + (LEVELS - 0.5)[None, :] * spread
        return q

    live, pub = windows(80), windows(60, public=True, seed=1)
    aug = windows(300, public=True, seed=2)
    kw = {"statistic": "base_skill", "floor": 0.5, "horizon": H}

    def half(ws, ent, pub_):
        return score_half(ws, fc(ws, 0.3, 0.5, 1), ent, public=pub_,
                          fc_base=fc(ws, 0.3, 0.5, 3), **kw)

    lh = half(live, fc(live, 0.3, 0.5, 1), False)        # exactly the bar on live
    ph = half(pub, fc(pub, 0.0, 3.0, 2), True)            # memorised median, wide spread
    ah = half(aug, fc(aug, 0.3, 3.0, 2), True)            # no memory on the copies
    from cascade.eval.lane_d_scorer import score_window

    crps_only = np.mean([
        (score_window(b, w["target"], w["history"], 1)[0]
         - score_window(e, w["target"], w["history"], 1)[0])
        / score_window(z, w["target"], w["history"], 1)[0]
        for w, b, e, z in zip(pub, fc(pub, 0.3, 0.5, 1), fc(pub, 0.0, 3.0, 2),
                              fc(pub, 0.3, 0.5, 3), strict=True)])
    assert crps_only < 0.02 < float(ph.x.mean())          # CRPS alone misses it
    v = judge(lh, ph, TERMS, seed="s", public_expected=60, public_weight=0.8)
    assert v.passed                                       # the frozen verdict passes it
    g = aug_guard(lh, ph, ah, ["tsmix"] * 300, TERMS, w=0.8, div=0.85, seed="m",
                  min_windows=300)
    assert not g.ok and g.aug_combined_lcb < TERMS.gain_margin and g.credit < 0


def test_aug_guard_needs_enough_windows():
    rng = np.random.default_rng(6)
    with pytest.raises(JobFailed) as e:
        _guard(_xs(rng, 100, 0.1), _xs(rng, 100, 0.1), _xs(rng, 150, 0.1))
    assert e.value.code == "aug_short"


def _passing_verdict():
    live, pub = windows(80), windows(30, public=True, seed=1)
    lh = score_half(live, forecast(live, 0.6, 1), forecast(live, 0.05, 2), horizon=H,
                    public=False, floor=0.5)
    ph = score_half(pub, forecast(pub, 0.3, 3), forecast(pub, 0.1, 4), horizon=H,
                    public=True, floor=0.5)
    v = judge(lh, ph, TERMS, seed="s", public_expected=30)
    assert v.passed
    return v


def _bad_good():
    rng = np.random.default_rng(8)
    bad = _guard(_xs(rng, 2000, 0.0), _xs(rng, 2000, 0.45), _xs(rng, 800, 0.0))
    good = _guard(_xs(rng, 2000, 0.1), _xs(rng, 2000, 0.1), _xs(rng, 800, 0.1))
    assert not bad.ok and good.ok
    return bad, good


def test_shadow_never_changes_passed_and_enforce_blocks_a_pass():
    from cascade.laneb_arch.stats import apply_aug_guard

    v = _passing_verdict()
    bad, good = _bad_good()
    for mode in ("off", "shadow"):
        assert apply_aug_guard(v, [bad], mode) is v
    assert apply_aug_guard(v, [good], "enforce") is v
    assert apply_aug_guard(v, [], "enforce") is v
    out = apply_aug_guard(v, [good, bad], "enforce")      # any bar's guard blocks
    assert not out.passed and "aug combined LCB" in out.guard_reason
    assert out.target_lcb == v.target_lcb                 # only `passed` / the reason move
    failing = entry_fault_verdict("forecast_nonfinite")
    assert apply_aug_guard(failing, [bad], "enforce") is failing
    prior = apply_aug_guard(type(v)(**{**v.__dict__, "guard_reason": "x"}), [bad], "enforce")
    assert prior.guard_reason.startswith("x; aug combined LCB")


def test_every_guarded_row_is_frozen_clean():
    import json

    from cascade.laneb_arch.stats import apply_aug_guard

    v = _passing_verdict()
    bad, good = _bad_good()
    rows = []
    for mode in ("shadow", "enforce"):
        for g in (bad, good):
            out = apply_aug_guard(v, [g], mode)
            rows.append(verdict_row(out, hotkey="hk", uid=3, provenance={
                "code_hash": "c" * 64, "aug_guard": g.row(), "king_aug_guard": good.row(),
                "aug_combined_lcb": g.aug_combined_lcb, "aug_n": 800}))
    rows.append(verdict_row(apply_aug_guard(v, [], "shadow"), hotkey="hk", uid=3,
                            provenance={"aug_guard": {"schema": "laneb-arch-aug/1",
                                                      "mode": "shadow", "ok": None,
                                                      "reason": "aug_short: 3 < 300"},
                                        "king_aug_guard": None}))
    assert [r["passed"] for r in rows] == [True, True, False, True, True]
    for r in rows:
        assert frozen_row_problem(r, TERMS) is None
        json.dumps(r, allow_nan=False)


def test_aug_knobs_round_trip_and_validate(tmp_path, monkeypatch):
    from dataclasses import replace

    import cascade.laneb_arch.config as C
    from cascade.laneb_arch.config import ArchConfig, config_problems, load_arch_config

    d = ArchConfig()
    assert d.aug_guard_mode == "off" and d.aug_windows == 800 and d.aug_credit_div == 0.85
    assert d.aug_families == ("tsmix", "tirex", "mvmix")
    assert d.aug_min_windows == 300 and d.aug_audit_fraction == 0.2
    want = {"aug_guard_mode": "enforce", "aug_windows": 640, "aug_families": ("tirex", "mvmix"),
            "aug_credit_div": 0.9, "aug_min_windows": 200, "aug_audit_fraction": 0.25,
            "public_windows": 2400}
    p = tmp_path / "laneb_arch.toml"
    p.write_text("[lane_b_arch]\npublic_suites = [\"gift\"]\npublic_windows = 2400\n"
                 "aug_guard_mode = \"enforce\"\naug_windows = 640\n"
                 "aug_families = [\"tirex\", \"mvmix\"]\naug_credit_div = 0.9\n"
                 "aug_min_windows = 200\naug_audit_fraction = 0.25\n", encoding="utf-8")
    c = load_arch_config(p)
    assert {k: getattr(c, k) for k in want} == want
    assert isinstance(c.aug_families, tuple)
    base = ArchConfig(public_suites=("gift",), public_windows=2000)
    bad = [({"aug_guard_mode": "on"}, "aug_guard_mode"),
           ({"aug_families": ("tirex", "mix_live")}, "unknown families"),
           ({"aug_families": ("spikes",)}, "unknown families"),
           ({"aug_families": ()}, "aug_families"),
           ({"aug_credit_div": 0.0}, "aug_credit_div"), ({"aug_credit_div": 1.2}, "aug_credit_div"),
           ({"aug_min_windows": 900}, "aug_min_windows must be <= aug_windows"),
           ({"aug_audit_fraction": 0.0}, "aug_audit_fraction"),
           ({"aug_guard_mode": "shadow", "statistic": "log_ratio"}, "base_skill"),
           ({"aug_guard_mode": "enforce", "public_suites": ()}, "public_suites"),
           ({"aug_guard_mode": "shadow", "public_windows": 600}, "public_windows >= 2000")]
    for kw, msg in bad:
        with pytest.raises(ValueError, match=msg):
            replace(base, **kw)
    assert not config_problems(replace(base, aug_credit_div=1.0, aug_guard_mode="shadow"))
    assert not config_problems(ArchConfig(aug_guard_mode="shadow", public_windows=2000))
    assert ArchConfig(public_windows=600).public_windows == 600     # off: no size rule
    monkeypatch.setattr(C, "AUG_MIN_PUBLIC", 10)
    assert not config_problems(ArchConfig(aug_guard_mode="shadow", public_windows=10))
