"""Lane B v2 Track A gates (PLAN §6 rollout step 2): G1 invariants and G2,
the FROZEN satellite checker (890fe6d1, never updated) on v2 receipts.

G2 builds the frozen satellites' own config — their release's
``chain.toml`` plus the go-live overlay draft through their own
``netconfig.validate_overlay`` — and runs their ``check_lane_b`` and
``_lane_b_paid_wins`` (what ``check_weights`` uses to rebuild lane B's pay)
on receipts the CURRENT code produces: a crown, a held king, failing /
charged-loss / inconclusive rows, a vacated king. Each must PASS (a lane B
row FAIL burns lane B's share on every satellite). Two negative controls
prove the harness bites: a passing row left unpaid, and the deployed
``acceptance_from_block = "v2"``.
"""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import tarfile
from dataclasses import replace
from pathlib import Path

import pytest

from cascade.laneb_arch import SLOT
from cascade.laneb_arch.config import ConsensusTerms, arch_slot_problems
from cascade.laneb_arch.crown import fold
from cascade.laneb_arch.jobs import Ledger, job_key
from cascade.laneb_arch.overlay_snapshot import read_overrides
from cascade.shared.lane_b import LaneBState, combined_weights, lane_b_payouts
from cascade.shared.settlement_state import settlement_state, state_digest

REPO = Path(__file__).resolve().parents[3]
FROZEN = "890fe6d1"
DRAFT = REPO / "deploy/overlays/laneb-v2-golive-DRAFT.mainnet.toml"
EFFECTIVE = 9_680_400            # an era start after seq 13's 9676800 (12 h eras)
B1, B2, B3 = EFFECTIVE + 900, EFFECTIVE + 4 * 900, EFFECTIVE + 9 * 900
KD = "d" * 64
N_UIDS = 256
UIDS = {"hk_win": 11, "hk_lose": 12, "hk_fault": 13, "hk_inc": 14, "hk_late": 15}


def _has(release: str) -> None:
    got = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{release}^{{commit}}"],
                         capture_output=True, text=True)
    assert got.returncode == 0, f"release {release} is not in this clone (CI: fetch-depth 0)"


def frozen_tree(tmp: Path) -> Path:
    raw = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", FROZEN, "cascade",
                          "chain.toml"], check=True, capture_output=True).stdout
    dest = tmp / f"frozen-{FROZEN}"
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        tf.extractall(dest, filter="data")
    return dest


FROZEN_CHECK = r"""
import json, sys
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
import cascade
assert cascade.__file__.startswith(sys.argv[1]), cascade.__file__
from cascade.shared.config import load_chain_config
from cascade.shared import netconfig as N
from cascade.audit.checks import check_lane_b, _lane_b_paid_wins
from cascade.shared.lane_b import lane_b_slots
from cascade.shared.lane_c import lane_c_shares
from cascade.shared.era import era_length_blocks
inp = json.load(open(sys.argv[2]))
base = load_chain_config(sys.argv[1] + "/chain.toml")
body = {"protocol": N.PROTOCOL, "network": N.network_identity(base), "seq": 14,
        "prev": "0" * 64, "effective_block": inp["effective"], "overrides": inp["overrides"]}
cfg = N.validate_overlay(base, body)
out = {"slots": list(lane_b_slots(cfg.lane_b)), "gain_margin": cfg.lane_b.gain_margin,
       "acceptance_from_block": cfg.lane_b.acceptance_from_block, "results": []}
for r in inp["receipts"]:
    b = int(r["block"])
    out.setdefault("lane_b_share", lane_c_shares(cfg.lane_b, cfg.lane_c, b)[0])
    out.setdefault("era_blocks", int(era_length_blocks(cfg.round, b)))
    rec = SimpleNamespace(epoch_start_block=b, lane_b=r["rows"], lane_b_pay=r["pay"],
                          state_post=r["post"], manifest=r.get("manifest") or {})
    res = check_lane_b(rec, cfg)
    wins, why = _lane_b_paid_wins(rec, cfg, inp["n_uids"])
    out["results"].append({"name": r["name"], "status": res.status, "detail": res.detail,
                           "paid_wins": [[w.uid, w.domain, w.multiplier] for w in wins],
                           "pay_why": why})
print(json.dumps(out))
"""

TERMS = ConsensusTerms(gain_margin=0.03, alpha=0.05, tau_domain=0.01, tau_public=0.01,
                       min_target_windows=100, min_target_clusters=5, bootstrap_B=10_000)


def _current_cfg(overrides: dict):
    from cascade.shared import netconfig as N
    from cascade.shared.config import load_chain_config

    base = load_chain_config(REPO / "chain.toml")
    body = {"protocol": N.PROTOCOL, "network": N.network_identity(base), "seq": 14,
            "prev": "0" * 64, "effective_block": EFFECTIVE, "overrides": overrides}
    return N.validate_overlay(base, body)


def _row(hotkey, passed, lcb, **kw):
    return {"domain": SLOT, "stage": "verdict", "hotkey": hotkey, "uid": UIDS[hotkey],
            "passed": passed, "target_lcb": lcb, "guard_lcbs": {},
            "public_lcbs": {} if lcb is None else {"public": 0.004}, "guard_reason": "",
            "inconclusive": "", "track": "arch", "code_hash": "c" * 64,
            "image_digest": "ghcr.io/x@sha256:" + "e" * 64, "pod_code_hash": "f" * 64,
            "bar_faults": 0,
            # additive provenance (owner 2026-12-09): replayable draw, the lane D
            # king + cap in force, side channel, window-independence audit
            "pool_sha256": "a" * 64, "draw_seed": 123456789, "window_ids_sha256": "b" * 64,
            "lane_d_digest": KD, "lane_d_king_params": 120_000_000, "param_cap": 132_000_000,
            "side_schema": "laneb-side/1", "side_channels": ["calendar/1", "graph/1"],
            "side_pins_sha256": "c" * 64, "audit_n": 130, "audit_max_rel": 1e-7, **kw}


def _judge(st, settlement, entry, king, row, kind="lane_d"):
    led = Ledger(st)
    k = job_key(settlement, entry, king)
    led.ensure(k, hotkey=row["hotkey"], uid=row["uid"], reveal_ts=100, king_kind=kind)
    led.start(k, max_attempts=3)
    led.judged(k, row)
    return k


def _receipt(name, st, cfg, block, rows, round_id):
    from cascade.shared.era import era_length_blocks
    from cascade.shared.lane_b import lane_b_slots
    from cascade.shared.lane_c import lane_c_shares

    eb = int(era_length_blocks(cfg.round, block))
    pay = {"block": block, "era_blocks": eb,
           "wins": lane_b_payouts(st, block=block, era_blocks=eb, cfg=cfg.lane_b, n_uids=N_UIDS,
                                  uid_of=UIDS, round_cfg=cfg.round)}
    if cfg.lane_c.active(block):
        pay["share"] = lane_c_shares(cfg.lane_b, cfg.lane_c, block)[0]
        pay["slots"] = len(lane_b_slots(cfg.lane_b))
    champ = type("C", (), {"king_hotkey": "kingD", "former_kings": ()})()
    post = settlement_state(champ, lane_b=st)
    rec = {"name": name, "block": block, "rows": rows, "pay": pay, "post": post}
    json.dumps(rec, allow_nan=False)                     # a receipt never carries NaN
    return rec


def _scenario(cfg):
    st = LaneBState()
    recs = []
    e_win, e_lose, e_fault, e_inc, e_late = ("1" * 64, "2" * 64, "3" * 64, "4" * 64, "5" * 64)
    _judge(st, B1, e_win, KD, _row("hk_win", True, 0.051))
    _judge(st, B1, e_lose, KD, _row("hk_lose", True, 0.034))        # passes, not best
    _judge(st, B1, e_fault, KD, _row("hk_fault", False, None,
                                     guard_reason="entry_fault:forecast_nonfinite"))
    _judge(st, B1, e_inc, KD, _row("hk_inc", False, None, inconclusive="floors: 40 windows"))
    rows = fold(st, boundary=B1, round_id="r1", lane_d_king_digest=KD, terms=TERMS)
    recs.append(_receipt("crown", st, cfg, B1, rows, "r1"))
    recs.append(_receipt("held_no_rows", st, cfg, B2, [], "r2"))
    _judge(st, B2 + 900, e_late, e_win, _row("hk_late", False, -0.02, bar_faults=2), "arch")
    rows = fold(st, boundary=B2 + 900, round_id="r3", lane_d_king_digest=KD, terms=TERMS)
    recs.append(_receipt("held_failing_row", st, cfg, B2 + 900, rows, "r3"))
    led = Ledger(st)
    k = job_key(B3, "6" * 64, e_win)
    led.ensure(k, hotkey="hk_late", uid=15, reveal_ts=100, king_kind="arch")
    led.start(k, max_attempts=3)
    led.bar_faulted(k, "child_died")
    rows = fold(st, boundary=B3, round_id="r4", lane_d_king_digest=KD, terms=TERMS)
    recs.append(_receipt("vacated", st, cfg, B3, rows, "r4"))
    return recs


def _run_frozen(tmp_path, overrides, receipts):
    _has(FROZEN)
    tree = frozen_tree(tmp_path)
    p = tmp_path / "input.json"
    p.write_text(json.dumps({"effective": EFFECTIVE, "overrides": overrides,
                             "receipts": receipts, "n_uids": N_UIDS}))
    out = subprocess.run([sys.executable, "-I", "-c", FROZEN_CHECK, str(tree), str(p)],
                         capture_output=True, text=True, cwd=str(tmp_path))
    assert out.returncode == 0, f"the frozen checker crashed: {out.stderr[-3000:]}"
    return json.loads(out.stdout.strip().splitlines()[-1])


# ── G2 ──────────────────────────────────────────────────────────────────────


def test_g2_frozen_check_lane_b_passes_every_v2_receipt(tmp_path):
    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    res = _run_frozen(tmp_path, ov, _scenario(cfg))
    assert res["slots"] == [SLOT] and res["gain_margin"] == 0.03
    assert res["acceptance_from_block"] == 0
    assert abs(res["lane_b_share"] - 0.35) < 1e-12
    by = {r["name"]: r for r in res["results"]}
    for name, r in by.items():
        assert r["status"] == "PASS", (name, r)          # a FAIL burns lane B's share
        assert r["pay_why"] is None, (name, r)
    assert by["crown"]["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]
    assert by["held_no_rows"]["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]
    assert by["vacated"]["paid_wins"] == []


def test_g2_frozen_passes_both_kings_rows_and_a_recheck_vacate(tmp_path):
    """Owner 2026-12-09: a crown judged against BOTH kings (lcb_vs_arch /
    lcb_vs_lane_d, target_lcb = the smaller), a held king after a passed
    defence (no row), and the vacate of a king that lost its re-check against
    the current lane D king: every receipt PASSes the frozen checker."""
    from cascade.laneb_arch.jobs import defence_key

    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    st = LaneBState()
    e_k, e_c = "1" * 64, "2" * 64
    _judge(st, B1, e_k, KD, _row("hk_win", True, 0.05))
    recs = [_receipt("crown_k", st, cfg, B1,
                     fold(st, boundary=B1, round_id="r1", lane_d_king_digest=KD, terms=TERMS),
                     "r1")]
    _judge(st, B2, e_c, e_k, _row("hk_lose", True, 0.041, lcb_vs_arch=0.062,
                                  lcb_vs_lane_d=0.041), "arch")
    recs.append(_receipt("crown_both", st, cfg, B2,
                         fold(st, boundary=B2, round_id="r2", lane_d_king_digest=KD,
                              terms=TERMS), "r2"))
    led = Ledger(st)
    for b, lost in ((B2 + 900, False), (B3, True)):
        k = defence_key(b, e_c, KD)
        led.ensure(k, hotkey="hk_lose", uid=UIDS["hk_lose"], reveal_ts=1, king_kind="lane_d")
        led.start(k, max_attempts=3)
        led.judged(k, {"defence": True, "lost": lost, "inconclusive": "",
                       "lcb_lane_d_over_king": 0.01 if lost else -0.03})
        rows = fold(st, boundary=b, round_id=f"r{b}", lane_d_king_digest=KD, terms=TERMS)
        recs.append(_receipt("recheck_lost" if lost else "recheck_held", st, cfg, b, rows,
                             f"r{b}"))
    res = _run_frozen(tmp_path, ov, recs)
    by = {r["name"]: r for r in res["results"]}
    for name, r in by.items():
        assert r["status"] == "PASS", (name, r)
        assert r["pay_why"] is None, (name, r)
    assert by["crown_both"]["paid_wins"] == [[UIDS["hk_lose"], SLOT, 1.0]]
    assert by["recheck_held"]["paid_wins"] == [[UIDS["hk_lose"], SLOT, 1.0]]
    assert by["recheck_lost"]["paid_wins"] == []


def test_g2_frozen_passes_a_lineage_vacate_and_the_victims_crown(tmp_path):
    """Owner 2026-12-26 (lineage rule B, retrospective): under the pinned
    reference, king K is crowned, beats its victim P, is then vacated as
    ``derived_from_private`` (P's verdict against K voided, P reopened) and
    P is crowned against the reference. The frozen checker reads no vacate
    reason: every receipt PASSes, the vacated settlement pays no lane B win
    (the slot burns) and the voided job emits nothing."""
    from cascade.laneb_arch.crown import VOIDED

    ref = "9" * 64
    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    st = LaneBState()
    e_k, e_p = "1" * 64, "2" * 64
    kw = {"reference_digest": ref}
    _judge(st, B1, e_k, ref, _row("hk_win", True, 0.26, **kw), "reference")
    recs = [_receipt("lineage_crown_k", st, cfg, B1,
                     fold(st, boundary=B1, round_id="r1", lane_d_king_digest="", terms=TERMS,
                          reference_digest=ref), "r1")]
    kp = _judge(st, B2, e_p, e_k, _row("hk_lose", False, 0.01, **kw), "arch")
    recs.append(_receipt("lineage_victim_loses", st, cfg, B2,
                         fold(st, boundary=B2, round_id="r2", lane_d_king_digest="",
                              terms=TERMS, reference_digest=ref), "r2"))
    Ledger(st).record_lineage_vacate(e_k, settlement=B2 + 900, hotkey="hk_win",
                                     coldkey="ckK", uid=UIDS["hk_win"], reveal_ts=1,
                                     record={"code": "derived_from_private", "parent": e_p})
    rows = fold(st, boundary=B3, round_id="r3", lane_d_king_digest="", terms=TERMS,
                reference_digest=ref)
    assert [r.get("vacated") for r in rows] == ["derived_from_private"]
    assert st.arch_jobs[kp]["voided"] == VOIDED
    recs.append(_receipt("lineage_vacated", st, cfg, B3, rows, "r3"))
    _judge(st, B3 + 900, e_p, ref, _row("hk_lose", True, 0.36, **kw), "reference")
    rows = fold(st, boundary=B3 + 900, round_id="r4", lane_d_king_digest="", terms=TERMS,
                reference_digest=ref)
    assert [r.get("job_key", "").split(":")[1] for r in rows] == [e_p]   # nothing voided folds
    recs.append(_receipt("lineage_victim_crowned", st, cfg, B3 + 900, rows, "r4"))
    res = _run_frozen(tmp_path, ov, recs)
    by = {r["name"]: r for r in res["results"]}
    for name, r in by.items():
        assert r["status"] == "PASS", (name, r)          # a FAIL burns lane B's share
        assert r["pay_why"] is None, (name, r)
    assert by["lineage_crown_k"]["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]
    assert by["lineage_victim_loses"]["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]
    assert by["lineage_vacated"]["paid_wins"] == []
    assert by["lineage_victim_crowned"]["paid_wins"] == [[UIDS["hk_lose"], SLOT, 1.0]]


def test_g2_negative_control_an_unpaid_passing_row_fails(tmp_path):
    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    st = LaneBState()
    _judge(st, B1, "1" * 64, KD, _row("hk_win", True, 0.05))
    fold(st, boundary=B1, round_id="r1", lane_d_king_digest=KD, terms=TERMS)
    bogus = _row("hk_lose", True, 0.06)                  # passed, but nobody crowned it
    rec = _receipt("unpaid_pass", st, cfg, B2, [bogus], "r2")
    res = _run_frozen(tmp_path, ov, [rec])
    assert res["results"][0]["status"] == "FAIL"


def test_g2_negative_control_the_deployed_acceptance_block_burns(tmp_path):
    """PLAN §2.1: without acceptance_from_block = 0 every v2 payout burns."""
    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    recs = _scenario(cfg)[:1]
    bad = json.loads(json.dumps(ov))
    del bad["lane_b"]["acceptance_from_block"]           # falls back to chain.toml's "v2"
    res = _run_frozen(tmp_path, bad, recs)
    assert res["acceptance_from_block"] > 0
    assert res["results"][0]["status"] == "FAIL"


def _aug_rows():
    """Owner 2026-12-26 augmentation guard rows, built by the CURRENT code
    (stats.aug_guard / apply_aug_guard / verdict_row): a shadow pass carrying
    a FAILING guard, an enforce pass the guard turned into a fail, an
    enforce pass with a passing guard, and a challenger to the arch king
    with the king's own retention."""
    import numpy as np

    from cascade.laneb_arch.stats import (
        HalfScores,
        Verdict,
        apply_aug_guard,
        aug_guard,
        verdict_row,
    )

    def half(n, m, seed):
        z = np.random.default_rng(seed).normal(0, 0.15, n)
        return HalfScores(z - z.mean() + m, [f"gift|d{i % 30}" for i in range(n)], 0, 0,
                          "base_skill")

    # owner 2026-12-28: the labels of REAL copies (augment_windows, the 12-26
    # families, one per copy) on 800 synthetic withheld public windows
    from cascade.laneb_arch.augment import augment_windows

    rng = np.random.default_rng(5)
    pub = [{"window_id": f"time:d{i % 4}#{i}:300:h24", "source": "time", "family": f"d{i % 4}",
            "pool_series_id": f"time:d{i % 4}#{i}", "seasonal_period": 1, "h": 24,
            "history": 5 + rng.normal(0, 1, (2, 300) if i % 5 == 0 else 300),
            "target": 5 + rng.normal(0, 1, (2, 24) if i % 5 == 0 else 24)} for i in range(800)]
    made = augment_windows(pub, pub, block_hash="0x" + "11" * 32, settlement=1,
                           families=("tsmix", "tirex", "mvmix"))
    fams = [w["aug_family"] for w in made]
    assert len(fams) == 800 and set(fams) == {"tsmix", "tirex", "mvmix"}

    def guard(live, pub, aug, mode):
        return aug_guard(half(2000, live, 1), half(2000, pub, 2), half(800, aug, 3),
                         fams, TERMS, w=0.8, div=0.85, seed="g2",
                         min_windows=300, mode=mode)

    def row(hotkey, lcb, g, mode, king=None):
        v = Verdict(True, lcb, 0.05, 0.004, 0.05, 300, 12, 600, "", "")
        prov = {k: val for k, val in _row(hotkey, True, lcb).items()
                if k not in verdict_row(v, hotkey=hotkey, uid=1, provenance={})}
        prov.update(aug_n=800, aug_guard=g.row(), aug_combined_lcb=g.aug_combined_lcb,
                    king_aug_guard=king)
        return verdict_row(apply_aug_guard(v, [g], mode), hotkey=hotkey, uid=UIDS[hotkey],
                           provenance=prov)

    bad = {m: guard(0.0, 0.45, 0.0, m) for m in ("shadow", "enforce")}
    good = guard(0.1, 0.1, 0.1, "enforce")
    assert not bad["shadow"].ok and not bad["enforce"].ok and good.ok
    return {"shadow_pass": row("hk_win", 0.051, bad["shadow"], "shadow"),
            "enforce_blocked": row("hk_lose", 0.06, bad["enforce"], "enforce"),
            "enforce_pass": row("hk_inc", 0.04, good, "enforce"),
            "vs_king_blocked": row("hk_late", 0.07, bad["enforce"], "enforce",
                                   king=good.row())}


def test_g2_frozen_passes_aug_guarded_rows(tmp_path):
    """Owner 2026-12-26 (satellites never update): the augmentation guard is
    main-only, only ever turns a pass into a fail and adds row fields, so
    every guarded receipt must PASS the frozen checker and pay the crowned
    shadow/enforce passes only."""
    from cascade.laneb_arch.stats import frozen_row_problem

    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    r = _aug_rows()
    for x in r.values():                                  # the 2026-12-28 family labels
        assert set(x["aug_guard"]["by_family"]) == {"tsmix", "tirex", "mvmix"}
    assert r["shadow_pass"]["passed"] and not r["enforce_blocked"]["passed"]
    assert "aug combined LCB" in r["enforce_blocked"]["guard_reason"]
    for x in r.values():
        assert frozen_row_problem(x, TERMS) is None
    st = LaneBState()
    _judge(st, B1, "1" * 64, KD, r["shadow_pass"])
    _judge(st, B1, "2" * 64, KD, r["enforce_blocked"])
    recs = [_receipt("aug_crown", st, cfg, B1,
                     fold(st, boundary=B1, round_id="r1", lane_d_king_digest=KD, terms=TERMS),
                     "r1")]
    _judge(st, B2, "4" * 64, "1" * 64, r["vs_king_blocked"], "arch")
    recs.append(_receipt("aug_held", st, cfg, B2,
                         fold(st, boundary=B2, round_id="r2", lane_d_king_digest=KD,
                              terms=TERMS), "r2"))
    _judge(st, B3, "3" * 64, "1" * 64, r["enforce_pass"], "arch")
    recs.append(_receipt("aug_dethrone", st, cfg, B3,
                         fold(st, boundary=B3, round_id="r3", lane_d_king_digest=KD,
                              terms=TERMS), "r3"))
    res = _run_frozen(tmp_path, ov, recs)
    by = {x["name"]: x for x in res["results"]}
    for name, x in by.items():
        assert x["status"] == "PASS", (name, x)
        assert x["pay_why"] is None, (name, x)
    assert by["aug_crown"]["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]
    assert by["aug_held"]["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]
    assert by["aug_dethrone"]["paid_wins"] == [[UIDS["hk_inc"], SLOT, 1.0]]


def test_g2_frozen_passes_rows_judged_on_lane_b_s_own_live_rules(tmp_path):
    """Owner 2026-12-28 (lane B: more live target windows; satellites never
    update): rows judged on lane B's own live rules (32-point sub-daily
    short band, 168 h over-lag limit, lane B's own unfiltered pool) carry
    the rules as an additive ``live_rules`` field and a draw of up to
    ``live_windows`` (2000) windows. The frozen checker never re-derives the
    draw (it reads the row's verdict fields only): every receipt PASSes and
    the crown is paid."""
    from types import SimpleNamespace

    from cascade.laneb_arch.config import ArchConfig
    from cascade.laneb_arch.stats import Verdict, frozen_row_problem, verdict_row
    from cascade.laneb_arch.windows import live_rules_record

    rules = {**live_rules_record(ArchConfig(), SimpleNamespace(max_mirror_lag_hours=6.0)),
             "pool": "lane_b"}
    assert rules["short_horizons"] == {"daily": 32, "subdaily": 32}

    def row(hotkey, passed, lcb, n_live, inconclusive=""):
        v = Verdict(passed, lcb, 0.05 if lcb is not None else None,
                    0.004 if lcb is not None else None, 0.05 if lcb is not None else None,
                    n_live, 400, 3000, inconclusive, "", live_lcb=lcb, public_weight=0.8)
        prov = {k: val for k, val in _row(hotkey, passed, lcb).items()
                if k not in verdict_row(v, hotkey=hotkey, uid=1, provenance={})}
        prov["live_rules"] = rules
        return verdict_row(v, hotkey=hotkey, uid=UIDS[hotkey], provenance=prov)

    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    rows = {"win": row("hk_win", True, 0.051, 2000), "lose": row("hk_lose", False, 0.01, 1736),
            "inc": row("hk_inc", False, None, 312, inconclusive="floors: 312 windows")}
    for r in rows.values():
        assert r["live_rules"] == rules and frozen_row_problem(r, TERMS) is None
    st = LaneBState()
    _judge(st, B1, "1" * 64, KD, rows["win"])
    _judge(st, B1, "2" * 64, KD, rows["lose"])
    _judge(st, B1, "4" * 64, KD, rows["inc"])
    recs = [_receipt("live_rules_crown", st, cfg, B1,
                     fold(st, boundary=B1, round_id="r1", lane_d_king_digest=KD, terms=TERMS),
                     "r1")]
    recs.append(_receipt("live_rules_held", st, cfg, B2, [], "r2"))
    res = _run_frozen(tmp_path, ov, recs)
    by = {x["name"]: x for x in res["results"]}
    for name, x in by.items():
        assert x["status"] == "PASS", (name, x)
        assert x["pay_why"] is None, (name, x)
    assert by["live_rules_crown"]["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]
    assert by["live_rules_held"]["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]


def _disguised_rows():
    """Rows the ENFORCE verdict signs (owner 2026-12-28 ~23:40): the
    disguised public half's verdict (laneb_arch/disguise.judge_disguised)
    in the frozen single-target row, a pass and a memoriser's fail."""
    import numpy as np

    from cascade.laneb_arch.disguise import judge_disguised
    from cascade.laneb_arch.stats import HalfScores, verdict_row

    rng = np.random.default_rng(11)

    def half(m, n, k, pre):
        return HalfScores(rng.normal(m, 0.05, n), [f"{pre}{i % k}" for i in range(n)], 0, 0,
                          "base_skill")

    out = {}
    for name, hk, dm in (("dis_pass", "hk_win", 0.09), ("dis_memoriser", "hk_lose", -0.08)):
        fams = {f: half(dm, 120, 12, "s|d") for f in ("tsmix", "tirex", "mvmix")}
        v, _st = judge_disguised(half(0.05, 200, 20, "l"), fams, TERMS, seed=name,
                                 public_weight=0.8, live_guard_tau=0.01,
                                 families=("tsmix", "tirex", "mvmix"), min_per_family=100)
        row = verdict_row(v, hotkey=hk, uid=UIDS[hk], provenance={
            k: x for k, x in _row(hk, True, 0.05).items()
            if k not in verdict_row(v, hotkey=hk, uid=1, provenance={})})
        out[name] = row
    return out


def test_g2_frozen_passes_the_disguised_verdict_rows(tmp_path):
    """Satellites never update: the enforce verdict's rows (target_lcb /
    public_lcbs from the disguised half) PASS the frozen checker and pay
    exactly the crowned pass."""
    from cascade.laneb_arch.stats import frozen_row_problem

    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    r = _disguised_rows()
    assert r["dis_pass"]["passed"] and not r["dis_memoriser"]["passed"]
    for x in r.values():
        assert frozen_row_problem(x, TERMS) is None
    st = LaneBState()
    _judge(st, B1, "1" * 64, KD, r["dis_pass"])
    _judge(st, B1, "2" * 64, KD, r["dis_memoriser"])
    rows = fold(st, boundary=B1, round_id="r1", lane_d_king_digest=KD, terms=TERMS)
    res = _run_frozen(tmp_path, ov, [_receipt("dis_crown", st, cfg, B1, rows, "r1")])
    (x,) = res["results"]
    assert x["status"] == "PASS" and x["pay_why"] is None, x
    assert x["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]


def test_g2_frozen_passes_crowns_judged_at_the_corrected_alpha(tmp_path):
    """Owner 2026-12-31 (``multiplicity_cap``): the crown LCB at ``alpha / m``
    (m = 10) in the disguise duel and the plain path. The frozen 890fe6d1
    single-target check re-derives nothing from ``alpha`` (``passed =>
    target_lcb >= gain_margin`` and the guard LCBs only), so the stricter
    rows keep the frozen shape with no new field, a borderline challenger
    that the correction fails is a plain failing row, and every receipt
    PASSes and pays exactly the corrected crown."""
    import numpy as np

    from cascade.laneb_arch.disguise import judge_disguised
    from cascade.laneb_arch.stats import HalfScores, frozen_row_problem, judge, verdict_row

    a10 = TERMS.alpha / 10

    def half(rng, m, n, k, pre):
        return HalfScores(rng.normal(m, 0.1, n), [f"{pre}{i % k}" for i in range(n)], 0, 0,
                          "base_skill")

    def plain(m, ca):
        rng = np.random.default_rng(1)
        lh, ph = half(rng, m, 200, 20, "l"), half(rng, m, 120, 12, "p")
        return judge(lh, ph, TERMS, seed="g2m", public_expected=120, public_weight=0.8,
                     live_guard_tau=0.01, crown_alpha=ca)

    def dis(m, ca):
        rng = np.random.default_rng(1)
        lh = half(rng, m, 200, 20, "l")
        half(rng, m, 120, 12, "p")                  # the plain public half's draw
        fams = {f: half(rng, m, 120, 12, "s|d") for f in ("tsmix", "tirex")}
        return judge_disguised(lh, fams, TERMS, seed="g2m", public_weight=0.8,
                               live_guard_tau=0.01, families=("tsmix", "tirex"),
                               min_per_family=100, margin=0.03, crown_alpha=ca)[0]

    def row(v, hk):
        base = verdict_row(v, hotkey=hk, uid=UIDS[hk], provenance={})
        return verdict_row(v, hotkey=hk, uid=UIDS[hk], provenance={
            k: x for k, x in _row(hk, True, 0.05).items() if k not in base})

    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    recs = []
    for name, fn, border, strong in (("plain", plain, 0.06, 0.10), ("dis", dis, 0.037, 0.10)):
        assert fn(border, None).passed and not fn(border, a10).passed   # the correction bites
        r_win, r_lose = row(fn(strong, a10), "hk_win"), row(fn(border, a10), "hk_lose")
        assert r_win["passed"] and not r_lose["passed"]
        assert r_lose["target_lcb"] < TERMS.gain_margin
        for x in (r_win, r_lose):
            assert frozen_row_problem(x, TERMS) is None
            assert not [k for k in x if "multiplicity" in k or "alpha" in k]
            json.dumps(x, allow_nan=False)
        st = LaneBState()
        _judge(st, B1, "1" * 64, KD, r_win)
        _judge(st, B1, "2" * 64, KD, r_lose)
        rows = fold(st, boundary=B1, round_id="r1", lane_d_king_digest=KD, terms=TERMS)
        recs.append(_receipt(f"{name}_corrected_crown", st, cfg, B1, rows, "r1"))
        # the borderline row alone: nothing crowned, the slot stays vacant
        st = LaneBState()
        _judge(st, B1, "2" * 64, KD, r_lose)
        rows = fold(st, boundary=B1, round_id="r1", lane_d_king_digest=KD, terms=TERMS)
        recs.append(_receipt(f"{name}_corrected_fail", st, cfg, B1, rows, "r1"))
    res = _run_frozen(tmp_path, ov, recs)
    by = {x["name"]: x for x in res["results"]}
    assert len(by) == 4
    for name, x in by.items():
        assert x["status"] == "PASS", (name, x)
        assert x["pay_why"] is None, (name, x)
        want = [[UIDS["hk_win"], SLOT, 1.0]] if name.endswith("crown") else []
        assert x["paid_wins"] == want, (name, x)


def test_g2_frozen_passes_a_restore_into_the_vacant_slot_and_the_next_challenger(tmp_path):
    """Owner direction 2026-12-29 ~00:20: the slot is VACANT (the sitting
    king could not run and was vacated); the replay's survivor K1 is
    RESTORED through the fold with its ORIGINAL crown block (a ``stale``
    info row carries the record), and the queue is then judged against it:
    the restore receipt and the first receipt judging a challenger against
    the restored king both PASS the frozen checker and pay exactly that."""
    from cascade.laneb_arch import disguise as DR

    ref = "9" * 64
    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    st = LaneBState()
    e1, e2, ec, ed = "1" * 64, "2" * 64, "3" * 64, "4" * 64
    kw = {"reference_digest": ref}
    _judge(st, B1, e1, ref, _row("hk_win", True, 0.05, **kw), "reference")
    fold(st, boundary=B1, round_id="r1", lane_d_king_digest="", terms=TERMS,
         reference_digest=ref)
    _judge(st, B2, e2, e1, _row("hk_lose", True, 0.06, **kw), "arch")
    recs = [_receipt("k2_crowned", st, cfg, B2,
                     fold(st, boundary=B2, round_id="r2", lane_d_king_digest="", terms=TERMS,
                          reference_digest=ref), "r2")]
    led = Ledger(st)                          # K2 cannot run on a job: vacated
    k = job_key(B2 + 900, "6" * 64, e2)
    led.ensure(k, hotkey="hk_late", uid=15, reveal_ts=100, king_kind="arch")
    led.start(k, max_attempts=3)
    led.bar_faulted(k, "batch_coupled")
    recs.append(_receipt("k2_vacated", st, cfg, B2 + 1800,
                         fold(st, boundary=B2 + 1800, round_id="r3", lane_d_king_digest="",
                              terms=TERMS, reference_digest=ref), "r3"))
    assert SLOT not in st.wins
    flip = B2 + 2700
    DR.begin(st, settlement=flip, genesis=ref)
    DR.decide(st, settlement=flip, outcome={"survivor": e1, "passed": [e1], "failed": [e2],
                                            "steps": []})
    rows = fold(st, boundary=flip + 900, round_id="r4", lane_d_king_digest="", terms=TERMS,
                reference_digest=ref)
    assert len(rows) == 1 and rows[0]["stale_reason"] == DR.INFO
    assert st.wins[SLOT].rebased_pointer == e1 and st.wins[SLOT].merge_block == B1
    recs.append(_receipt("restored", st, cfg, flip + 900, rows, "r4"))
    # the queue, judged against the RESTORED king: a fail, then a crown
    _judge(st, flip + 900, ec, e1, _row("hk_inc", False, -0.01, **kw), "arch")
    recs.append(_receipt("vs_restored_fail", st, cfg, flip + 1800,
                         fold(st, boundary=flip + 1800, round_id="r5", lane_d_king_digest="",
                              terms=TERMS, reference_digest=ref), "r5"))
    _judge(st, flip + 1800, ed, e1, _row("hk_late", True, 0.07, **kw), "arch")
    recs.append(_receipt("vs_restored_crown", st, cfg, flip + 2700,
                         fold(st, boundary=flip + 2700, round_id="r6", lane_d_king_digest="",
                              terms=TERMS, reference_digest=ref), "r6"))
    res = _run_frozen(tmp_path, ov, recs)
    by = {r["name"]: r for r in res["results"]}
    for name, r in by.items():
        assert r["status"] == "PASS", (name, r)
        assert r["pay_why"] is None, (name, r)
    assert by["k2_vacated"]["paid_wins"] == []
    assert by["restored"]["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]
    assert by["vs_restored_fail"]["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]
    assert by["vs_restored_crown"]["paid_wins"] == [[UIDS["hk_late"], SLOT, 1.0]]


@pytest.mark.parametrize("outcome", ["reinstate", "reopen", "kept", "shadow"])
def test_g2_frozen_passes_the_disguise_retro_outcomes(tmp_path, outcome):
    """Owner 2026-12-28 ~23:40: the one-time retro replay. K1 beat the
    reference, K2 beat K1. ``reinstate``: the replay keeps K1 only, so K2 is
    vacated (``disguise_retro_failed``) and K1 returns with its ORIGINAL
    crown block; ``reopen``: no crown survives, the slot burns; ``kept``: K2
    survives (an info row, K2 still paid); ``shadow``: no run record, so
    the fold (and the receipt) is the off one. A challenger judged against
    K2 before the fold folds stale when K2 is gone. Every receipt PASSes
    the frozen checker and pays exactly that."""
    from cascade.laneb_arch import disguise as DR

    ref = "9" * 64
    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    st = LaneBState()
    e1, e2, ec = "1" * 64, "2" * 64, "3" * 64
    kw = {"reference_digest": ref}
    _judge(st, B1, e1, ref, _row("hk_win", True, 0.05, **kw), "reference")
    fold(st, boundary=B1, round_id="r1", lane_d_king_digest="", terms=TERMS,
         reference_digest=ref)
    _judge(st, B2, e2, e1, _row("hk_lose", True, 0.06, **kw), "arch")
    recs = [_receipt("k2_crowned", st, cfg, B2,
                     fold(st, boundary=B2, round_id="r2", lane_d_king_digest="", terms=TERMS,
                          reference_digest=ref), "r2")]
    flip = B2 + 900
    if outcome != "shadow":
        DR.begin(st, settlement=flip, genesis=ref)
        surv = {"reinstate": e1, "reopen": ref, "kept": e2}[outcome]
        DR.decide(st, settlement=flip, outcome={
            "survivor": surv, "passed": [d for d in (e1, e2) if d == surv],
            "failed": [d for d in (e1, e2) if d != surv], "steps": []})
    # a challenger judged against K2 before the outcome was folded
    _judge(st, flip, ec, e2, _row("hk_inc", False, -0.01, **kw), "arch")
    rows = fold(st, boundary=B3, round_id="r3", lane_d_king_digest="", terms=TERMS,
                reference_digest=ref)
    json.dumps(rows, allow_nan=False)
    recs.append(_receipt(outcome, st, cfg, B3, rows, "r3"))
    res = _run_frozen(tmp_path, ov, recs)
    by = {r["name"]: r for r in res["results"]}
    for name, r in by.items():
        assert r["status"] == "PASS", (name, r)          # a FAIL burns lane B's share
        assert r["pay_why"] is None, (name, r)
    assert by["k2_crowned"]["paid_wins"] == [[UIDS["hk_lose"], SLOT, 1.0]]
    info = [r for r in rows if DR.INFO in r]
    chal = next(r for r in rows if r.get("job_key", "").split(":")[1:2] == [ec])
    if outcome == "shadow":
        assert info == [] and DR.run_record(st) is None
        assert chal["stage"] == "verdict"
        assert by["shadow"]["paid_wins"] == [[UIDS["hk_lose"], SLOT, 1.0]]
        return
    assert len(info) == 1 and info[0]["stage"] == "stale" and not info[0]["passed"]
    assert DR.run_record(st)["state"] == DR.APPLIED
    if outcome == "kept":
        assert info[0]["stale_reason"] == DR.INFO and "vacated" not in info[0]
        assert by["kept"]["paid_wins"] == [[UIDS["hk_lose"], SLOT, 1.0]]
        return
    assert info[0]["vacated"] == DR.VACATE and info[0]["king_digest"] == e2
    assert chal["stage"] == "stale" and chal["passed"] is False
    if outcome == "reinstate":
        assert info[0][DR.INFO]["reinstated"] == e1
        assert st.wins[SLOT].rebased_pointer == e1 and st.wins[SLOT].merge_block == B1
        assert by["reinstate"]["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]
    else:
        assert SLOT not in st.wins
        assert by["reopen"]["paid_wins"] == []


def test_g2_frozen_passes_the_owner_reinstate_receipt_and_the_next_one(tmp_path):
    """Owner 2026-12-29 ~04:15 ("Put uid 209 back as lane B king ... hold
    challenger queue"): K1 holds the slot; a batch_coupled bar fault (the
    old routing-flip check) vacates it; ``[lane_b_arch] reinstate_king``
    restores K1's ORIGINAL crown at the next fold while ``judging_paused``
    stays on (a ``stale`` info row, the held slot); the following receipt
    (still paused, a judged challenger row held) pays K1 in full; after
    unpause the held row folds against K1. Every receipt PASSes the frozen
    checker and pays exactly K1's uid."""
    from cascade.laneb_arch import reinstate as RI

    ref = "9" * 64
    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    st = LaneBState()
    e1, ec = "1" * 64, "3" * 64
    kw = {"reference_digest": ref}
    _judge(st, B1, e1, ref, _row("hk_win", True, 0.16, **kw), "reference")
    recs = [_receipt("k1_crowned", st, cfg, B1,
                     fold(st, boundary=B1, round_id="r1", lane_d_king_digest="", terms=TERMS,
                          reference_digest=ref), "r1")]
    led = Ledger(st)                          # a routing flip on a challenger's job
    k = job_key(B2, "6" * 64, e1)
    led.ensure(k, hotkey="hk_late", uid=15, reveal_ts=100, king_kind="arch")
    led.start(k, max_attempts=3)
    led.bar_faulted(k, "batch_coupled")
    recs.append(_receipt("k1_vacated", st, cfg, B2 + 900,
                         fold(st, boundary=B2 + 900, round_id="r2", lane_d_king_digest="",
                              terms=TERMS, reference_digest=ref, paused=True), "r2"))
    assert SLOT not in st.wins
    _judge(st, B2 + 900, ec, e1, _row("hk_inc", False, -0.01, **kw), "arch")   # held
    at = B2 + 1800
    rows = fold(st, boundary=at, round_id="r3", lane_d_king_digest="", terms=TERMS,
                reference_digest=ref, paused=True, reinstate=e1)
    assert len(rows) == 1 and rows[0]["stale_reason"] == RI.REASON
    assert st.wins[SLOT].rebased_pointer == e1 and st.wins[SLOT].merge_block == B1
    recs.append(_receipt("reinstated", st, cfg, at, rows, "r3"))
    recs.append(_receipt("held_paused", st, cfg, at + 900,
                         fold(st, boundary=at + 900, round_id="r4", lane_d_king_digest="",
                              terms=TERMS, reference_digest=ref, paused=True,
                              reinstate=e1), "r4"))
    recs.append(_receipt("unpaused_held_row", st, cfg, at + 1800,
                         fold(st, boundary=at + 1800, round_id="r5", lane_d_king_digest="",
                              terms=TERMS, reference_digest=ref, reinstate=e1), "r5"))
    assert recs[-1]["rows"][0]["stage"] == "verdict"
    res = _run_frozen(tmp_path, ov, recs)
    by = {r["name"]: r for r in res["results"]}
    for name, r in by.items():
        assert r["status"] == "PASS", (name, r)          # a FAIL burns lane B's share
        assert r["pay_why"] is None, (name, r)
    assert by["k1_vacated"]["paid_wins"] == []
    for name in ("k1_crowned", "reinstated", "held_paused", "unpaused_held_row"):
        assert by[name]["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]], name
    # the weights put lane B's whole share on the restored king's uid
    w = combined_weights([1], N_UIDS, king_decay=1.0, burn_uid=0, state=st, block=at,
                         era_blocks=int(recs[2]["pay"]["era_blocks"]), cfg=cfg.lane_b,
                         uid_of=UIDS)
    assert w[UIDS["hk_win"]] > 0 and all(
        x == 0 for u, x in enumerate(w) if u not in (1, 0, UIDS["hk_win"]))


def test_g1_validator_hands_the_reinstate_knob_to_the_fold(tmp_path):
    """``[lane_b_arch] reinstate_king`` in the validator's laneb_arch.toml
    (with ``judging_paused = true``) reaches the fold: the vacated king is
    restored once, a receipt row carries the record."""
    import contextlib
    from types import SimpleNamespace

    from cascade.laneb_arch import reinstate as RI
    from cascade.shared.lane_b import DomainWin
    from cascade.validator.lane_b import LaneBMixin

    k1 = "1" * 64
    cfg = _current_cfg(read_overrides(DRAFT))
    (tmp_path / "laneb_arch.toml").write_text(
        '[lane_b_arch]\nenabled = true\njudging_paused = true\n'
        f'reinstate_king = "{k1}"\nreinstate_reason = "test"\n'
        'pod_image = "ghcr.io/x@sha256:' + "e" * 64 + '"\n'
        '[lane_b_arch.base_model]\nrepo = "amazon/chronos-3-small"\n'
        'runtime = "ghcr.io/x/chronos3@sha256:' + "f" * 64 + '"\n'
        '[lane_b_arch.base_model.files]\n"model.safetensors" = "' + "c" * 64 + '"\n')
    (tmp_path / "lane_d_state.json").write_text(json.dumps({"king": {"digest": KD}}))

    class Stub(LaneBMixin):
        _lane_b_state = None

        def _settlement_cfg(self, block):
            return contextlib.nullcontext()

    s = Stub()
    s.cfg = SimpleNamespace(lane_b=cfg.lane_b,
                            validator=SimpleNamespace(state_db_path=str(tmp_path / "v.db")))
    st = s._lane_b()
    st.history.append(DomainWin(domain=SLOT, hotkey="hk_win", uid=11, round_id="r0",
                                merge_block=B1, gen_ref="c", target_lcb=0.16,
                                rebased_pointer=k1, king_pointer=KD, targets=(SLOT,)))
    rows = s._laneb_arch_fold("r2", B2)
    assert [r.get("stale_reason") for r in rows] == [RI.REASON]
    assert rows[0][RI.FIELD]["reason"] == "test"
    assert st.wins[SLOT].rebased_pointer == k1 and st.wins[SLOT].merge_block == B1
    assert s._laneb_arch_fold("r3", B3) == []            # one shot


# ── G1 invariants ───────────────────────────────────────────────────────────


def test_g1_the_draft_is_the_one_slot_layout():
    cfg = _current_cfg(read_overrides(DRAFT))
    assert arch_slot_problems(cfg.lane_b) == []


def test_g1_the_arch_king_holds_the_full_lane_b_share():
    cfg = _current_cfg(read_overrides(DRAFT))
    st = LaneBState()
    _judge(st, B1, "1" * 64, KD, _row("hk_win", True, 0.05))
    fold(st, boundary=B1, round_id="r1", lane_d_king_digest=KD, terms=TERMS)
    lb = replace(cfg.lane_b, share=0.35)
    vec = combined_weights([0], N_UIDS, king_decay=1.0, burn_uid=0, state=st, block=B2,
                           era_blocks=3600, cfg=lb, uid_of=UIDS)
    assert abs(vec[UIDS["hk_win"]] - 0.35) < 1e-12
    assert abs(sum(vec) - 1.0) < 1e-12


def test_g1_the_ledger_never_moves_the_settlement_state_digest():
    st = LaneBState()
    champ = type("C", (), {"king_hotkey": "k", "former_kings": ()})()
    before = state_digest(settlement_state(champ, lane_b=st))
    led = Ledger(st)
    k = job_key(B1, "1" * 64, KD)
    led.ensure(k, hotkey="hk_win", uid=11, reveal_ts=1, king_kind="lane_d")
    led.start(k, max_attempts=3)
    assert state_digest(settlement_state(champ, lane_b=st)) == before


def test_g1_validator_skips_v1_expert_judging_on_the_arch_layout():
    from types import SimpleNamespace

    from cascade.validator.lane_b import LaneBMixin

    class Stub(LaneBMixin):
        def _epoch_start_block(self, m):
            return B1

    s = Stub()
    s.cfg = SimpleNamespace(lane_b=SimpleNamespace(domains=(SLOT,)))
    m = SimpleNamespace(round_id="77", expert_manifest_sha256="ab" * 32)
    r = s._lane_b_judge_experts(m)
    assert r.rows == [] and r.judgements == []


def test_g1_validator_fold_is_off_without_the_knob_file(tmp_path):
    from types import SimpleNamespace

    from cascade.validator.lane_b import LaneBMixin

    s = LaneBMixin()
    s.cfg = SimpleNamespace(validator=SimpleNamespace(state_db_path=str(tmp_path / "v.db")))
    assert s._laneb_arch_fold("r", B1) == []


def test_g1_validator_folds_on_the_arch_layout(tmp_path):
    import contextlib
    from types import SimpleNamespace

    from cascade.validator.lane_b import LaneBMixin

    cfg = _current_cfg(read_overrides(DRAFT))
    (tmp_path / "laneb_arch.toml").write_text(
        '[lane_b_arch]\nenabled = true\npod_image = "ghcr.io/x@sha256:' + "e" * 64 + '"\n'
        '[lane_b_arch.base_model]\nrepo = "amazon/chronos-3-small"\n'
        'runtime = "ghcr.io/x/chronos3@sha256:' + "f" * 64 + '"\n'
        '[lane_b_arch.base_model.files]\n"model.safetensors" = "' + "c" * 64 + '"\n')
    (tmp_path / "lane_d_state.json").write_text(json.dumps({"king": {"digest": KD}}))

    class Stub(LaneBMixin):
        _lane_b_state = None

        def _settlement_cfg(self, block):
            return contextlib.nullcontext()

    s = Stub()
    s.cfg = SimpleNamespace(lane_b=cfg.lane_b,
                            validator=SimpleNamespace(state_db_path=str(tmp_path / "v.db")))
    st = s._lane_b()
    _judge(st, B1, "1" * 64, KD, _row("hk_win", True, 0.05))
    rows = s._laneb_arch_fold("r1", B1)
    assert len(rows) == 1 and rows[0]["crowned"] and st.wins[SLOT].merge_block == B1
    bad = SimpleNamespace(**{**vars(s.cfg)})
    bad.lane_b = replace(cfg.lane_b, acceptance_from_block=9)
    s2 = Stub()
    s2.cfg = bad
    s2._laneb_arch_rt = s._laneb_arch_rt
    _judge(s2._lane_b(), B2, "2" * 64, KD, _row("hk_lose", True, 0.05))
    assert s2._laneb_arch_fold("r2", B2) == []          # refused: nothing folded, nothing paid


@pytest.mark.parametrize("path", sorted((REPO / "cascade/laneb_arch").glob("*.py")))
def test_g1_box_modules_never_import_torch_at_module_level(path):
    import ast

    tree = ast.parse(path.read_text())
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = [a.name for n in top if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in top if isinstance(n, ast.ImportFrom)]
    assert not any(x.split(".")[0] in ("torch", "safetensors") for x in names), path.name


def _lane_d_cut_rows(tmp_path):
    """Rows the REAL job driver signs with the public half on lane D's public
    eval cut (owner 2026-12-29 ~07:45, ``public_source = "lane_d_cut"``):
    the aug guard in shadow and the disguised half in enforce (a pass and
    a memoriser's fail), and the plain off-disguise row."""
    from cascade.laneb_arch.service import run_job
    from tests.unit.test_laneb_arch_public_source import CUT, _cut_ctx

    out = {}
    for name, hk, mode, memo in (("cut_pass", "hk_win", "enforce", False),
                                 ("cut_memoriser", "hk_lose", "enforce", True),
                                 ("cut_off", "hk_inc", "off", False)):
        ctx, key, _ = _cut_ctx(tmp_path / name, cfg=replace(CUT, disguise_mode=mode),
                               memoriser=memo)
        assert run_job(ctx, key) == "judged"
        row = dict(Ledger(ctx.state).get(key)["row"])
        row.update(hotkey=hk, uid=UIDS[hk])
        out[name] = row
    return out


def test_g2_frozen_passes_rows_judged_on_the_lane_d_cut(tmp_path):
    """Satellites never update: rows judged on lane D's public cut (the whole
    kept cut, lane D's aug rules, the disguised half) keep the frozen row
    shape, PASS the frozen checker and pay exactly the crowned pass."""
    from cascade.laneb_arch.stats import frozen_row_problem

    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    r = _lane_d_cut_rows(tmp_path)
    assert r["cut_pass"]["passed"] and not r["cut_memoriser"]["passed"]
    for x in r.values():
        assert frozen_row_problem(x, TERMS) is None
        # the frozen verdict fields, and no new one for the public source
        assert {"passed", "target_lcb", "public_lcbs", "guard_reason", "inconclusive",
                "n_public", "domain", "hotkey", "uid"} <= set(x)
        assert not [k for k in x if "source" in k or "lane_d_cut" in k]
        json.dumps(x, allow_nan=False)
    st = LaneBState()
    _judge(st, B1, "1" * 64, KD, r["cut_pass"])
    _judge(st, B1, "2" * 64, KD, r["cut_memoriser"])
    recs = [_receipt("cut_crown", st, cfg, B1,
                     fold(st, boundary=B1, round_id="r1", lane_d_king_digest=KD, terms=TERMS),
                     "r1")]
    _judge(st, B2, "4" * 64, "1" * 64, r["cut_off"], "arch")
    recs.append(_receipt("cut_next", st, cfg, B2,
                         fold(st, boundary=B2, round_id="r2", lane_d_king_digest=KD,
                              terms=TERMS), "r2"))
    res = _run_frozen(tmp_path, ov, recs)
    by = {x["name"]: x for x in res["results"]}
    for name, x in by.items():
        assert x["status"] == "PASS", (name, x)
        assert x["pay_why"] is None, (name, x)
    assert by["cut_crown"]["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]
    want = UIDS["hk_inc"] if r["cut_off"]["passed"] else UIDS["hk_win"]
    assert by["cut_next"]["paid_wins"] == [[want, SLOT, 1.0]]


def test_g2_frozen_passes_rows_with_the_real_data_guard(tmp_path):
    """Owner 2026-12-31 (``disguise_real_guard``): a crown the guard blocks is
    ``passed = false`` with the reason (the frozen 890fe6d1 checker only tests
    ``passed => ...``), a guarded pass and a shadow-guarded row keep the
    frozen row shape; every receipt PASSes the frozen checker and pays
    exactly the passes that stand."""
    from cascade.laneb_arch.stats import frozen_row_problem
    from tests.unit.test_disguise_real_guard import _job

    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    ok, _s, _r, _ = _job(tmp_path / "ok", disguise_real_guard="enforce")
    blocked, _s, rec_b, _ = _job(tmp_path / "gb", gamer=True, disguise_real_guard="enforce")
    shadow, _s, rec_s, _ = _job(tmp_path / "gs", gamer=True, disguise_real_guard="shadow")
    assert ok["passed"] and not blocked["passed"] and shadow["passed"]
    assert rec_b["real_guard"]["blocked"] and rec_s["real_guard"]["would_block"]
    rows = {"guard_pass": ("hk_win", ok), "guard_blocked": ("hk_lose", blocked),
            "guard_shadow": ("hk_inc", shadow)}
    for _hk, x in rows.values():
        assert frozen_row_problem(x, TERMS) is None
        assert not [k for k in x if "real_guard" in k or k.startswith("raw")]
        json.dumps(x, allow_nan=False)
    got = {n: {**x, "hotkey": hk, "uid": UIDS[hk]} for n, (hk, x) in rows.items()}
    st = LaneBState()
    _judge(st, B1, "1" * 64, KD, got["guard_pass"])
    _judge(st, B1, "2" * 64, KD, got["guard_blocked"])
    recs = [_receipt("guard_crown", st, cfg, B1,
                     fold(st, boundary=B1, round_id="r1", lane_d_king_digest=KD, terms=TERMS),
                     "r1")]
    _judge(st, B2, "4" * 64, "1" * 64, got["guard_shadow"], "arch")
    recs.append(_receipt("guard_next", st, cfg, B2,
                         fold(st, boundary=B2, round_id="r2", lane_d_king_digest=KD,
                              terms=TERMS), "r2"))
    res = _run_frozen(tmp_path, ov, recs)
    by = {x["name"]: x for x in res["results"]}
    for name, x in by.items():
        assert x["status"] == "PASS", (name, x)
        assert x["pay_why"] is None, (name, x)
    assert by["guard_crown"]["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]
    assert by["guard_next"]["paid_wins"] == [[UIDS["hk_inc"], SLOT, 1.0]]


def _groups_rows(tmp_path, monkeypatch, writer=None, n_spare=0, **over):
    """Rows the REAL job driver signs with the disguise enforced on lane D's
    cut under ``over`` (owner 2026-12-31: one drawn public family + six
    hidden, or all hidden), the hidden draws from an 11-transform toy pool:
    a pass and a memoriser's fail; the job records' copy groups."""
    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch.service import run_job
    from cascade.shared import aug_registry as R
    from tests.unit.aug_private_fixture import SALT, write_private_wide
    from tests.unit.test_laneb_arch_public_source import CUT, _cut_ctx

    monkeypatch.setenv(R.SALT_ENV, SALT)
    priv = (writer or write_private_wide)(tmp_path / "private").resolve()
    out, groups = {}, {}
    for name, hk, memo in (("pass", "hk_win", False), ("memoriser", "hk_lose", True)):
        cfg = replace(CUT, disguise_mode="enforce", disguise_hidden_k=6,
                      aug_private_dir=str(priv), disguise_min_per_family=3, **over)
        ctx, key, _ = _cut_ctx(tmp_path / name, cfg=cfg, memoriser=memo, n_pub=200,
                               n_spare=n_spare)
        assert run_job(ctx, key) == "judged"
        row = dict(Ledger(ctx.state).get(key)["row"])
        row.update(hotkey=hk, uid=UIDS[hk])
        out[name] = row
        (rec,) = [json.loads(f.read_text())
                  for f in (tmp_path / name / "dis" / DR.SIDE_DIR).rglob("*.json")]
        assert rec["error"] == "", rec
        groups[name] = rec["copies"]
    return out, groups


@pytest.mark.parametrize("over, n_pub", [({"disguise_public_k": 1}, 1),
                                         ({"disguise_families": ()}, 0)])
def test_g2_frozen_passes_rows_with_one_public_family_or_none_and_six_hidden(
        tmp_path, monkeypatch, over, n_pub):
    """Owner 2026-12-31: disguise_public_k = 1 (tsmix + tirex, one drawn per
    settlement) or disguise_families = [] (all hidden), disguise_hidden_k = 6:
    the rows keep the frozen shape, PASS the frozen 890fe6d1 check_lane_b
    and pay exactly the crowned pass (zero burn)."""
    from cascade.laneb_arch.stats import frozen_row_problem

    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    r, groups = _groups_rows(tmp_path, monkeypatch, **over)
    for g in groups.values():
        hid = {f"h0.{j}" for j in range(6)}
        assert hid <= set(g) and len(set(g) - hid) == n_pub, g
        assert all(n >= 3 for n in g.values()), g
        assert not [k for k in g if k.startswith("toy") or k in ("offset", "flip")]
    assert r["pass"]["passed"] and not r["memoriser"]["passed"]
    for x in r.values():
        assert frozen_row_problem(x, TERMS) is None
        assert {"passed", "target_lcb", "public_lcbs", "guard_reason", "inconclusive",
                "n_public", "domain", "hotkey", "uid"} <= set(x)
        assert not [k for k in x if "famil" in k or "hidden" in k or "disguise" in k]
        json.dumps(x, allow_nan=False)
    st = LaneBState()
    _judge(st, B1, "1" * 64, KD, r["pass"])
    _judge(st, B1, "2" * 64, KD, r["memoriser"])
    recs = [_receipt("groups_crown", st, cfg, B1,
                     fold(st, boundary=B1, round_id="r1", lane_d_king_digest=KD, terms=TERMS),
                     "r1")]
    res = _run_frozen(tmp_path, ov, recs)
    (x,) = res["results"]
    assert x["status"] == "PASS" and x["pay_why"] is None, x
    assert x["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]


STRATA = ("value", "temporal", "regime", "memory", "blend", "any")


@pytest.mark.parametrize("over, n_pub", [({"disguise_public_k": 1}, 1),
                                         ({"disguise_families": ()}, 0)])
def test_g2_frozen_passes_rows_with_the_stratified_hidden_draw(tmp_path, monkeypatch, over,
                                                               n_pub):
    """Owner 2026-12-31 / 2027-01-01: the category-stratified hidden draw
    (disguise_hidden_strata = value / temporal / regime / memory / blend /
    any, on a toy categorised private pool) beside one drawn public family or
    none: the real job driver's rows keep the frozen shape (opaque groups, no
    category), PASS the frozen 890fe6d1 check_lane_b and pay exactly the
    crowned pass (zero burn)."""
    from cascade.laneb_arch.stats import frozen_row_problem
    from cascade.shared import aug_registry as R
    from cascade.shared import disguise_hidden as HD
    from tests.unit.aug_private_fixture import SALT, TOY_CATEGORIES, write_private_strata
    from tests.unit.test_laneb_arch_public_source import CUT

    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    strat = {**over, "disguise_hidden_strata": STRATA}
    r, groups = _groups_rows(tmp_path, monkeypatch, writer=write_private_strata, **strat)
    # the draw the jobs used honours the strata (the box's own plan)
    jc = replace(CUT, disguise_mode="enforce", disguise_hidden_k=6,
                 aug_private_dir=str((tmp_path / "private").resolve()), **strat)
    h, why = HD.plan(jc, block_hash="0x" + "ab" * 32, seeds=1, lane="lane_b",
                     env={R.SALT_ENV: SALT})
    assert why == ""
    names = [t["name"] for t in h["seeds"][0]["transforms"]]
    assert {TOY_CATEGORIES.get(n, "") for n in names} >= set(STRATA[:5])
    for g in groups.values():
        hid = {f"h0.{j}" for j in range(6)}
        assert hid <= set(g) and len(set(g) - hid) == n_pub, g
        assert all(n >= 3 for n in g.values()), g
        assert not set(g) & (set(TOY_CATEGORIES) | {"toy5", "flip"} | set(STRATA))
    assert r["pass"]["passed"] and not r["memoriser"]["passed"]
    for x in r.values():
        assert frozen_row_problem(x, TERMS) is None
        assert not [k for k in x if "famil" in k or "hidden" in k or "disguise" in k
                    or "strat" in k or "categor" in k]
        text = json.dumps(x, allow_nan=False)
        assert "disguise_category" not in text and not [n for n in names if n in text]
    st = LaneBState()
    _judge(st, B1, "1" * 64, KD, r["pass"])
    _judge(st, B1, "2" * 64, KD, r["memoriser"])
    recs = [_receipt("strata_crown", st, cfg, B1,
                     fold(st, boundary=B1, round_id="r1", lane_d_king_digest=KD, terms=TERMS),
                     "r1")]
    res = _run_frozen(tmp_path, ov, recs)
    (x,) = res["results"]
    assert x["status"] == "PASS" and x["pay_why"] is None, x
    assert x["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]


@pytest.mark.parametrize("over, n_pub", [({"disguise_public_k": 1}, 1),
                                         ({"disguise_families": ()}, 0),
                                         ({"disguise_public_k": 1,
                                           "disguise_hidden_strata": STRATA}, 1)])
def test_g2_frozen_passes_rows_with_the_main_pool_draw(tmp_path, monkeypatch, over, n_pub):
    """Owner 2027-01-01 (review P0, the eligibility pools): with challenge +
    reserve transforms tagged in the toy private manifest, the jobs draw six
    MAIN transforms only (uniform or stratified, beside one drawn public
    family or none); the rows keep the frozen shape (no pool name or
    commitment), PASS the frozen 890fe6d1 check_lane_b and pay exactly the
    crowned pass (zero burn). The job's UNSIGNED record carries the pool in
    force (rule + salted commitment)."""
    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch.stats import frozen_row_problem
    from cascade.shared import aug_registry as R
    from cascade.shared import disguise_hidden as HD
    from tests.unit.aug_private_fixture import SALT, TOY_MAIN, TOY_POOLS, write_private_pools
    from tests.unit.test_laneb_arch_public_source import CUT

    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    r, groups = _groups_rows(tmp_path, monkeypatch, writer=write_private_pools, **over)
    jc = replace(CUT, disguise_mode="enforce", disguise_hidden_k=6,
                 aug_private_dir=str((tmp_path / "private").resolve()), **over)
    h, why = HD.plan(jc, block_hash="0x" + "ab" * 32, seeds=1, lane="lane_b",
                     env={R.SALT_ENV: SALT})
    assert why == "" and HD.pool_of(h) is not None
    names = [t["name"] for t in h["seeds"][0]["transforms"]]
    assert set(names) <= set(TOY_MAIN) and not set(names) & set(TOY_POOLS)
    for name in ("pass", "memoriser"):
        (rec,) = [json.loads(f.read_text())
                  for f in (tmp_path / name / "dis" / DR.SIDE_DIR).rglob("*.json")]
        assert rec["hidden_pool"]["rule"] == R.POOL_RULE
        assert len(rec["hidden_pool"]["commitment"]) == 64
    for g in groups.values():
        hid = {f"h0.{j}" for j in range(6)}
        assert hid <= set(g) and len(set(g) - hid) == n_pub, g
        assert all(n >= 3 for n in g.values()), g
    assert r["pass"]["passed"] and not r["memoriser"]["passed"]
    for x in r.values():
        assert frozen_row_problem(x, TERMS) is None
        assert not [k for k in x if "famil" in k or "hidden" in k or "disguise" in k
                    or k == "hidden_pool"]
        text = json.dumps(x, allow_nan=False)
        assert re.findall(r'"(?:challenge|reserve|main-only/1)"|disguise_pool|'
                          + h["pool"]["commitment"], text) == []
        assert not [n for n in names if n in text]
    st = LaneBState()
    _judge(st, B1, "1" * 64, KD, r["pass"])
    _judge(st, B1, "2" * 64, KD, r["memoriser"])
    recs = [_receipt("pools_crown", st, cfg, B1,
                     fold(st, boundary=B1, round_id="r1", lane_d_king_digest=KD, terms=TERMS),
                     "r1")]
    res = _run_frozen(tmp_path, ov, recs)
    (x,) = res["results"]
    assert x["status"] == "PASS" and x["pay_why"] is None, x
    assert x["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]


def test_g2_frozen_passes_rows_with_the_crown_diagnostics(tmp_path, monkeypatch):
    """Owner 2027-01-01 (review P0, crown diagnostics, record only): the real
    job driver writes the job's copy coverage and, for the near / passing
    verdict, the leave-one-family-out combined LCB (B 2000, live half kept)
    into the UNSIGNED job record; the rows carry none of it, keep the frozen
    shape, PASS the frozen 890fe6d1 check_lane_b and pay exactly the crowned
    pass (zero burn)."""
    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch.stats import frozen_row_problem
    from cascade.shared import disguise_diag as DG

    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    from cascade.shared.crown_integrity import IntegrityConfig

    # an (all-off) integrity table: the record-only LOFO runs
    r, groups = _groups_rows(tmp_path, monkeypatch, disguise_public_k=1,
                             integrity=IntegrityConfig())
    recs = {}
    for name in ("pass", "memoriser"):
        (rec,) = [json.loads(f.read_text())
                  for f in (tmp_path / name / "dis" / DR.SIDE_DIR).rglob("*.json")]
        recs[name] = rec
        cov = rec["coverage"]
        assert cov["schema"] == DG.SCHEMA_COVERAGE and cov["equalised"] is False
        assert set(cov["groups"]) == set(groups[name])
        assert {g: x["valid"] for g, x in cov["groups"].items()} == groups[name]
        assert all(0 < x["retained"] <= x["valid"] for x in cov["groups"].values())
    lofo = recs["pass"]["lofo"]
    assert recs["pass"]["rule"]["passed"] and "bar" in lofo
    x = lofo["bar"]
    assert x["B"] == DG.DIAG_B and set(x["by_group"]) == set(groups["pass"])
    assert x["min_lcb"] == min(x["by_group"].values())
    assert abs(x["base_lcb"] - recs["pass"]["rule"]["target_lcb"]) < 0.02
    # the memoriser is far below the bar: no diagnostic
    mem = recs["memoriser"]["rule"]
    assert not DG.near(mem["target_lcb"], 0.03, mem["passed"]) and "lofo" not in recs["memoriser"]
    for row in r.values():
        assert frozen_row_problem(row, TERMS) is None
        text = json.dumps(row, allow_nan=False)
        assert "lofo" not in text and "coverage" not in text and "discard" not in text
    st = LaneBState()
    _judge(st, B1, "1" * 64, KD, r["pass"])
    _judge(st, B1, "2" * 64, KD, r["memoriser"])
    rc = [_receipt("diag_crown", st, cfg, B1,
                   fold(st, boundary=B1, round_id="r1", lane_d_king_digest=KD, terms=TERMS),
                   "r1")]
    res = _run_frozen(tmp_path, ov, rc)
    (y,) = res["results"]
    assert y["status"] == "PASS" and y["pay_why"] is None, y
    assert y["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]


# ── owner 2027-01-01 (spec change): crown integrity ENFORCED (lane B) ──────

LOW = {"min_retained": 3, "min_parents": 3, "min_clusters": 1, "confirm_min_per_group": 3,
       "confirm_min_groups": 1}


# owner 2027-01-01 (#1175 follow-up): the confirmation's parents are the lane D
# draw's SPARE windows the eval host serves beside the kept cut
N_SPARE = 90


def _integrity_rows(tmp_path, monkeypatch, table, **over):
    from cascade.shared.crown_integrity import parse_integrity

    ic = parse_integrity({"validation_sha256": "ab" * 32, **table}, "lane_b_arch")
    over.setdefault("n_spare", N_SPARE if ic.confirm_mode != "off" else 0)
    return _groups_rows(tmp_path, monkeypatch, integrity=ic, disguise_public_k=1, **over)


def _records(tmp_path, name):
    from cascade.laneb_arch import disguise as DR

    (rec,) = [json.loads(f.read_text())
              for f in (tmp_path / name / "dis" / DR.SIDE_DIR).rglob("*.json")]
    return rec


def _frozen_pays(tmp_path, r, tag):
    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    st = LaneBState()
    _judge(st, B1, "1" * 64, KD, r["pass"])
    _judge(st, B1, "2" * 64, KD, r["memoriser"])
    recs = [_receipt(tag, st, cfg, B1,
                     fold(st, boundary=B1, round_id="r1", lane_d_king_digest=KD, terms=TERMS),
                     "r1")]
    (x,) = _run_frozen(tmp_path, ov, recs)["results"]
    assert x["status"] == "PASS" and x["pay_why"] is None, x
    return x["paid_wins"]


def _frozen_ok(r):
    from cascade.laneb_arch.stats import frozen_row_problem

    for row in r.values():
        assert frozen_row_problem(row, TERMS) is None
        json.dumps(row, allow_nan=False)
        assert not [k for k in row if "integrity" in k or "lofo" in k]


def test_g2_integrity_off_is_byte_identical(tmp_path, monkeypatch):
    """An all-off integrity table: the rows equal the rows without one."""
    a, _ = _groups_rows(tmp_path / "a", monkeypatch, disguise_public_k=1)
    b, _ = _integrity_rows(tmp_path / "b", monkeypatch, {})
    for k in ("pass", "memoriser"):
        assert json.dumps(a[k], sort_keys=True) == json.dumps(b[k], sort_keys=True)


def test_g2_integrity_stable_pass_is_paid_with_every_mechanism_enforced(tmp_path, monkeypatch):
    """Every mechanism enforced at permissive thresholds: the honest pass is
    assessed (coverage, exposure, LOFO, advantage), stays a pass and is paid
    by the frozen 890fe6d1 check_lane_b; the memoriser stays a fail."""
    t = {**LOW, "coverage_mode": "enforce", "exposure_mode": "enforce",
         "max_source_copy_share": 1.0, "max_cluster_copy_share": 1.0,
         "lofo_mode": "enforce", "lofo_point_action": "confirm",
         "lofo_confidence_action": "confirm", "advantage_mode": "enforce",
         "max_source_edge_share": 10.0, "max_cluster_edge_share": 10.0,
         "confirm_mode": "enforce", "confirm_k": 2}
    r, groups = _integrity_rows(tmp_path, monkeypatch, t)
    rec = _records(tmp_path, "pass")
    bar = rec["integrity"]["bar"]
    assert set(bar["checks"]) == {"coverage", "exposure", "lofo", "advantage"}
    assert all(x["status"] in ("ok", "na") or x["action"] != "block"
               for x in bar["checks"].values()), bar
    # the confirmation copies never enter the verdict's groups
    assert not [g for g in groups["pass"] if g.startswith("c")]
    assert bar["action"] == "pass" and bar["checks"]["lofo"]["status"] == "ok"
    _frozen_ok(r)
    assert r["pass"]["passed"] and not r["memoriser"]["passed"]
    assert _frozen_pays(tmp_path, r, "integ_pass") == [[UIDS["hk_win"], SLOT, 1.0]]


def test_g2_integrity_confirmation_runs_on_the_same_pod_and_stands(tmp_path, monkeypatch):
    """A LOFO drop threshold that always fires sends the pass to
    CONFIRMATION: the combined statistic on the job's own confirmation
    copies (own HMAC draw, disjoint parents, implicated groups excluded). The
    honest pass confirms and is paid; the result stands (recorded)."""
    t = {**LOW, "lofo_mode": "enforce", "lofo_max_drop_frac": 0.0001,
         "lofo_drop_action": "confirm", "lofo_point_action": "confirm",
         "lofo_confidence_action": "confirm", "confirm_mode": "enforce", "confirm_k": 3}
    r, _g = _integrity_rows(tmp_path, monkeypatch, t)
    rec = _records(tmp_path, "pass")["integrity"]["bar"]
    assert rec["checks"]["lofo"]["status"] == "fail"
    conf = rec["confirm"]
    assert conf["status"] == "passed" and conf["groups"] == 3, conf
    assert rec["action"] == "pass" and rec["implicated"]
    _frozen_ok(r)
    assert r["pass"]["passed"]
    assert _frozen_pays(tmp_path, r, "integ_conf") == [[UIDS["hk_win"], SLOT, 1.0]]


def test_g2_integrity_unconfirmable_crown_is_inconclusive(tmp_path, monkeypatch):
    """A confirmation that cannot be evaluated (too few copies per group)
    takes confirm_unavailable_action (inconclusive: never crowned, never
    charged); the frozen check pays nobody."""
    t = {**LOW, "lofo_mode": "enforce", "lofo_max_drop_frac": 0.0001,
         "lofo_drop_action": "confirm", "confirm_mode": "enforce", "confirm_k": 3,
         "confirm_min_per_group": 100_000}
    r, _g = _integrity_rows(tmp_path, monkeypatch, t)
    rec = _records(tmp_path, "pass")["integrity"]["bar"]
    assert rec["confirm"]["status"] == "unavailable" and rec["action"] == "inconclusive"
    assert str(r["pass"]["inconclusive"]).startswith("integrity:")
    _frozen_ok(r)
    assert _frozen_pays(tmp_path, r, "integ_unconf") == []


def test_g2_integrity_block_turns_a_pass_into_a_fail_with_zero_burn(tmp_path, monkeypatch):
    """ADVANTAGE enforced at a 0 share: the pass is BLOCKED (a fail, the
    entry's loss); the frozen 890fe6d1 check_lane_b PASSES the receipt and
    pays nobody (zero burn: passed => LCB >= margin holds trivially)."""
    t = {"advantage_mode": "enforce", "max_source_edge_share": 0.0,
         "max_cluster_edge_share": 0.0, "advantage_action": "block"}
    r, _g = _integrity_rows(tmp_path, monkeypatch, t)
    rec = _records(tmp_path, "pass")["integrity"]["bar"]
    assert rec["action"] == "block" and rec["applied"] == "integrity_block"
    assert not r["pass"]["passed"] and "integrity:" in r["pass"]["guard_reason"]
    assert not r["pass"]["inconclusive"]
    _frozen_ok(r)
    assert _frozen_pays(tmp_path, r, "integ_block") == []


def test_g2_integrity_inconclusive_keeps_the_entry_open_with_zero_burn(tmp_path, monkeypatch):
    """COVERAGE enforced above what the scored copies reach (clusters): the
    verdict is INCONCLUSIVE (never crowned, never charged, the entry open);
    the frozen check PASSES and pays nobody."""
    t = {**LOW, "coverage_mode": "enforce", "min_clusters": 10_000}
    from cascade.laneb_arch.service import run_job
    from cascade.shared import aug_registry as R
    from cascade.shared.crown_integrity import parse_integrity
    from tests.unit.aug_private_fixture import SALT, write_private_wide
    from tests.unit.test_laneb_arch_public_source import CUT, _cut_ctx

    # pre-rental: the BUILT copies already miss the bar: no pod, ours, retried
    monkeypatch.setenv(R.SALT_ENV, SALT)
    priv = write_private_wide(tmp_path / "private").resolve()
    cfg = replace(CUT, disguise_mode="enforce", disguise_hidden_k=6, disguise_public_k=1,
                  aug_private_dir=str(priv), disguise_min_per_family=3,
                  integrity=parse_integrity({"validation_sha256": "ab" * 32, **t},
                                            "lane_b_arch"))
    ctx, key, _ = _cut_ctx(tmp_path / "pre", cfg=cfg, memoriser=False, n_pub=200)
    assert run_job(ctx, key) in ("failed", "abandoned")
    job = Ledger(ctx.state).get(key)
    assert str(job["error"]).startswith("integrity_coverage") and not job.get("row")


def test_g2_integrity_post_scoring_inconclusive_keeps_the_entry_open(tmp_path, monkeypatch):
    """EXPOSURE enforced at a 0 share (judged after scoring): INCONCLUSIVE
    rows (never crowned, never charged, the entries stay open); the frozen
    check PASSES and pays nobody."""
    t = {"exposure_mode": "enforce", "max_source_copy_share": 0.0,
         "max_cluster_copy_share": 0.0}
    r, _g = _integrity_rows(tmp_path, monkeypatch, t)
    for name in ("pass", "memoriser"):
        rec = _records(tmp_path, name)["integrity"]["bar"]
        assert rec["action"] == "inconclusive" and rec["applied"] == "integrity_inconclusive"
        assert str(r[name]["inconclusive"]).startswith("integrity:") and not r[name]["passed"]
    _frozen_ok(r)
    assert _frozen_pays(tmp_path, r, "integ_inc") == []


def test_g2_integrity_replays_identically(tmp_path, monkeypatch):
    """The same job (same seeds, the same predetermined confirmation draw)
    signs the same rows and records the same integrity on a replay."""
    t = {**LOW, "lofo_mode": "enforce", "lofo_max_drop_frac": 0.0001,
         "lofo_drop_action": "confirm", "confirm_mode": "enforce", "confirm_k": 3}
    a, _ = _integrity_rows(tmp_path / "1", monkeypatch, t)
    b, _ = _integrity_rows(tmp_path / "2", monkeypatch, t)
    for k in ("pass", "memoriser"):
        assert json.dumps(a[k], sort_keys=True) == json.dumps(b[k], sort_keys=True)
    ra, rb = (_records(tmp_path / d, "pass")["integrity"] for d in ("1", "2"))

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if k != "seconds"}
        return [clean(v) for v in o] if isinstance(o, list) else o

    assert clean(ra) == clean(rb)


# ── owner 2027-01-01 (#1175 follow-up): the confirmation is ADDITIONAL ─────


def _spy_windows(monkeypatch):
    """Every job's disguise build (the verdict's copies and the
    confirmation's), as the pod is sent them."""
    from cascade.laneb_arch import disguise as DR

    real, seen = DR.build_windows, []

    def spy(pool, **kw):
        out = real(pool, **kw)
        seen.append(out)
        return out

    monkeypatch.setattr(DR, "build_windows", spy)
    return seen


def _split(wins):
    import numpy as np

    from cascade.shared.crown_integrity import CONFIRM_PREFIX

    def key(w):
        return (w["window_id"], w["parent"], w["aug_family"],
                np.asarray(w["history"]).tobytes(), np.asarray(w["target"]).tobytes())

    def is_conf(w):
        return str(w["aug_family"]).startswith(CONFIRM_PREFIX)

    return [key(w) for w in wins if not is_conf(w)], [w for w in wins if is_conf(w)]


def test_g2_integrity_confirm_on_keeps_the_verdict_byte_identical(tmp_path, monkeypatch):
    """The confirmation on (shadow, then enforce and confirming): the
    verdict's copies, parents and groups (~630-per-group form: every parent
    dealt to the verdict's groups only) and the signed rows are byte for
    byte the no-integrity job's; the confirmation's copies sit on the lane D
    draw's spare windows, disjoint from the verdict's parents by window and
    series; the frozen 890fe6d1 check_lane_b pays exactly the pass."""
    seen = _spy_windows(monkeypatch)
    base, g0 = _groups_rows(tmp_path / "base", monkeypatch, disguise_public_k=1,
                            n_spare=N_SPARE)
    b_wins = [_split(w)[0] for w in seen]
    shadow = {**LOW, "lofo_mode": "shadow", "lofo_max_drop_frac": 0.0001,
              "confirm_mode": "shadow", "confirm_k": 3}
    enforce = {**LOW, "lofo_mode": "enforce", "lofo_max_drop_frac": 0.0001,
               "lofo_drop_action": "confirm", "lofo_point_action": "confirm",
               "lofo_confidence_action": "confirm", "confirm_mode": "enforce", "confirm_k": 3}
    for name, t in (("shadow", shadow), ("enforce", enforce)):
        seen.clear()
        r, g = _integrity_rows(tmp_path / name, monkeypatch, t)
        assert {k: {x: n for x, n in v.items() if not x.startswith("c")}
                for k, v in g.items()} == g0
        for k in ("pass", "memoriser"):
            assert json.dumps(r[k], sort_keys=True) == json.dumps(base[k], sort_keys=True), \
                (name, k)
        for wins, want in zip(seen, b_wins, strict=True):
            verdict, conf = _split(wins)
            assert verdict == want, name                          # the verdict's copies
            vpar = {w[1] for w in verdict}
            cpar = {w["parent"] for w in conf}
            assert conf and not cpar & vpar
            assert all(p.split(":")[1] >= "s5000" for p in cpar)  # the spare windows only
        rec = _records(tmp_path / name, "pass")
        assert rec["rule"] == _records(tmp_path / "base", "pass")["rule"]
        conf = rec["integrity"]["bar"]["confirm"]
        assert conf["status"] == "passed" and conf["groups"] == 3, conf
        _frozen_ok(r)
        assert _frozen_pays(tmp_path / name, r, f"add_{name}") == [[UIDS["hk_win"], SLOT, 1.0]]


def test_g2_integrity_confirm_unavailable_never_shrinks_the_verdict(tmp_path, monkeypatch):
    """No spare window served (a host one release behind, or none left): the
    confirmation cannot run; the crown that needed it is inconclusive (never
    crowned, never charged); the verdict's copies, coverage and LOFO
    statistic are the confirmation-off job's; the frozen check pays nobody
    (zero burn)."""
    seen = _spy_windows(monkeypatch)
    lofo = {**LOW, "lofo_max_drop_frac": 0.0001}
    base, _g = _integrity_rows(tmp_path / "base", monkeypatch, {**lofo, "lofo_mode": "shadow"})
    b_wins = [_split(w)[0] for w in seen]
    seen.clear()
    t = {**lofo, "lofo_mode": "enforce", "lofo_drop_action": "confirm",
         "lofo_point_action": "confirm", "lofo_confidence_action": "confirm",
         "confirm_mode": "enforce", "confirm_k": 3}
    r, _g2 = _integrity_rows(tmp_path / "u", monkeypatch, t, n_spare=0)
    for wins, want in zip(seen, b_wins, strict=True):
        verdict, conf = _split(wins)
        assert verdict == want and conf == []

    def timeless(o):
        if isinstance(o, dict):
            return {k: timeless(v) for k, v in o.items() if k != "seconds"}
        return o

    bar = _records(tmp_path / "u", "pass")["integrity"]["bar"]
    b0 = _records(tmp_path / "base", "pass")["integrity"]["bar"]
    assert timeless(bar["measures"]) == timeless(b0["measures"])
    assert bar["confirm"]["status"] == "unavailable" and bar["action"] == "inconclusive", bar
    assert str(r["pass"]["inconclusive"]).startswith("integrity:")
    _frozen_ok(r)
    assert _frozen_pays(tmp_path / "u", r, "add_unavail") == []


# ── owner 2027-01-01 (leak fix): signed / miner-visible reasons are typed codes ──


def _no_hidden_label(where: str, text: str) -> None:
    from cascade.shared.crown_integrity import HIDDEN_LABEL_RE

    hit = HIDDEN_LABEL_RE.findall(text)
    assert not hit, f"{where} carries hidden group labels {hit}: {text[:400]}"


@pytest.mark.parametrize("case", ("lofo_block", "lofo_unconfirmable", "exposure_coverage"))
def test_g2_integrity_signed_and_miner_visible_fields_carry_no_hidden_label(
        tmp_path, monkeypatch, case):
    """An ENFORCED integrity action whose (unsigned) reasons name hidden
    groups (LOFO kinds list the groups, coverage names each short group):
    the signed rows (every field), their ``receipts/index.json`` columns and
    the miner dashboard's lines carry typed codes only, no ``h<seed>.<j>``;
    the full reasons stay in the unsigned job record; the frozen 890fe6d1
    check_lane_b PASSES the receipt and pays nobody (zero burn)."""
    from types import SimpleNamespace

    from cascade.miner.dashboard import lane_b_arch_lines
    from cascade.shared.crown_integrity import HIDDEN_LABEL_RE, PUBLIC_PREFIX, REASON_CODES
    from cascade.shared.v2_status import v2_index_fields

    lofo = {**LOW, "lofo_mode": "enforce", "lofo_max_drop_frac": 0.0001}
    t, over, want = {
        "lofo_block": ({**lofo, "lofo_drop_action": "block", "lofo_point_action": "block",
                        "lofo_confidence_action": "block"}, {}, "guard_reason"),
        "lofo_unconfirmable": ({**lofo, "lofo_drop_action": "confirm",
                                "lofo_point_action": "confirm",
                                "lofo_confidence_action": "confirm", "confirm_mode": "enforce",
                                "confirm_k": 3}, {"n_spare": 0}, "inconclusive"),
        # exposure (enforced) makes it inconclusive; coverage (shadow) names
        # every hidden group short in the reasons, never in the row
        "exposure_coverage": ({**LOW, "exposure_mode": "enforce", "max_source_copy_share": 0.0,
                               "max_cluster_copy_share": 0.0, "coverage_mode": "shadow",
                               "min_clusters": 10_000}, {}, "inconclusive")}[case]
    r, _g = _integrity_rows(tmp_path, monkeypatch, t, **over)
    bar = _records(tmp_path, "pass")["integrity"]["bar"]
    assert bar["action"] in ("block", "inconclusive"), bar
    # the unsigned record keeps the detail (the groups named)
    assert HIDDEN_LABEL_RE.search(json.dumps(bar["reasons"])), bar["reasons"]
    text = str(r["pass"][want])
    assert text.startswith(PUBLIC_PREFIX) and not r["pass"]["passed"], r["pass"]
    codes = text.split(PUBLIC_PREFIX, 1)[1].split(",")
    assert codes and set(codes) <= REASON_CODES, text
    assert bar["signed_reason"] == text
    for name, row in r.items():
        _no_hidden_label(f"signed row {name}", json.dumps(row, allow_nan=False))
    cols = v2_index_fields(SimpleNamespace(lane_b=list(r.values()), lane_b_pay=None, lane_c=None,
                                           lane_c_pay=None, emission=None, king_check=None))
    _no_hidden_label("receipts/index.json columns", json.dumps(cols, allow_nan=False))
    lines = lane_b_arch_lines(cols["lane_b_verdicts"], bar=0.03, tau_public=0.02)
    assert lines and any("crown integrity" in x for x in lines), lines
    _no_hidden_label("miner dashboard", "\n".join(lines))
    _frozen_ok(r)
    assert _frozen_pays(tmp_path, r, f"leak_{case}") == []


def test_g2_frozen_zero_burn_with_the_external_screen_on(tmp_path):
    """2027-01-01 design audit (the external-weights intake screen, default
    off). Satellites never update: with the screen in ``enforce`` an entry
    carrying a public checkpoint's weights is REFUSED by the real dispatcher
    before any pod (uncharged, then charged): a refusal is a non-pass, it has
    no row, is never paid, and the fold's rows / post state are byte-identical
    to the screen being off. A passing verdict the entry already held when
    the screen was armed is barred (never folded, never crowned). A clear
    entry's screen record rides on its unsigned ledger record only. Every
    receipt PASSes the frozen checker."""
    from dataclasses import replace as dc_replace
    from types import SimpleNamespace

    from cascade.laneb_arch import external_screen as X
    from tests.unit.test_laneb_arch_external_screen import (
        REF,
        _arch,
        _cfg,
        _dispatcher,
        _entry,
        _ext_weights,
        _Files,
        _registry,
        _side_copy,
    )

    ov = read_overrides(DRAFT)
    cfg = _current_cfg(ov)
    files = _Files()
    ext = _ext_weights(1)
    world = SimpleNamespace(root=tmp_path / "w", ext=ext, files=files,
                            reg=_registry(tmp_path / "w", {"pub/Tiny-5M": ext}, files))
    e_bad, e_ok = _entry(world.root, "bad", _side_copy(ext, 0.1)), _entry(world.root, "ok", {})
    e_bad2 = _entry(world.root, "bad2", _side_copy(ext, 0.08, seed=9))
    v, d, ran = _dispatcher(tmp_path / "d", world, [_arch(e_bad, "b"), _arch(e_ok, "a")],
                            _cfg(external_screen="enforce"), reveal_blocks={"c" * 64: B2})
    st = v.state
    kw = {"reference_digest": REF}
    # the external entry already holds a PASSING verdict, better than the
    # honest one, waiting for the fold when the screen is armed: it is barred
    k_bad = _judge(st, B1 - 900, "b" * 64, REF, _row("hk_lose", True, 0.9, **kw), "reference")
    p = dc_replace(d.prepare(B1, None), boundary=B1)
    assert d.external_screen(p) == [k_bad]
    assert st.arch_jobs[k_bad]["row"] is None and st.arch_jobs[k_bad]["barred_row"]["passed"]
    refused = st.arch_jobs[k_bad]
    assert refused["status"] == "refused" and refused["error"] == X.CODE
    assert not refused["external_screen"]["charged"] and not refused.get("row")
    k_ok = _judge(st, B1, "a" * 64, REF, _row("hk_win", True, 0.26, **kw), "reference")
    d._external_attach(st, [k_ok])
    assert st.arch_jobs[k_ok]["external_screen"]["verdict"] == "clear"
    # the same verdict with the screen OFF: no refusal, no record
    off = LaneBState()
    _judge(off, B1, "a" * 64, REF, _row("hk_win", True, 0.26, **kw), "reference")
    rows = fold(st, boundary=B1, round_id="r1", lane_d_king_digest="", terms=TERMS,
                reference_digest=REF)
    rows_off = fold(off, boundary=B1, round_id="r1", lane_d_king_digest="", terms=TERMS,
                    reference_digest=REF)
    assert json.dumps(rows, sort_keys=True) == json.dumps(rows_off, sort_keys=True)
    assert [r["hotkey"] for r in rows] == ["hk_win"]       # the barred pass never folds
    assert "external" not in json.dumps(rows)              # never a row / receipt field
    recs = [_receipt("ext_refused_beside_a_crown", st, cfg, B1, rows, "r1")]
    assert recs[0]["post"] == _receipt("x", off, cfg, B1, rows_off, "r1")["post"]
    # a charged refusal of a challenger to the sitting arch king: the king holds
    v.state = st
    # charged: the knob is on and "c" was revealed after the activation boundary
    d.rt.cfg = _cfg(external_screen="enforce", external_screen_charged=True,
                    external_screen_from=B1)
    p2 = dc_replace(d.prepare(B2, None), boundary=B2, entries=[_arch(e_bad2, "c")],
                    extra={**p.extra, "kind": "arch", "bar_digest": "a" * 64})
    assert d.external_screen(p2) == [job_key(B2, "c" * 64, "a" * 64)]
    assert st.arch_jobs[job_key(B2, "c" * 64, "a" * 64)]["external_screen"]["charged"]
    rows2 = fold(st, boundary=B2, round_id="r2", lane_d_king_digest="", terms=TERMS,
                 reference_digest=REF)
    assert rows2 == [] and not ran and not d.host.requests
    recs.append(_receipt("ext_refused_challenger_king_held", st, cfg, B2, rows2, "r2"))
    res = _run_frozen(tmp_path, ov, recs)
    by = {r["name"]: r for r in res["results"]}
    for name, r in by.items():
        assert r["status"] == "PASS", (name, r)          # a FAIL burns lane B's share
        assert r["pay_why"] is None, (name, r)
    assert by["ext_refused_beside_a_crown"]["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]
    assert by["ext_refused_challenger_king_held"]["paid_wins"] == [[UIDS["hk_win"], SLOT, 1.0]]
