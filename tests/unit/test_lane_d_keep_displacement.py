"""Proportional displacement in the lane D public keep rule (owner 2027-01-02:
"Approved proportional displacement of existing sources. New datasets must not
disproportionately displace RMISC.").

Only with extra (fixed-quota) sources in force, which the loader still refuses
to arm (EXTRA_ARMING_BLOCKED):

* RMISC's shortfall fill: GiftEvalPretrain short of its series quota is filled
  by RMISC in the reference (extras off) exactly as today; with extras in
  force both lose the same fraction (the series-split rule before this change
  took the whole extra mass out of RMISC's fill);
* every base source loses at most one window more than its proportional
  share, its kept set is a subset of its reference set, extras never fill a
  shortfall, an empty extra source hands its room back;
* the audit's re-statement agrees window for window; the keep record carries
  ``displacement`` and ``reference`` and the checker re-derives both;
* off (``fixed`` None): the keep and its record are main's, byte for byte
  (golden computed on main 455af273 before this change);
* lane B: a host that does not echo the displacement rule is refused.
"""

from __future__ import annotations

import hashlib
import json
import random

import pytest

from cascade.audit.lane_d import (
    PUBLIC_KEEP_DISPLACEMENT,
    _public_keep_problems,
    public_keep_plan,
    public_rekeep,
)
from cascade.validator.lane_d_public import (
    KEEP_DISPLACEMENT,
    KEEP_DROP,
    keep_plan,
    keep_public,
    keep_record,
)

BH = "0x" + "cd" * 32
G, R = "gift_eval_pretrain", "rmisc"
# tests below: golden of 40 synthetic off-rule keeps, main 455af273 (pre-change)
GOLDEN_OFF = "6e486169124d80ee18ed0ec352635b33f6717ba48cabef9d8fa037befb750c89"


def _wins(counts: dict[str, int]) -> list[dict]:
    return [{"window_id": f"{s}:w{i}", "family": "f"} for s, n in counts.items() for i in range(n)]


def _count(kept) -> dict[str, int]:
    out: dict[str, int] = {}
    for w in kept:
        s = w["window_id"].split(":", 1)[0]
        out[s] = out.get(s, 0) + 1
    return out


def _alive(wins) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for w in wins:
        out.setdefault(w["window_id"].split(":", 1)[0], []).append(w["window_id"])
    return out


def test_constants_agree():
    assert KEEP_DISPLACEMENT == PUBLIC_KEEP_DISPLACEMENT == "proportional"


# ── RMISC's shortfall fill ────────────────────────────────────────────────
def test_rmisc_shortfall_fill_is_displaced_proportionally_not_first():
    """GiftEvalPretrain (900 series) is short of its 90 quota (60 alive), so
    RMISC fills 30 on top of its 10: reference 60 / 40. An extra source takes
    20 of the 100: both base sources lose 20% (48 / 32). The earlier
    series-split rule gave 60 / 20: RMISC -50%, GiftEvalPretrain -0%."""
    series = {G: 900, R: 100, "x": 50}
    wins = _wins({G: 60, R: 40, "x": 40})
    plan = keep_plan(wins, boundary_block_hash=BH, series=series, total=100, fixed={"x": 20})
    assert plan["reference"] == {G: 60, R: 40}
    assert plan["quota"] == {G: 48, R: 32, "x": 20}
    kept, gone = keep_public(wins, boundary_block_hash=BH, series=series, total=100,
                             fixed={"x": 20})
    assert _count(kept) == {G: 48, R: 32, "x": 20}
    assert len(kept) + len(gone) == len(wins) and {g["reason"] for g in gone} == {KEEP_DROP}
    # the reference is exactly the rule with the extras off
    base = [w for w in wins if not w["window_id"].startswith("x:")]
    ref, _ = keep_public(base, boundary_block_hash=BH, series={G: 900, R: 100}, total=100)
    assert _count(ref) == plan["reference"]
    # each base source keeps a subset of its reference set (the last-ranked go)
    assert {w["window_id"] for w in kept if not w["window_id"].startswith("x:")} <= \
        {w["window_id"] for w in ref}
    # the audit re-derives the same set and plan
    assert public_rekeep(_alive(wins), block_hash=BH, series=series, total=100,
                         fixed={"x": 20}) == {w["window_id"] for w in kept}
    assert public_keep_plan(_alive(wins), block_hash=BH, series=series, total=100,
                            fixed={"x": 20}) == plan


def test_production_scale_shortfall_fill_rmisc_loses_its_share_only():
    """Production shape (5000 keep, GiftEvalPretrain 3,356,339 / RMISC
    241,950 series, GiftEvalPretrain survival short of its 4664 quota so RMISC
    fills ~800): at 5% extras (250) RMISC loses ~5% of its reference, not the
    ~31% the series-split rule cost it."""
    series = {G: 3_356_339, R: 241_950, "a": 900, "b": 300}
    wins = _wins({G: 4200, R: 3000, "a": 400, "b": 400})
    fixed = {"a": 125, "b": 125}
    plan = keep_plan(wins, boundary_block_hash=BH, series=series, total=5000, fixed=fixed)
    ref = plan["reference"]
    assert ref == {G: 4200, R: 800}                      # RMISC fills the 464 shortfall
    q = plan["quota"]
    assert q["a"] == q["b"] == 125 and sum(q.values()) == 5000
    for s in (G, R):
        lost, share = ref[s] - q[s], 250 * ref[s] / 5000
        assert abs(lost - share) < 1.0, (s, lost, share)
    assert q[R] == 760 and q[G] == 3990                  # both -5%
    # the rule before this change: fixed quotas, base split the rest by series
    # (4432 / 318) with RMISC filling GiftEvalPretrain's shortfall last
    old_rmisc = 5000 - 250 - 4200
    assert old_rmisc == 550 and (800 - old_rmisc) / 800 > 0.3


# ── properties ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("seed", range(60))
def test_no_base_source_loses_more_than_its_proportional_share(seed):
    r = random.Random(seed)
    nb = r.choice([1, 2, 3])
    base = [G, R, "third"][:nb]
    extras = [f"x{i}" for i in range(r.choice([1, 2, 4]))]
    series = {s: r.randint(1, 10**6) for s in base} | {x: r.randint(1, 10**4) for x in extras}
    total = r.choice([30, 100, 500])
    alive_n = {s: r.randint(0, total) for s in base} | {x: r.randint(0, total // 5) for x in extras}
    if sum(alive_n[s] for s in base) == 0:
        alive_n[base[0]] = 1
    budget = r.randint(1, total // 3)
    fixed = {x: budget // len(extras) for x in extras}
    wins = _wins(alive_n)
    plan = keep_plan(wins, boundary_block_hash=BH, series=series, total=total, fixed=fixed)
    kept, _ = keep_public(wins, boundary_block_hash=BH, series=series, total=total, fixed=fixed)
    got = _count(kept)
    ref = plan["reference"]
    # the reference is the extras-off rule
    bw = [w for w in wins if w["window_id"].split(":", 1)[0] in base]
    rk, _ = keep_public(bw, boundary_block_hash=BH, series={s: series[s] for s in base},
                        total=total)
    assert _count(rk) == {s: v for s, v in ref.items() if v}
    # extras: min(alive, quota), never a spare
    e = {x: min(alive_n[x], fixed[x]) for x in extras}
    for x in extras:
        assert got.get(x, 0) == e[x]
    # base: proportional, within one window, a subset of the reference set
    room = min(sum(ref.values()), total - sum(e.values()))
    assert sum(got.get(s, 0) for s in base) == room
    lost_total = sum(ref.values()) - room
    for s in base:
        assert got.get(s, 0) <= ref[s]
        share = lost_total * ref[s] / max(sum(ref.values()), 1)
        assert abs((ref[s] - got.get(s, 0)) - share) < 1.0
    assert {w["window_id"] for w in kept if w["window_id"].split(":", 1)[0] in base} <= \
        {w["window_id"] for w in rk}
    # audit agreement
    assert public_rekeep(_alive(wins), block_hash=BH, series=series, total=total,
                         fixed=fixed) == {w["window_id"] for w in kept}
    assert public_keep_plan(_alive(wins), block_hash=BH, series=series, total=total,
                            fixed=fixed) == plan


def test_empty_extras_hand_their_room_back_and_short_base_is_not_displaced():
    series = {G: 900, R: 100, "x": 10}
    wins = _wins({G: 60, R: 40})                          # x drew nothing that survived
    kept, _ = keep_public(wins, boundary_block_hash=BH, series=series, total=100,
                          fixed={"x": 20})
    off, _ = keep_public(wins, boundary_block_hash=BH, series={G: 900, R: 100}, total=100)
    assert [w["window_id"] for w in kept] == [w["window_id"] for w in off]
    # base sources short of the total: the extras take room that was empty
    wins = _wins({G: 30, R: 20, "x": 40})
    kept, _ = keep_public(wins, boundary_block_hash=BH, series=series, total=100,
                          fixed={"x": 20})
    assert _count(kept) == {G: 30, R: 20, "x": 20}


def test_invalid_fixed_is_refused():
    with pytest.raises(ValueError):
        keep_public(_wins({G: 5, R: 5}), boundary_block_hash=BH, series={G: 1, R: 1}, total=10,
                    fixed={"nope": 1})
    with pytest.raises(ValueError):
        keep_plan(_wins({G: 5, R: 5}), boundary_block_hash=BH, series={G: 1, R: 1}, total=10,
                  fixed={R: 11})


# ── the record and the checker ────────────────────────────────────────────
def _report(wins, series, total, fixed, rec):
    kept = {w["window_id"] for w in keep_public(wins, boundary_block_hash=BH, series=series,
                                                total=total, fixed=fixed)[0]}
    sources = []
    for s in sorted(series):
        ws = [w for w in wins if w["window_id"].startswith(s + ":")]
        sources.append({"source": s, "index_sha256": "0" * 64,
                        "windows": [{"window_id": w["window_id"], "family": "f"} for w in ws],
                        "dropped": [{"window_id": w["window_id"], "reason": KEEP_DROP}
                                    for w in ws if w["window_id"] not in kept]})
    return {"draw": {"boundary_block_hash": BH}, "public": {"sources": sources},
            "extensions": {"public_keep": rec}}


def test_record_carries_rule_and_reference_and_the_checker_rederives_them():
    import cascade.audit.lane_d as AU

    total = AU.PUBLIC_KEEP_TOTAL
    wins = _wins({G: 4000, R: 2000, "x": 400})
    series = {G: 3_356_339, R: 241_950, "x": 500}
    fixed = {"x": 100}
    plan = keep_plan(wins, boundary_block_hash=BH, series=series, total=total, fixed=fixed)
    kept, _ = keep_public(wins, boundary_block_hash=BH, series=series, total=total, fixed=fixed)
    with pytest.raises(ValueError):
        keep_record(boundary_block_hash=BH, series=series, kept=kept, total=total, fixed=fixed)
    rec = keep_record(boundary_block_hash=BH, series=series, kept=kept, total=total,
                      fixed=fixed, plan=plan)
    assert rec["displacement"] == "proportional" and rec["reference"] == plan["reference"]
    assert rec["quota"] == plan["quota"] == rec["kept"]
    assert _public_keep_problems(_report(wins, series, total, fixed, rec), None) == []
    # tampered or missing fields
    for bad in ({**rec, "displacement": "series"}, {k: v for k, v in rec.items()
                                                    if k != "displacement"},
                {k: v for k, v in rec.items() if k != "reference"},
                {**{k: v for k, v in rec.items() if k != "fixed"}}):
        probs = _public_keep_problems(_report(wins, series, total, fixed, bad), None)
        assert probs and "record is not" in probs[0]
    forged = {**rec, "reference": {**rec["reference"], R: rec["reference"][R] + 1}}
    probs = _public_keep_problems(_report(wins, series, total, fixed, forged), None)
    assert any("reference" in p for p in probs)
    # a report kept by the earlier series-split rule is caught: there RMISC
    # fills 4900 - 4000 = 900, here it keeps 980 of its 1000 reference
    assert plan["reference"] == {G: 4000, R: 1000} and plan["quota"][R] == 980
    old_quota = {G: 4000, R: 900, "x": 100}
    order = sorted(_alive(wins)[R],
                   key=lambda i: hashlib.sha256(f"{BH}:lane_d_public:keep:{i}".encode()).hexdigest())
    rep = _report(wins, series, total, fixed, rec)
    src_r = next(s for s in rep["public"]["sources"] if s["source"] == R)
    src_r["dropped"] = [{"window_id": i, "reason": KEEP_DROP} for i in order[old_quota[R]:]]
    assert any("rmisc leaves out" in p for p in _public_keep_problems(rep, None))


def test_off_is_main_byte_for_byte():
    """fixed None: keep_public and keep_record over 40 synthetic settlements
    hash to main's (computed on main 455af273 before this change); the
    record never carries the new keys."""
    out = []
    for seed in range(40):
        r = random.Random(seed)
        series = {G: r.randint(500, 5000), R: r.randint(10, 800)}
        wins = []
        for s in series:
            n = r.randint(5, 120)
            wins += [{"window_id": f"{s}:w{i}:{r.randint(0, 99)}", "family": "f"} for i in range(n)]
        total = random.Random(seed + 1000).choice([20, 50, 100, 150])
        k, g = keep_public(wins, boundary_block_hash=BH, series=series, total=total)
        rec = keep_record(boundary_block_hash=BH, series=series, kept=k, total=total)
        assert "displacement" not in rec and "reference" not in rec and "fixed" not in rec
        out.append([[w["window_id"] for w in k], g, rec])
    assert hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest() == GOLDEN_OFF


# ── lane B: the host echoes the rule ──────────────────────────────────────
def test_lane_b_refuses_a_host_without_the_displacement_echo():
    from cascade.laneb_arch.dispatch import public_fixed_problem

    req = {"public": {"fixed": {"x": 4}}}
    assert public_fixed_problem(req, {"public_fixed": {"x": 4}}) is not None
    assert public_fixed_problem(req, {"public_fixed": {"x": 4},
                                      "public_displacement": "series"}) is not None
    assert public_fixed_problem(req, {"public_fixed": {"x": 4},
                                      "public_displacement": "proportional"}) is None
    dreq = {"dis_public": {"fixed": {"x": 4}}}
    assert public_fixed_problem(dreq, {"dis_fixed": {"x": 4}}) is not None
    assert public_fixed_problem(dreq, {"dis_fixed": {"x": 4},
                                       "dis_displacement": "proportional"}) is None
    assert public_fixed_problem({"public": {}}, {}) is None          # nothing asked: as before
