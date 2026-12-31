"""Lane B crown multiplicity (owner 2026-12-31, "lets add it"): a challenger's
crown LCB is taken at alpha / m, m = min(multiplicity_cap, distinct hotkeys
among the challenger jobs planned at its settlement boundary), m >= 1, decided
once at plan time and stored on the job. Guards keep the signed alpha; the
disguise retro never reads it; multiplicity_cap = 1 (default) is
byte-identical. Torch-free."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import replace

import numpy as np
import pytest

from cascade.laneb_arch import disguise as DR
from cascade.laneb_arch.config import (
    MAX_MULTIPLICITY_CAP,
    ArchConfig,
    ConsensusTerms,
    load_arch_config,
    multiplicity_problems,
)
from cascade.laneb_arch.jobs import Ledger, defence_key, job_key
from cascade.laneb_arch.service import (
    FAULT_LOOKBACK,
    ArchEntry,
    Bar,
    plan_jobs,
    run_job,
    stamp_multiplicity,
)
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
PTERMS = replace(TERMS, bootstrap_B=2000)     # 2000 x 0.05 / 10 = 10 replicates
BTERMS = ConsensusTerms(gain_margin=0.03, alpha=0.05, tau_domain=0.01, tau_public=0.01,
                        min_target_windows=20, min_target_clusters=4, bootstrap_B=2000)
LIVE_ONLY_BORDER = 0.044       # calibrated: passes at alpha, fails at alpha / 10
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


@pytest.mark.parametrize("bad", [0, -1, 21, 64, 1.5, True, "10"])
def test_a_bad_cap_is_refused(tmp_path, bad):
    p = tmp_path / "laneb_arch.toml"
    p.write_text(_toml({"multiplicity_cap": bad}))
    with pytest.raises(ValueError, match="multiplicity_cap"):
        load_arch_config(p)


def test_the_cap_must_fit_the_signed_bootstrap(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import cascade.laneb_arch.runtime as R

    from .test_laneb_arch_config_overlay import BASE

    assert MAX_MULTIPLICITY_CAP == 20
    assert multiplicity_problems(20, alpha=0.05, bootstrap_B=10_000) == []   # 25 >= 10
    assert multiplicity_problems(10, alpha=0.05, bootstrap_B=2000) == []     # 10 >= 10
    assert multiplicity_problems(10, alpha=0.05, bootstrap_B=1999)           # 9.995 < 10
    assert multiplicity_problems(1, alpha=0.05, bootstrap_B=1) == []         # off
    armed = ArchConfig(enabled=True, pod_image="ghcr.io/x/w@sha256:" + "a" * 64,
                       base_model=BASE, multiplicity_cap=20)
    monkeypatch.setattr(R, "load_arch_config", lambda _p: armed)
    small = SimpleNamespace(lane_b=SimpleNamespace(alpha=0.05, bootstrap_B=2000))
    with pytest.raises(ValueError, match="bootstrap_B"):
        R.build_runtime(small, tmp_path)                  # 2000 x 0.05 / 20 = 5
    big = SimpleNamespace(lane_b=SimpleNamespace(alpha=0.05, bootstrap_B=10_000))
    assert R.build_runtime(big, tmp_path).cfg.multiplicity_cap == 20
    # every plan re-checks the terms in force
    st = LaneBState()
    Ledger(st).ensure(job_key(S, "1" * 64, KD), hotkey="h", uid=1, reveal_ts=1,
                      king_kind="lane_d")
    with pytest.raises(ValueError, match="bootstrap_B"):
        stamp_multiplicity(Ledger(st), settlement=S, keys=list(st.arch_jobs),
                           cfg=replace(CFG, multiplicity_cap=10), terms=TERMS)  # B 300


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


def _plan(st, tmp_path, entries, cfg, settlement=S, **kw):
    live, _ = _data()
    return plan_jobs(st, entries, settlement=settlement, boundary_ts=1000 + 25 * 3600,
                     block_hash="0x1", bar=_bar(tmp_path), cfg=cfg, terms=PTERMS,
                     live_for=lambda e, t: live, **kw)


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
    assert all(r == {"m": 3, "alpha_eff": 0.05 / 3, "cap": 10, "hotkeys": 3, "excluded": {}}
               for r in recs)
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
                              terms=PTERMS) == 3
    assert "multiplicity" not in Ledger(st).get(dk)
    # the next boundary decides its own m (its first plan: no frozen m)
    nxt = _plan(st, tmp_path, [ArchEntry("hZ", "cZ", 30, 1000, tmp_path, "c" * 64)], cfg,
                settlement=S + 900)
    assert [Ledger(st).get(k)["multiplicity"]["m"] for k in nxt] == [1]


def test_one_m_per_boundary_even_when_a_recount_would_be_smaller(tmp_path):
    """Intended (audit of #1167, LOW): the boundary's m is fixed at its first
    plan; a later plan of the same boundary reuses it whatever it would count."""
    cfg = replace(CFG, multiplicity_cap=10)
    st = LaneBState()
    ents = _entries(tmp_path, ["h1", "h2", "h3", "h4"])
    first = _plan(st, tmp_path, ents, cfg)
    assert {Ledger(st).get(k)["multiplicity"]["m"] for k in first} == {4}
    for k in first[1:]:
        Ledger(st).get(k)["status"] = "judged"                # judged: no longer planned
    late = ArchEntry("h9", "c9", 9, 1009, tmp_path, "a" * 64)
    again = _plan(st, tmp_path, [ents[0], late], cfg)
    assert {Ledger(st).get(k)["multiplicity"]["m"] for k in again} == {4}
    assert Ledger(st).get(job_key(S, "a" * 64, KD))["multiplicity"]["hotkeys"] == 2


def test_armed_mid_boundary_freezes_m_at_one(tmp_path):
    st = LaneBState()
    ents = _entries(tmp_path, ["h1", "h2", "h3", "h4"])
    before = _plan(st, tmp_path, ents[:2], CFG)                # planned unarmed
    # a lineage refusal of this boundary is not judgeable: it never freezes
    lk = job_key(S, "f" * 64, KD)
    Ledger(st).ensure(lk, hotkey="hL", uid=7, reveal_ts=1, king_kind="lane_d")
    Ledger(st).refuse(lk, "derived_from_private")
    Ledger(st).get(lk)["lineage"] = {"parent": "x"}
    keys = _plan(st, tmp_path, ents, replace(CFG, multiplicity_cap=10))
    assert len(keys) == 4 and set(before) < set(keys)
    for k in keys:                     # the re-attached unarmed jobs too: m = 1 throughout
        rec = Ledger(st).get(k)["multiplicity"]
        assert rec["m"] == 1 and rec["frozen"] == "armed_mid_boundary"
        assert crown_alpha(PTERMS, Ledger(st).get(k)) is None          # plain alpha
    # the same boundary without the unarmed jobs: no freeze
    st2 = LaneBState()
    Ledger(st2).ensure(lk, hotkey="hL", uid=7, reveal_ts=1, king_kind="lane_d")
    Ledger(st2).refuse(lk, "derived_from_private")
    Ledger(st2).get(lk)["lineage"] = {"parent": "x"}
    keys2 = _plan(st2, tmp_path, ents, replace(CFG, multiplicity_cap=10))
    assert {Ledger(st2).get(k)["multiplicity"]["m"] for k in keys2} == {4}
    assert "frozen" not in Ledger(st2).get(keys2[0])["multiplicity"]


# ── who is counted (audit of #1167: against flooding with junk hotkeys) ─────


ARMED = replace(CFG, multiplicity_cap=10)


def _m(st, tmp_path, ents, **kw):
    keys = _plan(st, tmp_path, ents, ARMED, **kw)
    recs = [Ledger(st).get(k)["multiplicity"] for k in keys]
    assert len({json.dumps(r, sort_keys=True) for r in recs}) == 1       # one m per boundary
    return recs[0]


def test_the_king_and_the_king_s_coldkey_are_not_counted(tmp_path):
    ents = _entries(tmp_path, ["hK", "h1", "h2", "hK2", "h3"])
    reg = {"hK": "ckK", "h1": "c1", "h2": "c2", "hK2": "ckK", "h3": "c3"}
    rec = _m(LaneBState(), tmp_path, ents, king_hotkey="hK", registered=reg)
    assert rec["hotkeys"] == 3 and rec["m"] == 3
    assert rec["excluded"] == {"king": 1, "king_coldkey": 1}
    # the coldkey the ledger recorded for the king's hotkey counts too (no metagraph)
    st = LaneBState()
    old = job_key(S - 900, "e" * 64, KD)
    Ledger(st).ensure(old, hotkey="hK", coldkey="ckOld", uid=1, reveal_ts=1,
                      king_kind="lane_d")
    Ledger(st).get(old)["status"] = "folded"
    ents = [ArchEntry("hX", "ckOld", 5, 1000, tmp_path, "5" * 64),
            *_entries(tmp_path, ["h1", "h2"])]
    rec = _m(st, tmp_path, ents, king_hotkey="hK")
    assert rec["hotkeys"] == 2 and rec["excluded"] == {"king_coldkey": 1}


def test_unregistered_and_refused_entries_are_not_counted(tmp_path):
    ents = _entries(tmp_path, ["h1", "h2", "h3", "h4", "h5"])
    reg = {"h1": "c0", "h2": "c1", "h3": "c2", "h4": "c3"}          # h5 deregistered
    junk = {ents[2].entry_digest}
    rec = _m(LaneBState(), tmp_path, ents, registered=reg,
             entry_ok=lambda e: e.entry_digest not in junk)
    assert rec["hotkeys"] == 3 and rec["m"] == 3
    assert rec["excluded"] == {"refused": 1, "unregistered": 1}
    # an artifact check that raises: not counted (never a failed plan)

    def boom(e):
        raise OSError("gone")

    rec = _m(LaneBState(), tmp_path, ents[:3], entry_ok=boom)
    assert rec["m"] == 1 and rec["excluded"] == {"refused": 3}


def test_a_floors_wait_is_never_planned_so_never_counted(tmp_path):
    live, _ = _data()
    st = LaneBState()
    ents = _entries(tmp_path, ["h1", "h2", "h3"])
    keys = plan_jobs(st, ents, settlement=S, boundary_ts=1000 + 25 * 3600, block_hash="0x1",
                     bar=_bar(tmp_path), cfg=ARMED, terms=PTERMS,
                     live_for=lambda e, t: live if e.hotkey != "h3" else live[:5])
    assert len(keys) == 2
    assert {Ledger(st).get(k)["multiplicity"]["m"] for k in keys} == {2}


def test_the_dispatcher_reads_the_metagraph_and_checks_artifacts_only_when_armed(tmp_path):
    from types import SimpleNamespace

    from cascade.laneb_arch.dispatch import Dispatcher

    from .test_laneb_arch_service import _entry

    good, bad = _entry(tmp_path / "good"), tmp_path / "bad"
    bad.mkdir()                                              # no entry.json: refused
    ents = [ArchEntry("h1", "c1", 1, 1, good, "1" * 64), ArchEntry("h2", "c2", 2, 1, bad, "2" * 64),
            ArchEntry("h3", "c3", 3, 1, good, "3" * 64)]
    p = SimpleNamespace(entries=ents, param_cap=10 ** 6,
                        lane_d_cfg=SimpleNamespace(contexts=(4096,)))
    reads = []

    class Chain:
        def _metagraph(self):
            reads.append(1)
            return SimpleNamespace(neurons=[SimpleNamespace(hotkey="h1", coldkey="c1"),
                                            SimpleNamespace(hotkey="h2", coldkey="c2")])

    off = SimpleNamespace(rt=SimpleNamespace(cfg=CFG))
    assert Dispatcher._multiplicity_inputs(off, p, Chain(), {"1" * 64}) == {} and reads == []
    on = SimpleNamespace(rt=SimpleNamespace(cfg=ARMED))
    got = Dispatcher._multiplicity_inputs(on, p, Chain(), {"1" * 64, "2" * 64})
    assert got["registered"] == {"h1": "c1", "h2": "c2"} and reads == [1]
    assert [got["entry_ok"](e) for e in ents] == [True, False, False]   # h3: not a candidate
    # the boundary's cache holds the results for run_job (one hash per entry)
    from cascade.laneb_arch.artifact import CheckCache

    cache = CheckCache()
    p.extra = {"artifact_cache": cache}
    Dispatcher._multiplicity_inputs(on, p, Chain(), {"1" * 64, "2" * 64})
    assert cache.hashed == 2
    cache.check(good, ARMED, param_cap=10 ** 6, contexts=(4096,), digest="1" * 64)
    assert cache.hashed == 2


# ── one artifact check per entry per boundary (no second hash) ─────────────


def test_the_check_cache_reuses_an_unchanged_entry_and_rechecks_a_changed_one(tmp_path):
    import os

    from cascade.laneb_arch.artifact import ArtifactRefused, CheckCache, check_entry

    from .test_laneb_arch_service import _entry

    root = _entry(tmp_path / "e")
    cache = CheckCache()
    kw = dict(param_cap=10 ** 6, contexts=(4096,), digest="1" * 64)
    a1 = cache.check(root, CFG, **kw)
    assert cache.check(root, CFG, **kw) is a1 and cache.hashed == 1      # no second hash
    assert a1 == check_entry(root, CFG, param_cap=10 ** 6, contexts=(4096,))
    # another digest, cap or config is another key
    cache.check(root, CFG, **{**kw, "digest": "2" * 64})
    cache.check(root, replace(CFG, max_attempts=3), **kw)
    assert cache.hashed == 3
    # same size, mtime set back: ctime / content change -> re-hashed, refused
    w = root / "weights.safetensors"
    st = w.stat()
    raw = bytearray(w.read_bytes())
    raw[-1] ^= 0xFF
    w.write_bytes(bytes(raw))
    os.utime(w, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert w.stat().st_size == st.st_size and w.stat().st_mtime_ns == st.st_mtime_ns
    with pytest.raises(ArtifactRefused) as e:
        cache.check(root, CFG, **kw)
    assert e.value.code == "files_mismatch" and cache.hashed == 4
    with pytest.raises(ArtifactRefused):                   # the refusal is cached too
        cache.check(root, CFG, **kw)
    assert cache.hashed == 4
    # a file added: re-checked
    root2 = _entry(tmp_path / "f")
    cache.check(root2, CFG, **kw)
    (root2 / "model" / "extra.py").write_text("x = 1\n")
    with pytest.raises(ArtifactRefused) as e:
        cache.check(root2, CFG, **kw)
    assert e.value.code == "files_mismatch"


def test_run_job_reuses_the_plan_time_check_and_notices_files_changed_since(tmp_path):
    from cascade.laneb_arch.artifact import CheckCache

    ctx, key, prov = _ctx(tmp_path / "a")
    ctx.artifact_cache = CheckCache()
    ctx.artifact_cache.check(ctx.extra["entry_dir"], ctx.cfg, param_cap=ctx.param_cap,
                             contexts=ctx.contexts, digest="1" * 64)     # the plan's check
    assert run_job(ctx, key) == "judged" and ctx.artifact_cache.hashed == 1
    # the files changed after the plan: run_job re-checks and refuses
    ctx, key, prov = _ctx(tmp_path / "b")
    ctx.artifact_cache = CheckCache()
    ctx.artifact_cache.check(ctx.extra["entry_dir"], ctx.cfg, param_cap=ctx.param_cap,
                             contexts=ctx.contexts, digest="1" * 64)
    (ctx.extra["entry_dir"] / "config.json").write_text('{"tampered": 1}')
    assert run_job(ctx, key) == "refused" and ctx.artifact_cache.hashed == 2
    assert prov.rented == []


def _dg(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def _faulted_job(st, settlement, hk, digest, how):
    k = job_key(settlement, digest, KD)
    Ledger(st).ensure(k, hotkey=hk, uid=1, reveal_ts=1, king_kind="lane_d")
    j = Ledger(st).get(k)
    if how == "checkpoint":
        j.update(status="refused", error="missing_file")
    elif how == "lineage":
        j.update(status="refused", error="derived_from_private", lineage={"parent": "x"})
    elif how == "charged":
        j.update(status="folded", row={"passed": False,
                                       "guard_reason": "entry_fault:forecast_nonfinite"})
    else:
        j.update(status="folded", row={"passed": False, "guard_reason": ""})
    return k


def test_a_recent_entry_or_checkpoint_fault_is_not_counted(tmp_path):
    assert FAULT_LOOKBACK == 8
    st = LaneBState()
    _faulted_job(st, S - 900, "h1", "a" * 64, "charged")
    _faulted_job(st, S - 1800, "h2", "b" * 64, "checkpoint")
    _faulted_job(st, S - 2700, "h3", "c" * 64, "lineage")          # not an entry fault
    _faulted_job(st, S - 3600, "h4", "d" * 64, "lost")              # a plain loss
    ents = _entries(tmp_path, ["h1", "h2", "h3", "h4", "h5"])
    rec = _m(st, tmp_path, ents)
    assert rec["hotkeys"] == 3 and rec["excluded"] == {"recent_fault": 2}


def test_a_fault_older_than_eight_boundaries_counts_again(tmp_path):
    st = LaneBState()
    _faulted_job(st, S - 9 * 900, "h1", "a" * 64, "charged")
    for i in range(1, 8):                                            # 7 later settlements
        _faulted_job(st, S - i * 900, f"x{i}", _dg(f"x{i}"), "lost")
    rec = _m(st, tmp_path, _entries(tmp_path, ["h1", "h2"]))
    assert rec["excluded"] == {"recent_fault": 1}                    # 8th newest: in window
    _faulted_job(st, S - 8 * 900, "x8", _dg("x8"), "lost")           # now 9 settlements back
    st2 = LaneBState()
    st2.arch_jobs.update({k: v for k, v in st.arch_jobs.items() if int(v["settlement"]) < S})
    rec = _m(st2, tmp_path, _entries(tmp_path, ["h1", "h2"]))
    assert rec["hotkeys"] == 2 and rec["excluded"] == {}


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


def _live_only(m, ca):
    rng = np.random.default_rng(2)
    lh, ph = _half(rng, m, 200, 20, "l"), _half(rng, m, 120, 12, "p")
    return judge(lh, ph, BTERMS, seed="w0", public_expected=120, public_weight=0.0,
                 live_guard_tau=0.01, crown_alpha=ca)


def test_the_live_only_rule_flips_a_borderline_pass_and_keeps_the_live_guard_at_alpha():
    v1, v10 = _live_only(LIVE_ONLY_BORDER, None), _live_only(LIVE_ONLY_BORDER, 0.005)
    assert v1.passed and not v10.passed                        # the correction bites
    assert v10.target_lcb < 0.03 <= v1.target_lcb
    assert v1.target_lcb == v1.live_lcb and v10.live_lcb == v1.live_lcb
    assert v10.public_lcb == v1.public_lcb and v10.guard_reason == ""
    s10 = _live_only(0.10, 0.005)
    assert s10.passed
    assert frozen_row_problem(verdict_row(v10, hotkey="hk", uid=1, provenance={}),
                              BTERMS) is None


def test_end_to_end_plan_jobs_stamps_m_and_run_job_judges_at_it(tmp_path):
    """No hand injection: plan_jobs counts twelve hotkeys (cap 10) and stamps
    the job, run_job reads the stamp from the ledger record."""
    got = {}
    for cap in (1, 10):
        ctx, key, _ = _ctx(tmp_path / str(cap))
        ctx.terms = PTERMS
        ctx.cfg = replace(ctx.cfg, multiplicity_cap=cap)
        ctx.state = LaneBState()
        d = ctx.extra["entry_dir"]
        ents = [ArchEntry("hk", "ck", 5, 100, d, "1" * 64)] + [
            ArchEntry(f"o{i}", f"co{i}", 10 + i, 100, d, f"{i + 2:x}" * 64) for i in range(11)]
        keys = plan_jobs(ctx.state, ents, settlement=S, boundary_ts=10 ** 6,
                         block_hash=ctx.block_hash, bar=ctx.bar, cfg=ctx.cfg, terms=ctx.terms,
                         live_for=lambda e, t, live=ctx.live: live,
                         pool_sha256=ctx.pool_sha256,
                         param_cap=ctx.param_cap,
                         registered={e.hotkey: e.coldkey for e in ents},
                         entry_ok=lambda e: True)
        assert key in keys and len(keys) == 12
        assert run_job(ctx, key) == "judged"
        got[cap] = Ledger(ctx.state).get(key)
    off, armed = got[1], got[10]
    assert "multiplicity" not in off
    assert armed["multiplicity"] == {"m": 10, "alpha_eff": 0.005, "cap": 10, "hotkeys": 12,
                                     "excluded": {}}
    assert armed["row"]["target_lcb"] < off["row"]["target_lcb"]
    assert armed["row"]["live_lcb"] == off["row"]["live_lcb"]
    assert armed["row"]["public_lcbs"] == off["row"]["public_lcbs"]
    assert set(armed["row"]) == set(off["row"])
    assert frozen_row_problem(armed["row"], PTERMS) is None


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
