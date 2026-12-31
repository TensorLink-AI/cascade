"""Lane B's disguised public half and its one-time retro chain replay (owner
2026-12-28 ~23:40 UTC, "we need to get rid of the overfitting kings";
cascade/laneb_arch/disguise.py). Torch-free."""

from __future__ import annotations

import contextlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.laneb_arch import SLOT
from cascade.laneb_arch import disguise as DR
from cascade.laneb_arch.config import (
    ArchConfig,
    ConsensusTerms,
    disguise_parent_keep,
    load_arch_config,
)
from cascade.laneb_arch.crown import fold, sitting_bar
from cascade.laneb_arch.jobs import Ledger, job_key
from cascade.laneb_arch.stats import (
    HalfScores,
    JobFailed,
    frozen_row_problem,
    joint_linear_lcb,
    pack,
    unpack,
    verdict_row,
    window_shapes,
)
from cascade.shared import disguise as SD
from cascade.shared.lane_b import DomainWin, LaneBState

from .test_laneb_arch_service import CFG, _hk, _spy_request, _win
from .test_laneb_arch_service import TERMS as STERMS
from .test_laneb_arch_service import _ctx as _svc_ctx

TERMS = ConsensusTerms(gain_margin=0.03, alpha=0.05, tau_domain=0.01, tau_public=0.01,
                       min_target_windows=20, min_target_clusters=4, bootstrap_B=500)
REF = "f" * 64


# ── knobs ───────────────────────────────────────────────────────────────────


KNOBS = {"disguise_mode": "enforce", "disguise_windows_per_family": 120,
         "disguise_min_per_family": 40, "disguise_families": ["tirex", "tsmix"],
         "disguise_floor_reference": "timestral-209m", "disguise_retro_shadow_every": 3,
         # owner 2026-12-29 ~13:00: the duel rule's knobs
         "disguise_margin": 0.03, "disguise_hidden_k": 4, "disguise_retro_seeds": 3}


def _toml(d: dict) -> str:
    out = ["[lane_b_arch]"]
    for k, v in d.items():
        out.append(f"{k} = {json.dumps(v)}")
    return "\n".join(out) + "\n"


def test_every_knob_is_parsed_from_the_file_and_round_trips(tmp_path):
    raw = {**KNOBS, "public_suites": ["boom", "time"]}
    p = tmp_path / "laneb_arch.toml"
    p.write_text(_toml(raw))
    c = load_arch_config(p)
    for k, v in KNOBS.items():
        got = getattr(c, k)
        assert (list(got) if isinstance(got, tuple) else got) == v, k
    # round trip: the loaded values written back load to the same config
    back = {k: (list(getattr(c, k)) if isinstance(getattr(c, k), tuple) else getattr(c, k))
            for k in raw}
    p2 = tmp_path / "again.toml"
    p2.write_text(_toml(back))
    c2 = load_arch_config(p2)
    assert all(getattr(c2, k) == getattr(c, k) for k in raw)
    # owner 2026-12-29: the parents are lane D's whole kept public cut
    from cascade.validator.lane_d_public import PUBLIC_KEEP_TOTAL

    assert disguise_parent_keep(c) == PUBLIC_KEEP_TOTAL == 5000


def test_defaults_are_off_and_cost_nothing():
    """Owner 2026-12-29: mvmix dropped; every parent disguised (0 = all)."""
    c = ArchConfig()
    assert c.disguise_mode == "off" and disguise_parent_keep(c) == 0
    assert c.disguise_families == SD.DEFAULT_FAMILIES == ("tsmix", "tirex")
    assert c.disguise_floor_reference == "timestral-209m"
    # owner 2026-12-29 ~13:40 (the GPU budget): 1,000 per group by default
    assert (c.disguise_windows_per_family, c.disguise_min_per_family,
            c.disguise_retro_shadow_every) == (SD.DEFAULT_PER_FAMILY, 100, 0) == (1000, 100, 0)
    # enforce no longer needs two public suites (the parents are lane D's cut)
    from cascade.laneb_arch.config import disguise_problems

    assert disguise_problems(replace(c, disguise_mode="enforce", public_suites=("boom",))) == []


@pytest.mark.parametrize("bad", [
    {"disguise_mode": "on"},
    {"disguise_families": ["tsmix", "foo"]},
    {"disguise_families": []},
    {"disguise_families": ["tirex", "tirex"]},
    {"disguise_floor_reference": "chronos"},
    {"disguise_windows_per_family": -1},
    {"disguise_windows_per_family": 100_001},
    {"disguise_windows_per_family": 50, "disguise_min_per_family": 400},
    {"disguise_retro_shadow_every": -1},
    {"disguise_mode": "shadow", "statistic": "log_ratio"},
])
def test_bad_knobs_are_refused(tmp_path, bad):
    p = tmp_path / "laneb_arch.toml"
    p.write_text(_toml(bad))
    with pytest.raises(ValueError):
        load_arch_config(p)


# ── the statistic ───────────────────────────────────────────────────────────


def _half(xs, clusters, statistic="base_skill"):
    return HalfScores(np.asarray(xs, dtype=np.float64), list(clusters), 0, 0, statistic)


def _fams(rng, means, n, k=10):
    return {f: _half(rng.normal(m, 0.05, n[f]), [f"s|d{i % k}" for i in range(n[f])])
            for f, m in means.items()}


def test_the_disguised_point_is_the_average_over_families():
    rng = np.random.default_rng(0)
    fams = _fams(rng, {"tsmix": 0.10, "tirex": 0.02, "mvmix": -0.01},
                 {"tsmix": 200, "tirex": 50, "mvmix": 20})
    live = _half(rng.normal(0.05, 0.05, 300), [f"l{i % 30}" for i in range(300)])
    st = DR.disguised_stat(live, fams, w=0.8, alpha=0.05, B=500, seed="s")
    fm = [float(np.mean(h.x)) for h in fams.values()]
    assert st["pub_point"] == pytest.approx(np.mean(fm))       # NOT the pooled mean
    pooled = float(np.mean(np.concatenate([h.x for h in fams.values()])))
    assert abs(st["pub_point"] - pooled) > 0.01
    assert st["point"] == pytest.approx(0.2 * np.mean(live.x) + 0.8 * np.mean(fm))
    assert st["lcb"] < st["point"] and st["pub_lcb"] < st["pub_point"]
    assert {f: v[0] for f, v in st["by_family"].items()} == {"tsmix": 200, "tirex": 50,
                                                              "mvmix": 20}


def test_the_lcb_is_one_joint_cluster_bootstrap():
    """The live half one draw, then every family in ONE draw over the
    parents' shared dataset clusters: exactly stats.joint_linear_lcb with
    weights w / F per family."""
    rng = np.random.default_rng(1)
    fams = _fams(rng, {"tsmix": 0.08, "tirex": 0.04}, {"tsmix": 90, "tirex": 70})
    live = _half(rng.normal(0.03, 0.05, 120), [f"l{i % 12}" for i in range(120)])
    st = DR.disguised_stat(live, fams, w=0.8, alpha=0.05, B=400, seed="seed")
    names = sorted(fams)
    want = joint_linear_lcb([[(live.x, live.clusters)],
                             [(fams[f].x, fams[f].clusters) for f in names]],
                            [[0.2], [0.4, 0.4]], alpha=0.05, B=400, seed="seed")
    assert st["lcb"] == pytest.approx(want, abs=1e-12)


def test_the_retro_live_half_is_a_normal_draw():
    rng = np.random.default_rng(2)
    fams = _fams(rng, {"tsmix": 0.05, "tirex": 0.05}, {"tsmix": 60, "tirex": 60})
    a = DR.disguised_stat(("normal", 0.04, 0.01), fams, w=0.8, alpha=0.05, B=500, seed="x")
    b = DR.disguised_stat(("normal", 0.04, 0.01), fams, w=0.8, alpha=0.05, B=500, seed="x")
    wide = DR.disguised_stat(("normal", 0.04, 0.2), fams, w=0.8, alpha=0.05, B=500, seed="x")
    assert a == b and a["live_point"] == 0.04
    assert wide["lcb"] < a["lcb"] and wide["point"] == pytest.approx(a["point"])


def _live(rng, m):
    return _half(rng.normal(m, 0.05, 200), [f"l{i % 20}" for i in range(200)])


def test_judge_disguised_rules_and_the_frozen_row():
    rng = np.random.default_rng(3)
    fams = ("tsmix", "tirex")
    good = _fams(rng, {"tsmix": 0.10, "tirex": 0.08}, {"tsmix": 80, "tirex": 80})
    v, st = DR.judge_disguised(_live(rng, 0.06), good, TERMS, seed="j", public_weight=0.8,
                               families=fams, min_per_family=50)
    assert v.passed and v.target_lcb == pytest.approx(st["lcb"])
    assert v.public_gain == pytest.approx(st["pub_point"]) and v.n_public == 160
    row = verdict_row(v, hotkey="hk", uid=1, provenance={})
    assert frozen_row_problem(row, TERMS) is None
    assert set(row) == set(verdict_row(replace(v, passed=False), hotkey="hk", uid=1,
                                       provenance={}))       # the frozen single-target shape
    # a memoriser: no edge on the copies -> fails, the public guard bites
    bad = _fams(rng, {"tsmix": -0.10, "tirex": -0.05}, {"tsmix": 80, "tirex": 80})
    v2, _ = DR.judge_disguised(_live(rng, 0.06), bad, TERMS, seed="j", public_weight=0.8,
                               families=fams, min_per_family=50)
    assert not v2.passed and "disguised public LCB" in v2.guard_reason
    assert frozen_row_problem(verdict_row(v2, hotkey="hk", uid=1, provenance={}), TERMS) is None
    # the live guard is unchanged
    v3, _ = DR.judge_disguised(_live(rng, -0.08), good, TERMS, seed="j", public_weight=0.8,
                               families=fams, min_per_family=50, live_guard_tau=0.01)
    assert not v3.passed and "live LCB" in v3.guard_reason
    with pytest.raises(JobFailed) as e:
        DR.judge_disguised(_live(rng, 0.06), {"tsmix": good["tsmix"]}, TERMS, seed="j",
                           public_weight=0.8, families=fams, min_per_family=50)
    assert e.value.code == "disguise_short"
    # floors short: inconclusive (never passes)
    small = _half(rng.normal(0.2, 0.01, 10), [f"l{i}" for i in range(10)])
    v4, st4 = DR.judge_disguised(small, good, TERMS, seed="j", public_weight=0.8,
                                 families=fams, min_per_family=50)
    assert not v4.passed and v4.inconclusive.startswith("floors") and st4 is None


# ── the copies ──────────────────────────────────────────────────────────────


def _pubwin(i, rng, mc=False):
    n = 600
    t = np.arange(n + 16)
    s = 10 + np.sin(t / 9.0 + i) + rng.normal(0, 0.1, n + 16)
    if mc:
        s = np.stack([s, s * 0.5 + 3.0 + rng.normal(0, 0.1, n + 16)])
    return {"window_id": f"time:{'m' if mc else 'u'}{i}:500:h16", "source": "time",
            "family": f"ds{i % 3}", "series_id": f"{'m' if mc else 'u'}{i}",
            "history": s[..., :n], "target": s[..., n:], "seasonal_period": 1, "h": 16}


def test_every_parent_gets_one_copy_per_family_withheld_deterministic():
    """Owner 2026-12-29: every scored public parent is disguised once per
    family (``disguise_windows_per_family`` 0 = all; > 0 caps a family)."""
    rng = np.random.default_rng(4)
    pool = [_pubwin(i, rng) for i in range(80)] + [_pubwin(100 + i, rng, mc=True)
                                                   for i in range(30)]
    taken = {f"p:u{i}" for i in range(10)}
    kw = dict(taken=taken, seed=7, block_hash="0x" + "a" * 64, settlement=900,
              families=("tsmix", "tirex"), per_family=SD.ALL_WINDOWS)
    got = DR.build_windows(pool, **kw)
    again = DR.build_windows(pool, **kw)
    assert [w["window_id"] for w in got] == [w["window_id"] for w in again]
    assert all(np.array_equal(a["history"], b["history"]) for a, b in zip(got, again,
                                                                           strict=True))
    by: dict[str, set] = {}
    for w in got:
        assert w["window_id"] == f"dis|{w['parent']}|{w['aug_family']}"
        by.setdefault(w["aug_family"], set()).add(w["parent"])
    withheld = {w["window_id"] for w in pool} - {w["window_id"] for w in pool
                                                  if f"p:{w['series_id']}" in taken}
    # owner review 2026-12-29: ONE disguise per parent, the parents dealt
    # over the families (tirex always applies: every parent dealt to it)
    assert not by["tirex"] & by["tsmix"]
    assert by["tirex"] | by["tsmix"] <= withheld
    assert len(by["tirex"]) >= len(withheld) // 2 - 1
    assert len(by["tsmix"]) >= 0.9 * (len(withheld) // 2)
    assert not {f"p:{p.split(':')[1]}" for p in by["tirex"]} & taken  # withheld
    capped = DR.build_windows(pool, **{**kw, "per_family": 12})
    assert DR.family_counts(capped, ("tsmix", "tirex")) == {"tsmix": 12, "tirex": 12}
    assert DR.short_families(capped, ("tsmix", "tirex"), 13) == ["tsmix", "tirex"]
    assert DR.family_order(("tsmix", "tirex", "mvmix")) == ["mvmix", "tsmix", "tirex"]
    mv = DR.build_windows(pool, **{**kw, "families": ("mvmix",)})
    assert mv and all(np.ndim(w["history"]) == 2 for w in mv)


def test_a_copy_history_never_depends_on_the_target():
    """Owner 2026-12-29 (target leakage): lane B's copies take every level
    from the history, so changing only a parent's target leaves every copy's
    history bit-identical."""
    rng = np.random.default_rng(9)
    pool = [_pubwin(i, rng) for i in range(40)]
    alt = [{**w, "target": np.asarray(w["target"]) * 50.0 + 1e3} for w in pool]
    kw = dict(taken=set(), seed=7, block_hash="0x" + "b" * 64, settlement=900,
              families=("tsmix", "tirex"), per_family=SD.ALL_WINDOWS)
    a, b = DR.build_windows(pool, **kw), DR.build_windows(alt, **kw)
    ha = {w["window_id"]: w["history"] for w in a}
    hb = {w["window_id"]: w["history"] for w in b}
    common = set(ha) & set(hb)
    assert len(common) >= 0.9 * max(len(ha), len(hb)) and common
    assert all(np.array_equal(ha[k], hb[k], equal_nan=True) for k in common)


# ── the job (service integration) ───────────────────────────────────────────


DKW = {"disguise_windows_per_family": 10, "disguise_min_per_family": 5,
       "disguise_families": ("tsmix", "tirex"), "public_suites": ("boom", "time"),
       "disguise_hidden_k": 0}


def _det(ctx):
    """Forecasts that depend on the window only (a real pod's per-window
    determinism): the fake pod's noise is redrawn per window from its history
    hash, so extra windows never shift another window's forecast."""
    from .test_laneb_arch_service import LEVELS

    real = ctx.transport
    targets = real(None).targets

    def spy(pod):
        tr = real(pod)
        orig = tr.pull

        def pull(local):
            orig(local)
            spec = tr.spec
            hs = tr.hists
            shapes = window_shapes([{"history": h, "h": z}
                                    for h, z in zip(hs, spec["horizons"], strict=True)])
            with np.load(local / "forecasts.npz") as z:
                arrays = {k: np.array(z[k]) for k in z.files}
            for k, noise in (("bar_q", 0.6), ("entry_q", 0.05), ("base_q", 0.3)):
                out = []
                for h, hz in zip(hs, spec["horizons"], strict=True):
                    t = np.asarray(targets[_hk(h)], dtype=np.float64)[..., :hz]
                    r = np.random.default_rng(int(_hk(h)[:8], 16) + len(k))
                    out.append((t + r.normal(0, noise, t.shape))[..., None]
                               + (LEVELS - .5) * .5)
                assert len(unpack(arrays[k], shapes)) == len(out)
                arrays[k] = pack(out)
            if spec.get("timestral"):
                # owner 2026-12-30: the pod's own Timestral run on the copies
                ix = spec["timestral"]["idx"]
                arrays["tim_q"] = pack(_fake_tim(targets, [hs[i] for i in ix],
                                                 [spec["horizons"][i] for i in ix]))
            np.savez(local / "forecasts.npz", **arrays)
            sd = spec.get("shadow_dis")
            if sd:
                _fake_shadow(tr.req, local, sd, targets, ctx.shadow_fault)
        tr.pull = pull
        return tr

    ctx.transport = spy


def _fake_shadow(req, local, sd, targets, fault):
    """The pod's SEPARATE shadow launches (pod_job._shadow_dis), played:
    every model forecasts the copies per window; ``fault`` = "nan" (the
    entry's forecast is NaN on a copy) or "slow" (its launch timed out)."""
    from .test_laneb_arch_service import LEVELS

    with np.load(Path(req) / "shadow_dis" / "histories.npz") as z:
        hs = [z[f"h{i}"] for i in range(sd["n"])]
    arrays, rec = {}, {}
    for k, noise in (("ref", 0.6), ("entry", 0.05), ("base", 0.3)):
        if k == "entry" and fault == "slow":
            rec[k] = {"ok": False, "code": "timeout", "detail": "batch 0"}
            continue
        out = []
        for h, hz in zip(hs, sd["horizons"], strict=True):
            t = np.asarray(targets[_hk(h)], dtype=np.float64)[..., :hz]
            r = np.random.default_rng(int(_hk(h)[:8], 16) + len(k))
            out.append((t + r.normal(0, noise, t.shape))[..., None] + (LEVELS - .5) * .5)
        if k == "entry" and fault == "nan":
            out[1][3, 4] = np.nan
        arrays[f"{k}_q"] = pack(out)
        rec[k] = {"ok": True, "walls": [9.9] * len(sd["order"]),
                  "finite": not (k == "entry" and fault == "nan")}
    if sd.get("timestral"):
        arrays["tim_q"] = pack(_fake_tim(targets, hs, sd["horizons"]))
        rec["timestral"] = {"ok": True}
    np.savez(local / "shadow_dis.npz", **arrays)
    reply = json.loads((local / "reply.json").read_text())
    reply["shadow_dis"] = {"main_elapsed_s": 12.0, **rec}
    (local / "reply.json").write_text(json.dumps(reply))


def _fake_tim(targets, hists, horizons, noise=0.5):
    """The judge pod's Timestral forecasts (owner 2026-12-30, pod_job
    compute_timestral), played as :func:`_fake_reference` plays them."""
    fetch = _fake_reference(targets, noise)
    return fetch([{"history": h, "h": int(hz)} for h, hz in zip(hists, horizons, strict=True)])


def _fake_reference(targets, noise=0.5):
    """The lane D eval host's reference forecasts (host_reference), played:
    per window, from its target (looked up by its history)."""
    from .test_laneb_arch_service import LEVELS

    def fetch(wins):
        out = []
        for w in wins:
            h = np.asarray(w["history"])
            hz = int(w.get("h") or np.shape(w["target"])[-1])
            t = np.asarray(targets[_hk(h)], dtype=np.float64)[..., :hz]
            r = np.random.default_rng(int(_hk(h)[:8], 16) + 99)
            out.append((t + r.normal(0, noise, t.shape))[..., None] + (LEVELS - .5) * .5)
        return out

    return fetch


def _job_ctx(tmp_path, monkeypatch, *, mode, fault=None):
    ctx, key, prov = _svc_ctx(tmp_path)
    ctx.cfg = replace(CFG, disguise_mode=mode, **DKW)
    rng = np.random.default_rng(7)
    extra = [_win(100 + i, 4100, rng, public=True) for i in range(60)]
    for i, w in enumerate(extra):
        w["family"] = f"d{i % 3}"
    # owner 2026-12-29: the parents are ONLY the host's dis_public (lane D's
    # public eval cut), never the job's public candidates
    ctx.extra = {**ctx.extra, "dis_public": extra}
    targets = ctx.transport(None).targets
    for w in extra:
        targets[_hk(w["history"])] = w["target"]
    import cascade.laneb_arch.augment as A

    orig = A.augment_windows

    def spy(parents, partners, **k):
        out = orig(parents, partners, **k)
        for w in out:
            targets[_hk(w["history"])] = w["target"]
        return out

    monkeypatch.setattr(A, "augment_windows", spy)
    # owner 2026-12-30: the Timestral forecasts come from the (fake) pod
    ctx.extra = {**ctx.extra, "disguise_dir": str(tmp_path / "state")}
    ctx.shadow_fault = fault
    _det(ctx)
    return ctx, key, prov


@pytest.mark.parametrize("fault", [None, "nan", "slow"])
def test_shadow_signs_the_off_row_and_writes_the_rule_beside_the_state(tmp_path, monkeypatch,
                                                                       fault):
    """Owner direction 2026-12-29: in SHADOW the copies run in separate pod
    launches after the job's whole flow, so the request's windows, batches,
    audits and the signed row are byte for byte the off ones, whatever the
    copies do (a NaN or a timed-out shadow launch is recorded only)."""
    from cascade.laneb_arch.service import run_job

    rows, specs = {}, {}
    for mode in ("off", "shadow"):
        ctx, key, _ = _job_ctx(tmp_path / mode, monkeypatch, mode=mode, fault=fault)
        seen = {}
        _spy_request(ctx, seen)
        assert run_job(ctx, key) == "judged"
        rows[mode] = Ledger(ctx.state).get(key)["row"]
        specs[mode] = seen
    assert rows["shadow"] == rows["off"]                        # nothing signed changes
    off, sh = specs["off"]["spec"], specs["shadow"]["spec"]
    sd = sh.pop("shadow_dis")
    assert sh == off                                            # the request is the off one
    assert len(specs["shadow"]["hists"]) == len(specs["off"]["hists"])
    assert all(np.array_equal(a, b) for a, b in zip(specs["off"]["hists"],
                                                    specs["shadow"]["hists"], strict=True))
    assert 10 <= sd["n"] <= 20 and sorted(i for b in sd["order"] for i in b) == \
        list(range(sd["n"])) and sd["deadline_s"] == 0.8 * CFG.job_timeout_seconds
    recs = list((tmp_path / "shadow" / "state" / DR.SIDE_DIR / "9680400").glob("*.json"))
    assert len(recs) == 1
    rec = json.loads(recs[0].read_text())
    assert rec["schema"] == DR.SCHEMA and rec["mode"] == "shadow"
    assert rec["signed"]["target_lcb"] == pytest.approx(rows["off"]["target_lcb"])
    assert not (tmp_path / "off" / "state").exists()
    if fault is None:
        assert rec["rule"]["n_public"] == sum(rec["copies"].values()) and not rec["error"]
        assert set(rec["stat"]["by_family"]) == {"tsmix", "tirex"}
        assert rec["floor"]["status"] == "not_computed" and "Timestral" in rec["floor"]["reason"]
        assert "point" in rec["floor"]["base_model"]
        assert rec["shadow_launches"]["entry"]["ok"]
        return
    assert rec["rule"] is None and rec["stat"] is None
    assert "shadow entry launch" in rec["error"]
    if fault == "nan":
        assert rec["shadow_launches"]["entry"]["finite"] is False
        assert "entry_check" in rec["shadow_launches"]
    else:
        assert rec["shadow_launches"]["entry"] == {"ok": False, "code": "timeout",
                                                   "detail": "batch 0"}


def test_the_pod_s_shadow_launches_never_touch_the_job_s_reply(tmp_path, monkeypatch):
    """pod_job._shadow_dis runs after the job's reply is written: a fault,
    a timeout or the deadline is recorded, the job's fields, forecasts and
    walls stay exactly as written, and no shadow wall enters wall_ratio."""
    import time

    import cascade.laneb_arch.pod_job as PJ
    from cascade.laneb_arch.sandbox import EntryFault

    req, out = tmp_path / "req", tmp_path / "out"
    (req / "shadow_dis").mkdir(parents=True)
    out.mkdir()
    hz = [16, 16, 16]
    np.savez(req / "shadow_dis" / "histories.npz", **{f"h{i}": np.arange(64.0) for i in range(3)})
    spec = {"job_key": "k", "shadow_dis": {"n": 3, "horizons": hz, "order": [[0, 1, 2]],
                                           "ids": ["a", "b", "c"], "deadline_s": 100.0},
            "ref": {"context": 4096}, "entry": {"context": 4096, "side_inputs": []},
            "king": {"context": 4096, "side_inputs": []}, "base": None,
            "min_batch_timeout": 120, "batch_slack": 2.0, "k_arch": 1.5,
            "gpu_mem_cap_mb": 1000}
    reply = {"schema": PJ.REPLY_SCHEMA, "job_key": "k", "ref": {"ok": True, "walls": [1.0]},
             "entry": {"ok": True, "walls": [1.2], "wall_ratio": 1.2,
                       "worst_batch_ratio": 1.2}}
    PJ._write(out, reply, {"entry_q": pack([np.zeros((16, 9))] * 2)})
    before = (out / "forecasts.npz").read_bytes()

    class Sess:
        walls, peak_mb = [99.0], 1

        def close(self):
            pass

    def fake_run(work, code_root, model_dir, spec_, hists, order, horizons, **kw):
        if Path(model_dir).name == "entry":
            raise EntryFault("timeout", "batch 0")
        if Path(model_dir).name == "king":
            raise RuntimeError("sandbox exploded")
        return Sess(), [np.zeros((h, 9)) for h in horizons]

    monkeypatch.setattr(PJ, "_run_model", fake_run)
    got = PJ._shadow_dis(tmp_path / "w", tmp_path, req, out, spec, reply, lim=None, common={},
                         t_start=time.monotonic())
    on_disk = json.loads((out / "reply.json").read_text())
    assert on_disk == got and (out / "forecasts.npz").read_bytes() == before
    assert {k: v for k, v in got.items() if k != "shadow_dis"} == reply
    rec = got["shadow_dis"]
    assert rec["ref"]["ok"] and rec["ref"]["walls"] == [99.0]
    assert rec["entry"] == {"ok": False, "code": "timeout", "detail": "batch 0"}
    assert rec["king"]["ok"] is False and rec["king"]["code"] == "RuntimeError"
    with np.load(out / "shadow_dis.npz") as z:
        assert sorted(z.files) == ["ref_q"]
    # past the deadline nothing launches; a charged-loss job runs no shadow at all
    late = PJ._shadow_dis(tmp_path / "w", tmp_path, req, out, spec, reply, lim=None, common={},
                          t_start=time.monotonic() - 1000)
    assert {v["code"] for k, v in late["shadow_dis"].items()
            if k != "main_elapsed_s"} == {"deadline"}
    lost = {**reply, "entry": {"ok": False, "code": "too_slow"}}
    got = PJ._shadow_dis(tmp_path / "w", tmp_path, req, out, spec, lost, lim=None, common={},
                         t_start=time.monotonic(), main_s=7.5)
    assert {k: v for k, v in got.items() if k != "shadow_dis"} == lost
    assert got["shadow_dis"] == {"main_elapsed_s": 7.5,
                                 "skipped": "the job's entry did not run clean"}


def test_shadow_refuses_a_job_whose_own_flow_ran_past_the_off_timeout(tmp_path):
    from cascade.laneb_arch.pod import PodInfraError
    from cascade.laneb_arch.service import _shadow_off_timeout

    out = tmp_path / "out"
    out.mkdir()
    (out / "reply.json").write_text(json.dumps({"shadow_dis": {"main_elapsed_s": 100.0}}))
    _shadow_off_timeout(out, 100.0)                       # within: decided as off decides
    with pytest.raises(PodInfraError, match="timeout"):
        _shadow_off_timeout(out, 99.0)                    # off would have timed out
    (out / "reply.json").write_text(json.dumps({}))
    with pytest.raises(PodInfraError):
        _shadow_off_timeout(out, 99.0)


def test_the_pull_brings_the_shadow_arrays_back(tmp_path):
    """The pull streams ``ssh tar | tar -x`` (2026-12-29: never the whole tar
    in box memory): the real pipe, with the pod's ssh played by ``cat``."""
    import io
    import subprocess
    import tarfile

    from cascade.laneb_arch.pod import PodHandle, PodInfraError, Transport

    def tar_of(names):
        blob = io.BytesIO()
        with tarfile.open(fileobj=blob, mode="w") as tf:
            for name in names:
                data = b"{}" if name.endswith(".json") else b"x"
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        return blob.getvalue()

    seen = []

    def run(argv, **kw):
        assert argv[:2] == ["bash", "-c"] and kw.get("capture_output")
        seen.append(argv[2])
        return subprocess.run(argv, **kw)

    pod = PodHandle(pod_id="p", host="h", port=22, user="root")
    for i, (names, ok) in enumerate(((("reply.json", "forecasts.npz", "shadow_dis.npz"), True),
                                     (("reply.json",), True),
                                     (("reply.json", "evil.sh"), True),
                                     (("x.npz",), False))):
        src = tmp_path / f"t{i}.tar"
        src.write_bytes(tar_of(names))
        tr = Transport(pod, run=run)
        tr._ssh_argv = lambda cmd, src=src: ["cat", str(src)]
        out = tmp_path / f"o{i}"
        if not ok:
            with pytest.raises(PodInfraError, match="no reply.json"):
                tr.pull(out)
            continue
        tr.pull(out)
        want = sorted(n for n in names if n == "reply.json" or n.endswith(".npz"))
        assert sorted(p.name for p in out.iterdir()) == want      # evil.sh never extracted
    tr = Transport(pod, run=run)
    tr._ssh_argv = lambda cmd: ["false"]
    with pytest.raises(PodInfraError, match="ssh rc=1"):
        tr.pull(tmp_path / "bad")
    assert all("PIPESTATUS[0]" in c for c in seen)


def test_enforce_signs_the_disguised_half(tmp_path, monkeypatch):
    from cascade.laneb_arch.service import run_job

    ctx, key, _ = _job_ctx(tmp_path, monkeypatch, mode="enforce")
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    rec = json.loads(next((tmp_path / "state" / DR.SIDE_DIR / "9680400").glob("*.json"))
                     .read_text())
    assert row["target_lcb"] == pytest.approx(rec["rule"]["target_lcb"])
    assert row["public_gain"] == pytest.approx(rec["stat"]["pub_point"])
    assert row["public_lcbs"]["public"] == pytest.approx(rec["stat"]["pub_lcb"])
    assert row["n_public"] == sum(rec["copies"].values())
    assert frozen_row_problem(row, STERMS) is None
    json.dumps(row, allow_nan=False)


@pytest.mark.parametrize("share", [0.0, 0.1])
def test_enforce_scores_the_raw_share_on_the_real_parents(tmp_path, monkeypatch, share):
    """Owner 2026-12-31 ~00:20 (``disguise_raw_share``): round(share x
    parents) parents are scored on themselves in the disguised stat, their
    group at exactly the share; 0.0 is today's job, row for row."""
    from cascade.laneb_arch.service import run_job

    base, key0, _ = _job_ctx(tmp_path / "base", monkeypatch, mode="enforce")
    assert run_job(base, key0) == "judged"
    row0 = Ledger(base.state).get(key0)["row"]
    ctx, key, _ = _job_ctx(tmp_path / "raw", monkeypatch, mode="enforce")
    ctx.cfg = replace(ctx.cfg, disguise_raw_share=share)
    made = {}
    real = DR.build_windows

    def spy(pool, **kw):
        out = real(pool, **kw)
        made.setdefault("calls", []).append((kw.get("raw_share"), out))
        return out

    monkeypatch.setattr(DR, "build_windows", spy)
    assert run_job(ctx, key) == "judged"
    row = Ledger(ctx.state).get(key)["row"]
    rec = json.loads(next((tmp_path / "raw" / "state" / DR.SIDE_DIR / "9680400")
                          .glob("*.json")).read_text())
    ((got_share, wins),) = made["calls"]
    assert got_share == share
    raw = [w for w in wins if w["aug_family"] == SD.RAW_FAMILY]
    if share == 0.0:
        assert raw == [] and row == row0
        return
    assert len(raw) == SD.raw_count(60, share) and rec["copies"]["raw"] == len(raw)
    assert rec["stat"]["by_family"]["raw"][0] == len(raw)
    by = rec["stat"]["by_family"]
    dis = [g for g in by if g != SD.RAW_FAMILY]
    want = share * by["raw"][1] + (1 - share) * float(np.mean([by[g][1] for g in dis]))
    assert rec["stat"]["pub_point"] == pytest.approx(want, abs=1e-12)
    assert row["n_public"] == sum(rec["copies"].values())
    assert frozen_row_problem(row, STERMS) is None
    json.dumps(row, allow_nan=False)


def test_enforce_short_family_is_ours_never_a_verdict(tmp_path, monkeypatch):
    from cascade.laneb_arch.service import run_job

    ctx, key, prov = _job_ctx(tmp_path, monkeypatch, mode="enforce")
    ctx.cfg = replace(ctx.cfg, disguise_min_per_family=10, disguise_windows_per_family=10,
                      disguise_families=("tsmix", "tirex", "mvmix"))   # no multivariate parent
    st = run_job(ctx, key)
    job = Ledger(ctx.state).get(key)
    assert st in ("failed", "abandoned") and job["row"] is None
    assert "disguise_short" in job["error"] and prov.rented == []   # before any rental


# ── the retro replay ────────────────────────────────────────────────────────


def _dig(c):
    return c * 64


def _crown(st, *, ent, king, block, live_gain, live_lcb, hk="hk", uid=1):
    k = job_key(block - 900, ent, king)
    Ledger(st).ensure(k, hotkey=hk, uid=uid, reveal_ts=1, king_kind="arch")
    st.arch_jobs[k].update(status="folded", folded_at=block,
                           row={"passed": True, "live_gain": live_gain, "live_lcb": live_lcb,
                                "n_live": 200, "target_lcb": 0.05})
    st.record(DomainWin(domain=SLOT, hotkey=hk, uid=uid, round_id=f"r{block}",
                        merge_block=block, gen_ref="", target_lcb=0.05,
                        rebased_pointer=ent, king_pointer=king, targets=(SLOT,)))


def _copies(n=40):
    rng = np.random.default_rng(5)
    out = []
    for f in ("tsmix", "tirex"):
        for i in range(n):
            hist = 10 + np.sin(np.arange(64) / 5.0 + i) + rng.normal(0, .1, 64)
            tgt = 10 + np.sin(np.arange(64, 80) / 5.0 + i) + rng.normal(0, .1, 16)
            out.append({"window_id": f"dis|p{f}{i}|{f}", "parent": f"p{f}{i}",
                        "source": "time", "family": f"d{i % 8}", "aug_family": f, "h": 16,
                        "history": hist, "target": tgt, "seasonal_period": 1})
    return out


def _fc(wins, noise, seed):
    from .test_laneb_arch_service import LEVELS

    r = np.random.default_rng(seed)
    return [(np.asarray(w["target"]) + r.normal(0, noise, 16))[..., None] + (LEVELS - .5) * .5
            for w in wins]


RCFG = replace(ArchConfig(), disguise_mode="enforce", disguise_families=("tsmix", "tirex"),
               disguise_min_per_family=20, public_suites=("boom", "time"),
               disguise_hidden_k=0)


def _chain():
    """ref -> A (good) -> B (a memoriser: bad on every copy) -> C (good,
    crowned over B)."""
    st = LaneBState()
    A, B, C = _dig("a"), _dig("b"), _dig("c")
    _crown(st, ent=A, king=REF, block=9000, live_gain=0.05, live_lcb=0.02, hk="hkA", uid=1)
    _crown(st, ent=B, king=A, block=9900, live_gain=0.04, live_lcb=0.01, hk="hkB", uid=2)
    _crown(st, ent=C, king=B, block=10800, live_gain=0.10, live_lcb=0.07, hk="hkC", uid=3)
    return st, A, B, C


def _forecasts(wins, A, B, C, **over):
    fc = {REF: _fc(wins, 0.8, 1), A: _fc(wins, 0.4, 2), B: _fc(wins, 1.5, 3),
          C: _fc(wins, 0.15, 4)}
    fc.update(over)
    return fc


def _replay(st, wins, fc, cfg=RCFG):
    # owner 2026-12-29 ~13:00: the Timestral reference's forecasts on the copies
    return DR.replay(st, cfg=cfg, terms=TERMS, genesis=REF, windows=wins, forecasts=fc,
                     base_q=_fc(wins, 0.5, 9), horizon=16, seed="t", ref_q=_fc(wins, 0.5, 19))


def test_the_retro_walk_removes_the_memoriser_and_chains_the_live_half():
    st, A, B, C = _chain()
    wins = _copies()
    out = _replay(st, wins, _forecasts(wins, A, B, C))
    assert out["state"] == SD.COMPLETE
    assert out["passed"] == [A, C] and out["failed"] == [B] and out["survivor"] == C
    steps = {s["challenger"]: s for s in out["steps"]}
    assert steps[A]["live"]["how"] == "exact" and steps[A]["vs"] == REF
    assert steps[B]["wins"] is False and steps[B]["seeds"][0]["disguised"]["point"] < 0
    # C never duelled A: its live half is chained through B (0.10 + R(B) - R(A))
    assert steps[C]["vs"] == A and steps[C]["live"]["how"] == "chained"
    assert steps[C]["live"]["mean"] == pytest.approx(0.10 + 0.04)
    json.dumps(out, allow_nan=False)


def test_a_direct_signed_job_beats_the_chain():
    st, A, B, C = _chain()
    k = job_key(10000, C, A)
    Ledger(st).ensure(k, hotkey="hkC", uid=3, reveal_ts=1, king_kind="arch")
    st.arch_jobs[k].update(status="folded", folded_at=10800, stale="king changed since judged",
                           row={"passed": False, "live_gain": 0.03, "live_lcb": 0.0})
    wins = _copies()
    out = _replay(st, wins, _forecasts(wins, A, B, C))
    s = next(s for s in out["steps"] if s.get("challenger") == C)
    assert s["live"]["how"] == "direct" and s["live"]["mean"] == pytest.approx(0.03)


def test_a_crash_fails_the_crown_and_infra_retries():
    st, A, B, C = _chain()
    wins = _copies()
    out = _replay(st, wins, _forecasts(wins, A, B, C, **{A: {"crash": "child_died"}}))
    assert out["state"] == SD.COMPLETE and A in out["failed"]
    assert next(s for s in out["steps"] if s.get("challenger") == A)["status"] == SD.CRASH
    fc = _forecasts(wins, A, B, C)
    fc.pop(REF)                                   # the reference unscored: ours
    out = _replay(st, wins, fc)
    assert out["state"] == SD.INCOMPLETE and out["survivor"] is None


def test_a_failed_run_check_walks_back_to_the_previous_standing_king():
    """Owner direction 2026-12-29: the king the replay would restore must
    pass the run check on the judge image; failing it (batch_coupled) is a
    crash, so its crown fails and the walk falls back automatically."""
    st, A, B, C = _chain()
    wins = _copies()
    out = _replay(st, wins, _forecasts(wins, A, B, C, **{C: {"crash": "batch_coupled"}}))
    assert out["survivor"] == A and out["failed"] == [B, C]
    out = _replay(st, wins, _forecasts(wins, A, B, C, **{A: {"crash": "batch_coupled"},
                                                         C: {"crash": "batch_coupled"}}))
    assert out["survivor"] == REF and out["passed"] == []


def test_an_own_cause_vacate_returns_the_throne_to_the_reference():
    st, A, B, C = _chain()
    k = job_key(9300, _dig("e"), A)           # A could not run on a job at 9300
    Ledger(st).ensure(k, hotkey="hkE", uid=9, reveal_ts=1, king_kind="arch")
    st.arch_jobs[k].update(status="bar_fault", error="child_died")
    wins = _copies()
    out = _replay(st, wins, _forecasts(wins, A, B, C))
    ev = [s for s in out["steps"] if s.get("event")]
    assert ev == [{"event": "vacate", "digest": A, "reason": "king_could_not_run",
                   "block": 9300}]
    assert next(s for s in out["steps"] if s.get("challenger") == B)["vs"] == REF
    assert out["vacates"] == [{"block": 9300, "digest": A, "reason": "king_could_not_run"}]


def test_the_run_record_is_once_and_the_fold_reinstates_the_original_crown():
    st, A, B, C = _chain()
    # C sits; the replay decides A survives (pretend: C failed)
    assert st.wins[SLOT].rebased_pointer == C
    rec = DR.begin(st, settlement=11700, genesis=REF)
    assert DR.begin(st, settlement=12600, genesis=REF) is rec        # idempotent
    assert rec["state"] == DR.TESTING and rec["sitting_at_start"] == C
    assert Ledger(st).open_for(hotkey="") == 0 and Ledger(st).to_fold(10 ** 9) == []
    DR.decide(st, settlement=11700, outcome={"survivor": A, "passed": [A], "failed": [B, C],
                                             "steps": []})
    assert sitting_bar(st, "", reference_digest=REF) == (A, "arch")   # before the fold
    rows = fold(st, boundary=12600, round_id="r", lane_d_king_digest="", terms=TERMS,
                reference_digest=REF)
    assert rows[0]["vacated"] == DR.VACATE and rows[0]["king_digest"] == C
    assert rows[0][DR.INFO]["reinstated"] == A and rows[0][DR.INFO]["failed"] == [B, C]
    assert st.wins[SLOT].rebased_pointer == A and st.wins[SLOT].merge_block == 9000
    assert DR.run_record(st)["state"] == DR.APPLIED
    assert fold(st, boundary=13500, round_id="r2", lane_d_king_digest="", terms=TERMS,
                reference_digest=REF) == []                            # never again
    json.loads(st.to_json())


def test_no_surviving_crown_reopens_the_slot_vs_the_reference():
    st, A, B, C = _chain()
    DR.begin(st, settlement=11700, genesis=REF)
    DR.decide(st, settlement=11700, outcome={"survivor": REF, "passed": [], "failed": [A, B, C],
                                             "steps": []})
    assert sitting_bar(st, "", reference_digest=REF) == (REF, "reference")
    rows = fold(st, boundary=12600, round_id="r", lane_d_king_digest="", terms=TERMS,
                reference_digest=REF)
    assert SLOT not in st.wins and rows[0]["vacated"] == DR.VACATE
    assert rows[0][DR.INFO]["reinstated"] is None


# ── the retro pod job ───────────────────────────────────────────────────────


def test_the_retro_pod_request_and_reply(tmp_path, monkeypatch):
    import cascade.laneb_arch.pod_job as PJ
    from cascade.laneb_arch.artifact import check_entry
    from cascade.laneb_arch.sandbox import EntryFault

    from .test_laneb_arch_service import _entry

    ctx, _key, _ = _svc_ctx(tmp_path)
    wins = _copies(10)
    kings = []
    for s in ("k0", "k1"):
        d = _entry(tmp_path / s)
        kings.append((s, d, check_entry(d, CFG, param_cap=10 ** 12, contexts=(4096,))))
    got = DR.retro_request(tmp_path / "req", key="disguise_retro:900", windows=wins,
                           kings=kings, ctx=ctx, ref_dir=ctx.bar.lane_d_dir, seed=3)
    spec = json.loads((tmp_path / "req" / "request.json").read_text())
    assert spec["retro"]["kings"] == [{"slot": "k0", "context": 4096, "side_inputs": []},
                                      {"slot": "k1", "context": 4096, "side_inputs": []}]
    assert spec["entry"] is None and spec["king"] is None and spec["audit"] == []
    order, fresh = PJ.split_orders(spec, spec["n"], spec["horizons"])
    assert fresh is None and sorted(i for b in order for i in b) == list(range(len(wins)))
    assert (tmp_path / "req" / "kings" / "k1" / "weights.safetensors").is_file()
    assert sorted(w["window_id"] for w in got["order"]) == sorted(w["window_id"] for w in wins)
    with np.load(tmp_path / "req" / "histories.npz") as z:
        assert "target" not in str(z.files)

    class Sess:
        walls, peak_mb = [1.0], 10

        def close(self):
            pass

    seen_kw = {}

    def fake_run(work, code_root, model_dir, spec_, hists, order_, horizons, **kw):
        seen_kw[Path(model_dir).name] = kw
        if Path(model_dir).name == "k1":       # the run check: its singleton audit differs
            raise EntryFault("batch_coupled", "a window's forecast depends on its batch")
        return Sess(), [np.zeros((h, 9)) + 1.0 for h in horizons]

    monkeypatch.setattr(PJ, "_run_model", fake_run)
    out = tmp_path / "out"
    rq = [np.zeros((h, 9)) + 2.0 for h in spec["horizons"]]
    rep = PJ._retro_kings(tmp_path / "w", tmp_path, tmp_path / "req", out, spec, [None] * 20,
                          spec["horizons"], order, {"schema": PJ.REPLY_SCHEMA,
                                                    "job_key": spec["job_key"]},
                          {"base_q": pack(rq)}, rq, common={}, lim=None,
                          timeouts=[60.0] * len(order), side_arrays={})
    audit = spec["retro"]["audit"]
    assert audit and seen_kw["k0"]["audit"] == audit and seen_kw["k0"]["audit_tol"] == 1e-3
    assert rep["kings"]["k0"]["ok"] and rep["kings"]["k0"]["audit_n"] == len(audit)
    assert rep["kings"]["k1"]["ok"] is False and rep["kings"]["k1"]["code"] == "batch_coupled"
    fc, base_q = DR.retro_forecasts(out, rep, got["order"], [("k0", _dig("a")),
                                                             ("k1", _dig("b"))],
                                    horizon=16, genesis=REF)
    assert fc[_dig("b")] == {"crash": "batch_coupled"} and len(fc[_dig("a")]) == len(wins)
    assert len(fc[REF]) == len(wins) and len(base_q) == len(wins)
    checks = DR.run_checks(rep, [("k0", _dig("a")), ("k1", _dig("b"))], fc)
    assert checks[_dig("a")]["ok"] and not checks[_dig("b")]["ok"]
    assert checks[_dig("b")]["code"] == "batch_coupled"


# ── the dispatcher's retro step ─────────────────────────────────────────────


def _disp(tmp_path, mode, every=2):
    from cascade.laneb_arch import dispatch as D

    from .test_laneb_arch_dispatch import FakeValidator, _dcfg

    tmp_path.mkdir(parents=True, exist_ok=True)
    v = FakeValidator(tmp_path)
    cfg = replace(ArchConfig(), disguise_mode=mode, disguise_retro_shadow_every=every,
                  public_suites=("boom", "time"), disguise_hidden_k=0,
                  reference={"label": "ref", "key": "k", "config_sha256": "1" * 64,
                             "weights_sha256": "2" * 64})
    rt = SimpleNamespace(cfg=cfg, state_dir=tmp_path)
    d = D.Dispatcher(v, rt, _dcfg(tmp_path), chain_factory=lambda: None,
                     provider=SimpleNamespace(), host=SimpleNamespace(), run_job=None)
    st, A, B, C = _chain()
    v.state = st
    return v, d, (A, B, C)


def test_the_dispatcher_decides_once_in_enforce_and_only_logs_in_shadow(tmp_path,
                                                                         monkeypatch):
    from cascade.laneb_arch.config import reference_digest

    calls = []
    v, d, (A, B, C) = _disp(tmp_path / "e", "enforce")
    ref = reference_digest(d.rt.cfg.reference)
    outcomes = [{"state": SD.INCOMPLETE, "why": "rent: X", "survivor": None, "steps": [],
                 "passed": [], "failed": []},
                {"state": SD.COMPLETE, "survivor": A, "passed": [A], "failed": [B, C],
                 "steps": [], "vacates": []}]

    def run(p, snap, crowns, r):
        calls.append([c["challenger"] for c in crowns])
        assert r == ref
        return outcomes[len(calls) - 1]

    monkeypatch.setattr(d, "_retro_run", run)
    p = SimpleNamespace()
    d.disguise_retro(900, None, p)
    rec = DR.run_record(v.state)
    assert rec["state"] == DR.TESTING and rec["tries"][0]["why"] == "rent: X"
    d.disguise_retro(1800, None, p)
    assert DR.run_record(v.state)["state"] == DR.DECIDED and calls == [[A, B, C]] * 2
    d.disguise_retro(2700, None, p)                       # decided: never re-run
    assert len(calls) == 2
    assert (tmp_path / "e" / DR.SIDE_DIR / "retro" / "1800.json").is_file()

    calls.clear()
    outcomes[0] = outcomes[1]
    v, d, _ = _disp(tmp_path / "s", "shadow", every=2)
    monkeypatch.setattr(d, "_retro_run", run)
    before = v.state.to_json()
    for b in (900, 1800, 2700, 2700):
        d.disguise_retro(b, None, p)
    assert len(calls) == 2                                # boundaries 900 and 2700
    assert v.state.to_json() == before and DR.run_record(v.state) is None
    rec = json.loads((tmp_path / "s" / DR.SIDE_DIR / "retro" / "900.json").read_text())
    assert rec["mode"] == "shadow" and rec["survivor"] == A and rec["failed"] == [B, C]


def test_the_shadow_retro_runs_once_by_default_then_every_n(tmp_path):
    from cascade.laneb_arch.disguise import shadow_retro_done, shadow_retro_due

    def seq(d, every, n, fail=()):
        out = []
        for b in range(1, n + 1):
            due = shadow_retro_due(d, b, every)
            out.append(due)
            if due and b not in fail:
                shadow_retro_done(d, b)
        return out

    assert seq(tmp_path / "a", 0, 5) == [True, False, False, False, False]
    assert shadow_retro_due(tmp_path / "a", 5, 0) is False          # the same boundary again
    assert seq(tmp_path / "b", 3, 7) == [True, False, False, True, False, False, True]


def test_a_failed_shadow_retro_is_retried_at_the_next_boundary(tmp_path):
    """2026-12-29 dry run: the boundary was marked seen BEFORE the run, so a
    failed first shadow retro was never retried. Only a complete run counts."""
    from cascade.laneb_arch.disguise import shadow_retro_done, shadow_retro_due

    d = tmp_path / "s"
    assert shadow_retro_due(d, 900, 0) is True           # runs, fails (no done)
    assert shadow_retro_due(d, 900, 0) is False          # a re-call of that boundary
    assert shadow_retro_due(d, 1800, 0) is True          # retried
    shadow_retro_done(d, 1800)
    assert shadow_retro_due(d, 2700, 0) is False         # once it succeeded: never again
    e = tmp_path / "e"
    assert shadow_retro_due(e, 900, 2) is True
    assert shadow_retro_due(e, 1800, 2) is True          # the first never succeeded
    shadow_retro_done(e, 1800)
    assert [shadow_retro_due(e, b, 2) for b in (2700, 3600)] == [False, True]


def test_a_paused_boundary_still_runs_the_retro(tmp_path):
    """#1154's judging_paused holds every challenger job, never the disguise
    retro (it restores a king; it judges and crowns nothing)."""
    from types import SimpleNamespace

    from cascade.laneb_arch.dispatch import Dispatcher

    calls = []
    d = Dispatcher.__new__(Dispatcher)
    d.rt = SimpleNamespace(cfg=SimpleNamespace(judging_paused=True))
    d.pause_boundary = lambda b: calls.append(("pause", b)) or []
    d.retro_while_paused = lambda b: calls.append(("retro", b))
    d.abandon_stale = lambda b: calls.append(("plan", b))
    assert d.run_boundary(9_900_000) == []
    assert calls == [("pause", 9_900_000), ("retro", 9_900_000)]


# ── pre-enforce fixes (2026-12-29 dry run + owner changes) ──────────────────


def _lane_d_indexes(tmp_path):
    from .test_laneb_arch_v2_rules import _pub_index

    return {"gift_eval_pretrain": _pub_index(tmp_path, "gift_eval_pretrain",
                                             [("alpha", "H", 30, 6000, 1),
                                              ("delta", "D", 20, 1500, 1)]),
            "rmisc": _pub_index(tmp_path, "rmisc", [("beta", "H", 6, 5000, 3)])}


def _reader(row):
    t = np.arange(int(row["length"]), dtype=np.float64)
    k = int(row["ordinal"]) + 1
    return np.stack([10 + c + np.sin(t / (5 + k + c)) for c in range(int(row["n_channels"]))])


class _Mirror:
    workers = None

    def __init__(self, idx):
        self.idx = idx

    def reader(self, d):
        return self.idx[d["source"]], _reader


def test_the_parents_are_lane_d_s_public_cut_never_the_bench_suites(tmp_path):
    """Owner 2026-12-29: lane B's disguise parents come ONLY from lane D's
    public eval (GIFT-Eval pretrain + rmisc); lane B's own public half stays
    the configured suites. The per-job fetch never re-asks the parents."""
    from cascade.laneb_arch.dispatch import Dispatcher, job_fetch_request
    from cascade.validator.lane_d import public_draws
    from cascade.validator.lane_d_public import PUBLIC_KEEP_TOTAL
    from tests.accept.w_hz import helpers as hz

    idx = _lane_d_indexes(tmp_path)
    bh = "0x" + "cd" * 32
    p = SimpleNamespace(lane_d_cfg=hz.band_cfg(), block_hash=bh,
                        pin={"snapshot": "pool_d-x", "sha256": "f" * 64},
                        extra={"max_channels": 32})
    jobs = [{"key": "k1", "entry_digest": "e" * 64}]
    cfg = replace(ArchConfig(public_suites=("boom", "time")), disguise_mode="shadow")
    fake = SimpleNamespace(cfg=SimpleNamespace(public_indexes={k: str(v) for k, v in idx.items()}),
                           rt=SimpleNamespace(cfg=cfg))
    req = Dispatcher.host_request(fake, p, jobs)
    assert req["public"] == {"suites": ["boom", "time"], "root": "/data/bench",
                             "n_keep": cfg.public_windows}          # no BOOM/TIME parents
    dis = req["dis_public"]
    assert {d["source"] for d in dis["draws"]} == {"gift_eval_pretrain", "rmisc"}
    assert dis["draws"] == public_draws(p.lane_d_cfg, fake.cfg.public_indexes, bh)
    assert dis["n_keep"] == PUBLIC_KEEP_TOTAL and dis["max_history"] == DR.PARENT_MAX_HISTORY
    assert "dis_public" not in job_fetch_request(req, "k1")
    retro = Dispatcher.host_request(fake, p, [], public=False)
    assert retro["public"] is None and retro["dis_public"] == dis
    assert "dis_public" not in Dispatcher.host_request(fake, p, [{"key": "d", "defence": True}])
    fake.rt.cfg = ArchConfig(public_suites=("boom", "time"))           # off: nothing asked
    assert "dis_public" not in Dispatcher.host_request(fake, p, jobs)
    fake.rt.cfg = cfg
    fake.cfg.public_indexes = {}                                       # no lane D indexes
    assert "dis_public" not in Dispatcher.host_request(fake, p, jobs)


def test_the_eval_host_serves_lane_d_s_kept_cut_with_histories_cut(tmp_path, monkeypatch):
    from cascade.laneb_arch import host_windows as H
    from cascade.laneb_arch import windows as W
    from cascade.validator.lane_d import lane_d_config_record, public_draws
    from cascade.validator.lane_d_public import draw_series, keep_public, read_public_windows
    from tests.accept.w_hz import helpers as hz

    idx = _lane_d_indexes(tmp_path)
    cfg = hz.band_cfg()
    bh = "0x" + "cd" * 32
    draws = public_draws(cfg, {k: str(v) for k, v in idx.items()}, bh)
    dis = {"draws": draws, "series": draw_series(draws), "n_keep": 40, "max_history": 1024}
    got = H.dis_parents(dis, public_root=None, mirror=_Mirror(idx), block_hash=bh,
                        max_channels=32)
    allw = [w for d in draws for w in read_public_windows(
        d, index_dir=idx[d["source"]], reader=_reader, block_hash=bh, max_channels=32)[0]]
    kept, _ = keep_public(allw, boundary_block_hash=bh, series=draw_series(draws), total=40)
    assert [w["window_id"] for w in got] == [w["window_id"] for w in kept] and len(got) == 40
    full = {w["window_id"]: w for w in kept}
    for w in got:
        hist = np.asarray(w["history"])
        assert hist.shape[-1] == min(1024, np.shape(full[w["window_id"]]["history"])[-1])
        assert np.array_equal(hist, np.asarray(full[w["window_id"]]["history"])[..., -1024:])
        assert w["pool_series_id"] == f"{w['source']}:{w['series_id']}" and w["h"] >= 1
    assert any(np.shape(full[w["window_id"]]["history"])[-1] > 1024 for w in got)
    # serve: the reply carries them as dis_public; the plan request's jobs are untouched
    monkeypatch.setattr(W, "load_live_pool", lambda d, c, **kw: ({"sha256": "f" * 64}, {}))
    monkeypatch.setattr(W, "series_meta", lambda d: {})
    req = {"schema": H.REQUEST_SCHEMA, "snapshot": "pool_d-1", "pool_sha256": "f" * 64,
           "lane_d": lane_d_config_record(cfg), "max_channels": 32, "block_hash": bh,
           "live_windows": 10, "jobs": [], "public": None, "dis_public": dis}
    out = tmp_path / "o.npz"
    reply = json.loads(json.dumps(H.serve(json.dumps(req).encode(), pool_root=tmp_path,
                                          out=out, mirror=_Mirror(idx))))
    from cascade.laneb_arch.dispatch import dis_public_windows

    with np.load(out) as z:
        back = dis_public_windows(reply, {k: z[k] for k in z.files})
    assert [w["window_id"] for w in back] == [w["window_id"] for w in got]
    assert all(np.array_equal(a["history"], b["history"]) for a, b in zip(back, got,
                                                                           strict=True))


def test_host_windows_streams_the_npz_to_disk_and_reads_it_lazily(tmp_path):
    """2026-12-29 dry run (box memory): the npz was held as stdout bytes, a
    BytesIO and a dict of every array. It is now streamed into a file that
    is unlinked once open, and each array is read only when used."""
    import io

    from cascade.laneb_arch import dispatch as D

    from .test_laneb_arch_dispatch import _dcfg

    arrays = {f"a{i}": np.arange(1000.0) + i for i in range(5)}
    blob = io.BytesIO()
    np.savez(blob, **arrays)
    calls = []

    def run(argv, **kw):
        calls.append(kw)
        if "stdout" in kw:                                     # ssh cat > file
            kw["stdout"].write(blob.getvalue())
            return SimpleNamespace(returncode=0, stderr=b"")
        return SimpleNamespace(returncode=0, stdout=(json.dumps(
            {"ok": True, "arrays": 5}) + "\n").encode(), stderr=b"")

    cfg = _dcfg(tmp_path)
    hw = D.HostWindows(cfg, run=run)
    hw._host = lambda: SimpleNamespace(name="h", workdir="/w", remote_python="python",
                                       user="root", host="h", port=22, key_path=None)
    import cascade.trainer.remote as R

    old = R.build_ssh_argv
    R.build_ssh_argv = lambda host, cmd: ["ssh", cmd]
    try:
        reply, got = hw.windows({"schema": "x"})
    finally:
        R.build_ssh_argv = old
    assert reply["ok"] and "capture_output" not in calls[1] and calls[1]["input"] == b""
    assert isinstance(got, np.lib.npyio.NpzFile) and sorted(got.files) == sorted(arrays)
    assert list(Path(cfg.work_dir).iterdir()) == []            # unlinked once open
    assert np.array_equal(got["a3"], arrays["a3"])
    got.close()


def test_no_lane_d_parents_is_disguise_short_in_enforce_and_nothing_in_shadow(tmp_path,
                                                                            monkeypatch):
    """Owner 2026-12-29: no fallback to the job's public candidates or the
    aug parents (BOOM / TIME): without the host's lane D parents an enforce
    job is ``disguise_short`` before any rental (ours), a shadow job has no
    copies."""
    from cascade.laneb_arch.service import _dis_windows

    for mode in ("enforce", "shadow"):
        ctx, key, _ = _job_ctx(tmp_path / mode, monkeypatch, mode=mode)
        ctx.extra = {k: v for k, v in ctx.extra.items() if k != "dis_public"}
        ctx.public = list(ctx.public) + [_pubwin(500 + i, np.random.default_rng(i))
                                         for i in range(30)]
        job = Ledger(ctx.state).get(key)
        if mode == "enforce":
            with pytest.raises(JobFailed, match="disguise_short"):
                _dis_windows(ctx, job, [], [], [], False)
        else:
            assert _dis_windows(ctx, job, [], [], [], False) == []


def test_enforce_holds_challenger_jobs_until_a_fold_applied_the_retro(tmp_path):
    """2026-12-29 dry run: at the flip ~27 queued jobs ran against the
    reference before the retro. Under enforce no challenger job is planned
    until the retro's outcome is APPLIED (the queue waits; the retro runs)."""
    v, d, _ = _disp(tmp_path / "e", "enforce")
    calls = []
    d.disguise_retro = lambda b, chain, p: calls.append(("retro", b))
    d.abandon_stale = lambda b: calls.append(("stale", b)) or []
    d.chain_factory = lambda: None

    def prepare(b, chain, **kw):
        calls.append(("prepare", b))
        return None

    d.prepare = prepare
    assert d.retro_hold() == DR.TESTING
    assert d.run_boundary(900) == [] and ("prepare", 900) not in calls
    assert calls == [("stale", 900), ("retro", 900)]
    rec = DR.begin(v.state, settlement=900, genesis=REF)
    for state, held in ((DR.TESTING, True), (DR.DECIDED, True), (DR.APPLIED, False)):
        rec["state"] = state
        calls.clear()
        d.run_boundary(1800)
        assert (("prepare", 1800) in calls) is (not held), state
    for mode in ("shadow", "off"):
        _v, ds, _ = _disp(tmp_path / mode, mode)
        assert ds.retro_hold() is None
    # no pinned reference: the retro cannot run, so nothing is held for it
    d.rt = SimpleNamespace(cfg=replace(d.rt.cfg, reference={}), state_dir=d.rt.state_dir)
    rec["state"] = DR.TESTING
    assert d.retro_hold() is None


def test_the_retro_asks_only_the_parents_and_scrubs_its_pod_before_terminate(tmp_path,
                                                                           monkeypatch):
    """2026-12-29 dry run: the retro pulled the whole public half (1.21 GB at
    public_windows 3000) to use only the parents, and terminated its pod
    without the scrub every judge job gets."""
    from cascade.laneb_arch.pod import PodHandle, PodInfraError

    v, d, _ = _disp(tmp_path, "enforce")
    d.rt = SimpleNamespace(cfg=replace(d.rt.cfg, disguise_min_per_family=5),
                           state_dir=d.rt.state_dir)
    asked, order = [], []
    wins = [_pubwin(i, np.random.default_rng(i)) for i in range(20)]

    def windows(req):
        asked.append(req)
        from cascade.laneb_arch import host_windows as H

        arrays: dict = {}
        return ({"ok": True, "dis_public": [H.split_record(w, f"d.{i}", arrays)
                                            for i, w in enumerate(wins)]}, arrays)

    # owner 2026-12-30: the Timestral reference is forecast by the retro pod
    d.host = SimpleNamespace(windows=windows)
    monkeypatch.setattr(d, "host_request", lambda p, jobs, **kw: asked.append(kw) or {
        "public": None, "dis_public": {"draws": []}})

    class Tr:
        def push_code(self, *a):
            order.append("push")
            raise PodInfraError("push_code rc=255")

        def scrub(self):
            order.append("scrub")

    class Prov:
        def rent(self, **kw):
            order.append("rent")
            return PodHandle(pod_id="p1", host="h", port=22)

        def terminate(self, pod_id):
            order.append(f"terminate:{pod_id}")

    d.provider = Prov()
    ctx = SimpleNamespace(transport=lambda pod: Tr(), code_bundle=lambda: (b"", "h"),
                          expected_git_head="h", expected_package_hash="x")
    d.job_context = lambda *a, **k: ctx
    def common(root, **k):
        (Path(root) / "common").mkdir(parents=True)
        return {"o": {}, "side": None, "order": []}

    def shards(root, c, **k):
        (Path(root) / "s0" / "req").mkdir(parents=True)
        return [{"j": 0, "dir": Path(root) / "s0", "kings": [],
                 "key": DR.shard_key(k["key"], 0, 1), "timestral": {"timeout_s": 600.0}}]

    monkeypatch.setattr(DR, "retro_common", common)
    monkeypatch.setattr(DR, "retro_shard_requests", shards)
    DR.begin(v.state, settlement=900, genesis=REF)
    p = SimpleNamespace(boundary=900, block_hash="0x" + "a" * 64,
                        lane_d_cfg=SimpleNamespace(horizon=16, contexts=(4096,)),
                        bar=SimpleNamespace(lane_d_dir=tmp_path))
    out = d._retro_run(p, v.state, [], REF)
    assert out["state"] == SD.INCOMPLETE and "push_code" in out["why"]
    assert asked[0] == {"public": False}                        # parents only
    assert order == ["rent", "push", "scrub", "terminate:p1"]
    # a host that serves no parents: incomplete, nothing rented
    order.clear()
    d.host = SimpleNamespace(windows=lambda req: ({"ok": True}, {}))
    out = d._retro_run(p, v.state, [], REF)
    assert out["state"] == SD.INCOMPLETE and "dis_public" in out["why"] and order == []


def test_the_retro_never_takes_the_raw_share(tmp_path, monkeypatch):
    """The one-time retro (already applied in both lanes) builds every parent
    disguised whatever ``disguise_raw_share`` says."""
    v, d, _ = _disp(tmp_path, "enforce")
    d.rt = SimpleNamespace(cfg=replace(d.rt.cfg, disguise_min_per_family=5,
                                       disguise_raw_share=0.2), state_dir=d.rt.state_dir)
    wins = [_pubwin(i, np.random.default_rng(i)) for i in range(20)]

    def windows(req):
        from cascade.laneb_arch import host_windows as H

        arrays: dict = {}
        return ({"ok": True, "dis_public": [H.split_record(w, f"d.{i}", arrays)
                                            for i, w in enumerate(wins)]}, arrays)

    d.host = SimpleNamespace(windows=windows)
    monkeypatch.setattr(d, "host_request", lambda p, jobs, **kw: {
        "public": None, "dis_public": {"draws": []}})
    built = []
    real = DR.build_windows

    def spy(pool, **kw):
        out = real(pool, **kw)
        built.append((kw, out))
        raise RuntimeError("stop after the build")

    monkeypatch.setattr(DR, "build_windows", spy)
    DR.begin(v.state, settlement=900, genesis=REF)
    p = SimpleNamespace(boundary=900, block_hash="0x" + "a" * 64,
                        lane_d_cfg=SimpleNamespace(horizon=16, contexts=(4096,)),
                        bar=SimpleNamespace(lane_d_dir=tmp_path))
    with contextlib.suppress(RuntimeError):
        d._retro_run(p, v.state, [], REF)
    ((kw, out),) = built
    assert float(kw.get("raw_share", 0.0)) == 0.0 and out
    assert not [w for w in out if w["aug_family"] == SD.RAW_FAMILY]


def test_the_retro_fetch_is_the_lane_d_parents_only_small_run():
    """scripts/laneb_disguise_memory.py (the real _retro_run against a
    synthetic eval host in its own process), small: the retro asks the
    eval host for lane D's parents only, never the public half, and each
    parent's history is cut on the host (box memory, 2026-12-29)."""
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(root)}
    out = subprocess.run([sys.executable, "-P", str(root / "scripts" /
                                                   "laneb_disguise_memory.py"), "box",
                          "--public", "300", "--aug", "50", "--history", "500", "--dis", "120",
                          "--dis-history", str(DR.PARENT_MAX_HISTORY + 500), "--h", "16"],
                         capture_output=True, env=env, timeout=300, check=True)
    res = json.loads(out.stdout.decode().strip().splitlines()[-1])
    assert res["release_has_fix"] and res["asked_dis_public"] and not res["asked_public"]
    assert res["sources"] == ["gift_eval_pretrain"] and res["parents"] == 120
    # one disguise per parent (owner review 2026-12-29): the parents dealt in turn
    assert res["copies"] == {"tsmix": 60, "tirex": 60}
    assert res["copy_history_max"] == DR.PARENT_MAX_HISTORY
