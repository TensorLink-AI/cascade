"""Lane B's disguised public half and its one-time retro chain replay (owner
2026-12-28 ~23:40 UTC, "we need to get rid of the overfitting kings";
cascade/laneb_arch/disguise.py). Torch-free."""

from __future__ import annotations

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
         "disguise_floor_reference": "", "disguise_retro_shadow_every": 3}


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
    assert disguise_parent_keep(c) == 2 * 2 * 120


def test_defaults_are_off_and_cost_nothing():
    c = ArchConfig()
    assert c.disguise_mode == "off" and disguise_parent_keep(c) == 0
    assert c.disguise_families == ("tsmix", "tirex", "mvmix")
    assert c.disguise_floor_reference == "timestral-209m"
    assert (c.disguise_windows_per_family, c.disguise_min_per_family,
            c.disguise_retro_shadow_every) == (300, 100, 0)


@pytest.mark.parametrize("bad", [
    {"disguise_mode": "on"},
    {"disguise_families": ["tsmix", "foo"]},
    {"disguise_families": []},
    {"disguise_families": ["tirex", "tirex"]},
    {"disguise_floor_reference": "chronos"},
    {"disguise_windows_per_family": 0},
    {"disguise_min_per_family": 400},
    {"disguise_retro_shadow_every": -1},
    {"disguise_mode": "enforce", "public_suites": ["boom"]},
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


def test_copies_per_family_withheld_one_family_per_parent_deterministic():
    rng = np.random.default_rng(4)
    pool = [_pubwin(i, rng) for i in range(80)] + [_pubwin(100 + i, rng, mc=True)
                                                   for i in range(30)]
    taken = {f"p:u{i}" for i in range(10)}
    kw = dict(taken=taken, seed=7, block_hash="0x" + "a" * 64, settlement=900,
              families=("tsmix", "tirex", "mvmix"), per_family=12)
    got = DR.build_windows(pool, **kw)
    again = DR.build_windows(pool, **kw)
    assert [w["window_id"] for w in got] == [w["window_id"] for w in again]
    assert all(np.array_equal(a["history"], b["history"]) for a, b in zip(got, again,
                                                                           strict=True))
    counts = DR.family_counts(got, ("tsmix", "tirex", "mvmix"))
    assert all(0 < n <= 12 for n in counts.values()), counts
    parents = [w["parent"] for w in got]
    assert len(parents) == len(set(parents))                    # one family per parent
    assert not {f"p:{p.split(':')[1]}" for p in parents} & taken  # withheld
    for w in got:
        assert w["window_id"] == f"dis|{w['parent']}|{w['aug_family']}"
        if w["aug_family"] == "mvmix":
            assert np.ndim(w["history"]) == 2
    assert DR.short_families(got, ("tsmix", "tirex", "mvmix"), 13) == list(counts)
    assert DR.family_order(("tsmix", "tirex", "mvmix")) == ["mvmix", "tsmix", "tirex"]


# ── the job (service integration) ───────────────────────────────────────────


DKW = {"disguise_windows_per_family": 10, "disguise_min_per_family": 5,
       "disguise_families": ("tsmix", "tirex"), "public_suites": ("boom", "time")}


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
    np.savez(local / "shadow_dis.npz", **arrays)
    reply = json.loads((local / "reply.json").read_text())
    reply["shadow_dis"] = {"main_elapsed_s": 12.0, **rec}
    (local / "reply.json").write_text(json.dumps(reply))


def _job_ctx(tmp_path, monkeypatch, *, mode, fault=None):
    ctx, key, prov = _svc_ctx(tmp_path)
    ctx.cfg = replace(CFG, disguise_mode=mode, **DKW)
    rng = np.random.default_rng(7)
    extra = [_win(100 + i, 4100, rng, public=True) for i in range(60)]
    for i, w in enumerate(extra):
        w["family"] = f"d{i % 3}"
    ctx.public = list(ctx.public) + extra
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
    import io
    import subprocess
    import tarfile

    from cascade.laneb_arch.pod import PodHandle, Transport

    blob = io.BytesIO()
    with tarfile.open(fileobj=blob, mode="w") as tf:
        for name in ("reply.json", "forecasts.npz", "shadow_dis.npz"):
            data = b"{}" if name.endswith(".json") else b"x"
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))

    def run(argv, **kw):
        if argv[0] == "tar":
            return subprocess.run(argv, **kw)
        return subprocess.CompletedProcess(argv, 0, stdout=blob.getvalue(), stderr=b"")

    pod = PodHandle(pod_id="p", host="h", port=22, user="root")
    tr = Transport(pod, run=run)
    tr.pull(tmp_path / "o")
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == [
        "forecasts.npz", "reply.json", "shadow_dis.npz"]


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
               disguise_min_per_family=20, public_suites=("boom", "time"))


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


def _replay(st, wins, fc):
    return DR.replay(st, cfg=RCFG, terms=TERMS, genesis=REF, windows=wins, forecasts=fc,
                     base_q=_fc(wins, 0.5, 9), horizon=16, seed="t")


def test_the_retro_walk_removes_the_memoriser_and_chains_the_live_half():
    st, A, B, C = _chain()
    wins = _copies()
    out = _replay(st, wins, _forecasts(wins, A, B, C))
    assert out["state"] == SD.COMPLETE
    assert out["passed"] == [A, C] and out["failed"] == [B] and out["survivor"] == C
    steps = {s["challenger"]: s for s in out["steps"]}
    assert steps[A]["live"]["how"] == "exact" and steps[A]["vs"] == REF
    assert steps[B]["wins"] is False and steps[B]["disguised"]["point"] < 0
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
                  public_suites=("boom", "time"),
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
    from cascade.laneb_arch.disguise import shadow_retro_due

    once = [shadow_retro_due(tmp_path / "a", b, 0) for b in range(1, 6)]
    assert once == [True, False, False, False, False]
    assert shadow_retro_due(tmp_path / "a", 5, 0) is False          # the same boundary again
    every3 = [shadow_retro_due(tmp_path / "b", b, 3) for b in range(1, 8)]
    assert every3 == [True, False, False, True, False, False, True]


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
