"""The real-data guard (owner 2026-12-31, G1 "self-consistency against
Timestral"; cascade/shared/disguise.py THE REAL-DATA GUARD): on real public
parents of the copies, the CHALLENGER's edge over Timestral on the copies
minus its edge on the raw parent; a crown is blocked iff the one-sided LCB
of the mean exceeds tau. Lane B: off / shadow / enforce (enforce only turns a
pass into a fail); lane D: off / shadow (the config refuses enforce). Off is
byte-identical to the rule without the guard. Torch-free."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.shared import disguise as D
from cascade.shared import disguise_real_guard as RG
from cascade.validator import lane_d_real_guard as LG

HASH = "0x" + "44" * 32


# ── the shared rule ─────────────────────────────────────────────────────────


def test_the_edge_is_the_duels_timestral_unit_with_timestral_at_zero():
    ref = ([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0])
    # s = sqrt(crps * mase): 0.9 (10% better), 1.0 (Timestral), 1.5, 30 (clipped)
    e = RG.real_edge([0.81, 1.0, 2.25, 900.0], [1.0, 1.0, 1.0, 1.0], *ref)
    assert e == pytest.approx([0.1, 0.0, -0.5, -D.X_CLIP])
    # the same number as the duel's statistic with Timestral as the bar (y_T = 0)
    x = D.timestral_x(ref, ([0.81], [1.0]), ([1.0], [1.0]))
    assert float(x[0]) == pytest.approx(0.1)
    # a challenger's non-finite score: NaN (the window leaves the guard)
    assert np.isnan(RG.real_edge([np.nan], [1.0], [1.0], [1.0])[0])
    # Timestral nailing the window: the unit is floored by the challenger's own score
    assert RG.real_edge([1.0], [1.0], [1e-9], [1e-9])[0] == pytest.approx(-D.X_CLIP)


def test_the_lcb_is_the_public_halfs_cluster_bootstrap_on_the_linear_scale():
    from cascade.laneb_arch.stats import linear_lcb

    rng = np.random.default_rng(0)
    x = rng.normal(0.02, 0.1, 400)
    cl = [f"src{i % 7}|ds{i % 3}" for i in range(400)]
    got = RG.cluster_lcb(x, cl, alpha=0.05, B=500, seed="s")
    assert got == pytest.approx(linear_lcb(x, cl, alpha=0.05, B=500, seed="s"), abs=1e-12)
    assert got < float(np.mean(x))


def _edges(n, copy, raw, clusters=12):
    ps = [f"p{i:03d}" for i in range(n)]
    rng = np.random.default_rng(1)
    ce = {p: [copy + rng.normal(0, 0.01), copy + rng.normal(0, 0.01)] for p in ps}
    re_ = {p: raw + rng.normal(0, 0.01) for p in ps}
    cl = {p: f"src{i % clusters}|ds" for i, p in enumerate(ps)}
    return ce, re_, cl, ps


def test_the_guard_blocks_only_when_the_copies_edge_beats_the_raw_edge_by_tau():
    ce, re_, cl, order = _edges(200, copy=0.15, raw=0.0)
    got = RG.real_guard(ce, re_, cl, order, k=1000, tau=0.05, mode="shadow", B=300, seed="a")
    assert got["status"] == "judged" and got["n"] == 200 and got["k"] == 1000
    assert got["delta"] == pytest.approx(0.15, abs=0.01) and got["lcb"] > 0.05
    assert got["would_block"] is True and got["clusters"] == 12
    # a memoriser of the raw windows only gains on the raw edge: never blocked
    ce, re_, cl, order = _edges(200, copy=0.0, raw=0.4)
    got = RG.real_guard(ce, re_, cl, order, k=1000, tau=0.05, mode="shadow", B=300, seed="a")
    assert got["delta"] < 0 and got["would_block"] is False
    # consistent on both: never blocked
    ce, re_, cl, order = _edges(200, copy=0.1, raw=0.1)
    assert not RG.real_guard(ce, re_, cl, order, k=1000, tau=0.05, mode="enforce", B=300,
                            seed="a")["would_block"]


def test_the_guard_takes_the_first_k_usable_parents_in_order():
    ce, re_, cl, order = _edges(50, copy=0.1, raw=0.0)
    re_[order[0]] = float("nan")              # no raw score: skipped
    ce[order[1]] = [float("nan")]             # no copy score: skipped
    got = RG.real_guard(ce, re_, cl, order, k=10, tau=0.05, mode="shadow", B=100, seed="a",
                       min_clusters=1)
    assert got["n"] == 10
    few = RG.real_guard(ce, re_, cl, order[:3], k=10, tau=0.05, mode="shadow", B=100, seed="a",
                       min_clusters=1)
    assert few["status"] == "too_few" and few["n"] == 1 and few["would_block"] is False


def test_too_few_clusters_is_never_a_block():
    """Audit of #1166 (MED): one cluster's bootstrap has no spread (LCB =
    mean), so two parents in one cluster at delta 0.06 would block an honest
    crown; fewer clusters than the floor is ``too_few``."""
    ce = {"a": [0.06], "b": [0.06]}
    re_ = {"a": 0.0, "b": 0.0}
    cl = {"a": "src|ds", "b": "src|ds"}
    got = RG.real_guard(ce, re_, cl, ["a", "b"], k=10, tau=0.05, mode="enforce", B=200,
                       seed="a")
    assert got["status"] == "too_few" and got["would_block"] is False
    assert got["n"] == 2 and got["clusters"] == 1
    assert got["min_clusters"] == RG.REAL_GUARD_MIN_CLUSTERS == 10
    # the floor is the caller's (lane B: its public half's min_target_clusters)
    ce, re_, cl, order = _edges(40, copy=0.15, raw=0.0, clusters=4)
    assert RG.real_guard(ce, re_, cl, order, k=100, tau=0.05, mode="shadow", B=200, seed="a",
                        min_clusters=5)["status"] == "too_few"
    assert RG.real_guard(ce, re_, cl, order, k=100, tau=0.05, mode="shadow", B=200, seed="a",
                        min_clusters=4)["would_block"] is True


def test_the_edge_is_nan_where_timestral_has_no_usable_score():
    """Audit of #1166 (LOW): Timestral NaN or <= 0 on a window: no unit, NaN."""
    e = RG.real_edge([1.0] * 5, [1.0] * 5, [np.nan, 0.0, -1.0, 1.0, np.inf],
                    [1.0, 1.0, 1.0, 0.0, 1.0])
    assert np.isnan(e).all()
    assert RG.real_edge([0.81], [1.0], [1.0], [1.0])[0] == pytest.approx(0.1)


@pytest.mark.parametrize("fn, bad", [
    (RG.check_real_guard_mode, "on"), (RG.check_real_guard_k, 0), (RG.check_real_guard_k, 1.5),
    (RG.check_real_guard_k, True), (RG.check_real_guard_tau, -0.1),
    (RG.check_real_guard_tau, float("nan")), (RG.check_real_guard_tau, 1.0)])
def test_bad_guard_values_are_refused(fn, bad):
    with pytest.raises(ValueError):
        fn(bad)


# ── lane B: the knobs ───────────────────────────────────────────────────────


def test_lane_b_defaults_off_and_the_knobs_parse_and_round_trip(tmp_path):
    from cascade.laneb_arch.config import ArchConfig, load_arch_config

    c = ArchConfig()
    assert (c.disguise_real_guard, c.disguise_real_guard_k, c.disguise_real_guard_tau) == (
        "off", 1000, 0.05)
    p = tmp_path / "laneb_arch.toml"
    on = ('[lane_b_arch]\npublic_source = "lane_d_cut"\npublic_suites = []\n'
          'statistic = "base_skill"\ndisguise_mode = "enforce"\n')
    p.write_text(on + 'disguise_real_guard = "enforce"\n'
                 'disguise_real_guard_k = 500\ndisguise_real_guard_tau = 0.08\n')
    got = load_arch_config(p)
    assert (got.disguise_real_guard, got.disguise_real_guard_k,
            got.disguise_real_guard_tau) == ("enforce", 500, 0.08)
    assert load_arch_config(p) == got
    p.write_text(on + 'disguise_real_guard = "shadow"\ndisguise_real_guard_tau = 0\n')
    assert load_arch_config(p).disguise_real_guard_tau == 0
    # an unknown key is still refused (lane B's loader)
    p.write_text('[lane_b_arch]\ndisguise_real_guard_kk = 5\n')
    with pytest.raises(ValueError, match="unknown keys"):
        load_arch_config(p)


@pytest.mark.parametrize("bad", [{"disguise_real_guard": "on"}, {"disguise_real_guard_k": 0},
                                 {"disguise_real_guard_tau": 1.5}])
def test_lane_b_refuses_bad_guard_knobs(bad):
    from cascade.laneb_arch.config import ArchConfig

    with pytest.raises(ValueError, match="disguise_real_guard"):
        ArchConfig(**bad)


def test_lane_b_refuses_the_guard_without_the_enforced_disguise_on_the_lane_d_cut():
    """Audit of #1166 (LOW): the guard's raw parents are the job's own lane D
    cut windows and its copies the enforced half's; anything else is refused."""
    from cascade.laneb_arch.config import ArchConfig

    from .test_laneb_arch_public_source import CUT

    for mode in ("shadow", "enforce"):
        with pytest.raises(ValueError, match="disguise_real_guard shadow / enforce needs"):
            ArchConfig(disguise_real_guard=mode)
        with pytest.raises(ValueError, match="disguise_real_guard shadow / enforce needs"):
            replace(CUT, disguise_mode="shadow", disguise_real_guard=mode)
        replace(CUT, disguise_mode="enforce", disguise_real_guard=mode)
    replace(CUT, disguise_mode="shadow", disguise_real_guard="off")


# ── lane B: the job ─────────────────────────────────────────────────────────


def _hash(a) -> str:
    return hashlib.sha256(np.asarray(a, dtype=np.float64).tobytes()).hexdigest()


def _gamer(pod_cls, slot: str = "entry_q", noise: float = 0.6):
    """The fake pod whose entry (``slot``) is the honest one everywhere EXCEPT
    on the real public windows, where it forecasts as it does a copy (flat,
    noisy): better on the disguised copies than on real data (what the guard
    is for). ``slot = "bar_q"``: the sitting king games instead."""
    from cascade.laneb_arch.stats import pack, unpack

    from .test_laneb_arch_service import LEVELS

    class Gamer(pod_cls):
        def pull(self, local):
            gamed, self.memoriser = set(self.memoriser), set()
            super().pull(local)
            with np.load(local / "forecasts.npz") as z:
                arrays = {k: np.array(z[k]) for k in z.files}
            hz = self.spec["horizons"]
            shapes = [((hz[i], 9) if np.ndim(h) == 1 else (np.shape(h)[0], hz[i], 9))
                      for i, h in enumerate(self.hists)]
            ent = unpack(arrays[slot], shapes)
            rng = np.random.default_rng(7)
            for i, h in enumerate(self.hists):
                if _hash(h) in gamed:
                    flat = np.full(shapes[i][:-1], float(np.nanmean(np.asarray(h)[..., -8:])))
                    ent[i] = (flat + rng.normal(0, noise, flat.shape))[..., None] \
                        + (LEVELS - .5) * .5
            arrays[slot] = pack(ent)
            np.savez(local / "forecasts.npz", **arrays)

    return Gamer


def _scoring(pod_cls):
    """The fake pod with the pod-side score step (owner 2026-12-30,
    :mod:`cascade.laneb_arch.pod_scores`): the verdict reads the pod's
    verified score table, as in production."""
    import shutil
    from pathlib import Path

    from cascade.laneb_arch import pod_scores as PS

    class Scoring(pod_cls):
        def pull(self, local):
            super().pull(local)
            self.out_dir = Path(local)

        def push_score(self, local):
            self.score_dir = Path(local)

        def run_score(self, *, timeout):
            PS.score_rows(self.req, self.out_dir, self.score_dir,
                          self.out_dir.parent / "pod_score", workers=1)

        def fetch_file(self, remote, local):
            shutil.copyfile(self.out_dir.parent / "pod_score" / "scores.npz", local)

    return Scoring


def _job(tmp_path, *, gamer=False, memoriser=False, scored=False, **cfg):
    """One lane D cut job on the REAL job driver (the disguise enforced):
    ``(row, request spec, guard record or None, the fake pod)``. ``scored``:
    the pod scores the windows (the table the verdict reads)."""
    from cascade.laneb_arch import disguise as DR
    from cascade.laneb_arch.jobs import Ledger
    from cascade.laneb_arch.service import run_job

    from .test_laneb_arch_public_source import CUT, _cut_ctx, _Pod

    c = replace(CUT, disguise_mode=cfg.pop("disguise_mode", "enforce"), **cfg)
    ctx, key, seen = _cut_ctx(tmp_path, cfg=c, memoriser=bool(gamer) or memoriser)
    if gamer or scored:
        cls = _Pod
        if gamer:
            cls = _gamer(_Pod, "bar_q", 1.5) if gamer == "bar" else _gamer(_Pod)
        cls = _scoring(cls) if scored else cls
        orig = ctx.transport

        def tr(pod):
            g = cls.__new__(cls)
            g.__dict__.update(orig(pod).__dict__)
            return g

        ctx.transport = tr
    assert run_job(ctx, key) == "judged"
    row = dict(Ledger(ctx.state).get(key)["row"])
    recs = [json.loads(f.read_text()) for f in (tmp_path / "dis" / DR.SIDE_DIR).rglob("*.json")]
    rec = recs[0] if recs else None
    return row, seen["tr"].spec, rec, seen["tr"]


def _strip(row):
    return {k: v for k, v in row.items() if "time" not in k and k != "seconds"}


def test_lane_b_off_is_byte_identical_and_asks_nothing_more(tmp_path):
    from cascade.laneb_arch.stats import frozen_row_problem

    from .test_laneb_arch_service import TERMS

    base, spec0, rec0, _ = _job(tmp_path / "none")
    off, spec1, rec1, _ = _job(tmp_path / "off", disguise_real_guard="off",
                               disguise_real_guard_k=7, disguise_real_guard_tau=0.2)
    assert _strip(base) == _strip(off) and frozen_row_problem(off, TERMS) is None
    assert spec0 == spec1                           # the same request, window for window
    assert "real_guard" not in rec0 and "real_guard" not in rec1
    rec0.pop("job_key")
    rec1.pop("job_key")
    assert rec0 == rec1


def test_lane_b_shadow_records_and_never_changes_the_row(tmp_path):
    from cascade.laneb_arch.disguise import HALF as DIS

    off, spec0, _r0, _ = _job(tmp_path / "off")
    sh, spec1, rec, pod = _job(tmp_path / "sh", disguise_real_guard="shadow")
    assert _strip(off) == _strip(sh)
    # Timestral is asked on the copies (unchanged, first) and then on the raw
    # parents: the job's own public windows, nothing else is asked
    i0, i1 = spec0["timestral"]["idx"], spec1["timestral"]["idx"]
    assert i1[:len(i0)] == i0 and len(i1) > len(i0)
    assert {k: v for k, v in spec0.items() if k != "timestral"} == \
        {k: v for k, v in spec1.items() if k != "timestral"}
    assert spec1["timestral"]["timeout_s"] > spec0["timestral"]["timeout_s"]
    g = rec["real_guard"]
    assert g["mode"] == "shadow" and g["status"] == "judged" and g["n"] == len(i1) - len(i0)
    assert g["blocked"] is False and g["tau"] == 0.05 and g["k"] == 1000
    # the honest entry is far better than Timestral on the real windows
    assert g["delta"] < 0 and g["would_block"] is False
    del DIS, pod


def test_lane_b_enforce_blocks_the_disguise_gamer_and_passes_the_honest_entry(tmp_path):
    from cascade.laneb_arch.stats import frozen_row_problem

    from .test_laneb_arch_service import TERMS

    ok, _s, rec_ok, _ = _job(tmp_path / "ok", disguise_real_guard="enforce")
    assert ok["passed"] is True and rec_ok["real_guard"]["blocked"] is False
    # the gamer: the same duel (it passes it with the guard in shadow) ...
    sh, _s, rec_sh, _ = _job(tmp_path / "gs", gamer=True, disguise_real_guard="shadow")
    assert sh["passed"] is True and rec_sh["real_guard"]["would_block"] is True
    assert rec_sh["real_guard"]["blocked"] is False and rec_sh["real_guard"]["lcb"] > 0.05
    # ... and the guard enforced: a fail, with the reason; nothing else moves
    en, _s, rec_en, _ = _job(tmp_path / "ge", gamer=True, disguise_real_guard="enforce")
    assert en["passed"] is False and "real-data guard" in en["guard_reason"]
    assert rec_en["real_guard"]["blocked"] is True
    for k in ("target_lcb", "public_lcbs", "public_gain", "n_public", "live_gain", "live_lcb"):
        assert en[k] == sh[k], k
    for r in (ok, sh, en):
        assert frozen_row_problem(r, TERMS) is None
        json.dumps(r, allow_nan=False)


def test_lane_b_guard_reads_the_pods_score_table_to_the_same_numbers(tmp_path, caplog):
    """Owner 2026-12-30 (.pod_scores): with the pod's verified score table
    active, the guard's raw parents (Timestral at public positions, the
    entry's public forecasts) are looked up like every other window, and the
    record is the box's own to the last bit."""
    box, _s, rec_box, _ = _job(tmp_path / "box", gamer=True, disguise_real_guard="shadow")
    caplog.clear()
    pod, _s, rec_pod, _ = _job(tmp_path / "pod", gamer=True, scored=True,
                               disguise_real_guard="shadow")
    assert "laneb_pod_scores_rejected" not in caplog.text
    assert _strip(box) == _strip(pod)
    assert rec_pod["real_guard"] == rec_box["real_guard"]
    assert rec_pod["real_guard"]["would_block"] is True


def test_lane_b_records_the_kings_guard_and_it_never_decides(tmp_path):
    """Audit of #1166 (MED): the sitting king's (the bar's) own guard numbers
    are recorded beside the entry's, in shadow and enforce, for calibrating
    tau; even a king the guard would block changes no verdict."""
    off, _s, _r, _ = _job(tmp_path / "off", gamer="bar")
    rows = {}
    for mode in ("shadow", "enforce"):
        row, _s, rec, _ = _job(tmp_path / mode, gamer="bar", disguise_real_guard=mode)
        k = rec["real_guard"]["king"]
        assert k["record_only"] is True and k["status"] == "judged" and k["n"] > 0
        assert k["kind"] == "lane_d" and k["would_block"] is True
        # the entry's own guard passes; the king's never reaches the verdict
        assert rec["real_guard"]["would_block"] is False
        assert rec["real_guard"]["blocked"] is False
        rows[mode] = row
    assert _strip(rows["shadow"]) == _strip(off) == _strip(rows["enforce"])
    assert off["passed"] is True


def test_lane_b_enforce_never_turns_a_fail_into_a_pass(tmp_path):
    memo, _s, rec, _ = _job(tmp_path / "m", memoriser=True, disguise_real_guard="enforce")
    # the memoriser fails the disguised duel; the guard (raw memorised) never lifts it
    assert memo["passed"] is False and rec["real_guard"]["blocked"] is False
    assert "real-data guard" not in memo["guard_reason"]


def test_lane_b_guard_inactive_without_the_enforced_disguise_or_the_lane_d_cut():
    from cascade.laneb_arch.service import guard_positions, real_guard_active

    from .test_laneb_arch_public_source import CUT

    assert real_guard_active(replace(CUT, disguise_mode="enforce")) == "off"
    on = replace(CUT, disguise_mode="enforce", disguise_real_guard="shadow")
    assert real_guard_active(on) == ""
    assert "disguise_mode" in real_guard_active(
        SimpleNamespace(disguise_mode="shadow", disguise_real_guard="shadow",
                        public_source="lane_d_cut"))
    bench = SimpleNamespace(disguise_mode="enforce", disguise_real_guard="shadow")
    assert "lane_d_cut" in real_guard_active(bench)
    from cascade.laneb_arch.disguise import HALF as DIS

    # inactive (a shadow disguise: no copy is a window of the job's request;
    # the bench public source; off) or a retro / reference job: nothing asked
    ordered = [("public", {"window_id": "p0"}), (DIS, {"window_id": "c0", "parent": "p0"})]
    ctx = SimpleNamespace(cfg=on, block_hash=HASH)
    assert guard_positions(ctx, {}, ordered) == [0]
    assert guard_positions(ctx, {"role": "disguise_retro_run"}, ordered) == []
    shadow = SimpleNamespace(disguise_mode="shadow", disguise_real_guard="shadow",
                             public_source="lane_d_cut")
    for cfg in (shadow, bench, replace(on, disguise_real_guard="off")):
        assert guard_positions(SimpleNamespace(cfg=cfg, block_hash=HASH), {}, ordered) == []


def test_lane_b_timestral_windows_hold_the_copies_then_the_guard_parents():
    from cascade.laneb_arch.disguise import HALF as DIS
    from cascade.laneb_arch.service import guard_positions, tim_windows

    from .test_laneb_arch_public_source import CUT

    pub = [{"window_id": f"p{i}"} for i in range(6)]
    dis = [{"window_id": f"dis|p{i}|tsmix", "parent": f"p{i}"} for i in range(4)]
    ordered = [("live", {"window_id": "l0"})] + [("public", w) for w in pub] \
        + [(DIS, w) for w in dis]
    cfg = replace(CUT, disguise_mode="enforce", disguise_real_guard="shadow",
                  disguise_real_guard_k=3)
    ctx = type("C", (), {"cfg": cfg, "block_hash": HASH})()
    pos = guard_positions(ctx, {}, ordered)
    assert len(pos) == 3 and all(ordered[i][0] == "public" for i in pos)
    want = sorted((f"p{i}" for i in range(4)), key=lambda p: RG.real_guard_rank(HASH, p))[:3]
    assert [ordered[i][1]["window_id"] for i in pos] == want
    got = tim_windows(ctx, {}, ordered)
    assert [w["window_id"] for w in got] == [w["window_id"] for w in dis] + want
    # off: the copies only (today's tim_q)
    ctx.cfg = replace(cfg, disguise_real_guard="off")
    assert [w["window_id"] for w in tim_windows(ctx, {}, ordered)] == \
        [w["window_id"] for w in dis]


# ── lane D: the knobs ───────────────────────────────────────────────────────


def _ld(**kw):
    from cascade.shared.config.lane_d import parse_lane_d

    return parse_lane_d({"public_weight": 0.8, "disguise_mode": "shadow",
                         "disguise_min_per_family": 5, "disguise_windows_per_family": 300,
                         "disguise_families": list(D.DISGUISE_FAMILIES),
                         "window_ratio_floor": 0.5, "disguise_hidden_k": 0, **kw})


def test_lane_d_defaults_off_shadow_parses_and_enforce_is_refused():
    c = _ld()
    assert (c.disguise_real_guard, c.disguise_real_guard_k, c.disguise_real_guard_tau) == (
        "off", 1000, 0.05)
    s = _ld(disguise_real_guard="shadow", disguise_real_guard_k=50,
            disguise_real_guard_tau=0.1)
    assert (s.disguise_real_guard, s.disguise_real_guard_k, s.disguise_real_guard_tau) == (
        "shadow", 50, 0.1)
    # owner 2027-01-01: lane D enforces the guard through [lane_d.integrity]
    # real_guard_mode (a folded gate regression the frozen checkers accept)
    with pytest.raises(ValueError, match="real_guard_mode"):
        _ld(disguise_real_guard="enforce")
    for bad in ({"disguise_real_guard": "on"}, {"disguise_real_guard_k": 0},
                {"disguise_real_guard_tau": 2.0}):
        with pytest.raises(ValueError, match=r"\[lane_d\] disguise_real_guard"):
            _ld(**bad)


def test_lane_d_keys_stay_out_of_the_judge_request_and_the_signed_params():
    from cascade.shared.config.lane_d import parse_lane_d
    from cascade.validator.lane_d import _params, lane_d_config_from_record, lane_d_config_record

    off = parse_lane_d({"public_weight": 0.8})
    on = dataclasses.replace(off, disguise_real_guard="shadow", disguise_real_guard_k=10,
                             disguise_real_guard_tau=0.2)
    assert lane_d_config_record(off) == lane_d_config_record(on)
    assert lane_d_config_from_record(lane_d_config_record(on)) == off
    assert _params(off) == _params(on)


# ── lane D: the request and the eval host ───────────────────────────────────


def test_lane_d_off_sends_the_same_spec_and_the_retro_never_takes_the_guard():
    from cascade.validator import lane_d_disguise as LD

    off = _ld()
    spec = LD.disguise_request(off, contexts=[4096], block_hash=HASH)
    assert LG.with_real_guard(spec, off) is spec
    on = _ld(disguise_real_guard="shadow", disguise_real_guard_k=12)
    got = LG.with_real_guard(LD.disguise_request(on, contexts=[4096], block_hash=HASH), on)
    assert got == {**spec, LG.REAL_GUARD_KEY: 12}
    assert LD.check_disguise_request(LD.host_spec(got)) is not None
    with pytest.raises(ValueError):
        LD.check_disguise_request({**LD.host_spec(got), LG.REAL_GUARD_KEY: 0})
    # the retro's spec is disguise_request's own (no guard key)
    assert LG.REAL_GUARD_KEY not in LD.disguise_request(on, contexts=[4096], block_hash=HASH)


def test_lane_d_eval_host_adds_the_raw_parents_only_for_whoever_asks_them():
    from cascade.shared.aug_panel import BUILTIN, TIMESTRAL
    from cascade.validator import lane_d_aug as A
    from cascade.validator import lane_d_disguise as LD
    from cascade.validator.lane_d_aug import parent_rank
    from cascade.validator.lane_d_aug_adaptive import honest_forecaster

    from .test_lane_d_disguise import _fake, _parents

    cfg = _ld(disguise_real_guard="shadow", disguise_real_guard_k=4,
              disguise_windows_per_family=6, disguise_min_per_family=2)
    base = LD.host_spec(LD.disguise_request(cfg, contexts=[4096]))
    spec = LD.host_spec(LG.with_real_guard(LD.disguise_request(cfg, contexts=[4096]), cfg))
    ps = _parents(30)
    fc = honest_forecaster(BUILTIN[TIMESTRAL], device="cpu", forecast=_fake)
    b0 = A.aug_scores_entry(fc, parents_of=lambda: ps, spec=base, block_hash=HASH,
                            key="a" * 64, context=256)
    b1 = A.aug_scores_entry(fc, parents_of=lambda: ps, spec=spec, block_hash=HASH,
                            key="b" * 64, context=256)
    raw = [r for r in b1["rows"] if r["aug_family"] == RG.REAL_GROUP]
    assert len(raw) == 4 and b1["windows"] == b0["windows"] + 4
    # the same copies, the same rows
    assert [r for r in b1["rows"] if r["aug_family"] != RG.REAL_GROUP] == b0["rows"]
    # the first k parents of the copies in parent-rank order, scored AS THEY ARE
    copied = {r["parent"] for r in b0["rows"]}
    want = sorted(copied, key=lambda p: parent_rank(HASH, p))[:4]
    assert sorted(r["parent"] for r in raw) == sorted(want)
    assert all(r["window_id"] == LD.copy_id(r["parent"], RG.REAL_GROUP) for r in raw)
    wins = LG.real_guard_windows(ps, [{"parent": p} for p in copied], block_hash=HASH, k=4)
    by = {p["window_id"]: p for p in ps}
    for w in wins:
        assert w["history"] is by[w["parent"]]["history"]
        assert w["target"] is by[w["parent"]]["target"]
    # a model's call names its copy groups: no raw window is forecast for it
    b2 = A.aug_scores_entry(fc, parents_of=lambda: ps,
                            spec={**spec, "score_groups": list(LD.groups_of(cfg, spec))},
                            block_hash=HASH, key="b" * 64, context=256)
    assert b2["rows"] == b0["rows"]
    # the raw parents are never cached with the copies, and losing them (the
    # public cut gone) never loses the reference's copies (shadow only)
    cache = _Cache()
    A.aug_scores_entry(fc, parents_of=lambda: ps, spec=spec, block_hash=HASH, key="c" * 64,
                       context=256, cut_cache=cache)
    assert not any(w["aug_family"] == RG.REAL_GROUP for w in cache.got["c" * 64][0])

    def gone():
        raise RuntimeError("aug_no_cut")

    b3 = A.aug_scores_entry(fc, parents_of=gone, spec=spec, block_hash=HASH, key="c" * 64,
                            context=256, cut_cache=cache)
    assert b3["ok"] and b3["rows"] == b0["rows"]


class _Cache:
    def __init__(self):
        self.got = {}

    def load(self, key):
        return self.got.get(key)

    def store(self, key, wins, meta):
        self.got[key] = (list(wins), meta)


class _Host:
    def __init__(self):
        self.asked = []

    def aug_scores(self, dg, **kw):
        self.asked.append((dg, dict(kw["aug"])))
        return {"ok": True, "rows": [{"window_id": "aug|p|tirex", "crps": 1.0, "mase": 1.0}],
                "windows": 1}


def test_lane_d_box_asks_the_raw_parents_of_the_reference_only():
    from cascade.validator import lane_d_disguise as LD

    from .test_lane_d_disguise import _src

    kw = dict(bars=frozenset({"k"}), horizon=64, draws=[], block_hash=HASH, cap=4, keep={})
    ref = LD.floor_digest(_ld())
    for mode in ("off", "shadow"):
        cfg = _ld(disguise_real_guard=mode)
        host = _Host()
        spec = LG.with_real_guard(LD.disguise_request(cfg, contexts=[4096], block_hash=HASH),
                                  cfg)
        _src(cfg, host)._disguise_half(spec, ["e", "k"], [], {"e": 4096, "k": 4096},
                                       {ref: 4096}, **kw)
        sent = dict(host.asked)
        if mode == "off":
            assert all(v == LD.host_spec(spec) for v in sent.values())
            assert not any("score_groups" in v or LG.REAL_GUARD_KEY in v for v in sent.values())
        else:
            assert sent[ref] == LD.host_spec(spec) and LG.REAL_GUARD_KEY in sent[ref]
            for dg in ("e", "k"):
                assert sent[dg] == {**LD.host_spec(spec),
                                    "score_groups": list(LD.groups_of(cfg, spec))}


# ── lane D: the record ──────────────────────────────────────────────────────


@pytest.fixture
def two_clusters(monkeypatch):
    """The lane D record fixture holds 2 clusters (one source, two families):
    the guard's cluster floor lowered to match (the floor: its own test)."""
    monkeypatch.setattr(RG, "REAL_GUARD_MIN_CLUSTERS", 2)


def _settled(levels_copy, levels_pub, ref_copy=1.0, ref_raw=1.0, raw=True, nan_raw=(),
             missing_raw=()):
    from cascade.validator import lane_d_disguise as LD

    from .test_lane_d_disguise import _dis, _pub

    cfg = _ld(disguise_real_guard="shadow")
    pub = _pub(24)
    dis_in = _dis(pub, levels_copy, ref=ref_copy)
    ref = LD.floor_digest(cfg)
    if raw:
        dis_in["replies"][ref]["rows"] += [
            {"window_id": LD.copy_id(w["window_id"], RG.REAL_GROUP), "parent": w["window_id"],
             "source": w["source"], "family": w["family"], "aug_family": RG.REAL_GROUP,
             "crps": ref_raw * (1 + 0.01 * i), "mase": ref_raw * (1 + 0.01 * i)}
            for i, w in enumerate(pub["windows"])]
    scores = {dg: {"rmisc": [{"window_id": w["window_id"], "family": w["family"],
                              "crps": float("nan") if (dg, i) in nan_raw else lv * (1 + 0.01 * i),
                              "mase": lv * (1 + 0.01 * i)}
                             for i, w in enumerate(pub["windows"]) if (dg, i) not in missing_raw]}
              for dg, lv in levels_pub.items()}
    dpub = LD.disguised_pub(pub, dis_in, cfg=cfg, block_hash=HASH, digests=sorted(levels_copy),
                            bars=["k"])
    judged = {"cohorts": [{"index": 0, "king_digest": "k", "members": ["e"],
                           "window_ids": []}]}
    return LG.real_guard_records(judged=judged, dpub=dpub, dis_in=dis_in,
                                 public_scores={"scores": scores}, cfg=cfg, king_d="k",
                                 block_hash=HASH, boundary=7)


def test_lane_d_records_each_judged_model_and_king_d_against_itself(two_clusters):
    # e: 10% better than Timestral on the copies, 10% worse on the real windows;
    # k: 10% better on both (consistent)
    g = _settled({"e": 0.81, "k": 0.81}, {"e": 1.21, "k": 0.81})
    assert g["status"] == "judged" and g["mode"] == "shadow" and g["parents"] == 24
    e, k = g["models"]["e"], g["models"]["k"]
    assert e["status"] == "judged" and e["n"] == 24 and e["king"] is False
    assert e["delta"] == pytest.approx(0.4, abs=1e-6) and e["would_block"] is True
    assert e["copy_edge"] == pytest.approx(0.19, abs=1e-6)
    assert e["raw_edge"] == pytest.approx(-0.21, abs=1e-6)
    assert k["king"] is True and k["delta"] == pytest.approx(0.0, abs=1e-6)
    assert k["would_block"] is False
    # the king's numbers never enter the challenger's (each against itself)
    g2 = _settled({"e": 0.81, "k": 2.0}, {"e": 1.21, "k": 0.5})
    assert g2["models"]["e"]["delta"] == pytest.approx(e["delta"], abs=1e-9)
    assert g2["models"]["e"]["lcb"] == pytest.approx(e["lcb"], abs=1e-9)
    json.dumps(g, allow_nan=False)


def test_lane_d_a_models_own_unscored_raw_parent_is_its_loss(two_clusters):
    """Audit of #1166 (LOW): a model's own non-finite score on a raw parent
    counts as -log 2 (never a dropped parent); only a missing row (the eval
    host's) drops it."""
    base = _settled({"e": 0.81, "k": 0.81}, {"e": 0.81, "k": 0.81})["models"]["e"]
    lost = _settled({"e": 0.81, "k": 0.81}, {"e": 0.81, "k": 0.81},
                    nan_raw={("e", 0), ("e", 1)})["models"]["e"]
    assert lost["n"] == base["n"] == 24
    want = (22 * 0.19 + 2 * -D.X_CLIP) / 24
    assert lost["raw_edge"] == pytest.approx(want, abs=1e-9)
    assert lost["delta"] > base["delta"]
    gone = _settled({"e": 0.81, "k": 0.81}, {"e": 0.81, "k": 0.81},
                    missing_raw={("e", 0), ("e", 1)})["models"]["e"]
    assert gone["n"] == 22 and gone["raw_edge"] == pytest.approx(0.19, abs=1e-9)


def test_lane_d_record_without_raw_parents_says_so():
    g = _settled({"e": 1.0, "k": 1.0}, {"e": 1.0, "k": 1.0}, raw=False)
    assert g["status"] == "no_raw_parents" and "models" not in g
