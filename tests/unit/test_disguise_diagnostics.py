"""Owner 2027-01-01 (code review P0): the crown diagnostics of the disguised
duel rule, SHADOW / RECORD ONLY (cascade/shared/disguise_diag.py):
leave-one-family-out on near verdicts and the settlement's copy coverage.
Numpy only; toy scores (no model, no torch)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cascade.laneb_arch import disguise as DR
from cascade.laneb_arch.stats import HalfScores, joint_boot, studentised_lcb
from cascade.shared import disguise_diag as DG


def _half(x, clusters) -> HalfScores:
    return HalfScores(x=np.asarray(x, dtype=np.float64), clusters=list(clusters), dropped=0,
                      bar_faults=0, statistic="timestral")


def _toy(seed=0, n=300, edge=None):
    rng = np.random.default_rng(seed)
    edge = edge or {"tsmix": 0.04, "h0.0": 0.04, "h0.1": 0.04, "h0.2": 0.04}
    live = _half(rng.normal(0.05, 0.2, 400), [f"l{i % 12}" for i in range(400)])
    fams = {g: _half(rng.normal(m, 0.2, n), [f"d{i % 9}" for i in range(n)])
            for g, m in edge.items()}
    return live, fams


# ── the helpers ────────────────────────────────────────────────────────────


def test_near_is_pass_or_within_one_point():
    assert DG.near(0.05, 0.03) and DG.near(0.0201, 0.03) and DG.near(0.02, 0.03)
    assert not DG.near(0.0199, 0.03) and not DG.near(None, 0.03)
    assert not DG.near(float("nan"), 0.03) and DG.near(None, 0.03, passed=True)
    assert DG.NEAR_POINTS == 0.01 and DG.DIAG_B == 2000


def test_lofo_records_every_drop_and_never_raises():
    vals = {("b", "c"): 0.02, ("a", "c"): 0.05, ("a", "b"): 0.06, ("a", "b", "c"): 0.045}
    got = DG.lofo(["a", "b", "c"], lambda kept: vals[tuple(kept)], bar=0.03,
                  base=lambda: vals[("a", "b", "c")])
    assert got["by_group"] == {"a": 0.02, "b": 0.05, "c": 0.06}
    assert (got["min_lcb"], got["min_group"], got["base_lcb"]) == (0.02, "a", 0.045)
    assert got["cleared_without_each"] is False and got["seconds"] >= 0
    ok = DG.lofo(["a", "b"], lambda kept: 0.04, bar=0.03)
    assert ok["cleared_without_each"] is True and ok["base_lcb"] is None

    def boom(kept):
        raise RuntimeError("x")

    bad = DG.lofo(["a", "b"], boom, bar=0.03)
    assert bad["by_group"] == {"a": None, "b": None} and bad["cleared_without_each"] is False
    assert set(bad["errors"]) == {"a", "b"}
    assert DG.lofo(["a"], boom, bar=0.03)["error"] == "fewer than two groups"


def test_coverage_counts_and_discard_share():
    def rows(n, parents, clusters, band="short"):
        return [{"parent": f"p{i % parents}", "cluster": f"c{i % clusters}", "band": band}
                for i in range(n)]

    valid = {"tsmix": rows(120, 120, 5), "h0.0": rows(100, 100, 4), "h0.1": rows(80, 80, 3)}
    kept = {g: v[:80] for g, v in valid.items()}
    cov = DG.coverage(valid, kept, ["tsmix", "h0.0", "h0.1"], equalised=True)
    assert cov["usable"] == 300 and cov["retained"] == 240 and cov["discard_pct"] == 20.0
    assert cov["min_retained"] == 80 and cov["min_clusters"] == 3
    assert cov["groups"]["tsmix"] == {"valid": 120, "retained": 80, "parents": 80,
                                      "clusters": 5, "bands": {"short": 80}}
    line = DG.coverage_line(cov)
    assert "min_retained=80" in line and "discard_pct=20.0" in line
    empty = DG.coverage({}, {}, ["a"], equalised=False)
    assert empty["usable"] == 0 and empty["discard_pct"] == 0.0 and empty["min_retained"] == 0


# ── lane B ─────────────────────────────────────────────────────────────────


def test_lane_b_disguised_stat_is_unchanged_by_the_refactor():
    live, fams = _toy(1)
    st = DR.disguised_stat(live, fams, w=0.5, alpha=0.05, B=4000, seed="s")
    names = sorted(fams)
    boot = joint_boot([[(live.x, live.clusters)], [(fams[f].x, fams[f].clusters)
                                                   for f in names]], B=4000, seed="s")
    (tl, Tl), = boot[0]
    tp = float(np.mean([m for m, _T in boot[1]]))
    Tp = np.mean(np.stack([T for _m, T in boot[1]]), axis=0)
    t, T = 0.5 * tl + 0.5 * tp, 0.5 * np.asarray(Tl) + 0.5 * Tp
    assert st["lcb"] == studentised_lcb(t, T, 0.05) and st["point"] == t
    assert st["live_point"] == float(tl)


def test_lane_b_lofo_keeps_the_live_half_and_finds_the_carrying_group():
    # one hidden group carries the disguised edge: dropping it sinks the LCB
    live, fams = _toy(2, edge={"tsmix": -0.02, "h0.0": 0.30, "h0.1": -0.02, "h0.2": -0.02})
    x = DR.lofo_stat(live, fams, w=0.5, alpha=0.05, seed="j", bar=0.03)
    assert x["B"] == DG.DIAG_B and set(x["by_group"]) == set(fams)
    assert x["min_group"] == "h0.0" and x["min_lcb"] < x["base_lcb"]
    assert x["by_group"]["h0.0"] == min(x["by_group"].values())
    assert x["cleared_without_each"] is False
    # the base is the verdict's own statistic at B 2000 and the same seed
    t, T, _tl = DR._combined(live, fams, w=0.5, B=DG.DIAG_B, seed="j|lofo")
    assert x["base_lcb"] == studentised_lcb(t, T, 0.05)
    # the live half kept: with all the edge in the live half, every drop clears
    live2, fams2 = _toy(3, edge={"tsmix": 0.05, "h0.0": 0.05, "h0.1": 0.05})
    live2 = _half(np.full(400, 0.2) + np.random.default_rng(9).normal(0, 0.05, 400),
                  live2.clusters)
    y = DR.lofo_stat(live2, fams2, w=0.5, alpha=0.05, seed="k", bar=0.03)
    assert y["cleared_without_each"] is True


def test_lane_b_lofo_cost_is_bounded(tmp_path):
    """The box cost of one job's diagnostic at the live sizes (7 groups x
    1,000 copies, 3,000 live windows): seconds of CPU, a few MB."""
    import time
    import tracemalloc

    rng = np.random.default_rng(5)
    live = _half(rng.normal(0.05, 0.2, 3000), [f"l{i % 40}" for i in range(3000)])
    fams = {g: _half(rng.normal(0.04, 0.2, 1000), [f"d{i % 60}" for i in range(1000)])
            for g in ["tsmix", *[f"h0.{j}" for j in range(6)]]}
    tracemalloc.start()
    t0 = time.process_time()
    x = DR.lofo_stat(live, fams, w=0.5, alpha=0.05, seed="c", bar=0.03)
    cpu = time.process_time() - t0
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert len(x["by_group"]) == 7 and math.isfinite(x["min_lcb"])
    assert peak < 64 * 2**20, peak                 # far under the 512 MB per-step budget
    assert cpu < 30.0, cpu
    print(f"lane B lofo: cpu {cpu:.2f} s, peak {peak / 2**20:.1f} MB")


def test_lane_b_job_coverage():
    wins = []
    for g, n in (("tsmix", 50), ("h0.0", 48), ("h0.1", 50)):
        for i in range(n):
            wins.append({"window_id": f"dis|w{g}{i}|{g}", "parent": f"{g}{i}",
                         "aug_family": g, "source": "time", "h": 16 if i % 2 else 32,
                         "history": np.zeros(64), "target": np.zeros(16 if i % 2 else 32)})
    fams = {"tsmix": _half(np.zeros(50), ["a"] * 25 + ["b"] * 25),
            "h0.0": _half(np.zeros(46), ["a"] * 46),
            "h0.1": _half(np.zeros(50), ["a", "b", "c", "d", "e"] * 10)}
    cov = DR.job_coverage(wins, fams, ["tsmix", "h0.0", "h0.1"], horizon=16)
    assert cov["equalised"] is False
    assert cov["groups"]["h0.0"]["valid"] == 48 and cov["groups"]["h0.0"]["retained"] == 46
    assert cov["groups"]["h0.1"]["clusters"] == 5 and cov["groups"]["tsmix"]["clusters"] == 2
    assert cov["usable"] == 148 and cov["retained"] == 146
    assert cov["discard_pct"] == round(100 * 2 / 148, 2)
    assert set(cov["groups"]["tsmix"]["bands"]) <= {"h16", "h32"}


@pytest.mark.parametrize("bad", [None, {"tsmix": object()}])
def test_lane_b_job_coverage_never_raises(bad):
    cov = DR.job_coverage([{"aug_family": "tsmix", "parent": "p"}], bad or {}, ["tsmix"],
                          horizon=16)
    assert isinstance(cov, dict)


def test_lane_d_lofo_cost_is_bounded():
    """The box cost of one near cohort's lane D diagnostic at live sizes
    (7 groups x 1,000 copies, 3 members, 2,000 live windows): base + 7 drops
    of the verdict's max-T statistic at B 2000."""
    import time
    import tracemalloc
    from dataclasses import replace

    from cascade.shared.config.lane_d import parse_lane_d
    from cascade.validator.lane_d import judge_cohort

    cfg = replace(parse_lane_d({"public_weight": 0.5}), bootstrap_B=DG.DIAG_B)
    rng = np.random.default_rng(7)

    def sc(n, lvl):
        return (np.abs(rng.normal(lvl, 0.1, n)) + 0.01, np.abs(rng.normal(lvl, 0.1, n)) + 0.01)

    n_live, n_pub = 2000, 7000
    king, members = sc(n_live, 1.0), [sc(n_live, 0.95) for _ in range(3)]
    pk, pm = sc(n_pub, 1.0), [sc(n_pub, 0.95) for _ in range(3)]
    lab = np.repeat(np.arange(7), 1000)
    pcl = np.asarray([f"s{i % 4}|f{i % 31}" for i in range(n_pub)], dtype=object)
    clusters = [f"l{i % 40}" for i in range(n_live)]
    tracemalloc.start()
    t0 = time.process_time()
    for drop in [None, *range(7)]:
        m = lab != drop
        pub = {"anchor": tuple(a[m] for a in pk), "members": [tuple(a[m] for a in x) for x in pm],
               "clusters": pcl[m].tolist(), "sources": [c.split("|")[0] for c in pcl[m]],
               "cells": None}
        res = judge_cohort(king, members, clusters=clusters, cfg=cfg, seed="s|lofo", public=pub,
                           bar=0.03)
        assert len(res) == 3 and all(math.isfinite(r["lcb"]) for r in res)
    cpu = time.process_time() - t0
    _cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 128 * 2**20, peak                # far under the 512 MB per-step budget
    assert cpu < 60.0, cpu
    print(f"lane D lofo: cpu {cpu:.2f} s, peak {peak / 2**20:.1f} MB (8 statistics)")
