"""W-BMASK observed_mask/3 (owner 2026-11-30, "proper multivariate scoring"):
the public benchmarks forecast a multivariate series JOINTLY (all its
channels one ``(C, L)`` model input, at most 32 per input) and score it over
all its variates by each benchmark's own convention; FEV multi-target tasks
are scored instead of skipped. Older bench methods keep their behaviour.

Tests without the ``torch`` mark never import torch (production box). The
sidecar modules are loaded without its package ``__init__`` (which imports
gluonts) through :func:`helpers.load_sidecar`. The released-checker test runs
the deployed validator release's own code (``git archive``) in a subprocess.
"""

from __future__ import annotations

import inspect
import io
import json
import subprocess
import sys
import tarfile
import types
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from .helpers import REPO, load_observed, load_pinned_wrapper, load_sidecar, series, tiny_checkpoint

torch_mark = pytest.mark.torch

LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
# a richer head than the metric grid: the 9 levels must be SELECTED, never interpolated
HEAD = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
Z = np.asarray(HEAD) - 0.5


class FakeJoint:
    """A pyramid-like adapter: ``forecast_quantiles_batch`` forecasts each
    history alone; ``forecast_quantiles_joint`` makes every channel depend on
    the OTHER channels of its window (the variate axis), so a joint forecast
    is distinguishable from per-variate ones. Records every call."""

    quantile_levels = HEAD
    handles_missing = True

    def __init__(self):
        self.calls: list[tuple] = []

    @staticmethod
    def _own(h):
        return float(np.nanmean(np.asarray(h, dtype=np.float64)[-4:]))

    def forecast_quantiles_batch(self, histories, horizon):
        self.calls.append(("batch", len(histories)))
        return np.stack([np.tile(self._own(h) + Z, (horizon, 1)) for h in histories])

    def forecast_quantiles_joint(self, windows, horizon):
        c = int(np.shape(windows[0])[0])
        self.calls.append(("joint", len(windows), c))
        out = np.empty((len(windows), c, horizon, len(HEAD)))
        for b, w in enumerate(windows):
            own = np.array([self._own(row) for row in w])
            for k in range(c):
                out[b, k] = np.tile(own[k] + 0.25 * own.mean() + Z, (horizon, 1))
        return out


class PerVariateOnly(FakeJoint):
    """A wrapper without a joint head (any non-pyramid architecture)."""
    forecast_quantiles_joint = None


def _joint_value(window, k):
    own = np.array([FakeJoint._own(r) for r in window])
    return own[k] + 0.25 * own.mean()


def _rng_window(c, length, seed):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.standard_normal((c, length)), axis=1) + 10.0 * (1 + np.arange(c))[:, None]


# ── the method bump ──────────────────────────────────────────────────────────


def test_only_observed_mask_3_is_joint_and_it_keeps_the_leading_pad_rule():
    obs = load_observed()
    assert obs.METHOD == "observed_mask/3" and obs.JOINT_METHODS == ("observed_mask/3",)
    assert obs.joint_multivariate("observed_mask/3") is True
    for old in ("observed_mask/2", "observed_mask/1", "impute/0"):
        assert obs.joint_multivariate(old) is False
    with pytest.raises(ValueError):
        obs.joint_multivariate("bogus/9")
    assert obs.MAX_JOINT_CHANNELS == 32
    mv = load_sidecar("multivariate")
    assert mv.MAX_JOINT_CHANNELS == obs.MAX_JOINT_CHANNELS
    res = load_sidecar("results")
    assert res.JOINT_METHODS == obs.JOINT_METHODS
    # the generator's channel cap is the model's: the 32 here is chain.toml's
    from cascade.shared.config import load_chain_config

    assert load_chain_config(REPO / "chain.toml").generator.max_channels == obs.MAX_JOINT_CHANNELS


def test_adapter_pad_keys_on_for_v2_and_v3_off_for_v1():
    from types import SimpleNamespace

    obs = load_observed()
    assert "observed_mask/3" in obs.METHODS, "no observed_mask/3 bench method"
    m = SimpleNamespace(__name__="cascade_pyramid_checkpoint", causal_standardize=lambda *a: a)
    w = SimpleNamespace(m=m, model=object(), cfg=object(), device="cpu", quantile_levels=(0.5,))
    seen = {}

    class Probe:
        def __init__(self, inner, *, pad_keys):
            seen[len(seen)] = pad_keys

    real = obs.ObservedMaskWrapper
    obs.ObservedMaskWrapper = Probe
    try:
        for method in ("observed_mask/3", "observed_mask/2", "observed_mask/1"):
            obs.adapt(w, method)
    finally:
        obs.ObservedMaskWrapper = real
    assert seen == {0: True, 1: True, 2: False}
    assert obs.adapt(w, "impute/0") is w


def test_report_methodology_names_the_multivariate_rule_per_method():
    res = load_sidecar("results")
    assert hasattr(res, "JOINT_METHODS"), "results.py has no multivariate methodology"
    suites = [res.SuiteResult(s, "ok") for s in ("gift-eval", "boom", "time", "fev")]
    new = res.BenchmarkReport("c", suites=suites, bench_method="observed_mask/3").to_dict()
    old = res.BenchmarkReport("c", suites=suites, bench_method="observed_mask/2").to_dict()
    assert new["bench_method"] == "observed_mask/3"
    for s in ("gift-eval", "boom", "time", "fev"):
        assert new["methodology"][s]["multivariate"].startswith("joint")
        assert "multivariate" not in old["methodology"][s]
        assert new["methodology"][s]["context"] == old["methodology"][s]["context"]
    assert "scope skips" in old["methodology"]["fev"]["scope"]
    assert "multi-target tasks scored" in new["methodology"]["fev"]["scope"]


# ── the joint forecast core (multivariate.py) ────────────────────────────────


def test_channel_groups_cap_32_contiguous_near_equal_in_order():
    mv = load_sidecar("multivariate")
    for n in (1, 2, 7, 32):
        (g,) = mv.channel_groups(n)
        assert g.tolist() == list(range(n))
    assert [len(g) for g in mv.channel_groups(33)] == [17, 16]
    assert [len(g) for g in mv.channel_groups(64)] == [32, 32]
    assert [len(g) for g in mv.channel_groups(100)] == [25, 25, 25, 25]
    for n in (33, 65, 321):
        gs = mv.channel_groups(n)
        assert np.concatenate(gs).tolist() == list(range(n))          # every channel, in order
        assert max(len(g) for g in gs) <= 32 and len(gs) == -(-n // 32)
    with pytest.raises(ValueError):
        mv.channel_groups(0)


def test_univariate_windows_batch_exactly_as_before():
    mv = load_sidecar("multivariate")
    w = FakeJoint()
    hs = [series(50 + i, seed=i) for i in range(7)]
    got = mv.forecast_windows(w, hs, 5, LEVELS, batch_size=3)
    assert w.calls == [("batch", 3), ("batch", 3), ("batch", 1)]
    quant = load_sidecar("quantiles")
    want = np.concatenate([quant.forecast_on_grid(FakeJoint(), hs[i:i + 3], 5, LEVELS)
                           for i in range(0, 7, 3)])
    np.testing.assert_array_equal(np.stack([g[0] for g in got]), want)
    assert all(g.shape == (1, 5, 9) for g in got)


def test_multivariate_window_is_one_joint_forecast_on_the_metric_grid():
    mv = load_sidecar("multivariate")
    w = FakeJoint()
    win = _rng_window(5, 64, seed=1)
    (q,) = mv.forecast_windows(w, [win], 4, LEVELS, batch_size=512)
    assert w.calls == [("joint", 1, 5)]
    assert q.shape == (5, 4, 9)
    sel = [HEAD.index(v) for v in LEVELS]
    for k in range(5):
        np.testing.assert_allclose(q[k, 0], _joint_value(win, k) + Z[sel])
    # not what five independent univariate forecasts give
    alone = mv.forecast_windows(FakeJoint(), list(win), 4, LEVELS, batch_size=512)
    assert not np.allclose(q, np.concatenate(alone))


def test_over_cap_series_splits_into_groups_and_keeps_channel_order():
    mv = load_sidecar("multivariate")
    w = FakeJoint()
    win = _rng_window(40, 48, seed=2)
    (q,) = mv.forecast_windows(w, [win], 3, LEVELS, batch_size=512)
    assert w.calls == [("joint", 2, 20)]                     # 40 -> 20 + 20, one call
    assert q.shape == (40, 3, 9)
    groups = mv.channel_groups(40)
    sel = [HEAD.index(v) for v in LEVELS]
    for g in groups:
        sub = win[g]
        for j, k in enumerate(g):
            np.testing.assert_allclose(q[k, 0], _joint_value(sub, j) + Z[sel])


def test_joint_calls_batch_by_rows_and_mixed_lists_keep_order():
    mv = load_sidecar("multivariate")
    w = FakeJoint()
    wins = [_rng_window(4, 40, seed=s) for s in range(5)] + [series(40, seed=9)]
    out = mv.forecast_windows(w, wins, 2, LEVELS, batch_size=8)
    # 8 rows per call -> 2 four-channel windows per joint call; the univariate one batched alone
    assert w.calls == [("batch", 1), ("joint", 2, 4), ("joint", 2, 4), ("joint", 1, 4)]
    assert [o.shape[0] for o in out] == [4, 4, 4, 4, 4, 1]
    np.testing.assert_allclose(out[3][2, 1], _joint_value(wins[3], 2) + Z[[HEAD.index(v) for v in LEVELS]])


def test_wrapper_without_a_joint_head_forecasts_each_variate_in_flat_order():
    mv = load_sidecar("multivariate")
    w = PerVariateOnly()
    wins = [_rng_window(3, 30, seed=4), _rng_window(3, 30, seed=5)]
    out = mv.forecast_windows(w, wins, 2, LEVELS, batch_size=4)
    assert w.calls == [("batch", 4), ("batch", 2)]               # 6 rows, flattened, 4 per call
    flat = np.concatenate(wins)
    want = load_sidecar("quantiles").forecast_on_grid(FakeJoint(), list(flat), 2, LEVELS)
    np.testing.assert_array_equal(np.concatenate(out), want)


def test_a_joint_head_with_the_wrong_shape_is_refused():
    mv = load_sidecar("multivariate")

    class Bad(FakeJoint):
        def forecast_quantiles_joint(self, windows, horizon):
            return np.zeros((len(windows), 1, horizon, len(HEAD)))

    with pytest.raises(ValueError, match="forecast_quantiles_joint returned"):
        mv.forecast_windows(Bad(), [_rng_window(3, 20, seed=0)], 2, LEVELS, batch_size=8)


# ── GIFT-Eval / BOOM: the dataset stays multivariate under observed_mask/3 ──


def test_gift_and_boom_keep_multivariate_datasets_whole_only_under_v3(monkeypatch):
    built: list[tuple] = []

    class Dataset:
        def __init__(self, *, name, term, to_univariate, storage_env_var):
            built.append((name, to_univariate, storage_env_var))
            self.target_dim = 7

    data = types.ModuleType("gift_eval.data")
    data.Dataset = Dataset
    monkeypatch.setitem(sys.modules, "gift_eval", types.ModuleType("gift_eval"))
    monkeypatch.setitem(sys.modules, "gift_eval.data", data)
    common = load_sidecar("suites._common")
    assert "joint" in inspect.signature(common.build_dataset_or_reason).parameters, \
        "build_dataset_or_reason has no joint (multivariate) switch"
    ds, why = common.build_dataset_or_reason("ett1/H", "short", joint=True)
    assert why == "" and built == [("ett1/H", False, "GIFT_EVAL")]
    built.clear()
    common.build_dataset_or_reason("ett1/H", "short", joint=False)
    assert built == [("ett1/H", False, "GIFT_EVAL"), ("ett1/H", True, "GIFT_EVAL")]
    built.clear()
    monkeypatch.setenv("CASCADE_BENCH_METHOD", "observed_mask/3")
    common.build_dataset_or_reason("ds-1", "short", storage_env_var="BOOM")
    assert built == [("ds-1", False, "BOOM")]
    built.clear()
    monkeypatch.setenv("CASCADE_BENCH_METHOD", "observed_mask/2")
    common.build_dataset_or_reason("ds-1", "short", storage_env_var="BOOM")
    assert built[-1] == ("ds-1", True, "BOOM")


def test_gluonts_predictor_flushes_multivariate_entries_through_the_joint_path():
    src = (REPO / "benchmarks" / "cascade_benchmark" / "predictor.py").read_text()
    assert "self._joint = joint_multivariate()" in src, "the predictor has no joint path"
    assert "forecast_windows(self._wrapper, windows, h, _METRIC_QUANTILE_LEVELS" in src
    # gluonts' multivariate QuantileForecast layout (num_q, h, V)
    assert "np.transpose(q, (2, 1, 0))" in src


# ── TIME: (N, q, V, H) for timebench's own scorer ───────────────────────────


def test_time_forecast_array_joint_univariate_unchanged_and_legacy_per_variate():
    src = (REPO / "benchmarks" / "cascade_benchmark" / "suites" / "time_bench.py").read_text()
    assert "def forecast_array(" in src, "time_bench.py has no joint forecast_array"
    tb = load_sidecar("suites.time_bench")
    mv_targets = [_rng_window(3, 60, seed=s) for s in range(4)]
    w = FakeJoint()
    joint = tb.forecast_array(w, mv_targets, 6, 8, batch_size=6, joint=True)
    assert joint.shape == (4, 9, 3, 6)
    assert w.calls == [("joint", 2, 3), ("joint", 2, 3)]
    sel = [HEAD.index(v) for v in LEVELS]
    np.testing.assert_allclose(joint[2, :, 1, 0], _joint_value(mv_targets[2], 1) + Z[sel])
    w_old = FakeJoint()
    legacy = tb.forecast_array(w_old, mv_targets, 6, 8, batch_size=6, joint=False)
    assert legacy.shape == (4, 9, 3, 6) and all(c[0] == "batch" for c in w_old.calls)
    assert not np.allclose(joint, legacy)
    # univariate tasks: the same calls and the same numbers under every method
    uni = [series(70 + i, seed=i) for i in range(5)]
    a, b = FakeJoint(), FakeJoint()
    np.testing.assert_array_equal(tb.forecast_array(a, uni, 6, 8, batch_size=2, joint=True),
                                  tb.forecast_array(b, uni, 6, 8, batch_size=2, joint=False))
    assert a.calls == b.calls == [("batch", 2), ("batch", 2), ("batch", 1)]


# ── FEV: multi-target tasks, fev's per-column-then-mean rule ────────────────


class _Window:
    def __init__(self, past: dict, truth: dict):
        self._past, self._truth = past, truth

    def get_input_data(self):
        return dict(self._past), {}

    def get_ground_truth(self):
        return dict(self._truth)


class _Task:
    horizon = 4
    seasonality = 2

    def __init__(self, name, targets, windows):
        self.task_name, self.target_columns, self._windows = name, list(targets), windows

    def iter_windows(self):
        return iter(self._windows)


def _fev_windows(cols, n_items=3, n_windows=2, length=30, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_windows):
        past, truth = {c: [] for c in cols}, {c: [] for c in cols}
        for _i in range(n_items):
            for j, c in enumerate(cols):
                s = np.cumsum(rng.standard_normal(length + 4)) + 5.0 * (j + 1)
                past[c].append(s[:length])
                truth[c].append(s[length:])
        out.append(_Window(past, truth))
    return out


def test_fev_multi_target_task_is_scored_jointly_per_column_then_mean():
    fev = load_sidecar("suites.fev_bench")
    assert hasattr(fev, "score_multi_target_task"), "fev_bench.py skips multi-target tasks"
    fm = load_sidecar("fev_metrics")
    cols = ("a", "b", "c")
    windows = _fev_windows(cols, seed=3)
    task = _Task("mv/D/h4", cols, windows)
    assert fev.target_column(task) is None and fev.target_columns(task) == list(cols)
    w = FakeJoint()
    (res,) = fev.score_task_multi(task, [w], batch_size=64)
    assert not isinstance(res, BaseException), res
    assert {c[0] for c in w.calls} == {"joint"} and all(c[2] == 3 for c in w.calls)
    assert res["n_windows"] == 2 and res["n_series"] == 6
    # by hand: one TaskAccumulator per column over every (window, item), then the mean
    sel = [HEAD.index(v) for v in LEVELS]
    per_col, naive_col = [], []
    for k, col in enumerate(cols):
        acc, nacc = fm.TaskAccumulator(LEVELS), fm.TaskAccumulator(LEVELS)
        for win in windows:
            for i in range(3):
                full = np.stack([win._past[c][i] for c in cols])
                q = np.tile(_joint_value(full, k) + Z[sel], (4, 1))
                acc.add(win._past[col][i], win._truth[col][i], q, 2)
                nacc.add(win._past[col][i], win._truth[col][i], fm.point_as_quantiles(
                    fm.seasonal_naive_forecast(win._past[col][i], 4, 2), 9), 2)
        per_col.append(acc.result())
        naive_col.append(nacc.result())
    assert res["CRPS"] == pytest.approx(np.mean([c for c, _ in per_col]), rel=1e-12)
    assert res["MASE"] == pytest.approx(np.mean([m for _, m in per_col]), rel=1e-12)
    assert res["snaive_CRPS"] == pytest.approx(np.mean([c for c, _ in naive_col]), rel=1e-12)
    assert res["snaive_MASE"] == pytest.approx(np.mean([m for _, m in naive_col]), rel=1e-12)


def test_fev_one_column_accumulator_is_the_univariate_result_bit_for_bit():
    fm = load_sidecar("fev_metrics")
    assert hasattr(fm, "MultiTargetAccumulator"), "fev_metrics.py has no multi-target rule"
    rng = np.random.default_rng(0)
    one, multi = fm.TaskAccumulator(LEVELS), fm.MultiTargetAccumulator(1, LEVELS)
    for _ in range(5):
        h, y = rng.standard_normal(20) + 3, rng.standard_normal(4) + 3
        q = np.sort(rng.standard_normal((4, 9)), axis=1) + 3
        one.add(h, y, q, 2)
        multi.add(0, h, y, q, 2)
    assert multi.result() == one.result() and multi.n_series == one.n_series


def test_fev_column_without_scale_is_left_out_of_the_mean_for_model_and_baseline():
    fm = load_sidecar("fev_metrics")
    assert hasattr(fm, "MultiTargetAccumulator"), "fev_metrics.py has no multi-target rule"
    acc = fm.MultiTargetAccumulator(2, LEVELS)
    q = np.tile(np.linspace(0.5, 1.5, 9), (4, 1))
    acc.add(0, np.arange(10.0), np.ones(4), q, 1)
    acc.add(1, np.zeros(10), np.zeros(4), q, 1)       # Σ|y| = 0 and no seasonal scale
    only = fm.TaskAccumulator(LEVELS)
    only.add(np.arange(10.0), np.ones(4), q, 1)
    assert acc.result() == only.result()


def test_fev_univariate_tasks_unchanged_and_old_methods_still_scope_skip(monkeypatch):
    fev = load_sidecar("suites.fev_bench")
    assert hasattr(fev, "score_multi_target_task"), "fev_bench.py skips multi-target tasks"
    uni = _Task("uni/D/h4", ("y",), _fev_windows(("y",), seed=5))
    a, b = FakeJoint(), FakeJoint()
    (r1,) = fev.score_task_multi(uni, [a])
    monkeypatch.setenv("CASCADE_BENCH_METHOD", "observed_mask/2")
    (r2,) = fev.score_task_multi(uni, [b])
    assert r1 == r2 and a.calls == b.calls and {c[0] for c in a.calls} == {"batch"}

    mvt = _Task("mv/D/h4", ("a", "b"), _fev_windows(("a", "b"), seed=6))
    stub = types.ModuleType(f"{fev.__name__.rsplit('.', 2)[0]}.predictor")
    stub.load_wrapper_cached = lambda *_a, **_k: FakeJoint()
    monkeypatch.setitem(sys.modules, stub.__name__, stub)
    ctx = {"src": "fake", "source_sha256": "", "snapshot": None, "max_series": None,
           "tasks": [mvt]}
    unit = (0, fev.task_id(mvt))
    (old,) = fev.run_unit(ctx, unit, ["ckpt"])
    assert old["skip"]["stage"] == "scope"
    monkeypatch.setenv("CASCADE_BENCH_METHOD", "observed_mask/3")
    (new,) = fev.run_unit(ctx, unit, ["ckpt"])
    assert "row" in new and new["row"]["full"] == "mv/D/h4" and new["row"]["CRPS"] > 0


def test_fev_items_whose_columns_differ_in_length_are_a_score_failure():
    fev = load_sidecar("suites.fev_bench")
    assert hasattr(fev, "score_multi_target_task"), "fev_bench.py skips multi-target tasks"
    wins = _fev_windows(("a", "b"), n_items=1, n_windows=1, seed=7)
    wins[0]._past["b"][0] = wins[0]._past["b"][0][:-3]
    (res,) = fev.score_task_multi(_Task("bad", ("a", "b"), wins), [FakeJoint()])
    assert isinstance(res, RuntimeError) and "different lengths" in str(res)


# ── released satellites accept observed_mask/3 records unchanged ────────────

# The validator release external satellites run (owner 2026-11-30): they
# replay signed bench reports / rows; they never sweep.
RELEASED = "d88c55db"

OLD_CHECK = r"""
import hashlib, json, sys
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
import cascade
assert cascade.__file__.startswith(sys.argv[1]), cascade.__file__
from cascade.eval.benchmarks import BENCH_METHODS, item_rows_from_report, rows_bench_method
from cascade.eval.public_guards import MissingPublicGuard, pair_public_rows
from cascade.eval import bench_gate
from cascade.shared.bench_report import dump_bench_rows, load_bench_rows
from cascade.audit.bench_reproduce import reproduce_report

reports = json.loads(open(sys.argv[2]).read())
rows = {k: item_rows_from_report(v) for k, v in reports.items()}
out = {"released_methods": list(BENCH_METHODS),
       "methods": {k: rows_bench_method(v) for k, v in rows.items()},
       "partial": {k: sorted(s for s, v in r.items() if v.get("partial")) for k, r in rows.items()}}
suites = ("gift", "boom", "time", "fev")
paired = pair_public_rows(rows["king"], rows["chal"], require=suites)
out["paired_items"] = {k: len(v) for k, v in sorted(paired.items.items())}
try:
    pair_public_rows(rows["old_king"], rows["chal"], require=suites)
    out["mixed"] = "paired"
except MissingPublicGuard as e:
    out["mixed"] = "missing"
g = bench_gate.evaluate_bench_gate(rows["king"], rows["chal"], {}, {}, alpha=0.1, B=200,
                                   seed=7, min_items=5, rule=bench_gate.RULE_V2)
out["gate"] = {"computed": g.computed, "passed": g.passed, "reason": g.reason}
g2 = bench_gate.evaluate_bench_gate(rows["old_king"], rows["chal"], {}, {}, alpha=0.1, B=200,
                                    seed=7, min_items=5, rule=bench_gate.RULE_V2)
out["gate_mixed"] = {"computed": g2.computed, "passed": g2.passed}
text = dump_bench_rows(rows["chal"])
sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
assert load_bench_rows(text, sha) == json.loads(text)
entry = SimpleNamespace(role="challenger", trained_pointer="p" * 32, rows_key="k",
                        rows_sha256=sha, data_revisions={})
store = SimpleNamespace(get_text=lambda key: text)
res = reproduce_report(SimpleNamespace(entries=[entry], infra_failed=(), round_id="r"), store,
                       sweep_fn=lambda e, bench_method=None: None)
out["reproduce"] = [(r.status, r.detail[:200]) for r in res]
print(json.dumps(out))
"""


def _new_report(method: str, scale: float) -> dict:
    """An observed_mask/3 sidecar report built by THIS tree's results.py: four
    suites, 12 items each (FEV with multi-target task items), complete."""
    res = load_sidecar("results")
    suites = []
    for name in ("gift-eval", "boom", "time", "fev"):
        rows = [{"full": f"{name}/item{i}{'/mv' if i % 3 == 0 else ''}",
                 "CRPS": 0.3 * scale + 0.01 * i, "MASE": 0.9 * scale + 0.02 * i}
                for i in range(12)]
        suites.append(res.SuiteResult(name, "ok", rows=rows, n_series=12, n_expected=12))
    return res.BenchmarkReport("ckpt", suites=suites, bench_method=method,
                               data_revisions={"gift-eval": "r1"}).to_dict()


@lru_cache(maxsize=1)
def _released_tree(root: str) -> Path | None:
    have = subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{RELEASED}^{{commit}}"],
                          capture_output=True)
    if have.returncode != 0:
        return None
    raw = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", RELEASED, "cascade"],
                         check=True, capture_output=True).stdout
    dest = Path(root) / f"released-{RELEASED}"
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        tf.extractall(dest, filter="data")
    return dest


def test_released_satellite_code_accepts_observed_mask_3_rows(tmp_path_factory):
    from cascade.eval import benchmarks as B

    assert B.BENCH_METHOD == "observed_mask/3", "the bench method is not bumped"
    assert B.OBSERVED_MASK_V2 == "observed_mask/2"
    tree = _released_tree(str(tmp_path_factory.getbasetemp()))
    if tree is None:
        pytest.skip(f"validator release {RELEASED} is not in this clone (fetch-depth 0 has it)")
    reports = {"king": _new_report(B.BENCH_METHOD, 1.0),
               "chal": _new_report(B.BENCH_METHOD, 0.8),
               "old_king": _new_report(B.OBSERVED_MASK_V2, 1.0)}
    path = tmp_path_factory.mktemp("released") / "reports.json"
    path.write_text(json.dumps(reports))
    proc = subprocess.run([sys.executable, "-I", "-c", OLD_CHECK, str(tree), str(path)],
                          capture_output=True, text=True, cwd=str(path.parent))
    assert proc.returncode == 0, proc.stderr[-3000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    # the released code does not know the new name ...
    assert "observed_mask/3" not in out["released_methods"]
    # ... and needs not: it reads the stamp as an opaque string
    assert out["methods"] == {"king": "observed_mask/3", "chal": "observed_mask/3",
                              "old_king": "observed_mask/2"}
    assert out["partial"] == {"king": [], "chal": [], "old_king": []}
    assert out["paired_items"] == {f"{s}_{m}": 12 for s in ("boom", "fev", "gift", "time")
                                   for m in ("crps", "mase")}
    # the enforced lane A v2 gate judges new-vs-new rows ...
    assert out["gate"]["computed"] is True and out["gate"]["passed"] is True
    # ... and never pairs an observed_mask/2 side with an observed_mask/3 one
    assert out["mixed"] == "missing"
    assert out["gate_mixed"]["computed"] is False
    # the report-only reproduce audit WARNs (cannot re-sweep here), never FAILs
    assert [s for s, _ in out["reproduce"]] == ["WARN"]
    assert "is not one this release runs" in out["reproduce"][0][1]


# ── torch: the joint head on a real pyramid checkpoint ───────────────────────


@lru_cache(maxsize=1)
def _ckpt(root: str) -> Path:
    return tiny_checkpoint(Path(root) / "pyramid")


@pytest.fixture
def inner(tmp_path_factory):
    import torch

    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        yield load_pinned_wrapper(_ckpt(str(tmp_path_factory.getbasetemp() / "w_bmask_mv_ckpt")))
    finally:
        torch.set_num_threads(threads)


def _pinned_joint_quantiles(inner, window, horizon):
    """The pinned wrapper's own arithmetic on a ``(1, C, L)`` context (its
    ``forecast_joint`` path, quantile head instead of copula samples)."""
    import torch

    with torch.no_grad():
        context = inner._prep(list(window))[None]
        params, loc, scale = inner._parameters(context, horizon)
        q = inner.m.quantiles(params) * scale[..., None, None] + loc[..., None, None]
    c = window.shape[0]
    return q.reshape(1, c, -1, inner.cfg.num_quantiles)[:, :, :horizon].numpy().astype(np.float64)


@torch_mark
def test_joint_head_full_length_window_equals_the_pinned_wrappers_joint_arithmetic(inner):
    assert "observed_mask/3" in load_observed().METHODS, "no observed_mask/3 bench method"
    masked = load_observed().adapt(inner, "observed_mask/3")
    L = inner.cfg.context_length
    window = np.stack([series(L, seed=s, level=10.0 * (s + 1)) for s in range(3)])
    got = masked.forecast_quantiles_joint([window], 16)
    assert got.shape == (1, 3, 16, inner.cfg.num_quantiles)
    np.testing.assert_array_equal(got, _pinned_joint_quantiles(inner, window, 16))


@torch_mark
def test_joint_head_is_joint_and_one_channel_is_the_univariate_head(inner):
    assert "observed_mask/3" in load_observed().METHODS, "no observed_mask/3 bench method"
    masked = load_observed().adapt(inner, "observed_mask/3")
    window = np.stack([series(900, seed=s, level=5.0 * (s + 1)) for s in range(4)])
    joint = masked.forecast_quantiles_joint([window, window], 24)
    alone = masked.forecast_quantiles_batch(list(window), 24)
    assert joint.shape == (2, 4, 24, inner.cfg.num_quantiles)
    assert np.isfinite(joint).all()
    assert not np.allclose(joint[0], alone)                   # channels see each other
    np.testing.assert_allclose(joint[1], joint[0], rtol=1e-5, atol=1e-5)  # per-window
    one = masked.forecast_quantiles_joint([window[:1]], 24)
    np.testing.assert_allclose(one[0, 0], alone[0], rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="one C per call"):
        masked.forecast_quantiles_joint([window, window[:2]], 24)


@torch_mark
def test_joint_head_takes_gaps_and_short_series(inner):
    assert "observed_mask/3" in load_observed().METHODS, "no observed_mask/3 bench method"
    masked = load_observed().adapt(inner, "observed_mask/3")
    window = np.stack([series(300, seed=s) for s in range(3)])
    window[1, 50:60] = np.nan
    window[2, :] = np.nan                                     # an all-missing channel
    got = masked.forecast_quantiles_joint([window], 8)
    assert got.shape == (1, 3, 8, inner.cfg.num_quantiles) and np.isfinite(got).all()
