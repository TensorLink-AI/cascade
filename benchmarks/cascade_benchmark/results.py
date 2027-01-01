"""Stable JSON shape the validator reads back.

Keeping this in one place means the cascade-side bridge
(``cascade.eval.benchmarks``) and this sidecar agree on the contract without
sharing code.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

# Reporting metadata only: these describe the EXISTING scoring contracts.
# Parallel execution must not replace them with a faster approximation.
# How a cascade_pyramid checkpoint's context is built (observed.py).
CONTEXT = ("gluonts-observed/1: left padding and NaN are unobserved (fill 0.0) and the "
           "scaler reads observed points only; other architectures: ffill/bfill imputation")
LEGACY_CONTEXT = "impute/0: ffill/bfill imputation, then the pinned wrapper's first-value pad"

METHODOLOGY = {
    "gift-eval": {"metrics": "reference GIFT-Eval metrics",
                  "aggregate": "official Seasonal-Naive-normalized shifted geometric mean",
                  "context": CONTEXT},
    "boom": {"metrics": "reference GIFT-Eval metrics over BOOM tasks",
             "aggregate": "official BOOM baseline and low-variance exclusions",
             "context": CONTEXT},
    "time": {"metrics": "upstream timebench metric engine",
             "aggregate": "Cascade Seasonal-Naive-normalized shifted geometric mean",
             "context": CONTEXT},
    "fev": {"metrics": "cascade-fev/1: pooled nine-quantile WQL and seasonal MASE",
            "aggregate": "Seasonal-Naive-normalized geometric mean",
            "context": CONTEXT,
            "scope": "univariate targets; covariates unused; multivariate targets reported as scope skips",
            "official_fev_leaderboard_equivalent": False},
}


# observed_mask/3 (== observed.JOINT_METHODS; not imported: this module
# stays import-free): how a multivariate series is forecast and scored.
JOINT_METHODS = ("observed_mask/3",)
MULTIVARIATE = {
    "gift-eval": ("joint: a multivariate dataset stays multivariate (to_univariate=False); each "
                  "series' channels are one model input (<= 32 per input, wider series in "
                  "contiguous groups); gluonts evaluate_model over every variate, axis=None"),
    "boom": ("joint: as gift-eval (to_univariate=False, one model input per series, <= 32 "
             "channels per input); gluonts evaluate_model over every variate, axis=None"),
    "time": ("joint: each instance's (V, L) context is one model input (<= 32 channels per "
             "input); timebench's own scorer on the (N, q, V, H) array"),
    "fev": ("joint: each item's target columns are one model input (<= 32 per input); "
            "per-column pooled WQL / MASE, then the mean over columns (fev's per-dim rule)"),
}
JOINT_FEV_SCOPE = "every target (multi-target tasks scored jointly); covariates unused"


def methodology(suite: str, bench_method: str) -> dict:
    """The report's ``methodology`` entry of ``suite`` under ``bench_method``."""
    if bench_method == "impute/0":
        return {**METHODOLOGY[suite], "context": LEGACY_CONTEXT}
    if bench_method in JOINT_METHODS:
        out = {**METHODOLOGY[suite], "multivariate": MULTIVARIATE[suite]}
        if suite == "fev":
            out["scope"] = JOINT_FEV_SCOPE
        return out
    return dict(METHODOLOGY[suite])


@dataclass
class SuiteResult:
    """Aggregated metrics for one benchmark suite."""

    suite: str
    status: str  # "ok" | "skipped" | "error"
    metrics: dict = field(default_factory=dict)  # e.g. {"crps": .., "mase": ..}
    n_series: int = 0
    detail: str = ""  # error message or skip reason
    # Per-config rows the consensus gate consumes: one dict per scored config,
    # ``{"full": name/freq/term, "MASE", "MAE", "CRPS", "crps_ratio",
    # "mase_ratio"}`` where the ratios are model ÷ vendored Seasonal-Naive
    # baseline. ``boom`` rows carry ``{"full", "MASE", "MAE", "CRPS"}``; ``time``
    # rows ``{"full": name/term, "num_variates", "prediction_length", "CRPS",
    # "MASE", "snaive_CRPS", "snaive_MASE"}`` — enough for uni/multi splits.
    rows: list = field(default_factory=list)
    # Skip accounting, so a partial sweep can never read as
    # leaderboard-comparable. One dict per config that was
    # requested but produced no row: ``{"full": name/freq/term, "stage":
    # "load" | "score", "reason": "<ExcType>: <message>"}``. ``n_expected`` is
    # the number of configs the sweep set out to score; a consumer compares it
    # with ``n_series`` to see whether the headline covers the whole benchmark.
    skipped: list = field(default_factory=list)
    n_expected: int = 0
    max_series: int = 0

    @property
    def n_scope_skipped(self) -> int:
        """FEV's univariate-only scope before ``observed_mask/3``: there,
        multivariate-target tasks are planned, reported (``stage == "scope"``)
        and never scored. They are outside the suite's scope, not missing
        coverage. Under ``observed_mask/3`` they are scored, so there are none."""
        return sum(1 for k in self.skipped
                   if self.suite == "fev" and isinstance(k, dict) and k.get("stage") == "scope")

    @property
    def partial(self) -> bool:
        expected = self.n_expected - self.n_scope_skipped
        return bool(self.max_series) or bool(self.n_expected) and self.n_series < expected


# Per-row metric floor (operator decision 2026-11-02). The validator's public
# bench gate (cascade.eval.public_guards._usable) treats a row metric that is
# not strictly > 0 as UNUSABLE, so an exact 0 — a perfect forecast of a
# constant series, which a confident model's float32 median hits exactly —
# read as an omitted task and failed the challenger. Both gate metrics are
# scale-free (CRPS = weighted quantile loss ÷ Σ|y|; MASE ÷ in-sample naive
# error), so a fixed floor is unit-consistent: any finite value in
# [0, ROW_METRIC_FLOOR) is published as ROW_METRIC_FLOOR. Two sub-floor values
# (0 vs 1.2e-9) then pair as an exact tie instead of a fake 1000x ratio.
# NaN / inf / negative / missing values are left untouched, so the gate's
# protection against omitted or broken tasks is unchanged. Only the per-row
# fields the gate reads are floored; headline aggregates are computed from the
# unfloored values. Interim: the in-gate fix rides the next consensus release.
ROW_METRIC_FLOOR = 1e-6
FLOORED_ROW_METRICS = ("CRPS", "MASE")


def floor_row_metrics(row: dict) -> dict:
    """``row`` with every finite ``CRPS`` / ``MASE`` in ``[0, ROW_METRIC_FLOOR)``
    raised to the floor. Anything else (NaN, inf, negative, absent, non-numeric)
    is returned as-is."""
    if not isinstance(row, dict):
        return row
    out = dict(row)
    for k in FLOORED_ROW_METRICS:
        v = out.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        f = float(v)
        if f == f and 0.0 <= f < ROW_METRIC_FLOOR:
            out[k] = ROW_METRIC_FLOOR
    return out


@dataclass
class BenchmarkReport:
    checkpoint: str
    suites: list[SuiteResult] = field(default_factory=list)
    # suite → pinned HF dataset revision the numbers were computed against
    # (see ``datasets.DATASETS``) — keeps historical reports traceable.
    data_revisions: dict = field(default_factory=dict)
    # observed.METHODS: how contexts were built (an auditor re-sweeps with it)
    bench_method: str = ""

    def to_dict(self) -> dict:
        head = {"bench_method": self.bench_method} if self.bench_method else {}
        return {
            **head,
            "checkpoint": self.checkpoint,
            "suites": [{**asdict(s), "partial": s.partial,
                        "rows": [floor_row_metrics(r) for r in s.rows]}
                       for s in self.suites],
            "row_metric_floor": ROW_METRIC_FLOOR,
            "data_revisions": dict(self.data_revisions),
            "methodology": {s.suite: methodology(s.suite, self.bench_method)
                            for s in self.suites if s.suite in METHODOLOGY},
        }
