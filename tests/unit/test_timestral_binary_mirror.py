"""Owner 2026-12-10: Timestral 1.0.0's clampsym mirror negates binary known
rows ({0,1} -> {0,-1}), which then fail its is_zero_one test and are
z-scored. The adapter runs the two passes itself and keeps binary rows in
the mirror; with no binary row it calls Timestral exactly as before."""

from types import SimpleNamespace

import numpy as np

from cascade.eval.timestral_adapter import (
    TimestralQuantileForecaster,
    binary_rows,
    mirror_rows,
)

LEVELS = (0.1, 0.5, 0.9)


class FakeInner:
    quantile_levels = LEVELS

    def __init__(self):
        self.calls = []

    def forecast(self, c, h, *, past_covariates=None, known_covariates=None,
                 symmetric_averaging=True, clip_nonnegative=True):
        self.calls.append(dict(c=np.array(c), past=None if past_covariates is None
                               else np.array(past_covariates),
                               known=None if known_covariates is None
                               else np.array(known_covariates),
                               sym=symmetric_averaging, clip=clip_nonnegative))
        last = np.nan_to_num(np.asarray(c, dtype=np.float64)[:, -1])
        k = 0.0 if known_covariates is None else float(np.nansum(known_covariates))
        q = last[:, None, None] + np.array(LEVELS)[None, None, :] + 0.001 * k
        q = np.repeat(q, h, axis=1)[:, None]                       # (B, V=1, H, Q)
        return SimpleNamespace(quantiles=q)


def test_binary_rows_and_the_mirror():
    rows = np.array([[[0, 1, 1, np.nan], [0.5, -2.0, 3.0, 1.0], [0, 0, np.nan, 0]]])
    assert binary_rows(rows).tolist() == [[True, False, True]]
    m = mirror_rows(rows)
    assert np.array_equal(m[0, 0], rows[0, 0], equal_nan=True)     # binary kept
    assert np.array_equal(m[0, 1], -rows[0, 1])                     # continuous negated
    assert mirror_rows(None) is None


def test_no_binary_row_calls_timestral_exactly_as_before():
    inner = FakeInner()
    f = TimestralQuantileForecaster(inner)
    c = np.ones((2, 8))
    f.forecast_batch(c, 3)
    f.forecast_batch(c, 3, future_covariates=np.full((2, 1, 11), 0.37))
    assert [(x["sym"], x["clip"]) for x in inner.calls] == [(True, True), (True, True)]


def test_binary_rows_run_both_passes_and_keep_the_flag_in_the_mirror():
    inner = FakeInner()
    f = TimestralQuantileForecaster(inner)
    c = np.array([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.0, 2.0, 5.0]])
    known = np.stack([np.array([[0, 1, 0, 1, 1, 0], [0.2, 0.4, 0.6, 0.8, 1.2, 1.4]])] * 2)
    q = f.forecast_batch(c, 2, future_covariates=known)
    a, b = inner.calls
    assert (a["sym"], a["clip"], b["sym"], b["clip"]) == (False, False, False, False)
    assert np.array_equal(b["c"], -c)
    assert np.array_equal(b["known"][:, 0], known[:, 0])            # session flag NOT negated
    assert np.array_equal(b["known"][:, 1], -known[:, 1])
    qa = np.asarray(inner.forecast(c, 2, known_covariates=known).quantiles)[:, 0]
    qb = np.asarray(inner.forecast(-c, 2, known_covariates=b["known"]).quantiles)[:, 0]
    want = 0.5 * (qa + (-qb)[..., ::-1])
    want[0] = np.maximum(want[0], 0.0)                              # row 0 context >= 0: clamped
    assert np.allclose(q, want)
    off = TimestralQuantileForecaster(FakeInner(), binary_safe_mirror=False)
    off.forecast_batch(c, 2, future_covariates=known)
    assert off.inner.calls[0]["sym"] is True                       # the old path, kept for A/B
