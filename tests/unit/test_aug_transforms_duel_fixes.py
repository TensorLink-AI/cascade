"""Audit 2026-12-29 fixes in cascade/shared/aug_transforms.py (history levels
only; the 12-26 whole-window build is unchanged). Torch-free, synthetic.

* finding 6: a ``tsmix`` partner whose own target is LONGER than the copy's
  no longer lands its scored target in the copy's history;
* finding 8: a copy whose target is near zero against its history is
  dropped (model-independent), never redrawn.
"""

from __future__ import annotations

import numpy as np

from cascade.shared import aug_transforms as T


def _win(i: int, n_hist: int, h: int, *, scale: float = 1.0) -> dict:
    rng = np.random.default_rng(100 + i)
    t = np.arange(n_hist + h, dtype=np.float64)
    y = 20.0 + 3.0 * np.sin(2 * np.pi * t / 24.0 + i) + rng.normal(0, 0.5, t.size)
    return {"window_id": f"w{i}", "series_id": f"s{i}", "history": y[:n_hist],
            "target": y[n_hist:] * scale}


def _tsmix_hist(parent, partners, *, levels, seed=7):
    S, L = T.window_series(parent, None)
    pool = T.WindowPool(partners)
    hl = T.level_len(levels, L)
    for k in range(64):
        X, rec = T.tsmix(S, pool, np.random.default_rng(seed + k), hl)
        if rec.get("k", 1) > 1:
            return X[:, :L], rec
    raise AssertionError("no mixing draw")


def test_a_long_target_partner_never_reaches_the_copy_history():
    """h_B > h_A: perturbing ONLY the partners' targets leaves the history
    of a history-level tsmix copy bit-identical (it moved before)."""
    parent = _win(0, 400, 32)
    partners = [_win(i, 380, 96) for i in (1, 2, 3)]
    moved = [{**w, "target": w["target"] * 5.0 + 50.0} for w in partners]
    for seed in range(8):
        a, ra = _tsmix_hist(parent, partners, levels="history", seed=seed * 101)
        b, rb = _tsmix_hist(parent, moved, levels="history", seed=seed * 101)
        assert ra == rb
        assert np.array_equal(a, b, equal_nan=True), seed


def test_the_whole_window_build_still_uses_the_partners_whole_series():
    """``levels="whole"`` is the 12-26 build: a partner's whole series,
    end-aligned (its target DOES reach a shorter-target copy's history)."""
    parent = _win(0, 400, 32)
    partners = [_win(i, 380, 96) for i in (1, 2, 3)]
    S, L = T.window_series(parent, None)
    pool = T.WindowPool(partners)
    X, rec = T.tsmix(S, pool, np.random.default_rng(5), None)
    # the same draw through plain arrays (the 12-26 interface): bit-identical
    plain = [T.window_series(w, None)[0] for w in partners]
    Y, rec2 = T.tsmix(S, plain, np.random.default_rng(5), None)
    assert rec == rec2 and np.array_equal(X, Y, equal_nan=True)
    moved = [{**w, "target": w["target"] * 5.0 + 50.0} for w in partners]
    for seed in range(8):
        a, _ = _tsmix_hist(parent, partners, levels="whole", seed=seed * 101)
        b, _ = _tsmix_hist(parent, moved, levels="whole", seed=seed * 101)
        if not np.array_equal(a, b, equal_nan=True):
            return
    raise AssertionError("the whole build no longer reads the partners' targets")


def test_a_short_target_partner_is_used_whole_in_history_mode():
    """h_B <= h_A: nothing is cut (end-aligned, its target lands in the
    copy's target), so the history-mode copy equals the uncut one."""
    parent = _win(0, 400, 96)
    partners = [_win(i, 380, 32) for i in (1, 2, 3)]
    S, L = T.window_series(parent, None)
    X, _ = T.tsmix(S, T.WindowPool(partners), np.random.default_rng(9), L)
    plain = [T.window_series(w, None)[0] for w in partners]
    Y, _ = T.tsmix(S, plain, np.random.default_rng(9), L)
    assert np.array_equal(X, Y, equal_nan=True)


def test_a_near_zero_target_copy_is_dropped_in_history_mode_only():
    w = _win(0, 400, 48)
    S, L = T.window_series(w, None)
    X = S.copy()
    X[:, :L] = X[:, :L] + 1.0                          # a changed history (not "unchanged")
    X[:, L:] = 1e-6 * np.sign(np.sin(np.arange(X.shape[1] - L)) + 0.1)
    assert T.target_problem(X, L) == "target_near_zero"
    assert T.copy_problem(X, S, L, 64, "history") == ("drop", "target_near_zero")
    # the 12-26 whole-window rules keep it (a finite, varying target)
    assert T.copy_problem(X, S, L, 64, "whole") is None
    # a normal target scale is kept
    Z = X.copy()
    Z[:, L:] = S[:, L:]
    assert T.target_problem(Z, L) is None and T.copy_problem(Z, S, L, 64, "history") is None
    # the threshold is relative to the history's own scale (model-independent)
    W = X.copy()
    W[:, :L] = W[:, :L] * 1e-6
    W[:, :L] += 1e-7
    assert T.target_problem(W, L) is None


def test_make_copy_drops_rather_than_redraws_a_near_zero_target():
    """The parent's own target ~ 0: history levels keep a copy only when the
    draw itself lifts the target scale (a lower censor clips it up to a
    history quantile, a spike adds to it); every kept copy's target is above
    the threshold. The whole-window build keeps (almost) every one."""
    w = _win(0, 400, 48, scale=1e-7)
    S, L = T.window_series(w, None)

    def made(levels):
        return [T.make_copy("tirex", S, L, np.random.default_rng(s), min_finite_history=64,
                            max_draws=16, levels=levels) for s in range(20)]

    hist = [c for c in made("history") if c is not None]
    for h_, t_, _rec in hist:
        hf = np.asarray(h_)[np.isfinite(h_)]
        tf = np.asarray(t_)[np.isfinite(t_)]
        assert np.mean(np.abs(tf)) >= T.TARGET_SCALE_EPS * np.mean(np.abs(hf))
    assert len(hist) <= 10
    assert sum(c is not None for c in made("whole")) >= 17
