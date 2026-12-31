"""The MarketCast ``vs_holder`` re-derivation compares floats within a tight
tolerance (summation-order noise between CPUs/BLAS is not a divergence) and
everything else exactly (2026-12-31 receipt-replay blocker, lane C round
5781063554291075379)."""

from __future__ import annotations

import math

from cascade.audit.checks import same_rederived

SIGNED = {"pointer": "repo@sha256:ab", "hotkey": "5CSHw", "n": 7456,
          "gain": 0.003601016613297814, "lcb": -0.0027152967271250493, "beats": False}
# the CI runner's re-derivation of the same rows (the 2026-12-31 failure)
CI = {**SIGNED, "gain": 0.003601016613297925, "lcb": -0.0027152967271249716}


def test_ulp_level_float_difference_passes():
    assert SIGNED != CI                                  # the old exact compare failed
    assert same_rederived(CI, SIGNED)
    assert same_rederived({"x": [1.0, {"y": 0.1 + 0.2}]}, {"x": (1.0, {"y": 0.3})})
    assert same_rederived({"g": math.nan}, {"g": math.nan})
    assert same_rederived(None, None)


def test_relative_1e_6_difference_fails():
    off = {**SIGNED, "gain": SIGNED["gain"] * (1 + 1e-6)}
    assert not same_rederived(off, SIGNED)
    assert not same_rederived({**SIGNED, "lcb": SIGNED["lcb"] * (1 - 1e-6)}, SIGNED)
    assert not same_rederived([0.5, 1.0], [0.5, 1.0 + 1e-6])
    assert not same_rederived({"g": math.nan}, {"g": 0.0})


def test_flipped_beats_fails():
    assert not same_rederived({**CI, "beats": True}, SIGNED)


def test_non_floats_stay_exact():
    assert not same_rederived({**SIGNED, "n": 7457}, SIGNED)
    assert not same_rederived({**SIGNED, "pointer": "repo@sha256:ac"}, SIGNED)
    assert not same_rederived({**SIGNED, "hotkey": "5CSHx"}, SIGNED)
    assert not same_rederived({k: v for k, v in SIGNED.items() if k != "lcb"}, SIGNED)
    assert not same_rederived({**SIGNED, "lcb": None}, SIGNED)
    assert not same_rederived(SIGNED, None)
    assert not same_rederived(True, 1)                   # a bool is not an int
    assert not same_rederived(1, 1.0 + 1e-6)
