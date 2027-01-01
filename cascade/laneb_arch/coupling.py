"""Window-independence verdicts: when a singleton-audit mismatch is
``batch_coupled`` (owner 2026-12-29 ~04:15: "fix the check"). Pure, numpy
only; the pod gathers the numbers (:mod:`.pod_job`), the box reads the
verdict (:mod:`.service`, :mod:`.jobs`).

THE INCIDENT (OPSLOG 2026-12-28 / 12-29). The old check called a model
``batch_coupled`` on the FIRST audited window whose batched forecast
differed from its singleton re-run by more than ``singleton_tol`` (1e-3,
relative mean-absolute difference over the h x 9 quantiles). The base
CascadeMoE network itself fails that on about 1 window in 1,300 - 4,000:
its discrete top-k routing has near-ties that flip with the batch's
composition (reproduced on a pod with the plain repo pyramid and no miner
code; max 2.4e-2; deterministic flags and TF32 off do not remove it). Two
lane B kings (462dd07f at 9814500, 1e4f581e at 9823500) were vacated as
``king_could_not_run`` by that noise, and entries were charged losses.

THE RULE. A first-screen mismatch (``> tol``, the unchanged
``singleton_tol``) only FLAGS the window. Every flagged window (up to
:data:`CONFIRM_MAX`, largest first) is re-run in two NEW sandbox launches
of the same model: a second singleton launch (``s2``, alone), then a
second batch launch (``b2``, inside a batch of a DIFFERENT composition).
Every comparison is across launches, so a model that caches by input hash
inside a launch cannot answer its own re-run. Per window:

* ``d2 = rel(b2, s2)``: does the window still depend on its batch?
* ``s_rel = rel(s1, s2)``: is the singleton itself reproducible across
  launches (audit windows only; a decoy has no first singleton)?

A window is REPRODUCED when ``d2 > tol`` or ``s_rel > tol``, and GROSS
when either exceeds ``gross_tol`` or its finite pattern / shape differs.
The model's verdict:

* ``gross``: a finite-pattern / shape mismatch anywhere (the old ``inf``,
  never noise), or a reproduced window beyond ``gross_tol``;
* ``systematic``: at least ``threshold(audit_n)`` =
  ``max(min_windows, ceil(max_fraction x audit_n))`` reproduced windows
  (windows past the confirm cap are counted at the confirmed windows'
  reproduction rate);
* ``flip``: flagged, but neither: routing-flip noise, recorded only;
* ``clean``: nothing flagged.

``gross`` and ``systematic`` are ``batch_coupled``. For an ENTRY both are
the charged loss they always were. For a sitting KING (the bar) ``gross``
stays the hard ``king_could_not_run`` strike; ``systematic`` is a SOFT
strike (counted toward ``bar_fault_strikes`` like a judged job with window
faults); ``flip`` is no strike and the job is judged on the king's batched
forecasts as usual.

THRESHOLDS (from the investigation's numbers, OPSLOG 2026-12-29 04:22 and
scratchpad bcprobe/). ``tol`` stays 1e-3: windows whose routing does not
flip stay <= 2.6e-5 (honest audit maxima: median ~1e-5, the 377b family's
tail 3.3e-4), so 1e-3 still separates "same routing" from "a different
expert set". Raising ``tol`` alone cannot fix the noise: a flip (1 - 5 of a
window's ~130 tokens taking another top-k expert set, cascading down the
layers) reaches 2.4e-2. ``gross_tol = 0.1`` is ~4x that largest flip, so
no flip reaches it even when it reproduces. Flips hit ~2.5e-4 - 7.5e-4 of
audited windows (a 15 - 40 % chance per job at ~700 comparisons; 3 of 22
model runs at 9821700): with ``min_windows = 3`` and ``max_fraction =
0.01`` the threshold is 3 reproduced windows up to 300 audited and 7 at
700, so an honest model's chance of reaching it is ~1e-6 - 2e-2 per job
BEFORE the second-composition re-run, which a flip rarely repeats. A model
that reads its batch-mates (cross-window leakage) differs on nearly every
audited window and reaches it at once; one that couples on under 1 % of
windows by under 10 % of the forecast's magnitude moves the score by
~0.1 %, far below the 3 % ``gain_margin``. (The investigation's optional
score-based test, charging only a batched forecast that scores
significantly better than its singleton, is not built: the pod never sees
a target.)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

SCHEMA = "laneb-arch-coupling/1"
CLEAN, FLIP, SYSTEMATIC, GROSS = "clean", "flip", "systematic", "gross"
COUPLED = frozenset({SYSTEMATIC, GROSS})
GROSS_TOL = 0.1            # ~4x the honest max flip (2.4e-2)
MAX_FRACTION = 0.01        # systematic at >= max(MIN_WINDOWS, ceil(1 % of the audited))
MIN_WINDOWS = 3
CONFIRM_MAX = 32           # flagged windows re-run in the confirm launch (largest first)
CODE = "batch_coupled"


def rel_diff(batch_q, single_q) -> float | None:
    """Relative mean-absolute difference of a window's batched forecast vs
    its singleton re-run; ``inf`` when the shape or finite pattern differs;
    None when both are entirely non-finite (nothing to compare)."""
    a, b = np.asarray(batch_q, dtype=np.float64), np.asarray(single_q, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    fa, fb = np.isfinite(a), np.isfinite(b)
    if not np.array_equal(fa, fb):
        return float("inf")
    if not fa.any():
        return None
    den = float(np.mean(np.abs(a[fa]))) or 1e-12
    return float(np.mean(np.abs(a[fa] - b[fb])) / den)


def threshold(audit_n: int, max_fraction: float = MAX_FRACTION,
              min_windows: int = MIN_WINDOWS) -> int:
    """Reproduced windows that make a model ``systematic``."""
    return max(int(min_windows), int(math.ceil(float(max_fraction) * max(0, int(audit_n)))))


def num(x):
    """A JSON-safe number (the reply is written with ``allow_nan=False``)."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else "inf"


def _big(x, t: float) -> bool:
    return x is not None and (x == "inf" or float(x) > float(t))


def classify(flags: Sequence[Mapping], *, audit_n: int, tol: float,
             gross_tol: float = GROSS_TOL, max_fraction: float = MAX_FRACTION,
             min_windows: int = MIN_WINDOWS, gross_reason: str = "") -> dict:
    """The model's coupling record from its flagged windows: each ``{"i",
    "kind", "phase", "d1", "d2", "s_rel", "b2_n"}`` (``d2`` / ``s_rel`` None when
    not re-run). ``gross_reason`` = a mismatch already known gross (the
    finite pattern, before any confirm). Pure; JSON-safe."""
    wins = []
    rep = conf = 0
    gross = bool(gross_reason)
    for f in flags:
        w = {"i": int(f["i"]), "kind": str(f.get("kind") or "audit"),
             "phase": str(f.get("phase") or "main"), "d1": num(f.get("d1")),
             "d2": num(f.get("d2")), "s_rel": num(f.get("s_rel")),
             "b2_n": None if f.get("b2_n") is None else int(f["b2_n"])}
        tested = w["d2"] is not None or w["s_rel"] is not None
        w["confirmed"] = tested
        w["reproduced"] = tested and (_big(w["d2"], tol) or _big(w["s_rel"], tol))
        w["gross"] = bool(w["reproduced"] and (_big(w["d2"], gross_tol)
                                               or _big(w["s_rel"], gross_tol)))
        conf += int(tested)
        rep += int(w["reproduced"])
        gross = gross or w["gross"]
        wins.append(w)
    est = float(rep)
    if conf and len(wins) > conf:          # windows past the confirm cap, at the same rate
        est += (len(wins) - conf) * rep / conf
    lim = threshold(audit_n, max_fraction, min_windows)
    if gross:
        verdict = GROSS
    elif est >= lim:
        verdict = SYSTEMATIC
    elif wins:
        verdict = FLIP
    else:
        verdict = CLEAN
    return {"schema": SCHEMA, "verdict": verdict, "audit_n": int(audit_n),
            "flagged": len(wins), "confirmed": conf, "reproduced": rep,
            "reproduced_est": round(est, 3), "threshold": lim, "tol": float(tol),
            "gross_tol": float(gross_tol), "max_fraction": float(max_fraction),
            "min_windows": int(min_windows),
            **({"gross_reason": str(gross_reason)[:200]} if gross_reason else {}),
            "windows": wins}


def coupled(rec: Mapping | None) -> bool:
    return isinstance(rec, Mapping) and rec.get("verdict") in COUPLED


def detail(rec: Mapping) -> str:
    """One line for the fault's ``detail`` (the numbers, never a window)."""
    ws = [w for w in rec.get("windows") or () if w.get("reproduced")] or list(
        rec.get("windows") or ())
    top = max((float(w["d2"]) if isinstance(w.get("d2"), (int, float)) else
               (math.inf if w.get("d2") == "inf" else 0.0) for w in ws), default=0.0)
    return (f"{rec.get('verdict')}: {rec.get('reproduced')}/{rec.get('flagged')} flagged "
            f"windows reproduced on a different batch (systematic at {rec.get('threshold')} "
            f"of {rec.get('audit_n')} audited), max d2 {top:.3g} vs gross "
            f"{rec.get('gross_tol')}"
            + (f"; {rec['gross_reason']}" if rec.get("gross_reason") else ""))


def soft_king_fault(king: Mapping | None) -> bool:
    """A sitting king's reply is a SOFT strike: ``batch_coupled`` that is
    ``systematic``, not ``gross``. A reply without a coupling record (or any
    other fault code) keeps the hard rule."""
    if not isinstance(king, Mapping) or king.get("ok"):
        return False
    rec = king.get("coupling")
    return (str(king.get("code") or "") == CODE and isinstance(rec, Mapping)
            and rec.get("verdict") == SYSTEMATIC)


def with_window_ids(rec: Mapping | None, ordered: Sequence) -> dict | None:
    """The record with each flagged window's half and box-side window id
    (the pod only ever sees opaque ids). None for no / a clean record."""
    if not isinstance(rec, Mapping) or rec.get("verdict") in (None, CLEAN):
        return None
    out = dict(rec)
    ws = []
    for w in rec.get("windows") or ():
        w = dict(w)
        i = int(w["i"])
        if 0 <= i < len(ordered):
            half, win = ordered[i]
            w["half"] = str(half)
            w["window_id"] = str((win or {}).get("window_id") or "") if isinstance(
                win, Mapping) else ""
        ws.append(w)
    out["windows"] = ws
    return out
