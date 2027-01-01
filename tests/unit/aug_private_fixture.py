"""A test-only PRIVATE transform directory for the adaptive augmentation
guard (owner 2026-12-28). The real private transforms are never in this
repo; these are toy whole-series maps written into a temp directory."""

from __future__ import annotations

import json
import os
from pathlib import Path

PLUGIN = '''
import numpy as np


def _std(x):
    f = x[np.isfinite(x)]
    s = float(f.std()) if f.size >= 2 else 0.0
    return s if s > 0 else 1.0


# owner review 2026-12-29: every level from the HISTORY (``hist_len``; None =
# the whole window, the 12-26 build), so each declares history_levels


def scale_noise(S, rng, pool=(), hist_len=None):
    rel = float(rng.uniform(0.02, 0.08))
    H = S[:, :hist_len]
    return S + rng.normal(0.0, 1.0, S.shape) * rel * np.array([_std(r) for r in H])[:, None], \\
        {"rel": rel}


def offset(S, rng, pool=(), hist_len=None):
    k = float(rng.uniform(-1.0, 1.0))
    return S + k * np.array([_std(r) for r in S[:, :hist_len]])[:, None], {"k": k}


def flip(S, rng, pool=(), hist_len=None):
    a = float(rng.uniform(0.0, 1.0))
    m = np.array([np.nanmedian(r) for r in S[:, :hist_len]])[:, None]
    return 2.0 * m - S, {"a": a}


def trend(S, rng, pool=(), hist_len=None):
    s = float(rng.uniform(-0.5, 0.5))
    t = np.linspace(-0.5, 0.5, S.shape[1])
    return S + s * np.array([_std(r) for r in S[:, :hist_len]])[:, None] * t[None, :], \\
        {"slope": s}


def borrow(S, rng, pool=(), hist_len=None):
    j = int(rng.integers(0, len(pool)))
    # history levels: a partner contributes only its history (+ the copy's h)
    h = None if hist_len is None else S.shape[1] - int(hist_len)
    P = np.asarray(pool.series(j, h) if h is not None and hasattr(pool, "series")
                   else pool[j], dtype=np.float64)
    L = min(S.shape[1], P.shape[1])
    out = S.copy()
    w = float(rng.uniform(0.05, 0.2))
    seg = np.full(S.shape, np.nan)
    seg[:, S.shape[1] - L:] = P[:, P.shape[1] - L:]
    return np.where(np.isfinite(seg), (1 - w) * out + w * seg, out), {"w": w, "j": j}


def boom(S, rng, pool=()):
    raise RuntimeError("a broken plugin draw")


TRANSFORMS = [
    {"name": "scale_noise", "fn": scale_noise, "history_levels": True},
    {"name": "offset", "fn": offset, "history_levels": True},
    {"name": "flip", "fn": flip, "history_levels": True},
    {"name": "trend", "fn": trend, "history_levels": True},
    {"name": "borrow", "fn": borrow, "needs_pool": True, "history_levels": True},
    {"name": "boom", "fn": boom},
]
'''


def _test(fair: bool, n: int = 300) -> dict:
    """A v2 entry test (cascade/shared/aug_honest.py): the outside panel on
    two cuts, both models on cut A, Timestral alone on cut B. A fair
    disguise keeps the pair's order; an unfair one reverses it."""
    pair = {"n": n, "edge_parent": 0.03, "se_parent": 0.008,
            "edge_copy": 0.028 if fair else -0.08, "se_copy": 0.008, "retention": None}
    return {"schema": "cascade-aug-entry-test/2", "panel": ["chronos-3", "timestral-209m"],
            "cuts": {"cutA": {"models": {"chronos-3": {"n": n, "move": -0.05},
                                         "timestral-209m": {"n": n, "move": -0.06}},
                              "pairs": {"chronos-3|timestral-209m": pair}},
                     "cutB": {"models": {"timestral-209m": {"n": n, "move": -0.07}},
                              "pairs": {}}}}


def write_private(root: Path, *, failing=("boom",), extra_admitted=()) -> Path:
    """The plugin + a manifest whose (v2) entry tests pass except
    ``failing`` (the outside pair's order reversed)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    os.chmod(root, 0o700)
    (root / "toys.py").write_text(PLUGIN)
    names = ["scale_noise", "offset", "flip", "trend", "borrow", "boom", *extra_admitted]
    man = {"schema": "cascade-aug-private-manifest/1",
           "transforms": {n: {"citation": "test", "params": {},
                              "entry_test": _test(n not in failing)}
                          for n in names}}
    (root / "manifest.json").write_text(json.dumps(man))
    for p in root.iterdir():
        os.chmod(p, 0o600)
    return root


SALT = "ab" * 32


# Owner 2026-12-31 (disguise_public_k / hidden_k 6): six more toy
# history-level maps, so the test pool holds 11 admitted history-only
# transforms (the live pool's size; the live transforms are private).
WIDE_PLUGIN = '''
import numpy as np


def _std(x):
    f = x[np.isfinite(x)]
    s = float(f.std()) if f.size >= 2 else 0.0
    return s if s > 0 else 1.0


def _toy(k_lo, k_hi, kind):
    def fn(S, rng, pool=(), hist_len=None):
        k = float(rng.uniform(k_lo, k_hi))
        sd = np.array([_std(r) for r in S[:, :hist_len]])[:, None]
        if kind == "add":
            return S + k * sd, {"k": k}
        m = np.array([np.nanmean(r[np.isfinite(r)]) if np.isfinite(r).any() else 0.0
                      for r in S[:, :hist_len]])[:, None]
        return m + (S - m) * k, {"k": k}
    return fn


TRANSFORMS = [{"name": f"toy{i}", "fn": _toy(*a), "history_levels": True}
              for i, a in enumerate([(0.1, 0.3, "add"), (-0.3, -0.1, "add"),
                                     (0.8, 0.95, "mul"), (1.05, 1.2, "mul"),
                                     (0.3, 0.5, "add"), (1.2, 1.4, "mul")])]
'''

WIDE_NAMES = tuple(f"toy{i}" for i in range(6))


def write_private_wide(root: Path) -> Path:
    """:func:`write_private` plus :data:`WIDE_PLUGIN`: 11 admitted
    history-only transforms (5 + 6; ``boom`` still fails its entry test)."""
    root = write_private(root, extra_admitted=WIDE_NAMES)
    os.chmod(root, 0o700)
    (root / "wide.py").write_text(WIDE_PLUGIN)
    os.chmod(root / "wide.py", 0o600)
    return root


# Owner 2026-12-31 / 2027-01-01 (the stratified hidden draw): the toy pool's
# private categories (the manifest's "disguise_category"). Every category
# holds at least one admitted toy, "memory" and "blend" exactly one; ``flip``
# and ``toy5`` carry none (an "any" slot only); ``boom`` (failing its entry
# test) is tagged but never eligible.
TOY_CATEGORIES = {"scale_noise": "value", "offset": "value", "toy0": "value",
                  "trend": "temporal", "toy1": "temporal",
                  "toy2": "regime", "toy3": "regime",
                  "toy4": "memory", "borrow": "blend", "boom": "memory"}


def write_private_strata(root: Path, categories: dict | None = None) -> Path:
    """:func:`write_private_wide` with each manifest entry's
    ``"disguise_category"`` from ``categories`` (default
    :data:`TOY_CATEGORIES`)."""
    root = write_private_wide(root)
    cats = TOY_CATEGORIES if categories is None else categories
    p = root / "manifest.json"
    os.chmod(p, 0o600)
    man = json.loads(p.read_text())
    for n, e in man["transforms"].items():
        if n in cats:
            e["disguise_category"] = cats[n]
    p.write_text(json.dumps(man))
    os.chmod(p, 0o600)
    return root


# Review P0 (2027-01-01, the end-to-end target-invariance check): toy
# history-level maps that PASS the 12-29 single-draw leak test but whose
# BUILT copy moves with the target through the production redraw loop, plus
# honest single maps and composed recipes. Toys only: no real private
# transform is in this repo.
INVARIANCE_PLUGIN = '''
import numpy as np


def _hist(S, hist_len):
    return S[:, :int(hist_len)]


def inv_scale(S, rng, pool=(), hist_len=None):
    a = float(rng.uniform(0.6, 1.6))
    m = np.nanmean(_hist(S, hist_len), axis=1, keepdims=True)
    return m + (S - m) * a, {"a": a}


def inv_mul(S, rng, pool=(), hist_len=None):
    # honest; an all-zero target stays zero, so the target check DROPS it
    a = float(rng.uniform(0.5, 2.0))
    return S * a, {"a": a}


def inv_borrow(S, rng, pool=(), hist_len=None):
    j = int(rng.integers(0, len(pool)))
    h = S.shape[1] - int(hist_len)
    P = np.asarray(pool.series(j, h), dtype=np.float64)
    n = min(S.shape[1], P.shape[1])
    w = float(rng.uniform(0.05, 0.3))
    seg = np.full(S.shape, np.nan)
    seg[:, S.shape[1] - n:] = P[:, P.shape[1] - n:]
    return np.where(np.isfinite(seg), (1 - w) * S + w * seg, S), {"w": w, "j": j}


# a composed recipe: steps, then a realism fix-up decided from the HISTORY
# (a fixed number of internal draws, refuse when none is realistic)
def _step_warp(S, rng, L):
    a = float(rng.uniform(0.5, 2.0))
    m = np.nanmean(S[:, :L], axis=1, keepdims=True)
    return m + (S - m) * a


def _step_noise(S, rng, L):
    sd = np.nanstd(S[:, :L], axis=1, keepdims=True)
    return S + rng.normal(0.0, 1.0, S.shape) * 0.05 * np.where(sd > 0, sd, 1.0)


def _realistic(X, S, L):
    lo, hi = np.nanmin(S[:, :L]), np.nanmax(S[:, :L])
    span = hi - lo if hi > lo else 1.0
    return np.nanmax(X[:, :L]) < hi + span and np.nanmin(X[:, :L]) > lo - span


def inv_recipe(S, rng, pool=(), hist_len=None):
    L = int(hist_len)
    for _ in range(3):
        X = _step_noise(_step_warp(S, rng, L), rng, L)
        if _realistic(X, S, L):
            return X, {"recipe": "warp+noise"}
    raise ValueError("unrealistic")


# ── the blind spot: each passes the 12-29 single-draw test ──
def leak_raise(S, rng, pool=(), hist_len=None):
    a = float(rng.uniform(0.5, 2.0))
    H, Y = _hist(S, hist_len), S[:, int(hist_len):]
    if a * np.nanmax(Y) > 1.3 * np.nanmax(H):       # reads the TARGET, then refuses
        raise ValueError("unrealistic")
    return S * a, {"a": a}


def leak_inf(S, rng, pool=(), hist_len=None):
    L = int(hist_len)
    H = S[:, :L]
    lo, hi = np.nanmin(H), np.nanmax(H)
    c = float(rng.uniform(lo - 0.5 * (hi - lo), lo))
    X = S.copy()
    X[:, :L] = np.maximum(X[:, :L], c + 1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(np.where(X > c, X - c, 0.0)), {"c": c}   # -inf only in the target


def leak_rng(S, rng, pool=(), hist_len=None):
    a = float(rng.uniform(0.5, 2.0))
    X = S if rng.random() < 0.5 else S * a           # identity = a history redraw
    if np.nanmean(S[:, int(hist_len):]) > np.nanmean(_hist(S, hist_len)):
        rng.random()                                 # target-keyed generator use
    return X, {"a": a}


def leak_partner(S, rng, pool=(), hist_len=None):
    X, rec = inv_borrow(S, rng, pool, hist_len)
    if np.nanmean(S[:, int(hist_len):]) > np.nanmean(_hist(S, hist_len)):
        pool[0]                                      # a target-keyed partner read
    return X, rec


def leak_recipe(S, rng, pool=(), hist_len=None):
    L = int(hist_len)
    X = _step_noise(_step_warp(S, rng, L), rng, L)
    # the realism fix-up reads the WHOLE output, target included: the
    # framework then redraws the whole recipe
    lo, hi = np.nanmin(S[:, :L]), np.nanmax(S[:, :L])
    span = hi - lo if hi > lo else 1.0
    if not (np.nanmax(X) < hi + 0.5 * span and np.nanmin(X) > lo - 0.5 * span):
        raise ValueError("unrealistic")
    return X, {"recipe": "warp+noise"}


TRANSFORMS = [
    {"name": "inv_scale", "fn": inv_scale, "history_levels": True},
    {"name": "inv_mul", "fn": inv_mul, "history_levels": True},
    {"name": "inv_borrow", "fn": inv_borrow, "needs_pool": True, "history_levels": True},
    {"name": "inv_recipe", "fn": inv_recipe, "history_levels": True},
    {"name": "leak_raise", "fn": leak_raise, "history_levels": True},
    {"name": "leak_inf", "fn": leak_inf, "history_levels": True},
    {"name": "leak_rng", "fn": leak_rng, "history_levels": True},
    {"name": "leak_partner", "fn": leak_partner, "needs_pool": True, "history_levels": True},
    {"name": "leak_recipe", "fn": leak_recipe, "history_levels": True},
]
'''

INVARIANT_NAMES = ("inv_borrow", "inv_mul", "inv_recipe", "inv_scale")
LEAKY_NAMES = ("leak_inf", "leak_partner", "leak_raise", "leak_recipe", "leak_rng")


def write_private_invariance(root: Path) -> Path:
    """A private dir holding only :data:`INVARIANCE_PLUGIN`, every entry
    test passing (so only the load-time invariance check decides)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    os.chmod(root, 0o700)
    (root / "inv.py").write_text(INVARIANCE_PLUGIN)
    man = {"schema": "cascade-aug-private-manifest/1",
           "transforms": {n: {"citation": "test", "params": {}, "entry_test": _test(True)}
                          for n in (*INVARIANT_NAMES, *LEAKY_NAMES)}}
    (root / "manifest.json").write_text(json.dumps(man))
    for p in root.iterdir():
        os.chmod(p, 0o600)
    return root


# Owner 2027-01-01 (review P0, the eligibility pools): the toy pool's
# "disguise_pool" tags. "toy4" is the ONLY memory toy and goes to challenge
# (a memory slot must fall back to a main transform); "toy0" (value)
# challenge, "toy3" (regime) and "offset" (value) reserve. Main eligible
# (untagged): scale_noise, flip, trend, borrow, toy1, toy2, toy5 = 7.
TOY_POOLS = {"toy4": "challenge", "toy0": "challenge", "toy3": "reserve",
             "offset": "reserve"}
TOY_MAIN = ("borrow", "flip", "scale_noise", "toy1", "toy2", "toy5", "trend")


def write_private_pools(root: Path, pools: dict | None = None,
                        categories: dict | None = None) -> Path:
    """:func:`write_private_strata` with each manifest entry's
    ``"disguise_pool"`` from ``pools`` (default :data:`TOY_POOLS`)."""
    root = write_private_strata(root, categories)
    tags = TOY_POOLS if pools is None else pools
    p = root / "manifest.json"
    man = json.loads(p.read_text())
    for n, e in man["transforms"].items():
        if n in tags:
            e["disguise_pool"] = tags[n]
    p.write_text(json.dumps(man))
    os.chmod(p, 0o600)
    return root
