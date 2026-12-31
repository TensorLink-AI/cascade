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
