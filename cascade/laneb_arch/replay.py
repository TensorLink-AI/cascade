"""G3: paired SE of the Track A statistic on recent lane D settlement windows
vs the 3 % margin (PLAN §3 pre-flight; box side, numpy only).

Input: one ``.npz`` per settlement with per-window live scores of a bar
(the lane D king of that settlement) and of challengers, on the same
windows::

    sources            (n,) str    the window's source (bootstrap cluster)
    bar_crps, bar_mase (n,) float
    <name>__crps, <name>__mase (n,) float   per challenger

(produced on a GPU pod from the settlement's own window draw; the CPU
export of an existing replay is enough, see the OPSLOG entry). For each
challenger and each window budget ``n`` (a seeded subsample without
replacement, up to the full set) it reports the point gain, the cluster
bootstrap SE and LCB of exactly the Track A statistic
(:func:`cascade.laneb_arch.stats.half_stat`), and the true gain an entry
needs to clear ``gain_margin`` with probability 50 % / 80 %:
``margin + z SE`` / ``margin + (z + 0.8416) SE`` with ``z`` the
studentised one-sided critical value the LCB used (``(gain - lcb) / SE``).

    python -P -m cascade.laneb_arch.replay --npz a.npz [b.npz ...] [--budgets 300,1000,2000]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

Z80 = 0.8416


def _bootstrap_se(x: np.ndarray, clusters: list, *, B: int, seed: int) -> float:
    from ..eval.bootstrap import cluster_codes, log_gain

    codes = cluster_codes(clusters, x.size)
    g = int(codes.max()) + 1
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, size=(B, g))
    cnt = np.bincount(codes, minlength=g).astype(np.float64)
    s = np.bincount(codes, weights=x, minlength=g)
    means = s[idx].sum(axis=1) / np.maximum(cnt[idx].sum(axis=1), 1.0)
    rel = np.array([log_gain(m) for m in means])
    return float(np.std(rel, ddof=1))


def analyse(data: dict, *, margin: float = 0.03, alpha: float = 0.05, B: int = 2000,
            floor: float = 0.5, budgets=(300, 1000, 2000, 5000), seed: int = 0) -> dict:
    """The G3 report for one settlement's scores (pure given ``data``)."""
    from ..eval.bootstrap import clamped_log_ratios
    from .stats import HalfScores, half_stat

    src = [str(s) for s in data["sources"]]
    n_all = len(src)
    names = sorted(k[: -len("__crps")] for k in data if k.endswith("__crps"))
    out = {"n_windows": n_all, "n_sources": len(set(src)), "margin": margin, "alpha": alpha,
           "challengers": {}}
    rng = np.random.default_rng(seed)
    for name in names:
        x_all = clamped_log_ratios(data["bar_crps"], data["bar_mase"], data[f"{name}__crps"],
                                   data[f"{name}__mase"], floor=floor)
        rows = []
        for n in sorted({min(int(b), n_all) for b in budgets}):
            pick = np.sort(rng.choice(n_all, size=n, replace=False)) if n < n_all \
                else np.arange(n_all)
            h = HalfScores(x_all[pick], [src[i] for i in pick], 0, 0)
            lcb, gain, nn, k = half_stat(h, alpha=alpha, B=B, seed=f"g3|{name}|{n}")
            se = _bootstrap_se(x_all[pick], [src[i] for i in pick], B=B, seed=seed + n)
            z = (gain - lcb) / se if se > 0 else float("nan")
            rows.append({"n": nn, "sources": k, "gain": gain, "lcb": lcb, "se": se, "z": z,
                         "gain_for_p50": margin + z * se,
                         "gain_for_p80": margin + (z + Z80) * se,
                         "clears": bool(lcb >= margin and gain > 0)})
        out["challengers"][name] = rows
    ses = [r["se"] for rows in out["challengers"].values() for r in rows if r["n"] == n_all]
    out["median_se_full"] = float(np.median(ses)) if ses else None
    return out


def load_npz(path: str | Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cascade.laneb_arch.replay")
    ap.add_argument("--npz", nargs="+", required=True)
    ap.add_argument("--margin", type=float, default=0.03)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--budgets", default="300,1000,2000,5000")
    args = ap.parse_args(argv)
    budgets = tuple(int(b) for b in args.budgets.split(","))
    report = {str(p): analyse(load_npz(p), margin=args.margin, alpha=args.alpha, B=args.B,
                              budgets=budgets) for p in args.npz}
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
