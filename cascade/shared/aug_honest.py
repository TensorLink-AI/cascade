"""The adaptive augmentation guard's HONEST PANEL and its outlier-proof
statistics (owner 2026-12-28 21:40 UTC, "Ok to all"). Numpy only.

The honest panel is the OUTSIDE models only: models nobody on the subnet
trained, so no miner can have tuned them to our windows. Our kings and the
house are NEVER honest references (the 12-28 report-only test: king d71f
dropped below both outside models on 10 disguises, and the house's mean CRPS
is ruled by one window, rmisc ResidentialPower/160 h736 at CRPS 62 = 35% of
its mean):

* ``chronos-3``: ``amazon/chronos-3-large`` at the ``[lane_b_arch.base_model]``
  pin (deploy/laneb_arch.mainnet.toml). It needs torch >= 2.7, so it runs only
  in the lane B judge image: lane B's pod forecasts it on every job (the base
  model) and the entry test scores it there (an offline tool step);
* ``timestral-209m``: ``mistralai/Timestral-209M`` at the
  :mod:`.retest_reference` pin. It runs on the contract torch 2.4.1 through
  the ``[marketcast]`` extra, so the lane D eval host can score it.

Best first: on all 24 disguises of the 12-28 test Chronos-3 beat Timestral
on the parents and on the copies (:data:`ORDER`).

Every statistic here is the guard's own edge statistic: per-window clamped
log-ratios of the lane D per-window score ``s = sqrt(crps * mase)``, clamped
to ``+- log 2`` (:func:`cascade.eval.bootstrap.clamped_log_ratios`, floor
0.5), aggregated by their mean (one window moves the mean by at most
``log 2 / n``) and reported on the gain scale ``1 - exp(-mean)``. Never a
mean CRPS.

* :func:`robust_move`: one model's move from the parents to their copies
  (``< 0``: the copies are harder for it). It measures DIFFICULTY, not
  fairness: the structure-breaking disguises move both outside models by
  13-23% and are exactly the ones that catch a memoriser;
* :func:`pair_edge`: the better outside model's edge over the other on the
  same windows, on the parents and on the copies;
* :func:`entry_verdict`: the admission rule (below);
* :func:`honest_edge`: an outside model's edge over the lane's fixed RULER
  (lane D: the house; lane B: the pinned reference) on the copies vs on the
  parents (its retention). The ruler is a pinned yardstick, never a panel
  member; the broken monitor (:mod:`.aug_lifecycle`) fires on it.

ADMISSION (:func:`entry_verdict`). A disguise is fair when the outside
models keep their per-window clamped edge relationship:

1. on every cut where BOTH were scored, the pair's edge moves by at most
   ``edge_move`` (``|edge_copy - edge_parent|``, gain scale) and the order
   is not reversed (``edge_copy + ORDER_Z * se_copy > 0``: Chronos-3 is not
   significantly worse than Timestral on the copies; a disguise that ties
   the two, as two of the 12-28 structure-breaking ones do, is hard for
   both, not unfair);
2. every panel model's own robust move agrees across the cuts it was scored
   on within ``stability`` (max - min): the disguise behaves the same on
   different data;
3. at least ``min_cuts`` different public cuts carry a panel model, at least
   ``min_full_cuts`` of them both, and every panel model has at least
   ``min_copies`` copies on each cut it counts on.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .retest_reference import REFERENCES, TIMESTRAL_209M

ENTRY_SCHEMA = "cascade-aug-entry-test/2"
FLOOR = 0.5                     # the clamp: +- log(1 / FLOOR) = +- log 2
ORDER_Z = 2.0                   # the order is lost when the pair edge is this many SE below 0
LOG_CRPS_FLOOR = 1e-12
LOG_MASE_FLOOR = 1e-9

CHRONOS_3 = "chronos-3"
TIMESTRAL = TIMESTRAL_209M
ORDER = (CHRONOS_3, TIMESTRAL)          # best first (12-28 test: held on all 24)

PANEL: dict[str, dict] = {
    CHRONOS_3: {"repo": "amazon/chronos-3-large",
                "revision": "7145d9f8c5e26d06b13dd03a26cb3276e22be9f6",
                "files": {"config.json": {"sha256": "5fab5218412fe4c3bc729e439eac351f3d587a855c"
                                                    "d0f614411a0b990f59a818"},
                          "model.safetensors": {"sha256": "a99ca9fd8fa07d3ad629a41cd4b462db98b"
                                                          "a8142e3514820bb35621f3c1a580a"}},
                "runs_on": "lane_b_judge", "context": 4096,
                "source": "[lane_b_arch.base_model] (deploy/laneb_arch.mainnet.toml)"},
    TIMESTRAL: {**REFERENCES[TIMESTRAL_209M], "runs_on": "lane_d_eval_host", "context": 4096,
                "source": "cascade/shared/retest_reference.py"},
}
LANE_D_HOST_PANEL = tuple(n for n in ORDER if PANEL[n]["runs_on"] == "lane_d_eval_host")


def panel_id(name: str) -> str:
    """The digest-like key a panel model's rows are filed under
    (``honest:<name>@<revision[:12]>``); never a lane D digest (no 64-hex)."""
    if name not in PANEL:
        raise ValueError(f"not an honest panel model {name!r} (known {sorted(PANEL)})")
    return f"honest:{name}@{PANEL[name]['revision'][:12]}"


def panel_of_id(key) -> str | None:
    """The panel model a :func:`panel_id` key names, else None."""
    for n in PANEL:
        if key == panel_id(n):
            return n
    return None


# ── the statistics ──────────────────────────────────────────────────────────


def _logs(c, m) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    m = np.asarray(m, dtype=np.float64)
    return 0.5 * (np.log(np.maximum(c, LOG_CRPS_FLOOR)) + np.log(np.maximum(m, LOG_MASE_FLOOR)))


def clamped(bar_c, bar_m, chal_c, chal_m, floor: float = FLOOR) -> np.ndarray:
    """``log clamp(s_bar / s_chal, floor, 1/floor)`` per window (positive =
    the challenger is better): the guard's edge statistic, numpy only."""
    lim = math.log(1.0 / float(floor))
    return np.clip(_logs(bar_c, bar_m) - _logs(chal_c, chal_m), -lim, lim)


def gain(x) -> float | None:
    """The gain scale ``1 - exp(-mean x)``; None on no windows."""
    x = np.asarray(x, dtype=np.float64)
    return float(-math.expm1(-float(x.mean()))) if x.size else None


def robust_move(parent_c, parent_m, copy_c, copy_m, floor: float = FLOOR) -> float | None:
    """One model's move parents -> copies: the gain of the clamped per-window
    log-ratios of its copy score against its own parent score (``< 0``: the
    copies are harder). Paired, same order."""
    return gain(clamped(parent_c, parent_m, copy_c, copy_m, floor))


def pair_edge(better: Mapping[str, Sequence[float]], worse: Mapping[str, Sequence[float]],
              floor: float = FLOOR) -> dict:
    """The better model's edge over the worse on the same windows. Each
    side: ``{"pc", "pm", "cc", "cm"}`` (parent / copy CRPS / MASE, paired,
    same order). ``{"n", "edge_parent", "edge_copy", "se_copy",
    "retention"}``; ``se_copy``: the standard error of the copies' mean
    log-ratio (``std / sqrt(n)``, about the gain scale's at these sizes)."""
    xp = clamped(worse["pc"], worse["pm"], better["pc"], better["pm"], floor)
    xc = clamped(worse["cc"], worse["cm"], better["cc"], better["cm"], floor)
    mp = float(xp.mean()) if xp.size else 0.0
    se = float(xc.std(ddof=1) / math.sqrt(xc.size)) if xc.size >= 2 else None
    return {"n": int(xc.size), "edge_parent": gain(xp), "edge_copy": gain(xc), "se_copy": se,
            "retention": (float(xc.mean()) / mp) if mp > 0 else None}


def honest_edge(model: Mapping[str, Sequence[float]], ruler: Mapping[str, Sequence[float]],
                floor: float = FLOOR) -> dict:
    """A panel model's edge over the lane's fixed ruler on the parents and
    on the copies, and its retention (None unless it beats the ruler on the
    parents): :func:`pair_edge` with the panel model as the better side."""
    return pair_edge(model, ruler, floor)


# ── admission ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class EntryRule:
    """The admission thresholds (``[lane_d]`` / ``[lane_b_arch]``
    ``aug_entry_*``). Calibrated 2026-12-28 on the stored 12-28 scores (cut
    36b222d9: both models, cut 99dd07ce: Timestral): the pair's edge moved
    at most 0.036 on any disguise and every panel model's robust move agreed
    across the two cuts within 0.070."""

    edge_move: float = 0.05
    stability: float = 0.10
    min_cuts: int = 2
    min_full_cuts: int = 1
    min_copies: int = 50

    @classmethod
    def of(cls, cfg) -> EntryRule:
        return cls(edge_move=float(cfg.aug_entry_edge_move),
                   stability=float(cfg.aug_entry_stability),
                   min_cuts=int(cfg.aug_entry_min_cuts),
                   min_full_cuts=int(cfg.aug_entry_min_full_cuts))


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def entry_verdict(test: Mapping | None, rule: EntryRule) -> dict:
    """The admission rule (module docstring) on one transform's recorded
    entry test (:data:`ENTRY_SCHEMA`: ``{"cuts": {cut: {"models": {name:
    {"n", "move"}}, "pair": {"n", "edge_parent", "edge_copy"} | None}}}``).
    ``{"pass", "why": [reasons it fails], "cuts", "full_cuts", "spread":
    {model: max-min move}}``. Anything else (a v1 mean-CRPS test) fails."""
    why: list[str] = []
    if not isinstance(test, Mapping) or test.get("schema") != ENTRY_SCHEMA \
            or not isinstance(test.get("cuts"), Mapping):
        return {"pass": False, "why": [f"no {ENTRY_SCHEMA} entry test"], "cuts": 0,
                "full_cuts": 0, "spread": {}}
    moves: dict[str, list[float]] = {n: [] for n in ORDER}
    cuts = full = 0
    for cut, c in sorted(test["cuts"].items()):
        ms = (c or {}).get("models") if isinstance(c, Mapping) else None
        if not isinstance(ms, Mapping):
            continue
        here = []
        for n in ORDER:
            r = ms.get(n)
            if not isinstance(r, Mapping):
                continue
            mv, k = _num(r.get("move")), int(_num(r.get("n")) or 0)
            if mv is None or k < int(rule.min_copies):
                why.append(f"{cut}: {n} short ({k} < {rule.min_copies} copies) or unscored")
                continue
            moves[n].append(mv)
            here.append(n)
        if not here:
            continue
        cuts += 1
        if len(here) < len(ORDER):
            continue
        p = c.get("pair") if isinstance(c.get("pair"), Mapping) else None
        ep, ec = (_num(p.get("edge_parent")), _num(p.get("edge_copy"))) if p else (None, None)
        if ep is None or ec is None:
            why.append(f"{cut}: both models scored but no pair edge recorded")
            continue
        full += 1
        if abs(ec - ep) > float(rule.edge_move):
            why.append(f"{cut}: pair edge moved {ec - ep:+.4f} (|.| > {rule.edge_move})")
        se = _num(p.get("se_copy")) or 0.0
        if not ec + ORDER_Z * se > 0.0:
            why.append(f"{cut}: order lost ({ORDER[0]} vs {ORDER[1]} edge on copies "
                       f"{ec:+.4f}, se {se:.4f})")
    spread = {n: (max(v) - min(v)) for n, v in moves.items() if len(v) >= 2}
    for n, s in sorted(spread.items()):
        if s > float(rule.stability):
            why.append(f"{n}: robust move differs by {s:.4f} across cuts (> {rule.stability})")
    if cuts < int(rule.min_cuts):
        why.append(f"{cuts} cut(s) with a panel model < {rule.min_cuts}")
    if full < int(rule.min_full_cuts):
        why.append(f"{full} cut(s) with the full panel < {rule.min_full_cuts}")
    for n in ORDER:
        if not moves[n]:
            why.append(f"{n} never scored")
    return {"pass": not why, "why": why, "cuts": cuts, "full_cuts": full,
            "spread": {n: round(s, 6) for n, s in spread.items()}}


def cut_record(per_model: Mapping[str, Mapping[str, Sequence[float]]],
               floor: float = FLOOR) -> dict:
    """One cut's entry-test record from the panel models' paired scores
    ``{name: {"pc", "pm", "cc", "cm"}}`` (same windows, same order across
    models): each model's ``n`` and robust ``move``, and the pair's edge
    when both are present."""
    out: dict = {"models": {}, "pair": None}
    for n in ORDER:
        s = per_model.get(n)
        if s is None:
            continue
        out["models"][n] = {"n": int(len(s["cc"])),
                            "move": robust_move(s["pc"], s["pm"], s["cc"], s["cm"], floor)}
    if all(n in per_model for n in ORDER):
        out["pair"] = pair_edge(per_model[ORDER[0]], per_model[ORDER[1]], floor)
    return out


__all__ = ["CHRONOS_3", "ENTRY_SCHEMA", "FLOOR", "LANE_D_HOST_PANEL", "ORDER", "ORDER_Z", "PANEL",
           "TIMESTRAL", "EntryRule", "clamped", "cut_record", "entry_verdict", "gain",
           "honest_edge", "pair_edge", "panel_id", "panel_of_id", "robust_move"]
