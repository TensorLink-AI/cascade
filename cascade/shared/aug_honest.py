"""The adaptive augmentation guard's HONEST PANEL statistics and admission
rule (owner 2026-12-28 21:40 UTC, "Ok to all"; ~23:10 UTC: the panel is a
configurable list of pinned OUTSIDE foundation models, :mod:`.aug_panel`).
Numpy only.

The honest panel is outside models only: models nobody on the subnet
trained, so no miner can have tuned them to our windows. Our kings and the
house are NEVER honest references (the 12-28 report-only test: king d71f
dropped below both outside models on 10 disguises, and the house's mean CRPS
is ruled by one window, rmisc ResidentialPower/160 h736 at CRPS 62 = 35% of
its mean). Default panel: Chronos-3 (the ``[lane_b_arch.base_model]`` pin,
lane B judge image) and Timestral-209M (the :mod:`.retest_reference` pin,
lane D eval host); Toto2 and others join through the ``aug_honest_panel``
knob once their pins and scores are validated.

Every statistic here is the guard's own edge statistic: per-window clamped
log-ratios of the lane D per-window score ``s = sqrt(crps * mase)``, clamped
to ``+- log 2`` (:func:`cascade.eval.bootstrap.clamped_log_ratios`, floor
0.5), aggregated by their mean (one window moves the mean by at most
``log 2 / n``) and reported on the gain scale ``1 - exp(-mean)``. Never a
mean CRPS.

* :func:`robust_move`: one model's move from the parents to their copies
  (``< 0``: the copies are harder for it). It measures DIFFICULTY, not
  fairness: the structure-breaking disguises move both default panel models
  by 13-23% and are exactly the ones that catch a memoriser;
* :func:`pair_edge`: one panel model's edge over another on the same
  windows, on the parents and on the copies;
* :func:`entry_verdict`: the admission rule (below);
* :func:`honest_edge`: a panel model's edge over the lane's fixed RULER
  (lane D: the house; lane B: the pinned reference) on the copies vs on the
  parents (its retention). The ruler is a pinned yardstick, never a panel
  member; the broken monitor (:mod:`.aug_lifecycle`) fires on it.

ADMISSION (:func:`entry_verdict`). A disguise is fair when the outside
models keep their per-window clamped edge relationship. The rule holds for
EVERY panel model that has scores (models of the configured panel only;
any other score file never counts):

1. on every cut, for every PAIR of panel models scored there, the pair's
   edge moves by at most ``edge_move`` (``|edge_copy - edge_parent|``, gain
   scale), and the order is not reversed: when one model beats the other on
   the parents beyond ``ORDER_Z`` standard errors, it is not worse than
   ``ORDER_Z`` SE on the copies (a disguise that ties two models is hard for
   both, not unfair; two of the 12-28 structure-breakers tie the default
   pair);
2. every panel model's own robust move agrees across the cuts it was
   scored on within ``stability`` (max - min): the disguise behaves the
   same on different data;
3. at least ``min_cuts`` different public cuts carry a panel model, at least
   ``min_full_cuts`` of them two or more (so a pair check ran), and a panel
   model counts on a cut only with ``min_copies`` copies.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .aug_panel import (
    BUILTIN,
    CHRONOS_3,
    DEFAULT_PANEL,
    TIMESTRAL,
    HonestModel,
    panel_id,
    panel_of_id,
    resolve,
    stems,
)

ENTRY_SCHEMA = "cascade-aug-entry-test/2"
FLOOR = 0.5                     # the clamp: +- log(1 / FLOOR) = +- log 2
ORDER_Z = 2.0                   # the order is lost when the pair edge is this many SE below 0
LOG_CRPS_FLOOR = 1e-12
LOG_MASE_FLOOR = 1e-9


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


def _se(x: np.ndarray) -> float | None:
    return float(x.std(ddof=1) / math.sqrt(x.size)) if x.size >= 2 else None


def robust_move(parent_c, parent_m, copy_c, copy_m, floor: float = FLOOR) -> float | None:
    """One model's move parents -> copies: the gain of the clamped per-window
    log-ratios of its copy score against its own parent score (``< 0``: the
    copies are harder). Paired, same order."""
    return gain(clamped(parent_c, parent_m, copy_c, copy_m, floor))


def pair_edge(better: Mapping[str, Sequence[float]], worse: Mapping[str, Sequence[float]],
              floor: float = FLOOR) -> dict:
    """The ``better`` side's edge over ``worse`` on the same windows. Each
    side: ``{"pc", "pm", "cc", "cm"}`` (parent / copy CRPS / MASE, paired,
    same order). ``{"n", "edge_parent", "se_parent", "edge_copy", "se_copy",
    "retention"}``; ``se_*``: the standard error of the mean log-ratio
    (``std / sqrt(n)``, about the gain scale's at these sizes)."""
    xp = clamped(worse["pc"], worse["pm"], better["pc"], better["pm"], floor)
    xc = clamped(worse["cc"], worse["cm"], better["cc"], better["cm"], floor)
    mp = float(xp.mean()) if xp.size else 0.0
    return {"n": int(xc.size), "edge_parent": gain(xp), "se_parent": _se(xp),
            "edge_copy": gain(xc), "se_copy": _se(xc),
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
    """The admission thresholds and panel (``[lane_d]`` / ``[lane_b_arch]``
    ``aug_entry_*``, ``aug_honest_panel``). Calibrated 2026-12-28 on the
    stored 12-28 scores (cut 36b222d9: Chronos-3 + Timestral, cut 99dd07ce:
    Timestral): the pair's edge moved at most 0.036 on any disguise and a
    model's robust move agreed across the two cuts within 0.070."""

    edge_move: float = 0.05
    stability: float = 0.10
    min_cuts: int = 2
    min_full_cuts: int = 1
    min_copies: int = 50
    panel: tuple = tuple(m.name for m in DEFAULT_PANEL)

    @classmethod
    def of(cls, cfg) -> EntryRule:
        return cls(edge_move=float(cfg.aug_entry_edge_move),
                   stability=float(cfg.aug_entry_stability),
                   min_cuts=int(cfg.aug_entry_min_cuts),
                   min_full_cuts=int(cfg.aug_entry_min_full_cuts),
                   panel=tuple(m.name for m in resolve(getattr(cfg, "aug_honest_panel", None))))


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _pair_problems(cut: str, key: str, p: Mapping, rule: EntryRule) -> list[str]:
    ep, ec = _num(p.get("edge_parent")), _num(p.get("edge_copy"))
    if ep is None or ec is None:
        return [f"{cut}: {key}: no pair edge recorded"]
    out = []
    if abs(ec - ep) > float(rule.edge_move):
        out.append(f"{cut}: {key}: pair edge moved {ec - ep:+.4f} (|.| > {rule.edge_move})")
    sp, sc = _num(p.get("se_parent")) or 0.0, _num(p.get("se_copy")) or 0.0
    if ep - ORDER_Z * sp > 0.0 and not ec + ORDER_Z * sc > 0.0:
        out.append(f"{cut}: {key}: order lost (edge {ep:+.4f} on parents, {ec:+.4f} se "
                   f"{sc:.4f} on copies)")
    if ep + ORDER_Z * sp < 0.0 and not ec - ORDER_Z * sc < 0.0:
        out.append(f"{cut}: {key}: order lost (edge {ep:+.4f} on parents, {ec:+.4f} se "
                   f"{sc:.4f} on copies)")
    return out


def entry_verdict(test: Mapping | None, rule: EntryRule) -> dict:
    """The admission rule (module docstring) on one transform's recorded
    entry test (:data:`ENTRY_SCHEMA`: ``{"cuts": {cut: {"models": {name:
    {"n", "move"}}, "pairs": {"a|b": pair edge of a over b}}}}``), counting
    only the models of ``rule.panel``. ``{"pass", "why": [reasons it fails],
    "cuts", "full_cuts", "models": [panel models that counted], "spread":
    {model: max-min move}}``. Anything else (a v1 mean-CRPS test) fails."""
    why: list[str] = []
    empty = {"pass": False, "why": [f"no {ENTRY_SCHEMA} entry test"], "cuts": 0,
             "full_cuts": 0, "models": [], "spread": {}}
    if not isinstance(test, Mapping) or test.get("schema") != ENTRY_SCHEMA \
            or not isinstance(test.get("cuts"), Mapping):
        return empty
    panel = set(rule.panel)
    moves: dict[str, list[float]] = {}
    cuts = full = 0
    for cut, c in sorted(test["cuts"].items()):
        ms = (c or {}).get("models") if isinstance(c, Mapping) else None
        if not isinstance(ms, Mapping):
            continue
        here = []
        for n in sorted(panel & set(ms)):
            r = ms[n]
            mv = _num(r.get("move")) if isinstance(r, Mapping) else None
            k = int(_num(r.get("n")) or 0) if isinstance(r, Mapping) else 0
            if mv is None or k < int(rule.min_copies):
                why.append(f"{cut}: {n} short ({k} < {rule.min_copies} copies) or unscored")
                continue
            moves.setdefault(n, []).append(mv)
            here.append(n)
        if not here:
            continue
        cuts += 1
        if len(here) < 2:
            continue
        full += 1
        pairs = c.get("pairs") if isinstance(c.get("pairs"), Mapping) else {}
        for a, b in itertools.combinations(sorted(here), 2):
            p = pairs.get(f"{a}|{b}")
            if not isinstance(p, Mapping):
                why.append(f"{cut}: {a}|{b}: both scored but no pair edge recorded")
                continue
            why += _pair_problems(cut, f"{a}|{b}", p, rule)
    spread = {n: (max(v) - min(v)) for n, v in moves.items() if len(v) >= 2}
    for n, s in sorted(spread.items()):
        if s > float(rule.stability):
            why.append(f"{n}: robust move differs by {s:.4f} across cuts (> {rule.stability})")
    if cuts < int(rule.min_cuts):
        why.append(f"{cuts} cut(s) with a panel model < {rule.min_cuts}")
    if full < int(rule.min_full_cuts):
        why.append(f"{full} cut(s) with two or more panel models < {rule.min_full_cuts}")
    return {"pass": not why, "why": why, "cuts": cuts, "full_cuts": full,
            "models": sorted(moves), "spread": {n: round(s, 6) for n, s in spread.items()}}


def cut_record(per_model: Mapping[str, Mapping[str, Sequence[float]]],
               floor: float = FLOOR) -> dict:
    """One cut's entry-test record from panel models' paired scores
    ``{name: {"pc", "pm", "cc", "cm"}}`` (same windows, same order across
    models): each model's ``n`` and robust ``move``, and every pair's edge
    (``"a|b"``, names sorted: ``a``'s edge over ``b``)."""
    names = sorted(per_model)
    out: dict = {"models": {}, "pairs": {}}
    for n in names:
        s = per_model[n]
        out["models"][n] = {"n": int(len(s["cc"])),
                            "move": robust_move(s["pc"], s["pm"], s["cc"], s["cm"], floor)}
    for a, b in itertools.combinations(names, 2):
        out["pairs"][f"{a}|{b}"] = pair_edge(per_model[a], per_model[b], floor)
    return out


__all__ = ["BUILTIN", "CHRONOS_3", "DEFAULT_PANEL", "ENTRY_SCHEMA", "FLOOR", "ORDER_Z",
           "TIMESTRAL", "EntryRule", "HonestModel", "clamped", "cut_record", "entry_verdict",
           "gain", "honest_edge", "pair_edge", "panel_id", "panel_of_id", "resolve",
           "robust_move", "stems"]
