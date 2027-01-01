"""Crown diagnostics of the disguised duel rule (owner 2027-01-01, code
review P0): SHADOW / RECORD ONLY, main validator only. Numpy only.

Nothing here decides anything: no verdict, gate, crown, weight, signed
report, row or receipt reads it. Both lanes write it into their UNSIGNED
disguise records (lane D's per-settlement record beside the state, lane B's
job record) and log one line per item.

* LEAVE-ONE-FAMILY-OUT (:data:`NEAR_POINTS`): for a verdict that passes or
  sits within one point (0.01 of the gain-scale LCB) of its bar, the
  combined LCB is recomputed with each disguise group (a public family, or
  one opaque hidden label ``h<seed>.<j>``) left out in turn, with the lane's
  own paired statistic and bootstrap and the live half KEPT, at a reduced
  :data:`DIAG_B` replicates (the box: 4 cores, a 512 MB per-step budget). A
  crown that rests on one group shows as a ``min_lcb`` below the bar.
* SETTLEMENT COVERAGE (:func:`coverage`): per copy group the usable
  (``valid``) and the kept (``retained``) copies, distinct parents, dataset
  clusters and horizon bands of the kept ones, and the share of usable copies
  the equalisation discarded (lane D trims every group to the smallest).

Group names are the public family names or the opaque hidden labels; no
private transform name, category or pool ever appears.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence

SCHEMA_LOFO = "cascade-disguise-lofo/1"
SCHEMA_COVERAGE = "cascade-disguise-coverage/1"
NEAR_POINTS = 0.01          # "within 1 point of the bar" (gain scale)
DIAG_B = 2000               # the diagnostics' bootstrap replicates (the verdicts keep theirs)


def near(lcb, bar: float, passed: bool = False) -> bool:
    """Whether a verdict gets the leave-one-family-out diagnostic: it
    passed, or its LCB is at least ``bar - NEAR_POINTS``."""
    if passed:
        return True
    try:
        x = float(lcb)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and x >= float(bar) - NEAR_POINTS


def lofo(groups: Sequence[str], lcb_without: Callable[[Sequence[str]], float], *,
         bar: float, base: Callable[[], float] | None = None) -> dict:
    """``{"schema", "B", "bar", "base_lcb", "base_point", "by_group",
    "by_group_point", "min_lcb", "min_group", "cleared_without_each",
    "seconds"}``: ``lcb_without(kept groups)`` (an LCB or ``(lcb, point)``) for
    each group left out in turn (``groups`` order); ``base()`` the LCB on
    every group at the same B (None: not computed). A group whose drop
    cannot be computed is ``None`` and makes ``cleared_without_each`` False.
    Never raises (an error is recorded as ``error``)."""
    t0 = time.monotonic()
    gs = [str(g) for g in groups]
    out: dict = {"schema": SCHEMA_LOFO, "B": DIAG_B, "bar": float(bar), "base_lcb": None,
                 "base_point": None, "by_group": {}, "by_group_point": {}, "min_lcb": None,
                 "min_group": None, "cleared_without_each": None}

    def split(v):
        # ``lcb_without`` / ``base`` return an LCB or ``(lcb, point)``
        return (_f(v[0]), _f(v[1])) if isinstance(v, tuple) else (_f(v), None)

    try:
        if base is not None:
            out["base_lcb"], out["base_point"] = split(base())
        if len(gs) < 2:
            out["error"] = "fewer than two groups"
        else:
            for g in gs:
                try:
                    out["by_group"][g], out["by_group_point"][g] = split(
                        lcb_without([h for h in gs if h != g]))
                except Exception as e:  # noqa: BLE001 — record only
                    out["by_group"][g] = out["by_group_point"][g] = None
                    out.setdefault("errors", {})[g] = f"{type(e).__name__}"
            vals = [(v, g) for g, v in out["by_group"].items() if v is not None]
            if vals:
                v, g = min(vals)
                out["min_lcb"], out["min_group"] = v, g
            out["cleared_without_each"] = bool(
                out["by_group"] and all(v is not None and v >= float(bar)
                                        for v in out["by_group"].values()))
    except Exception as e:  # noqa: BLE001 — record only
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    out["seconds"] = round(time.monotonic() - t0, 3)
    return out


def coverage(valid: Mapping[str, Sequence[Mapping]], retained: Mapping[str, Sequence[Mapping]],
             groups: Sequence[str], *, equalised: bool) -> dict:
    """The settlement's copy coverage per group (module docstring). Each
    copy is a mapping with ``parent``, ``cluster`` and ``band`` (``band``
    may be absent: ``"-"``). ``{"schema", "equalised", "groups": {g: {"valid",
    "retained", "parents", "clusters", "bands"}}, "usable", "retained",
    "discard_pct", "min_retained", "min_parents", "min_clusters"}``."""
    per: dict[str, dict] = {}
    for g in groups:
        v = list(valid.get(g) or ())
        r = list(retained.get(g) or ())
        bands: dict[str, int] = {}
        for c in r:
            b = str(c.get("band") or "-")
            bands[b] = bands.get(b, 0) + 1
        per[str(g)] = {"valid": len(v), "retained": len(r),
                       "parents": len({str(c.get("parent")) for c in r}),
                       "clusters": len({str(c.get("cluster")) for c in r}),
                       "bands": dict(sorted(bands.items()))}
    usable = sum(x["valid"] for x in per.values())
    kept = sum(x["retained"] for x in per.values())
    return {"schema": SCHEMA_COVERAGE, "equalised": bool(equalised), "groups": per,
            "usable": int(usable), "retained": int(kept),
            "discard_pct": round(100.0 * (usable - kept) / usable, 2) if usable else 0.0,
            "min_retained": min((x["retained"] for x in per.values()), default=0),
            "min_parents": min((x["parents"] for x in per.values()), default=0),
            "min_clusters": min((x["clusters"] for x in per.values()), default=0)}


def coverage_line(cov: Mapping) -> str:
    """The log line's fields (counts only)."""
    return (f"groups={len(cov.get('groups') or {})} usable={cov.get('usable')} "
            f"retained={cov.get('retained')} min_retained={cov.get('min_retained')} "
            f"discard_pct={cov.get('discard_pct')} min_parents={cov.get('min_parents')} "
            f"min_clusters={cov.get('min_clusters')} equalised={cov.get('equalised')}")


def lofo_line(rec: Mapping) -> str:
    return (f"base_lcb={_r(rec.get('base_lcb'))} min_lcb={_r(rec.get('min_lcb'))} "
            f"min_group={rec.get('min_group')} bar={rec.get('bar')} "
            f"cleared_without_each={rec.get('cleared_without_each')} B={rec.get('B')} "
            f"seconds={rec.get('seconds')}")


def _f(x):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _r(x):
    x = _f(x)
    return None if x is None else round(x, 5)


__all__ = ["DIAG_B", "NEAR_POINTS", "SCHEMA_COVERAGE", "SCHEMA_LOFO", "coverage",
           "coverage_line", "lofo", "lofo_line", "near"]
