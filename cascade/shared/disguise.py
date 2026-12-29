"""The disguised public half and the one-time retro chain replay, the parts
lanes B and D share (owner 2026-12-28 ~23:40 UTC: "we need to get rid of the
overfitting kings"). Stdlib only.

THE RULE (both lanes, behind ``disguise_mode``; default ``off``):

* the PUBLIC half of a verdict is scored ONLY on disguised copies of public
  windows: the owner's 2026-12-26 families (:mod:`cascade.shared.aug_transforms`;
  default ``tsmix`` and ``tirex``, ``mvmix`` dropped by the owner 2026-12-29),
  one copy per family of EVERY scored public window (owner 2026-12-29;
  ``disguise_windows_per_family`` = :data:`ALL_WINDOWS`, a cap when > 0), every
  level from the window's history only, averaged per family, the challenger
  and its opponent paired on the same copy. The live half is unchanged;
* the LCB is the joint cluster bootstrap with every copy resampled with its
  parent's cluster; the halves are weighted by each lane's existing
  ``public_weight``;
* a crown needs ``LCB >= margin`` against the king (each lane's own margin
  and positivity rules);
* there is NO Timestral floor in the crown rule: a floor diagnostic against
  mistralai/Timestral-209M (:mod:`cascade.shared.retest_reference`) is only
  computed and recorded, so live floor data accumulates.

Modes: ``off`` (nothing runs), ``shadow`` (computed, logged and written
beside the state every settlement; nothing signed, ordered or paid
changes), ``enforce`` (the verdicts use the rule, and at the first enforce
settlement the retro replay below runs once).

THE RETRO CHAIN REPLAY (:func:`walk`). Each lane's crown chain is replayed
from its start under the rule: on FRESH disguised windows (the settlement's
own), with each crown's ORIGINAL signed live half; a challenger dethrones
only if it beats the then-surviving king. Where a pair never duelled live,
its live half is CHAINED (:func:`chained_means`): the challenger's original
live mean plus the signed live means along the actual chain from the
surviving king to the challenger's actual opponent (the approximation of
the 2026-12-28 crown replay, recorded as such on every step). The
surviving king becomes king; every king with no passing crown is removed
and its share burned. A king's own crash is a failed step; an
infrastructure problem leaves the replay incomplete (retried next
settlement).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

DISGUISE_MODES = ("off", "shadow", "enforce")
DISGUISE_FAMILIES = ("tsmix", "tirex", "mvmix")
# owner 2026-12-29: "mvmix dropped" (both lanes' default)
DEFAULT_FAMILIES = ("tsmix", "tirex")
# owner 2026-12-29: every scored public window is disguised (one copy per
# family); ``disguise_windows_per_family`` > 0 is a cap, this value = all
ALL_WINDOWS = 0
MAX_WINDOWS_PER_FAMILY = 100_000
FLOOR_REFERENCES = ("", "timestral-209m")

# a step's outcome (``judge`` callbacks return one of these as ``status``)
JUDGED = "judged"       # computed: ``wins`` says whether the crown stands
CRASH = "crash"         # the challenger's own fault: the crown fails
RETRY = "retry"         # infrastructure: the replay is incomplete, retried

COMPLETE, INCOMPLETE = "complete", "incomplete"
LIVE_EXACT, LIVE_CHAINED = "exact", "chained"


def check_mode(mode) -> str:
    if mode not in DISGUISE_MODES:
        raise ValueError(f"disguise_mode must be one of {list(DISGUISE_MODES)}; got {mode!r}")
    return str(mode)


def check_families(fams) -> tuple[str, ...]:
    fams = tuple(fams) if isinstance(fams, (list, tuple)) else fams
    if not isinstance(fams, tuple) or not fams or len(set(fams)) != len(fams) \
            or any(f not in DISGUISE_FAMILIES for f in fams):
        raise ValueError(f"disguise_families must be a non-empty subset of "
                         f"{list(DISGUISE_FAMILIES)} without repeats; got {fams!r}")
    return tuple(str(f) for f in fams)


def check_floor_reference(ref) -> str:
    if not isinstance(ref, str) or ref not in FLOOR_REFERENCES:
        raise ValueError(f"disguise_floor_reference must be one of {list(FLOOR_REFERENCES)}; "
                         f"got {ref!r}")
    return ref


def equal_family_ids(ids_by_family: Mapping[str, Sequence[str]], families: Sequence[str],
                     *, rank: Callable[[str], object], min_per_family: int
                     ) -> dict[str, list[str]] | None:
    """The copies a verdict uses: per family the first ``n`` copy ids in
    ``rank`` order, ``n`` = the smallest family's count (so the mean over
    the pooled copies IS the per-family average, the form a frozen checker
    that only pools re-derives exactly). ``None`` when a family has fewer
    than ``min_per_family`` copies."""
    counts = [len(set(ids_by_family.get(f) or ())) for f in families]
    n = min(counts) if counts else 0
    if n < int(min_per_family) or n <= 0:
        return None
    return {f: sorted(set(ids_by_family[f]), key=lambda i: (rank(i), i))[:n] for f in families}


# ── the retro chain replay ──────────────────────────────────────────────────


def chained_means(crowns: Sequence[Mapping], *, genesis: str,
                  live_mean: Callable[[Mapping], float],
                  direct: Callable[[str], float | None] | None = None) -> dict[str, float]:
    """``{digest: R}``: each king's live mean against ``genesis`` along the
    ACTUAL chain (``R(genesis) = 0``, ``R(challenger) = R(opponent) +
    live_mean(crown)``, a digest crowned twice keeps its latest crown).
    ``direct(digest)``: a signed live mean of that king against ``genesis``
    measured directly (lane B: a job against the reference), which wins over
    the chain when it exists."""
    last: dict[str, Mapping] = {}
    for c in crowns:
        last[str(c["challenger"])] = c
    out: dict[str, float] = {str(genesis): 0.0}

    def r(dg: str, depth: int = 0) -> float:
        if dg in out:
            return out[dg]
        if depth > len(last) + 1:
            raise ValueError(f"the crown chain loops at {dg[:16]}")
        got = direct(dg) if direct is not None else None
        if got is not None:
            out[dg] = float(got)
            return out[dg]
        c = last.get(dg)
        if c is None:
            raise KeyError(f"{dg[:16]} is neither the genesis nor a crowned king")
        out[dg] = r(str(c["opponent"]), depth + 1) + float(live_mean(c))
        return out[dg]

    for dg in list(last):
        r(dg)
    return out


def walk(crowns: Sequence[Mapping], *, genesis: str,
         judge: Callable[[Mapping, str], Mapping],
         vacates: Iterable[Mapping] = ()) -> dict:
    """Replay the crown chain (module docstring). ``crowns``: ``[{challenger,
    opponent, block, ...}]`` in chain order (``block`` = the crown block);
    ``judge(crown, king)`` judges the crown's challenger against the
    SURVIVING king ``king`` and returns ``{"status": JUDGED, "wins": bool,
    ...}``, ``{"status": CRASH, ...}`` (the challenger's own fault: a failed
    crown) or ``{"status": RETRY, "why": ...}`` (stop: incomplete).
    ``vacates``: ``[{block, digest, reason}]`` (lane B: a king vacated for a
    cause of its own); when the surviving king is vacated, the genesis bar
    returns from that block on (crowns at the same block come first).

    Returns ``{"state": COMPLETE | INCOMPLETE, "survivor", "steps",
    "passed": [...], "failed": [...], "why"?}``: ``passed`` are the digests
    with at least one standing crown, ``failed`` those with none (each
    once, chain order)."""
    items = [(int(c["block"]), 0, i, "crown", c) for i, c in enumerate(crowns)]
    items += [(int(v["block"]), 1, i, "vacate", v) for i, v in enumerate(vacates)]
    items.sort(key=lambda t: t[:3])
    survivor = str(genesis)
    steps: list[dict] = []
    stood: dict[str, bool] = {}
    for _b, _o, _i, kind, it in items:
        if kind == "vacate":
            if str(it["digest"]) == survivor and survivor != str(genesis):
                steps.append({"event": "vacate", "digest": survivor,
                              "reason": str(it.get("reason") or ""), "block": int(it["block"])})
                survivor = str(genesis)
            continue
        dg = str(it["challenger"])
        res = dict(judge(it, survivor))
        status = res.get("status")
        if status == RETRY:
            return {"state": INCOMPLETE, "survivor": None, "steps": steps,
                    "why": f"{dg[:16]} vs {survivor[:16]}: {res.get('why') or 'retry'}",
                    "passed": [], "failed": []}
        wins = bool(status == JUDGED and res.get("wins"))
        steps.append({"challenger": dg, "vs": survivor, "opponent": str(it["opponent"]),
                      "block": int(it["block"]), "status": str(status), "wins": wins,
                      **{k: v for k, v in res.items() if k not in ("status", "wins")}})
        stood[dg] = stood.get(dg, False) or wins
        if wins:
            survivor = dg
    order = []
    for c in crowns:
        d = str(c["challenger"])
        if d not in order:
            order.append(d)
    return {"state": COMPLETE, "survivor": survivor, "steps": steps,
            "passed": [d for d in order if stood.get(d)],
            "failed": [d for d in order if not stood.get(d)]}


__all__ = ["ALL_WINDOWS", "COMPLETE", "CRASH", "DEFAULT_FAMILIES", "DISGUISE_FAMILIES",
           "DISGUISE_MODES", "FLOOR_REFERENCES", "MAX_WINDOWS_PER_FAMILY",
           "INCOMPLETE", "JUDGED", "LIVE_CHAINED", "LIVE_EXACT", "RETRY", "chained_means",
           "check_families", "check_floor_reference", "check_mode", "equal_family_ids", "walk"]
