"""The adaptive augmentation guard's pool lifecycle, surprise checks and
adaptation monitor (owner 2026-12-28, "Build this": layers 2 and 3; fixes
owner 2026-12-28 21:40 UTC, "Ok to all"). Numpy only. Main validator only,
SHADOW only: nothing here is read by a verdict, a gate, a weight, a signed
report or a receipt.

State: one JSON file per lane beside that lane's state (``<state stem>
_aug_pool.json``, :func:`pool_path`), written atomically (tmp + fsync +
rename), never deleted. A transform moves through::

    reserve -> held_back -> main -> retired

THE BUDGET (:func:`sync`, first sync of ``A`` admitted transforms, salted
order ``HMAC(salt, assign:name)``): ``main`` gets at least ``main_min`` (the
settlement's draw size, so every draw is full), ``held_back`` up to
``heldback_size`` of what is left, ``reserve`` up to ``reserve_size`` of
what is left after that, and the rest goes to ``main``. Every size is
satisfiable by construction; a short held-back set or main is an alert
(``budget_short``), never a negative reserve. Later a newly admitted
transform enters ``reserve``.

* ``held_back``: NEVER sent live except as one king's one-time SURPRISE
  CHECK (:func:`plan`, :func:`mark_surprise`): when a new king has no check
  yet and the main draw is non-empty, the held-back transforms are copied
  too, the king's surprise is recorded as ``sent`` at once (so it is never
  sent to that king again, even when no score comes back), and the king's
  edge over the reference on the held-back copies vs on the main copies of
  the same settlement is the GAMING SCORE (:func:`surprise`). Every new king
  gets a check while the held-back set is non-empty;
* REFILL (:func:`refill`): a used held-back set goes to ``main`` and is
  refilled from ``reserve`` only when the reserve holds a full fresh set.
  Otherwise the used set is KEPT for the next king (it was never live, so it
  is still a surprise to a new king) and an alert (``reserve_short``) asks
  for more admitted transforms; it is never spent into main half-refilled;
* ``main``: the live pool. Each settlement draws ``k`` of them with settings
  from ``HMAC(salt, block hash)`` (:mod:`.aug_registry`). With ``main``
  empty NOTHING is drawn (``reason: main_empty`` is recorded); the held-back
  set is not sent in its place;
* ``retired``: flagged by the monitor (:func:`evaluate`) and never drawn
  again. A RESERVE transform replaces it (:func:`act`; never a held-back
  one, which would send a surprise live) and the owner gets an alert.

The monitor (every statistic is the guard's per-window clamped log-ratio,
``+- log 2``, never a mean CRPS; :mod:`.aug_honest`):

* LEARNED: over the last :data:`LEARNED_KINGS` kings the king's retention
  (its edge over the reference on the transform's copies / on the same
  parents) rose by at least ``learned_rise`` (never falling more than
  :data:`STEP_TOL` on the way) while those kings' live-data edge over the
  reference rose by less than :data:`LIVE_RISE_TOL`;
* BROKEN: an OUTSIDE honest panel model's (:data:`.aug_honest.PANEL`)
  robust edge over the lane's fixed ruler on the transform's copies fell
  below ``broken_retention`` of its edge on the same parents in
  ``broken_settlements`` consecutive observations (data drift, or a
  transform that now hurts good forecasters). Our kings and the house never
  feed it. A hard transform is not broken: the outside models keep 0.42-1.29
  of their edge on every 12-28 disguise.

A flagged PRIVATE transform is retired automatically. A flagged PUBLIC
family (``tsmix`` / ``tirex`` / ``mvmix``, the 12-26 baseline, chosen by the
``aug_families`` knob) is only reported: retiring it is a config change for
the owner. The thresholds are PROVISIONAL (shadow data sets them).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

from .aug_registry import PUBLIC, hmac_hex, salt_id, settlement_seed, transform_seed

POOL_SCHEMA = "cascade-aug-pool/2"     # /1 (#1150) was never deployed
STATUSES = ("reserve", "held_back", "main", "retired")
LEARNED_KINGS = 3            # kings in the learned window
STEP_TOL = 0.05              # retention may dip this much between kings and still "rise"
LIVE_RISE_TOL = 0.02         # live-edge rise (gain scale) below which the live edge "doesn't rise"
BROKEN_SETTLEMENTS = 3       # default K: consecutive bad honest observations
BROKEN_RETENTION = 0.25      # default: an honest model keeps < this of its edge = bad
MIN_OBS_COPIES = 20          # copies a per-transform observation needs
EVENTS_CAP = 400
WEEK_S = 7 * 86400


# ── the file ─────────────────────────────────────────────────────────────────


def pool_path(state_path) -> Path:
    """``<state dir>/<state stem>_aug_pool.json``."""
    p = Path(state_path)
    return p.parent / f"{p.stem}_aug_pool.json"


def new_pool(lane: str) -> dict:
    return {"schema": POOL_SCHEMA, "lane": str(lane), "transforms": {}, "kings": {},
            "king_order": [], "events": [], "alerts": [], "held_uses": 0}


class PoolStateError(ValueError):
    """The pool file exists but cannot be read; it is never overwritten."""


def read_pool(path, lane: str) -> dict:
    """The pool at ``path`` (a new one when absent). :class:`PoolStateError`
    when the file exists but is not a readable pool of ``lane`` (the caller
    records it and skips the settlement: a bad file is never overwritten)."""
    p = Path(path)
    if not p.exists():
        return new_pool(lane)
    try:
        pool = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise PoolStateError(f"{p.name}: unreadable ({type(e).__name__})") from e
    if not isinstance(pool, dict) or pool.get("schema") != POOL_SCHEMA \
            or pool.get("lane") != lane or not isinstance(pool.get("transforms"), dict):
        raise PoolStateError(f"{p.name}: not a {POOL_SCHEMA} pool of {lane}")
    for k, v in new_pool(lane).items():
        pool.setdefault(k, v)
    return pool


def save_pool(path, pool: Mapping) -> None:
    """Atomic write (tmp in the same directory, fsync, rename), mode 600."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.parent / f".{p.name}.tmp"
    data = json.dumps(pool, sort_keys=True, allow_nan=False, default=_plain).encode()
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _plain(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"{type(o).__name__} is not JSON")


def _event(pool: dict, boundary: int, kind: str, now: float | None = None, **kw) -> dict:
    ev = {"boundary": int(boundary), "ts": int(time.time() if now is None else now),
          "kind": str(kind), **kw}
    pool["events"].append(ev)
    del pool["events"][:-EVENTS_CAP]
    return ev


def _alert(pool: dict, ev: dict) -> dict:
    pool["alerts"].append(ev)
    del pool["alerts"][:-EVENTS_CAP]
    return ev


def _set_status(pool: dict, name: str, status: str, boundary: int, reason: str,
                now: float | None = None) -> dict:
    t = pool["transforms"][name]
    old = t.get("status")
    t["status"] = status
    t.setdefault("history", []).append({"boundary": int(boundary), "status": status,
                                        "reason": reason})
    return _event(pool, boundary, "status", now, transform=name, old=old, new=status,
                  reason=reason)


def names(pool: Mapping, status: str, *, present: Iterable[str] | None = None) -> list[str]:
    """The transforms of one status (sorted); ``present``: only those the
    registry still holds."""
    pres = None if present is None else set(present)
    return sorted(n for n, t in pool["transforms"].items() if t.get("status") == status
                  and (pres is None or n in pres))


# ── the registry sync and the budget ─────────────────────────────────────────


def _alert_once(pool: dict, boundary: int, key: list, now: float | None, **kw) -> list[dict]:
    """An alert unless the same ``key`` was the last alert of its kind."""
    last = pool.setdefault("_last_alert_key", {})
    kind = str(kw["alert"])
    if last.get(kind) == key:
        return []
    last[kind] = key
    return [_alert(pool, _event(pool, boundary, "alert", now, **kw))]


def budget(n_admitted: int, *, main_min: int, heldback_size: int, reserve_size: int
           ) -> dict[str, int]:
    """The first assignment's sizes (module docstring): ``main`` at least
    ``main_min`` (all of them when fewer are admitted), ``held_back`` up to
    ``heldback_size`` of the rest, ``reserve`` up to ``reserve_size`` of
    what is left, the rest back to ``main``. Never negative; the sizes sum
    to ``n_admitted``."""
    a = max(0, int(n_admitted))
    m0 = min(a, max(0, int(main_min)))
    h = min(max(0, int(heldback_size)), a - m0)
    r = min(max(0, int(reserve_size)), a - m0 - h)
    return {"main": a - h - r, "held_back": h, "reserve": r}


def sync(pool: dict, *, admitted: Sequence[str], salt: bytes, boundary: int,
         heldback_size: int, main_min: int = 0, reserve_size: int = 0,
         now: float | None = None) -> list[dict]:
    """Bring the pool in line with the private registry's admitted
    transforms. The FIRST sync (no private transform yet) assigns them in a
    salted order (``HMAC(salt, assign:name)``, unpredictable) by
    :func:`budget`; an alert (``budget_short``) when the held-back set or
    main is below its size. Later, a newly admitted transform enters
    ``reserve``. Then :func:`refill`. A transform no longer admitted keeps
    its status but is not drawn (``present``). Returns the events."""
    evs: list[dict] = []
    first = not any(t.get("origin") == "private" for t in pool["transforms"].values())
    new = [n for n in admitted if n not in pool["transforms"]]
    order = sorted(new, key=lambda n: hmac_hex(salt, "assign", n))
    sz = budget(len(order), main_min=main_min, heldback_size=heldback_size,
                reserve_size=reserve_size)
    for i, n in enumerate(order):
        pool["transforms"][n] = {"status": None, "origin": "private", "kings": {},
                                 "honest": {}, "history": []}
        if not first:
            st = "reserve"
        elif i < sz["held_back"]:
            st = "held_back"
        elif i < sz["held_back"] + sz["reserve"]:
            st = "reserve"
        else:
            st = "main"
        evs.append(_set_status(pool, n, st, boundary, "admitted", now))
    if first and order and (sz["held_back"] < int(heldback_size) or sz["main"] < int(main_min)):
        evs += _alert_once(pool, boundary, [len(order)], now, alert="budget_short",
                           detail=f"{len(order)} admitted: main {sz['main']} (draw "
                                  f"{int(main_min)}), held_back {sz['held_back']} of "
                                  f"{int(heldback_size)}, reserve {sz['reserve']}: admit more "
                                  f"transforms")
    evs += refill(pool, boundary=boundary, heldback_size=heldback_size, present=admitted,
                  now=now)
    return evs


def refill(pool: dict, *, boundary: int, heldback_size: int, present: Iterable[str],
           now: float | None = None) -> list[dict]:
    """After a surprise check used the held-back set (``held_uses`` > 0):
    with a full fresh set in ``reserve`` the used set goes to ``main`` and
    ``held_back`` is refilled from ``reserve`` (sorted order); without one
    the used set is KEPT for the next king and an alert (``reserve_short``)
    is raised. An unused set short of ``heldback_size`` is topped up from
    ``reserve``."""
    evs: list[dict] = []
    pres = list(present)
    h = int(heldback_size)
    held = names(pool, "held_back", present=pres)
    res = names(pool, "reserve", present=pres)
    uses = int(pool.get("held_uses") or 0)
    if uses > 0 and held:
        if len(res) < h:
            return _alert_once(pool, boundary, [len(held), len(res), uses], now,
                               alert="reserve_short",
                               detail=f"held-back set {held} used by {uses} king(s) KEPT for the "
                                      f"next king: reserve has {len(res)} < {h}; admit more "
                                      f"transforms to the private dir")
        for n in held:
            evs.append(_set_status(pool, n, "main", boundary, "surprise_spent", now))
        held = []
        pool["held_uses"] = 0
    if uses > 0 and not held:
        pool["held_uses"] = 0
    for n in res:
        if len(held) >= h:
            break
        evs.append(_set_status(pool, n, "held_back", boundary, "refill", now))
        held.append(n)
    if len(held) < h and pool["transforms"]:
        evs += _alert_once(pool, boundary, [len(held)], now, alert="heldback_short",
                           detail=f"held-back set has {len(held)} of {h}: add admitted "
                                  f"transforms to the private dir")
    return evs


# ── the settlement's draw ───────────────────────────────────────────────────


def surprise_due(pool: Mapping, king: str | None, present: Iterable[str]) -> bool:
    """A surprise check is due when the king never had one sent, the
    held-back set is non-empty and main can be drawn (the check compares
    the two)."""
    if not king:
        return False
    pres = list(present)
    k = (pool.get("kings") or {}).get(str(king)) or {}
    return k.get("surprise") is None and bool(names(pool, "held_back", present=pres)) \
        and bool(names(pool, "main", present=pres))


def plan(pool: Mapping, *, salt: bytes, tag: str, block_hash: str, k: int,
         king: str | None, present: Iterable[str]) -> dict:
    """The settlement's transforms: ``k`` drawn from ``main`` with
    :func:`.aug_registry.draw_transforms`, plus every held-back transform
    when a surprise check is due (:func:`surprise_due`). With ``main``
    empty nothing is drawn and ``reason`` says so: the held-back set is
    never sent live in its place. ``{"transforms": [{name, seed, set}],
    "seed", "salt_id", "surprise", "king", "held", "reason"}``; seeds are
    HMAC outputs (the salt never leaves the box). The caller records a
    planned surprise with :func:`mark_surprise` before sending it."""
    from .aug_registry import draw_transforms

    pres = list(present)
    pool_main = names(pool, "main", present=pres)
    main = draw_transforms(salt, tag=tag, block_hash=block_hash, pool=pool_main, k=k)
    due = bool(main) and surprise_due(pool, king, pres)
    held = names(pool, "held_back", present=pres) if due else []
    ts = [{"name": n, "set": s, "seed": transform_seed(salt, tag=tag, block_hash=block_hash,
                                                        name=n)}
          for s, group in (("main", main), ("held_back", held)) for n in group]
    reason = "main_empty" if not pool_main else None
    return {"transforms": ts, "seed": settlement_seed(salt, tag=tag, block_hash=block_hash),
            "salt_id": salt_id(salt), "surprise": bool(held),
            "king": None if king is None else str(king), "held": held, "reason": reason}


def mark_surprise(pool: dict, *, king: str, held: Sequence[str], boundary: int,
                  now: float | None = None) -> list[dict]:
    """Record that ``king``'s one-time surprise check was SENT (the held-back
    set ``held`` is in this settlement's copies). It is never sent to that
    king again, scored or not; the set counts one more use (:func:`refill`)."""
    k = _king(pool, king, boundary)
    if k.get("surprise") is not None or not held:
        return []
    k["surprise"] = {"status": "sent", "boundary": int(boundary), "held": sorted(held)}
    pool["held_uses"] = int(pool.get("held_uses") or 0) + 1
    return [_event(pool, boundary, "surprise_sent", now, king=str(king), held=sorted(held),
                   uses=pool["held_uses"])]


# ── layer 2: the surprise check ─────────────────────────────────────────────


def _gain(x: np.ndarray) -> float | None:
    return float(-math.expm1(-float(x.mean()))) if x.size else None


def surprise(x_main: Sequence[float], x_held: Sequence[float], *, min_copies: int = MIN_OBS_COPIES,
             honest_main: Sequence[float] | None = None,
             honest_held: Sequence[float] | None = None) -> dict:
    """The gaming score of one king. ``x_*``: per-copy clamped log-ratios of
    the king against the reference (positive = the king is better) on the
    main (live-set) copies and on the held-back copies. ``gap = edge_main -
    edge_held`` on the gain scale ``1 - exp(-mean x)``. ``honest_*``: the
    same of an OUTSIDE honest panel model against the same reference on the
    same copies: the transforms of the two sets differ in difficulty, so an
    honest model has a gap too (12-28 replay: Timestral +0.028 on 537b's
    split, where 537b's gap was +0.058); ``gaming = gap - honest_gap`` when
    it is there, else the raw gap (``honest_gap`` None). ``status`` is
    ``short`` below ``min_copies`` on either side."""
    xm = np.asarray(x_main, dtype=np.float64)
    xh = np.asarray(x_held, dtype=np.float64)
    out = {"n_main": int(xm.size), "n_held": int(xh.size), "edge_main": _gain(xm),
           "edge_held": _gain(xh), "gap": None, "honest_gap": None}
    if xm.size < int(min_copies) or xh.size < int(min_copies):
        return {**out, "status": "short", "gaming": None}
    gap = float(out["edge_main"] - out["edge_held"])
    hm = np.asarray(honest_main if honest_main is not None else [], dtype=np.float64)
    hh = np.asarray(honest_held if honest_held is not None else [], dtype=np.float64)
    hg = float(_gain(hm) - _gain(hh)) if hm.size >= int(min_copies) and hh.size >= int(
        min_copies) else None
    return {**out, "status": "judged", "gap": gap, "honest_gap": hg,
            "gaming": gap - hg if hg is not None else gap}


def surprise_pending(pool: Mapping, king: str | None) -> bool:
    """``king``'s surprise was sent and has no result yet."""
    k = (pool.get("kings") or {}).get(str(king)) or {} if king else {}
    return isinstance(k.get("surprise"), Mapping) and k["surprise"].get("status") == "sent"


def apply_surprise(pool: dict, *, king: str, result: Mapping, held: Sequence[str],
                   boundary: int, heldback_size: int, present: Iterable[str],
                   gaming_alert: float, now: float | None = None) -> list[dict]:
    """Record the result of ``king``'s SENT surprise check (``judged`` or
    ``short``: either way it was that king's one check) and refill
    (:func:`refill`). Nothing when no check was sent to that king. An alert
    when ``gaming >= gaming_alert``."""
    if not surprise_pending(pool, king) or not held:
        return []
    k = _king(pool, king, boundary)
    k["surprise"] = {"boundary": int(boundary), **dict(result), "held": sorted(held),
                     "sent": int(k["surprise"].get("boundary", boundary))}
    evs = [_event(pool, boundary, "surprise", now, king=str(king), status=result.get("status"),
                  gaming=result.get("gaming"), gap=result.get("gap"),
                  honest_gap=result.get("honest_gap"), edge_main=result.get("edge_main"),
                  edge_held=result.get("edge_held"), held=sorted(held))]
    if result.get("gaming") is not None and float(result["gaming"]) >= float(gaming_alert):
        evs.append(_alert(pool, _event(pool, boundary, "alert", now, alert="gaming",
                                       king=str(king), gaming=result["gaming"],
                                       detail=f"king {str(king)[:16]} keeps "
                                              f"{result['edge_main']:.4f} on the live set but "
                                              f"{result['edge_held']:.4f} on the surprise set "
                                              f"(honest gap {result.get('honest_gap')})")))
    evs += refill(pool, boundary=boundary, heldback_size=heldback_size, present=present, now=now)
    return evs


# ── layer 3: the adaptation monitor ─────────────────────────────────────────


def _king(pool: dict, king: str, boundary: int) -> dict:
    ks = pool["kings"]
    if str(king) not in ks:
        ks[str(king)] = {"first_seen": int(boundary), "order": len(pool["king_order"]),
                         "surprise": None, "live": {"n": 0, "sum": 0.0}}
        pool["king_order"].append(str(king))
    return ks[str(king)]


def _transform(pool: dict, name: str) -> dict:
    t = pool["transforms"].get(name)
    if t is None:          # a public family, tracked but never drawn by the adaptive guard
        t = pool["transforms"][name] = {"status": "public" if name in PUBLIC else None,
                                        "origin": "public" if name in PUBLIC else "private",
                                        "kings": {}, "honest": {}, "history": []}
    return t


def observe(pool: dict, *, boundary: int, king: str | None, retention: Mapping[str, Mapping],
            honest: Mapping[str, Mapping[str, Mapping]], live_edge: float | None) -> None:
    """One settlement's observations. ``retention``: ``{transform: {"n",
    "edge_parent", "edge_aug", "retention"}}`` of the king against the
    reference (``king`` None: none); ``honest``: ``{transform: {panel
    model: {"n", "edge_parent", "edge_copy", "retention"}}}`` (an OUTSIDE
    honest model's edge over the lane's ruler, :func:`.aug_honest.
    honest_edge`); ``live_edge``: the king's live-data edge over the
    reference (gain scale) or None."""
    if king:
        k = _king(pool, king, boundary)
        if live_edge is not None and math.isfinite(float(live_edge)):
            k["live"]["n"] += 1
            k["live"]["sum"] += float(live_edge)
        for name, r in sorted(retention.items()):
            if r.get("retention") is None or int(r.get("n") or 0) < MIN_OBS_COPIES:
                continue
            t = _transform(pool, name)
            o = t["kings"].setdefault(str(king), {"n": 0, "sum": 0.0, "first": int(boundary)})
            o["n"] += 1
            o["sum"] += float(r["retention"])
            o["last"] = int(boundary)
    for name, ms in sorted(honest.items()):
        t = _transform(pool, name)
        for model, r in sorted(ms.items()):
            if not isinstance(r, Mapping) or int(r.get("n") or 0) < MIN_OBS_COPIES:
                continue
            h = t["honest"].setdefault(str(model), {"obs": 0, "streak": 0})
            ret = r.get("retention")
            h["last"] = {"boundary": int(boundary), "n": int(r["n"]),
                         "retention": None if ret is None else float(ret),
                         "edge_parent": r.get("edge_parent"), "edge_copy": r.get("edge_copy")}
            h["obs"] = int(h.get("obs", 0)) + 1


def _mean(o: Mapping | None) -> float | None:
    if not o or not o.get("n"):
        return None
    return float(o["sum"]) / float(o["n"])


def evaluate(pool: dict, *, learned_rise: float, broken_retention: float = BROKEN_RETENTION,
             broken_settlements: int = BROKEN_SETTLEMENTS, kings: int = LEARNED_KINGS
             ) -> list[dict]:
    """The monitor's flags this settlement: ``[{"transform", "kind":
    "learned" | "broken", "detail"}]`` (retired transforms are skipped).
    Updates each honest panel model's streak once per new observation: a
    retention below ``broken_retention`` (the model no longer keeps that
    share of its edge over the ruler) extends it, any other observation
    resets it; an observation without a parent edge (retention None) leaves
    it. BROKEN at ``broken_settlements`` in a row for ANY panel model."""
    flags = []
    order = list(pool.get("king_order") or [])
    for name, t in sorted(pool["transforms"].items()):
        if t.get("status") == "retired":
            continue
        bad_models = []
        for model, h in sorted((t.get("honest") or {}).items()):
            if not isinstance(h, dict) or "obs" not in h:
                continue
            if h.get("obs_seen") != h.get("obs"):      # once per new observation
                ret = (h.get("last") or {}).get("retention")
                if ret is not None:
                    h["streak"] = (int(h.get("streak", 0)) + 1) if float(ret) < float(
                        broken_retention) else 0
                h["obs_seen"] = h.get("obs")
            if int(h.get("streak", 0)) >= int(broken_settlements):
                bad_models.append((model, h))
        if bad_models:
            flags.append({"transform": name, "kind": "broken",
                          "detail": "; ".join(
                              f"honest {m} keeps {(h.get('last') or {}).get('retention')} of its "
                              f"edge over the ruler (< {broken_retention}) for {h['streak']} "
                              f"observations in a row" for m, h in bad_models)})
            continue
        seq = [(kd, _mean(t["kings"].get(kd)), _mean((pool["kings"].get(kd) or {}).get("live")))
               for kd in order if t["kings"].get(kd)]
        if len(seq) < int(kings):
            continue
        seq = seq[-int(kings):]
        r = [s[1] for s in seq]
        e = [s[2] for s in seq]
        rising = r[-1] - r[0] >= float(learned_rise) and all(
            b >= a - STEP_TOL for a, b in zip(r, r[1:], strict=False))
        if not rising or any(v is None for v in e):
            continue
        if e[-1] - e[0] < LIVE_RISE_TOL:
            flags.append({"transform": name, "kind": "learned",
                          "detail": f"retention {[round(v, 3) for v in r]} over kings "
                                    f"{[s[0][:8] for s in seq]} while live edge "
                                    f"{[round(v, 4) for v in e]}"})
    return flags


def act(pool: dict, flags: Sequence[Mapping], *, boundary: int, heldback_size: int,
        present: Iterable[str], now: float | None = None) -> list[dict]:
    """Retire each flagged private transform, promote a RESERVE one to
    ``main`` in its place (never a held-back one: that would send a surprise
    live), and alert. A flagged public family is only alerted
    (``recommend_retire``)."""
    evs = []
    pres = list(present)
    for f in flags:
        name = str(f["transform"])
        t = pool["transforms"].get(name) or {}
        if t.get("origin") == "public" or name in PUBLIC:
            key = str(f["kind"])          # once per flag kind (the weekly summary repeats it)
            if t.get("_last_alert") == key:
                continue
            t["_last_alert"] = key
            evs.append(_alert(pool, _event(pool, boundary, "alert", now,
                                           alert="recommend_retire", transform=name,
                                           flag=f["kind"], detail=f["detail"])))
            continue
        if t.get("status") == "retired" or name not in pool["transforms"]:
            continue
        was_main = t.get("status") == "main"
        evs.append(_set_status(pool, name, "retired", boundary, f"flag:{f['kind']}", now))
        res = names(pool, "reserve", present=pres)
        repl = res[0] if (res and was_main) else None
        if repl is not None:
            evs.append(_set_status(pool, repl, "main", boundary, f"replaces:{name}", now))
        evs.append(_alert(pool, _event(pool, boundary, "alert", now, alert="retired",
                                       transform=name, flag=f["kind"], replacement=repl,
                                       detail=f["detail"])))
    if flags:
        evs += refill(pool, boundary=boundary, heldback_size=heldback_size, present=pres,
                      now=now)
    return evs


# ── the outputs ─────────────────────────────────────────────────────────────


def table(pool: Mapping) -> list[dict]:
    """The per-transform table (guard records, summary): status, origin,
    the latest kings' mean retention, the honest models' latest moves and
    streak."""
    order = list(pool.get("king_order") or [])
    rows = []
    for name, t in sorted(pool["transforms"].items()):
        ret = [(kd[:16], round(_mean(t["kings"][kd]), 4)) for kd in order
               if kd in (t.get("kings") or {})][-LEARNED_KINGS:]
        hs = {m: {"retention": (h.get("last") or {}).get("retention"),
                  "streak": int(h.get("streak", 0))}
              for m, h in sorted((t.get("honest") or {}).items()) if isinstance(h, Mapping)}
        rows.append({"transform": name, "status": t.get("status"), "origin": t.get("origin"),
                     "retention_by_king": ret, "honest": hs})
    return rows


def summary_line(pool: Mapping, *, now: float | None = None, window_s: int = WEEK_S) -> str:
    """The weekly summary line: the pool's counts, the last week's status
    changes, surprise checks and alerts."""
    t_now = time.time() if now is None else float(now)
    lo = t_now - int(window_s)
    counts = {s: 0 for s in STATUSES}
    for t in pool["transforms"].values():
        if t.get("status") in counts:
            counts[t["status"]] += 1
    evs = [e for e in pool.get("events") or [] if int(e.get("ts", 0)) >= lo]
    sur = [e for e in evs if e.get("kind") == "surprise"]
    ret = [e["transform"] for e in evs if e.get("kind") == "status" and e.get("new") == "retired"]
    al = [e for e in evs if e.get("kind") == "alert"]
    worst = max((float(e["gaming"]) for e in sur if e.get("gaming") is not None), default=None)
    return (f"aug pool {pool.get('lane')}: main={counts['main']} held_back={counts['held_back']} "
            f"reserve={counts['reserve']} retired={counts['retired']} | 7d: "
            f"surprise_checks={len(sur)}"
            + (f" max_gaming={worst:+.4f}" if worst is not None else "")
            + f" retired={ret or '-'} alerts={len(al)}")


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m cascade.shared.aug_lifecycle summary|table POOL_JSON``
    (read only; prints no secret: the pool holds none)."""
    import argparse

    ap = argparse.ArgumentParser(prog="aug_lifecycle")
    ap.add_argument("cmd", choices=("summary", "table"))
    ap.add_argument("pool")
    a = ap.parse_args(argv)
    raw = json.loads(Path(a.pool).read_text(encoding="utf-8"))
    pool = read_pool(a.pool, str(raw.get("lane")))
    if a.cmd == "summary":
        print(summary_line(pool))
    else:
        for r in table(pool):
            print(json.dumps(r, sort_keys=True))
    return 0


__all__ = ["BROKEN_RETENTION", "BROKEN_SETTLEMENTS", "EVENTS_CAP", "LEARNED_KINGS",
           "LIVE_RISE_TOL", "MIN_OBS_COPIES", "POOL_SCHEMA", "STATUSES", "PoolStateError", "act",
           "apply_surprise", "budget", "evaluate", "mark_surprise", "names", "new_pool",
           "observe", "plan", "pool_path", "read_pool", "refill", "save_pool", "summary_line",
           "surprise", "surprise_due", "surprise_pending", "sync", "table"]


if __name__ == "__main__":
    raise SystemExit(main())
