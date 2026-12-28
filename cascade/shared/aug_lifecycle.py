"""The adaptive augmentation guard's pool lifecycle, surprise checks and
adaptation monitor (owner 2026-12-28, "Build this": layers 2 and 3). Numpy
only. Main validator only, SHADOW only: nothing here is read by a verdict, a
gate, a weight, a signed report or a receipt.

State: one JSON file per lane beside that lane's state (``<state stem>
_aug_pool.json``, :func:`pool_path`), written atomically (tmp + fsync +
rename), never deleted. A transform moves through::

    reserve -> held_back -> main -> retired

* ``reserve``: admitted (its entry test passed), not yet assigned. A new
  transform added to the private directory after the first settlement
  lands here and refills the held-back set;
* ``held_back``: never used live. Scored only in a SURPRISE CHECK, once per
  new king (:func:`surprise`): the king's edge over the reference on the
  held-back copies vs on the live (main) copies of the same settlement. The
  gap ``edge_main - edge_held`` is the GAMING SCORE: an honest model keeps
  about the same edge on both, a model tuned to the live set loses it on
  the surprise set. After the check the held-back transforms move to
  ``main`` and the set is refilled from ``reserve``;
* ``main``: the live pool. Each settlement draws a few of them with settings
  from ``HMAC(salt, block hash)`` (:mod:`.aug_registry`);
* ``retired``: flagged by the monitor (:func:`evaluate`) and never drawn
  again. A held-back transform replaces it (:func:`act`) and the owner gets
  an alert.

The monitor tracks, per transform and per king, the king's RETENTION (its
edge over the reference on the transform's copies divided by its edge on the
same parents) and, per settlement, each honest reference model's CRPS move
on the transform (copies vs the same parents):

* LEARNED: over the last :data:`LEARNED_KINGS` kings retention rose by at
  least ``learned_rise`` (never falling more than :data:`STEP_TOL` on the
  way) while those kings' live-data edge over the reference rose by less
  than :data:`LIVE_RISE_TOL`. Kings getting genuinely better raise their
  edge on parents and copies together (retention is a ratio), and raise
  their live edge; a model that learned to undo one transform raises only
  that transform's retention;
* BROKEN: an honest reference model's CRPS on the transform moved more than
  ``broken_move`` (relative) in :data:`BROKEN_SETTLEMENTS` consecutive
  observations (data drift, or a transform that hurts good forecasters).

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

POOL_SCHEMA = "cascade-aug-pool/1"
STATUSES = ("reserve", "held_back", "main", "retired")
LEARNED_KINGS = 3            # kings in the learned window
STEP_TOL = 0.05              # retention may dip this much between kings and still "rise"
LIVE_RISE_TOL = 0.02         # live-edge rise (gain scale) below which the live edge "doesn't rise"
BROKEN_SETTLEMENTS = 2       # consecutive bad honest moves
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
            "king_order": [], "events": [], "alerts": []}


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


# ── the registry sync ───────────────────────────────────────────────────────


def sync(pool: dict, *, admitted: Sequence[str], salt: bytes, boundary: int,
         heldback_size: int, main_min: int = 0, now: float | None = None) -> list[dict]:
    """Bring the pool in line with the private registry's admitted
    transforms. The FIRST sync (no private transform yet) assigns them in a
    salted order (``HMAC(salt, assign:name)``, unpredictable): the first
    ``heldback_size`` to ``held_back``, the next up to ``heldback_size`` to
    ``reserve`` (one refill, so the second new king also gets a surprise
    check) as long as ``main_min`` stay for ``main``, the rest to ``main``.
    Later, a newly admitted transform enters ``reserve``. Then the held-back
    set is refilled from ``reserve``. A transform no longer admitted keeps
    its status but is not drawn (``present``). Returns the events."""
    evs: list[dict] = []
    first = not any(t.get("origin") == "private" for t in pool["transforms"].values())
    new = [n for n in admitted if n not in pool["transforms"]]
    order = sorted(new, key=lambda n: hmac_hex(salt, "assign", n))
    h = int(heldback_size)
    r = max(0, min(h, len(order) - h - int(main_min)))
    for i, n in enumerate(order):
        pool["transforms"][n] = {"status": None, "origin": "private", "kings": {},
                                 "honest": {}, "history": []}
        st = ("held_back" if i < h else "reserve" if i < h + r else "main") if first \
            else "reserve"
        evs.append(_set_status(pool, n, st, boundary, "admitted", now))
    evs += refill(pool, boundary=boundary, heldback_size=heldback_size, present=admitted,
                  now=now)
    return evs


def refill(pool: dict, *, boundary: int, heldback_size: int, present: Iterable[str],
           now: float | None = None) -> list[dict]:
    """Refill ``held_back`` up to ``heldback_size`` from ``reserve`` (sorted
    order); an alert when the reserve runs dry."""
    evs = []
    pres = list(present)
    held = names(pool, "held_back", present=pres)
    for n in names(pool, "reserve", present=pres):
        if len(held) >= int(heldback_size):
            break
        evs.append(_set_status(pool, n, "held_back", boundary, "refill", now))
        held.append(n)
    if len(held) < int(heldback_size) and pool["transforms"]:
        key = ("heldback_short", len(held))
        last = pool.get("_last_short")
        if last != list(key):
            pool["_last_short"] = list(key)
            evs.append(_alert(pool, _event(pool, boundary, "alert", now, alert="heldback_short",
                                           detail=f"held-back set has {len(held)} of "
                                                  f"{int(heldback_size)}: add admitted "
                                                  f"transforms to the private dir")))
    return evs


# ── the settlement's draw ───────────────────────────────────────────────────


def surprise_due(pool: Mapping, king: str | None, present: Iterable[str]) -> bool:
    """A surprise check is due when the king has none yet and there are
    held-back transforms."""
    if not king:
        return False
    k = (pool.get("kings") or {}).get(str(king)) or {}
    return k.get("surprise") is None and bool(names(pool, "held_back", present=present))


def plan(pool: Mapping, *, salt: bytes, tag: str, block_hash: str, k: int,
         king: str | None, present: Iterable[str]) -> dict:
    """The settlement's transforms: ``k`` drawn from ``main`` with
    :func:`.aug_registry.draw_transforms`, plus every held-back transform
    when a surprise check is due. ``{"transforms": [{name, seed, set}],
    "seed", "salt_id", "surprise"}``; seeds are HMAC outputs (the salt
    never leaves the box)."""
    from .aug_registry import draw_transforms

    pres = list(present)
    main = draw_transforms(salt, tag=tag, block_hash=block_hash,
                           pool=names(pool, "main", present=pres), k=k)
    due = surprise_due(pool, king, pres)
    held = names(pool, "held_back", present=pres) if due else []
    ts = [{"name": n, "set": s, "seed": transform_seed(salt, tag=tag, block_hash=block_hash,
                                                        name=n)}
          for s, group in (("main", main), ("held_back", held)) for n in group]
    return {"transforms": ts, "seed": settlement_seed(salt, tag=tag, block_hash=block_hash),
            "salt_id": salt_id(salt), "surprise": bool(due and held and main),
            "king": None if king is None else str(king)}


# ── layer 2: the surprise check ─────────────────────────────────────────────


def _gain(x: np.ndarray) -> float | None:
    return float(-math.expm1(-float(x.mean()))) if x.size else None


def surprise(x_main: Sequence[float], x_held: Sequence[float], *, min_copies: int = MIN_OBS_COPIES
             ) -> dict:
    """The gaming score of one king. ``x_*``: per-copy clamped log-ratios of
    the king against the reference (positive = the king is better) on the
    main (live-set) copies and on the held-back copies. ``gaming = edge_main
    - edge_held`` on the gain scale ``1 - exp(-mean x)``; ``status`` is
    ``short`` below ``min_copies`` on either side."""
    xm = np.asarray(x_main, dtype=np.float64)
    xh = np.asarray(x_held, dtype=np.float64)
    out = {"n_main": int(xm.size), "n_held": int(xh.size), "edge_main": _gain(xm),
           "edge_held": _gain(xh)}
    if xm.size < int(min_copies) or xh.size < int(min_copies):
        return {**out, "status": "short", "gaming": None}
    return {**out, "status": "judged", "gaming": float(out["edge_main"] - out["edge_held"])}


def apply_surprise(pool: dict, *, king: str, result: Mapping, held: Sequence[str],
                   boundary: int, heldback_size: int, present: Iterable[str],
                   gaming_alert: float, now: float | None = None) -> list[dict]:
    """Record a JUDGED surprise check on ``king``, move the held-back
    transforms it used to ``main`` and refill. A ``short`` check is not
    recorded (it is due again next settlement). An alert when ``gaming >=
    gaming_alert``."""
    if result.get("status") != "judged":
        return []
    k = _king(pool, king, boundary)
    k["surprise"] = {"boundary": int(boundary), **dict(result), "held": sorted(held)}
    evs = [_event(pool, boundary, "surprise", now, king=str(king), gaming=result["gaming"],
                  edge_main=result["edge_main"], edge_held=result["edge_held"],
                  held=sorted(held))]
    if result["gaming"] is not None and float(result["gaming"]) >= float(gaming_alert):
        evs.append(_alert(pool, _event(pool, boundary, "alert", now, alert="gaming",
                                       king=str(king), gaming=result["gaming"],
                                       detail=f"king {str(king)[:16]} keeps "
                                              f"{result['edge_main']:.4f} on the live set but "
                                              f"{result['edge_held']:.4f} on the surprise set")))
    for n in held:
        if pool["transforms"].get(n, {}).get("status") == "held_back":
            evs.append(_set_status(pool, n, "main", boundary, f"surprise:{str(king)[:16]}", now))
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


def observe(pool: dict, *, boundary: int, king: str, retention: Mapping[str, Mapping],
            honest: Mapping[str, Mapping[str, float]], live_edge: float | None) -> None:
    """One settlement's observations. ``retention``: ``{transform: {"n",
    "edge_parent", "edge_aug", "retention"}}`` of the king against the
    reference; ``honest``: ``{transform: {model: move}}`` (relative CRPS
    move of an honest reference model on the copies); ``live_edge``: the
    king's live-data edge over the reference (gain scale) or None."""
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
        h = t["honest"]
        h["last"] = {"boundary": int(boundary), "moves": {m: (None if v is None else float(v))
                                                         for m, v in sorted(ms.items())}}
        h.setdefault("streak", 0)
        h["obs"] = int(h.get("obs", 0)) + 1


def _mean(o: Mapping | None) -> float | None:
    if not o or not o.get("n"):
        return None
    return float(o["sum"]) / float(o["n"])


def evaluate(pool: dict, *, learned_rise: float, broken_move: float,
             kings: int = LEARNED_KINGS) -> list[dict]:
    """The monitor's flags this settlement: ``[{"transform", "kind":
    "learned" | "broken", "detail"}]`` (retired transforms are skipped).
    Updates the honest-move streaks."""
    flags = []
    order = list(pool.get("king_order") or [])
    for name, t in sorted(pool["transforms"].items()):
        if t.get("status") == "retired":
            continue
        h = t.get("honest") or {}
        last = (h.get("last") or {}).get("moves") or {}
        bad = any(v is not None and math.isfinite(float(v)) and abs(float(v)) > float(broken_move)
                  for v in last.values())
        if h and h.get("obs_seen") != h.get("obs"):      # once per new observation
            h["streak"] = (int(h.get("streak", 0)) + 1) if bad else 0
            h["obs_seen"] = h.get("obs")
        if int(h.get("streak", 0)) >= BROKEN_SETTLEMENTS:
            flags.append({"transform": name, "kind": "broken",
                          "detail": f"honest CRPS move {last} beyond {broken_move} for "
                                    f"{h['streak']} settlements"})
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
    """Retire each flagged private transform, promote a held-back one to
    ``main`` in its place, refill, and alert. A flagged public family is
    only alerted (``recommend_retire``)."""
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
        if t.get("status") == "retired":
            continue
        evs.append(_set_status(pool, name, "retired", boundary, f"flag:{f['kind']}", now))
        held = names(pool, "held_back", present=pres)
        repl = held[0] if held else None
        if repl is not None and t.get("status") == "retired":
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
        h = t.get("honest") or {}
        rows.append({"transform": name, "status": t.get("status"), "origin": t.get("origin"),
                     "retention_by_king": ret,
                     "honest_moves": (h.get("last") or {}).get("moves"),
                     "honest_streak": int(h.get("streak", 0))})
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


__all__ = ["BROKEN_SETTLEMENTS", "EVENTS_CAP", "LEARNED_KINGS", "LIVE_RISE_TOL",
           "MIN_OBS_COPIES", "POOL_SCHEMA", "STATUSES", "PoolStateError", "act",
           "apply_surprise", "evaluate", "read_pool", "names", "new_pool", "observe", "plan",
           "pool_path", "refill", "save_pool", "summary_line", "surprise",
           "surprise_due", "sync", "table"]


if __name__ == "__main__":
    raise SystemExit(main())
