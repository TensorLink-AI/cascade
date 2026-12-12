"""Lane D live-pool panels: the channels of one multichannel ``pool_d/1``
panel judged as ONE ``(C, L)`` window (owner 2026-12-12, "live pool should
have multivariate too"; ``[lane_d] live_multichannel``, default off).

The ``pool_d/1`` builder stores every channel of a multichannel panel as its
own univariate series: series id ``<prefix>.c<k>`` (``<prefix>`` =
``<base>~<source>``), the panel's ``pool_series_id`` and the integer
``channel`` ``k``. The snapshot (and so its sha256 content address) is left
as it is; with the knob on, the loader and the checkers regroup it:

* **who groups**: the series sharing one ``(pool_series_id, prefix)`` with
  distinct channels, at least two of them, the same ``source`` / ``feed`` /
  ``freq`` / ``seasonal_period`` and IDENTICAL ``target_ts``
  (:func:`panel_candidates`). Anything else stays per-channel univariate
  (today's windows, byte for byte), never refused;
* **clocks**: the common span of the channels' clock regions, right-aligned
  (every channel's region is a tail of one panel timeline). The tails must
  be identical in data time, else the panel stays univariate
  (:func:`merge_clocks`). The panel's first-seen clock is the elementwise
  minimum over its channels, and its ``frontier`` the merge of theirs
  (:func:`merge_frontier`), so lane D's forward rule (``lane_d_forward``:
  ``min(target_ts)``, ``min(first_seen_ts)``, S0 and backfill) passes on the
  panel iff it passes on EVERY channel: one channel a miner could have seen
  refuses the whole window, as one stale point refuses a univariate window;
* **arrays**: the history is the channels' common span, right-aligned
  (``(C, L_min)``, :func:`stack_right`), the target ``(C, h)``; lane D's
  channel pick (:mod:`cascade.eval.lane_d_channels`) then reads it like any
  multichannel window;
* **identity**: series id ``<prefix>.mc<k1>-<k2>-...`` (the member
  channels, ascending; :func:`panel_series_id`). It never equals a
  per-channel id (``.c<int>``), so a grouped window id
  ``<series>:<t0>:h<h>`` is distinct from every old one, and a panel whose
  channel set differs between snapshots gives a different id (a window id
  keeps one channel count across its versions).

Pure numpy + re: no torch, no I/O.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

import numpy as np

PANEL_TAG = ".mc"
_CHANNEL_ID = re.compile(r"^(?P<prefix>.+)\.c(?P<ch>[0-9]+)$")
_SAME_FIELDS = ("source", "feed", "freq", "seasonal_period")


def channel_prefix(s: dict) -> tuple[str, int] | None:
    """``(prefix, channel)`` of a per-channel series record whose id is
    ``<prefix>.c<channel>`` and which names its ``pool_series_id``; ``None``
    otherwise (not a panel channel)."""
    sid, ch, psid = s.get("series_id"), s.get("channel"), s.get("pool_series_id")
    if not (isinstance(sid, str) and isinstance(psid, str) and psid
            and isinstance(ch, int) and not isinstance(ch, bool) and ch >= 0):
        return None
    m = _CHANNEL_ID.fullmatch(sid)
    if m is None or int(m.group("ch")) != ch:
        return None
    return m.group("prefix"), ch


def panel_series_id(prefix: str, channels: Iterable[int]) -> str:
    """``<prefix>.mc<k1>-<k2>-...`` (channels ascending)."""
    return f"{prefix}{PANEL_TAG}" + "-".join(str(int(c)) for c in sorted(channels))


def _int_list(x) -> list[int] | None:
    if x is None:
        return None
    try:
        return [int(t) for t in x]
    except (TypeError, ValueError):
        return None


def panel_candidates(series: Iterable[dict]) -> list[tuple[str, list[dict]]]:
    """``[(panel series id, members in channel order)]`` of a snapshot's
    metadata ``series`` (in first-member order): the metadata half of the
    grouping rule (module docstring). The array / clock half is the
    loader's (:func:`merge_clocks`, :func:`stack_right`)."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for s in series:
        if not isinstance(s, dict):
            continue
        pc = channel_prefix(s)
        if pc is not None:
            groups.setdefault((str(s["pool_series_id"]), pc[0]), []).append(s)
    out = []
    for (_psid, prefix), members in groups.items():
        if len(members) < 2:
            continue
        members = sorted(members, key=lambda s: int(s["channel"]))
        chans = [int(s["channel"]) for s in members]
        if len(set(chans)) != len(chans):
            continue
        first = members[0]
        if any(first.get(k) is None for k in ("source", "feed")):
            continue
        if any(m.get(k) != first.get(k) for m in members[1:] for k in _SAME_FIELDS):
            continue
        ts0 = _int_list(first.get("target_ts"))
        if not ts0 or any(_int_list(m.get("target_ts")) != ts0 for m in members[1:]):
            continue
        if any(len(_int_list(m.get("first_seen_ts")) or ()) != len(ts0) for m in members):
            continue
        out.append((panel_series_id(prefix, chans), members))
    return out


def merge_frontier(frontiers: Sequence) -> list[tuple[int, int]] | None:
    """One frontier whose S0 rule (``lane_d_forward._s0_end``: the earliest
    record with ``as_of_ts`` after the bound) gives, at EVERY bound, the
    latest of the channels' S0 ``end_ts``, and no S0 where any channel has
    none. ``None`` (fail closed: ``absent_from_s0``) when any channel's
    frontier is ``None``."""
    if any(f is None for f in frontiers):
        return None
    fs = [sorted((int(a), int(e)) for a, e in f) for f in frontiers]
    out = []
    for a in sorted({a for f in fs for a, _ in f}):
        ends = []
        for f in fs:
            later = [r for r in f if r[0] >= a]
            if not later:
                # this channel has no S0 at any bound >= a (nor after): the
                # panel has none either, so the rest of the merge is dropped
                return out
            ends.append(later[0][1])
        out.append((a, max(ends)))
    return out


def merge_clocks(clocks: Sequence[tuple]) -> tuple[np.ndarray, np.ndarray] | None:
    """``(target_ts, first_seen_ts)`` of a panel from its channels'
    ``(ts, seen)`` clock regions: the common span (the shortest region),
    right-aligned, with the elementwise minimum first-seen time. ``None``
    when a clock is malformed or the channels' data times differ on it."""
    ts_l, seen_l = [], []
    for ts, seen in clocks:
        t = np.asarray(ts, dtype=np.int64).reshape(-1)
        f = np.asarray(seen, dtype=np.int64).reshape(-1)
        if not t.size or t.size != f.size:
            return None
        ts_l.append(t)
        seen_l.append(f)
    if not ts_l:
        return None
    r = min(t.size for t in ts_l)
    tail = ts_l[0][-r:]
    if any(not np.array_equal(t[-r:], tail) for t in ts_l[1:]):
        return None
    seen = np.min(np.stack([f[-r:] for f in seen_l]), axis=0)
    return tail.copy(), seen


def stack_right(arrays: Sequence) -> np.ndarray:
    """``(C, L_min)`` float64: each channel's last ``L_min`` points (the
    channels' common span, right-aligned)."""
    rows = [np.asarray(a, dtype=np.float64).reshape(-1) for a in arrays]
    n = min(a.size for a in rows)
    return np.stack([a[a.size - n:] for a in rows])


def panel_record(gid: str, members: Sequence[dict], frontier) -> dict:
    """The panel's series record (metadata shape): the first member's
    fields without its per-channel ``channel`` / ``column``, the panel id,
    its member ids (``channel_series``), the shared target clock with the
    elementwise-minimum first-seen clock, and the merged ``frontier``."""
    first = members[0]
    ts = _int_list(first.get("target_ts")) or []
    seen = np.min(np.asarray([_int_list(m.get("first_seen_ts")) for m in members],
                             dtype=np.int64), axis=0)
    rec = {k: v for k, v in first.items() if k not in ("channel", "column", "target_points")}
    rec.update({"series_id": gid, "channel_series": [str(m["series_id"]) for m in members],
                "target_ts": ts, "first_seen_ts": [int(x) for x in seen],
                "end_ts": ts[-1] if ts else None,
                "frontier": None if frontier is None else [[int(a), int(e)]
                                                           for a, e in frontier]})
    return rec


__all__ = ["PANEL_TAG", "channel_prefix", "merge_clocks", "merge_frontier", "panel_candidates",
           "panel_record", "panel_series_id", "stack_right"]
