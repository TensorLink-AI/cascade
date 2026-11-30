"""Lane D forward-only window eligibility (LANE_D_PLAN §1.3, rev3 + rev5
Proposed design changes 1 and 2; T8; §3.2 invariant 4).

For an entry E and the king K it is judged against, the bound is

    bound = max(T_E, T_K) + 3600 * cfg.forward_margin_hours

(unix seconds; T is the reveal time). A ``pool_d/1`` window is eligible only
if, in this order (the first failing rule names the refusal):

1. ``missing_clock``: ``target_ts`` and ``first_seen_ts`` each hold the
   window's ``h`` points (its band horizon; ``cfg.horizon`` under the fixed
   rule) and ``end_ts`` is set and equals ``target_ts[-1]``;
1a. ``unlisted_feed``: the window's feed (its ``feed``, else its ``source``)
   has an entry in the pool's top-level ``feeds`` block. An unlisted feed, or
   a pool with no ``feeds`` block, cannot be judged on rules 2 and 3, so it
   fails closed;
2. ``forecast_product``: the window's feed is not a forecast product;
3. ``over_lag``: the feed's measured ``mirror_lag_hours`` is
   ``<= cfg.max_mirror_lag_hours``. A feed the snapshot LISTS with
   ``mirror_lag_hours: null`` is declared unmeasured and is not a refusal
   (W6fs measures lag only where the feed provides a publish stamp; RV3
   note 7: a policy choice for the decision register);
4. both clocks after the bound, strictly, for every target point.
   ``before_margin`` when both fail, ``publish_ahead`` when only first-seen
   fails (future-stamped values the mirror saw before the bound),
   ``late_mirror`` when only data time fails (values public before T that
   reached the mirror after the bound);
5. ``absent_from_s0``: S0, the earliest ``frontier`` record whose ``as_of_ts``
   is after the bound, exists (a series absent from S0 starts its clock at
   first appearance: the first later snapshot holding it is its S0);
6. ``backfill``: ``min(target_ts) > end_ts(S0)``.

Fail closed (RV3 BLOCKING 1): rules 5 and 6 apply to every series. A series
whose ``frontier`` is absent or ``null`` has no evidence of being in S0
(change 1(a): "present in S0 with a recorded ``end_ts``"), so it is
``absent_from_s0``, exactly like an empty list. Likewise a missing ``feeds``
entry is ``unlisted_feed``, never "lag unmeasured". Missing metadata never
switches a rule off.

Embargo (rev6.10 (a), rev6.12 (a)/(b)): per series, for every ``freq``,
``e = min(feeds[feed].embargo_hours, cfg.embargo_hours)``; rules 4-6 are
judged at the feed bound ``bound - 3600 * e`` (``first_seen + e > b`` and
``data_ts > b - e`` for every target point; S0 and backfill at ``b - e``). A
listed feed whose ``embargo_hours`` is missing or not a non-negative number
fails closed as ``unlisted_feed``. ``e = 0`` is the rev3 rule byte for byte.
An eligible window is **fresh** when it also passes at e = 0, else an
**embargo** window (``WindowVerdict.embargo_window``), for W5j's fresh-first
draw and ``min_fresh_window_share``.

Only ``max(T_E, T_K)`` enters the rule, so swapping the two T values yields
identical verdicts. The snapshot-absence rule of the v2 plan is not used
here: it survives only as W1's report-only upper bound.

Light imports only: this module is on the validator package's import path.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum

from ..shared.lane_d_horizons import seen_on, signed_seen


class RefusalReason(StrEnum):
    """Typed refusal reasons, declared in precedence order."""

    MISSING_CLOCK = "missing_clock"
    UNLISTED_FEED = "unlisted_feed"
    FORECAST_PRODUCT = "forecast_product"
    OVER_LAG = "over_lag"
    BEFORE_MARGIN = "before_margin"
    PUBLISH_AHEAD = "publish_ahead"
    LATE_MIRROR = "late_mirror"
    ABSENT_FROM_S0 = "absent_from_s0"
    BACKFILL = "backfill"


REFUSAL_REASONS: tuple[RefusalReason, ...] = tuple(RefusalReason)

# Owner 2026-11-30: the reasons that only say "this window is not provably
# unseen" (its data or its mirror is older than the bound, or the feed's lag is
# over the limit). With ``[lane_d] min_unseen_window_share`` below 1 such a
# window is a SEEN window: drawable for the part of the judged set that need
# not be unseen. The other reasons (no clocks, an unlisted feed, a forecast
# product) refuse the window outright.
SEEN_REASONS: frozenset[RefusalReason] = frozenset({
    RefusalReason.OVER_LAG, RefusalReason.BEFORE_MARGIN, RefusalReason.PUBLISH_AHEAD,
    RefusalReason.LATE_MIRROR, RefusalReason.ABSENT_FROM_S0, RefusalReason.BACKFILL})


def seen_window(w: dict, feeds: dict, bound: float, cfg, reason) -> bool:
    """Whether a window the forward rule turns away for ``reason`` may be
    drawn as a SEEN window: the reason is one of :data:`SEEN_REASONS` and the
    clocks its report record will sign call it seen
    (:func:`~cascade.shared.lane_d_horizons.signed_seen`). The report keeps
    the released format (no label for a seen window), so the signed clocks
    are how every checker tells it apart."""
    if reason not in SEEN_REASONS:
        return False
    feed = feeds[w.get("feed") or w["source"]]
    return signed_seen(min(w["target_ts"]), min(w["first_seen_ts"]),
                       feed_embargo_hours(feed, cfg) or 0.0, feed.get("mirror_lag_hours"),
                       float(bound), cfg.max_mirror_lag_hours)


def seen_pick_ids(pool: dict, among: set[str] | None = None) -> set[str]:
    """The windows of ``pool`` (the newest snapshot) that may be drawn as SEEN
    windows: one per series, the window whose ``sha256("lane-d/seen\n" + id)``
    is lowest, among the ids in ``among`` when given (the windows the forward
    rule turns away, so a series with one unseen band still gives a seen
    window from another band). A series' bands all end at its newest point, so the draw takes
    one window of a series at most; picking it here keeps the forecast work to
    one window per series (owner 2026-11-30: the eval has to be quick) and
    spreads the series over their short / medium / long bands. The pick reads
    ids only, so the box, the eval host and a checker agree on it."""
    best: dict[str, tuple[str, str]] = {}
    for w in pool["windows"]:
        wid = str(w["window_id"])
        if not wid or (among is not None and wid not in among):
            continue
        rank = hashlib.sha256(f"lane-d/seen\n{wid}".encode()).hexdigest()
        sid = str(w["series_id"])
        if sid not in best or (rank, wid) < best[sid]:
            best[sid] = (rank, wid)
    return {wid for _, wid in best.values()}


@dataclass(frozen=True)
class WindowVerdict:
    """One pool window's §1.3 verdict: ``reason`` is ``None`` iff eligible.

    ``embargo_hours`` is the series' effective embargo e (rev6.10 (a)) and
    ``embargo_window`` its rev6.12 class: ``False`` = fresh (the window also
    passes the e = 0 rule on every point), ``True`` = embargo window (a mixed
    target included). Both are meaningful on an eligible verdict only.

    ``seen`` (owner 2026-11-30): the window is not eligible (not provably
    unseen) but may be drawn as a seen window (:data:`SEEN_REASONS`, only with
    ``min_unseen_window_share`` below 1); ``embargo_hours`` is then its feed's
    e too."""

    window_id: str
    eligible: bool
    reason: RefusalReason | None
    bound: float
    embargo_hours: float = 0.0
    embargo_window: bool = False
    seen: bool = False


def forward_bound(t_entry: int, t_king: int, cfg) -> float:
    """``max(T_E, T_K) + forward_margin`` in unix seconds."""
    return float(max(int(t_entry), int(t_king))) + 3600.0 * float(cfg.forward_margin_hours)


def _clocks_recorded(w: dict, horizon: int) -> bool:
    ts, seen, end = w["target_ts"], w["first_seen_ts"], w.get("end_ts")
    return (len(ts) == horizon and len(seen) == horizon and end is not None
            and int(end) == int(ts[-1]))


def window_horizon(w: dict, cfg) -> int:
    """The window's own ``h`` (owner 2026-11-27: per-window band horizons),
    else ``[lane_d] horizon`` (the fixed rule)."""
    h = w.get("h")
    return int(cfg.horizon) if h is None else int(h)


def _lo(x) -> int:
    """``min`` of a clock list or (band windows) an int64 array view."""
    return int(x.min()) if hasattr(x, "min") else int(min(x))


def _s0_end(frontier, bound: float) -> float | None:
    """``end_ts`` of S0, the earliest frontier record with ``as_of_ts > bound``."""
    after = sorted((float(a), float(e)) for a, e in frontier if float(a) > bound)
    return after[0][1] if after else None


def feed_embargo_hours(feed: dict, cfg) -> float | None:
    """rev6.10 (a), rev6.12 (a): ``e = min(feeds[feed].embargo_hours, [lane_d]
    embargo_hours)`` for every ``freq``. ``None`` (fail closed) when the listed
    feed's value is missing, ``null``, a bool, a string, negative or not
    finite."""
    v = feed.get("embargo_hours")
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v < 0:
        return None
    return min(float(v), float(getattr(cfg, "embargo_hours", 0.0)))


def window_reason(w: dict, feeds: dict, bound: float, cfg, *,
                  embargo: bool = False) -> RefusalReason | None:
    """The first failing §1.3 rule for window ``w`` at ``bound``, or ``None``.

    With ``embargo`` (the settlement path) the clock, S0 and backfill rules
    are judged at the feed bound ``bound - 3600 * e`` and a listed feed without
    a valid ``embargo_hours`` is ``unlisted_feed``; without it (e = 0) this is
    the rev3 rule byte for byte."""
    if not _clocks_recorded(w, window_horizon(w, cfg)):
        return RefusalReason.MISSING_CLOCK
    feed = feeds.get(w.get("feed") or w["source"])
    if not isinstance(feed, dict):
        return RefusalReason.UNLISTED_FEED
    if embargo:
        e = feed_embargo_hours(feed, cfg)
        if e is None:
            return RefusalReason.UNLISTED_FEED
        bound = bound - 3600.0 * e
    if bool(feed.get("forecast_product", False)):
        return RefusalReason.FORECAST_PRODUCT
    lag = feed.get("mirror_lag_hours")
    if lag is not None and float(lag) > float(cfg.max_mirror_lag_hours):
        return RefusalReason.OVER_LAG
    data_ok = _lo(w["target_ts"]) > bound
    seen_ok = _lo(w["first_seen_ts"]) > bound
    if not data_ok and not seen_ok:
        return RefusalReason.BEFORE_MARGIN
    if not seen_ok:
        return RefusalReason.PUBLISH_AHEAD
    if not data_ok:
        return RefusalReason.LATE_MIRROR
    # An absent or null frontier is no evidence of S0 presence: fail closed.
    s0_end = _s0_end(w.get("frontier") or (), bound)
    if s0_end is None:
        return RefusalReason.ABSENT_FROM_S0
    if _lo(w["target_ts"]) <= s0_end:
        return RefusalReason.BACKFILL
    return None


def eligible_windows(pool: dict, *, t_entry: int, t_king: int, cfg) -> Iterator[WindowVerdict]:
    """One :class:`WindowVerdict` per window of ``pool`` (what
    :func:`cascade.validator.lane_d.load_pool` returns), in pool order.

    Reads ``cfg.forward_margin_hours``, ``cfg.max_mirror_lag_hours`` and
    ``cfg.horizon``. Fails closed: a series with an absent or ``null``
    ``frontier`` is ``absent_from_s0`` and a feed missing from ``feeds`` (or
    a pool with no ``feeds`` block) is ``unlisted_feed``."""
    bound = forward_bound(t_entry, t_king, cfg)
    feeds = pool.get("feeds") or {}
    with_seen = seen_on(cfg)
    for w in pool["windows"]:
        reason = window_reason(w, feeds, bound, cfg, embargo=True)
        e, emb = 0.0, False
        seen = with_seen and seen_window(w, feeds, bound, cfg, reason)
        if reason is None or seen:
            e = feed_embargo_hours(feeds[w.get("feed") or w["source"]], cfg) or 0.0
        if reason is None:
            emb = e > 0.0 and window_reason(w, feeds, bound, cfg) is not None
        yield WindowVerdict(window_id=str(w["window_id"]), eligible=reason is None,
                            reason=reason, bound=bound, embargo_hours=e, embargo_window=emb,
                            seen=seen)


__all__ = ["REFUSAL_REASONS", "SEEN_REASONS", "RefusalReason", "WindowVerdict",
           "eligible_windows", "forward_bound", "seen_on", "seen_pick_ids", "seen_window", "window_horizon", "window_reason"]
