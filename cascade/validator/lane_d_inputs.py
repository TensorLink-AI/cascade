"""The production lane D settlement inputs (LANE_D_PLAN W8c, box side;
``tests/accept/w8c/README.md``).

W8b's step (:mod:`cascade.validator.lane_d_wiring`) settles with the
:class:`~cascade.validator.lane_d_wiring.LaneDInputs` its ``inputs`` source
returns. :func:`build_lane_d_inputs` builds that source from signed or pinned
sources only:

1. the intake's revealed entries (the W3 queue file in the intake state dir),
   revealed by the boundary, with ``reveal_ts`` the chain timestamp of the
   reveal block;
2. the pinned ``pool_d`` snapshots (W6d pins, oldest first), each re-hashed
   against its pin;
3. the house record from the W5f signed pointer;
4. the metagraph (``{hotkey: uid}``);
5. (rev6.6) the settlement's armed context set, the W5d
   :func:`~cascade.eval.lane_d_scorer.armed_record` of the pinned
   ``laned_readiness/1`` and ``laned_t7/1`` document bytes, returned as
   ``LaneDInputs.armed`` (W8b passes it to ``settle_lane_d(armed=)``, so the
   signed report records it);
6. every needed checkpoint's forecasts on every pinned window at its
   ``effective_context`` under that set, computed on the lane D eval host
   (:mod:`cascade.eval.lane_d_forecasts`) behind the W4 handshake. Only
   histories leave the box, never a target (D12). rev6.18 B5-B7: with the
   scoring environment list (``scoring_envs``) the handshake also checks the
   host's environment is qualified at the boundary (``env_unqualified``
   otherwise) and the host record rides out as ``LaneDInputs.host`` (the
   signed report's ``host``); every model of the settlement is forecast on
   that one host, and the B6 score cache
   (:mod:`cascade.validator.lane_d_score_cache`) reuses only forecasts the
   same host identity and code computed: a host change re-scores the cohort.
7. (rev6.18 A3, F4) at ``[lane_d] public_weight > 0``: the settlement's
   public draw (:func:`~cascade.validator.lane_d_public.draw_public` per
   pinned source, from the box's ``public_indexes`` and the boundary block
   hash) and every needed checkpoint's per-window scores on it, computed on
   the eval host from ITS public mirror (``public`` request: the box sends
   only the drawn window list; public data is public, so the host reads the
   series and scores them). Returned as ``LaneDInputs.public_indexes`` /
   ``public_scores`` (W8b passes both to ``settle_lane_d``, which re-draws
   and binds the scores to the draw). A miner's own fault scores NaN on
   every public window (the settlement closes it, ``checkpoint_fault``);
   any other failure, or drops that differ between digests, is
   ``public_unavailable``.

``source.bench(boundary)`` is the boundary's bench
:class:`~cascade.validator.lane_d_bench.SweepSession` (``None`` without a
bench host: W8b then holds every crowning candidate).

**Fail closed.** Each missing or unverifiable input is its own typed
:class:`LaneDInputsError` (:data:`INPUTS_ERROR_CODES`) and nothing is written;
W8b reports it as ``inputs_unavailable`` and retries at the next tick. A
miner's own checkpoint fault is not an infrastructure failure: its forecasts
are recorded malformed on every window and the settlement closes the entry
(``checkpoint_fault``).

**Lazy, deterministic, off the poll thread.** Building an armed source reads
nothing; every read happens inside ``source(boundary)`` on the calling thread
(W19's worker), through the source's OWN chain reader (``chain_factory()``,
``ChainClient`` method names only) built on that thread. The same boundary
and sources give the same inputs and the same eval host calls.

**Unarmed** (``[lane_d] from_block = 0``) :func:`build_lane_d_inputs` returns
``None`` and calls, reads and creates nothing (invariant 1). Imported only by
the ``cascade-validator`` entry point: nothing reachable from
``cascade.audit`` imports this module (W9 invariant 12).

:func:`load_inputs_services` reads the operator's lane D inputs file (the
production collaborators: :class:`PinFilePool`, :class:`SSHEvalHost`,
:class:`VaultGetGrants`); its format is in that function's docstring.
"""

from __future__ import annotations

import io
import json
import logging
import os
import posixpath
import re
import shlex
import subprocess
import tempfile
import threading
import tomllib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..eval.lane_d_forecasts import (
    MINER_FAULT_CODES,
    REPLY_SCHEMA,
    REQUEST_SCHEMA,
    LaneDForecastError,
    encode_request,
)
from ..shared.lane_d_horizons import bands_on
from .lane_d_forward import SEEN_REASONS, seen_on, seen_pick_ids, seen_window, window_reason
from .lane_d_wiring import LaneDInputs

log = logging.getLogger("cascade.validator.lane_d_inputs")

INPUTS_ERROR_CODES = (
    "not_active",               # lane D does not settle at this boundary
    "chain_unavailable",        # the source's chain reader cannot be built
    "intake_unreadable",        # the intake queue file is unreadable or malformed
    "reveal_unreadable",        # a reveal block's timestamp is unreadable
    "boundary_ts_unreadable",   # rev6.14 (a): the boundary block's timestamp is unreadable
    "metagraph_unreadable",     # the registered hotkeys are unreadable
    "state_unreadable",         # lane_d_state.json is refused
    "house_unavailable",        # the W5f pointer is missing, forged or wrongly signed
    "pool_unavailable",         # no pin, or a pinned snapshot does not load
    "pool_digest_mismatch",     # a pinned snapshot does not hash to its pin
    "handshake_mismatch",       # the eval host runs other code (W4, T19)
    "env_unqualified",          # rev6.18 B5/B7: the host's scoring env is not qualified
    "forecasts_unavailable",    # the eval host failed (or a bar's checkpoint faulted)
    "forecast_malformed",       # KING_D's or the house's forecasts are malformed
    # rev6.6: the settlement's armed context set (W5d armed_record)
    "readiness_unavailable",    # the pinned laned_readiness/1 document is unreadable
    "t7_unavailable",           # the pinned laned_t7/1 document is unreadable
    "armed_invalid",            # armed_record refuses a document
    "no_armed_context",         # no variant passes both gates: nothing can be scored
    # rev6.18 A3 (F4): the public half
    "public_unavailable",       # public_weight > 0 and no indexes / host public scores
)

STATE_FILE = "lane_d_state.json"
# W-OFFBOX (owner 2026-11-28, after two validator OOM kills: "I said nothing
# local"): the most pool_d bytes (on disk, summed over the pins) the
# validator process may load in-process. The reference path refuses above it
# (``pool_unavailable``) before anything is read: production settles on the
# lane D eval host (``settle_on_host``), where the pools are loaded and scored.
BOX_POOL_BUDGET_BYTES = 64 * 1024 * 1024
SETTLE_REQUEST_SCHEMA = "lane-d-settle-request/1"
SETTLE_REPLY_SCHEMA = "lane-d-settle-reply/1"
REVEALED = "revealed"
ENTRY_FIELDS = ("hotkey", "digest", "context", "coldkey_at_ready", "ready_block",
                "reveal_block", "reveal_ts")
BENCH_SESSION_PREFIX = "lane-d-bench"
# The house carries no declared context: it is forecast at the length lane A
# trains it at when that context is armed, else at the shortest armed one.
HOUSE_TRAINED_CONTEXT = 4096
N_LEVELS = 9


class LaneDInputsError(RuntimeError):
    """A settlement input that is missing or unverifiable; ``code`` is in
    :data:`INPUTS_ERROR_CODES`. The underlying error is chained as
    ``__cause__``."""

    def __init__(self, code: str, message: str):
        if code not in INPUTS_ERROR_CODES:
            raise ValueError(f"LaneDInputsError: unknown code {code!r}")
        super().__init__(f"{code}: {message}")
        self.code = code


class LaneDInputsConfigError(ValueError):
    """The operator's lane D inputs file is missing or malformed."""


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _well_formed(arr, n: int, horizon: int) -> bool:
    return (isinstance(arr, np.ndarray) and arr.shape == (n, horizon, N_LEVELS)
            and bool(np.isfinite(arr).all()))


def _rows_of(history) -> int:
    """Forecast rows of one window: C for a ``(C, L)`` history (C ≥ 2), else
    1 (the scorer's ``forecast_rows`` rule, rev6.18 A4)."""
    shape = np.shape(history)
    return int(shape[0]) if len(shape) == 2 and int(shape[0]) > 1 else 1


def _row_keys(windows: list[dict], rows: list[int]) -> list[str]:
    """B6 score-cache keys, one per forecast row: ``<window_id>:<history
    sha256[:16]>`` (``#<channel>`` appended for a k-channel window)."""
    import hashlib

    out = []
    for w, k in zip(windows, rows, strict=True):
        h = np.ascontiguousarray(np.asarray(w["history"], dtype=np.float64))
        d = hashlib.sha256(repr(h.shape).encode() + h.tobytes()).hexdigest()[:16]
        base = f"{w['window_id']}:{d}"
        out += [base] if k == 1 else [f"{base}#{j}" for j in range(k)]
    return out


def _per_window(arr: np.ndarray, ids: list[str], rows: list[int]) -> dict:
    """The eval host's ``(Σ rows, h, 9)`` reply split per window: ``(h, 9)``
    for a one-row window, ``(k, h, 9)`` for a k-channel one."""
    out, off = {}, 0
    for wid, k in zip(ids, rows, strict=True):
        out[wid] = arr[off] if k == 1 else arr[off:off + k]
        off += k
    return out


def history_mask_active(cfg, boundary) -> bool:
    """Owner 2027-01-02: whether the settlement at ``boundary`` masks the
    builder-filled history points on the live forecast input
    (``[lane_d] history_mask_from_block`` > 0 and ``boundary`` at or after
    it)."""
    b = int(getattr(cfg, "history_mask_from_block", 0) or 0)
    return b > 0 and boundary is not None and int(boundary) >= b


# Owner 2027-01-02 (the missing-history mask): a masked history must keep at
# least one observed point in its last this many points in every channel (one
# cascade_pyramid patch), so the scorer's "no finite point in its model
# input" refusal can never be reached at any context; a window that would not
# keeps today's filled input (counted as ``kept_filled``).
HISTORY_MASK_MIN_TAIL = 32


def masked_history(history, missing) -> np.ndarray | None:
    """``history`` with the builder-filled points (``missing``, its shape)
    set to NaN, the value the lane D scorer masks (observed_rows); ``None``
    when that would leave a channel with no observed point in its last
    :data:`HISTORY_MASK_MIN_TAIL` points."""
    h = np.asarray(history, dtype=np.float64)
    m = np.asarray(missing, dtype=bool)
    if m.shape != h.shape:
        raise ValueError(f"history mask shape {m.shape} is not the history's {h.shape}")
    out = np.where(m, np.nan, h)
    tail = out[..., -HISTORY_MASK_MIN_TAIL:]
    if not np.isfinite(tail).any(axis=-1).all():
        return None
    return out


def pinned_windows(pools: Sequence[Mapping], ld: Any, cap: int,
                   block_hash_of: Callable[[], str] | None, *, bound_lo: float | None = None,
                   history_mask: bool = False, mask_stats: dict | None = None
                   ) -> tuple[list[dict], str | None]:
    """``(windows, channel_block_hash)``: every pinned window with an id,
    unique by id (the oldest pin's), sorted by id, as exactly ``{"window_id",
    "history"}`` (plus ``"h"`` under horizon bands). The box (in-process
    reference path) and the lane D eval host (W-OFFBOX) build the windows
    with this one function.

    rev6.18 A4 (F2): a multichannel ``(C, L)`` window carries only the
    channels it is scored on (:func:`~cascade.eval.lane_d_channels.
    channel_plan` under ``cap`` = ``[generator] max_channels``; the
    settlement re-derives the same pick); one left is a 1-D history, none
    drops the window. Only a series wider than the cap calls
    ``block_hash_of()`` (the boundary's block hash, returned as
    ``channel_block_hash``), so a univariate pool reads nothing new.

    ``history_mask`` (owner 2027-01-02; the caller decides it from
    ``[lane_d] history_mask_from_block``, ``False`` = today's windows byte for
    byte): each window's history carries the points its snapshot's builder
    filled (the pool's :data:`~cascade.validator.lane_d.HISTORY_MISSING_KEY`
    side map, :func:`masked_history`) as NaN, so the scorer masks them. The
    channel pick is made on the unmasked windows, as the settlement re-derives
    it. ``mask_stats`` (a dict) receives ``{"masked", "kept_filled",
    "missing_points"}``."""
    from ..eval.lane_d_channels import apply_pick, channel_plan, empty_channels
    from .lane_d import HISTORY_MISSING_KEY

    first: dict[str, Any] = {}
    miss_of: dict[str, Any] = {}
    bands = ld is not None and bands_on(ld)
    # owner 2026-11-30: with ``min_unseen_window_share`` below 1 the newest
    # pin's seen windows (one per series, :func:`seen_pick_ids`) are forecast
    # too: the draw fills the judged set from them.
    seen_ids: set[str] = set()
    if bands and pools and seen_on(ld) and bound_lo is not None:
        feeds_new = pools[-1].get("feeds") or {}
        seen_ids = seen_pick_ids(pools[-1], {
            w["window_id"] for w in pools[-1]["windows"] if "band" in w and seen_window(
                w, feeds_new, float(bound_lo), ld,
                window_reason(w, feeds_new, float(bound_lo), ld, embargo=True))})
    for n, pool in enumerate(pools):
        feeds = pool.get("feeds") or {}
        newest = n == len(pools) - 1
        for w in pool["windows"]:
            wid = w["window_id"]
            if wid and wid not in first:
                # owner 2026-11-27: a band candidate no cohort can judge
                # (ineligible at the lowest bound any cohort has, and
                # eligibility only tightens as the bound grows) is not
                # forecast; the fixed rule forecasts every window.
                if bands and bound_lo is not None:
                    why = window_reason(w, feeds, float(bound_lo), ld, embargo=True)
                    if why is not None and not (newest and wid in seen_ids
                                                and why in SEEN_REASONS):
                        continue
                first[wid] = w
                if history_mask:
                    m = (pool.get(HISTORY_MISSING_KEY) or {}).get(wid)
                    if m is not None:
                        miss_of[wid] = m
    cap = int(cap or 1)
    multi = [w for w in first.values() if np.ndim(w["history"]) == 2
             and np.shape(w["history"])[0] > 1]
    block_hash = None
    if block_hash_of is not None and any(
            np.shape(w["history"])[0] - len(empty_channels(w["history"])) > cap
            for w in multi):
        block_hash = str(block_hash_of())
    picks = channel_plan([first[k] for k in sorted(first)], block_hash, cap) if multi else {}
    out = []
    st = {"masked": 0, "kept_filled": 0, "missing_points": 0}
    for wid in sorted(first):
        src = first[wid]
        if wid in miss_of:
            mh = masked_history(src["history"], miss_of[wid])
            if mh is None:
                st["kept_filled"] += 1
            else:
                st["masked"] += 1
                st["missing_points"] += int(np.count_nonzero(miss_of[wid]))
                src = {**src, "history": mh}
        w = apply_pick(src, picks.get(wid))
        if w is not None:
            out.append({"window_id": wid, "history": w["history"],
                        **({"h": int(w["h"])} if bands else {})})
    if mask_stats is not None:
        mask_stats.update(st)
    return out, block_hash


def already_settled(state: Mapping, boundary: int) -> bool:
    """Whether ``state`` is settled through ``boundary``: settle_lane_d then
    returns the persisted report (or refuses ``stale_boundary``) and reads
    no forecast, public score or guard result."""
    return int(state["boundary"]) >= int(boundary)


def forecast_windows(eval_host: Any, need: dict[str, int], bars: frozenset[str],
                     windows: list[dict], fixed_horizon: int, ns, cache) -> dict:
    """``{digest: {window_id: quantiles}}``: every needed digest's forecasts
    on ``windows``, one eval host call per (digest, horizon) group (owner
    2026-11-27; the fixed rule is one group at ``fixed_horizon``), through
    the B6 score cache ``cache`` under namespace ``ns`` (``None``: no cache).
    A bar's fault refuses (:class:`LaneDInputsError`); an entry's own fault
    is recorded non-finite (the settlement closes it ``checkpoint_fault``).
    The box (in-process reference path) and the lane D eval host (W-OFFBOX)
    forecast with this one function."""
    fixed = int(fixed_horizon)
    groups: dict[int, list[dict]] = {}
    for w in windows:
        groups.setdefault(int(w.get("h", fixed)), []).append(w)
    out: dict[str, dict] = {}
    used: list = []
    for horizon in sorted(groups) or [fixed]:
        got_h = _forecast_group(eval_host, need, bars, groups.get(horizon, []), horizon, ns,
                                cache, used)
        for dg, per_w in got_h.items():
            out.setdefault(dg, {}).update(per_w)
    if ns is not None:
        try:
            cache.retain(ns, used)
        except OSError as e:
            log.warning("lane_d_score_cache_retain_failed: %s", e)
    return out


def _forecast_group(eval_host: Any, need: dict[str, int], bars: frozenset[str],
                    windows: list[dict], horizon: int, ns, cache, used: list
                    ) -> dict[str, dict]:
    """One horizon group's forecasts per digest (a faulted entry's are
    non-finite, so the settlement closes it ``checkpoint_fault``)."""
    ids = [w["window_id"] for w in windows]
    # rev6.18 A4 (F2): one forecast row per univariate window, k per
    # k-channel window (window-major).
    per = [_rows_of(w["history"]) for w in windows]
    n = sum(per)
    # B6: cache rows are keyed by the window id AND its history bytes (a
    # recurring id with another history, or another channel pick, is
    # another key), one key per forecast row.
    row_keys = [] if ns is None else _row_keys(windows, per)
    out: dict[str, dict] = {}
    for dg in sorted(need):
        bar = dg in bars
        if ns is not None:
            used.append((dg, int(need[dg]), horizon))
            hit = cache.get(ns, dg, context=need[dg], horizon=horizon,
                            window_ids=row_keys)
            if hit is not None:
                out[dg] = _per_window(hit, ids, per)
                continue
        try:
            got = eval_host.forecast(dg, context=need[dg], horizon=horizon,
                                     windows=[{"window_id": w["window_id"],
                                               "history": w["history"]}
                                              for w in windows])
        except LaneDForecastError as e:
            if bar or e.code not in MINER_FAULT_CODES:
                raise LaneDInputsError("forecasts_unavailable",
                                       f"{dg[:16]}: {e}") from e
            log.warning("lane D entry %s: checkpoint fault on the eval host (%s); the "
                        "settlement closes it", dg[:16], e.code)
            out[dg] = LaneDInputsSource._fault(ids, horizon, per)
            continue
        except Exception as e:  # noqa: BLE001 — the host, never the miner
            raise LaneDInputsError("forecasts_unavailable",
                                   f"{dg[:16]}: eval host failed ({e})") from e
        try:
            arr = np.asarray(got, dtype=np.float64)
        except (TypeError, ValueError):
            arr = None
        if arr is None or not _well_formed(arr, n, horizon):
            if bar:
                raise LaneDInputsError("forecast_malformed",
                                       f"{dg[:16]}: forecasts are not a finite "
                                       f"({n}, {horizon}, {N_LEVELS}) array")
            log.warning("lane D entry %s: malformed forecasts; the settlement closes it",
                        dg[:16])
            out[dg] = LaneDInputsSource._fault(ids, horizon, per)
            continue
        if ns is not None:
            try:
                cache.put(ns, dg, context=need[dg], horizon=horizon, window_ids=row_keys,
                          quantiles=arr)
            except OSError as e:
                # 2026-12-26: the cache only saves GPU time (and checkpoint
                # fetches); a host whose cache dir cannot be written settles
                log.warning("lane_d_score_cache_write_failed %s: %s", dg[:16], e)
        out[dg] = _per_window(arr, ids, per)
    return out



def pool_dir_bytes(d: Path) -> int:
    """The bytes of one snapshot directory's files (``stat`` only; an absent
    directory is 0, its load then refuses)."""
    try:
        return sum(f.stat().st_size for f in Path(d).iterdir() if f.is_file())
    except OSError:
        return 0


class RemoteForecasts(dict):
    """W-OFFBOX: the forecasts of an offloaded settlement, which stay on the
    eval host: ``{digest: None}`` for every needed digest, so the settlement
    knows which digests were forecast (the public half binds them) and
    nothing else."""

    def __init__(self, need: Mapping[str, int]):
        super().__init__({str(dg): None for dg in sorted(need)})


class HostJudge:
    """W-OFFBOX ``pool_phase``: ``judge(request)`` sends the settlement's
    judge request (:func:`~cascade.validator.lane_d.judge_request`) with the
    pins, the needed digests and their contexts to the eval host
    (``eval_host.settle``) and returns the judged record after binding it to
    the pins: the host's snapshot digests must be the pins' in order, the seed
    the newest pin's and every scored snapshot a pinned one. A refusal is the
    host's typed :class:`LaneDInputsError`."""

    def __init__(self, eval_host: Any, *, boundary: int, pins: list[dict], need: dict,
                 bars: frozenset, cap: int, bound_lo, block_hash: str, pinned: dict,
                 armed: list[int], score_ns, guard: dict | None = None,
                 guard_need: Mapping[str, int] | None = None,
                 floor_need: Mapping[str, int] | None = None, history_mask: bool = False):
        self._eval_host = eval_host
        self.boundary = int(boundary)
        self.request = {"schema": SETTLE_REQUEST_SCHEMA, "pins": list(pins),
                        "need": {str(k): int(v) for k, v in sorted(need.items())},
                        "bars": sorted(str(x) for x in bars), "cap": int(cap),
                        "bound_lo": None if bound_lo is None else float(bound_lo),
                        "block_hash": str(block_hash), "pinned": dict(pinned),
                        "armed": list(armed), "score_ns": score_ns}
        if guard is not None:
            # owner 2026-12-07: the eval pool guard bundle the box put on the
            # host (cascade/validator/lane_d_guard.py)
            self.request["guard"] = dict(guard)
            if guard_need:
                # held candidates: guard-scored only, never live-forecast
                self.request["guard_need"] = {str(k): int(v)
                                              for k, v in sorted(guard_need.items())}
        if floor_need:
            # owner 2026-12-28 ~23:40 (lane_d_disguise): the floor reference
            # (an OUTSIDE honest panel model) forecast on the live windows,
            # its rows a record-only diagnostic (``floor_rows``)
            self.request["floor_need"] = {str(k): int(v) for k, v in sorted(floor_need.items())}
        if history_mask:
            # owner 2027-01-02 ([lane_d] history_mask_from_block): the host masks
            # the builder-filled history points on the live forecast input and
            # echoes its counts; absent = today's request, byte for byte
            self.request["history_mask"] = True
        # the guard record the last settle reply carried; None until one does
        self.guard: dict | None = None
        # the history mask counts the last settle reply echoed (None off)
        self.history_mask_stats: dict | None = None

    def __call__(self, judge: dict) -> dict:
        if int(judge.get("boundary", -1)) != self.boundary:
            raise LaneDInputsError("not_active", f"judge request for {judge.get('boundary')}, "
                                                 f"inputs for {self.boundary}")
        try:
            reply = self._eval_host.settle({**self.request, "judge": judge})
        except LaneDInputsError:
            raise
        except Exception as e:  # noqa: BLE001 — the host, never the miner
            raise LaneDInputsError("forecasts_unavailable",
                                   f"eval host settle failed ({e})") from e
        if not isinstance(reply, dict) or reply.get("schema") != SETTLE_REPLY_SCHEMA:
            raise LaneDInputsError("forecasts_unavailable",
                                   f"eval host settle: not a {SETTLE_REPLY_SCHEMA} reply")
        if not reply.get("ok"):
            code = str(reply.get("code"))
            raise LaneDInputsError(code if code in INPUTS_ERROR_CODES else
                                   "forecasts_unavailable",
                                   f"eval host settle refused ({reply.get('detail')})")
        shas = [p["sha256"] for p in self.request["pins"]]
        judged = reply.get("judged")
        if reply.get("snapshots") != shas:
            raise LaneDInputsError("pool_digest_mismatch",
                                   "the eval host scored other snapshots than the pins")
        if not isinstance(judged, dict) or judged.get("seed") != (
                f"lane-d/1:{self.boundary}:{shas[-1]}"):
            raise LaneDInputsError("pool_digest_mismatch",
                                   "the judged record's seed is not the newest pin's")
        snaps = (judged.get("pool_rec") or {}).get("snapshots")
        if not isinstance(snaps, list) or not all(
                isinstance(s, dict) and s.get("sha256") in shas for s in snaps):
            raise LaneDInputsError("pool_digest_mismatch",
                                   "the judged record names an unpinned snapshot")
        if reply.get("channel_block_hash") not in (None, self.request["block_hash"]):
            raise LaneDInputsError("chain_unavailable",
                                   "the eval host picked channels by another block hash")
        if self.request.get("history_mask"):
            echo = reply.get("history_mask")
            if not (isinstance(echo, dict) and all(
                    type(echo.get(k)) is int for k in ("masked", "kept_filled",
                                                       "missing_points"))):
                # a host on a release without the mask would ignore the flag and
                # forecast the filled history: fail closed, never a silent no-op
                raise LaneDInputsError("forecasts_unavailable",
                                       "the eval host did not apply the history mask "
                                       "(history_mask_from_block needs it on the host)")
            self.history_mask_stats = dict(echo)
            log.info("lane_d_history_mask settlement %d: %d window(s) masked (%d missing "
                     "points), %d kept filled", self.boundary, echo["masked"],
                     echo["missing_points"], echo["kept_filled"])
        guard = reply.get("guard")
        self.guard = guard if isinstance(guard, dict) and isinstance(
            guard.get("results"), dict) else None
        return judged


# re-audit 3 (M-b): in the retro only a past king's non-finite / malformed
# output on the copies is its OWN fault; an ingest refusal under today's
# contract is retried (kept past the cap), never a failed crown
RETRO_OWN_FAULT_CODES = ("forecast_malformed",)
# > lane B's lock poll (laneb_arch.dispatch.REFERENCE_LOCK_POLL_S = 15)
RETRO_YIELD_S = 20.0


class LaneDInputsSource:
    """``source(boundary) -> LaneDInputs`` (W8b's ``inputs``) and
    ``source.bench(boundary)`` (W8b's ``bench``); see the module docstring."""

    def __init__(self, cfg: Any, *, state_dir, intake_state_dir,
                 chain_factory: Callable[[], Any], pool: Callable[[int], Sequence[Mapping]],
                 eval_host: Any, house_pointer, house_signer_ss58: str,
                 readiness: Callable[[], bytes], t7: Callable[[], bytes],
                 bench_host: Callable | None = None, expected_identity=None,
                 public_indexes: Mapping | None = None,
                 scoring_envs=None, score_cache=None,
                 cfg_at: Callable[[int], Any] | None = None,
                 settle_on_host: bool = False,
                 box_pool_budget_bytes: int = BOX_POOL_BUDGET_BYTES,
                 guard_vm=None):
        self.cfg = cfg
        # dry run 2026-12-29: between the retro's chunk CALLS lane D lets go of
        # the shared eval-host lock long enough for lane B's non-blocking poll
        # (15 s) to get one chunk in; lane D keeps priority while a call waits
        self._retro_yield_s = RETRO_YIELD_S
        # owner 2026-12-08: the archive host (builder VM) the guard draws on
        self._guard_vm = guard_vm
        # W-OFFBOX: the pools, windows, forecasts and scores on the eval host
        self._settle_on_host = bool(settle_on_host)
        self._box_pool_budget = int(box_pool_budget_bytes)
        # containment (owner 2026-11-24): the config in force at a boundary
        self._cfg_at = cfg_at
        # rev6.18 A3 (F4): {source: index dir} on the box (W6p indexes).
        self._public_indexes = dict(public_indexes or {})
        self._scoring_envs = None if scoring_envs is None else tuple(scoring_envs)
        self._score_cache = score_cache
        self._readiness = readiness
        self._t7 = t7
        self.state_path = Path(state_dir) / STATE_FILE
        self.intake_state_dir = Path(intake_state_dir)
        self.house_pointer = Path(house_pointer)
        self.house_signer_ss58 = house_signer_ss58
        self._chain_factory = chain_factory
        self._pool = pool
        self._eval_host = eval_host
        self._bench_host = bench_host
        self._expected_identity = expected_identity
        # {thread ident: reader}: a reader is used only on the thread that
        # built it (a websocket is never shared across threads).
        self._readers: dict[int, Any] = {}

    # ── W8b's bench ─────────────────────────────────────────────────────────

    def bench(self, boundary: int):
        """The boundary's bench session on the bench host, or ``None`` when
        none is configured. The session id depends on the boundary only."""
        if self._bench_host is None:
            return None
        from .lane_d_bench import SweepSession

        return SweepSession(f"{BENCH_SESSION_PREFIX}/{int(boundary)}", self._bench_host)

    def gate_prefetch(self, boundary: int) -> dict | None:
        """Owner 2026-12-01 (timing only): what the box may sweep on the bench
        host while the eval host scores, ``{"digests": (held..., KING_D, the
        house), "contexts": {digest: effective context}}``: the gate's held
        candidates (:func:`~cascade.validator.lane_d.held_gate_digests`)
        with the references every gate sweep pairs them with, at the
        contexts :meth:`_needed` gives this settlement (the map ``__call__``
        hands the bench host). ``None`` with no bench host, lane D inactive,
        the boundary already settled, no held candidate, or any read failing
        (the gate then sweeps as before). Reads only; never raises."""
        if self._bench_host is None:
            return None
        b = int(boundary)
        try:
            if self._cfg_at is not None:
                self.cfg = self._cfg_at(b)     # what ``__call__`` sets for ``b``
            if not self.cfg.lane_d.active(b):
                return None
            house = self._house()
            state = self._state(house)
            if int(state["boundary"]) >= b:
                return None
            from .lane_d import held_gate_digests

            held = held_gate_digests(state, self.cfg.lane_d, b)
            if not held:
                return None
            entries = self._entries(self._reader(), b)
            armed = self._armed()
            need, _ = self._needed(entries, state, house, tuple(armed["armed_contexts"]))
            refs = [str(state["king"]["digest"]), str(state["house"]["digest"])]
            if any(r not in need for r in refs):
                return None
            digests: list[str] = []
            for dg in [d for d in held if d in need] + refs:
                if dg not in digests:
                    digests.append(dg)
            if not any(d in need for d in held):
                return None
            return {"digests": tuple(digests), "contexts": {d: int(need[d]) for d in digests}}
        except Exception as e:  # noqa: BLE001 — timing only: the gate sweeps as before
            log.info("lane_d_gate_prefetch settlement %d: no plan (%s: %s)", b,
                     type(e).__name__, e)
            return None

    # ── owner 2026-12-26: no private checkpoint outlives its settlement ─────

    def public_digests(self) -> frozenset:
        """The checkpoints that are already public: the house (the signed
        pointer's and the state's), the sitting KING_D and every prior king
        (each was crowned, and a crown is published to the Hub / R2 / HF
        mirrors and ``champions/lane_d/index.json``, W13). Raises when the
        house or the state cannot be read (no purge on a guessed set)."""
        house = self._house()
        state = self._state(house)
        out = {str(house["digest"]), str(state["house"]["digest"]),
               str(state["king"]["digest"])}
        out |= {str(k["digest"]) for k in state.get("prior_kings") or ()}
        return frozenset(out)

    def purge_private(self, boundary: int, *, phase: str) -> dict:
        """Delete every non-public checkpoint (:meth:`public_digests`) from
        the eval host's cache and the bench host's cache and work dir: a
        third-party Lium host can copy what it holds, and a private
        challenger is refetched from the vault by the settlement that next
        needs it. The box calls it at the start of every lane D settlement
        (after a crash) and in its ``finally`` (success or failure,
        :meth:`~cascade.validator.lane_d_wiring.LaneDStep.__call__`).
        Returns ``{host role: host reply | None}``; never raises (a failed
        purge is a WARNING ``lane_d_private_purge_failed``, never a
        settlement fault)."""
        b = int(boundary)
        try:
            keep = self.public_digests()
        except Exception as e:  # noqa: BLE001 — no keep set: nothing is deleted
            log.warning("lane_d_private_purge_failed settlement %d phase=%s: no public set "
                        "(%s: %s); nothing purged", b, phase, type(e).__name__, e)
            return {}
        out: dict[str, dict | None] = {}
        for role, host in (("eval", self._eval_host), ("bench", self._bench_host)):
            purge = getattr(host, "purge", None)
            if not callable(purge):
                continue
            try:
                got = purge(keep)
            except Exception as e:  # noqa: BLE001 — never the settlement's fault
                log.warning("lane_d_private_purge_failed settlement %d phase=%s host=%s: "
                            "%s: %s", b, phase, role, type(e).__name__, e)
                out[role] = None
                continue
            out[role] = got
            log.info("lane_d_private_purge settlement %d phase=%s host=%s removed=%s "
                     "work_removed=%d kept=%s", b, phase, role,
                     [str(d)[:16] for d in got.get("removed") or ()],
                     len(got.get("work_removed") or ()),
                     [str(d)[:16] for d in got.get("kept") or ()])
        return out

    # ── the reads, in order ─────────────────────────────────────────────────

    def _reader(self) -> Any:
        tid = threading.get_ident()
        reader = self._readers.get(tid)
        if reader is None:
            try:
                reader = self._chain_factory()
            except Exception as e:  # noqa: BLE001 — no endpoint: no settlement this tick
                raise LaneDInputsError("chain_unavailable",
                                       f"cannot open the lane D inputs chain reader ({e})") from e
            self._readers = {tid: reader}
        return reader

    def _queue_rows(self) -> list[dict]:
        from ..lane_d.service import ENTRY_STATES, QUEUE_FILENAME, QUEUE_SCHEMA

        path = self.intake_state_dir / QUEUE_FILENAME
        if not os.path.lexists(path):
            return []           # the intake writes it at the first accepted submit
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as e:
            raise LaneDInputsError("intake_unreadable",
                                   f"{path}: {type(e).__name__}: {e}") from e
        if (not isinstance(doc, dict) or doc.get("schema") != QUEUE_SCHEMA
                or not isinstance(doc.get("entries"), list)):
            raise LaneDInputsError("intake_unreadable", f"{path} is not a {QUEUE_SCHEMA} file")
        rows, seen = [], set()
        for rec in doc["entries"]:
            if (not isinstance(rec, dict) or not isinstance(rec.get("hotkey"), str)
                    or not isinstance(rec.get("digest"), str)
                    or rec.get("state") not in ENTRY_STATES
                    or not isinstance(rec.get("files"), dict) or rec["hotkey"] in seen):
                raise LaneDInputsError("intake_unreadable", f"{path} holds a malformed entry")
            seen.add(rec["hotkey"])
            if rec["state"] == REVEALED and not (
                    _is_int(rec.get("context")) and _is_int(rec.get("ready_block"))
                    and _is_int(rec.get("reveal_block"))
                    and isinstance(rec.get("coldkey_at_ready"), (str, type(None)))):
                raise LaneDInputsError("intake_unreadable",
                                       f"{path}: revealed entry {rec['digest'][:16]} lacks "
                                       "its context, ready, reveal or coldkey fields")
            rows.append(rec)
        return rows

    def _entries(self, reader: Any, boundary: int) -> list[dict]:
        rows = sorted((r for r in self._queue_rows()
                       if r["state"] == REVEALED and r["reveal_block"] <= boundary),
                      key=lambda r: (r["reveal_block"], r["digest"]))
        out = []
        for r in rows:
            try:
                ts = int(reader.block_timestamp(int(r["reveal_block"])))
            except Exception as e:  # noqa: BLE001 — never a guessed T
                self._readers.pop(threading.get_ident(), None)
                raise LaneDInputsError("reveal_unreadable",
                                       f"block {r['reveal_block']} timestamp unreadable "
                                       f"({e})") from e
            out.append({"hotkey": r["hotkey"], "digest": r["digest"],
                        "context": int(r["context"]), "coldkey_at_ready": r["coldkey_at_ready"],
                        "ready_block": int(r["ready_block"]),
                        "reveal_block": int(r["reveal_block"]), "reveal_ts": ts})
        return sorted(out, key=lambda e: (e["reveal_ts"], e["digest"]))

    def _uid_of(self, reader: Any) -> dict:
        try:
            hotkeys = list(reader.registered_hotkeys())
        except Exception as e:  # noqa: BLE001 — never a guessed metagraph
            self._readers.pop(threading.get_ident(), None)
            raise LaneDInputsError("metagraph_unreadable",
                                   f"registered hotkeys unreadable ({e})") from e
        return {hk: uid for uid, hk in enumerate(hotkeys)}

    def house(self) -> dict:
        """The house record alone (the signed W5f pointer; no eval host): the
        prior state of an absent record (:meth:`LaneDStep.abandon`)."""
        return self._house()

    def _house(self) -> dict:
        from .lane_d_house import LaneDHouseError, load_house_pointer

        try:
            return load_house_pointer(self.house_pointer, signer_ss58=self.house_signer_ss58)
        except LaneDHouseError as e:
            raise LaneDInputsError("house_unavailable", f"{self.house_pointer}: {e}") from e

    def _state(self, house: dict) -> dict:
        from .lane_d_state import LaneDStateError, load_state

        try:
            return load_state(self.state_path, dict(house))
        except (LaneDStateError, OSError, KeyError, TypeError, ValueError) as e:
            raise LaneDInputsError("state_unreadable", f"{self.state_path}: {e}") from e

    def _pins(self, boundary: int) -> list[Mapping]:
        """The boundary's pins, checked for shape; nothing is loaded."""
        try:
            pins = list(self._pool(boundary))
        except Exception as e:  # noqa: BLE001 — no pin list: no settlement
            raise LaneDInputsError("pool_unavailable", f"pool_d pins unreadable ({e})") from e
        if not pins:
            raise LaneDInputsError("pool_unavailable", f"no pool_d snapshot pinned at {boundary}")
        for pin in pins:
            if (not isinstance(pin, Mapping) or not isinstance(pin.get("sha256"), str)
                    or not isinstance(pin.get("dir"), (str, os.PathLike))):
                raise LaneDInputsError("pool_unavailable", f"malformed pool_d pin {pin!r}")
        return pins

    def _check_box_budget(self, pins: Sequence[Mapping]) -> None:
        """W-OFFBOX: refuse an in-process load whose pinned bytes exceed the
        box budget, from the file sizes alone (nothing is read)."""
        total = sum(pool_dir_bytes(Path(p["dir"])) for p in pins)
        if total > self._box_pool_budget:
            raise LaneDInputsError(
                "pool_unavailable",
                f"{len(pins)} pinned pool_d snapshots hold {total} bytes, over the box "
                f"budget {self._box_pool_budget}: refusing to load them in the validator "
                "process (settle on the lane D eval host: inputs key eval_pool_root)")

    def _pools(self, boundary: int) -> list[tuple[Path, dict]]:
        from .lane_d import load_pool_for

        pins = self._pins(boundary)
        self._check_box_budget(pins)
        out = []
        for pin in pins:
            d = Path(pin["dir"])
            try:
                # incident-ok: IR010 the reference path, under the box budget just checked
                pool = load_pool_for(d, self.cfg.lane_d, history_mask=history_mask_active(
                    self.cfg.lane_d, boundary))
            except Exception as e:  # noqa: BLE001 — absent, unreadable or not pool_d/1
                raise LaneDInputsError("pool_unavailable",
                                       f"{d}: snapshot does not load ({e})") from e
            if pool["sha256"] != pin["sha256"]:
                raise LaneDInputsError("pool_digest_mismatch",
                                       f"{d}: hashes to {pool['sha256']}, pinned "
                                       f"{pin['sha256']}")
            out.append((d, pool))
        return out

    def _document(self, read: Callable[[], bytes], code: str, what: str) -> bytes:
        try:
            raw = read()
        except Exception as e:  # noqa: BLE001 — absent or unreadable: never a guessed gate
            raise LaneDInputsError(code, f"the {what} document is unreadable ({e})") from e
        if not isinstance(raw, (bytes, bytearray)):
            raise LaneDInputsError(code, f"the {what} document is not bytes "
                                         f"({type(raw).__name__})")
        return bytes(raw)

    def _armed(self) -> dict:
        """rev6.6: the settlement's W5d armed record from the pinned readiness
        and T7 documents' bytes (read now, once per settlement)."""
        from ..eval.lane_d_scorer import armed_record

        readiness = self._document(self._readiness, "readiness_unavailable",
                                   "laned_readiness/1")
        t7 = self._document(self._t7, "t7_unavailable", "laned_t7/1")
        try:
            rec = armed_record(self.cfg.lane_d.contexts, readiness=readiness, t7=t7,
                               min_long_series=self.cfg.lane_d.min_long_series)
        except ValueError as e:
            raise LaneDInputsError("armed_invalid", str(e)) from e
        if not rec["armed_contexts"]:
            raise LaneDInputsError("no_armed_context",
                                   "no lane D variant passes both gates; nothing can be scored")
        return rec

    # ── the forecasts ───────────────────────────────────────────────────────

    def _needed(self, entries: list[dict], state: dict, house: dict, armed: Sequence[int]
                ) -> tuple[dict[str, int], frozenset[str]]:
        """``({digest: context}, bars)``: every digest the settlement may read
        a forecast of, at its effective context under ``armed`` (rev6.6), and
        the subset that are bars (KING_D, the house, a confirm stage's
        original king), whose fault refuses the tick. An entry declaring a
        context outside ``[lane_d] contexts`` is not forecast: the settlement
        closes it at registration (``context_not_armed``).

        Plan rev6.15 ("Highest ≤ declared, else skip"): a digest whose
        effective context is ``None`` (no armed variant ≤ its declared
        context) is not forecast. An entry or open record is then skipped by
        the settlement (``context_below_armed``); a miner KING_D without a
        forecast makes its cohort ``king_unscored``. Neither refuses the
        tick. The house (no declared context) is always forecast."""
        from ..eval.lane_d_scorer import effective_context

        declarable = {int(c) for c in self.cfg.lane_d.contexts}

        armed_ints = [int(c) for c in armed]

        def eff(declared: int) -> int | None:
            # rev6.15: no armed variant ≤ declared ⇒ not scored (``None``),
            # decided here too so the skip never depends on the scorer build.
            if not any(c <= int(declared) for c in armed_ints):
                return None
            return effective_context(int(declared), armed)

        def put(dg: str, c: int | None, *, replace: bool = False) -> None:
            if c is None:
                if replace:
                    ctx.pop(dg, None)
                return
            if replace:
                ctx[dg] = c
            else:
                ctx.setdefault(dg, c)

        records = state["entries"]
        # The house declares no context (it is ours, not a miner's): it runs
        # at its trained 4096 when armed, else the highest armed below, else
        # the lowest armed (rev6.15 leaves the house's rule unchanged).
        house_ctx = eff(HOUSE_TRAINED_CONTEXT)
        if house_ctx is None:
            house_ctx = min(int(c) for c in armed)
        houses = {str(state["house"]["digest"]), str(house["digest"])}
        king = state["king"]
        bars = set(houses) | {str(king["digest"])}
        for rec in records.values():
            conf = rec.get("confirm") if rec.get("status") == "confirm_pending" else None
            if isinstance(conf, Mapping) and conf.get("king_digest"):
                bars.add(str(conf["king_digest"]))
        ctx: dict[str, int] = {}
        for e in entries:
            if int(e["context"]) in declarable:
                put(str(e["digest"]), eff(e["context"]))
        from .lane_d import OPEN_STATUSES

        for dg, rec in sorted(records.items()):
            if rec.get("status") in OPEN_STATUSES and int(rec["context"]) in declarable:
                put(str(dg), eff(rec["context"]))
        for dg in sorted(bars):
            if dg in houses or (dg == str(king["digest"]) and king.get("house")):
                put(dg, house_ctx, replace=True)
            elif dg in records and int(records[dg]["context"]) in declarable:
                put(dg, eff(records[dg]["context"]), replace=True)
            elif dg in records:
                raise LaneDInputsError("state_unreadable",
                                       f"king {dg[:16]} declares context "
                                       f"{records[dg]['context']} outside [lane_d] contexts")
            else:
                raise LaneDInputsError("state_unreadable",
                                       f"the state names king {dg[:16]} with no entry record "
                                       "(no declared context)")
        return ctx, frozenset(bars)

    def _judged(self, b: int, need: dict[str, int], entries: list[dict], state: dict,
                house: dict, boundary_ts: int, uid_of: dict, armed: dict
                ) -> tuple[dict[str, int], dict[str, int]]:
        """Owner 2026-12-01 ("it doesn't need live and public benchmark
        again"): ``(live, public)``, the part of :meth:`_needed`'s ``need``
        the eval host forecasts this settlement. ``live`` is the digests the
        settlement duels (:func:`~cascade.validator.lane_d.judged_digests`:
        the queue's members after the held, armed-context and judging-start
        exclusions, the house challenger when its cohort runs) plus KING_D;
        empty when nobody is duelled (only held candidates re-gate, from the
        bench). ``public`` is ``live`` plus KING_D always: the signed report's
        public record carries the eval host's read-time drops, which one
        digest's public reply gives. A held, lost, closed, before-delay or
        below-armed entry is never forecast. Any failure of the prediction
        asks for the whole ``need``, as before (never a missing forecast)."""
        from .lane_d import judged_digests

        if already_settled(state, b):
            # 2026-12-26 (settlement 9809100): a re-call at a settled boundary
            # (a validator restart after the publish) re-scores nothing
            # (settle_lane_d returns the persisted report), so nothing is
            # forecast. Asking every needed digest here cost 43 min of public
            # scoring, each private challenger re-fetched after the purge.
            log.info("lane_d_forecast_plan settlement %d: already settled through %d; "
                     "nothing forecast", b, int(state["boundary"]))
            return {}, {}
        try:
            got = judged_digests(cfg=self.cfg.lane_d, boundary=b, boundary_ts=boundary_ts,
                                 state=state, house=house, entries=entries,
                                 uid_of=uid_of, armed=armed)
        except Exception as e:  # noqa: BLE001 — ask for everything, as before
            log.warning("lane_d_forecast_plan settlement %d: no plan, forecasting every "
                        "needed digest (%s: %s)", b, type(e).__name__, e)
            got = None
        if got is None:
            return dict(need), dict(need)
        kd = got["king_d"]
        want = set(got["duel"]) | ({kd} if got["duel"] else set())
        live = {dg: int(need[dg]) for dg in sorted(want) if dg in need}
        public = dict(live)
        if kd in need:
            public[kd] = int(need[kd])
        log.info("lane_d_forecast_plan settlement %d: %d of %d needed digest(s) forecast "
                 "live, %d on the public half (duelled %d)", b, len(live), len(need),
                 len(public), len(got["duel"]))
        return live, dict(sorted(public.items()))

    def _windows(self, pools: list[tuple[Path, dict]], boundary: int | None = None,
                 bound_lo: float | None = None) -> list[dict]:
        """Every pinned window (:func:`pinned_windows`); the boundary's block
        hash is read from the chain only when a series is wider than the cap."""
        def block_hash_of() -> str:
            try:
                return str(self._reader().block_hash(int(boundary)))
            except LaneDInputsError:
                raise
            except Exception as e:  # noqa: BLE001 — the boundary hash is the channel pick's input
                raise LaneDInputsError("chain_unavailable",
                                       f"boundary {boundary} block hash unreadable ({e})") from e

        cap = int(getattr(getattr(self.cfg, "generator", None), "max_channels", 1) or 1)
        ld = getattr(self.cfg, "lane_d", None)
        mask = ld is not None and history_mask_active(ld, boundary)
        stats: dict = {}
        out, self.channel_block_hash = pinned_windows(
            [pool for _, pool in pools], ld, cap,
            None if boundary is None else block_hash_of, bound_lo=bound_lo,
            history_mask=mask, mask_stats=stats)
        if mask:
            log.info("lane_d_history_mask settlement %s: %d window(s) masked (%d missing "
                     "points), %d kept filled", boundary, stats["masked"],
                     stats["missing_points"], stats["kept_filled"])
        return out

    def _bound_lo(self, entries: list[dict], state: dict) -> float:
        """The lowest forward bound any cohort of this settlement can have:
        ``max(T_K, min T)`` over the revealed and open entries and the house
        entry (each cohort's bound is ``max(T_E, T_K)`` + margin)."""
        from .lane_d import HOUSE_ENTRY_KEY, OPEN_STATUSES

        t_k = int(state["king"]["reveal_ts"])
        ts = [int(e["reveal_ts"]) for e in entries]
        ts += [int(r["reveal_ts"]) for r in state["entries"].values()
               if r.get("status") in OPEN_STATUSES]
        he = state.get(HOUSE_ENTRY_KEY)
        if isinstance(he, Mapping) and he.get("status") in OPEN_STATUSES:
            ts.append(int(he["reveal_ts"]))
        lo = max(t_k, min(ts)) if ts else t_k
        return float(lo) + 3600.0 * float(self.cfg.lane_d.forward_margin_hours)

    def _hello(self, boundary: int):
        """The verified eval host: ``(code identity, host record | None)``."""
        from ..eval.lane_d_handshake import (
            CODE_FIELDS,
            HandshakeMismatch,
            check_handshake,
            check_worker,
        )

        try:
            hello = self._eval_host.hello()
        except Exception as e:  # noqa: BLE001 — the host is unreachable
            raise LaneDInputsError("forecasts_unavailable",
                                   f"eval host hello failed ({e})") from e
        try:
            if self._scoring_envs is None:
                return check_handshake(hello, expected=self._expected_identity), None
            return check_worker(hello, envs=self._scoring_envs, boundary=int(boundary),
                                expected=self._expected_identity)
        except HandshakeMismatch as e:
            code = ("handshake_mismatch" if set(e.fields) & set(CODE_FIELDS)
                    else "env_unqualified")
            raise LaneDInputsError(code, str(e)) from e

    def _namespace(self, ident, host) -> str | None:
        """The B6 score-cache namespace of the verified host (``None``: no cache)."""
        if self._score_cache is None or host is None:
            return None
        from .lane_d_score_cache import namespace

        return namespace(host["identity"], ident.package_hash)

    def _forecasts(self, need: dict[str, int], bars: frozenset[str], windows: list[dict],
                   state: dict, house: dict, armed: Sequence[int], boundary: int
                   ) -> tuple[dict, dict | None]:
        ident, host = self._hello(boundary)
        # W-IMG: the identity the forecasts ran on (recorded in the report)
        self._eval_identity = {"git_head": str(getattr(ident, "git_head", "") or ""),
                               "package_hash": str(getattr(ident, "package_hash", "") or "")}
        cache, ns = self._score_cache, self._namespace(ident, host)
        # the public half's replies are cached in the same namespace
        self._score_ns = ns
        pin = getattr(self._eval_host, "set_pinned", None)
        if callable(pin):
            pin(king_d=str(state["king"]["digest"]), house=str(house["digest"]))
        arm = getattr(self._eval_host, "set_armed", None)
        if callable(arm):
            arm([int(c) for c in armed])
        return forecast_windows(self._eval_host, need, bars, windows,
                                int(self.cfg.lane_d.horizon), ns, cache), host

    def _public(self, reader: Any, boundary: int, need: dict[str, int],
                bars: frozenset[str], armed: Sequence[int], aug: dict | None = None,
                king: str | None = None, disguise_extra: Mapping[str, int] | None = None,
                disguise_retro: tuple | None = None) -> tuple[dict | None, dict | None]:
        """rev6.18 A3 (F4): ``(public_indexes, public_scores)`` (module
        docstring, item 7); ``(None, None)`` at ``public_weight = 0``.

        ``aug`` (owner 2026-12-26, :func:`~.lane_d_aug.aug_request`): the
        augmentation guard's spec. Given, every scored digest is also asked
        for its aug scores AFTER the public half (:meth:`_aug_half`) and
        ``public_scores`` carries them under ``"aug"``; nothing of the public
        half changes, and an aug failure is only recorded.

        ``king`` (owner 2026-12-28, the adaptive guard, shadow only; read only
        when ``[lane_d] aug_adaptive_mode`` is on): KING_D's digest, for the
        surprise check. With the adaptive guard on, every digest is also asked
        for its scores on the adaptive copies (:func:`~.lane_d_aug_adaptive.
        adaptive_request`) after the aug half, under ``"aug_adaptive"``.

        ``disguise_extra`` (owner 2026-12-28 ~23:40, :mod:`.lane_d_disguise`;
        read only when ``[lane_d] disguise_mode`` is on): ``{digest: context}``
        of the models scored on the disguised copies besides the judged ones
        (every past king of the crown chain for the retro replay, the floor
        reference). With the disguise on, every scored digest is asked for its
        scores on the settlement's disguised copies under ``"disguise"``
        (:meth:`_disguise_half`)."""
        if float(getattr(self.cfg.lane_d, "public_weight", 0.0) or 0.0) <= 0.0:
            return None, None
        if not self._public_indexes:
            raise LaneDInputsError("public_unavailable",
                                   "public_weight > 0 but no public_indexes are configured")
        ask = getattr(self._eval_host, "public_scores", None)
        if not callable(ask):
            raise LaneDInputsError("public_unavailable",
                                   "the eval host cannot score the public half")
        from ..eval.lane_d_public_extra import public_plan
        from .lane_d import public_draws
        from .lane_d_public import PUBLIC_KEEP_TOTAL as _KEEP_TOTAL

        try:
            block_hash = str(reader.block_hash(int(boundary)))
        except Exception as e:  # noqa: BLE001 — the draw's input
            raise LaneDInputsError("chain_unavailable",
                                   f"boundary {boundary} block hash unreadable ({e})") from e
        # owner 2027-01-02: the sources in force at this boundary (the extra
        # historical sources only from [lane_d] public_extra_from_block; off =
        # the base set, as before) and their fixed keep quotas.
        try:
            idx, fixed = public_plan(self.cfg.lane_d, int(boundary),
                                     {str(k): v for k, v in self._public_indexes.items()},
                                     total=int(_KEEP_TOTAL))
        except ValueError as e:
            raise LaneDInputsError("public_unavailable", f"public_indexes: {e}") from e
        horizon = int(self.cfg.lane_d.horizon)
        try:
            draws = public_draws(self.cfg.lane_d, idx, block_hash)
        except Exception as e:  # noqa: BLE001 — an unreadable index is infrastructure
            raise LaneDInputsError("public_unavailable", f"public draw failed ({e})") from e
        cap = int(getattr(getattr(self.cfg, "generator", None), "max_channels", 1) or 1)
        # owner 2026-11-30: the eval host forecasts only the judged set (an
        # older host ignores the field and scores every surviving window; the
        # settlement re-derives the set either way).
        from .lane_d_public import PUBLIC_KEEP_SCHEMA, PUBLIC_KEEP_TOTAL, draw_series

        series = draw_series(draws)
        if series is None:
            raise LaneDInputsError("public_unavailable",
                                   "a public draw carries no series count")
        keep = {"schema": PUBLIC_KEEP_SCHEMA, "total": PUBLIC_KEEP_TOTAL, "series": series}
        if fixed:
            keep["fixed"] = dict(fixed)
        # Public replies are cached like the live forecasts (same host + code
        # namespace, B6), keyed by the draw: a retry never redoes the pass.
        cache, ns = self._score_cache, getattr(self, "_score_ns", None)
        pkey, used = None, []
        if cache is not None and ns is not None and hasattr(cache, "get_public"):
            from .lane_d_score_cache import public_key

            pkey = public_key(draws, block_hash=block_hash, max_channels=cap)
        scores: dict[str, dict] = {}
        dropped = None
        faulted = []
        for dg in sorted(need):
            hit = None
            if pkey is not None:
                used.append((dg, int(need[dg]), horizon, pkey))
                hit = cache.get_public(ns, dg, context=need[dg], horizon=horizon, key=pkey)
            try:
                got = hit if hit is not None else ask(
                    dg, context=need[dg], horizon=horizon, draws=draws,
                    block_hash=block_hash, max_channels=cap, keep=keep)
            except LaneDForecastError as e:
                if dg in bars or e.code not in MINER_FAULT_CODES:
                    raise LaneDInputsError("public_unavailable", f"{dg[:16]}: {e}") from e
                log.warning("lane D entry %s: checkpoint fault on the public half (%s); the "
                            "settlement closes it", dg[:16], e.code)
                faulted.append(dg)
                continue
            except Exception as e:  # noqa: BLE001 — the host, never the miner
                raise LaneDInputsError("public_unavailable",
                                       f"{dg[:16]}: eval host public scoring failed ({e})") from e
            if not isinstance(got, dict) or not isinstance(got.get("scores"), dict) \
                    or not isinstance(got.get("dropped"), dict):
                raise LaneDInputsError("public_unavailable", f"{dg[:16]}: malformed public reply")
            if dropped is None:
                dropped = got["dropped"]
            elif got["dropped"] != dropped:
                raise LaneDInputsError("public_unavailable", f"{dg[:16]}: the public drops "
                                       f"differ between digests (the data, not the model)")
            if pkey is not None and hit is None:
                cache.put_public(ns, dg, context=need[dg], horizon=horizon, key=pkey,
                                 reply=got)
            scores[dg] = got["scores"]
        if pkey is not None:
            cache.retain_public(ns, used)
        dropped = dropped or {}
        for dg in faulted:
            # NaN on every kept window: settle_lane_d closes the entry.
            scores[dg] = {d["source"]: [
                {"window_id": w["window_id"], "family": w["family"], "crps": float("nan"),
                 "mase": float("nan")} for w in d["windows"]
                if w["window_id"] not in {x["window_id"] for x in dropped.get(d["source"], [])}]
                for d in draws}
        from .lane_d_aug_adaptive import adaptive_mode
        from .lane_d_disguise import disguise_request

        augx = adaptive_mode(self.cfg.lane_d) != "off"
        # owner 2026-12-29 ~13:00: the settlement's hidden draw (ONE seed) rides
        # the spec; the retro's seeds are its own pinned spec (_retro_half)
        dspec = disguise_request(self.cfg.lane_d, contexts=armed, block_hash=block_hash,
                                 seeds=1)
        if str(getattr(self.cfg.lane_d, "disguise_real_guard", "off") or "off") != "off":
            # owner 2026-12-31: the real-data guard's raw parents (off: nothing)
            from .lane_d_real_guard import with_real_guard

            dspec = with_real_guard(dspec, self.cfg.lane_d)
        if aug is None and not augx and dspec is None:
            return idx, {"scores": scores, "dropped": dropped}
        out = {"scores": scores, "dropped": dropped}
        scored = [dg for dg in sorted(need) if dg not in faulted]
        if aug is not None:
            out["aug"] = self._aug_half(aug, scored, need, horizon=horizon, draws=draws,
                                        block_hash=block_hash, cap=cap, keep=keep)
        if augx:
            # owner 2026-12-28: the adaptive guard (shadow; never raises)
            from ..shared.aug_panel import panel_id
            from .lane_d_aug_adaptive import adaptive_request, honest_digests, host_panel

            spec, info = adaptive_request(self.cfg.lane_d, state_path=self.state_path,
                                          block_hash=block_hash, boundary=int(boundary),
                                          king=king, contexts=armed)
            out["aug_adaptive_info"] = info
            if spec is not None:
                # the OUTSIDE honest panel the eval host can run (Timestral-209M),
                # asked like one more digest; its reply carries its parents' scores
                hon = list(honest_digests(self.cfg.lane_d))
                hneed = {panel_id(m): int(m.context) for m in host_panel(self.cfg.lane_d)}
                rec = self._aug_half(spec, scored + hon, {**need, **hneed}, horizon=horizon,
                                     draws=draws, block_hash=block_hash, cap=cap, keep=keep)
                out["aug_adaptive"] = {**rec, "info": info}
        if dspec is not None and dspec.get("hidden") is None \
                and int(getattr(self.cfg.lane_d, "disguise_hidden_k", 0) or 0) > 0:
            # re-audit N5: no hidden draw = the rule cannot be computed: nothing
            # is scored (no GPU spent); enforce holds the duels (lane_d_disguise
            # hold_problem), shadow records it
            from .lane_d_disguise import host_spec

            log.error("lane_d_disguise_hidden_off %s: nothing scored",
                      dspec.get("hidden_why"))
            out["disguise"] = {"spec": host_spec(dspec), "replies": {}, "errors": {},
                               "codes": {}, "skipped": str(dspec.get("hidden_why") or "")}
        elif dspec is not None:
            # owner 2026-12-28 ~23:40: the disguised public half (shadow: never
            # raises; enforce: a judged model's infrastructure failure refuses)
            out["disguise"] = self._disguise_half(
                dspec, scored, faulted, need, dict(disguise_extra or {}), bars=bars,
                horizon=horizon, draws=draws, block_hash=block_hash, cap=cap, keep=keep)
        if disguise_retro is not None:
            # re-audit N3: the retro replay's own copies, pinned to its first
            # boundary and scored in time-boxed chunks across settlements
            out["disguise_retro"] = self._retro_half(
                disguise_retro, boundary=int(boundary), block_hash=block_hash, draws=draws,
                keep=keep, cap=cap, horizon=horizon, armed=armed)
        return idx, out

    def _disguise_half(self, spec: dict, scored: Sequence[str], faulted: Sequence[str],
                       need: Mapping[str, int], extra: Mapping[str, int], *, bars,
                       horizon: int, draws, block_hash: str, cap: int, keep: dict) -> dict:
        """Owner 2026-12-28 ~23:40 (:mod:`.lane_d_disguise`): every judged
        digest's scores on the settlement's disguised copies, then the extra
        models' (``{"spec", "replies", "errors", "codes"}``). A judged entry's
        own fault (a typed miner-fault code, or its public half faulted) is a
        reply with no finite score (the settlement closes it). Under
        ``enforce`` any other failure of a JUDGED digest refuses the inputs
        (``public_unavailable``, retried); extra models and shadow only
        record it."""
        from .lane_d_disguise import enforced, floor_digest, host_spec

        enforce = enforced(self.cfg.lane_d)
        ask = getattr(self._eval_host, "aug_scores", None)
        sent = host_spec(spec)
        # owner 2026-12-31 (the real-data guard): only the reference scores the
        # raw parents; every other model's call names its copy groups
        ref_dg, models_sent = floor_digest(self.cfg.lane_d), sent
        if sent.get("real_guard_k"):
            from .lane_d_disguise import all_groups_of

            # owner 2027-01-01: the confirmation draw's groups are scored too
            models_sent = {**sent, "score_groups": list(all_groups_of(self.cfg.lane_d, spec))}
        if spec.get("hidden") is None and spec.get("hidden_why") not in (None, "off"):
            log.warning("lane_d_disguise_hidden_off %s", spec.get("hidden_why"))
        replies: dict[str, dict] = {}
        errors: dict[str, str] = {}
        codes: dict[str, str] = {}
        order = list(scored) + [dg for dg in sorted(extra) if dg not in scored
                                and dg not in faulted]
        ctx = {**{str(k): int(v) for k, v in extra.items()},
               **{str(k): int(v) for k, v in need.items()}}
        for dg in order:
            if not callable(ask):
                errors[dg], codes[dg] = "the eval host cannot score aug windows", "unsupported"
                continue
            mine = sent if dg == ref_dg else models_sent
            ckey = self._dis_cache_key(dg, int(ctx[dg]), horizon, draws, block_hash, cap,
                                       keep, mine)
            got = self._dis_cache_load(block_hash, ckey)
            try:
                if got is None:
                    got = ask(dg, context=int(ctx[dg]), horizon=horizon, draws=draws,
                              block_hash=block_hash, max_channels=cap, keep=keep, aug=mine)
                    if isinstance(got, dict) and got.get("ok") \
                            and isinstance(got.get("rows"), list):
                        self._dis_cache_store(block_hash, ckey, got)
            except Exception as e:  # noqa: BLE001 — recorded (enforce: refused below)
                errors[dg], codes[dg] = f"{type(e).__name__}: {e}"[:300], "transport"
                continue
            if not isinstance(got, dict) or not got.get("ok") \
                    or not isinstance(got.get("rows"), list):
                codes[dg] = str((got or {}).get("code") or "malformed")
                errors[dg] = codes[dg] + ": " + str((got or {}).get("detail") or "")[:240]
                continue
            replies[dg] = got
            log.info("lane_d_disguise_scored digest=%s windows=%s families=%s", dg[:16],
                     got.get("windows"), (got.get("info") or {}).get("families"))
        template = next((replies[d] for d in scored if d in replies), None) \
            or next(iter(replies.values()), None)
        for dg in [*faulted, *[d for d in scored if d not in replies
                                and codes.get(d) in MINER_FAULT_CODES]]:
            # the entry's own fault: no finite score (closed checkpoint_fault);
            # owner review 2026-12-29: a BAR's own fault too (KING_D / the
            # house: its copies are then signed as its loss, never a refusal)
            if template is not None:
                replies[dg] = {**template, "rows": [{**r, "crps": None, "mase": None}
                                                    for r in template["rows"]]}
                errors.pop(dg, None)
        for dg, why in sorted(errors.items()):
            log.warning("lane_d_disguise_unscored digest=%s %s", dg[:16], why)
        if enforce:
            lost = [d for d in scored if d not in replies]
            ref = floor_digest(self.cfg.lane_d)
            if scored and ref is not None and ref not in replies:
                # owner 2026-12-29 ~13:00: the statistic is in Timestral units
                lost.append(ref)
            if lost:
                raise LaneDInputsError("public_unavailable",
                                       f"disguised public half: no scores for "
                                       f"{[d[:16] for d in lost]} ({errors.get(lost[0])})")
        return {"spec": dict(spec), "replies": replies, "errors": errors, "codes": codes}

    # owner review 2026-12-29 (the GPU budget): a disguise reply is kept on the
    # box per (digest, context, copies key), so a retried settlement never
    # re-forecasts a model it already has; only the boundary's own dir is kept
    def _dis_cache_dir(self, block_hash: str):
        from .lane_d_disguise import record_dir

        sp = getattr(self, "state_path", None)
        if not sp:
            return None
        return record_dir(sp) / "replies" / str(block_hash).lower().removeprefix("0x")[:24]

    @staticmethod
    def _dis_cache_key(dg, ctx, horizon, draws, block_hash, cap, keep, spec) -> str:
        import hashlib
        import json

        body = {"digest": str(dg), "context": int(ctx), "horizon": int(horizon),
                "draws": draws, "block_hash": str(block_hash), "cap": cap, "keep": keep,
                "spec": spec}
        return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()
                              ).hexdigest()

    def _dis_cache_load(self, block_hash: str, key: str) -> dict | None:
        import json

        d = self._dis_cache_dir(block_hash)
        if d is None:
            return None
        try:
            got = json.loads((d / f"{key}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return got if isinstance(got, dict) and got.get("ok") else None

    def _dis_cache_store(self, block_hash: str, key: str, reply: dict) -> None:
        import json
        import os
        import shutil

        d = self._dis_cache_dir(block_hash)
        if d is None:
            return
        try:
            if d.parent.is_dir():
                for old in d.parent.iterdir():
                    if old.is_dir() and old.name != d.name:
                        shutil.rmtree(old, ignore_errors=True)
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / f".{key}.tmp"
            tmp.write_text(json.dumps(reply, sort_keys=True), encoding="utf-8")
            os.replace(tmp, d / f"{key}.json")
        except (OSError, TypeError, ValueError) as e:
            log.warning("lane_d_disguise_cache_write_failed %s", type(e).__name__)

    def _retro_half(self, retro: tuple, *, boundary: int, block_hash: str, draws, keep,
                    cap: int, horizon: int, armed: Sequence[int]) -> dict:
        """Re-audit N3 (2026-12-29): the retro replay's scores, RESUMABLE. The
        copies are pinned to the retro's first boundary (its draws, block hash
        and 3-seed spec, :func:`.lane_d_disguise.retro_pin`); each settlement
        scores what is missing in chunks of ``disguise_retro_chunk_groups``
        copy groups per call, until ``disguise_retro_step_seconds`` of eval-host
        time (lock waits included) are spent; every reply is cached on the box
        per (digest, copies key, code version), so nothing is scored twice. The
        record is ``complete`` once every chain model and the reference have
        every group. Never raises."""
        import time

        from . import lane_d_disguise as LDD

        ld = self.cfg.lane_d
        models, absent = retro[0], retro[1]
        # re-audit 3 (H1-r): the kings already KEPT past the cap are never asked
        # again; previous failures are asked LAST (never starve the others)
        # re-audit 4 (N1): a king is skipped on its king_tries ONLY (run_retro's
        # keep set); fails.json only orders the asks
        tries = dict(retro[2]) if len(retro) > 2 else {}
        tries_cap = int(getattr(ld, "disguise_retro_max_attempts", 8))  # NOT `cap` (that is max_channels)
        fails = LDD.retro_fails(self.state_path)       # consecutive failed steps, ours
        ref = LDD.floor_digest(ld)
        rec: dict = {"replies": {}, "errors": {}, "codes": {}, "absent": dict(absent),
                     "complete": False, "pending": [], "fresh": 0}
        try:
            pin = LDD.retro_pin(self.state_path, ld, boundary=boundary, block_hash=block_hash,
                                draws=draws, keep=keep, cap=cap, horizon=horizon, armed=armed)
        except Exception as e:  # noqa: BLE001 — retried
            rec["error"] = f"pin: {type(e).__name__}"
            log.error("lane_d_disguise_retro_stuck boundary=%s cause=pin %s", boundary,
                      type(e).__name__)
            return rec
        if pin.get("error"):
            rec["error"] = str(pin["error"])
            log.error("lane_d_disguise_retro_stuck boundary=%s cause=%s", boundary,
                      rec["error"])
            return rec
        spec = dict(pin["spec"])
        rec.update(spec=spec, pin={"boundary": int(pin["boundary"]),
                                   "block_hash": str(pin["block_hash"])})
        groups = list(LDD.groups_of(ld, spec))
        size = max(1, int(getattr(ld, "disguise_retro_chunk_groups", 4)))
        chunks = [groups[i:i + size] for i in range(0, len(groups), size)]
        todo = {str(d): int(c) for d, c in models.items()
                if int(tries.get(str(d), 0)) < tries_cap}
        if ref is not None:
            todo[str(ref)] = int(LDD.floor_model(ld).context)
        rec["kept"] = sorted(str(d) for d in models if str(d) not in todo)
        ask = getattr(self._eval_host, "aug_scores", None)
        budget = float(getattr(ld, "disguise_retro_step_seconds", 2400))
        spent = last = 0.0
        order = sorted(todo, key=lambda d: (d != str(ref), int(fails.get(d, 0)) > 0
                                            or int(tries.get(d, 0)) > 0, d))
        # reaudit 1159e M1 residual: at the wall a step that cannot complete
        # would be discarded: no eval-host time is spent on it (unless the
        # measured work extends the wall, M4)
        mode = "enforce" if LDD.enforced(ld) else "shadow"
        prev = LDD.retro_work(self.state_path)
        n_wall = LDD.wall_peek(self.state_path, mode, boundary)
        wall = int(getattr(ld, "disguise_retro_max_boundaries", 4) or 4)
        if prev and n_wall >= wall and LDD.steps_needed(ld, prev) > 1 \
                and not LDD.wall_extended(ld, self.state_path, n_wall, mode=mode):
            log.error("lane_d_disguise_retro_stuck boundary=%s cause=wall: %d call(s) left "
                      "need %d steps; nothing scored at the wall", boundary,
                      int(prev.get("calls_left") or 0), LDD.steps_needed(ld, prev))
            ask = None
            rec["skipped"] = "wall"
        calls = 0
        call_s = 0.0
        left = 0
        for dg in order:
            got_rows: list = []
            done = True
            failed = False
            for ch in chunks:
                key = LDD.retro_cache_key(pin, dg, todo[dg], ch)
                hit = LDD.retro_cache_load(self.state_path, key)
                if hit is None and not failed and callable(ask) and spent + last <= budget:
                    t0 = time.monotonic()
                    try:
                        got = ask(dg, context=int(todo[dg]), horizon=int(pin["horizon"]),
                                  draws=pin["draws"], block_hash=str(pin["block_hash"]),
                                  max_channels=int(pin["cap"]), keep=pin["keep"],
                                  aug={**spec, "score_groups": list(ch)})
                    except Exception as e:  # noqa: BLE001 — retried next step
                        got = {"ok": False, "code": "transport", "detail": type(e).__name__}
                    took = time.monotonic() - t0
                    y = float(getattr(self, "_retro_yield_s", 0.0) or 0.0)
                    if y > 0.0:
                        time.sleep(y)               # lane B's turn between chunks
                        took += y
                    spent += took
                    last = max(last, took)
                    if isinstance(got, dict) and got.get("ok") \
                            and isinstance(got.get("rows"), list):
                        LDD.retro_cache_store(self.state_path, key, got)
                        hit = got
                        rec["fresh"] += 1           # re-audit 4: scored this step
                        # audit 1163 B3: only a COMPLETED scoring call measures
                        # the work (a fast failure would make it look short)
                        calls += 1
                        call_s += time.monotonic() - t0 - y
                    else:
                        code = str((got or {}).get("code") or "malformed")
                        rec["codes"][dg] = code
                        rec["errors"][dg] = code + ": " + str(
                            (got or {}).get("detail") or "")[:200]
                        if code == "aug_failed" and "aug_no_cut" in rec["errors"][dg]:
                            # the eval host lost the pinned cut: the retro starts
                            # over on fresh copies (never mixes two copy sets);
                            # re-audit 3 (M-a): an infra try (run_retro counts it)
                            log.error("lane_d_disguise_retro_stuck boundary=%s cause=cut_lost "
                                      "(re-pinned next step)", boundary)
                            LDD.clear_retro_pin(self.state_path)
                            rec["error"] = "cut lost (re-pinned)"
                            return rec
                        if code in RETRO_OWN_FAULT_CODES and dg != ref:
                            # the king's own fault: its copies are non-finite.
                            # re-audit 3 (M-b): an ingest refusal under TODAY's
                            # contract is not (its crown was under its own rules):
                            # retried, kept past the cap
                            hit = {"ok": True, "rows": [], "fault": code}
                            rec["fresh"] += 1
                        else:
                            failed = True       # this digest waits for the next step
                if hit is None:
                    done = False
                    left += 1
                    continue
                got_rows += list(hit.get("rows") or [])
                if hit.get("fault"):
                    rec["codes"][dg] = str(hit["fault"])
            if failed:
                fails[dg] = int(fails.get(dg, 0)) + 1
            elif done:
                fails.pop(dg, None)
            if done:
                rec["replies"][dg] = {"ok": True, "rows": got_rows}
            else:
                rec["pending"].append(dg)
        faults = [d for d, c in rec["codes"].items() if c in RETRO_OWN_FAULT_CODES
                  and d in rec["replies"]]
        if faults:
            tmpl = next((rec["replies"][d] for d in sorted(rec["replies"]) if d not in faults),
                        None)
            for d in faults:
                rec["replies"][d] = {"ok": True, "rows": [
                    {**r, "crps": None, "mase": None} for r in (tmpl or {}).get("rows") or []]}
        LDD.retro_fails_store(self.state_path, fails)
        rec["complete"] = not rec["pending"]
        rec["seconds"] = round(spent, 1)
        # reaudit 1159e M4: the measured work (the wall reads it)
        spc = call_s / calls if calls else float(prev.get("sec_per_call") or 0.0)
        rec["calls_left"], rec["sec_per_call"] = int(left), round(spc, 3)
        LDD.retro_work_store(self.state_path, {"pin": int(pin["boundary"]), "calls_left": left,
                                               "sec_per_call": spc,
                                               "fresh": int(rec["fresh"])})
        log.warning("lane_d_disguise_retro_progress boundary=%s pinned=%s complete=%s "
                    "pending=%d absent=%d seconds=%.0f", boundary, pin["boundary"],
                    rec["complete"], len(rec["pending"]), len(absent), spent)
        return rec

    def _floor_need(self) -> dict[str, int]:
        """The floor reference on the live windows (``disguise_floor_live``)."""
        from .lane_d_disguise import disguise_on, floor_model

        ld = self.cfg.lane_d
        m = floor_model(ld) if disguise_on(ld) and getattr(ld, "disguise_floor_live",
                                                           False) else None
        if m is None:
            return {}
        from ..shared.aug_panel import panel_id

        return {panel_id(m): int(m.context)}

    def _disguise_extra(self, state: Mapping, house: Mapping, armed: Sequence[int],
                        boundary: int | None = None) -> dict[str, int]:
        """``{digest: context}`` of the models the disguised copies are scored
        for besides the judged ones (:meth:`_public`): the floor reference and,
        while the retro replay runs (shadow: always; enforce: until applied),
        every model of the crown chain at its effective context. Nothing at a
        ``boundary`` already settled (dry run 2026-12-29: a re-call re-scored
        the floor and re-fetched purged kings; the persisted report is
        returned, nothing is scored). Never raises."""
        from .lane_d_disguise import disguise_on, floor_model

        ld = self.cfg.lane_d
        if not disguise_on(ld):
            return {}
        if boundary is not None and already_settled(state, int(boundary)):
            return {}
        out: dict[str, int] = {}
        try:
            from ..shared.aug_panel import panel_id

            m = floor_model(ld)
            if m is not None:
                out[panel_id(m)] = int(m.context)
        except Exception as e:  # noqa: BLE001 — the extras are never a refusal
            log.warning("lane_d_disguise_extra_failed %s: %s", type(e).__name__, e)
        return out

    def _retro_models(self, state: Mapping, house: Mapping, armed: Sequence[int],
                      boundary: int | None = None) -> tuple | None:
        """``(models {digest: context}, absent {digest: why})`` of the crown
        chain while the retro replay runs (:func:`.lane_d_disguise.retro_runs`),
        else None (and the retro's pin and replies are cleared). Re-audit N2: a
        chain king that cannot be asked (no armed context at or below its own)
        is RECORDED absent, never silently left out. Never raises."""
        from .lane_d_disguise import chain_digests, clear_retro_pin, crown_index, retro_runs

        ld = self.cfg.lane_d
        try:
            if boundary is not None and already_settled(state, int(boundary)):
                return None
            if not retro_runs(state, ld, state_path=self.state_path, boundary=boundary):
                clear_retro_pin(self.state_path)
                return None
            from ..eval.lane_d_scorer import effective_context

            arm = [int(c) for c in armed]
            houses = {str(state["house"]["digest"]), str(house["digest"])}
            hctx = (effective_context(HOUSE_TRAINED_CONTEXT, arm)
                    if any(c <= HOUSE_TRAINED_CONTEXT for c in arm) else min(arm))
            records = state.get("entries") or {}
            models: dict[str, int] = {}
            absent: dict[str, str] = {}
            for dg in chain_digests(crown_index(self.state_path)):
                rec = records.get(dg)
                if dg in houses or rec is None:
                    models[dg] = int(hctx)
                elif any(c <= int(rec["context"]) for c in arm):
                    models[dg] = int(effective_context(int(rec["context"]), arm))
                else:
                    absent[dg] = f"no armed context <= its {int(rec['context'])}"
                    log.error("lane_d_disguise_retro_absent digest=%s %s", dg[:16],
                              absent[dg])
            from .lane_d_disguise import retro_tries

            return models, absent, retro_tries(state, ld, self.state_path)
        except Exception as e:  # noqa: BLE001 — the retro is retried, never a refusal
            log.error("lane_d_disguise_retro_stuck models failed %s: %s", type(e).__name__, e)
            return {}, {"*": f"{type(e).__name__}"}

    def _aug_half(self, spec: dict, digests: Sequence[str], need: Mapping[str, int], *,
                  horizon: int, draws, block_hash: str, cap: int, keep: dict) -> dict:
        """Owner 2026-12-26: every digest's aug reply (``{"spec", "replies":
        {digest: reply}, "errors": {digest: reason}}``). Shadow-safe: a host
        failure is that digest's ``errors`` entry, never an exception."""
        ask = getattr(self._eval_host, "aug_scores", None)
        replies: dict[str, dict] = {}
        errors: dict[str, str] = {}
        for dg in digests:
            if not callable(ask):
                errors[dg] = "the eval host cannot score aug windows"
                continue
            try:
                got = ask(dg, context=int(need[dg]), horizon=horizon, draws=draws,
                          block_hash=block_hash, max_channels=cap, keep=keep, aug=spec)
            except Exception as e:  # noqa: BLE001 — shadow: recorded, never raised
                errors[dg] = f"{type(e).__name__}: {e}"[:300]
                continue
            if not isinstance(got, dict) or not got.get("ok") \
                    or not isinstance(got.get("rows"), list):
                errors[dg] = str((got or {}).get("code") or "malformed") + ": " + \
                    str((got or {}).get("detail") or "")[:240]
                continue
            replies[dg] = got
            sec = got.get("seconds") or {}
            log.info("lane_d_aug_scored digest=%s windows=%s build_s=%s forecast_s=%s "
                     "families=%s", dg[:16], got.get("windows"), sec.get("build"),
                     sec.get("forecast"), (got.get("info") or {}).get("families"))
        for dg, why in sorted(errors.items()):
            log.warning("lane_d_aug_unscored digest=%s %s", dg[:16], why)
        return {"spec": dict(spec), "replies": replies, "errors": errors}

    # ── W-OFFBOX: the settlement's pool phase on the eval host ──────────────

    def _offloaded(self, reader: Any, b: int, entries: list[dict], boundary_ts: int,
                   uid_of: dict, house: dict, state: dict) -> LaneDInputs:
        """The inputs with nothing of the pools in this process: the pins are
        checked for shape, the eval host is verified (W4 handshake), the
        public half is asked as before, and ``pool_phase`` is the
        :class:`HostJudge` the settlement calls with its judge request. The
        eval host then loads the pins from its own copy (re-hashed against
        each pin), cuts the windows, forecasts and scores them, and returns
        the judged record."""
        pins = self._pins(b)
        armed = self._armed()
        ctxs = tuple(armed["armed_contexts"])
        bands = bands_on(self.cfg.lane_d)
        bound_lo = self._bound_lo(entries, state) if bands else None
        need, bars = self._needed(entries, state, house, ctxs)
        ident, host = self._hello(b)
        self._eval_identity = {"git_head": str(getattr(ident, "git_head", "") or ""),
                               "package_hash": str(getattr(ident, "package_hash", "") or "")}
        self._score_ns = self._namespace(ident, host)
        if not callable(getattr(self._eval_host, "settle", None)):
            raise LaneDInputsError("forecasts_unavailable",
                                   "settle_on_host: the eval host cannot settle")
        live, pub_need = self._judged(b, need, entries, state, house, boundary_ts, uid_of,
                                      armed)
        # owner 2026-12-26: the augmentation guard's spec (None when off)
        from .lane_d_aug import aug_request

        aug = aug_request(self.cfg.lane_d, contexts=ctxs)
        # the adaptive guard's surprise check is for a KING_D that is not the house
        kd = str(state["king"]["digest"])
        public_indexes, public_scores = self._public(
            reader, b, pub_need, bars, ctxs, aug=aug,
            king=None if kd == str(house.get("digest")) else kd,
            disguise_extra=self._disguise_extra(state, house, ctxs, b),
            disguise_retro=self._retro_models(state, house, ctxs, b))
        # the bench host sweeps at every needed context (the gate's held
        # candidates are not forecast, but they are swept)
        set_contexts = getattr(self._bench_host, "set_contexts", None)
        if callable(set_contexts):
            set_contexts(dict(need))
        try:
            block_hash = str(reader.block_hash(b))
        except Exception as e:  # noqa: BLE001 — the channel pick's input
            raise LaneDInputsError("chain_unavailable",
                                   f"boundary {b} block hash unreadable ({e})") from e
        host_ns = None
        if host is not None:
            from .lane_d_score_cache import namespace

            host_ns = namespace(host["identity"], ident.package_hash)
        cap = int(getattr(getattr(self.cfg, "generator", None), "max_channels", 1) or 1)
        # 2026-12-24 incident: a held candidate is re-gated without a duel, so
        # it is not in ``live``; the eval host still scores it on the guard
        # set (``guard_need``), else its guard result is None and every
        # re-gate holds (it could never crown).
        # The guard compares each candidate with KING_D, so KING_D needs its
        # context too: a settlement that duels nothing has an empty ``live``
        # and the king was left out (settlement 9794700, guard still None).
        from .lane_d import held_gate_digests

        held = held_gate_digests(state, self.cfg.lane_d, b)
        gate_dgs = [*held, str(state["king"]["digest"])] if held else []
        guard_need = {dg: int(need[dg]) for dg in gate_dgs if dg in need and dg not in live}
        judge = HostJudge(self._eval_host, boundary=b, pins=[
            {"snapshot": Path(p["dir"]).name, "sha256": str(p["sha256"])} for p in pins],
            need=live, bars=bars, cap=cap, bound_lo=bound_lo, block_hash=block_hash,
            pinned={"king_d": str(state["king"]["digest"]), "house": str(house["digest"])},
            armed=[int(c) for c in ctxs], score_ns=host_ns,
            # a re-call at a settled boundary judges nothing: no guard bundle
            guard=(None if already_settled(state, b)
                   else self._guard_request(b, block_hash, ctxs)),
            # dry run 2026-12-29: a re-call at a settled boundary scores no
            # floor reference either (settle_lane_d returns the persisted report)
            guard_need=guard_need,
            floor_need={} if already_settled(state, b) else self._floor_need(),
            history_mask=history_mask_active(self.cfg.lane_d, b))
        dirs = [Path(p["dir"]) for p in pins]
        return LaneDInputs(pool_dir=dirs[-1], entries=entries, forecasts=RemoteForecasts(live),
                           uid_of=uid_of, house=house, prior_pool_dirs=tuple(dirs[:-1]),
                           armed=armed, boundary_ts=boundary_ts, channel_block_hash=None,
                           host=host, eval_identity=self._eval_identity,
                           public_indexes=public_indexes, public_scores=public_scores,
                           pool_phase=judge)

    def _guard_request(self, b: int, block_hash: str, ctxs) -> dict | None:
        """Owner 2026-12-07/08: have the archive host draw and pack the eval
        pool guard bundle for boundary ``b`` (each window cut to the longest
        armed context plus the horizon) and pipe it to the eval host
        (:func:`~.lane_d_guard.prepare_guard`); ``None`` when the guard is off."""
        from .lane_d_guard import guard_on, prepare_guard

        ld = self.cfg.lane_d
        if not guard_on(ld):
            return None
        vm = self._guard_vm
        relay = getattr(self._eval_host, "put_guard_stream", None)
        if vm is None or not callable(relay):
            return prepare_guard(pack=None, relay=None)
        max_points = max(int(c) for c in ctxs) + int(ld.horizon)
        return prepare_guard(
            pack=lambda: vm.pack(boundary=int(b), block_hash=block_hash, cfg=ld,
                                 max_points=max_points),
            relay=lambda meta: relay(vm.cat_argv(str(meta["path"])), str(meta["sha256"])))

    @staticmethod
    def _fault(ids: list[str], horizon: int, per: list[int] | None = None) -> dict:
        """A faulted entry's record: malformed (non-finite) on every window, so
        ``forecast_ok`` is ``False`` and the settlement closes it as
        ``checkpoint_fault``."""
        per = per or [1] * len(ids)
        return {wid: np.full((horizon, N_LEVELS) if k == 1 else (k, horizon, N_LEVELS), np.nan)
                for wid, k in zip(ids, per, strict=True)}

    # ── one settlement's inputs ─────────────────────────────────────────────

    def __call__(self, boundary: int) -> LaneDInputs:
        b = int(boundary)
        if self._cfg_at is not None:
            try:
                self.cfg = self._cfg_at(b)
            except Exception as e:  # noqa: BLE001 — no config: no inputs (fail closed)
                raise LaneDInputsError("not_active", f"config at {b} unavailable ({e})") from e
        if not self.cfg.lane_d.active(b):
            raise LaneDInputsError("not_active", f"lane D does not settle at {b}")
        reader = self._reader()
        entries = self._entries(reader, b)
        # rev6.14 (a): the boundary block's on-chain Timestamp.Now, the same on
        # every validator; the judging start is applied against it (never a
        # guessed or local time).
        try:
            boundary_ts = int(reader.block_timestamp(b))
        except Exception as e:  # noqa: BLE001 — never a guessed time
            self._readers.pop(threading.get_ident(), None)
            raise LaneDInputsError("boundary_ts_unreadable",
                                   f"boundary block {b} timestamp unreadable ({e})") from e
        uid_of = self._uid_of(reader)
        house = self._house()
        state = self._state(house)
        if self._settle_on_host:
            return self._offloaded(reader, b, entries, boundary_ts, uid_of, house, state)
        pools = self._pools(b)
        armed = self._armed()
        ctxs = tuple(armed["armed_contexts"])
        windows = self._windows(pools, b, bound_lo=(self._bound_lo(entries, state)
                                                    if bands_on(self.cfg.lane_d) else None))
        need, bars = self._needed(entries, state, house, ctxs)
        live, pub_need = self._judged(b, need, entries, state, house, boundary_ts, uid_of,
                                      armed)
        forecasts, host = self._forecasts(live, bars, windows, state, house, ctxs, b)
        public_indexes, public_scores = self._public(
            reader, b, pub_need, bars, ctxs,
            disguise_extra=self._disguise_extra(state, house, ctxs, b),
            disguise_retro=self._retro_models(state, house, ctxs, b))
        # W3b6a: the bench host sweeps each digest at the context it is
        # forecast at (the same map, once per settlement).
        set_contexts = getattr(self._bench_host, "set_contexts", None)
        if callable(set_contexts):
            set_contexts(dict(need))
        dirs = [d for d, _ in pools]
        return LaneDInputs(pool_dir=dirs[-1], entries=entries, forecasts=forecasts,
                           uid_of=uid_of, house=house, prior_pool_dirs=tuple(dirs[:-1]),
                           armed=armed, boundary_ts=boundary_ts,
                           channel_block_hash=self.channel_block_hash,
                           host=host, eval_identity=getattr(self, "_eval_identity", None),
                           public_indexes=public_indexes, public_scores=public_scores)


def build_lane_d_inputs(cfg: Any, *, state_dir, intake_state_dir,
                        chain_factory: Callable[[], Any], pool, eval_host, house_pointer,
                        house_signer_ss58: str, readiness: Callable[[], bytes],
                        t7: Callable[[], bytes], bench_host: Callable | None = None,
                        expected_identity=None, scoring_envs=None,
                        score_cache=None, public_indexes: Mapping | None = None,
                        cfg_at: Callable[[int], Any] | None = None,
                        always: bool = False, settle_on_host: bool = False,
                        box_pool_budget_bytes: int = BOX_POOL_BUDGET_BYTES,
                        guard_vm=None
                        ) -> LaneDInputsSource | None:
    """The lane D inputs source for ``cfg`` (the full ``ChainConfig``), or
    ``None`` while ``[lane_d] from_block = 0`` (nothing is called, read or
    created). Building an armed source reads nothing. ``readiness`` / ``t7``
    (rev6.6) return the pinned ``laned_readiness/1`` / ``laned_t7/1``
    document bytes, read once per settlement (:class:`DocumentFile`).
    ``scoring_envs`` (rev6.18 B5) is the qualified scoring environment list
    and ``score_cache`` the B6
    :class:`~cascade.validator.lane_d_score_cache.ScoreCache` (production
    passes both, :func:`load_inputs_services`). ``always`` / ``cfg_at``
    (containment, owner 2026-11-24): built unarmed too, inert until the
    config in force at a boundary arms lane D. ``settle_on_host`` (W-OFFBOX,
    production): the pool phase runs on the eval host (``eval_host.settle``);
    without it the pools load in this process, refused above
    ``box_pool_budget_bytes`` on disk."""
    if not always and int(getattr(getattr(cfg, "lane_d", None), "from_block", 0) or 0) <= 0:
        return None
    return LaneDInputsSource(cfg, state_dir=state_dir, intake_state_dir=intake_state_dir,
                             chain_factory=chain_factory, pool=pool, eval_host=eval_host,
                             house_pointer=house_pointer, house_signer_ss58=house_signer_ss58,
                             readiness=readiness, t7=t7, bench_host=bench_host,
                             expected_identity=expected_identity,
                             scoring_envs=scoring_envs, score_cache=score_cache,
                             public_indexes=public_indexes, cfg_at=cfg_at,
                             settle_on_host=settle_on_host,
                             box_pool_budget_bytes=box_pool_budget_bytes,
                             guard_vm=guard_vm)


# ── the production collaborators ─────────────────────────────────────────────

POOL_PINS_SCHEMA = "lane-d-pool-pins/1"


class DocumentFile:
    """A pinned evidence document (rev6.6: ``laned_readiness/1``,
    ``laned_t7/1``): ``doc()`` is the file's bytes, re-read at every call so
    an update arms a variant at the next settlement without a restart (the
    signed report pins the bytes used by sha256). Any defect raises (the
    source's ``readiness_unavailable`` / ``t7_unavailable``)."""

    def __init__(self, path):
        self.path = Path(path)

    def __call__(self) -> bytes:
        return self.path.read_bytes()


class PinFilePool:
    """The W6d pins from an operator-maintained JSON file, re-read at every
    call: ``{"schema": "lane-d-pool-pins/1", "pins": [{"dir", "sha256",
    "from_block"}]}``, oldest first. ``pool(boundary)`` is every pin with
    ``from_block <= boundary``, in file order; a relative ``dir`` is relative
    to the file. Any defect raises (the source's ``pool_unavailable``)."""

    def __init__(self, path):
        self.path = Path(path)

    def __call__(self, boundary: int) -> list[dict]:
        doc = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict) or doc.get("schema") != POOL_PINS_SCHEMA \
                or not isinstance(doc.get("pins"), list):
            raise ValueError(f"{self.path} is not a {POOL_PINS_SCHEMA} file")
        out = []
        for pin in doc["pins"]:
            if (not isinstance(pin, dict) or not isinstance(pin.get("dir"), str)
                    or not isinstance(pin.get("sha256"), str)
                    or not _is_int(pin.get("from_block"))):
                raise ValueError(f"{self.path}: malformed pin {pin!r}")
            if pin["from_block"] <= int(boundary):
                out.append({"dir": self.path.parent / pin["dir"], "sha256": pin["sha256"]})
        return out


class VaultGetGrants:
    """W4 presigned GET grants (``{"hotkey", "digest", "manifest_url",
    "files"}``) for intake entries, so the eval host can prefetch a cache
    miss without any credential. ``grant(digest)`` is ``None`` for a digest
    no intake row names (the house and a lane A checkpoint are not in the
    vault: the eval host must already hold them)."""

    def __init__(self, vault, *, vault_prefix: str, intake_state_dir,
                 expires_seconds: int = 3600):
        self._vault = vault
        self.vault_prefix = vault_prefix
        self.intake_state_dir = Path(intake_state_dir)
        self.expires_seconds = int(expires_seconds)

    def _row(self, digest: str) -> dict | None:
        from ..lane_d.service import QUEUE_FILENAME

        path = self.intake_state_dir / QUEUE_FILENAME
        if not path.exists():
            return None
        doc = json.loads(path.read_text(encoding="utf-8"))
        # ``retired``: closed rows a resubmit of the same hotkey replaced (a
        # crowned king's checkpoint stays fetchable after its hotkey resubmits).
        rows = [r for r in [*doc.get("entries", []), *doc.get("retired", [])]
                if isinstance(r, dict) and r.get("digest") == digest]
        return sorted(rows, key=lambda r: str(r.get("hotkey")))[0] if rows else None

    def _url(self, key: str) -> str:
        from ..lane_d.storage import check_key

        return str(self._vault().generate_presigned_url(
            "get_object", Params={"Bucket": self._vault.bucket, "Key": check_key(key)},
            ExpiresIn=self.expires_seconds, HttpMethod="GET"))

    def __call__(self, digest: str) -> dict | None:
        from ..lane_d.intake import MANIFEST_OBJECT
        from ..lane_d.service import entry_prefix

        row = self._row(digest)
        if row is None or not isinstance(row.get("files"), dict):
            return None
        prefix = entry_prefix(self.vault_prefix, str(row["hotkey"]), digest)
        grant = {"hotkey": str(row["hotkey"]), "digest": digest,
                 "manifest_url": self._url(prefix + MANIFEST_OBJECT),
                 "files": {name: self._url(prefix + name) for name in sorted(row["files"])}}
        if row.get("sealed"):
            grant = sealed_grant(grant, row["sealed"], sorted(row["files"]))
        return grant


# The ``manifest_url`` of a sealed entry's grant: not a URL, so a pod still
# running pre-2026-12-26 code fails its manifest fetch as ``fetch_failed``
# (checkpoint_unavailable: never charged to the miner) instead of reading
# ciphertext as a bad checkpoint.
SEALED_MANIFEST_MARKER = "sealed:cascade-entry/1"


def sealed_grant(grant: dict, sealed: Mapping, names, *, entry_key=None) -> dict:
    """``grant`` for a sealed entry (owner 2026-12-26): the box derives each
    file's AES key from the header the intake recorded at ready, with its
    private entry key (``$CASCADE_ENTRY_KEY_FILE``; ``entry_key`` in tests),
    and the grant carries ONLY those per-file keys (``sealed.keys``) with
    the real manifest URL; the private key never leaves the box. The grant
    travels to the eval pod on the request's stdin, like the presigned URLs:
    never logged, never written to a file. Raises when the box holds no key
    or the row has no headers (no grant: the pod scores only from its
    cache, ``checkpoint_unavailable``)."""
    from ..shared.entry_crypt import SCHEME, EntryCryptError, Header, box_entry_key

    headers = sealed.get("headers") if isinstance(sealed, Mapping) else None
    if sealed.get("scheme") != SCHEME or not isinstance(headers, Mapping) \
            or set(headers) != set(names):
        raise EntryCryptError("decrypt_failed", "the intake row has no sealed headers")
    key = entry_key if entry_key is not None else box_entry_key()
    keys = {n: key.file_key(Header.parse(bytes.fromhex(str(headers[n])))).hex()
            for n in sorted(names)}
    return {**grant, "manifest_url": SEALED_MANIFEST_MARKER,
            "sealed": {"scheme": SCHEME, "manifest_url": grant["manifest_url"], "keys": keys}}


# The eval host bounds its own request (``timeout -k`` grace, seconds) and
# serialises the GPU requests on one lock under the cache root (see
# :meth:`SSHEvalHost.remote_command`).
REMOTE_KILL_GRACE_S = 30
REMOTE_LOCK_NAME = ".lane_d_eval.lock"
# Owner 2026-12-26: the private-checkpoint purge's bound (seconds; it waits on
# the eval lock behind an orphaned request at most this long).
PURGE_TIMEOUT_S = 300.0



# str.splitlines' line boundaries (\r\n is \r then \n: an empty piece between).
_LINE_BREAKS = ("\n", "\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028",
                "\u2029")
_NON_SPACE = re.compile(r"\S")


def last_output_line(text: str) -> str | None:
    """``[ln for ln in text.splitlines() if ln.strip()][-1]`` (``None`` when
    no line is blank-free) without splitting a 177 MB reply into a list of
    copies (2026-12-26): line ends are found from the end; ``\\S`` is
    ``str.strip``'s whitespace rule (both are ``Py_UNICODE_ISSPACE``)."""
    end = len(text)
    while end > 0:
        start = max(text.rfind(c, 0, end) for c in _LINE_BREAKS) + 1
        if _NON_SPACE.search(text, start, end):
            return text[start:end]
        end = start - 1
    return None


STDERR_TAIL_CHARS = 600
STDERR_FATAL_CHARS = 900


def stderr_excerpt(raw: bytes | None) -> str:
    """What of an eval-host request's stderr goes into its error: the last
    ``STDERR_TAIL_CHARS`` characters and, when the interpreter died of a
    fatal error, the part of faulthandler's dump that says why: the
    ``Fatal Python error`` line and the frames of the thread that crashed
    (``Current thread``; the start of the dump when no thread is marked).
    The dump lists every thread and runs to pages; its tail alone is another
    thread's idle frames, and on 2026-11-28 that hid a segfault for five
    retries."""
    text = (raw or b"").decode("utf-8", "replace")
    tail = text[-STDERR_TAIL_CHARS:]
    at = text.find("Fatal Python error")
    if at < 0 or len(text) - at <= STDERR_TAIL_CHARS:
        return tail
    line = text[at:].split("\n", 1)[0]
    cur = text.find("Current thread", at)
    frames = text[cur if cur >= 0 else at + len(line):][:STDERR_FATAL_CHARS].strip()
    return f"{line} | {frames} [...] {tail}"


class SSHEvalHost:
    """The lane D eval host over SSH: ``hello()`` and ``forecast(...)`` run
    ``python -m cascade.eval.lane_d_forecasts`` on the first ``[[host]]`` of
    ``hosts_path`` (``host_name`` picks one by name), re-read at every hello;
    the forecasts that follow go to the host that answered it. The request
    carries the histories only (each cut to its last ``context`` points when
    finite: the scorer reads no more), the eval host's cache pins and, on a
    cache miss, the entry's presigned GET grant."""

    def __init__(self, hosts_path, *, cache_dir: str, budget_bytes: int, contexts,
                 host_name: str = "", device: str = "cuda", timeout_s: float = 3600.0,
                 grants: Callable[[str], dict | None] | None = None,
                 run: Callable | None = None, public_root: str = "",
                 public_cache_dir: str = "", public_cache_budget_bytes: int = 0,
                 pool_root: str = "", score_cache_dir: str = ""):
        self.hosts_path = Path(hosts_path)
        # W-OFFBOX: the host's own pool_d copy (<pool_root>/<snapshot>/, the
        # box's pins re-hashed there) and its B6 score cache.
        self.pool_root = str(pool_root or "")
        self.score_cache_dir = str(score_cache_dir or "")
        # rev6.18 A3 (F4): a LOCAL public mirror root ON the eval host; empty =
        # the Hippius mirror (owner 2026-11-24, #894: the eval host fetches only
        # the drawn series, behind its Lium-volume cache).
        self.public_root = str(public_root or "")
        self.public_cache_dir = str(public_cache_dir or "")
        self.public_cache_budget_bytes = int(public_cache_budget_bytes or 0)
        self.host_name = host_name
        self.cache_dir = cache_dir
        self.budget_bytes = int(budget_bytes)
        self.contexts = tuple(int(c) for c in contexts)
        self.device = device
        self.timeout_s = float(timeout_s)
        self._grants = grants
        self._run = run or subprocess.run
        self._host = None
        self._pinned: dict[str, str] = {}

    def _resolve(self):
        from ..trainer.remote import load_hosts

        hosts = load_hosts(self.hosts_path)
        if self.host_name:
            hosts = [h for h in hosts if h.name == self.host_name]
        else:
            hosts = [h for h in hosts if h.stage in ("any", "final")]
        if not hosts:
            raise RuntimeError(f"{self.hosts_path}: no lane D eval host "
                               f"{self.host_name or '(any/final stage)'}")
        return hosts[0]

    def remote_command(self, host, args: list[str], timeout_s: float | None = None, *,
                       module: str = "cascade.eval.lane_d_forecasts") -> str:
        """The remote shell command of one eval-host request.

        A local ``subprocess.run(timeout=)`` kills only the local ``ssh``; the
        remote ``lane_d_forecasts`` would keep running and every retry would
        add another one on the GPU (three were piled up on the 4090 on
        2026-11-27). So the remote process is bounded ON the host by
        ``timeout -k 30 <T-30>`` (``T`` = ``eval_timeout_seconds``: it is gone
        by the time the local call gives up), and a ``forecast`` / ``public``
        request takes an exclusive ``flock`` on ``<cache_dir>/.lane_d_eval.lock``
        inside that bound, so a retry waits for (and outlives) an orphan, never
        runs beside it. ``hello`` (no GPU, no cache) takes no lock."""
        env = ""
        if host.cuda_device is not None:
            env = f"CUDA_VISIBLE_DEVICES={shlex.quote(host.cuda_device)} "
        limit = self.timeout_s if timeout_s is None else float(timeout_s)
        bound = max(1, int(limit) - REMOTE_KILL_GRACE_S)
        argv = ["timeout", "-k", str(REMOTE_KILL_GRACE_S), str(bound)]
        prep = ""
        if args and args[0] != "hello":
            lock = f"{self.cache_dir.rstrip('/') or '/'}/{REMOTE_LOCK_NAME}"
            prep = f"mkdir -p {shlex.quote(self.cache_dir)} && "
            argv += ["flock", lock]
        argv += [host.remote_python, "-m", module, *args]
        return (f"cd {shlex.quote(host.workdir)} && {prep}{env}"
                + " ".join(shlex.quote(a) for a in argv))

    def _ssh(self, host, args: list[str], payload: bytes,
             timeout_s: float | None = None, *,
             module: str = "cascade.eval.lane_d_forecasts") -> str:
        from ..trainer.remote import build_ssh_argv

        limit = self.timeout_s if timeout_s is None else float(timeout_s)
        cmd = self.remote_command(host, args, timeout_s=limit, module=module)
        proc = self._run(build_ssh_argv(host, cmd), input=payload, capture_output=True,
                         timeout=limit, check=False)
        if proc.returncode == 124:
            raise RuntimeError(f"{host.name}: lane D eval host request timed out on the host "
                               f"(timeout {max(1, int(limit) - REMOTE_KILL_GRACE_S)}s)")
        err = stderr_excerpt(proc.stderr)
        if proc.returncode != 0:
            raise RuntimeError(f"{host.name}: lane D eval host exited {proc.returncode}: {err}")
        lines = [ln for ln in (proc.stdout or b"").decode("utf-8").splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError(f"{host.name}: lane D eval host answered nothing: {err}")
        return lines[-1]

    def hello(self) -> dict:
        host = self._resolve()
        self._host = None
        # retro P4: re-sync the eval host onto this release BEFORE the W4
        # handshake (which still fails closed on any remaining difference)
        from ..shared.release_fp import ReleaseSyncFailed, ReleaseUnreachable, ensure_release

        try:
            ensure_release(host, role="lane-d-eval")
        except (ReleaseSyncFailed, ReleaseUnreachable) as e:
            raise RuntimeError(f"{host.name}: {e}") from e
        doc = json.loads(self._ssh(host, ["hello"], b""))
        self._host = host
        return doc

    def purge(self, keep) -> dict:
        """Owner 2026-12-26: delete every checkpoint in the host's cache that
        is not in ``keep`` (the public digests; live leases are kept by the
        host). Runs under the eval lock (never beside a forecast) and needs
        no hello first (the settlement-start purge runs before one). Returns
        the host's :data:`~cascade.eval.lane_d_cache.PURGE_SCHEMA` reply;
        raises when the host does not confirm it."""
        from ..eval.lane_d_cache import PURGE_SCHEMA

        host = self._host or self._resolve()
        args = ["purge", "--cache-dir", self.cache_dir, "--budget-bytes",
                str(self.budget_bytes)]
        for dg in sorted(set(keep)):
            args += ["--keep", str(dg)]
        reply = json.loads(self._ssh(host, args, b"", timeout_s=PURGE_TIMEOUT_S,
                                     module="cascade.eval.lane_d_cache"))
        if not isinstance(reply, dict) or reply.get("schema") != PURGE_SCHEMA:
            raise RuntimeError(f"{host.name}: not a {PURGE_SCHEMA} reply")
        return reply

    def set_pinned(self, *, king_d: str, house: str) -> None:
        """KING_D and the house: the eval host's cache never evicts them."""
        self._pinned = {"king_d": king_d, "house": house}

    def set_armed(self, contexts) -> None:
        """rev6.6: the settlement's armed set, sent from now on as the
        request's ``contexts`` (the eval host's ``declared_context`` gate)."""
        self.contexts = tuple(int(c) for c in contexts)

    @staticmethod
    def _cut(history, context: int) -> np.ndarray:
        h = np.asarray(history, dtype=np.float64)
        if not (h.ndim == 2 and h.shape[0] > 1):
            h = h.reshape(-1)
        # rev6.18 A4 (F2): a (C, L) history is cut along time, every channel alike.
        return h[..., -context:] if h.shape[-1] > context and np.isfinite(h).all() else h

    def forecast(self, digest: str, *, context: int, horizon: int, windows) -> np.ndarray:
        host = self._host
        if host is None:
            raise RuntimeError("lane D eval host: forecast before a matching hello")
        wins = list(windows)
        grant = None
        if self._grants is not None:
            try:
                grant = self._grants(digest)
            except Exception as e:  # noqa: BLE001 — a cache hit still scores; a miss fails closed
                log.warning("lane D entry %s: no presigned grant (%s); the eval host scores "
                            "it only from its cache", digest[:16], e)
        meta = {"schema": REQUEST_SCHEMA, "digest": digest, "context": int(context),
                "horizon": int(horizon), "contexts": list(self.contexts),
                "window_ids": [w["window_id"] for w in wins], "pinned": dict(self._pinned),
                "grant": grant}
        payload = encode_request(meta, [self._cut(w["history"], int(context)) for w in wins])
        args = ["forecast", "--cache-dir", self.cache_dir, "--budget-bytes",
                str(self.budget_bytes), "--device", self.device]
        if host.chain_toml:
            args += ["--chain-toml", host.chain_toml]
        reply = json.loads(self._ssh(host, args, payload))
        if not isinstance(reply, dict) or reply.get("schema") != REPLY_SCHEMA:
            raise RuntimeError(f"{host.name}: not a {REPLY_SCHEMA} reply")
        if not reply.get("ok"):
            raise LaneDForecastError(str(reply.get("code")), str(reply.get("detail") or ""))
        return np.asarray(reply["quantiles"], dtype=np.float64)


    def put_guard_stream(self, src_argv: list[str], sha256: str) -> None:
        """Owner 2026-12-08: pipe one guard bundle from ``src_argv`` (the
        archive host's ``cat``) straight into this host's ``guard-put``: one
        OS pipe, nothing held in the box's memory; the host refuses bytes
        that do not hash to ``sha256``."""
        from ..trainer.remote import build_ssh_argv

        host = self._host
        if host is None:
            raise RuntimeError("lane D eval host: guard-put before a matching hello")
        cmd = self.remote_command(host, ["guard-put", "--cache-dir", self.cache_dir,
                                         "--sha256", str(sha256)])
        src = subprocess.Popen(src_argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            proc = subprocess.run(build_ssh_argv(host, cmd), stdin=src.stdout,
                                  capture_output=True, timeout=self.timeout_s, check=False)
        finally:
            src.stdout.close()
            src_rc = src.wait(timeout=60)
        if src_rc != 0:
            raise RuntimeError(f"guard archive host: cat exited {src_rc}: "
                               f"{stderr_excerpt(src.stderr.read() if src.stderr else b'')}")
        if proc.returncode != 0:
            raise RuntimeError(f"{host.name}: guard-put exited {proc.returncode}: "
                               f"{stderr_excerpt(proc.stderr)}")
        lines = [ln for ln in (proc.stdout or b"").decode("utf-8").splitlines() if ln.strip()]
        got = json.loads(lines[-1]) if lines else None
        if not isinstance(got, dict) or got.get("sha256") != sha256:
            raise RuntimeError(f"lane D eval host: guard-put answered {got!r}")

    def settle(self, request: dict) -> dict:
        """W-OFFBOX: one settlement's pool phase on the host (``settle``
        request, JSON both ways): the host loads the pins from ``pool_root``,
        cuts the windows, forecasts every needed digest (its prefetch cache,
        each cache miss with its presigned GET grant, added here) and judges
        them; the reply is the judged record. Bounded on the host like a
        forecast, at ``eval_timeout_seconds`` per needed digest (the same
        total as the per-digest calls it replaces)."""
        host = self._host
        if host is None:
            raise RuntimeError("lane D eval host: settle before a matching hello")
        if not self.pool_root:
            raise RuntimeError("lane D eval host: settle needs eval_pool_root")
        grants = {}
        for dg in sorted({**(request.get("guard_need") or {}), **(request.get("need") or {})}):
            grant = None
            if self._grants is not None:
                try:
                    grant = self._grants(dg)
                except Exception as e:  # noqa: BLE001 — a cache hit still scores
                    log.warning("lane D entry %s: no presigned grant (%s); the eval host "
                                "scores it only from its cache", dg[:16], e)
            grants[dg] = grant
        args = ["settle", "--cache-dir", self.cache_dir, "--budget-bytes",
                str(self.budget_bytes), "--device", self.device, "--pool-root", self.pool_root]
        if self.score_cache_dir:
            args += ["--score-cache-dir", self.score_cache_dir]
        if host.chain_toml:
            args += ["--chain-toml", host.chain_toml]
        body = {**request, "grants": grants}
        limit = self.timeout_s * max(1, len(request.get("need") or {}))

        def write(fp) -> None:
            # json.dumps(body, sort_keys=True).encode("utf-8"), byte for byte,
            # one piece at a time (cascade.shared.json_stream)
            from ..shared.json_stream import iter_json_bytes

            for piece in iter_json_bytes(body, sort_keys=True):
                fp.write(piece)

        def release() -> None:
            # 2026-12-26 (memory): the judge request's prior state is on the
            # wire; nothing on the box reads it again (lane_d.remote_judge).
            judge = request.get("judge")
            if isinstance(judge, dict):
                judge.pop("state", None)

        line = self._ssh_spooled(host, args, write, timeout_s=limit, release=release)
        # 2027-01-01 (memory): the reply carries the posterior state; equal
        # strings share one object (the same values, ~1/5 of the parse held)
        from ..shared.json_stream import shared_strings_hook

        return json.loads(line, object_pairs_hook=shared_strings_hook())

    def _ssh_spooled(self, host, args: list[str], write: Callable[[Any], None], *,
                     timeout_s: float, release: Callable[[], None] | None = None) -> str:
        """:meth:`_ssh` for a request and a reply each the size of the lane D
        state (``settle``: 177 MB of JSON each way, 2026-12-26). With the real
        ``subprocess.run`` the request is written by ``write(fp)`` into a temp
        file that is the ssh's stdin and the reply goes to a temp file, so
        neither the payload bytes, nor the captured stdout, its decoded copy
        and its split lines sit in this process; ``release()`` runs once the
        request is spooled, before the host is called. An injected ``run``
        (tests) gets the same bytes as ``input=``. The answer is the same:
        the last non-blank stdout line (:func:`last_output_line`), the same
        errors."""
        from ..trainer.remote import build_ssh_argv

        cmd = self.remote_command(host, args, timeout_s=float(timeout_s))
        argv = build_ssh_argv(host, cmd)
        if self._run is not subprocess.run:
            buf = io.BytesIO()
            write(buf)
            payload = buf.getvalue()
            del buf
            if release is not None:
                release()
            proc = self._run(argv, input=payload, capture_output=True, timeout=timeout_s,
                             check=False)
            del payload
            text = self._checked_stdout(host, proc, proc.stdout, timeout_s)
        else:
            with tempfile.TemporaryFile(prefix="lane_d_settle_req.") as req, \
                    tempfile.TemporaryFile(prefix="lane_d_settle_out.") as out:
                write(req)
                req.flush()
                req.seek(0)
                if release is not None:
                    release()
                proc = subprocess.run(argv, stdin=req, stdout=out, stderr=subprocess.PIPE,
                                      timeout=timeout_s, check=False)
                out.seek(0)
                text = self._checked_stdout(host, proc, out.read(), timeout_s)
        line = last_output_line(text)
        del text
        if line is None:
            raise RuntimeError(f"{host.name}: lane D eval host answered nothing: "
                               f"{stderr_excerpt(proc.stderr)}")
        return line

    @staticmethod
    def _checked_stdout(host, proc, raw: bytes | None, timeout_s: float) -> str:
        """:meth:`_ssh`'s exit checks; then the stdout ``raw`` as text."""
        if proc.returncode == 124:
            raise RuntimeError(f"{host.name}: lane D eval host request timed out on the host "
                               f"(timeout {max(1, int(timeout_s) - REMOTE_KILL_GRACE_S)}s)")
        if proc.returncode != 0:
            raise RuntimeError(f"{host.name}: lane D eval host exited {proc.returncode}: "
                               f"{stderr_excerpt(proc.stderr)}")
        return (raw or b"").decode("utf-8")

    def public_scores(self, digest: str, *, context: int, horizon: int, draws,
                      block_hash: str, max_channels: int, keep: dict | None = None) -> dict:
        """rev6.18 A3 (F4): ``digest``'s per-window scores on the public
        ``draws``, read and scored on the eval host (``public`` request, JSON;
        the drawn window list only): from the Hippius mirror by default, from
        a local mirror when ``eval_public_root`` is set."""
        from ..eval.lane_d_forecasts import PUBLIC_REPLY_SCHEMA, PUBLIC_REQUEST_SCHEMA

        host = self._host
        if host is None:
            raise RuntimeError("lane D eval host: public scores before a matching hello")
        grant = None
        if self._grants is not None:
            try:
                grant = self._grants(digest)
            except Exception as e:  # noqa: BLE001 — a cache hit still scores
                log.warning("lane D entry %s: no presigned grant (%s)", digest[:16], e)
        meta = {"schema": PUBLIC_REQUEST_SCHEMA, "digest": digest, "context": int(context),
                "horizon": int(horizon), "contexts": list(self.contexts),
                "max_channels": int(max_channels), "block_hash": block_hash,
                "draws": list(draws), "pinned": dict(self._pinned), "grant": grant,
                # owner 2026-11-30: the size rule (the host forecasts only the
                # judged set; an older host ignores the field)
                **({"keep": dict(keep)} if keep is not None else {})}
        args = ["public", "--cache-dir", self.cache_dir, "--budget-bytes",
                str(self.budget_bytes), "--device", self.device]
        if self.public_root:
            args += ["--public-root", self.public_root]
        if self.public_cache_dir:
            args += ["--public-cache-dir", self.public_cache_dir]
        if self.public_cache_budget_bytes > 0:
            args += ["--public-cache-budget-bytes", str(self.public_cache_budget_bytes)]
        if host.chain_toml:
            args += ["--chain-toml", host.chain_toml]
        reply = json.loads(self._ssh(host, args, json.dumps(meta, sort_keys=True).encode()))
        if not isinstance(reply, dict) or reply.get("schema") != PUBLIC_REPLY_SCHEMA:
            raise RuntimeError(f"{host.name}: not a {PUBLIC_REPLY_SCHEMA} reply")
        if not reply.get("ok"):
            raise LaneDForecastError(str(reply.get("code")), str(reply.get("detail") or ""))
        return {"scores": reply.get("scores"), "dropped": reply.get("dropped")}

    def aug_scores(self, digest: str, *, context: int, horizon: int, draws, block_hash: str,
                   max_channels: int, keep: dict | None, aug: dict) -> dict:
        """Owner 2026-12-26 (the augmentation guard, :mod:`.lane_d_aug`):
        ``digest``'s scores on the settlement's aug copies of the public half,
        one ``aug`` request after its ``public`` one (the same draws, context
        and keep rule; the host builds the copies once per settlement from
        its cut public windows alone, owner 2026-12-28). Returns the host's
        ``lane-d-aug-reply/1``
        record, ``ok`` or not; raises only on a transport failure."""
        from .lane_d_aug import AUG_COMMAND_SCHEMA, AUG_REPLY_SCHEMA

        host = self._host
        if host is None:
            raise RuntimeError("lane D eval host: aug scores before a matching hello")
        grant = None
        # an honest panel model (owner 2026-12-28 21:40) is no miner checkpoint: no grant
        if self._grants is not None and not str(digest).startswith("honest:"):
            try:
                grant = self._grants(digest)
            except Exception as e:  # noqa: BLE001 — a cache hit still scores
                log.warning("lane D entry %s: no presigned grant (%s)", digest[:16], e)
        meta = {"schema": AUG_COMMAND_SCHEMA, "digest": digest, "context": int(context),
                "horizon": int(horizon), "contexts": list(self.contexts),
                "max_channels": int(max_channels), "block_hash": block_hash,
                "draws": list(draws), "pinned": dict(self._pinned), "grant": grant,
                **({"keep": dict(keep)} if keep is not None else {}), "aug": dict(aug)}
        args = ["aug", "--cache-dir", self.cache_dir, "--budget-bytes",
                str(self.budget_bytes), "--device", self.device]
        if self.public_root:
            args += ["--public-root", self.public_root]
        if self.public_cache_dir:
            args += ["--public-cache-dir", self.public_cache_dir]
        if self.public_cache_budget_bytes > 0:
            args += ["--public-cache-budget-bytes", str(self.public_cache_budget_bytes)]
        if self.pool_root:
            args += ["--pool-root", self.pool_root]
        if host.chain_toml:
            args += ["--chain-toml", host.chain_toml]
        reply = json.loads(self._ssh(host, args, json.dumps(meta, sort_keys=True).encode()))
        if not isinstance(reply, dict) or reply.get("schema") != AUG_REPLY_SCHEMA:
            raise RuntimeError(f"{host.name}: not a {AUG_REPLY_SCHEMA} reply")
        return reply


def default_eval_score_cache_dir(eval_cache_dir: str) -> str:
    """The eval host's B6 forecast cache when ``eval_score_cache_dir`` is
    not set (2026-12-26): ``lane_d_score_cache`` beside the checkpoint cache
    root (``/root/lane_d_cache`` -> ``/root/lane_d_score_cache``). Outside
    the root, so the private-checkpoint purge never touches it and the
    cache's open-time sweep never takes a namespace for an entry. A settle
    retry (after the start purge removed its challengers) reads the digests
    already forecast from it and fetches no checkpoint for them."""
    root = posixpath.normpath(str(eval_cache_dir).rstrip("/") or "/")
    return posixpath.join(posixpath.dirname(root), "lane_d_score_cache")


INPUTS_FILE_KEYS = ("intake_state_dir", "pool_pins", "house_pointer", "house_signer_ss58",
                    "eval_hosts", "eval_host_name", "eval_cache_dir", "eval_cache_budget_bytes",
                    "eval_device", "eval_timeout_seconds", "grant_expires_seconds",
                    "readiness", "t7", "bench_hosts", "public_indexes", "eval_public_root",
                    "eval_public_cache_dir", "eval_public_cache_budget_bytes",
                    "scoring_envs", "score_cache_dir",
                    # W-OFFBOX (2026-11-28)
                    "eval_pool_root", "eval_score_cache_dir", "box_pool_budget_bytes",
                    # owner 2026-12-08: the guard archive host (builder VM)
                    "guard_vm_hosts", "guard_vm_root")
_REQUIRED_KEYS = ("intake_state_dir", "pool_pins", "house_pointer", "house_signer_ss58",
                  "eval_hosts", "eval_cache_dir", "eval_cache_budget_bytes", "readiness", "t7")


# The start-up vault check is waited for this long at most (seconds): a slow
# or dead gateway never holds the validator's start longer.
VAULT_PROBE_WAIT_S = 20.0


def report_vault_readable(vault, prefix: str) -> bool:
    """Whether the validator's vault key can read the vault (one
    ``VaultClient.probe_read``), logged: ``lane_d_vault_unreadable`` (ERROR)
    when the key is refused or no key pair is usable, since every entry's
    presigned GET grant would then fail on the eval host;
    ``lane_d_vault_probe_failed`` (WARNING) when the gateway did not answer
    and nothing is known. Never raises; logs env names only."""
    from ..lane_d import hippius_vault as hv

    try:
        vault.probe_read(prefix)
        used = " / ".join(vault.credential_env())
    except hv.VaultProbeError as e:
        if e.kind != "unavailable":
            log.error("lane_d_vault_unreadable: the validator's vault key cannot read bucket "
                      "%s (%s): lane D entries would fail their pod fetch. Set %s / %s to a "
                      "key that reads it (unset, %s / %s is used)", vault.bucket, e,
                      hv.VAULT_ACCESS_KEY_ENV, hv.VAULT_SECRET_KEY_ENV, hv.ACCESS_KEY_ENV,
                      hv.SECRET_KEY_ENV)
            return False
        why = e.detail
    except Exception as e:  # noqa: BLE001 — a start-up check never stops the validator
        why = type(e).__name__
    else:
        log.info("lane D vault: bucket %s is readable with %s", vault.bucket, used)
        return True
    log.warning("lane_d_vault_probe_failed: could not check that the validator's vault key "
                "reads bucket %s (%s); not verified", vault.bucket, why)
    return False


def _probe_vault_at_load(vault, prefix: str) -> None:
    """:func:`report_vault_readable` once, on its own daemon thread, waited
    for at most :data:`VAULT_PROBE_WAIT_S` (it still logs when it ends)."""
    t = threading.Thread(target=report_vault_readable, args=(vault, prefix), daemon=True,
                         name="lane-d-vault-probe")
    t.start()
    t.join(VAULT_PROBE_WAIT_S)


def load_inputs_services(cfg: Any, path) -> dict:
    """The production collaborators of :func:`build_lane_d_inputs` from the
    operator's TOML file at ``path`` (names and locations only; the vault
    credentials stay in the env)::

        intake_state_dir = "/abs/lane_d_intake"     # the intake's --state-dir
        pool_pins = "/abs/pool_d_pins.json"         # PinFilePool
        house_pointer = "/abs/house_pointer.json"   # the W5f signed pointer
        house_signer_ss58 = "5..."                  # its pinned signer
        eval_hosts = "/abs/lane_d_eval_hosts.toml"  # [[host]] (trainer.remote)
        eval_host_name = ""                         # optional: pick a host by name
        eval_cache_dir = "/root/lane_d_cache"       # the W15 cache root ON the host
        eval_cache_budget_bytes = 200000000000
        eval_device = "cuda"                        # optional
        eval_timeout_seconds = 3600                 # optional, per SSH call
        grant_expires_seconds = 3600                # optional, presigned GET lifetime
        readiness = "/abs/laned_readiness.json"     # rev6.6: laned_readiness/1 (DocumentFile)
        t7 = "/abs/t7.json"                         # rev6.6: laned_t7/1 pod evidence
        bench_hosts = "/abs/lane_d_bench_hosts.toml"  # optional (W3b6a): [[host]] bench pod
        eval_public_root = "/root/lane_d_public"    # optional (rev6.18 F4): a LOCAL public
                                                    # mirror ON the host; absent = the Hippius
                                                    # mirror (deploy/laned/public_mirror.toml)
        eval_public_cache_dir = "/workspace/lane_d_public_cache"  # optional: the host's public
        eval_public_cache_budget_bytes = 600000000000             # blob cache (Lium volume)
        public_indexes = { gift_eval_pretrain = "/abs/idx/gift", rmisc = "/abs/idx/rmisc" }
                                                    # rev6.18 F4: the W6p indexes on the box
                                                    # (`laned_public_mirror.py fetch-index`)
        scoring_envs = "/abs/scoring_envs.toml"   # optional (rev6.18 B5): default the
                                                  # release's deploy/laned/scoring_envs.toml
        score_cache_dir = "/abs/lane_d_score_cache"  # optional (B6): no cache without it
        eval_pool_root = "/root/lane_d_pool_d"    # W-OFFBOX (production): the host's copy of
                                                  # the pinned snapshots (<root>/<snapshot>/);
                                                  # set = the pool phase runs ON the host
        eval_score_cache_dir = "/root/lane_d_score_cache"  # optional: the host's B6 cache
                                                  # (default: lane_d_score_cache beside
                                                  # eval_cache_dir, outside the purge)
        box_pool_budget_bytes = 67108864          # optional: the in-process load cap
        guard_vm_hosts = "/abs/lane_d_guard_vm.toml"  # optional (owner 2026-12-08): [[host]]
                                                  # (trainer.remote) of the guard archive host
                                                  # (the pool_d builder VM); its workdir holds
                                                  # code/ and the python runs the pack
        guard_vm_root = "/home/shadeform/guard_pool"  # the rebuilt eval pool archive there

    The vault key is checked once here (:func:`report_vault_readable`): a key
    that cannot read ``[lane_d_ops] vault_bucket`` is one ERROR line
    (``lane_d_vault_unreadable``), never a refusal to load.

    Returns the keyword arguments. ``bench_host`` is the W3b6a
    :class:`~cascade.validator.lane_d_bench_host.SSHBenchHost` on
    ``bench_hosts`` (sharing the eval cache dir / budget layout and the
    grants), or ``None`` without the key: a crowning candidate then holds.
    Raises :class:`LaneDInputsConfigError`."""
    p = Path(path)
    try:
        raw = tomllib.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise LaneDInputsConfigError(f"lane D inputs file {p}: {e}") from e
    unknown = sorted(set(raw) - set(INPUTS_FILE_KEYS))
    missing = [k for k in _REQUIRED_KEYS if k not in raw]
    if unknown or missing:
        raise LaneDInputsConfigError(f"lane D inputs file {p}: unknown keys {unknown}, "
                                     f"missing keys {missing}")
    strs = [k for k in INPUTS_FILE_KEYS if k in raw and not k.endswith(("_bytes", "_seconds"))
            and k != "public_indexes"]
    bad = [k for k in strs if not isinstance(raw[k], str) or (k != "eval_host_name"
                                                             and not raw[k])]
    nums = [k for k in ("eval_cache_budget_bytes", "eval_timeout_seconds",
                        "grant_expires_seconds", "eval_public_cache_budget_bytes",
                        "box_pool_budget_bytes") if k in raw]
    bad += [k for k in nums if not _is_int(raw[k]) or raw[k] <= 0]
    pidx = raw.get("public_indexes", {})
    if not isinstance(pidx, dict) or not all(isinstance(v, str) and v for v in pidx.values()):
        bad.append("public_indexes")
    if bad:
        raise LaneDInputsConfigError(f"lane D inputs file {p}: bad values for {sorted(bad)}")
    from ..lane_d.hippius_vault import VaultClient, VaultEndpoint
    from ..shared.config.lane_d_ops import lane_d_ops_config

    try:
        ops = lane_d_ops_config(cfg)
    except ValueError as e:
        raise LaneDInputsConfigError(f"[lane_d_ops]: {e}") from e
    vault = VaultClient(VaultEndpoint.from_storage(cfg.storage, bucket=ops.vault_bucket))
    _probe_vault_at_load(vault, f"{ops.vault_prefix}/")
    intake = Path(raw["intake_state_dir"])
    grants = VaultGetGrants(vault, vault_prefix=ops.vault_prefix, intake_state_dir=intake,
                            expires_seconds=int(raw.get("grant_expires_seconds", 3600)))
    host = SSHEvalHost(raw["eval_hosts"], cache_dir=raw["eval_cache_dir"],
                       budget_bytes=raw["eval_cache_budget_bytes"],
                       contexts=cfg.lane_d.contexts,
                       host_name=raw.get("eval_host_name", "") or ops.eval_host,
                       device=raw.get("eval_device", "cuda"),
                       timeout_s=float(raw.get("eval_timeout_seconds", 3600)), grants=grants,
                       public_root=raw.get("eval_public_root", ""),
                       public_cache_dir=raw.get("eval_public_cache_dir", ""),
                       public_cache_budget_bytes=int(raw.get("eval_public_cache_budget_bytes", 0)),
                       pool_root=raw.get("eval_pool_root", ""),
                       score_cache_dir=(raw.get("eval_score_cache_dir")
                                        or default_eval_score_cache_dir(raw["eval_cache_dir"])))
    from ..shared.config.lane_d import ScoringEnvError, load_scoring_envs

    try:
        envs = load_scoring_envs(raw.get("scoring_envs") or None)
    except ScoringEnvError as e:
        raise LaneDInputsConfigError(f"lane D inputs file {p}: {e}") from e
    score_cache = None
    if raw.get("score_cache_dir"):
        from .lane_d_score_cache import ScoreCache

        score_cache = ScoreCache(raw["score_cache_dir"])
    bench = None
    if raw.get("bench_hosts"):
        from .lane_d_bench_host import HouseSidecarSource, SSHBenchHost, bench_settings

        # the house has no vault grant: the bench host builds it from the
        # house pointer's sidecar (the eval host's house_source build step)
        bench = SSHBenchHost(raw["bench_hosts"], cache_dir=raw["eval_cache_dir"],
                             budget_bytes=raw["eval_cache_budget_bytes"], grants=grants,
                             house_sources=HouseSidecarSource(raw["house_pointer"]),
                             settings=bench_settings(cfg))
    return {"intake_state_dir": intake, "pool": PinFilePool(raw["pool_pins"]),
            "eval_host": host, "house_pointer": Path(raw["house_pointer"]),
            "house_signer_ss58": raw["house_signer_ss58"], "bench_host": bench,
            "readiness": DocumentFile(raw["readiness"]), "t7": DocumentFile(raw["t7"]),
            "public_indexes": {str(k): Path(v) for k, v in pidx.items()},
            "scoring_envs": envs, "score_cache": score_cache,
            "settle_on_host": bool(raw.get("eval_pool_root")),
            "box_pool_budget_bytes": int(raw.get("box_pool_budget_bytes",
                                                 BOX_POOL_BUDGET_BYTES)),
            "guard_vm": (GuardVM(raw["guard_vm_hosts"], raw.get("guard_vm_root")
                                 or "/home/shadeform/guard_pool")
                         if raw.get("guard_vm_hosts") else None)}


class GuardVM:
    """Owner 2026-12-08: the guard archive host (the pool_d builder VM) over
    SSH. ``pack`` runs :func:`~.lane_d_guard.pack_main` there (niced, bounded)
    and returns its JSON; ``cat_argv`` is the ssh argv that streams one packed
    bundle to stdout (relayed by :meth:`SSHEvalHost.put_guard_stream`)."""

    def __init__(self, hosts_path, root: str, *, timeout_s: float = 600.0, run=subprocess.run):
        self.hosts_path = hosts_path
        self.root = str(root)
        self.timeout_s = float(timeout_s)
        self._run = run

    def _host(self):
        from ..trainer.remote import load_hosts

        hosts = load_hosts(self.hosts_path)
        if not hosts:
            raise RuntimeError(f"{self.hosts_path}: no guard archive host")
        return hosts[0]

    def pack(self, *, boundary: int, block_hash: str, cfg, max_points: int) -> dict:
        from ..trainer.remote import build_ssh_argv

        host = self._host()
        bound = max(1, int(self.timeout_s) - REMOTE_KILL_GRACE_S)
        args = ["pack", "--root", self.root, "--out-dir", f"{self.root}/bundles",
                "--boundary", str(int(boundary)), "--block-hash", str(block_hash),
                "--windows", str(int(cfg.guard_windows)),
                "--per-feed", str(int(cfg.guard_per_feed)),
                "--max-block", str(int(cfg.guard_pool_max_block)),
                "--horizon", str(int(cfg.horizon)), "--max-points", str(int(max_points))]
        cmd = (f"cd {shlex.quote(host.workdir)} && PYTHONPATH=code timeout -k "
               f"{REMOTE_KILL_GRACE_S} {bound} nice -n 19 ionice -c3 "
               + " ".join(shlex.quote(a) for a in
                          [host.remote_python, "-P", "-m", "cascade.validator.lane_d_guard",
                           *args]))
        proc = self._run(build_ssh_argv(host, cmd), capture_output=True,
                         timeout=self.timeout_s, check=False)
        lines = [ln for ln in (proc.stdout or b"").decode("utf-8").splitlines() if ln.strip()]
        if proc.returncode not in (0, 3) or not lines:
            raise RuntimeError(f"guard archive host: pack exited {proc.returncode}: "
                               f"{stderr_excerpt(proc.stderr)}")
        return json.loads(lines[-1])

    def cat_argv(self, path: str) -> list[str]:
        from ..trainer.remote import build_ssh_argv

        if not path.startswith(self.root.rstrip("/") + "/"):
            raise RuntimeError(f"guard bundle {path!r} is outside {self.root}")
        return build_ssh_argv(self._host(), f"cat {shlex.quote(path)}")


__all__ = ["BOX_POOL_BUDGET_BYTES", "INPUTS_ERROR_CODES", "SETTLE_REPLY_SCHEMA",
           "SETTLE_REQUEST_SCHEMA", "DocumentFile", "GuardVM", "HostJudge", "LaneDInputsConfigError",
           "LaneDInputsError", "LaneDInputsSource", "PinFilePool", "RemoteForecasts",
           "SSHEvalHost", "VaultGetGrants", "already_settled", "build_lane_d_inputs",
           "default_eval_score_cache_dir", "forecast_windows",
           "load_inputs_services", "pinned_windows", "pool_dir_bytes",
           "report_vault_readable"]
