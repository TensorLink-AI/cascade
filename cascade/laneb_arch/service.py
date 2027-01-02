"""Track A on the box: plan jobs for a settlement and run one job end to end
(stdlib + numpy; the box never imports miner code or torch).

``plan_jobs`` (per settlement, before the boundary): for each revealed arch
entry, oldest reveal first — skip it when it already has a conclusive
verdict against the sitting bar, when its eval delay has not passed, when
its hotkey / coldkey already has an open job (rate limit), or when lane B's
own draw for it holds fewer than the floors (it simply waits; no pod is
rented for a job that could only be inconclusive). Otherwise it creates the
job ``(settlement, entry, bar)``.

Every settlement the caller re-reads the CURRENT lane D king (its digest,
reveal time, weights -> the parameter cap, :func:`.config.lane_d_param_cap`)
and the ``[lane_d]`` timing in force (:func:`.config.timing_in_force`), and
passes them in; ``plan_jobs`` pins the draw (pool sha256, seed, window-id
hash) and the cap on each job, and plans the arch king's DEFENCE job (its
re-check against the current lane D king) when a king sits.

With a pinned reference (owner 2026-12-21, ``[lane_b_arch.reference]``,
``Bar.reference_digest``) the reference replaces the lane D king as the
geometry base, the parameter-cap base, the wall reference (the pod's
``ref/``) and the bar while the slot is vacant; no defence is planned and a
challenger to a sitting arch king only has to beat that king.

``run_job`` drives one job through the ledger stages, emitting one
cascade-ops event per stage, and ALWAYS terminates the pod it rented
(``finally``); a restart re-attaches to a running job's recorded pod.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import logging
import math
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import SLOT
from . import pod_scores as PS
from .artifact import ArtifactRefused, check_entry
from .aug_adaptive import AUGX
from .augment import DECOY_FRACTION, augment_windows
from .augment import HALF as AUG
from .config import (
    ArchConfig,
    ConsensusTerms,
    Timing,
    effective_pins,
    lane_d_cut,
    reference_files,
    timing_in_force,
)
from .crown import sitting_bar
from .disguise import HALF as DIS
from .events import emit
from .handshake import HandshakeRefused, check_hello
from .jobs import Ledger, defence_key, is_defence, job_key
from .pod import PodHandle, PodInfraError, PodProvider, Transport
from .pod_job import REPLY_SCHEMA, REQUEST_SCHEMA
from .side import SIDE_SCHEMA, SideLeak, side_request
from .stats import (
    JobFailed,
    LazyRows,
    apply_aug_guard,
    aug_guard,
    crown_alpha,
    defence_verdict,
    entry_fault_verdict,
    entry_forecast_problem,
    judge,
    judge_both,
    score_half,
    take,
    unpack,
    verdict_row,
    window_h,
    window_shapes,
)
from .windows import (
    audit_indices,
    draw,
    draw_seed,
    judging_open,
    opaque_ids,
    series_key,
    window_ids_sha256,
)

_log = logging.getLogger("cascade.laneb_arch")


@dataclass(frozen=True)
class ArchEntry:
    """One revealed arch entry (intake adapter output)."""

    hotkey: str
    coldkey: str
    uid: int
    reveal_ts: int
    entry_dir: Path
    entry_digest: str


@dataclass
class Bar:
    """The base checkpoint (always the wall reference) and the sitting arch
    king.

    ``lane_d_dir`` / ``lane_d_context`` / ``lane_d_reveal_ts`` hold the BASE
    checkpoint the pod's ``ref/`` slot gets: the current lane D king, or,
    when ``reference_digest`` is set (owner 2026-12-21,
    ``[lane_b_arch.reference]``), the pinned reference (then
    ``lane_d_digest`` is "", the reveal ts is 0 and there is no re-check
    against the lane D king)."""

    lane_d_digest: str
    lane_d_dir: Path
    lane_d_context: int
    lane_d_reveal_ts: int
    arch_dir: Path | None = None
    arch_context: int = 0
    arch_reveal_ts: int = 0
    reference_digest: str = ""
    reference_label: str = ""


def _ref(bar) -> str:
    """The bar's pinned reference digest, "" under the lane D king rule
    (also for a duck-typed bar without the field)."""
    return str(getattr(bar, "reference_digest", "") or "")


def _base_pins(bar: Bar, *, param_cap: int, base_params: int) -> dict:
    """The base checkpoint's plan-time pins (and row provenance): the lane D
    king's digest and element count, or the pinned reference's."""
    if _ref(bar):
        return {"reference_digest": _ref(bar), "param_cap": int(param_cap),
                "reference_params": int(base_params)}
    return {"lane_d_digest": str(bar.lane_d_digest), "param_cap": int(param_cap),
            "lane_d_king_params": int(base_params)}


@dataclass
class JobContext:
    state: object
    persist: Callable[[], None]
    cfg: ArchConfig
    terms: ConsensusTerms
    bar: Bar
    contexts: tuple[int, ...]
    horizon: int                            # fixed-rule default; a band window scores at its own h
    base_moe: dict
    param_cap: int
    pyramid_sha256: str
    expected_git_head: str
    expected_package_hash: str
    provider: PodProvider
    transport: Callable[[PodHandle], Transport]
    code_bundle: Callable[[], tuple[bytes, str]]
    live: Sequence[Mapping]                 # lane B eligible live candidates (windows.eligible_live)
    public: Sequence[Mapping]               # public candidates (windows.public_candidates)
    block_hash: str
    work: Path
    extra: dict = field(default_factory=dict)
    pool_sha256: str = ""                   # the pool_d snapshot the live candidates came from
    timing: Timing | None = None            # timing_in_force at this settlement (None = knobs)
    lane_d_params: int = 0                  # the CURRENT lane D king's element count
    # the box-side heavy steps (request build; pull + score) of a boundary's
    # PARALLEL jobs take this lock one job at a time, so N judge pods never
    # multiply the 4-core / 7 GB box's RSS (None = no sibling jobs)
    box_lock: object = None
    # the augmentation guard's parent candidates (owner 2026-12-27): from the
    # public suites the settlement did NOT draw (bench_public.
    # aug_windows_from_suites); () = the public candidates the half left
    aug_public: Sequence[Mapping] = ()
    # 2026-12-28 (box memory): the job's live candidates with its drawn
    # windows in full, fetched from the eval host when the attempt starts
    # (Dispatcher.fetch_job_windows); ``live`` then holds the planning stubs
    # only. None = ``live`` is already the full list
    fetch_live: Callable[[], Sequence[Mapping]] | None = None
    # owner 2026-12-31: the boundary's artifact.CheckCache (the plan-time
    # check, reused when the entry's files are unchanged); None = check_entry
    artifact_cache: object = None


def _box(ctx) -> contextlib.AbstractContextManager:
    lock = getattr(ctx, "box_lock", None)
    return lock if lock is not None else contextlib.nullcontext()


# ── planning ────────────────────────────────────────────────────────────────


def _timing(cfg: ArchConfig, timing: Timing | None) -> Timing:
    return timing if timing is not None else timing_in_force(cfg, None)


def live_draw(live: Sequence[Mapping], cfg: ArchConfig, *, settlement: int, block_hash: str,
              entry_digest: str, king_digest: str, timing: Timing | None = None,
              taken: set | None = None) -> list[Mapping]:
    """Lane B's own live draw (one window per series; per-source cap from
    the timing in force)."""
    return draw(live, cfg.live_windows,
                seed=draw_seed(settlement=settlement, block_hash=block_hash,
                               entry_digest=entry_digest, king_digest=king_digest, half="live"),
                per_source_cap=_timing(cfg, timing).per_source_cap, taken=taken)


def draw_pins(live_ws: Sequence[Mapping], *, settlement: int, block_hash: str,
              entry_digest: str, king_digest: str, pool_sha256: str) -> dict:
    """The replayable draw identity (REVIEW lesson 5)."""
    return {"pool_sha256": str(pool_sha256),
            "draw_seed": draw_seed(settlement=settlement, block_hash=block_hash,
                                   entry_digest=entry_digest, king_digest=king_digest,
                                   half="live"),
            "window_ids_sha256": window_ids_sha256(live_ws)}


def floors_met(ws: Sequence[Mapping], terms: ConsensusTerms) -> bool:
    return (len(ws) >= terms.min_target_windows
            and len({str(w.get("source") or "") for w in ws}) >= terms.min_target_clusters)


def plan_jobs(state, entries: Sequence[ArchEntry], *, settlement: int, boundary_ts: int,
              block_hash: str, bar: Bar, cfg: ArchConfig, terms: ConsensusTerms,
              live_for: Callable[[ArchEntry, int | None], Sequence[Mapping]],
              bond_ok: Callable[[ArchEntry], bool] | None = None,
              timing: Timing | None = None, pool_sha256: str = "",
              param_cap: int = 0, lane_d_params: int = 0,
              defence_live: Sequence[Mapping] | None = None,
              king_hotkey: str = "", king_uid: int = 0,
              registered: Mapping[str, str] | None = None,
              entry_ok: Callable[[ArchEntry], bool] | None = None) -> list[str]:
    """Create this settlement's jobs; returns their keys. ``live_for(entry,
    t_king)`` gives the entry's lane B eligible live candidates;
    ``defence_live`` the candidates eligible at ``max(T_arch, T_laneD) +
    margin`` for the sitting arch king's defence (None = no defence planned
    by this call). ``timing`` / ``param_cap`` / ``lane_d_params`` are the
    values re-read at THIS settlement (``lane_d_params``: the base
    checkpoint's element count, the pinned reference's when one is set;
    then no defence is planned, whatever ``defence_live`` holds).
    ``cfg.judging_paused`` (owner 2026-12-28): nothing is planned.
    ``registered`` (``{hotkey: coldkey}`` of the metagraph at plan time) and
    ``entry_ok`` (the artifact check) feed only the crown multiplicity's count
    (:func:`stamp_multiplicity`; read only when ``multiplicity_cap > 1``)."""
    if getattr(cfg, "judging_paused", False):
        return []
    led = Ledger(state)
    before = set(led.jobs)
    tm = _timing(cfg, timing)
    king, kind = sitting_bar(state, bar.lane_d_digest, strikes=cfg.bar_fault_strikes,
                             reference_digest=_ref(bar))
    t_king = bar.arch_reveal_ts if kind == "arch" else bar.lane_d_reveal_ts
    common = {**_base_pins(bar, param_cap=param_cap, base_params=lane_d_params),
              "forward_margin_hours": tm.forward_margin_hours,
              "eval_delay_hours": tm.eval_delay_hours, "per_source_cap": tm.per_source_cap}
    out = []
    # pinned reference (owner 2026-12-21): no re-check against the lane D king
    if kind == "arch" and defence_live is not None and not _ref(bar):
        dk = defence_key(settlement, king, bar.lane_d_digest)
        if led.get(dk) is not None:
            out.append(dk)
        elif judging_open(boundary_ts, bar.arch_reveal_ts, bar.lane_d_reveal_ts,
                          tm.eval_delay_hours):
            ws = live_draw(defence_live, cfg, settlement=settlement, block_hash=block_hash,
                           entry_digest=king, king_digest=bar.lane_d_digest, timing=tm)
            if floors_met(ws, terms):
                led.ensure(dk, hotkey=king_hotkey, uid=king_uid, reveal_ts=bar.arch_reveal_ts,
                           king_kind="lane_d",
                           pins={**common, **draw_pins(ws, settlement=settlement,
                                                       block_hash=block_hash,
                                                       entry_digest=king,
                                                       king_digest=bar.lane_d_digest,
                                                       pool_sha256=pool_sha256)})
                emit("plan", "ok", dk, kind="defence")
                out.append(dk)
            else:
                emit("plan", "info", dk, reason="floors_wait", n=len(ws))
    for e in sorted(entries, key=lambda x: (int(x.reveal_ts), x.entry_digest)):
        if e.entry_digest == king or led.entry_done(e.entry_digest, king):
            continue
        key = job_key(settlement, e.entry_digest, king)
        if led.get(key) is not None:
            out.append(key)                                      # re-attach
            continue
        if not judging_open(boundary_ts, e.reveal_ts, t_king, tm.eval_delay_hours):
            continue
        if (led.open_for(hotkey=e.hotkey) >= cfg.max_open_jobs_per_hotkey
                or led.open_for(coldkey=e.coldkey) >= cfg.max_open_jobs_per_coldkey):
            emit("plan", "info", key, reason="rate_limited")
            continue
        if bond_ok is not None and not bond_ok(e):               # owner decision (b): hook only
            emit("plan", "info", key, reason="bond")
            continue
        ws = live_draw(live_for(e, t_king), cfg, settlement=settlement, block_hash=block_hash,
                       entry_digest=e.entry_digest, king_digest=king, timing=tm)
        if not floors_met(ws, terms):
            emit("plan", "info", key, reason="floors_wait", n=len(ws))
            continue
        led.ensure(key, hotkey=e.hotkey, coldkey=e.coldkey, uid=e.uid, reveal_ts=e.reveal_ts,
                   king_kind=kind,
                   pins={**common, **draw_pins(ws, settlement=settlement, block_hash=block_hash,
                                               entry_digest=e.entry_digest, king_digest=king,
                                               pool_sha256=pool_sha256)})
        emit("plan", "ok", key, kind=kind)
        out.append(key)
    stamp_multiplicity(led, settlement=settlement, keys=out, cfg=cfg, terms=terms,
                       before=before, king_hotkey=king_hotkey, registered=registered,
                       entries={e.entry_digest: e for e in entries}, entry_ok=entry_ok)
    return out


# owner 2026-12-31 (audit of #1167): a hotkey with an entry fault (a charged
# loss) or a refused checkpoint among its challenger jobs of the last
# FAULT_LOOKBACK boundaries (the ledger's settlements before this one) is not
# counted in m. A constant, never a knob.
FAULT_LOOKBACK = 8
# the judgeable statuses: a job in one of them has (or may get) a verdict row
_JUDGEABLE = ("queued", "running", "failed", "judged", "folded")


def _challenger(j: Mapping) -> bool:
    return not j.get("role")                     # no defence, lineage or retro record


def _faulted(j: Mapping) -> bool:
    """The entry's own fault: its checkpoint refused (``refused`` without a
    lineage record, and not an UNCHARGED external-screen refusal: the
    record's ``charged`` is ``[lane_b_arch] external_screen_charged``) or a
    charged loss (an ``entry_fault:`` row)."""
    if j.get("status") == "refused":
        ext = j.get("external_screen") or {}
        if ext.get("refused") and not ext.get("charged"):
            return False
        return not j.get("lineage")
    row = j.get("row") or {}
    return j.get("status") in ("judged", "folded") and \
        str(row.get("guard_reason") or "").startswith("entry_fault:")


def recent_fault_hotkeys(led, settlement: int, n: int = FAULT_LOOKBACK) -> set[str]:
    """Hotkeys with a faulted challenger job (:func:`_faulted`) in the last
    ``n`` settlements the ledger holds before ``settlement``."""
    past = sorted({int(j.get("settlement") or 0) for j in led.jobs.values()
                   if _challenger(j) and 0 < int(j.get("settlement") or 0) < int(settlement)})
    window = set(past[-int(n):]) if int(n) > 0 else set()
    return {str(j.get("hotkey") or "") for j in led.jobs.values()
            if _challenger(j) and int(j.get("settlement") or 0) in window and _faulted(j)}


def _entry_ok(fn: Callable[[ArchEntry], bool], e: ArchEntry) -> bool:
    try:
        return bool(fn(e))
    except Exception:  # noqa: BLE001 — not checkable: not counted
        return False


def multiplicity_count(led, chal: Sequence[tuple[str, Mapping]], *, settlement: int,
                       king_hotkey: str = "", registered: Mapping[str, str] | None = None,
                       entries: Mapping[str, ArchEntry] | None = None,
                       entry_ok: Callable[[ArchEntry], bool] | None = None
                       ) -> tuple[set[str], dict[str, int]]:
    """Owner 2026-12-31 (audit of #1167, against a king flooding a boundary
    with junk hotkeys): ``(the counted hotkeys, {reason: jobs excluded})``.
    A job's hotkey is NOT counted when it is the sitting lane B king's
    (``king``) or under the king's coldkey (``king_coldkey``: the
    metagraph's, or a coldkey the ledger recorded for the king's hotkey),
    not registered at plan time (``unregistered``: not in ``registered``;
    None = the planned uid stands), its entry is refused before judging
    (``refused``: ``entry_ok`` false, or no entry to check; lineage
    refusals and floors waits are never planned, so never counted), or it
    faulted in the last :data:`FAULT_LOOKBACK` boundaries
    (``recent_fault``)."""
    reg = None if registered is None else {str(k): str(v) for k, v in registered.items()}
    king_ck: set[str] = set()
    if king_hotkey:
        if reg is not None and reg.get(king_hotkey):
            king_ck.add(reg[king_hotkey])
        king_ck |= {str(j.get("coldkey")) for j in led.jobs.values()
                    if j.get("hotkey") == king_hotkey and j.get("coldkey")}
    faulted = recent_fault_hotkeys(led, settlement)
    counted: set[str] = set()
    why: dict[str, int] = {}
    for _k, j in chal:
        hk = str(j.get("hotkey") or "")
        cks = {str(j.get("coldkey") or "")}
        if reg is not None:
            cks.add(reg.get(hk, ""))
        unreg = hk not in reg if reg is not None else int(j.get("uid", -1)) < 0
        e = (entries or {}).get(str(j.get("entry_digest")))
        if king_hotkey and hk == king_hotkey:
            r = "king"
        elif king_ck & (cks - {""}):
            r = "king_coldkey"
        elif unreg:
            r = "unregistered"
        elif entry_ok is not None and (e is None or not _entry_ok(entry_ok, e)):
            r = "refused"
        elif hk in faulted:
            r = "recent_fault"
        else:
            counted.add(hk)
            continue
        why[r] = why.get(r, 0) + 1
    return counted, why


def stamp_multiplicity(led, *, settlement: int, keys: Sequence[str], cfg: ArchConfig,
                       terms: ConsensusTerms, before: set | None = None,
                       king_hotkey: str = "", registered: Mapping[str, str] | None = None,
                       entries: Mapping[str, ArchEntry] | None = None,
                       entry_ok: Callable[[ArchEntry], bool] | None = None) -> int | None:
    """Owner 2026-12-31 (the multiple-testing correction for crowns): the
    boundary's ``m = min(multiplicity_cap, the counted distinct hotkeys among
    its planned challenger jobs)``, ``m >= 1`` (:func:`multiplicity_count`
    says who is counted), stamped on every challenger job of ``keys`` that
    carries none (``job["multiplicity"] = {m, alpha_eff, cap, hotkeys,
    excluded}``); returns ``m`` (``None`` when the cap is 1: OFF, nothing is
    written, the records are byte-identical).

    ONE m per boundary, fixed at its first plan: when a job of
    ``settlement`` already carries an ``m`` (a dispatch retry), every new job
    takes it, even when a recount now would be smaller or larger; an infra
    retry reads the ``m`` on its own record. ARMED MID-BOUNDARY (audit of
    #1167): when a judgeable challenger job of ``settlement`` that existed
    before this plan (``before``: the ledger's keys when the plan began)
    carries no stamp, the boundary is frozen at ``m = 1`` (``frozen =
    "armed_mid_boundary"``), so arming never mixes alpha with alpha / m in
    one boundary. A defence job is neither counted nor stamped. Raises
    ``ValueError`` when the signed ``bootstrap_B`` and ``alpha`` cannot carry
    the cap (:func:`.config.multiplicity_problems`)."""
    from .config import multiplicity_problems

    cap = int(getattr(cfg, "multiplicity_cap", 1) or 1)
    if cap <= 1:
        return None
    bad = multiplicity_problems(cap, alpha=terms.alpha, bootstrap_B=terms.bootstrap_B)
    if bad:
        raise ValueError("lane B multiplicity refused: " + "; ".join(bad))
    chal = [(k, led.get(k)) for k in keys]
    chal = [(k, j) for k, j in chal if j is not None and _challenger(j)]
    mine = [(k, j) for k, j in led.jobs.items()
            if _challenger(j) and int(j.get("settlement") or 0) == int(settlement)]
    frozen = sorted({int(j["multiplicity"]["m"]) for _k, j in mine
                     if isinstance(j.get("multiplicity"), Mapping)})
    old = set(led.jobs) if before is None else set(before)
    unstamped = [k for k, j in mine if k in old and j.get("status") in _JUDGEABLE
                 and not isinstance(j.get("multiplicity"), Mapping)]
    counted, why = multiplicity_count(led, chal, settlement=settlement, king_hotkey=king_hotkey,
                                      registered=registered, entries=entries,
                                      entry_ok=entry_ok)
    rec: dict = {"cap": cap, "hotkeys": len(counted), "excluded": dict(sorted(why.items()))}
    if unstamped:
        m = 1
        rec["frozen"] = "armed_mid_boundary"
    elif frozen:
        m = frozen[-1]
    else:
        m = max(1, min(cap, len(counted)))
    rec = {"m": int(m), "alpha_eff": float(terms.alpha) / int(m), **rec}
    for k, j in chal:
        if "multiplicity" not in j:
            j["multiplicity"] = dict(rec)
            emit("plan", "info", k, reason="multiplicity", m=int(m), cap=cap,
                 counted=len(counted), frozen=rec.get("frozen", ""))
    return int(m)


# ── one job ─────────────────────────────────────────────────────────────────


def _request(ctx: JobContext, key: str, job: dict, art, live: list, public: list,
             req: Path, *, king_art=None) -> tuple[list, list, list, dict]:
    """Write the pod request (histories + the side request only; never a
    target). Returns (all windows in the box's shuffled order, live idx,
    public idx, request facts for the row)."""
    defence = is_defence(job)
    windows = [("live", w) for w in live] + [("public", w) for w in public]
    aug_ws = _aug_windows(ctx, job, live, public, defence)
    windows += [(AUG, w) for w in aug_ws]
    augx_ws: list = []
    if aug_ws:
        # owner 2026-12-28: the adaptive guard's copies ride the aug windows'
        # fresh launch (shadow; none unless [lane_b_arch] aug_adaptive_mode)
        augx_ws = _augx_windows(ctx, job, live, public, aug_ws)
        windows += [(AUGX, w) for w in augx_ws]
    # owner 2026-12-29, the lane D cut: the disguised copies (.disguise) are
    # built before the fresh launch's decoys and audits are picked, so their
    # parents are known ("bench": built below, where they always were)
    dis_ws = _dis_windows(ctx, job, live, public, aug_ws, defence) if lane_d_cut(ctx.cfg) \
        else None
    seed = draw_seed(settlement=job["settlement"], block_hash=ctx.block_hash,
                     entry_digest=job["entry_digest"], king_digest=job["king_digest"],
                     half="order")
    perm = np.random.default_rng(seed).permutation(len(windows))
    ordered = [windows[int(i)] for i in perm]
    n = len(ordered)
    horizons = [window_h(w, ctx.horizon) for _h, w in ordered]
    plain = [i for i, (h, _w) in enumerate(ordered) if h not in (AUG, AUGX)]
    augs = [i for i, (h, _w) in enumerate(ordered) if h == AUG]
    # the adaptive copies: in the fresh launch only (never audited, never
    # counted in the row's aug_n / aug_decoys)
    augx = [i for i, (h, _w) in enumerate(ordered) if h == AUGX]
    order = _sub_batches(plain, horizons, int(ctx.cfg.batch_windows))
    smoke, smoke_h = smoke_windows(ordered, horizons, context=art.context,
                                   k=ctx.cfg.smoke_windows)
    if len(smoke) < ctx.cfg.smoke_windows and not defence:
        raise JobFailed("smoke_short", f"{len(smoke)} univariate public windows at one h reach "
                                       f"context {art.context}")
    # the plain windows the fresh launch may re-run (decoys, audits): with
    # the lane D cut (owner 2026-12-29) the copies' parents are scored public
    # windows (lane D's rule, twins not withheld), so a parent is never re-run
    # in the launch that forecasts its copies. "bench": every parent is
    # withheld, so this is every plain window (the unchanged draws)
    in_fresh = (dis_ws or []) if getattr(ctx.cfg, "disguise_mode", "off") == "enforce" else []
    rerun = _rerun_pool(ctx, ordered, plain, list(aug_ws) + list(augx_ws) + list(in_fresh))
    # aug windows (owner 2026-12-26) are audited apart, at aug_audit_fraction;
    # without them this is the unchanged draw over every window
    audit = [rerun[j] for j in audit_indices(
        len(rerun), seed=draw_seed(settlement=job["settlement"], block_hash=ctx.block_hash,
                                   entry_digest=job["entry_digest"],
                                   king_digest=job["king_digest"], half="audit"),
        fraction=ctx.cfg.singleton_audit_fraction)]
    if augs:
        audit = sorted(audit + [augs[j] for j in audit_indices(
            len(augs), seed=draw_seed(settlement=job["settlement"], block_hash=ctx.block_hash,
                                      entry_digest=job["entry_digest"],
                                      king_digest=job["king_digest"], half="aug_audit"),
            fraction=ctx.cfg.aug_audit_fraction)])
    fresh = None
    if augs:
        # red team 2026-12-26: the aug windows, mixed with decoys (plain windows
        # forecast again), and EVERY singleton audit run in a FRESH sandbox
        # launch of each miner model (no state shared with the main pass)
        k = min(len(rerun), int(math.ceil(DECOY_FRACTION * len(augs))))
        dseed = draw_seed(settlement=job["settlement"], block_hash=ctx.block_hash,
                          entry_digest=job["entry_digest"], king_digest=job["king_digest"],
                          half="aug_decoys")
        decoys = sorted(rerun[int(j)] for j in
                        np.random.default_rng(dseed).choice(len(rerun), size=k, replace=False))
        fresh = {"order": _sub_batches(sorted(augs + augx + decoys), horizons,
                                       int(ctx.cfg.batch_windows)),
                 "decoys": decoys, "audit": audit}
        audit = []
    # owner 2026-12-28 ~23:40 (.disguise). ENFORCE: the disguised copies are
    # scored windows: appended AFTER the shuffled windows, they ride the fresh
    # launch after its own batches with every check. SHADOW: they never enter
    # the job's request: they travel in ``shadow_dis/`` and the pod runs them
    # in SEPARATE launches after the job's whole flow (faults recorded only,
    # walls never counted), so the request, batches, audits, decoys, walls
    # and verdict are the off ones
    if dis_ws is None:
        dis_ws = _dis_windows(ctx, job, live, public, aug_ws, defence)
    # owner 2027-01-01 (#1175 follow-up): the confirmation's copies (labels
    # c<j>) never enter the verdict's mix, decoys or batches: they ride AFTER
    # every verdict batch of the fresh launch (enforce only), so the verdict's
    # request is the confirmation-off one with windows appended at the end
    conf_ws = [w for w in dis_ws or () if _is_confirm(w)]
    dis_ws = [w for w in dis_ws or () if not _is_confirm(w)]
    shadow_ws: list = []
    tim = None
    if dis_ws and getattr(ctx.cfg, "disguise_mode", "off") == "shadow":
        shadow_ws, dis_ws = dis_ws, []
    n_aug_decoys = len(fresh["decoys"]) if fresh else 0
    if dis_ws:
        at = len(ordered)
        ordered = ordered + [(DIS, w) for w in dis_ws]
        horizons = horizons + [window_h(w, ctx.horizon) for w in dis_ws]
        dis_idx = list(range(at, len(ordered)))
        # owner review 2026-12-29: the copies are never a block of their own:
        # mixed with decoys (plain windows forecast again, never a copy's
        # parent) in ONE seeded shuffle of the fresh launch, so no batch or
        # position marks them
        mseed = draw_seed(settlement=job["settlement"], block_hash=ctx.block_hash,
                          entry_digest=job["entry_digest"], king_digest=job["king_digest"],
                          half="dis_mix")
        mrng = np.random.default_rng(mseed)
        have = set(fresh["decoys"]) if fresh else set()
        free = [i for i in rerun if i not in have]
        k = min(len(free), int(math.ceil(DECOY_FRACTION * len(dis_idx))))
        dis_decoys = sorted(free[int(j)] for j in mrng.choice(len(free), size=k,
                                                                replace=False)) if k else []
        old_fresh = [i for b in (fresh["order"] if fresh else []) for i in b]
        mix = old_fresh + dis_idx + dis_decoys
        mix = [mix[int(j)] for j in mrng.permutation(len(mix))]
        order_f = _sub_batches(mix, horizons, int(ctx.cfg.batch_windows))
        if fresh:
            fresh = {**fresh, "order": order_f,
                     "decoys": sorted(list(fresh["decoys"]) + dis_decoys)}
        else:
            fresh = {"order": order_f, "decoys": dis_decoys, "audit": audit}
            audit = []
        n = len(ordered)
        # owner 2026-12-30: the duel rule's Timestral reference on the copies is
        # forecast by the judge pod itself (never the shared eval host lock).
        # Owner 2026-12-31 (the real-data guard; none when off): Timestral on
        # the guard's raw parents too, AFTER the copies (the entry already
        # forecasts them: they are the job's own public windows)
        t_idx = dis_idx + guard_positions(ctx, job, ordered)
        if conf_ws:
            c0 = len(ordered)
            ordered = ordered + [(DIS, w) for w in conf_ws]
            horizons = horizons + [window_h(w, ctx.horizon) for w in conf_ws]
            cidx = list(range(c0, len(ordered)))
            crng = np.random.default_rng(draw_seed(
                settlement=job["settlement"], block_hash=ctx.block_hash,
                entry_digest=job["entry_digest"], king_digest=job["king_digest"],
                half="confirm_mix"))
            cidx = [cidx[int(j)] for j in crng.permutation(len(cidx))]
            fresh = {**fresh, "order": list(fresh["order"]) + _sub_batches(
                cidx, horizons, int(ctx.cfg.batch_windows))}
            n = len(ordered)
            t_idx = t_idx + cidx
        tim = {**timestral_spec(ctx.cfg), "idx": t_idx,
               "timeout_s": timestral_allowance_s(len(t_idx)) - TIMESTRAL_POD_MARGIN_S}
    req.mkdir(parents=True, exist_ok=True)
    # one window's history in memory at a time (owner 2026-12-29: the lane D
    # cut's whole histories are read lazily, never all at once)
    savez_streamed(req / "histories.npz",
                   ((f"h{i}", np.asarray(w["history"], dtype=np.float64))
                    for i, (_h, w) in enumerate(ordered)))
    king_side = tuple(king_art.side_inputs) if king_art is not None else ()
    channels = sorted(set(art.side_inputs) | set(king_side))
    facts: dict = {"audit_n": len(fresh["audit"] if fresh else audit)}
    if augs:
        facts.update(aug_n=len(augs), aug_decoys=n_aug_decoys)
    if channels:
        try:
            side = side_request(ordered, channels, effective_pins(ctx.cfg))
        except SideLeak as e:
            raise JobFailed("side_leak", str(e)) from e
        side["device"] = ctx.cfg.encoder_device
        (req / "side.json").write_text(json.dumps(side, sort_keys=True), encoding="utf-8")
        facts.update(side_schema=SIDE_SCHEMA, side_channels=channels,
                     side_pins_sha256=side["pins_sha256"])
    spec = {"schema": REQUEST_SCHEMA, "job_key": key, "n": n, "horizons": horizons,
            "contexts": list(ctx.contexts), "order": order, "smoke": smoke,
            "smoke_horizon": smoke_h,
            "defence": defence, "audit": audit, "audit_tol": float(ctx.cfg.singleton_tol),
            # owner 2026-12-29 (.coupling): the confirm thresholds
            "coupled_gross_tol": float(getattr(ctx.cfg, "coupled_gross_tol", 0.1)),
            "coupled_max_fraction": float(getattr(ctx.cfg, "coupled_max_fraction", 0.01)),
            "coupled_min_windows": int(getattr(ctx.cfg, "coupled_min_windows", 3)),
            "ref": _ref_spec(ctx),
            "king": ({"context": int(ctx.bar.arch_context), "side_inputs": list(king_side)}
                     if job["king_kind"] == "arch" else None),
            "entry": {"context": int(art.context), "format": art.format_id,
                      "side_inputs": list(art.side_inputs)},
            "base_moe": ctx.base_moe, "param_cap": int(ctx.param_cap),
            "pyramid_sha256": ctx.pyramid_sha256, "k_arch": ctx.cfg.k_arch,
            "batch_slack": ctx.cfg.batch_slack, "min_batch_timeout": ctx.cfg.min_batch_timeout,
            "gpu_mem_cap_mb": ctx.cfg.gpu_mem_cap_mb, "host_mem_cap_mb": ctx.cfg.host_mem_cap_mb,
            "verify": {"consistency_tol": ctx.cfg.consistency_tol,
                       "ablate_all_min": ctx.cfg.ablate_all_min,
                       "ablate_layer_min": ctx.cfg.ablate_layer_min,
                       "ablate_seed": int(seed % (2 ** 31)),
                       **_materialise_spec(ctx)},
            "ids": opaque_ids([w for _h, w in ordered], seed),
            **({"fresh": fresh} if fresh else {}),
            **({"timestral": tim} if tim and not job.get("role") else {}),
            **({"shadow_dis": _shadow_dis_spec(ctx, req, shadow_ws, channels, seed)}
               if shadow_ws else {}),
            # owner 2026-12-10 (option A): the pinned base model, run by the
            # pod in its own runtime image; the box's base_skill needs base_q
            "base": (dict(ctx.cfg.base_model)
                     if ctx.cfg.statistic == "base_skill" and ctx.cfg.base_model else None)}
    (req / "request.json").write_text(json.dumps(spec, sort_keys=True), encoding="utf-8")
    # the base checkpoint (the lane D king, or the pinned reference): only
    # what the trusted loader reads (config.json + weights.safetensors; its
    # repo-identical model.py / wrapper never travel)
    (req / "ref").mkdir()
    for f in ("config.json", "weights.safetensors"):
        src = Path(ctx.bar.lane_d_dir) / f
        if src.is_file():
            _place(src, req / "ref" / f)
    if job["king_kind"] == "arch":
        _copy_entry(ctx.bar.arch_dir, req / "king")
    _copy_entry(_entry_dir(ctx, job), req / "entry")
    live_idx = [i for i, (h, _w) in enumerate(ordered) if h == "live"]
    pub_idx = [i for i, (h, _w) in enumerate(ordered) if h == "public"]
    if shadow_ws:
        facts[SHADOW_FACT] = shadow_ws          # popped by run_job: never a row field
    if conf_ws and tim is not None:
        # #1175 follow-up: the job's wall bound grows by the confirmation's share
        facts[CONFIRM_FACT] = (len(conf_ws), n)
    return ordered, live_idx, pub_idx, facts


# the shadow copies ride back from _request under this facts key (run_job pops
# it before the facts reach the row's provenance)
SHADOW_FACT = "_shadow_dis_windows"
CONFIRM_FACT = "_confirm_windows"


def savez_streamed(path: Path, items) -> None:
    """``np.savez(path, **dict(items))`` writing one array at a time (the
    same npz: one stored ``<name>.npy`` member per array, in order), so only
    the array being written is in memory."""
    import zipfile

    from numpy.lib import format as npf

    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
        for name, arr in items:
            with zf.open(f"{name}.npy", "w", force_zip64=True) as fh:
                npf.write_array(fh, np.asanyarray(arr), allow_pickle=False)


def timestral_spec(cfg) -> dict:
    """The duel rule's reference pin as the pod fetches and checks it
    (owner 2026-12-30; :data:`cascade.shared.retest_reference.REFERENCES`):
    ``name``, ``repo``, ``revision`` and every file's sha256."""
    from ..shared.retest_reference import REFERENCES

    name = str(getattr(cfg, "disguise_floor_reference", "") or "timestral-209m")
    pin = REFERENCES[name]
    return {"name": name, "repo": pin["repo"], "revision": pin["revision"],
            "files": {f: v["sha256"] for f, v in sorted(pin["files"].items())}}


# owner 2026-12-30: the pod's Timestral run on top of the job's own flow (the
# weights fetch + ~0.03 s a copy on the eval host's 4090 on 2026-12-29, 4x that
# for a slower SKU and multichannel copies); the box's ssh bound grows by this
# and the pod stops its Timestral run TIMESTRAL_POD_MARGIN_S earlier
TIMESTRAL_BASE_S = 900.0
TIMESTRAL_PER_WINDOW_S = 0.12
TIMESTRAL_POD_MARGIN_S = 300.0


def timestral_allowance_s(n_windows: int) -> float:
    return TIMESTRAL_BASE_S + TIMESTRAL_PER_WINDOW_S * max(0, int(n_windows))


def real_guard_active(cfg) -> str:
    """Owner 2026-12-31 (:mod:`cascade.shared.disguise` THE REAL-DATA GUARD):
    ``""`` when the guard runs on this config, else why not (``off`` included)."""
    from ..shared.disguise_real_guard import real_guard_mode

    if real_guard_mode(cfg) == "off":
        return "off"
    if str(getattr(cfg, "disguise_mode", "off") or "off") != "enforce":
        return "needs disguise_mode = \"enforce\" (the copies are then the job's windows)"
    if not lane_d_cut(cfg):
        return "needs public_source = \"lane_d_cut\" (the raw parents are the job's windows)"
    return ""


def guard_positions(ctx, job: Mapping, ordered) -> list[int]:
    """The real-data guard's raw parents (owner 2026-12-31): positions in
    ``ordered`` of the job's PUBLIC windows that are parents of its disguised
    copies, first ``disguise_real_guard_k`` in the block hash's guard draw
    (:func:`cascade.shared.disguise.real_guard_rank`); ``[]`` when the guard
    does not run (:func:`real_guard_active`) or for a retro / reference job.
    Deterministic in the job's windows: the request and the verdict agree."""
    from ..shared.disguise_real_guard import REAL_GUARD_K, real_guard_rank

    if job.get("role") or real_guard_active(ctx.cfg):
        return []
    parents = {str(w.get("parent")) for h, w in ordered if h == DIS}
    pos = {str(w["window_id"]): i for i, (h, w) in enumerate(ordered) if h == "public"}
    bh = str(ctx.block_hash)
    have = sorted((p for p in parents if p in pos), key=lambda p: (real_guard_rank(bh, p), p))
    return [pos[p] for p in have[:int(getattr(ctx.cfg, "disguise_real_guard_k", REAL_GUARD_K))]]


def tim_windows(ctx, job: Mapping | None, ordered) -> list:
    """The enforce job's windows the pod forecasts Timestral on, in its
    ``tim_q`` order: the copies, then the real-data guard's raw parents."""
    wins = [w for h, w in ordered if h == DIS]
    if job is not None:
        wins += [ordered[i][1] for i in guard_positions(ctx, job, ordered)]
    return wins


def _rerun_pool(ctx, ordered, plain: list, copies: Sequence[Mapping]) -> list:
    """The plain positions the fresh launch may re-run as decoys / audits.
    ``public_source = "lane_d_cut"`` (owner 2026-12-29): every plain window
    except a parent of one of ``copies`` (the launch's copies), so no launch
    ever sees an original next to its copy. Otherwise ``plain`` itself."""
    if not lane_d_cut(ctx.cfg) or not copies:
        return plain
    parents = {str(w.get("parent")) for w in copies if w.get("parent") is not None}
    return [i for i in plain if str(ordered[i][1]["window_id"]) not in parents]


def aug_max_history(contexts: Sequence[int]) -> int:
    """Lane D's aug guard history cut (:func:`cascade.validator.lane_d_aug.
    aug_request`): the longest context, at most ``AUG_MAX_HISTORY``."""
    from ..validator.lane_d_aug import AUG_MAX_HISTORY

    return int(min(max([int(c) for c in contexts] or [4096]), AUG_MAX_HISTORY))


def _with_parent_fields(copies: Sequence[dict], parents: Sequence[Mapping]) -> list[dict]:
    """Lane D's aug copies (:func:`cascade.validator.lane_d_aug.build_aug_windows`)
    with their parent's lane B fields (``h``, ``band``, the series ids, the
    channel record), as :func:`.augment.augment_windows` keeps them; no
    array of the parent is read."""
    by = {str(p["window_id"]): p for p in parents}
    out = []
    for w in copies:
        p = by[str(w["parent"])]
        keep = {k: p[k] for k in p if k not in ("window_id", "history", "target")}
        out.append({**keep, **w, "h": int(np.shape(w["target"])[-1])})
    return out


def _shadow_dis_spec(ctx: JobContext, req: Path, wins: list, channels: Sequence[str],
                     seed: int) -> dict:
    """The shadow disguised copies' pod request (owner direction 2026-12-29):
    ``req/shadow_dis/histories.npz`` (+ its own ``side.json``) and the spec's
    ``shadow_dis`` (``n``, ``horizons``, ``order``, opaque ``ids`` and the
    pod-side ``deadline_s`` after which it is skipped). Never a target."""
    d = req / "shadow_dis"
    d.mkdir(parents=True, exist_ok=True)
    savez_streamed(d / "histories.npz", ((f"h{i}", np.asarray(w["history"], dtype=np.float64))
                                         for i, w in enumerate(wins)))
    hz = [window_h(w, ctx.horizon) for w in wins]
    if channels:
        try:
            side = side_request([(DIS, w) for w in wins], channels, effective_pins(ctx.cfg))
            side["device"] = ctx.cfg.encoder_device
            (d / "side.json").write_text(json.dumps(side, sort_keys=True), encoding="utf-8")
        except (SideLeak, ValueError) as e:     # shadow: the pod records it
            _log.warning("lane B arch: shadow disguised side request failed (%s)", e)
    return {"n": len(wins), "horizons": hz,
            "order": _sub_batches(list(range(len(wins))), hz, int(ctx.cfg.batch_windows)),
            "ids": opaque_ids(wins, int(seed) ^ 0x2C2C),
            # owner 2026-12-30: the Timestral reference, forecast on the pod
            "timestral": {**timestral_spec(ctx.cfg),
                          "timeout_s": timestral_allowance_s(len(wins))
                          - TIMESTRAL_POD_MARGIN_S},
            # the pod skips the shadow launches past this point of the job (its
            # whole flow inside job_timeout_seconds is never put at risk)
            "deadline_s": 0.8 * float(ctx.cfg.job_timeout_seconds)}


def _aug_windows(ctx: JobContext, job: dict, live: list, public: list,
                 defence: bool) -> list[dict]:
    """The augmentation guard's windows (owner 2026-12-26, :mod:`.augment`;
    none when the guard is off or for a defence job). The parents are the
    ``ctx.aug_public`` candidates (owner 2026-12-27: drawn from the public
    suites the settlement did NOT draw, since the half takes the whole drawn
    suite), else public candidates the job's public half did NOT take (twins
    withheld, red team 2026-12-26); never a series the job already holds.
    The ``tsmix`` partners (owner 2026-12-28, the 12-26 design) are the
    other withheld public candidates of the parent's dataset: the same
    candidate pool minus every series the job scores, never live pool data.
    At most ``aug_windows`` copies, one family each. Under ``enforce``
    too few is ``aug_short`` before any rental (ours: retried, never
    charged); ``shadow`` never fails the job here (a draw error = no aug
    windows, recorded as ``aug_short`` at the verdict)."""
    cfg = ctx.cfg
    mode = getattr(cfg, "aug_guard_mode", "off")
    if mode == "off" or defence:
        return []
    if lane_d_cut(cfg):
        return _aug_windows_lane_d(ctx, job, live, mode)
    try:
        outside = list(getattr(ctx, "aug_public", ()) or ())
        taken = {series_key(w) for w in list(live) + list(public)}
        pool = outside or list(ctx.public)
        partners = [w for w in pool if series_key(w) not in taken]
        parents = draw(pool, int(cfg.aug_windows),
                       seed=draw_seed(settlement=job["settlement"], block_hash=ctx.block_hash,
                                      entry_digest=job["entry_digest"],
                                      king_digest=job["king_digest"], half="aug_parents"),
                       per_source_cap=1.0, taken=taken)
        out = augment_windows(parents, partners, block_hash=ctx.block_hash,
                              settlement=int(job["settlement"]),
                              families=tuple(cfg.aug_families), horizon=ctx.horizon,
                              limit=int(cfg.aug_windows))
    except Exception as e:  # noqa: BLE001 — shadow is log-only (owner 2026-12-27)
        if mode == "enforce":
            raise
        _log.warning("lane B arch: aug window draw failed in shadow (%s: %s)",
                     type(e).__name__, e)
        return []
    if mode == "enforce" and len(out) < int(cfg.aug_min_windows):
        raise JobFailed("aug_short", f"{len(out)} aug windows < {cfg.aug_min_windows}")
    return out


def _aug_windows_lane_d(ctx: JobContext, job: dict, live: list, mode: str) -> list[dict]:
    """``public_source = "lane_d_cut"`` (owner 2026-12-29 ~07:45: "lane B and
    lane D should be the same for augmentations"): the aug windows lane D's
    guard builds (:func:`cascade.validator.lane_d_aug.build_aug_windows`, the
    same function, families ``aug_families``, levels from the history): the
    parents are the kept lane D public windows the job scores (twins NOT
    withheld, lane D's rule), in lane D's parent order, each history cut to
    lane D's ``max_history`` (:func:`aug_max_history`); the ``tsmix`` partners
    are the other kept windows of the same dataset and channel count. Never
    a live series. They still ride the fresh launch, where no parent is
    re-run (:func:`_rerun_pool`). Same size and failure rules as below."""
    from ..validator.lane_d_aug import build_aug_windows

    cfg = ctx.cfg
    try:
        taken = {series_key(w) for w in live}
        pool = [w for w in ctx.public if series_key(w) not in taken]
        made = build_aug_windows(pool, block_hash=ctx.block_hash, n=int(cfg.aug_windows),
                                 families=tuple(cfg.aug_families),
                                 max_history=aug_max_history(ctx.contexts), levels="history")
        out = _with_parent_fields(made, pool)
    except Exception as e:  # noqa: BLE001 — shadow is log-only (owner 2026-12-27)
        if mode == "enforce":
            raise
        _log.warning("lane B arch: lane D aug window draw failed in shadow (%s: %s)",
                     type(e).__name__, e)
        return []
    if mode == "enforce" and len(out) < int(cfg.aug_min_windows):
        raise JobFailed("aug_short", f"{len(out)} aug windows < {cfg.aug_min_windows}")
    return out


def _dis_windows(ctx: JobContext, job: dict, live: list, public: list, aug_ws: list,
                 defence: bool) -> list[dict]:
    """The disguised public half's copies (owner 2026-12-28 ~23:40,
    :mod:`.disguise`; none when off or for a defence job): parents ONLY from
    the host's ``dis_public``, lane D's public eval cut (owner 2026-12-29:
    GIFT-Eval pretrain + rmisc, never BOOM / TIME, so no fallback to the aug
    parents or the public candidates); never a series the job scores or an
    aug parent. Under ``enforce`` a family short of
    ``disguise_min_per_family`` (no parents at all included) is
    ``disguise_short`` before any rental (ours: retried, never charged);
    ``shadow`` never fails the job here."""
    from . import disguise as DR

    cfg = ctx.cfg
    m = DR.mode(cfg)
    if m == "off" or defence:
        return []
    # owner 2026-12-31: disguise_public_k of the families, drawn from the
    # settlement's block hash (every job of the settlement the same)
    fams = DR.job_families(cfg, ctx.block_hash)
    try:
        if lane_d_cut(cfg):
            # owner 2026-12-29 ~07:45: the public half IS lane D's cut, so its
            # own windows are the parents (lane D's rule, every scored window,
            # twins not withheld), each history cut as the eval host cuts
            # dis_public (PARENT_MAX_HISTORY; read lazily); never a live
            # series or an aug parent (one disguise set per launch)
            from .host_windows import HistoryCut

            par = {str(w["parent"]) for w in aug_ws}
            pool = [HistoryCut(w, DR.PARENT_MAX_HISTORY) for w in public
                    if str(w["window_id"]) not in par]
            taken = {series_key(w) for w in live}
        else:
            pool = list((ctx.extra or {}).get("dis_public") or ())
            taken = {series_key(w) for w in list(live) + list(public) + list(aug_ws)}
        taken |= {f"w:{w['parent']}" for w in aug_ws}
        # owner 2026-12-29 ~13:00: ONE salted seed of private transforms per
        # job (the box's salt; scrubbed reasons only)
        from ..shared import disguise_hidden as HD

        hidden, why = HD.plan(cfg, block_hash=str(ctx.block_hash), seeds=1, lane="lane_b")
        confirm_pool = None
        if HD.confirm_seed(hidden) is not None:
            # owner 2027-01-01 (#1175 follow-up): the confirmation's ADDITIONAL
            # parents: the lane D draw's spare windows the eval host served
            # (crown_integrity.spare_ids), never a share of the verdict's
            from .host_windows import HistoryCut

            confirm_pool = [HistoryCut(w, DR.PARENT_MAX_HISTORY)
                            for w in (ctx.extra or {}).get("confirm_public") or ()]
        if hidden is None and int(cfg.disguise_hidden_k) > 0:
            # owner review 2026-12-29: never a public-only stand-in for the rule
            if m == "enforce":
                raise JobFailed("disguise_short", f"no hidden draw ({why})")
            _log.warning("lane B arch: no hidden draw in shadow (%s): no disguised copies",
                         why)
            return []
        out = DR.build_windows(
            pool, taken=taken, block_hash=ctx.block_hash, settlement=int(job["settlement"]),
            seed=DR.seed_of(ctx.block_hash, job["settlement"], job["entry_digest"],
                            job["king_digest"], "parents"),
            families=fams, per_family=int(cfg.disguise_windows_per_family),
            horizon=ctx.horizon, hidden=hidden, confirm_pool=confirm_pool)
        if hidden is not None:
            from ..shared.disguise_hidden import labels, pool_of

            fams = fams + tuple(labels(hidden))
            if pool_of(hidden) is not None and isinstance(ctx.extra, dict):
                # owner 2027-01-01: the eligibility pool in force, for the
                # job's (unsigned) disguise record
                ctx.extra["hidden_pool"] = pool_of(hidden)
            if HD.confirm_seed(hidden) is not None and isinstance(ctx.extra, dict):
                # owner 2027-01-01 (crown integrity): which confirmation groups
                # reuse each verdict group's transform (labels only, in memory)
                ctx.extra["confirm_same"] = _confirm_same(hidden)
    except JobFailed:
        raise
    except Exception as e:  # noqa: BLE001 — shadow is log-only
        if m == "enforce":
            raise
        _log.warning("lane B arch: disguised copies failed in shadow (%s: %s)",
                     type(e).__name__, e)
        return []
    short = DR.short_families(out, fams, int(cfg.disguise_min_per_family))
    if m == "enforce" and short:
        raise JobFailed("disguise_short", f"{DR.family_counts(out, fams)} < "
                                          f"{cfg.disguise_min_per_family} per family")
    if m == "enforce":
        # owner 2027-01-01 (crown integrity): an ENFORCED coverage shortfall of
        # the BUILT copies is certain before any rental (the scored ones are a
        # subset): ours, never charged, no GPU spent (the entry stays open)
        from ..shared import crown_integrity as CI
        from ..shared import disguise_diag as DG

        ic = CI.of(cfg)
        if ic.mode_at("coverage", int(job["settlement"])) == "enforce":
            built, _k = DR._group_rows(out, {}, fams, horizon=ctx.horizon)
            cov = DG.coverage(built, built, fams, equalised=False)
            probs = CI.coverage_problems(cov, ic)
            if probs:
                raise JobFailed("integrity_coverage", "; ".join(probs)[:200])
    return out


def _is_confirm(w) -> bool:
    from ..shared.crown_integrity import CONFIRM_PREFIX

    return str(w.get("aug_family") or "").startswith(CONFIRM_PREFIX)


def _confirm_same(hidden) -> dict[str, list[str]]:
    """``{verdict label: [confirmation labels c<j> of the same transform]}``
    (names compared in memory, never stored)."""
    from ..shared import disguise_hidden as HD
    from ..shared.crown_integrity import CONFIRM_PREFIX

    names = HD.transform_of_label(hidden)
    cs = HD.confirm_seed(hidden)
    conf = {f"{CONFIRM_PREFIX}{lab.split('.', 1)[1]}": n for lab, n in names.items()
            if cs is not None and lab.startswith(f"h{cs}.")}
    return {lab: sorted(c for c, m in conf.items() if m == n)
            for lab, n in names.items() if cs is None or not lab.startswith(f"h{cs}.")}


def _augx_windows(ctx: JobContext, job: dict, live: list, public: list,
                  aug_ws: list) -> list[dict]:
    """The adaptive guard's copies (owner 2026-12-28, :mod:`.aug_adaptive`;
    shadow, none unless on): withheld public series the job holds in no
    half and the 12-26 aug windows did not copy. Never raises."""
    from .aug_adaptive import adaptive_on, build_windows, plan_job, state_path_of
    from .augment import MIN_FINITE_HISTORY

    sp = state_path_of(ctx)
    if not adaptive_on(ctx.cfg) or sp is None:
        return []
    try:
        king = str(job["king_digest"]) if job.get("king_kind") == "arch" else None
        plan, _info = plan_job(ctx.cfg, state_path=sp, block_hash=ctx.block_hash, king=king,
                               settlement=int(job["settlement"]))
        if plan is None:
            return []
        if lane_d_cut(ctx.cfg):
            # owner 2026-12-29: parents from the lane D cut too (the scored
            # public windows, histories cut as lane D's aug guard cuts them)
            from .host_windows import HistoryCut

            mh = aug_max_history(ctx.contexts)
            pool = [HistoryCut(w, mh) for w in ctx.public]
            taken = {series_key(w) for w in live}
        else:
            pool = list(getattr(ctx, "aug_public", ()) or ()) or list(ctx.public)
            taken = {series_key(w) for w in list(live) + list(public) + list(aug_ws)}
        taken |= {f"w:{w['parent']}" for w in aug_ws}
        cands = [w for w in pool if series_key(w) not in taken
                 and str(w["window_id"]) not in {str(a["parent"]) for a in aug_ws}]
        return build_windows(ctx.cfg, plan, cands, horizon=ctx.horizon,
                             min_finite_history=MIN_FINITE_HISTORY)
    except Exception as e:  # noqa: BLE001 — shadow: no adaptive copies, logged
        _log.warning("lane B arch: adaptive aug windows failed (%s: %s)", type(e).__name__, e)
        return []


def _augx_record(ctx, key, job, ordered, halves, ent_q, ref_q, bar_q, base_q, live_idx,
                 pub_idx) -> None:
    """The adaptive guard's per-job record and pool update (owner
    2026-12-28, :func:`.aug_adaptive.job_record`). Shadow: reads the
    forecasts the verdict already has, changes nothing, never raises."""
    from .aug_adaptive import adaptive_on, job_record, state_path_of

    sp = state_path_of(ctx)
    if not adaptive_on(ctx.cfg) or sp is None or not any(h == AUGX for h, _w in ordered):
        return
    try:
        cfg = ctx.cfg
        floor = cfg.window_ratio_floor

        def half(ix, bq, eq, public=True):
            return score_half([ordered[i][1] for i in ix], _at(bq, ix), _at(eq, ix),
                              horizon=ctx.horizon, public=public, floor=floor,
                              **_base_kw(ctx, base_q, ix)).x

        def entry_score(ix):
            return half(ix, bar_q, ent_q)

        ph = (halves.get("bar") or (None, None, None))[1]
        king_score = king_halves = None
        if job["king_kind"] == "arch" and ref_q and bar_q:
            keep = [bool(np.isfinite(q).all()) for q in bar_q]

            def king_score(ix):
                return half([i for i in ix if keep[i]], ref_q, bar_q)

            try:
                king_halves = (half([i for i in live_idx if keep[i]], ref_q, bar_q, False),
                               half([i for i in pub_idx if keep[i]], ref_q, bar_q))
            except Exception:  # noqa: BLE001 — no king numbers this job
                king_score = king_halves = None
        # owner 2026-12-28 21:40: the broken monitor's OUTSIDE honest model is
        # Chronos-3, the base model, against the reference (absent base_q: none)
        honest_score = x_pub_honest = None
        if ref_q and base_q:
            hkeep = [bool(np.isfinite(q).all()) for q in base_q]

            def honest_score(ix):
                return half([i for i in ix if hkeep[i]], ref_q, base_q)

            try:
                x_pub_honest = half([i for i in pub_idx if hkeep[i]], ref_q, base_q)
            except Exception:  # noqa: BLE001 — no honest numbers this job
                honest_score = x_pub_honest = None
        job_record(cfg, key=key, job=job, ordered=ordered, entry_score=entry_score,
                   king_score=king_score, x_pub_entry=None if ph is None else ph.x,
                   king_halves=king_halves, state_path=sp, honest_score=honest_score,
                   x_pub_honest=x_pub_honest)
    except Exception as e:  # noqa: BLE001 — shadow: never fails a job
        _log.warning("lane B arch: %s adaptive aug record failed (%s: %s)", key,
                     type(e).__name__, e)


def _sub_batches(idx: Sequence[int], horizons: Sequence[int], bw: int) -> list[list[int]]:
    """:func:`h_batches` over the windows ``idx`` (in their shuffled order)."""
    idx = list(idx)
    return [[idx[j] for j in b] for b in h_batches([horizons[i] for i in idx], bw)]


def _ref_spec(ctx: JobContext) -> dict:
    """The request's ``ref`` slot: its context, and with a pinned reference
    (owner 2026-12-21) the sha256 of both files, which the pod re-checks
    before it loads them (:func:`.pod_job.ref_pin_problem`)."""
    if _ref(ctx.bar):
        return {"context": int(ctx.bar.lane_d_context),
                "sha256": reference_files(ctx.cfg.reference)}
    return {"context": int(ctx.bar.lane_d_context)}


def h_batches(horizons: Sequence[int], batch_windows: int) -> list[list[int]]:
    """The timed forecast batches (owner 2026-12-11, ragged windows): every
    batch holds ONE horizon (one model call forecasts at one ``h``, as lane
    D's eval host groups its calls by ``h``), at most ``batch_windows``
    windows, in the box's shuffled order inside each ``h`` (ascending ``h``
    groups). Channel counts mix inside a batch: the forecast recipe plans
    each channel count apart (lane D's ``forecast_quantiles`` plan), and
    the singleton audit proves no window depends on its batch. No padding:
    a window forecast at a longer ``h`` and cut is not lane D's forecast."""
    bw = max(1, int(batch_windows))
    by: dict[int, list[int]] = {}
    for i, h in enumerate(horizons):
        by.setdefault(int(h), []).append(i)
    return [ix[j:j + bw] for h in sorted(by) for ix in (by[h],) for j in range(0, len(ix), bw)]


def smoke_windows(ordered: Sequence[tuple[str, Mapping]], horizons: Sequence[int], *,
                  context: int, k: int) -> tuple[list[int], int | None]:
    """The verifier's graph windows: ``k`` UNIVARIATE public windows whose
    history reaches ``context``, all at ONE horizon (the exported graph is
    traced at one input / horizon shape). The ``h`` with the most such
    windows (ties: the smallest), first ``k`` in the shuffled order. They
    are scored windows like any other (at their own ``h``)."""
    by: dict[int, list[int]] = {}
    for i, (half, w) in enumerate(ordered):
        hist = np.asarray(w["history"])
        if half == "public" and hist.ndim == 1 and hist.size >= int(context):
            by.setdefault(int(horizons[i]), []).append(i)
    if not by:
        return [], None
    h = min(by, key=lambda x: (-len(by[x]), x))
    return by[h][:int(k)], int(h)


def _entry_dir(ctx: JobContext, job: dict) -> Path:
    """The model in the entry slot: the challenger, or (defence) the
    sitting arch king itself."""
    return Path(ctx.bar.arch_dir if is_defence(job) else ctx.extra["entry_dir"])


def _copy_entry(src: Path, dst: Path) -> None:
    """Only the format's files travel (never entry.json extras)."""
    dst.mkdir(parents=True)
    shutil.copytree(Path(src) / "model", dst / "model")
    for f in ("weights.safetensors", "config.json"):
        _place(Path(src) / f, dst / f)


def _place(src: Path, dst: Path) -> None:
    """Hardlink (same filesystem) else copy: a weights file is ~2.5 GB and
    the job dir is read-only staging, so it never needs its own bytes."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def _provenance(ctx: JobContext, key: str, job: dict, art, ident: dict, reply: dict,
                facts: dict) -> dict:
    ent = reply.get("entry") or {}
    ver = reply.get("verify") or {}
    abl = ver.get("ablate") or {}
    layer = [min(v.values()) for k, v in abl.items() if isinstance(v, dict)]
    pins = job.get("pins") or {}
    return {"job_key": key, "settlement": int(job["settlement"]),
            "entry_digest": job["entry_digest"], "king_digest": job["king_digest"],
            "king_kind": job["king_kind"], "format": art.format_id, "code_hash": art.code_hash,
            "image_digest": ctx.cfg.pod_image, **ident,
            "wall_ratio": ent.get("wall_ratio"), "worst_batch_ratio": ent.get("worst_batch_ratio"),
            "gpu_peak_mb": ent.get("peak_mb"),
            "unique_params": (ent.get("report") or {}).get("unique_params"),
            "graph_state_elements": ver.get("graph_state_elements"),
            **_base_provenance(ctx),
            "pool_sha256": pins.get("pool_sha256", ctx.pool_sha256),
            "draw_seed": pins.get("draw_seed"),
            "window_ids_sha256": pins.get("window_ids_sha256"),
            "audit_max_rel": ent.get("audit_max_rel"),
            "statistic": ctx.cfg.statistic,
            "base_model_sha256": _base_digest(ctx.cfg),
            # owner 2026-12-28: lane B's live window rules + pool in force
            **({"live_rules": dict(ctx.extra["live_rules"])}
               if (ctx.extra or {}).get("live_rules") else {}),
            **facts,
            "moe_verify": {"consistency": ver.get("consistency"),
                           "ablate_all": abl.get("all_experts_zero"),
                           "ablate_layer_min": min(layer) if layer else None}}


def _base_provenance(ctx: JobContext) -> dict:
    """The row's base-checkpoint fields: ``param_cap``, ``lane_d_digest``,
    ``lane_d_king_params`` (the lane D king rule), or ``param_cap``,
    ``reference_digest``, ``reference_params``, ``reference_label`` (a
    pinned reference, owner 2026-12-21)."""
    if _ref(ctx.bar):
        return {"param_cap": int(ctx.param_cap),
                "reference_digest": _ref(ctx.bar),
                "reference_params": int(ctx.lane_d_params),
                "reference_label": str(getattr(ctx.bar, "reference_label", "") or "")}
    return {"param_cap": int(ctx.param_cap),
            "lane_d_digest": str(ctx.bar.lane_d_digest),
            "lane_d_king_params": int(ctx.lane_d_params)}


def _base_digest(cfg) -> str | None:
    """sha256 of the canonical base-model pin (on every row it scored)."""
    if cfg.statistic != "base_skill" or not cfg.base_model:
        return None
    return hashlib.sha256(json.dumps(cfg.base_model, sort_keys=True, separators=(",", ":"))
                          .encode()).hexdigest()


def job_candidates(ctx: JobContext, key: str) -> list:
    """The job's live candidates for its draw: ``ctx.live``, or (with
    ``fetch_live``, 2026-12-28) this job's own windows fetched from the eval
    host now, under the box lock (one job's windows in box memory at a time).
    A failed fetch is ours: :class:`PodInfraError` (retried, never charged)."""
    fetch = getattr(ctx, "fetch_live", None)
    if fetch is None:
        return list(ctx.live)
    try:
        with _box(ctx):
            got = list(fetch())
    except (PodInfraError, JobFailed):
        raise
    except Exception as e:  # noqa: BLE001 — the eval host / ssh: ours, retried
        raise PodInfraError(f"windows fetch: {type(e).__name__}: {e}"[:200]) from e
    emit("windows", "info", key, fetched=sum("target" in w for w in got), stubs=len(got))
    return got


def _check_full(live: Sequence[Mapping]) -> None:
    """A fetched draw must carry every drawn window's arrays (a host reply
    missing one is ours, never the entry's)."""
    bad = [str(w.get("window_id")) for w in live if "history" not in w or "target" not in w]
    if bad:
        raise PodInfraError(f"windows fetch: {len(bad)} drawn window(s) without arrays "
                            f"(first {bad[0]})")


def _check_pins(ctx: JobContext, job: dict, live: list) -> None:
    """Refuse a draw that drifted since plan time (REVIEW lesson 5)."""
    pins = job.get("pins") or {}
    if not pins:
        return
    now = draw_pins(live, settlement=job["settlement"], block_hash=ctx.block_hash,
                    entry_digest=job["entry_digest"], king_digest=job["king_digest"],
                    pool_sha256=ctx.pool_sha256)
    bad = sorted(k for k in ("pool_sha256", "draw_seed", "window_ids_sha256")
                 if k in pins and pins[k] != now[k])
    if pins.get("lane_d_digest") and pins["lane_d_digest"] != str(ctx.bar.lane_d_digest):
        bad.append("lane_d_digest")
    if pins.get("reference_digest") and pins["reference_digest"] != _ref(ctx.bar):
        bad.append("reference_digest")
    if pins.get("param_cap") and int(pins["param_cap"]) != int(ctx.param_cap):
        bad.append("param_cap")
    if bad:
        raise JobFailed("draw_drift", f"{bad} differ from the plan-time pins")


def quarantine(provider, pod, why: str, cfg=None) -> None:
    """A pod whose Timestral forecasts or score table disagree with the eval
    host / the box beyond tolerance. Final audit of #1163 (MED-2/3): LOG-ONLY
    (CRIT ``laneb_pod_mismatch``) unless ``laneb_quarantine_on_mismatch``;
    then its executor id + NAT IP leave lane B's rentals for 24 h
    (:meth:`.dispatch.LiumJudgeProvider.quarantine`). The verdict never
    depends on it: the eval host's numbers / the box's scores are used."""
    if not bool(getattr(cfg, "laneb_quarantine_on_mismatch", False)):
        _log.error("laneb_pod_mismatch pod=%s host=%s (log only: "
                   "laneb_quarantine_on_mismatch is off): %s", getattr(pod, "pod_id", "?"),
                   getattr(pod, "host", "?"), str(why)[:200])
        return
    q = getattr(provider, "quarantine", None)
    try:
        if callable(q):
            q(pod, why)
        else:
            _mark_bad(provider, pod)
    except Exception as e:  # noqa: BLE001 — never masks the job's own outcome
        _log.warning("lane B arch: quarantine %s failed: %s", getattr(pod, "pod_id", "?"), e)


def _mark_bad(provider, pod: PodHandle) -> None:
    """A pod unreachable or refused before any work ran: keep its executor out
    of the retry's rental (providers without ``mark_bad`` skip this)."""
    mark = getattr(provider, "mark_bad", None)
    if callable(mark):
        try:
            mark(pod.pod_id)
        except Exception as e:  # noqa: BLE001 — never masks the job's own failure
            _log.warning("lane B arch: mark_bad %s failed: %s", pod.pod_id, e)


def _inflight(tr) -> str:
    """A re-attached pod's detached job (:meth:`.pod.Transport.run_state`):
    ``"running"`` / ``"done"`` when one is live or exited 0, else ``""`` (none,
    a failed one, an unreachable pod, or a transport without the probe: the
    job is pushed and launched as before)."""
    probe = getattr(tr, "run_state", None)
    if not callable(probe):
        return ""
    try:
        st = probe()
    except PodInfraError:
        return ""
    return "running" if st == "running" else "done" if st == 0 else ""


def _scrub(ctx: JobContext, pod: PodHandle, key: str) -> None:
    """Owner 2026-12-26 (a third-party Lium host can copy what it holds):
    delete the entry and any private king files from the judge pod before
    it is terminated (:meth:`~.pod.Transport.scrub`), whatever the job's
    outcome. Belt and braces: the pod is terminated next anyway, so a failed
    scrub is logged and never delays or blocks the terminate."""
    try:
        scrub = getattr(ctx.transport(pod), "scrub", None)
        if not callable(scrub):
            return
        scrub()
        emit("scrub", "ok", key)
    except Exception as e:  # noqa: BLE001 — the terminate still runs
        emit("scrub", "fail", key, err=type(e).__name__)


def _spill(tmp: Path, ordered, shadow_ws):
    """``ordered`` / ``shadow_ws`` with every window spilled to the box disk
    (:func:`.pod_scores.spill`: the request's ``histories.npz``, targets in
    ``tmp/score/``), positions ``("main", i)`` / ``("shadow", i)``."""
    sd = tmp / "score"
    sd.mkdir(parents=True, exist_ok=True)
    recs = PS.spill([w for _h, w in ordered], hist_npz=tmp / "req" / "histories.npz",
                    tgt_npz=sd / "targets.npz", set_name="main")
    out = [(h, r) for (h, _w), r in zip(ordered, recs, strict=True)]
    sh = list(shadow_ws or ())
    if sh:
        sh = PS.spill(sh, hist_npz=tmp / "req" / "shadow_dis" / "histories.npz",
                      tgt_npz=sd / "shadow_targets.npz", set_name="shadow")
    return out, sh


def _timestral_bound(req: Path) -> float:
    """The extra ssh bound of a request that asks the pod for Timestral."""
    try:
        spec = json.loads((Path(req) / "request.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0.0
    t = spec.get("timestral") or (spec.get("shadow_dis") or {}).get("timestral")
    return float(t["timeout_s"]) + TIMESTRAL_POD_MARGIN_S if t else 0.0


SCORE_LIVE_HALF = "live"       # the one half scored on the raw history (public=False)


def _score_sets(ctx, tmp: Path, ordered, shadow_ws) -> tuple[list, dict, dict]:
    """The score request's sets for a pulled job, the box's own forecasts by
    ``(set, model)`` (lazy) and its windows by set."""
    out = tmp / "out"
    sets, fcs, wins = [], {}, {}
    spec = json.loads((tmp / "req" / "request.json").read_text(encoding="utf-8"))
    main = [w for _h, w in ordered]
    shapes = window_shapes(main, ctx.horizon)
    if [int(x[-2]) for x in shapes] != [int(h) for h in spec["horizons"]]:
        raise ValueError("the windows' horizons are not the request's")
    with np.load(out / "forecasts.npz", allow_pickle=False) as z:
        keys = sorted(k for k in z.files if k.endswith("_q"))
    models = []
    for k in keys:
        idx = (spec.get("timestral") or {}).get("idx") if k == "tim_q" else None
        sh = shapes if idx is None else [shapes[int(i)] for i in idx]
        q = LazyRows.open(out / "forecasts.npz", k, sh)
        if q is None:
            continue
        fcs[("main", k)] = q
        models.append({"key": k, **({"idx": idx} if idx is not None else {})})
    sets.append(PS.score_set("main", hist="histories.npz", targets="targets.npz",
                             forecasts="forecasts.npz", windows=main,
                             horizons=spec["horizons"], models=models,
                             scaled=[h != SCORE_LIVE_HALF for h, _w in ordered]))
    wins["main"] = main
    sf = out / "shadow_dis.npz"
    if shadow_ws and sf.is_file():
        shs = window_shapes(list(shadow_ws), ctx.horizon)
        with np.load(sf, allow_pickle=False) as z:
            skeys = sorted(k for k in z.files if k.endswith("_q"))
        smodels = []
        for k in skeys:
            q = LazyRows.open(sf, k, shs)
            if q is not None:
                fcs[("shadow", k)] = q
                smodels.append({"key": k})
        if smodels:
            sets.append(PS.score_set("shadow", hist="shadow_dis/histories.npz",
                                     targets="shadow_targets.npz", forecasts="shadow_dis.npz",
                                     windows=list(shadow_ws),
                                     horizons=spec["shadow_dis"]["horizons"],
                                     models=smodels,
                                     scaled=[True] * len(shadow_ws)))
            wins["shadow"] = list(shadow_ws)
    return sets, fcs, wins


def pod_score_phase(tr, key: str, tmp: Path, sets: Sequence[Mapping], fcs: Mapping,
                    wins: Mapping) -> PS.PodScores:
    """Push the targets, run the pod's ``score`` step, fetch and VERIFY its
    table (:mod:`.pod_scores`); raises on any failure (the caller scores on
    the box instead)."""
    sd = tmp / "score"
    PS.write_request(sd, key=key, sets=sets)
    tr.push_score(sd)
    tr.run_score(timeout=PS.SCORE_TIMEOUT_S)
    tr.fetch_file("score_out/scores.npz", tmp / "scores.npz")
    req = json.loads((sd / "request.json").read_text(encoding="utf-8"))
    table = PS.load(tmp / "scores.npz", req)
    why = PS.verify(table, windows=wins, forecasts=fcs)
    if why:
        # audit M8: a rejected table is deleted, never given a second sample
        (tmp / "scores.npz").unlink(missing_ok=True)
        raise ValueError(f"verification: {why}")
    (tmp / "scores.verified").write_text("1", encoding="utf-8")
    return table


def _pod_scores(ctx, tr, key: str, tmp: Path, ordered, shadow_ws, pod=None
                ) -> PS.PodScores | None:
    """The verified pod score table of a pulled job, or None (the box scores
    it itself, exactly as before; logged). A table that failed the box's
    check quarantines its pod's host (re-audit N2)."""
    try:
        rep = json.loads((tmp / "out" / "reply.json").read_text(encoding="utf-8"))
        if rep.get("infra") or not (tmp / "out" / "forecasts.npz").is_file() \
                or not (rep.get("entry") or {}).get("ok") \
                or not (rep.get("king") or {"ok": True}).get("ok"):
            return None                       # nothing the verdict scores
        sets, fcs, wins = _score_sets(ctx, tmp, ordered, shadow_ws)
        table = pod_score_phase(tr, key, tmp, sets, fcs, wins)
    except Exception as e:  # noqa: BLE001 — never a verdict change: the box scores
        _log.warning("laneb_pod_scores_rejected %s (%s: %s): the box scores the job", key,
                     type(e).__name__, str(e)[:200])
        emit("score", "fail", key, vs="pod", err=type(e).__name__)
        if pod is not None and str(e).startswith("verification") and PS.is_forgery(str(e)):
            quarantine(ctx.provider, pod, f"score table rejected: {e}", ctx.cfg)
        return None
    emit("score", "ok", key, vs="pod", entries=len(table))
    return table


class NearThreshold(RuntimeError):
    """Audit M4: a verdict computed from the pod's scores is near one of its
    thresholds; the caller re-scores every window on the box."""


JOB_TTL_MARGIN_S = 3600.0


def _release(ctx, led, pod, key: str) -> None:
    """Scrub and terminate a job's pod (recorded terminated)."""
    _scrub(ctx, pod, key)
    try:
        ctx.provider.terminate(pod.pod_id)
        j = led.get(key)
        j["pod"] = {**(j.get("pod") or {}), **pod.record(), "terminated": True}
        emit("terminate", "ok", key)
    except Exception as e:  # noqa: BLE001 — logged loudly; the restart path retries it
        emit("terminate", "fail", key, err=type(e).__name__)


# the judge pod's work dir (2027-01-02, ceb8d7e7 dry run 2: a 6.5 GB /workspace
# volume and ENOSPC writing the verifier's stage): the request + the expected
# reply (job_reply_bytes, the materialised state included) + the pushed release,
# with a 2x margin, must be free before anything is pushed
WORKDIR_CODE_BYTES = 1 << 30
WORKDIR_MARGIN = 2.0


def workdir_need_bytes(req: Path) -> int:
    """The bytes a job needs free on its pod's work dir."""
    req_b = sum(f.stat().st_size for f in Path(req).rglob("*") if f.is_file())
    return int(WORKDIR_MARGIN * (req_b + job_reply_bytes(req) + WORKDIR_CODE_BYTES))


def _workdir_preflight(ctx, tr, pod, key: str, req: Path) -> None:
    """A fresh pod whose work dir cannot hold the job is released as ours
    (PodInfraError: uncharged; run_job's finally terminates it) and its
    executor / host leave lane B's rentals the way a lemon's do
    (:meth:`.dispatch.LiumJudgeProvider.quarantine`, else ``mark_bad``); the
    next attempt rents another. A transport without ``free_bytes`` (a test
    fake) is not checked."""
    free_of = getattr(tr, "free_bytes", None)
    if not callable(free_of):
        return
    need = workdir_need_bytes(req)
    free = int(free_of())
    if free >= need:
        return
    why = (f"work dir {free / 2 ** 30:.1f} GiB free < {need / 2 ** 30:.1f} GiB needed "
           f"(request + reply + code, x{WORKDIR_MARGIN:g})")
    emit("rent", "fail", key, reason="workdir_disk", free_gib=round(free / 2 ** 30, 1),
         need_gib=round(need / 2 ** 30, 1))
    try:
        q = getattr(ctx.provider, "quarantine", None)
        if callable(q):
            q(pod, why)
        else:
            _mark_bad(ctx.provider, pod)
    except Exception as e:  # noqa: BLE001 — never masks the infra outcome
        _log.warning("lane B arch: excluding %s failed: %s", getattr(pod, "pod_id", "?"), e)
    raise PodInfraError(f"disk preflight: {why}")


def job_reply_bytes(req: Path) -> int:
    """Audit H1: the disk a job's pulled reply takes on the box: every model's
    flat float64 forecasts (bar, entry, base, the lane D king / king, the
    Timestral copies; the shadow launches' too), from the request it was
    built from (one ``(sum C_i h_i, 9)`` row block a model)."""
    spec = json.loads((Path(req) / "request.json").read_text(encoding="utf-8"))
    rows = _rows_of(Path(req) / "histories.npz", spec["horizons"])
    n = sum(rows)
    tim = spec.get("timestral") or {}
    total = 5 * n + (sum(rows[int(i)] for i in tim.get("idx") or ()) if tim else 0)
    sd = spec.get("shadow_dis")
    if sd:
        total += 5 * sum(_rows_of(Path(req) / "shadow_dis" / "histories.npz", sd["horizons"]))
    # the external-screen hardening's materialised state (float32, capped)
    mat = 4 * int((spec.get("verify") or {}).get("materialise_max_elems") or 0)
    return int(total * 9 * 8) + mat


def _rows_of(npz: Path, horizons) -> list[int]:
    """Each window's forecast row count ``C_i x h_i`` from its stored history
    header (nothing but the npy headers is read)."""
    import zipfile

    from numpy.lib import format as npf

    out = []
    with zipfile.ZipFile(npz) as zf:
        for i, h in enumerate(horizons):
            with zf.open(f"h{i}.npy") as fh:
                ver = npf.read_magic(fh)
                read = npf.read_array_header_1_0 if ver == (1, 0) else npf.read_array_header_2_0
                shape, _f, _d = read(fh)
            c = int(shape[0]) if len(shape) == 2 and int(shape[0]) > 1 else 1
            out.append(c * int(h))
    return out


def _tim_spot_check(ctx, key: str, out: Path, ordered, shadow_ws, *, pod=None,
                    job: Mapping | None = None) -> None:
    """Audit M5: re-forecast a secret sample of the copies on the eval host
    (``ctx.extra["tim_check"]``, the normal lane D lock budget: the pod is
    already released) and compare with the pod's ``tim_q``. A mismatch: the
    eval host's forecasts for EVERY copy replace the pod's (``ctx.extra
    ["dis_ref_q"][key]``), CRIT, and the pod's host is quarantined. Re-audit
    N2: the check unavailable (:class:`.pod_scores.TimCheckUnavailable` only;
    anything else is a bug, raised) is ``reference_unavailable`` under enforce
    (ours: retried, never charged; never a pass) and logged under shadow."""
    from . import disguise as DR

    mode = DR.mode(ctx.cfg)
    check = (ctx.extra or {}).get("tim_check")
    if mode == "off" or not callable(check):
        return
    if mode == "shadow":
        wins = list(shadow_ws or ())
        f = Path(out) / "shadow_dis.npz"
    else:
        # owner 2026-12-31: the real-data guard's raw parents ride tim_q too
        wins = tim_windows(ctx, job, ordered)
        f = Path(out) / "forecasts.npz"
    if not wins or not f.is_file():
        return
    try:
        (q,) = _forecasts(f.parent, window_shapes(wins, ctx.horizon), "tim_q", lazy=True,
                          name=f.name)
    except PodInfraError as e:
        # audit 1163 LOW: our pod code writes a stored member of these windows;
        # anything else is the host's doing: infra, and the host is marked bad
        if pod is not None:
            quarantine(ctx.provider, pod, f"unreadable tim_q: {e}")
        if mode == "enforce":
            raise
        return                                   # shadow: _Disguise records it
    if not q:
        return                                   # _Disguise: reference_unavailable / recorded
    try:
        why = PS.tim_spot_check(q, wins, check)
    except PS.TimCheckUnavailable as e:
        if mode == "enforce":
            raise JobFailed("reference_unavailable",
                            f"Timestral spot check unavailable: {e}"[:200]) from None
        _log.warning("lane B arch: %s Timestral spot check unavailable in shadow (%s)", key,
                     str(e)[:160])
        return
    if not why:
        return
    _log.error("laneb_pod_timestral_mismatch %s: %s; the eval host forecasts every copy",
               key, why)
    if pod is not None:
        quarantine(ctx.provider, pod, f"Timestral mismatch: {why}", ctx.cfg)
    try:
        ctx.extra.setdefault("dis_ref_q", {})[key] = check(wins)
    except PS.TimCheckUnavailable as e:  # ours: retried, never charged
        raise JobFailed("reference_unavailable", f"eval host after a pod mismatch: "
                        f"{e}"[:200]) from None


def _tim_from_host(ctx, key: str, ordered, shadow_ws, job: Mapping | None = None) -> None:
    """Audit 1163 MED-A2: the eval host's Timestral for EVERY copy of a
    near-threshold verdict (``ctx.extra["dis_ref_q"][key]``), unless it is
    there already (a mismatch). Unavailable under enforce: ours, retried."""
    from . import disguise as DR

    mode = DR.mode(ctx.cfg)
    check = (ctx.extra or {}).get("tim_check")
    if mode == "off" or not callable(check) or \
            key in ((ctx.extra or {}).get("dis_ref_q") or {}):
        return
    wins = list(shadow_ws or ()) if mode == "shadow" else tim_windows(ctx, job, ordered)
    if not wins:
        return
    try:
        ctx.extra.setdefault("dis_ref_q", {})[key] = check(wins)
    except PS.TimCheckUnavailable as e:
        if mode == "enforce":
            raise JobFailed("reference_unavailable",
                            f"eval host Timestral for a near verdict: {e}"[:200]) from None
        _log.warning("lane B arch: %s eval host Timestral unavailable in shadow (%s)", key, e)


_DISK_CRIT: set = set()


def _disk_crit(why: str) -> None:
    """Re-audit N3: one CRIT line per distinct shortfall (rounded), not one per
    job or boundary."""
    import re

    code = "laneb_mem_short" if str(why).startswith("memory") else "laneb_disk_short"
    tag = re.sub(r"[0-9.]+ GiB (free|available)", "", str(why))[:120]
    if tag in _DISK_CRIT:
        _log.warning("%s (again): %s", code, str(why)[:200])
        return
    _DISK_CRIT.add(tag)
    _log.error("%s CRIT: %s", code, str(why)[:300])


def _checked(ctx: JobContext, root: Path, digest: str):
    """The entry's :func:`.artifact.check_entry`, through the boundary's
    :class:`.artifact.CheckCache` when there is one: the plan-time result is
    reused only while the files are unchanged (any change re-hashes)."""
    cache = getattr(ctx, "artifact_cache", None)
    if cache is None:
        return check_entry(root, ctx.cfg, param_cap=ctx.param_cap, contexts=ctx.contexts)
    return cache.check(root, ctx.cfg, param_cap=ctx.param_cap, contexts=ctx.contexts,
                       digest=digest)


def run_job(ctx: JobContext, key: str) -> str:
    """Drive ``key`` to a ledger outcome; returns the job's final status.
    Never raises for a job-level fault; the pod is always terminated."""
    led = Ledger(ctx.state)
    job = led.get(key)
    if job is None or not led.start(key, max_attempts=ctx.cfg.max_attempts):
        return "skip" if job is None else job["status"]
    ctx.persist()
    pod: PodHandle | None = None
    rec = job.get("pod") or {}
    if rec.get("pod_id") and not rec.get("terminated"):
        pod = PodHandle.from_record(rec)                         # re-attach
        emit("reattach", "info", key)
    reattached = pod is not None
    tmp = Path(tempfile.mkdtemp(prefix="laneb_arch_job_", dir=str(ctx.work)))
    defence = is_defence(job)
    disk = None
    try:
        if defence and ctx.bar.arch_dir is None:
            raise JobFailed("no_arch_king_dir", "defence job without the arch king's files")
        if defence and _ref(ctx.bar):
            raise JobFailed("defence_off", "a pinned reference turns the lane D re-check off")
        try:
            art = _checked(ctx, _entry_dir(ctx, job), str(job["entry_digest"]))
        except ArtifactRefused as e:
            if defence:
                raise JobFailed("arch_king_refused", e.code) from e
            led.refuse(key, e.code, detail=e.detail)
            emit("artifact", "fail", key, code=e.code)
            return "refused"
        king_art = None
        if job["king_kind"] == "arch":
            try:
                king_art = check_entry(ctx.bar.arch_dir, ctx.cfg, param_cap=ctx.param_cap,
                                       contexts=ctx.contexts)
            except ArtifactRefused as e:
                raise JobFailed("arch_king_refused", e.code) from e
        emit("artifact", "ok", key, code_hash=art.code_hash[:12])
        tm = _timing(ctx.cfg, ctx.timing)
        taken: set = set()
        # 2026-12-28: fetched now (one job's windows in box memory), dropped
        # when this job returns; the re-draw + plan-time pins prove they are
        # the planned windows
        cands = job_candidates(ctx, key)
        live = live_draw(cands, ctx.cfg, settlement=job["settlement"],
                         block_hash=ctx.block_hash, entry_digest=job["entry_digest"],
                         king_digest=job["king_digest"], timing=tm, taken=taken)
        _check_pins(ctx, job, live)
        if getattr(ctx, "fetch_live", None) is not None:
            _check_full(live)
        del cands                                   # the drawn ones live on in ``live``
        # owner 2026-12-29: with the lane D cut the half is EVERY kept window
        n_pub = len(ctx.public) if lane_d_cut(ctx.cfg) else ctx.cfg.public_windows
        public = [] if defence else draw(
            list(ctx.public), n_pub,
            seed=draw_seed(settlement=job["settlement"], block_hash=ctx.block_hash,
                           entry_digest=job["entry_digest"],
                           king_digest=job["king_digest"], half="public"),
            per_source_cap=1.0, taken=taken)
        if not live or (not public and not defence):
            raise JobFailed("no_windows", f"live {len(live)} public {len(public)}")
        emit("windows", "ok", key, live=len(live), public=len(public))
        with _box(ctx):
            ordered, live_idx, pub_idx, facts = _request(ctx, key, job, art, live, public,
                                                         tmp / "req", king_art=king_art)
            shadow_ws = facts.pop(SHADOW_FACT, [])
            n_conf, n_all = facts.pop(CONFIRM_FACT, (0, 1))
            # owner 2026-12-30 (box memory, .pod_scores): every window now lives
            # on the box disk (the request's histories + its targets beside it)
            # until the verdict reads it; a job in flight holds kilobytes
            ordered, shadow_ws = _spill(tmp, ordered, shadow_ws)
        del live, public
        # audit H1 (box disk): the job's pulled reply must fit beside every other
        # job in flight before anything is rented (refused as infra, never charged)
        disk = PS.DiskReservation(ctx.work, key, job_reply_bytes(tmp / "req"))
        run_s = (ctx.cfg.job_timeout_seconds * (1.5 if shadow_ws else 1.0)
                 * (n_all / max(n_all - n_conf, 1)) + _timestral_bound(tmp / "req"))
        gate = (ctx.extra or {}).get("pull_gate")
        lane_d = (ctx.extra or {}).get("lane_d_running")
        PS.mem_guard(lane_d, "job start")         # audit 1163: beside a lane D step
        if pod is None:
            try:
                kw = {}
                if "ttl_s" in inspect.signature(ctx.provider.rent).parameters:
                    # audit M6: the Lium TTL covers the job's whole bound (its
                    # run, the pod's Timestral and score steps, push and pull)
                    kw["ttl_s"] = max(float(getattr(ctx.cfg, "ttl_hours", 3.0)) * 3600.0,
                                      run_s + PS.SCORE_TIMEOUT_S + JOB_TTL_MARGIN_S)
                pod = ctx.provider.rent(sku=ctx.cfg.pod_sku, image=ctx.cfg.pod_image,
                                        label=f"laneb-arch-{hashlib.sha256(key.encode()).hexdigest()[:10]}",
                                        **kw)
            except Exception as e:  # noqa: BLE001 — a rental failure is ours
                raise PodInfraError(f"rent: {type(e).__name__}") from e
            led.stage(key, "rent", **pod.record())
            ctx.persist()
        emit("rent", "ok", key, sku=getattr(pod, "sku", "") or ctx.cfg.pod_sku)
        tr = ctx.transport(pod)
        # 2026-12-31 (detached runs, .pod): a re-attached pod whose job is still
        # running (or finished cleanly) is never pushed over: re-pushing the
        # code / request under a live run could break it mid-flight
        inflight = _inflight(tr) if reattached else ""
        if not reattached:
            # 2027-01-02: the work dir must hold the job before anything is pushed
            _workdir_preflight(ctx, tr, pod, key, tmp / "req")
        bundle, head = ctx.code_bundle()
        try:
            if not inflight:
                tr.push_code(bundle, head)
            ident = check_hello(tr.hello(), expected_git_head=ctx.expected_git_head,
                                expected_package_hash=ctx.expected_package_hash, cfg=ctx.cfg,
                                expected_sku=getattr(pod, "sku", ""))
        except HandshakeRefused as e:
            emit("handshake", "fail", key, fields=",".join(e.fields))
            _mark_bad(ctx.provider, pod)
            raise PodInfraError(str(e)) from e
        except PodInfraError:
            _mark_bad(ctx.provider, pod)
            raise
        emit("handshake", "ok", key, code=ident["pod_code_hash"][:12])
        led.stage(key, "push")
        if not inflight:
            tr.push_dir(tmp / "req", "req")
        emit("push", "ok", key, **({"reattached_run": inflight} if inflight else {}))
        led.stage(key, "run")
        ctx.persist()
        # shadow disguised copies (owner direction 2026-12-29): the pod skips
        # them past 0.8 x the job timeout; the extra half lets them finish, so
        # a job that completes in off can never time out because of them
        tr.run_job(timeout=run_s)
        emit("run", "ok", key)
        # the pull is streamed to disk (2026-12-29) and every reply is read per
        # window (2026-12-30): no box memory, so it no longer waits on the box lock
        disk.check("pull")                        # audit H1: still room for the reply
        PS.mem_guard(lane_d, "pull", wait_s=PS.MEM_WAIT_S)   # final audit MED-5
        tr.pull(tmp / "out")
        emit("pull", "ok", key)
        disk.reduce(disk.nbytes)                  # re-audit N4: the bytes are on disk now
        # owner 2026-12-30 (.pod_scores): the pod scores every window AFTER this
        # pull; the box verifies a secret sample and only aggregates. Any
        # failure: the box scores the job itself, as before. Audit 1162 M3:
        # only once every job of the boundary in flight has pulled too
        table = None
        if gate is not None:
            gate.pulled(key)
        if not defence and (gate is None or gate.ready(key)):
            table = _pod_scores(ctx, tr, key, tmp, ordered, shadow_ws, pod)
        elif not defence:
            # audit 1163 B1: another job of the boundary has not pulled yet (it
            # may still start): no target leaves the box; the pod is released
            # at once and the box scores this job
            _log.info("lane B arch: %s: a sibling job has not pulled; the box scores it", key)
        # audit L3: the pod's work is done; it is never billed while the verdict
        # waits for the box lock
        _release(ctx, led, pod, key)
        done, pod = pod, None
        # audit M5: a secret sample of the pod's Timestral forecasts re-forecast
        # on the eval host; a mismatch takes the eval host's forecasts (CRIT) and
        # quarantines the pod's host (re-audit N2)
        _tim_spot_check(ctx, key, tmp / "out", ordered, shadow_ws, pod=done, job=job)
        if not defence and _materialise_spec(ctx) and _entry_ran_clean(tmp / "out"):
            # external-screen hardening: the materialised state, before any
            # verdict exists (flagged under enforce: refused, never judged).
            # 2027-01-02 (dry run of ceb8d7e7): only for an entry (and bar)
            # that ran clean; a faulted one has no verifier report and goes
            # to _decide, which charges it
            PS.mem_guard(lane_d, "materialised screen", wait_s=PS.MEM_WAIT_S)
            if _materialised_screen(ctx, led, key, job, tmp / "out"):
                return "refused"
        if table is None:
            PS.mem_guard(lane_d, "box re-score", wait_s=PS.MEM_WAIT_S)
        with _box(ctx):
            _keep_reply(ctx, key, tmp / "out")
            if shadow_ws:
                _shadow_off_timeout(tmp / "out", float(ctx.cfg.job_timeout_seconds))
            if defence:
                return _decide_defence(ctx, led, key, job, tmp / "out", ordered, live_idx,
                                       ident=ident)
            # audit M4 / 1163 MED-A2: a verdict near a threshold takes neither
            # the pod's scores nor the pod's Timestral
            pod_tim = key not in ((ctx.extra or {}).get("dis_ref_q") or {})
            try:
                with PS.active(table):
                    return _decide(ctx, led, key, job, art, ident, tmp / "out", ordered,
                                   live_idx, pub_idx, facts, shadow_ws=shadow_ws,
                                   near_check=table is not None or pod_tim)
            except NearThreshold as e:
                near = e
        _log.warning("lane B arch: %s near a threshold (%s): every window re-scored on the "
                     "box with the eval host's Timestral", key, near)
        emit("score", "info", key, vs="pod", near=str(near)[:80])
        # final audit LOW: the eval host is asked OUTSIDE lane B's box lock
        _tim_from_host(ctx, key, ordered, shadow_ws, job)
        PS.mem_guard(lane_d, "box re-score", wait_s=PS.MEM_WAIT_S)
        with _box(ctx):
            return _decide(ctx, led, key, job, art, ident, tmp / "out", ordered, live_idx,
                           pub_idx, facts, shadow_ws=shadow_ws)
    except PS.DiskShort as e:
        # re-audit N3: the box disk (audit 1163: or its memory beside a lane D
        # step) is ours and never spends an attempt; CRIT once per shortfall
        what = "memory" if isinstance(e, PS.MemShort) else "disk"
        st = led.defer(key, f"{what}: {e}"[:200])
        emit("run", "fail", key, code=what, outcome=st)
        _disk_crit(str(e))
        return st
    except (PodInfraError, JobFailed) as e:
        code = getattr(e, "code", None) or "infra"
        st = led.fail(key, f"{code}: {e}"[:200], max_attempts=ctx.cfg.max_attempts)
        emit("run", "fail", key, code=code, outcome=st)
        # the event line is sanitised to 120 chars: the full reason goes here
        # (2026-12-13 dry run: a judge-pod sandbox boot failure was unreadable)
        _log.warning("lane B arch job %s failed (%s, %s): %s", key, code, st, e)
        return st
    except Exception as e:  # noqa: BLE001 — our bug, never the miner's: retried, then abandoned
        st = led.fail(key, f"internal: {type(e).__name__}: {e}"[:200],
                      max_attempts=ctx.cfg.max_attempts)
        emit("run", "fail", key, code="internal", outcome=st)
        _log.warning("lane B arch job %s failed (internal, %s): %s: %s", key, st,
                     type(e).__name__, e)
        return st
    finally:
        if pod is not None:
            _release(ctx, led, pod, key)
        ctx.persist()
        shutil.rmtree(tmp, ignore_errors=True)
        if disk is not None:
            disk.release()
        # re-audit N1: the eval host's Timestral override lives for this job only
        ((ctx.extra or {}).get("dis_ref_q") or {}).pop(key, None)


def _entry_ran_clean(out: Path) -> bool:
    """Whether the pulled reply holds a verifier report the materialised
    screen can need: the entry ran clean (``entry.ok``) and so did an arch
    king. The pod writes ``verify`` (and its ``materialised`` record) only
    after the entry's own run passed; an entry fault (a failed export,
    ``too_slow``, a non-finite forecast, a ``VerifyFailed``) or a bar fault
    has none. 2027-01-02 (dry run of ceb8d7e7): the screen ran first and
    raised "no materialised report" (infrastructure), so a charged entry
    fault became an uncharged retry on every attempt, never judged. A
    reply that does not parse, or a pod infra reply, still goes to the
    screen / :func:`_reply`, which fail it as ours (unchanged)."""
    try:
        rep = json.loads((Path(out) / "reply.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    if not isinstance(rep, dict) or rep.get("infra"):
        return True
    king = rep.get("king")
    king_ok = not isinstance(king, dict) or bool(king.get("ok"))
    return bool((rep.get("entry") or {}).get("ok")) and king_ok


def _materialise_spec(ctx) -> dict:
    """The verifier's materialise request (``{}`` unless
    ``external_screen_materialised`` and the screen is on): the frontier cap
    is twice the parameter cap (float32 on the pull)."""
    cfg = ctx.cfg
    if not getattr(cfg, "external_screen_materialised", False) or \
            str(getattr(cfg, "external_screen", "off") or "off") == "off":
        return {}
    return {"materialise": True, "materialise_max_elems": 2 * int(ctx.param_cap)}


_MAT_SETUP: dict = {}


def _mat_setup(cfg):
    from .external_screen import screen_setup

    path = str(getattr(cfg, "external_screen_private", "") or "")
    try:
        mt = Path(path).stat().st_mtime if path else 0.0
    except OSError:
        mt = -1.0
    key = (path, mt)
    if key not in _MAT_SETUP:
        _MAT_SETUP.clear()
        _MAT_SETUP[key] = screen_setup(path, hardened=True)
    return _MAT_SETUP[key]


def _materialised_screen(ctx, led, key: str, job: dict, out: Path) -> bool:
    """Rule 1 with the hardening on the pulled ``materialised.safetensors``
    (:func:`.external_stream.screen_materialised`). Under enforce (the
    external screen's mode at this settlement): flagged = the job is refused
    (typed code, UNCHARGED: its record says so) and True is returned; a
    missing, unreadable or incomplete state = :class:`PodInfraError` (the
    job fails as ours and is retried, never judged). Otherwise the record
    is only kept on the job (``external_screen_materialised``)."""
    from . import external_screen as X
    from .external_stream import MATERIALISED_FILE, screen_materialised

    cfg = ctx.cfg
    mode = X.mode_in_force(cfg, int(job["settlement"]))
    t0 = time.monotonic()
    rec = {"schema": X.SCHEMA + "+materialised", "mode": mode, "verdict": "", "why": []}
    path = Path(out) / MATERIALISED_FILE
    try:
        reply = json.loads((Path(out) / "reply.json").read_text(encoding="utf-8"))
        mrep = ((reply.get("verify") or {}).get("materialised") or {})
    except (OSError, ValueError):
        mrep = {}
    rec["pod"] = {k: v for k, v in mrep.items() if k in ("frontier", "screened", "pooled",
                                                         "elems", "stored_views", "bytes",
                                                         "incomplete")}
    why = ""
    if mrep.get("incomplete"):
        why = "incomplete: " + str(mrep["incomplete"])[:120]
    elif not mrep:
        why = "no materialised report"
    elif not path.is_file():
        why = "no materialised state" if mrep.get("screened") or mrep.get("pooled") else ""
    w = None
    if not why and path.is_file():
        try:
            su = _mat_setup(cfg)
            cache = str(getattr(cfg, "external_screen_cache_dir", "") or "") or \
                str(Path(ctx.work) / X.CACHE_DIR)
            store = X.TensorStore(cache, max_bytes=int(getattr(
                cfg, "external_screen_cache_mb", 1536)) << 20)
            w = screen_materialised(path, Path(_entry_dir(ctx, job)) / "weights.safetensors", su,
                                    store, deadline=time.monotonic() + float(getattr(
                                        cfg, "external_screen_entry_timeout_seconds", 300.0)))
        except Exception as e:  # noqa: BLE001 — ours, never the miner's
            why = f"screen: {type(e).__name__}: {e}"[:160]
    if w is not None:
        rec.update(verdict="external_weights" if w.get("flagged") else
                   "incomplete" if int(w.get("unchecked_tensors") or 0) else "clear",
                   why=list(w.get("why") or []),
                   matched_entry_elems=int(w.get("matched_entry_elems") or 0),
                   models={k: {x: v.get(x) for x in ("ext_share", "kinds")}
                           for k, v in (w.get("models") or {}).items()},
                   stream={k: v for k, v in (w.get("stream") or {}).items() if k != "top"},
                   pairs=list(w.get("pairs") or [])[:4])
    elif not why:
        rec["verdict"] = "clear"                      # nothing computed from the state
    if why:
        rec.update(verdict="incomplete", reason=why)
    if rec["verdict"] == "incomplete" and not why:
        why = "incomplete (unchecked registry tensors)"
    rec["seconds"] = round(time.monotonic() - t0, 2)
    job["external_screen_materialised"] = dict(rec)
    flagged = rec["verdict"] == "external_weights"
    emit("external", ("fail" if mode == "enforce" else "shadow") if flagged else
         "info" if why else "ok", key, route="materialised", mode=mode,
         verdict=rec["verdict"])
    if mode != "enforce":
        return False
    if flagged:
        led.refuse(key, X.CODE)
        job["external_screen"] = {**rec, "code": X.CODE, "refused": True, "charged": False}
        _log.warning("lane B arch: %s REFUSED at the materialised screen (%s, uncharged): %s",
                     str(job.get("entry_digest"))[:12], X.CODE, "+".join(rec["why"]) or "-")
        ctx.persist()
        return True
    if why:
        raise PodInfraError(f"materialised screen {why}")
    return False


def _proven_fault_code(ent: Mapping) -> str | None:
    """The entry's recorded fault code when the reply PROVES a miner fault, else
    None (ambiguous: uncharged). A code must be a non-empty string that is
    not an infrastructure code (``infra*``, ``sandbox*``: the pod's or ours)."""
    code = ent.get("code")
    if not isinstance(code, str) or not code.strip():
        return None
    c = code.strip()
    if c.startswith(("infra", "sandbox")):
        return None
    return c


def _reply(out: Path, key: str) -> dict:
    try:
        reply = json.loads((out / "reply.json").read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise PodInfraError("no reply.json from the pod (uncharged)") from e
    except ValueError as e:
        raise PodInfraError("reply.json does not parse (uncharged)") from e
    if reply.get("schema") != REPLY_SCHEMA or reply.get("job_key") != key:
        raise PodInfraError("reply schema / key mismatch")
    if reply.get("infra"):
        raise PodInfraError(f"pod infra: {str(reply['infra'])[:2000]}")
    return reply


def _base_kw(ctx, base_q, idx) -> dict:
    """The base-model score's arguments for one half (``statistic =
    "base_skill"``: the pod's ``base_q`` = the pinned base model's forecasts
    on the same windows; missing = a hard fail, never the old statistic)."""
    cfg = ctx.cfg
    if cfg.statistic != "base_skill":
        return {}
    if base_q is None:
        raise PodInfraError("base model forecasts (base_q) missing")
    return {"statistic": "base_skill", "fc_base": _at(base_q, idx),
            "base_floor": cfg.base_floor, "base_clip": cfg.base_clip}


def _forecasts(out: Path, shapes, *keys, lazy: bool | str = False,
               name: str = "forecasts.npz") -> list:
    """The pod's ``forecasts.npz`` arrays (``laneb-arch-reply/2``: each one
    flat ``(sum C_i * h_i, 9)``, :func:`.stats.pack`) as per-window arrays
    of ``shapes``; ``None`` for an absent key, ``False`` for one that does
    not hold exactly those windows. ``lazy`` (owner 2026-12-29, the lane D
    cut): each key a :class:`.stats.LazyRows` (every window read from the
    file when used, the same float64 values); a key that cannot be read so
    is :class:`.pod.PodInfraError` (audit 1161 LOW-1: never read whole).
    ``lazy = "strict"`` (2026-12-30, the box OOM: the retro read an 11.3 GB
    reply whole): a key that cannot be read lazily (not a stored C-order
    float64 member) is ``ValueError`` (ours, retried), never read whole."""
    if lazy:
        got = []
        with np.load(out / name, allow_pickle=False) as z:
            files = set(z.files)
        for k in keys:
            if k not in files:
                got.append(None)
                continue
            q = LazyRows.open(out / name, k, shapes)
            if q is None:
                # audit 1161 LOW-1: never read whole (a reply is up to ~11 GB):
                # ours, retried (the pod writes stored members of these windows)
                why = (f"{name}: {k} is not a stored (sum C_i h_i, 9) float64 member of "
                       "these windows (never read whole)")
                if lazy == "strict":
                    raise ValueError(why)
                raise PodInfraError(why)
            got.append(q)
        return got
    got = []
    with np.load(out / name, allow_pickle=False) as z:
        for k in keys:
            if k not in z.files:
                got.append(None)
                continue
            u = unpack(np.array(z[k]), shapes)
            got.append(False if u is None else u)
    return got


def _at(q, idx):
    return take(q, idx)


def _coupling(ctx, key, job, reply, ordered, ident, *slots) -> dict | None:
    """Owner 2026-12-29 (.coupling): each model's coupling record with the
    flagged windows' half and window id, plus the judge pod's GPU; None when
    every record is clean. Written on the job (and the row's ``coupling``
    extension) and logged in full (an event line is cut to 120 chars)."""
    from .coupling import with_window_ids

    out = {}
    for name, slot in slots:
        rec = with_window_ids((reply.get(slot) or {}).get("coupling"), ordered)
        if rec is not None:
            out[name] = rec
    if not out:
        return None
    out["gpu"] = str((ident or {}).get("pod_gpu") or "")
    out["sku"] = str((job.get("pod") or {}).get("sku") or "")
    for name, rec in out.items():
        if isinstance(rec, dict):
            _log.warning("lane B arch job %s %s coupling %s: %s; windows %s (gpu %s)", key,
                         name, rec.get("verdict"), _coupling_line(rec),
                         [(w.get("window_id"), w.get("d1"), w.get("d2"), w.get("s_rel"))
                          for w in rec.get("windows") or ()][:8], out["gpu"])
    return out


REPLY_DIR = "laneb_replies"


def keep_reply_wanted(reply: Mapping) -> bool:
    """Owner 2026-12-29 (.coupling): a reply with any model fault or any
    flagged audit window is kept beside the state (the evidence used to be
    lost with the job's temp dir)."""
    for slot in ("king", "entry"):
        m = reply.get(slot)
        if not isinstance(m, Mapping):
            continue
        if not m.get("ok"):
            return True
        if ((m.get("coupling") or {}).get("verdict") or "clean") != "clean":
            return True
    return any(not (v or {}).get("ok") or ((v or {}).get("coupling") or {}).get(
        "verdict", "clean") != "clean" for v in (reply.get("kings") or {}).values())


def _keep_reply(ctx, key: str, out: Path) -> Path | None:
    """Copy the pod's ``reply.json`` to ``<state dir>/laneb_replies/<settlement>/
    <job key with ":" -> "_">.json`` when :func:`keep_reply_wanted`. Never fails
    a job (a write error is logged)."""
    d = (getattr(ctx, "extra", None) or {}).get("reply_dir")
    if not d:
        return None
    try:
        src = Path(out) / "reply.json"
        reply = json.loads(src.read_text(encoding="utf-8"))
        if not keep_reply_wanted(reply):
            return None
        dest = Path(d) / key.split(":")[0] / (key.replace(":", "_") + ".json")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        shutil.copyfile(src, tmp)
        tmp.replace(dest)
        _log.warning("lane B arch job %s: reply kept at %s", key, dest)
        return dest
    except Exception as e:  # noqa: BLE001 — evidence only
        _log.warning("lane B arch job %s: keeping the reply failed (%s: %s)", key,
                     type(e).__name__, e)
        return None


def _coupling_line(rec) -> str:
    from .coupling import detail

    return detail(rec)


def _bar_fault(ctx, led, key, job, model: dict, *, ordered, ident, outcome: str,
               reply: dict, slot: str) -> str:
    """The sitting king could not be the bar on this job. Owner 2026-12-29
    (.coupling): a ``systematic`` (non-gross) batch_coupled is a SOFT strike
    (counted toward ``bar_fault_strikes``); anything else keeps the hard
    rule (vacated at the next fold). The code, detail and coupling record
    are kept on the job (they used to be dropped)."""
    from .coupling import soft_king_fault

    code = str(model.get("code") or "bar_fault")
    soft = soft_king_fault(model)
    coup = _coupling(ctx, key, job, reply, ordered, ident, ("king", slot))
    led.bar_faulted(key, code, soft=soft, detail=str(model.get("detail") or ""),
                    coupling=coup)
    emit("verdict", "info", key, outcome=outcome, code=code, soft=soft)
    _log.warning("lane B arch job %s: %s (%s strike) %s: %s", key, outcome,
                 "soft" if soft else "hard", code, str(model.get("detail") or "")[:300])
    return "bar_fault"


def _decide_defence(ctx, led, key, job, out: Path, ordered, live_idx, ident=None) -> str:
    """The arch king's re-check: the king sat in the entry slot, the lane D
    king is the reference. A king that cannot run (entry slot fault) is a
    bar fault (vacated at the next fold, the existing fault path; a
    non-gross batch_coupled is a soft strike, owner 2026-12-29)."""
    reply = _reply(out, key)
    ent = reply.get("entry") or {}
    if not ent.get("ok"):
        return _bar_fault(ctx, led, key, job, ent, ordered=ordered, ident=ident,
                          outcome="defence_bar_fault", reply=reply, slot="entry")
    shapes = window_shapes([w for _h, w in ordered], ctx.horizon)
    ref_q, king_q, base_q = _forecasts(out, shapes, "bar_q", "entry_q", "base_q",
                                       lazy=True)   # 2026-12-30: box memory, every source
    if ref_q is None or entry_forecast_problem(ref_q, shapes) is not None:
        raise PodInfraError("lane D king forecast unusable in a defence")
    if not king_q or base_q is False:
        raise PodInfraError("arch king / base forecast shape in a defence")
    live_w = [ordered[i][1] for i in live_idx]
    lh = score_half(live_w, _at(king_q, live_idx), _at(ref_q, live_idx), horizon=ctx.horizon,
                    public=False, floor=ctx.cfg.window_ratio_floor,
                    **_base_kw(ctx, base_q, live_idx))
    row = defence_verdict(lh, ctx.terms, seed=f"laneb-arch-defence|{key}")
    row.update(job_key=key, king_digest=job["entry_digest"],
               lane_d_digest=str(ctx.bar.lane_d_digest),
               pool_sha256=(job.get("pins") or {}).get("pool_sha256", ctx.pool_sha256),
               draw_seed=(job.get("pins") or {}).get("draw_seed"),
               window_ids_sha256=(job.get("pins") or {}).get("window_ids_sha256"),
               audit_max_rel=ent.get("audit_max_rel"))
    coup = _coupling(ctx, key, job, reply, ordered, ident, ("king", "entry"))
    if coup is not None:
        row["coupling"] = coup
    led.judged(key, row)
    if coup is not None:
        led.get(key)["coupling"] = coup
    emit("verdict", "ok", key, outcome="defence", lost=row["lost"])
    return "judged"


def _decide(ctx, led, key, job, art, ident, out: Path, ordered, live_idx, pub_idx,
            facts, shadow_ws=(), near_check: bool = False) -> str:
    reply = _reply(out, key)
    king = reply.get("king")
    if job["king_kind"] == "arch" and isinstance(king, dict) and not king.get("ok"):
        return _bar_fault(ctx, led, key, job, king, ordered=ordered, ident=ident,
                          outcome="bar_fault", reply=reply, slot="king")
    ent = reply.get("entry") or {}
    prov = _provenance(ctx, key, job, art, ident, reply, facts)
    # owner 2026-12-29 (.coupling): the entry's and the king's flagged
    # windows (measured values, window ids, the GPU), on the row and the job
    coup = _coupling(ctx, key, job, reply, ordered, ident, ("entry", "entry"), ("king", "king"))
    if coup is not None:
        prov["coupling"] = coup
        led.get(key)["coupling"] = coup
    if not ent.get("ok"):
        # owner 2027-01-02 (retry attribution): only a PROVEN miner fault is
        # charged, i.e. the pod recorded the entry's own fault code. A reply
        # that says "not ok" without one (or with an infrastructure code) is
        # ambiguous: ours, an uncharged retry, never a loss. New judgements
        # only; nothing already judged or folded is re-read.
        code = _proven_fault_code(ent)
        if code is None:
            raise PodInfraError(f"entry not ok without a recorded miner fault code "
                                f"({str(ent.get('code') or '-')[:60]}): ambiguous, uncharged")
        row = verdict_row(entry_fault_verdict(code), hotkey=job["hotkey"], uid=job["uid"],
                          provenance=prov)
        led.judged(key, row)
        emit("verdict", "ok", key, outcome="charged_loss", code=code)
        return "judged"
    shapes = window_shapes([w for _h, w in ordered], ctx.horizon)
    bar_q, ent_q, ref_q, base_q = _forecasts(out, shapes, "bar_q", "entry_q", "ref_q", "base_q",
                                             lazy=True)   # 2026-12-30: box memory, every source
    if base_q is False:
        raise PodInfraError("base model forecast shape")
    if ent_q is None:
        raise PodInfraError("entry forecasts (entry_q) missing")
    why = "forecast_malformed" if ent_q is False else entry_forecast_problem(ent_q, shapes)
    if why is not None:
        row = verdict_row(entry_fault_verdict(why), hotkey=job["hotkey"], uid=job["uid"],
                          provenance=prov)
        led.judged(key, row)
        emit("verdict", "ok", key, outcome="charged_loss", code=why)
        return "judged"
    if not bar_q:
        raise PodInfraError("bar forecast shape")
    live_w = [ordered[i][1] for i in live_idx]
    pub_w = [ordered[i][1] for i in pub_idx]
    floor = ctx.cfg.window_ratio_floor
    halves: dict = {}
    verdicts: list = []
    dis = _Disguise(ctx, key, job, ordered, ent_q, base_q, shadow_ws=shadow_ws, out=out,
                    reply=reply)

    def verdict_vs(bq, tag):
        lh = score_half(live_w, _at(bq, live_idx), _at(ent_q, live_idx), horizon=ctx.horizon,
                        public=False, floor=floor, **_base_kw(ctx, base_q, live_idx))
        ph = score_half(pub_w, _at(bq, pub_idx), _at(ent_q, pub_idx), horizon=ctx.horizon,
                        public=True, floor=floor, **_base_kw(ctx, base_q, pub_idx))
        emit("score", "ok", key, vs=tag, live=int(lh.x.size), public=int(ph.x.size),
             bar_faults=lh.bar_faults + ph.bar_faults)
        halves[tag] = (lh, ph, bq)               # the augmentation guard reuses them
        seed = f"laneb-arch|{key}" + ("" if tag == "bar" else f"|{tag}")
        old = judge(lh, ph, ctx.terms, seed=seed,
                    public_expected=len(pub_w), public_weight=ctx.cfg.public_weight,
                    live_guard_tau=getattr(ctx.cfg, "live_guard_tau", None),
                    crown_alpha=crown_alpha(ctx.terms, job))
        # owner 2026-12-28 ~23:40: the disguised public half (enforce: the
        # verdict; shadow: recorded only)
        got = dis.verdict(tag, lh, bq, seed, old)
        verdicts.append(got)
        return got

    v = verdict_vs(bar_q, "bar")
    extra = {}
    if job["king_kind"] == "arch" and not _ref(ctx.bar):
        # owner 2026-12-09: beat BOTH the current lane B (arch) king and the
        # current lane D king on the same windows (a pinned reference, owner
        # 2026-12-21, turns this off: plain KOTH against the arch king)
        if not ref_q or entry_forecast_problem(ref_q, shapes) is not None:
            raise PodInfraError("lane D king forecasts missing / unusable")
        v, extra = judge_both(v, verdict_vs(ref_q, "lane_d"))
        dis.both()
    v, aug = _aug_decide(ctx, key, job, ordered, live_idx, pub_idx, halves, ent_q, ref_q,
                         bar_q, base_q, v)
    # owner 2026-12-31: the real-data guard (off: v unchanged, nothing read)
    v = dis.real_guard(v, bar_q=bar_q)
    row = verdict_row(v, hotkey=job["hotkey"], uid=job["uid"],
                      provenance={**prov, **extra, **aug})
    if near_check:
        # audit M4 / re-audit N6: the signed row AND every verdict it was
        # combined from (judge_both's non-binding one too); before any record
        # is written, so a re-decide writes them once
        why = PS.near_threshold(row, terms=ctx.terms, cfg=ctx.cfg) or next(
            (w for w in (PS.near_verdict(x, terms=ctx.terms, cfg=ctx.cfg) for x in verdicts)
             if w), "") or dis.guard_near()
        if why:
            raise NearThreshold(why)
    dis.record(v)
    _augx_record(ctx, key, job, ordered, halves, ent_q, ref_q, bar_q, base_q, live_idx,
                 pub_idx)
    led.judged(key, row)
    emit("verdict", "ok", key, passed=v.passed, lcb=v.target_lcb)
    return "judged"


def _shadow_off_timeout(out: Path, timeout_s: float) -> None:
    """Shadow disguise (owner 2026-12-28 ~23:40): the box waited past the off
    timeout only so the shadow launches could finish. A job whose OWN flow
    (the pod's ``main_elapsed_s``, measured before any shadow launch) ran
    past ``job_timeout_seconds`` is refused as off refuses it (a timeout:
    infrastructure, retried), so shadow never decides a job off would not."""
    try:
        rep = json.loads((Path(out) / "reply.json").read_text(encoding="utf-8"))
        main_s = float((rep.get("shadow_dis") or {})["main_elapsed_s"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise PodInfraError(f"shadow disguise: no main_elapsed_s in the reply ({e})") from e
    if not main_s <= float(timeout_s):
        raise PodInfraError(f"ssh timeout: the job's own flow took {main_s:.0f} s > "
                            f"job_timeout_seconds {timeout_s:.0f} (as off)")


class _Disguise:
    """One job's disguised public half (owner 2026-12-28 ~23:40,
    :mod:`.disguise`). ``verdict(tag, ...)`` returns the verdict the row
    carries against one bar: the off verdict unless ``enforce``; the rule's
    verdict is kept for the record either way. ``record(v)`` writes the
    job's record beside the state and logs it (shadow and enforce).

    ENFORCE: the copies are windows of the job (``ordered``, the fresh
    launch), scored from the main forecasts; ``disguise_short`` / a scoring
    error is ours (retried). SHADOW: the copies are ``shadow_ws``, forecast
    by the pod's SEPARATE shadow launches (``reply["shadow_dis"]``,
    ``shadow_dis.npz``); a fault there is recorded only. Nothing here can
    fail a shadow job or change its row."""

    def __init__(self, ctx, key, job, ordered, ent_q, base_q, *, shadow_ws=(), out=None,
                 reply=None) -> None:
        from . import disguise as DR

        self.DR, self.ctx, self.key, self.job = DR, ctx, key, job
        self.mode = DR.mode(ctx.cfg)
        self.signed: dict = {}
        self.rules: dict = {}
        self.stats: dict = {}
        self.rule = None
        self.error = ""
        self.pod: dict | None = None
        self.bars: dict = {}
        self._shadow_tim = None
        # owner 2026-12-31 (the real-data guard; [] when it does not run): the
        # raw parents' positions in ``ordered`` and Timestral's forecasts there
        self.gpos: list = []
        self.gwins: list = []
        self.gref_q = None
        self.guard: dict | None = None
        # owner 2027-01-01 (cascade.shared.disguise_diag, record only): the
        # leave-one-family-out per near verdict and the job's copy coverage
        self.lofo: dict = {}
        self.coverage: dict | None = None
        self.integrity: dict = {}
        if self.mode == "shadow":
            self.wins = list(shadow_ws or ())
            self.idx = list(range(len(self.wins)))
            self.ent_q = self.base_q = None
            if self.wins:
                self._load_shadow(out, reply or {})
        else:
            self.idx = [i for i, (h, _w) in enumerate(ordered) if h == DIS]
            self.wins = [ordered[i][1] for i in self.idx]
            self.ent_q, self.base_q = ent_q, base_q
            if self.wins:
                self.gpos = guard_positions(ctx, job, ordered)
                self.gwins = [ordered[i][1] for i in self.gpos]
        # owner 2026-12-29 ~13:00 (the duel rule): the reference's forecasts on
        # the copies (``self.wins`` order); owner 2026-12-30: forecast by the
        # judge pod itself (``tim_q``), never the lane D eval host
        self.ref_q = None
        if self.mode != "off" and self.wins and not job.get("role"):
            self._load_reference(out)

    def _load_reference(self, out) -> None:
        """The reference (Timestral) forecasts on the copies: the pod's
        ``tim_q`` (enforce: ``forecasts.npz`` over the copies' positions;
        shadow: ``shadow_dis.npz``), read per window. Infrastructure only:
        enforce raises :class:`JobFailed` ``reference_unavailable`` (ours:
        retried, never charged); shadow records it."""
        # re-audit N1: read, never consumed (a re-decide reads it again);
        # run_job drops it when the job ends
        over = ((self.ctx.extra or {}).get("dis_ref_q") or {}).get(self.key)
        n, g = len(self.wins), len(self.gwins)
        if over is not None:
            if len(over) != n + g:
                # audit 1163 LOW: never back to the pod's rejected tim_q
                why = f"eval host override holds {len(over)} of {n + g} copies"
                if self.mode == "enforce":
                    raise JobFailed("reference_unavailable", why)
                self.error = self.error or f"reference: {why}"
                return
            # audit M5: the eval host's, after a mismatch (owner 2026-12-31: the
            # real-data guard's raw parents after the copies)
            self.ref_q = over if not g else list(over[:n])
            self.gref_q = list(over[n:]) if g else None
            return
        if self.mode == "shadow":
            q = self._shadow_tim
            why = ((self.pod or {}).get("timestral") or {}).get("detail") \
                or "no Timestral forecasts in shadow_dis.npz"
        else:
            q, why = None, "no Timestral forecasts (tim_q) in the pod reply"
            if out is not None and (Path(out) / "forecasts.npz").is_file():
                (q,) = _forecasts(Path(out),
                                  window_shapes(self.wins + self.gwins, self.ctx.horizon),
                                  "tim_q", lazy=True)
        if q:
            if g:
                # owner 2026-12-31: tim_q holds the copies, then the guard's parents
                self.ref_q, self.gref_q = take(q, range(n)), take(q, range(n, n + g))
            else:
                self.ref_q = q
            return
        if self.mode == "enforce":
            raise JobFailed("reference_unavailable", str(why)[:200])
        self.error = self.error or f"reference: {why}"[:300]

    def _load_shadow(self, out, reply) -> None:
        """The shadow launches' forecasts (each ``None`` when its launch
        faulted or was skipped; the fault is recorded)."""
        rec = reply.get("shadow_dis")
        if not isinstance(rec, dict):
            self.error = "shadow launches: no shadow_dis in the pod reply"
            return
        self.pod = {k: (dict(v) if isinstance(v, dict) else v) for k, v in rec.items()}
        shapes = window_shapes(self.wins, self.ctx.horizon)
        f = Path(out) / "shadow_dis.npz" if out is not None else None
        got: dict = {}
        if f is not None and f.is_file():
            # owner 2026-12-29 (the lane D cut, box memory): read per copy
            with np.load(f, allow_pickle=False) as z:
                names = list(z.files)
            for k in names:
                try:
                    (u,) = _forecasts(f.parent, shapes, k, lazy=True, name=f.name)
                except PodInfraError as e:            # shadow: recorded, never a failure
                    self.pod[f"{k}_read"] = str(e)[:200]
                    continue
                if u:
                    got[k] = u
        self._shadow_tim = got.get("tim_q")
        ent = got.get("entry_q")
        if ent is not None and entry_forecast_problem(ent, shapes) is not None:
            self.pod["entry_check"] = entry_forecast_problem(ent, shapes)
            ent = None
        self.ent_q, self.base_q = ent, got.get("base_q")
        self.bars = {"bar": got.get("king_q") if self.job.get("king_kind") == "arch"
                     else got.get("ref_q"), "lane_d": got.get("ref_q")}
        if ent is None:
            self.error = f"shadow entry launch: {(rec.get('entry') or {}).get('code') or 'no forecast'}"

    def verdict(self, tag, lh, bq, seed, old):
        self.signed[tag] = old
        if self.mode == "off" or self.job.get("role") or not self.wins:
            return old
        if self.mode == "shadow":
            bq = self.bars.get(tag)
            if self.ent_q is None or bq is None or (self.ctx.cfg.statistic == "base_skill"
                                                    and self.base_q is None):
                self.error = self.error or f"{tag}: shadow forecasts missing"
                return old
        if self.ref_q is None:
            if self.mode == "enforce":
                raise JobFailed("reference_unavailable", "no reference forecasts")
            self.error = self.error or f"{tag}: no reference forecasts"
            return old
        try:
            cfg = self.ctx.cfg
            groups = self.DR.groups_of(self.wins,
                                       self.DR.job_families(cfg, self.ctx.block_hash))
            fams = self.DR.family_halves(self.wins, self.idx, bq, self.ent_q, self.ref_q,
                                         cfg=cfg, horizon=self.ctx.horizon, families=groups)
            rv, st = self.DR.judge_disguised(
                lh, fams, self.ctx.terms, seed=seed, public_weight=cfg.public_weight,
                live_guard_tau=getattr(cfg, "live_guard_tau", None),
                families=groups, min_per_family=int(cfg.disguise_min_per_family),
                margin=float(cfg.disguise_margin),
                crown_alpha=crown_alpha(self.ctx.terms, self.job))
            self._diagnose(tag, lh, fams, groups, rv)
            rv = self._integrity(tag, lh, fams, groups, rv, bq, seed)
            self.rules[tag], self.stats[tag] = rv, st
            self.rule = rv if self.rule is None else self.rule
        except Exception as e:  # noqa: BLE001 — shadow: recorded, never a job failure
            if self.mode == "enforce":
                raise
            self.error = f"{tag}: {type(e).__name__}: {e}"[:300]
            return old
        return rv if self.mode == "enforce" else old

    def _integrity(self, tag, lh, fams, groups, rv, bq, seed):
        """Owner 2027-01-01 (crown integrity, :mod:`cascade.shared.
        crown_integrity`): assess the rule verdict (every mechanism in its
        effective mode at this job's settlement) and, under ``disguise_mode
        = "enforce"``, apply the ENFORCED disposition: a block is a fail, an
        inconclusive an inconclusive row (the entry stays open; capped per
        entry), a confirmation the combined statistic on the job's own
        confirmation copies. An error computing an enforced check is
        inconclusive (the failure table's ``compute_failure``), never a pass.
        Off (the default): the verdict unchanged, nothing computed."""
        from ..shared import crown_integrity as CI

        cfg = self.ctx.cfg
        ic = CI.of(cfg)
        if not ic.on():
            return rv
        settlement = int(self.job.get("settlement") or 0)
        enforced = any(ic.mode_at(m, settlement) == "enforce" for m in CI.MECHANISMS)
        try:
            a = self.DR.integrity_assess(
                cfg, live=lh, fams=fams, windows=self.wins, idx=self.idx, fc_bar=bq,
                fc_ent=self.ent_q, fc_ref=self.ref_q, groups=groups, verdict=rv,
                settlement=settlement, terms=self.ctx.terms, horizon=self.ctx.horizon,
                seed=f"laneb-arch-integrity|{self.key}|{tag}",
                crown_alpha_=crown_alpha(self.ctx.terms, self.job),
                confirm_same=(self.ctx.extra or {}).get("confirm_same"))
        except Exception as e:  # noqa: BLE001 — the failure table, never a pass
            a = {"schema": CI.SCHEMA, "action": CI.INCONCLUSIVE if enforced else CI.PASS,
                 "would": CI.INCONCLUSIVE, "checks": {}, "implicated": [],
                 "reasons": [f"compute_failure: {type(e).__name__}"]}
        rec = {k: v for k, v in a.items() if k != "measures"}
        rec["measures"] = {k: v for k, v in (a.get("measures") or {}).items()
                           if k in ("coverage", "exposure", "advantage")}
        if (a.get("measures") or {}).get("lofo") is not None:
            rec["measures"]["lofo"] = a["measures"]["lofo"]
        self.integrity[tag] = rec
        # go/no-go 2027-01-01 (fail closed): an absent / unknown action under
        # an enforced mechanism is inconclusive, never a pass
        act = CI.enforced_action(a.get("action"), enforced=enforced)
        if self.mode != "enforce" or act == CI.PASS:
            return rv
        out, code = self.DR.apply_integrity(rv, {**a, "action": act},
                                            prior_inconclusive=self._prior_inconclusive(),
                                            cap=int(ic.inconclusive_cap))
        rec["applied"] = code
        # the typed-code text the signed row carries (the reasons above stay here)
        rec["signed_reason"] = out.inconclusive or out.guard_reason
        _log.warning("lane B arch: %s integrity %s (%s): %s", self.key, code or "pass", tag,
                     CI.summary_line(a))
        return out

    def _prior_inconclusive(self) -> int:
        """The entry's earlier integrity-inconclusive rows (the
        ``inconclusive_cap`` count; a count we cannot read is 0: the cap is
        a bound)."""
        try:
            from .jobs import Ledger

            ent = str(self.job.get("entry_digest"))
            return sum(1 for k, j in Ledger(self.ctx.state).jobs.items()
                       if k != self.key and str(j.get("entry_digest")) == ent
                       and str((j.get("row") or {}).get("inconclusive") or "").startswith(
                           "integrity"))
        except Exception:  # noqa: BLE001 — a count we cannot read is 0 (the cap is a bound)
            return 0

    def _diagnose(self, tag, lh, fams, groups, rv) -> None:
        """Owner 2027-01-01 (record only; never a verdict, a row or a job
        failure): the copy coverage (once per job) and, for a verdict that
        passes or sits within one point of ``disguise_margin``, the
        leave-one-family-out combined LCB at the reduced B."""
        try:
            from ..shared import disguise_diag as DG

            cfg = self.ctx.cfg
            if self.coverage is None:
                self.coverage = self.DR.job_coverage(self.wins, fams, groups,
                                                     horizon=self.ctx.horizon)
            bar = max(float(cfg.disguise_margin), float(self.ctx.terms.gain_margin))
            if getattr(cfg, "integrity", None) is not None and rv is not None \
                    and rv.target_lcb is not None \
                    and DG.near(rv.target_lcb, bar, bool(rv.passed)):
                self.lofo[tag] = self.DR.lofo_stat(
                    lh, fams, w=cfg.public_weight, alpha=self.ctx.terms.alpha,
                    seed=f"laneb-arch-disguise-lofo|{self.key}|{tag}", bar=bar,
                    crown_alpha=crown_alpha(self.ctx.terms, self.job))
        except Exception as e:  # noqa: BLE001 — record only
            _log.warning("lane B arch: %s disguise diagnostics failed (%s)", self.key,
                         type(e).__name__)

    def real_guard(self, v, bar_q=None):
        """Owner 2026-12-31 (:mod:`cascade.shared.disguise` THE REAL-DATA
        GUARD): the ENTRY's own edge over Timestral on the copies minus its
        edge on their raw parents (the duel's statistic and the row's fields
        are untouched). ``shadow``: recorded only. ``enforce``: a pass whose
        guard LCB exceeds ``disguise_real_guard_tau`` becomes a fail; never
        the other way. ``bar_q`` (audit of #1166): the sitting king's (the
        bar's) forecasts: its own numbers are recorded beside the entry's
        (``king``) for calibrating tau, in shadow and enforce alike, and NEVER
        decide anything. Off (or a retro / reference job): ``v`` unchanged and
        nothing recorded."""
        from dataclasses import replace

        from ..shared import disguise_real_guard as SD

        cfg = self.ctx.cfg
        gm = SD.real_guard_mode(cfg)
        if gm == "off" or self.job.get("role"):
            return v
        self._pre_passed = bool(v.passed)
        base = {"schema": SD.REAL_GUARD_SCHEMA, "mode": gm,
                "k": int(getattr(cfg, "disguise_real_guard_k", SD.REAL_GUARD_K)),
                "tau": float(getattr(cfg, "disguise_real_guard_tau", SD.REAL_GUARD_TAU)),
                "would_block": False, "blocked": False}
        why = real_guard_active(cfg)
        if why:
            self.guard = {**base, "status": "not_computed", "why": why}
        elif not self.wins or not self.gwins:
            self.guard = {**base, "status": "not_computed", "why": "no raw parents"}
        elif self.ent_q is None or self.ref_q is None or self.gref_q is None:
            # the reference was asked for every enforce job: ours, retried
            raise JobFailed("reference_unavailable", "no Timestral forecasts on the "
                                                     "real-data guard's parents")
        else:
            self.guard = {**base, **self._guard_stat(gm, base["k"], base["tau"], self.ent_q,
                                                     "entry")}
            if bar_q:
                # record only (calibration against the sitting king): never read
                # by any verdict below
                try:
                    self.guard["king"] = {
                        "digest": str(self.job.get("king_digest")),
                        "kind": str(self.job.get("king_kind")), "record_only": True,
                        **self._guard_stat(gm, base["k"], base["tau"], bar_q, "king")}
                except Exception as e:  # noqa: BLE001 — a record never fails a job
                    self.guard["king"] = {"status": "error", "record_only": True,
                                          "error": f"{type(e).__name__}: {e}"[:200]}
        rec = self.guard
        _log.info("laneb_real_guard key=%s %s", str(self.key)[:40], SD.real_guard_line(rec))
        if isinstance(rec.get("king"), Mapping):
            _log.info("laneb_real_guard_king key=%s king=%s %s", str(self.key)[:40],
                      str(rec["king"].get("digest"))[:16],
                      SD.real_guard_line({"mode": gm, **rec["king"]}))
        if gm != "enforce" or not v.passed:
            return v
        from ..shared import crown_integrity as CI

        # go/no-go 2027-01-01 (fail closed): the guard's disposition is an
        # allow-list (crown_integrity.real_guard_problems): judged decides by
        # its LCB, too_few passes, EVERY other status (not_computed: no raw
        # parents, ...) is INCONCLUSIVE through the #1175 path: an
        # inconclusive row (never crowned, never charged; the
        # inconclusive_cap-th of an entry a block)
        probs, act = CI.real_guard_problems(rec)
        if act == CI.BLOCK:
            rec["blocked"] = True
            why = (f"real-data guard: LCB {float(rec['lcb']):.4f} > tau {rec['tau']} "
                   f"(n {rec['n']})")
            return replace(v, passed=False,
                           guard_reason=f"{v.guard_reason}; {why}" if v.guard_reason else why)
        if act == CI.INCONCLUSIVE:
            out, code = self.DR.apply_integrity(
                v, {"action": CI.INCONCLUSIVE, "reasons": [f"real_guard: {'; '.join(probs)}"],
                    # typed code for the signed text (#1184): inconclusive:real_guard
                    "checks": {"real_guard": {"status": "fail", "mode": "enforce",
                                              "action": CI.INCONCLUSIVE}}},
                prior_inconclusive=self._prior_inconclusive(),
                cap=int(CI.of(cfg).inconclusive_cap))
            rec["applied"] = code
            _log.warning("lane B arch: %s real-data guard %s: %s", self.key, code,
                         "; ".join(probs))
            return out
        return v

    def _guard_stat(self, gm: str, k: int, tau: float, q, who: str) -> dict:
        """One model's guard numbers from its forecasts ``q`` (positions of
        ``ordered``). A raw parent the model did not score finitely (its own
        forecast) is its loss, ``-log 2``; a window without a usable
        Timestral score leaves the guard."""
        from ..shared import disguise_real_guard as SD
        from .stats import _Scorer

        def score(w, h, f):
            try:
                c, m = _Scorer(w, h, True)(f)
            except ValueError:
                return float("nan"), float("nan")
            return float(c), float(m)

        def edge(w, h, qe, qt, raw: bool = False) -> float:
            ct, mt = score(w, h, qt)
            if not bool(SD.reference_ok([ct], [mt])[0]):
                return float("nan")       # no reference score: the window leaves
            c, m = score(w, h, qe)
            e = float(SD.real_edge([c], [m], [ct], [mt])[0])
            return -SD.X_CLIP if raw and not math.isfinite(e) else e

        copy_e: dict[str, list] = {}
        sh = window_shapes(self.wins, self.ctx.horizon)
        for j, w in enumerate(self.wins):
            copy_e.setdefault(str(w.get("parent")), []).append(
                edge(w, sh[j][-2], q[self.idx[j]], self.ref_q[j]))
        raw_e, clusters, order = {}, {}, []
        gsh = window_shapes(self.gwins, self.ctx.horizon)
        for j, w in enumerate(self.gwins):
            pid = str(w["window_id"])
            order.append(pid)
            raw_e[pid] = edge(w, gsh[j][-2], q[self.gpos[j]], self.gref_q[j], raw=True)
            # the cluster: the raw public window's own <source>|<family>
            clusters[pid] = f"{w.get('source') or ''}|{w.get('family', '')}"
        return SD.real_guard(copy_e, raw_e, clusters, order, k=k, tau=tau, mode=gm,
                             B=int(self.ctx.terms.bootstrap_B),
                             seed=f"laneb-real-guard|{self.key}|{who}",
                             min_clusters=int(self.ctx.terms.min_target_clusters))

    def guard_near(self) -> str:
        """Audit M4 for the guard (enforce): its LCB within ``NEAR_BAND`` of
        tau re-scores the job on the box with the eval host's Timestral; only
        for a verdict that passed before the guard (nothing else it can move)."""
        g = self.guard or {}
        if g.get("mode") != "enforce" or g.get("status") != "judged" \
                or not getattr(self, "_pre_passed", False):
            return ""
        lcb, tau = float(g["lcb"]), float(g["tau"])
        if math.isfinite(lcb) and abs(lcb - tau) <= PS.NEAR_BAND:
            return f"real-data guard LCB {lcb:.4f} near tau {tau}"
        return ""

    def both(self) -> None:
        if "bar" in self.rules and "lane_d" in self.rules:
            self.rule, _ = judge_both(self.rules["bar"], self.rules["lane_d"])

    def record(self, v) -> None:
        if self.mode == "off":
            return
        try:
            cfg = self.ctx.cfg
            floor = self.DR.floor_record(cfg, windows=self.wins, idx=self.idx,
                                         ent_q=self.ent_q, base_q=self.base_q,
                                         horizon=self.ctx.horizon, terms=self.ctx.terms,
                                         seed=f"laneb-arch-disguise|{self.key}") \
                if self.wins and self.ent_q is not None else None
            rec = self.DR.job_record(
                mode_=self.mode, key=self.key, job=self.job, signed=v, rule=self.rule,
                stat=self.stats.get("bar"),
                counts=self.DR.family_counts(
                    self.wins, self.DR.groups_of(
                        self.wins, self.DR.job_families(cfg, self.ctx.block_hash))),
                floor=floor, error=self.error or ("" if self.wins else "no disguised copies"))
            if self.pod is not None:
                rec["shadow_launches"] = self.pod
            if self.guard is not None:
                rec["real_guard"] = self.guard      # owner 2026-12-31: off = no key
            hp = (self.ctx.extra or {}).get("hidden_pool")
            if hp is not None:
                rec["hidden_pool"] = dict(hp)       # owner 2027-01-01: untagged = no key
            from ..shared import disguise_diag as DG

            if self.coverage is not None:
                # owner 2027-01-01: the job's copy coverage (record only)
                rec["coverage"] = self.coverage
                _log.info("lane B arch: disguise coverage job=%s settlement=%s %s",
                          str(self.key)[:40], self.job.get("settlement"),
                          DG.coverage_line(self.coverage))
            if self.integrity:
                # owner 2027-01-01: crown integrity per verdict tag (unsigned)
                from ..shared import crown_integrity as CI

                rec["integrity"] = dict(self.integrity)
                for tag, x in sorted(self.integrity.items()):
                    _log.info("lane B arch: integrity job=%s settlement=%s tag=%s %s",
                              str(self.key)[:40], self.job.get("settlement"), tag,
                              CI.summary_line(x))
            if self.lofo:
                rec["lofo"] = dict(self.lofo)
                for tag, x in sorted(self.lofo.items()):
                    _log.info("lane B arch: disguise lofo job=%s settlement=%s tag=%s %s",
                              str(self.key)[:40], self.job.get("settlement"), tag,
                              DG.lofo_line(x))
            self.DR.log_job_record(rec)
            d = (self.ctx.extra or {}).get("disguise_dir")
            if d:
                self.DR.write_job_record(d, rec)
            emit("score", "ok", self.key, vs="disguise", mode=self.mode, n=len(self.wins),
                 lcb=None if self.rule is None else self.rule.target_lcb)
        except Exception as e:  # noqa: BLE001 — a record never fails a job
            _log.warning("lane B arch: %s disguise record failed (%s: %s)", self.key,
                         type(e).__name__, e)


def _aug_decide(ctx, key, job, ordered, live_idx, pub_idx, halves, ent_q, ref_q, bar_q,
                base_q, v):
    """The augmentation guard (owner 2026-12-26 + red team, :func:`.stats.
    aug_guard`): ``(verdict, row fields)``. The aug windows are scored with
    the VERDICT's own statistic against every bar the verdict used
    (``halves``: the live / public halves already scored, reused). Row
    fields: ``aug_guard`` (the entry vs the bar), ``aug_guard_lane_d`` (vs
    the lane D king, both-kings rule only), ``aug_combined_lcb`` (the
    smaller) and ``king_aug_guard`` (the sitting arch king's own numbers vs
    the reference; None while the slot is vacant). ``shadow`` never changes
    the verdict; ``enforce`` turns a pass into a fail when any guard's
    ``aug_combined_lcb < gain_margin``. ``aug_short`` is ours (retried)
    under ``enforce``. In ``shadow`` every guard failure (``aug_short``,
    ``aug_unscorable``, any error) is only recorded, never fails the job
    (owner 2026-12-27). ``aug_combined_lcb`` is finite or None, never NaN."""
    cfg = ctx.cfg
    mode = getattr(cfg, "aug_guard_mode", "off")
    if mode == "off":
        return v, {}
    aug_idx = [i for i, (h, _w) in enumerate(ordered) if h == AUG]

    def retention(lh, ph, bq, eq, tag, keep=None):
        ix = [i for i in aug_idx if keep is None or keep[i]]
        aw = [ordered[i][1] for i in ix]
        if not aw:
            raise JobFailed("aug_short", "0 aug windows")
        ah = score_half(aw, _at(bq, ix), _at(eq, ix), horizon=ctx.horizon, public=True,
                        floor=cfg.window_ratio_floor, **_base_kw(ctx, base_q, ix))
        if ah.dropped:
            raise JobFailed("aug_unscorable", f"{ah.dropped} aug windows without scale")
        return aug_guard(lh, ph, ah, [str(w.get("aug_family", "")) for w in aw], ctx.terms,
                         w=cfg.public_weight, div=cfg.aug_credit_div,
                         seed=f"laneb-arch-aug|{key}|{tag}", min_windows=cfg.aug_min_windows,
                         mode=mode)

    def short(e: Exception) -> dict:
        code = getattr(e, "code", None) or type(e).__name__
        detail = getattr(e, "detail", None) if isinstance(e, JobFailed) else str(e)
        return {"schema": "laneb-arch-aug/1", "mode": mode, "ok": None,
                "reason": f"{code}: {detail}"[:200]}

    fields: dict = {}
    guards = []
    try:
        for tag, (lh, ph, bq) in halves.items():
            guards.append(retention(lh, ph, bq, ent_q, tag))
        fields["aug_guard"] = guards[0].row()
        if len(guards) > 1:
            fields["aug_guard_lane_d"] = guards[1].row()
        fields["aug_combined_lcb"] = combined_lcb(guards)
    except Exception as e:  # noqa: BLE001 — shadow is log-only (owner 2026-12-27)
        if mode == "enforce":
            raise
        if getattr(e, "code", None) != "aug_short":
            _log.warning("lane B arch: %s aug guard failed in shadow (%s: %s)", key,
                         type(e).__name__, e)
        guards, fields = [], {"aug_guard": short(e)}
    fields["king_aug_guard"] = None
    if job["king_kind"] == "arch" and ref_q and bar_q:
        # the sitting king's own retention vs the reference, from its forecasts
        # (windows where it faulted are left out)
        keep = [bool(np.isfinite(q).all()) for q in bar_q]
        lw = [i for i in live_idx if keep[i]]
        pw = [i for i in pub_idx if keep[i]]
        try:
            lh = score_half([ordered[i][1] for i in lw], _at(ref_q, lw), _at(bar_q, lw),
                            horizon=ctx.horizon, public=False, floor=cfg.window_ratio_floor,
                            **_base_kw(ctx, base_q, lw))
            ph = score_half([ordered[i][1] for i in pw], _at(ref_q, pw), _at(bar_q, pw),
                            horizon=ctx.horizon, public=True, floor=cfg.window_ratio_floor,
                            **_base_kw(ctx, base_q, pw))
            fields["king_aug_guard"] = retention(lh, ph, ref_q, bar_q, "king", keep).row()
        except JobFailed as e:
            if mode == "enforce" and e.code not in ("aug_short", "no_windows"):
                raise
            fields["king_aug_guard"] = short(e)
        except Exception as e:  # noqa: BLE001 — shadow is log-only (owner 2026-12-27)
            if mode == "enforce":
                raise
            fields["king_aug_guard"] = short(e)
    out = apply_aug_guard(v, guards, mode)
    emit("score", "ok", key, vs="aug", mode=mode, n_aug=len(aug_idx),
         lcb=fields.get("aug_combined_lcb"), blocked=bool(v.passed and not out.passed))
    return out, fields


def combined_lcb(guards) -> float | None:
    """``aug_combined_lcb`` over every guard (one per bar): the smallest, or
    None when any guard's LCB is not a finite number (a row never carries
    NaN, and an unknown bound is never taken for the minimum)."""
    vals = [g.aug_combined_lcb for g in guards]
    if not vals or any(v is None or not math.isfinite(float(v)) for v in vals):
        return None
    return float(min(float(v) for v in vals))


def terminate_leftovers(state, provider: PodProvider, persist: Callable[[], None], *,
                        spare_retro: bool = True) -> int:
    """Restart path: terminate every pod the ledger records as alive whose
    job is no longer running (single-use pods are never reused).
    ``spare_retro`` (re-audit 5, M2; every caller but the startup sweep):
    the disguise retro's pod runs off the dispatcher thread and is never a
    leftover while the process lives."""
    from .disguise import RUN_KEY, RUN_ROLE, mark_retro_pod, retro_pods

    led = Ledger(state)
    n = 0
    run = (getattr(state, "arch_jobs", None) or {}).get(RUN_KEY)
    if not spare_retro and isinstance(run, dict) and run.get("role") == RUN_ROLE:
        # owner 2026-12-30 (the fan-out): every retro pod the record holds
        for pod in retro_pods(run):
            try:
                provider.terminate(pod["pod_id"])
                mark_retro_pod(run, pod["pod_id"])
                emit("terminate", "ok", RUN_KEY, reason="leftover")
                n += 1
            except Exception as e:  # noqa: BLE001
                emit("terminate", "fail", RUN_KEY, err=type(e).__name__)
    for key, job in led.open_pods():
        if key == RUN_KEY and not spare_retro:
            continue                                  # swept above (every pod)
        if job["status"] == "running":
            continue
        if spare_retro and job.get("role") == RUN_ROLE:
            continue
        try:
            provider.terminate(job["pod"]["pod_id"])
            job["pod"]["terminated"] = True
            emit("terminate", "ok", key, reason="leftover")
            n += 1
        except Exception as e:  # noqa: BLE001
            emit("terminate", "fail", key, err=type(e).__name__)
    persist()
    return n


__all__ = ["SLOT", "ArchEntry", "Bar", "JobContext", "plan_jobs", "run_job",
           "terminate_leftovers"]
