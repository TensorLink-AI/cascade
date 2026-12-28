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

Aug re-test (owner 2026-12-27, :mod:`.retest`): :func:`plan_retest` creates a
king's re-test job against the model it beat (an ordinary request with the
aug windows: the pod cannot tell it from a challenger job) and
:func:`_decide_retest` judges it on the augmentation guard's rule alone.

``run_job`` drives one job through the ledger stages, emitting one
cascade-ops event per stage, and ALWAYS terminates the pod it rented
(``finally``); a restart re-attaches to a running job's recorded pod.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import SLOT
from .artifact import ArtifactRefused, check_entry
from .augment import DECOY_FRACTION, augment_windows
from .augment import HALF as AUG
from .config import (
    ArchConfig,
    ConsensusTerms,
    Timing,
    effective_pins,
    reference_files,
    timing_in_force,
)
from .crown import sitting_bar
from .events import emit
from .handshake import HandshakeRefused, check_hello
from .jobs import Ledger, defence_key, is_defence, is_retest, job_key, retest_key
from .pod import PodHandle, PodInfraError, PodProvider, Transport
from .pod_job import REPLY_SCHEMA, REQUEST_SCHEMA
from .side import SIDE_SCHEMA, SideLeak, side_request
from .stats import (
    JobFailed,
    apply_aug_guard,
    aug_guard,
    defence_verdict,
    entry_fault_verdict,
    entry_forecast_problem,
    judge,
    judge_both,
    score_half,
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
              king_hotkey: str = "", king_uid: int = 0) -> list[str]:
    """Create this settlement's jobs; returns their keys. ``live_for(entry,
    t_king)`` gives the entry's lane B eligible live candidates;
    ``defence_live`` the candidates eligible at ``max(T_arch, T_laneD) +
    margin`` for the sitting arch king's defence (None = no defence planned
    by this call). ``timing`` / ``param_cap`` / ``lane_d_params`` are the
    values re-read at THIS settlement (``lane_d_params``: the base
    checkpoint's element count, the pinned reference's when one is set;
    then no defence is planned, whatever ``defence_live`` holds)."""
    led = Ledger(state)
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
    return out


def plan_retest(state, *, settlement: int, block_hash: str, king, bar_digest: str,
                king_kind: str, reveal_ts: int, live: Sequence[Mapping], bar: Bar,
                cfg: ArchConfig, terms: ConsensusTerms, timing: Timing | None = None,
                pool_sha256: str = "", param_cap: int = 0, lane_d_params: int = 0
                ) -> str | None:
    """The aug re-test job of ``king`` (a ``DomainWin``) against
    ``bar_digest`` at this settlement (owner 2026-12-27, :mod:`.retest`):
    its key, or None when lane B's own draw for it misses the floors (no
    pod; the re-test waits for the next settlement, never a fail). Pins
    exactly as a challenger job's (the run re-checks them)."""
    led = Ledger(state)
    tm = _timing(cfg, timing)
    kd = str(king.rebased_pointer)
    key = retest_key(settlement, kd, bar_digest)
    if led.get(key) is not None:
        return key
    ws = live_draw(live, cfg, settlement=settlement, block_hash=block_hash, entry_digest=kd,
                   king_digest=bar_digest, timing=tm)
    if not floors_met(ws, terms):
        emit("aug_retest", "info", key, reason="floors_wait", n=len(ws))
        return None
    led.ensure(key, hotkey=str(king.hotkey), uid=int(king.uid), reveal_ts=int(reveal_ts),
               king_kind=str(king_kind),
               pins={**_base_pins(bar, param_cap=param_cap, base_params=lane_d_params),
                     "forward_margin_hours": tm.forward_margin_hours,
                     "eval_delay_hours": tm.eval_delay_hours,
                     "per_source_cap": tm.per_source_cap,
                     **draw_pins(ws, settlement=settlement, block_hash=block_hash,
                                 entry_digest=kd, king_digest=bar_digest,
                                 pool_sha256=pool_sha256)})
    emit("plan", "ok", key, kind="aug_retest", vs=king_kind)
    return key


# ── one job ─────────────────────────────────────────────────────────────────


def _request(ctx: JobContext, key: str, job: dict, art, live: list, public: list,
             req: Path, *, king_art=None) -> tuple[list, list, list, dict]:
    """Write the pod request (histories + the side request only; never a
    target). Returns (all windows in the box's shuffled order, live idx,
    public idx, request facts for the row)."""
    defence = is_defence(job)
    windows = [("live", w) for w in live] + [("public", w) for w in public]
    windows += [(AUG, w) for w in _aug_windows(ctx, job, live, public, defence)]
    seed = draw_seed(settlement=job["settlement"], block_hash=ctx.block_hash,
                     entry_digest=job["entry_digest"], king_digest=job["king_digest"],
                     half="order")
    perm = np.random.default_rng(seed).permutation(len(windows))
    ordered = [windows[int(i)] for i in perm]
    n = len(ordered)
    horizons = [window_h(w, ctx.horizon) for _h, w in ordered]
    plain = [i for i, (h, _w) in enumerate(ordered) if h != AUG]
    augs = [i for i, (h, _w) in enumerate(ordered) if h == AUG]
    order = _sub_batches(plain, horizons, int(ctx.cfg.batch_windows))
    smoke, smoke_h = smoke_windows(ordered, horizons, context=art.context,
                                   k=ctx.cfg.smoke_windows)
    if len(smoke) < ctx.cfg.smoke_windows and not defence:
        raise JobFailed("smoke_short", f"{len(smoke)} univariate public windows at one h reach "
                                       f"context {art.context}")
    # aug windows (owner 2026-12-26) are audited apart, at aug_audit_fraction;
    # without them this is the unchanged draw over every window
    audit = [plain[j] for j in audit_indices(
        len(plain), seed=draw_seed(settlement=job["settlement"], block_hash=ctx.block_hash,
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
        k = min(len(plain), int(math.ceil(DECOY_FRACTION * len(augs))))
        dseed = draw_seed(settlement=job["settlement"], block_hash=ctx.block_hash,
                          entry_digest=job["entry_digest"], king_digest=job["king_digest"],
                          half="aug_decoys")
        decoys = sorted(plain[int(j)] for j in
                        np.random.default_rng(dseed).choice(len(plain), size=k, replace=False))
        fresh = {"order": _sub_batches(sorted(augs + decoys), horizons,
                                       int(ctx.cfg.batch_windows)),
                 "decoys": decoys, "audit": audit}
        audit = []
    req.mkdir(parents=True, exist_ok=True)
    np.savez(req / "histories.npz",
             **{f"h{i}": np.asarray(w["history"], dtype=np.float64)
                for i, (_h, w) in enumerate(ordered)})
    king_side = tuple(king_art.side_inputs) if king_art is not None else ()
    channels = sorted(set(art.side_inputs) | set(king_side))
    facts: dict = {"audit_n": len(fresh["audit"] if fresh else audit)}
    if fresh:
        facts.update(aug_n=len(augs), aug_decoys=len(fresh["decoys"]))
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
                       "ablate_seed": int(seed % (2 ** 31))},
            "ids": opaque_ids([w for _h, w in ordered], seed),
            **({"fresh": fresh} if fresh else {}),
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
    return ordered, live_idx, pub_idx, facts


def _aug_windows(ctx: JobContext, job: dict, live: list, public: list,
                 defence: bool) -> list[dict]:
    """The augmentation guard's windows (owner 2026-12-26, :mod:`.augment`;
    none when the guard is off or for a defence job). The parents are the
    ``ctx.aug_public`` candidates (owner 2026-12-27: drawn from the public
    suites the settlement did NOT draw, since the half takes the whole drawn
    suite), else public candidates the job's public half did NOT take (twins
    withheld, red team 2026-12-26); never a series the job already holds.
    The ``mix_live`` partners are live-pool candidates whose series the job
    does not use as live windows (none = no ``mix_live``). Under ``enforce``
    too few is ``aug_short`` before any rental (ours: retried, never
    charged); ``shadow`` never fails the job here (a draw error = no aug
    windows, recorded as ``aug_short`` at the verdict)."""
    cfg = ctx.cfg
    mode = getattr(cfg, "aug_guard_mode", "off")
    if mode == "off" or defence:
        return []
    try:
        outside = list(getattr(ctx, "aug_public", ()) or ())
        taken = {series_key(w) for w in list(live) + list(public)}
        parents = draw(outside or list(ctx.public), int(cfg.aug_windows),
                       seed=draw_seed(settlement=job["settlement"], block_hash=ctx.block_hash,
                                      entry_digest=job["entry_digest"],
                                      king_digest=job["king_digest"], half="aug_parents"),
                       per_source_cap=1.0, taken=taken)
        used = {series_key(w) for w in live}
        partners = [w for w in ctx.live if series_key(w) not in used]
        out = augment_windows(parents, partners, block_hash=ctx.block_hash,
                              settlement=int(job["settlement"]),
                              families=tuple(cfg.aug_families), horizon=ctx.horizon)
    except Exception as e:  # noqa: BLE001 — shadow is log-only (owner 2026-12-27)
        if mode == "enforce":
            raise
        _log.warning("lane B arch: aug window draw failed in shadow (%s: %s)",
                     type(e).__name__, e)
        return []
    if mode == "enforce" and len(out) < int(cfg.aug_min_windows):
        raise JobFailed("aug_short", f"{len(out)} aug windows < {cfg.aug_min_windows}")
    return out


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


def _mark_bad(provider, pod: PodHandle) -> None:
    """A pod unreachable or refused before any work ran: keep its executor out
    of the retry's rental (providers without ``mark_bad`` skip this)."""
    mark = getattr(provider, "mark_bad", None)
    if callable(mark):
        try:
            mark(pod.pod_id)
        except Exception as e:  # noqa: BLE001 — never masks the job's own failure
            _log.warning("lane B arch: mark_bad %s failed: %s", pod.pod_id, e)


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
    tmp = Path(tempfile.mkdtemp(prefix="laneb_arch_job_", dir=str(ctx.work)))
    defence = is_defence(job)
    retest = is_retest(job)
    try:
        if defence and ctx.bar.arch_dir is None:
            raise JobFailed("no_arch_king_dir", "defence job without the arch king's files")
        if defence and _ref(ctx.bar):
            raise JobFailed("defence_off", "a pinned reference turns the lane D re-check off")
        try:
            art = check_entry(_entry_dir(ctx, job), ctx.cfg, param_cap=ctx.param_cap,
                              contexts=ctx.contexts)
        except ArtifactRefused as e:
            if defence or retest:
                # a sitting / re-tested king passed this check when crowned:
                # a refusal now is ours (a rule changed), never its fault
                raise JobFailed("arch_king_refused", e.code) from e
            led.refuse(key, e.code)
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
        live = live_draw(ctx.live, ctx.cfg, settlement=job["settlement"],
                         block_hash=ctx.block_hash, entry_digest=job["entry_digest"],
                         king_digest=job["king_digest"], timing=tm, taken=taken)
        _check_pins(ctx, job, live)
        public = [] if defence else draw(
            list(ctx.public), ctx.cfg.public_windows,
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
        if pod is None:
            try:
                pod = ctx.provider.rent(sku=ctx.cfg.pod_sku, image=ctx.cfg.pod_image,
                                        label=f"laneb-arch-{hashlib.sha256(key.encode()).hexdigest()[:10]}")
            except Exception as e:  # noqa: BLE001 — a rental failure is ours
                raise PodInfraError(f"rent: {type(e).__name__}") from e
            led.stage(key, "rent", **pod.record())
            ctx.persist()
        emit("rent", "ok", key, sku=getattr(pod, "sku", "") or ctx.cfg.pod_sku)
        tr = ctx.transport(pod)
        bundle, head = ctx.code_bundle()
        try:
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
        tr.push_dir(tmp / "req", "req")
        emit("push", "ok", key)
        led.stage(key, "run")
        ctx.persist()
        tr.run_job(timeout=ctx.cfg.job_timeout_seconds)
        emit("run", "ok", key)
        # the pull holds the tar in memory and the scoring loads every
        # forecast array: one parallel job at a time on the box
        with _box(ctx):
            tr.pull(tmp / "out")
            emit("pull", "ok", key)
            if defence:
                return _decide_defence(ctx, led, key, job, tmp / "out", ordered, live_idx)
            if retest:
                return _decide_retest(ctx, led, key, job, tmp / "out", ordered, live_idx,
                                      pub_idx)
            return _decide(ctx, led, key, job, art, ident, tmp / "out", ordered, live_idx,
                           pub_idx, facts)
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
            _scrub(ctx, pod, key)
            try:
                ctx.provider.terminate(pod.pod_id)
                j = led.get(key)
                j["pod"] = {**(j.get("pod") or {}), **pod.record(), "terminated": True}
                emit("terminate", "ok", key)
            except Exception as e:  # noqa: BLE001 — logged loudly; the restart path retries it
                emit("terminate", "fail", key, err=type(e).__name__)
        ctx.persist()
        shutil.rmtree(tmp, ignore_errors=True)


def _reply(out: Path, key: str) -> dict:
    reply = json.loads((out / "reply.json").read_text(encoding="utf-8"))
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


def _forecasts(out: Path, shapes, *keys) -> list:
    """The pod's ``forecasts.npz`` arrays (``laneb-arch-reply/2``: each one
    flat ``(sum C_i * h_i, 9)``, :func:`.stats.pack`) as per-window arrays
    of ``shapes``; ``None`` for an absent key, ``False`` for one that does
    not hold exactly those windows."""
    got = []
    with np.load(out / "forecasts.npz", allow_pickle=False) as z:
        for k in keys:
            if k not in z.files:
                got.append(None)
                continue
            u = unpack(np.array(z[k]), shapes)
            got.append(False if u is None else u)
    return got


def _at(q: list, idx) -> list:
    return [q[i] for i in idx]


def _decide_defence(ctx, led, key, job, out: Path, ordered, live_idx) -> str:
    """The arch king's re-check: the king sat in the entry slot, the lane D
    king is the reference. A king that cannot run (entry slot fault) is a
    bar fault (vacated at the next fold, the existing fault path)."""
    reply = _reply(out, key)
    ent = reply.get("entry") or {}
    if not ent.get("ok"):
        led.bar_faulted(key, str(ent.get("code") or "bar_fault"))
        emit("verdict", "info", key, outcome="defence_bar_fault", code=ent.get("code"))
        return "bar_fault"
    shapes = window_shapes([w for _h, w in ordered], ctx.horizon)
    ref_q, king_q, base_q = _forecasts(out, shapes, "bar_q", "entry_q", "base_q")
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
    led.judged(key, row)
    emit("verdict", "ok", key, outcome="defence", lost=row["lost"])
    return "judged"


def _decide(ctx, led, key, job, art, ident, out: Path, ordered, live_idx, pub_idx,
            facts) -> str:
    reply = _reply(out, key)
    king = reply.get("king")
    if job["king_kind"] == "arch" and isinstance(king, dict) and not king.get("ok"):
        led.bar_faulted(key, str(king.get("code") or "bar_fault"))
        emit("verdict", "info", key, outcome="bar_fault", code=king.get("code"))
        return "bar_fault"
    ent = reply.get("entry") or {}
    prov = _provenance(ctx, key, job, art, ident, reply, facts)
    if not ent.get("ok"):
        code = str(ent.get("code") or "entry_fault")
        row = verdict_row(entry_fault_verdict(code), hotkey=job["hotkey"], uid=job["uid"],
                          provenance=prov)
        led.judged(key, row)
        emit("verdict", "ok", key, outcome="charged_loss", code=code)
        return "judged"
    shapes = window_shapes([w for _h, w in ordered], ctx.horizon)
    bar_q, ent_q, ref_q, base_q = _forecasts(out, shapes, "bar_q", "entry_q", "ref_q", "base_q")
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

    def verdict_vs(bq, tag):
        lh = score_half(live_w, _at(bq, live_idx), _at(ent_q, live_idx), horizon=ctx.horizon,
                        public=False, floor=floor, **_base_kw(ctx, base_q, live_idx))
        ph = score_half(pub_w, _at(bq, pub_idx), _at(ent_q, pub_idx), horizon=ctx.horizon,
                        public=True, floor=floor, **_base_kw(ctx, base_q, pub_idx))
        emit("score", "ok", key, vs=tag, live=int(lh.x.size), public=int(ph.x.size),
             bar_faults=lh.bar_faults + ph.bar_faults)
        halves[tag] = (lh, ph, bq)               # the augmentation guard reuses them
        return judge(lh, ph, ctx.terms, seed=f"laneb-arch|{key}" + ("" if tag == "bar" else
                                                                    f"|{tag}"),
                     public_expected=len(pub_w), public_weight=ctx.cfg.public_weight,
                     live_guard_tau=getattr(ctx.cfg, "live_guard_tau", None))

    v = verdict_vs(bar_q, "bar")
    extra = {}
    if job["king_kind"] == "arch" and not _ref(ctx.bar):
        # owner 2026-12-09: beat BOTH the current lane B (arch) king and the
        # current lane D king on the same windows (a pinned reference, owner
        # 2026-12-21, turns this off: plain KOTH against the arch king)
        if not ref_q or entry_forecast_problem(ref_q, shapes) is not None:
            raise PodInfraError("lane D king forecasts missing / unusable")
        v, extra = judge_both(v, verdict_vs(ref_q, "lane_d"))
    v, aug = _aug_decide(ctx, key, job, ordered, live_idx, pub_idx, halves, ent_q, ref_q,
                         bar_q, base_q, v)
    row = verdict_row(v, hotkey=job["hotkey"], uid=job["uid"],
                      provenance={**prov, **extra, **aug})
    led.judged(key, row)
    emit("verdict", "ok", key, passed=v.passed, lcb=v.target_lcb)
    return "judged"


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
        return _retention(ctx, key, ordered, aug_idx, lh, ph, bq, eq, base_q, tag, mode,
                          keep=keep)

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


def _retention(ctx, key, ordered, aug_idx, lh, ph, bq, eq, base_q, tag, mode, *, keep=None):
    """One model's guard (:func:`.stats.aug_guard`) against one bar: the aug
    windows (``keep``: those the model did not fault on) scored with the
    verdict's own statistic beside the live / public halves ``lh`` / ``ph``.
    Too few or unscorable aug windows are :class:`JobFailed` (ours)."""
    cfg = ctx.cfg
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


def _retest_row(job, *, passed: bool, reason: str, guard=None, n_live: int = 0,
                n_public: int = 0, live_gain=None, audit_max_rel=None) -> dict:
    """An aug re-test's ledger row (never a receipt row: :mod:`.retest`
    carries its summary to the fold's ``aug_retest`` field)."""
    pins = job.get("pins") or {}
    return {"aug_retest": True, "passed": bool(passed), "reason": str(reason)[:200],
            "king_digest": str(job["entry_digest"]), "bar_digest": str(job["king_digest"]),
            "king_kind": str(job["king_kind"]), "settlement": int(job["settlement"]),
            "guard": guard, "n_live": int(n_live), "n_public": int(n_public),
            "live_gain": live_gain, "audit_max_rel": audit_max_rel,
            "pool_sha256": pins.get("pool_sha256"), "draw_seed": pins.get("draw_seed"),
            "window_ids_sha256": pins.get("window_ids_sha256")}


def _retest_log(key: str, row: Mapping) -> None:
    g = row.get("guard") or {}
    emit("aug_retest", "ok" if row["passed"] else "fail", key,
         king=row["king_digest"][:16], bar=row["bar_digest"][:16], passed=row["passed"],
         lcb=g.get("aug_combined_lcb"), x_public=g.get("x_public"), x_aug=g.get("x_aug"),
         credit=g.get("credit"), n_aug=g.get("n_aug"))
    (_log.info if row["passed"] else _log.warning)(
        "lane B arch: aug re-test of king %s vs %s %s: aug_combined_lcb %s (x_public %s, "
        "x_aug %s, credit %s, div %s, n_aug %s, n_live %s) %s", row["king_digest"][:12],
        row["bar_digest"][:12], "PASSED" if row["passed"] else "FAILED",
        g.get("aug_combined_lcb"), g.get("x_public"), g.get("x_aug"), g.get("credit"),
        g.get("credit_div"), g.get("n_aug"), row.get("n_live"), row.get("reason") or "")


def _decide_retest(ctx, led, key, job, out: Path, ordered, live_idx, pub_idx) -> str:
    """A king's aug re-test (owner 2026-12-27): the king sat in the entry
    slot, the model it beat in the bar slot. It passes iff the augmentation
    guard's combined LCB (:func:`.stats.aug_guard`, ``enforce``) reaches
    ``gain_margin``. The king's own fault (cannot run, non-finite / malformed
    forecasts) is a fail; anything else that leaves no number (the bar's
    fault, missing forecasts, too few aug windows) raises: retried, never a
    fail."""
    reply = _reply(out, key)
    bar = reply.get("king")
    if job["king_kind"] == "arch" and isinstance(bar, dict) and not bar.get("ok"):
        raise PodInfraError(f"aug re-test: the bar could not run ({bar.get('code')})")
    ent = reply.get("entry") or {}
    if not ent.get("ok"):
        row = _retest_row(job, passed=False,
                          reason=f"king_fault:{ent.get('code') or 'entry_fault'}")
        led.judged(key, row)
        _retest_log(key, row)
        return "judged"
    shapes = window_shapes([w for _h, w in ordered], ctx.horizon)
    bar_q, ent_q, base_q = _forecasts(out, shapes, "bar_q", "entry_q", "base_q")
    if base_q is False:
        raise PodInfraError("base model forecast shape")
    if ent_q is None:
        raise PodInfraError("king forecasts (entry_q) missing")
    why = "forecast_malformed" if ent_q is False else entry_forecast_problem(ent_q, shapes)
    if why is not None:
        row = _retest_row(job, passed=False, reason=f"king_fault:{why}")
        led.judged(key, row)
        _retest_log(key, row)
        return "judged"
    if not bar_q:
        raise PodInfraError("bar forecast shape")
    live_w = [ordered[i][1] for i in live_idx]
    pub_w = [ordered[i][1] for i in pub_idx]
    floor = ctx.cfg.window_ratio_floor
    lh = score_half(live_w, _at(bar_q, live_idx), _at(ent_q, live_idx), horizon=ctx.horizon,
                    public=False, floor=floor, **_base_kw(ctx, base_q, live_idx))
    ph = score_half(pub_w, _at(bar_q, pub_idx), _at(ent_q, pub_idx), horizon=ctx.horizon,
                    public=True, floor=floor, **_base_kw(ctx, base_q, pub_idx))
    if lh.x.size == 0 or ph.x.size == 0:
        raise JobFailed("no_windows", f"aug re-test: live {lh.x.size} public {ph.x.size}")
    aug_idx = [i for i, (h, _w) in enumerate(ordered) if h == AUG]
    g = _retention(ctx, key, ordered, aug_idx, lh, ph, bar_q, ent_q, base_q, "retest",
                   "enforce")
    # owner 2026-12-28: [lane_b_arch] aug_retest_bar (None = gain_margin)
    bar = getattr(ctx.cfg, "aug_retest_bar", None)
    ok = g.ok if bar is None else bool(math.isfinite(g.aug_combined_lcb)
                                       and g.aug_combined_lcb >= float(bar))
    reason = g.reason if bar is None else (
        "" if ok else f"aug combined LCB {g.aug_combined_lcb:.4f} < aug_retest_bar {bar}")
    row = _retest_row(job, passed=ok, reason=reason, guard=g.row(), n_live=int(lh.x.size),
                      n_public=int(ph.x.size), live_gain=float(np.mean(lh.x)),
                      audit_max_rel=ent.get("audit_max_rel"))
    led.judged(key, row)
    _retest_log(key, row)
    return "judged"


def combined_lcb(guards) -> float | None:
    """``aug_combined_lcb`` over every guard (one per bar): the smallest, or
    None when any guard's LCB is not a finite number (a row never carries
    NaN, and an unknown bound is never taken for the minimum)."""
    vals = [g.aug_combined_lcb for g in guards]
    if not vals or any(v is None or not math.isfinite(float(v)) for v in vals):
        return None
    return float(min(float(v) for v in vals))


def terminate_leftovers(state, provider: PodProvider, persist: Callable[[], None]) -> int:
    """Restart path: terminate every pod the ledger records as alive whose
    job is no longer running (single-use pods are never reused)."""
    led = Ledger(state)
    n = 0
    for key, job in led.open_pods():
        if job["status"] == "running":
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


__all__ = ["SLOT", "ArchEntry", "Bar", "JobContext", "plan_jobs", "plan_retest", "run_job",
           "terminate_leftovers"]
