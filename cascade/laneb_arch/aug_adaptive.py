"""Lane B adaptive augmentation guard (owner 2026-12-28, "Build this"; the
lane D side is :mod:`cascade.validator.lane_d_aug_adaptive`). SHADOW ONLY,
main validator only, box side, numpy only. Never a row field, never a
verdict input: its numbers go to a record beside the state.

Layer 1: with ``[lane_b_arch] aug_adaptive_mode = "shadow"`` each job's aug
windows (the 12-26 guard, :mod:`.augment`) are joined by adaptive copies
(half label :data:`AUGX`) of OTHER withheld public series, under the
transforms drawn from the main pool with ``HMAC(salt, block hash)``
(:mod:`cascade.shared.aug_registry`; the private directory and the salt are
on the box only: lane B builds its copies on the box). They ride the aug
windows' fresh launch, among the aug windows and decoys, so a miner model
cannot tell them apart. They are NOT audited and NOT counted in the row's
``aug_n`` / ``aug_decoys`` (the row is byte for byte the 12-26 one).

Layer 2: when the job's bar is an arch king with no surprise check yet (and
the main draw is non-empty), the held-back transforms are copied too, ONCE
for that king (recorded as sent when the job is planned, so a parallel job
of the same settlement never sends them again); the king's edge over the
reference (``ref_q``: the lane D king or the pinned reference) on the
held-back copies vs on the main copies is the gaming score.

Layer 3: the king's retention per transform is its edge over the reference
on the transform's copies divided by its edge on the job's public half (lane
B withholds the twins, so there are no paired parents); its live edge is its
edge on the job's live half. The BROKEN flag reads only the OUTSIDE honest
panel (:mod:`cascade.shared.aug_honest`, owner 2026-12-28 21:40): on lane B
that is the configured panel model whose pin is the base model (default
Chronos-3; ``base_panel_model``), ``base_q``, which the judge pod already
forecasts on every window of the fresh launch. Other lane B judge-image
panel models are not forecast by the pod (not built). Its edge over the
reference (the lane's fixed ruler, never a panel member) on the adaptive
copies vs on the public half is its retention; a job whose pod produced no
base forecasts adds no honest row.

Cost: the adaptive copies are forecast by the entry, the bar, the reference
and the base model in the pod's fresh launch (``aug_adaptive_windows`` more
windows per job). Shadow, but not free: testnet first.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from ..shared import aug_honest as H
from ..shared import aug_lifecycle as LC
from ..shared import aug_registry as R

_log = logging.getLogger("cascade.laneb_arch.aug_adaptive")

AUGX = "augx"                                   # the half label of an adaptive copy
AUGX_TAG = "laneb-arch-augx/1"
LANE = "lane_b_arch"
RECORD_SCHEMA = "laneb-arch-aug-adaptive/1"
STATE_FILE = "laneb_arch_state.json"            # the pool / record names' stem
MAX_DRAWS = 16
_LOCK = threading.Lock()                        # parallel jobs share one pool file


def adaptive_mode(cfg) -> str:
    return str(getattr(cfg, "aug_adaptive_mode", "off") or "off")


def adaptive_on(cfg) -> bool:
    return adaptive_mode(cfg) == "shadow" and bool(getattr(cfg, "aug_private_dir", "")) \
        and str(getattr(cfg, "aug_guard_mode", "off")) != "off"


def state_path_of(ctx) -> Path | None:
    p = (getattr(ctx, "extra", None) or {}).get("aug_state_path")
    return Path(p) if p else None


def plan_job(cfg, *, state_path, block_hash: str, king: str | None, settlement: int,
             env: Mapping[str, str] | None = None, now: float | None = None
             ) -> tuple[dict | None, dict]:
    """The job's draw (:func:`cascade.shared.aug_lifecycle.plan`) after a
    registry sync, under the pool lock. ``(None, {"error"})`` when it
    cannot be made; never raises."""
    try:
        reg = R.load_private(cfg.aug_private_dir)
        salt = R.load_salt(env)
        adm = R.admitted(reg, H.EntryRule.of(cfg))
        with _LOCK:
            path = LC.pool_path(state_path)
            pool = LC.read_pool(path, LANE)
            evs = LC.sync(pool, admitted=adm, salt=salt, boundary=int(settlement), now=now,
                          heldback_size=int(cfg.aug_heldback_size),
                          main_min=int(cfg.aug_adaptive_draw),
                          reserve_size=int(cfg.aug_reserve_size))
            pl = LC.plan(pool, salt=salt, tag=AUGX_TAG, block_hash=str(block_hash),
                         k=int(cfg.aug_adaptive_draw), king=king, present=adm)
            if pl["surprise"] and king:
                evs += LC.mark_surprise(pool, king=str(king), held=pl["held"],
                                        boundary=int(settlement), now=now)
            LC.save_pool(path, pool)
    except (R.PrivateDirError, R.SaltError, LC.PoolStateError, OSError) as e:
        _log.warning("lane B arch: adaptive aug off for this job (%s: %s)", type(e).__name__, e)
        return None, {"error": f"{type(e).__name__}: {e}"[:300]}
    _log_events(evs)
    if not pl["transforms"]:
        # main empty: nothing is drawn (the held-back set is never sent in its place)
        return None, {"error": f"no transforms ({pl['reason'] or 'none drawn'})",
                      "reason": pl["reason"], "admitted": len(adm)}
    return pl, {"salt_id": pl["salt_id"], "surprise": pl["surprise"],
                "registry_sha256": reg.sha256}


def build_windows(cfg, plan: Mapping, candidates: Sequence[Mapping], *, horizon: int | None,
                  min_finite_history: int) -> list[dict]:
    """The job's adaptive copies of ``candidates`` (withheld public series
    the job does not hold): one copy per parent, partners from the same
    candidates (:func:`cascade.shared.aug_registry.build_copies`)."""
    from .augment import dataset_key
    from .stats import window_h
    from .windows import series_key

    n = max(1, int(cfg.aug_adaptive_windows) // len(plan["transforms"]))
    out = R.build_copies(candidates, transforms=plan["transforms"],
                         registry_of=R.registry(cfg.aug_private_dir), seed=plan["seed"],
                         n_per=n, horizon_of=lambda p: window_h(p, horizon), max_history=None,
                         min_finite_history=int(min_finite_history), max_draws=MAX_DRAWS,
                         dataset_key=dataset_key, series_id=series_key, label=AUGX,
                         # owner 2026-12-29 (target leakage): every level from the history
                         levels="history")
    for w in out:
        w["h"] = int(np.shape(w["target"])[-1])
    return out


def _gain(x) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    return float(-math.expm1(-float(x.mean()))) if x.size else None


def per_transform_x(idx_of: Mapping[str, list[int]], score: Callable) -> dict[str, np.ndarray]:
    """``{transform: per-copy x}``; ``score(idx) -> x`` (the verdict's own
    statistic for one model pair on those windows; a transform that cannot
    be scored is left out)."""
    out = {}
    for name, ix in sorted(idx_of.items()):
        try:
            out[name] = np.asarray(score(ix), dtype=np.float64)
        except Exception as e:  # noqa: BLE001 — shadow: left out, logged
            _log.info("lane B arch: adaptive %s not scored (%s)", R.public_label(name),
                      type(e).__name__)
    return out


def job_record(cfg, *, key: str, job: Mapping, ordered: Sequence[tuple[str, Mapping]],
               entry_score: Callable, king_score: Callable | None, x_pub_entry,
               king_halves: tuple | None, state_path, now: float | None = None,
               honest_score: Callable | None = None, x_pub_honest=None) -> dict | None:
    """One job's adaptive record (written beside the state) and, when the
    bar is an arch king, the pool update (observe, surprise, monitor,
    act). ``entry_score(idx)`` / ``king_score(idx)``: per-copy x of the
    entry vs the bar / of the king vs the reference; ``x_pub_entry``: the
    entry's public-half x vs the bar; ``king_halves``: ``(x_live, x_pub)``
    of the king vs the reference; ``honest_score(idx)`` / ``x_pub_honest``:
    per-copy / public-half x of Chronos-3 (the base model, an OUTSIDE honest
    panel model) vs the reference, None when the pod produced no base
    forecasts. Never raises."""
    try:
        return _job_record(cfg, key=key, job=job, ordered=ordered, entry_score=entry_score,
                           king_score=king_score, x_pub_entry=x_pub_entry,
                           king_halves=king_halves, state_path=state_path, now=now,
                           honest_score=honest_score, x_pub_honest=x_pub_honest)
    except Exception as e:  # noqa: BLE001 — shadow: never fails a job
        _log.warning("lane B arch: %s adaptive aug record failed (%s: %s)", key,
                     type(e).__name__, e)
        return None


def base_panel_model(cfg):
    """The configured panel model the lane B pod forecasts: the one in the
    lane B judge image whose pin is the base model's repo (default
    Chronos-3); None when the panel holds none (no honest row on lane B)."""
    from .config import BASE_MODEL_REPO

    for m in H.resolve(getattr(cfg, "aug_honest_panel", None)):
        if m.runs_on == "lane_b_judge" and m.repo == BASE_MODEL_REPO:
            return m
    return None


def _honest_rows(idx_of, set_of, honest_score, x_pub_honest, name: str | None
                 ) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    """``{transform: {<panel name>: {n, edge_parent, edge_copy,
    retention}}}`` of the base model vs the reference (empty without its
    forecasts or without a base panel model), and its per-copy x by
    transform (the surprise check's honest gap)."""
    if name is None or honest_score is None or x_pub_honest is None \
            or not np.size(x_pub_honest):
        return {}, {}
    mp = float(np.mean(x_pub_honest))
    out = {}
    hx = per_transform_x(idx_of, honest_score)
    for t, x in hx.items():
        out[t] = {name: {"n": int(x.size), "set": set_of[t],
                         "edge_parent": _gain(x_pub_honest), "edge_copy": _gain(x),
                         "retention": (float(x.mean()) / mp) if mp > 0 else None}}
    return out, hx


def _job_record(cfg, *, key, job, ordered, entry_score, king_score, x_pub_entry, king_halves,
                state_path, now, honest_score=None, x_pub_honest=None) -> dict | None:
    idx_of: dict[str, list[int]] = {}
    set_of: dict[str, str] = {}
    for i, (h, w) in enumerate(ordered):
        if h == AUGX:
            idx_of.setdefault(str(w["aug_family"]), []).append(i)
            set_of[str(w["aug_family"])] = str(w.get("aug_set") or "main")
    if not idx_of:
        return None
    settlement = int(job["settlement"])
    rec: dict = {"schema": RECORD_SCHEMA, "tag": AUGX_TAG, "job_key": key,
                 "settlement": settlement, "entry_digest": job.get("entry_digest"),
                 "king_digest": job.get("king_digest"), "king_kind": job.get("king_kind"),
                 "entry": {}, "king_vs_ref": {}, "surprise": None, "flags": [], "events": []}
    bm = base_panel_model(cfg)
    rec["honest"], hx = _honest_rows(idx_of, set_of, honest_score, x_pub_honest,
                                     None if bm is None else bm.name)
    ep = _gain(x_pub_entry) if x_pub_entry is not None else None
    mp = float(np.mean(x_pub_entry)) if x_pub_entry is not None and np.size(x_pub_entry) else None
    for name, x in per_transform_x(idx_of, entry_score).items():
        rec["entry"][name] = {"set": set_of[name], "n": int(x.size), "edge_aug": _gain(x),
                              "edge_public": ep,
                              "retention": (float(x.mean()) / mp) if mp and mp > 0 else None}
    kx: dict[str, np.ndarray] = {}
    king = None
    if king_score is not None and king_halves is not None:
        xl, xp = king_halves
        kp = float(np.mean(xp)) if np.size(xp) else None
        kx = per_transform_x(idx_of, king_score)
        for name, x in kx.items():
            rec["king_vs_ref"][name] = {
                "set": set_of[name], "n": int(x.size), "edge_parent": _gain(xp),
                "edge_aug": _gain(x),
                "retention": (float(x.mean()) / kp) if kp and kp > 0 else None}
        rec["live_edge"] = _gain(xl) if np.size(xl) else None
        king = str(job["king_digest"])
    if king is not None or rec["honest"]:
        main = [kx[n] for n in kx if set_of[n] == "main"]
        held = [kx[n] for n in kx if set_of[n] == "held_back"]
        try:
            adm = R.admitted(R.load_private(cfg.aug_private_dir), H.EntryRule.of(cfg))
        except R.PrivateDirError as e:
            adm = []
            rec["registry_error"] = str(e)[:300]
        with _LOCK:
            path = LC.pool_path(state_path)
            pool = LC.read_pool(path, LANE)
            evs = []
            LC.observe(pool, boundary=settlement, king=king, retention=rec["king_vs_ref"],
                       honest=rec["honest"], live_edge=rec.get("live_edge"))
            hn = sorted(n for n in idx_of if set_of[n] == "held_back")
            if hn and king is not None and LC.surprise_pending(pool, king):
                hm = [hx[n] for n in hx if set_of[n] == "main"]
                hh = [hx[n] for n in hx if set_of[n] == "held_back"]
                res = LC.surprise(np.concatenate(main) if main else [],
                                  np.concatenate(held) if held else [],
                                  honest_main=np.concatenate(hm) if hm else None,
                                  honest_held=np.concatenate(hh) if hh else None)
                rec["surprise"] = res
                evs += LC.apply_surprise(pool, king=king, result=res, held=hn,
                                         boundary=settlement,
                                         heldback_size=int(cfg.aug_heldback_size), present=adm,
                                         gaming_alert=float(cfg.aug_gaming_alert), now=now)
            flags = LC.evaluate(pool, learned_rise=float(cfg.aug_learned_rise),
                                broken_retention=float(cfg.aug_broken_retention),
                                broken_settlements=int(cfg.aug_broken_settlements))
            evs += LC.act(pool, flags, boundary=settlement,
                          heldback_size=int(cfg.aug_heldback_size), present=adm, now=now)
            LC.save_pool(path, pool)
            rec["flags"], rec["events"], rec["table"] = flags, evs, LC.table(pool)
        _log_events(evs)
    write_record(state_path, rec)
    return rec


def _log_events(evs: Sequence[Mapping]) -> None:
    for e in evs:
        if e.get("kind") == "alert":
            # owner review 2026-12-29: P-labels only, never a private name
            _log.warning("laneb_aug_adaptive_alert settlement=%s alert=%s transform=%s %s",
                         e.get("boundary"), e.get("alert"), R.public_label(e.get("transform")),
                         R.scrub_names(str(e.get("detail") or ""))[:240])
        elif e.get("kind") == "status":
            _log.info("laneb_aug_adaptive_status transform=%s %s->%s reason=%s",
                      R.public_label(e.get("transform")), e.get("old"), e.get("new"),
                      R.scrub_names(str(e.get("reason"))))


def record_dir(state_path) -> Path:
    p = Path(state_path)
    return p.parent / f"{p.stem}_aug_adaptive"


def write_record(state_path, rec: Mapping) -> Path | None:
    """``<record_dir>/<settlement>/<job key>.json`` (atomic); None on failure."""
    d = record_dir(state_path) / str(int(rec["settlement"]))
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", str(rec["job_key"]))[:180]
    path, tmp = d / f"{name}.json", d / f".{name}.tmp"
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(rec, sort_keys=True, allow_nan=False, default=LC._plain),
                       encoding="utf-8")
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError) as e:
        _log.warning("lane B arch: adaptive aug record not written %s (%s)", path, e)
        with contextlib.suppress(OSError):
            tmp.unlink()
        return None
    return path


__all__ = ["AUGX", "AUGX_TAG", "LANE", "RECORD_SCHEMA", "STATE_FILE", "adaptive_mode",
           "adaptive_on", "base_panel_model", "build_windows", "job_record", "per_transform_x", "plan_job",
           "record_dir", "state_path_of", "write_record"]
