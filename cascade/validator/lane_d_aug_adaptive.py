"""Lane D adaptive augmentation guard (owner 2026-12-28, "Build this"):
layers 1-3 of the adaptive design on lane D. SHADOW ONLY, main validator
only: nothing here feeds a verdict, the gate, a weight, the signed report or
a receipt. Off (``[lane_d] aug_adaptive_mode = "off"``, the default) it is
never called. Numpy only on the box.

* Layer 1, the private rotating pool (:mod:`cascade.shared.aug_registry`):
  the transforms live in a PRIVATE directory (``[lane_d] aug_private_dir``,
  the same path on the box and on the eval host; never in this repo). Each
  settlement the box draws ``aug_adaptive_draw`` transforms from the main
  pool with ``HMAC(salt, block hash)`` (salt from env
  :data:`~cascade.shared.aug_registry.SALT_ENV`, never sent or written) and
  sends the eval host only the transform names, their HMAC seeds and the
  private directory's sha256 (:func:`adaptive_request`). The eval host
  builds the copies from the public half's own cut windows (one copy per
  parent, whole window, truth exact), forecasts and scores them, exactly as
  the 12-26 ``aug`` command (:func:`adaptive_scores_entry`, the same ``aug``
  command under :data:`AUGX_REQUEST_SCHEMA`; an older host refuses it, which
  is recorded).
* Layer 2, surprise checks (:mod:`cascade.shared.aug_lifecycle`): when
  KING_D has no surprise check yet (and the main draw is non-empty), the
  held-back transforms are scored too, ONCE for that king (recorded as sent
  in the request); the king's edge over the house on the held-back copies
  vs on the main copies is the gaming score.
* Layer 3, the monitor: per transform, KING_D's retention against the house
  (edge on copies / edge on the same parents). The BROKEN flag reads only the
  OUTSIDE honest panel (:mod:`cascade.shared.aug_honest`): on lane D that is
  Timestral-209M, the panel model the eval host can run. The box asks for it
  as one more "digest", :func:`~cascade.shared.aug_honest.panel_id`
  ``honest:timestral-209m@9874d252ab0a``, on the adaptive copies; the eval
  host forecasts it from the pinned snapshot (sha256-checked) and also
  scores the copies' parents (the reply's ``parents`` rows), and its edge
  over the house (the lane's fixed ruler, never a panel member) on the
  copies vs on the parents is its retention. Chronos-3 needs the lane B
  judge image: its rows reach lane B's monitor (:mod:`cascade.laneb_arch.
  aug_adaptive`), and the entry test, not this one. An eval host without the
  snapshot refuses the panel digest; the monitor then has no honest row and
  never flags broken. The 12-26 public families are tracked from the
  ``aug`` replies the same way (report only). Flags retire private
  transforms and alert (``lane_d_aug_adaptive_alert``).

Records: ``<state stem>_aug_adaptive/<boundary>.json`` (per transform,
per model; the pool table) and the pool ``<state stem>_aug_pool.json``.
Neither holds the salt; the record leaves the per-transform seeds out.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from ..eval.bootstrap import clamped_log_ratios, log_gain
from ..shared import aug_honest as H
from ..shared import aug_lifecycle as LC
from ..shared import aug_registry as R
from .lane_d_aug import AUG_MAX_HISTORY, AUG_REPLY_SCHEMA, MAX_DRAWS, MIN_FINITE_HISTORY

log = logging.getLogger("cascade.validator.lane_d_aug_adaptive")

LANE = "lane_d"
AUGX_TAG = "lane-d-augx/1"
AUGX_REQUEST_SCHEMA = "lane-d-aug-adaptive-request/1"
RECORD_SCHEMA = "lane-d-aug-adaptive/1"
ADAPTIVE_MODES = ("off", "shadow")
SETS = ("main", "held_back")
_HEX64 = frozenset("0123456789abcdef")


def adaptive_mode(cfg) -> str:
    return str(getattr(cfg, "aug_adaptive_mode", "off") or "off")


def adaptive_on(cfg) -> bool:
    """Shadow, a private directory, and a public half to copy."""
    return adaptive_mode(cfg) == "shadow" and bool(getattr(cfg, "aug_private_dir", "")) \
        and float(getattr(cfg, "public_weight", 0.0) or 0.0) > 0.0


# ── the box's request ────────────────────────────────────────────────────────


def adaptive_request(cfg, *, state_path, block_hash: str, boundary: int, king: str | None,
                     contexts: Sequence[int], env: Mapping[str, str] | None = None,
                     now: float | None = None) -> tuple[dict | None, dict]:
    """The settlement's adaptive spec (sent to the eval host) and its box
    info (kept). ``(None, {"error": why})`` when it cannot be built; never
    raises. Syncs the pool with the registry's admitted transforms."""
    if not adaptive_on(cfg):
        why = "off" if adaptive_mode(cfg) == "off" else "no aug_private_dir / public half"
        return None, {"error": why}
    try:
        reg = R.load_private(cfg.aug_private_dir)
        salt = R.load_salt(env)
        admitted = R.admitted(reg, H.EntryRule.of(cfg))
        path = LC.pool_path(state_path)
        pool = LC.read_pool(path, LANE)
        evs = LC.sync(pool, admitted=admitted, salt=salt, boundary=int(boundary),
                      heldback_size=int(cfg.aug_heldback_size),
                      main_min=int(cfg.aug_adaptive_draw),
                      reserve_size=int(cfg.aug_reserve_size), now=now)
        pl = LC.plan(pool, salt=salt, tag=AUGX_TAG, block_hash=str(block_hash),
                     k=int(cfg.aug_adaptive_draw), king=king, present=admitted)
        if pl["surprise"] and king:
            # the king's ONE surprise: recorded before it is sent, never re-sent
            evs += LC.mark_surprise(pool, king=str(king), held=pl["held"],
                                    boundary=int(boundary), now=now)
        LC.save_pool(path, pool)
    except (R.PrivateDirError, R.SaltError, LC.PoolStateError, OSError) as e:
        log.warning("lane_d_aug_adaptive_off boundary=%s %s: %s", boundary, type(e).__name__, e)
        return None, {"error": f"{type(e).__name__}: {e}"[:300]}
    _log_alerts(evs)
    if not pl["transforms"]:
        # main empty: nothing is drawn (the held-back set is never sent in its place)
        log.warning("lane_d_aug_adaptive_off boundary=%s nothing drawn: %s (admitted=%d)",
                    boundary, pl["reason"] or "no transforms", len(admitted))
        return None, {"error": f"no transforms ({pl['reason'] or 'none drawn'})",
                      "reason": pl["reason"], "admitted": len(admitted)}
    ctx = max([int(c) for c in contexts] or [4096])
    spec = {"schema": AUGX_REQUEST_SCHEMA, "tag": AUGX_TAG,
            "windows": int(cfg.aug_adaptive_windows),
            "n_per": max(1, int(cfg.aug_adaptive_windows) // len(pl["transforms"])),
            "max_history": int(min(ctx, AUG_MAX_HISTORY)), "transforms": pl["transforms"],
            "seed": pl["seed"], "private_dir": str(cfg.aug_private_dir),
            "registry_sha256": reg.sha256,
            # the panel models the eval host runs, with their pins (owner ~23:10)
            "honest": [m.pin() for m in host_panel(cfg)]}
    info = {"salt_id": pl["salt_id"], "surprise": pl["surprise"], "king": pl["king"],
            "admitted": len(admitted), "registry_sha256": reg.sha256,
            "honest": list(honest_digests(cfg))}
    log.info("lane_d_aug_adaptive_request boundary=%s transforms=%d held_back=%d surprise=%s "
             "registry=%s", boundary, len(pl["transforms"]),
             sum(t["set"] == "held_back" for t in pl["transforms"]), pl["surprise"],
             reg.sha256[:12])
    return spec, info


def host_panel(cfg) -> tuple:
    """The configured panel models the lane D eval host runs
    (``runs_on = "lane_d_eval_host"``; default Timestral-209M)."""
    return tuple(m for m in H.resolve(getattr(cfg, "aug_honest_panel", None))
                 if m.runs_on == "lane_d_eval_host")


def honest_digests(cfg) -> tuple[str, ...]:
    """The panel "digests" the box asks the lane D eval host for on the
    adaptive copies, one per :func:`host_panel` model."""
    return tuple(H.panel_id(m) for m in host_panel(cfg))


def spec_panel(spec: Mapping) -> tuple:
    """The panel models an adaptive spec names (``spec["honest"]``, pins),
    ``()`` when none (an older box)."""
    from ..shared.aug_panel import _model

    return tuple(_model(dict(x)) for x in spec.get("honest") or ())


def check_adaptive_request(spec) -> dict:
    """The eval host's check of an adaptive spec (``ValueError`` otherwise)."""
    if not isinstance(spec, dict) or spec.get("schema") != AUGX_REQUEST_SCHEMA \
            or spec.get("tag") != AUGX_TAG:
        raise ValueError(f"not a {AUGX_REQUEST_SCHEMA} ({AUGX_TAG}) spec")
    for k in ("windows", "n_per", "max_history"):
        v = spec.get(k)
        if type(v) is not int or v < 1:
            raise ValueError(f"adaptive spec {k} must be a positive int")
    ts = spec.get("transforms")
    if not isinstance(ts, list) or not ts:
        raise ValueError("adaptive spec transforms must be a non-empty list")
    seen = set()
    for t in ts:
        if not isinstance(t, dict) or not isinstance(t.get("name"), str) \
                or not R.NAME_RE.match(t["name"]) or t.get("set") not in SETS \
                or not _hex64(t.get("seed")) or t["name"] in seen:
            raise ValueError("adaptive spec transforms: {name, set, seed} each, names unique")
        seen.add(t["name"])
    if not _hex64(spec.get("seed")) or not _hex64(spec.get("registry_sha256")):
        raise ValueError("adaptive spec seed / registry_sha256 must be sha256 hex")
    d = spec.get("private_dir")
    if not isinstance(d, str) or not d.startswith("/"):
        raise ValueError("adaptive spec private_dir must be an absolute path")
    hon = spec.get("honest", [])
    if not isinstance(hon, list) or not all(isinstance(x, dict) for x in hon):
        raise ValueError("adaptive spec honest must be a list of pins")
    spec_panel(spec)                                 # ValueError on a bad pin
    return spec


def _hex64(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and set(v) <= _HEX64


# ── the eval host's command ─────────────────────────────────────────────────


def build_adaptive_windows(parents: Sequence[Mapping], spec: Mapping) -> list[dict]:
    """The settlement's adaptive copies of the kept public windows
    (:func:`cascade.shared.aug_registry.build_copies`): ``tsmix``-style pool
    transforms take OTHER kept public windows of the same dataset as
    partners. Raises when the host's private directory is not the box's."""
    from .lane_d_aug import _series_id, dataset_key

    reg = R.load_private(spec["private_dir"])
    if reg.sha256 != spec["registry_sha256"]:
        raise RuntimeError(f"aug_registry_mismatch: host {reg.sha256[:12]} != box "
                           f"{str(spec['registry_sha256'])[:12]}")
    return R.build_copies(parents, transforms=spec["transforms"],
                          registry_of=R.registry(spec["private_dir"]), seed=spec["seed"],
                          n_per=int(spec["n_per"]),
                          horizon_of=lambda p: int(np.shape(p["target"])[-1]),
                          max_history=int(spec["max_history"]),
                          min_finite_history=MIN_FINITE_HISTORY, max_draws=MAX_DRAWS,
                          dataset_key=dataset_key, series_id=_series_id, label="augx",
                          # owner 2026-12-29: levels from the history (aug_transforms)
                          levels="history")


def adaptive_scores_entry(forecast_entry, *, parents_of, spec: Mapping, block_hash: str,
                          key: str, context: int, cut_cache=None,
                          score_parents: bool = False) -> dict:
    """One digest's adaptive reply body (eval host), as
    :func:`.lane_d_aug.aug_scores_entry` with the adaptive copies (built once
    per settlement, cached under ``key``). Rows carry ``aug_set``.
    ``score_parents`` (an honest panel model, which has no public-half
    scores of its own): the copies' parents are forecast and scored too,
    under ``"parents"``."""
    from ..eval.lane_d_forecasts import _split_rows
    from .lane_d_aug import _score_rows

    t0 = time.monotonic()
    got = cut_cache.load(key) if cut_cache is not None else None
    if got is not None:
        wins, info = got[0], {**dict((got[1].get("info") or [{}])[0]), "cached": True}
    else:
        parents = parents_of()
        wins = build_adaptive_windows(parents, spec)
        fam: dict[str, int] = {}
        for w in wins:
            fam[w["aug_family"]] = fam.get(w["aug_family"], 0) + 1
        info = {"parents": len(parents), "transforms": dict(sorted(fam.items())),
                "registry_sha256": spec["registry_sha256"]}
        if cut_cache is not None:
            cut_cache.store(key, wins, {"info": [dict(info)]})
        info = {**info, "cached": False}
    t1 = time.monotonic()
    by_h: dict[int, list[dict]] = {}
    for w in wins:
        by_h.setdefault(int(np.shape(w["target"])[-1]), []).append(w)
    fc: dict = {}
    for hz in sorted(by_h):
        cut = [{"window_id": w["window_id"],
                "history": np.asarray(w["history"])[..., -int(context):]} for w in by_h[hz]]
        fc.update(_split_rows(forecast_entry(cut, hz), cut))
    t2 = time.monotonic()
    sets = {w["window_id"]: w.get("aug_set", "main") for w in wins}
    rows = [{**r, "aug_set": sets.get(r["window_id"], "main")} for r in _score_rows(wins, fc)]
    out = {"schema": AUG_REPLY_SCHEMA, "ok": True, "tag": AUGX_TAG, "key": key,
           "windows": len(wins), "info": info, "rows": rows,
           "seconds": {"build": round(t1 - t0, 3), "forecast": round(t2 - t1, 3)}}
    if score_parents:
        want = {str(w["parent"]) for w in wins}
        par = [p for p in parents_of() if str(p["window_id"]) in want]
        pf: dict = {}
        by_p: dict[int, list[dict]] = {}
        for p in par:
            by_p.setdefault(int(np.shape(p["target"])[-1]), []).append(p)
        for hz in sorted(by_p):
            cut = [{"window_id": p["window_id"],
                    "history": np.asarray(p["history"])[..., -int(context):]} for p in by_p[hz]]
            pf.update(_split_rows(forecast_entry(cut, hz), cut))
        as_rows = [{**q, "parent": q["window_id"], "source": q.get("source"),
                    "family": q.get("family"), "aug_family": None} for q in par]
        out["parents"] = [{"window_id": r["window_id"], "crps": r["crps"], "mase": r["mase"]}
                          for r in _score_rows(as_rows, pf)]
        out["seconds"]["parents"] = round(time.monotonic() - t2, 3)
    return out


def honest_forecaster(model, *, device: str, forecast: Callable | None = None
                      ) -> Callable:
    """The eval host's forecaster of one honest panel model:
    ``fc(cut, horizon) -> (rows, horizon, 9)`` stacked like
    :func:`cascade.eval.lane_d_forecasts.forecast_entry`. ``forecast``
    (tests): ``forecast(histories, horizon) -> (rows, horizon, 9)``. Else
    the pinned snapshot from the Hub cache, its weights' sha256 checked
    against the pin before load. ``model``: an :class:`~cascade.shared.
    aug_panel.HonestModel`; the host has a runner for ``arch = "timestral"``
    only (Chronos-3 needs the lane B judge image). Raises ``RuntimeError``
    when unavailable."""
    if model.runs_on != "lane_d_eval_host":
        raise RuntimeError(f"honest_unavailable: {model.name} does not run on the lane D "
                           f"eval host ({model.runs_on})")
    if forecast is None and model.arch != "timestral":
        raise RuntimeError(f"honest_unavailable: no lane D eval host runner for arch "
                           f"{model.arch!r} ({model.name})")

    def rows_of(cut):
        out = []
        for w in cut:
            h = np.asarray(w["history"], dtype=np.float64)
            out += [h] if h.ndim == 1 else [h[c] for c in range(h.shape[0])]
        return out

    if forecast is not None:
        return lambda cut, hz: np.asarray(forecast(rows_of(cut), int(hz)), dtype=np.float64)
    from ..eval.lane_d_scorer import SCORING_LEVELS
    from ..eval.timestral_adapter import (
        TimestralQuantileForecaster,
        _hub_snapshot,
        batched_forecasts,
        verify_checkpoint,
    )

    d = _hub_snapshot(model.repo, revision=model.revision)
    verify_checkpoint(Path(d) / "model.safetensors", model.weights_sha256)
    f = TimestralQuantileForecaster.from_dir(d, device=device)
    ctx = int(model.context)
    return lambda cut, hz: np.asarray(batched_forecasts(
        f, [r[-ctx:] for r in rows_of(cut)], int(hz), batch=32, levels=SCORING_LEVELS),
        dtype=np.float64)


# ── the box's settlement step ───────────────────────────────────────────────


def _ok(c, m) -> bool:
    try:
        c, m = float(c), float(m)
    except (TypeError, ValueError):
        return False
    return math.isfinite(c) and math.isfinite(m) and c >= 0.0 and m >= 0.0


def _rows(aug_in: Mapping | None, dg: str) -> list[Mapping]:
    rep = ((aug_in or {}).get("replies") or {}).get(dg)
    if not isinstance(rep, Mapping):
        return []
    return [r for r in rep.get("rows") or [] if isinstance(r, Mapping) and "window_id" in r]


def per_transform(dg: str, *, aug_in: Mapping | None, pub: Mapping, pub_of: Callable
                  ) -> dict[str, list[tuple]]:
    """``{transform: [(window id, parent crps, parent mase, copy crps, copy
    mase, set)]}`` of one model: its copies paired with its own scores on
    the same parents."""
    mine = pub_of(dg)
    if not isinstance(mine, tuple):
        return {}
    pos = pub["_pos"]
    out: dict[str, list[tuple]] = {}
    for r in _rows(aug_in, dg):
        i = pos.get(str(r.get("parent")))
        if i is None or not _ok(r.get("crps"), r.get("mase")):
            continue
        pc, pm = float(mine[0][i]), float(mine[1][i])
        if not _ok(pc, pm):
            continue
        out.setdefault(str(r.get("aug_family")), []).append(
            (str(r["window_id"]), pc, pm, float(r["crps"]), float(r["mase"]),
             str(r.get("aug_set") or "public")))
    return out


def honest_per_transform(reply: Mapping | None) -> dict[str, list[tuple]]:
    """:func:`per_transform` for an honest panel model: its copies paired
    with its OWN scores on the same parents from the reply's ``parents``
    rows (it has no public-half scores)."""
    if not isinstance(reply, Mapping):
        return {}
    par = {str(r.get("window_id")): r for r in reply.get("parents") or []
           if isinstance(r, Mapping) and _ok(r.get("crps"), r.get("mase"))}
    out: dict[str, list[tuple]] = {}
    for r in reply.get("rows") or []:
        if not isinstance(r, Mapping) or not _ok(r.get("crps"), r.get("mase")):
            continue
        p = par.get(str(r.get("parent")))
        if p is None:
            continue
        out.setdefault(str(r.get("aug_family")), []).append(
            (str(r["window_id"]), float(p["crps"]), float(p["mase"]), float(r["crps"]),
             float(r["mase"]), str(r.get("aug_set") or "public")))
    return out


def model_summary(rows: Mapping[str, list[tuple]]) -> dict[str, dict]:
    """Per transform: ``n``, the set and the model's ROBUST move parents ->
    copies (:func:`cascade.shared.aug_honest.robust_move`: clamped
    per-window log-ratios, never a mean CRPS)."""
    out = {}
    for name, v in sorted(rows.items()):
        a = np.asarray([x[1:5] for x in v], dtype=np.float64)
        out[name] = {"n": len(v), "set": v[0][5],
                     "move": H.robust_move(a[:, 0], a[:, 1], a[:, 2], a[:, 3])}
    return out


def king_vs_ref(king_rows: Mapping[str, list[tuple]], ref_rows: Mapping[str, list[tuple]],
                floor: float) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    """Per transform, the king's edge over the reference on the parents and
    on the copies (copies both scored; ``x`` = clamped log-ratios, positive
    = the king is better) and its retention ``mean x_aug / mean x_parent``
    (None unless the king beats the reference on the parents). Also the
    per-copy ``x_aug`` by set (the surprise check's input)."""
    out, xs = {}, {"main": [], "held_back": []}
    for name in sorted(set(king_rows) & set(ref_rows)):
        kr = {x[0]: x for x in king_rows[name]}
        rr = {x[0]: x for x in ref_rows[name]}
        ids = sorted(set(kr) & set(rr))
        if not ids:
            continue
        K = np.asarray([kr[i][1:5] for i in ids], dtype=np.float64)
        Rr = np.asarray([rr[i][1:5] for i in ids], dtype=np.float64)
        xp = clamped_log_ratios(Rr[:, 0], Rr[:, 1], K[:, 0], K[:, 1], floor=floor)
        xa = clamped_log_ratios(Rr[:, 2], Rr[:, 3], K[:, 2], K[:, 3], floor=floor)
        mp, ma = float(xp.mean()), float(xa.mean())
        st = kr[ids[0]][5]
        out[name] = {"n": len(ids), "set": st, "edge_parent": log_gain(mp),
                     "edge_aug": log_gain(ma), "retention": (ma / mp) if mp > 0 else None}
        if st in xs:
            xs[st].extend(float(v) for v in xa)
    return out, {k: np.asarray(v, dtype=np.float64) for k, v in xs.items()}


def live_edge(judged: Mapping, king: str, ref: str, floor: float) -> float | None:
    """The king's live-data edge over the reference: the cohorts where both
    were scored on the same windows (gain scale), else None."""
    from .lane_d_aug_guard import live_rows

    by = live_rows(judged.get("rows") or [])
    xs = []
    for (ci, dg), kr in sorted(by.items()):
        if dg != king:
            continue
        rr = by.get((ci, ref))
        if not rr or [r["window_id"] for r in rr] != [r["window_id"] for r in kr]:
            continue
        xs.append(clamped_log_ratios([r["crps"] for r in rr], [r["mase"] for r in rr],
                                     [r["crps"] for r in kr], [r["mase"] for r in kr],
                                     floor=floor))
    if not xs:
        return None
    return log_gain(float(np.concatenate(xs).mean()))


def settlement_adaptive(*, cfg, boundary: int, block_hash, judged: Mapping, pub: Mapping | None,
                        pub_of: Callable, public_scores: Mapping | None, king_d: str,
                        house: str, state_path, env: Mapping[str, str] | None = None,
                        now: float | None = None) -> dict | None:
    """The settlement's adaptive step (``settle_lane_d`` calls it once in
    shadow): observe, surprise check, monitor, act, the record written and
    logged. Returns the record (``None`` when off). Never raises and never
    returns anything a verdict or the gate reads."""
    if adaptive_mode(cfg) == "off":
        return None
    try:
        return _settle(cfg=cfg, boundary=int(boundary), block_hash=block_hash, judged=judged,
                       pub=pub, pub_of=pub_of, public_scores=public_scores, king_d=str(king_d),
                       house=str(house), state_path=state_path, env=env, now=now)
    except Exception as e:  # noqa: BLE001 — shadow: a log line, never a failed settlement
        log.warning("lane_d_aug_adaptive_failed boundary=%s %s: %s", boundary,
                    type(e).__name__, e)
        return None


def _settle(*, cfg, boundary, block_hash, judged, pub, pub_of, public_scores, king_d, house,
            state_path, env, now) -> dict:
    ps = public_scores if isinstance(public_scores, Mapping) else {}
    augx, aug12 = ps.get("aug_adaptive"), ps.get("aug")
    rec: dict = {"schema": RECORD_SCHEMA, "tag": AUGX_TAG, "mode": adaptive_mode(cfg),
                 "boundary": boundary, "block_hash": None if block_hash is None
                 else str(block_hash), "king": king_d, "reference": house,
                 "models": {}, "king_vs_ref": {}, "surprise": None, "flags": [], "events": []}
    if not isinstance(augx, Mapping):
        rec["error"] = "no adaptive scores (none asked)"
        info = ps.get("aug_adaptive_info")
        if isinstance(info, Mapping) and info.get("error"):
            rec["error"] = f"none asked: {info['error']}"
    else:
        spec = augx.get("spec") or {}
        rec["spec"] = {"transforms": [{"name": t.get("name"), "set": t.get("set")}
                                      for t in spec.get("transforms") or []],
                       "windows": spec.get("windows"), "n_per": spec.get("n_per"),
                       "registry_sha256": spec.get("registry_sha256")}
        rec["info"] = dict(augx.get("info") or {})
        rec["errors"] = dict(augx.get("errors") or {})
    if pub is None:
        rec["error"] = rec.get("error") or "no public half"
        write_record(state_path, rec)
        return rec
    floor = float(cfg.window_ratio_floor)
    # every model's per-transform rows: the adaptive copies and the 12-26 families
    rows: dict[str, dict[str, list[tuple]]] = {}
    digests = sorted(set((augx or {}).get("replies") or {}) | set((aug12 or {}).get(
        "replies") or {}))
    honest_rows: dict[str, dict[str, list[tuple]]] = {}
    panel = H.resolve(getattr(cfg, "aug_honest_panel", None))
    for dg in digests:
        m = H.panel_of_id(dg, panel)
        if m is None and str(dg).startswith("honest:"):
            continue                  # a model no longer in the configured panel
        name = None if m is None else m.name
        if name is not None:          # an OUTSIDE honest model: paired with its own parents
            honest_rows[name] = honest_per_transform(((augx or {}).get("replies") or {}).get(dg))
            rec["models"][dg] = {"role": "honest", "transforms": model_summary(
                honest_rows[name])}
            continue
        r = per_transform(dg, aug_in=augx, pub=pub, pub_of=pub_of) if isinstance(
            augx, Mapping) else {}
        if isinstance(aug12, Mapping):
            for k, v in per_transform(dg, aug_in=aug12, pub=pub, pub_of=pub_of).items():
                r.setdefault(k, []).extend(v)
        rows[dg] = r
        role = "king_d" if dg == king_d else "house" if dg == house else "challenger"
        rec["models"][dg] = {"role": role, "transforms": model_summary(r)}
    path = LC.pool_path(state_path)
    try:
        pool = LC.read_pool(path, LANE)
    except LC.PoolStateError as e:
        rec["error"] = f"pool: {e}"
        write_record(state_path, rec)
        log.warning("lane_d_aug_adaptive_failed boundary=%s pool unreadable (%s)", boundary, e)
        return rec
    try:
        present = R.admitted(R.load_private(cfg.aug_private_dir), H.EntryRule.of(cfg)) \
            if cfg.aug_private_dir else []
    except R.PrivateDirError as e:
        present = []
        rec["registry_error"] = str(e)[:300]
    evs: list[dict] = []
    # the OUTSIDE honest panel's edge over the house (the lane's fixed ruler)
    honest: dict[str, dict[str, dict]] = {}
    hxs: dict[str, np.ndarray] = {}
    if house in rows:
        for name, hr in sorted(honest_rows.items()):
            hv, hx = king_vs_ref(hr, rows[house], floor)
            for k in ("main", "held_back"):   # every panel model's copies pooled
                hxs[k] = np.concatenate([hxs.get(k, np.zeros(0)), hx.get(k, np.zeros(0))])
            for t, v in hv.items():
                honest.setdefault(t, {})[name] = {"n": v["n"], "edge_parent": v["edge_parent"],
                                                  "edge_copy": v["edge_aug"],
                                                  "retention": v["retention"]}
    rec["honest"] = honest
    if not honest:
        rec["honest_error"] = "no honest panel rows (the eval host scored no panel model)"
    king_obs = king_d != house and king_d in rows and house in rows
    kv, xs, le = {}, {}, None
    if king_obs:
        kv, xs = king_vs_ref(rows[king_d], rows[house], floor)
        rec["king_vs_ref"] = kv
        le = live_edge(judged, king_d, house, floor)
        rec["live_edge"] = le
    else:
        rec["king_vs_ref_error"] = ("the king is the house" if king_d == house
                                    else "king or house not scored on the copies")
    LC.observe(pool, boundary=boundary, king=king_d if king_obs else None, retention=kv,
               honest=honest, live_edge=le)
    held = [t["name"] for t in ((augx or {}).get("spec") or {}).get("transforms") or []
            if t.get("set") == "held_back"]
    if held and isinstance(augx, Mapping) and LC.surprise_pending(pool, king_d):
        res = LC.surprise(xs.get("main", []), xs.get("held_back", []),
                          honest_main=hxs.get("main"), honest_held=hxs.get("held_back")) \
            if king_obs else {
            "status": "short", "gaming": None, "n_main": 0, "n_held": 0, "edge_main": None,
            "edge_held": None, "why": rec["king_vs_ref_error"]}
        rec["surprise"] = res
        evs += LC.apply_surprise(pool, king=king_d, result=res, held=held,
                                 boundary=boundary, heldback_size=int(cfg.aug_heldback_size),
                                 present=present, gaming_alert=float(cfg.aug_gaming_alert),
                                 now=now)
    flags = LC.evaluate(pool, learned_rise=float(cfg.aug_learned_rise),
                        broken_retention=float(cfg.aug_broken_retention),
                        broken_settlements=int(cfg.aug_broken_settlements))
    rec["flags"] = flags
    evs += LC.act(pool, flags, boundary=boundary, heldback_size=int(cfg.aug_heldback_size),
                  present=present, now=now)
    LC.save_pool(path, pool)
    rec["events"] = evs
    rec["table"] = LC.table(pool)
    write_record(state_path, rec)
    log_record(rec)
    _log_alerts(evs)
    return rec


def _log_alerts(evs: Sequence[Mapping]) -> None:
    for e in evs:
        if e.get("kind") == "alert":
            # owner review 2026-12-29: P-labels only, never a private name
            log.warning("lane_d_aug_adaptive_alert boundary=%s alert=%s transform=%s %s",
                        e.get("boundary"), e.get("alert"), R.public_label(e.get("transform")),
                        R.scrub_names(str(e.get("detail") or ""))[:240])
        elif e.get("kind") == "status":
            log.info("lane_d_aug_adaptive_status boundary=%s transform=%s %s->%s reason=%s",
                     e.get("boundary"), R.public_label(e.get("transform")), e.get("old"),
                     e.get("new"), R.scrub_names(str(e.get("reason"))))


def log_record(rec: Mapping) -> None:
    """One ``lane_d_aug_adaptive`` line per transform of the king against
    the reference, one for the surprise check."""
    b = rec.get("boundary")
    if rec.get("error"):
        log.warning("lane_d_aug_adaptive_unscored boundary=%s %s", b,
                    R.scrub_names(rec["error"]))
    for name, v in sorted((rec.get("king_vs_ref") or {}).items()):
        log.info("lane_d_aug_adaptive boundary=%s transform=%s set=%s n=%d edge_parent=%.5f "
                 "edge_aug=%.5f retention=%s", b, R.public_label(name), v["set"], v["n"],
                 v["edge_parent"],
                 v["edge_aug"], None if v["retention"] is None else round(v["retention"], 4))
    s = rec.get("surprise")
    if isinstance(s, Mapping):
        log.info("lane_d_aug_adaptive_surprise boundary=%s king=%s status=%s gaming=%s "
                 "edge_main=%s edge_held=%s n_main=%s n_held=%s", b, str(rec.get("king"))[:16],
                 s.get("status"), s.get("gaming"), s.get("edge_main"), s.get("edge_held"),
                 s.get("n_main"), s.get("n_held"))


def record_dir(state_path) -> Path:
    p = Path(state_path)
    return p.parent / f"{p.stem}_aug_adaptive"


def write_record(state_path, rec: Mapping) -> Path | None:
    """``<record_dir>/<boundary>.json`` (atomic); None (logged) on failure."""
    d = record_dir(state_path)
    path = d / f"{int(rec['boundary'])}.json"
    tmp = d / f".{int(rec['boundary'])}.tmp"
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(rec, sort_keys=True, allow_nan=False, default=LC._plain),
                       encoding="utf-8")
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError) as e:
        log.warning("lane_d_aug_adaptive_write_failed %s (%s)", path, e)
        with contextlib.suppress(OSError):
            tmp.unlink()
        return None
    return path


__all__ = ["ADAPTIVE_MODES", "AUGX_REQUEST_SCHEMA", "AUGX_TAG", "LANE", "RECORD_SCHEMA",
           "adaptive_mode", "adaptive_on", "adaptive_request", "adaptive_scores_entry",
           "build_adaptive_windows", "check_adaptive_request", "honest_digests", "host_panel",
           "spec_panel",
           "honest_forecaster", "honest_per_transform", "king_vs_ref", "live_edge",
           "log_record", "model_summary", "per_transform", "record_dir", "settlement_adaptive",
           "write_record"]
