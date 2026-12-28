"""Lane D augmentation guard: the statistic, the shadow record and the
enforce fold (owner 2026-12-26, "add the augment test to lane D as well";
the aug windows are :mod:`.lane_d_aug`'s). Box side, numpy only, a few
thousand floats per model: nothing of a pool, a window or a checkpoint.

Per judged member against its verdict's bar (KING_D), on the verdict's own
per-window statistic ``x = clamped_log_ratios`` (the bar's and the member's
``(crps, mase)``, ``window_ratio_floor``):

* ``x_live``: the cohort's live windows (the signed ``rows``);
* ``x_pub``: the kept public windows (the eval host's public scores);
* ``x_aug``: the aug copies both models scored (the ``aug`` replies).

The guarded combined statistic replaces the public half's mean by the PUBLIC
CREDIT ``min(mean x_pub, mean x_aug / aug_credit_div)`` (0.85): a model keeps
its public edge only as far as its edge on the disguised copies supports it
(an honest model keeps ~0.93 of it on the evidence, a memoriser ~0)::

    L_aug = (1 - w) mean x_live + w min(mean x_pub, mean x_aug / div)

Its LCB is ONE joint cluster bootstrap: the verdict's own draw (the same seed
and generator calls as :func:`~cascade.eval.bootstrap.parts_maxt_lcbs`: the
live part's clusters, then the public part's ``source|family`` clusters) with
each aug copy resampled with its parent's public cluster, studentised on the
gain scale ``1 - exp(-L)`` as the verdict is. A dedicated bootstrap on
purpose: ``stats.parts_linear_lcb`` silently drops parts of weight <= 0, and
the ``min`` is not a weighted sum. With ``div`` and the aug part left out the
same code gives the verdict's LCB exactly for a one-member cohort
(``lcb_check``; the record carries both so a reader can see the replication).

A member WOULD CLEAR under the guard iff ``lcb_aug >= crown bar`` and the live
gain and the public credit's gain are both positive; the guard WOULD HOLD a
member the verdict cleared but that fails this. Fewer than ``aug_min_windows``
aug copies both models scored is ``aug_short`` (no judgement).

Modes (``[lane_d] aug_guard_mode``, main validator only):

* ``shadow``: the record is logged (``lane_d_aug_guard``, ``lane_d_aug_retention``)
  and written beside the state (``<state stem>_aug_guard/<boundary>.json``).
  Nothing signed, ordered or persisted in state changes: no report key, no
  receipt field, no verdict, no gate value (tested bit for bit);
* ``enforce``: as shadow, and a fresh clear the guard would hold has its gate
  ``king_d`` LCBs folded to ``min(LCB, margin - tau_public - 1e-9)``
  (``margin`` = the most negative of ``lcb_aug - bar``, the live gain and the
  credit gain), so the released gate rule blocks it (``gate_regression``), as
  the eval pool guard folds (:func:`~.lane_d_guard.merge_into_gate`). A fresh
  clear the guard could not judge is ``bench_hold``. A held clear re-gated
  without a duel has no public or aug scores and is NOT folded (to settle
  before enforce is armed). Thresholds are PROVISIONAL until the SOTA TSFM
  retention numbers land.

Retention (calibration; every model with aug scores: challengers, KING_D,
the house): per transform family (``all``, ``mix_live``, ``tirex``,
``spikes``) the model's mean CRPS and geomean score on the parents and on
their copies, ``retention_crps = crps_parent / crps_aug`` (the evidence's
CRPS retention), and for every model but KING_D its edge over KING_D on the
parents and on the copies (``edge_retention = mean x_aug / mean x_parent``).
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from ..eval.bootstrap import _seed_to_int, clamped_log_ratios, cluster_codes, log_gain
from .lane_d_aug import AUG_TAG, FAMILIES, aug_mode

log = logging.getLogger("cascade.validator.lane_d_aug_guard")

RECORD_SCHEMA = "lane-d-aug-guard/1"
_CHUNK_ROWS = 512


# ── the joint bootstrap ──────────────────────────────────────────────────────


def _bag_means(idx: np.ndarray, codes: np.ndarray, x: np.ndarray, g: int,
               empty: float | None = None) -> np.ndarray:
    """``(B,)`` resampled means of ``x`` (cluster ``codes``) under the cluster
    draw ``idx`` (``(B, g)``). ``empty``: the value of a bag with no window
    (``None``: divide by at least 1, as :func:`parts_maxt_lcbs` does)."""
    cnt = np.bincount(codes, minlength=g).astype(np.float64)
    s = np.bincount(codes, weights=x, minlength=g)
    out = np.empty(idx.shape[0])
    for a in range(0, idx.shape[0], _CHUNK_ROWS):
        part = idx[a:a + _CHUNK_ROWS]
        n = cnt[part].sum(axis=1)
        tot = s[part].sum(axis=1)
        if empty is None:
            out[a:a + _CHUNK_ROWS] = tot / np.maximum(n, 1.0)
        else:
            out[a:a + _CHUNK_ROWS] = np.where(n > 0, tot / np.where(n > 0, n, 1.0), empty)
    return out


def _lcb(T: np.ndarray, t: float, alpha: float) -> float:
    """The verdict's studentised one-member LCB on the gain scale."""
    rel = -np.expm1(-T)
    tg = float(-math.expm1(-t))
    se = float(np.std(rel, ddof=1))
    se = 1e-12 if se < 1e-12 else se
    crit = float(np.quantile((tg - rel) / se, 1.0 - alpha))
    return float(tg - crit * se)


def joint_lcbs(x_live, cl_live: Sequence, x_pub, cl_pub: Sequence, x_aug, cl_aug: Sequence,
               *, w: float, div: float, alpha: float, B: int, seed) -> dict:
    """``{"lcb_check", "lcb_aug", "t_check", "t_aug"}`` (module docstring).
    The cluster draws are the verdict's: one generator seeded by ``seed``,
    the live part's ``(B, g_live)`` draw first (when ``w < 1``), then the
    public part's ``(B, g_pub)``; the aug copies reuse the public draw with
    their parents' clusters."""
    xl = np.asarray(x_live, dtype=np.float64)
    xp = np.asarray(x_pub, dtype=np.float64)
    xa = np.asarray(x_aug, dtype=np.float64)
    if not 0.0 < float(w) < 1.0 or xp.size == 0 or xa.size == 0:
        raise ValueError("the aug guard needs 0 < public_weight < 1, public and aug windows")
    rng = np.random.default_rng(_seed_to_int(seed))
    T_live = np.zeros(int(B))
    t_live = 0.0
    if xl.size:
        codes = cluster_codes(list(cl_live), xl.size)
        g = int(codes.max()) + 1
        idx = rng.integers(0, g, size=(int(B), g))
        T_live = _bag_means(idx, codes, xl, g)
        t_live = float(xl.sum() / xl.size)
        del idx
    # the public clusters coded as parts_maxt_lcbs codes them; the aug copies
    # take their parent's code (a cluster no public window has gets a new
    # code past the draw's range: it is never resampled, a bag mean fallback)
    pub_codes = cluster_codes(list(cl_pub), xp.size)
    code_of: dict = {}
    for lab, c in zip(cl_pub, pub_codes, strict=True):
        code_of.setdefault(lab, int(c))
    g = int(pub_codes.max()) + 1
    a_codes = np.asarray([code_of.get(lab, g) for lab in cl_aug], dtype=np.int64)
    idx = rng.integers(0, g, size=(int(B), g))
    M_pub = _bag_means(idx, pub_codes, xp, g)
    m_pub = float(xp.sum() / xp.size)
    m_aug = float(xa.mean())
    in_draw = a_codes < g
    M_aug = (_bag_means(idx, a_codes[in_draw], xa[in_draw], g, empty=m_aug)
             if in_draw.any() else np.full(int(B), m_aug))
    del idx
    wl, wp, d = 1.0 - float(w), float(w), float(div)
    T_check = wl * T_live + wp * M_pub
    t_check = wl * t_live + wp * m_pub
    T_aug = wl * T_live + wp * np.minimum(M_pub, M_aug / d)
    t_aug = wl * t_live + wp * min(m_pub, m_aug / d)
    return {"lcb_check": _lcb(T_check, t_check, float(alpha)),
            "lcb_aug": _lcb(T_aug, t_aug, float(alpha)),
            "t_check": float(t_check), "t_aug": float(t_aug),
            "mean_live": float(t_live), "mean_pub": m_pub, "mean_aug": m_aug}


# ── the inputs, from the settlement's own records ────────────────────────────


def aug_table(aug_in: Mapping | None, dg: str) -> dict[str, dict]:
    """``{aug window id: row}`` of ``dg``'s aug reply (empty when none)."""
    rep = ((aug_in or {}).get("replies") or {}).get(dg)
    if not isinstance(rep, Mapping):
        return {}
    return {str(r["window_id"]): r for r in rep.get("rows") or []
            if isinstance(r, Mapping) and "window_id" in r}


def _ok(c, m) -> bool:
    try:
        c, m = float(c), float(m)
    except (TypeError, ValueError):
        return False
    return math.isfinite(c) and math.isfinite(m) and c >= 0.0 and m >= 0.0


def aug_pairs(bar: Mapping[str, dict], mem: Mapping[str, dict]) -> list[str]:
    """The aug window ids both models scored (sorted)."""
    return sorted(k for k in bar if k in mem and _ok(bar[k].get("crps"), bar[k].get("mase"))
                  and _ok(mem[k].get("crps"), mem[k].get("mase")))


def _xs(bar_c, bar_m, mem_c, mem_m, floor: float) -> np.ndarray:
    return clamped_log_ratios(np.asarray(bar_c, dtype=np.float64),
                              np.asarray(bar_m, dtype=np.float64),
                              np.asarray(mem_c, dtype=np.float64),
                              np.asarray(mem_m, dtype=np.float64), floor=floor)


def live_rows(rows: Sequence[Mapping]) -> dict[tuple[int, str], list[Mapping]]:
    """The signed rows grouped by ``(cohort, digest)``, window order kept."""
    out: dict[tuple[int, str], list[Mapping]] = {}
    for r in rows:
        out.setdefault((int(r["cohort"]), str(r["digest"])), []).append(r)
    return out


# ── the per-member record ────────────────────────────────────────────────────


def member_record(*, verdict: Mapping, by_cohort: Mapping, windows_out: Mapping, pub: Mapping,
                  pub_of: Callable, aug_in: Mapping, cfg, crown_bar: float, seed: str) -> dict:
    """One judged member's guard record against its verdict's bar."""
    dg, kd = str(verdict["digest"]), str(verdict["king_digest"])
    ci = int(verdict["cohort"])
    floor = float(cfg.window_ratio_floor)
    base = {"king_digest": kd, "cohort": ci, "cleared": bool(verdict.get("cleared")),
            "verdict_lcb": float(verdict["lcb"]), "crown_bar": float(crown_bar)}
    kr, mr = by_cohort.get((ci, kd)) or [], by_cohort.get((ci, dg)) or []
    if [r["window_id"] for r in kr] != [r["window_id"] for r in mr]:
        return {**base, "status": "live_mismatch"}
    xl = _xs([r["crps"] for r in kr], [r["mase"] for r in kr], [r["crps"] for r in mr],
             [r["mase"] for r in mr], floor) if kr else np.zeros(0)
    cl_live = [str((windows_out.get(r["window_id"]) or {}).get("source") or "live") for r in kr]
    return {**base, **judge_pair(kd=kd, dg=dg, xl=xl, cl_live=cl_live, pub=pub, pub_of=pub_of,
                                 aug_in=aug_in, cfg=cfg, crown_bar=crown_bar, seed=seed,
                                 cleared=base["cleared"])}


def judge_pair(*, kd: str, dg: str, xl, cl_live: Sequence, pub: Mapping, pub_of: Callable,
               aug_in: Mapping, cfg, crown_bar: float, seed: str, cleared: bool = False) -> dict:
    """The guard's rule for ``dg`` against the bar ``kd`` given the live
    statistic ``xl`` (its clusters ``cl_live``): ``{"status": "judged",
    "would_clear", ...}`` or a non-judged status (``public_unscored``,
    ``aug_short``). One rule for a judged member (:func:`member_record`) and
    a king's retrospective re-test (owner 2026-12-27, :mod:`.lane_d_retest`)."""
    floor = float(cfg.window_ratio_floor)
    base: dict = {}
    pk, pm = pub_of(kd), pub_of(dg)
    if not isinstance(pk, tuple) or not isinstance(pm, tuple):
        return {**base, "status": "public_unscored"}
    xp = _xs(pk[0], pk[1], pm[0], pm[1], floor)
    cl_pub = [f"{w['source']}|{w['family']}" for w in pub["windows"]]
    ta, tm = aug_table(aug_in, kd), aug_table(aug_in, dg)
    ids = aug_pairs(ta, tm)
    if len(ids) < int(cfg.aug_min_windows):
        return {**base, "status": "aug_short", "n_aug": len(ids)}
    xa = _xs([ta[k]["crps"] for k in ids], [ta[k]["mase"] for k in ids],
             [tm[k]["crps"] for k in ids], [tm[k]["mase"] for k in ids], floor)
    cl_aug = [f"{ta[k]['source']}|{ta[k]['family']}" for k in ids]
    div = float(cfg.aug_credit_div)
    st = joint_lcbs(xl, cl_live, xp, cl_pub, xa, cl_aug, w=float(cfg.public_weight), div=div,
                    alpha=float(cfg.alpha), B=int(cfg.bootstrap_B), seed=seed)
    live_gain = log_gain(st["mean_live"]) if xl.size else None
    credit = min(st["mean_pub"], st["mean_aug"] / div)
    credit_gain = log_gain(credit)
    would = bool(st["lcb_aug"] >= float(crown_bar) and credit_gain > 0.0
                 and (live_gain is None or live_gain > 0.0))
    margins = [st["lcb_aug"] - float(crown_bar), credit_gain]
    if live_gain is not None:
        margins.append(live_gain)
    return {**base, "status": "judged", "n_live": int(xl.size), "n_public": int(xp.size),
            "n_aug": int(xa.size), "lcb_check": st["lcb_check"], "lcb_aug": st["lcb_aug"],
            "gain_check": log_gain(st["t_check"]), "gain_aug": log_gain(st["t_aug"]),
            "live_gain": live_gain, "public_gain": log_gain(st["mean_pub"]),
            "aug_gain": log_gain(st["mean_aug"]), "credit_gain": credit_gain,
            "credit_div": div, "edge_retention": (st["mean_aug"] / st["mean_pub"]
                                                  if st["mean_pub"] != 0.0 else None),
            "would_clear": would,
            "would_hold": bool(cleared and not would),
            "margin": float(min(margins))}


def _family_of(label: str) -> list[str]:
    parts = str(label).split("+")
    return ["all", *[f for f in FAMILIES if f in parts]]


def model_retention(dg: str, *, king: str, pub: Mapping, pub_of: Callable, aug_in: Mapping,
                    floor: float) -> dict:
    """``{family: {...}}`` of one model's retention (module docstring)."""
    rows = aug_table(aug_in, dg)
    mine = pub_of(dg)
    if not rows or not isinstance(mine, tuple):
        return {}
    pos = pub["_pos"]
    kp, krows = pub_of(king), aug_table(aug_in, king)
    acc: dict[str, list[tuple]] = {}
    for k in sorted(rows):
        r = rows[k]
        i = pos.get(str(r.get("parent")))
        if i is None or not _ok(r.get("crps"), r.get("mase")):
            continue
        pc, pm = float(mine[0][i]), float(mine[1][i])
        if not _ok(pc, pm):
            continue
        edge = None
        if dg != king and isinstance(kp, tuple) and k in krows \
                and _ok(krows[k].get("crps"), krows[k].get("mase")) \
                and _ok(kp[0][i], kp[1][i]):
            edge = (float(kp[0][i]), float(kp[1][i]), float(krows[k]["crps"]),
                    float(krows[k]["mase"]))
        for f in _family_of(r.get("aug_family", "")):
            acc.setdefault(f, []).append((pc, pm, float(r["crps"]), float(r["mase"]), edge))
    out = {}
    for f in ("all", *FAMILIES):
        v = acc.get(f)
        if not v:
            continue
        a = np.asarray([x[:4] for x in v], dtype=np.float64)
        geo = 0.5 * (np.log(np.maximum(a[:, [0, 2]], 1e-12)) + np.log(np.maximum(a[:, [1, 3]],
                                                                                    1e-9)))
        rec = {"n": len(v), "crps_parent": float(a[:, 0].mean()),
               "crps_aug": float(a[:, 2].mean()),
               "retention_crps": float(a[:, 0].mean() / a[:, 2].mean())
               if a[:, 2].mean() > 0 else None,
               "retention_geo": float(np.exp(geo[:, 0].mean() - geo[:, 1].mean()))}
        e = [x[4] for x in v if x[4] is not None]
        if e:
            ea = np.asarray(e, dtype=np.float64)
            mask = [x[4] is not None for x in v]
            mine_a = a[mask]
            xo = _xs(ea[:, 0], ea[:, 1], mine_a[:, 0], mine_a[:, 1], floor)
            xa = _xs(ea[:, 2], ea[:, 3], mine_a[:, 2], mine_a[:, 3], floor)
            mo, ma = float(xo.mean()), float(xa.mean())
            rec.update(n_edge=len(e), edge_parent=log_gain(mo), edge_aug=log_gain(ma),
                       edge_retention=(ma / mo) if mo != 0.0 else None)
        out[f] = rec
    return out


# ── the settlement's record, its log and the enforce fold ───────────────────


def guard_record(*, cfg, boundary: int, block_hash, judged: Mapping, pub: Mapping | None,
                 pub_of: Callable, aug_in: Mapping | None, crown_bar: float,
                 king_d: str, house: str) -> dict | None:
    """The settlement's guard record (plain JSON), or ``None`` when the guard
    is off. Never raises for a missing input: it is recorded."""
    mode = aug_mode(cfg)
    if mode == "off":
        return None
    rec = {"schema": RECORD_SCHEMA, "tag": AUG_TAG, "mode": mode, "boundary": int(boundary),
           "block_hash": None if block_hash is None else str(block_hash),
           "crown_bar": float(crown_bar), "credit_div": float(cfg.aug_credit_div),
           "min_windows": int(cfg.aug_min_windows), "members": {}, "models": {}}
    if pub is None or not isinstance(aug_in, Mapping):
        rec["error"] = "no public half" if pub is None else "no aug scores (none asked)"
        return rec
    rec["spec"] = aug_in.get("spec")
    rec["errors"] = dict(aug_in.get("errors") or {})
    rec["eval_host"] = {dg: {"windows": r.get("windows"), "seconds": r.get("seconds"),
                             "info": r.get("info")}
                        for dg, r in sorted((aug_in.get("replies") or {}).items())}
    by_cohort = live_rows(judged.get("rows") or [])
    for v in judged.get("verdicts") or []:
        dg = str(v["digest"])
        try:
            rec["members"][dg] = member_record(
                verdict=v, by_cohort=by_cohort, windows_out=judged.get("windows_out") or {},
                pub=pub, pub_of=pub_of, aug_in=aug_in, cfg=cfg, crown_bar=crown_bar,
                seed=str(judged["seed"]))
        except Exception as e:  # noqa: BLE001 — recorded, never raised
            rec["members"][dg] = {"status": "error", "error": f"{type(e).__name__}: {e}"[:300]}
    roles = {}
    for dg in sorted(aug_in.get("replies") or {}):
        roles[dg] = ("king_d" if dg == king_d else "house" if dg == house else "challenger")
    for dg, role in roles.items():
        try:
            fam = model_retention(dg, king=king_d, pub=pub, pub_of=pub_of, aug_in=aug_in,
                                  floor=float(cfg.window_ratio_floor))
        except Exception as e:  # noqa: BLE001 — recorded, never raised
            fam = {"error": f"{type(e).__name__}: {e}"[:300]}
        rec["models"][dg] = {"role": role, "families": fam}
    return rec


def log_record(rec: Mapping) -> None:
    """One ``lane_d_aug_guard`` line per judged member and one
    ``lane_d_aug_retention`` line per model and family."""
    b, mode = rec.get("boundary"), rec.get("mode")
    if rec.get("error"):
        log.warning("lane_d_aug_guard mode=%s boundary=%s error=%s", mode, b, rec["error"])
    for dg, m in sorted((rec.get("members") or {}).items()):
        if m.get("status") != "judged":
            log.warning("lane_d_aug_guard mode=%s boundary=%s digest=%s status=%s n_aug=%s %s",
                        mode, b, dg[:16], m.get("status"), m.get("n_aug"),
                        m.get("error") or "")
            continue
        log.info("lane_d_aug_guard mode=%s boundary=%s digest=%s cleared=%s would_clear=%s "
                 "would_hold=%s verdict_lcb=%.5f lcb_check=%.5f lcb_aug=%.5f bar=%.4f "
                 "public_gain=%.5f aug_gain=%.5f credit_gain=%.5f edge_retention=%s n_aug=%d",
                 mode, b, dg[:16], m["cleared"], m["would_clear"], m["would_hold"],
                 m["verdict_lcb"], m["lcb_check"], m["lcb_aug"], m["crown_bar"],
                 m["public_gain"], m["aug_gain"], m["credit_gain"],
                 None if m["edge_retention"] is None else round(m["edge_retention"], 4),
                 m["n_aug"])
    for dg, m in sorted((rec.get("models") or {}).items()):
        for fam, r in sorted((m.get("families") or {}).items()):
            if not isinstance(r, Mapping):
                continue
            log.info("lane_d_aug_retention boundary=%s digest=%s role=%s family=%s n=%s "
                     "crps_parent=%.5f crps_aug=%.5f retention_crps=%s edge_parent=%s "
                     "edge_aug=%s edge_retention=%s", b, dg[:16], m.get("role"), fam, r["n"],
                     r["crps_parent"], r["crps_aug"], _r(r.get("retention_crps")),
                     _r(r.get("edge_parent")), _r(r.get("edge_aug")),
                     _r(r.get("edge_retention")))


def _r(v):
    return None if v is None else round(float(v), 4)


def record_dir(state_path) -> Path:
    """``<state dir>/<state stem>_aug_guard/`` (beside the bench rows)."""
    p = Path(state_path)
    return p.parent / f"{p.stem}_aug_guard"


def write_record(state_path, rec: Mapping) -> Path | None:
    """The record as ``<record_dir>/<boundary>.json`` (atomic); ``None``
    (logged) when it cannot be written: a shadow record never fails a
    settlement."""
    d = record_dir(state_path)
    path = d / f"{int(rec['boundary'])}.json"
    tmp = d / f".{int(rec['boundary'])}.tmp"
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(rec, sort_keys=True, allow_nan=False, default=_plain),
                       encoding="utf-8")
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError) as e:
        log.warning("lane_d_aug_guard_write_failed %s (%s)", path, e)
        with contextlib.suppress(OSError):
            tmp.unlink()
        return None
    return path


def _plain(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"{type(o).__name__} is not JSON")


def enforce_folds(rec: Mapping | None, candidates: Sequence[Mapping], tau: float
                  ) -> dict[str, dict | None] | None:
    """``{digest: {"folded": {crps, mase}} | {} | None}`` for the gate under
    ``enforce`` (``None`` in any other mode): a fresh clear the guard would
    hold gets its fold (below ``-tau``), one it passes ``{}`` (nothing
    folded), one it could not judge ``None`` (``bench_hold``). Held clears
    are left out (not folded; module docstring)."""
    if rec is None or rec.get("mode") != "enforce":
        return None
    out: dict[str, dict | None] = {}
    for c in candidates:
        if c.get("held"):
            continue
        m = (rec.get("members") or {}).get(str(c["digest"]))
        if not isinstance(m, Mapping) or m.get("status") != "judged":
            out[str(c["digest"])] = None
        elif m.get("would_clear"):
            out[str(c["digest"])] = {}
        else:
            v = float(m["margin"]) - float(tau) - 1e-9
            out[str(c["digest"])] = {"folded": {"crps": v, "mase": v}}
    return out


def settlement_folds(*, cfg, boundary: int, block_hash, judged: Mapping, pub: Mapping | None,
                     pub_of: Callable, public_scores: Mapping | None, crown_bar: float,
                     king_d: str, house: str, candidates: Sequence[Mapping], state_path
                     ) -> dict[str, dict | None] | None:
    """The settlement's guard step (``settle_lane_d`` calls this once, before
    the gate): the record built, logged and written beside the state, and
    the gate's folds under ``enforce`` (:func:`enforce_folds`; ``None`` in
    shadow). It never raises: under shadow a failure is a log line; under
    enforce it holds every fresh clear (fail closed, as the eval pool guard)."""
    if aug_mode(cfg) == "off":
        return None
    try:
        aug_in = public_scores.get("aug") if isinstance(public_scores, Mapping) else None
        rec = guard_record(cfg=cfg, boundary=boundary, block_hash=block_hash, judged=judged,
                           pub=pub, pub_of=pub_of, aug_in=aug_in, crown_bar=crown_bar,
                           king_d=king_d, house=house)
        log_record(rec)
        write_record(state_path, rec)
        return enforce_folds(rec, candidates, float(cfg.tau_public))
    except Exception as e:  # noqa: BLE001 — the guard never fails a settlement
        log.warning("lane_d_aug_guard_failed boundary=%s %s: %s", boundary, type(e).__name__, e)
        if aug_mode(cfg) != "enforce":
            return None
        return {str(c["digest"]): None for c in candidates if not c.get("held")}


__all__ = ["RECORD_SCHEMA", "aug_pairs", "aug_table", "enforce_folds", "guard_record",
           "joint_lcbs", "live_rows", "log_record", "member_record", "model_retention",
           "record_dir", "settlement_folds", "write_record"]
