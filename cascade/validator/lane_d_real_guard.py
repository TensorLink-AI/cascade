"""Lane D's real-data guard (owner 2026-12-31, G1 "self-consistency against
Timestral"; the rule: :mod:`cascade.shared.disguise_real_guard`).
``[lane_d] disguise_real_guard``, default ``off``; SHADOW ONLY in lane D: the
frozen 09f19baa checker re-derives every cleared verdict from signed data, so
the config refuses ``enforce``.

The settlement's spec asks ``real_guard_k`` (:func:`with_real_guard`): the
eval host adds the first ``disguise_real_guard_k`` parents of its copies in
parent-rank order AS THEY ARE (:func:`real_guard_windows`, ``aug|<parent>|
raw``; :func:`with_raw_parents`, never cached with the copies) and only the
reference (Timestral) is asked to score them (every model's call names its
copy groups, ``score_groups``); a model's own score on a raw parent is its
real public score (not finite: its loss, ``-log 2``). Each judged model and
KING_D is measured against itself (:func:`real_guard_records`), written to
the record beside the state and logged (``ld_real_guard``); KING_D's numbers
are calibration for tau only. Nothing signed changes; the retro's pinned
spec never carries it.

Its own module (CI e2e box budget): imported only when the guard is on, so
``off`` adds nothing to the box's settlement step.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence

from ..shared import disguise_real_guard as D
from .lane_d_aug import parent_rank
from .lane_d_disguise import _finite, arrays, copy_id, disguise_on, floor_digest, reply_table

log = logging.getLogger("cascade.validator.lane_d_disguise")

REAL_GUARD_KEY = "real_guard_k"       # the spec's raw-parent count (owner 2026-12-31)


def real_guard_on(cfg) -> bool:
    """The real-data guard runs (``disguise_real_guard = "shadow"`` with the
    disguise on; lane D has no ``enforce``)."""
    return disguise_on(cfg) and D.real_guard_mode(cfg) != "off"


def with_real_guard(spec: dict | None, cfg) -> dict | None:
    """The SETTLEMENT's spec with the real-data guard's raw parents asked
    (``real_guard_k``; owner 2026-12-31). Off: ``spec`` itself, unchanged
    (the same copies key, the same request). Never the retro's pinned spec."""
    if spec is None or not real_guard_on(cfg):
        return spec
    return {**spec, REAL_GUARD_KEY: int(cfg.disguise_real_guard_k)}


def real_guard_windows(parents: Sequence[Mapping], copies: Sequence[Mapping], *,
                       block_hash: str, k: int) -> list[dict]:
    """The eval host's raw parent windows of the real-data guard (owner
    2026-12-31): the first ``k`` parents of ``copies`` in
    :func:`~.lane_d_aug.parent_rank` order (the order the verdict's copies
    are kept in), each the kept public window ITSELF (its whole history and
    target, so its score is exactly its public half's), id
    ``aug|<parent>|raw``, group :data:`~cascade.shared.disguise.REAL_GROUP`.
    Only Timestral is asked to forecast them; every model's own score on a
    raw parent is its public half's."""
    have = {str(c["parent"]) for c in copies}
    ranked = sorted((p for p in parents if str(p["window_id"]) in have),
                    key=lambda p: (parent_rank(block_hash, str(p["window_id"])),
                                   str(p["window_id"])))
    out = []
    for p in ranked[:max(0, int(k))]:
        pid = str(p["window_id"])
        out.append({"window_id": copy_id(pid, D.REAL_GROUP), "parent": pid,
                    "source": str(p["source"]), "family": str(p["family"]),
                    "freq": str(p.get("freq") or ""),
                    "seasonal_period": int(p["seasonal_period"]), "aug_family": D.REAL_GROUP,
                    "history": p["history"], "target": p["target"]})
    return out


def with_raw_parents(wins: list, spec: Mapping, groups, parents_of, block_hash) -> list:
    """The eval host (owner 2026-12-31, ``real_guard_k`` on a disguise spec):
    the copies plus the first ``k`` of their parents AS THEY ARE
    (:func:`real_guard_windows`), for a call that asks the raw group (the
    reference's: every model's call names its copy groups). Never cached with
    the copies. Shadow only: a failure leaves the raw parents out (logged),
    never the reply."""
    rk = spec.get(REAL_GUARD_KEY)
    if not rk or (groups is not None and D.REAL_GROUP not in {str(g) for g in groups}):
        return wins
    try:
        raw = real_guard_windows(parents_of(), wins, block_hash=str(block_hash), k=int(rk))
    except Exception as e:  # noqa: BLE001 — shadow: the copies' reply is never lost
        log.warning("lane_d_real_guard_raw_failed %s: %s", type(e).__name__, str(e)[:200])
        return wins
    return sorted([*wins, *raw], key=lambda w: w["window_id"])


# ── the real-data guard (owner 2026-12-31; shadow only in lane D) ───────────


def _public_rows(public_scores: Mapping | None, dg: str) -> dict[str, tuple]:
    """``{window id: (crps, mase)}`` of ``dg``'s REAL public scores (the eval
    host's public half reply): every row it holds, NaN where the model's own
    score is not finite (its loss in the guard); a window without a row is
    absent (the eval host's)."""
    per = (((public_scores or {}).get("scores") or {}).get(dg)) or {}
    out: dict[str, tuple] = {}
    for _src, rows in (per.items() if isinstance(per, Mapping) else ()):
        for r in rows or []:
            if isinstance(r, Mapping) and "window_id" in r:
                ok = _finite(r.get("crps"), r.get("mase"))
                out[str(r["window_id"])] = ((float(r["crps"]), float(r["mase"])) if ok
                                            else (float("nan"), float("nan")))
    return out


def real_guard_records(*, judged: Mapping, dpub: Mapping, dis_in: Mapping | None,
                       public_scores: Mapping | None, cfg, king_d: str, block_hash,
                       boundary: int) -> dict:
    """The real-data guard (owner 2026-12-31; :mod:`cascade.shared.disguise`
    THE REAL-DATA GUARD) of every judged model and KING_D, record only: on
    the verdict's (seed 0) copies and their raw parents the eval host scored
    Timestral on (:func:`real_guard_windows`), the first
    ``disguise_real_guard_k`` in parent-rank order, each model against
    ITSELF with Timestral as the yardstick. A model's own score on a raw
    parent is its real public score (not finite: its loss, ``-log 2``).
    Never changes a verdict; KING_D's numbers (``king``) are calibration for
    tau only."""
    mode = D.real_guard_mode(cfg)
    k, tau = int(cfg.disguise_real_guard_k), float(cfg.disguise_real_guard_tau)
    ref = floor_digest(cfg)
    head = {"schema": D.REAL_GUARD_SCHEMA, "mode": mode, "k": k, "tau": tau,
            "alpha": D.REAL_GUARD_ALPHA, "reference": ref}
    copies = list(dpub.get("_copies") or ())
    rt = reply_table(dis_in, ref) if ref else None
    r_cp = arrays(dis_in, ref, copies, allow_nan=True) if ref and copies else None
    if rt is None or not isinstance(r_cp, tuple):
        return {**head, "status": "reference_unscored",
                "error": ((dis_in or {}).get("errors") or {}).get(ref)}
    raw: dict[str, tuple] = {}
    for cid, r in rt.items():
        par = str(r.get("parent"))
        if r.get("aug_family") == D.REAL_GROUP and cid == copy_id(par, D.REAL_GROUP) \
                and _finite(r.get("crps"), r.get("mase")) \
                and bool(D.reference_ok([float(r["crps"])], [float(r["mase"])])[0]):
            raw[par] = (float(r["crps"]), float(r["mase"]))
    if not raw:
        # an eval host without the guard ignores real_guard_k
        return {**head, "status": "no_raw_parents"}
    clusters = {str(c["parent"]): f"{c['source']}|{c['family']}" for c in copies}
    order = sorted(set(clusters) & set(raw),
                   key=lambda p: (parent_rank(str(block_hash), p), p))
    models = []
    for c in judged.get("cohorts") or []:
        models += [str(m) for m in c["members"]]
    models = sorted(set(models) | {str(king_d)})
    out: dict[str, dict] = {}
    for dg in models:
        m_cp = arrays(dis_in, dg, copies, allow_nan=True)
        if not isinstance(m_cp, tuple):
            out[dg] = {"status": "unscored", "would_block": False}
            continue
        e_cp = D.real_edge(m_cp[0], m_cp[1], r_cp[0], r_cp[1])
        copy_e: dict[str, list] = {}
        for i, c in enumerate(copies):
            copy_e.setdefault(str(c["parent"]), []).append(float(e_cp[i]))
        mine = _public_rows(public_scores, dg)
        raw_e = {}
        for p in order:
            if p in mine:
                # audit of #1166: the model's own non-finite score on a raw
                # parent is its loss (-log 2); only a missing row (the eval
                # host) or an unusable reference drops the parent
                e = float(D.real_edge([mine[p][0]], [mine[p][1]], [raw[p][0]],
                                      [raw[p][1]])[0])
                raw_e[p] = e if math.isfinite(e) else -D.X_CLIP
        rec = D.real_guard(copy_e, raw_e, clusters, order, k=k, tau=tau, mode=mode,
                           B=int(cfg.bootstrap_B),
                           seed=f"lane-d-real-guard/1:{int(boundary)}:{dg}")
        rec["king"] = dg == str(king_d)
        out[dg] = rec
    return {**head, "status": "judged", "parents": len(order), "models": out}


def record_into(rec: dict, **kw) -> None:
    """``rec["real_guard"]`` (:func:`real_guard_records`; never raises)."""
    from .lane_d_disguise import _plain

    try:
        rec["real_guard"] = _plain(real_guard_records(**kw))
    except Exception as e:  # noqa: BLE001 — record only, never a settlement fault
        rec["real_guard"] = {"schema": D.REAL_GUARD_SCHEMA,
                             "mode": D.real_guard_mode(kw.get("cfg")), "status": "error",
                             "error": f"{type(e).__name__}: {e}"[:300]}


def log_lines(rec: Mapping) -> None:
    """One ``ld_real_guard`` line per recorded model (KING_D flagged)."""
    b, g = rec.get("boundary"), rec.get("real_guard") or {}
    if g.get("status") != "judged":
        log.warning("ld_real_guard mode=%s boundary=%s status=%s %s", g.get("mode"), b,
                    g.get("status"), g.get("error") or "")
    for dg, v in sorted((g.get("models") or {}).items()):
        log.info("ld_real_guard boundary=%s digest=%s king=%s %s", b, dg[:16],
                 bool(v.get("king")), D.real_guard_line({"mode": g.get("mode"), **v}))


__all__ = ["REAL_GUARD_KEY", "log_lines", "real_guard_on", "real_guard_records",
           "real_guard_windows", "record_into", "with_raw_parents", "with_real_guard"]
