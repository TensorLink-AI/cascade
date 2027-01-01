"""Crown integrity in lane D (owner 2027-01-01, :mod:`cascade.shared.
crown_integrity`): the per-candidate assessments, the confirmation
statistic, the record-only leave-one-family-out and the coverage record.
Imported on first use only (a settlement with no ``[lane_d.integrity]``
table imports and computes none of it: the box heap budget). Numpy only.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..shared import crown_integrity as CI
from ..shared import disguise as D
from ..shared import disguise_diag as DG
from ..shared import disguise_hidden as HD
from .lane_d_aug import parent_rank
from .lane_d_disguise import (
    _cohort_scores,
    _live,
    _plain,
    _x,
    groups_of,
    log,
    record_dir,
)


def record_coverage(rec: dict, dpub: Mapping, mode: str, boundary) -> None:
    """The settlement's copy coverage into its record (record only)."""
    rec["coverage"] = _plain(dict(dpub["_coverage"]))
    log.info("lane_d_disguise_coverage mode=%s boundary=%s %s", mode, boundary,
             DG.coverage_line(rec["coverage"]))


def record_lofo(rec: dict, judged: Mapping, dpub: Mapping, cfg, mode: str, boundary) -> None:
    """Leave-one-family-out on the verdicts that pass or sit within one point
    of the bar (record only, reduced B)."""
    lofo = lofo_records(judged=judged, dpub=dpub, cfg=cfg,
                        crown_bar=float(cfg.disguise_margin), verdicts=rec["verdicts"])
    if lofo:
        rec["lofo"] = _plain(lofo)
        for dg, x in sorted(lofo.items()):
            if dg.startswith("_"):
                continue
            log.info("lane_d_disguise_lofo mode=%s boundary=%s digest=%s %s", mode,
                     boundary, dg[:16], DG.lofo_line(x))


def spare_parents(pub: Mapping, block_hash: str, rule: Mapping | None) -> list[dict]:
    """Owner 2027-01-01 (#1175 follow-up): the confirmation's parents as the
    box derives them from the SIGNED public half alone (the drawn windows,
    the kept cut and the drops): :func:`cascade.shared.crown_integrity.
    spare_ids` over the draws' windows with the kept cut, at most
    ``rule["n"]``, minus the windows the data rules dropped (only the ones
    the keep rule left out remain). ``[{window_id, source, family, freq,
    band?}]`` in ``window_id`` order; [] without a rule or a draw."""
    if not rule or rule.get("rule") != CI.CONFIRM_PARENTS_RULE:
        return []
    meta = [w for d in pub.get("draws") or () for w in d.get("windows") or ()]
    if not meta:
        return []
    ids = CI.spare_ids(meta, [w["window_id"] for w in pub.get("windows") or ()],
                       block_hash=str(block_hash), n=int(rule.get("n") or 0))
    left = set(pub.get("balanced") or ())
    by = {str(w["window_id"]): w for w in meta}
    out = []
    for i in ids:
        if i not in left:
            continue                          # a data-rule drop: never a parent
        w = by[i]
        out.append({"window_id": i, "source": i.split(":", 1)[0], "family": str(w["family"]),
                    "freq": str(w["freq"]), **({"band": w["band"]} if "band" in w else {})})
    return out


def spare_windows(draws: Sequence[Mapping], kept: Sequence[Mapping], rule: Mapping, *,
                  public_root, block_hash: str | None, max_channels: int,
                  mirror=None) -> list[dict]:
    """Owner 2027-01-01 (#1175 follow-up): the confirmation draw's parents on
    this host: :func:`cascade.shared.crown_integrity.spare_ids` over the
    draws' windows (metadata) and the kept cut ``kept`` (the verdict's
    parents), at most ``rule["n"]``, then ONLY those series read and cut
    (the public cut without the size rule; the data rules drop a window
    that cannot be scored, as the box's signed drops do). Disjoint
    from the kept cut by window and by series."""
    from ..eval.lane_d_forecasts import _cut_public_windows

    if mirror is None and public_root is None:
        raise RuntimeError("no public mirror for the confirmation's spare parents")
    if rule.get("rule") != CI.CONFIRM_PARENTS_RULE:
        raise ValueError(f"confirm_parents rule {rule.get('rule')!r} is not "
                         f"{CI.CONFIRM_PARENTS_RULE!r}")
    meta = [w for d in draws for w in d["windows"]]
    ids = set(CI.spare_ids(meta, [w["window_id"] for w in kept], block_hash=block_hash,
                           n=int(rule["n"])))
    if not ids:
        return []
    sub = [{**d, "windows": [w for w in d["windows"] if w["window_id"] in ids]} for d in draws]
    sub = [d for d in sub if d["windows"]]
    windows, _drops = _cut_public_windows(sub, public_root=public_root, block_hash=block_hash,
                                          max_channels=max_channels, mirror=mirror, keep=None)
    return windows


def confirm_of(tabs, rt, pub, dis_in, block_hash, meta, keep) -> dict | None:
    """:func:`confirm_copies` of a selection whose spec has a confirmation
    seed (None otherwise, or when the verdict's selection failed)."""
    spec = (dis_in or {}).get("spec") or {}
    conf_g = set(HD.confirm_labels(spec.get("hidden")))
    if not conf_g or keep is None:
        return None
    return confirm_copies(tabs, rt, pub, conf_g, block_hash=block_hash,
                          rule=HD.confirm_parents_of(spec),
                          verdict_parents={meta[c]["parent"] for v in keep.values() for c in v})


def confirm_pub(out: dict, conf: Mapping, dis_in, digests, cfg, bars) -> None:
    """``out["_confirm"]``: the confirmation's copies in the verdict's own
    encoded units (box side only; never signed; the verdict's half in
    ``out`` untouched), or ``out["_confirm_why"]``."""
    from .lane_d_disguise import _pub_of, floor_digest
    from .lane_d_public import KEEP_DROP, public_record

    if conf.get("copies"):
        out["_confirm"] = _pub_of(conf["pub"], dis_in, conf["copies"], digests, KEEP_DROP,
                                  public_record, ref=floor_digest(cfg), bars=bars)
    elif conf.get("why"):
        out["_confirm_why"] = str(conf["why"])


def confirm_copies(tabs: Sequence[Mapping], rt: Mapping, pub: Mapping, conf_g, *,
                   block_hash: str, rule: Mapping | None, verdict_parents) -> dict:
    """The confirmation draw's usable copies (owner 2027-01-01, #1175
    follow-up), gathered APART from the verdict's selection: the copies of
    the confirmation groups every digest and the reference answered, on a
    spare parent (:func:`spare_parents`) of the same source and dataset, with
    a finite positive reference score. ``{"copies", "pub"}`` (``pub``: the
    spare parents as a public half for :func:`~.lane_d_disguise._pub_of`) or
    ``{"why"}``: no rule / no spare parent / a confirmation copy on any other
    parent (a host applying another rule: the whole confirmation refused,
    never a verdict change)."""
    from .lane_d_disguise import copy_id

    spare = spare_parents(pub, block_hash, rule)
    if not spare:
        return {"why": "no spare public window for the confirmation (rule "
                       f"{(rule or {}).get('rule')!r})"}
    sp = {w["window_id"]: w for w in spare}
    if set(sp) & {str(p) for p in verdict_parents}:
        return {"why": "a spare parent is a verdict parent"}       # impossible by construction
    ids = set(tabs[0])
    for t in tabs[1:]:
        ids &= set(t)
    ids &= set(rt)
    copies = []
    for cid in sorted(ids):
        r = tabs[0][cid]
        par, fam = str(r.get("parent")), str(r.get("aug_family"))
        if D.group_of(fam) not in conf_g:
            continue
        w = sp.get(par)
        if w is None or cid != copy_id(par, fam):
            return {"why": "a confirmation copy is not on a spare parent (host rule mismatch)"}
        if str(r.get("source")) != w["source"] or str(r.get("family")) != w["family"]:
            continue
        x = rt[cid]
        try:
            ok = math.isfinite(float(x.get("crps"))) and math.isfinite(float(x.get("mase"))) \
                and bool(D.reference_ok([float(x["crps"])], [float(x["mase"])])[0])
        except (TypeError, ValueError):
            ok = False
        if not ok:
            continue
        copies.append({"window_id": cid, "parent": par, "source": w["source"],
                       "family": w["family"], "aug_family": fam, "group": D.group_of(fam),
                       "seed": D.hidden_seed(fam)})
    if not copies:
        return {"why": "no scored confirmation copy on a spare parent"}
    used = sorted({c["parent"] for c in copies})
    wins = [sp[p] for p in used]
    cpub = {"windows": wins, "_pos": {w["window_id"]: i for i, w in enumerate(wins)},
            "draws": pub.get("draws"), "dropped": {}, "cells": None, "keep": None}
    return {"copies": copies, "pub": cpub}


def coverage_of(meta: Mapping, bands: Mapping, by_grp: Mapping, keep: Mapping | None,
              groups: Sequence[str]) -> dict:
    """The coverage record of one selection (record only, never raises)."""
    from ..shared.disguise_diag import coverage

    try:
        def rows(ids):
            return [{"parent": meta[c]["parent"],
                     "cluster": f"{meta[c]['source']}|{meta[c]['family']}",
                     "band": bands.get(c)} for c in ids]

        return coverage({g: rows(by_grp.get(g) or ()) for g in groups},
                        {g: rows((keep or {}).get(g) or ()) for g in groups}, groups,
                        equalised=True)
    except Exception as e:  # noqa: BLE001 — record only
        return {"error": f"{type(e).__name__}"}


def lofo_records(*, judged: Mapping, dpub: Mapping, cfg, crown_bar: float,
                 verdicts: Mapping) -> dict:
    """``{digest: record}`` (owner 2027-01-01, record only,
    :func:`cascade.shared.disguise_diag.lofo`): for every judged member whose
    rule verdict clears or whose LCB is within one point of ``crown_bar``,
    the combined LCB against KING_D with each copy group of the verdict's
    copies (seed 0) left out in turn: :func:`~.lane_d.judge_cohort` (the
    verdict's own max-T statistic over the WHOLE cohort, its live half kept)
    at :data:`~cascade.shared.disguise_diag.DIAG_B` replicates; ``base_lcb``
    the same at every group. Never raises (an error is recorded)."""
    from .lane_d import _public_arrays, judge_cohort

    want = {dg for dg, v in (verdicts or {}).items() if isinstance(v, Mapping)
            and v.get("status") == "judged"
            and DG.near(v.get("lcb"), crown_bar, bool(v.get("would_clear")))}
    if not want:
        return {}
    out: dict[str, dict] = {}
    try:
        dcfg = replace(cfg, bootstrap_B=DG.DIAG_B)
        rows = _cohort_scores(judged)
        wout = judged.get("windows_out") or {}
        copies = list(dpub["_copies"])
        lab = np.asarray([D.group_of(c["aug_family"]) for c in copies], dtype=object)
        groups = sorted(set(lab.tolist()), key=str)
        pcl = np.asarray([f"{w['source']}|{w['family']}" for w in dpub["windows"]], dtype=object)
        psrc = np.asarray([w["source"] for w in dpub["windows"]], dtype=object)
        for c in judged.get("cohorts") or []:
            members = [str(m) for m in c["members"]]
            mine = [m for m in members if m in want]
            if not mine:
                continue
            ci, kd = int(c["index"]), str(c["king_digest"])
            wids = [str(w) for w in c["window_ids"]]
            live = {dg: _live(rows, ci, dg, wids) for dg in [kd, *members]}
            pubs = {dg: _public_arrays(dpub, dg) for dg in [kd, *members]}
            if any(live[d] is None or not isinstance(pubs[d], tuple) for d in live):
                continue
            clusters = [str((wout.get(w) or {}).get("source") or "live") for w in wids]
            seed = f"{judged['seed']}|lofo"

            def lcbs(kept, members=members, live=live, pubs=pubs, kd=kd, clusters=clusters,
                     seed=seed):
                m = np.isin(lab, list(kept))
                pub_in = {"anchor": tuple(np.asarray(a)[m] for a in pubs[kd]),
                          "members": [tuple(np.asarray(a)[m] for a in pubs[d])
                                      for d in members],
                          "clusters": pcl[m].tolist(), "sources": psrc[m].tolist(),
                          "cells": None}
                res = judge_cohort(live[kd], [live[d] for d in members], clusters=clusters,
                                   cfg=dcfg, seed=seed, public=pub_in, bar=crown_bar)
                return {d: (r["lcb"], r["gain"]) for d, r in zip(members, res, strict=True)}

            cache: dict[tuple, dict] = {}

            def at(kept, lcbs=lcbs, cache=cache):
                k = tuple(kept)
                if k not in cache:
                    cache[k] = lcbs(kept)
                return cache[k]

            for d in mine:
                out[d] = DG.lofo(groups, lambda kept, d=d, at=at: at(kept)[d], bar=crown_bar,
                                 base=lambda d=d, at=at: at(groups)[d])
                out[d]["cohort"] = ci
                out[d]["king_digest"] = kd
    except Exception as e:  # noqa: BLE001 — record only
        log.warning("lane_d_disguise_lofo failed: %s", type(e).__name__)
        out["_error"] = {"error": f"{type(e).__name__}: {e}"[:200]}
    return out


def _equalised(copies: Sequence[Mapping], block_hash: str, groups: Sequence[str]
               ) -> list[Mapping]:
    """``copies`` of ``groups`` trimmed to the smallest group (parent rank)."""
    by: dict[str, list] = {}
    for c in copies:
        if c["group"] in groups:
            by.setdefault(c["group"], []).append(c)
    if not by:
        return []
    n = min(len(v) for v in by.values())
    out = []
    for g in sorted(by):
        out += sorted(by[g], key=lambda c: (parent_rank(block_hash, c["parent"]),
                                            c["window_id"]))[:n]
    return sorted(out, key=lambda c: c["window_id"])


def integrity_assessments(*, judged: Mapping, dpub: Mapping, dis_in: Mapping | None, cfg,
                          crown_bar: float, boundary: int, block_hash: str,
                          digests: Sequence[str], real_guard: Mapping | None = None
                          ) -> dict[str, dict]:
    """Owner 2027-01-01 (:mod:`cascade.shared.crown_integrity`): ``{digest:
    assessment}`` for each clearing member ``digests`` (the fresh gate
    candidates) of this settlement's disguised verdicts: coverage + exposure
    of the verdict's copies (seed 0), LOFO (:func:`lofo_records`, point and
    LCB per dropped group) and the advantage shares, then the CONFIRMATION
    when asked: the verdict's own max-T statistic (the whole cohort, the
    live half kept, the full B) with the public half replaced by the
    confirmation draw's copies (its own HMAC tag, on the draw's SPARE public
    windows: additional parents disjoint from the verdict's by window and by
    series, the groups that reuse an implicated transform left out,
    equalised). Errors are recorded per digest (the caller maps them to
    the failure table, never a pass)."""
    from .lane_d import _public_arrays, judge_cohort

    ic = CI.of(cfg)
    want = [str(d) for d in digests]
    if not want or not ic.on():
        return {}
    spec = (dis_in or {}).get("spec") or {}
    copies = list(dpub.get("_copies") or ())
    cov = dpub.get("_coverage")
    cov = {**cov, "groups": {g: x for g, x in (cov.get("groups") or {}).items()
                             if g in set(groups_of(cfg, spec))}} if cov else cov
    exp = CI.exposure([{"parent": c["parent"], "source": c["source"],
                        "cluster": f"{c['source']}|{c['family']}"} for c in copies])
    verd = {str(v["digest"]): v for v in judged.get("verdicts") or []}
    vmap = {d: {"status": "judged", "lcb": verd[d].get("lcb"),
                "would_clear": bool(verd[d].get("cleared"))} for d in want if d in verd}
    lofo = lofo_records(judged=judged, dpub=dpub, cfg=cfg, crown_bar=crown_bar,
                        verdicts={d: {**v, "lcb": -1.0e9} | {"would_clear": True}
                                  for d, v in vmap.items()}) \
        if ic.lofo_mode != "off" else {}
    rows = _cohort_scores(judged)
    wout = judged.get("windows_out") or {}
    floor = float(cfg.window_ratio_floor)
    w = float(cfg.public_weight)
    out: dict[str, dict] = {}
    for c in judged.get("cohorts") or []:
        members = [str(m) for m in c["members"]]
        ci, kd = int(c["index"]), str(c["king_digest"])
        wids = [str(x) for x in c["window_ids"]]
        live = {dg: _live(rows, ci, dg, wids) for dg in [kd, *members]}
        pubs = {dg: _public_arrays(dpub, dg) for dg in [kd, *members]}
        for d in [m for m in members if m in want]:
            try:
                adv = None
                if ic.advantage_mode != "off" and live[d] is not None and \
                        isinstance(pubs[d], tuple) and isinstance(pubs[kd], tuple):
                    xl = _x(live[kd], live[d], floor)
                    xp = _x(pubs[kd], pubs[d], floor)
                    a = np.concatenate([np.full(xl.size, (1.0 - w) / max(xl.size, 1)),
                                        np.full(xp.size, w / max(xp.size, 1))])
                    x = np.concatenate([xl, xp])
                    src = [str((wout.get(i) or {}).get("source") or "live") for i in wids]
                    adv = {"source": CI.edge_shares(a, x, [*src, *[q["source"]
                                                                   for q in copies]]),
                           "cluster": CI.edge_shares(a, x, [*[f"live|{q}" for q in src],
                                                            *[f"{q['source']}|{q['family']}"
                                                              for q in copies]])}
                rg = None
                if real_guard is not None:
                    rg = (real_guard.get("models") or {}).get(d) if real_guard.get(
                        "status") == "judged" else {"status": real_guard.get("status")}
                a_ = CI.assess(ic, settlement=int(boundary), bar=float(crown_bar),
                               passed=bool((verd.get(d) or {}).get("cleared")), coverage=cov,
                               exposure_=exp, lofo=lofo.get(d), advantage=adv, real_guard=rg)
                a_["measures"] = {"coverage": cov, "exposure": exp, "lofo": lofo.get(d),
                                  "advantage": adv, "real_guard": rg}
                if CI.CONFIRM in (a_["action"], a_["would"]):
                    conf = _confirm_stat(judged=judged, dpub=dpub, spec=spec, cfg=cfg,
                                         cohort=c, member=d, live=live,
                                         implicated=a_["implicated"], block_hash=block_hash,
                                         crown_bar=crown_bar, judge_cohort=judge_cohort,
                                         public_arrays=_public_arrays)
                    m = a_["measures"]
                    a_ = CI.confirm_outcome(ic, a_, settlement=int(boundary), confirm=conf,
                                            bar=float(crown_bar))
                    a_["measures"] = m
                out[d] = a_
            except Exception as e:  # noqa: BLE001 — the caller: compute_failure
                out[d] = {"error": f"{type(e).__name__}: {e}"[:200]}
    for d in want:
        out.setdefault(d, {"error": "no judged verdict"})
    return out


def _confirm_stat(*, judged, dpub, spec, cfg, cohort, member, live, implicated, block_hash,
                  crown_bar, judge_cohort, public_arrays) -> dict:
    """The confirmation draw's statistic for ``member`` (or ``{"error"}``)."""
    ic = CI.of(cfg)
    cp = dpub.get("_confirm")
    if not cp:
        # owner 2027-01-01 (#1175 follow-up): unavailable, the verdict untouched
        return {"error": "no confirmation copies ("
                         f"{dpub.get('_confirm_why') or 'the draw is off, or none scored'})",
                "groups": 0}
    names = HD.transform_of_label(spec.get("hidden"))
    bad = {names.get(g) for g in implicated if names.get(g)}
    cgroups = [g for g in HD.confirm_labels(spec.get("hidden")) if names.get(g) not in bad]
    excluded = sorted(set(HD.confirm_labels(spec.get("hidden"))) - set(cgroups))
    sel = _equalised(cp["_copies"], block_hash, cgroups)
    per = len(sel) // max(len({c["group"] for c in sel}), 1)
    ng = len({c["group"] for c in sel})
    if ng < int(ic.confirm_min_groups) or per < int(ic.confirm_min_per_group):
        return {"error": f"{ng} confirmation group(s) x {per} copies after excluding "
                         f"{len(excluded)} implicated (need {ic.confirm_min_groups} x "
                         f"{ic.confirm_min_per_group})", "groups": ng, "excluded": excluded}
    ids = {c["window_id"] for c in sel}
    pos = [i for i, wnd in enumerate(cp["windows"]) if wnd["window_id"] in ids]
    members = [str(m) for m in cohort["members"]]
    kd = str(cohort["king_digest"])
    arr = {dg: public_arrays(cp, dg) for dg in [kd, *members]}
    if any(not isinstance(v, tuple) for v in arr.values()):
        return {"error": "a confirmation copy is unscored", "groups": ng}
    pub_in = {"anchor": tuple(np.asarray(a)[pos] for a in arr[kd]),
              "members": [tuple(np.asarray(a)[pos] for a in arr[m]) for m in members],
              "clusters": [f"{cp['windows'][i]['source']}|{cp['windows'][i]['family']}"
                           for i in pos],
              "sources": [cp["windows"][i]["source"] for i in pos], "cells": None}
    wout = judged.get("windows_out") or {}
    wids = [str(x) for x in cohort["window_ids"]]
    clusters = [str((wout.get(i) or {}).get("source") or "live") for i in wids]
    res = judge_cohort(live[kd], [live[m] for m in members], clusters=clusters, cfg=cfg,
                       seed=f"{judged['seed']}|confirm", public=pub_in, bar=float(crown_bar))
    r = res[members.index(member)]
    # owner 2027-01-01 (#1175 follow-up): the evidence is ADDITIONAL: the
    # confirmation's parents share no window and no series with the verdict's
    cpar = {c["parent"] for c in sel}
    vpar = {str(c["parent"]) for c in dpub.get("_copies") or ()}
    ser = {str(w["window_id"]): CI.spare_series(w) for d in dpub.get("draws") or ()
           for w in d.get("windows") or () if "series_id" in w}
    return {"lcb": float(r["lcb"]), "point": float(r["gain"]), "groups": ng,
            "per_group": per, "excluded": excluded, "parents": len(cpar),
            "verdict_overlap": len(cpar & vpar),
            "series_overlap": len({ser.get(p) for p in cpar} & {ser.get(p) for p in vpar}
                                  - {None})}


def write_integrity_record(state_path, boundary: int, recs: Mapping) -> Path | None:
    """Owner 2027-01-01: ``<record_dir>/integrity-<boundary>.json`` (crown
    integrity's per-candidate assessments; unsigned, never raises)."""
    d = record_dir(state_path)
    path = d / f"integrity-{int(boundary)}.json"
    tmp = d / f".integrity-{int(boundary)}.tmp"
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(_plain({"schema": CI.SCHEMA, "boundary": int(boundary),
                                          "candidates": dict(recs)}), sort_keys=True,
                                  allow_nan=False, default=str), encoding="utf-8")
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError) as e:
        log.warning("lane_d_integrity_write_failed %s (%s)", path, e)
        with contextlib.suppress(OSError):
            tmp.unlink()
        return None
    return path


__all__ = ["confirm_copies", "confirm_of", "confirm_pub", "coverage_of", "integrity_assessments", "lofo_records",
           "record_coverage", "record_lofo", "spare_parents", "spare_windows",
           "write_integrity_record"]
