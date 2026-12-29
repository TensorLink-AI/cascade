"""Lane D's disguised public half, its Timestral floor diagnostic and the
one-time retro chain replay (owner 2026-12-28 ~23:40 UTC: "we need to get rid
of the overfitting kings"; the shared rule is :mod:`cascade.shared.disguise`).
Box side numpy, plus the eval host's copy builder.

THE COPIES. Per family of ``[lane_d] disguise_families`` (default ``tsmix``,
``tirex``: the owner's 2026-12-26 transforms,
:mod:`cascade.shared.aug_transforms`; ``mvmix`` dropped by the owner
2026-12-29) the eval host builds a copy of EVERY kept public window the family
applies to (owner 2026-12-29 "all scored public windows";
``disguise_windows_per_family`` > 0 caps it, 0 = all) with
:func:`build_disguised_windows`: the parents in
:func:`~.lane_d_aug.parent_rank` order, each copy drawn from
``sha256("lane-d-aug/2:<block hash>:<parent>:<family>")``, every level of the
transform computed from the window's HISTORY only (``levels="history"``,
owner 2026-12-29: a whole-window level would let the disguised history carry
the target). The copies are built once per settlement and reused by every
model (``lane-d-disguise-request/2``, the eval host's ``aug`` command; a
pre-/2 host refuses the spec, so it never builds whole-window copies).

THE PUBLIC HALF (:func:`disguised_pub`). The box keeps, per family, the
first ``n`` copies in parent-rank order, ``n`` = the smallest family's count
(:func:`cascade.shared.disguise.equal_family_ids`; fewer than
``disguise_min_per_family`` = not built). Equal counts make the pooled mean
over the copies EXACTLY the per-family average, so:

* under ``enforce`` the public half of every verdict IS these copies: the
  report's ``public`` block lists each copy as a window of its parent's
  source (id ``aug|<parent id>|<family>``, the parent's family, cut and
  length), every parent joins the drops (``public_cell_balance``, "not
  judged"), and ``public.rows`` are the copies' rows. A released checker
  (09f19baa) re-derives the verdict from those rows with its own
  two-part cluster bootstrap, each copy in its parent's ``<source>|<family>``
  cluster (resampled with its parent's cluster), and finds the same LCB:
  nothing it checks changes shape (``params``, the seed and the live rows
  are untouched; without the auditor's index, which satellites do not
  pass, the public draw's windows are not re-derived);
* under ``shadow`` the same verdicts are computed beside the signed ones
  and written to ``<state stem>_disguise/<boundary>.json`` (nothing signed,
  ordered, persisted in state or paid changes).

THE FLOOR DIAGNOSTIC (record only, owner: no floor in the crown rule until
it is measured on live data). Every judged model and KING_D against
mistralai/Timestral-209M (``disguise_floor_reference``; the eval host's
honest panel runner, #1153): on the same copies (per family, pooled,
public-only LCB) and, with ``disguise_floor_live``, on the cohort's live
windows (Timestral forecast by the eval host's judge, ``floor_rows``), the
combined LCB and whether it would clear the crown bar.

THE RETRO REPLAY (:func:`replay`, once, at the first ``enforce``
settlement; every settlement under ``shadow``). The crown chain is read
from the signed reports (:func:`crown_index`, a small cache beside the
state): each crown's challenger, the king it beat, the duel's ORIGINAL
signed live rows and its signed crown bar. Every chain model (the genesis
house and every crowned king) is scored on THIS settlement's copies; the
chain is walked (:func:`cascade.shared.disguise.walk`): a challenger
dethrones only if it beats the then-surviving king under the rule
(``LCB >= its duel's crown bar``, live and public point gains > 0), the live
half chained where the pair never duelled (recorded per step). A king's own
non-finite scores fail its crown; a missing reply leaves the replay
incomplete (retried). Under ``enforce`` the outcome is applied once
(:func:`apply`): the surviving king becomes KING_D (the swap report fails a
released checker's crown rule once, ``ld_crown``; the next report passes);
every crowned king with no standing crown that sits in the court is
burned, slot ``uid None`` / ``burn_reason "deregistered"`` (owner decision;
the true reason in ``extensions["disguise_retro"]``). The throne never goes
to the house (a released checker refuses a house KING_D after a miner crown
on every report): a surviving house leaves KING_D in place, its slot
burned. The run record ``state["disguise_retro"]`` makes it run once.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from ..eval.bootstrap import clamped_log_ratios, log_gain, parts_maxt_lcbs
from ..shared import aug_transforms as T
from ..shared import disguise as D
from .lane_d_aug import (
    AUG_MAX_HISTORY,
    AUG_TAG,
    MAX_DRAWS,
    MIN_FINITE_HISTORY,
    _seed,
    dataset_key,
    parent_rank,
)

log = logging.getLogger("cascade.validator.lane_d_disguise")

REQUEST_SCHEMA = "lane-d-disguise-request/2"
RECORD_SCHEMA = "lane-d-disguise/1"
CROWNS_SCHEMA = "lane-d-disguise-crowns/1"
RETRO_SCHEMA = "lane-d-disguise-retro/1"
RETRO_KEY = "disguise_retro"          # the state's run record
EXTENSION = "disguise"                # report extensions (enforce only)
RETRO_EXTENSION = "disguise_retro"
REASON = "disguise_retro_failed"      # the true reason of a burned slot
BURN_LABEL = "deregistered"           # what released checkers' court derivation accepts
TESTING, APPLIED, NO_CHAIN = "testing", "applied", "no_chain"
COPY_PREFIX = "aug|"


def disguise_mode(cfg) -> str:
    return str(getattr(cfg, "disguise_mode", "off") or "off")


def disguise_on(cfg) -> bool:
    return disguise_mode(cfg) in ("shadow", "enforce") \
        and float(getattr(cfg, "public_weight", 0.0) or 0.0) > 0.0


def enforced(cfg) -> bool:
    return disguise_on(cfg) and disguise_mode(cfg) == "enforce"


def floor_model(cfg):
    """The floor reference as an honest panel pin, or ``None``."""
    ref = str(getattr(cfg, "disguise_floor_reference", "") or "")
    if not ref:
        return None
    from ..shared.aug_panel import BUILTIN

    return BUILTIN[ref]


def floor_digest(cfg) -> str | None:
    """The "digest" the eval host scores the floor reference under
    (``honest:<name>@<rev12>``), or ``None``."""
    m = floor_model(cfg)
    if m is None:
        return None
    from ..shared.aug_panel import panel_id

    return panel_id(m)


# ── the request and the eval host's copies ─────────────────────────────────


def disguise_request(cfg, *, contexts: Sequence[int]) -> dict | None:
    """The box's spec for one settlement (``None`` when off)."""
    if not disguise_on(cfg):
        return None
    ctx = max([int(c) for c in contexts] or [4096])
    m = floor_model(cfg)
    return {"schema": REQUEST_SCHEMA, "tag": AUG_TAG,
            "per_family": int(cfg.disguise_windows_per_family),     # 0 = all
            "families": [str(f) for f in cfg.disguise_families],
            "max_history": int(min(ctx, AUG_MAX_HISTORY)), "levels": "history",
            "honest": [m.pin()] if m is not None else []}


def check_disguise_request(spec) -> dict:
    """The eval host's check of a disguise spec (``ValueError`` otherwise)."""
    if not isinstance(spec, dict) or spec.get("schema") != REQUEST_SCHEMA \
            or spec.get("tag") != AUG_TAG:
        raise ValueError(f"not a {REQUEST_SCHEMA} ({AUG_TAG}) spec")
    for k, lo in (("per_family", 0), ("max_history", 1)):
        v = spec.get(k)
        if type(v) is not int or v < lo:
            raise ValueError(f"disguise spec {k} must be an int >= {lo}")
    if spec.get("levels") not in T.LEVELS:
        raise ValueError(f"disguise spec levels must be one of {list(T.LEVELS)}")
    D.check_families(spec.get("families"))
    if not isinstance(spec.get("honest", []), list):
        raise ValueError("disguise spec honest must be a list of pins")
    return spec


def spec_panel(spec: Mapping) -> tuple:
    """The honest panel pins a disguise spec names (the floor reference)."""
    from ..shared.aug_panel import _model

    return tuple(_model(dict(x)) for x in spec.get("honest") or ())


def copy_id(parent_id: str, family: str) -> str:
    return f"{COPY_PREFIX}{parent_id}|{family}"


def build_disguised_windows(parents: Sequence[Mapping], *, block_hash: str, per_family: int,
                            families: Sequence[str], max_history: int,
                            levels: str = "history") -> list[dict]:
    """Up to ``per_family`` copies per family (0: every parent; ``window_id``
    order), at most one per (parent, family): the parents (the kept public
    windows) in :func:`~.lane_d_aug.parent_rank` order, a parent the family
    cannot copy skipped. ``tsmix`` partners are the other parents of the
    same dataset and channel count. Deterministic in (parents, block hash,
    per_family, families, max_history, levels); a (parent, family) copy is
    the aug guard's copy of that parent under that family (same seed, same
    ``levels``)."""
    fams = D.check_families(families)
    groups: dict[tuple, list[Mapping]] = {}
    for w in sorted(parents, key=lambda w: str(w["window_id"])):
        c = T.channels(w)
        if c is not None:
            groups.setdefault((*dataset_key(w), c), []).append(w)
    ranked = sorted(parents, key=lambda w: parent_rank(block_hash, str(w["window_id"])))
    out = []
    for fam in fams:
        got = 0
        for p in ranked:
            if int(per_family) > 0 and got >= int(per_family):
                break
            pid = str(p["window_id"])
            h = int(np.shape(p["target"])[-1])
            cut = T.window_series(p, h, max_history)
            if cut is None:
                continue
            S, L = cut
            sid = str(p.get("series_id") or pid)
            pool = T.WindowPool([q for q in groups.get((*dataset_key(p), int(S.shape[0])), ())
                                 if str(q.get("series_id") or q["window_id"]) != sid],
                                max_history)
            if not T.applies(fam, S, len(pool)):
                continue
            made = T.make_copy(fam, S, L, np.random.default_rng(_seed(block_hash, pid, fam)),
                               pool, min_finite_history=MIN_FINITE_HISTORY, max_draws=MAX_DRAWS,
                               levels=levels)
            if made is None:
                continue
            hist, tgt, _rec = made
            if np.ndim(p["history"]) == 1:
                hist, tgt = hist[0], tgt[0]
            out.append({"window_id": copy_id(pid, fam), "parent": pid,
                        "source": str(p["source"]), "family": str(p["family"]),
                        "freq": str(p.get("freq") or ""),
                        "seasonal_period": int(p["seasonal_period"]), "aug_family": fam,
                        "history": hist, "target": tgt})
            got += 1
    out.sort(key=lambda w: w["window_id"])
    return out


# ── the box: the copies a verdict uses ──────────────────────────────────────


def _finite(c, m) -> bool:
    try:
        c, m = float(c), float(m)
    except (TypeError, ValueError):
        return False
    return math.isfinite(c) and math.isfinite(m) and c >= 0.0 and m >= 0.0


def reply_table(dis_in: Mapping | None, dg: str) -> dict[str, dict] | None:
    """``{copy id: row}`` of ``dg``'s reply, ``None`` when it has none."""
    rep = ((dis_in or {}).get("replies") or {}).get(dg)
    if not isinstance(rep, Mapping) or not isinstance(rep.get("rows"), list):
        return None
    return {str(r["window_id"]): r for r in rep["rows"]
            if isinstance(r, Mapping) and "window_id" in r}


def select_copies(dis_in: Mapping | None, digests: Sequence[str], *, cfg, block_hash: str,
                  pub: Mapping) -> tuple[list[dict] | None, str]:
    """``(copies, why)``: the copies every verdict of the settlement uses
    (``[{window_id, parent, source, family, aug_family}]``, ``window_id``
    order), or ``(None, why)``. The candidates are the copies EVERY digest of
    ``digests`` was asked and answered for whose parent is a kept public
    window of the same source and dataset; per family the first ``n`` by
    parent rank, ``n`` the smallest family's count."""
    tabs = []
    for dg in digests:
        t = reply_table(dis_in, dg)
        if t is None:
            return None, f"no disguised scores for {dg[:16]}"
        tabs.append(t)
    if not tabs:
        return None, "no digest to score"
    pos = pub["_pos"]
    wins = pub["windows"]
    ids = set(tabs[0])
    for t in tabs[1:]:
        ids &= set(t)
    meta: dict[str, dict] = {}
    by_fam: dict[str, list[str]] = {}
    fams = tuple(cfg.disguise_families)
    for cid in sorted(ids):
        r = tabs[0][cid]
        par, fam = str(r.get("parent")), str(r.get("aug_family"))
        i = pos.get(par)
        if i is None or fam not in fams or cid != copy_id(par, fam):
            continue
        w = wins[i]
        if str(r.get("source")) != w["source"] or str(r.get("family")) != w["family"]:
            continue
        meta[cid] = {"window_id": cid, "parent": par, "source": w["source"],
                     "family": w["family"], "aug_family": fam}
        by_fam.setdefault(fam, []).append(cid)
    keep = D.equal_family_ids(by_fam, fams,
                              rank=lambda c: parent_rank(block_hash, meta[c]["parent"]),
                              min_per_family=int(cfg.disguise_min_per_family))
    if keep is None:
        counts = {f: len(by_fam.get(f) or ()) for f in fams}
        return None, f"too few copies per family {counts} (< {cfg.disguise_min_per_family})"
    return sorted((meta[c] for f in fams for c in keep[f]), key=lambda m: m["window_id"]), ""


def arrays(dis_in: Mapping | None, dg: str, copies: Sequence[Mapping]):
    """``dg``'s ``(crps, mase)`` on ``copies``: ``None`` (no reply / a copy
    missing: infrastructure), ``False`` (a score not finite: the model's)."""
    t = reply_table(dis_in, dg)
    if t is None or any(c["window_id"] not in t for c in copies):
        return None
    rows = [t[c["window_id"]] for c in copies]
    if not all(_finite(r.get("crps"), r.get("mase")) for r in rows):
        return False
    return (np.asarray([float(r["crps"]) for r in rows]),
            np.asarray([float(r["mase"]) for r in rows]))


def disguised_pub(pub: Mapping, dis_in: Mapping | None, *, cfg, block_hash: str,
                  digests: Sequence[str]) -> dict:
    """The settlement's public half on the disguised copies (``enforce``;
    the module docstring): a ``pub`` record of the same shape as
    :func:`~.lane_d._public_half`'s, so the judge, the report and a released
    checker read it unchanged. Raises
    :class:`~.lane_d.LaneDPublicError` (infrastructure: the settlement is
    retried) when the copies cannot be built for every digest.

    No digest (dry run 2026-12-29: a settlement that duels nobody, e.g. the
    flip, or every settlement deferred while the retro is pending): no
    verdict uses a public half, so the drawn half is returned AS IS (what
    ``off`` signs); the retro and the floor take their own copies in
    :func:`settlement_step`."""
    from .lane_d import LaneDPublicError
    from .lane_d_public import KEEP_DROP, public_record

    if not list(digests):
        return pub
    copies, why = select_copies(dis_in, digests, cfg=cfg, block_hash=block_hash, pub=pub)
    if copies is None:
        raise LaneDPublicError("public_missing", f"disguised public half: {why}")
    return _pub_of(pub, dis_in, copies, digests, KEEP_DROP, public_record)


def _pub_of(pub, dis_in, copies, digests, keep_drop, public_record) -> dict:
    wins = {w["window_id"]: w for w in pub["windows"]}
    windows = []
    for c in copies:
        w = wins[c["parent"]]
        windows.append({"window_id": c["window_id"], "source": w["source"],
                        "family": w["family"], "freq": w["freq"],
                        **({"band": w["band"]} if "band" in w else {})})
    cells = None
    if pub.get("cells") is not None:
        cells = [pub["cells"][pub["_pos"][c["parent"]]] for c in copies]
    scores: dict[str, dict] = {}
    for dg in digests:
        t = reply_table(dis_in, dg) or {}
        per: dict[str, list] = {}
        for c in copies:
            r = t.get(c["window_id"]) or {}
            ok = _finite(r.get("crps"), r.get("mase"))
            per.setdefault(c["source"], []).append(
                {"window_id": c["window_id"], "family": c["family"],
                 "crps": float(r["crps"]) if ok else float("nan"),
                 "mase": float(r["mase"]) if ok else float("nan")})
        scores[dg] = per
    dropped = {src: [dict(x) for x in rows] for src, rows in (pub["dropped"] or {}).items()}
    for w in pub["windows"]:
        dropped.setdefault(w["source"], []).append({"window_id": w["window_id"],
                                                    "reason": keep_drop})
    for src in dropped:
        dropped[src].sort(key=lambda x: x["window_id"])
    by_src: dict[str, list[tuple[str, str]]] = {}
    for c in copies:
        by_src.setdefault(c["source"], []).append((c["window_id"], c["parent"]))

    def record(draws, dropped_):
        base = public_record(draws, dropped_)
        for s in base["sources"]:
            have = {w["window_id"]: w for w in s["windows"]}
            extra = [{**have[p], "window_id": cid} for cid, p in by_src.get(s["source"], [])
                     if p in have]
            s["windows"] = sorted(s["windows"] + extra, key=lambda w: w["window_id"])
        return base

    fam_n: dict[str, int] = {}
    for c in copies:
        fam_n[c["aug_family"]] = fam_n.get(c["aug_family"], 0) + 1
    return {"draws": pub["draws"], "dropped": dropped, "windows": windows, "scores": scores,
            "record": record, "balanced": set(), "cells": cells, "keep": pub.get("keep"),
            "_pos": {w["window_id"]: i for i, w in enumerate(windows)},
            "disguise": {"families": dict(sorted(fam_n.items())),
                         "per_family": min(fam_n.values()) if fam_n else 0,
                         "parents": len({c["parent"] for c in copies})},
            "_copies": list(copies)}


def extension_record(dpub: Mapping, cfg) -> dict:
    """``extensions["disguise"]`` of an enforce report (never consensus)."""
    return {"schema": RECORD_SCHEMA, "mode": disguise_mode(cfg),
            "families": list(cfg.disguise_families), **dict(dpub.get("disguise") or {}),
            "id_form": "aug|<parent window id>|<family>",
            "parents_dropped_as": "public_cell_balance (not judged)"}


# ── statistics ──────────────────────────────────────────────────────────────


def _x(bar: tuple, mem: tuple, floor: float) -> np.ndarray:
    return clamped_log_ratios(np.asarray(bar[0]), np.asarray(bar[1]), np.asarray(mem[0]),
                              np.asarray(mem[1]), floor=floor)


def _family_gains(x: np.ndarray, copies: Sequence[Mapping]) -> dict[str, float]:
    out = {}
    lab = np.asarray([c["aug_family"] for c in copies], dtype=object)
    for f in sorted(set(lab.tolist())):
        out[str(f)] = log_gain(float(np.mean(x[lab == f])))
    return out


def two_part(x_live: np.ndarray | None, cl_live: Sequence, x_pub: np.ndarray | None,
             cl_pub: Sequence, *, w: float, alpha: float, B: int, seed: str) -> dict:
    """The verdict's one-member two-part statistic (``parts_maxt_lcbs``) on
    per-window log-ratios: ``{lcb, gain, live_gain, public_gain}``. A half
    with no windows is left out (its weight dropped, as the verdict's code
    drops a weight-0 part)."""
    parts, big = [], 0.0
    live_g = pub_g = None
    if x_live is not None and np.asarray(x_live).size:
        parts.append(([np.asarray(x_live)], list(cl_live), 1.0 - float(w)))
        big += (1.0 - float(w)) * float(np.mean(x_live))
        live_g = log_gain(float(np.mean(x_live)))
    if x_pub is not None and np.asarray(x_pub).size:
        wp = float(w) if parts else 1.0
        if not parts:
            big = 0.0
        parts.append(([np.asarray(x_pub)], list(cl_pub), wp))
        big += wp * float(np.mean(x_pub))
        pub_g = log_gain(float(np.mean(x_pub)))
    if not parts:
        return {"lcb": None, "gain": None, "live_gain": None, "public_gain": None}
    lcb = parts_maxt_lcbs(parts, alpha=float(alpha), B=int(B), seed=str(seed))[0]
    return {"lcb": float(lcb), "gain": log_gain(big), "live_gain": live_g,
            "public_gain": pub_g}


# ── shadow: the would-be verdicts ───────────────────────────────────────────


def _cohort_scores(judged: Mapping) -> dict[tuple[int, str], dict[str, tuple]]:
    rows: dict[tuple[int, str], dict[str, tuple]] = {}
    for r in judged.get("rows") or []:
        rows.setdefault((int(r["cohort"]), str(r["digest"])), {})[str(r["window_id"])] = (
            float(r["crps"]), float(r["mase"]))
    return rows


def _live(rows, ci: int, dg: str, wids: Sequence[str]):
    t = rows.get((ci, dg)) or {}
    if any(w not in t for w in wids):
        return None
    return (np.asarray([t[w][0] for w in wids]), np.asarray([t[w][1] for w in wids]))


def shadow_verdicts(*, judged: Mapping, dpub: Mapping, cfg, crown_bar: float) -> dict:
    """``{digest: record}``: every judged member's verdict under the rule,
    beside its signed one (the same max-T statistic, seed, live rows and
    crown bar as :func:`~.lane_d.judge_cohort`; only the public half is the
    disguised copies)."""
    from .lane_d import _public_arrays, judge_cohort

    out: dict[str, dict] = {}
    rows = _cohort_scores(judged)
    wout = judged.get("windows_out") or {}
    signed = {(int(v["cohort"]), str(v["digest"])): v for v in judged.get("verdicts") or []}
    copies = dpub["_copies"]
    floor = float(cfg.window_ratio_floor)
    for c in judged.get("cohorts") or []:
        ci, kd, members = int(c["index"]), str(c["king_digest"]), [str(m) for m in c["members"]]
        wids = [str(w) for w in c["window_ids"]]
        bars = [kd] + ([str(c["house_digest"])] if c.get("house_digest") else [])
        live = {dg: _live(rows, ci, dg, wids) for dg in [*bars, *members]}
        pubs = {dg: _public_arrays(dpub, dg) for dg in [*bars, *members]}
        bad = sorted(dg[:16] for dg in live if live[dg] is None
                     or not isinstance(pubs[dg], tuple))
        if bad:
            for m in members:
                out[m] = {"cohort": ci, "king_digest": kd, "status": "unscored",
                          "unscored": bad, "signed_cleared": bool(
                              (signed.get((ci, m)) or {}).get("cleared"))}
            continue
        clusters = [str((wout.get(w) or {}).get("source") or "live") for w in wids]
        ok_members = [m for m in members]

        def pub_in(bar, ok_members=ok_members, pubs=pubs):
            return {"anchor": pubs[bar], "members": [pubs[m] for m in ok_members],
                    "clusters": [f"{w['source']}|{w['family']}" for w in dpub["windows"]],
                    "sources": [w["source"] for w in dpub["windows"]], "cells": None}

        res = judge_cohort(live[kd], [live[m] for m in ok_members], clusters=clusters, cfg=cfg,
                           seed=str(judged["seed"]), public=pub_in(kd), bar=crown_bar)
        vs_h = None
        if len(bars) > 1:
            vs_h = judge_cohort(live[bars[1]], [live[m] for m in ok_members], clusters=clusters,
                                cfg=cfg, seed=str(judged["seed"]), public=pub_in(bars[1]),
                                bar=crown_bar)
        for j, m in enumerate(ok_members):
            sv = signed.get((ci, m)) or {}
            r = res[j]
            would = bool(r["cleared"] and (vs_h is None or vs_h[j]["cleared"]))
            xp = _x(pubs[kd], pubs[m], floor)
            out[m] = {"cohort": ci, "king_digest": kd, "status": "judged",
                      "signed_lcb": sv.get("lcb"), "signed_cleared": bool(sv.get("cleared")),
                      "signed_outcome": sv.get("outcome"),
                      "lcb": r["lcb"], "gain": r["gain"],
                      "live_gain": r["halves"]["live"]["gain"],
                      "public_gain": r["halves"]["public"]["gain"],
                      "public_by_family": _family_gains(xp, copies),
                      "signed_public_gain": ((sv.get("halves") or {}).get("public")
                                             or {}).get("gain"),
                      "house_lcb": None if vs_h is None else vs_h[j]["lcb"],
                      "would_clear": would,
                      "would_hold": bool(sv.get("cleared") and not would),
                      "would_newly_clear": bool(would and not sv.get("cleared"))}
    return out


# ── the floor diagnostic ────────────────────────────────────────────────────


def floor_records(*, judged: Mapping, dpub: Mapping, dis_in: Mapping | None, cfg,
                  crown_bar: float, king_d: str, boundary: int) -> dict:
    """``{digest: record}`` of every judged model (and KING_D) against the
    floor reference (record only; module docstring)."""
    ref = floor_digest(cfg)
    if ref is None:
        return {"status": "off"}
    copies = dpub["_copies"]
    floor = float(cfg.window_ratio_floor)
    r_pub = arrays(dis_in, ref, copies)
    if not isinstance(r_pub, tuple):
        err = ((dis_in or {}).get("errors") or {}).get(ref)
        return {"status": "reference_unscored" if r_pub is None else "reference_fault",
                "reference": ref, "error": err}
    cl_pub = [f"{c['source']}|{c['family']}" for c in copies]
    fl_rows: dict[str, dict] = {}
    for r in judged.get("floor_rows") or []:
        if str(r.get("digest")) == ref and _finite(r.get("crps"), r.get("mase")):
            fl_rows[str(r["window_id"])] = (float(r["crps"]), float(r["mase"]))
    rows = _cohort_scores(judged)
    wout = judged.get("windows_out") or {}
    where: dict[str, tuple[int, list[str]]] = {}
    for c in judged.get("cohorts") or []:
        ci, wids = int(c["index"]), [str(w) for w in c["window_ids"]]
        for dg in [str(c["king_digest"]), *[str(m) for m in c["members"]],
                   *([str(c["house_digest"])] if c.get("house_digest") else [])]:
            where.setdefault(dg, (ci, wids))
    models = sorted(set(where) | {str(king_d)})
    out: dict[str, dict] = {"status": "judged", "reference": ref, "models": {}}
    for dg in models:
        m_pub = arrays(dis_in, dg, copies)
        if not isinstance(m_pub, tuple):
            out["models"][dg] = {"status": "unscored" if m_pub is None else "model_fault"}
            continue
        xp = _x(r_pub, m_pub, floor)
        rec = {"status": "judged", "public_gain": log_gain(float(np.mean(xp))),
               "public_by_family": _family_gains(xp, copies), "n_public": int(xp.size)}
        pub_only = two_part(None, [], xp, cl_pub, w=1.0, alpha=float(cfg.alpha),
                            B=int(cfg.bootstrap_B), seed=f"lane-d-floor/1:{boundary}:{dg}")
        rec["public_lcb"] = pub_only["lcb"]
        xl, cl = None, []
        if dg in where and fl_rows:
            ci, wids = where[dg]
            mine = rows.get((ci, dg)) or {}
            use = [w for w in wids if w in fl_rows and w in mine
                   and _finite(*mine[w])]
            if use:
                xl = _x((np.asarray([fl_rows[w][0] for w in use]),
                         np.asarray([fl_rows[w][1] for w in use])),
                        (np.asarray([mine[w][0] for w in use]),
                         np.asarray([mine[w][1] for w in use])), floor)
                cl = [str((wout.get(w) or {}).get("source") or "live") for w in use]
        if xl is None:
            rec.update(live="not_scored", n_live=0)
        else:
            st = two_part(xl, cl, xp, cl_pub, w=float(cfg.public_weight),
                          alpha=float(cfg.alpha), B=int(cfg.bootstrap_B),
                          seed=f"lane-d-floor/1:{boundary}:{dg}:combined")
            rec.update(n_live=int(xl.size), live_gain=st["live_gain"],
                       combined_lcb=st["lcb"], combined_gain=st["gain"],
                       would_clear_floor=bool(st["lcb"] >= float(crown_bar)
                                              and st["live_gain"] > 0
                                              and st["public_gain"] > 0))
        out["models"][dg] = rec
    return out


# ── the retro chain replay ──────────────────────────────────────────────────

_CROWNED_RE = re.compile(rb'"crowned":\s*"([0-9a-f]{64})"')
_REPORT_RE = re.compile(r"lane_d_report_(\d+)\.json")


def record_dir(state_path) -> Path:
    p = Path(state_path)
    return p.parent / f"{p.stem}_disguise"


def _reports_dir(state_path) -> Path:
    from .lane_d_state import report_path

    return report_path(state_path, 0).parent


def _crown_of(report: Mapping, duel: Mapping) -> dict | None:
    """One crown's record from its crown report and its duel report."""
    ch, kb = str(report["crowned"]), report["king_before"]
    kd = str(kb["digest"])
    v = next((v for v in duel.get("verdicts") or [] if str(v["digest"]) == ch
              and str(v["king_digest"]) == kd and v.get("cleared")), None)
    if v is None:
        return None
    coh = next(c for c in duel["cohorts"] if int(c["index"]) == int(v["cohort"]))
    wids = [str(w) for w in coh["window_ids"]]
    src = {str(w["window_id"]): str(w["source"]) for w in duel.get("windows") or []}
    sc: dict[tuple[str, str], tuple[float, float]] = {}
    for r in duel.get("rows") or []:
        if int(r["cohort"]) == int(coh["index"]) and str(r["digest"]) in (kd, ch):
            sc[(str(r["digest"]), str(r["window_id"]))] = (float(r["crps"]), float(r["mase"]))
    if any((d, w) not in sc for d in (kd, ch) for w in wids):
        return None
    return {"challenger": ch, "opponent": kd, "opponent_house": bool(kb.get("house")),
            "hotkey": None, "block": int(report["boundary"]), "duel": int(duel["boundary"]),
            "margin": float(duel["crown_bar"]["margin"]),
            "signed_lcb": float(v["lcb"]), "w0": float(duel["params"]["public_weight"]),
            "window_ids": wids, "clusters": [src.get(w, "live") for w in wids],
            "bar": [[sc[(kd, w)][0] for w in wids], [sc[(kd, w)][1] for w in wids]],
            "chal": [[sc[(ch, w)][0] for w in wids], [sc[(ch, w)][1] for w in wids]]}


def crown_index(state_path, *, through: int | None = None) -> dict:
    """The crown chain from the signed reports beside the state (module
    docstring), cached in ``<record_dir>/crowns.json``: only reports past the
    cache's ``through`` are scanned (a regex over the bytes; only crown
    reports and their duel reports are parsed). ``{"schema", "through",
    "genesis", "crowns": [...], "unreadable": [...]}``."""
    d = record_dir(state_path)
    cache = d / "crowns.json"
    idx = {"schema": CROWNS_SCHEMA, "through": 0, "genesis": None, "crowns": [],
           "unreadable": []}
    with contextlib.suppress(OSError, ValueError):
        got = json.loads(cache.read_text(encoding="utf-8"))
        if isinstance(got, dict) and got.get("schema") == CROWNS_SCHEMA:
            idx = got
    rdir = _reports_dir(state_path)
    try:
        names = sorted((int(m.group(1)), n) for n in os.listdir(rdir)
                       if (m := _REPORT_RE.fullmatch(n)))
    except OSError:
        return idx
    changed = False
    for b, name in names:
        if b <= int(idx["through"]) or (through is not None and b > int(through)):
            continue
        try:
            raw = (rdir / name).read_bytes()
        except OSError:
            continue
        changed = True
        idx["through"] = b
        if not _CROWNED_RE.search(raw):
            continue
        try:
            rep = json.loads(raw)
            del raw
            res = [r for r in (rep.get("gate") or {}).get("results") or []
                   if str(r.get("digest")) == str(rep["crowned"])]
            held = (res[0].get("held_from") or {}) if res else {}
            duel = rep
            if held.get("boundary") is not None and int(held["boundary"]) != b:
                duel = json.loads((rdir / f"lane_d_report_{int(held['boundary'])}.json")
                                  .read_text(encoding="utf-8"))
            c = _crown_of(rep, duel)
            if c is None:
                idx["unreadable"].append(b)
                continue
            c["hotkey"] = rep["king_after"].get("hotkey")
            c["reveal_ts"] = rep["king_after"].get("reveal_ts")
            if idx["genesis"] is None and c["opponent_house"]:
                idx["genesis"] = c["opponent"]
            idx["crowns"].append(c)
            del rep, duel
        except (OSError, ValueError, KeyError, TypeError, StopIteration) as e:
            log.warning("lane_d_disguise crown_index: report %d unreadable (%s)", b, e)
            idx["unreadable"].append(b)
    if changed:
        try:
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / ".crowns.tmp"
            tmp.write_text(json.dumps(idx, sort_keys=True, allow_nan=False), encoding="utf-8")
            os.replace(tmp, cache)
        except (OSError, ValueError) as e:
            log.warning("lane_d_disguise crown_index write failed (%s)", e)
    return idx


def chain_digests(idx: Mapping) -> list[str]:
    """Every chain model: the genesis house, then each crowned king (once)."""
    out = [] if not idx.get("genesis") else [str(idx["genesis"])]
    for c in idx.get("crowns") or []:
        for d in (str(c["opponent"]), str(c["challenger"])):
            if d not in out:
                out.append(d)
    return out


def replay(idx: Mapping, *, dis_in: Mapping | None, copies: Sequence[Mapping], cfg,
           boundary: int) -> dict:
    """The chain walked under the rule on this settlement's copies (module
    docstring); ``walk``'s record plus ``genesis`` and the settings."""
    crowns = list(idx.get("crowns") or [])
    genesis = idx.get("genesis")
    if not crowns or genesis is None:
        return {"state": D.COMPLETE, "survivor": genesis, "steps": [], "passed": [],
                "failed": [], "genesis": genesis, "note": "no crown chain"}
    floor, w = float(cfg.window_ratio_floor), float(cfg.public_weight)
    xl = {i: _x(c["bar"], c["chal"], floor) for i, c in enumerate(crowns)}
    key = {id(c): i for i, c in enumerate(crowns)}
    R = D.chained_means(crowns, genesis=str(genesis),
                        live_mean=lambda c: float(np.mean(xl[key[id(c)]])))
    cl_pub = [f"{c['source']}|{c['family']}" for c in copies]
    cache: dict[str, object] = {}

    def arr(dg):
        if dg not in cache:
            cache[dg] = arrays(dis_in, dg, copies)
        return cache[dg]

    def judge(c: Mapping, king: str) -> dict:
        ch = str(c["challenger"])
        a_k, a_c = arr(king), arr(ch)
        if a_c is None:
            return {"status": D.RETRY, "why": f"no disguised scores for {ch[:16]}"}
        if a_c is False:
            return {"status": D.CRASH, "reason": "challenger_fault:disguised"}
        if not isinstance(a_k, tuple):
            return {"status": D.RETRY, "why": f"no usable disguised scores for king {king[:16]}"}
        i = key[id(c)]
        exact = king == str(c["opponent"])
        shift = 0.0 if exact else float(R[str(c["opponent"])] - R[king])
        x_live = xl[i] + shift
        xp = _x(a_k, a_c, floor)
        st = two_part(x_live, c["clusters"], xp, cl_pub, w=w, alpha=float(cfg.alpha),
                      B=int(cfg.bootstrap_B),
                      seed=f"lane-d-disguise-retro/1:{int(boundary)}:{ch}:{king}")
        wins = bool(st["lcb"] >= float(c["margin"]) and st["live_gain"] > 0.0
                    and st["public_gain"] > 0.0)
        return {"status": D.JUDGED, "wins": wins,
                "live": D.LIVE_EXACT if exact else D.LIVE_CHAINED,
                "live_shift": shift, "margin": float(c["margin"]), "duel": int(c["duel"]),
                "signed_lcb": float(c["signed_lcb"]), "lcb": st["lcb"], "gain": st["gain"],
                "live_gain": st["live_gain"], "public_gain": st["public_gain"],
                "public_by_family": _family_gains(xp, copies), "n_live": int(x_live.size),
                "n_public": int(xp.size)}

    got = D.walk(crowns, genesis=str(genesis), judge=judge)
    got.update(genesis=str(genesis), public_weight=w, n_crowns=len(crowns),
               n_copies=len(copies),
               kings={str(c["challenger"]): {"hotkey": c.get("hotkey"),
                                             "reveal_ts": c.get("reveal_ts"),
                                             "crowned_at": int(c["block"])} for c in crowns})
    return got


def would_court(state: Mapping, outcome: Mapping, reward_prior_kings: int) -> dict:
    """What :func:`apply` would do to ``state`` (shadow's "who would be king,
    who would burn"), without touching it."""
    probe = json.loads(json.dumps({"king": state["king"], "prior_kings":
                                   state.get("prior_kings") or [],
                                   "entries": {}}))
    entries = state.get("entries") or {}
    swap, burned = _outcome_moves(probe, outcome, entries=entries, boundary=0,
                                  reward_prior_kings=reward_prior_kings)
    court = [probe["king"]["digest"]] + [p["digest"] for p in probe["prior_kings"]]
    return {"king": probe["king"]["digest"], "swap": swap, "burned": sorted(burned),
            "court": court, "court_paid": [d for d in court if d not in burned]}


def _king_rec(digest: str, state_prior: Sequence[Mapping], entries: Mapping,
              kings: Mapping | None = None) -> dict | None:
    for k in state_prior:
        if str(k["digest"]) == digest:
            return {k2: k[k2] for k2 in ("digest", "hotkey", "house", "reveal_ts") if k2 in k}
    e = entries.get(digest)
    if isinstance(e, Mapping) and e.get("hotkey"):
        return {"digest": digest, "hotkey": e["hotkey"], "house": False,
                "reveal_ts": int(e["reveal_ts"])}
    k = (kings or {}).get(digest)
    if isinstance(k, Mapping) and k.get("hotkey") and k.get("reveal_ts") is not None:
        return {"digest": digest, "hotkey": k["hotkey"], "house": False,
                "reveal_ts": int(k["reveal_ts"])}
    return None


def _outcome_moves(state: dict, outcome: Mapping, *, entries: Mapping, boundary: int,
                   reward_prior_kings: int) -> tuple[dict | None, set[str]]:
    """Apply ``outcome`` to ``state`` (``king`` / ``prior_kings``) in place:
    ``(swap | None, burned digests)``."""
    failed = {str(d) for d in outcome.get("failed") or []}
    survivor = outcome.get("survivor")
    king = state["king"]
    swap = None
    if survivor and not king.get("house") and str(king["digest"]) != str(survivor):
        rec = _king_rec(str(survivor), state.get("prior_kings") or [], entries,
                        outcome.get("kings")) \
            if str(survivor) != str(outcome.get("genesis")) else None
        if rec is not None:
            old = {k: king[k] for k in ("digest", "hotkey", "house", "reveal_ts") if k in king}
            state["king"] = {**rec, "house": False, "since_boundary": int(boundary)}
            rest = [p for p in state.get("prior_kings") or [] if str(p["digest"]) != rec["digest"]]
            state["prior_kings"] = ([old] + rest)[:max(0, int(reward_prior_kings))]
            swap = {"from": old["digest"], "to": rec["digest"]}
    court = [str(state["king"]["digest"])] + [str(p["digest"]) for p in state["prior_kings"]]
    burned = {d for d in court if d in failed}
    if str(survivor) == str(outcome.get("genesis")) and not state["king"].get("house"):
        # no crown stands: the throne never goes to the house; KING_D's slot burns
        burned.add(str(state["king"]["digest"]))
    return swap, burned


# ── the run record (enforce) ────────────────────────────────────────────────


def record(state: Mapping) -> dict | None:
    rec = state.get(RETRO_KEY) if isinstance(state, Mapping) else None
    return rec if isinstance(rec, dict) and rec.get("schema") == RETRO_SCHEMA else None


def pending(state: Mapping, cfg) -> bool:
    """The retro replay still has to run: ``enforce`` and no applied record."""
    rec = record(state)
    return enforced(cfg) and (rec is None or rec.get("state") == TESTING)


def begin(state: dict, cfg, boundary: int) -> dict | None:
    """The run record at the first ``enforce`` settlement (idempotent)."""
    if not enforced(cfg):
        return record(state)
    rec = record(state)
    if rec is None:
        rec = {"schema": RETRO_SCHEMA, "state": TESTING, "started_at": int(boundary),
               "attempts": [], "outcome": None, "burned": {}}
        state[RETRO_KEY] = rec
        log.warning("lane_d_disguise_retro begin boundary=%d", int(boundary))
    return rec


def evaluate(state: dict, *, outcome: Mapping, boundary: int) -> None:
    """Keep a complete replay's outcome in the run record (else the attempt)."""
    rec = record(state)
    if rec is None or rec.get("state") != TESTING:
        return
    att = {"boundary": int(boundary), "state": str(outcome.get("state")),
           "why": str(outcome.get("why") or "")}
    rec["attempts"] = (list(rec.get("attempts") or []) + [att])[-16:]
    if outcome.get("state") == D.COMPLETE:
        rec["outcome"] = _plain(dict(outcome))


def apply(state: dict, *, boundary: int, crowned: bool, reward_prior_kings: int,
          entries: Mapping | None = None) -> dict | None:
    """Apply a decided outcome once (module docstring). A crown at this very
    settlement makes the swap moot (the failed king is then the newest
    prior king, burned). Returns the swap ``{"from", "to"}`` or None."""
    rec = record(state)
    if rec is None or rec.get("state") != TESTING or not rec.get("outcome"):
        return None
    out = rec["outcome"]
    if crowned:
        probe = {"king": state["king"], "prior_kings": state.get("prior_kings") or []}
        court = [str(probe["king"]["digest"])] + [str(p["digest"]) for p in probe["prior_kings"]]
        burned = {d for d in court if d in set(out.get("failed") or [])}
        swap = None
    else:
        swap, burned = _outcome_moves(state, out, entries=entries or state.get("entries") or {},
                                      boundary=boundary, reward_prior_kings=reward_prior_kings)
    for d in sorted(set(out.get("failed") or []) | burned):
        rec["burned"][d] = REASON
    rec.update(state=APPLIED, applied_at=int(boundary), swap=swap,
               court_burned=sorted(burned))
    log.warning("lane_d_disguise_retro applied boundary=%d survivor=%s failed=%s swap=%s",
                int(boundary), str(out.get("survivor"))[:16],
                [str(d)[:16] for d in out.get("failed") or []], swap)
    return swap


def before_apply(ext: Mapping, boundary: int) -> dict:
    """Recovery: the run record as it stood before :func:`apply` at
    ``boundary`` (the outcome kept, so the same apply re-derives the
    persisted king and court)."""
    rec = json.loads(json.dumps(dict(ext)))
    if rec.get("applied_at") == int(boundary):
        for k in ("applied_at", "swap", "court_burned"):
            rec.pop(k, None)
        rec["state"] = TESTING
        rec["burned"] = {}
    return rec


def burned(state: Mapping) -> dict[str, str]:
    """``{digest: true reason}`` of every king whose court slot burns."""
    rec = record(state)
    return dict((rec or {}).get("burned") or {})


def extension(state: Mapping) -> dict | None:
    rec = record(state)
    return None if rec is None else json.loads(json.dumps(rec, allow_nan=False))


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return f if math.isfinite(f) else None
    return o


# ── the settlement step (settle_lane_d calls these) ─────────────────────────


def settlement_step(*, cfg, state: dict, boundary: int, block_hash, judged: Mapping,
                    pub: Mapping | None, public_scores: Mapping | None, crown_bar: float,
                    king_d: str, state_path, persisted: Mapping | None = None) -> dict | None:
    """The per-settlement work after the judge (``None`` when off). Shadow:
    the record (would-be verdicts, floor, retro) is logged and written beside
    the state; nothing else. Enforce: the same record, and the retro run
    record is begun and evaluated (applied later by :func:`apply`, before the
    court is built). Never raises under shadow."""
    mode = disguise_mode(cfg)
    if not disguise_on(cfg):
        return None
    dis_in = public_scores.get("disguise") if isinstance(public_scores, Mapping) else None
    rec: dict = {"schema": RECORD_SCHEMA, "mode": mode, "boundary": int(boundary),
                 "block_hash": None if block_hash is None else str(block_hash),
                 "crown_bar": float(crown_bar), "families": list(cfg.disguise_families),
                 "errors": dict((dis_in or {}).get("errors") or {})}
    try:
        if persisted is not None:
            # recovery: the persisted report is the record (shadow: nothing to do)
            ext = (persisted.get("extensions") or {}).get(RETRO_EXTENSION)
            if mode == "enforce" and isinstance(ext, dict) and ext.get("schema") == RETRO_SCHEMA:
                state[RETRO_KEY] = before_apply(ext, boundary)
            return rec
        if mode == "enforce":
            begin(state, cfg, boundary)
        if pub is None:
            rec["error"] = "no public half"
            return _finish(rec, state_path, mode)
        if pub.get("_copies") is not None:
            dpub = pub                         # enforce: the half the verdicts used
        else:
            from .lane_d_public import KEEP_DROP, public_record

            scored = sorted(set(judged.get("pub_scored") or ()))
            if not scored and mode == "enforce" and not pending(state, cfg):
                # nothing judged and the retro already applied: nothing to do
                # (dry run 2026-12-29: no "no judged model; retro" warning)
                rec["note"] = "no judged model; retro applied"
                return _finish(rec, state_path, mode)
            copies, why = select_copies(dis_in, scored, cfg=cfg, block_hash=str(block_hash),
                                        pub=pub) if scored else (None, "no judged model")
            if copies is None:
                # no would-be verdicts; the retro and the floor still use the
                # copies every chain model answered for
                rec["verdicts_error"] = why
                chain = chain_digests(crown_index(state_path))
                copies, why2 = (select_copies(dis_in, chain, cfg=cfg, block_hash=str(block_hash),
                                              pub=pub) if chain else (None, "no crown chain"))
                if copies is None:
                    rec["error"] = f"{why}; retro: {why2}"
                    if mode == "enforce":
                        evaluate(state, outcome={"state": D.INCOMPLETE, "why": rec["error"]},
                                 boundary=boundary)
                    return _finish(rec, state_path, mode)
                scored = []
            dpub = _pub_of(pub, dis_in, copies, scored, KEEP_DROP, public_record)
        rec["copies"] = dict(dpub.get("disguise") or {})
        if "verdicts_error" not in rec and judged.get("cohorts") and dpub["scores"]:
            rec["verdicts"] = _plain(shadow_verdicts(judged=judged, dpub=dpub, cfg=cfg,
                                                     crown_bar=crown_bar))
        rec["floor"] = _plain(floor_records(judged=judged, dpub=dpub, dis_in=dis_in, cfg=cfg,
                                            crown_bar=crown_bar, king_d=king_d,
                                            boundary=boundary))
        if mode == "shadow" or pending(state, cfg):
            idx = crown_index(state_path)
            out = replay(idx, dis_in=dis_in, copies=dpub["_copies"], cfg=cfg,
                         boundary=boundary)
            rec["retro"] = _plain(out)
            if out.get("state") == D.COMPLETE:
                rec["retro_would"] = would_court(state, out, int(cfg.reward_prior_kings))
            if mode == "enforce":
                evaluate(state, outcome=out, boundary=boundary)
        return _finish(rec, state_path, mode)
    except Exception as e:  # noqa: BLE001 — never fails a settlement (enforce: retried)
        log.warning("lane_d_disguise_failed boundary=%s %s: %s", boundary, type(e).__name__, e)
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
        if mode == "enforce":
            evaluate(state, outcome={"state": D.INCOMPLETE, "why": rec["error"]},
                     boundary=boundary)
        return _finish(rec, state_path, mode)


def _finish(rec: dict, state_path, mode: str) -> dict:
    log_record(rec)
    write_record(state_path, rec)
    return rec


def log_record(rec: Mapping) -> None:
    b, mode = rec.get("boundary"), rec.get("mode")
    if rec.get("error"):
        log.warning("lane_d_disguise mode=%s boundary=%s error=%s", mode, b, rec["error"])
    c = rec.get("copies") or {}
    if c:
        log.info("lane_d_disguise mode=%s boundary=%s copies=%s per_family=%s", mode, b,
                 c.get("families"), c.get("per_family"))
    for dg, v in sorted((rec.get("verdicts") or {}).items()):
        if v.get("status") != "judged":
            log.warning("lane_d_disguise_verdict mode=%s boundary=%s digest=%s status=%s", mode,
                        b, dg[:16], v.get("status"))
            continue
        log.info("lane_d_disguise_verdict mode=%s boundary=%s digest=%s king=%s signed_lcb=%s "
                 "signed_cleared=%s lcb=%.5f would_clear=%s would_hold=%s public_gain=%.5f "
                 "by_family=%s", mode, b, dg[:16], str(v["king_digest"])[:16],
                 v.get("signed_lcb"), v.get("signed_cleared"), v["lcb"], v["would_clear"],
                 v["would_hold"], v["public_gain"],
                 {k: round(x, 4) for k, x in (v.get("public_by_family") or {}).items()})
    fl = rec.get("floor") or {}
    for dg, v in sorted((fl.get("models") or {}).items()):
        log.info("lane_d_disguise_floor mode=%s boundary=%s digest=%s status=%s public_gain=%s "
                 "public_lcb=%s live_gain=%s combined_lcb=%s would_clear_floor=%s", mode, b,
                 dg[:16], v.get("status"), v.get("public_gain"), v.get("public_lcb"),
                 v.get("live_gain"), v.get("combined_lcb"), v.get("would_clear_floor"))
    r = rec.get("retro") or {}
    if r:
        for s in r.get("steps") or []:
            log.info("lane_d_disguise_retro_step mode=%s boundary=%s challenger=%s vs=%s "
                     "live=%s lcb=%s margin=%s wins=%s status=%s", mode, b,
                     str(s.get("challenger"))[:16], str(s.get("vs"))[:16], s.get("live"),
                     s.get("lcb"), s.get("margin"), s.get("wins"), s.get("status"))
        wo = rec.get("retro_would") or {}
        log.warning("lane_d_disguise_retro mode=%s boundary=%s state=%s survivor=%s failed=%s "
                    "would_king=%s would_burn=%s why=%s", mode, b, r.get("state"),
                    str(r.get("survivor"))[:16], [str(d)[:16] for d in r.get("failed") or []],
                    str(wo.get("king"))[:16], [str(d)[:16] for d in wo.get("burned") or []],
                    r.get("why") or "")


def write_record(state_path, rec: Mapping) -> Path | None:
    """``<record_dir>/<boundary>.json`` (atomic); ``None`` when it cannot be
    written (logged; never fails a settlement)."""
    d = record_dir(state_path)
    path = d / f"{int(rec['boundary'])}.json"
    tmp = d / f".{int(rec['boundary'])}.tmp"
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(_plain(dict(rec)), sort_keys=True, allow_nan=False),
                       encoding="utf-8")
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError) as e:
        log.warning("lane_d_disguise_write_failed %s (%s)", path, e)
        with contextlib.suppress(OSError):
            tmp.unlink()
        return None
    return path


__all__ = ["APPLIED", "BURN_LABEL", "COPY_PREFIX", "CROWNS_SCHEMA", "EXTENSION", "NO_CHAIN",
           "REASON", "RECORD_SCHEMA", "REQUEST_SCHEMA", "RETRO_EXTENSION", "RETRO_KEY",
           "RETRO_SCHEMA", "TESTING", "apply", "arrays", "before_apply", "begin",
           "build_disguised_windows", "burned", "chain_digests", "check_disguise_request",
           "copy_id", "crown_index", "disguise_mode", "disguise_on", "disguise_request",
           "disguised_pub", "enforced", "evaluate", "extension", "extension_record",
           "floor_digest", "floor_model", "floor_records", "pending", "record", "replay",
           "select_copies", "settlement_step", "shadow_verdicts", "spec_panel", "two_part",
           "would_court"]


def main(argv: list[str] | None = None) -> int:
    """``python -P -m cascade.validator.lane_d_disguise index --state PATH``:
    build (or refresh) the crown index cache beside a lane D state, outside
    the validator process, and print the chain (read-only on the reports)."""
    import argparse

    p = argparse.ArgumentParser(prog="lane_d_disguise")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("index", help="build the crown index cache and print the chain")
    q.add_argument("--state", required=True, help="the lane D state file (lane_d_state.json)")
    args = p.parse_args(argv)
    idx = crown_index(args.state)
    print(json.dumps({"through": idx["through"], "genesis": idx["genesis"],
                      "unreadable": idx["unreadable"],
                      "crowns": [{k: c[k] for k in ("challenger", "opponent", "block", "duel",
                                                    "margin", "signed_lcb")}
                                 for c in idx["crowns"]]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
