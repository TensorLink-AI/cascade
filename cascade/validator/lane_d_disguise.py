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
Owner 2026-12-31: with ``disguise_public_k = k >= 1`` the spec's
``families`` are ``k`` of them drawn from the block hash (:func:`public_families`,
public, no salt; the copy groups follow the spec, :func:`groups_of`), and
``disguise_families = []`` (only hidden groups) is allowed when
``disguise_hidden_k >= 1``.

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

THE DUEL RULE (owner 2026-12-29 ~12:00-13:40 UTC, docs/LANE_D.md "The duel
rule"): the statistic is in Timestral units and SIGNED as encoded rows
(:func:`cascade.shared.disguise.encode`, the real scores in
``extensions["disguise"]["real"]``), the bar is ``disguise_margin`` (the
effective crown bar must equal it: :func:`bar_problem`), the half pools the
hidden draws (``aug|<parent>|h<seed>.<j>``), a bar's unscored copy is its
loss, and the retro is a majority over ``disguise_retro_seeds`` seeds with
the registry frozen (:func:`freeze_problem`), an attempt cap and a crown
index that never drops a crown (:func:`replay_problem`).
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..eval.bootstrap import clamped_log_ratios, log_gain, parts_maxt_lcbs
from ..shared import aug_transforms as T
from ..shared import disguise as D
from ..shared import disguise_hidden as HD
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


class _Lazy:
    """A module imported on first use (owner 2027-01-01: crown integrity and
    its diagnostics cost a settlement nothing, not even an import, while no
    ``[lane_d.integrity]`` table is configured: the box heap budget)."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attr):
        import importlib

        return getattr(importlib.import_module(self._name), attr)


CI = _Lazy("cascade.shared.crown_integrity")
DG = _Lazy("cascade.shared.disguise_diag")


def _integrity_table(cfg) -> bool:
    return getattr(cfg, "integrity", None) is not None

REQUEST_SCHEMA = "lane-d-disguise-request/3"
RECORD_SCHEMA = "lane-d-disguise/2"
CROWNS_SCHEMA = "lane-d-disguise-crowns/1"
RETRO_SCHEMA = "lane-d-disguise-retro/1"
ENCODING = ("crps = mase = exp(min(s / max(s_T, 0.1 * max_bars s), 20) - 1), "
            "s = sqrt(crps * mase)")
RETRO_KEY = "disguise_retro"          # the state's run record
FAULTS_KEY = "disguise_bar_faults"    # {digest: enforce settlements with an unscored copy}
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


def disguise_request(cfg, *, contexts: Sequence[int], block_hash: str | None = None,
                     seeds: int = 1, env: Mapping[str, str] | None = None) -> dict | None:
    """The box's spec for one settlement (``None`` when off). ``hidden``
    (owner 2026-12-29 ~13:00): ``seeds`` salted draws of
    ``disguise_hidden_k`` private transforms (:mod:`cascade.shared.
    disguise_hidden`; ``seeds`` = ``disguise_retro_seeds`` while the retro
    replay runs, else 1), ``None`` when off or unavailable (``hidden_why``
    says why; box side only, never sent: :func:`host_spec`)."""
    if not disguise_on(cfg):
        return None
    ctx = max([int(c) for c in contexts] or [4096])
    m = floor_model(cfg)
    hidden, why = (None, "no block hash") if block_hash is None else HD.plan(
        cfg, block_hash=str(block_hash), seeds=max(1, int(seeds)), lane="lane_d", env=env)
    return {"schema": REQUEST_SCHEMA, "tag": AUG_TAG,
            "per_family": int(cfg.disguise_windows_per_family),     # 0 = all
            # owner 2026-12-31: disguise_public_k of the families, drawn from
            # the block hash (public, no salt); 0 = every family
            "families": list(public_families(cfg, block_hash)),
            "max_history": int(min(ctx, AUG_MAX_HISTORY)), "levels": "history",
            "honest": [m.pin()] if m is not None else [], "hidden": hidden,
            **({} if hidden is not None else {"hidden_why": str(why)})}


def host_spec(spec: Mapping) -> dict:
    """What the eval host is sent (the box-only ``hidden_why`` left out)."""
    return {k: v for k, v in spec.items() if k != "hidden_why"}


def hidden_seeds(spec: Mapping | None) -> int:
    """The hidden seeds a spec asked for (0: none)."""
    return HD.seed_count((spec or {}).get("hidden"))


def public_families(cfg, block_hash: str | None) -> tuple[str, ...]:
    """The public families of one settlement (owner 2026-12-31,
    :func:`cascade.shared.disguise.public_families`): ``disguise_public_k`` of
    ``disguise_families`` drawn from the block hash, every family when 0."""
    return D.public_families(tuple(cfg.disguise_families),
                             int(getattr(cfg, "disguise_public_k", 0) or 0),
                             block_hash=None if block_hash is None else str(block_hash),
                             lane="lane_d")


def spec_families(cfg, spec: Mapping | None) -> tuple[str, ...]:
    """The public families a settlement's spec asked the copies of (owner
    2026-12-31: the drawn ones); a spec without the field (older records,
    tests): every configured family. Never a family outside
    ``disguise_families``."""
    fams = (spec or {}).get("families")
    if not isinstance(fams, (list, tuple)):
        return tuple(cfg.disguise_families)
    conf = set(cfg.disguise_families)
    return tuple(str(f) for f in fams if str(f) in conf)


def groups_of(cfg, spec: Mapping | None) -> tuple[str, ...]:
    """The copy groups a settlement's half pools, each at the same count:
    the spec's public families (:func:`spec_families`; none when
    ``disguise_families = []``), then every hidden transform of every seed."""
    return spec_families(cfg, spec) + tuple(HD.labels((spec or {}).get("hidden")))


def all_groups_of(cfg, spec: Mapping | None) -> tuple[str, ...]:
    """:func:`groups_of` plus the confirmation draw's labels (what the eval
    host must score; owner 2027-01-01)."""
    return groups_of(cfg, spec) + tuple(HD.confirm_labels((spec or {}).get("hidden")))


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
    # owner 2026-12-31: no public family is allowed when hidden draws are asked
    fams = D.check_families(spec.get("families"), allow_empty=True)
    if not fams and spec.get("hidden") is None:
        raise ValueError("disguise spec: no public family and no hidden draw")
    if spec.get("hidden") is not None:
        HD.check_spec(spec["hidden"])
    sg = spec.get("score_groups")
    if sg is not None and (not isinstance(sg, list) or not sg
                           or not all(isinstance(g, str) for g in sg)):
        raise ValueError("disguise spec score_groups must be a non-empty list of groups")
    if spec.get("real_guard_k") is not None:
        # owner 2026-12-31: the real-data guard's raw parents (lane_d_real_guard)
        from ..shared.disguise_real_guard import check_real_guard_k

        check_real_guard_k(spec["real_guard_k"])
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
                            levels: str = "history", hidden: Mapping | None = None
                            ) -> list[dict]:
    """Up to ``per_family`` copies per family (0: every parent; ``window_id``
    order), at most one per (parent, family): the parents (the kept public
    windows) in :func:`~.lane_d_aug.parent_rank` order, a parent the family
    cannot copy skipped. ``tsmix`` partners are the other parents of the
    same dataset and channel count. Deterministic in (parents, block hash,
    per_family, families, max_history, levels); a (parent, family) copy is
    the aug guard's copy of that parent under that family (same seed, same
    ``levels``). ``hidden`` (owner 2026-12-29 ~13:00, a spec's hidden
    draws): every seed's private copies too (:func:`cascade.shared.
    disguise_hidden.build`: at most one per parent per seed, history levels,
    a transform not declared history-only refused), id ``aug|<parent>|h<seed>.<j>``."""
    fams = D.check_families(families, allow_empty=hidden is not None)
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
    if hidden is not None:
        from .lane_d_aug import _series_id

        if levels != "history":
            raise ValueError("hidden disguises need levels=\"history\"")
        out += HD.build(parents, hidden, copy_id=copy_id,
                        horizon_of=lambda p: int(np.shape(p["target"])[-1]),
                        max_history=int(max_history), min_finite_history=MIN_FINITE_HISTORY,
                        max_draws=MAX_DRAWS, dataset_key=dataset_key, series_id=_series_id,
                        per_transform=int(per_family))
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
                  pub: Mapping, stats: dict | None = None) -> tuple[list[dict] | None, str]:
    """``(copies, why)``: the copies every verdict and the retro of the
    settlement use (``[{window_id, parent, source, family, aug_family,
    group, seed}]``, ``window_id`` order; ``seed`` None for a public
    family, else the hidden seed), or ``(None, why)``. The candidates are the
    copies EVERY digest of ``digests`` AND the reference (Timestral, the
    statistic's unit) was asked and answered for, whose parent is a kept
    public window of the same source and dataset, and whose reference score
    is finite and positive (owner 2026-12-29 ~13:00: a copy without one is
    dropped); per group (:func:`groups_of`) the first ``n`` by parent rank,
    ``n`` the smallest group's count. ``stats`` (owner 2027-01-01, the
    coverage diagnostic, record only): filled with ``"coverage"``
    (:func:`cascade.shared.disguise_diag.coverage`) once the usable copies
    are known; the selection is unchanged."""
    ref = floor_digest(cfg)
    if ref is None:
        return None, "no reference (disguise_floor_reference)"
    tabs = []
    for dg in digests:
        t = reply_table(dis_in, dg)
        if t is None:
            return None, f"no disguised scores for {dg[:16]}"
        tabs.append(t)
    if not tabs:
        return None, "no digest to score"
    rt = reply_table(dis_in, ref)
    if rt is None:
        return None, f"no disguised scores for the reference {ref}"
    groups = groups_of(cfg, (dis_in or {}).get("spec"))
    if not groups:
        return None, "no copy group (no public family, no hidden draw)"
    pubs = set(spec_families(cfg, (dis_in or {}).get("spec")))
    # owner 2027-01-01 (crown integrity): the confirmation draw's copies are
    # gathered beside (never in) the verdict's groups, only when asked
    conf_g = set(HD.confirm_labels(((dis_in or {}).get("spec") or {}).get("hidden")))
    pos = pub["_pos"]
    # the confirmation's parents: a reserved share of the kept public windows
    # (block-hash rank), never a verdict copy's parent (disjoint)
    reserved = confirm_parents(pub, block_hash, share=CI.of(cfg).confirm_share) \
        if conf_g else set()
    wins = pub["windows"]
    ids = set(tabs[0])
    for t in tabs[1:]:
        ids &= set(t)
    ids &= set(rt)
    meta: dict[str, dict] = {}
    bands: dict[str, object] = {}
    by_grp: dict[str, list[str]] = {}
    for cid in sorted(ids):
        r = tabs[0][cid]
        par, fam = str(r.get("parent")), str(r.get("aug_family"))
        i = pos.get(par)
        if i is None or cid != copy_id(par, fam) or (D.group_of(fam) not in groups
                                                     and D.group_of(fam) not in conf_g):
            continue
        if not (fam in pubs or D.is_hidden(fam)):
            continue
        if conf_g and ((par in reserved) != (D.group_of(fam) in conf_g)):
            continue                          # a verdict copy on a reserved parent, or v.v.
        w = wins[i]
        if str(r.get("source")) != w["source"] or str(r.get("family")) != w["family"]:
            continue
        x = rt[cid]
        if not _finite(x.get("crps"), x.get("mase")) or not bool(
                D.reference_ok([float(x["crps"])], [float(x["mase"])])[0]):
            continue
        g = D.group_of(fam)
        meta[cid] = {"window_id": cid, "parent": par, "source": w["source"],
                     "family": w["family"], "aug_family": fam, "group": g,
                     "seed": D.hidden_seed(fam) if D.is_hidden(fam) else None}
        if stats is not None:
            bands[cid] = w.get("band")
        by_grp.setdefault(g, []).append(cid)
    keep = D.equal_family_ids(by_grp, groups,
                              rank=lambda c: parent_rank(block_hash, meta[c]["parent"]),
                              min_per_family=int(cfg.disguise_min_per_family))
    if stats is not None:
        stats["coverage"] = _coverage(meta, bands, by_grp, keep, groups)
        if conf_g and keep is not None:
            # parents DISJOINT from the verdict's by construction (reserved)
            stats["confirm_copies"] = sorted(
                (meta[c] for g in sorted(conf_g) for c in by_grp.get(g) or ()),
                key=lambda m: m["window_id"])
    if keep is None:
        counts = {g: len(by_grp.get(g) or ()) for g in groups}
        return None, f"too few copies per group {counts} (< {cfg.disguise_min_per_family})"
    return sorted((meta[c] for g in groups for c in keep[g]), key=lambda m: m["window_id"]), ""


def confirm_parents(pub: Mapping, block_hash: str, *, share: float) -> set[str]:
    """Owner 2027-01-01 (crown integrity): the kept public windows reserved
    for the confirmation draw, the first ``share`` of them in the
    ``sha256(block hash, confirm, window id)`` rank (public inputs only: every
    replay reserves the same ones)."""
    import hashlib

    ids = sorted(str(w["window_id"]) for w in pub.get("windows") or ())
    n = int(math.ceil(float(share) * len(ids)))
    rank = sorted(ids, key=lambda i: hashlib.sha256(
        f"{block_hash}|{CI.CONFIRM_TAG}|{i}".encode()).hexdigest())
    return set(rank[:n])


def _coverage(meta: Mapping, bands: Mapping, by_grp: Mapping, keep: Mapping | None,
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


def seed_copies(copies: Sequence[Mapping], seed: int) -> list[dict]:
    """The copies one seed is judged on: the public families' plus that
    hidden seed's (``window_id`` order)."""
    return [dict(c) for c in copies if c.get("seed") is None or int(c["seed"]) == int(seed)]


def n_seeds(copies: Sequence[Mapping]) -> int:
    """The seeds a selection holds (1 when it has no hidden copy)."""
    got = {int(c["seed"]) for c in copies if c.get("seed") is not None}
    return max(1, len(got))


def arrays(dis_in: Mapping | None, dg: str, copies: Sequence[Mapping], *,
           allow_nan: bool = False):
    """``dg``'s ``(crps, mase)`` on ``copies``: ``None`` (no reply / a copy
    missing: infrastructure), ``False`` (a score not finite: the model's).
    ``allow_nan`` (a bar, whose unscored copies are its loss): NaN in place
    of a non-finite score, never ``False``."""
    t = reply_table(dis_in, dg)
    if t is None or any(c["window_id"] not in t for c in copies):
        return None
    rows = [t[c["window_id"]] for c in copies]
    ok = [_finite(r.get("crps"), r.get("mase")) for r in rows]
    if not all(ok) and not allow_nan:
        return False
    return (np.asarray([float(r["crps"]) if g else np.nan for r, g in zip(rows, ok,
                                                                         strict=True)]),
            np.asarray([float(r["mase"]) if g else np.nan for r, g in zip(rows, ok,
                                                                         strict=True)]))


def disguised_pub(pub: Mapping, dis_in: Mapping | None, *, cfg, block_hash: str,
                  digests: Sequence[str], bars: Sequence[str] = ()) -> dict:
    """The settlement's public half on the disguised copies (``enforce``;
    the module docstring): a ``pub`` record of the same shape as
    :func:`~.lane_d._public_half`'s, so the judge, the report and a released
    checker read it unchanged. Its scores are the ENCODED rows (owner
    2026-12-29 ~13:00, :func:`cascade.shared.disguise.encode`): the
    judge's clamped log-ratio of two of them is the Timestral-units
    statistic, re-derived exactly by a released checker; the real CRPS / MASE
    ride ``extensions["disguise"]``. The verdicts use seed 0 (the public
    families + this settlement's hidden draw). ``bars`` (KING_D, the house):
    a copy a bar did not score is signed as its loss (``encode`` blame;
    owner review 2026-12-29: a king's own fault never stops the lane). Raises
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
    spec = (dis_in or {}).get("spec") or {}
    if int(getattr(cfg, "disguise_hidden_k", 0) or 0) > 0 and not hidden_seeds(spec):
        raise LaneDPublicError("public_missing", "disguised public half: no hidden draw ("
                                                 "disguise_hidden_k > 0)")
    st: dict = {}
    copies, why = select_copies(dis_in, digests, cfg=cfg, block_hash=block_hash, pub=pub,
                                stats=st if _integrity_table(cfg) else None)
    if copies is None:
        raise LaneDPublicError("public_missing", f"disguised public half: {why}")
    out = _pub_of(pub, dis_in, seed_copies(copies, 0), digests, KEEP_DROP, public_record,
                  ref=floor_digest(cfg), bars=bars)
    out["_all_copies"] = copies
    out["_coverage"] = st.get("coverage")      # owner 2027-01-01: crown integrity
    if st.get("confirm_copies"):
        # owner 2027-01-01 (crown integrity): the confirmation draw's copies in
        # the verdict's own encoded units (box side only; never signed)
        out["_confirm"] = _pub_of(pub, dis_in, st["confirm_copies"], digests, KEEP_DROP,
                                  public_record, ref=floor_digest(cfg), bars=bars)
    return out


def _pub_of(pub, dis_in, copies, digests, keep_drop, public_record, *, ref: str,
            bars: Sequence[str] = ()) -> dict:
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
    rt = reply_table(dis_in, ref) or {}
    r_c = np.asarray([float(rt[c["window_id"]]["crps"]) for c in copies], dtype=np.float64)
    r_m = np.asarray([float(rt[c["window_id"]]["mase"]) for c in copies], dtype=np.float64)
    scores: dict[str, dict] = {}
    real_scores: dict[str, dict] = {}
    real: dict[str, dict] = {}
    for dg in digests:
        t = reply_table(dis_in, dg) or {}
        cs, ms = [], []
        for c in copies:
            r = t.get(c["window_id"]) or {}
            ok = _finite(r.get("crps"), r.get("mase"))
            cs.append(float(r["crps"]) if ok else float("nan"))
            ms.append(float(r["mase"]) if ok else float("nan"))
        real[dg] = {"crps": cs, "mase": ms}
    # the unit's floor scale: the BARS' score only (re-audit N1, 2026-12-29:
    # KING_D and the house; a challenger or a third entrant never moves it)
    bar_list = [dg for dg in digests if dg in set(bars)]
    scale = D.models_scale([(np.asarray(real[d]["crps"]), np.asarray(real[d]["mase"]))
                            for d in bar_list]) if bar_list else None
    blamed: dict[str, int] = {}
    for dg in digests:
        cs, ms = real[dg]["crps"], real[dg]["mase"]
        blame = dg in set(bars)
        ec, em = D.encode(cs, ms, r_c, r_m, scale, blame=blame)
        if blame:
            blamed[dg] = int(sum(1 for c, m in zip(cs, ms, strict=True)
                                 if not (math.isfinite(c) and math.isfinite(m))))
        per: dict[str, list] = {}
        rper: dict[str, list] = {}
        for i, c in enumerate(copies):
            per.setdefault(c["source"], []).append(
                {"window_id": c["window_id"], "family": c["family"],
                 "crps": float(ec[i]), "mase": float(em[i])})
            rper.setdefault(c["source"], []).append(
                {"window_id": c["window_id"], "family": c["family"], "crps": cs[i],
                 "mase": ms[i]})
        scores[dg] = per
        real_scores[dg] = rper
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

    grp_n: dict[str, int] = {}
    for c in copies:
        grp_n[c["group"]] = grp_n.get(c["group"], 0) + 1
    # every reader that is not the verdict (the aug guards, the adaptive
    # guard) reads REAL scores: the same half with the real CRPS / MASE
    view = {"draws": pub["draws"], "dropped": dropped, "windows": windows,
            "scores": real_scores, "record": None, "balanced": set(), "cells": cells,
            "keep": pub.get("keep"), "_pos": {w["window_id"]: i for i, w in enumerate(windows)},
            "_copies": list(copies)}
    return {"_real_view": view,
            "draws": pub["draws"], "dropped": dropped, "windows": windows, "scores": scores,
            "record": record, "balanced": set(), "cells": cells, "keep": pub.get("keep"),
            "_pos": {w["window_id"]: i for i, w in enumerate(windows)},
            "disguise": {"families": dict(sorted(grp_n.items())),
                         "per_family": min(grp_n.values()) if grp_n else 0,
                         "parents": len({c["parent"] for c in copies})},
            "_copies": list(copies), "_real": real, "_blamed": blamed,
            "_ref": {"digest": ref, "crps": r_c.tolist(), "mase": r_m.tolist()}}


def extension_record(dpub: Mapping, cfg) -> dict:
    """``extensions["disguise"]`` of an enforce report (never consensus):
    the copy counts, the rule, and the REAL scores behind the encoded public
    rows (owner 2026-12-29 ~13:00: ``real.models[digest]`` and
    ``real.reference`` in ``window_ids`` order; :func:`decode_problems`
    re-encodes them to the signed rows)."""
    ref = dict(dpub.get("_ref") or {})
    return {"schema": RECORD_SCHEMA, "mode": disguise_mode(cfg),
            "families": list(cfg.disguise_families), **dict(dpub.get("disguise") or {}),
            "id_form": "aug|<parent window id>|<family or h<seed>.<j>>",
            "parents_dropped_as": "public_cell_balance (not judged)",
            "rule": {"statistic": "clip(y_o - y_c, +-log 2), y = min(s / d, R) - 1, "
                                  "d = max(s_T, ref_floor * max_bars s)",
                     "reference": ref.get("digest"), "ratio_cap": D.RATIO_CAP,
                     "ref_floor": D.REF_FLOOR,
                     "clip": D.X_CLIP, "margin": float(cfg.disguise_margin)},
            "encoding": ENCODING,
            "real": {"window_ids": [str(w["window_id"]) for w in dpub.get("windows") or []],
                     "reference": {"crps": ref.get("crps"), "mase": ref.get("mase")},
                     "models": {dg: {k: [None if not math.isfinite(float(x)) else float(x)
                                         for x in v[k]] for k in ("crps", "mase")}
                                for dg, v in (dpub.get("_real") or {}).items()},
                     # the bars: the floor's scale, and whose unscored copies
                     # are signed as their loss
                     "bars": sorted(dpub.get("_blamed") or {}),
                     "blamed": sorted(dpub.get("_blamed") or {}),
                     "bar_faults": dict(sorted((dpub.get("_blamed") or {}).items()))}}


def decode_problems(report: Mapping) -> list[str]:
    """Our own audit's decode of an enforce report's encoded public rows
    (:func:`cascade.shared.disguise.encoded_rows_problems`)."""
    return D.encoded_rows_problems(report)


# ── statistics ──────────────────────────────────────────────────────────────


def _x(bar: tuple, mem: tuple, floor: float) -> np.ndarray:
    return clamped_log_ratios(np.asarray(bar[0]), np.asarray(bar[1]), np.asarray(mem[0]),
                              np.asarray(mem[1]), floor=floor)


def _family_gains(x: np.ndarray, copies: Sequence[Mapping]) -> dict[str, float]:
    out = {}
    lab = np.asarray([D.group_of(c["aug_family"]) for c in copies], dtype=object)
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
    confirmation draw's copies (its own HMAC tag, reserved parents disjoint
    from the verdict's, the groups that reuse an implicated transform left
    out, equalised). Errors are recorded per digest (the caller maps them to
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
        return {"error": "no confirmation copies (the draw is off, or none scored)",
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
    return {"lcb": float(r["lcb"]), "point": float(r["gain"]), "groups": ng,
            "per_group": per, "excluded": excluded}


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
    by_b = dict(names)
    # owner review 2026-12-29: an unreadable crown is RE-SCANNED on every call
    # (the replay is incomplete while any is left: replay_problem), and an I/O
    # error never advances ``through`` (a transient read must not drop a crown)
    retry = sorted({int(b) for b in idx.get("unreadable") or []})
    idx["unreadable"] = []
    for b in retry:
        name = by_b.get(b)
        got, c = ("io", None) if name is None else _scan_one(rdir, name, b)
        if got == "crown":
            _add_crown(idx, c)
            changed = True
        elif got == "skip":
            changed = True
        else:
            idx["unreadable"].append(b)
        changed = changed or got != "io"
    for b, name in names:
        if b <= int(idx["through"]) or (through is not None and b > int(through)):
            continue
        got, c = _scan_one(rdir, name, b)
        if got == "io":
            idx["unreadable"].append(b)      # retried next call; ``through`` stops here
            changed = True
            break
        changed = True
        idx["through"] = b
        if got == "crown":
            _add_crown(idx, c)
        elif got == "bad":
            idx["unreadable"].append(b)
    idx["unreadable"] = sorted(set(idx["unreadable"]))
    if changed:
        try:
            d.mkdir(parents=True, exist_ok=True)
            tmp = d / ".crowns.tmp"
            tmp.write_text(json.dumps(idx, sort_keys=True, allow_nan=False), encoding="utf-8")
            os.replace(tmp, cache)
        except (OSError, ValueError) as e:
            log.warning("lane_d_disguise crown_index write failed (%s)", e)
    return idx


def _scan_one(rdir: Path, name: str, b: int) -> tuple[str, dict | None]:
    """One signed report: ``("skip", None)`` (no crown), ``("crown", c)``,
    ``("bad", None)`` (unparseable: kept unreadable) or ``("io", None)`` (a
    read failed: retried, the scan stops)."""
    try:
        raw = (rdir / name).read_bytes()
    except OSError:
        return "io", None
    if not _CROWNED_RE.search(raw):
        return "skip", None
    try:
        rep = json.loads(raw)
        del raw
        res = [r for r in (rep.get("gate") or {}).get("results") or []
               if str(r.get("digest")) == str(rep["crowned"])]
        held = (res[0].get("held_from") or {}) if res else {}
        duel = rep
        if held.get("boundary") is not None and int(held["boundary"]) != b:
            try:
                duel = json.loads((rdir / f"lane_d_report_{int(held['boundary'])}.json")
                                  .read_text(encoding="utf-8"))
            except OSError:
                return "io", None
        c = _crown_of(rep, duel)
        if c is None:
            return "bad", None
        c["hotkey"] = rep["king_after"].get("hotkey")
        c["reveal_ts"] = rep["king_after"].get("reveal_ts")
        return "crown", c
    except (ValueError, KeyError, TypeError, StopIteration) as e:
        log.warning("lane_d_disguise crown_index: report %d unreadable (%s)", b,
                    type(e).__name__)
        return "bad", None


def _add_crown(idx: dict, c: dict) -> None:
    crowns = [x for x in idx["crowns"] if int(x["block"]) != int(c["block"])] + [c]
    crowns.sort(key=lambda x: int(x["block"]))
    idx["crowns"] = crowns
    if crowns and crowns[0].get("opponent_house"):
        idx["genesis"] = crowns[0]["opponent"]
    elif idx.get("genesis") is None and c.get("opponent_house"):
        idx["genesis"] = c["opponent"]


def replay_problem(idx: Mapping, king_d: str | None, *, king_house: bool = False
                   ) -> str | None:
    """Why the crown chain cannot be replayed yet (owner review 2026-12-29):
    an unreadable crown report, KING_D missing from the chain (its crown
    would be lost and it would be swapped out as a PAID prior king), and
    (re-audit N4) crowns without a house genesis, or a miner KING_D with no
    crown chain at all (a pruned or rebuilt report store): never a partial
    chain, never a burned KING_D."""
    if idx.get("unreadable"):
        return f"unreadable crown reports {list(idx['unreadable'])[:4]} (re-scanned)"
    if idx.get("crowns") and not idx.get("genesis"):
        return "crowns but no house genesis (pruned reports?)"
    if not idx.get("crowns"):
        return None if king_house else "a miner KING_D but no crown chain"
    if king_d is not None and str(king_d) not in chain_digests(idx):
        return f"KING_D {str(king_d)[:16]} is not in the crown chain"
    return None


def chain_digests(idx: Mapping) -> list[str]:
    """Every chain model: the genesis house, then each crowned king (once)."""
    out = [] if not idx.get("genesis") else [str(idx["genesis"])]
    for c in idx.get("crowns") or []:
        for d in (str(c["opponent"]), str(c["challenger"])):
            if d not in out:
                out.append(d)
    return out


def replay(idx: Mapping, *, dis_in: Mapping | None, copies: Sequence[Mapping], cfg,
           boundary: int, keep: set | frozenset = frozenset()) -> dict:
    """The chain walked under the rule on this settlement's copies (module
    docstring); ``walk``'s record plus ``genesis`` and the settings. Owner
    2026-12-29 ~13:00: each step is judged on EVERY seed of ``copies`` (the
    public families + that seed's hidden draw; one seed when there is no
    hidden copy) in Timestral units against ``disguise_margin``; the crown
    stands on a majority of seeds (``>= 2/3``). Owner review 2026-12-29: the
    surviving king's unscored copies are its loss (blame, never a retry); a
    chained live half carries the chain's own sampling variance
    (:func:`cascade.shared.disguise.widen_lcb`); ``keep`` (the attempt cap
    reached for a cause that is not the king's own): a step with an
    unscorable challenger or king keeps its ORIGINAL verdict (the crown
    stands) instead of leaving the replay incomplete."""
    crowns = list(idx.get("crowns") or [])
    genesis = idx.get("genesis")
    if not crowns or genesis is None:
        return {"state": D.COMPLETE, "survivor": genesis, "steps": [], "passed": [],
                "failed": [], "genesis": genesis, "note": "no crown chain"}
    floor, w = float(cfg.window_ratio_floor), float(cfg.public_weight)
    margin = float(cfg.disguise_margin)
    xl = {i: _x(c["bar"], c["chal"], floor) for i, c in enumerate(crowns)}
    key = {id(c): i for i, c in enumerate(crowns)}
    R = D.chained_means(crowns, genesis=str(genesis),
                        live_mean=lambda c: float(np.mean(xl[key[id(c)]])))
    paths = D.chain_paths(crowns, genesis=str(genesis))
    # re-audit N7: each duel's live mean with its windows clustered by source
    var_of = {str(c["challenger"]): D.cluster_var_of_mean(xl[i], c["clusters"])
              for i, c in enumerate(crowns)}
    ref = floor_digest(cfg)
    seeds = list(range(n_seeds(copies)))
    per_seed = {j: seed_copies(copies, j) for j in seeds}
    cl_pub = {j: [f"{c['source']}|{c['family']}" for c in per_seed[j]] for j in seeds}
    cache: dict[tuple[str, int], object] = {}

    def arr(dg, j):
        if (dg, j) not in cache:
            cache[(dg, j)] = arrays(dis_in, dg, per_seed[j])
        return cache[(dg, j)]

    def judge(c: Mapping, king: str) -> dict:
        ch = str(c["challenger"])
        if ch in keep or king in keep:
            return {"status": D.JUDGED, "wins": True, "kept": "unscorable: original verdict",
                    "margin": margin, "duel": int(c["duel"]), "seeds": [], "n_seeds": 0,
                    "seeds_won": 0, "live": D.LIVE_EXACT if king == str(c["opponent"])
                    else D.LIVE_CHAINED}
        i = key[id(c)]
        exact = king == str(c["opponent"])
        shift = 0.0 if exact else float(R[str(c["opponent"])] - R[king])
        x_live = xl[i] + shift
        extra_sd = 0.0 if exact else (1.0 - w) * math.sqrt(D.shift_var(
            paths, var_of, str(c["opponent"]), king))
        runs = []
        for j in seeds:
            a_k, a_c, a_r = arr(king, j), arr(ch, j), arr(str(ref), j)
            if a_c is None:
                return {"status": D.RETRY, "why": f"no disguised scores for {ch[:16]}"}
            if a_c is False:
                return {"status": D.CRASH, "reason": "challenger_fault:disguised"}
            if a_k is None:
                return {"status": D.RETRY, "why": f"no disguised scores for king {king[:16]}"}
            if a_k is False:
                # the surviving king's own fault: its unscored copies are its loss
                a_k = arrays(dis_in, king, per_seed[j], allow_nan=True)
            if not isinstance(a_r, tuple):
                return {"status": D.RETRY, "why": "no usable reference scores"}
            xp = D.timestral_x(a_k, a_c, a_r)
            st = two_part(x_live, c["clusters"], xp, cl_pub[j], w=w, alpha=float(cfg.alpha),
                          B=int(cfg.bootstrap_B),
                          seed=f"lane-d-disguise-retro/2:{int(boundary)}:{ch}:{king}:{j}")
            if extra_sd > 0.0:
                st["lcb_unwidened"] = st["lcb"]
                st["lcb"] = D.widen_lcb(st["gain"], st["lcb"], extra_sd,
                                        alpha=float(cfg.alpha))
            won = bool(st["lcb"] >= margin and st["live_gain"] > 0.0
                       and st["public_gain"] > 0.0)
            runs.append({"seed": j, "wins": won, "lcb": st["lcb"], "gain": st["gain"],
                         "live_gain": st["live_gain"], "public_gain": st["public_gain"],
                         "public_by_family": _family_gains(xp, per_seed[j]),
                         "n_public": int(xp.size)})
        wins = D.majority([r["wins"] for r in runs])
        return {"status": D.JUDGED, "wins": bool(wins),
                "live": D.LIVE_EXACT if exact else D.LIVE_CHAINED,
                "live_shift": shift, "live_shift_sd": extra_sd, "margin": margin,
                "duel": int(c["duel"]),
                "signed_margin": float(c["margin"]),
                "signed_lcb": float(c["signed_lcb"]), "seeds": runs,
                "seeds_won": int(sum(r["wins"] for r in runs)), "n_seeds": len(runs),
                "lcb": float(np.median([r["lcb"] for r in runs])),
                "n_live": int(x_live.size)}

    got = D.walk(crowns, genesis=str(genesis), judge=judge)
    got.update(genesis=str(genesis), public_weight=w, n_crowns=len(crowns),
               n_copies=len(copies), n_seeds=len(seeds), margin=margin,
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


# owner review 2026-12-29 (the schema trap): EVERY run record schema of this
# family is accepted, past and future, so a release that bumps it never re-runs
# an applied retro or un-burns its slots
RETRO_SCHEMA_PREFIX = "lane-d-disguise-retro/"


def record(state: Mapping) -> dict | None:
    rec = state.get(RETRO_KEY) if isinstance(state, Mapping) else None
    return rec if isinstance(rec, dict) and str(rec.get("schema") or "").startswith(
        RETRO_SCHEMA_PREFIX) else None


def pending(state: Mapping, cfg) -> bool:
    """The retro replay still has to run: ``enforce`` and no applied record."""
    rec = record(state)
    return enforced(cfg) and (rec is None or rec.get("state") == TESTING)


# ── the retro's pinned copies and its reply cache (re-audit N3) ─────────────

PIN_SCHEMA = "lane-d-disguise-retro-pin/1"
_CODE_FILES = ("validator/lane_d_aug.py", "validator/lane_d_disguise.py",
               "validator/lane_d_inputs.py", "eval/lane_d_forecasts.py",
               "shared/aug_transforms.py", "shared/aug_registry.py",
               "shared/disguise_hidden.py", "shared/disguise.py", "eval/lane_d_scorer.py")
_CODE_VERSION: list[str] = []


def code_version() -> str:
    """sha256 of the code that builds and scores the copies (re-audit N7: a
    cached reply from other code is never reused)."""
    if not _CODE_VERSION:
        import hashlib

        root = Path(__file__).resolve().parents[1]
        h = hashlib.sha256(b"lane-d-disguise-code/1")
        for rel in _CODE_FILES:
            with contextlib.suppress(OSError):
                h.update(rel.encode() + b"\0" + (root / rel).read_bytes())
        _CODE_VERSION.append(h.hexdigest())
    return _CODE_VERSION[0]


def _pin_path(state_path) -> Path:
    return record_dir(state_path) / "retro_pin.json"


def _retro_cache_dir(state_path) -> Path:
    return record_dir(state_path) / "retro_replies"


def clear_retro_pin(state_path) -> None:
    """Drop the retro's pin and its cached replies (the retro is over, or its
    copies are lost)."""
    import shutil

    if state_path is None:
        return
    with contextlib.suppress(OSError):
        _pin_path(state_path).unlink()
    with contextlib.suppress(OSError):
        (record_dir(state_path) / WORK_FILE).unlink()     # the measured work is of these copies
    shutil.rmtree(_retro_cache_dir(state_path), ignore_errors=True)


def retro_pin(state_path, cfg, *, boundary: int, block_hash: str, draws, keep, cap: int,
              horizon: int, armed) -> dict:
    """The retro's copies, PINNED to its first boundary (re-audit N3): its
    public draws, block hash, keep rule and ``disguise_retro_seeds``-seed
    spec, made once (fresh at that boundary) and reused by every later step
    until the retro is over. ``{"error"}`` when the hidden draw is missing
    (no pin is made). The salt is only read here, once."""
    p = _pin_path(state_path)
    mode = disguise_mode(cfg)
    with contextlib.suppress(OSError, ValueError):
        got = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(got, dict) and got.get("schema") == PIN_SCHEMA:
            if got.get("mode") == mode:
                return got
            # re-audit 4 (L-4/N1): a mode change starts a fresh run (enforce
            # never inherits shadow's pin, replies or fails.json)
            log.warning("lane_d_disguise_retro_repin boundary=%s cause=mode %s->%s",
                        boundary, got.get("mode"), mode)
            clear_retro_pin(state_path)
    spec = disguise_request(cfg, contexts=armed, block_hash=block_hash,
                            seeds=int(getattr(cfg, "disguise_retro_seeds", 1) or 1))
    if spec is None:
        return {"error": "disguise off"}
    if int(getattr(cfg, "disguise_hidden_k", 0) or 0) > 0 and spec.get("hidden") is None:
        return {"error": f"no hidden draw ({spec.get('hidden_why')})"}
    pin = {"schema": PIN_SCHEMA, "mode": mode, "boundary": int(boundary),
           "block_hash": str(block_hash),
           "draws": draws, "keep": keep, "cap": int(cap), "horizon": int(horizon),
           "spec": host_spec(spec)}
    d = p.parent
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / ".retro_pin.tmp"
    tmp.write_text(json.dumps(pin, sort_keys=True, default=_plain_default), encoding="utf-8")
    os.replace(tmp, p)
    log.warning("lane_d_disguise_retro_pinned boundary=%s seeds=%d", boundary,
                hidden_seeds(pin["spec"]))
    return json.loads(p.read_text(encoding="utf-8"))


def _plain_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o).__name__)


def retro_fails(state_path) -> dict:
    """``{digest: consecutive steps its eval-host calls failed}`` (re-audit 3,
    H1-r): the inputs ask those LAST and stop at the cap."""
    with contextlib.suppress(OSError, ValueError):
        got = json.loads((_retro_cache_dir(state_path) / "fails.json").read_text(
            encoding="utf-8"))
        if isinstance(got, dict):
            return {str(k): int(v) for k, v in got.items()}
    return {}


def retro_fails_store(state_path, fails: Mapping) -> None:
    d = _retro_cache_dir(state_path)
    with contextlib.suppress(OSError, TypeError, ValueError):
        d.mkdir(parents=True, exist_ok=True)
        (d / "fails.json").write_text(json.dumps(dict(fails), sort_keys=True),
                                      encoding="utf-8")


def retro_cache_key(pin: Mapping, digest: str, context: int, groups) -> str:
    import hashlib

    body = {"pin": [pin["boundary"], pin["block_hash"]],
            "spec": json.dumps(pin["spec"], sort_keys=True), "digest": str(digest),
            "context": int(context), "groups": [str(g) for g in groups],
            "code": code_version()}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def retro_cache_load(state_path, key: str) -> dict | None:
    with contextlib.suppress(OSError, ValueError):
        got = json.loads((_retro_cache_dir(state_path) / f"{key}.json").read_text(
            encoding="utf-8"))
        if isinstance(got, dict) and got.get("ok"):
            return got
    return None


def retro_cache_store(state_path, key: str, reply: Mapping) -> None:
    d = _retro_cache_dir(state_path)
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / f".{key}.tmp"
        tmp.write_text(json.dumps(dict(reply), sort_keys=True), encoding="utf-8")
        os.replace(tmp, d / f"{key}.json")
    except (OSError, TypeError, ValueError) as e:
        log.warning("lane_d_disguise_retro_cache_write_failed %s", type(e).__name__)


def pseudo_pub(dis_r: Mapping) -> dict:
    """The pinned boundary's kept parents, as the copies' rows name them (the
    retro's own half; the settlement's public half is another draw)."""
    seen: dict[str, dict] = {}
    for rep in ((dis_r or {}).get("replies") or {}).values():
        for r in rep.get("rows") or []:
            par = str(r.get("parent"))
            if par not in seen:
                seen[par] = {"window_id": par, "source": str(r.get("source")),
                             "family": str(r.get("family"))}
    wins = [seen[k] for k in sorted(seen)]
    return {"windows": wins, "_pos": {w["window_id"]: i for i, w in enumerate(wins)}}


def _shadow_doc(state_path) -> tuple[Path, dict]:
    p = record_dir(state_path) / "retro_shadow.json"
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        doc = {}
    return p, doc if isinstance(doc, dict) else {}


def shadow_retro_wanted(state_path, cfg, boundary: int | None) -> bool:
    """Owner review 2026-12-29 (GPU budget): the SHADOW retro runs at the
    first shadow settlement (retried until it completes), then once every
    ``disguise_retro_shadow_every`` settlements when > 0 (0, the default:
    never again). Read only (the inputs and the settle ask the same)."""
    if disguise_mode(cfg) != "shadow" or state_path is None:
        return False
    _p, doc = _shadow_doc(state_path)
    if doc.get("ok_boundary") is None:
        return True
    if boundary is not None and int(doc["ok_boundary"]) == int(boundary):
        return True                                   # a re-call of the same settlement
    every = int(getattr(cfg, "disguise_retro_shadow_every", 0) or 0)
    seen = {int(b) for b in doc.get("seen") or [] if boundary is None or int(b) != int(boundary)}
    return every > 0 and len(seen) >= every


def shadow_retro_mark(state_path, boundary: int, *, complete: bool) -> None:
    """A shadow settlement seen (``complete``: the retro ran to the end)."""
    p, doc = _shadow_doc(state_path)
    if complete:
        doc = {"ok_boundary": int(boundary), "seen": []}
        for f in ("retro_shadow_tries.json", "retro_shadow_wall.json", WORK_FILE):
            with contextlib.suppress(OSError):     # re-audit 3 (L-a): a fresh run's counters
                (record_dir(state_path) / f).unlink()
        clear_retro_pin(state_path)                # re-audit 4 (N1): and fresh copies
    else:
        doc = {**doc, "seen": sorted({*[int(b) for b in doc.get("seen") or []],
                                      int(boundary)})[-10_000:]}
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.parent / ".retro_shadow.tmp"
        tmp.write_text(json.dumps(doc, sort_keys=True), encoding="utf-8")
        os.replace(tmp, p)
    except OSError as e:
        log.warning("lane_d_disguise_shadow_mark_failed %s", type(e).__name__)


def retro_runs(state: Mapping, cfg, *, state_path=None, boundary: int | None = None) -> bool:
    """Whether this settlement runs the retro replay: enforce until applied;
    shadow when :func:`shadow_retro_wanted`."""
    return pending(state, cfg) or shadow_retro_wanted(state_path, cfg, boundary)


def retro_seeds(state: Mapping, cfg, *, state_path=None, boundary: int | None = None) -> int:
    """The hidden seeds a settlement draws (owner 2026-12-29 ~13:00):
    ``disguise_retro_seeds`` when the retro replay runs (:func:`retro_runs`),
    else 1."""
    if retro_runs(state, cfg, state_path=state_path, boundary=boundary):
        return int(getattr(cfg, "disguise_retro_seeds", 1) or 1)
    return 1


def bar_problem(cfg, tenure: int) -> str | None:
    """Why the EFFECTIVE config cannot sign the rule (owner review
    2026-12-29), else ``None``: a released checker clears at ITS crown bar
    (``crown_bar(tenure)`` from the signed params) with ITS per-window clamp
    (``window_ratio_floor``), so the rule's bar must be exactly
    ``disguise_margin`` and the clamp exactly the +-log 2 clip."""
    bar = float(cfg.crown_bar(int(tenure)))
    if not math.isclose(bar, float(cfg.disguise_margin), rel_tol=0.0, abs_tol=1e-12):
        return (f"crown bar {bar} at tenure {int(tenure)} != disguise_margin "
                f"{float(cfg.disguise_margin)} (set d_margin_start = d_margin = "
                f"disguise_margin)")
    if not math.isclose(math.log(1.0 / float(cfg.window_ratio_floor)), D.X_CLIP,
                        rel_tol=0.0, abs_tol=1e-12):
        return f"window_ratio_floor {cfg.window_ratio_floor} != 0.5 (the +-log 2 clip)"
    return None


def hold_problem(cfg, tenure: int, dis_in: Mapping | None) -> str | None:
    """Why an ENFORCE settlement holds its duels (re-audit N5): the effective
    crown bar / clamp is not the rule's (:func:`bar_problem`), or the rule's
    hidden draw is missing. ``None`` off / shadow or when the rule can run."""
    if not enforced(cfg):
        return None
    why = bar_problem(cfg, tenure)
    if why:
        return why
    spec = (dis_in or {}).get("spec") or {}
    if int(getattr(cfg, "disguise_hidden_k", 0) or 0) > 0 and not hidden_seeds(spec):
        return f"no hidden draw ({spec.get('hidden_why') or dis_in and dis_in.get('skipped')})"
    return None


def freeze_problem(state: dict | None, cfg, spec: Mapping) -> str | None:
    """Owner review 2026-12-29: the private registry is FROZEN for the retro.
    The enforce run record keeps the registry sha256 of its first attempt
    (signed with the run record in ``extensions["disguise_retro"]``); a later
    attempt under another registry is refused (``None`` = fine). Shadow
    (``state`` None) only records the hash."""
    if int(getattr(cfg, "disguise_hidden_k", 0) or 0) <= 0:
        return None
    sha = (spec.get("hidden") or {}).get("registry_sha256")
    if not sha:
        return "no hidden draw"
    rec = record(state) if state is not None else None
    if rec is None:
        return None
    pinned = rec.get("registry_sha256")
    if pinned is None:
        rec["registry_sha256"] = str(sha)
        return None
    if str(pinned) != str(sha):
        return f"private registry changed mid-retro ({str(pinned)[:12]} -> {str(sha)[:12]})"
    return None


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
           "why": str(outcome.get("why") or ""),
           "draw_commitment": outcome.get("draw_commitment")}
    rec["attempts"] = (list(rec.get("attempts") or []) + [att])[-16:]
    if outcome.get("state") != D.COMPLETE:
        rec["tries"] = int(rec.get("tries") or 0) + 1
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


# reaudit 1159e L-b: the signed ``extensions["disguise_retro"]`` carries the run
# record's documented keys only (all public: boundaries, block-hash pins, the
# draw commitment, counts; recovery restores the record from it, so every key
# the run record has is listed); anything else stays off the signed report
RETRO_EXTENSION_KEYS = frozenset({"schema", "state", "started_at", "attempts", "outcome",
                                  "burned", "tries", "wall", "counters", "applied_at",
                                  "swap", "court_burned", "registry_sha256"})


def extension(state: Mapping) -> dict | None:
    rec = record(state)
    if rec is None:
        return None
    extra = sorted(set(rec) - RETRO_EXTENSION_KEYS)
    if extra:
        log.warning("lane_d_disguise_retro_extension dropped unknown keys %s", extra)
    return json.loads(json.dumps({k: v for k, v in rec.items() if k in RETRO_EXTENSION_KEYS},
                                 allow_nan=False))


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


def _stuck(boundary, cause: str, **kw) -> dict:
    """An incomplete retro, ALERTED every time (re-audit N2)."""
    log.error("lane_d_disguise_retro_stuck boundary=%s cause=%s %s", boundary, cause,
              " ".join(f"{k}={v}" for k, v in kw.items()))
    return {"state": D.INCOMPLETE, "survivor": None, "steps": [], "passed": [],
            "failed": [], "why": f"retro refused: {cause}", "cause": cause.split(":")[0]}


def _counters(state: dict | None, state_path, mode: str) -> dict:
    """The retro's attempt counters (``infra_streak``, ``infra_total``,
    ``king_tries``): in the enforce run record, else (shadow) beside the
    state (:func:`_save_counters`)."""
    if mode == "enforce":
        rec = record(state or {})
        return rec.setdefault("counters", {}) if rec is not None else {}
    p = record_dir(state_path) / "retro_shadow_tries.json"
    with contextlib.suppress(OSError, ValueError):
        got = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(got, dict):
            return got
    return {}


def retro_tries(state: Mapping, cfg, state_path) -> dict:
    """``{digest: tries}`` so far (the inputs skip kings kept past the cap)."""
    mode = "enforce" if enforced(cfg) else "shadow"
    return dict((_counters(dict(state), state_path, mode).get("king_tries")) or {})


def _save_counters(state_path, mode: str, c: Mapping) -> None:
    if mode == "enforce":
        return
    p = record_dir(state_path) / "retro_shadow_tries.json"
    with contextlib.suppress(OSError, TypeError, ValueError):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dict(c), sort_keys=True), encoding="utf-8")


MAX_REPINS = 2                     # re-audit 4 (N3): fresh copies at most twice per run


def wall_steps(state: dict | None, state_path, mode: str, boundary: int) -> int:
    """Re-audit 4 (the global backstop): how many settlements after its FIRST
    one this retro run has reached, ``boundary`` included. An append-only
    list of the run's boundaries (enforce: the run record's ``wall``, never
    in ``counters``; shadow: ``retro_shadow_wall.json``, dropped when the run
    completes), so no counter reset and no re-pin can move it."""
    b = int(boundary)
    if mode == "enforce":
        rec = record(state or {})
        if rec is None:
            return 0
        seen = sorted({*[int(x) for x in rec.get("wall") or []], b})
        rec["wall"] = seen
    else:
        p = record_dir(state_path) / "retro_shadow_wall.json"
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = {}
        seen = sorted({*[int(x) for x in (doc or {}).get("seen") or []], b})
        with contextlib.suppress(OSError, TypeError, ValueError):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"seen": seen}), encoding="utf-8")
    return sum(1 for x in seen if x > seen[0] and x <= b)


WORK_FILE = "retro_work.json"


def retro_work(state_path) -> dict:
    """Reaudit 1159e M4: the retro's measured work after its last step
    (:meth:`.lane_d_inputs.LaneDInputs._retro_half`): ``calls_left`` (chunk
    calls still to score), ``sec_per_call`` (measured), ``fresh`` (calls
    scored that step), ``pin`` (the pinned boundary)."""
    with contextlib.suppress(OSError, ValueError, TypeError):
        got = json.loads((record_dir(state_path) / WORK_FILE).read_text(encoding="utf-8"))
        if isinstance(got, dict):
            return got
    return {}


def retro_work_store(state_path, doc: Mapping) -> None:
    p = record_dir(state_path) / WORK_FILE
    with contextlib.suppress(OSError, TypeError, ValueError):
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.parent / ".retro_work.tmp"
        tmp.write_text(json.dumps(dict(doc), sort_keys=True), encoding="utf-8")
        os.replace(tmp, p)


def steps_needed(cfg, work: Mapping) -> int:
    """How many more steps the measured work needs (>= 1)."""
    budget = max(1.0, float(getattr(cfg, "disguise_retro_step_seconds", 2400) or 2400))
    spc = float(work.get("sec_per_call") or 0.0)
    left = int(work.get("calls_left") or 0)
    if left <= 0:
        return 1
    per = max(1, int(budget // spc)) if spc > 0 else left
    return max(1, -(-left // per))


def wall_extended(cfg, state_path, n: int, *, state: Mapping | None = None,
                  mode: str = "enforce") -> bool:
    """Reaudit 1159e M4: past ``disguise_retro_max_boundaries`` the wall
    waits while the run is making steady progress (its last step scored
    something and the run never re-pinned its copies) and its measured
    remaining work fits before the HARD wall (twice the configured one): an
    honest slow eval host is never walled into the status quo, a stuck or
    churning one still is, and nothing waits forever."""
    wall = int(getattr(cfg, "disguise_retro_max_boundaries", 4) or 4)
    work = retro_work(state_path)
    if n < wall or not work or int(work.get("fresh") or 0) <= 0:
        return False
    if state is None and mode == "enforce":
        with contextlib.suppress(OSError, ValueError, TypeError):
            state = json.loads(Path(state_path).read_text(encoding="utf-8"))
    if len(_counters(dict(state or {}), state_path, mode).get("pins") or []) > 1:
        return False                                  # a re-pinned run is not steady
    return n + steps_needed(cfg, work) - 1 < 2 * wall


def wall_peek(state_path, mode: str, boundary: int) -> int:
    """:func:`wall_steps` read only (the inputs, before the settlement step:
    reaudit 1159e M1 residual)."""
    b = int(boundary)
    try:
        if mode == "enforce":
            st = json.loads(Path(state_path).read_text(encoding="utf-8"))
            rec = record(st or {})
            prior = [int(x) for x in (rec or {}).get("wall") or []] if rec else []
            if rec is None:
                return 0
        else:
            doc = json.loads((record_dir(state_path) / "retro_shadow_wall.json").read_text(
                encoding="utf-8"))
            prior = [int(x) for x in (doc or {}).get("seen") or []]
    except (OSError, ValueError, TypeError):
        return 0
    seen = sorted({*prior, b})
    return sum(1 for x in seen if x > seen[0] and x <= b)


def wall_outcome(*, cfg, state: dict | None, state_path, mode: str, boundary: int,
                 king_d: str) -> dict | None:
    """The status quo once the retro reaches ``disguise_retro_max_boundaries``
    settlements after its first (CRIT ``lane_d_disguise_retro_stuck
    cause=wall``), else None; past it, a run still making measured progress
    that fits before twice that is not walled yet (:func:`wall_extended`,
    reaudit 1159e M4). Never raises: an unreadable chain still keeps every
    original verdict."""
    wall = int(getattr(cfg, "disguise_retro_max_boundaries", 4) or 4)
    try:
        n = wall_steps(state, state_path, mode, boundary)
    except Exception as e:  # noqa: BLE001 — the wall itself never stalls
        log.error("lane_d_disguise_retro_wall_failed %s", type(e).__name__)
        return None
    if n < wall:
        return None
    if wall_extended(cfg, state_path, n, state=state, mode=mode):
        log.warning("lane_d_disguise_retro_wall_extended boundary=%s n=%d wall=%d (hard %d): "
                    "the run is making progress (%s)", boundary, n, wall, 2 * wall,
                    {k: retro_work(state_path).get(k) for k in ("calls_left", "sec_per_call",
                                                                 "fresh")})
        return None
    try:
        idx = crown_index(state_path)
    except Exception:  # noqa: BLE001
        idx = {}
    log.error("lane_d_disguise_retro_stuck boundary=%s cause=wall: %d settlement(s) since the "
              "run began (wall %d); every undecided crown keeps its original verdict",
              boundary, n, wall)
    return status_quo(idx, king_d, f"wall: {n} settlements (max {wall})")


def status_quo(idx: Mapping, king_d: str, why: str) -> dict:
    """A COMPLETE retro that changes nothing (coordinator policy 2026-12-29,
    "never stall, never burn for a cause that is not the king's"): every
    crown keeps its original verdict, KING_D stays, nothing burns."""
    crowns = [str(c["challenger"]) for c in idx.get("crowns") or []]
    return {"state": D.COMPLETE, "survivor": str(king_d), "steps": [],
            "passed": list(dict.fromkeys(crowns)), "failed": [],
            "genesis": idx.get("genesis"), "status_quo": str(why)}


def run_retro(*, cfg, state: dict, mode: str, boundary: int, public_scores, king_d: str,
              state_path) -> dict:
    """:func:`_run_retro` under the wall (re-audit 4). Re-audit 5 (M1): a
    step whose scoring is COMPLETE is replayed even at the wall; the wall's
    status quo replaces only an outcome that is not complete."""
    wall = wall_outcome(cfg=cfg, state=state, state_path=state_path, mode=mode,
                        boundary=boundary, king_d=king_d)
    dis_r = (public_scores or {}).get("disguise_retro") if isinstance(public_scores,
                                                                      Mapping) else None
    if wall is not None and not (isinstance(dis_r, Mapping) and dis_r.get("complete")):
        return wall
    try:
        out = _run_retro(cfg=cfg, state=state, mode=mode, boundary=boundary,
                         public_scores=public_scores, king_d=king_d, state_path=state_path)
    except Exception:
        if wall is not None:
            return wall
        raise
    return wall if wall is not None and out.get("state") != D.COMPLETE else out


def _run_retro(*, cfg, state: dict, mode: str, boundary: int, public_scores, king_d: str,
               state_path) -> dict:
    """The retro replay on its PINNED copies (re-audits N2/N3/N4 and 2).
    A retro never stalls forever and never fails a crown for a cause that is
    not the king's own (coordinator policy 2026-12-29):

    * a house KING_D with no crown chain: complete, nothing to replay;
    * infrastructure (nothing asked, a pin error, a registry change, a chain
      problem, a copy / seed mismatch): retried and alerted; after 2 in a row
      the copies are re-pinned fresh; past ``disguise_retro_max_attempts``
      the retro completes with every original verdict (:func:`status_quo`);
    * a chain king the eval host keeps failing to score (a non-miner code),
      or recorded absent (no armed context): one try per step; past the cap
      it is UNSCORABLE and keeps its original verdict (CRIT alert), and the
      replay goes on without it;
    * only the king's OWN faults (a typed miner fault, non-finite copies)
      fail its crown."""
    cap = int(getattr(cfg, "disguise_retro_max_attempts", 8))
    cnt = _counters(state, state_path, mode)
    idx = crown_index(state_path)
    king_house = bool((state.get("king") or {}).get("house"))
    if not idx.get("crowns") and not idx.get("unreadable") and king_house:
        return {"state": D.COMPLETE, "survivor": idx.get("genesis") or str(king_d),
                "steps": [], "passed": [], "failed": [], "genesis": idx.get("genesis"),
                "note": "no crown chain (a house KING_D): nothing to replay"}

    dis_r = (public_scores or {}).get("disguise_retro") if isinstance(public_scores,
                                                                      Mapping) else None
    # re-audit 4 (N3): every pin this run used, never reset; past 2 re-pins
    # the run completes with the status quo
    pin0 = (dis_r or {}).get("pin") if isinstance(dis_r, Mapping) else None
    if isinstance(pin0, Mapping):
        key = f"{pin0.get('boundary')}:{pin0.get('block_hash')}"
        pins = list(cnt.get("pins") or [])
        if key not in pins:
            cnt["pins"] = (pins + [key])[-64:]
    repins = max(0, len(cnt.get("pins") or []) - 1)
    if repins > MAX_REPINS:
        _save_counters(state_path, mode, cnt)
        log.error("lane_d_disguise_retro_stuck boundary=%s cause=repins: %d re-pins (max %d); "
                  "the retro completes with every original verdict", boundary, repins,
                  MAX_REPINS)
        return status_quo(idx, king_d, f"re-pinned {repins} times")

    def infra(cause: str, **kw) -> dict:
        cnt["infra_streak"] = int(cnt.get("infra_streak", 0)) + 1
        cnt["infra_total"] = int(cnt.get("infra_total", 0)) + 1
        if cnt["infra_streak"] >= 2:
            clear_retro_pin(state_path)              # fresh copies next step
        _save_counters(state_path, mode, cnt)
        if cnt["infra_total"] >= cap:
            log.error("lane_d_disguise_retro_stuck boundary=%s cause=cap: %s; the retro "
                      "completes with every original verdict", boundary, cause)
            return status_quo(idx, king_d, f"infra past the cap: {cause}")
        return _stuck(boundary, cause, infra=f"{cnt['infra_total']}/{cap}", **kw)

    if not isinstance(dis_r, Mapping):
        return infra("no retro scores asked")
    if dis_r.get("error"):
        return infra(f"pin:{dis_r['error']}")
    spec = dis_r.get("spec") or {}
    frozen = freeze_problem(state if mode == "enforce" else None, cfg, spec)
    if frozen is not None:
        return infra(f"registry:{frozen}")
    why = replay_problem(idx, king_d, king_house=king_house)
    if why is not None:
        return infra(f"chain:{why}")
    absent = dict(dis_r.get("absent") or {})
    if "*" in absent:
        return infra(f"models:{absent['*']}")
    kt = cnt.setdefault("king_tries", {})
    errors = dict(dis_r.get("errors") or {})
    chain = chain_digests(idx)
    replies = dis_r.get("replies") or {}
    ref = str(floor_digest(cfg))
    # a king (or the reference) the eval host failed to score this step, or
    # recorded absent: one try; past the cap it is unscorable (original verdict)
    for d in sorted({d for d in dis_r.get("pending") or [] if d in errors} | set(absent)):
        if int(kt.get(d, 0)) < cap:              # re-audit 3: never past the cap
            kt[d] = int(kt.get(d, 0)) + 1
    keep = {d for d in chain if d not in replies and int(kt.get(d, 0)) >= cap}
    _save_counters(state_path, mode, cnt)
    if ref not in replies and int(kt.get(ref, 0)) >= cap:
        log.error("lane_d_disguise_retro_stuck boundary=%s cause=cap: the reference cannot "
                  "be scored; the retro completes with every original verdict", boundary)
        return status_quo(idx, king_d, "reference unscorable past the cap")
    genesis = str(idx.get("genesis"))
    if genesis in keep:
        log.error("lane_d_disguise_retro_stuck boundary=%s cause=cap: the genesis cannot be "
                  "scored; every original verdict stands", boundary)
        return status_quo(idx, king_d, "genesis unscorable past the cap")
    waiting = [d for d in [*chain, ref] if d not in replies and d not in keep]
    if waiting:
        failing = [d for d in waiting if d in errors or d in absent]
        if failing:
            return _stuck(boundary, "unscored:eval host failures or absent kings",
                          tries={d[:16]: kt.get(d, 0) for d in failing}, cap=cap)
        if "fresh" in dis_r and not int(dis_r.get("fresh") or 0):
            # re-audit 4 (N1): nothing newly scored this step (a model never
            # asked) is infrastructure, never "progress"
            return infra("unasked:nothing scored this step",
                         pending=[str(d)[:16] for d in waiting])
        log.warning("lane_d_disguise_retro_progress boundary=%s pending=%s", boundary,
                    [str(d)[:16] for d in waiting])
        # re-audit 3 (L-a): scoring makes progress: the infra streak starts
        # over; re-audit 4 (N3): the total only while the run never re-pinned
        cnt["infra_streak"] = 0
        if repins == 0:
            cnt["infra_total"] = 0
        _save_counters(state_path, mode, cnt)
        return {"state": D.INCOMPLETE, "survivor": None, "steps": [], "passed": [],
                "failed": [], "why": "retro scoring in progress", "cause": "progress",
                "pending": waiting}
    if keep:
        log.error("lane_d_disguise_retro_stuck boundary=%s cause=cap: unscorable kings keep "
                  "their original verdict %s", boundary, [d[:16] for d in sorted(keep)])
    answered = [d for d in chain if d in replies]
    pin = dis_r.get("pin") or {}
    ppub = pseudo_pub(dis_r)
    copies, why = select_copies(dis_r, answered, cfg=cfg,
                                block_hash=str(pin.get("block_hash")), pub=ppub)
    if copies is None:
        return infra(f"copies:{why}")
    want = int(cfg.disguise_retro_seeds) if int(cfg.disguise_hidden_k) > 0 else 1
    if n_seeds(copies) < want:
        return infra(f"copies:{n_seeds(copies)} hidden seed(s) of {want}")
    out = replay(idx, dis_in=dis_r, copies=copies, cfg=cfg, boundary=int(pin.get(
        "boundary", boundary)), keep=keep)
    if out.get("state") != D.COMPLETE:
        return infra(f"replay:{out.get('why')}")
    cnt["infra_streak"] = cnt["infra_total"] = 0
    _save_counters(state_path, mode, cnt)
    out["registry_sha256"] = (spec.get("hidden") or {}).get("registry_sha256")
    out["draw_commitment"] = HD.commitment(spec.get("hidden"))
    out["pinned_boundary"] = pin.get("boundary")
    out["kept_unscorable"] = sorted(keep)
    return out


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
    if not math.isclose(float(crown_bar), float(cfg.disguise_margin), rel_tol=0.0,
                        abs_tol=1e-12) or not math.isclose(
            math.log(1.0 / float(cfg.window_ratio_floor)), D.X_CLIP, rel_tol=0.0,
            abs_tol=1e-12):
        # shadow: what would refuse an enforce settlement (bar_problem)
        rec["enforce_blocker"] = (f"signed crown bar {float(crown_bar)} / window_ratio_floor "
                                  f"{cfg.window_ratio_floor} != disguise_margin "
                                  f"{float(cfg.disguise_margin)} / 0.5")
        log.warning("lane_d_disguise_enforce_blocker boundary=%s %s", boundary,
                    rec["enforce_blocker"])
    try:
        if persisted is not None:
            # recovery: the persisted report is the record (shadow: nothing to do)
            ext = (persisted.get("extensions") or {}).get(RETRO_EXTENSION)
            if mode == "enforce" and isinstance(ext, dict) \
                    and str(ext.get("schema") or "").startswith(RETRO_SCHEMA_PREFIX):
                state[RETRO_KEY] = before_apply(ext, boundary)
            return rec
        if mode == "enforce":
            begin(state, cfg, boundary)
        if retro_runs(state, cfg, state_path=state_path, boundary=boundary):
            # re-audit 4: the global backstop, before anything that can fail
            wall = wall_outcome(cfg=cfg, state=state, state_path=state_path, mode=mode,
                                boundary=boundary, king_d=king_d)
            if wall is not None:
                dr = (public_scores or {}).get("disguise_retro") \
                    if isinstance(public_scores, Mapping) else None
                if isinstance(dr, Mapping) and dr.get("complete"):
                    # re-audit 5 (M1): this step's complete scores are used
                    wall = run_retro(cfg=cfg, state=state, mode=mode, boundary=boundary,
                                     public_scores=public_scores, king_d=king_d,
                                     state_path=state_path)
                return _retro_done(rec, wall, state=state, cfg=cfg, mode=mode,
                                   boundary=boundary, state_path=state_path)
        if pub is None:
            rec["error"] = "no public half"
            return _finish(rec, state_path, mode)
        spec0 = (dis_in or {}).get("spec") or {}
        if int(cfg.disguise_hidden_k) > 0 and not hidden_seeds(spec0):
            # owner review 2026-12-29: the rule needs its hidden draw; never a
            # public-only stand-in (enforce: the retro waits; shadow: nothing)
            rec["error"] = f"no hidden draw ({spec0.get('hidden_why') or 'not asked'})"
            if mode == "enforce":
                evaluate(state, outcome={"state": D.INCOMPLETE, "why": rec["error"]},
                         boundary=boundary)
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
            st: dict = {}
            copies, why = select_copies(dis_in, scored, cfg=cfg, block_hash=str(block_hash),
                                        pub=pub, stats=st if _integrity_table(cfg) else None) \
                if scored else (None, "no judged model")
            if copies is None:
                # no would-be verdicts (nothing judged, e.g. while the retro is
                # pending): the retro runs on its own pinned copies (run_retro)
                rec["verdicts_error"] = why
                if retro_runs(state, cfg, state_path=state_path, boundary=boundary):
                    out = run_retro(cfg=cfg, state=state, mode=mode, boundary=boundary,
                                    public_scores=public_scores, king_d=king_d,
                                    state_path=state_path)
                    rec["retro"] = _plain(out)
                    if out.get("state") == D.COMPLETE:
                        rec["retro_would"] = would_court(state, out,
                                                         int(cfg.reward_prior_kings))
                    if mode == "enforce":
                        evaluate(state, outcome=out, boundary=boundary)
                    else:
                        shadow_retro_mark(state_path, boundary,
                                          complete=out.get("state") == D.COMPLETE)
                return _finish(rec, state_path, mode)
            # the same bar set as enforce (re-audit 2, M5): KING_D only
            bars = {str(king_d)}
            dpub = _pub_of(pub, dis_in, seed_copies(copies, 0), scored, KEEP_DROP,
                           public_record, ref=str(floor_digest(cfg)), bars=sorted(bars))
            dpub["_all_copies"] = copies
            dpub["_coverage"] = st.get("coverage")
        rec["copies"] = dict(dpub.get("disguise") or {})
        if dpub.get("_coverage"):
            # owner 2027-01-01: the settlement's copy coverage (record only)
            rec["coverage"] = _plain(dict(dpub["_coverage"]))
            log.info("lane_d_disguise_coverage mode=%s boundary=%s %s", mode, boundary,
                     DG.coverage_line(rec["coverage"]))
        faults = {d: n for d, n in (dpub.get("_blamed") or {}).items() if n}
        if faults:
            # owner review 2026-12-29: a bar's unscored copies count as its
            # loss (signed); a strike per settlement is kept and alerted
            rec["bar_faults"] = faults
            if mode == "enforce":
                st = state.setdefault(FAULTS_KEY, {})
                for d in faults:
                    st[d] = int(st.get(d, 0)) + 1
            log.warning("lane_d_disguise_bar_fault boundary=%s %s", boundary,
                        {d[:16]: n for d, n in faults.items()})
        rec["seeds"] = n_seeds(dpub.get("_all_copies") or dpub["_copies"])
        rec["rule_margin"] = float(cfg.disguise_margin)
        why_h = ((dis_in or {}).get("spec") or {}).get("hidden_why")
        if why_h:
            rec["hidden_why"] = str(why_h)
        hp = HD.pool_of(((dis_in or {}).get("spec") or {}).get("hidden"))
        if hp is not None:
            # owner 2027-01-01: the eligibility pool in force (rule + salted
            # commitment; never a name or a size); unsigned record only
            rec["hidden_pool"] = hp
        if "verdicts_error" not in rec and judged.get("cohorts") and dpub["scores"]:
            # owner 2026-12-29 ~13:00: the rule's bar is disguise_margin
            rec["verdicts"] = _plain(shadow_verdicts(judged=judged, dpub=dpub, cfg=cfg,
                                                     crown_bar=float(cfg.disguise_margin)))
            # owner 2027-01-01: leave-one-family-out on the verdicts that pass
            # or sit within one point of the bar (record only, reduced B; only
            # with a [lane_d.integrity] table: the box heap budget)
            lofo = lofo_records(judged=judged, dpub=dpub, cfg=cfg,
                                crown_bar=float(cfg.disguise_margin), verdicts=rec["verdicts"]) \
                if _integrity_table(cfg) else {}
            if lofo:
                rec["lofo"] = _plain(lofo)
                for dg, x in sorted(lofo.items()):
                    if dg.startswith("_"):
                        continue
                    log.info("lane_d_disguise_lofo mode=%s boundary=%s digest=%s %s", mode,
                             boundary, dg[:16], DG.lofo_line(x))
        rec["floor"] = _plain(floor_records(judged=judged, dpub=dpub, dis_in=dis_in, cfg=cfg,
                                            crown_bar=crown_bar, king_d=king_d,
                                            boundary=boundary))
        if str(getattr(cfg, "disguise_real_guard", "off") or "off") != "off":
            # owner 2026-12-31: the real-data guard, shadow only (lane_d_real_guard)
            from .lane_d_real_guard import record_into

            record_into(rec, judged=judged, dpub=dpub, dis_in=dis_in,
                        public_scores=public_scores, cfg=cfg, king_d=king_d,
                        block_hash=block_hash, boundary=boundary)
        if retro_runs(state, cfg, state_path=state_path, boundary=boundary):
            out = run_retro(cfg=cfg, state=state, mode=mode, boundary=boundary,
                            public_scores=public_scores, king_d=king_d,
                            state_path=state_path)
            rec["retro"] = _plain(out)
            if out.get("state") == D.COMPLETE:
                rec["retro_would"] = would_court(state, out, int(cfg.reward_prior_kings))
            if mode == "enforce":
                evaluate(state, outcome=out, boundary=boundary)
            else:
                shadow_retro_mark(state_path, boundary,
                                  complete=out.get("state") == D.COMPLETE)
        elif mode == "shadow":
            shadow_retro_mark(state_path, boundary, complete=False)
        return _finish(rec, state_path, mode)
    except Exception as e:  # noqa: BLE001 — never fails a settlement (enforce: retried)
        log.warning("lane_d_disguise_failed boundary=%s %s: %s", boundary, type(e).__name__, e)
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
        wall = None
        if retro_runs(state, cfg, state_path=state_path, boundary=boundary):
            wall = wall_outcome(cfg=cfg, state=state, state_path=state_path, mode=mode,
                                boundary=boundary, king_d=king_d)
        if wall is not None:
            return _retro_done(rec, wall, state=state, cfg=cfg, mode=mode,
                               boundary=boundary, state_path=state_path)
        if mode == "enforce":
            evaluate(state, outcome={"state": D.INCOMPLETE, "why": rec["error"]},
                     boundary=boundary)
        return _finish(rec, state_path, mode)


def _retro_done(rec: dict, out: Mapping, *, state: dict, cfg, mode: str, boundary: int,
                state_path) -> dict:
    """A complete retro outcome reached outside :func:`run_retro` (the wall)."""
    rec["retro"] = _plain(dict(out))
    with contextlib.suppress(Exception):
        rec["retro_would"] = would_court(state, out, int(cfg.reward_prior_kings))
    if mode == "enforce":
        evaluate(state, outcome=out, boundary=boundary)
    else:
        shadow_retro_mark(state_path, boundary, complete=True)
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
    if rec.get("real_guard"):
        from .lane_d_real_guard import log_lines

        log_lines(rec)
    r = rec.get("retro") or {}
    if r:
        for s in r.get("steps") or []:
            log.info("lane_d_disguise_retro_step mode=%s boundary=%s challenger=%s vs=%s "
                     "live=%s lcb=%s margin=%s seeds_won=%s/%s wins=%s status=%s", mode, b,
                     str(s.get("challenger"))[:16], str(s.get("vs"))[:16], s.get("live"),
                     s.get("lcb"), s.get("margin"), s.get("seeds_won"), s.get("n_seeds"),
                     s.get("wins"), s.get("status"))
        wo = rec.get("retro_would") or {}
        log.warning("lane_d_disguise_retro mode=%s boundary=%s state=%s survivor=%s failed=%s "
                    "would_king=%s would_burn=%s why=%s", mode, b, r.get("state"),
                    str(r.get("survivor"))[:16], [str(d)[:16] for d in r.get("failed") or []],
                    str(wo.get("king"))[:16], [str(d)[:16] for d in wo.get("burned") or []],
                    r.get("why") or "")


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
           "RETRO_SCHEMA", "TESTING", "apply", "arrays", "bar_problem", "before_apply", "begin",
           "build_disguised_windows", "burned", "chain_digests", "check_disguise_request",
           "copy_id", "crown_index", "decode_problems", "disguise_mode", "disguise_on",
           "disguise_request", "disguised_pub", "enforced", "evaluate", "extension",
           "extension_record", "floor_digest", "floor_model", "floor_records", "freeze_problem",
           "groups_of", "hidden_seeds", "hold_problem", "host_spec", "integrity_assessments", "lofo_records", "n_seeds", "pending",
           "pseudo_pub", "public_families", "record", "replay", "retro_cache_key",
           "retro_cache_load", "retro_cache_store", "retro_pin", "retro_runs", "retro_seeds", "seed_copies",
           "select_copies", "settlement_step", "shadow_retro_mark", "shadow_retro_wanted",
           "shadow_verdicts", "spec_families", "spec_panel", "two_part", "would_court"]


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
