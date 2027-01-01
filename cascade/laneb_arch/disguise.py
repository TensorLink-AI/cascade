"""Lane B's DISGUISED public half and its one-time RETRO chain replay (owner
2026-12-28 ~23:40 UTC: "we need to get rid of the overfitting kings"; the
rule both lanes share is :mod:`cascade.shared.disguise`). Box side, numpy
only (the pod part of the retro job is :func:`.pod_job.run_job`'s ``retro``
request).

THE STATISTIC (``[lane_b_arch] disguise_mode``; default ``off``). Every
challenger job gets, beside its live and public halves, ONE copy per family
(``disguise_families``, default ``tsmix`` + ``tirex``, the owner's 2026-12-26
transforms, :func:`.augment.augment_windows` with one family, every level
from the history only) of EVERY public parent WITHHELD from the job
(``disguise_windows_per_family`` 0 = all, > 0 caps each family). Owner
2026-12-29: the parents are ONLY lane D's public eval cut (GIFT-Eval
pretrain + rmisc: the lane D eval host's kept lane D public windows at the
boundary block hash, the host's ``dis_public``, each history cut to
:data:`PARENT_MAX_HISTORY`), never BOOM / TIME; never a series the job
scores elsewhere, never an aug-guard parent. ``enforce``: the copies are
scored windows and ride the aug windows' FRESH sandbox launch after every
existing batch, with every check. ``shadow``: they never enter the job's
request; the pod runs them AFTER the job's whole flow in SEPARATE launches
(``pod_job._shadow_dis``) whose faults, timeouts and walls are recorded only,
so a shadow job's request, walls and row are the off ones. Each copy is scored with the verdict's own
per-window statistic (``base_skill``), the entry and its bar paired on the
SAME copy. The disguised half's point is the AVERAGE OVER FAMILIES of each
family's mean; the combined statistic is ``(1 - w) live + w disguised``
(``w = public_weight``), its LCB ONE joint cluster bootstrap
(:func:`.stats.joint_boot`): the live half one draw, the families one
joint draw over the parents' shared dataset clusters (a copy is resampled
with its parent's cluster; every family of one dataset moves together).
A pass needs ``target_lcb >= gain_margin``, a positive combined point, the
disguised half's own LCB ``>= -tau_public`` (the public guard, so the
frozen 890fe6d1 ``passed => target_lcb >= gain_margin and every public LCB
>= -tau_public`` still holds on the row) and the live guard as before.

* ``enforce``: the signed row's ``target_lcb`` / ``public_lcbs`` /
  ``public_gain`` / ``n_public`` are the disguised half's (the row keeps its
  frozen single-target shape; no new field). A family short of
  ``disguise_min_per_family`` copies is ``disguise_short`` before any
  rental (ours: retried, never charged).
* ``shadow``: the row is the off row, field for field; the rule's verdict
  is written beside the state (``<state_dir>/laneb_disguise/<settlement>/
  <job>.json``, :func:`write_job_record`) with one ``laneb_disguise`` log
  line per job.

FLOOR DIAGNOSTIC (record only, never decides): lane B's judge image has no
Timestral-209M runner, so the floor against it is recorded ``not computed``
with the reason; the entry's disguised-half edge over the pinned BASE model
(Chronos-3, already forecast on every job, ``base_q``) is recorded as the
proxy.

THE RETRO REPLAY (:func:`replay`, :func:`crown_chain`). The crown chain is
``LaneBState.history``'s arch wins in crown order (``merge_block``), each
with its crowning job's signed row; the genesis bar is the pinned
reference. Vacates for a king's OWN cause (could not run, window faults in
``bar_fault_strikes`` jobs, a lost re-check, the lineage rule) are walk
events at the settlement of their cause (:func:`vacate_events`): a vacated
survivor gives the throne back to the reference from then on. Every past
king and the reference are scored on ONE judge pod (:func:`retro_request`)
on fresh disguised copies drawn at that settlement (no live, no public
window). LIVE HALF: lane B stores no per-window live rows, so each step's
live half is the crown's ORIGINAL signed ``live_gain`` / ``live_lcb`` as a
normal draw ``N(live_gain, se)``, ``se = (live_gain - live_lcb) / 1.645``,
independent of the disguised draw (the 2026-12-28 crown replay's
approximation; it reproduced all six signed target LCBs within 0.001).
A pair that never duelled takes a DIRECT signed job of the challenger
against that king when one exists, else the CHAINED mean
(:func:`cascade.shared.disguise.chained_means`: the signed live means along
the actual chain, a direct signed job against the reference preferred);
every step records ``exact`` / ``direct`` / ``chained``. A king's own crash
on the pod (it cannot run, a non-finite forecast) fails its crown; anything
else (the pod, the reference, the base model, a fetch) leaves the replay
incomplete and it is retried at the next settlement.

``enforce``: the run record ``disguise_retro:run`` (lane B's state, beside
the job ledger, :func:`begin`) is written at the first enforce boundary and
holds the outcome; once ``decided`` the next fold applies it
(:func:`apply_in_fold`): the sitting king is vacated (``vacated =
"disguise_retro_failed"``) unless it is the survivor, and the survivor is
put back with its ORIGINAL crown (``merge_block``), so the frozen checker
sees a held slot; no crown survives = the slot reopens against the
reference. Never again once ``applied``. ``shadow``: the replay runs at the first
shadow settlement (then every ``disguise_retro_shadow_every`` settlements
when > 0) and only its record is
written (``<state_dir>/laneb_disguise/retro/<settlement>.json``) and logged.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from ..shared import disguise as SD
from . import SLOT

log = logging.getLogger("cascade.laneb_arch.disguise")

HALF = "dis"                          # the request's half label of a disguised copy
SCHEMA = "laneb-arch-disguise/1"      # a job's shadow / enforce record
RETRO_SCHEMA = "laneb-arch-disguise-retro/1"
RUN_KEY = "disguise_retro:run"
RUN_ROLE = "disguise_retro_run"
VACATE = "disguise_retro_failed"      # the stale row's ``vacated`` (crown.fold)
INFO = "disguise_retro"               # the info row's ``stale_reason`` / record field
SIDE_DIR = "laneb_disguise"
TESTING, DECIDED, APPLIED, NO_CHAIN = "testing", "decided", "applied", "no_chain"
Z95 = 1.6448536269514722
# owner 2026-12-29 (box memory): the parents' histories are cut to the newest
# PARENT_MAX_HISTORY points on the eval host (lane B's reference and kings run
# at context 4096; a copy is scored paired, the entry and its bar on the same
# cut). 5,000 lane D public parents then hold <= ~170 MB float64 on the box.
PARENT_MAX_HISTORY = 4096
FLOOR_REASON = ("the Timestral-209M floor is not computed (record only); the entry's "
                "disguised edge over the pinned base model (Chronos-3) is the recorded proxy")


def mode(cfg) -> str:
    return str(getattr(cfg, "disguise_mode", "off") or "off")


def on(cfg) -> bool:
    return mode(cfg) != "off"


def job_families(cfg, block_hash) -> tuple[str, ...]:
    """The public families of a settlement's jobs (owner 2026-12-31,
    :func:`cascade.shared.disguise.public_families`): ``disguise_public_k``
    of ``disguise_families`` drawn from the settlement's block hash (public,
    no salt; every job of the settlement the same), every family when 0."""
    return SD.public_families(tuple(cfg.disguise_families),
                              int(getattr(cfg, "disguise_public_k", 0) or 0),
                              block_hash=None if block_hash is None else str(block_hash),
                              lane="lane_b")


def family_order(families: Sequence[str]) -> list[str]:
    """The families in serving order: the scarce ``mvmix`` (multivariate
    parents only) first, then the rest as configured."""
    fams = list(families)
    return [f for f in fams if f == "mvmix"] + [f for f in fams if f != "mvmix"]


def seed_of(*parts) -> int:
    s = ":".join(["laneb-arch-disguise/1", *[str(p) for p in parts]])
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


# ── the copies ──────────────────────────────────────────────────────────────


def build_windows(pool: Sequence[Mapping], *, taken: set, seed: int, block_hash: str,
                  settlement: int, families: Sequence[str], per_family: int,
                  horizon: int | None = None, hidden: Mapping | None = None,
                  confirm_pool: Sequence[Mapping] | None = None) -> list[dict]:
    """One copy per group (family) from the parents drawn from ``pool``,
    each parent under ONE group only (owner review 2026-12-29: one disguise
    per parent per launch; the groups take the parents in turn): the parents
    one per series and none in ``taken``, in the seeded draw order;
    ``per_family`` > 0 caps each family's copies (0 =
    :data:`~cascade.shared.disguise.ALL_WINDOWS`, every parent). A parent a
    family cannot copy is skipped for that family. Window id
    ``dis|<parent window id>|<family>``. Deterministic in (pool, taken,
    seed, block hash, settlement). ``hidden`` (owner 2026-12-29 ~13:00, a
    :func:`cascade.shared.disguise_hidden.plan` spec): each seed's private
    copies of the same parents too, at most one per parent per seed, id
    ``dis|<parent>|h<seed>.<j>`` (opaque: the pod and every record see no
    transform name).

    Owner 2027-01-01 (#1175 follow-up): the CONFIRMATION seed (``hidden
    ["confirm_seed"]``) takes NO share of ``pool``: the verdict's parents,
    deal and copies are exactly the ones without it. Its copies (labels
    ``c<j>``) come from ``confirm_pool`` only: the settlement's SPARE lane D
    public windows (:func:`cascade.shared.crown_integrity.spare_ids`, served
    by the eval host), none in ``taken``, none a verdict parent or of a
    verdict parent's series; none when it is empty (the confirmation is then
    unavailable, never carved out of the verdict)."""
    from .augment import augment_windows
    from .windows import draw, series_key

    # owner 2026-12-31: no public family is allowed beside a hidden draw
    fams = SD.check_families(tuple(families), allow_empty=hidden is not None)
    cands = [w for w in pool if series_key(w) not in taken]
    if not cands or int(per_family) < 0:
        return []
    parents = draw(cands, len(cands), seed=int(seed), per_source_cap=1.0, taken=set(taken))
    cap = None if int(per_family) == SD.ALL_WINDOWS else int(per_family)
    out: list[dict] = []
    # owner review 2026-12-29: ONE disguise per parent per launch (a model must
    # never see a parent under two disguises side by side): every group takes
    # the next parents no earlier group used
    # the parents are dealt in draw order over the groups (each public family
    # one share, each hidden transform one share), so every group gets its
    # fair part of the parents
    order = family_order(fams)
    from ..shared import disguise_hidden as HDc

    seeds_h = HDc.verdict_seeds(hidden)
    n_hid = len(seeds_h[0].get("transforms") or ()) if seeds_h else 0
    # owner 2027-01-01 (#1175 follow-up): the confirmation seed takes no share
    # of the verdict's parents (its parents are ADDITIONAL: confirm_pool)
    cs = HDc.confirm_seed(hidden)
    conf = next((x for x in (hidden or {}).get("seeds") or () if cs is not None
                 and int(x["index"]) == cs), None)
    shares = len(order) + int(n_hid)
    if shares <= 0:
        return []
    dealt: dict[str, list] = {f: [] for f in order}
    hid_parents: list = []
    for i, p in enumerate(parents):
        j = i % shares
        (dealt[order[j]] if j < len(order) else hid_parents).append(p)
    for f in order:
        got = augment_windows(dealt[f], cands, block_hash=str(block_hash),
                              settlement=int(settlement), families=(f,), horizon=horizon,
                              limit=cap)
        for w in got:
            w["window_id"] = f"{HALF}|{w['parent']}|{f}"
            out.append(w)
    if hidden is not None:
        parents = hid_parents
        from ..shared import disguise_hidden as HD
        from .augment import MAX_DRAWS, MIN_FINITE_HISTORY, dataset_key
        from .augment import _series_id as aug_series_id
        from .stats import window_h

        verdict = {k: v for k, v in hidden.items() if k != "confirm_seed"}
        verdict["seeds"] = list(seeds_h)
        kw = {"horizon_of": lambda w: window_h(w, horizon), "max_history": None,
              "min_finite_history": MIN_FINITE_HISTORY, "max_draws": MAX_DRAWS,
              "dataset_key": dataset_key, "series_id": aug_series_id,
              "per_transform": 0 if cap is None else int(cap)}
        out += HD.build(parents, verdict, copy_id=lambda pid, lab: f"{HALF}|{pid}|{lab}", **kw)
        conf_parents = _confirm_parents(confirm_pool, taken=taken, verdict=cands) \
            if conf is not None else []
        if conf_parents:
            # the confirmation copies: opaque labels c<j> (never a verdict group)
            from ..shared.crown_integrity import CONFIRM_PREFIX

            got = HD.build(conf_parents, {**verdict, "seeds": [{**conf, "index": 0}]},
                           copy_id=lambda pid, lab: f"{HALF}|{pid}|{lab}", **kw)
            for w in got:
                lab = f"{CONFIRM_PREFIX}{str(w['aug_family']).split('.', 1)[1]}"
                w["aug_family"] = lab
                w["window_id"] = f"{HALF}|{w['parent']}|{lab}"
            out += got
    return out


def _confirm_parents(confirm_pool: Sequence[Mapping] | None, *, taken: set,
                     verdict: Sequence[Mapping]) -> list:
    """The confirmation's parents (owner 2027-01-01, #1175 follow-up): the
    spare windows of ``confirm_pool`` in ``window_id`` order, none in
    ``taken`` and none a verdict parent candidate (``verdict``) or of its
    series (the host serves them disjoint; checked again here)."""
    from .windows import series_key

    if not confirm_pool:
        return []
    vid = {str(w["window_id"]) for w in verdict}
    vser = {series_key(w) for w in verdict}
    return sorted((w for w in confirm_pool if series_key(w) not in taken
                   and series_key(w) not in vser and str(w["window_id"]) not in vid),
                  key=lambda w: str(w["window_id"]))


def groups_of(windows: Sequence[Mapping], families: Sequence[str]) -> tuple[str, ...]:
    """The copy groups: the public families, then each hidden seed's group
    present in ``windows`` (owner 2026-12-29 ~13:00)."""
    hid = sorted({str(w.get("aug_family")) for w in windows
                  if SD.is_hidden(w.get("aug_family"))},
                 key=lambda g: tuple(int(x) for x in g[1:].split(".")))
    return tuple(families) + tuple(hid)


def seed_groups(groups: Sequence[str], seed: int) -> tuple[str, ...]:
    """One seed's groups: the public families plus that seed's hidden
    transforms."""
    return tuple(g for g in groups if not SD.is_hidden(g) or SD.hidden_seed(g) == int(seed))


def n_seeds(groups: Sequence[str]) -> int:
    return max(1, len({SD.hidden_seed(g) for g in groups if SD.is_hidden(g)}))


def family_counts(windows: Sequence[Mapping], families: Sequence[str]) -> dict[str, int]:
    """Copies per group (a hidden copy counts in its seed's group)."""
    out = {f: 0 for f in families}
    for w in windows:
        g = str(w.get("aug_family") or "")
        if g in out:
            out[g] += 1
    return out


def short_families(windows: Sequence[Mapping], families: Sequence[str],
                   min_per_family: int) -> list[str]:
    return [f for f, n in family_counts(windows, families).items() if n < int(min_per_family)]


# ── the statistic ───────────────────────────────────────────────────────────


def family_halves(windows: Sequence[Mapping], idx: Sequence[int], fc_bar, fc_ent, fc_ref, *,
                  cfg, horizon: int, families: Sequence[str]) -> dict:
    """``{group: HalfScores}`` of the entry over the bar on the copies at
    positions ``idx`` of the forecasts (``windows[i]`` is position
    ``idx[i]``). Owner 2026-12-29 ~13:00 (the duel rule, both lanes): the
    per-window statistic is the difference in Timestral units against the
    reference's forecasts ``fc_ref`` (one per ``windows[i]``, in that order);
    ``families`` are the groups (:func:`groups_of`)."""
    from .stats import TIMESTRAL, score_half, take

    out = {}
    for f in families:
        ix = [j for j, w in enumerate(windows)
              if SD.group_of(str(w.get("aug_family"))) == f]
        if not ix:
            continue
        pos = [idx[j] for j in ix]
        out[f] = score_half([windows[j] for j in ix], take(fc_bar, pos),
                            take(fc_ent, pos), horizon=horizon, public=True,
                            floor=cfg.window_ratio_floor, statistic=TIMESTRAL,
                            fc_base=None if fc_ref is None else take(fc_ref, ix))
    return out


def _fam_replicates(fams: Mapping, *, B: int, seed: str) -> tuple[float, np.ndarray, dict]:
    """The disguised half's point (average over families of the family
    means), its ``(B,)`` replicates from ONE joint cluster draw over the
    families' shared dataset clusters, and ``{family: [n, mean]}``."""
    from .stats import joint_boot

    names = sorted(f for f, h in fams.items() if h.x.size)
    if not names:
        raise ValueError("no disguised copy was scored")
    (res,) = joint_boot([[(fams[f].x, fams[f].clusters) for f in names]], B=B, seed=seed)
    t = float(np.mean([m for m, _T in res]))
    T = np.mean(np.stack([Tm for _m, Tm in res]), axis=0)
    by = {f: [int(fams[f].x.size), float(np.mean(fams[f].x))] for f in names}
    return t, T, by


def disguised_stat(live, fams: Mapping, *, w: float, alpha: float, B: int, seed: str,
                   crown_alpha: float | None = None) -> dict:
    """``{"lcb", "point", "pub_lcb", "pub_point", "live_point", "by_family"}``:
    the combined ``(1 - w) live + w disguised`` with ONE joint bootstrap (the
    live half one draw, then the families one joint draw), and the disguised
    half alone (its own seed). ``live``: a :class:`.stats.HalfScores` (the
    job's live rows) or ``("normal", mean, se)`` (the retro replay's signed
    live half). ``crown_alpha`` (owner 2026-12-31, the multiple-testing
    correction; ``None`` = ``alpha``): the level of the combined (crown)
    ``lcb`` only, from the same replicates; ``pub_lcb`` (the public guard)
    keeps ``alpha``. The retro replay never passes it."""
    from .stats import studentised_lcb

    t, T, tl = _combined(live, fams, w=w, B=B, seed=seed)
    pt, PT, by = _fam_replicates(fams, B=B, seed=seed + "|public")
    ca = alpha if crown_alpha is None else crown_alpha
    return {"lcb": studentised_lcb(t, T, ca), "point": float(t),
            "pub_lcb": studentised_lcb(pt, PT, alpha), "pub_point": float(pt),
            "live_point": float(tl), "by_family": by}


def _combined(live, fams: Mapping, *, w: float, B: int, seed: str
              ) -> tuple[float, np.ndarray, float]:
    """``(point, (B,) replicates, live point)`` of the combined ``(1 - w)
    live + w disguised`` statistic (:func:`disguised_stat`): the live half one
    draw, then the families one joint draw."""
    from .stats import joint_boot

    names = sorted(f for f, h in fams.items() if h.x.size)
    if not names:
        raise ValueError("no disguised copy was scored")
    w = float(w)
    if isinstance(live, tuple):
        _k, lm, lse = live
        rng = np.random.default_rng(SD_seed(seed + "|live"))
        Tl = float(lm) + float(lse) * rng.standard_normal(int(B))
        tl = float(lm)
        (res,) = joint_boot([[(fams[f].x, fams[f].clusters) for f in names]], B=B,
                            seed=seed + "|dis")
    else:
        boot = joint_boot([[(live.x, live.clusters)],
                           [(fams[f].x, fams[f].clusters) for f in names]], B=B, seed=seed)
        (tl, Tl), = boot[0]
        res = boot[1]
        tl = float(tl)
    tp = float(np.mean([m for m, _T in res]))
    Tp = np.mean(np.stack([Tm for _m, Tm in res]), axis=0)
    t = (1.0 - w) * tl + w * tp
    T = (1.0 - w) * np.asarray(Tl, dtype=np.float64) + w * Tp
    return t, T, tl


def lofo_stat(live, fams: Mapping, *, w: float, alpha: float, seed: str, bar: float,
              crown_alpha: float | None = None) -> dict:
    """Owner 2027-01-01 (record only, :func:`cascade.shared.disguise_diag.
    lofo`): the combined (crown) LCB of :func:`disguised_stat` with each
    copy group left out in turn, the live half kept, at
    :data:`~cascade.shared.disguise_diag.DIAG_B` replicates (one seed for
    every drop and the base). Never raises."""
    from ..shared import disguise_diag as DG
    from .stats import studentised_lcb

    ca = alpha if crown_alpha is None else crown_alpha
    names = sorted(f for f, h in fams.items() if h.x.size)

    def lcb(kept):
        t, T, _tl = _combined(live, {f: fams[f] for f in kept}, w=w, B=DG.DIAG_B,
                              seed=f"{seed}|lofo")
        return studentised_lcb(t, T, ca), float(t)

    return DG.lofo(names, lcb, bar=bar, base=lambda: lcb(names))


def job_coverage(windows: Sequence[Mapping], fams: Mapping, groups: Sequence[str], *,
                 horizon: int | None) -> dict:
    """Owner 2027-01-01 (record only, :func:`cascade.shared.disguise_diag.
    coverage`): per group the copies built (``valid``) and the copies the
    verdict scored (``retained``: lane B never equalises, the scorer drops a
    copy with no target scale), their parents, dataset clusters and
    horizons. Never raises."""
    from ..shared import disguise_diag as DG

    try:
        built, kept = _group_rows(windows, fams, groups, horizon=horizon)
        return DG.coverage(built, kept, groups, equalised=False)
    except Exception as e:  # noqa: BLE001 — record only
        return {"error": f"{type(e).__name__}"}


def _group_rows(windows: Sequence[Mapping], fams: Mapping, groups: Sequence[str], *,
                horizon: int | None) -> tuple[dict, dict]:
    """``(built, kept)`` copy rows per group (``parent``, ``source``,
    ``cluster`` the statistic's dataset cluster, ``band`` the horizon) for
    the coverage and exposure checks; ``kept`` = the scored copies (the
    scorer drops a copy with no target scale, so kept rows are the first
    ``n`` built ones with the statistic's own clusters)."""
    from .stats import window_h

    built: dict[str, list] = {}
    for w in windows:
        g = SD.group_of(str(w.get("aug_family")))
        try:
            h = window_h(w, horizon)
        except Exception:  # noqa: BLE001 — record only
            h = None
        built.setdefault(g, []).append({"parent": w.get("parent"),
                                        "source": str(w.get("source") or ""),
                                        # the statistic's public cluster (stats.score_half)
                                        "cluster": f"{w.get('source') or ''}|"
                                                   f"{w.get('family', '')}",
                                        "band": None if h is None else f"h{int(h)}"})
    kept = {}
    for g in groups:
        hs = fams.get(g)
        n = 0 if hs is None else int(np.asarray(hs.x).size)
        rows = list(built.get(g) or ())
        if hs is not None and len(hs.clusters) == n and len(rows) >= n:
            rows = [{**r, "cluster": str(c)} for r, c in zip(rows[:n], hs.clusters,
                                                              strict=True)]
        kept[g] = rows[:n]
    return built, kept


def advantage(live, fams: Mapping, kept: Mapping, *, w: float) -> dict:
    """Owner 2027-01-01 (crown integrity, winning-advantage concentration):
    the combined point ``(1 - w) mean(live) + w mean_g mean(g)`` decomposed
    by SOURCE (live rows: ``live``; copies: their source) and by CLUSTER
    (``live|<cluster>`` / ``dis|<dataset cluster>``)."""
    from ..shared.crown_integrity import edge_shares

    names = sorted(f for f, h in fams.items() if h.x.size)
    a, x, src, cl = [], [], [], []
    lx = np.asarray(live.x, dtype=np.float64)
    a += [(1.0 - float(w)) / max(lx.size, 1)] * int(lx.size)
    x += lx.tolist()
    src += ["live"] * int(lx.size)
    cl += [f"live|{c}" for c in live.clusters]
    for g in names:
        gx = np.asarray(fams[g].x, dtype=np.float64)
        rows = list(kept.get(g) or ())
        a += [float(w) / (len(names) * gx.size)] * int(gx.size)
        x += gx.tolist()
        src += [str((rows[i] if i < len(rows) else {}).get("source") or "?")
                for i in range(gx.size)]
        cl += [f"dis|{c}" for c in fams[g].clusters]
    return {"source": edge_shares(np.asarray(a), np.asarray(x), src),
            "cluster": edge_shares(np.asarray(a), np.asarray(x), cl)}


def integrity_assess(cfg, *, live, fams: Mapping, windows: Sequence[Mapping], idx, fc_bar,
                     fc_ent, fc_ref, groups: Sequence[str], verdict, settlement: int, terms,
                     horizon: int | None, seed: str, crown_alpha_: float | None,
                     confirm_same: Mapping | None) -> dict:
    """Owner 2027-01-01 (:mod:`cascade.shared.crown_integrity`): one lane B
    verdict's crown-integrity assessment: coverage + exposure of the kept
    copies, LOFO (the crown LCB with each group left out, live half kept)
    and the advantage shares of a clearing verdict, and, when the
    disposition asks for it, the CONFIRMATION: the combined statistic on
    the job's confirmation copies (labels ``c<j>``: their own HMAC draw,
    parents disjoint from the verdict's, forecast in the same pod run), the
    confirmation groups that reuse an implicated transform left out
    (``confirm_same``: verdict label -> confirmation labels of the same
    transform). Raises nothing an enforced check could turn into a pass:
    the caller maps an exception to ``compute_failure`` (inconclusive)."""
    from ..shared import crown_integrity as CI
    from ..shared import disguise_diag as DG

    ic = CI.of(cfg)
    bar = max(float(cfg.disguise_margin), float(terms.gain_margin))
    built, kept = _group_rows(windows, fams, groups, horizon=horizon)
    cov = DG.coverage(built, kept, groups, equalised=False)
    exp = CI.exposure([r for g in groups for r in kept.get(g) or ()])
    passed = bool(verdict is not None and verdict.passed)
    lofo = adv = None
    if passed and ic.lofo_mode != "off":
        lofo = lofo_stat(live, fams, w=cfg.public_weight, alpha=terms.alpha,
                         seed=f"{seed}|integrity-lofo", bar=bar, crown_alpha=crown_alpha_)
    if passed and ic.advantage_mode != "off":
        adv = advantage(live, fams, kept, w=cfg.public_weight)
    a = CI.assess(ic, settlement=settlement, bar=bar, passed=passed, coverage=cov,
                  exposure_=exp, lofo=lofo, advantage=adv)
    a["measures"] = {"coverage": cov, "exposure": exp, "lofo": lofo, "advantage": adv}
    if CI.CONFIRM not in (a["action"], a["would"]):
        return a
    conf = None
    try:
        labs = sorted({str(w.get("aug_family")) for w in windows
                       if str(w.get("aug_family")).startswith(CI.CONFIRM_PREFIX)})
        drop = {c for g in a["implicated"] for c in (confirm_same or {}).get(g, ())}
        keep = [c for c in labs if c not in drop]
        cf = family_halves(windows, idx, fc_bar, fc_ent, fc_ref, cfg=cfg, horizon=horizon,
                           families=keep)
        cf = {g: h for g, h in cf.items() if int(h.x.size) >= int(ic.confirm_min_per_group)}
        if not cf:
            conf = {"error": f"no confirmation group with >= {ic.confirm_min_per_group} "
                             f"copies ({len(labs)} built, {len(drop)} implicated)",
                    "groups": 0}
        else:
            st = disguised_stat(live, cf, w=cfg.public_weight, alpha=terms.alpha,
                                B=terms.bootstrap_B, seed=f"{seed}|integrity-confirm",
                                crown_alpha=crown_alpha_)
            conf = {"lcb": float(st["lcb"]), "point": float(st["point"]), "groups": len(cf),
                    "excluded": sorted(drop), "by_group": {g: int(h.x.size)
                                                           for g, h in sorted(cf.items())}}
    except Exception as e:  # noqa: BLE001 — unavailable (the failure table), never a pass
        conf = {"error": f"{type(e).__name__}"}
    out = CI.confirm_outcome(ic, a, settlement=settlement, confirm=conf, bar=bar)
    out["measures"] = a["measures"]
    return out


def apply_integrity(verdict, a: Mapping, *, prior_inconclusive: int, cap: int):
    """``(verdict, code)``: the assessment's action applied to a lane B rule
    verdict (enforce only; the caller passes ``a["action"]``'s record):
    ``pass`` keeps it; ``block`` makes it a fail (the entry's loss on the
    merits; the frozen ``passed => LCB >= margin`` holds trivially);
    ``inconclusive`` an inconclusive row (never crowned, never charged, the
    entry stays open for a later settlement) up to ``cap`` times for the
    entry, then a ``block`` (a conclusive no-crown).

    Owner 2027-01-01 (leak fix): the row's ``guard_reason`` / ``inconclusive``
    (signed; ``receipts/index.json`` and the miner dashboard show them) carry
    TYPED CODES only (:func:`cascade.shared.crown_integrity.public_reason`:
    ``integrity: coverage``, ``integrity: lofo_point``, ...); ``a["reasons"]``
    (hidden group labels, per-group counts) stays in the unsigned job record."""
    from dataclasses import replace as _rep

    from ..shared import crown_integrity as CI
    from .stats import Verdict

    # go/no-go 2027-01-01 (fail closed): the caller applies an ENFORCED
    # disposition, so an unresolved confirm or an absent / unknown action is
    # inconclusive, never the verdict unchanged; the signed text is typed codes only
    act = CI.enforced_action(a.get("action"), enforced=True)
    capped = act == CI.INCONCLUSIVE and int(prior_inconclusive) + 1 > int(cap)
    if capped:
        act = CI.BLOCK
    g = CI.public_reason(a, capped=capped)
    if act == CI.BLOCK:
        return _rep(verdict, passed=False, guard_reason=(f"{verdict.guard_reason}; {g}"
                                                         if verdict.guard_reason else g)), \
            "integrity_block"
    if act == CI.INCONCLUSIVE:
        return Verdict(False, None, None, None, None, verdict.n_live, verdict.n_live_clusters,
                       verdict.n_public, g, "", verdict.bar_faults), "integrity_inconclusive"
    return verdict, ""


def SD_seed(s: str) -> int:
    from ..eval.bootstrap import _seed_to_int

    return int(_seed_to_int(s))


def judge_disguised(live, fams: Mapping, terms, *, seed: str, public_weight: float,
                    live_guard_tau: float | None = None, families: Sequence[str] = (),
                    min_per_family: int = 1, margin: float | None = None,
                    crown_alpha: float | None = None):
    """``(verdict, stat)``: the arch verdict under the rule (module
    docstring) as a :class:`.stats.Verdict` in the frozen single-target
    shape, and :func:`disguised_stat`'s numbers (None when the floors are
    short: inconclusive, as :func:`.stats.judge`). Raises
    :class:`.stats.JobFailed` ``disguise_short`` (ours, retried) when a
    configured family has fewer than ``min_per_family`` scored copies, and
    ``no_live_windows`` on ``n = 0`` live windows. ``margin`` (owner
    2026-12-29 ~13:00): the crown bar, ``disguise_margin`` (3%; default the
    signed ``gain_margin``); the frozen 890fe6d1 ``passed => LCB >=
    gain_margin`` holds since the bar is never below it. ``crown_alpha``
    (owner 2026-12-31): the combined (crown) LCB's level, ``alpha / m``
    (``None`` = the signed ``alpha``); the live and disguised-public guards
    keep the signed alpha."""
    from .stats import JobFailed, Verdict, half_stat

    if live.x.size == 0:
        raise JobFailed("no_live_windows", "n = 0 after scoring")
    short = [f for f in (families or sorted(fams))
             if f not in fams or int(fams[f].x.size) < int(min_per_family)]
    if short:
        raise JobFailed("disguise_short", f"families {short} below {int(min_per_family)} "
                                          f"scored copies")
    llcb, lgain, n, k = half_stat(live, alpha=terms.alpha, B=terms.bootstrap_B,
                                  seed=f"{seed}|live")
    faults = int(live.bar_faults) + sum(int(h.bar_faults) for h in fams.values())
    n_pub = sum(int(h.x.size) for h in fams.values())
    if n < terms.min_target_windows or k < terms.min_target_clusters:
        return Verdict(False, None, None, None, None, n, k, n_pub,
                       f"floors: {n} windows / {k} sources < {terms.min_target_windows} / "
                       f"{terms.min_target_clusters}", "", faults), None
    st = disguised_stat(live, fams, w=public_weight, alpha=terms.alpha, B=terms.bootstrap_B,
                        seed=f"{seed}|disguise", crown_alpha=crown_alpha)
    guard_ok = st["pub_lcb"] >= -terms.tau_public
    reason = "" if guard_ok else f"disguised public LCB {st['pub_lcb']:.4f} < -{terms.tau_public}"
    if live_guard_tau is not None and float(live_guard_tau) >= 0.0 \
            and not llcb >= -float(live_guard_tau):
        guard_ok = False
        why = f"live LCB {llcb:.4f} < -{float(live_guard_tau)}"
        reason = f"{reason}; {why}" if reason else why
    bar = float(terms.gain_margin) if margin is None else max(float(margin),
                                                               float(terms.gain_margin))
    passed = bool(st["lcb"] >= bar and st["point"] > 0.0 and guard_ok)
    v = Verdict(passed, float(st["lcb"]), float(lgain), float(st["pub_lcb"]),
                float(st["pub_point"]), n, k, n_pub, "", reason, faults, live_lcb=float(llcb),
                public_weight=float(public_weight))
    return v, st


# ── the job record (shadow / enforce) and the floor diagnostic ──────────────


def floor_record(cfg, *, windows: Sequence[Mapping], idx: Sequence[int], ent_q, base_q,
                 horizon: int, terms, seed: str) -> dict | None:
    """The floor diagnostic (record only): Timestral not computed (no runner
    on the judge image), the entry's disguised edge over the pinned base
    model as the proxy. ``None`` when ``disguise_floor_reference`` is ""."""
    ref = str(getattr(cfg, "disguise_floor_reference", "") or "")
    if not ref:
        return None
    out: dict = {"reference": ref, "status": "not_computed", "reason": FLOOR_REASON}
    if base_q is None:
        out["base_model"] = {"status": "no_base_forecasts"}
        return out
    try:
        # the public families' copies; with none (owner 2026-12-31, all
        # hidden) every group of the copies
        pub = tuple(cfg.disguise_families)
        if not any(SD.group_of(str(w.get("aug_family"))) in pub for w in windows):
            pub = groups_of(windows, ())
        fams = family_halves(windows, idx, base_q, ent_q, base_q, cfg=cfg, horizon=horizon,
                             families=pub)
        t, T, by = _fam_replicates(fams, B=terms.bootstrap_B, seed=f"{seed}|floor")
        from .stats import studentised_lcb

        out["base_model"] = {"name": "chronos-3 (the [lane_b_arch.base_model] pin)",
                             "point": t, "lcb": studentised_lcb(t, T, terms.alpha),
                             "by_family": by}
    except Exception as e:  # noqa: BLE001 — record only
        out["base_model"] = {"status": f"error: {type(e).__name__}: {e}"[:200]}
    return out


def _v(v) -> dict | None:
    if v is None:
        return None
    return {"passed": bool(v.passed), "target_lcb": _f(v.target_lcb),
            "live_gain": _f(v.live_gain), "live_lcb": _f(v.live_lcb),
            "public_lcb": _f(v.public_lcb), "public_gain": _f(v.public_gain),
            "n_live": int(v.n_live), "n_public": int(v.n_public),
            "inconclusive": v.inconclusive, "guard_reason": v.guard_reason}


def _f(x):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def job_record(*, mode_: str, key: str, job: Mapping, signed, rule, stat: Mapping | None,
               counts: Mapping, floor: Mapping | None, error: str = "") -> dict:
    """One job's record (plain JSON): the signed verdict, the rule's verdict,
    the per-family numbers, the copy counts and the floor diagnostic; with
    the crown multiplicity (owner 2026-12-31) its plan-time ``m`` and
    ``alpha_eff`` (``multiplicity``; absent when the job carries none)."""
    rec = {"schema": SCHEMA, "mode": mode_, "job_key": key,
            "settlement": int(job["settlement"]), "entry_digest": str(job["entry_digest"]),
            "king_digest": str(job["king_digest"]), "signed": _v(signed), "rule": _v(rule),
            "would_change": (None if rule is None or signed is None
                             else bool(rule.passed) != bool(signed.passed)),
            "stat": None if stat is None else {k: (_f(v) if k != "by_family" else
                                                   {f: [int(a), _f(b)] for f, (a, b) in
                                                    sorted(v.items())})
                                               for k, v in stat.items()},
            "copies": {str(k): int(v) for k, v in sorted(counts.items())},
            "floor": floor, "error": error}
    mult = job.get("multiplicity")
    if isinstance(mult, Mapping):
        rec["multiplicity"] = dict(mult)
    return rec


def record_dir(state_dir) -> Path:
    return Path(state_dir) / SIDE_DIR


def _atomic(path: Path, obj) -> Path | None:
    tmp = path.with_name(f".{path.name}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(obj, sort_keys=True, allow_nan=False, default=_plain),
                       encoding="utf-8")
        os.replace(tmp, path)
    except (OSError, TypeError, ValueError) as e:
        log.warning("laneb_disguise_write_failed %s (%s)", path, e)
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


def write_job_record(state_dir, rec: Mapping) -> Path | None:
    """``<state_dir>/laneb_disguise/<settlement>/<sha256(job key)[:16]>.json``
    (atomic); a write failure is a log line, never a job failure."""
    name = hashlib.sha256(str(rec["job_key"]).encode()).hexdigest()[:16]
    return _atomic(record_dir(state_dir) / str(int(rec["settlement"])) / f"{name}.json", rec)


def log_job_record(rec: Mapping) -> None:
    s, r = rec.get("signed") or {}, rec.get("rule") or {}
    st = rec.get("stat") or {}
    by = st.get("by_family") or {}
    fmt = ("laneb_disguise mode=%s key=%s signed_passed=%s signed_lcb=%s rule_passed=%s "
           "rule_lcb=%s rule_pub_gain=%s rule_pub_lcb=%s by_family=%s copies=%s "
           "would_change=%s error=%s")
    args = [rec.get("mode"), str(rec.get("job_key"))[:40],
            s.get("passed"), _r(s.get("target_lcb")), r.get("passed"), _r(r.get("target_lcb")),
            _r(r.get("public_gain")), _r(r.get("public_lcb")),
            {f: [n, _r(m)] for f, (n, m) in sorted(by.items())}, rec.get("copies"),
            rec.get("would_change"), rec.get("error") or ""]
    mult = rec.get("multiplicity")
    if isinstance(mult, Mapping):
        # owner 2026-12-31: the crown multiplicity (absent = the line as before)
        fmt += " m=%s alpha_eff=%s"
        args += [mult.get("m"), mult.get("alpha_eff")]
    log.info(fmt, *args)


def _r(v):
    return None if v is None else round(float(v), 5)


# ── the retro replay: the chain ─────────────────────────────────────────────


def _row_live(row: Mapping | None) -> tuple[float, float] | None:
    """``(live_gain, se)`` of a signed row, else None."""
    if not isinstance(row, Mapping):
        return None
    g, lo = _f(row.get("live_gain")), _f(row.get("live_lcb"))
    if g is None or lo is None:
        return None
    return g, max((g - lo) / Z95, 1e-9)


def crown_chain(state, *, genesis: str) -> list[dict]:
    """The arch crowns in crown order (``merge_block``), each ``{challenger,
    opponent, block, hotkey, uid, round_id, target_lcb, job_key, live_gain,
    live_se, n_live}``: the history's wins and the sitting one (one entry per
    crown), with the signed live half of the job that crowned it. An
    opponent outside the chain (neither the genesis nor a crowned king: the
    lane D king of the pre-reference rule) is recorded and chained as the
    genesis."""
    wins = [w for w in list(getattr(state, "history", []) or [])
            if getattr(w, "domain", None) == SLOT and w.rebased_pointer]
    sit = state.wins.get(SLOT)
    if sit is not None and sit.rebased_pointer and sit not in wins:
        wins.append(sit)
    seen: set = set()
    crowned = {str(w.rebased_pointer) for w in wins}
    out = []
    for w in sorted(wins, key=lambda w: (int(w.merge_block), str(w.round_id))):
        k = (str(w.rebased_pointer), int(w.merge_block))
        if k in seen:
            continue
        seen.add(k)
        opp = str(w.king_pointer or "")
        outside = opp != str(genesis) and opp not in crowned
        best = None
        for key, j in sorted(state.arch_jobs.items()):
            if j.get("role") or j.get("voided"):
                continue
            row = j.get("row") or {}
            if (j.get("entry_digest") == k[0] and j.get("king_digest") == opp
                    and j.get("status") == "folded" and row.get("passed")):
                rank = (int(j.get("folded_at") or 0) == k[1], int(j.get("folded_at") or 0))
                if best is None or rank > best[0]:
                    best = (rank, key, row)
        live = _row_live(best[2]) if best else None
        out.append({"challenger": k[0], "opponent": str(genesis) if outside else opp,
                    "opponent_signed": opp, "opponent_outside_chain": bool(outside),
                    "block": k[1], "hotkey": str(w.hotkey), "uid": int(w.uid),
                    "round_id": str(w.round_id), "target_lcb": float(w.target_lcb),
                    "job_key": best[1] if best else None,
                    "live_gain": None if live is None else live[0],
                    "live_se": None if live is None else live[1],
                    "n_live": int((best[2] if best else {}).get("n_live") or 0)})
    return out


def vacate_events(state, crowns: Sequence[Mapping], *, strikes: int, recheck: bool) -> list[dict]:
    """Each crowned king's vacate for a cause of its OWN (the causes of
    :func:`.crown.vacate_reason`), at the settlement of its cause, never
    before the king's first crown: ``[{block, digest, reason}]``."""
    from .jobs import Ledger, is_defence, lineage_key, subject_of
    from .reinstate import forgiven

    led = Ledger(state)
    first: dict[str, int] = {}
    for c in crowns:
        first.setdefault(str(c["challenger"]), int(c["block"]))
    skip = {d: forgiven(state, d) for d in first}
    out = []
    for d, at in first.items():
        cands = []
        faults = []
        for jk, j in sorted(state.arch_jobs.items(), key=lambda kv: int(kv[1].get("settlement")
                                                                      or 0)):
            if j.get("role") not in (None, "", "defence"):
                continue
            try:
                if subject_of(j) != d:
                    continue
            except KeyError:
                continue
            s = int(j.get("settlement") or 0)
            if jk in skip.get(d, ()):
                continue                      # owner reinstate forgave it (.reinstate)
            if j.get("status") == "bar_fault" and j.get("soft"):
                faults.append(s)              # owner 2026-12-29: a soft strike (.coupling)
            elif j.get("status") == "bar_fault":
                cands.append((s, "king_could_not_run"))
            elif j.get("status") in ("judged", "folded") and int((j.get("row") or {})
                                                                 .get("bar_faults") or 0) > 0:
                faults.append(s)
            if recheck and is_defence(j) and j.get("status") in ("judged", "folded") \
                    and (j.get("row") or {}).get("lost"):
                cands.append((s, "lost_recheck_vs_lane_d"))
        if len(faults) >= int(strikes):
            cands.append((faults[int(strikes) - 1], f"king_window_faults_in_{len(faults)}_jobs"))
        lin = led.jobs.get(lineage_key(d)) if len(d) == 64 else None
        if lin is not None and lin.get("vacate"):
            cands.append((int(lin.get("settlement") or 0), "derived_from_private"))
        cands = [(max(s, at), why) for s, why in cands]
        if cands:
            s, why = min(cands)
            out.append({"block": int(s), "digest": d, "reason": why})
    return out


def direct_live(state, entry: str, king: str) -> tuple[float, float, int] | None:
    """The newest signed challenger row of ``entry`` against ``king`` with a
    live half: ``(live_gain, se, settlement)``."""
    best = None
    for _k, j in state.arch_jobs.items():
        if j.get("role") or j.get("voided") or j.get("entry_digest") != entry \
                or j.get("king_digest") != king or j.get("status") not in ("judged", "folded"):
            continue
        got = _row_live(j.get("row"))
        if got is not None and (best is None or int(j["settlement"]) > best[2]):
            best = (got[0], got[1], int(j["settlement"]))
    return best


def live_for(state, crowns: Sequence[Mapping], crown: Mapping, king: str, *, genesis: str,
             R: Mapping[str, float], paths: Mapping | None = None,
             var_of: Mapping | None = None) -> dict | None:
    """The step's live half (module docstring): ``{"how", "mean", "se", ...}``
    or None (the crown has no signed live half)."""
    if crown.get("live_gain") is None:
        return None
    if king == str(crown["opponent"]):
        return {"how": SD.LIVE_EXACT, "mean": float(crown["live_gain"]),
                "se": float(crown["live_se"]), "job_key": crown.get("job_key")}
    d = direct_live(state, str(crown["challenger"]), king)
    if d is not None:
        return {"how": "direct", "mean": d[0], "se": d[1], "settlement": d[2]}
    op = str(crown["opponent"])
    if op not in R or king not in R:
        # owner review 2026-12-29: never a silent 0 for an unknown king
        raise KeyError(f"no chained live mean for {op[:16] if op not in R else king[:16]}")
    shift = float(R[op]) - float(R[king])
    se = float(crown["live_se"])
    extra = 0.0
    if paths is not None and var_of is not None:
        # the chain's own sampling error, in quadrature (owner review 12-29)
        extra = SD.shift_var(paths, var_of, op, king)
    return {"how": SD.LIVE_CHAINED, "mean": float(crown["live_gain"]) + shift,
            "se": math.sqrt(se * se + extra), "se_crown": se, "shift": shift,
            "shift_var": extra}


def chain_var(state, crowns: Sequence[Mapping], *, genesis: str) -> tuple[dict, dict]:
    """``(paths, var_of)`` of the chained live half (owner review 2026-12-29):
    each king's chain measurements and each one's variance (a crown's signed
    ``live_se`` squared; a direct signed job against the genesis, its se)."""
    usable = [c for c in crowns if c.get("live_gain") is not None]

    def direct(dg: str):
        return direct_live(state, dg, str(genesis))

    paths = SD.chain_paths(usable, genesis=str(genesis), direct=direct)
    var_of: dict[str, float] = {str(c["challenger"]): float(c["live_se"]) ** 2
                                for c in usable}
    for dg in paths:
        d = direct(dg) if dg != str(genesis) else None
        if d is not None:
            var_of[f"direct:{dg}"] = float(d[1]) ** 2
    return paths, var_of


def chain_R(state, crowns: Sequence[Mapping], *, genesis: str) -> dict[str, float]:
    usable = [c for c in crowns if c.get("live_gain") is not None]

    def direct(dg: str):
        got = direct_live(state, dg, str(genesis))
        return None if got is None else got[0]

    return SD.chained_means(usable, genesis=str(genesis),
                            live_mean=lambda c: float(c["live_gain"]), direct=direct)


# ── the retro replay: judging and walking ───────────────────────────────────


def replay(state, *, cfg, terms, genesis: str, windows: Sequence[Mapping],
           forecasts: Mapping[str, object], base_q, horizon: int, seed: str,
           crowns: Sequence[Mapping] | None = None, ref_q=None,
           keep: set | frozenset = frozenset()) -> dict:
    """Walk the chain (:func:`cascade.shared.disguise.walk`). ``forecasts``:
    ``{digest: per-window arrays}`` for every scored model (the genesis
    reference under ``genesis``), or ``{"crash": code}`` for a king that
    could not run / gave a non-finite forecast (its crown fails); a model
    absent is RETRY (ours). Owner 2026-12-29 ~13:00 (the duel rule): every
    step is judged on EACH seed of ``windows`` (the public families + that
    seed's hidden group) in Timestral units against the reference's
    forecasts ``ref_q`` (``windows`` order; None = RETRY, ours) and
    ``disguise_margin``; the crown stands on a majority (``>= 2/3``)."""
    crowns = list(crown_chain(state, genesis=genesis) if crowns is None else crowns)
    vac = vacate_events(state, crowns, strikes=int(cfg.bar_fault_strikes),
                        recheck=not bool(genesis))
    R = chain_R(state, crowns, genesis=genesis)
    paths, var_of = chain_var(state, crowns, genesis=genesis)
    # owner 2026-12-31 (disguise_public_k): the public families the copies
    # were built with (the caller's draw; its disguise_short check ran first)
    have = {str(w.get("aug_family")) for w in windows}
    groups = groups_of(windows, tuple(f for f in cfg.disguise_families if f in have))
    seeds = list(range(n_seeds(groups)))
    bar = max(float(cfg.disguise_margin), float(terms.gain_margin))
    idx = list(range(len(windows)))

    def judge(crown: Mapping, king: str) -> dict:
        c = str(crown["challenger"])
        if c in keep or king in keep:
            # re-audit 2: unscorable for a cause not its own: the original verdict
            return {"status": SD.JUDGED, "wins": True, "kept": "original verdict",
                    "margin": bar}
        cq, kq = forecasts.get(c), forecasts.get(king)
        if isinstance(cq, Mapping) and cq.get("crash"):
            return {"status": SD.CRASH, "why": f"challenger crash: {cq['crash']}"}
        if cq is None:
            return {"status": SD.RETRY, "why": f"{c[:16]} not scored"}
        if kq is None or (isinstance(kq, Mapping) and kq.get("crash")):
            return {"status": SD.RETRY, "why": f"king {king[:16]} not scored"}
        try:
            live = live_for(state, crowns, crown, king, genesis=genesis, R=R, paths=paths,
                            var_of=var_of)
        except KeyError as e:
            return {"status": SD.RETRY, "why": str(e)[:200]}
        if live is None:
            return {"status": SD.JUDGED, "wins": False, "why": "no signed live half"}
        if ref_q is None:
            return {"status": SD.RETRY, "why": "no reference forecasts"}
        halves = family_halves(windows, idx, kq, cq, ref_q, cfg=cfg, horizon=horizon,
                               families=groups)
        short = [f for f in groups if f not in halves
                 or int(halves[f].x.size) < int(cfg.disguise_min_per_family)]
        if short:
            return {"status": SD.RETRY, "why": f"disguise_short {short}"}
        live_lcb = float(live["mean"]) - Z95 * float(live["se"])
        tau = getattr(cfg, "live_guard_tau", None)
        live_ok = tau is None or float(tau) < 0.0 or live_lcb >= -float(tau)
        runs = []
        for j in seeds:
            st = disguised_stat(("normal", live["mean"], live["se"]),
                                {g: halves[g] for g in seed_groups(groups, j)},
                                w=float(cfg.public_weight), alpha=terms.alpha,
                                B=terms.bootstrap_B, seed=f"{seed}|{c}|{king}|{j}")
            pub_ok = st["pub_lcb"] >= -terms.tau_public
            runs.append({"seed": j, "wins": bool(st["lcb"] >= bar and st["point"] > 0.0
                                                 and pub_ok and live_ok),
                         "lcb": st["lcb"], "point": st["point"],
                         "disguised": {"point": st["pub_point"], "lcb": st["pub_lcb"],
                                       "by_family": st["by_family"]},
                         "public_guard_ok": bool(pub_ok)})
        wins = SD.majority([r["wins"] for r in runs])
        return {"status": SD.JUDGED, "wins": bool(wins), "seeds": runs,
                "seeds_won": int(sum(r["wins"] for r in runs)), "n_seeds": len(runs),
                "lcb": float(np.median([r["lcb"] for r in runs])), "margin": bar,
                "live": {**live, "lcb": live_lcb}, "live_guard_ok": bool(live_ok)}

    got = SD.walk(crowns, genesis=str(genesis), judge=judge, vacates=vac)
    got.update(crowns=[{k: c[k] for k in ("challenger", "opponent", "block", "job_key",
                                          "live_gain", "live_se", "opponent_outside_chain")}
                       for c in crowns],
               vacates=vac, genesis=str(genesis), margin=bar, n_seeds=len(seeds))
    return json.loads(json.dumps(got, default=_plain, allow_nan=False))


# ── the run record (enforce) ────────────────────────────────────────────────


def retro_pods(rec: Mapping | None) -> list[dict]:
    """Every retro pod the run record holds as not terminated (the one-pod
    ``pod`` field and the fan-out's ``pods``, owner 2026-12-30), once each."""
    seen: dict[str, dict] = {}
    for r in [(rec or {}).get("pod") or {}, *((rec or {}).get("pods") or {}).values()]:
        if isinstance(r, Mapping) and r.get("pod_id") and not r.get("terminated"):
            seen.setdefault(str(r["pod_id"]), dict(r))
    return list(seen.values())


def mark_retro_pod(rec: dict, pod_id: str) -> None:
    for r in [rec.get("pod") or {}, *(rec.get("pods") or {}).values()]:
        if isinstance(r, dict) and str(r.get("pod_id")) == str(pod_id):
            r["terminated"] = True


def run_record(state) -> dict | None:
    rec = (getattr(state, "arch_jobs", None) or {}).get(RUN_KEY)
    return rec if isinstance(rec, dict) and rec.get("role") == RUN_ROLE else None


def begin(state, *, settlement: int, genesis: str) -> dict:
    """The run record at the first ``enforce`` boundary (idempotent). Its
    ledger fields make every ledger walk skip it (role, status
    ``refused``)."""
    rec = run_record(state)
    if rec is not None:
        return rec
    sit = state.wins.get(SLOT)
    rec = {"settlement": int(settlement), "entry_digest": "", "king_digest": "",
           "hotkey": "", "coldkey": "", "uid": 0, "reveal_ts": 0, "king_kind": "arch",
           "status": "refused", "attempts": 0, "stage": "", "error": "", "row": None,
           "pod": {}, "role": RUN_ROLE, "schema": RETRO_SCHEMA, "state": TESTING,
           "started_at": int(settlement), "genesis": str(genesis),
           "sitting_at_start": str(getattr(sit, "rebased_pointer", "") or ""), "tries": []}
    state.arch_jobs[RUN_KEY] = rec
    return rec


def decide(state, *, settlement: int, outcome: Mapping, status_quo: bool = False) -> dict:
    """Record a COMPLETE replay (``decided``): the survivor, the kings with no
    standing crown and every step; the next fold applies it. ``status_quo``
    (re-audit 2, the attempt cap for a cause that is not a king's): nothing
    changes; the sitting king (or the vacant slot) stays, nothing fails."""
    rec = run_record(state)
    if rec is None or rec.get("state") != TESTING:
        raise ValueError("no disguise retro run is testing")
    if status_quo:
        sit = (getattr(state, "wins", None) or {}).get(SLOT)
        cur = str(getattr(sit, "rebased_pointer", "") or "")
        outcome = {**dict(outcome), "survivor": cur or str(rec["genesis"]), "failed": [],
                   "status_quo": True}
    surv = str(outcome["survivor"])
    if surv != str(rec["genesis"]) and reinstate_win(state, surv) is None:
        # owner review 2026-12-29: a survivor with no original win to restore
        # would vacate the slot and restore nothing under a "reinstated" row
        raise ValueError(f"the survivor {surv[:16]} has no original win to restore")
    rec.update(state=DECIDED, decided_at=int(settlement), survivor=surv,
               reinstate="" if surv == rec["genesis"] else surv,
               failed=list(outcome["failed"]), passed=list(outcome["passed"]),
               steps=list(outcome["steps"]), vacates=list(outcome.get("vacates") or []),
               run_checks=dict(outcome.get("run_checks") or {}))
    return rec


def wall_steps(rec: dict, boundary: int, *, record: bool = True) -> int:
    """Re-audit 4 (the global backstop): how many boundaries after its FIRST
    one this run has reached, ``boundary`` included. An append-only list in
    the run record (``wall``), apart from every try counter, so no counter
    reset can move it."""
    b = int(boundary)
    seen = sorted({*[int(x) for x in rec.get("wall") or []], int(rec.get("started_at") or b),
                   *([b] if record else [])})
    if record:                      # re-audit 5 (M2): a paused boundary only reads it
        rec["wall"] = seen[-10_000:]
    return sum(1 for x in seen if seen[0] < x <= b)


def wall_decide(state, *, settlement: int, why: str) -> dict:
    """The STATUS QUO at the wall (re-audit 4): decided with the sitting king
    (or the vacant slot) as the survivor, nothing failed, nothing to
    restore, so the fold changes nothing and the slot un-holds. Never needs
    an original win (unlike :func:`decide`)."""
    rec = run_record(state)
    if rec is None or rec.get("state") != TESTING:
        raise ValueError("no disguise retro run is testing")
    sit = (getattr(state, "wins", None) or {}).get(SLOT)
    cur = str(getattr(sit, "rebased_pointer", "") or "")
    surv = cur or str(rec["genesis"])
    rec.update(state=DECIDED, decided_at=int(settlement), survivor=surv,
               reinstate="" if surv == rec["genesis"] else surv, failed=[], passed=[],
               steps=[], vacates=[], status_quo=str(why)[:200])
    return rec


def shadow_wall_steps(state_dir, boundary: int) -> int:
    """:func:`wall_steps` for a shadow run (beside the state; dropped by
    :func:`shadow_retro_done`)."""
    p, doc = _shadow_doc(state_dir)
    b = int(boundary)
    seen = sorted({*[int(x) for x in doc.get("run_seen") or []], b})
    _atomic(p, {**doc, "run_seen": seen[-10_000:]})
    return sum(1 for x in seen if seen[0] < x <= b)


def note_try(state, *, settlement: int, why: str) -> None:
    rec = run_record(state)
    if rec is not None and rec.get("state") == TESTING:
        rec["tries"] = (list(rec.get("tries") or []) + [{"settlement": int(settlement),
                                                          "why": str(why)[:300]}])[-32:]


def pending(state) -> dict | None:
    rec = run_record(state)
    return rec if rec is not None and rec.get("state") == DECIDED else None


def reinstate_win(state, digest: str):
    """The survivor's ORIGINAL win (its newest crown in the history)."""
    got = [w for w in list(getattr(state, "history", []) or []) + [state.wins.get(SLOT)]
           if w is not None and w.domain == SLOT and str(w.rebased_pointer) == str(digest)]
    return max(got, key=lambda w: (int(w.merge_block), str(w.round_id))) if got else None


def effective_win(state):
    """With a decided, not yet applied run: ``(True, win | None)`` (the
    survivor's win, None = the reference); else ``(False, None)``."""
    rec = pending(state)
    if rec is None:
        return False, None
    d = str(rec.get("reinstate") or "")
    return True, (reinstate_win(state, d) if d else None)


def row_record(rec: Mapping) -> dict:
    """The receipt row field ``disguise_retro`` (plain JSON, finite numbers)."""
    return {"schema": RETRO_SCHEMA, "survivor": rec.get("survivor"),
            "reinstated": rec.get("reinstate") or None, "failed": list(rec.get("failed") or []),
            "passed": list(rec.get("passed") or []), "started_at": rec.get("started_at"),
            "decided_at": rec.get("decided_at"), "genesis": rec.get("genesis")}


def apply_in_fold(state, boundary: int) -> list[dict]:
    """The decided outcome at the fold (crown.fold, before anything else):
    vacate the sitting king unless it survives, put the survivor back with
    its original crown, close the run. Returns the receipt rows (a ``stale``
    vacate row and / or a ``stale`` info row, each carrying
    ``disguise_retro``)."""
    rec = pending(state)
    if rec is None:
        return []
    out = []
    info = row_record(rec)
    sit = state.wins.get(SLOT)
    cur = str(getattr(sit, "rebased_pointer", "") or "")
    surv = str(rec.get("reinstate") or "")
    if cur and cur != surv:
        old = state.wins.pop(SLOT)
        out.append({"domain": SLOT, "stage": "stale", "passed": False, "hotkey": old.hotkey,
                    "track": "arch", "vacated": VACATE, "king_digest": old.rebased_pointer,
                    INFO: info})
    if surv and cur != surv:
        back = reinstate_win(state, surv)
        if back is not None:
            state.wins[SLOT] = back
            if not out:
                out.append({"domain": SLOT, "stage": "stale", "passed": False,
                            "hotkey": back.hotkey, "track": "arch", "stale_reason": INFO,
                            "king_digest": surv, INFO: info})
    if not out:
        out.append({"domain": SLOT, "stage": "stale", "passed": False,
                    "hotkey": str(getattr(sit, "hotkey", "") or ""), "track": "arch",
                    "stale_reason": INFO, "king_digest": cur, INFO: info})
    rec.update(state=APPLIED, applied_at=int(boundary))
    log.warning("laneb_disguise_retro applied boundary=%d survivor=%s failed=%s", boundary,
                (surv or "reference")[:16], [d[:16] for d in rec.get("failed") or []])
    return out


# ── the retro job's pod request ─────────────────────────────────────────────


# the windows one normal lane B job forecasts within job_timeout_seconds: its
# live draw plus the lane D public cut (PUBLIC_KEEP_TOTAL)
JOB_PUBLIC_WINDOWS = 5000


KING_DEADLINE_FACTOR = 1.5


def king_deadline_s(cfg, n_windows: int) -> float:
    """Re-audit 3 (H-A): one past king's TOTAL wall on the retro pod, from
    the job's own wall cap for its window count: ``job_timeout_seconds`` per
    normal job's worth of windows (its live draw + the public cut), at least
    one job's. Overrunning it is the king's own fault (``retro_deadline``)."""
    per_job = max(1, int(getattr(cfg, "live_windows", 2000)) + JOB_PUBLIC_WINDOWS)
    # re-audit 4 (L-1): 1.5x the crown job's allowance (SKU / noise margin)
    return KING_DEADLINE_FACTOR * float(cfg.job_timeout_seconds) * max(
        1.0, float(n_windows) / per_job)


def retro_pod_timeout_s(cfg, n_windows: int, n_kings: int) -> float:
    """The box-side bound of the retro pod: the reference pass plus every
    king's deadline plus a margin, so only a genuinely dead pod is infra."""
    return (float(cfg.job_timeout_seconds) + n_kings * king_deadline_s(cfg, n_windows) * 1.25
            + 1800.0)


def _retro_order(windows: Sequence[Mapping], ctx, seed: int) -> dict:
    """The retro's window order (one seeded shuffle), horizons and batches."""
    from .service import _sub_batches
    from .stats import window_h

    perm = np.random.default_rng(int(seed)).permutation(len(windows))
    ordered = [(HALF, windows[int(i)]) for i in perm]
    horizons = [window_h(w, ctx.horizon) for _h, w in ordered]
    order = _sub_batches(list(range(len(ordered))), horizons, int(ctx.cfg.batch_windows))
    return {"ordered": ordered, "horizons": horizons, "order": order}


def _retro_spec(*, key: str, o: Mapping, kings: Sequence[tuple], ctx, seed: int,
                base: bool = True, extra: Mapping | None = None) -> dict:
    """The retro pod request's ``request.json`` (``kings``: ``[(slot, entry
    dir, artifact)]`` this pod runs)."""
    from .pod_job import REQUEST_SCHEMA
    from .service import _ref_spec
    from .windows import audit_indices, opaque_ids

    ordered, horizons = o["ordered"], o["horizons"]
    retro = {"kings": [{"slot": s, "context": int(a.context),
                        "side_inputs": list(a.side_inputs)} for s, _d, a in kings],
             "audit": audit_indices(len(ordered), seed=int(seed) ^ 0x5A5A,
                                    fraction=float(ctx.cfg.singleton_audit_fraction)),
             # re-audit 3 (H-A): each king's own total wall
             "king_deadline_s": king_deadline_s(ctx.cfg, len(ordered))}
    spec = {"schema": REQUEST_SCHEMA, "job_key": key, "n": len(ordered), "horizons": horizons,
            "contexts": list(ctx.contexts), "order": o["order"], "smoke": [],
            "smoke_horizon": None,
            "defence": False, "audit": [], "audit_tol": float(ctx.cfg.singleton_tol),
            "ref": _ref_spec(ctx), "king": None, "entry": None,
            # the RUN CHECK (owner direction 2026-12-29 ~00:20): every king
            # re-forecasts these hidden windows one at a time after its pass,
            # the window-independence audit a sitting king gets (batch_coupled)
            "retro": retro,
            "base_moe": ctx.base_moe, "param_cap": int(ctx.param_cap),
            "pyramid_sha256": ctx.pyramid_sha256, "k_arch": ctx.cfg.k_arch,
            "batch_slack": ctx.cfg.batch_slack, "min_batch_timeout": ctx.cfg.min_batch_timeout,
            "gpu_mem_cap_mb": ctx.cfg.gpu_mem_cap_mb, "host_mem_cap_mb": ctx.cfg.host_mem_cap_mb,
            "verify": {}, "ids": opaque_ids([w for _h, w in ordered], int(seed)),
            "base": (dict(ctx.cfg.base_model) if base and ctx.cfg.statistic == "base_skill"
                     and ctx.cfg.base_model else None)}
    if extra:
        retro.update(extra.get("retro") or {})
        spec.update({k: v for k, v in extra.items() if k != "retro"})
    return spec


def _retro_side(ordered, kings: Sequence[tuple], ctx) -> dict | None:
    from .side import side_request

    channels = sorted({c for _s, _d, a in kings for c in a.side_inputs})
    if not channels:
        return None
    from .config import effective_pins

    side = side_request(ordered, channels, effective_pins(ctx.cfg))
    side["device"] = ctx.cfg.encoder_device
    return side


def _retro_files(req: Path, kings: Sequence[tuple], ref_dir: Path) -> None:
    from .service import _copy_entry, _place

    (req / "ref").mkdir()
    for f in ("config.json", "weights.safetensors"):
        src = Path(ref_dir) / f
        if src.is_file():
            _place(src, req / "ref" / f)
    (req / "kings").mkdir()
    for s, d, _a in kings:
        _copy_entry(Path(d), req / "kings" / s)


def retro_request(req: Path, *, key: str, windows: Sequence[Mapping], kings: Sequence[tuple],
                  ctx, ref_dir: Path, seed: int) -> dict:
    """Write the retro job's ONE-pod request under ``req`` (histories only,
    never a target): every window in one shuffled order, batched by
    horizon, the reference in ``ref/``, each king in ``kings/<slot>/``
    (``kings``: ``[(slot, entry dir, artifact)]``). Returns ``{"order":
    windows in the shuffled order}``. The layout of the attempts before the
    fan-out (2026-12-30; a saved one is rescued by it, :func:`same_request`);
    new attempts write :func:`retro_shards`."""
    o = _retro_order(windows, ctx, seed)
    ordered = o["ordered"]
    req.mkdir(parents=True, exist_ok=True)
    np.savez(req / "histories.npz", **{f"h{i}": np.asarray(w["history"], dtype=np.float64)
                                       for i, (_h, w) in enumerate(ordered)})
    side = _retro_side(ordered, kings, ctx)
    if side is not None:
        (req / "side.json").write_text(json.dumps(side, sort_keys=True), encoding="utf-8")
    spec = _retro_spec(key=key, o=o, kings=kings, ctx=ctx, seed=seed)
    (req / "request.json").write_text(json.dumps(spec, sort_keys=True), encoding="utf-8")
    _retro_files(req, kings, ref_dir)
    return {"order": [w for _h, w in ordered]}


def shard_count(n_kings: int, max_pods: int) -> int:
    """Owner 2026-12-30 (the retro fan-out): one pod per king, at most
    ``max_parallel_pods``, at least one (the reference and Timestral)."""
    return max(1, min(int(n_kings), max(1, int(max_pods))))


def shard_kings(kings: Sequence, n: int) -> list[list]:
    """The kings (crown order) dealt to ``n`` pods in turn; Timestral runs on
    the last pod (:data:`TIMESTRAL_SHARD`), which then holds the fewest."""
    out: list[list] = [[] for _ in range(int(n))]
    for i, k in enumerate(kings):
        out[i % int(n)].append(k)
    return out


def TIMESTRAL_SHARD(n: int) -> int:          # noqa: N802 — a rule, read as a constant
    return int(n) - 1


def shard_key(key: str, j: int, n: int) -> str:
    return f"{key}|s{int(j)}of{int(n)}"


def retro_common(root: Path, *, windows: Sequence[Mapping], kings: Sequence[tuple], ctx,
                 seed: int) -> dict:
    """The fan-out's shared request part under ``root/common/``: the copies'
    ``histories.npz`` written ONCE (+ ``side.json``); ``{"o", "side", "order"}``
    (the windows in the shuffled order)."""
    from .service import savez_streamed

    o = _retro_order(windows, ctx, seed)
    ordered = o["ordered"]
    common = Path(root) / "common"
    common.mkdir(parents=True, exist_ok=True)
    savez_streamed(common / "histories.npz",
                   ((f"h{i}", np.asarray(w["history"], dtype=np.float64))
                    for i, (_h, w) in enumerate(ordered)))
    side = _retro_side(ordered, kings, ctx)
    if side is not None:
        (common / "side.json").write_text(json.dumps(side, sort_keys=True), encoding="utf-8")
    return {"o": o, "side": side, "order": [w for _h, w in ordered]}


def retro_shard_requests(root: Path, common: Mapping, *, key: str, kings: Sequence[tuple], ctx,
                         ref_dir: Path, seed: int, shards: int, timestral: Mapping) -> list[dict]:
    """Owner 2026-12-30 (lane B judging scales across pods): one request per
    pod under ``root/s<j>/req/``, the shared ``common/`` files hard-linked.
    Every pod gets the SAME windows, order, batches, hidden audit and per-king
    deadline as the one-pod request, the reference in ``ref/`` (its walls give
    every pod's per-batch timeouts on that pod's own GPU, as before; only the
    first pod returns its forecasts, ``retro.ref_out``, audit H1) and only ITS
    kings (:func:`shard_kings`, slots unchanged); the last pod also forecasts
    the Timestral reference on every copy (``timestral``, no ``idx``). No pod
    runs the base model (the replay never reads it). Returns ``[{"j", "dir",
    "key", "kings", "timestral"}]``."""
    from .service import TIMESTRAL_POD_MARGIN_S, _place, timestral_allowance_s

    o = common["o"]
    n = int(shards)
    cdir = Path(root) / "common"
    out = []
    for j, ks in enumerate(shard_kings(kings, n)):
        req = Path(root) / f"s{j}" / "req"
        req.mkdir(parents=True)
        _place(cdir / "histories.npz", req / "histories.npz")
        if common.get("side") is not None:
            _place(cdir / "side.json", req / "side.json")
        k = shard_key(key, j, n)
        tspec = None
        if j == TIMESTRAL_SHARD(n):
            tspec = {**dict(timestral), "timeout_s": timestral_allowance_s(len(o["ordered"]))
                     - TIMESTRAL_POD_MARGIN_S}
        spec = _retro_spec(key=k, o=o, kings=ks, ctx=ctx, seed=seed, base=False,
                           extra={"retro": {"shard": j, "shards": n, "ref_out": j == 0},
                                  **({"timestral": tspec} if tspec else {})})
        (req / "request.json").write_text(json.dumps(spec, sort_keys=True), encoding="utf-8")
        _retro_files(req, ks, ref_dir)
        out.append({"j": j, "dir": Path(root) / f"s{j}", "key": k, "kings": list(ks),
                    "timestral": tspec})
    return out


def retro_shards(root: Path, *, key: str, windows: Sequence[Mapping], kings: Sequence[tuple],
                 ctx, ref_dir: Path, seed: int, shards: int, timestral: Mapping) -> dict:
    """:func:`retro_common` + :func:`retro_shard_requests` (the rescue's
    rebuild): ``{"order", "shards"}``."""
    c = retro_common(root, windows=windows, kings=kings, ctx=ctx, seed=seed)
    return {"order": c["order"],
            "shards": retro_shard_requests(root, c, key=key, kings=kings, ctx=ctx,
                                           ref_dir=ref_dir, seed=seed, shards=shards,
                                           timestral=timestral)}


def retro_rows(windows: Sequence[Mapping], horizon: int) -> int:
    """Audit H1: the forecast rows of one model on the retro's copies."""
    from .stats import window_shapes

    return int(sum(int(np.prod(sh[:-1])) for sh in window_shapes(list(windows), horizon)))


def _sha_stream(fh) -> str:
    import hashlib

    h = hashlib.sha256()
    for chunk in iter(lambda: fh.read(1 << 22), b""):
        h.update(chunk)
    return h.hexdigest()


def _npz_members(path: Path) -> dict[str, str]:
    """``{member: sha256 of its bytes}`` (the ``.npy`` payloads; the zip's
    own timestamps never enter), one member at a time."""
    import zipfile

    with zipfile.ZipFile(path) as zf:
        out = {}
        for zi in zf.infolist():
            with zf.open(zi) as fh:
                out[zi.filename] = _sha_stream(fh)
        return out


def _tree(root: Path) -> dict[str, str]:
    if not root.is_dir():
        return {}
    out = {}
    for f in sorted(root.rglob("*")):
        if f.is_file():
            with f.open("rb") as fh:
                out[str(f.relative_to(root))] = _sha_stream(fh)
    return out


def same_request(saved: Path, rebuilt: Path) -> str:
    """Why the retro pod request ``saved`` (as pushed) is NOT the one
    ``rebuilt`` from the run's inputs, or ``""`` when it is: ``request.json``
    and ``side.json`` byte for byte, every ``histories.npz`` member's bytes,
    the reference's and every king's files by sha256 (2026-12-30: the
    rescue of a pulled reply after the box OOM, :meth:`.dispatch.Dispatcher.
    _retro_rescue`)."""
    saved, rebuilt = Path(saved), Path(rebuilt)
    for name in ("request.json", "side.json"):
        a, b = saved / name, rebuilt / name
        if a.is_file() != b.is_file():
            return f"{name}: present in one request only"
        if a.is_file() and a.read_bytes() != b.read_bytes():
            return f"{name} differs"
    if _npz_members(saved / "histories.npz") != _npz_members(rebuilt / "histories.npz"):
        return "histories.npz differs"
    for sub in ("ref", "kings"):
        if _tree(saved / sub) != _tree(rebuilt / sub):
            return f"{sub}/ files differ"
    return ""


def retro_forecasts(out: Path, reply: Mapping, ordered: Sequence[Mapping], kings: Sequence[tuple],
                    *, horizon: int, genesis: str, need_ref: bool = True) -> tuple[dict, object]:
    """``({digest: per-window arrays | {"crash": code}}, base_q)`` of a retro
    reply (``kings``: ``[(slot, digest)]``). A missing / malformed reference
    or base forecast is ours (``ValueError``: retried)."""
    from .service import _forecasts
    from .stats import entry_forecast_problem, window_shapes

    shapes = window_shapes(list(ordered), horizon)
    keys = ["ref_q", "base_q", *[f"{s}_q" for s, _d in kings]]
    # 2026-12-30 07:43 the live validator was OOM-killed reading an 11.3 GB
    # retro reply whole (8 models x 10,627 copies): every model is read per
    # window from the stored npz member (.stats.LazyRows), never at once
    got = dict(zip(keys, _forecasts(out, shapes, *keys, lazy="strict"), strict=True))
    if need_ref and (not got["ref_q"] or entry_forecast_problem(got["ref_q"], shapes)
                     is not None):
        raise ValueError("the reference's forecasts are missing or unusable")
    if got["base_q"] is False:
        raise ValueError("the base model's forecast shape")
    fc: dict = {str(genesis): got["ref_q"]} if need_ref else {}
    per = reply.get("kings") or {}
    for s, d in kings:
        r = per.get(s) or {}
        if not r.get("ok"):
            fc[d] = {"crash": str(r.get("code") or "could_not_run")}
            continue
        q = got[f"{s}_q"]
        why = "forecast_malformed" if not q else entry_forecast_problem(q, shapes)
        fc[d] = {"crash": why} if why is not None else q
    return fc, got["base_q"]


def run_checks(reply: Mapping, kings: Sequence[tuple], forecasts: Mapping) -> dict:
    """``{digest: {"ok", "code", "audit_n", "audit_max_rel"}}``: each king's
    RUN CHECK on the judge image (it built, ran every batch, forecast finite
    and well-formed, and passed the hidden singleton audit: batch_coupled).
    A failed check is a crash in the walk (its crown fails)."""
    per = reply.get("kings") or {}
    out = {}
    for s, d in kings:
        r = per.get(s) or {}
        f = forecasts.get(d)
        crash = f.get("crash") if isinstance(f, Mapping) else None
        out[d] = {"ok": crash is None, "code": crash or "", "slot": s,
                  "audit_n": r.get("audit_n"), "audit_max_rel": _f(r.get("audit_max_rel"))}
    return out


def write_retro_record(state_dir, settlement: int, rec: Mapping) -> Path | None:
    return _atomic(record_dir(state_dir) / "retro" / f"{int(settlement)}.json", rec)


def log_retro(boundary: int, mode_: str, out: Mapping) -> None:
    if out.get("state") != SD.COMPLETE:
        # re-audit 5 (L): "retro pod running" is info (never paged)
        lvl = logging.INFO if out.get("cause") == "running" else logging.WARNING
        log.log(lvl, "laneb_disguise_retro mode=%s boundary=%s state=%s why=%s", mode_,
                boundary, out.get("state"), out.get("why"))
        return
    for s in out.get("steps") or []:
        if s.get("event"):
            log.info("laneb_disguise_retro mode=%s boundary=%s event=%s digest=%s reason=%s",
                     mode_, boundary, s["event"], str(s["digest"])[:16], s.get("reason"))
            continue
        lv = s.get("live") or {}
        log.info("laneb_disguise_retro mode=%s boundary=%s step=%s vs=%s wins=%s lcb=%s live=%s "
                 "live_how=%s disguised=%s status=%s", mode_, boundary,
                 str(s["challenger"])[:16], str(s["vs"])[:16], s.get("wins"), _r(s.get("lcb")),
                 _r(lv.get("mean")), lv.get("how"), _r((s.get("disguised") or {}).get("point")),
                 s.get("status"))
    log.warning("laneb_disguise_retro mode=%s boundary=%s survivor=%s would_vacate_or_burn=%s",
                mode_, boundary, str(out.get("survivor"))[:16],
                [str(d)[:16] for d in out.get("failed") or []])


def _shadow_doc(state_dir) -> tuple[Path, dict]:
    p = record_dir(state_dir) / "retro_shadow.json"
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        doc = {}
    return p, doc if isinstance(doc, dict) else {}


def shadow_retro_due(state_dir, boundary: int, every: int) -> bool:
    """Shadow: the retro runs at the FIRST shadow settlement (the owner's
    review needs one outcome), then once per ``every`` settlements when
    ``every > 0`` (``0``, the default: never again; owner rule 2026-12-03,
    judge pods on demand). A counter of the boundaries seen, beside the
    state; a boundary already seen is never due again (a re-call). The run
    counts only once it SUCCEEDS (:func:`shadow_retro_done`, 2026-12-29 dry
    run: a failed first shadow retro was never retried): until then every
    new boundary is due."""
    p, doc = _shadow_doc(state_dir)
    seen = int(doc.get("seen") or 0)
    if int(doc.get("last_boundary") or 0) == int(boundary):
        return False
    seen += 1
    ok_at = doc.get("ok_seen")
    due = ok_at is None or (int(every) > 0 and seen - int(ok_at) >= int(every))
    _atomic(p, {**doc, "seen": seen, "last_boundary": int(boundary)})
    return due


def shadow_retro_done(state_dir, boundary: int) -> None:
    """Record a COMPLETE shadow retro at ``boundary`` (the interval counts
    from here)."""
    p, doc = _shadow_doc(state_dir)
    doc = {k: v for k, v in doc.items() if k != "run_seen"}    # re-audit 4: the next run's wall
    _atomic(p, {**doc, "ok_seen": int(doc.get("seen") or 0), "ok_boundary": int(boundary)})
    # reaudit 1159c L-a: the next shadow run counts its own king refusals
    with contextlib.suppress(OSError):
        (Path(state_dir) / SIDE_DIR / "retro_tries.json").unlink()


__all__ = ["APPLIED", "DECIDED", "HALF", "INFO", "NO_CHAIN", "RETRO_SCHEMA", "RUN_KEY",
           "RUN_ROLE", "SCHEMA", "TESTING", "VACATE", "apply_in_fold", "begin", "build_windows",
           "chain_R", "chain_var", "crown_chain", "decide", "direct_live", "disguised_stat",
           "effective_win", "family_counts", "family_halves", "family_order", "floor_record",
           "job_families", "job_record", "judge_disguised", "live_for", "log_job_record", "log_retro", "mode",
           "note_try", "on", "pending", "reinstate_win", "replay", "retro_forecasts",
           "retro_request", "row_record", "run_checks", "run_record", "shadow_retro_done",
           "shadow_retro_due", "short_families", "shadow_wall_steps", "vacate_events",
           "wall_decide", "wall_steps", "write_job_record", "write_retro_record"]
