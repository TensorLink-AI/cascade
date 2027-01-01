"""Lane D augmentation guard: the aug windows (owner 2026-12-26, "add the
augment test to lane D as well"; the lane B guard it mirrors is
``cascade/laneb_arch/augment.py``). Since 2026-12-28 (owner: "implement the
original augmentation design") the copies use the transforms of the owner's
2026-12-26 memorisation test v2. Numpy only. The windows are built and
scored on the lane D eval host, where the public half is cut; the box sends
a request and gets per-window scores back, as for the public half.

Why: a model that memorised the published series of a public benchmark has
a large edge on those exact series, and that edge collapses once they are
disguised. The lane B king 3ef32578 went from GIFT CRPS .285 to .320
(tsmix), .516 (tirex) and .425 (mvmix), while honest models barely moved
(lane D king d71f .484 to .472 / .486 / .521; the 69.02M reference .542 to
.525 / .541 / .575). The lane D public half is drawn from public datasets
(GiftEvalPretrain, RMISC), so the same check applies. The guard re-scores
every public-scored model on seeded copies of the public windows and
compares the edge (:mod:`.lane_d_aug_guard`).

Each copy is ONE kept public window (its ``parent``; history cut to
``max_history``, then its target: the WHOLE series, the truth is the
transformed series) under ONE transform family
(:mod:`cascade.shared.aug_transforms`, the 12-26 builder's code verbatim,
params and citations in its ``PARAMS``):

* ``tsmix``: Chronos TSMixup. ``K = 3``, ``Dirichlet(1.5)`` weights,
  mean-scaled, end-aligned. The partners are OTHER kept public windows of
  the parent's SAME dataset (``source`` and ``family``) and channel count,
  never the parent's own series and never live pool data;
* ``tirex``: TiRex amplitude modulation ``p = .5``, censoring ``p = .5``,
  spikes ``p = .05``, per channel;
* ``mvmix``: the Chronos-2 multivariatizer, multichannel parents only.

There is no stacking and no affine map; the 12-26 manifests have neither.
A parent tries its families in a seeded order and gets ONE copy, from the
first family that applies and yields a scorable, changed copy. Every draw
comes from ``sha256("lane-d-aug/2:<boundary block hash>:<parent window
id>:<family>")``; the order seed ends in ``:order``. A new block hash gives
a new copy of the same series. A copy is redrawn (the stream continues, up
to :data:`MAX_DRAWS`) when it is unchanged or would not be scorable by the
public half's own rules. Parents are the kept public windows in the order of
``sha256("lane-d-aug/2:<block hash>:parent:<window id>")``, the first that
yield a copy, up to ``aug_windows`` copies.

Lane D differs from lane B in two places, both because lane D runs fixed
WEIGHTS in our own scorer (no miner code ever sees a request):

* twins are NOT withheld: the copies' parents are judged public windows, so
  the guard compares each model's edge on a copy with its edge on the very
  same series (a paired, more powerful test). Nothing in a lane D forecast
  can look across windows. The copies are still forecast in their own call
  (``aug``), never batched with the public windows;
* there is no fresh-launch audit (there is no launch to audit).

Shadow only by design (``[lane_d] aug_guard_mode``): the request is a
separate eval host call AFTER the public half, so the public half's request,
reply and timing are byte for byte what they were.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence

import numpy as np

from ..shared import aug_transforms as T

AUG_TAG = "lane-d-aug/2"
AUG_MODES = ("off", "shadow", "enforce")
FAMILIES = T.FAMILIES                           # tsmix, tirex, mvmix (one per copy)
# /3 (owner 2026-12-29): the spec names the copies' ``levels`` ("history":
# every level from the history, aug_transforms); a pre-/3 host refuses it, so
# it never builds whole-window copies for this box
AUG_REQUEST_SCHEMA = "lane-d-aug-request/3"     # the box's aug spec
AUG_COMMAND_SCHEMA = "lane-d-aug-command/1"     # the eval host's `aug` request
AUG_REPLY_SCHEMA = "lane-d-aug-reply/1"
AUG_CUT_SCHEMA = "lane-d-aug-cut/1"             # the eval host's aug window cache key
AUG_MAX_HISTORY = 32768
MAX_DRAWS = 16
# the public half's own drop rule (lane_d_public.PUBLIC_MIN_FINITE_HISTORY,
# one model patch); repeated here so this module stays import-light
MIN_FINITE_HISTORY = 32


def aug_mode(cfg) -> str:
    return str(getattr(cfg, "aug_guard_mode", "off") or "off")


def aug_on(cfg) -> bool:
    """The guard runs (shadow or enforce) and there is a public half to copy."""
    return aug_mode(cfg) in ("shadow", "enforce") \
        and float(getattr(cfg, "public_weight", 0.0) or 0.0) > 0.0


def aug_request(cfg, *, contexts: Sequence[int]) -> dict | None:
    """The box's aug spec for one settlement (the same for every digest), or
    ``None`` when the guard is off. The copies need nothing but the public
    half's own cut windows (no pool snapshot, no clock)."""
    if not aug_on(cfg):
        return None
    ctx = max([int(c) for c in contexts] or [4096])
    return {"schema": AUG_REQUEST_SCHEMA, "tag": AUG_TAG, "windows": int(cfg.aug_windows),
            "families": [str(f) for f in cfg.aug_families],
            "max_history": int(min(ctx, AUG_MAX_HISTORY)), "levels": "history"}


def check_aug_request(spec) -> dict:
    """The eval host's check of an aug spec (``ValueError`` otherwise)."""
    if not isinstance(spec, dict) or spec.get("schema") != AUG_REQUEST_SCHEMA \
            or spec.get("tag") != AUG_TAG:
        raise ValueError(f"not a {AUG_REQUEST_SCHEMA} ({AUG_TAG}) aug spec")
    n, hist = spec.get("windows"), spec.get("max_history")
    if any(type(v) is not int for v in (n, hist)) or n < 1 or hist < 1:
        raise ValueError("aug spec windows / max_history must be positive ints")
    fams = spec.get("families")
    if not isinstance(fams, list) or not fams or any(f not in FAMILIES for f in fams) \
            or len(set(fams)) != len(fams):
        raise ValueError(f"aug spec families must be a non-empty subset of {FAMILIES}")
    if spec.get("levels") not in T.LEVELS:
        raise ValueError(f"aug spec levels must be one of {list(T.LEVELS)}")
    return spec


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def aug_key(*, draws: Sequence[Mapping], block_hash: str, max_channels: int,
            contexts: Sequence[int], keep: Mapping | None, spec: Mapping) -> str:
    """What a settlement's aug windows depend on (no digest, no context: every
    model of the settlement gets the same copies)."""
    return hashlib.sha256(_canon({
        "schema": AUG_CUT_SCHEMA, "draws": [dict(d) for d in draws],
        "block_hash": str(block_hash), "max_channels": int(max_channels),
        "contexts": [int(c) for c in contexts],
        "keep": None if keep is None else {"total": int(keep["total"]),
                                           "series": dict(keep["series"])},
        "spec": dict(spec)})).hexdigest()


def _seed(block_hash: str, *parts: str) -> int:
    s = ":".join([AUG_TAG, str(block_hash), *[str(p) for p in parts]])
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


def parent_rank(block_hash: str, window_id: str) -> str:
    return hashlib.sha256(f"{AUG_TAG}:{block_hash}:parent:{window_id}".encode()).hexdigest()


def dataset_key(w: Mapping) -> tuple[str, str]:
    """The ``tsmix`` partner group: the window's ``(source, family)``, its
    public source and dataset, as in its bootstrap cluster."""
    return str(w.get("source") or ""), str(w.get("family") or "")


def _series_id(w: Mapping) -> str:
    return str(w.get("series_id") or w["window_id"])


def build_aug_windows(parents: Sequence[Mapping], *, block_hash: str, n: int,
                      families: Sequence[str], max_history: int,
                      levels: str = "history") -> list[dict]:
    """Up to ``n`` aug windows (``window_id`` order), one per parent: the
    parents (the kept public windows) in :func:`parent_rank` order until
    ``n`` are built (a parent no family can copy is skipped; a draw dropped
    on its TARGET ends that parent's copy and counts toward ``n``, never
    moving on to the next family or parent: review P0 follow-up,
    2027-01-01). The ``tsmix``
    partners are the other parents of the same dataset and channel count
    (whole windows, history cut to ``max_history``). Deterministic in
    (parents, block hash, n, families, max_history, levels); ``levels``:
    :func:`cascade.shared.aug_transforms.make_copy`'s (the guard scores
    ``"history"`` copies, owner 2026-12-29)."""
    for f in families:
        if f not in FAMILIES:
            raise ValueError(f"unknown augmentation family {f!r}")
    groups: dict[tuple, list[Mapping]] = {}
    for w in sorted(parents, key=lambda w: str(w["window_id"])):
        c = T.channels(w)
        if c is not None:
            groups.setdefault((*dataset_key(w), c), []).append(w)
    out = []
    used = 0                  # copies made + target-check drops (the slots used)
    for p in sorted(parents, key=lambda w: parent_rank(block_hash, str(w["window_id"]))):
        if used >= int(n):
            break
        pid = str(p["window_id"])
        h = int(np.shape(p["target"])[-1])
        got = T.window_series(p, h, max_history)
        if got is None:
            continue
        S, L = got
        sid = _series_id(p)
        pool = T.WindowPool([q for q in groups.get((*dataset_key(p), int(S.shape[0])), ())
                             if _series_id(q) != sid], max_history)
        for fam in T.family_order(families, np.random.default_rng(_seed(block_hash, pid,
                                                                          "order"))):
            ev: list = []
            made = T.make_copy(fam, S, L, np.random.default_rng(_seed(block_hash, pid, fam)),
                               pool, min_finite_history=MIN_FINITE_HISTORY,
                               max_draws=MAX_DRAWS, levels=levels, trace=ev)
            if made is None:
                if T.dropped(ev):
                    # review P0 follow-up (2027-01-01): a target-check drop
                    # ends this parent's copy (never the next family) and
                    # uses up its slot
                    used += 1
                    break
                continue
            used += 1
            hist, tgt, _rec = made
            if np.ndim(p["history"]) == 1:
                hist, tgt = hist[0], tgt[0]
            out.append({"window_id": f"aug|{pid}|{fam}", "parent": pid,
                        "source": str(p["source"]), "family": str(p["family"]),
                        "freq": str(p.get("freq") or ""),
                        "seasonal_period": int(p["seasonal_period"]), "aug_family": fam,
                        "history": hist, "target": tgt})
            break
    out.sort(key=lambda w: w["window_id"])
    return out


# ── the eval host's aug command ─────────────────────────────────────────────


def _score_rows(windows: Sequence[Mapping], fc: Mapping) -> list[dict]:
    """One model's ``[{window_id, parent, source, family, aug_family, crps,
    mase}]`` on the aug windows (``None`` scores where a window does not
    score)."""
    from ..eval.lane_d_scorer import score_window
    from .lane_d_public import scale_history

    rows = []
    for w in windows:
        try:
            c, m = score_window(np.asarray(fc[w["window_id"]], dtype=np.float64), w["target"],
                                scale_history(w["history"]), int(w["seasonal_period"]))
            c, m = float(c), float(m)
            if not (np.isfinite(c) and np.isfinite(m)):
                c = m = None
        except (ValueError, KeyError):
            c = m = None
        rows.append({"window_id": w["window_id"], "parent": w["parent"], "source": w["source"],
                     "family": w["family"], "aug_family": w["aug_family"], "crps": c,
                     "mase": m})
    return rows


def aug_scores_entry(forecast_entry, *, parents_of, spec: Mapping, block_hash: str,
                     key: str, context: int, cut_cache=None, spare_of=None) -> dict:
    """One digest's aug reply body (eval host). ``forecast_entry(cut windows,
    horizon) -> array`` forecasts; ``parents_of()`` gives the kept public
    windows (called only when the aug windows are not cached under ``key``).
    The aug windows are built once per settlement and reused by every digest
    (``cut_cache``). Raises on any failure (the caller turns it into a typed
    refusal; the public half is never touched). ``spare_of(parents, rule)``
    (owner 2027-01-01, #1175 follow-up) gives a disguise spec's confirmation
    parents (the draw's spare windows) when the spec asks for them
    (``confirm_parents``); None / absent: no confirmation copies."""
    from ..eval.lane_d_forecasts import _split_rows

    t0 = time.monotonic()
    got = cut_cache.load(key) if cut_cache is not None else None
    parents = spare = spare_err = None
    if got is not None:
        wins, info = got[0], {**dict((got[1].get("info") or [{}])[0]), "cached": True}
    else:
        parents = parents_of()
        from .lane_d_disguise import REQUEST_SCHEMA as DISGUISE_REQUEST_SCHEMA

        if spec.get("schema") == DISGUISE_REQUEST_SCHEMA:
            # owner 2026-12-28 ~23:40: the disguised public half's copies
            # (cascade/validator/lane_d_disguise.py), per family
            from .lane_d_disguise import build_disguised_windows, confirm_parents_of

            # owner 2027-01-01 (#1175 follow-up): the confirmation's ADDITIONAL
            # parents (the draw's spare windows), never the kept cut
            rule = confirm_parents_of(spec)
            if rule is not None and spare_of is not None:
                try:
                    spare = spare_of(parents, rule)
                except Exception as e:  # noqa: BLE001 — the confirmation only, never the verdict
                    # no confirmation copies this call (the box: unavailable);
                    # not cached, so a retry re-reads the same predetermined set
                    spare_err = f"{type(e).__name__}"
                    import logging

                    logging.getLogger("cascade.validator.lane_d_aug").warning(
                        "lane_d_aug_confirm_parents_failed %s: %s", type(e).__name__,
                        str(e)[:200])
            wins = build_disguised_windows(parents, block_hash=str(block_hash),
                                           per_family=int(spec["per_family"]),
                                           families=list(spec["families"]),
                                           max_history=int(spec["max_history"]),
                                           levels=str(spec["levels"]),
                                           # owner 2026-12-29 ~13:00: the hidden draws
                                           hidden=spec.get("hidden"), confirm_parents=spare)
        else:
            wins = build_aug_windows(parents, block_hash=str(block_hash),
                                     n=int(spec["windows"]), families=list(spec["families"]),
                                     max_history=int(spec["max_history"]),
                                     levels=str(spec["levels"]))
        fam: dict[str, int] = {}
        for w in wins:
            fam[w["aug_family"]] = fam.get(w["aug_family"], 0) + 1
        info = {"parents": len(parents), "families": dict(sorted(fam.items())),
                "partners": "public, same dataset"}
        if spare is not None:
            info["confirm_parents"] = len(spare)
        if spare_err is not None:
            info["confirm_parents_error"] = spare_err
        if cut_cache is not None and spare_err is None:
            cut_cache.store(key, wins, {"info": [dict(info)]})
        info = {**info, "cached": False}
    groups = spec.get("score_groups")
    if spec.get("real_guard_k"):
        # owner 2026-12-31: the real-data guard's raw parents, the parents in
        # memory reused (cascade/validator/lane_d_real_guard.py)
        from .lane_d_real_guard import with_raw_parents

        wins = with_raw_parents(wins, spec, groups,
                                parents_of if parents is None else (lambda: parents),
                                block_hash)
    t1 = time.monotonic()
    if groups is not None:
        # re-audit N3 (the resumable retro): one call scores only these copy
        # groups (the copies themselves are built and cached once, ``key``)
        want = {str(g) for g in groups}
        wins = [w for w in wins if str(w["aug_family"]) in want]
    by_h: dict[int, list[dict]] = {}
    for w in wins:
        by_h.setdefault(int(np.shape(w["target"])[-1]), []).append(w)
    fc: dict = {}
    for hz in sorted(by_h):
        cut = [{"window_id": w["window_id"],
                "history": np.asarray(w["history"])[..., -int(context):]} for w in by_h[hz]]
        fc.update(_split_rows(forecast_entry(cut, hz), cut))
    t2 = time.monotonic()
    return {"schema": AUG_REPLY_SCHEMA, "ok": True, "tag": AUG_TAG, "key": key,
            "windows": len(wins), "info": info, "rows": _score_rows(wins, fc),
            "seconds": {"build": round(t1 - t0, 3), "forecast": round(t2 - t1, 3)}}


__all__ = ["AUG_COMMAND_SCHEMA", "AUG_MODES", "AUG_REPLY_SCHEMA", "AUG_REQUEST_SCHEMA",
           "AUG_TAG", "FAMILIES", "aug_key", "aug_mode", "aug_on", "aug_request",
           "aug_scores_entry", "build_aug_windows", "check_aug_request", "dataset_key",
           "parent_rank"]
