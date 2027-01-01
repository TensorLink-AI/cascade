"""Lane B augmentation guard windows ("edge retention", owner 2026-12-26).
Since 2026-12-28 (owner: "implement the original augmentation design") the
copies use the transforms of the owner-approved 2026-12-26 memorisation
test v2. Box side, numpy only; the targets never leave the box.

TWINS WITHHELD: every aug window is a copy of a public series held OUT of
the job's public half. :func:`.service._aug_windows` draws the parents from
the public suites the settlement did NOT draw (#1144), else from candidates
the half did not take, so a model never sees the original next to its copy.

Each copy is ONE parent window (history and target concatenated: the WHOLE
series, the truth is the transformed series) under ONE transform family
(:mod:`cascade.shared.aug_transforms`, the 12-26 builder's code verbatim,
params and citations in its ``PARAMS``):

* ``tsmix``: Chronos TSMixup. ``K = 3``, ``Dirichlet(1.5)`` weights,
  mean-scaled, end-aligned. The partners are OTHER PUBLIC series of the
  parent's SAME dataset (``source`` and ``family``) and dimensionality,
  taken from the same withheld candidates and never from a series the job
  scores. Live pool data is never used;
* ``tirex``: TiRex amplitude modulation ``p = .5``, censoring ``p = .5``,
  spikes ``p = .05``, per variate;
* ``mvmix``: the Chronos-2 multivariatizer, multivariate parents only.

There is no stacking and no affine map; the 12-26 manifests have neither.
A parent tries its families in a seeded order (:func:`aug_transforms.
family_order`) and gets ONE copy, from the first family that applies and
yields a scorable, changed copy. The families therefore share the parents
at random, and no parent is shown under two disguises in one launch. Every
draw comes from the parent's per-settlement seed
``sha256("laneb-arch-aug/2:<boundary block hash>:<settlement>:<parent
window id>:<family>")``. The order seed ends in ``:order`` instead of a
family. Two block hashes give two different copies of one series, so a
miner cannot precompute them.

A copy is REDRAWN (the stream continues, up to :data:`MAX_DRAWS`) when it
is unchanged (``tsmix`` ``k = 1``, a ``tirex`` draw with no op) or fails
lane D's scorability (:func:`aug_transforms.aug_problem`, with
:data:`MIN_FINITE_HISTORY`). Leading all-NaN history columns are trimmed as
``lane_d_public.build_window`` trims them. Every data-dependent level (the
``tsmix`` rescale, the censor quantile, the spike std) is taken from the
window's HISTORY only (:data:`LEVELS`, owner 2026-12-29: no target leakage).

Window id ``aug|<parent window id>|<family>``; the pod sees only per-job
opaque ids. The verdict row's ``aug_guard.by_family`` / ``by_transform`` are
keyed by ``tsmix`` / ``tirex`` / ``mvmix``; with one family per copy the two
tables are equal.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

import numpy as np

from ..shared import aug_transforms as T

AUG_TAG = "laneb-arch-aug/2"
FAMILIES = T.FAMILIES                           # tsmix, tirex, mvmix (one per copy)
HALF = "aug"                                    # the request's half label of an aug window
MAX_DRAWS = 16                                  # redraws per (parent, family)
MIN_FINITE_HISTORY = 128                        # lane D's PUBLIC_MIN_HISTORY
# owner 2026-12-29 (target leakage): every data-dependent level of a copy (the
# tsmix rescale, the tirex censor quantile, the spike std) comes from the
# window's HISTORY only, so the disguised history carries nothing of the target
# (aug_transforms "THE LEVELS"; the 12-26 bit-exact replay keeps "whole")
LEVELS = "history"
# the request's fresh-launch decoys: plain windows forecast again next to the
# aug windows (a share of the aug count), so a launch cannot tell them apart
DECOY_FRACTION = 0.5


def aug_seed(block_hash: str, settlement: int, window_id: str, family: str) -> int:
    s = f"{AUG_TAG}:{block_hash}:{int(settlement)}:{window_id}:{family}"
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


def dataset_key(w: Mapping) -> tuple[str, str]:
    """The ``tsmix`` partner group: the window's ``(source, family)``, its
    suite and dataset / config, as in its bootstrap cluster."""
    return str(w.get("source") or ""), str(w.get("family") or "")


def _series_id(w: Mapping) -> str:
    from .windows import series_key

    return series_key(w)


def _groups(partners: Sequence[Mapping]) -> dict[tuple, list[Mapping]]:
    """``{(source, family, C): [window]}`` in ``window_id`` order."""
    out: dict[tuple, list] = {}
    for w in sorted(partners, key=lambda w: str(w["window_id"])):
        c = T.channels(w)
        if c is not None:
            out.setdefault((*dataset_key(w), c), []).append(w)
    return out


def augment_windows(parents: Sequence[Mapping], partners: Sequence[Mapping], *,
                    block_hash: str, settlement: int, families: Sequence[str],
                    horizon: int | None = None, limit: int | None = None) -> list[dict]:
    """At most one aug window per parent (a parent no family can copy is
    dropped), in ``parents`` order, at most ``limit`` (a draw dropped on its
    TARGET ends that parent's copy and counts toward ``limit``, never moving
    on to the next family or parent: review P0 follow-up, 2027-01-01).
    ``parents``: public
    series held OUT of the job's public half. ``partners``: the ``tsmix``
    partner candidates, the withheld public candidates (a parent's own
    series is never its partner). Empty means no ``tsmix``."""
    from .stats import window_h

    for f in families:
        if f not in FAMILIES:
            raise ValueError(f"unknown augmentation family {f!r}")
    groups = _groups(partners)
    out = []
    used = 0                  # copies made + target-check drops (the slots used)
    for p in parents:
        if limit is not None and used >= int(limit):
            break
        pid = str(p["window_id"])
        h = window_h(p, horizon)
        got = T.window_series(p, h)
        if got is None:
            continue
        S, L = got
        sid = _series_id(p)
        pool = T.WindowPool([q for q in groups.get((*dataset_key(p), int(S.shape[0])), ())
                             if _series_id(q) != sid])
        order = T.family_order(families, np.random.default_rng(
            aug_seed(block_hash, settlement, pid, "order")))
        for fam in order:
            rng = np.random.default_rng(aug_seed(block_hash, settlement, pid, fam))
            ev: list = []
            made = T.make_copy(fam, S, L, rng, pool, min_finite_history=MIN_FINITE_HISTORY,
                               max_draws=MAX_DRAWS, levels=LEVELS, trace=ev)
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
            keep = {k: v for k, v in p.items() if k not in ("window_id", "history", "target")}
            out.append({**keep, "window_id": f"{HALF}|{pid}|{fam}", "history": hist,
                        "target": tgt, "h": int(h), "parent": pid, "aug_family": fam})
            break
    return out


__all__ = ["AUG_TAG", "DECOY_FRACTION", "FAMILIES", "HALF", "aug_seed", "augment_windows",
           "dataset_key"]
