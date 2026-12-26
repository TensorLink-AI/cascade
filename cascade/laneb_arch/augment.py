"""Lane B augmentation guard windows ("edge retention", owner 2026-12-26:
"a guard that augments the evals and if it's over a threshold it can't
win"; red-team revision the same day). Box side, numpy only; the targets
never leave the box.

TWINS WITHHELD: every aug window is a copy of a public series that is held
OUT of the job's public half (:func:`.service._aug_windows` draws the
parents from the candidates the half did not take), so a model never sees
the original next to its copy.

Each copy is ONE parent series under a random STACK of transforms, every
parameter continuous and drawn from the parent's per-settlement seed
``sha256("laneb-arch-aug/1:<boundary block hash>:<settlement>:<parent
window id>")`` (two block hashes give two different copies of one series):

1. always a random AFFINE map ``a x + b`` (``log a`` and ``b / mean|x|``
   uniform) before anything else. The lane B statistic is affine-invariant
   (the base-skill CRPS term is a ratio of pinball losses over the same
   ``sum |y|``, MASE is scale- and shift-free), so it is never undone;
2. then 1-3 transforms in a random order: ``mix_live`` (always, when its
   partner pool is non-empty) plus a random subset of ``tirex`` and
   ``spikes``:

   * ``mix_live`` (TSMixup): the series mixed with 1-2 FRESH live-pool
     partners: series the job does NOT use as live windows, whose target
     reaches ``h`` (``h' >= h``), aligned at the CUT (their history ends at
     the cut, their first ``h`` target points fill the target span; no
     partner target point is ever in the history). Components are
     mean-scaled by their history mean ``|x|``; the partners' total weight
     is ``1 - lambda >= 0.5`` (``lambda ~ U(0.2, 0.5)``, split ``U(0, 1)``);
     the mix is rescaled to the public history's mean ``|x|``. The
     partners' futures are post-reveal data nobody could train on;
   * ``tirex``: a piecewise-linear amplitude envelope with at least
     :data:`ENV_TARGET_KNOTS` knots INSIDE the target span (plus more
     anywhere; positions and levels continuous) and, with ``p = 0.5``,
     censoring at a continuous history quantile (<= 25 % of the history
     points clipped, upper or lower);
   * ``spikes``: 1-6 Gaussian bumps, continuous centre, height (in history
     standard deviations, either sign) and width, anywhere in the series.

Rules: history and target are transformed CONCATENATED, then split at the
cut; every data-dependent level comes from the HISTORY only; NaN stays NaN
(a mix is NaN wherever any component is); leading all-NaN history columns
are trimmed as ``lane_d_public.build_window`` trims them (the pod builds
its observed mask from the NaNs, unchanged). A copy is REDRAWN (the
parent's stream continues, up to :data:`MAX_DRAWS`) when it fails lane D's
scorability (a target with a finite point and scale, no dead target
channel, a finite history suffix of at least :data:`MIN_FINITE_HISTORY`),
when it is unchanged, or when its target is constant.

Window id ``aug|<parent window id>|<stack>``; the pod sees only per-job
opaque ids. Parameters are the module constants below, under
:data:`AUG_TAG` (changing one is a new tag).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

import numpy as np

AUG_TAG = "laneb-arch-aug/1"
FAMILIES = ("mix_live", "tirex", "spikes")      # the stackable transforms
HALF = "aug"                                    # the request's half label of an aug window
MAX_DRAWS = 16                                  # redraws per parent before it is dropped
MIN_FINITE_HISTORY = 128                        # lane D's PUBLIC_MIN_HISTORY
# affine (always first)
AFFINE_LOG_SCALE = (-1.5, 1.5)                  # log a ~ U: a in [0.22, 4.5]
AFFINE_SHIFT = (-2.0, 2.0)                      # b ~ U x the history mean |x|
# mix_live (TSMixup, fresh live partners)
MIX_PARTNERS = (1, 2)
MIX_LAMBDA_PUBLIC = (0.2, 0.5)                  # the partners always hold >= 0.5
# tirex envelope + censoring
ENV_TARGET_KNOTS = 3                            # forced inside the target span
ENV_EXTRA_KNOTS = (0, 6)                        # more, anywhere (count from the seed)
ENV_LEVELS = (0.4, 1.6)
CENSOR_P = 0.5
CENSOR_MAX_FRACTION = 0.25
# spikes
SPIKE_COUNT = (1, 6)
SPIKE_SIGMAS = (2.0, 8.0)
SPIKE_WIDTH = (0.3, 4.0)                        # Gaussian sd, in steps
# the request's fresh-launch decoys: plain windows forecast again next to the
# aug windows (a share of the aug count), so a launch cannot tell them apart
DECOY_FRACTION = 0.5


def aug_seed(block_hash: str, settlement: int, window_id: str) -> int:
    s = f"{AUG_TAG}:{block_hash}:{int(settlement)}:{window_id}"
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


def _first_observed(a: np.ndarray) -> int:
    seen = np.flatnonzero(np.isfinite(a).any(axis=0))
    return int(seen[0]) if seen.size else int(a.shape[1])


def _finite_suffix_len(a: np.ndarray) -> int:
    bad = np.flatnonzero(~np.isfinite(a).all(axis=0))
    return int(a.shape[1] - (bad[-1] + 1)) if bad.size else int(a.shape[1])


def _parts(w: Mapping, h: int) -> tuple[np.ndarray, np.ndarray] | None:
    """``(C, L)`` history and the first ``h`` target points ``(C, h)``."""
    hist = np.asarray(w["history"], dtype=np.float64)
    tgt = np.asarray(w["target"], dtype=np.float64)
    hist = hist.reshape(1, -1) if hist.ndim == 1 else hist
    tgt = tgt.reshape(1, -1) if tgt.ndim == 1 else tgt
    if tgt.shape[1] < h or tgt.shape[0] != hist.shape[0] or hist.shape[1] == 0:
        return None
    return hist, tgt[:, :h]


def _hscale(a: np.ndarray, L: int) -> np.ndarray | None:
    """Per-channel mean ``|x|`` over the finite HISTORY points; None when a
    channel has none or a zero scale."""
    hv = a[:, :L]
    fin = np.isfinite(hv)
    cnt = fin.sum(axis=1)
    if (cnt == 0).any():
        return None
    s = np.where(fin, np.abs(hv), 0.0).sum(axis=1) / cnt
    if not (np.isfinite(s).all() and (s > 0).all()):
        return None
    return s


def cut_align(partner: Mapping, C: int, L: int, h: int) -> np.ndarray | None:
    """A partner as a ``(C, L + h)`` component aligned at the CUT: its
    history ends at column ``L - 1`` (left NaN-padded or cut to ``L``) and
    its first ``h`` target points fill columns ``L .. L + h - 1``; channel
    ``c`` takes the partner's channel ``c mod C'``."""
    got = _parts(partner, h)
    if got is None:
        return None
    ph, pt = got
    rows = np.arange(C) % ph.shape[0]
    out = np.full((C, L + h), np.nan)
    m = min(L, ph.shape[1])
    out[:, L - m:L] = ph[rows, ph.shape[1] - m:]
    out[:, L:] = pt[rows]
    return out


def _affine(S, L, rng) -> np.ndarray | None:
    s = _hscale(S, L)
    if s is None:
        return None
    a = float(np.exp(rng.uniform(*AFFINE_LOG_SCALE)))
    b = float(rng.uniform(*AFFINE_SHIFT))
    return a * S + b * s[:, None]


def _mix_live(S, L, h, partners, rng) -> np.ndarray | None:
    C, N = S.shape
    k = int(rng.integers(MIX_PARTNERS[0], MIX_PARTNERS[1] + 1))
    picks = [int(i) for i in rng.integers(0, len(partners), size=k)]
    lam = float(rng.uniform(*MIX_LAMBDA_PUBLIC))
    u = float(rng.uniform())
    ws = [1.0 - lam] if k == 1 else [(1.0 - lam) * u, (1.0 - lam) * (1.0 - u)]
    s_pub = _hscale(S, L)
    if s_pub is None:
        return None
    mix = lam * S / s_pub[:, None]
    for wj, j in zip(ws, picks, strict=True):
        al = cut_align(partners[j], C, L, h)
        s_j = None if al is None else _hscale(al, L)
        if s_j is None:
            return None
        mix = mix + wj * al / s_j[:, None]               # NaN wherever any component is
    s_mix = _hscale(mix, L)
    if s_mix is None:
        return None
    return mix * (s_pub / s_mix)[:, None]


def _tirex(S, L, h, rng) -> np.ndarray | None:
    C, N = S.shape
    extra = int(rng.integers(ENV_EXTRA_KNOTS[0], ENV_EXTRA_KNOTS[1] + 1))
    pos = np.concatenate([[0.0, float(N - 1)],
                          rng.uniform(L, N - 1, size=ENV_TARGET_KNOTS),
                          rng.uniform(0, N - 1, size=extra)])
    vals = rng.uniform(*ENV_LEVELS, size=pos.size)
    o = np.argsort(pos, kind="stable")
    curve = np.interp(np.arange(N, dtype=np.float64), pos[o], vals[o])
    X = S * curve[None, :]
    if float(rng.uniform()) < CENSOR_P:
        q = float(rng.uniform(0.0, CENSOR_MAX_FRACTION))
        upper = bool(rng.uniform() < 0.5)
        for c in range(C):
            hv = X[c, :L][np.isfinite(X[c, :L])]
            if hv.size == 0:
                return None
            lvl = float(np.quantile(hv, 1.0 - q if upper else q))
            X[c] = np.minimum(X[c], lvl) if upper else np.maximum(X[c], lvl)   # NaN stays NaN
    return X


def _spikes(S, L, h, rng) -> np.ndarray | None:
    C, N = S.shape
    n = int(rng.integers(SPIKE_COUNT[0], SPIKE_COUNT[1] + 1))
    at = rng.uniform(0, N - 1, size=n)
    size = rng.uniform(*SPIKE_SIGMAS, size=n) * np.where(rng.uniform(size=n) < 0.5, -1.0, 1.0)
    wid = rng.uniform(*SPIKE_WIDTH, size=n)
    sd = np.array([np.std(r[np.isfinite(r)]) if np.isfinite(r).any() else 0.0
                   for r in S[:, :L]])
    t = np.arange(N, dtype=np.float64)
    bump = sum(z * np.exp(-0.5 * ((t - c) / w) ** 2) for c, z, w in zip(at, size, wid,
                                                                        strict=True))
    return S + sd[:, None] * bump[None, :]


_FN = {"mix_live": _mix_live, "tirex": _tirex, "spikes": _spikes}


def aug_problem(out: np.ndarray, S: np.ndarray, L: int) -> str | None:
    """Why a transformed ``(C, L + h)`` copy is redrawn, else None."""
    if out.shape == S.shape and np.allclose(out, S, rtol=1e-9, atol=0.0, equal_nan=True):
        return "unchanged"
    hist, tgt = out[:, :L], out[:, L:]
    seen = np.isfinite(tgt)
    if not seen.any() or not (np.where(seen, np.abs(tgt), 0.0).sum(axis=1) > 0).any():
        return "target_unscorable"
    if tgt.shape[0] >= 2 and not seen.any(axis=1).all():
        return "target_unscorable"            # a dead channel (build_window drops those)
    if _finite_suffix_len(hist) < MIN_FINITE_HISTORY:
        return "history_short"
    flat = [r[np.isfinite(r)] for r in tgt]
    if all(v.size == 0 or float(np.ptp(v)) == 0.0 for v in flat):
        return "target_constant"
    return None


def stack(families: Sequence[str], n_partners: int, rng: np.random.Generator) -> list[str]:
    """The transform stack of one copy: ``mix_live`` (when allowed and its
    partner pool is non-empty) plus a random subset of the others, 1-3 in
    all, in a random order."""
    mix = "mix_live" in families and n_partners > 0
    others = [f for f in FAMILIES if f != "mix_live" and f in families]
    k_min = 0 if mix else 1
    if not others and not mix:
        return []
    k = int(rng.integers(k_min, len(others) + 1))
    pick = [others[int(i)] for i in rng.permutation(len(others))[:k]]
    out = pick + (["mix_live"] if mix else [])
    return [out[int(i)] for i in rng.permutation(len(out))]


def transform(fams: Sequence[str], w: Mapping, h: int, rng: np.random.Generator,
              partners: Sequence[Mapping] = ()) -> tuple[np.ndarray, np.ndarray] | None:
    """One copy of ``w``: the affine map, then ``fams`` in order. Returns
    ``(history, target)`` (``w``'s ndim; the target exactly ``h`` points),
    or None when it must be redrawn (:func:`aug_problem`)."""
    for f in fams:
        if f not in _FN:
            raise ValueError(f"unknown augmentation family {f!r}")
    got = _parts(w, h)
    if got is None:
        return None
    S = np.concatenate(got, axis=1)
    L = int(got[0].shape[1])
    X = _affine(S, L, rng)
    for f in fams:
        if X is None:
            return None
        X = _mix_live(X, L, h, partners, rng) if f == "mix_live" else _FN[f](X, L, h, rng)
    if X is None or aug_problem(X, S, L) is not None:
        return None
    hist = X[:, :L]
    hist = hist[:, _first_observed(hist):]
    tgt = X[:, L:]
    if np.ndim(w["history"]) == 1:
        return hist[0].copy(), tgt[0].copy()
    return hist.copy(), tgt.copy()


def augment_windows(parents: Sequence[Mapping], partners: Sequence[Mapping], *,
                    block_hash: str, settlement: int, families: Sequence[str],
                    horizon: int | None = None) -> list[dict]:
    """One aug window per parent (a parent whose every draw fails is
    dropped). ``parents``: public series held OUT of the job's public half;
    ``partners``: fresh live-pool candidates (series the job does not use
    as live windows); empty = no ``mix_live``."""
    from .stats import window_h

    tlen = [int(np.shape(w["target"])[-1]) for w in partners]
    by_h: dict[int, list[Mapping]] = {}
    out = []
    for p in parents:
        pid = str(p["window_id"])
        rng = np.random.default_rng(aug_seed(block_hash, settlement, pid))
        h = window_h(p, horizon)
        if h not in by_h:
            by_h[h] = [w for w, t in zip(partners, tlen, strict=True) if t >= h]
        for _ in range(MAX_DRAWS):
            fams = stack(families, len(by_h[h]), rng)
            if not fams:
                break
            got = transform(fams, p, h, rng, by_h[h])
            if got is None:
                continue
            keep = {k: v for k, v in p.items() if k not in ("window_id", "history", "target")}
            lab = "+".join(fams)
            out.append({**keep, "window_id": f"{HALF}|{pid}|{lab}", "history": got[0],
                        "target": got[1], "h": int(h), "parent": pid, "aug_family": lab})
            break
    return out


def memorisation_bits(*, n_partners: int, h: int, n: int) -> dict:
    """A LOWER bound on the seed-driven entropy of one copy (bits), reading
    each continuous parameter only at a 1 % resolution (``log2 100``) and a
    knot / spike position at one step: what an adversary would have to
    pre-train over to have seen THIS copy. Indicative, for the docs."""
    import math

    r = math.log2(100)
    pos_t, pos_n = math.log2(max(h - 1, 2)), math.log2(max(n - 1, 2))
    affine = 2 * r
    mix = (math.log2(max(n_partners, 1)) + 2 * r) if n_partners else 0.0
    tirex = ENV_TARGET_KNOTS * (pos_t + r) + 2 * r          # forced knots + the end levels
    spikes = pos_n + 2 * r                                  # one spike, at least
    # the smallest stack: mix_live alone when partners exist, else one of the others
    low = affine + (mix if n_partners else min(tirex, spikes))
    return {"affine": affine, "mix_live": mix, "tirex": tirex, "spikes": spikes,
            "min_copy": low}


__all__ = ["AUG_TAG", "DECOY_FRACTION", "FAMILIES", "HALF", "aug_problem", "aug_seed",
           "augment_windows", "cut_align", "memorisation_bits", "stack", "transform"]
