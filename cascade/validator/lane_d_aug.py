"""Lane D augmentation guard: the aug windows (owner 2026-12-26, "add the
augment test to lane D as well"; the lane B guard it mirrors is
``cascade/laneb_arch/augment.py``). Numpy only; built and scored on the lane
D eval host, where the public half is cut (the box sends a request and gets
per-window scores back, as for the public half).

Why: a model that memorised the published series of a public benchmark has a
large edge on those exact series that collapses once they are disguised. The
lane B king 3ef32578 went from GIFT CRPS .285 to .320 (TSMixup) / .516
(TiRex augmentations) / .425 (multivariatizer) while honest models barely
moved (lane D king d71f .484 -> .472 / .486 / .521). The lane D public half is
drawn from public datasets (GiftEvalPretrain, RMISC), so the same check
applies: the guard re-scores every public-scored model on seeded copies of
the public windows and compares the edge (:mod:`.lane_d_aug_guard`).

Each copy is ONE kept public window (its ``parent``) under a random STACK of
transforms; every parameter is continuous and drawn from the parent's
per-settlement seed ``sha256("lane-d-aug/1:<boundary block hash>:<parent
window id>")`` (a new block hash gives a new copy of the same series):

1. always a random AFFINE map ``a x + b`` first (``log a`` uniform, ``b`` a
   uniform multiple of the history mean ``|x|``). The verdict's per-window
   statistic compares two models on the same window, so it is unchanged in
   kind; a model that recalls the published values must undo it first;
2. then 1-3 transforms in a random order: ``mix_live`` (always, when the
   window has partners) plus a random subset of ``tirex`` and ``spikes``:

   * ``mix_live`` (TSMixup): the series mixed with 1-2 FRESH live-pool
     partners, series of the settlement's newest pinned ``pool_d`` snapshot
     whose every target point has BOTH clocks (data time and first-seen) after
     ``fresh_after_ts`` = boundary - ``eval_delay_hours`` +
     ``forward_margin_hours``: after the commit of every model judged this
     settlement, so nobody could have trained on them. Aligned at the CUT
     (their history ends at the cut, their first ``h`` target points fill the
     target span). Components are mean-scaled by their history mean ``|x|``;
     the partners hold ``1 - lambda >= 0.5`` of the weight (``lambda ~ U(0.2,
     0.5)``); the mix is rescaled to the public history's mean ``|x|``;
   * ``tirex``: a piecewise-linear amplitude envelope with at least
     :data:`ENV_TARGET_KNOTS` (3) knots INSIDE the target span (plus more
     anywhere) and, with ``p = 0.5``, censoring at a continuous history
     quantile (at most 25 % of the history points clipped, upper or lower);
   * ``spikes``: 1-6 Gaussian bumps (continuous centre, height in history
     standard deviations of either sign, width) anywhere in the series.

   The Chronos-2 multivariatizer is not used (it hurt the honest SOTA model
   too: Timestral .446 -> .482).

Rules: history and target are transformed CONCATENATED, then split at the
cut; every data-dependent level comes from the HISTORY only (so the aug
history never depends on the parent's target); NaN stays NaN (a mix is NaN
wherever a component is); leading all-NaN history columns are trimmed as
:func:`~.lane_d_public.build_window` trims them. A copy is redrawn (the
parent's stream continues, up to :data:`MAX_DRAWS`) when it would not be
scorable by the public half's own rules, is unchanged, or has a constant
target. Parents are the kept public windows in the order of
``sha256("lane-d-aug/1:<block hash>:parent:<window id>")``, the first
``aug_windows`` that yield a copy; each parent's history is first cut to
``max_history`` points (``min(max armed context, 32768)``), the same for
every model.

Lane D differs from lane B in two places, both because lane D runs fixed
WEIGHTS in our own scorer (no miner code ever sees a request):

* twins are NOT withheld: the copies' parents are judged public windows, so
  the guard compares each model's edge on a copy with its edge on the very
  same series (a paired, more powerful test). Nothing in a lane D forecast can
  look across windows; the copies are still forecast in their own call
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
from pathlib import Path

import numpy as np

AUG_TAG = "lane-d-aug/1"
AUG_MODES = ("off", "shadow", "enforce")
FAMILIES = ("mix_live", "tirex", "spikes")      # the stackable transforms
AUG_REQUEST_SCHEMA = "lane-d-aug-request/1"     # the box's aug spec
AUG_COMMAND_SCHEMA = "lane-d-aug-command/1"     # the eval host's `aug` request
AUG_REPLY_SCHEMA = "lane-d-aug-reply/1"
AUG_CUT_SCHEMA = "lane-d-aug-cut/1"             # the eval host's aug window cache key
AUG_MAX_HISTORY = 32768
MAX_DRAWS = 16
# the public half's own drop rule (lane_d_public.PUBLIC_MIN_FINITE_HISTORY,
# one model patch); repeated here so this module stays import-light
MIN_FINITE_HISTORY = 32
# affine (always first)
AFFINE_LOG_SCALE = (-1.5, 1.5)                  # a in [0.22, 4.5]
AFFINE_SHIFT = (-2.0, 2.0)                      # b ~ U x the history mean |x|
# mix_live (TSMixup, fresh live partners)
MIX_PARTNERS = (1, 2)
MIX_LAMBDA_PUBLIC = (0.2, 0.5)                  # the partners always hold >= 0.5
# tirex envelope + censoring
ENV_TARGET_KNOTS = 3                            # forced inside the target span
ENV_EXTRA_KNOTS = (0, 6)
ENV_LEVELS = (0.4, 1.6)
CENSOR_P = 0.5
CENSOR_MAX_FRACTION = 0.25
# spikes
SPIKE_COUNT = (1, 6)
SPIKE_SIGMAS = (2.0, 8.0)
SPIKE_WIDTH = (0.3, 4.0)                        # Gaussian sd, in steps


def aug_mode(cfg) -> str:
    return str(getattr(cfg, "aug_guard_mode", "off") or "off")


def aug_on(cfg) -> bool:
    """The guard runs (shadow or enforce) and there is a public half to copy."""
    return aug_mode(cfg) in ("shadow", "enforce") \
        and float(getattr(cfg, "public_weight", 0.0) or 0.0) > 0.0


def fresh_after_ts(cfg, boundary_ts: int) -> int:
    """Every model judged at a settlement with on-chain time ``boundary_ts``
    committed at or before ``boundary_ts - eval_delay_hours`` (its judging
    start), so a point newer than that plus the forward margin is unseen by
    all of them."""
    return int(int(boundary_ts) - 3600.0 * float(cfg.eval_delay_hours)
               + 3600.0 * float(cfg.forward_margin_hours))


def aug_request(cfg, *, pin: Mapping, boundary_ts: int | None, contexts: Sequence[int]
                ) -> dict | None:
    """The box's aug spec for one settlement (the same for every digest), or
    ``None`` when the guard is off or the boundary has no on-chain time."""
    if not aug_on(cfg) or boundary_ts is None:
        return None
    ctx = max([int(c) for c in contexts] or [4096])
    return {"schema": AUG_REQUEST_SCHEMA, "tag": AUG_TAG, "windows": int(cfg.aug_windows),
            "families": [str(f) for f in cfg.aug_families],
            "pin": {"snapshot": str(pin["snapshot"]), "sha256": str(pin["sha256"])},
            "fresh_after_ts": fresh_after_ts(cfg, int(boundary_ts)),
            "pool": {"horizon": int(cfg.horizon), "bands": [str(b) for b in cfg.horizon_bands],
                     "max_horizon": int(cfg.max_horizon), "band_slots": int(cfg.band_slots)},
            "max_history": int(min(ctx, AUG_MAX_HISTORY))}


def check_aug_request(spec) -> dict:
    """The eval host's check of an aug spec (``ValueError`` otherwise)."""
    if not isinstance(spec, dict) or spec.get("schema") != AUG_REQUEST_SCHEMA \
            or spec.get("tag") != AUG_TAG:
        raise ValueError(f"not a {AUG_REQUEST_SCHEMA} ({AUG_TAG}) aug spec")
    n, hist, fresh = spec.get("windows"), spec.get("max_history"), spec.get("fresh_after_ts")
    if any(type(v) is not int for v in (n, hist, fresh)) or n < 1 or hist < 1:
        raise ValueError("aug spec windows / max_history / fresh_after_ts must be ints")
    fams = spec.get("families")
    if not isinstance(fams, list) or not fams or any(f not in FAMILIES for f in fams):
        raise ValueError(f"aug spec families must be a non-empty subset of {FAMILIES}")
    pin, pool = spec.get("pin"), spec.get("pool")
    if not isinstance(pin, dict) or not isinstance(pin.get("snapshot"), str) \
            or not isinstance(pin.get("sha256"), str) or "/" in pin["snapshot"] \
            or ".." in pin["snapshot"] or not pin["snapshot"]:
        raise ValueError("aug spec pin must be {snapshot (a plain name), sha256}")
    if not isinstance(pool, dict) or any(type(pool.get(k)) is not int
                                         for k in ("horizon", "max_horizon", "band_slots")) \
            or not isinstance(pool.get("bands"), list):
        raise ValueError("aug spec pool must be {horizon, bands, max_horizon, band_slots}")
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


# ── the fresh live partners (eval host) ──────────────────────────────────────


def fresh_partners(pool_dir, spec: Mapping) -> tuple[list[dict], dict]:
    """``(partners, info)``: the univariate windows of the pinned snapshot at
    ``pool_dir`` (it must hash to the spec's pin) whose every target point
    has both clocks after ``fresh_after_ts`` and a finite point, each
    ``{"window_id", "history", "target"}`` (history cut to ``max_history``)."""
    from .lane_d import load_pool

    pool = spec["pool"]
    bands = tuple(pool["bands"]) or None
    # incident-ok: IR010 the eval host's own pool copy (the aug command runs there)
    p = load_pool(pool_dir, int(pool["horizon"]), bands, max_horizon=int(pool["max_horizon"]),
                  slots=int(pool["band_slots"]), multichannel=False)
    if p["sha256"] != spec["pin"]["sha256"]:
        raise ValueError(f"{pool_dir}: hashes to {p['sha256']}, pinned {spec['pin']['sha256']}")
    bound, cap = int(spec["fresh_after_ts"]), int(spec["max_history"])
    out, seen_ids = [], set()
    for w in p["windows"]:
        tgt = np.asarray(w["target"], dtype=np.float64)
        ts = np.asarray(w["target_ts"], dtype=np.int64)
        fs = np.asarray(w["first_seen_ts"], dtype=np.int64)
        if tgt.ndim != 1 or not w["window_id"] or w["window_id"] in seen_ids:
            continue
        if ts.size != tgt.size or fs.size != tgt.size or not tgt.size:
            continue
        if int(ts.min()) <= bound or int(fs.min()) <= bound or not np.isfinite(tgt).any():
            continue
        hist = np.asarray(w["history"], dtype=np.float64)[-cap:]
        if not np.isfinite(hist).any():
            continue
        seen_ids.add(w["window_id"])
        out.append({"window_id": str(w["window_id"]), "history": hist.copy(),
                    "target": tgt.copy()})
    out.sort(key=lambda w: w["window_id"])
    return out, {"snapshot": p["snapshot"], "sha256": p["sha256"], "fresh_after_ts": bound,
                 "candidates": len(p["windows"]), "partners": len(out)}


# ── the transforms ───────────────────────────────────────────────────────────


def _first_observed(a: np.ndarray) -> int:
    seen = np.flatnonzero(np.isfinite(a).any(axis=0))
    return int(seen[0]) if seen.size else int(a.shape[1])


def _finite_suffix_len(a: np.ndarray) -> int:
    bad = np.flatnonzero(~np.isfinite(a).all(axis=0))
    return int(a.shape[1] - (bad[-1] + 1)) if bad.size else int(a.shape[1])


def _parts(w: Mapping, h: int, max_history: int | None = None
           ) -> tuple[np.ndarray, np.ndarray] | None:
    """``(C, L)`` history (its last ``max_history`` points) and the first
    ``h`` target points ``(C, h)``."""
    hist = np.asarray(w["history"], dtype=np.float64)
    tgt = np.asarray(w["target"], dtype=np.float64)
    hist = hist.reshape(1, -1) if hist.ndim == 1 else hist
    tgt = tgt.reshape(1, -1) if tgt.ndim == 1 else tgt
    if max_history is not None:
        hist = hist[:, -int(max_history):]
    if tgt.shape[1] < h or tgt.shape[0] != hist.shape[0] or hist.shape[1] == 0:
        return None
    return hist, tgt[:, :h]


def _hscale(a: np.ndarray, L: int) -> np.ndarray | None:
    """Per-channel mean ``|x|`` over the finite HISTORY points; ``None``
    when a channel has none or a zero scale."""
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


def mix_weights(k: int, rng) -> tuple[float, list[float]]:
    """``(lambda, partner weights)``: the public series keeps ``lambda`` in
    ``[0.2, 0.5)``, the ``k`` partners share the rest (always >= 0.5)."""
    lam = float(rng.uniform(*MIX_LAMBDA_PUBLIC))
    u = float(rng.uniform())
    return lam, ([1.0 - lam] if k == 1 else [(1.0 - lam) * u, (1.0 - lam) * (1.0 - u)])


def _mix_live(S, L, h, partners, rng) -> np.ndarray | None:
    C, _N = S.shape
    k = int(rng.integers(MIX_PARTNERS[0], MIX_PARTNERS[1] + 1))
    picks = [int(i) for i in rng.integers(0, len(partners), size=k)]
    lam, ws = mix_weights(k, rng)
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


def envelope_knots(N: int, L: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """The tirex envelope's knot positions (sorted) and levels: both ends,
    :data:`ENV_TARGET_KNOTS` inside the target span ``[L, N - 1]`` and
    0-6 more anywhere."""
    extra = int(rng.integers(ENV_EXTRA_KNOTS[0], ENV_EXTRA_KNOTS[1] + 1))
    pos = np.concatenate([[0.0, float(N - 1)],
                          rng.uniform(L, N - 1, size=ENV_TARGET_KNOTS),
                          rng.uniform(0, N - 1, size=extra)])
    vals = rng.uniform(*ENV_LEVELS, size=pos.size)
    o = np.argsort(pos, kind="stable")
    return pos[o], vals[o]


def _tirex(S, L, h, rng) -> np.ndarray | None:
    C, N = S.shape
    pos, vals = envelope_knots(N, L, rng)
    curve = np.interp(np.arange(N, dtype=np.float64), pos, vals)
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
    bump = np.zeros(N)
    for c, z, w in zip(at, size, wid, strict=True):
        bump += z * np.exp(-0.5 * ((t - c) / w) ** 2)
    return S + sd[:, None] * bump[None, :]


_FN = {"tirex": _tirex, "spikes": _spikes}


def aug_problem(out: np.ndarray, S: np.ndarray, L: int) -> str | None:
    """Why a transformed ``(C, L + h)`` copy is redrawn, else ``None``: the
    public half's own data rules (a finite target point with scale, no dead
    target channel, a finite history suffix of one patch), plus unchanged or
    constant-target copies."""
    if out.shape == S.shape and np.allclose(out, S, rtol=1e-9, atol=0.0, equal_nan=True):
        return "unchanged"
    hist, tgt = out[:, :L], out[:, L:]
    seen = np.isfinite(tgt)
    if not seen.any() or not (np.where(seen, np.abs(tgt), 0.0).sum(axis=1) > 0).any():
        return "target_unscorable"
    if tgt.shape[0] >= 2 and not seen.any(axis=1).all():
        return "target_unscorable"
    if _finite_suffix_len(hist) < MIN_FINITE_HISTORY:
        return "history_short"
    flat = [r[np.isfinite(r)] for r in tgt]
    if all(v.size == 0 or float(np.ptp(v)) == 0.0 for v in flat):
        return "target_constant"
    return None


def stack(families: Sequence[str], n_partners: int, rng: np.random.Generator) -> list[str]:
    """One copy's transform stack after the affine map: ``mix_live`` (when
    allowed and the window has partners) plus a random subset of the
    others, 1-3 in all, in a random order."""
    mix = "mix_live" in families and n_partners > 0
    others = [f for f in FAMILIES if f != "mix_live" and f in families]
    if not others and not mix:
        return []
    k = int(rng.integers(0 if mix else 1, len(others) + 1))
    pick = [others[int(i)] for i in rng.permutation(len(others))[:k]]
    out = pick + (["mix_live"] if mix else [])
    return [out[int(i)] for i in rng.permutation(len(out))]


def transform(fams: Sequence[str], w: Mapping, h: int, rng: np.random.Generator,
              partners: Sequence[Mapping] = (), max_history: int | None = None
              ) -> tuple[np.ndarray, np.ndarray] | None:
    """One copy of ``w``: the affine map, then ``fams`` in order. Returns
    ``(history, target)`` (``w``'s ndim; the target exactly ``h`` points),
    or ``None`` when it must be redrawn (:func:`aug_problem`)."""
    for f in fams:
        if f != "mix_live" and f not in _FN:
            raise ValueError(f"unknown augmentation family {f!r}")
    got = _parts(w, h, max_history)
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


def build_aug_windows(parents: Sequence[Mapping], partners: Sequence[Mapping], *,
                      block_hash: str, n: int, families: Sequence[str],
                      max_history: int) -> list[dict]:
    """Up to ``n`` aug windows (``window_id`` order): the parents (the kept
    public windows) in :func:`parent_rank` order, one copy each, until ``n``
    are built (a parent whose every draw fails is skipped). Deterministic in
    (parents, partners, block hash, n, families, max_history)."""
    tlen = [int(np.shape(w["target"])[-1]) for w in partners]
    by_h: dict[int, list[Mapping]] = {}
    out = []
    for p in sorted(parents, key=lambda w: parent_rank(block_hash, str(w["window_id"]))):
        if len(out) >= int(n):
            break
        pid = str(p["window_id"])
        rng = np.random.default_rng(_seed(block_hash, pid))
        h = int(np.shape(p["target"])[-1])
        if h not in by_h:
            by_h[h] = [w for w, t in zip(partners, tlen, strict=True) if t >= h]
        for _ in range(MAX_DRAWS):
            fams = stack(families, len(by_h[h]), rng)
            if not fams:
                break
            got = transform(fams, p, h, rng, by_h[h], max_history)
            if got is None:
                continue
            lab = "+".join(fams)
            out.append({"window_id": f"aug|{pid}|{lab}", "parent": pid,
                        "source": str(p["source"]), "family": str(p["family"]),
                        "freq": str(p.get("freq") or ""),
                        "seasonal_period": int(p["seasonal_period"]), "aug_family": lab,
                        "history": got[0], "target": got[1]})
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
                     key: str, context: int, cut_cache=None, pool_root=None) -> dict:
    """One digest's aug reply body (eval host). ``forecast_entry(cut windows,
    horizon) -> array`` forecasts; ``parents_of()`` gives the kept public
    windows (called only when the aug windows are not cached under ``key``).
    The aug windows are built once per settlement and reused by every digest
    (``cut_cache``). Raises on any failure (the caller turns it into a typed
    refusal; the public half is never touched)."""
    from ..eval.lane_d_forecasts import _split_rows

    t0 = time.monotonic()
    got = cut_cache.load(key) if cut_cache is not None else None
    if got is not None:
        wins, info = got[0], {**dict((got[1].get("info") or [{}])[0]), "cached": True}
    else:
        partners, info = [], {"partners": 0, "pool": "none"}
        if pool_root is not None:
            partners, info = fresh_partners(Path(pool_root) / spec["pin"]["snapshot"], spec)
        wins = build_aug_windows(parents_of(), partners, block_hash=str(block_hash),
                                 n=int(spec["windows"]), families=list(spec["families"]),
                                 max_history=int(spec["max_history"]))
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
    return {"schema": AUG_REPLY_SCHEMA, "ok": True, "tag": AUG_TAG, "key": key,
            "windows": len(wins), "info": info, "rows": _score_rows(wins, fc),
            "seconds": {"build": round(t1 - t0, 3), "forecast": round(t2 - t1, 3)}}


__all__ = ["AUG_COMMAND_SCHEMA", "AUG_MODES", "AUG_REPLY_SCHEMA", "AUG_REQUEST_SCHEMA",
           "AUG_TAG", "FAMILIES", "aug_key", "aug_mode", "aug_on", "aug_problem",
           "aug_request", "aug_scores_entry", "build_aug_windows", "check_aug_request",
           "cut_align", "envelope_knots", "fresh_after_ts", "fresh_partners", "mix_weights",
           "parent_rank", "stack", "transform"]
