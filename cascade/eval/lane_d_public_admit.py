"""Admission checks for extra historical public sources (owner 2027-01-02,
corpus expansion phase 2). Builder side (stdlib + numpy); nothing here is
read by a settlement. ``scripts/laned_public_admit.py`` is the CLI.

A source enters the registry (:mod:`cascade.eval.lane_d_public_extra`) only
after every check below is recorded in its admit report:

1. **Licence gate** (:func:`licence_gate`): the four SEPARATE columns
   collection / commercial evaluation / derived data / redistribution, each
   yes / no / conditional / unclear with evidence. CLEAR needs the first
   three = yes (we never redistribute, so redistribution may be no); any
   other combination is HOLD for individual review.
2. **Name screen** (:func:`name_screen`): the source's dataset names against
   the dataset names of known pretraining / evaluation corpora (normalised
   word tokens, the RMISC allow-list rule). A hit is recorded, never an
   exclusion by itself (owner: check dataset, entity and time overlap, never
   exclude a whole agency).
3. **Exact data compare** (:func:`exact_hashes`): the RMISC allow-list's
   winnowed K-gram hashes of float32-quantised values (k 16, mod 32,
   ~4.5 significant digits), the same function byte for byte.
4. **Near-duplicate compare** (:func:`near_hashes`): scale/offset invariant
   K-grams (each K-window z-normalised, quantised to 8 equiprobable Gaussian
   levels, exactly coded) of the first differences and of the first
   differences of the block sums at :data:`AGG_FACTORS` (resampled copies);
   raw levels are not hashed (smooth unrelated series collide there), flat
   windows never hash. A series
   overlaps an exclusion series when at least ``series_threshold`` of its
   sampled hashes (and at least :data:`MIN_HITS` of them) are found there;
   K-windows with fewer than :data:`MIN_DISTINCT` distinct values / symbols
   never count (zero runs and step series match unrelated data).
5. **Within-source dedup** (:func:`self_dedup`): exact duplicates (whole
   series bytes) and near duplicates (near-hash overlap >= threshold with an
   earlier series, by series id) are dropped, the first id kept.
6. **Extension id matching** (:func:`extension_match`): a temporal
   extension's series are matched to the existing corpus series by a native
   id crosswalk and confirmed on values over their common period.
7. **Contamination metadata**: per model, ``verified_overlap`` (the
   dataset/entity/time overlap is documented), ``unknown`` (e.g. only the
   agency is listed: potentially contaminated up to that model's cutoff) or
   ``none_found``, with evidence. Recorded, never a universal cutoff.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping

import numpy as np

from .lane_d_public_extra import CONTAMINATION_STATUSES, LICENCE_ANSWERS, LICENCE_COLUMNS

ADMIT_SCHEMA = "lane-d-public-admit/1"
EXACT_K, EXACT_MOD = 16, 32
NEAR_K, NEAR_LEVELS, NEAR_MOD = 16, 8, 4   # k <= 19 (3 bits a symbol + a tag)
AGG_FACTORS = (2, 4, 7, 24)
SERIES_THRESHOLD = 0.2
FOLDER_THRESHOLD = 0.02
SELF_THRESHOLD = 0.8
# the compare's low-information filter (distinct values / symbols a K-window
# must hold) and the smallest hit count that can make an overlap: zero runs,
# step series and short small-count series otherwise match unrelated data
MIN_DISTINCT = 4
MIN_HITS = 10
# equiprobable N(0, 1) breakpoints for NEAR_LEVELS = 8
_BREAKS = np.array([-1.1503, -0.6745, -0.3186, 0.0, 0.3186, 0.6745, 1.1503])


# ── 1. licence ────────────────────────────────────────────────────────────
def licence_gate(row: Mapping) -> tuple[str, list[str]]:
    """``("clear" | "hold", reasons)`` for a licence-matrix row."""
    why = []
    for c in LICENCE_COLUMNS:
        cell = row.get(c)
        if not isinstance(cell, Mapping) or cell.get("answer") not in LICENCE_ANSWERS:
            why.append(f"{c}: no answer in {LICENCE_ANSWERS}")
        elif not str(cell.get("evidence", "")).strip():
            why.append(f"{c}: no evidence")
        elif c != "redistribution" and cell["answer"] != "yes":
            why.append(f"{c}: {cell['answer']}")
    return ("hold" if why else "clear"), why


# ── 2. names ──────────────────────────────────────────────────────────────
def name_tokens(name: str) -> tuple[str, ...]:
    """Lower-case word tokens: split on non-alphanumerics and camelCase."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name))
    return tuple(t for t in re.split(r"[^A-Za-z0-9]+", s.lower()) if t)


def name_screen(names: Iterable[str], corpora: Mapping[str, Iterable[str]]) -> list[dict]:
    """Hits of ``names`` in ``corpora`` (``{corpus: [dataset names]}``): an
    equal token tuple, or one a prefix of the other with >= 2 tokens."""
    out = []
    idx = {c: [(n, name_tokens(n)) for n in ns] for c, ns in corpora.items()}
    for n in sorted(set(names)):
        t = name_tokens(n)
        for c in sorted(idx):
            for other, u in idx[c]:
                k = min(len(t), len(u))
                if t == u or (k >= 2 and t[:k] == u[:k]):
                    out.append({"name": n, "corpus": c, "match": other})
    return out


# ── 3. exact hashes (the RMISC allow-list's, byte for byte) ────────────────
def _quantise(v):
    a = np.asarray(v, dtype=np.float32)
    bits = a.view(np.int32) & np.int32(-256)
    return bits.astype(np.int64), np.isfinite(a)


def _window_hashes(q: np.ndarray, ok: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    mult = (np.arange(1, k + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)) | np.uint64(1)
    win = np.lib.stride_tricks.sliding_window_view(q.astype(np.uint64), k)
    okw = np.lib.stride_tricks.sliding_window_view(ok, k).all(axis=1)
    with np.errstate(over="ignore"):
        h = (win * mult).sum(axis=1, dtype=np.uint64)
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(32)
    return h, okw


def _distinct(win: np.ndarray) -> np.ndarray:
    """Distinct values per row of a ``(n, k)`` window matrix."""
    s = np.sort(win, axis=1)
    return 1 + (np.diff(s, axis=1) != 0).sum(axis=1)


def exact_hashes(values, k: int = EXACT_K, mod: int = EXACT_MOD,
                 min_distinct: int = 0) -> np.ndarray:
    """Winnowed hashes of every K-gram of finite quantised values (kept iff
    ``hash % mod == 0``); with ``min_distinct = 0`` exactly
    ``scripts/laned_rmisc_allowlist.py kgram_hashes``. ``min_distinct > 0``
    (the compare's low-information filter) drops windows holding fewer
    distinct values: zero runs and step series match across unrelated data."""
    if np.asarray(values).size < k:
        return np.empty(0, dtype=np.uint64)
    q, ok = _quantise(values)
    h, okw = _window_hashes(q, ok, k)
    if min_distinct > 0:
        okw &= _distinct(np.lib.stride_tricks.sliding_window_view(q, k)) >= min_distinct
    h = h[okw]
    return np.unique(h[h % np.uint64(mod) == 0])


# ── 4. near-duplicate hashes ───────────────────────────────────────────────
def _symbols(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Per K-window z-normalised symbols ``(win_symbols (n, k), ok (n,))``."""
    w = np.lib.stride_tricks.sliding_window_view(x, k)
    fin = np.isfinite(w).all(axis=1)
    mu = np.where(fin, np.nanmean(np.where(np.isfinite(w), w, 0.0), axis=1), 0.0)
    sd = np.sqrt(np.maximum(np.mean(np.where(np.isfinite(w), (w - mu[:, None]) ** 2, 0.0),
                                    axis=1), 0.0))
    scale = np.maximum(np.abs(mu), 1.0)
    ok = fin & (sd > 1e-9 * scale)
    z = (np.where(np.isfinite(w), w, 0.0) - mu[:, None]) / np.where(ok, sd, 1.0)[:, None]
    return np.searchsorted(_BREAKS, z).astype(np.uint64), ok


def _near_one(x: np.ndarray, tag: int, k: int, mod: int) -> np.ndarray:
    if x.size < k:
        return np.empty(0, dtype=np.uint64)
    sym, ok = _symbols(x, k)
    ok &= _distinct(sym) >= MIN_DISTINCT        # low-information windows never hash
    # exact base-NEAR_LEVELS code of the window (3 bits a symbol, k <= 21),
    # tagged, then mixed: no two symbol sequences share a code
    shift = (np.arange(k, dtype=np.uint64) * np.uint64(3))
    with np.errstate(over="ignore"):
        h = (sym << shift).sum(axis=1, dtype=np.uint64) ^ (np.uint64(tag) << np.uint64(58))
        h ^= h >> np.uint64(31)
        h *= np.uint64(0x94D049BB133111EB)
        h ^= h >> np.uint64(29)
    h = h[ok]
    return np.unique(h[h % np.uint64(mod) == 0])


def _block_sum(x: np.ndarray, f: int) -> np.ndarray:
    n = x.size // f
    return x[:n * f].reshape(n, f).sum(axis=1) if n else np.empty(0)


def near_hashes(values, k: int = NEAR_K, mod: int = NEAR_MOD,
                agg: Iterable[int] = AGG_FACTORS) -> np.ndarray:
    """Scale/offset-invariant K-gram hashes of a 1-D series: its first
    differences and the first differences of its block sums at each ``agg``
    factor, all under one tag (so resolutions meet). Windows with a missing
    value or no variance never hash."""
    x = np.asarray(values, dtype=np.float64).ravel()
    parts = [_near_one(np.diff(x), 1, k, mod)]
    # the same tag at every resolution: a copy resampled on either side meets
    parts += [_near_one(np.diff(_block_sum(x, int(f))), 1, k, mod) for f in agg]
    return np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.uint64)


def _raw_near(values, k=NEAR_K, mod=NEAR_MOD) -> np.ndarray:
    """A series' own-resolution near hashes (tag 1): what is looked up in
    an exclusion series' full hash set (raw, diff and every aggregate), so a
    candidate matches a copy at the exclusion's resolution."""
    return _near_one(np.diff(np.asarray(values, dtype=np.float64).ravel()), 1, k, mod)


def compare(candidates: Mapping[str, np.ndarray], exclusion: Mapping[str, np.ndarray], *,
            series_threshold: float = SERIES_THRESHOLD, agg: Iterable[int] = AGG_FACTORS,
            exclusion_agg: bool = True) -> dict:
    """Exact + near overlap of every candidate series with an exclusion set.
    ``{series_id: {exact_hit, near_hit, match, overlap}}`` plus totals.
    The exclusion side hashes its raw, diff and aggregated forms
    (``exclusion_agg``) and the candidate its raw and aggregated forms, so a
    copy at another resolution on either side still meets."""
    ex_exact: dict[int, str] = {}
    ex_near: dict[int, str] = {}
    for eid in sorted(exclusion):
        v = np.asarray(exclusion[eid], dtype=np.float64).ravel()
        for h in exact_hashes(v, min_distinct=MIN_DISTINCT).tolist():
            ex_exact.setdefault(h, eid)
        for h in (near_hashes(v, agg=agg) if exclusion_agg else _raw_near(v)).tolist():
            ex_near.setdefault(h, eid)
    out = {}
    for sid in sorted(candidates):
        v = np.asarray(candidates[sid], dtype=np.float64).ravel()
        eh = exact_hashes(v, min_distinct=MIN_DISTINCT).tolist()
        nh = near_hashes(v, agg=agg).tolist()
        e_hits = [ex_exact[h] for h in eh if h in ex_exact]
        n_hits = [ex_near[h] for h in nh if h in ex_near]
        fe = len(e_hits) / len(eh) if eh else 0.0
        fn = len(n_hits) / len(nh) if nh else 0.0
        top = max(set(n_hits + e_hits), key=lambda e: (n_hits + e_hits).count(e)) \
            if (n_hits or e_hits) else None
        over = (fe >= series_threshold and len(e_hits) >= MIN_HITS) or \
            (fn >= series_threshold and len(n_hits) >= MIN_HITS)
        out[sid] = {"exact_hit": round(fe, 6), "near_hit": round(fn, 6), "match": top,
                    "overlap": bool(over), "n_exact": len(eh), "n_near": len(nh)}
    n = len(out)
    share = sum(r["overlap"] for r in out.values()) / n if n else 0.0
    return {"series": out, "n_series": n, "overlap_share": round(share, 6)}


# ── 5. within-source dedup ─────────────────────────────────────────────────
def series_digest(values) -> str:
    a = np.asarray(values, dtype=np.float64)
    a = np.where(np.isfinite(a), a, np.nan)
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()
                          + str(a.shape).encode()).hexdigest()


SKETCH_K = 256


def self_dedup(series: Mapping[str, np.ndarray], *,
               threshold: float = SELF_THRESHOLD, sketch: int = SKETCH_K) -> dict:
    """``{keep: [ids], exact: {dropped: kept}, near: {dropped: kept}}``; ids
    in sorted order, the first of a group kept. Near = at least
    ``threshold`` of the later series' near-hash sketch (its ``sketch``
    smallest raw near hashes, a bottom-k MinHash sketch, so memory stays
    bounded for thousands of long series) appear in one earlier kept series'
    sketch (an inverted index)."""
    seen: dict[str, str] = {}
    exact, near, keep = {}, {}, []
    inv: dict[int, list[int]] = {}
    for sid in sorted(series):
        d = series_digest(series[sid])
        if d in seen:
            exact[sid] = seen[d]
            continue
        h = np.sort(_raw_near(series[sid]))[:sketch].tolist()
        best, best_n = None, 0
        if h:
            cnt: dict[int, int] = {}
            for x in h:
                for j in inv.get(x, ()):
                    cnt[j] = cnt.get(j, 0) + 1
            if cnt:
                j, c = max(cnt.items(), key=lambda kv: (kv[1], -kv[0]))
                best, best_n = j, c
        if best is not None and best_n >= threshold * len(h):
            near[sid] = keep[best]
            continue
        seen[d] = sid
        keep.append(sid)
        for x in h:
            lst = inv.setdefault(x, [])
            if len(lst) < 64:
                lst.append(len(keep) - 1)
    return {"keep": keep, "exact": exact, "near": near}


# ── 6. extension id matching ───────────────────────────────────────────────
def extension_match(new: Mapping[str, tuple[int, np.ndarray]],
                    existing: Mapping[str, tuple[int, np.ndarray]],
                    crosswalk: Mapping[str, str], *, rtol: float = 1e-3) -> dict:
    """Each crosswalked pair aligned by integer grid position (``(start_index,
    values)`` on a common grid, e.g. epiweek number or day number):
    ``{new_id: {existing_id, common, equal_share, verdict}}``; verdict
    ``matched`` (>= 95% of the finite common points equal within ``rtol``),
    ``mismatch``, ``no_overlap`` or ``missing``."""
    out = {}
    for nid in sorted(crosswalk):
        eid = crosswalk[nid]
        if nid not in new or eid not in existing:
            out[nid] = {"existing_id": eid, "verdict": "missing"}
            continue
        (s0, a), (s1, b) = new[nid], existing[eid]
        a = np.asarray(a, dtype=np.float64).ravel()
        b = np.asarray(b, dtype=np.float64).ravel()
        lo, hi = max(s0, s1), min(s0 + a.size, s1 + b.size)
        if hi <= lo:
            out[nid] = {"existing_id": eid, "common": 0, "verdict": "no_overlap"}
            continue
        x, y = a[lo - s0:hi - s0], b[lo - s1:hi - s1]
        ok = np.isfinite(x) & np.isfinite(y)
        eq = np.isclose(x[ok], y[ok], rtol=rtol, atol=1e-9)
        share = float(eq.mean()) if ok.any() else 0.0
        out[nid] = {"existing_id": eid, "common": int(ok.sum()), "equal_share": round(share, 6),
                    "new_after": int(max(0, (s0 + a.size) - (s1 + b.size))),
                    "verdict": "matched" if ok.any() and share >= 0.95 else "mismatch"}
    return out


# ── 7. contamination metadata ──────────────────────────────────────────────
def check_contamination(rec: Mapping) -> list[str]:
    """Problems of a ``{model: {status, evidence, cutoff}}`` record."""
    bad = []
    for m, r in sorted(rec.items()):
        if not isinstance(r, Mapping) or r.get("status") not in CONTAMINATION_STATUSES:
            bad.append(f"{m}: status not in {CONTAMINATION_STATUSES}")
        elif not str(r.get("evidence", "")).strip():
            bad.append(f"{m}: no evidence")
    return bad


__all__ = ["ADMIT_SCHEMA", "AGG_FACTORS", "FOLDER_THRESHOLD", "SERIES_THRESHOLD",
           "check_contamination", "compare", "exact_hashes", "extension_match",
           "licence_gate", "name_screen", "name_tokens", "near_hashes", "self_dedup",
           "series_digest"]
