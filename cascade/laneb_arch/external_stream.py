"""Lane B external-weights screen, HARDENING (2027-01-01; default off:
``[lane_b_arch] external_screen_hardened``). numpy + stdlib only.

Rule 1 of :mod:`.external_screen` compares entry tensors with registry
tensors one against one (same shape, transpose, aligned blocks). This module
adds checks that do not depend on how the entry cuts, names, orders or
stores its values:

* the FLAT-STREAM matcher (:func:`match_streams`): every numeric entry
  tensor is read as a value stream (its C order, the column order of its
  2-D view, the small tensors concatenated in file order, and the raw bytes
  of every 4- and 8-byte tensor re-read as 2-byte floats) and matched
  against a content index of the registry's own value streams
  (:func:`build_index`). Anchors are content-defined (a position whose
  magnitude exceeds the next ``k - 1`` values), their key is the sign and
  quantised ratio of those values to the anchor (so a rescaled, negated or
  re-typed copy keys the same), and only keys equal modulo ``keep`` are
  kept on both sides (the same rule: the index is a fixed fraction of the
  registry). A key hit is only a CANDIDATE: the entry and registry values
  are read back and the run extended block by block along the same
  diagonal while both agree; a run counts when it is at least ``min_run``
  values long and its scaled distance ``||e - a r|| / ||a r||`` is within
  ``run_max_d`` (and rule 1's ``max_rel_l2``). A run's
  values are exact registry values (sha256-checked), so a match is proof,
  never a statistic.
* the TWO-TERM check (:func:`pair_matches`): a registry tensor equal to a
  linear combination ``a A + b B`` of two same-shape tensors the entry
  holds or computes (one of them computed), by the exact least-squares
  residual from their dot products.
* :func:`screen_materialised`: rule 1 (with the stream matcher and the
  two-term check) on the tensors the entry's exported graph COMPUTES from
  its state before they meet its input (``materialised.safetensors``,
  written by the trusted verifier on the judge pod: :mod:`.materialise`).

The coverage of every registry tensor is the union of the intervals matched
by any route, so a registry model counts once however its values arrive.

All parameters (:class:`HardenParams`) have public defaults; the deployed
values live in the PRIVATE params file (``"harden": {...}``, with the
stream index path) beside rule 1's thresholds.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

INDEX_SCHEMA = "laneb-external-stream-index/1"
MATERIALISED_FILE = "materialised.safetensors"
POOL_NAME = "__pool__"              # the materialised small tensors, concatenated
_HASH_SEED = b"cascade-laneb-external-stream/1"


@dataclass(frozen=True)
class HardenParams:
    """The hardening's mechanics (public defaults; deployed values from the
    private params file's ``"harden"`` section)."""

    k: int = 24                    # anchor window: the anchor + k - 1 followers
    levels: int = 4                # ratio quantisation levels per sign
    keep: int = 8                  # keys kept: hash % keep == 0
    keep_large: int = 32           # ... for registry models above large_elems
    large_elems: int = 160_000_000
    block: int = 32                # extension block
    block_tol: float = 0.5         # a block's scaled distance to keep extending
    min_run: int = 64              # a counted run's length (values)
    run_max_d: float = 0.1         # a counted run's scaled distance (<= rule 1's max_rel_l2)
    # a run's registry values must be rough (||diff|| / ||x - mean||; i.i.d.
    # ~1.41): smooth analytic tables (sinusoids, ramps) any model can compute
    # never count
    min_rough: float = 0.5
    max_seeds: int = 2_000_000     # candidate key hits verified per entry
    spectral_exact: float = 0.004  # whole-tensor singular values + norm (rule 1 "rotated")
    pair_max: int = 20_000         # two-term checks per entry
    pair_min_cos: float = 0.45     # |cos(A, B)| of a pair worth a two-term check
    index: str = ""                # the stream index dir (resolved next to the params file)

    def problems(self) -> list[str]:
        out = []
        if not 8 <= int(self.k) <= 64:
            out.append("harden.k must be in [8, 64]")
        if not 2 <= int(self.levels) <= 64:
            out.append("harden.levels must be in [2, 64]")
        for f in ("keep", "keep_large"):
            v = int(getattr(self, f))
            if v < 1 or v & (v - 1):
                out.append(f"harden.{f} must be a power of two >= 1")
        if int(self.keep_large) < int(self.keep):
            out.append("harden.keep_large must be >= harden.keep")
        if not 4 <= int(self.block) <= 4096:
            out.append("harden.block must be in [4, 4096]")
        if not 0.0 < float(self.block_tol) < 1.0:
            out.append("harden.block_tol must be in (0, 1)")
        if int(self.min_run) < 2 * int(self.k):
            out.append("harden.min_run must be >= 2 x harden.k (a key alone is never a run)")
        if not 0.0 < float(self.run_max_d) <= 0.5:
            out.append("harden.run_max_d must be in (0, 0.5]")
        if not 0.0 <= float(self.min_rough) < 1.4:
            out.append("harden.min_rough must be in [0, 1.4)")
        if not 0.0 < float(self.spectral_exact) < 0.05:
            out.append("harden.spectral_exact must be in (0, 0.05)")
        return out

    def index_key(self) -> str:
        """What a stream index is built with (a changed value = a rebuild)."""
        d = {f: getattr(self, f) for f in ("k", "levels", "keep", "keep_large", "large_elems")}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]


def load_harden(doc: Mapping | None, base: Path | None = None) -> HardenParams:
    """:class:`HardenParams` from the params file's ``"harden"`` section
    (``index`` resolves next to the file)."""
    raw = dict(doc or {})
    unknown = sorted(set(raw) - set(HardenParams.__dataclass_fields__))
    if unknown:
        raise ValueError(f"unknown harden params {unknown}")
    if raw.get("index") and base is not None and not Path(raw["index"]).is_absolute():
        raw["index"] = str(base / raw["index"])
    hp = HardenParams(**raw)
    bad = hp.problems()
    if bad:
        raise ValueError("; ".join(bad))
    return hp


# ── keys ────────────────────────────────────────────────────────────────────

_MIX = np.frombuffer(hashlib.shake_256(_HASH_SEED).digest(8 * 64), dtype="<u8") | np.uint64(1)


def _sliding_max(a: np.ndarray, w: int) -> np.ndarray:
    """``out[i] = max(a[i:i + w])`` (length ``len(a) - w + 1``); NaN
    propagates (``np.maximum``)."""
    n = a.size - w + 1
    out, span = a, 1
    while span * 2 <= w:
        out = np.maximum(out[:-span], out[span:])
        span *= 2
    if span < w:
        out = np.maximum(out[:n], out[w - span: w - span + n])
    return out[:n]


def _hash_rows(q: np.ndarray) -> np.ndarray:
    """A 64-bit key of each row of small non-negative ints (wrapping uint64
    arithmetic; a splitmix-style finaliser)."""
    h = np.zeros(q.shape[0], dtype=np.uint64)
    for i in range(q.shape[1]):
        h = (h ^ q[:, i].astype(np.uint64)) * _MIX[i]
    h ^= h >> np.uint64(31)
    h *= np.uint64(0x9E3779B97F4A7C15)
    h ^= h >> np.uint64(29)
    return h


def anchors(x: np.ndarray, k: int, levels: int, keep: int,
            min_rough: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """``(positions, keys)`` of the content-defined anchors of one value
    stream ``x`` (float64): positions ``p`` whose ``|x[p]|`` exceeds every
    one of the next ``k - 1`` values (finite, nonzero), keyed by the
    quantised ratios ``x[p + i] / x[p]`` (invariant under a global scale and
    a sign flip), kept when ``key % keep == 0``. Keys of a near-empty window
    (fewer than ``k // 2`` nonzero ratios or fewer than 4 distinct levels:
    padding, one-hot, a constant run) are dropped, and (``min_rough`` > 0,
    the entry side) so are smooth windows (:func:`roughness`), which never
    make a counted run."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    empty = (np.empty(0, np.int64), np.empty(0, np.uint64))
    if n < k:
        return empty
    a = np.abs(x)
    m = _sliding_max(a[1:], k - 1)
    head = a[: n - k + 1]
    with np.errstate(invalid="ignore"):
        p = np.flatnonzero((head > m) & np.isfinite(head))
    if not p.size:
        return empty
    w = np.lib.stride_tricks.sliding_window_view(x, k)[p]
    if min_rough > 0.0:
        c = w - w.mean(axis=1, keepdims=True)
        dd = np.diff(w, axis=1)
        num = np.einsum("ij,ij->i", dd, dd)
        den = np.einsum("ij,ij->i", c, c)
        with np.errstate(invalid="ignore", divide="ignore"):
            rough = np.sqrt(num / den)
        sm = rough >= min_rough
        p, w = p[sm], w[sm]
        if not p.size:
            return empty
    with np.errstate(invalid="ignore", divide="ignore"):
        r = w[:, 1:] / w[:, :1]
    q = (np.clip(np.rint(r * levels), -levels, levels) + levels).astype(np.int64)
    nz = (q != levels).sum(1)
    s = np.sort(q, axis=1)
    distinct = 1 + (np.diff(s, axis=1) != 0).sum(1)
    ok = (nz >= k // 2) & (distinct >= 4)
    p, q = p[ok], q[ok]
    if not p.size:
        return empty
    h = _hash_rows(q)
    sel = (h & np.uint64(keep - 1)) == 0
    return p[sel].astype(np.int64), h[sel]


def chunked_anchors(read: Callable[[int, int], np.ndarray], n: int, hp: HardenParams,
                    keep: int, chunk: int = 1 << 22, deadline: float | None = None,
                    min_rough: float = 0.0):
    """:func:`anchors` over a stream of length ``n`` read in chunks (each
    chunk overlaps the next by ``k - 1`` values; every anchor is found once)."""
    k = int(hp.k)
    out_p, out_h = [], []
    for s in range(0, max(0, n - k + 1), chunk):
        if deadline is not None and time.monotonic() > deadline:
            from .external_screen import ScreenTimeout

            raise ScreenTimeout("external screen time cap reached")
        e = min(n, s + chunk + k - 1)
        p, h = anchors(read(s, e), k, int(hp.levels), keep, min_rough)
        sel = p < chunk
        out_p.append(p[sel] + s)
        out_h.append(h[sel])
    if not out_p:
        return np.empty(0, np.int64), np.empty(0, np.uint64)
    return np.concatenate(out_p), np.concatenate(out_h)


# ── value readers (entry weights file, registry cache files) ────────────────

_NP = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "BF16": "<u2", "I64": "<i8", "I32": "<i4",
       "I16": "<i2", "I8": "i1", "U8": "u1"}
_WIDTH = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1,
          "U8": 1}


def _decode(raw: np.ndarray, dtype: str) -> np.ndarray:
    """Typed raw elements -> float64 (BF16 widened)."""
    with np.errstate(invalid="ignore", over="ignore"):
        if dtype == "BF16":
            return (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        return raw.astype(np.float64)


class _Tensor:
    """One tensor's typed elements in a memory-mapped file."""

    __slots__ = ("name", "dtype", "shape", "numel", "raw")

    def __init__(self, mm: np.ndarray, name: str, dtype: str, shape, offset: int) -> None:
        self.name, self.dtype, self.shape = name, dtype, tuple(int(x) for x in shape)
        self.numel = int(math.prod(self.shape))
        nb = self.numel * _WIDTH[dtype]
        self.raw = mm[offset: offset + nb].view(_NP[dtype])

    def c(self, a: int, b: int) -> np.ndarray:
        return _decode(self.raw[a:b], self.dtype)

    def rc(self) -> tuple[int, int]:
        if len(self.shape) <= 1:
            return 1, self.numel
        return self.numel // self.shape[-1], self.shape[-1]


class Stream:
    """One value stream of the entry: ``read(a, b)`` -> float64 values,
    ``elems(a, b)`` -> ``[(tensor name, element indices)]`` of the entry
    elements behind positions ``[a, b)``."""

    def __init__(self, label: str, n: int, read, elems) -> None:
        self.label, self.n, self.read, self.elems = label, int(n), read, elems


def _c_stream(label: str, segs: Sequence[_Tensor]) -> Stream:
    """The C-order values of ``segs`` concatenated (one tensor, or the small
    tensors in file order)."""
    starts = np.cumsum([0] + [t.numel for t in segs])

    def pieces(a, b):
        i = int(np.searchsorted(starts, a, "right")) - 1
        while a < b and i < len(segs):
            lo, hi = int(starts[i]), int(starts[i + 1])
            e = min(b, hi)
            if e > a:
                yield segs[i], a - lo, e - lo
            a = max(a, e)
            i += 1

    def read(a, b):
        parts = [t.c(x, y) for t, x, y in pieces(a, b)]
        return np.concatenate(parts) if parts else np.empty(0)

    def elems(a, b):
        return [(t.name, np.arange(x, y)) for t, x, y in pieces(a, b)]

    return Stream(label, int(starts[-1]), read, elems)


def _f_stream(t: _Tensor) -> Stream:
    """The column order of ``t``'s 2-D view (a transposed copy of a block)."""
    r, c = t.rc()
    m2 = t.raw.reshape(r, c)

    def read(a, b):
        c0, c1 = a // r, -(-b // r)
        v = m2[:, c0:c1].T.reshape(-1)[a - c0 * r: b - c0 * r]
        return _decode(v, t.dtype)

    def elems(a, b):
        i = np.arange(a, b)
        return [(t.name, (i % r) * c + i // r)]

    return Stream(f"{t.name}#F", r * c, read, elems)


def _bit_stream(t: _Tensor, as_dtype: str) -> Stream:
    """The raw bytes of a 4- / 8-byte tensor re-read as 2-byte floats."""
    u16 = t.raw.view("<u2")
    per = _WIDTH[t.dtype] // 2

    def read(a, b):
        return _decode(u16[a:b], as_dtype) if as_dtype == "BF16" else \
            u16[a:b].view("<f2").astype(np.float64)

    def elems(a, b):
        return [(t.name, np.arange(a // per, -(-b // per)))]

    return Stream(f"{t.name}#{as_dtype}", u16.size, read, elems)


def entry_streams(tensors: Sequence[_Tensor], *, small: int = 4096, bits: bool = True,
                  skip: frozenset | set = frozenset()) -> list[Stream]:
    """Every stream of the entry (see the module doc), in a fixed order;
    ``skip``: tensors already matched whole; ``bits`` False: no byte
    re-reads (the materialised state is the trusted verifier's float32)."""
    out, smalls = [], []
    for t in sorted(tensors, key=lambda t: t.name):
        if t.numel < small or t.name in skip:
            continue
        out.append(_c_stream(t.name, [t]))
        r, c = t.rc()
        if r >= 2 and c >= 2:
            out.append(_f_stream(t))
        if bits and _WIDTH[t.dtype] >= 4:
            out.append(_bit_stream(t, "BF16"))
            out.append(_bit_stream(t, "F16"))
    smalls = [t for t in tensors if 0 < t.numel < small]
    if smalls:
        out.append(_c_stream("#small", smalls))          # file (data offset) order
    return out


def open_tensors(path: str | Path, index: Mapping[str, tuple]) -> list[_Tensor]:
    """The entry's numeric tensors (``index``: ``{name: (dtype, shape, abs
    offset, numel)}``, the validated header) over one read-only memory map."""
    p = Path(path)
    if p.stat().st_size == 0:
        return []
    mm = np.memmap(p, dtype=np.uint8, mode="r")
    return [_Tensor(mm, n, dt, sh, off) for n, (dt, sh, off, _c) in sorted(index.items())
            if dt in _NP]


# ── the registry stream index ───────────────────────────────────────────────


@dataclass
class StreamIndex:
    """Keys of every registry tensor's C-order stream (virtual tensor ``i``)
    and, for a 2-D view with both sides >= 2, its column-order stream
    (virtual tensor ``T + i``, ``T`` = the registry's tensor count)."""

    keys: np.ndarray               # uint64, sorted
    gpos: np.ndarray               # uint64 global registry position of each key
    gstart: np.ndarray             # int64: each virtual tensor's first global position
    meta: dict

    def locate(self, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(virtual tensor index, offset)`` of global positions."""
        i = np.searchsorted(self.gstart, g, "right") - 1
        return i, g - self.gstart[i]


def _rc(shape) -> tuple[int, int]:
    shape = tuple(int(x) for x in shape)
    if len(shape) <= 1:
        return 1, int(math.prod(shape))
    return int(math.prod(shape[:-1])), shape[-1]


def _has_f(shape) -> bool:
    r, c = _rc(shape)
    return r >= 2 and c >= 2


def index_usable(meta: Mapping, reg, hp: HardenParams) -> str:
    """"" when the index was built for this registry and these key params."""
    if meta.get("schema") != INDEX_SCHEMA:
        return "schema"
    if meta.get("registry_sha256") != reg.sha256:
        return "registry"
    if meta.get("key") != hp.index_key():
        return "params"
    return ""


def load_index(path: str | Path, reg, hp: HardenParams) -> StreamIndex:
    p = Path(path)
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    why = index_usable(meta, reg, hp)
    if why:
        raise ValueError(f"stream index {p} not built for this {why}")
    return StreamIndex(keys=np.load(p / "keys.npy", mmap_mode="r"),
                       gpos=np.load(p / "gpos.npy", mmap_mode="r"),
                       gstart=np.asarray(meta["gstart"], dtype=np.int64), meta=meta)


def registry_keep(reg, model: int, hp: HardenParams) -> int:
    fe = int(reg.models[model].get("float_elems") or 0)
    return int(hp.keep_large) if fe > int(hp.large_elems) else int(hp.keep)


def build_index(reg, hp: HardenParams, values: Callable, out: str | Path, *,
                log: Callable[[str], None] | None = None) -> dict:
    """Build the stream index of every registry tensor into the dir ``out``
    (``keys.npy``, ``gpos.npy``, ``meta.json``). ``values(t)`` returns a
    registry tensor's float64 values, C order (the caller fetches and
    sha256-checks them). One tensor in memory at a time."""
    T = len(reg.tensors)
    sizes = [t.numel for t in reg.tensors] + [t.numel if _has_f(t.shape) else 0
                                               for t in reg.tensors]
    gstart = np.cumsum([0] + sizes).astype(np.int64)
    keys, gpos = [], []
    t0 = time.monotonic()
    for i, t in enumerate(reg.tensors):
        keep = registry_keep(reg, t.model, hp)
        v = np.asarray(values(t), dtype=np.float64).reshape(-1)
        views = [(i, v)]
        if _has_f(t.shape):
            r, c = _rc(t.shape)
            views.append((T + i, v.reshape(r, c).T.reshape(-1)))
        for vi, s in views:
            p, h = chunked_anchors(lambda a, b, s=s: s[a:b], s.size, hp, keep)
            keys.append(h)
            gpos.append(p.astype(np.uint64) + np.uint64(gstart[vi]))
        del v, views
        if log and (i % 50 == 0 or i == len(reg.tensors) - 1):
            log(f"stream index: {i + 1}/{len(reg.tensors)} tensors, "
                f"{sum(x.size for x in keys)} keys, {time.monotonic() - t0:.0f}s")
    k = np.concatenate(keys) if keys else np.empty(0, np.uint64)
    g = np.concatenate(gpos) if gpos else np.empty(0, np.uint64)
    order = np.argsort(k, kind="stable")
    outp = Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    np.save(outp / "keys.npy", k[order])
    np.save(outp / "gpos.npy", g[order])
    meta = {"schema": INDEX_SCHEMA, "registry_sha256": reg.sha256, "key": hp.index_key(),
            "keys": int(k.size), "gstart": [int(x) for x in gstart[:-1]],
            "built": int(time.time())}
    (outp / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


# ── the matcher ─────────────────────────────────────────────────────────────


class RegValues:
    """Registry tensor values by slice, read from the sha-checked cache
    (:meth:`.external_screen.TensorStore.path`); memory-mapped, decoded per
    slice."""

    def __init__(self, reg, store) -> None:
        self.reg, self.store = reg, store
        self._open: dict[int, tuple] = {}

    def tensor(self, i: int):
        T = len(self.reg.tensors)
        got = self._open.get(i % T)
        if got is None:
            t = self.reg.tensors[i % T]
            path = self.store.path(self.reg, t)         # raises StoreError
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            got = (mm.view(_NP[t.dtype]), t.dtype, t.numel, _rc(t.shape))
            if len(self._open) > 256:
                self._open.clear()
            self._open[i % T] = got
        return got

    def numel(self, i: int) -> int:
        return self.reg.tensors[i % len(self.reg.tensors)].numel

    def read(self, i: int, a: int, b: int) -> np.ndarray:
        raw, dt, _n, (r, c) = self.tensor(i)
        if i < len(self.reg.tensors):
            return _decode(raw[a:b], dt)
        c0, c1 = a // r, -(-b // r)                     # the column-order stream
        return _decode(raw.reshape(r, c)[:, c0:c1].T.reshape(-1)[a - c0 * r: b - c0 * r], dt)


def roughness(x: np.ndarray) -> float:
    """``||diff(x)|| / ||x - mean(x)||`` (i.i.d. values ~1.41, a smooth
    curve ~0)."""
    x = np.asarray(x, dtype=np.float64)
    c = x - x.mean()
    den = float(np.dot(c, c))
    if den <= 0.0 or x.size < 3:
        return 0.0
    d = np.diff(x)
    return math.sqrt(float(np.dot(d, d)) / den)


def _scaled(e: np.ndarray, r: np.ndarray) -> tuple[float, float]:
    """``(alpha, ||e - alpha r|| / ||alpha r||)``, alpha the least-squares
    scale (inf when either side is zero)."""
    rr = float(np.dot(r, r))
    if rr <= 0.0:
        return 0.0, math.inf
    alpha = float(np.dot(e, r)) / rr
    if alpha == 0.0 or not math.isfinite(alpha):
        return 0.0, math.inf
    ar = alpha * r
    den = float(np.dot(ar, ar))
    return alpha, math.sqrt(float(np.dot(e - ar, e - ar)) / den) if den > 0 else math.inf


def _block_errs(e: np.ndarray, ar: np.ndarray, block: int) -> np.ndarray:
    nb = e.size // block
    if nb == 0:
        return np.empty(0)
    d = (e[: nb * block] - ar[: nb * block]).reshape(nb, block)
    rr = ar[: nb * block].reshape(nb, block)
    num = np.einsum("ij,ij->i", d, d)
    den = np.einsum("ij,ij->i", rr, rr)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.sqrt(num / den)
    out[den <= 0.0] = np.inf
    return out


def _extend(es: Stream, rv: RegValues, ti: int, rn: int, pe: int, pr: int, alpha: float,
            hp: HardenParams, sign: int) -> int:
    """Values accepted beyond the seed in one direction (``sign`` +1: from
    ``pe`` / ``pr`` forward; -1: backward from them), block by block while a
    block's scaled distance is within ``block_tol``; the first failing block
    is refined by halving."""
    got, span, blk, tol = 0, 4 * int(hp.block), int(hp.block), float(hp.block_tol)
    while True:
        avail = min(es.n - (pe + got), rn - (pr + got)) if sign > 0 else min(pe - got, pr - got)
        if avail <= 0:
            return got
        m = min(span, avail)
        if sign > 0:
            e, r = es.read(pe + got, pe + got + m), rv.read(ti, pr + got, pr + got + m)
        else:
            e = es.read(pe - got - m, pe - got)[::-1]
            r = rv.read(ti, pr - got - m, pr - got)[::-1]
        ar = alpha * r
        errs = _block_errs(e, ar, blk)
        bad = np.flatnonzero(~(errs <= tol))
        if bad.size == 0 and m % blk == 0:
            got += m
            span = min(span * 2, 1 << 20)
            continue
        j = int(bad[0]) if bad.size else m // blk
        got += j * blk
        e, ar = e[j * blk:], ar[j * blk:]
        b = blk // 2
        while b >= 8 and e.size >= b:
            er = _block_errs(e[:b], ar[:b], b)
            if er.size and er[0] <= tol:
                got += b
                e, ar = e[b:], ar[b:]
            else:
                b //= 2
        return got


@dataclass
class StreamResult:
    runs: list                     # [{stream, ext tensor index, e0, e1, r0, r1, d, alpha}]
    covered: dict                  # registry tensor index -> [(r0, r1)] merged
    entry_elems: dict              # entry tensor name -> matched element count
    seeds: int = 0
    verified_groups: int = 0
    unchecked: int = 0             # registry tensors a run needed but the store could not give
    capped: bool = False


def _merge(iv: list) -> list:
    iv = sorted(iv)
    out = []
    for a, b in iv:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def match_streams(streams: Sequence[Stream], idx: StreamIndex, reg, store, hp: HardenParams,
                  max_rel_l2: float, *, deadline: float | None = None,
                  sizes: Mapping[str, int] | None = None) -> StreamResult:
    """The flat-stream matcher (module doc) of ``streams`` against ``idx``."""
    from .external_screen import StoreError, trivial

    rv = RegValues(reg, store)
    res = StreamResult(runs=[], covered={}, entry_elems={})
    masks: dict[str, np.ndarray] = {}
    bad_tensors: set = set()
    k = int(hp.k)
    for st in streams:
        p, h = chunked_anchors(st.read, st.n, hp, int(hp.keep), deadline=deadline,
                               min_rough=float(hp.min_rough))
        if not p.size or not idx.keys.size:
            continue
        lo = np.searchsorted(idx.keys, h, "left")
        hi = np.searchsorted(idx.keys, h, "right")
        hit = hi > lo
        if not hit.any():
            continue
        p, lo, hi = p[hit], lo[hit], hi[hit]
        cnt = hi - lo
        rep = np.repeat(np.arange(p.size), cnt)
        off = np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        g = np.asarray(idx.gpos[lo[rep] + off], dtype=np.int64)
        pe = p[rep]
        ti, pr = idx.locate(g)
        # a key hit whose registry tensor uses a coarser keep than the entry
        # side is still a seed (the key passed both filters)
        res.seeds += int(pe.size)
        if res.seeds > int(hp.max_seeds):
            res.capped = True
            break
        diag = pr - pe
        order = np.lexsort((pe, diag, ti))
        ti, pe, pr, diag = ti[order], pe[order], pr[order], diag[order]
        last_key, run_end = None, -1
        for j in range(pe.size):
            key = (int(ti[j]), int(diag[j]))
            if key != last_key:
                last_key, run_end = key, -1
            if int(pe[j]) < run_end or int(ti[j]) in bad_tensors:
                continue
            if deadline is not None and time.monotonic() > deadline:
                from .external_screen import ScreenTimeout

                raise ScreenTimeout("external screen time cap reached")
            t_i, e0, r0 = int(ti[j]), int(pe[j]), int(pr[j])
            rn = rv.numel(t_i)
            try:
                e = st.read(e0, min(st.n, e0 + k))
                r = rv.read(t_i, r0, min(rn, r0 + k))
            except StoreError:
                bad_tensors.add(t_i)
                res.unchecked += 1
                continue
            if e.size != k or r.size != k or roughness(r) < float(hp.min_rough):
                continue
            alpha, d0 = _scaled(e, r)
            if not d0 <= float(hp.block_tol):
                continue
            res.verified_groups += 1
            fwd = _extend(st, rv, t_i, rn, e0 + k, r0 + k, alpha, hp, +1)
            back = _extend(st, rv, t_i, rn, e0, r0, alpha, hp, -1)
            a_e, b_e = e0 - back, e0 + k + fwd
            run_end = b_e
            if b_e - a_e < int(hp.min_run):
                continue
            ev, rvals = st.read(a_e, b_e), rv.read(t_i, a_e + (r0 - e0), b_e + (r0 - e0))
            alpha, d = _scaled(ev, rvals)
            if not d <= min(float(max_rel_l2), float(hp.run_max_d)) or trivial(rvals) or \
                    np.unique(rvals).size < 16 or roughness(rvals) < float(hp.min_rough):
                continue
            r_a = a_e + (r0 - e0)
            res.runs.append({"stream": st.label, "ext": t_i, "e0": a_e, "e1": b_e,
                             "r0": r_a, "r1": r_a + (b_e - a_e), "d": round(d, 5),
                             "alpha": float(f"{alpha:.6g}")})
            res.covered.setdefault(t_i, []).append((r_a, r_a + (b_e - a_e)))
            for name, ix in st.elems(a_e, b_e):
                mk = masks.get(name)
                if mk is None:
                    mk = masks[name] = np.zeros(int((sizes or {}).get(name, ix.max() + 1)),
                                                dtype=bool)
                mk[ix[ix < mk.size]] = True
        if res.capped:
            break
    res.covered = {i: _merge(v) for i, v in res.covered.items()}
    res.entry_elems = {n: int(m.sum()) for n, m in masks.items()}
    return res


# ── the two-term check ──────────────────────────────────────────────────────


def two_term(gram: np.ndarray, g: np.ndarray, ww: float) -> float:
    """The relative least-squares residual ``min ||a A + b B - W|| / ||W||``
    from the Gram matrix of ``(A, B)``, their dots with ``W`` and
    ``||W||^2`` (exact; 1.0 for a singular pair)."""
    if ww <= 0.0:
        return math.inf
    det = float(gram[0, 0] * gram[1, 1] - gram[0, 1] * gram[1, 0])
    if not det > 1e-12 * float(gram[0, 0] * gram[1, 1]):
        return 1.0
    sol = np.linalg.solve(gram, g)
    res = ww - float(g @ sol)
    return math.sqrt(max(0.0, res) / ww)


def pair_matches(computed: Mapping[str, np.ndarray], held: Mapping[str, np.ndarray], reg,
                 get: Callable, thr: float, *, budget: int, deadline: float | None = None,
                 min_cos: float = 0.0) -> list[dict]:
    """Registry tensors equal to ``a A + b B`` with ``A`` computed by the
    entry's graph and ``B`` any other same-shape tensor it holds or computes
    (a value split into two terms the forward combines). ``get(t)`` gives
    the registry tensor's 2-D view (raises StoreError). At most ``budget``
    pair x registry checks; each is one dot per operand pair. A pair with
    ``|cos(A, B)| < min_cos`` is skipped: when ``W = A - B`` with ``|cos(A,
    B)|`` small, ``A`` alone is within rule 1's scaled distance of ``W``
    (for ``min_cos`` up to ``thr / sqrt(1 + thr^2)``)."""
    from .external_screen import StoreError, as2d

    by_shape: dict[tuple, list] = {}
    for t in reg.tensors:
        if t.model not in getattr(reg, "no_align", ()):
            by_shape.setdefault(t.shape2d, []).append(t)
    pool = {**{f"held:{k}": v for k, v in held.items()},
            **{f"comp:{k}": v for k, v in computed.items()}}
    shapes: dict[tuple, list] = {}
    for name, v in pool.items():
        s = as2d(v.shape)
        if s in by_shape or s[::-1] in by_shape:
            shapes.setdefault(s, []).append(name)
    out, used = [], 0
    for s, names in sorted(shapes.items()):
        comp = [n for n in names if n.startswith("comp:")]
        if not comp or len(names) < 2:
            continue
        flat = {n: np.asarray(pool[n], dtype=np.float64).reshape(s) for n in names}
        regs = [(t, False) for t in by_shape.get(s, [])] + \
            [(t, True) for t in by_shape.get(s[::-1], []) if s[0] != s[1]]
        wd: dict = {}
        for a in comp:
            for b in names:
                if b == a or (b.startswith("comp:") and b < a):
                    continue
                A, B = flat[a], flat[b]
                gram = np.array([[np.einsum("ij,ij->", A, A), np.einsum("ij,ij->", A, B)],
                                 [0.0, np.einsum("ij,ij->", B, B)]])
                gram[1, 0] = gram[0, 1]
                if gram[0, 0] <= 0.0 or gram[1, 1] <= 0.0 or \
                        abs(gram[0, 1]) < min_cos * math.sqrt(gram[0, 0] * gram[1, 1]):
                    continue
                for t, tr in regs:
                    used += 1
                    if used > budget:
                        return out
                    if deadline is not None and time.monotonic() > deadline:
                        from .external_screen import ScreenTimeout

                        raise ScreenTimeout("external screen time cap reached")
                    try:
                        W = get(t)
                    except StoreError:
                        continue
                    W = W.T if tr else W
                    key = (t.sha256, tr)
                    if key not in wd:
                        wd[key] = {"ww": float(np.einsum("ij,ij->", W, W))}
                    c = wd[key]
                    for n in (a, b):
                        if n not in c:
                            c[n] = float(np.einsum("ij,ij->", flat[n], W))
                    d = two_term(gram, np.array([c[a], c[b]]), c["ww"])
                    if d <= thr:
                        out.append({"a": a.split(":", 1)[1], "b": b.split(":", 1)[1],
                                    "ext": t, "transposed": tr, "d": round(d, 5),
                                    "elems": int(A.size)})
                        break
    return out


# ── the materialised state (box side) ───────────────────────────────────────


def screen_materialised(path: str | Path, entry_weights: str | Path, setup, store, *,
                        deadline: float | None = None) -> dict:
    """Rule 1 (with the hardening) on the judge pod's materialised state
    (:mod:`.materialise`), plus the two-term check of every computed tensor
    against the same-shape tensors the entry stores or computes. ``setup``:
    :func:`.external_screen.screen_setup` (hardened). Returns the weights
    verdict dict of :func:`.external_screen.screen_weights` with ``pairs``
    merged into its flag."""
    from . import external_screen as X
    from .artifact import safetensors_header

    reg, P, hp = setup.registry, setup.params, setup.harden
    w = X.screen_weights(path, reg, store, deadline=deadline, params=P, harden=hp,
                         stream_index=setup.index, bits=False)
    if setup.index is None:
        w["unchecked_tensors"] = int(w.get("unchecked_tensors") or 0) + 1
    done = set(w.get("matched_tensors") or ())
    comp_ix = {n: v for n, v in X._entry_index(path).items()
               if n != POOL_NAME and n not in done and v[3] >= X.MIN_ELEMS}
    held_ix = {n: v for n, v in X._entry_index(entry_weights).items() if v[3] >= X.MIN_ELEMS}
    shapes = {X.as2d(v[1]) for v in comp_ix.values()}
    shapes |= {s[::-1] for s in shapes}
    held_ix = {n: v for n, v in held_ix.items() if X.as2d(v[1]) in shapes}
    pairs: list = []
    if comp_ix:
        safetensors_header(Path(entry_weights))          # validated before any read
        comp = {n: t.c(0, t.numel).reshape(t.shape) for t in open_tensors(path, comp_ix)
                for n in [t.name]}
        held = {n: t.c(0, t.numel).reshape(t.shape) for t in open_tensors(entry_weights, held_ix)
                for n in [t.name]}

        def get(t):
            return store.get(reg, t).reshape(t.shape2d)

        pairs = pair_matches(comp, held, reg, get, float(P.max_rel_l2),
                             budget=int(hp.pair_max), deadline=deadline,
                             min_cos=min(float(hp.pair_min_cos),
                                         float(P.max_rel_l2) / math.sqrt(1 + float(P.max_rel_l2) ** 2)))
    if pairs:
        per: dict = {}
        for h in pairs:
            t = h["ext"]
            per.setdefault(t.model, {}).setdefault(t.name, t.numel)
        extra_elems = sum(h["elems"] for h in pairs)
        for m, tens in per.items():
            repo = reg.models[m]["repo"]
            mm = w["models"].setdefault(repo, {"entry_elems": 0, "tensors": 0, "kinds": {},
                                              "ext_covered_elems": 0, "ext_share": 0.0,
                                              "revision": reg.models[m]["revision"]})
            c = min(int(reg.models[m]["float_elems"]),
                    int(mm["ext_covered_elems"]) + sum(tens.values()))
            mm["ext_covered_elems"] = c
            mm["ext_share"] = round(c / max(1, int(reg.models[m]["float_elems"])), 5)
            mm["kinds"]["two_term"] = mm["kinds"].get("two_term", 0) + len(tens)
            if mm["ext_share"] >= P.model_share and f"model_share:{repo}" not in w["why"]:
                w["why"].append(f"model_share:{repo}")
                w["flagged"] = True
        w["matched_entry_elems"] = int(w["matched_entry_elems"]) + int(extra_elems)
        if w["matched_entry_elems"] >= P.entry_elems and "entry_elems" not in w["why"]:
            w["why"].append("entry_elems")
            w["flagged"] = True
    w["pairs"] = [{**h, "ext": h["ext"].name,
                   "model": reg.models[h["ext"].model]["repo"]} for h in pairs[:16]]
    return w


class SequentialValues:
    """``values(t)`` for :func:`build_index`: each pinned checkpoint read
    ONCE front to back (a local copy under ``files_dir``
    ``<repo with / -> __>/<file>`` when present, else one HTTPS stream of
    the pinned revision), every registry tensor sha256-checked. Tensors
    must be asked in file order per model (registry order); anything else
    falls back to ``store`` (a range read)."""

    def __init__(self, reg, store=None, files_dir: str | Path | None = None) -> None:
        self.reg, self.store = reg, store
        self.files_dir = Path(files_dir) if files_dir else None
        self._model, self._f, self._pos = None, None, 0

    def _open(self, m: int):
        import urllib.request

        from .external_screen import model_url

        if self._f is not None:
            self._f.close()
        mm = self.reg.models[m]
        local = (self.files_dir / mm["repo"].replace("/", "__") /
                 (mm.get("file") or "model.safetensors")) if self.files_dir else None
        if local is not None and local.is_file():
            self._f = open(local, "rb")               # noqa: SIM115 — closed on the next model
        else:
            req = urllib.request.Request(model_url(mm), headers={
                "User-Agent": "cascade-laneb-external-stream-index"})
            self._f = urllib.request.urlopen(req, timeout=120)   # noqa: S310 — pinned https
        self._model, self._pos = m, 0

    def _read(self, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            b = self._f.read(min(n - len(out), 8 << 20))
            if not b:
                raise OSError("stream ended early")
            out += b
        self._pos += n
        return bytes(out)

    def __call__(self, t) -> np.ndarray:
        from .external_screen import decode

        if t.model != self._model or t.offset < self._pos:
            if t.model == self._model and self.store is not None:
                return self.store.get(self.reg, t).reshape(-1)
            self._open(t.model)
        if t.offset > self._pos:
            self._read(t.offset - self._pos)
        raw = self._read(t.nbytes)
        if hashlib.sha256(raw).hexdigest() != t.sha256:
            raise ValueError(f"{t.name}: registry sha256 mismatch")
        return decode(raw, t.dtype)

    def close(self) -> None:
        if self._f is not None:
            self._f.close()
            self._f = None
