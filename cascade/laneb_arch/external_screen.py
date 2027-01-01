"""Lane B intake screen for EXTERNAL pretrained weights and embedded complete
forecasters (the 2027-01-01 design audit; owner decides the policy, this
module makes it ready). DEFAULT OFF.

Incident (design audit 2027-01-01, private ``validation-20270101/design_audit``):
entry 61e2e963 embeds Timestral-5M (Mistral AI) as ``side.*``: all 8
Timestral layers at rel-L2 0.09-0.11, Timestral tensor names and a
``model/NOTICE.py`` naming the model, its forecast pooled with the trunk's.
No other entry of 41 matches any of the 22 pinned public checkpoints (the
smallest non-match distance is 0.975).

Three rules, all numpy + stdlib (no torch; miner code is read as text or
parsed with :mod:`ast`, NEVER imported or executed):

RULE 1 (weights; the only rule that can refuse). For every entry float
tensor with >= :data:`MIN_ELEMS` elements that is not constant / an init
pattern (:func:`trivial`), and every registry tensor of the SAME shape (or
the transpose of a 2-D one): the norm prefilter ``| ||A|| - ||B|| | <=
MAX_REL_L2 ||B||`` (a provable necessary condition for ``d <= MAX_REL_L2``,
the reverse triangle inequality), then the exact ``d = ||A - B|| / ||B||``
(:func:`.lineage.compare`'s metric). A SPECTRAL fingerprint catches a
row / column permuted copy: the sorted singular values of ``A`` and ``B``
within :data:`SPECTRAL_TOL` rel-L2 (invariant under permutations and the
transpose; Mirsky: ``||s_A - s_B|| <= ||A - B||_F``, so any tensor within
``SPECTRAL_TOL`` of a permutation of ``B`` passes). The spectrum only SELECTS:
independent matrices with similar spectra exist, so a spectral candidate is
a match only when the permutation recovered from it (rows by their sorted
values, which a column permutation leaves unchanged, then columns; greedy
one-to-one nearest) brings the entry within ``d <= MAX_REL_L2`` of ``B``
(``kind = "permuted"``, ``d`` under that permutation). The entry is FLAGGED
when >= :data:`MODEL_SHARE` of ANY registry model's float elements are
matched (each registry tensor counted once, at its best partner), or >=
:data:`ENTRY_ELEMS` entry elements are (over all models).

Design choice (exact d, no full download): the registry
(:data:`REGISTRY_PATH`, built by ``scripts/build_laneb_external_registry.py``
from pinned HF revisions, no weights committed) holds every tensor's shape,
byte range, sha256, norm and first :data:`HEAD` values. Only the
shape-compatible, norm-passing registry tensors are fetched, LAZILY, by an
HTTP range read of the pinned revision's ``model.safetensors``, checked
against the registry sha256 and cached content-addressed under the cache dir
(``external_screen_cache_dir``, default ``<work>/external_cache``, at most
``external_screen_cache_mb``; oldest first out). The audit found only 6 of
the 22 checkpoints share any shape with an entry (~1.2 GB for whole files;
the per-tensor cache holds far less, see docs/LANE_B_V2.md). A fingerprint
alone (head + norm) gives only a weak lower bound on ``d`` and is kept as
evidence; a random projection would give a probabilistic, not a provable
bound. A tensor the store cannot provide is ``unchecked`` (never flagged on):
an entry with unchecked tensors and no flag is ``incomplete`` and re-checked
at the next boundary.

RULE 2 (structure, evidence only). The entry's model code parsed with
:mod:`ast`: a parameter group OUTSIDE the trunk (a top-level weight prefix
that is not the reference trunk's) with >= :data:`BRANCH_MIN_PARAMS`
parameters, its own raw-patch input projection, >= 2 layers and its own
quantile head, that is CALLED on values derived from the forward's raw input
without passing through the trunk, and whose output is MIXED with the trunk
forecast (an expression reading both: a convex mix, a CDF pool, a gate). The
repo ``MoEFFN`` and the harness side encoders (the ``side=`` channel) are
exempt.

RULE 3 (code lineage, evidence only): a NOTICE / licence file (or licence
text) naming a third-party model, or >= :data:`CODE_IDS_MIN` identifiers
specific to ONE public TSFM package (the registry's ``code`` vocabulary).

Disposition (``[lane_b_arch] external_screen = "off" | "shadow" |
"enforce"``, :mod:`.dispatch`): ``enforce`` at settlements >=
``external_screen_from`` refuses a RULE 1 flag at intake, before any
eval-host call or pod (ledger ``refused``, code :data:`CODE`, UNCHARGED by
default: ``external_screen_charged``); rules 2-3 are recorded only.
``shadow`` (and ``enforce`` before ``external_screen_from``) only records the
verdict in the job's UNSIGNED ledger record (``job["external_screen"]``).
A refused job has no verdict row, so nothing reaches a fold, a receipt or the
frozen satellites' checker: the screen can only make the main validator
stricter.

Operators (read only; fetches registry tensors into the cache dir)::

    nice -n 19 python -P -m cascade.laneb_arch.external_screen --entry <entry dir> \\
        [--cache-dir DIR] [--offline] [--json]
"""

from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import json
import logging
import math
import os
import re
import time
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger("cascade.laneb_arch.external_screen")

SCHEMA = "laneb-external-screen/1"
REGISTRY_SCHEMA = "laneb-external-registry/1"
CODE = "external_pretrained"
REGISTRY_PATH = Path(__file__).resolve().parent / "data" / "external_registry.json"
SHADOW_LOG = "external_screen.jsonl"   # one line per screened entry (operator record)
CACHE_DIR = "external_cache"            # under the dispatcher work dir by default
MODES = ("off", "shadow", "enforce")

# rule 1
MIN_ELEMS = 4096
MAX_REL_L2 = 0.30
MODEL_SHARE = 0.50
ENTRY_ELEMS = 1_000_000
SPECTRAL_TOL = 0.05
SPECTRAL_MAX_DIM = 2048                 # the smaller side; larger tensors skip the SVD
HEAD = 4                                # registry fingerprint: first values of a tensor
# rule 2
BRANCH_MIN_PARAMS = 1_000_000
# the reference CascadeMoEModel's top-level parameter groups (the 69.02M
# reference / king 1243358e): the TRUNK; a group holding the trunk under its
# own prefix (``base.blocks...``) is the trunk too
TRUNK_PREFIXES = frozenset({"blocks", "embed_mlp", "out_mlp", "head", "conv_embed",
                            "patch_embed", "role_embed"})
HARNESS_QUANTILES = 21                  # pyramid.NUM_QUANTILES
HARNESS_PATCH = 32                      # the reference patch size
# rule 3
CODE_IDS_MIN = 10
NOTICE_STEMS = ("NOTICE", "LICENSE", "LICENCE", "COPYING", "ATTRIBUTION")
LICENCE_WORDS = re.compile(r"licen[cs]e|attribution notice|copyright", re.I)

_FLOAT = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "BF16": None}
_WIDTH = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}


class ScreenTimeout(TimeoutError):
    """The per-entry time cap ran out: the entry is judged as normal."""


class StoreError(RuntimeError):
    """A registry tensor could not be provided (network, cap, sha)."""


def _deadline(deadline: float | None) -> None:
    if deadline is not None and time.monotonic() > deadline:
        raise ScreenTimeout("external screen time cap reached")


def decode(raw: bytes | memoryview, dtype: str) -> np.ndarray:
    """Little-endian safetensors bytes -> float64 (BF16 widened)."""
    if dtype == "BF16":
        bits = np.frombuffer(raw, dtype="<u2")
        return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return np.frombuffer(raw, dtype=_FLOAT[dtype]).astype(np.float64)


def _sumsq(x: np.ndarray) -> float:
    """One core (einsum's loop, never a multi-threaded BLAS dot)."""
    x = np.ascontiguousarray(x).ravel()
    return float(np.einsum("i,i->", x, x))


def trivial(a: np.ndarray) -> bool:
    """Constant, at most two distinct values (0/1 masks, zero / one inits) or
    every row identical (a broadcast init): untrained structure that must
    never decide a match."""
    if a.size == 0:
        return True
    lo, hi = float(a.min()), float(a.max())
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo == hi:
        return True
    if not np.any((a != lo) & (a != hi)):
        return True
    if a.ndim >= 2 and a.shape[0] > 1:
        m = a.reshape(a.shape[0], -1)
        if np.array_equal(m, np.broadcast_to(m[:1], m.shape)):
            return True
    return False


# ── the registry ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class RegTensor:
    model: int                      # index into Registry.models
    name: str
    dtype: str
    shape: tuple
    offset: int                     # absolute byte offset in the pinned file
    nbytes: int
    norm: float
    sha256: str
    head: tuple

    @property
    def numel(self) -> int:
        return int(math.prod(self.shape))


@dataclass
class Registry:
    models: list                    # [{repo, revision, file, bytes, sha256, float_elems, ...}]
    tensors: list                   # [RegTensor]
    code: dict                      # {"packages": {name: {"ids": [...]}}, "names": [...]}
    sha256: str = ""

    def by_shape(self) -> dict:
        """``{entry shape: [(RegTensor, transposed)]}`` (a 2-D non-square
        registry tensor also under its transpose)."""
        out: dict[tuple, list] = {}
        for t in self.tensors:
            out.setdefault(t.shape, []).append((t, False))
            if len(t.shape) == 2 and t.shape[0] != t.shape[1]:
                out.setdefault(t.shape[::-1], []).append((t, True))
        return out


def registry_row(name: str, dtype: str, shape: Sequence[int], offset: int,
                 raw: bytes) -> list | None:
    """One registry row ``[name, dtype, shape, offset, nbytes, norm, sha256,
    head]`` of a float tensor's raw bytes at absolute ``offset``, or None (not
    a float tensor, fewer than :data:`MIN_ELEMS` elements, or :func:`trivial`).
    The build script and the tests share it."""
    if dtype not in _FLOAT:
        return None
    shape = [int(x) for x in shape]
    if math.prod(shape) < MIN_ELEMS:
        return None
    v = decode(raw, dtype).reshape(shape)
    if trivial(v):
        return None
    norm = math.sqrt(_sumsq(v))
    head = [float(f"{x:.9g}") for x in v.reshape(-1)[:HEAD]]
    return [str(name), dtype, shape, int(offset), len(raw), float(f"{norm:.12g}"),
            hashlib.sha256(raw).hexdigest(), head]


def load_registry(path: str | Path | None = None) -> Registry:
    p = Path(path) if path else REGISTRY_PATH
    raw = p.read_bytes()
    doc = json.loads(raw)
    if doc.get("schema") != REGISTRY_SCHEMA:
        raise ValueError(f"{p}: not a {REGISTRY_SCHEMA} registry")
    tensors = []
    for i, m in enumerate(doc["models"]):
        for r in m["tensors"]:
            name, dt, shape, off, nb, norm, sha, head = r
            tensors.append(RegTensor(model=i, name=str(name), dtype=str(dt),
                                     shape=tuple(int(x) for x in shape), offset=int(off),
                                     nbytes=int(nb), norm=float(norm), sha256=str(sha),
                                     head=tuple(float(x) for x in head)))
    models = [{k: v for k, v in m.items() if k != "tensors"} for m in doc["models"]]
    return Registry(models=models, tensors=tensors, code=dict(doc.get("code") or {}),
                    sha256=hashlib.sha256(raw).hexdigest())


# ── the registry tensor store (lazy, pinned, content-addressed) ─────────────


def _http_range(url: str, start: int, count: int, timeout: float = 60.0) -> bytes:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + count - 1}",
                                               "User-Agent": "cascade-laneb-external-screen"})
    with urllib.request.urlopen(req, timeout=timeout) as r:   # noqa: S310 — pinned https URL
        if r.status != 206:
            raise StoreError(f"range read answered {r.status}")
        out = r.read(count + 1)
    if len(out) != count:
        raise StoreError("short range read")
    return out


def model_url(m: Mapping) -> str:
    return (f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/"
            f"{m.get('file') or 'model.safetensors'}")


class TensorStore:
    """Registry tensors by sha256: ``<dir>/<sha256>.bin`` (the raw bytes),
    fetched by range read at the pinned revision when absent and checked
    against the registry sha256. ``max_bytes`` caps the dir (oldest files
    evicted first); ``offline`` never fetches. ``fetch`` is the range reader
    (tests inject one)."""

    def __init__(self, directory: str | Path, *, max_bytes: int = 512 << 20,
                 offline: bool = False,
                 fetch: Callable[[str, int, int], bytes] | None = None) -> None:
        self.dir = Path(directory)
        self.max_bytes = int(max_bytes)
        self.offline = bool(offline)
        self.fetch = fetch or _http_range
        self.fetched = 0                 # bytes downloaded by this store
        self.hits = 0

    def _path(self, t: RegTensor) -> Path:
        return self.dir / f"{t.sha256}.bin"

    def _evict(self, need: int) -> None:
        if need > self.max_bytes:
            raise StoreError("tensor larger than the cache cap")
        files = sorted(self.dir.glob("*.bin"), key=lambda p: p.stat().st_mtime)
        used = sum(p.stat().st_size for p in files)
        while files and used + need > self.max_bytes:
            p = files.pop(0)
            used -= p.stat().st_size
            p.unlink(missing_ok=True)

    def get(self, reg: Registry, t: RegTensor) -> np.ndarray:
        p = self._path(t)
        if p.is_file():
            raw = p.read_bytes()
            if len(raw) == t.nbytes and hashlib.sha256(raw).hexdigest() == t.sha256:
                self.hits += 1
                os.utime(p)
                return decode(raw, t.dtype).reshape(t.shape)
            p.unlink(missing_ok=True)
        if self.offline:
            raise StoreError("not cached (offline)")
        m = reg.models[t.model]
        try:
            raw = self.fetch(model_url(m), t.offset, t.nbytes)
        except StoreError:
            raise
        except Exception as e:  # noqa: BLE001 — network: this tensor is unchecked
            raise StoreError(f"fetch failed: {type(e).__name__}") from e
        if hashlib.sha256(raw).hexdigest() != t.sha256:
            raise StoreError("registry sha256 mismatch")
        self.fetched += len(raw)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._evict(len(raw))
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, p)
        return decode(raw, t.dtype).reshape(t.shape)


# ── rule 1: weights ─────────────────────────────────────────────────────────


def _spectrum(a: np.ndarray) -> np.ndarray | None:
    """Sorted singular values of a 2-D tensor (None: not 2-D, or a side
    outside ``[2, SPECTRAL_MAX_DIM]``)."""
    if a.ndim != 2 or min(a.shape) < 2 or min(a.shape) > SPECTRAL_MAX_DIM:
        return None
    return np.sort(np.linalg.svd(a, compute_uv=False))[::-1]


def _match(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A one-to-one map ``rows of x -> rows of y`` by nearest squared
    distance: each row's nearest when those are distinct, else greedy over
    every pair in increasing distance."""
    d = (x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2.0 * (x @ y.T)
    near = d.argmin(1)
    if np.unique(near).size == near.size:
        return near
    out = np.full(x.shape[0], -1)
    used = np.zeros(y.shape[0], dtype=bool)
    left = x.shape[0]
    for flat in np.argsort(d, axis=None, kind="stable"):
        i, j = divmod(int(flat), y.shape[0])
        if out[i] < 0 and not used[j]:
            out[i], used[j] = j, True
            left -= 1
            if not left:
                break
    return out


def perm_distance(a: np.ndarray, b: np.ndarray) -> float:
    """``||P a Q - b|| / ||b||`` under the row / column permutation
    recovered from ``a`` and ``b`` (an upper bound on the best one; exact
    for a permuted copy up to noise)."""
    nb = math.sqrt(_sumsq(b))
    if nb == 0.0:
        return math.inf
    r = _match(np.sort(a, axis=1), np.sort(b, axis=1))
    a1 = np.empty_like(a)
    a1[r] = a
    c = _match(a1.T, b.T)
    a2 = np.empty_like(a1)
    a2[:, c] = a1
    return math.sqrt(_sumsq(a2 - b)) / nb


def _spec_dist(sa: np.ndarray, sb: np.ndarray) -> float:
    if sa.shape != sb.shape:
        return math.inf
    nb = math.sqrt(_sumsq(sb))
    return math.inf if nb == 0.0 else math.sqrt(_sumsq(sa - sb)) / nb


def _head_bound(a: np.ndarray, t: RegTensor, transposed: bool) -> float:
    """A free, provable lower bound on ``d`` from the registry's head values
    (a subset of the squared differences)."""
    if not t.head or t.norm == 0.0:
        return 0.0
    b = np.asarray(t.head, dtype=np.float64)
    if transposed:                                   # B = A.T: B's first row is A's first column
        x = a[: b.size, 0] if a.shape[0] >= b.size else a.T.reshape(-1)[: b.size]
    else:
        x = a.reshape(-1)[: b.size]
    return math.sqrt(_sumsq(x - b[: x.size])) / t.norm


def screen_weights(weights: str | Path, reg: Registry, store: TensorStore, *,
                   deadline: float | None = None) -> dict:
    """RULE 1 on one weights file (streamed per tensor; only shape-compatible
    tensors are read). Returns the evidence dict (``flagged`` and the
    numbers)."""
    from .lineage import _chunk, tensor_index

    idx = tensor_index(weights)
    shapes = reg.by_shape()
    fetched0 = store.fetched
    total = sum(v[3] for v in idx.values())
    per_model: dict[int, dict] = {}
    best_ext: dict[tuple, tuple] = {}         # (model, name) -> (d, numel, kind)
    rows = []
    checked = unchecked = candidates = 0
    matched_elems = 0
    min_other = math.inf                      # the nearest pair that did NOT match
    with open(weights, "rb") as f:
        for name in sorted(idx):
            dt, shape, off, n = idx[name]
            if n < MIN_ELEMS or shape not in shapes:
                continue
            _deadline(deadline)
            a, _bits = _chunk(f, dt, off, 0, n)
            a = a.reshape(shape)
            if trivial(a):
                continue
            na = math.sqrt(_sumsq(a))
            cands = [(t, tr) for t, tr in shapes[shape]
                     if t.norm > 0.0 and abs(na - t.norm) <= MAX_REL_L2 * t.norm
                     and _head_bound(a, t, tr) <= MAX_REL_L2]
            if not cands:
                continue
            candidates += len(cands)
            best = (math.inf, None, False)
            spec_a = None
            spec_best = (math.inf, None)
            near: list = []
            miss = 0
            for t, tr in cands:
                _deadline(deadline)
                try:
                    b = store.get(reg, t)
                except StoreError as e:
                    log.info("external screen: %s not available (%s)", t.name, e)
                    miss += 1
                    continue
                if tr:
                    b = b.T
                if trivial(b):
                    continue
                d = math.sqrt(_sumsq(a - b)) / t.norm
                if d < best[0]:
                    best = (d, t, tr)
                if d > MAX_REL_L2 and abs(na - t.norm) <= SPECTRAL_TOL * t.norm:
                    near.append((t, b))
            if best[0] > MAX_REL_L2:
                # no direct match: the permutation check on the norm-close ones
                for t, b in near:
                    _deadline(deadline)
                    if spec_a is None:
                        spec_a = _spectrum(a)
                    sb = _spectrum(b) if spec_a is not None else None
                    if sb is not None and _spec_dist(spec_a, sb) <= SPECTRAL_TOL:
                        pd = perm_distance(a, b)        # the proof: a permutation of b
                        if pd <= MAX_REL_L2 and pd < spec_best[0]:
                            spec_best = (pd, t)
            near.clear()
            kind, hit, dist = "", None, None
            if best[1] is not None and best[0] <= MAX_REL_L2:
                kind, hit, dist = "direct", best[1], best[0]
            elif spec_best[1] is not None:
                kind, hit, dist = "permuted", spec_best[1], spec_best[0]
            if hit is None:
                min_other = min(min_other, best[0])
                # no match: checked only when every candidate was compared
                if miss:
                    unchecked += 1
                else:
                    checked += 1
                continue
            checked += 1
            matched_elems += n
            pm = per_model.setdefault(hit.model, {"entry_elems": 0, "tensors": 0,
                                                   "direct": 0, "permuted": 0})
            pm["entry_elems"] += n
            pm["tensors"] += 1
            pm[kind] += 1
            k = (hit.model, hit.name)
            if dist < best_ext.get(k, (math.inf,))[0]:
                best_ext[k] = (dist, hit.numel, kind)
            rows.append({"tensor": name, "ext": hit.name, "model": reg.models[hit.model]["repo"],
                         "kind": kind, "d": round(float(dist), 5), "elems": int(n),
                         "transposed": bool(best[2]) if kind == "direct" else False})
    models = {}
    flagged, why = False, []
    for i, pm in sorted(per_model.items()):
        m = reg.models[i]
        cov = sum(v[1] for k, v in best_ext.items() if k[0] == i)
        share = cov / max(1, int(m["float_elems"]))
        models[m["repo"]] = {**pm, "ext_covered_elems": int(cov), "ext_share": round(share, 5),
                             "revision": m["revision"]}
        if share >= MODEL_SHARE:
            flagged = True
            why.append(f"model_share:{m['repo']}")
    if matched_elems >= ENTRY_ELEMS:
        flagged = True
        why.append("entry_elems")
    rows.sort(key=lambda r: (-r["elems"], r["tensor"]))
    return {"flagged": flagged, "why": why, "entry_float_elems": int(total),
            "matched_entry_elems": int(matched_elems), "models": models,
            "checked_tensors": checked, "unchecked_tensors": unchecked,
            "candidates": candidates, "fetched_bytes": int(store.fetched - fetched0),
            "min_unmatched_d": None if not math.isfinite(min_other) else round(min_other, 4),
            "matches": rows[:64]}


# ── rule 2: structure (ast only) ────────────────────────────────────────────


def model_sources(entry_dir: str | Path) -> dict[str, str]:
    """``{relative path: text}`` of every file under ``model/`` (read as
    text only)."""
    root = Path(entry_dir) / "model"
    out = {}
    if root.is_dir():
        for p in sorted(root.rglob("*")):
            if p.is_file() and not p.is_symlink():
                out[str(p.relative_to(root))] = p.read_text(encoding="utf-8", errors="replace")
    return out


def _parse(sources: Mapping[str, str]) -> list[ast.Module]:
    trees = []
    for path, text in sources.items():
        if not path.endswith(".py"):
            continue
        try:
            trees.append(ast.parse(text, filename=path))
        except (SyntaxError, ValueError):
            continue
    return trees


def _config_values(cfg, key_pat: re.Pattern) -> set[int]:
    out: set[int] = set()
    if isinstance(cfg, Mapping):
        for k, v in cfg.items():
            if key_pat.search(str(k)) and isinstance(v, int) and not isinstance(v, bool) \
                    and v >= 4:
                out.add(int(v))
            out |= _config_values(v, key_pat)
    elif isinstance(cfg, list):
        for v in cfg:
            out |= _config_values(v, key_pat)
    return out


def _quantile_tuples(trees: Sequence[ast.Module]) -> set[int]:
    """Lengths of literal tuples / lists of >= 5 floats in (0, 1) (quantile
    level tables)."""
    out = set()
    for t in trees:
        for n in ast.walk(t):
            if isinstance(n, (ast.Tuple, ast.List)) and len(n.elts) >= 5 and all(
                    isinstance(e, ast.Constant) and isinstance(e.value, float)
                    and 0.0 < e.value < 1.0 for e in n.elts):
                out.add(len(n.elts))
    return out


def _groups(header: Mapping[str, tuple]) -> dict[str, dict]:
    """``{top-level prefix: {params, names}}`` from a tensor index."""
    out: dict[str, dict] = {}
    for name, (_dt, shape, _off, n) in header.items():
        g = name.split(".", 1)[0]
        e = out.setdefault(g, {"params": 0, "names": {}})
        e["params"] += int(n)
        e["names"][name] = tuple(shape)
    return out


def _is_trunk(g: str, names: Iterable[str]) -> bool:
    if g in TRUNK_PREFIXES:
        return True
    sub = {n.split(".")[1] for n in names if n.count(".") >= 2}
    return len(sub & TRUNK_PREFIXES) >= 3          # the trunk wrapped as ``base.*``


def _layers(g: str, names: Iterable[str]) -> int:
    """The largest count of distinct integer indices under one module path
    of the group (a layer stack)."""
    paths: dict[str, set] = {}
    for n in names:
        parts = n.split(".")
        for i, p in enumerate(parts[1:-1], start=1):
            if p.isdigit():
                paths.setdefault(".".join(parts[:i]), set()).add(int(p))
    return max((len(v) for v in paths.values()), default=0)


_HEAD_NAME = re.compile(r"head|quantile|output|out_proj", re.I)
_PATCH_NAME = re.compile(r"patch|embed|represent|input|in_proj", re.I)


def _head_tensor(names: Mapping[str, tuple], qs: set[int]) -> str:
    for n, s in sorted(names.items()):
        if len(s) == 2 and _HEAD_NAME.search(n) and any(s[0] >= q and s[0] % q == 0 for q in qs):
            return n
    return ""


def _patch_tensor(names: Mapping[str, tuple], ps: set[int]) -> str:
    for n, s in sorted(names.items()):
        if len(s) == 2 and _PATCH_NAME.search(n) and any(s[1] in (p, 2 * p, 3 * p, 4 * p)
                                                          for p in ps):
            return n
    return ""


RAW, TRUNK, SIDE = "raw", "trunk", "side"
_META = frozenset({"shape", "device", "dtype", "ndim", "is_cuda"})
_META_CALLS = frozenset({"size", "dim", "numel"})


class _Flow:
    """A tiny taint pass over one model class's ``forward`` (and the methods
    it calls): labels ``raw`` (derived from the forward's first input without
    passing through the trunk), ``trunk`` (a trunk call's output), ``side``
    (the harness side-information channel) and ``br:<group>`` (a branch
    call's output). Never executes anything."""

    def __init__(self, cls: ast.ClassDef, branches: set[str], trunk_attrs: set[str]) -> None:
        self.methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
        self.branches = set(branches)
        self.trunk_attrs = set(trunk_attrs)
        self.reads: dict[str, set] = {}          # group -> labels of its call arguments
        self.mixes: dict[str, set] = {}          # group -> mix kinds
        self._via = {m: self._calls_branch(f) for m, f in self.methods.items()}

    def _calls_branch(self, fn: ast.FunctionDef) -> str:
        for n in ast.walk(fn):
            if isinstance(n, ast.Call):
                g = self._self_attr(n.func)
                if g in self.branches:
                    return g
        return ""

    @staticmethod
    def _self_attr(node) -> str:
        while isinstance(node, ast.Subscript):
            node = node.value
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                and node.value.id == "self":
            return node.attr
        return ""

    def _trunk_call(self, c: ast.Call) -> bool:
        f = c.func
        if isinstance(f, ast.Attribute) and f.attr == "forward":
            v = f.value
            if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id == "super":
                return True
            if isinstance(v, ast.Attribute) and "CascadeMoE" in v.attr:
                return True
            if isinstance(v, ast.Name) and "CascadeMoE" in v.id:
                return True
        if self._self_attr(f) in self.trunk_attrs:
            return True
        return any(isinstance(a, ast.Name) and a.id == "self" for a in c.args)

    def _mix(self, labels: set, kind: str) -> None:
        brs = {x[3:] for x in labels if x.startswith("br:")}
        if TRUNK in labels:
            for g in brs:
                self.mixes.setdefault(g, set()).add(kind)

    def taint(self, n, env: dict) -> set:
        if n is None:
            return set()
        if isinstance(n, ast.Name):
            return set(env.get(n.id, ()))
        if isinstance(n, ast.Attribute):
            if n.attr in _META or (isinstance(n.value, ast.Name) and n.value.id == "self"):
                return set()                      # shapes / devices / module attributes
            return self.taint(n.value, env)
        if isinstance(n, ast.Subscript):
            return self.taint(n.value, env) | self.taint(n.slice, env)
        if isinstance(n, ast.Call):
            args = set()
            for a in n.args:
                args |= self.taint(a, env)
            for k in n.keywords:
                args |= self.taint(k.value, env)
            g = self._self_attr(n.func)
            if g in self.branches or self._via.get(g):
                br = g if g in self.branches else self._via[g]
                self.reads.setdefault(br, set()).update(args)
                return {f"br:{br}"}
            if self._trunk_call(n):
                return {TRUNK}
            fn = n.func
            if isinstance(fn, ast.Attribute) and fn.attr in _META_CALLS:
                return set()
            base = self.taint(fn.value, env) if isinstance(fn, ast.Attribute) else \
                self.taint(fn, env) if not isinstance(fn, ast.Name) else set()
            out = args | base
            name = (fn.attr if isinstance(fn, ast.Attribute) else
                    fn.id if isinstance(fn, ast.Name) else "")
            low = name.lower()
            kind = ("pool" if ("pool" in low or "cdf" in low) else
                    "gate" if any(s in low for s in ("sigmoid", "softmax", "gate", "where")) else
                    "combine")
            self._mix(out, kind)
            return out
        if isinstance(n, ast.BinOp):
            left, right = self.taint(n.left, env), self.taint(n.right, env)
            out = left | right
            if (TRUNK in left and any(x.startswith("br:") for x in right)) or \
                    (TRUNK in right and any(x.startswith("br:") for x in left)):
                self._mix(out, "convex" if isinstance(n.op, ast.Add) else "arith")
            return out
        if isinstance(n, ast.IfExp):
            return self.taint(n.body, env) | self.taint(n.orelse, env)
        if isinstance(n, (ast.Tuple, ast.List, ast.Set)):
            out = set()
            for e in n.elts:
                out |= self.taint(e, env)
            return out
        if isinstance(n, ast.Starred):
            return self.taint(n.value, env)
        if isinstance(n, (ast.UnaryOp,)):
            return self.taint(n.operand, env)
        if isinstance(n, (ast.Compare, ast.BoolOp)):
            out = set()
            for e in ast.iter_child_nodes(n):
                out |= self.taint(e, env)
            return out
        return set()

    def _assign(self, target, value, env: dict) -> None:
        vals = value
        if isinstance(value, ast.IfExp) and isinstance(value.body, ast.Tuple) \
                and isinstance(value.orelse, ast.Tuple) \
                and len(value.body.elts) == len(value.orelse.elts):
            vals = [(a, b) for a, b in zip(value.body.elts, value.orelse.elts, strict=True)]
        if isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(vals, list) and len(vals) == len(target.elts):
                for t, (a, b) in zip(target.elts, vals, strict=True):
                    self._bind(t, self.taint(a, env) | self.taint(b, env), env)
                return
            if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts):
                for t, v in zip(target.elts, value.elts, strict=True):
                    self._assign(t, v, env)
                return
        self._bind(target, self.taint(value, env), env)

    def _bind(self, target, labels: set, env: dict) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = set(labels)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for t in target.elts:
                self._bind(t, labels, env)
        elif isinstance(target, ast.Starred):
            self._bind(target.value, labels, env)
        elif isinstance(target, (ast.Subscript, ast.Attribute)):
            base = target.value
            while isinstance(base, (ast.Subscript, ast.Attribute)):
                base = base.value
            if isinstance(base, ast.Name) and base.id != "self":
                env[base.id] = set(env.get(base.id, ())) | set(labels)

    def block(self, body: Sequence, env: dict) -> None:
        for _ in range(2):                           # a second pass for loop-carried values
            for s in body:
                self.stmt(s, env)

    def stmt(self, s, env: dict) -> None:
        if isinstance(s, ast.Assign):
            for t in s.targets:
                self._assign(t, s.value, env)
        elif isinstance(s, ast.AnnAssign) and s.value is not None:
            self._assign(s.target, s.value, env)
        elif isinstance(s, ast.AugAssign):
            cur = self.taint(s.target, env)
            v = self.taint(s.value, env)
            if (TRUNK in cur and any(x.startswith("br:") for x in v)) or \
                    (TRUNK in v and any(x.startswith("br:") for x in cur)):
                self._mix(cur | v, "convex")
            self._bind(s.target, cur | v, env)
        elif isinstance(s, (ast.For, ast.AsyncFor)):
            self._bind(s.target, self.taint(s.iter, env), env)
            self.block(s.body, env)
            self.block(s.orelse, env)
        elif isinstance(s, (ast.If, ast.While)):
            self.taint(s.test, env)
            self.block(s.body, env)
            self.block(s.orelse, env)
        elif isinstance(s, (ast.With, ast.AsyncWith)):
            self.block(s.body, env)
        elif isinstance(s, ast.Try):
            self.block(s.body, env)
            for h in s.handlers:
                self.block(h.body, env)
            self.block(s.orelse, env)
            self.block(s.finalbody, env)
        elif isinstance(s, (ast.Expr, ast.Return)) and s.value is not None:
            self.taint(s.value, env)

    def run(self) -> None:
        fwd = self.methods.get("forward")
        if fwd is None:
            return
        env: dict[str, set] = {}
        args = [a.arg for a in fwd.args.args[1:]]
        if args:
            env[args[0]] = {RAW}
        for a in (*fwd.args.args[1:], *fwd.args.kwonlyargs):
            if a.arg == "side":
                env[a.arg] = {SIDE}
        # a method that calls the branch (``self.side_quantiles(r, ...)``) is
        # a branch call: the forward's arguments to it are what it reads
        self.block(fwd.body, env)


def _model_classes(trees: Sequence[ast.Module]) -> list[ast.ClassDef]:
    classes = {}
    for t in trees:
        for n in ast.walk(t):
            if isinstance(n, ast.ClassDef):
                classes.setdefault(n.name, n)
    returned = []
    for t in trees:
        for fn in ast.walk(t):
            if isinstance(fn, ast.FunctionDef) and fn.name == "build_model":
                for r in ast.walk(fn):
                    if isinstance(r, ast.Return) and isinstance(r.value, ast.Call) \
                            and isinstance(r.value.func, ast.Name) \
                            and r.value.func.id in classes:
                        returned.append(classes[r.value.func.id])
    if returned:
        return returned
    return [c for c in classes.values()
            if any(isinstance(b, ast.FunctionDef) and b.name == "forward" for b in c.body)]


def _init_attrs(cls: ast.ClassDef) -> dict[str, ast.AST]:
    out = {}
    for b in cls.body:
        if isinstance(b, ast.FunctionDef) and b.name == "__init__":
            for n in ast.walk(b):
                if isinstance(n, ast.Assign):
                    for t in n.targets:
                        if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) \
                                and t.value.id == "self":
                            out.setdefault(t.attr, n.value)
    return out


def _is_moe(expr) -> bool:
    for n in ast.walk(expr):
        if isinstance(n, ast.Attribute) and n.attr == "MoEFFN":
            return True
        if isinstance(n, ast.Name) and n.id == "MoEFFN":
            return True
    return False


def screen_structure(entry_dir: str | Path, header: Mapping[str, tuple],
                     sources: Mapping[str, str] | None = None) -> dict:
    """RULE 2 (evidence only): every parameter group outside the trunk with
    its five properties and ``flagged`` when all hold."""
    sources = model_sources(entry_dir) if sources is None else sources
    trees = _parse(sources)
    cfg = {}
    cp = Path(entry_dir) / "config.json"
    if cp.is_file():
        try:
            cfg = json.loads(cp.read_text(encoding="utf-8"))
        except ValueError:
            cfg = {}
    qs = {q for q in {HARNESS_QUANTILES} | _config_values(cfg, re.compile("quantile", re.I))
          | _quantile_tuples(trees) if q >= 5}
    ps = {HARNESS_PATCH} | _config_values(cfg, re.compile(r"^patch_size$"))
    groups = _groups(header)
    trunk = {g for g, e in groups.items() if _is_trunk(g, e["names"])}
    big = {g: e for g, e in groups.items() if g not in trunk and e["params"] >= BRANCH_MIN_PARAMS}
    classes = _model_classes(trees)
    out_groups = []
    flows = []
    exempt = set()
    for c in classes:
        attrs = _init_attrs(c)
        exempt |= {g for g, v in attrs.items() if _is_moe(v)}
        f = _Flow(c, set(big) - exempt, trunk)
        f.run()
        flows.append(f)
    for g, e in sorted(big.items()):
        reads = set().union(*(f.reads.get(g, set()) for f in flows)) if flows else set()
        mixes = set().union(*(f.mixes.get(g, set()) for f in flows)) if flows else set()
        rec = {"group": g, "params": int(e["params"]), "layers": _layers(g, e["names"]),
               "patch_proj": _patch_tensor(e["names"], ps),
               "quantile_head": _head_tensor(e["names"], qs),
               "reads_raw": RAW in reads, "reads_side_only": bool(reads) and reads <= {SIDE},
               "mixed": sorted(mixes), "exempt": "moe" if g in exempt else ""}
        rec["flagged"] = bool(not rec["exempt"] and rec["layers"] >= 2 and rec["patch_proj"]
                              and rec["quantile_head"] and rec["reads_raw"] and rec["mixed"])
        out_groups.append(rec)
    return {"flagged": any(r["flagged"] for r in out_groups), "groups": out_groups,
            "parsed_files": len(trees)}


# ── rule 3: code lineage (text only) ────────────────────────────────────────


def identifiers(text: str) -> set[str]:
    """Names, attributes, defs, args and identifier-like string constants of
    one source text (parsed, never run)."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return set()
    s = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            s.add(n.id)
        elif isinstance(n, ast.Attribute):
            s.add(n.attr)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            s.add(n.name)
        elif isinstance(n, ast.arg):
            s.add(n.arg)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str) and \
                re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{3,40}", n.value):
            s.add(n.value)
    return s


_COMPOUND = re.compile(r"_?[a-z][a-z0-9]*(_[a-z0-9]+)+_?")
_CAMEL = re.compile(r"[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+")


def distinctive(name: str) -> bool:
    """A compound identifier (``snake_case`` with an inner underscore or
    ``CamelCase`` with two humps), >= 6 characters, not a dunder: what can
    carry a package's vocabulary (single words never count)."""
    if len(name) < 6 or name.startswith("__"):
        return False
    return bool(_COMPOUND.fullmatch(name) or _CAMEL.fullmatch(name))


BASE_WORDS = frozenset(dir(builtins))


def _names(found: Iterable, names: Sequence[str]) -> list[str]:
    """The registry's spelling of every name matched (case-insensitive)."""
    canon = {n.lower(): n for n in names}
    return sorted({canon.get(m.group(1).lower(), m.group(1)) for m in found}, key=str.lower)


def screen_code(entry_dir: str | Path, reg: Registry,
                sources: Mapping[str, str] | None = None) -> dict:
    """RULE 3 (evidence only)."""
    sources = model_sources(entry_dir) if sources is None else sources
    names = [str(x) for x in (reg.code.get("names") or [])]
    pat = re.compile(r"(?<![A-Za-z0-9])(" + "|".join(re.escape(n) for n in names) + r")(?![A-Za-z0-9])",
                     re.I) if names else None
    notice: dict[str, list] = {}
    licence: dict[str, list] = {}
    for path, text in sources.items():
        stem = Path(path).name.split(".")[0].upper()
        if pat is None:
            break
        if stem.startswith(NOTICE_STEMS):
            got = _names(pat.finditer(text), names)
            if got:
                notice[path] = got
        lines = text.splitlines()
        for i, ln in enumerate(lines):
            if LICENCE_WORDS.search(ln):
                near = "\n".join(lines[max(0, i - 2): i + 3])
                got = _names(pat.finditer(near), names)
                if got:
                    licence.setdefault(path, set()).update(got)
    ids = set()
    for path, text in sources.items():
        if path.endswith(".py"):
            ids |= identifiers(text)
    pk = {}
    for name, p in sorted((reg.code.get("packages") or {}).items()):
        hit = sorted(ids & set(p.get("ids") or ()))
        if hit:
            pk[name] = {"count": len(hit), "examples": hit[:25]}
    top = max((v["count"] for v in pk.values()), default=0)
    return {"flagged": bool(notice or licence or top >= CODE_IDS_MIN),
            "notice": notice, "licence_text": {k: sorted(v, key=str.lower)
                                               for k, v in licence.items()},
            "package_ids": pk, "max_package_ids": top}


# ── the verdict ─────────────────────────────────────────────────────────────


@dataclass
class ScreenVerdict:
    digest: str
    registry_sha256: str
    weights: dict = field(default_factory=dict)
    structure: dict = field(default_factory=dict)
    code: dict = field(default_factory=dict)
    seconds: float = 0.0

    @property
    def flagged(self) -> bool:
        """RULE 1 (the only rule that may refuse)."""
        return bool(self.weights.get("flagged"))

    @property
    def verdict(self) -> str:
        """``external_weights`` (rule 1), ``incomplete`` (unchecked tensors,
        no flag: re-checked at the next boundary) or ``clear``; rules 2-3
        never change it."""
        if self.flagged:
            return "external_weights"
        if int(self.weights.get("unchecked_tensors") or 0):
            return "incomplete"
        return "clear"

    @property
    def final(self) -> bool:
        return self.verdict != "incomplete"

    def record(self, *, refused: bool = False, charged: bool = False, mode: str = "") -> dict:
        """The job record's ``external_screen`` field (unsigned; never a row
        field, a receipt or anything a satellite reads)."""
        w = self.weights
        return {"schema": SCHEMA, "code": CODE if refused else "", "verdict": self.verdict,
                "mode": mode, "refused": bool(refused), "charged": bool(refused and charged),
                "registry_sha256": self.registry_sha256,
                "rule1": {"flagged": self.flagged, "why": list(w.get("why") or []),
                          "matched_entry_elems": int(w.get("matched_entry_elems") or 0),
                          "models": {k: {x: v[x] for x in ("ext_share", "entry_elems",
                                                           "direct", "permuted", "revision")}
                                     for k, v in (w.get("models") or {}).items()},
                          "unchecked_tensors": int(w.get("unchecked_tensors") or 0),
                          "top": list((w.get("matches") or [])[:8])},
                "rule2": {"flagged": bool(self.structure.get("flagged")),
                          "groups": [g for g in self.structure.get("groups") or []
                                     if g.get("flagged")]},
                "rule3": {"flagged": bool(self.code.get("flagged")),
                          "notice": dict(self.code.get("notice") or {}),
                          "licence_text": dict(self.code.get("licence_text") or {}),
                          "max_package_ids": int(self.code.get("max_package_ids") or 0)},
                "seconds": round(float(self.seconds), 2)}


def screen_entry(entry_dir: str | Path, reg: Registry, store: TensorStore, *,
                 digest: str = "", deadline: float | None = None) -> ScreenVerdict:
    """All three rules on one entry dir (``weights.safetensors``, ``model/``,
    ``config.json``). Past ``deadline`` raises :class:`ScreenTimeout`."""
    from .lineage import tensor_index

    t0 = time.monotonic()
    d = Path(entry_dir)
    w = d / "weights.safetensors"
    v = ScreenVerdict(digest=digest or d.name, registry_sha256=reg.sha256)
    v.weights = screen_weights(w, reg, store, deadline=deadline)
    sources = model_sources(d)
    v.structure = screen_structure(d, tensor_index(w), sources)
    v.code = screen_code(d, reg, sources)
    v.seconds = time.monotonic() - t0
    return v


def mode_in_force(cfg, boundary: int) -> str:
    """``off`` / ``shadow`` / ``enforce``: ``enforce`` acts only at
    settlements >= ``external_screen_from`` (shadow before it)."""
    mode = str(getattr(cfg, "external_screen", "off") or "off")
    if mode == "enforce" and int(boundary) < int(getattr(cfg, "external_screen_from", 0) or 0):
        return "shadow"
    return mode if mode in MODES else "off"


# ── the operator CLI (read only) ────────────────────────────────────────────


def _summary(v: ScreenVerdict) -> str:
    w = v.weights
    lines = [f"lane B external screen: {v.digest[:12]}  verdict {v.verdict}  "
             f"({v.seconds:.1f}s, registry {v.registry_sha256[:12]})",
             f"rule 1 (weights): flagged={v.flagged} why={','.join(w.get('why') or []) or '-'} "
             f"matched {w.get('matched_entry_elems', 0)} of {w.get('entry_float_elems', 0)} "
             f"entry elems; checked {w.get('checked_tensors', 0)} tensors, unchecked "
             f"{w.get('unchecked_tensors', 0)}, candidates {w.get('candidates', 0)}"]
    for repo, m in sorted((w.get("models") or {}).items()):
        lines.append(f"  {repo:34} ext_share {m['ext_share']:.3f}  entry_elems "
                     f"{m['entry_elems']}  direct {m['direct']} permuted {m['permuted']}")
    for g in v.structure.get("groups") or []:
        lines.append(f"rule 2 group {g['group']}: params {g['params']} layers {g['layers']} "
                     f"patch_proj {'yes' if g['patch_proj'] else 'no'} head "
                     f"{'yes' if g['quantile_head'] else 'no'} reads_raw {g['reads_raw']} "
                     f"mixed {'+'.join(g['mixed']) or '-'} -> flagged {g['flagged']}")
    c = v.code
    lines.append(f"rule 3 (code): flagged={bool(c.get('flagged'))} notice "
                 f"{c.get('notice') or '-'} licence_text {c.get('licence_text') or '-'} "
                 f"max package ids {c.get('max_package_ids', 0)}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -P -m cascade.laneb_arch.external_screen",
                                 description="Read-only lane B external-weights screen.")
    ap.add_argument("--entry", action="append", required=True, help="an entry dir (repeatable)")
    ap.add_argument("--registry", default=None, help="registry json (default: the packaged one)")
    ap.add_argument("--cache-dir", default=None,
                    help="registry tensor cache (default /root/cascade/laneb_arch_work/"
                         + CACHE_DIR + ")")
    ap.add_argument("--cache-mb", type=int, default=512)
    ap.add_argument("--offline", action="store_true", help="never fetch (cached tensors only)")
    ap.add_argument("--timeout", type=float, default=600.0, help="per-entry cap in seconds")
    ap.add_argument("--json", action="store_true", help="one JSON line per entry")
    return ap


def main(argv: list[str] | None = None) -> int:
    """Exit 0 = nothing flagged by rule 1, 1 = at least one entry flagged."""
    args = build_arg_parser().parse_args(argv)
    reg = load_registry(args.registry)
    store = TensorStore(args.cache_dir or f"/root/cascade/laneb_arch_work/{CACHE_DIR}",
                        max_bytes=int(args.cache_mb) << 20, offline=args.offline)
    flagged = 0
    for e in args.entry:
        v = screen_entry(e, reg, store, deadline=time.monotonic() + float(args.timeout))
        flagged += int(v.flagged)
        if args.json:
            print(json.dumps({"digest": v.digest, **v.record(), "weights": v.weights,
                              "structure": v.structure, "code": v.code,
                              "fetched_bytes": store.fetched}, sort_keys=True))
        else:
            print(_summary(v))
            print()
    return 1 if flagged else 0


__all__ = ["CODE", "MODES", "REGISTRY_PATH", "Registry", "ScreenTimeout", "ScreenVerdict",
           "TensorStore", "load_registry", "mode_in_force", "screen_code", "screen_entry",
           "screen_structure", "screen_weights", "trivial"]


if __name__ == "__main__":
    raise SystemExit(main())
