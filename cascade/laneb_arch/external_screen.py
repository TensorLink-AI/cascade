"""Lane B intake screen for EXTERNAL pretrained weights and embedded complete
forecasters (the 2027-01-01 design audit; owner decides the policy, this
module makes it ready). DEFAULT OFF.

Incident (design audit 2027-01-01, private ``validation-20270101/design_audit``):
entry 61e2e963 embeds Timestral-5M (Mistral AI) as ``side.*``: all 8
Timestral layers at rel-L2 0.09-0.11, Timestral tensor names and a
``model/NOTICE.py`` naming the model, its forecast pooled with the trunk's.
No other entry of 41 matches any of the 22 pinned public checkpoints (the
smallest non-match distance is 0.975).

The numbers below are the PUBLIC defaults (:class:`Params`); the deployed
thresholds and any extra registry come from the private params file
(``external_screen_private``, :func:`load_params`). Miners see only the typed
code :data:`CODE`.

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
CODE = "external_pretrained_weights"   # the typed, miner-visible refusal code
REGISTRY_PATH = Path(__file__).resolve().parent / "data" / "external_registry.json"
# the 2027-01-01 hardening's extra public checkpoints (merged only when
# ``external_screen_hardened`` is on)
EXT_REGISTRY_PATH = Path(__file__).resolve().parent / "data" / "external_registry_ext.json"
SHADOW_LOG = "external_screen.jsonl"   # one line per screened entry (operator record)
CACHE_DIR = "external_cache"            # under the dispatcher work dir by default
MODES = ("off", "shadow", "enforce")

# rule 1
MIN_ELEMS = 4096
MAX_REL_L2 = 0.30
MODEL_SHARE = 0.50
ENTRY_ELEMS = 1_000_000
SPECTRAL_TOL = 0.05
SPECTRAL_MAX_DIM = 4096                 # both sides; larger (or non-2-D) tensors skip the SVD
# the spectrum only SELECTS a permutation check (independent same-shape
# attention matrices were measured within 0.02 of each other's normalised
# spectrum); the recovered permutation must bring d <= MAX_REL_L2
HEAD = 4                                # registry fingerprint: first values of a tensor
BLOCKS = (2, 3, 4)                      # aligned split / concatenation factors
PERM_MAX_ELEMS = 2 << 20                # perm_distance evidence only below this
MEMO_BYTES = 384 << 20                  # decoded registry tensors kept per entry
FACTOR_MACS = 6_000_000_000             # the low-rank refactor check's work budget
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
# every numeric entry dtype: (numpy dtype, width); integers are screened too
_ALL = {"F64": ("<f8", 8), "F32": ("<f4", 4), "F16": ("<f2", 2), "BF16": ("<u2", 2),
        "I64": ("<i8", 8), "I32": ("<i4", 4), "I16": ("<i2", 2), "I8": ("i1", 1),
        "U8": ("u1", 1)}
_WIDTH = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}


@dataclass(frozen=True)
class Params:
    """The matching parameters. The public defaults are safe; the deployed
    values (and any extra private registry) come from the PRIVATE params file
    (``[lane_b_arch] external_screen_private``, :func:`load_params`), never
    from a miner-visible place."""

    max_rel_l2: float = MAX_REL_L2
    model_share: float = MODEL_SHARE
    entry_elems: int = ENTRY_ELEMS
    spectral_tol: float = SPECTRAL_TOL
    blocks: tuple = BLOCKS
    factor_max_pairs: int = 4000

    def problems(self) -> list[str]:
        out = []
        if not 0.0 < float(self.max_rel_l2) < 1.0:
            out.append("max_rel_l2 must be in (0, 1) (independent weights sit at ~1.0-1.4)")
        if not 0.0 < float(self.model_share) <= 1.0:
            out.append("model_share must be in (0, 1]")
        if int(self.entry_elems) < MIN_ELEMS:
            out.append(f"entry_elems must be >= {MIN_ELEMS}")
        if not 0.0 < float(self.spectral_tol) < 0.5:
            out.append("spectral_tol must be in (0, 0.5)")
        if not set(self.blocks) <= set(BLOCKS):
            out.append(f"blocks must be a subset of {BLOCKS} (the registry's block norms)")
        return out


def load_params(path: str | Path | None) -> tuple[Params, list[str]]:
    """``(Params, [extra registry paths])`` from the PRIVATE params file:
    ``{"params": {...Params fields...}, "registries": [paths]}`` (relative
    paths resolve next to the file). None / "" = the public defaults."""
    if not path:
        return Params(), []
    p = Path(path)
    doc = json.loads(p.read_text(encoding="utf-8"))
    raw = dict(doc.get("params") or {})
    if "blocks" in raw:
        raw["blocks"] = tuple(int(x) for x in raw["blocks"])
    unknown = sorted(set(raw) - set(Params.__dataclass_fields__))
    if unknown:
        raise ValueError(f"{p}: unknown params {unknown}")
    prm = Params(**raw)
    bad = prm.problems()
    if bad:
        raise ValueError(f"{p}: " + "; ".join(bad))
    regs = [str(x if Path(x).is_absolute() else p.parent / x)
            for x in doc.get("registries") or []]
    return prm, regs


def load_harden(path: str | Path | None):
    """The private params file's ``"harden"`` section
    (:class:`.external_stream.HardenParams`; the public defaults when the
    file or the section is absent)."""
    from .external_stream import HardenParams
    from .external_stream import load_harden as _load

    if not path:
        return HardenParams()
    p = Path(path)
    doc = json.loads(p.read_text(encoding="utf-8"))
    return _load(doc.get("harden") or {}, base=p.parent)


@dataclass
class ScreenSetup:
    """What one screen pass needs: the registry (the packaged one, the
    extended one when hardened, the private extras), rule 1's params, and
    (hardened) the hardening params + the stream index (None with
    ``index_error`` when it is missing or built for another registry)."""

    registry: Registry
    params: Params
    harden: object = None
    index: object = None
    index_error: str = ""

    def sha(self) -> str:
        """The screen's identity for the once-per-entry log reuse: a
        changed threshold, hardening param or index re-screens every entry."""
        base = json.dumps(self.params.__dict__, sort_keys=True, default=list)
        if self.harden is not None:
            base += "|" + self.harden.digest() + "|" + str(
                (getattr(self.index, "meta", None) or {}).get("built", "none"))
        return hashlib.sha256(base.encode()).hexdigest()[:16]


def screen_setup(private: str | Path | None, *, hardened: bool = False) -> ScreenSetup:
    """:class:`ScreenSetup` from the PRIVATE params file (``private``)."""
    prm, extra = load_params(private)
    regs = [load_registry()]
    if hardened:
        regs.append(load_registry(EXT_REGISTRY_PATH))
    regs.extend(load_registry(x) for x in extra)
    reg = regs[0] if len(regs) == 1 else merge_registries(regs)
    if not hardened:
        return ScreenSetup(registry=reg, params=prm)
    from . import external_stream as XS

    hp = load_harden(private)
    n0 = len(regs[0].models)
    reg.no_align = frozenset(i for i in range(n0, n0 + len(regs[1].models))
                             if int(reg.models[i].get("float_elems") or 0) > int(hp.large_elems))
    idx, err = None, ""
    if not hp.index:
        err = "no stream index configured"
    else:
        try:
            idx = XS.load_index(hp.index, reg, hp)
        except (OSError, ValueError, KeyError) as e:
            err = f"stream index: {type(e).__name__}: {e}"[:200]
    return ScreenSetup(registry=reg, params=prm, harden=hp, index=idx, index_error=err)


def merge_registries(regs: Sequence[Registry]) -> Registry:
    """One registry from several (the packaged one + private extras); the
    sha is over the parts, so a changed part re-screens every entry."""
    models, tensors, code = [], [], {"packages": {}, "names": []}
    for r in regs:
        off = len(models)
        models.extend(r.models)
        tensors.extend(RegTensor(**{**t.__dict__, "model": t.model + off}) for t in r.tensors)
        code["packages"].update((r.code or {}).get("packages") or {})
        code["names"] = sorted(set(code["names"]) | set((r.code or {}).get("names") or []))
    sha = hashlib.sha256("|".join(r.sha256 for r in regs).encode()).hexdigest()
    return Registry(models=models, tensors=tensors, code=code, sha256=sha)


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
    """One core (einsum's loop, never a multi-threaded BLAS dot; no copy)."""
    x = np.asarray(x)
    if x.ndim == 0:
        return float(x * x)
    sub = "abcdefgh"[: x.ndim]
    return float(np.einsum(f"{sub},{sub}->", x, x))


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


def as2d(shape: Sequence[int]) -> tuple[int, int]:
    """The 2-D view every rule 1 comparison uses: ``(prod(leading), last)``
    (a 1-D tensor is one row)."""
    shape = tuple(int(x) for x in shape)
    if len(shape) <= 1:
        return (1, int(math.prod(shape)))
    return (int(math.prod(shape[:-1])), shape[-1])


def block_norms(m: np.ndarray) -> dict:
    """Norms of the aligned row / column k-blocks (k in :data:`BLOCKS`) of a
    2-D view: ``{"r3": [n0, n1, n2], "c2": [...]}`` (only where k divides)."""
    out = {}
    r, c = m.shape
    for k in BLOCKS:
        if r % k == 0 and r // k >= 2:
            out[f"r{k}"] = [float(f"{math.sqrt(_sumsq(x)):.8g}") for x in np.split(m, k, 0)]
        if c % k == 0 and c // k >= 2:
            out[f"c{k}"] = [float(f"{math.sqrt(_sumsq(x)):.8g}") for x in np.split(m, k, 1)]
    return out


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
    blocks: tuple = ()              # ((axis, k, (norms...)), ...) of the 2-D view

    @property
    def numel(self) -> int:
        return int(math.prod(self.shape))

    @property
    def shape2d(self) -> tuple[int, int]:
        return as2d(self.shape)


@dataclass
class Registry:
    models: list                    # [{repo, revision, file, bytes, sha256, float_elems, ...}]
    tensors: list                   # [RegTensor]
    code: dict                      # {"packages": {name: {"ids": [...]}}, "names": [...]}
    sha256: str = ""
    # models the one-to-one matches skip (the hardening's extended models
    # above HardenParams.large_elems: no entry can hold them whole; the
    # stream matcher still covers them)
    no_align: frozenset = frozenset()

    def by_numel(self) -> dict:
        """``{numel: [RegTensor]}``: the WHOLE-tensor candidates (same
        shape, transpose, or any reshape with the same element count)."""
        out: dict[int, list] = {}
        for t in self.tensors:
            if t.model not in self.no_align:
                out.setdefault(t.numel, []).append(t)
        return out

    def by_shape2d(self) -> dict:
        """``{2-D shape: [(RegTensor, transposed)]}`` (an entry BLOCK vs a
        whole registry tensor: a concatenation / stack in the entry)."""
        out: dict[tuple, list] = {}
        for t in self.tensors:
            if t.model in self.no_align:
                continue
            s = t.shape2d
            out.setdefault(s, []).append((t, False))
            if s[0] != s[1]:
                out.setdefault(s[::-1], []).append((t, True))
        return out

    def block_index(self) -> dict:
        """``{2-D shape: [(RegTensor, axis, k, j, norm, transposed)]}``:
        every aligned k-block of every registry tensor (a registry tensor
        SPLIT into entry tensors: fused QKV / gate-up halves)."""
        out: dict[tuple, list] = {}
        for t in self.tensors:
            if t.model in self.no_align:
                continue
            r, c = t.shape2d
            for axis, k, norms in t.blocks:
                s = (r // k, c) if axis == "r" else (r, c // k)
                for j, n in enumerate(norms):
                    out.setdefault(s, []).append((t, axis, k, j, float(n), False))
                    if s[0] != s[1]:
                        out.setdefault(s[::-1], []).append((t, axis, k, j, float(n), True))
        return out


def registry_row(name: str, dtype: str, shape: Sequence[int], offset: int,
                 raw: bytes) -> list | None:
    """One registry row ``[name, dtype, shape, offset, nbytes, norm, sha256,
    head, block norms]`` of a float tensor's raw bytes at absolute
    ``offset``, or None (not a float tensor, fewer than :data:`MIN_ELEMS`
    elements, or :func:`trivial`). The build script and the tests share it."""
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
            hashlib.sha256(raw).hexdigest(), head, block_norms(v.reshape(as2d(shape)))]


def load_registry(path: str | Path | None = None) -> Registry:
    p = Path(path) if path else REGISTRY_PATH
    raw = p.read_bytes()
    doc = json.loads(raw)
    if doc.get("schema") != REGISTRY_SCHEMA:
        raise ValueError(f"{p}: not a {REGISTRY_SCHEMA} registry")
    tensors = []
    for i, m in enumerate(doc["models"]):
        for r in m["tensors"]:
            name, dt, shape, off, nb, norm, sha, head = r[:8]
            bl = tuple((str(k[0]), int(k[1:]), tuple(float(x) for x in v))
                       for k, v in sorted((r[8] if len(r) > 8 else {}).items()))
            tensors.append(RegTensor(model=i, name=str(name), dtype=str(dt),
                                     shape=tuple(int(x) for x in shape), offset=int(off),
                                     nbytes=int(nb), norm=float(norm), sha256=str(sha),
                                     head=tuple(float(x) for x in head), blocks=bl))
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

    def __init__(self, directory: str | Path, *, max_bytes: int = 1536 << 20,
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

    def prefetch(self, reg: Registry, tensors: Iterable[RegTensor], *,
                 gap: int = 4 << 20, span_max: int = 64 << 20) -> int:
        """Fetch every ``tensors`` entry not yet cached with as few range
        requests as possible (neighbours of one pinned file merged when the
        gap between them is <= ``gap``, a request <= ``span_max`` bytes).
        Each tensor is sha256-checked on its own; a failed span leaves its
        tensors to :meth:`get` (one request each). Returns requests made."""
        if self.offline:
            return 0
        todo: dict[int, list] = {}
        for t in {t.sha256: t for t in tensors}.values():
            if not self._path(t).is_file() and t.nbytes <= span_max:
                todo.setdefault(t.model, []).append(t)
        made = 0
        for model, ts in sorted(todo.items()):
            ts.sort(key=lambda t: t.offset)
            spans, cur = [], [ts[0]]
            for t in ts[1:]:
                end = cur[-1].offset + cur[-1].nbytes
                if t.offset - end <= gap and t.offset + t.nbytes - cur[0].offset <= span_max:
                    cur.append(t)
                else:
                    spans.append(cur)
                    cur = [t]
            spans.append(cur)
            url = model_url(reg.models[model])
            for sp in spans:
                start = sp[0].offset
                size = max(t.offset + t.nbytes for t in sp) - start
                try:
                    raw = self.fetch(url, start, size)
                except Exception as e:  # noqa: BLE001 — get() retries per tensor
                    log.info("external screen: span fetch failed (%s)", type(e).__name__)
                    continue
                made += 1
                self.fetched += len(raw)
                for t in sp:
                    piece = raw[t.offset - start: t.offset - start + t.nbytes]
                    if hashlib.sha256(piece).hexdigest() == t.sha256:
                        self._write(t, piece)
        return made

    def _write(self, t: RegTensor, raw: bytes) -> None:
        p = self._path(t)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._evict(len(raw))
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, p)

    def _fetch(self, reg: Registry, t: RegTensor) -> bytes:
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
        self._write(t, raw)
        return raw

    def get(self, reg: Registry, t: RegTensor) -> np.ndarray:
        p = self._path(t)
        if p.is_file():
            raw = p.read_bytes()
            # written only after its sha256 check (the box's own cache dir)
            if len(raw) == t.nbytes:
                self.hits += 1
                os.utime(p)
                return decode(raw, t.dtype).reshape(t.shape)
            p.unlink(missing_ok=True)
        return decode(self._fetch(reg, t), t.dtype).reshape(t.shape)

    def path(self, reg: Registry, t: RegTensor) -> Path:
        """The cached raw bytes' path (fetched and sha256-checked first when
        absent): the stream matcher memory-maps slices of it."""
        p = self._path(t)
        if p.is_file() and p.stat().st_size == t.nbytes:
            self.hits += 1
            os.utime(p)
            return p
        p.unlink(missing_ok=True)
        self._fetch(reg, t)
        return p


# ── rule 1: weights ─────────────────────────────────────────────────────────


def _spectrum(a: np.ndarray) -> np.ndarray | None:
    """Sorted singular values of a 2-D tensor, normalised to unit L2 (scale
    invariant); None outside ``[2, SPECTRAL_MAX_DIM]`` on the smaller side."""
    if a.ndim != 2 or min(a.shape) < 2 or max(a.shape) > SPECTRAL_MAX_DIM:
        return None
    sv = np.sort(np.linalg.svd(a, compute_uv=False))[::-1]
    n = math.sqrt(_sumsq(sv))
    return sv / n if n > 0.0 else None


def _spec_dist(sa: np.ndarray, sb: np.ndarray) -> float:
    if sa is None or sb is None or sa.shape != sb.shape:
        return math.inf
    return math.sqrt(_sumsq(sa - sb))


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
    for a permuted copy up to noise). Evidence for a spectral match."""
    nb = math.sqrt(_sumsq(b))
    if nb == 0.0 or a.shape != b.shape:
        return math.inf
    r = _match(np.sort(a, axis=1), np.sort(b, axis=1))
    a1 = np.empty_like(a)
    a1[r] = a
    c = _match(a1.T, b.T)
    a2 = np.empty_like(a1)
    a2[:, c] = a1
    return math.sqrt(_sumsq(a2 - b)) / nb


class Stats:
    """Cached norms of one 2-D array: total, per row, per column."""

    __slots__ = ("a", "n2", "rows", "cols")

    def __init__(self, a: np.ndarray) -> None:
        self.a = a
        self.n2 = _sumsq(a)
        self.rows = np.sqrt(np.einsum("ij,ij->i", a, a))
        self.cols = np.sqrt(np.einsum("ij,ij->j", a, a))

    def T(self) -> Stats:
        t = Stats.__new__(Stats)
        t.a, t.n2, t.rows, t.cols = self.a.T, self.n2, self.cols, self.rows
        return t


def _unit_dist(dots: np.ndarray, na: np.ndarray, nb: np.ndarray) -> float:
    """``||unit(a_i) - unit(b_i)|| / ||unit(b_i)||`` over rows ``i`` from the
    per-row dots and norms (a zero row of ``b`` is left out, of ``a`` counts
    as distance 1)."""
    keep = nb > 0.0
    if not keep.any():
        return math.inf
    na, nb, dots = na[keep], nb[keep], dots[keep]
    cos = np.where(na > 0.0, dots / np.where(na > 0.0, na * nb, 1.0), 0.0)
    sq = np.where(na > 0.0, 2.0 - 2.0 * cos, 1.0)
    return math.sqrt(max(0.0, float(sq.sum())) / float(keep.sum()))


def _d(sa: Stats, sb: Stats) -> float:
    """``||a - b|| / ||b||`` from the cached norms and one dot."""
    if sb.n2 == 0.0:
        return math.inf
    dot = float(np.einsum("ij,ij->", sa.a, sb.a))
    return math.sqrt(max(0.0, sa.n2 - 2.0 * dot + sb.n2) / sb.n2)


def distances(a, b) -> dict:
    """Every rule 1 distance of two SAME-SHAPE 2-D arrays (``a`` the entry
    view, ``b`` the registry view; arrays or :class:`Stats`), each relative
    to ``b``:

    * ``d``: ``||a - b|| / ||b||`` (a fine-tune; a BF16 / F16 copy);
    * ``scaled``: ``min_alpha ||alpha a - b|| / ||b|| = sqrt(1 - cos^2)``
      (a globally scaled or negated copy; an int8 copy with one scale);
    * ``rows`` / ``cols``: ``d`` of the row- / column-normalised arrays (a
      copy quantised with per-row / per-column scales, or rescaled per unit).

    One elementwise pass (``a * b``), one core.
    """
    sa = a if isinstance(a, Stats) else Stats(np.asarray(a))
    sb = b if isinstance(b, Stats) else Stats(np.asarray(b))
    if sb.n2 == 0.0:
        return {}
    prod = sa.a * sb.a
    dot = float(prod.sum())
    out = {"d": math.sqrt(max(0.0, sa.n2 - 2.0 * dot + sb.n2) / sb.n2)}
    cos = dot / math.sqrt(sa.n2 * sb.n2) if sa.n2 > 0.0 else 0.0
    out["scaled"] = math.sqrt(max(0.0, 1.0 - cos * cos))
    if prod.shape[0] > 1 and prod.shape[1] > 1:
        out["rows"] = _unit_dist(prod.sum(1), sa.rows, sb.rows)
        out["cols"] = _unit_dist(prod.sum(0), sa.cols, sb.cols)
    return out


def _entry_index(path: str | Path) -> dict[str, tuple]:
    """``{name: (dtype, shape, absolute offset, numel)}`` of every float AND
    integer tensor (an int8 quantised copy is screened too), from the
    validated header."""
    from .artifact import safetensors_header

    path = Path(path)
    header, data = safetensors_header(path)
    base = path.stat().st_size - data
    out = {}
    for name, t in header.items():
        if t["dtype"] not in _ALL:
            continue
        shape = tuple(int(x) for x in t["shape"])
        out[str(name)] = (t["dtype"], shape, base + int(t["data_offsets"][0]),
                          int(math.prod(shape)))
    return out


def _read(f, dtype: str, off: int, n: int) -> np.ndarray:
    f.seek(off)
    raw = f.read(n * _ALL[dtype][1])
    if len(raw) != n * _ALL[dtype][1]:
        raise StoreError("short entry tensor read")
    if dtype in _FLOAT:
        return decode(raw, dtype)
    return np.frombuffer(raw, dtype=_ALL[dtype][0]).astype(np.float64)


class _Pairs:
    """The screen's running evidence for one entry."""

    def __init__(self, reg: Registry) -> None:
        self.reg = reg
        self.covered: dict[tuple, dict] = {}   # (model, name) -> {block key: elems}
        self.per_model: dict[int, dict] = {}
        self.rows: list = []
        self.nearest: dict[str, float] = {}    # smallest unmatched value per metric
        self.spectra: dict[str, np.ndarray | None] = {}

    def spectrum(self, t: RegTensor, b: np.ndarray) -> np.ndarray | None:
        if t.sha256 not in self.spectra:
            self.spectra[t.sha256] = _spectrum(b)
        return self.spectra[t.sha256]

    def near(self, metric: str, v: float) -> None:
        if math.isfinite(v) and v < self.nearest.get(metric, math.inf):
            self.nearest[metric] = v

    def hit(self, entry_name: str, t: RegTensor, *, kind: str, metric: str, value: float,
            elems: int, block: str = "all", ext_elems: int | None = None, **ev) -> None:
        pm = self.per_model.setdefault(t.model, {"entry_elems": 0, "tensors": 0, "kinds": {}})
        pm["entry_elems"] += int(elems)
        pm["tensors"] += 1
        pm["kinds"][kind] = pm["kinds"].get(kind, 0) + 1
        cov = self.covered.setdefault((t.model, t.name), {})
        cov[block] = int(ext_elems if ext_elems is not None else elems)
        self.rows.append({"tensor": entry_name, "ext": t.name,
                          "model": self.reg.models[t.model]["repo"], "kind": kind,
                          "metric": metric, "d": round(float(value), 5), "elems": int(elems),
                          "block": block, **ev})

    def coverage(self, model: int) -> int:
        tot = 0
        for (m, name), blocks in self.covered.items():
            if m != model:
                continue
            numel = next(t.numel for t in self.reg.tensors if t.model == m and t.name == name)
            tot += numel if "all" in blocks else min(numel, sum(blocks.values()))
        return tot


def _best(metrics: Mapping[str, float]) -> tuple[str, float]:
    if not metrics:
        return "", math.inf
    k = min(metrics, key=lambda x: metrics[x])
    return k, metrics[k]


def _blocks(m: np.ndarray, blocks: Sequence[int] = ()):
    """``(axis, k, j, block)`` of the aligned k-blocks of a 2-D view."""
    r, c = m.shape
    for k in blocks or BLOCKS:
        if r % k == 0 and r // k >= 2:
            for j, x in enumerate(np.split(m, k, 0)):
                yield "r", k, j, x
        if c % k == 0 and c // k >= 2:
            for j, x in enumerate(np.split(m, k, 1)):
                yield "c", k, j, x


def _reg_block(b2: np.ndarray, axis: str, k: int, j: int) -> np.ndarray:
    return np.split(b2, k, 0 if axis == "r" else 1)[j]


def _factorised(weights, idx, matched: set, shape_ix: Mapping, get, ev, P, thr: float,
                deadline) -> int:
    """Entry tensor pairs ``U (R, r)``, ``V (r, C)`` with ``r < min(R, C)``
    whose product matches a registry tensor of shape ``(R, C)`` (or its
    transpose) by any :func:`distances` metric. Products run on one core
    (einsum), at most ``P.factor_max_pairs`` pairs and :data:`FACTOR_MACS`
    multiply-adds an entry. Returns the entry elements matched."""
    two = {n: v for n, v in idx.items()
           if len(v[1]) == 2 and n not in matched and v[3] >= 64 and min(v[1]) >= 2}
    if len(two) < 2:
        return 0
    rows: dict[int, list] = {}
    cols: dict[int, list] = {}
    for n, (_dt, sh, _o, _c) in two.items():
        rows.setdefault(sh[0], []).append(n)
        cols.setdefault(sh[1], []).append(n)
    cache: dict[str, np.ndarray] = {}
    used: set = set()
    pairs = macs = got = 0
    with open(weights, "rb") as f:

        def load(n):
            if n not in cache:
                dt, sh, off, c = two[n]
                cache[n] = _read(f, dt, off, c).reshape(sh)
            return cache[n]

        for (R, C), opts in sorted(shape_ix.items()):
            if R * C < MIN_ELEMS:
                continue
            for u in rows.get(R, []):
                for v in cols.get(C, []):
                    if u == v or u in used or v in used:
                        continue
                    r = two[u][1][1]
                    if two[v][1][0] != r or r >= min(R, C):
                        continue
                    pairs += 1
                    macs += R * r * C
                    if pairs > int(P.factor_max_pairs) or macs > FACTOR_MACS:
                        return got
                    _deadline(deadline)
                    prod = np.einsum("ik,kj->ij", load(u), load(v))
                    if trivial(prod):
                        continue
                    sp = Stats(prod)
                    for t, tr in opts:
                        try:
                            sb = get(t)
                        except StoreError:
                            continue
                        k, val = _best(distances(sp.T() if tr else sp, sb))
                        if val <= thr:
                            n_el = two[u][3] + two[v][3]
                            ev.hit(f"{u} @ {v}", t, kind="factorised", metric=k, value=val,
                                   elems=n_el, ext_elems=t.numel, rank=int(r))
                            used.update((u, v))
                            got += n_el
                            break
                        ev.near("factor_" + k, val)
                    if u in used:
                        break
    return got


def screen_weights(weights: str | Path, reg: Registry, store: TensorStore, *,
                   deadline: float | None = None, params: Params | None = None,
                   harden=None, stream_index=None, bits: bool = True) -> dict:
    """RULE 1 on one weights file: every float or integer entry tensor with
    >= :data:`MIN_ELEMS` elements that is not :func:`trivial`, under any
    name, against the pinned registry:

    1. WHOLE tensors with the same element count (the same shape, the
       transpose, or any reshape / flatten / stack of the same values):
       :func:`distances` (a fine-tune, BF16 / F16, scaled, negated, int8 with
       global / per-row / per-column scales) and, for the same 2-D shape or
       its transpose, the normalised spectrum (a permuted or ROTATED copy:
       singular values are invariant under both; ``perm_distance`` is
       recorded as evidence);
    2. SPLITS: the entry tensor against every aligned k-block (k in
       :data:`BLOCKS`, rows or columns, or their transpose) of a registry
       tensor (fused QKV / gate-up weights stored as separate tensors);
    3. CONCATENATIONS / STACKS: every aligned k-block of the entry tensor
       against whole registry tensors.

    Splits and concatenations use the norm prefilter (the registry's block
    norms; ``| ||A|| - ||B|| | <= MAX_REL_L2 ||B||`` is necessary for
    ``d <= MAX_REL_L2``) and ``d``; whole tensors are compared with no norm
    prefilter (a scaled copy has any norm). A match: any distance <=
    :data:`MAX_REL_L2` or the spectral distance <= :data:`SPECTRAL_TOL`.
    Whether the tensors are USED by the forward never matters.

    ``harden`` (:class:`.external_stream.HardenParams`, the
    ``external_screen_hardened`` knob) adds: a whole 2-D tensor whose
    singular values AND norm equal a registry tensor's (``rotated``: an
    orthogonal transform of it on either side); and, with ``stream_index``,
    the flat-stream matcher over every value stream of the file
    (:func:`.external_stream.match_streams`), its coverage merged with the
    matches above per registry tensor."""
    P = params or Params()
    HP = harden
    THR, SPEC = float(P.max_rel_l2), float(P.spectral_tol)
    idx = _entry_index(weights)
    numel_ix = reg.by_numel()
    shape_ix = reg.by_shape2d()
    block_ix = reg.block_index()
    fetched0 = store.fetched
    ev = _Pairs(reg)
    total = sum(v[3] for v in idx.values())
    checked = unchecked = candidates = 0
    matched_elems = 0

    stats: dict[str, Stats] = {}
    held = [0]

    def get(t: RegTensor) -> Stats:
        """The registry tensor's 2-D :class:`Stats` (never trivial: the
        registry leaves those out), kept while they fit :data:`MEMO_BYTES`."""
        nonlocal candidates
        candidates += 1
        got = stats.get(t.sha256)
        if got is None:
            got = Stats(store.get(reg, t).reshape(t.shape2d))
            if held[0] + got.a.nbytes > MEMO_BYTES:
                stats.clear()
                held[0] = 0
            stats[t.sha256] = got
            held[0] += got.a.nbytes
        return got

    # pre-pass: the registry tensors this entry can need (whole candidates
    # by element count; split / stack candidates through the norm prefilter),
    # fetched in merged range requests
    need: list = []
    with open(weights, "rb") as f:
        for name in sorted(idx):
            dt, shape, off, n = idx[name]
            if n < MIN_ELEMS:
                continue
            _deadline(deadline)
            r2 = as2d(shape)
            need.extend(numel_ix.get(n, []))
            sp = block_ix.get(r2, [])
            st_shapes = [x.shape for _a, _k, _j, x in _blocks(np.empty(r2, dtype=np.uint8), P.blocks)
                         if x.size >= MIN_ELEMS and x.shape in shape_ix]
            if not (sp or st_shapes):
                continue
            m2 = _read(f, dt, off, n).reshape(r2)
            na = math.sqrt(_sumsq(m2))
            need.extend(t for t, _a, _k, _j, bn, _tr in sp
                        if bn > 0.0 and abs(na - bn) <= THR * bn)
            for _a, _k, _j, x in _blocks(m2, P.blocks):
                if x.size >= MIN_ELEMS and x.shape in shape_ix:
                    nx = math.sqrt(_sumsq(x))
                    need.extend(t for t, _tr in shape_ix[x.shape]
                                if t.norm > 0.0 and abs(nx - t.norm) <= THR * t.norm)
            del m2
    store.prefetch(reg, need)
    with open(weights, "rb") as f:
        for name in sorted(idx):
            dt, shape, off, n = idx[name]
            if n < MIN_ELEMS:
                continue
            _deadline(deadline)
            r2 = as2d(shape)
            whole = numel_ix.get(n, [])
            splits = block_ix.get(r2, [])
            stacks = [(axis, k) for k in P.blocks for axis, dim in (("r", 0), ("c", 1))
                      if r2[dim] % k == 0 and r2[dim] // k >= 2
                      and (r2[0] * r2[1]) // k >= MIN_ELEMS
                      and ((r2[0] // k, r2[1]) if axis == "r" else (r2[0], r2[1] // k))
                      in shape_ix]
            if not (whole or splits or stacks):
                continue
            m2 = _read(f, dt, off, n).reshape(r2)
            if trivial(m2):
                continue
            miss = 0
            se = Stats(m2)
            sa: list = []                                  # the entry spectrum, lazily

            # 1. whole tensors (no norm prefilter: scaled / quantised copies)
            best = None
            for t in whole:
                _deadline(deadline)
                try:
                    sb = get(t)
                except StoreError as e:
                    log.info("external screen: %s not available (%s)", t.name, e)
                    miss += 1
                    continue
                bshape = sb.a.shape
                if m2.shape == bshape:
                    views = [("same", se)]
                    if bshape[0] == bshape[1] and bshape[0] > 1:
                        views.append(("transposed", se.T()))      # a square transpose
                elif m2.shape == bshape[::-1]:
                    views = [("transposed", se.T()), ("reshaped", Stats(m2.reshape(bshape)))]
                elif len(shape) == len(t.shape) and tuple(shape) == t.shape:
                    views = [("same", se)]
                else:
                    if abs(math.sqrt(se.n2) - t.norm) > THR * t.norm:
                        continue            # a reshape keeps the norm: provable prefilter
                    views = [("reshaped", Stats(m2.reshape(bshape)))]
                for view, x in views:
                    met = distances(x, sb) if view != "reshaped" else {"d": _d(x, sb)}
                    k, v = _best(met)
                    extra = {}
                    if v > THR and view != "reshaped" and len(shape) == 2:
                        # a permuted copy: the spectrum selects, the recovered
                        # permutation proves (independent matrices share spectra)
                        if not sa:
                            sa.append(_spectrum(m2))
                        sb_spec = ev.spectrum(t, sb.a)
                        sd = _spec_dist(sa[0], sb_spec)
                        if HP is not None and sd <= float(HP.spectral_exact) and \
                                abs(math.sqrt(se.n2) - t.norm) <= float(HP.spectral_exact) * t.norm \
                                and _informative_spectrum(sb_spec):
                            # a rotated copy: every singular value and the norm
                            k, v, extra = "spectral_exact", sd, {"spectral": round(sd, 6)}
                            view = "rotated"
                        elif sd <= SPEC and x.a.size <= PERM_MAX_ELEMS:
                            pd = perm_distance(x.a, sb.a)
                            if pd <= THR:
                                k, v, extra = "permuted", pd, {"spectral": round(sd, 5)}
                            else:
                                ev.near("permuted", pd)
                        elif math.isfinite(sd):
                            ev.near("spectral", sd)
                    if v > THR:
                        for x_, y_ in met.items():
                            ev.near(x_, y_)
                        continue
                    if best is None or v < best[2]:
                        best = (t, k, v, view, extra)
            if best is not None:
                t, k, v, view, extra = best
                ev.hit(name, t, kind=view, metric=k, value=v, elems=n, ext_elems=t.numel,
                       **extra)
                matched_elems += n
                checked += 1
                continue
            # 2. the entry tensor is an aligned block of a registry tensor (a split)
            na = math.sqrt(se.n2)
            best = None
            for t, axis, k, j, bn, tr in splits:
                if bn <= 0.0 or abs(na - bn) > THR * bn:
                    continue
                _deadline(deadline)
                try:
                    sb = get(t)
                except StoreError:
                    miss += 1
                    continue
                y = Stats(_reg_block(sb.a, axis, k, j))
                d = _d(se.T() if tr else se, y)
                if d <= THR:
                    if best is None or d < best[1]:
                        best = (t, d, f"{axis}{k}.{j}", y.a.size, tr)
                else:
                    ev.near("split_d", d)
            if best is not None:
                t, d, blk, size, tr = best
                ev.hit(name, t, kind="split", metric="d", value=d, elems=n, block=blk,
                       ext_elems=size, transposed=bool(tr))
                matched_elems += n
                checked += 1
                continue
            # 3. aligned blocks of the entry tensor are whole registry tensors
            hits: dict[tuple, list] = {}
            for axis, k, j, x in _blocks(m2, P.blocks):
                if (axis, k) not in stacks:
                    continue
                sx = Stats(x)
                nx = math.sqrt(sx.n2)
                for t, tr in shape_ix.get(x.shape, []):
                    if t.norm <= 0.0 or abs(nx - t.norm) > THR * t.norm:
                        continue
                    _deadline(deadline)
                    try:
                        sb = get(t)
                    except StoreError:
                        miss += 1
                        continue
                    d = _d(sx.T() if tr else sx, sb)
                    if d <= THR:
                        hits.setdefault((axis, k), []).append((j, t, d, x.size, tr))
                        break
                    ev.near("stack_d", d)
            if hits:
                key = max(hits, key=lambda q: sum(h[3] for h in hits[q]))
                for j, t, d, size, tr in hits[key]:
                    ev.hit(name, t, kind="stacked", metric="d", value=d, elems=size,
                           block=f"{key[0]}{key[1]}.{j}", ext_elems=t.numel,
                           transposed=bool(tr))
                    matched_elems += size
                checked += 1
                continue
            if miss:
                unchecked += 1
            else:
                checked += 1
    # 4. a FACTORISED copy (a low-rank refactor W ~= U @ V stored as two
    # unmatched 2-D entry tensors, r < min(R, C)), within a work budget
    matched_elems += _factorised(weights, idx, {r["tensor"] for r in ev.rows}, shape_ix,
                                 get, ev, P, THR, deadline)
    stream = None
    if HP is not None and stream_index is not None:
        from . import external_stream as XS

        tens = XS.open_tensors(weights, idx)
        # a tensor matched whole above needs no stream pass
        whole = {r["tensor"] for r in ev.rows
                 if r["kind"] in ("same", "transposed", "reshaped", "rotated", "permuted")}
        sr = XS.match_streams(XS.entry_streams(tens, small=MIN_ELEMS, bits=bits, skip=whole),
                              stream_index, reg, store, HP, THR, deadline=deadline,
                              sizes={t.name: t.numel for t in tens})
        stream = sr
        unchecked += int(sr.unchecked)
        matched_elems = _merged_entry_elems(ev.rows, sr.entry_elems)
    out = _verdict(reg, ev, P, matched_elems, stream)
    rows = sorted(ev.rows, key=lambda r: (-r["elems"], r["tensor"]))
    matched = {r["tensor"] for r in ev.rows} | set(stream.entry_elems if stream else {})
    return {**out, "entry_float_elems": int(total), "matched_tensors": sorted(matched),
            "checked_tensors": checked, "unchecked_tensors": unchecked,
            "candidates": candidates, "fetched_bytes": int(store.fetched - fetched0),
            "nearest_unmatched": {k: round(v, 4) for k, v in sorted(ev.nearest.items())},
            "matches": rows[:64]}


def _informative_spectrum(s) -> bool:
    """A spectrum that can identify a tensor: not (nearly) flat, as an
    orthogonal or scaled-orthogonal initialisation is."""
    if s is None or s.size < 2:
        return False
    return float(np.std(s) / max(float(np.mean(s)), 1e-30)) >= 0.05


def _merged_entry_elems(rows: Sequence[Mapping], stream_elems: Mapping[str, int]) -> int:
    """Entry elements matched by any route: per entry tensor the larger of
    the one-to-one matches and the stream runs (never counted twice)."""
    per: dict[str, int] = {}
    for r in rows:
        per[r["tensor"]] = per.get(r["tensor"], 0) + int(r["elems"])
    for n, e in stream_elems.items():
        per[n] = max(per.get(n, 0), int(e))
    return int(sum(per.values()))


def _verdict(reg: Registry, ev: _Pairs, P: Params, matched_elems: int, stream=None) -> dict:
    """Per registry model: the covered elements (per registry tensor the
    larger of the one-to-one matches and the union of stream runs), its
    share, and the flag."""
    cov: dict[tuple, int] = {}
    numel = {(t.model, t.name): t.numel for t in reg.tensors}
    for (m, name), blocks in ev.covered.items():
        n = numel[(m, name)]
        cov[(m, name)] = n if "all" in blocks else min(n, sum(blocks.values()))
    per = {i: dict(pm) for i, pm in ev.per_model.items()}
    if stream is not None:
        T = len(reg.tensors)
        for ti, iv in stream.covered.items():
            # a registry tensor's C-order and column-order runs: the larger
            # union (never added: they may cover the same elements)
            t = reg.tensors[ti % T]
            key = (t.model, t.name)
            cov[key] = min(t.numel, max(cov.get(key, 0), sum(b - a for a, b in iv)))
            pm = per.setdefault(t.model, {"entry_elems": 0, "tensors": 0, "kinds": {}})
            kind = "stream" if ti < T else "stream_cols"
            pm["kinds"][kind] = pm["kinds"].get(kind, 0) + len(iv)
        for r in stream.runs:
            pm = per[reg.tensors[r["ext"] % T].model]
            pm["entry_elems"] += int(r["e1"] - r["e0"])
            pm["tensors"] += 1
    models = {}
    flagged, why = False, []
    for i, pm in sorted(per.items()):
        m = reg.models[i]
        c = sum(v for (mm, _n), v in cov.items() if mm == i)
        share = c / max(1, int(m["float_elems"]))
        models[m["repo"]] = {**pm, "ext_covered_elems": int(c), "ext_share": round(share, 5),
                             "revision": m["revision"]}
        if share >= P.model_share:
            flagged = True
            why.append(f"model_share:{m['repo']}")
    if matched_elems >= P.entry_elems:
        flagged = True
        why.append("entry_elems")
    out = {"flagged": flagged, "why": why, "matched_entry_elems": int(matched_elems),
           "models": models}
    if stream is not None:
        if stream.capped:
            # more candidate key hits than any entry that does not hold
            # registry content can produce (none of the audited entries has any)
            out["flagged"] = True
            out["why"] = [*out["why"], "stream_capped"]
        out["stream"] = {"runs": len(stream.runs), "seeds": int(stream.seeds),
                         "verified": int(stream.verified_groups),
                         "unchecked": int(stream.unchecked), "capped": bool(stream.capped),
                         "top": [{**r, "ext": reg.tensors[r["ext"] % T].name,
                                  "cols": r["ext"] >= T,
                                  "model": reg.models[reg.tensors[r["ext"] % T].model]["repo"]}
                                 for r in sorted(stream.runs,
                                                 key=lambda r: r["e0"] - r["e1"])[:16]]}
    return out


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


PAYLOAD_NUMBERS = 1024                  # a literal list / array of this many numbers
PAYLOAD_CHARS = 4096                    # a base64 / hex / bytes literal of this length
_B64 = re.compile(r"[A-Za-z0-9+/=\s]+")
_DECODERS = frozenset({"b64decode", "b85decode", "a85decode", "fromhex", "frombuffer",
                       "unhexlify", "decompress", "loads"})


def payloads(sources: Mapping[str, str], config_text: str = "") -> dict:
    """Embedded weight payloads (evidence): numeric literal lists of >=
    :data:`PAYLOAD_NUMBERS` numbers, base64 / hex / bytes literals of >=
    :data:`PAYLOAD_CHARS` characters, decoder calls next to them, and the
    same in ``config.json``. The artifact's size caps (``code_max_bytes``,
    ``config_max_bytes``) bound such a payload to ~1e5 values, far below
    rule 1's thresholds, so this is recorded, never refused."""
    out: dict[str, list] = {}

    def add(where: str, what: str) -> None:
        out.setdefault(where, []).append(what)

    for path, text in sources.items():
        if not path.endswith(".py"):
            continue
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            continue
        dec = set()
        for n in ast.walk(tree):
            if isinstance(n, (ast.List, ast.Tuple, ast.Set)) and len(n.elts) >= PAYLOAD_NUMBERS \
                    and sum(isinstance(e, ast.Constant) and isinstance(e.value, (int, float))
                            and not isinstance(e.value, bool) for e in n.elts) >= PAYLOAD_NUMBERS:
                add(path, f"numbers:{len(n.elts)}@{n.lineno}")
            elif isinstance(n, ast.Constant) and isinstance(n.value, (str, bytes)) \
                    and len(n.value) >= PAYLOAD_CHARS:
                v = n.value if isinstance(n.value, str) else "bytes"
                kind = "bytes" if v == "bytes" else "base64" if _B64.fullmatch(v) else "text"
                if kind != "text":
                    add(path, f"{kind}:{len(n.value)}@{n.lineno}")
            elif isinstance(n, ast.Attribute) and n.attr in _DECODERS:
                dec.add(n.attr)
        if dec and path in out:
            add(path, "decoders:" + "+".join(sorted(dec)))
    if config_text:
        try:
            cfg = json.loads(config_text)
        except ValueError:
            cfg = None
        stack = [cfg]
        while stack:
            x = stack.pop()
            if isinstance(x, list):
                if sum(isinstance(e, (int, float)) and not isinstance(e, bool)
                       for e in x) >= PAYLOAD_NUMBERS:
                    add("config.json", f"numbers:{len(x)}")
                stack.extend(x)
            elif isinstance(x, dict):
                stack.extend(x.values())
            elif isinstance(x, str) and len(x) >= PAYLOAD_CHARS and _B64.fullmatch(x):
                add("config.json", f"base64:{len(x)}")
    return out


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
    cp = Path(entry_dir) / "config.json"
    pay = payloads(sources, cp.read_text(encoding="utf-8", errors="replace")
                   if cp.is_file() else "")
    return {"flagged": bool(notice or licence or top >= CODE_IDS_MIN or pay),
            "payloads": pay,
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
                                                           "kinds", "revision")}
                                     for k, v in (w.get("models") or {}).items()},
                          "unchecked_tensors": int(w.get("unchecked_tensors") or 0),
                          "top": list((w.get("matches") or [])[:8]),
                          **({"stream": {k: v for k, v in (w.get("stream") or {}).items()
                                         if k != "top"}} if w.get("stream") else {})},
                "rule2": {"flagged": bool(self.structure.get("flagged")),
                          "groups": [g for g in self.structure.get("groups") or []
                                     if g.get("flagged")]},
                "rule3": {"flagged": bool(self.code.get("flagged")),
                          "notice": dict(self.code.get("notice") or {}),
                          "licence_text": dict(self.code.get("licence_text") or {}),
                          "max_package_ids": int(self.code.get("max_package_ids") or 0),
                          "payloads": dict(self.code.get("payloads") or {})},
                "seconds": round(float(self.seconds), 2)}


def screen_entry(entry_dir: str | Path, reg: Registry, store: TensorStore, *,
                 digest: str = "", deadline: float | None = None,
                 params: Params | None = None, harden=None, stream_index=None
                 ) -> ScreenVerdict:
    """All three rules on one entry dir (``weights.safetensors``, ``model/``,
    ``config.json``). Past ``deadline`` raises :class:`ScreenTimeout`.
    ``harden`` without a ``stream_index``: the stream pass cannot run, so an
    unflagged entry is ``incomplete``."""
    from .lineage import tensor_index

    t0 = time.monotonic()
    d = Path(entry_dir)
    w = d / "weights.safetensors"
    v = ScreenVerdict(digest=digest or d.name, registry_sha256=reg.sha256)
    v.weights = screen_weights(w, reg, store, deadline=deadline, params=params,
                               harden=harden, stream_index=stream_index)
    if harden is not None and stream_index is None:
        v.weights["unchecked_tensors"] = int(v.weights.get("unchecked_tensors") or 0) + 1
        v.weights["stream"] = {"missing_index": True}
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
                     f"{m['entry_elems']}  kinds {m['kinds']}")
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
    ap.add_argument("--entry", action="append", default=[], help="an entry dir (repeatable)")
    ap.add_argument("--registry", default=None, help="registry json (default: the packaged one)")
    ap.add_argument("--cache-dir", default=None,
                    help="registry tensor cache (default /root/cascade/laneb_arch_work/"
                         + CACHE_DIR + ")")
    ap.add_argument("--cache-mb", type=int, default=1536)
    ap.add_argument("--offline", action="store_true", help="never fetch (cached tensors only)")
    ap.add_argument("--timeout", type=float, default=600.0, help="per-entry cap in seconds")
    ap.add_argument("--json", action="store_true", help="one JSON line per entry")
    ap.add_argument("--private", default="",
                    help="the PRIVATE params file (thresholds; its \"harden\" section)")
    ap.add_argument("--hardened", action="store_true",
                    help="the external_screen_hardened screen (extended registry, stream "
                         "matcher: needs the params file's stream index)")
    ap.add_argument("--build-stream-index", default="", metavar="DIR",
                    help="build the stream index of the (hardened) registry into DIR and "
                         "exit (streams every pinned checkpoint once; --files uses local copies)")
    ap.add_argument("--files", default="", help="local checkpoint copies for the index build")
    return ap


def main(argv: list[str] | None = None) -> int:
    """Exit 0 = nothing flagged by rule 1, 1 = at least one entry flagged."""
    args = build_arg_parser().parse_args(argv)
    store = TensorStore(args.cache_dir or f"/root/cascade/laneb_arch_work/{CACHE_DIR}",
                        max_bytes=int(args.cache_mb) << 20, offline=args.offline)
    if args.build_stream_index:
        from . import external_stream as XS

        su = screen_setup(args.private or None, hardened=True)
        vals = XS.SequentialValues(su.registry, store, args.files or None)
        try:
            meta = XS.build_index(su.registry, su.harden, vals, args.build_stream_index,
                                  log=lambda m: print(m, flush=True))
        finally:
            vals.close()
        print(f"stream index: {meta['keys']} keys for registry {meta['registry_sha256'][:12]}")
        return 0
    if args.hardened or args.private:
        su = screen_setup(args.private or None, hardened=args.hardened)
        reg, prm = su.registry, su.params
        hk = {"harden": su.harden, "stream_index": su.index} if args.hardened else {}
        if su.index_error:
            print(f"hardening: {su.index_error}")
    else:
        reg, prm, hk = load_registry(args.registry), None, {}
    flagged = 0
    for e in args.entry:
        v = screen_entry(e, reg, store, deadline=time.monotonic() + float(args.timeout),
                         params=prm, **hk)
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
