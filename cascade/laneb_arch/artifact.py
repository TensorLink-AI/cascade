"""Lane B Track A entry artifacts (box side; stdlib only, never imports the
miner's code, never torch).

An entry is a directory with an ``entry.json`` manifest naming every file by
sha256 and size. The FORMAT is a registry key so the artifact can grow
without touching the judge or the pod path: those only ever see
``(format, files)`` and dispatch on the format id. Today one format exists:

``laneb-arch/1`` (owner 2026-12-08, "miner code plug-ins"):

* ``model/`` — the miner's Python package (``.py`` files only, at most
  ``code_max_files`` files / ``code_max_bytes`` bytes, depth <= 2). Its
  ``model/__init__.py`` defines ``build_model(config: dict, pyramid) ->
  torch.nn.Module``; ``pyramid`` is the repo's ``cascade.trainer.
  pyramid_model`` module, whose MoE blocks the model must use
  (:mod:`.moe_rule`). The model's ``forward`` takes the lane D pyramid I/O
  contract ``(patches, mask=..., with_parameters=True)``.
* ``weights.safetensors`` — the only weights file; loaded with safetensors
  only (never ``torch.load`` / pickle). Its header is checked here, before
  any byte reaches a pod: bounded size, known float dtype (one dtype for
  every float tensor, ``weights_dtype``), no overlapping / out-of-range
  offsets, and the declared element count within the parameter cap.
* ``config.json`` — a JSON object handed to ``build_model`` (the miner's own
  schema; only its size and JSON-ness are checked: the allow-list of v1 was
  replaced by code plug-ins).

``laneb-arch/2`` (owner 2026-12-09, opt-in side information): exactly
``laneb-arch/1`` plus ``entry.json`` ``"side_inputs"``: a non-empty list of
channel ids from ``[lane_b_arch] side_inputs_allowed`` (:mod:`.side`). The
model's ``forward`` then also takes ``side={channel: tensor}`` — the OUTPUTS
of our pinned, trusted encoders (computed by the harness on the pod, never by
miner code; encoder weights are not the miner's and never count against the
parameter cap).

Both formats: miners submit TRAINED weights + their ``model/`` code + config;
nothing is ever trained by us.

``entry_digest`` = sha256 of the canonical ``entry.json``; ``code_hash`` =
sha256 over the ``model/`` files' (path, sha256). The verdict row records
both; promotion to lane D (owner review + merge + contract digest bump)
starts from ``code_hash``.

The static scan here is a FIRST FILTER only (it refuses obvious network /
process / pickle use so honest mistakes fail fast on the box). The security
boundary is the pod sandbox (:mod:`.sandbox`).
"""

from __future__ import annotations

import ast
import hashlib
import json
import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from .config import WEIGHT_DTYPES, ArchConfig

ENTRY_FILE = "entry.json"
WEIGHTS_FILE = "weights.safetensors"
CONFIG_FILE = "config.json"
MODEL_DIR = "model"
MODEL_INIT = "model/__init__.py"
ENTRY_MAX_BYTES = 65_536
SAFETENSORS_HEADER_MAX = 16 * 1024 * 1024
_DTYPE_BYTES = {"F64": 8, "F32": 4, "BF16": 2, "F16": 2, "I64": 8, "I32": 4, "I16": 2,
                "I8": 1, "U8": 1, "BOOL": 1}
_FLOAT = ("F64", "F32", "BF16", "F16")


class ArtifactRefused(ValueError):
    """The entry's bytes break the format: a miner fault, judged as such
    (the entry is closed, never paid). ``code`` is a short stable reason."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class FormatRules:
    format_id: str
    required: tuple[str, ...]
    check: Callable[[Path, dict, ArchConfig, int], dict]


@dataclass(frozen=True)
class Artifact:
    """A checked entry: what the job ledger, the pod request and the verdict
    row carry. ``files`` maps relative path -> (sha256, size)."""

    format_id: str
    entry_digest: str
    code_hash: str
    files: Mapping[str, tuple[str, int]]
    context: int
    weights_dtype: str
    declared_params: int
    side_inputs: tuple = ()
    extra: dict = field(default_factory=dict)


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hash(files: Mapping[str, tuple[str, int]]) -> str:
    """sha256 over the ``model/`` package's sorted ``path\\0sha256\\n``."""
    h = hashlib.sha256()
    for rel in sorted(k for k in files if k.startswith(MODEL_DIR + "/")):
        h.update(f"{rel}\0{files[rel][0]}\n".encode())
    return h.hexdigest()


def _safe_rel(rel: str) -> bool:
    p = PurePosixPath(rel)
    return (bool(rel) and not p.is_absolute() and ".." not in p.parts and "\\" not in rel
            and all(part and not part.startswith(".") for part in p.parts))


# ── safetensors header (no tensor bytes read) ───────────────────────────────


def safetensors_header(path: Path) -> tuple[dict, int]:
    """``(header without __metadata__, data section bytes)``; refuses a
    truncated / oversized / malformed header and any tensor whose offsets do
    not tile the data section exactly (no gaps, no overlap, no tail)."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ArtifactRefused("weights_malformed", "truncated header length")
        (n,) = struct.unpack("<Q", raw)
        if n <= 0 or n > SAFETENSORS_HEADER_MAX or 8 + n > size:
            raise ArtifactRefused("weights_malformed", f"header size {n} out of bounds")
        try:
            header = json.loads(f.read(n).decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as e:
            raise ArtifactRefused("weights_malformed", "unparseable header") from e
    if not isinstance(header, dict):
        raise ArtifactRefused("weights_malformed", "header is not an object")
    header.pop("__metadata__", None)
    data = size - 8 - n
    spans = []
    for name, t in header.items():
        if not isinstance(t, dict) or set(t) != {"dtype", "shape", "data_offsets"}:
            raise ArtifactRefused("weights_malformed", f"tensor {name!r} entry malformed")
        dt, shape, off = t["dtype"], t["shape"], t["data_offsets"]
        if dt not in _DTYPE_BYTES:
            raise ArtifactRefused("weights_dtype", f"tensor {name!r} dtype {dt!r}")
        if (not isinstance(shape, list) or any(isinstance(x, bool) or not isinstance(x, int)
                                               or x < 0 for x in shape)):
            raise ArtifactRefused("weights_malformed", f"tensor {name!r} shape {shape!r}")
        if (not isinstance(off, list) or len(off) != 2
                or any(isinstance(x, bool) or not isinstance(x, int) for x in off)
                or not 0 <= off[0] <= off[1] <= data):
            raise ArtifactRefused("weights_malformed", f"tensor {name!r} offsets {off!r}")
        numel = 1
        for x in shape:
            numel *= x
        if off[1] - off[0] != numel * _DTYPE_BYTES[dt]:
            raise ArtifactRefused("weights_malformed", f"tensor {name!r} byte length")
        spans.append((off[0], off[1]))
    spans.sort()
    pos = 0
    for a, b in spans:
        if a != pos:
            raise ArtifactRefused("weights_malformed", "tensor data overlaps or leaves a gap")
        pos = b
    if pos != data:
        raise ArtifactRefused("weights_malformed", "trailing bytes after the last tensor")
    return header, data


def header_numel(header: dict) -> int:
    total = 0
    for t in header.values():
        n = 1
        for x in t["shape"]:
            n *= int(x)
        total += n
    return total


def base_param_count(king_weights: Path) -> int:
    """The lane D base parameter count: the element count of the lane D
    king's ``weights.safetensors`` header (box-readable, torch-free). The
    cap is ``param_cap_factor`` times this."""
    header, _ = safetensors_header(Path(king_weights))
    return header_numel(header)


# ── static first filter (NOT the security boundary) ─────────────────────────
#
# Full dotted paths are checked (security audit 2026-12-08, item 5): every
# ``import a.b.c``, every ``from a.b import c`` as ``a.b`` AND ``a.b.c``, and
# every attribute chain ``x.y.z`` as written (``torch.utils.cpp_extension.
# load_inline``, ``torch.serialization.load``, ``torch.cuda.jiterator``).
# A path is refused when it, or any prefix of it, is in BLOCKED_PATHS, or
# when any component is in BLOCKED_PARTS. Clock modules are refused so a
# model cannot pace itself against the wall cap (incentive audit) — the
# real bound is the wall measured outside the sandbox on every batch.

BLOCKED_PATHS = frozenset({
    # network / processes / native code / dynamic loading / pickling
    "socket", "ssl", "http", "urllib", "urllib3", "requests", "httpx", "aiohttp", "ftplib",
    "smtplib", "telnetlib", "subprocess", "multiprocessing", "ctypes", "cffi", "pickle",
    "cPickle", "_pickle", "dill", "cloudpickle", "marshal", "shelve", "importlib", "imp",
    "zipimport", "pkgutil", "runpy", "pty", "signal", "resource", "mmap", "asyncio",
    "concurrent", "threading", "_thread", "sys", "os", "posix", "nt", "shutil", "pathlib",
    "io", "tempfile", "glob", "builtins", "__builtin__", "inspect", "gc", "code", "codeop",
    "types", "weakref", "atexit", "faulthandler", "tracemalloc", "sysconfig", "site",
    # clocks (incentive audit 2026-12-08)
    "time", "datetime", "timeit", "calendar", "sched", "zoneinfo",
    # torch escape hatches
    "torch.load", "torch.save", "torch.hub", "torch.utils", "torch.serialization",
    "torch.cuda.jiterator", "torch.ops", "torch.library", "torch._C", "torch.classes",
    "torch.jit", "torch.compile", "torch._dynamo", "torch._inductor", "torch.package",
    "torch.distributed", "torch.multiprocessing", "torch.backends", "torch.cuda.memory",
    "torch.cuda.Event", "torch.cuda.synchronize", "torch.cuda.nvtx", "torch.profiler",
    "torch.autograd.profiler", "torch.export", "torch.fx", "torch._export",
    "triton", "numba", "cupy", "safetensors", "numpy.load", "numpy.save", "np.load",
    "np.save", "numpy.ctypeslib", "np.ctypeslib", "numpy.f2py",
})
BLOCKED_PARTS = frozenset({
    "cpp_extension", "load_inline", "jiterator", "serialization", "system", "popen",
    "spawn", "fork", "exec", "eval", "compile", "__import__", "__subclasses__",
    "__globals__", "__code__", "__builtins__", "__dict__", "__class__", "__bases__",
    "__mro__", "__getattribute__", "__reduce__", "__reduce_ex__", "__setstate__",
    "_C", "load_library", "perf_counter", "monotonic", "process_time", "thread_time",
    "clock_gettime", "Event", "elapsed_time", "synchronize",
})
BLOCKED_CALLS = frozenset({"eval", "exec", "compile", "__import__", "open", "globals",
                           "locals", "vars", "getattr", "setattr", "delattr", "breakpoint",
                           "input", "memoryview"})


PYRAMID_MODULE = "cascade.trainer.pyramid_model"


def _dotted(node) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def path_blocked(path: str) -> bool:
    bits = path.split(".")
    if any(b in BLOCKED_PARTS for b in bits):
        return True
    return any(".".join(bits[:i]) in BLOCKED_PATHS for i in range(1, len(bits) + 1))


def static_problems(source: str, rel: str) -> list[str]:
    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError as e:
        return [f"{rel}: syntax error line {e.lineno}"]
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if path_blocked(a.name) or (a.name.split(".")[0] == "cascade"
                                            and a.name != PYRAMID_MODULE):
                    out.append(f"{rel}:{node.lineno}: import {a.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level == 0:
                for a in node.names:
                    full = f"{mod}.{a.name}" if mod else a.name
                    if path_blocked(mod) or path_blocked(full) or a.name == "*":
                        out.append(f"{rel}:{node.lineno}: from {mod} import {a.name}")
                if mod.split(".")[0] == "cascade" and mod != PYRAMID_MODULE:
                    out.append(f"{rel}:{node.lineno}: from {mod} (only {PYRAMID_MODULE} of "
                               "cascade is importable)")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in BLOCKED_CALLS:
            out.append(f"{rel}:{node.lineno}: call {node.func.id}()")
        elif isinstance(node, ast.Attribute):
            path = _dotted(node)
            if (path is not None and path_blocked(path)) or node.attr in BLOCKED_PARTS:
                out.append(f"{rel}:{node.lineno}: attribute {path or node.attr}")
        elif isinstance(node, ast.Name) and node.id in ("__builtins__", "__loader__",
                                                        "__spec__", "__import__"):
            out.append(f"{rel}:{node.lineno}: name {node.id}")
    return sorted(set(out))


# ── laneb-arch/1 ────────────────────────────────────────────────────────────


def _check_arch_v1(root: Path, manifest: dict, cfg: ArchConfig, param_cap: int) -> dict:
    files = manifest["files"]
    code = sorted(k for k in files if k.startswith(MODEL_DIR + "/"))
    other = sorted(set(files) - set(code) - {WEIGHTS_FILE, CONFIG_FILE})
    if other:
        raise ArtifactRefused("unexpected_file", f"{other[:5]}")
    if MODEL_INIT not in files:
        raise ArtifactRefused("missing_file", MODEL_INIT)
    if len(code) > cfg.code_max_files:
        raise ArtifactRefused("code_too_large", f"{len(code)} files > {cfg.code_max_files}")
    total = 0
    for rel in code:
        p = PurePosixPath(rel)
        if p.suffix != ".py" or len(p.parts) > 3:
            raise ArtifactRefused("unexpected_file", f"{rel} (model/ holds .py files, depth <= 2)")
        size = files[rel][1]
        if size > cfg.code_file_max_bytes:
            raise ArtifactRefused("code_too_large", f"{rel} is {size} bytes")
        total += size
    if total > cfg.code_max_bytes:
        raise ArtifactRefused("code_too_large", f"model/ is {total} bytes > {cfg.code_max_bytes}")
    problems = []
    for rel in code:
        problems += static_problems((root / rel).read_text(encoding="utf-8"), rel)
    if problems:
        raise ArtifactRefused("static_guard", "; ".join(problems[:8]))
    init_src = (root / MODEL_INIT).read_text(encoding="utf-8")
    init_tree = ast.parse(init_src)
    if not any(isinstance(n, ast.FunctionDef) and n.name == "build_model" for n in init_tree.body):
        raise ArtifactRefused("no_build_model", f"{MODEL_INIT} defines no build_model()")
    if files[CONFIG_FILE][1] > cfg.config_max_bytes:
        raise ArtifactRefused("config_too_large", f"{files[CONFIG_FILE][1]} bytes")
    try:
        conf = json.loads((root / CONFIG_FILE).read_text(encoding="utf-8"),
                          parse_constant=_no_constant)
    except (UnicodeDecodeError, ValueError) as e:
        raise ArtifactRefused("config_malformed", str(e)[:200]) from e
    if not isinstance(conf, dict):
        raise ArtifactRefused("config_malformed", "config.json is not an object")
    dtype = manifest.get("weights_dtype")
    if dtype not in WEIGHT_DTYPES:
        raise ArtifactRefused("weights_dtype", f"weights_dtype {dtype!r} not in {WEIGHT_DTYPES}")
    header, data_bytes = safetensors_header(root / WEIGHTS_FILE)
    if not header:
        raise ArtifactRefused("weights_malformed", "no tensors")
    # every tensor is a float of the ONE declared dtype (audit item 3: no
    # integer / bool tensors smuggling state past the element cap)
    bad = sorted(n for n, t in header.items() if t["dtype"] != dtype)
    if bad:
        raise ArtifactRefused("weights_dtype", f"{bad[:3]} not {dtype}")
    numel = header_numel(header)
    if numel > param_cap:
        raise ArtifactRefused("param_cap", f"{numel} stored elements > cap {param_cap}")
    max_data = param_cap * _DTYPE_BYTES[dtype]
    if data_bytes > max_data:
        raise ArtifactRefused("weights_too_large", f"{data_bytes} tensor bytes > {max_data}")
    if files[WEIGHTS_FILE][1] > max_data + SAFETENSORS_HEADER_MAX + 8:
        raise ArtifactRefused("weights_too_large", f"{files[WEIGHTS_FILE][1]} bytes")
    return {"declared_params": numel, "weights_dtype": dtype}


def _check_arch_v2(root: Path, manifest: dict, cfg: ArchConfig, param_cap: int) -> dict:
    info = _check_arch_v1(root, manifest, cfg, param_cap)
    side = manifest.get("side_inputs")
    if (not isinstance(side, list) or not side or any(not isinstance(x, str) for x in side)
            or len(set(side)) != len(side)):
        raise ArtifactRefused("side_inputs", "laneb-arch/2 needs a non-empty list of distinct "
                                             "channel ids in side_inputs")
    bad = sorted(set(side) - set(cfg.side_inputs_allowed))
    if bad:
        raise ArtifactRefused("side_inputs", f"{bad} not in side_inputs_allowed "
                                             f"{list(cfg.side_inputs_allowed)}")
    return {**info, "side_inputs": tuple(sorted(side))}


def _no_constant(name):
    raise ValueError(f"non-finite constant {name}")


FORMATS: dict[str, FormatRules] = {
    "laneb-arch/1": FormatRules("laneb-arch/1", (MODEL_INIT, WEIGHTS_FILE, CONFIG_FILE),
                                _check_arch_v1),
    "laneb-arch/2": FormatRules("laneb-arch/2", (MODEL_INIT, WEIGHTS_FILE, CONFIG_FILE),
                                _check_arch_v2),
}


# Box-side cache markers older releases wrote INSIDE a cached entry dir
# (#1163's ``.laneb_last_used`` LRU marker, the retro copy's
# ``.laneb_intact``; incident 2027-01-01: 15 entries refused files_mismatch).
# The markers now live beside the entry dirs (:mod:`.dispatch`); a legacy one
# left in a dir is not the entry's file and never refuses it.
BOX_MARKERS = frozenset({".laneb_last_used", ".laneb_intact"})


def check_entry(root: str | Path, cfg: ArchConfig, *, param_cap: int,
                contexts: tuple[int, ...]) -> Artifact:
    """Check the entry directory ``root`` (box side) and return its
    :class:`Artifact`, or raise :class:`ArtifactRefused`. Every file on disk
    must be listed with its exact sha256 and size; nothing else may exist."""
    root = Path(root)
    mpath = root / ENTRY_FILE
    if not mpath.is_file() or mpath.is_symlink():
        raise ArtifactRefused("missing_file", ENTRY_FILE)
    if mpath.stat().st_size > ENTRY_MAX_BYTES:
        raise ArtifactRefused("entry_malformed", "entry.json too large")
    try:
        manifest = json.loads(mpath.read_text(encoding="utf-8"), parse_constant=_no_constant)
    except (UnicodeDecodeError, ValueError) as e:
        raise ArtifactRefused("entry_malformed", str(e)[:200]) from e
    if not isinstance(manifest, dict):
        raise ArtifactRefused("entry_malformed", "not an object")
    fmt = manifest.get("format")
    rules = FORMATS.get(fmt) if isinstance(fmt, str) else None
    if rules is None:
        raise ArtifactRefused("unknown_format", repr(fmt))
    ctx = manifest.get("context")
    if isinstance(ctx, bool) or not isinstance(ctx, int) or ctx not in tuple(contexts):
        raise ArtifactRefused("context_not_armed", f"{ctx!r} not in {list(contexts)}")
    raw_files = manifest.get("files")
    if not isinstance(raw_files, dict) or not raw_files:
        raise ArtifactRefused("entry_malformed", "files must be a non-empty object")
    files: dict[str, tuple[str, int]] = {}
    for rel, rec in raw_files.items():
        if not isinstance(rel, str) or not _safe_rel(rel):
            raise ArtifactRefused("entry_malformed", f"unsafe path {rel!r}")
        if (not isinstance(rec, dict) or not isinstance(rec.get("sha256"), str)
                or len(rec["sha256"]) != 64 or isinstance(rec.get("bytes"), bool)
                or not isinstance(rec.get("bytes"), int)):
            raise ArtifactRefused("entry_malformed", f"{rel}: needs sha256 + bytes")
        files[rel] = (rec["sha256"], int(rec["bytes"]))
    on_disk = set()
    for p in root.rglob("*"):
        rel = p.relative_to(root).as_posix()
        if p.is_symlink():
            raise ArtifactRefused("unexpected_file", f"symlink {rel}")
        if p.is_file() and rel != ENTRY_FILE:
            on_disk.add(rel)
    # incident 2027-01-01 (#1163): a box-side cache marker the validator
    # itself wrote INTO the entry dir is never the entry's file (ignored
    # only at the top level and only when entry.json does not list it)
    on_disk -= BOX_MARKERS - set(files)
    if on_disk != set(files):
        raise ArtifactRefused("files_mismatch",
                              f"unlisted {sorted(on_disk - set(files))[:3]} "
                              f"missing {sorted(set(files) - on_disk)[:3]}")
    for req in rules.required:
        if req not in files:
            raise ArtifactRefused("missing_file", req)
    for rel, (sha, size) in files.items():
        p = root / rel
        if p.stat().st_size != size or sha256_file(p) != sha:
            raise ArtifactRefused("files_mismatch", f"{rel}: sha256/size differ from entry.json")
    info = rules.check(root, {**manifest, "files": files}, cfg, int(param_cap))
    return Artifact(format_id=fmt, entry_digest=hashlib.sha256(canonical(manifest)).hexdigest(),
                    code_hash=code_hash(files), files=dict(files), context=int(ctx),
                    weights_dtype=str(info["weights_dtype"]),
                    declared_params=int(info["declared_params"]),
                    side_inputs=tuple(info.get("side_inputs", ())))


def tree_fingerprint(root: str | Path) -> tuple:
    """Every path under ``root`` (and ``root`` itself) with its kind, size,
    mtime, ctime and inode: what :class:`CheckCache` keys on. Any write,
    rename, replace, add or delete under ``root`` changes it (ctime and the
    inode cannot be set back from user space)."""
    root = Path(root)
    out = []
    for p in sorted([root, *root.rglob("*")]):
        st = p.lstat()
        kind = "l" if p.is_symlink() else ("d" if p.is_dir() else "f")
        out.append((p.relative_to(root).as_posix(), kind, int(st.st_size),
                    int(st.st_mtime_ns), int(st.st_ctime_ns), int(st.st_ino)))
    return tuple(out)


class CheckCache:
    """One boundary's :func:`check_entry` results (owner 2026-12-31: lane B
    entries average ~0.5 GB, so hashing each at plan time AND in ``run_job``
    doubled the box's disk reads). Keyed by the entry digest, its resolved
    path, :func:`tree_fingerprint` and the check's inputs (``cfg``,
    ``param_cap``, ``contexts``): a hit returns the recorded result (the
    :class:`Artifact`, or the same :class:`ArtifactRefused`); any change to
    the files since (a size, mtime, ctime or inode, a file added or removed)
    misses, so the entry is re-hashed and re-checked. Thread-safe (parallel
    jobs share it); only the stat walk runs on a hit."""

    def __init__(self) -> None:
        import threading

        self._lock = threading.Lock()
        self._got: dict = {}
        self.hashed = 0                   # full checks run (tests / logs)

    def _key(self, root: Path, digest: str, cfg, param_cap: int, contexts) -> tuple:
        return (str(digest), str(Path(root).resolve()), tree_fingerprint(root),
                hashlib.sha256(repr(cfg).encode()).hexdigest(), int(param_cap),
                tuple(int(c) for c in contexts))

    def check(self, root: str | Path, cfg, *, param_cap: int, contexts: tuple[int, ...],
              digest: str = "") -> Artifact:
        root = Path(root)
        try:
            key = self._key(root, digest, cfg, param_cap, contexts)
        except OSError:
            key = None                    # unstattable: check_entry says why
        if key is not None:
            with self._lock:
                hit = self._got.get(key)
            if hit is not None:
                if isinstance(hit, Artifact):
                    return hit
                raise ArtifactRefused(*hit)
        with self._lock:
            self.hashed += 1
        try:
            art = check_entry(root, cfg, param_cap=param_cap, contexts=contexts)
        except ArtifactRefused as e:
            if key is not None:
                with self._lock:
                    self._got[key] = (e.code, e.detail)
            raise
        if key is not None:
            with self._lock:
                self._got[key] = art
        return art


def write_entry_manifest(root: str | Path, *, context: int, weights_dtype: str,
                         fmt: str = "laneb-arch/1", side_inputs=None) -> dict:
    """Miner/test helper: write ``entry.json`` listing every file under
    ``root``. Returns the manifest."""
    root = Path(root)
    files = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and rel != ENTRY_FILE:
            files[rel] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    manifest = {"format": fmt, "context": int(context), "weights_dtype": weights_dtype,
                "files": files}
    if side_inputs is not None:
        manifest["side_inputs"] = list(side_inputs)
    (root / ENTRY_FILE).write_bytes(canonical(manifest))
    return manifest
