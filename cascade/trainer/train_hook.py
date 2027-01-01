"""MarketCast recipe train hooks (DEC-CA-0069) — the TRUSTED parent side.

A MarketCast recipe tree may ship a root ``train.py`` (the file itself is
the opt-in) defining any of the hooks of
:class:`cascade.trainer.marketcast_leg.TrainHooks` (``param_groups``,
``optimizer``, ``mask``, ``forward``, ``loss``, ``on_step``, ``on_end``). Missing hooks
keep the built-in behaviour; a tree without ``train.py`` trains in-process,
byte-identically to before.

Split (DEC-CA-0069 "Where the code runs"):

* **The trusted parent** (``cascade-train-worker --role mkt_finetune``,
  :func:`run_hook_leg`): verifies the pinned base (and a warm-start init)
  without loading it, builds + clips the embargoed training snapshot,
  streams generator series from the existing generator sandbox (relayed over
  a pipe), and — after the child exits — verifies the child's
  ``model.safetensors`` (the base's exact tensor names / shapes, float32,
  finite; read as a safetensors header + raw bytes, never unpickled) and
  writes the checkpoint and ``marketcast_meta.json`` itself. The parent never
  imports ``train.py``.
* **The sealed child** (:mod:`cascade.trainer.mkt_child`) runs the WHOLE
  optimisation loop with the miner's hooks in-process with the model on the
  GPU. :func:`launch_child` starts it in fresh network / mount / pid / ipc /
  uts namespaces (the network namespace has no route; refused without one),
  chrooted onto read-only binds of the system libraries, the Python install
  and cascade, the GPU device nodes, a private job dir (base weights, recipe
  tree) and the clipped snapshot, plus ONE writable output dir; as
  ``nobody`` with ``no_new_privs``; the sandbox's GPU env allowlist
  (:func:`cascade.trainer.sandbox._child_env`); rlimits (CPU, file size,
  processes, open files, no cores; no address-space cap — the ``stream_gpu``
  profile) inside a systemd memory scope where the host has one
  (:func:`cascade.trainer.sandbox.wrap_memory_scope`); the leg's wall.
  Only ``model.safetensors`` (float32) and a size-capped ``summary.json`` /
  ``error.json`` cross back.

Fault split: anything before the child reports ``READY`` (namespaces, the
GPU, loading the base / snapshot — no miner code has been imported yet) is
OURS (:class:`TrainHookInfraError`, ``sandbox_isolation_unavailable``, the
worker's rc 1, requeued). After ``READY`` — an import error, a hook
exception, a timeout, a bad exported structure, non-finite weights — it is
the MINER's (:class:`TrainHookMinerError`, rc 3) with a clear reason.

Gate: the trainer accepts a tree with ``train.py`` only with
``CASCADE_MKT_TRAIN_HOOK=1`` in its own environment
(:func:`train_hook_enabled`, default off — not a chain.toml key, so frozen
satellites never see it); off, such a tree is REFUSED (never trained with
``train.py`` silently ignored). The pod runs hooks only when the
trainer-built leg JSON carries ``train_hook_sha256`` (the bytes it scanned).
"""

from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import logging
import os
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..shared.marketcast_recipe import TRAIN_HOOK_FILE, train_py_problem
from ..shared.sandbox_policy import require_train_hook_sandbox
from .marketcast_leg import MktLegError

log = logging.getLogger("cascade.trainer.train_hook")

TRAIN_HOOK_ENV = "CASCADE_MKT_TRAIN_HOOK"
TRAIN_HOOK_DEFAULT = False
ISOLATION_MARKER = "sandbox_isolation_unavailable"
EMBARGO_MARKER = "train_hook_embargo_breach"
HOOK_DIGEST_VERSION = "cascade-mkt-train-hook-2"

# imports refused in train.py on top of [static_guard] blocked — defense in
# depth only (the child has no network and no files anyway)
HOOK_BLOCKED_EXTRA = ("socket", "ssl", "ctypes", "cffi", "subprocess", "multiprocessing",
                      "urllib", "urllib3", "http", "requests", "httpx", "aiohttp", "ftplib",
                      "smtplib", "telnetlib", "pty", "fcntl", "mmap", "signal", "resource")
MAX_HOOK_TREE_BYTES = 64 * 1024 * 1024
MAX_HOOK_TREE_FILES = 2048
NOBODY = 65534
STDERR_KEEP_BYTES = 64 * 1024
SUMMARY_MAX_BYTES = 64 * 1024
READY = "READY"
CHILD_MINER_RC = 3
FRAME_MAGIC = b"CTS1"
FRAME_MAX_POINTS = 64 * 1024 * 1024

_SYSTEM_RO = ("/usr", "/lib", "/lib64", "/lib32", "/bin", "/sbin", "/etc/ld.so.cache",
              "/etc/alternatives")
_GPU_RO = ("/sys",)
_BASE_DEVS = ("/dev/null", "/dev/zero", "/dev/random", "/dev/urandom")


class TrainHookInfraError(RuntimeError):
    """OUR side (the worker exits 1; requeued, never the miner's fault):
    the host cannot isolate the child, the child failed before any miner
    code was imported, or the trusted pipeline broke the embargo / the
    scanned bytes."""


class TrainHookMinerError(MktLegError):
    """The MINER's ``train.py`` failed (import error, a hook raised, a
    timeout, a bad exported structure, non-finite weights): rc 3."""


# ── the gate + static checks ─────────────────────────────────────────────────


def train_hook_enabled(environ=None) -> bool:
    """The trainer's LOCAL gate (default off): ``CASCADE_MKT_TRAIN_HOOK=1``
    in the orchestrator's environment. Deliberately not a chain.toml /
    overlay key: frozen satellites never see it."""
    env = os.environ if environ is None else environ
    v = str(env.get(TRAIN_HOOK_ENV, "") or "").strip().lower()
    if not v:
        return TRAIN_HOOK_DEFAULT
    return v in ("1", "true", "yes", "on")


def hook_file(tree) -> Path:
    return Path(tree) / TRAIN_HOOK_FILE


def ships_train_hook(tree) -> bool:
    """Whether the tree ships a root ``train.py`` (a symlink counts: it is
    refused, never ignored)."""
    p = hook_file(tree)
    return p.is_file() or p.is_symlink()


def hook_sha256(tree) -> str:
    return hashlib.sha256(hook_file(tree).read_bytes()).hexdigest()


def _tree_files(tree: Path) -> list[Path]:
    out = []
    for p in sorted(Path(tree).rglob("*")):
        if p.is_symlink():
            raise TrainHookMinerError(f"the recipe tree carries a symlink: "
                                      f"{p.relative_to(tree).as_posix()}")
        if p.is_file():
            out.append(p)
    return out


def static_problem(tree, blocked: tuple[str, ...] = ()) -> str:
    """Why the tree's ``train.py`` is refused ("" = fine), statically
    (parsed, never executed): a regular file, :func:`~cascade.shared.
    marketcast_recipe.train_py_problem` (size, UTF-8, parses, defines a
    hook), no symlink anywhere, the tree size caps, no blocked import in
    ``train.py`` (``[static_guard] blocked`` ∪ :data:`HOOK_BLOCKED_EXTRA`) or
    in any other ``.py`` (``[static_guard] blocked``). Defense in depth only
    — the sealed child is the guard."""
    from ..interface.static_guard import scan_source

    tree = Path(tree)
    p = hook_file(tree)
    if p.is_symlink() or not p.is_file():
        return f"{TRAIN_HOOK_FILE} must be a regular file at the root of the recipe tree"
    why = train_py_problem(p.read_bytes())
    if why:
        return why
    try:
        files = _tree_files(tree)
    except TrainHookMinerError as e:
        return str(e)
    if len(files) > MAX_HOOK_TREE_FILES:
        return f"the recipe tree has {len(files)} files > {MAX_HOOK_TREE_FILES}"
    if sum(f.stat().st_size for f in files) > MAX_HOOK_TREE_BYTES:
        return f"the recipe tree is larger than {MAX_HOOK_TREE_BYTES} bytes"
    base = tuple(blocked or ())
    extra = tuple(dict.fromkeys((*base, *HOOK_BLOCKED_EXTRA)))
    for f in files:
        if f.suffix != ".py":
            continue
        rel = f.relative_to(tree).as_posix()
        res = scan_source(f.read_bytes(), extra if rel == TRAIN_HOOK_FILE else base)
        if not res.ok:
            return f"{rel}: blocked import {res.blocked_module} ({res.reason})"
    return ""


# ── embargo + digests (trusted side; also re-run inside the child) ──────────


def assert_times_before(t_end, cutoff: float) -> None:
    """Every real sample's target end (unix; NaN = synthetic) at or before
    ``cutoff``. A breach is OUR pipeline's (:class:`TrainHookInfraError`)."""
    t = np.asarray(t_end, dtype=np.float64).reshape(-1)
    real = t[np.isfinite(t)]
    if real.size and float(real.max()) > float(cutoff):
        raise TrainHookInfraError(
            f"{EMBARGO_MARKER}: a training sample ends at {float(real.max()):.0f} > the "
            f"embargo cutoff {float(cutoff):.0f} (refusing to show it to the hooks)")


def _snapshot_banks(snap):
    from ..pool.marketcast import native_dir

    m = snap.meta
    yield "bars", int(m["t0"]), 1
    c = m.get("coarse")
    if c:
        yield "coarse", int(c["t0"]), int(c.get("bar_minutes", 60))
    for iv, rec in sorted((m.get("native") or {}).items()):
        yield native_dir(iv), int(rec["t0"]), int(rec["bar_minutes"])


def assert_snapshot_clipped(snap, cutoff: float) -> None:
    """The training snapshot holds no live value (a finite number) in a bar
    that ends after ``cutoff``, and its declared end is at or before it.
    Checked by the parent before the child starts (and again by the child);
    a breach is OURS."""
    if int(snap.meta.get("end", 0)) > float(cutoff):
        raise TrainHookInfraError(f"{EMBARGO_MARKER}: training snapshot ends at "
                                  f"{snap.meta.get('end')} > cutoff {float(cutoff):.0f}")
    for cls in sorted(snap.meta.get("assets") or {}):
        for a in snap.assets(cls):
            for bank, t0, bm in _snapshot_banks(snap):
                for field, arr in snap.bars(cls, a, bank=bank).items():
                    x = np.asarray(arr, dtype=np.float64).reshape(-1)
                    live = np.flatnonzero(np.isfinite(x))
                    if live.size and t0 + 60 * bm * (int(live[-1]) + 1) > float(cutoff):
                        raise TrainHookInfraError(
                            f"{EMBARGO_MARKER}: {bank}/{cls}/{a}/{field} has a value after "
                            f"the cutoff {float(cutoff):.0f}")


def hook_data_digest(snapshot_digest: str, cutoff: float, hook_sha: str,
                     input_digest: str) -> str:
    """The ``data_digest`` of a hook leg: the clipped snapshot, the
    cutoff, the exact ``train.py`` and every batch the hooks were shown."""
    body = json.dumps({"v": HOOK_DIGEST_VERSION, "snapshot": str(snapshot_digest),
                       "cutoff": int(cutoff), "train_py": str(hook_sha),
                       "inputs": str(input_digest)}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


def hooked_recipe_digest(recipe_digest: str, hook_sha: str) -> str:
    """A hook leg's ``recipe_digest``: the recipe's AND ``train.py``'s."""
    body = json.dumps({"v": HOOK_DIGEST_VERSION, "recipe": str(recipe_digest),
                       "train_py": str(hook_sha)}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


# ── generator relay (parent → child pipe; raw float64, never pickle) ─────────


def encode_series(arr) -> bytes:
    a = np.ascontiguousarray(np.asarray(arr, dtype="<f8"))
    if a.ndim not in (1, 2) or a.size > FRAME_MAX_POINTS:
        raise ValueError(f"relay: series shape {a.shape} out of bounds")
    return FRAME_MAGIC + struct.pack("<I", a.ndim) + struct.pack(f"<{a.ndim}Q", *a.shape) + \
        a.tobytes()


def decode_series(read_exact):
    """One series from ``read_exact(n)`` (raises ``EOFError`` at a clean end)."""
    head = read_exact(8)
    if head[:4] != FRAME_MAGIC:
        raise ValueError("relay: bad frame magic")
    nd = struct.unpack("<I", head[4:])[0]
    if nd not in (1, 2):
        raise ValueError("relay: bad frame rank")
    shape = struct.unpack(f"<{nd}Q", read_exact(8 * nd))
    n = int(np.prod(shape))
    if n > FRAME_MAX_POINTS:
        raise ValueError("relay: frame too large")
    return np.frombuffer(read_exact(8 * n), dtype="<f8").reshape(shape).astype(np.float64)


def _relay(series, fd: int, stop: threading.Event) -> None:
    """Thread: write generator series to the child's relay pipe until the
    generator ends, the child stops reading or ``stop`` is set."""
    try:
        with os.fdopen(fd, "wb", buffering=0) as out:
            for arr in series:
                if stop.is_set():
                    break
                out.write(encode_series(arr))
    except (BrokenPipeError, OSError, ValueError, StopIteration):
        pass
    except Exception as e:  # noqa: BLE001 — the generator's own failure
        log.warning("train hook relay: the generator stream ended: %s", type(e).__name__)


# ── the sandbox ──────────────────────────────────────────────────────────────


UNSHARE_ARGS = ("--net", "--mount", "--pid", "--ipc", "--uts", "--fork", "--kill-child")


def _unshare_bin() -> str:
    return shutil.which("unshare") or ""


def isolation_problem(*, euid=None, unshare=None, probe=None) -> str:
    """Why this host cannot run the sealed child ("" = it can): Linux, root
    (to create the namespaces and drop to ``nobody``), ``unshare``, and a
    live probe of exactly the namespaces the child uses."""
    if os.name != "posix" or not sys.platform.startswith("linux"):
        return "not a Linux host"
    if (os.geteuid() if euid is None else int(euid)) != 0:
        return "the worker is not root (cannot create the namespaces and drop to nobody)"
    ub = _unshare_bin() if unshare is None else unshare
    if not ub:
        return "no unshare binary"
    if probe is None:
        def probe(argv):
            try:
                return subprocess.run(argv, capture_output=True, timeout=10).returncode == 0
            except Exception:  # noqa: BLE001 — any failure: no namespaces
                return False
    if not probe([ub, *UNSHARE_ARGS, "--", "true"]):
        return "network / mount / pid namespaces unavailable"
    return ""


@dataclass(frozen=True)
class ChildLimits:
    """Caps on the sealed child (the ``stream_gpu`` profile: no
    address-space cap — torch over-reserves virtual memory; resident memory
    is bounded by the systemd scope where the host has one)."""
    cpu_seconds: int = 3600
    fsize_mb: int = 4096           # model.safetensors (~110 MB) + /tmp files
    nproc: int = 4096              # threads count (uid nobody)
    nofile: int = 4096
    tmp_mb: int = 4096             # the writable tmpfs /tmp (HOME)
    mem_mb: int = 0                # RLIMIT_AS (0 = none: the GPU profile)
    scope_mb: int = 32768          # systemd MemoryMax/2 (wrap_memory_scope doubles it)
    boot_seconds: float = 900.0    # namespaces + chroot + CUDA + base + snapshot
    wall_seconds: float = 0.0      # after READY (the leg's wall + export grace)

    @classmethod
    def for_leg(cls, max_seconds: float, **kw) -> ChildLimits:
        w = max(60.0, float(max_seconds))
        ncpu = max(1, os.cpu_count() or 1)
        kw.setdefault("scope_mb", _host_scope_mb())
        return cls(cpu_seconds=int(ncpu * (w + 1800)), wall_seconds=w + 1800.0, **kw)


def _host_scope_mb() -> int:
    """40 % of the host's RAM (MiB): :func:`~cascade.trainer.sandbox.
    wrap_memory_scope` doubles it, so the child's scope is ~80 % of RAM — a
    balloon dies in ITS scope rather than taking the worker. 32 GiB when
    unknown."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return max(1024, int(line.split()[1]) // 1024 * 4 // 10)
    except (OSError, ValueError, IndexError):
        pass
    return 32768


def _python_binds() -> list[tuple[str, str]]:
    out = []
    for p in {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix,
              str(Path(sys.executable).parent.parent)}:
        if p:
            out.append((os.path.realpath(p), p))
            out.append((os.path.realpath(p), os.path.realpath(p)))
    return out


def cascade_root() -> str:
    """The directory holding the ``cascade`` package (the child's sys.path entry)."""
    return str(Path(__file__).resolve().parents[2])


def cascade_package_dir() -> str:
    """The ``cascade`` package directory itself: the only code the child gets
    bound (read-only, at the same path). Never :func:`cascade_root`: on a pod
    that is the image workdir (``/root/cascade``), which also holds the
    parent's work dir (``_train_work``) — binding it shows the parent's files
    inside the sandbox and the boot's canary check refuses (2026-12-13, the
    first live hook leg)."""
    return str(Path(__file__).resolve().parents[1])


def _dedupe_binds(binds) -> list[tuple[str, str]]:
    keep: list[tuple[str, str]] = []
    for src, dst in sorted(set(binds), key=lambda b: (len(b[1]), b[1])):
        if any(dst == d or dst.startswith(d.rstrip("/") + "/") for _s, d in keep):
            continue
        keep.append((src, dst))
    return keep


def default_canaries(work) -> list[str]:
    home = os.path.expanduser("~")
    return sorted({str(Path(work).resolve()), "/root/.ssh", os.path.join(home, ".ssh"),
                   "/etc/shadow", "/etc/cascade-ops.env", "/home", "/var/lib",
                   "/run/secrets"})


def child_env(*, gpu: bool) -> dict[str, str]:
    """The child's whole environment: the generator sandbox's allowlist
    (:func:`cascade.trainer.sandbox._child_env`; its GPU keys in the GPU
    profile), HOME / TMPDIR on the private tmpfs, nothing else inherited."""
    from .sandbox import _child_env

    env = _child_env(gpu=gpu)
    env.pop("PYTHONPATH", None)
    env.update({"HOME": "/tmp", "TMPDIR": "/tmp", "PYTHONDONTWRITEBYTECODE": "1",
                "PATH": env.get("PATH") or "/usr/local/bin:/usr/bin:/bin"})
    return env


def gpu_devices() -> list[str]:
    return sorted(p for p in glob.glob("/dev/nvidia*") if not os.path.isdir(p))


def child_spec(*, root: Path, job: Path, snap: Path, out: Path, limits: ChildLimits,
               env: dict, exec_argv: list[str], gpu: bool, status_fd: int,
               canaries: list[str]) -> dict:
    """The boot spec (:mod:`cascade.trainer.train_hook_boot`) — pure.

    ``job`` / ``snap`` / ``out`` are bound by ABSOLUTE path: the boot runs
    with its cwd in the private stage dir, so a relative source (the worker's
    default ``--work-root ./_train_work``; ``tempfile.mkdtemp`` keeps it
    relative on 3.11) resolved nowhere, the bind was skipped and the boot
    refused "/job/job.json is not visible" (2026-12-13 06:57, first live hook
    leg past the data fetch). They are also ``required``: a missing one is a
    boot failure, never a silently skipped bind."""
    job, snap, out = (Path(os.path.abspath(str(p))) for p in (job, snap, out))
    pkg = cascade_package_dir()
    ro = [(p, p) for p in _SYSTEM_RO] + _python_binds() + [(pkg, pkg)]
    if gpu:
        ro += [(p, p) for p in _GPU_RO]
    binds = [[s, d, True] for s, d in _dedupe_binds(ro)]
    binds += [[str(job), "/job", True], [str(snap), "/snap", True], [str(out), "/out", False]]
    return {"root": str(root), "binds": binds,
            "devices": list(_BASE_DEVS) + (gpu_devices() if gpu else []),
            "uid": NOBODY, "gid": NOBODY, "status_fd": int(status_fd),
            "python": sys.executable, "env_keys": sorted(env), "exec_argv": list(exec_argv),
            "limits": {"mem_mb": int(limits.mem_mb), "cpu_seconds": int(limits.cpu_seconds),
                       "fsize_mb": int(limits.fsize_mb), "nproc": int(limits.nproc),
                       "nofile": int(limits.nofile)},
            "tmp_mb": int(limits.tmp_mb), "canaries": list(canaries),
            "must_see": [sys.executable, "/job/job.json"],
            "required": [str(job), str(snap), str(out)]}


def fs_type(path) -> str:
    """The filesystem type of the mount holding ``path`` ("" unknown)."""
    p = os.path.realpath(str(path))
    best, typ = "", ""
    try:
        with open("/proc/self/mountinfo") as f:
            for line in f:
                left, _, right = line.partition(" - ")
                mp = left.split()[4].replace("\\040", " ")
                if (p == mp or p.startswith(mp.rstrip("/") + "/")) and len(mp) >= len(best):
                    best, typ = mp, right.split()[0]
    except (OSError, IndexError):
        return ""
    return typ


def root_parent() -> str:
    """Where the child's root mountpoint goes: the first of ``/run``,
    ``/tmp``, ``/var/tmp`` that exists and is not on a FUSE filesystem."""
    for d in ("/run", "/tmp", "/var/tmp"):
        if os.path.isdir(d) and os.access(d, os.W_OK) and not fs_type(d).startswith("fuse"):
            return d
    raise TrainHookInfraError(f"{ISOLATION_MARKER}: no non-FUSE directory for the sandbox root")


def _read_line(fd: int, deadline: float, buf: bytearray) -> str | None:
    """One status line from ``fd`` before ``deadline`` (None = timed out;
    "" = EOF)."""
    while b"\n" not in buf:
        left = deadline - time.monotonic()
        if left <= 0:
            return None
        r, _, _ = select.select([fd], [], [], min(left, 5.0))
        if not r:
            continue
        got = os.read(fd, 1024)
        if not got:
            return ""
        buf.extend(got)
        if len(buf) > 4096:
            return ""
    line, _, rest = bytes(buf).partition(b"\n")
    buf[:] = rest
    return line.decode("utf-8", "replace").strip()


def _kill(proc) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=10)


def _clean_text(s, n: int = 300) -> str:
    return "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in str(s))[:n]


def read_child_json(path: Path) -> dict:
    """A child-written JSON file (≤ :data:`SUMMARY_MAX_BYTES`), else ``{}``."""
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > SUMMARY_MAX_BYTES:
            return {}
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def launch_child(*, job: Path, snap: Path, out: Path, work: Path, limits: ChildLimits,
                 gpu: bool, synthetic=None, canaries=None,
                 _isolation=isolation_problem, _exec=None) -> dict:
    """Run the sealed child over the staged ``job`` dir and return its
    validated ``summary.json``. Fail-closed; see the module doc for the
    fault split. ``_exec(status_fd, relay_fd) -> argv`` replaces the
    :mod:`cascade.trainer.mkt_child` command (the live sandbox tests)."""
    require_train_hook_sandbox("train_hook.launch_child")
    why = _isolation()
    if why:
        raise TrainHookInfraError(f"{ISOLATION_MARKER}: train hook sandbox: {why}")
    stage = Path(tempfile.mkdtemp(prefix="_hook_child_", dir=str(work)))
    os.chmod(stage, 0o700)
    # the new root is a tmpfs mountpoint: never on a FUSE filesystem (a Lium
    # pod's gocryptfs /root refuses mounts on top of it)
    root = Path(tempfile.mkdtemp(prefix="_hook_root_", dir=root_parent()))
    os.chmod(root, 0o700)
    env = child_env(gpu=gpu)
    st_r, st_w = os.pipe()
    rl_r, rl_w = os.pipe() if synthetic is not None else (-1, -1)
    exec_argv = (_exec(st_w, rl_r) if _exec is not None else
                 [sys.executable, "-I", "-c",
                  f"import sys; sys.path.insert(0, {cascade_root()!r}); "
                  "from cascade.trainer.mkt_child import main; "
                  f"raise SystemExit(main(['/job', '/snap', '/out', '{st_w}', '{rl_r}']))"])
    spec = child_spec(root=root, job=job, snap=snap, out=out, limits=limits, env=env,
                      exec_argv=exec_argv, gpu=gpu, status_fd=st_w,
                      canaries=list(canaries if canaries is not None else default_canaries(work)))
    argv = [_unshare_bin(), *UNSHARE_ARGS, "--", sys.executable, "-I", "-S",
            str(Path(__file__).with_name("train_hook_boot.py")), json.dumps(spec)]
    if gpu:
        from .sandbox import _memory_scope_available, wrap_memory_scope

        argv = wrap_memory_scope(argv, int(limits.scope_mb), _memory_scope_available())
    err_path = stage / "stderr.private"
    err = open(err_path, "wb")  # noqa: SIM115 — handed to the child
    os.chmod(err_path, 0o600)
    fds = (st_w,) + ((rl_r,) if rl_r >= 0 else ())
    try:
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=err, stderr=err, env=env,
                                pass_fds=fds, close_fds=True, start_new_session=True,
                                cwd=str(stage))
    except OSError as e:
        for fd in (st_r, st_w, rl_r, rl_w):
            if fd >= 0:
                os.close(fd)
        err.close()
        raise TrainHookInfraError(f"{ISOLATION_MARKER}: train hook sandbox spawn: {e}") from e
    os.close(st_w)
    if rl_r >= 0:
        os.close(rl_r)
    err.close()
    stop = threading.Event()
    relay = None
    try:
        buf = bytearray()
        boot_end = time.monotonic() + float(limits.boot_seconds)
        status = _read_line(st_r, boot_end, buf)
        if status != "OK":
            raise TrainHookInfraError(f"{ISOLATION_MARKER}: train hook sandbox boot: "
                                      f"{_clean_text(status or 'no status')}")
        if rl_w >= 0:
            relay = threading.Thread(target=_relay, args=(synthetic, rl_w, stop), daemon=True)
            relay.start()
            rl_w = -1
        status = _read_line(st_r, boot_end, buf)
        if status != READY:
            raise TrainHookInfraError(f"{ISOLATION_MARKER}: train hook child setup: "
                                      f"{_clean_text(status or 'exited before READY')}")
        wall = float(limits.wall_seconds) or None
        try:
            rc = proc.wait(timeout=wall)
        except subprocess.TimeoutExpired as e:
            raise TrainHookMinerError("train.py: the leg exceeded its wall clock (a hook did "
                                      "not return)") from e
        if rc != 0:
            err_d = read_child_json(out / "error.json")
            stage_n = _clean_text(err_d.get("stage", "?"), 40)
            msg = _clean_text(err_d.get("error", ""))
            if err_d:
                raise TrainHookMinerError(f"train.py failed in {stage_n}: {msg}")
            raise TrainHookMinerError(f"train.py: the training child died (rc {rc}; e.g. out of "
                                      "memory or killed)")
        summary = read_child_json(out / "summary.json")
        return validate_summary(summary)
    finally:
        stop.set()
        if rl_w >= 0:
            os.close(rl_w)
        _kill(proc)
        os.close(st_r)
        if relay is not None:
            relay.join(timeout=10)
        with contextlib.suppress(OSError):
            root.rmdir()
        _truncate_private(err_path)


def _truncate_private(p: Path) -> None:
    try:
        size = p.stat().st_size
        if size > STDERR_KEEP_BYTES:
            with open(p, "rb") as f:
                f.seek(size - STDERR_KEEP_BYTES)
                tail = f.read()
            p.write_bytes(tail)
        log.info("train hook child: stderr %d bytes kept private", size)
    except OSError:
        pass


def validate_summary(d: dict) -> dict:
    """The child's ``summary.json`` with checked types (a malformed one is
    the miner's — their code shares the child's interpreter)."""
    try:
        out = {"steps": int(d["steps"]), "final_loss": float(d["final_loss"]),
               "seconds": float(d["seconds"]), "synthetic_samples": int(d["synthetic_samples"]),
               "real_samples": int(d["real_samples"]), "input_digest": str(d["input_digest"])}
    except (KeyError, TypeError, ValueError) as e:
        raise TrainHookMinerError("train.py: the training child wrote no valid summary") from e
    if out["steps"] < 0 or len(out["input_digest"]) != 64 or \
            any(c not in "0123456789abcdef" for c in out["input_digest"]):
        raise TrainHookMinerError("train.py: the training child wrote no valid summary")
    return out


# ── harvest (no torch, no unpickling) ────────────────────────────────────────


def harvest_problem(model_path: Path, base_dir) -> str:
    """Why the child's ``model.safetensors`` is refused ("" = fine): a
    regular file at most twice the base's size, the base's EXACT tensor
    names / shapes / dtypes (``same_structure``), float32 only, finite."""
    from ..eval.timestral_adapter import (
        WEIGHTS_FILE,
        safetensors_all_finite,
        safetensors_header,
        same_structure,
    )

    base_w = Path(base_dir) / WEIGHTS_FILE
    p = Path(model_path)
    if p.is_symlink() or not p.is_file():
        return "the training child exported no model.safetensors"
    if p.stat().st_size > 2 * base_w.stat().st_size + (1 << 20):
        return "the exported model.safetensors is larger than twice the base"
    try:
        diff = same_structure(base_w, p)
        if diff:
            return f"the exported weights are not the base architecture: {diff[:3]}"
        bad = sorted(k for k, v in safetensors_header(p).items() if v.get("dtype") != "F32")
        if bad:
            return f"the exported weights must be float32: {bad[:3]}"
        if not safetensors_all_finite(p):
            return "the exported weights are not finite"
    except (ValueError, OSError, KeyError, TypeError) as e:
        return f"the exported model.safetensors is unreadable: {_clean_text(e, 120)}"
    return ""


def export_hook_checkpoint(model_path: Path, out_dir, *, base_dir, meta: dict) -> str:
    """The checkpoint dir the orchestrator harvests, written by the PARENT:
    the child's verified weights, the base's ``config.json`` and the
    parent-written ``marketcast_meta.json``. Returns the weights' sha256."""
    from ..eval.timestral_adapter import CONFIG_FILE, META_FILE, WEIGHTS_FILE, sha256_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model_path, out / WEIGHTS_FILE)
    shutil.copyfile(Path(base_dir) / CONFIG_FILE, out / CONFIG_FILE)
    (out / META_FILE).write_text(json.dumps(meta, sort_keys=True, indent=1), encoding="utf-8")
    return sha256_file(out / WEIGHTS_FILE)


# ── the leg (parent) ─────────────────────────────────────────────────────────


def _copy_regular(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(os.path.realpath(src), dst)


def stage_job(job: Path, *, tree: Path, base_dir, init_weights: Path | None, recipe, mc,
              recipe_json: dict, seed: int, max_seconds: float, cutoff: float,
              device: str) -> None:
    """The child's private, read-only job dir: ``job.json`` (the exact
    recipe / ``[marketcast]`` as JSON, the seed, wall, cutoff, device),
    ``base/`` (the verified base's two files), ``init/`` (a verified
    warm-start, if any) and ``tree/`` (the recipe tree, regular files)."""
    from ..eval.timestral_adapter import CONFIG_FILE, WEIGHTS_FILE
    from ..shared.marketcast_recipe import dataclass_to_json

    job.mkdir(parents=True)
    for name in (CONFIG_FILE, WEIGHTS_FILE):
        _copy_regular(Path(base_dir) / name, job / "base" / name)
    if init_weights is not None:
        _copy_regular(Path(init_weights), job / "init" / WEIGHTS_FILE)
    files = _tree_files(Path(tree))
    for p in files:
        _copy_regular(p, job / "tree" / p.relative_to(tree))
    (job / "job.json").write_text(json.dumps({
        "recipe": dataclass_to_json(recipe), "mc": dataclass_to_json(mc),
        "recipe_json": recipe_json, "seed": int(seed), "max_seconds": float(max_seconds),
        "cutoff": float(cutoff), "device": str(device),
        "init": init_weights is not None}, sort_keys=True), encoding="utf-8")
    for d, _dirs, fs in os.walk(job):
        os.chmod(d, 0o555)
        for f in fs:
            os.chmod(os.path.join(d, f), 0o444)


def run_hook_leg(*, recipe, recipe_json: dict, mc, base_dir, train_snap, snap_dir, tree,
                 hook_sha: str, cutoff: float, out_dir, seed: int, max_seconds: float, work,
                 synthetic=None, init_weights: Path | None = None,
                 meta_extra: dict | None = None, device: str = "cuda", launch=None,
                 limits: ChildLimits | None = None) -> dict:
    """A train-hook MarketCast leg (the parent): stage, run the sealed
    child, verify its weights, export. Returns the same receipt fields as
    :func:`cascade.trainer.marketcast_leg.run_mkt_leg`."""
    from ..shared.marketcast_recipe import recipe_record
    from .marketcast_leg import recipe_digest

    tree, work = Path(tree).resolve(), Path(work).resolve()
    if not ships_train_hook(tree) or hook_sha256(tree) != str(hook_sha):
        raise TrainHookInfraError(f"{TRAIN_HOOK_FILE} is not the one the trainer scanned")
    assert_snapshot_clipped(train_snap, float(cutoff))
    work.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="_hook_leg_", dir=str(work)))
    os.chmod(run, 0o711)
    job = run / "job"
    stage_job(job, tree=tree, base_dir=base_dir, init_weights=init_weights, recipe=recipe,
              mc=mc, recipe_json=recipe_json, seed=seed, max_seconds=max_seconds,
              cutoff=cutoff, device=device)
    out = run / "out"
    out.mkdir(mode=0o700)
    with contextlib.suppress(PermissionError, OSError):
        os.chown(out, NOBODY, NOBODY)
    lim = limits or ChildLimits.for_leg(max_seconds)
    summary = (launch or launch_child)(job=job, snap=Path(snap_dir), out=out, work=run,
                                       limits=lim, gpu=device == "cuda", synthetic=synthetic)
    from ..eval.timestral_adapter import WEIGHTS_FILE

    why = harvest_problem(out / WEIGHTS_FILE, base_dir)
    if why:
        raise TrainHookMinerError(f"train.py: {why}")
    data_digest = hook_data_digest(train_snap.digest, float(cutoff), hook_sha,
                                   summary["input_digest"])
    meta = {"base_ref": mc.base_ref, "base_sha256": mc.base_sha256,
            "target": recipe.target, "covariates": list(recipe.covariates),
            "recipe": recipe_record(recipe), "data_digest": data_digest,
            # additive, present only on a hook leg (meta_problem ignores it)
            "train_hook": {"train_py_sha256": str(hook_sha),
                           "snapshot_digest": str(train_snap.digest),
                           "cutoff": int(cutoff), "input_digest": summary["input_digest"]},
            **dict(meta_extra or {})}
    sha = export_hook_checkpoint(out / WEIGHTS_FILE, out_dir, base_dir=base_dir, meta=meta)
    return {"checkpoint_sha256": sha, "data_digest": data_digest,
            "recipe_digest": hooked_recipe_digest(recipe_digest(recipe), hook_sha),
            "steps": summary["steps"], "final_loss": summary["final_loss"],
            "seconds": summary["seconds"], "synthetic_samples": summary["synthetic_samples"],
            "real_samples": summary["real_samples"]}


__all__ = ["ChildLimits", "EMBARGO_MARKER", "HOOK_BLOCKED_EXTRA", "ISOLATION_MARKER", "READY",
           "TRAIN_HOOK_ENV", "TrainHookInfraError", "TrainHookMinerError",
           "assert_snapshot_clipped", "assert_times_before", "child_env", "child_spec",
           "decode_series", "encode_series", "export_hook_checkpoint", "harvest_problem",
           "hook_data_digest", "hook_sha256", "hooked_recipe_digest", "isolation_problem",
           "launch_child", "read_child_json", "run_hook_leg", "ships_train_hook", "stage_job",
           "static_problem", "train_hook_enabled", "validate_summary"]
