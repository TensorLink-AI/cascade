"""MarketCast miner train hook (LOCAL-ONLY feature, off by default).

A MarketCast recipe tree may ship an optional ``train.py`` at its root,
enabled by ``"train_hook": {"version": 1}`` in ``marketcast.json``
(:mod:`cascade.shared.marketcast_recipe`). It lets the miner choose the
training LOSS (and optionally a per-batch ``transform`` of the context /
target arrays) — nothing else. The trainer keeps the loop, the pinned
Timestral base and its shapes, the trainable scope / LoRA, the optimizer,
the step and wall caps, the forward pass, checkpoint writing and the
prediction path; eval is unchanged. The contract is documented in
:mod:`cascade.trainer.train_hook_child` and
``decisions/DEC-CA-0069-marketcast-recipe-code-hooks.md``.

Enforcement (this module, the trusted side):

* **Gate.** The trainer accepts the key only when its LOCAL gate is on
  (:func:`train_hook_enabled`, env ``CASCADE_MKT_TRAIN_HOOK=1``; default
  off — no overlay / netconfig key, nothing satellites read). Off = the key
  is refused as unknown, byte-identically to a release without the hook.
* **Loss oracle, not code-in-the-loop.** Miner code never runs in the
  trainer or worker process (:func:`~cascade.shared.sandbox_policy.
  require_train_hook_sandbox`). The worker's loop sends each micro-batch's
  ``pred`` (detached, CPU float64) + target / context / per-sample info to
  the sandbox child over a pipe and gets back ``(loss, dloss/dpred)``; the
  trusted side applies the gradient with ``pred.backward(grad)``. The child
  never holds the model, the optimizer, the checkpoint, the GPU or a file
  of the training snapshot — only the arrays of the current batch.
* **Sandbox, fail-closed.** :func:`launch_hook` starts the child in fresh
  network / mount / pid / ipc / uts namespaces, chrooted into a tmpfs root
  with read-only binds of the Python install and the recipe tree only, as
  ``nobody`` with ``no_new_privs``, a scrubbed environment and hard rlimits
  (:mod:`cascade.trainer.train_hook_boot`). No namespaces, not root, any
  failed setup step or failed self-check ⇒ :class:`TrainHookInfraError`
  (``sandbox_isolation_unavailable``): there is no degraded mode.
* **Embargoed data only.** All training data is staged and clipped BEFORE
  the child starts (the child has no network, so it can fetch nothing);
  :func:`assert_snapshot_clipped` checks the loaded snapshot and every
  request re-checks that each real sample's target ends at or before the
  cutoff (:func:`training_span`'s end, itself before the dispatch
  ``not_after``). A breach is OURS (infra), never the miner's.
* **Digest.** :func:`hook_data_digest` folds the snapshot digest, the
  cutoff, ``train.py``'s sha256 and the digest of every batch the child was
  shown into the leg's ``data_digest``.
* **Static check** (:func:`static_problem`) is defense in depth only.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..shared.marketcast_recipe import TRAIN_HOOK_FILE
from ..shared.sandbox_policy import require_train_hook_sandbox
from .marketcast_leg import MktLegError
from .train_hook_child import FrameError, decode_frame, encode_frame

log = logging.getLogger("cascade.trainer.train_hook")

TRAIN_HOOK_ENV = "CASCADE_MKT_TRAIN_HOOK"
TRAIN_HOOK_DEFAULT = False
ISOLATION_MARKER = "sandbox_isolation_unavailable"
EMBARGO_MARKER = "train_hook_embargo_breach"
HOOK_DIGEST_VERSION = "cascade-mkt-train-hook-1"

# imports refused in a train hook tree on top of [static_guard] blocked —
# defense in depth only (the sandbox has no network / no files anyway)
HOOK_BLOCKED_EXTRA = ("socket", "ssl", "ctypes", "cffi", "subprocess", "multiprocessing",
                      "urllib", "urllib3", "http", "requests", "httpx", "aiohttp", "ftplib",
                      "smtplib", "telnetlib", "pty", "fcntl", "mmap", "signal", "resource")
MAX_HOOK_TREE_BYTES = 8 * 1024 * 1024
MAX_HOOK_TREE_FILES = 256
GRAD_BOUND = 1e6
VALUE_BOUND = 1e12
NOBODY = 65534
STDERR_KEEP_BYTES = 64 * 1024

_SYSTEM_RO = ("/usr", "/lib", "/lib64", "/lib32", "/bin", "/sbin", "/etc/ld.so.cache")
_ENV_KEYS = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "PYTHONDONTWRITEBYTECODE",
             "PYTHONHASHSEED", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES")


class TrainHookInfraError(RuntimeError):
    """OUR side (the worker exits 1; requeued, never the miner's fault):
    the host cannot isolate the hook, or the trusted pipeline broke the
    embargo / the scanned bytes."""


class TrainHookMinerError(MktLegError):
    """The MINER's hook failed the contract (import error, exception, bad
    output shape / values, timeout): the worker's rc 3."""


# ── the gate ─────────────────────────────────────────────────────────────────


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
    return hook_file(tree).is_file() and not hook_file(tree).is_symlink()


def hook_sha256(tree) -> str:
    return hashlib.sha256(hook_file(tree).read_bytes()).hexdigest()


def _tree_files(tree: Path) -> list[Path]:
    out = []
    for p in sorted(Path(tree).rglob("*")):
        if p.is_symlink():
            raise TrainHookMinerError(f"train hook tree carries a symlink: "
                                      f"{p.relative_to(tree).as_posix()}")
        if p.is_file():
            out.append(p)
    return out


def static_problem(tree, blocked: tuple[str, ...] = ()) -> str:
    """Why the hook tree's Python is refused ("" = fine): every ``.py`` is
    parsed (never executed) and refused on a blocked import. Defense in
    depth ONLY — the sandbox is the guard."""
    from ..interface.static_guard import scan_source

    tree = Path(tree)
    try:
        files = _tree_files(tree)
    except TrainHookMinerError as e:
        return str(e)
    if len(files) > MAX_HOOK_TREE_FILES:
        return f"train hook tree has {len(files)} files > {MAX_HOOK_TREE_FILES}"
    if sum(p.stat().st_size for p in files) > MAX_HOOK_TREE_BYTES:
        return f"train hook tree is larger than {MAX_HOOK_TREE_BYTES} bytes"
    bl = tuple(dict.fromkeys((*tuple(blocked or ()), *HOOK_BLOCKED_EXTRA)))
    for p in files:
        if p.suffix != ".py":
            continue
        res = scan_source(p.read_bytes(), bl)
        if not res.ok:
            return (f"train hook {p.relative_to(tree).as_posix()}: blocked import "
                    f"{res.blocked_module} ({res.reason})")
    return ""


# ── embargo enforcement (trusted side) ───────────────────────────────────────


def assert_times_before(t_end, cutoff: float) -> None:
    """Every real sample's target end (unix; NaN = synthetic) at or before
    ``cutoff``. A breach is OUR pipeline's (:class:`TrainHookInfraError`)."""
    t = np.asarray(t_end, dtype=np.float64).reshape(-1)
    real = t[np.isfinite(t)]
    if real.size and float(real.max()) > float(cutoff):
        raise TrainHookInfraError(
            f"{EMBARGO_MARKER}: a training sample ends at {float(real.max()):.0f} > the "
            f"embargo cutoff {float(cutoff):.0f} (refusing to show it to the hook)")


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
    """The loaded training snapshot holds no live value (a finite number)
    in a bar that ends after ``cutoff``, and its declared end is at or
    before it. Checked before the hook sandbox starts; a breach is OURS."""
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
    cutoff, the exact ``train.py`` and every batch the hook was shown."""
    body = json.dumps({"v": HOOK_DIGEST_VERSION, "snapshot": str(snapshot_digest),
                       "cutoff": int(cutoff), "train_py": str(hook_sha),
                       "inputs": str(input_digest)}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()


# ── the sandbox launcher ────────────────────────────────────────────────────


@dataclass(frozen=True)
class HookLimits:
    """Hard caps on the hook child (all REQUIRED by the boot)."""
    mem_mb: int = 8192            # RLIMIT_AS (a CPU torch import reserves ~2-3 GB VA)
    cpu_seconds: int = 3600       # RLIMIT_CPU (cumulative; the caller scales it to the leg)
    fsize_mb: int = 64            # RLIMIT_FSIZE (tmp files AND the private stderr file)
    nproc: int = 64               # RLIMIT_NPROC (threads count; uid nobody)
    nofile: int = 256             # RLIMIT_NOFILE
    tmp_mb: int = 256             # the writable tmpfs /tmp
    boot_seconds: float = 120.0   # namespace + chroot + import of train.py
    call_seconds: float = 120.0   # one loss / transform call
    wall_seconds: float = 0.0     # the whole session (0 = unbounded here; the leg's wall caps it)

    @classmethod
    def for_leg(cls, max_seconds: float, **kw) -> HookLimits:
        w = max(60.0, float(max_seconds))
        return cls(cpu_seconds=int(2 * w + 600), wall_seconds=w + 600.0, **kw)


def scrubbed_env() -> dict[str, str]:
    """The child's whole environment: fixed values, NOTHING inherited (no
    credential, no HF / HIPPIUS / WANDB / chain variable can leak)."""
    return {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "TMPDIR": "/tmp",
            "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
            "CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": "void"}


UNSHARE_ARGS = ("--net", "--mount", "--pid", "--ipc", "--uts", "--fork", "--kill-child")


def _unshare_bin() -> str:
    return shutil.which("unshare") or ""


def isolation_problem(*, euid=None, unshare=None, probe=None) -> str:
    """Why this host cannot run the hook sandbox ("" = it can): POSIX, root
    (to create the namespaces and drop to ``nobody``), the ``unshare`` tool,
    and a live probe of exactly the namespaces the sandbox uses."""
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


def _python_binds() -> list[tuple[str, str]]:
    out = []
    for p in {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix,
              str(Path(sys.executable).parent.parent)}:
        if p:
            out.append((os.path.realpath(p), p))
            out.append((os.path.realpath(p), os.path.realpath(p)))
    return out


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


def _stage(tree: Path, stage: Path) -> Path:
    """Copy the runner + the recipe tree (regular files only, bounded) into
    ``stage/hook`` (root-owned, world-readable, nothing writable)."""
    hook = stage / "hook"
    (hook / "tree").mkdir(parents=True)
    shutil.copyfile(Path(__file__).with_name("train_hook_child.py"), hook / "runner.py")
    files = _tree_files(tree)
    if len(files) > MAX_HOOK_TREE_FILES or sum(p.stat().st_size for p in files) > \
            MAX_HOOK_TREE_BYTES:
        raise TrainHookMinerError("train hook tree too large")
    for p in files:
        dst = hook / "tree" / p.relative_to(tree)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dst)
    for d, _dirs, fs in os.walk(hook):
        os.chmod(d, 0o555)
        for f in fs:
            os.chmod(os.path.join(d, f), 0o444)
    return hook


def launch_hook(tree, work, *, limits: HookLimits | None = None, canaries=None,
                expect_sha256: str = "", _isolation=isolation_problem) -> HookSession:
    """Start the hook sandbox for the recipe tree at ``tree`` (staging under
    ``work``) and return its :class:`HookSession` after the miner's module
    imported and named its functions. ``expect_sha256`` (the trainer-signed
    ``train.py`` digest, the bytes the trainer scanned) must match.
    Fail-closed: :class:`TrainHookInfraError` on any isolation problem,
    :class:`TrainHookMinerError` on the miner's import / contract."""
    require_train_hook_sandbox("train_hook.launch_hook")
    tree, work = Path(tree), Path(work)
    if not ships_train_hook(tree):
        raise TrainHookMinerError(f"the recipe tree has no {TRAIN_HOOK_FILE}")
    if expect_sha256 and hook_sha256(tree) != expect_sha256:
        raise TrainHookInfraError(f"{TRAIN_HOOK_FILE} sha256 is not the one the trainer scanned")
    why = _isolation()
    if why:
        raise TrainHookInfraError(f"{ISOLATION_MARKER}: train hook sandbox: {why}")
    lim = limits or HookLimits()
    work.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="_train_hook_", dir=str(work)))
    os.chmod(stage, 0o700)
    hook = _stage(tree, stage)
    root = stage / "root"
    root.mkdir(mode=0o700)
    binds = _dedupe_binds([(p, p) for p in _SYSTEM_RO] + _python_binds())
    env = scrubbed_env()
    st_r, st_w = os.pipe()
    spec = {"root": str(root), "hook_dir": str(hook), "ro_binds": binds,
            "uid": NOBODY, "gid": NOBODY, "status_fd": st_w, "python": sys.executable,
            "env_keys": sorted(env), "limits": {k: getattr(lim, k) for k in (
                "mem_mb", "cpu_seconds", "fsize_mb", "nproc", "nofile")},
            "tmp_mb": int(lim.tmp_mb),
            "canaries": list(canaries if canaries is not None else default_canaries(work))}
    err_path = stage / "stderr.private"
    err = open(err_path, "wb")  # noqa: SIM115 — handed to the child
    os.chmod(err_path, 0o600)
    argv = [_unshare_bin(), *UNSHARE_ARGS, "--", sys.executable, "-I", "-S",
            str(Path(__file__).with_name("train_hook_boot.py")), json.dumps(spec)]
    try:
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=err, env=env, pass_fds=(st_w,), close_fds=True,
                                start_new_session=True, cwd=str(stage))
    except OSError as e:
        os.close(st_r)
        os.close(st_w)
        err.close()
        raise TrainHookInfraError(f"{ISOLATION_MARKER}: train hook sandbox spawn: {e}") from e
    os.close(st_w)
    err.close()
    sess = HookSession(proc, stage, lim)
    try:
        status = sess._read_status(st_r)
        if status != "OK":
            raise TrainHookInfraError(f"{ISOLATION_MARKER}: train hook sandbox boot: "
                                      f"{status[:300]}")
        sess._hello()
    except BaseException:
        sess.close()
        raise
    finally:
        os.close(st_r)
    return sess


class HookSession:
    """The trusted end of one hook child. Every frame it reads is
    untrusted and validated; nothing the child writes is ever logged."""

    def __init__(self, proc, stage: Path, limits: HookLimits) -> None:
        self.proc, self.stage, self.lim = proc, Path(stage), limits
        self.functions: tuple[str, ...] = ()
        self.t0 = time.monotonic()
        self._digest = hashlib.sha256()
        self.calls = 0
        self.closed = False
        if proc.stdin is not None:
            os.set_blocking(proc.stdin.fileno(), False)

    # -- plumbing --
    def _deadline(self, seconds: float) -> float:
        d = time.monotonic() + float(seconds)
        if self.lim.wall_seconds:
            d = min(d, self.t0 + float(self.lim.wall_seconds))
        return d

    def _read_status(self, fd: int) -> str:
        end = time.monotonic() + float(self.lim.boot_seconds)
        buf = b""
        while b"\n" not in buf and len(buf) < 1024:
            left = end - time.monotonic()
            if left <= 0:
                return "FAIL boot timed out"
            r, _, _ = select.select([fd], [], [], left)
            if not r:
                continue
            got = os.read(fd, 1024)
            if not got:
                break
            buf += got
        line = buf.split(b"\n", 1)[0].decode("utf-8", "replace").strip()
        return line or "FAIL the boot exited before reporting"

    def _reader(self, seconds: float):
        fd = self.proc.stdout.fileno()
        end = self._deadline(seconds)

        def read_exact(n: int) -> bytes:
            buf = bytearray()
            while len(buf) < n:
                left = end - time.monotonic()
                if left <= 0:
                    raise TimeoutError
                r, _, _ = select.select([fd], [], [], left)
                if not r:
                    continue
                got = os.read(fd, min(1 << 20, n - len(buf)))
                if not got:
                    raise EOFError
                buf += got
            return bytes(buf)
        return read_exact

    def _recv(self, seconds: float, what: str) -> tuple[dict, dict]:
        try:
            header, arrays = decode_frame(self._reader(seconds))
        except TimeoutError as e:
            raise TrainHookMinerError(f"train hook timed out ({what})") from e
        except EOFError as e:
            raise TrainHookMinerError(f"train hook exited ({what})") from e
        except FrameError as e:
            raise TrainHookMinerError(f"train hook broke the protocol ({what})") from e
        if header.get("op") == "error":
            stage = str(header.get("stage", ""))
            stage = stage if stage in ("import", "loss", "transform", "protocol") else "?"
            raise TrainHookMinerError(f"train hook raised in {stage} (details kept private)")
        return header, arrays

    def _send(self, header: dict, arrays: dict) -> None:
        if self.closed:
            raise TrainHookInfraError("train hook session is closed")
        # deadline-bound raw writes: a child that stops reading its stdin
        # must not wedge the trusted loop on a full pipe
        data = memoryview(encode_frame(header, arrays))
        fd = self.proc.stdin.fileno()
        end = self._deadline(self.lim.call_seconds)
        try:
            while data:
                left = end - time.monotonic()
                if left <= 0:
                    raise TrainHookMinerError("train hook timed out (not reading its input)")
                _, w, _ = select.select([], [fd], [], left)
                if w:
                    try:
                        n = os.write(fd, data[:1 << 16])
                    except BlockingIOError:
                        continue
                    data = data[n:]
        except (BrokenPipeError, OSError) as e:
            raise TrainHookMinerError("train hook exited (send)") from e

    def _hello(self) -> None:
        h, _ = self._recv(self.lim.boot_seconds, "import")
        fns = h.get("functions")
        if h.get("op") != "hello" or not isinstance(fns, list):
            raise TrainHookMinerError("train hook broke the protocol (hello)")
        fns = tuple(f for f in ("loss", "loss_and_grad", "transform") if f in fns)
        if ("loss" in fns) == ("loss_and_grad" in fns):
            raise TrainHookMinerError("train.py must define exactly one of loss / "
                                      "loss_and_grad")
        self.functions = fns

    @property
    def has_transform(self) -> bool:
        return "transform" in self.functions

    @property
    def input_digest(self) -> str:
        return self._digest.hexdigest()

    # -- the contract --
    @staticmethod
    def _header(op: str, info: dict) -> dict:
        return {"op": op, "levels": [float(x) for x in info.get("levels", ())],
                "suite": str(info.get("suite", "")), "horizon": str(info.get("horizon", "")),
                "freq_minutes": int(info.get("freq_minutes", 0) or 0),
                "step": int(info.get("step", 0) or 0),
                "samples": [{"synthetic": bool(s.get("synthetic")),
                             "cls": str(s.get("cls", "")), "asset": str(s.get("asset", ""))}
                            for s in info.get("samples", ())]}

    def note_batch(self, context, target, t_end, info: dict, *, cutoff: float) -> None:
        """Digest one batch the hook will be shown (pre-transform: the data
        of the clipped snapshot), after the embargo check."""
        assert_times_before(t_end, cutoff)
        self._digest.update(encode_frame(self._header("batch", info),
                                         {"context": context, "target": target,
                                          "t_end": t_end}))

    def transform(self, context, target, t_end, info: dict, *, cutoff: float):
        """``(context, target)`` after the miner's transform: the same shapes,
        the same missing (NaN) positions, finite values bounded."""
        assert_times_before(t_end, cutoff)
        c0 = np.asarray(context, dtype=np.float64)
        y0 = np.asarray(target, dtype=np.float64)
        self._send(self._header("transform", info), {"context": c0, "target": y0,
                                                     "t_end": t_end})
        h, a = self._recv(self.lim.call_seconds, "transform")
        if h.get("op") != "transform" or set(a) != {"context", "target"}:
            raise TrainHookMinerError("train hook transform broke the protocol")
        for name, got, want in (("context", a["context"], c0), ("target", a["target"], y0)):
            if got.shape != want.shape:
                raise TrainHookMinerError(f"train hook transform changed the {name} shape")
            if not np.array_equal(np.isfinite(got), np.isfinite(want)):
                raise TrainHookMinerError(f"train hook transform changed the {name}'s "
                                          "missing positions")
            fin = got[np.isfinite(got)]
            if fin.size and float(np.abs(fin).max()) > VALUE_BOUND:
                raise TrainHookMinerError(f"train hook transform {name} exceeds {VALUE_BOUND}")
        self.calls += 1
        return a["context"], a["target"]

    def loss(self, pred, target, context, t_end, info: dict, *, cutoff: float):
        """``(loss, dloss/dpred)`` for one micro-batch: ``pred`` a CPU float64
        ``(B, S, K)`` array. Validated: finite loss, a finite gradient of
        ``pred``'s shape bounded by :data:`GRAD_BOUND`."""
        assert_times_before(t_end, cutoff)
        p = np.asarray(pred, dtype=np.float64)
        self._send(self._header("loss", info), {"pred": p, "target": target,
                                                "context": context, "t_end": t_end})
        h, a = self._recv(self.lim.call_seconds, "loss")
        if h.get("op") != "loss" or set(a) != {"loss", "grad"} or a["loss"].shape != (1,):
            raise TrainHookMinerError("train hook loss broke the protocol")
        val, g = float(a["loss"][0]), a["grad"]
        if not math.isfinite(val):
            raise TrainHookMinerError("train hook loss is not finite")
        if g.shape != p.shape:
            raise TrainHookMinerError(f"train hook gradient shape {g.shape} != pred {p.shape}")
        if not np.isfinite(g).all() or (g.size and float(np.abs(g).max()) > GRAD_BOUND):
            raise TrainHookMinerError("train hook gradient is not finite or exceeds "
                                      f"{GRAD_BOUND}")
        self.calls += 1
        return val, g

    # -- teardown --
    def close(self) -> int:
        """Stop the child (a polite ``bye``, then the whole process group is
        killed) and keep the last :data:`STDERR_KEEP_BYTES` of its stderr in
        the private stage dir; returns that file's size. Nothing of it is
        logged."""
        if self.closed:
            return 0
        self.closed = True
        try:
            self.proc.stdin.write(encode_frame({"op": "bye"}))
            self.proc.stdin.flush()
            self.proc.stdin.close()
        except (OSError, ValueError):
            pass
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(timeout=5)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(self.proc.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(timeout=5)
        p = self.stage / "stderr.private"
        size = 0
        try:
            size = p.stat().st_size
            if size > STDERR_KEEP_BYTES:
                with open(p, "rb") as f:
                    f.seek(size - STDERR_KEEP_BYTES)
                    tail = f.read()
                p.write_bytes(tail)
        except OSError:
            pass
        log.info("train hook: %d call(s); child stderr %d bytes kept private", self.calls, size)
        return size

    def __enter__(self) -> HookSession:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


__all__ = ["EMBARGO_MARKER", "HOOK_BLOCKED_EXTRA", "HookLimits", "HookSession",
           "ISOLATION_MARKER", "TRAIN_HOOK_ENV", "TrainHookInfraError", "TrainHookMinerError",
           "assert_snapshot_clipped", "assert_times_before", "hook_data_digest", "hook_sha256",
           "isolation_problem", "launch_hook", "scrubbed_env", "ships_train_hook",
           "static_problem", "train_hook_enabled"]
