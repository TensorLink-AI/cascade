"""Track A sandbox LAUNCHER (trusted, pod side). Starts one sandboxed child
per model (the lane D / arch king AND the entry go through the same path, so
their walls are measured identically), talks frames to it, times every
forecast in the PARENT (the child's own numbers are never trusted), and
kills it on a wall timeout or when its resident memory passes the cap.

Reuses the lane C train-hook launcher pattern (``unshare`` namespaces, a
root-owned read-only stage, ``nobody``, a scrubbed environment, a private
stderr file never logged) with the ``stream_gpu`` GPU environment keys.
There is no degraded mode: if :func:`isolation_problem` is non-empty the
handshake refuses the pod and no entry runs.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .sandbox_child import _reader, decode_frame, encode_frame

NOBODY = 65534
UNSHARE_ARGS = ("--net", "--mount", "--pid", "--ipc", "--uts", "--fork", "--kill-child")
_SYSTEM_RO = ("/usr", "/lib", "/lib64", "/lib32", "/bin", "/sbin", "/etc/ld.so.cache",
              "/etc/alternatives", "/usr/local/cuda", "/usr/local/nvidia")
GPU_ENV_KEYS = ("CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES",
                "CUDA_HOME", "CUDA_DEVICE_ORDER", "LD_LIBRARY_PATH")
ISOLATION_MARKER = "sandbox_isolation_unavailable"
# The stage (root tmpfs mountpoint + the job copy) is created HERE, never under
# the job's work dir: Lium pods mount /workspace as gocryptfs (FUSE) and the
# kernel refuses a tmpfs mount onto a FUSE dir in the sandbox's mount
# namespace ("mount tmpfs -> /workspace/...: No such file or directory",
# 2026-12-13 dry run; same class as pod_job.BASE_STAGE on 2026-12-10).
SANDBOX_STAGE = os.environ.get("CASCADE_LANEB_SANDBOX_STAGE", "/tmp")


class SandboxInfraError(RuntimeError):
    """Our fault (isolation, spawn, pipe): the job is retried, never the
    miner's verdict."""


class EntryFault(RuntimeError):
    """The entry's fault (build / MoE rule / forecast / caps): a conclusive
    refusal of the entry. ``code`` is stable."""

    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class Limits:
    cpu_seconds: int = 7200
    fsize_mb: int = 64
    nproc: int = 256
    nofile: int = 512
    tmp_mb: int = 512
    mem_mb: int = 24_000          # RSS watchdog (and RLIMIT_AS in the CPU profile)
    boot_seconds: float = 600.0   # namespaces + torch import + build + weight load
    call_seconds: float = 900.0   # one forecast batch


def scrubbed_env(gpu: bool) -> dict[str, str]:
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "TMPDIR": "/tmp",
           "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
    if gpu:
        env.update({k: os.environ[k] for k in GPU_ENV_KEYS if k in os.environ})
    else:
        env.update({"CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": "void"})
    return env


def isolation_problem(*, euid=None, unshare=None, probe=None) -> str:
    """Why this host cannot run the sandbox ("" = it can)."""
    if os.name != "posix" or not sys.platform.startswith("linux"):
        return "not a Linux host"
    if (os.geteuid() if euid is None else int(euid)) != 0:
        return "not root (cannot create the namespaces and drop to nobody)"
    ub = shutil.which("unshare") if unshare is None else unshare
    if not ub:
        return "no unshare binary"
    if probe is None:
        def probe(argv):
            try:
                return subprocess.run(argv, capture_output=True, timeout=10).returncode == 0
            except Exception:  # noqa: BLE001
                return False
    if not probe([ub, *UNSHARE_ARGS, "--", "true"]):
        return "network / mount / pid namespaces unavailable"
    return ""


def default_canaries(work: Path) -> list[str]:
    return sorted({str(Path(work).resolve()), "/root", "/root/.ssh", "/home", "/etc/shadow",
                   "/var/lib", "/run/secrets", "/workspace"})


# Never re-create these inside the sandbox through an interpreter bind: the
# judge pod's code lives under /workspace with ``.venv -> /opt/cascade/.venv``
# (push_code), and binding the venv at its symlink path exposed /workspace
# (canary) or failed to mount (2026-12-10 e2e). The sandbox runs the venv at
# its REAL path instead (:func:`sandbox_python`).
_NO_BIND_UNDER = ("/workspace", "/root", "/home")


def _under(path: str, roots) -> bool:
    return any(path == r or path.startswith(r + "/") for r in roots)


def _python_binds() -> list[tuple[str, str]]:
    out = []
    for p in {sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix,
              str(Path(sys.executable).parent.parent)}:
        if p:
            real = os.path.realpath(p)
            out.append((real, real))
            if not _under(p, _NO_BIND_UNDER):
                out.append((real, p))       # e.g. uv's minor-version symlink dirs
    return out


def sandbox_python() -> str:
    """The interpreter the sandbox runs: this venv's python at the venv's
    REAL location (still the venv, so its site-packages load), never a path
    through a symlink under :data:`_NO_BIND_UNDER`."""
    cand = os.path.join(os.path.realpath(sys.prefix), "bin", Path(sys.executable).name)
    return cand if os.access(cand, os.X_OK) else sys.executable


def _dedupe(binds) -> list[tuple[str, str]]:
    keep: list[tuple[str, str]] = []
    for src, dst in sorted(set(binds), key=lambda b: (len(b[1]), b[1])):
        if any(dst == d or dst.startswith(d.rstrip("/") + "/") for _s, d in keep):
            continue
        keep.append((src, dst))
    return keep


# File types a model dir may hold (audit item 6): anything else refuses the
# stage before a sandbox exists. ``.npz`` only for the verifier's inputs.
MODEL_SUFFIXES = {"king": (".json", ".safetensors"),
                  "entry": (".py", ".json", ".safetensors"),
                  "verify": (".json", ".safetensors", ".npz"),
                  # the trusted side-information encoders (pinned files only; no miner code)
                  "encode": (".json", ".safetensors", ".npz", ".txt")}


def _copytree_ro(src: Path, dst: Path) -> None:
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
                    symlinks=False)


def model_dir_problem(model_dir: Path, which: str) -> str | None:
    allowed = MODEL_SUFFIXES[which]
    for p in Path(model_dir).rglob("*"):
        if p.is_symlink():
            return f"symlink {p.name}"
        if p.is_file() and p.suffix not in allowed:
            return f"file type {p.suffix or p.name!r} not allowed for {which}"
    return None


def stage_job(work: Path, *, code_root: Path, model_dir: Path, spec: dict,
              stage_dir: str | None = None) -> Path:
    """``<stage>/job`` (root-owned, world-readable, nothing writable): the
    runner, the spec, a COPY of the release ``cascade/`` and of the model
    dir. The stage lives under ``stage_dir`` (default :data:`SANDBOX_STAGE`,
    a local filesystem), not under ``work``. Returns the stage dir."""
    why = model_dir_problem(Path(model_dir), str(spec["which"]))
    if why:
        raise EntryFault("unexpected_file", why)
    base = Path(stage_dir or SANDBOX_STAGE)
    base.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="_laneb_arch_", dir=str(base)))
    os.chmod(stage, 0o700)
    job = stage / "job"
    (job / "code").mkdir(parents=True)
    shutil.copyfile(Path(__file__).with_name("sandbox_child.py"), job / "runner.py")
    (job / "spec.json").write_text(json.dumps(spec, sort_keys=True), encoding="utf-8")
    _copytree_ro(Path(code_root) / "cascade", job / "code" / "cascade")
    _copytree_ro(Path(model_dir), job / "model")
    for d, _dirs, fs in os.walk(job):
        os.chmod(d, 0o555)
        for f in fs:
            os.chmod(os.path.join(d, f), 0o444)
    os.chmod(stage, 0o755)
    return stage


class ModelSession:
    """The trusted end of one sandboxed model."""

    def __init__(self, proc, stage: Path, limits: Limits, *, gpu_probe=None,
                 gpu_mem_cap_mb: int = 0, cgroup: Path | None = None,
                 gpu_base: int | None = None) -> None:
        self.proc = proc
        self.stage = stage
        self.limits = limits
        self.report: dict = {}
        self.walls: list[float] = []
        self.ready_arrays: dict = {}
        self.audit_max_rel: float | None = None
        self.peak_mb = 0                    # GPU memory, measured OUTSIDE the sandbox
        self.rss_kill = False
        self.gpu_kill = False
        self.cgroup = cgroup
        self._gpu_probe = gpu_probe
        self._gpu_cap = int(gpu_mem_cap_mb)
        self._gpu_base = (gpu_base if gpu_base is not None
                          else gpu_probe() if gpu_probe is not None else 0)
        self._stop = threading.Event()
        self._watch = threading.Thread(target=self._rss_watchdog, daemon=True)
        self._watch.start()

    def _rss_watchdog(self) -> None:
        """Host RSS (the cgroup is the primary bound where it exists) and
        GPU memory: device-level used memory minus the baseline taken before
        the launch. The pod is single-use and runs ONE model at a time, so
        the device delta is this child's (nvidia-smi per-pid views are empty
        inside many containers)."""
        cap_kb = int(self.limits.mem_mb) * 1024
        while not self._stop.wait(0.5):
            if self.proc.poll() is not None:
                return
            if _tree_rss_kb(self.proc.pid) > cap_kb:
                self.rss_kill = True
                self.proc.kill()
                return
            if self._gpu_probe is not None:
                try:
                    used = int(self._gpu_probe()) - int(self._gpu_base)
                except Exception:  # noqa: BLE001 — an unreadable probe is skipped, not fatal
                    continue
                self.peak_mb = max(self.peak_mb, used)
                if self._gpu_cap and used > self._gpu_cap:
                    self.gpu_kill = True
                    self.proc.kill()
                    return

    def _recv(self, seconds: float) -> tuple[dict, dict]:
        box: dict = {}

        def run():
            try:
                box["v"] = decode_frame(_reader(self.proc.stdout))
            except Exception as e:  # noqa: BLE001
                box["e"] = e
        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(seconds)
        if t.is_alive():
            self.proc.kill()
            raise EntryFault("timeout", f"no reply within {seconds:.0f} s")
        if "e" in box:
            if self.rss_kill:
                raise EntryFault("host_mem_cap", f"resident memory over {self.limits.mem_mb} MB")
            if self.gpu_kill:
                raise EntryFault("gpu_mem_cap", f"GPU memory over {self._gpu_cap} MB")
            raise EntryFault("child_died", type(box["e"]).__name__)
        return box["v"]

    def ready(self) -> dict:
        header, arrays = self._recv(self.limits.boot_seconds)
        if header.get("op") != "ready" or not header.get("ok"):
            raise EntryFault(str(header.get("code") or "build_failed"),
                             str(header.get("detail") or "")[:300])
        self.report = dict(header.get("report") or {})
        self.ready_arrays = dict(arrays)        # the encode role's outputs (data only)
        return self.report

    def _send(self, op: str, histories, horizon: int, side: dict | None = None) -> None:
        arrays = {f"h{i}": np.asarray(h, dtype=np.float64) for i, h in enumerate(histories)}
        n = len(arrays)
        for k, v in (side or {}).items():          # side arrays, window-aligned (s_<name>)
            arrays[f"s_{k}"] = np.asarray(v)
        self.proc.stdin.write(encode_frame({"op": op, "n": n,
                                            "horizon": int(horizon)}, arrays))
        self.proc.stdin.flush()

    def forecast(self, histories, horizon: int, *, timeout: float | None = None,
                 side: dict | None = None, record_wall: bool = True) -> np.ndarray:
        """One batch; the wall is measured HERE (outside the sandbox) and
        recorded in :attr:`walls` (not for the singleton audit re-runs:
        ``record_wall = False``). ``timeout`` (default ``call_seconds``) is
        the hard per-batch bound. ``side``: this batch's side arrays."""
        t0 = time.perf_counter()
        self._send("forecast", histories, horizon, side)
        header, out = self._recv(self.limits.call_seconds if timeout is None else timeout)
        if record_wall:
            self.walls.append(time.perf_counter() - t0)
        if not header.get("ok"):
            raise EntryFault(str(header.get("code") or "forecast_failed"),
                             str(header.get("detail") or "")[:300])
        q = out.get("q")
        if q is None:
            raise EntryFault("forecast_malformed", "no forecast array")
        return np.asarray(q, dtype=np.float64)

    def bench(self, histories, horizon: int, *, timeout: float | None = None,
              side: dict | None = None) -> tuple[np.ndarray, dict]:
        """One public-bench batch (owner 2026-12-26, :mod:`.bench_entry`):
        the child's ``bench`` op (:func:`.bench_mask.bench_quantiles`, the
        sidecar's ``observed_mask/3`` context convention), ``(B, h, 9)`` for
        1-D histories or ``(B, C, h, 9)`` for ``(C, L)`` windows, plus the
        reply header's extras (``pad_keys``, ``counts``). Display only: no
        wall is recorded, nothing here is a verdict. ``side``: the batch's
        side arrays (:func:`.bench_entry.public_side`) for an entry that
        declares side inputs."""
        self._send("bench", histories, horizon, side)
        header, out = self._recv(self.limits.call_seconds if timeout is None else timeout)
        if not header.get("ok"):
            raise EntryFault(str(header.get("code") or "forecast_failed"),
                             str(header.get("detail") or "")[:300])
        q = out.get("q")
        if q is None:
            raise EntryFault("forecast_malformed", "no forecast array")
        return (np.asarray(q, dtype=np.float64),
                {k: v for k, v in header.items() if k not in ("op", "ok")})

    def export(self, histories, horizon: int, side: dict | None = None) -> tuple[bytes, dict]:
        """The entry's exported graph JSON + constants (data only)."""
        self._send("export", histories, horizon, side)
        header, out = self._recv(self.limits.call_seconds)
        if not header.get("ok") or "graph" not in out:
            raise EntryFault(str(header.get("code") or "export_failed"),
                             str(header.get("detail") or "")[:300])
        names = list(header.get("constants") or [])
        if len(names) != len(out) - 1:
            raise EntryFault("export_malformed", "constant names / arrays differ")
        consts = {n: out[f"c{i}"] for i, n in enumerate(names)}
        return np.asarray(out["graph"], dtype=np.uint8).tobytes(), consts

    def close(self) -> int:
        self._stop.set()
        try:
            if self.proc.poll() is None:
                self.proc.stdin.write(encode_frame({"op": "close"}))
                self.proc.stdin.flush()
                self.proc.wait(timeout=30)
        except Exception:  # noqa: BLE001
            self.proc.kill()
        finally:
            shutil.rmtree(self.stage, ignore_errors=True)
            if self.cgroup is not None:
                with contextlib.suppress(OSError):
                    self.cgroup.rmdir()
        return int(self.proc.returncode or 0)


def _tree_rss_kb(pid: int) -> int:
    """Resident set of ``pid`` and its descendants (``/proc``)."""
    total, todo, seen = 0, [int(pid)], set()
    while todo:
        p = todo.pop()
        if p in seen:
            continue
        seen.add(p)
        try:
            with open(f"/proc/{p}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1])
            with open(f"/proc/{p}/task/{p}/children") as f:
                todo += [int(x) for x in f.read().split()]
        except (OSError, ValueError):
            continue
    return total


CGROUP_ROOT = Path("/sys/fs/cgroup")


def make_cgroup(name: str, mem_mb: int, root: Path = CGROUP_ROOT) -> Path | None:
    """A cgroup v2 leaf with ``memory.max`` = ``mem_mb`` and no swap (works
    with CUDA, unlike RLIMIT_AS); None when cgroup v2 is not writable here
    (the RSS watchdog then is the bound)."""
    if not (root / "cgroup.controllers").is_file():
        return None
    try:
        if "memory" not in (root / "cgroup.subtree_control").read_text().split():
            (root / "cgroup.subtree_control").write_text("+memory")
        cg = root / name
        cg.mkdir(exist_ok=True)
        (cg / "memory.max").write_text(f"{int(mem_mb)}M")
        swap = cg / "memory.swap.max"
        if swap.exists():
            swap.write_text("0")
        return cg
    except OSError:
        return None


def nvidia_used_mb(index: int = 0, run=subprocess.run) -> int:
    out = run(["nvidia-smi", f"--id={int(index)}", "--query-gpu=memory.used",
               "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
    if out.returncode != 0:
        raise RuntimeError("nvidia-smi failed")
    return int(out.stdout.strip().splitlines()[0])


def launch(work, *, code_root, model_dir, spec: dict, limits: Limits | None = None,
           gpu: bool = True, canaries=None, gpu_mem_cap_mb: int = 0, gpu_index: int = 0,
           _isolation=isolation_problem) -> ModelSession:
    """Start one sandboxed model (one process, one role: king, entry or
    verify — never two models in one process) and wait for ``ready``."""
    why = _isolation()
    if why:
        raise SandboxInfraError(f"{ISOLATION_MARKER}: {why}")
    lim = limits or Limits()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    stage = stage_job(work, code_root=Path(code_root), model_dir=Path(model_dir), spec=spec)
    root = stage / "root"
    root.mkdir(mode=0o700)
    binds = _dedupe([(p, p) for p in _SYSTEM_RO] + _python_binds())
    env = scrubbed_env(gpu)
    st_r, st_w = os.pipe()
    boot_spec = {"root": str(root), "job_dir": str(stage / "job"), "ro_binds": binds,
                 "uid": NOBODY, "gid": NOBODY, "status_fd": st_w, "python": sandbox_python(),
                 "env_keys": sorted(env), "gpu": bool(gpu), "gpu_index": int(gpu_index),
                 "limits": {"cpu_seconds": lim.cpu_seconds, "fsize_mb": lim.fsize_mb,
                            "nproc": lim.nproc, "nofile": lim.nofile, "mem_mb": lim.mem_mb},
                 "tmp_mb": int(lim.tmp_mb),
                 "canaries": list(canaries if canaries is not None else default_canaries(work))}
    cg = make_cgroup(f"laneb_arch_{os.getpid()}_{stage.name}", lim.mem_mb)
    procs = None if cg is None else str(cg / "cgroup.procs")

    def preexec() -> None:            # join the cgroup BEFORE exec: every descendant inherits
        if procs is not None:
            with open(procs, "w") as f:
                f.write(str(os.getpid()))

    probe = (lambda: nvidia_used_mb(gpu_index)) if gpu else None
    try:
        gpu_base = probe() if probe is not None else 0     # BEFORE the child exists
    except Exception as e:  # noqa: BLE001
        raise SandboxInfraError(f"nvidia-smi unreadable: {type(e).__name__}") from e
    err = open(stage / "stderr.private", "wb")  # noqa: SIM115 — handed to the child
    argv = [shutil.which("unshare") or "unshare", *UNSHARE_ARGS, "--", sys.executable, "-I",
            "-S", str(Path(__file__).with_name("sandbox_boot.py")), json.dumps(boot_spec)]
    try:
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                env=env, pass_fds=(st_w,), close_fds=True,
                                start_new_session=True, cwd=str(stage), preexec_fn=preexec)
    except OSError as e:
        os.close(st_r)
        os.close(st_w)
        err.close()
        raise SandboxInfraError(f"{ISOLATION_MARKER}: spawn: {e}") from e
    os.close(st_w)
    err.close()
    sess = ModelSession(proc, stage, lim, gpu_probe=probe, gpu_mem_cap_mb=gpu_mem_cap_mb,
                        cgroup=cg, gpu_base=gpu_base)
    try:
        with os.fdopen(st_r, "r", closefd=True) as f:
            status = f.readline().strip()
        if status != "OK":
            raise SandboxInfraError(f"{ISOLATION_MARKER}: boot: {status[:300]}")
        sess.ready()
    except BaseException:
        sess.close()
        raise
    return sess
