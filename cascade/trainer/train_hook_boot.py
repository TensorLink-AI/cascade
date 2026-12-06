"""MarketCast train hook — the sandbox BOOT (trusted; stdlib only).

Run by :func:`cascade.trainer.train_hook.launch_hook` as::

    unshare --net --mount --pid --ipc --uts --fork --kill-child -- \\
        <python> -I -S train_hook_boot.py <spec json>

so it starts as root inside FRESH network / mount / pid / ipc / uts
namespaces (the network namespace has only a downed loopback: no route
anywhere). Before any miner code exists in the process it:

1. makes every mount private (nothing propagates back to the host);
2. builds a new root on a small tmpfs holding ONLY: read-only binds of the
   system library dirs and the Python install (``ro_binds``), the hook dir
   (runner + the miner's recipe tree, read-only), ``/dev/{null,zero,random,
   urandom}``, a fresh ``/proc`` (this pid namespace only) and a size-capped
   writable ``/tmp`` — no home dirs, no ``/etc`` beyond the loader cache, no
   work root, no keys, no eval data, no GPU device nodes;
3. remounts that root read-only, ``chroot``s into it and drops to the
   unprivileged uid/gid (``nobody``) with no supplementary groups and
   ``no_new_privs`` set (a non-root process cannot chroot-escape or regain
   capabilities);
4. applies the rlimits (address space, CPU seconds, file size, processes,
   open files, no core dumps);
5. VERIFIES the result — non-root uid, a TCP connect fails, the canary paths
   (the work root, ``/root/.ssh``, ...) are invisible, ``/`` is not
   writable, the environment is the scrubbed allowlist — and only then
   writes ``OK`` on the status fd and ``exec``s the runner.

Any failure before the ``OK`` is written exits 97 with ``FAIL <reason>``:
the parent books it as OUR infrastructure fault (``sandbox_isolation_
unavailable``), never the miner's — no miner code has run yet, so the
miner cannot forge it. There is no degraded mode.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import resource
import socket
import sys

MS_RDONLY = 1
MS_NOSUID = 2
MS_NODEV = 4
MS_NOEXEC = 8
MS_REMOUNT = 32
MS_BIND = 4096
MS_REC = 16384
MS_PRIVATE = 1 << 18
PR_SET_NO_NEW_PRIVS = 38
FAIL_RC = 97

_libc = ctypes.CDLL(ctypes.util.find_library("c") or None, use_errno=True)


def _mount(src, dst, fstype, flags, data=None) -> None:
    r = _libc.mount(None if src is None else src.encode(), dst.encode(),
                    None if fstype is None else fstype.encode(), ctypes.c_ulong(flags),
                    None if data is None else data.encode())
    if r != 0:
        e = ctypes.get_errno()
        raise OSError(e, f"mount {src} -> {dst}: {os.strerror(e)}")


def _target(root: str, path: str, *, is_dir: bool) -> str:
    t = os.path.join(root, path.lstrip("/"))
    if is_dir:
        os.makedirs(t, mode=0o755, exist_ok=True)
    else:
        os.makedirs(os.path.dirname(t), mode=0o755, exist_ok=True)
        if not os.path.exists(t):
            with open(t, "w"):
                pass
    return t


def _bind(root: str, src: str, dst: str, *, ro: bool, dev: bool = False) -> None:
    if os.path.islink(src) and src == dst:
        # e.g. /bin -> usr/bin on a merged-/usr system: keep the link
        link = os.path.join(root, dst.lstrip("/"))
        os.makedirs(os.path.dirname(link), mode=0o755, exist_ok=True)
        if not os.path.lexists(link):
            os.symlink(os.readlink(src), link)
        return
    t = _target(root, dst, is_dir=os.path.isdir(src))
    _mount(src, t, None, MS_BIND)
    flags = MS_REMOUNT | MS_BIND | MS_NOSUID | (MS_RDONLY if ro else 0) | (0 if dev else MS_NODEV)
    _mount(None, t, None, flags)


def build_root(spec: dict) -> None:
    root = spec["root"]
    _mount(None, "/", None, MS_REC | MS_PRIVATE)
    _mount("tmpfs", root, "tmpfs", MS_NOSUID | MS_NODEV, "size=8m,mode=0755")
    for src, dst in spec["ro_binds"]:
        if os.path.lexists(src):
            _bind(root, src, dst, ro=True)
    for dev in ("/dev/null", "/dev/zero", "/dev/random", "/dev/urandom"):
        _bind(root, dev, dev, ro=False, dev=True)
    _bind(root, spec["hook_dir"], "/hook", ro=True)
    tmp = _target(root, "/tmp", is_dir=True)
    _mount("tmpfs", tmp, "tmpfs", MS_NOSUID | MS_NODEV | MS_NOEXEC,
           f"size={int(spec['tmp_mb'])}m,mode=1777")
    proc = _target(root, "/proc", is_dir=True)
    _mount("proc", proc, "proc", MS_NOSUID | MS_NODEV | MS_NOEXEC)
    _mount(None, root, None, MS_REMOUNT | MS_RDONLY | MS_NOSUID | MS_NODEV, "size=8m,mode=0755")
    os.chroot(root)
    os.chdir("/")


def drop_privileges(uid: int, gid: int) -> None:
    os.setgroups([])
    os.setresgid(gid, gid, gid)
    os.setresuid(uid, uid, uid)
    if _libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS)")


def apply_rlimits(lim: dict) -> None:
    """Every limit is REQUIRED here (unlike the generator sandbox's
    best-effort preexec): a limit the kernel refuses fails the boot."""
    mb = 1024 * 1024
    for name, val in (
        (resource.RLIMIT_AS, int(lim["mem_mb"]) * mb),
        (resource.RLIMIT_CPU, int(lim["cpu_seconds"])),
        (resource.RLIMIT_FSIZE, int(lim["fsize_mb"]) * mb),
        (resource.RLIMIT_NPROC, int(lim["nproc"])),
        (resource.RLIMIT_NOFILE, int(lim["nofile"])),
        (resource.RLIMIT_CORE, 0),
    ):
        resource.setrlimit(name, (val, val))


def verify(spec: dict) -> None:
    """Refuse to start the runner unless the isolation actually holds."""
    if os.getuid() == 0 or os.geteuid() == 0 or os.getuid() != int(spec["uid"]):
        raise RuntimeError("still root after the privilege drop")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(2.0)
    try:
        s.connect(("1.1.1.1", 443))
    except OSError:
        pass
    else:
        raise RuntimeError("network reachable inside the sandbox")
    finally:
        s.close()
    for p in spec.get("canaries") or ():
        if os.path.lexists(p):
            raise RuntimeError(f"canary path visible inside the sandbox: {p}")
    try:
        with open("/.cth_probe", "w"):
            pass
    except OSError:
        pass
    else:
        raise RuntimeError("the sandbox root is writable")
    extra = sorted(set(os.environ) - set(spec["env_keys"]))
    if extra:
        raise RuntimeError(f"unexpected environment keys {extra}")
    if not os.access(spec["python"], os.X_OK) or not os.path.isfile("/hook/runner.py"):
        raise RuntimeError("the interpreter or the runner is not visible inside the sandbox")
    lim = spec["limits"]
    if resource.getrlimit(resource.RLIMIT_AS)[1] != int(lim["mem_mb"]) * 1024 * 1024:
        raise RuntimeError("address-space limit not in force")


def main(argv: list[str]) -> int:
    spec = json.loads(argv[1])
    status = os.fdopen(int(spec["status_fd"]), "w")
    try:
        build_root(spec)
        drop_privileges(int(spec["uid"]), int(spec["gid"]))
        apply_rlimits(spec["limits"])
        os.umask(0o077)
        verify(spec)
    except BaseException as e:  # noqa: BLE001 — any failure is our infra fault
        status.write(f"FAIL {type(e).__name__}: {str(e)[:300]}\n")
        status.flush()
        return FAIL_RC
    status.write("OK\n")
    status.close()
    py = spec["python"]
    os.execve(py, [py, "-I", "/hook/runner.py", "/hook/tree"], dict(os.environ))
    return FAIL_RC  # pragma: no cover — execve does not return


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
