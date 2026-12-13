"""MarketCast train hooks — the sealed child's BOOT (trusted; stdlib only).

Run by :func:`cascade.trainer.train_hook.launch_child` as::

    [systemd-run --scope -p MemoryMax=…] unshare --net --mount --pid --ipc \\
        --uts --fork --kill-child -- <python> -I -S train_hook_boot.py <spec json>

so it starts as root inside FRESH network / mount / pid / ipc / uts
namespaces (the network namespace has only a downed loopback: no route
anywhere). Before any miner code exists in the process it:

1. makes every mount private (nothing propagates back to the host);
2. builds a new root on a small tmpfs holding ONLY the spec's binds —
   read-only: the system library dirs, the Python install, cascade, the
   private job dir (``/job``: base weights, recipe tree) and the clipped
   training snapshot (``/snap``); writable: the one output dir (``/out``) —
   the spec's device nodes (``/dev/null`` … and, in the GPU profile, the
   ``/dev/nvidia*`` nodes), a fresh ``/proc`` (this pid namespace only) and
   a size-capped writable ``/tmp``; no home dirs, no work root, no keys, no
   eval data;
3. remounts that root read-only, ``chroot``s into it and drops to the
   unprivileged uid/gid (``nobody``) with no supplementary groups and
   ``no_new_privs`` set;
4. applies the rlimits (CPU seconds, file size, processes, open files, no
   core dumps; the address space only when ``mem_mb`` > 0 — the GPU profile
   leaves it to the memory scope, as the generator sandbox does);
5. VERIFIES the result — non-root uid, a TCP connect fails, the canary paths
   are invisible, ``/`` is not writable, the environment is exactly the
   allowlist, the interpreter and job are visible — and only then writes
   ``OK`` on the status fd (kept open for the child's own ``READY``) and
   ``exec``s the spec's ``exec_argv``.

Any failure before the ``OK`` exits 97 with ``FAIL <reason>``: OUR
infrastructure fault (``sandbox_isolation_unavailable``), never the
miner's — no miner code has run yet. There is no degraded mode.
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
MS_NOATIME = 1024
MS_NODIRATIME = 2048
MS_RELATIME = 1 << 21
MS_STRICTATIME = 1 << 24
PR_SET_NO_NEW_PRIVS = 38
# per-mount flags a bind remount must carry over: inside a container the
# kernel LOCKS them on the source mount (clearing one = EPERM)
_KEEP = {"ro": MS_RDONLY, "nosuid": MS_NOSUID, "nodev": MS_NODEV, "noexec": MS_NOEXEC,
         "noatime": MS_NOATIME, "nodiratime": MS_NODIRATIME, "relatime": MS_RELATIME,
         "strictatime": MS_STRICTATIME}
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


# binds whose per-mount flags could not be changed (a FUSE source such as a
# Lium pod's gocryptfs /root refuses MS_REMOUNT|MS_BIND with ENOENT / EPERM):
# kept only when the mount already carries nosuid + nodev, and for a
# read-only bind only when :func:`verify` proves it is not writable by the
# unprivileged child (permission-enforced read-only)
SOFT_RO: list[str] = []


def _mount_opts(path: str) -> set[str]:
    """The per-mount options of the mount at ``path`` (mountinfo field 6)."""
    want = os.path.realpath(path)
    found: set[str] = set()
    with open("/proc/self/mountinfo") as f:
        for line in f:
            parts = line.split()
            if len(parts) > 5 and parts[4].replace("\\040", " ") == want:
                found = set(parts[5].split(","))      # the last (topmost) mount wins
    return found


def _bind(root: str, src: str, dst: str, *, ro: bool, dev: bool = False) -> None:
    if os.path.islink(src) and src == dst:
        # e.g. /bin -> usr/bin on a merged-/usr system: keep the link
        link = os.path.join(root, dst.lstrip("/"))
        os.makedirs(os.path.dirname(link), mode=0o755, exist_ok=True)
        if not os.path.lexists(link):
            os.symlink(os.readlink(src), link)
        return
    t = _target(root, dst, is_dir=os.path.isdir(src))
    # recursive: a GPU container injects the driver libraries (libcuda …) as
    # file bind mounts INSIDE /usr; a plain bind would show their empty
    # placeholders. Submounts keep their own (container-locked) flags.
    _mount(src, t, None, MS_BIND | MS_REC)
    flags = MS_REMOUNT | MS_BIND | MS_NOSUID | (MS_RDONLY if ro else 0) | (0 if dev else MS_NODEV)
    for opt in _mount_opts(t):
        flags |= _KEEP.get(opt, 0)
    try:
        _mount(None, t, None, flags)
    except OSError:
        opts = _mount_opts(t)
        if dev or "nosuid" not in opts or "nodev" not in opts:
            raise
        if ro and "ro" not in opts:
            SOFT_RO.append(dst)


def build_root(spec: dict) -> None:
    root = spec["root"]
    _mount(None, "/", None, MS_REC | MS_PRIVATE)
    _mount("tmpfs", root, "tmpfs", MS_NOSUID | MS_NODEV, "size=8m,mode=0755")
    required = set(spec.get("required") or ())
    for src, dst, ro in spec["binds"]:
        if os.path.lexists(src):
            _bind(root, src, dst, ro=bool(ro))
        elif src in required:
            raise RuntimeError(f"bind source {src} for {dst} does not exist")
    for dev in spec["devices"]:
        _bind(root, dev, dev, ro=False, dev=True)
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
    """Every limit given is REQUIRED (a limit the kernel refuses fails the
    boot); ``mem_mb`` 0 = no address-space cap (the GPU profile)."""
    mb = 1024 * 1024
    limits = [
        (resource.RLIMIT_CPU, int(lim["cpu_seconds"])),
        (resource.RLIMIT_FSIZE, int(lim["fsize_mb"]) * mb),
        (resource.RLIMIT_NPROC, int(lim["nproc"])),
        (resource.RLIMIT_NOFILE, int(lim["nofile"])),
        (resource.RLIMIT_CORE, 0),
    ]
    if int(lim.get("mem_mb", 0) or 0) > 0:
        limits.insert(0, (resource.RLIMIT_AS, int(lim["mem_mb"]) * mb))
    for name, val in limits:
        resource.setrlimit(name, (val, val))


def verify(spec: dict) -> None:
    """Refuse to start the child unless the isolation actually holds."""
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
    for p in spec.get("must_see") or ():
        if not os.path.exists(p):
            raise RuntimeError(f"{p} is not visible inside the sandbox")
    for d in SOFT_RO:
        _verify_not_writable(d)
    lim = spec["limits"]
    want = int(lim.get("mem_mb", 0) or 0)
    if want and resource.getrlimit(resource.RLIMIT_AS)[1] != want * 1024 * 1024:
        raise RuntimeError("address-space limit not in force")
    if resource.getrlimit(resource.RLIMIT_CPU)[1] != int(lim["cpu_seconds"]):
        raise RuntimeError("cpu limit not in force")


def _verify_not_writable(top: str, limit: int = 200_000) -> None:
    """A read-only bind the kernel would not flag read-only: as the
    unprivileged child, nothing under ``top`` may be writable."""
    probe = os.path.join(top, ".cth_probe")
    try:
        with open(probe, "w"):
            pass
    except OSError:
        pass
    else:
        raise RuntimeError(f"read-only bind {top} is writable")
    n = 0
    for d, dirs, files in os.walk(top):
        for name in [*dirs, *files]:
            p = os.path.join(d, name)
            n += 1
            if n > limit:
                raise RuntimeError(f"read-only bind {top}: too many entries to verify")
            if not os.path.islink(p) and os.access(p, os.W_OK):
                raise RuntimeError(f"read-only bind {top}: {p} is writable")
    if os.access(top, os.W_OK):
        raise RuntimeError(f"read-only bind {top} is writable")


def main(argv: list[str]) -> int:
    spec = json.loads(argv[1])
    fd = int(spec["status_fd"])
    try:
        build_root(spec)
        drop_privileges(int(spec["uid"]), int(spec["gid"]))
        apply_rlimits(spec["limits"])
        os.umask(0o077)
        verify(spec)
    except BaseException as e:  # noqa: BLE001 — any failure is our infra fault
        os.write(fd, f"FAIL {type(e).__name__}: {str(e)[:300]}\n".encode())
        return FAIL_RC
    os.write(fd, b"OK\n")
    argv2 = list(spec["exec_argv"])
    os.execve(argv2[0], argv2, dict(os.environ))
    return FAIL_RC  # pragma: no cover — execve does not return


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
