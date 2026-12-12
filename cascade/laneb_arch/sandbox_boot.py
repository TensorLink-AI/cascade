"""Track A sandbox BOOT (trusted; stdlib only). Runs on the judge pod as::

    unshare --net --mount --pid --ipc --uts --fork --kill-child -- \\
        <python> -I -S sandbox_boot.py <spec json>

The lane C train-hook boot (branch private-lanec-trainhook-20261206,
``cascade/trainer/train_hook_boot.py``), reused step for step, plus the
GPU access of the ``stream_gpu`` profile (``cascade/trainer/sandbox.py``):

1. every mount private; a new root on a small tmpfs holding ONLY read-only
   binds of the system library dirs and the Python install, the job dir
   (``/job``: runner, spec, release code, model dir — read-only), the NVIDIA
   device nodes (``/dev/nvidia*``, the only writable device binds besides
   ``/dev/{null,zero,random,urandom}``), a read-only ``/sys``, a fresh
   ``/proc`` and a size-capped ``noexec`` ``/tmp``; no home dirs, no keys,
   no eval data, no targets;
2. the root remounted read-only, ``chroot``, drop to ``nobody`` with no
   supplementary groups and ``no_new_privs``;
3. rlimits: CPU seconds, file size, processes, open files, no core dumps —
   and the address-space limit only in the CPU profile (torch reserves huge
   VA for CUDA, exactly why ``stream_gpu`` drops RLIMIT_AS); in the GPU
   profile resident memory is bounded by the parent's RSS watchdog (and a
   systemd scope where the pod has one) and GPU memory by the runner's
   ``max_memory_allocated`` cap;
4. VERIFY: non-root uid, a TCP connect fails, canary paths invisible, ``/``
   not writable, the environment is exactly the allow-list; only then ``OK``
   on the status fd and ``exec`` of the runner.

Any failure before ``OK`` exits 97 with ``FAIL <reason>``: our
infrastructure fault (no miner code has run), never the miner's.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import resource
import socket
import struct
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
# statvfs f_flag -> mount flag. Inside a user namespace (Lium sysbox-style
# pods: uid_map 0 165536) the kernel LOCKS a source mount's nosuid / nodev /
# noexec / rdonly / atime flags: a bind remount that drops one is EPERM
# (2026-12-10 e2e: /dev/null on a nosuid,noexec devtmpfs). Every remount
# keeps them (bubblewrap does the same).
_ST_TO_MS = ((os.ST_RDONLY, MS_RDONLY), (os.ST_NOSUID, MS_NOSUID), (os.ST_NODEV, MS_NODEV),
             (os.ST_NOEXEC, MS_NOEXEC), (os.ST_NOATIME, MS_NOATIME),
             (os.ST_NODIRATIME, MS_NODIRATIME), (os.ST_RELATIME, MS_RELATIME))


def locked_flags(path: str) -> int:
    """The mount flags of the mount holding ``path`` that a bind remount
    must keep (0 when unreadable)."""
    try:
        f = os.statvfs(path).f_flag
    except OSError:
        return 0
    return sum(ms for st, ms in _ST_TO_MS if f & st)
PR_SET_NO_NEW_PRIVS = 38
FAIL_RC = 97
# The minimum CUDA needs: the control node, UVM and ONE GPU (spec gpu_index).
GPU_CONTROL_NODES = ("/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools")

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
        link = os.path.join(root, dst.lstrip("/"))
        os.makedirs(os.path.dirname(link), mode=0o755, exist_ok=True)
        if not os.path.lexists(link):
            os.symlink(os.readlink(src), link)
        return
    t = _target(root, dst, is_dir=os.path.isdir(src))
    _mount(src, t, None, MS_BIND | (MS_REC if os.path.isdir(src) else 0))
    flags = MS_REMOUNT | MS_BIND | MS_NOSUID | (MS_RDONLY if ro else 0) | (0 if dev else MS_NODEV)
    _mount(None, t, None, flags | locked_flags(src))


def gpu_devices(index: int = 0) -> list[str]:
    """``/dev/nvidia<index>`` + the control / UVM nodes that exist (pure
    apart from the existence checks). Never ``nvidia-modeset``, never the
    other GPUs."""
    nodes = [f"/dev/nvidia{int(index)}", *GPU_CONTROL_NODES]
    return [n for n in nodes if os.path.exists(n)]


def build_root(spec: dict) -> None:
    root = spec["root"]
    _mount(None, "/", None, MS_REC | MS_PRIVATE)
    _mount("tmpfs", root, "tmpfs", MS_NOSUID | MS_NODEV, "size=8m,mode=0755")
    for src, dst in spec["ro_binds"]:
        if os.path.lexists(src):
            _bind(root, src, dst, ro=True)
    for dev in ("/dev/null", "/dev/zero", "/dev/random", "/dev/urandom"):
        _bind(root, dev, dev, ro=False, dev=True)
    if spec.get("gpu"):
        devs = gpu_devices(int(spec.get("gpu_index", 0)))
        if f"/dev/nvidia{int(spec.get('gpu_index', 0))}" not in devs or "/dev/nvidiactl" not in devs:
            raise RuntimeError("the GPU / control device node is missing")
        for dev in devs:
            _bind(root, dev, dev, ro=False, dev=True)
        if os.path.isdir("/sys"):
            _bind(root, "/sys", "/sys", ro=True)
    _bind(root, spec["job_dir"], "/job", ro=True)
    _mount(None, os.path.join(root, "job"), None,
           MS_REMOUNT | MS_BIND | MS_RDONLY | MS_NOSUID | MS_NODEV | MS_NOEXEC
           | locked_flags(spec["job_dir"]))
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


def apply_rlimits(lim: dict, *, gpu: bool) -> None:
    mb = 1024 * 1024
    pairs = [(resource.RLIMIT_CPU, int(lim["cpu_seconds"])),
             (resource.RLIMIT_FSIZE, int(lim["fsize_mb"]) * mb),
             (resource.RLIMIT_NPROC, int(lim["nproc"])),
             (resource.RLIMIT_NOFILE, int(lim["nofile"])),
             (resource.RLIMIT_CORE, 0)]
    if not gpu:
        pairs.append((resource.RLIMIT_AS, int(lim["mem_mb"]) * mb))
    for name, val in pairs:
        resource.setrlimit(name, (val, val))


# ── seccomp (security audit 2026-12-08, item 6) ─────────────────────────────
#
# A deny-list filter on top of the namespaces: kernel-attack-surface and
# escape syscalls return EPERM; non-x86_64 / x32 syscalls kill the process;
# AF_INET / AF_INET6 / AF_PACKET / AF_NETLINK sockets return EPERM (the
# network namespace already has no route; this is depth).

PR_SET_SECCOMP = 22
SECCOMP_MODE_FILTER = 2
AUDIT_ARCH_X86_64 = 0xC000003E
X32_SYSCALL_BIT = 0x40000000
RET_ALLOW = 0x7FFF0000
RET_KILL_PROCESS = 0x80000000
RET_ERRNO_EPERM = 0x00050000 | 1
SYS_SOCKET = 41
DENIED_SOCKET_FAMILIES = (2, 10, 16, 17)     # AF_INET, AF_INET6, AF_NETLINK, AF_PACKET
DENIED_SYSCALLS = {
    "ptrace": 101, "pivot_root": 155, "chroot": 161, "acct": 163, "settimeofday": 164,
    "mount": 165, "umount2": 166, "swapon": 167, "swapoff": 168, "reboot": 169,
    "sethostname": 170, "setdomainname": 171, "iopl": 172, "ioperm": 173,
    "init_module": 175, "delete_module": 176, "kexec_load": 246, "add_key": 248,
    "request_key": 249, "keyctl": 250, "unshare": 272, "perf_event_open": 298,
    "name_to_handle_at": 303, "open_by_handle_at": 304, "setns": 308,
    "process_vm_readv": 310, "process_vm_writev": 311, "finit_module": 313,
    "kexec_file_load": 320, "bpf": 321, "userfaultfd": 323, "io_uring_setup": 425,
    "io_uring_enter": 426, "io_uring_register": 427, "fsopen": 430, "fsmount": 432,
    "move_mount": 429, "open_tree": 428,
}
_LD_ABS_W, _JEQ_K, _JGE_K, _RET_K = 0x20, 0x15, 0x35, 0x06


def seccomp_program() -> list[tuple[int, int, int, int]]:
    """The BPF program as ``(code, jt, jf, k)`` tuples (pure; unit-tested
    with an interpreter). Layout: arch check, x32 check, the socket family
    check, one JEQ per denied syscall, then the three return slots."""
    denied = sorted(DENIED_SYSCALLS.values())
    n_fam = len(DENIED_SOCKET_FAMILIES)
    body: list[tuple[int, int, int, int]] = []
    # returns live at the end: [ALLOW, ERRNO, KILL]
    head = 4                                   # ld arch, jeq arch, ld nr, jge x32
    sock = 1 + 1 + n_fam                       # jeq socket, ld arg0, n_fam jeqs
    total = head + sock + 1 + len(denied) + 3  # + re-load nr
    errno, kill = total - 2, total - 1          # total - 3 is ALLOW (the fall-through)

    def jump(i: int, target: int) -> int:
        off = target - i - 1
        if not 0 <= off <= 255:
            raise ValueError("seccomp program too long for a short jump")
        return off

    body.append((_LD_ABS_W, 0, 0, 4))                                   # 0 arch
    body.append((_JEQ_K, 0, jump(1, kill), AUDIT_ARCH_X86_64))          # 1
    body.append((_LD_ABS_W, 0, 0, 0))                                   # 2 nr
    body.append((_JGE_K, jump(3, kill), 0, X32_SYSCALL_BIT))            # 3
    i = len(body)
    reload_at = head + sock
    body.append((_JEQ_K, 0, jump(i, reload_at), SYS_SOCKET))            # socket?
    body.append((_LD_ABS_W, 0, 0, 16))                                  # args[0] (low 32)
    for fam in DENIED_SOCKET_FAMILIES:
        i = len(body)
        body.append((_JEQ_K, jump(i, errno), 0, fam))
    i = len(body)
    # not a denied family: fall to the reload, which re-reads nr (not socket
    # any more by value, so it ends at ALLOW unless denied)
    body.append((_LD_ABS_W, 0, 0, 0))                                   # reload nr
    assert i == reload_at
    for nr in denied:
        i = len(body)
        body.append((_JEQ_K, jump(i, errno), 0, nr))
    body += [(_RET_K, 0, 0, RET_ALLOW), (_RET_K, 0, 0, RET_ERRNO_EPERM),
             (_RET_K, 0, 0, RET_KILL_PROCESS)]
    assert len(body) == total
    return body


def install_seccomp() -> None:
    prog = seccomp_program()
    raw = b"".join(struct.pack("<HBBI", *ins) for ins in prog)
    buf = ctypes.create_string_buffer(raw, len(raw))

    class _Fprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]
    fprog = _Fprog(len(prog), ctypes.cast(buf, ctypes.c_void_p))
    if _libc.prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ctypes.byref(fprog), 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_SECCOMP)")


def verify(spec: dict) -> None:
    if os.getuid() == 0 or os.geteuid() == 0 or os.getuid() != int(spec["uid"]):
        raise RuntimeError("still root after the privilege drop")
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    except OSError:
        s = None                         # seccomp refused the socket: no network
    if s is not None:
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
        with open("/.lba_probe", "w"):
            pass
    except OSError:
        pass
    else:
        raise RuntimeError("the sandbox root is writable")
    try:
        with open("/job/.lba_probe", "w"):
            pass
    except OSError:
        pass
    else:
        raise RuntimeError("the job dir is writable")
    extra = sorted(set(os.environ) - set(spec["env_keys"]))
    if extra:
        raise RuntimeError(f"unexpected environment keys {extra}")
    if not os.access(spec["python"], os.X_OK) or not os.path.isfile("/job/runner.py"):
        raise RuntimeError("the interpreter or the runner is not visible inside the sandbox")
    if resource.getrlimit(resource.RLIMIT_CPU)[1] != int(spec["limits"]["cpu_seconds"]):
        raise RuntimeError("CPU limit not in force")
    try:
        socket.socket(socket.AF_INET6, socket.SOCK_STREAM).close()
    except OSError:
        pass
    else:
        raise RuntimeError("seccomp filter not in force (AF_INET6 socket allowed)")


def main(argv: list[str]) -> int:  # pragma: no cover — runs on the pod as root only
    spec = json.loads(argv[1])
    status = os.fdopen(int(spec["status_fd"]), "w")
    try:
        build_root(spec)
        drop_privileges(int(spec["uid"]), int(spec["gid"]))
        apply_rlimits(spec["limits"], gpu=bool(spec.get("gpu")))
        os.umask(0o077)
        install_seccomp()
        verify(spec)
    except BaseException as e:  # noqa: BLE001 — any failure is our infra fault
        status.write(f"FAIL {type(e).__name__}: {str(e)[:300]}\n")
        status.flush()
        return FAIL_RC
    status.write("OK\n")
    status.close()
    py = spec["python"]
    os.execve(py, [py, "-I", "/job/runner.py"], dict(os.environ))
    return FAIL_RC


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
