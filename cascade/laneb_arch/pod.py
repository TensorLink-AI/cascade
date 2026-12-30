"""Box <-> judge pod: the rental interface and the ssh transport (box side,
stdlib only).

Policy (owner 2026-12-03 + PLAN §5, security audit 2026-12-08):

* one Lium pod per JOB, rented on demand, terminated right after the job
  (success, fault or crash; a restart terminates any pod the ledger still
  records as alive) — never reused, never standing, never the lane D eval
  pod, never the validator box; GPU = Lium only;
* the pinned SKU (``laneb_arch.toml pod_sku``, sm_80 / sm_89 for torch
  2.4.1+cu124) and the pinned image digest;
* ZERO credentials on the pod: the box pushes only the release code (git
  bundle of the release HEAD), the job request (histories, never targets),
  the bar checkpoint(s) and the entry files; the pod reaches nothing;
* the box pulls ``reply.json`` + ``forecasts.npz`` only, then deletes the
  entry, king and request files from the pod (:meth:`Transport.scrub`,
  owner 2026-12-26) before it terminates it.

Renting is an injected :class:`PodProvider` (this build ships no live
provider and rents nothing; the Lium adapter is wired by the operator).
"""

from __future__ import annotations

import json
import shlex
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

SSH_OPTIONS = ("-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
               "-o", "UserKnownHostsFile=/dev/null",      # Lium reuses ip:port (2026-09-15)
               "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=20",
               "-o", "ConnectTimeout=20")
REMOTE_ROOT = "/workspace/laneb_arch"
# owner 2026-12-26: what Transport.scrub removes before a pod is terminated —
# the job dirs under REMOTE_ROOT (``bench``: bench_entry_drive's) and the
# sandbox / base-model stages under /tmp (sandbox.SANDBOX_STAGE,
# pod_job.BASE_STAGE defaults; globs, left unquoted)
SCRUB_DIRS = ("req", "out", "bench", "score", "score_out")   # score: 2026-12-30
SCRUB_STAGE_GLOBS = ("/tmp/_laneb_arch_*", "/tmp/laneb-base-*")


class PodInfraError(RuntimeError):
    """Rental / ssh / transfer failure: provably ours, retried."""


@dataclass(frozen=True)
class PodHandle:
    pod_id: str
    host: str
    port: int
    user: str = "root"
    key_paths: tuple[str, ...] = ("/root/.ssh/id_ed25519", "/root/.ssh/lium_cascade_ed25519")
    # the GPU type actually rented ("" = unknown: the handshake then expects
    # ``pod_sku``). The ladder may land a fallback type; the handshake checks
    # the pod against THIS, so a fallback pod is not refused as a mismatch.
    sku: str = ""

    def record(self) -> dict:
        d = asdict(self)
        d["key_paths"] = list(self.key_paths)
        return d

    @classmethod
    def from_record(cls, d: dict) -> PodHandle:
        return cls(pod_id=str(d["pod_id"]), host=str(d["host"]), port=int(d["port"]),
                   user=str(d.get("user") or "root"),
                   key_paths=tuple(d.get("key_paths") or cls.key_paths),
                   sku=str(d.get("sku") or ""))


class PodProvider(Protocol):
    def rent(self, *, sku: str, image: str, label: str) -> PodHandle: ...

    def terminate(self, pod_id: str) -> None: ...


Runner = Callable[..., subprocess.CompletedProcess]


class Transport:
    """ssh / tar transport to one pod. ``run`` is ``subprocess.run`` (tests
    inject a fake)."""

    def __init__(self, pod: PodHandle, *, run: Runner = subprocess.run,
                 remote_root: str = REMOTE_ROOT) -> None:
        self.pod = pod
        self._run = run
        self.remote_root = remote_root

    def _ssh_argv(self, remote_cmd: str) -> list[str]:
        argv = ["ssh", *SSH_OPTIONS, "-p", str(self.pod.port)]
        for k in self.pod.key_paths:
            argv += ["-i", k]
        return [*argv, f"{self.pod.user}@{self.pod.host}", remote_cmd]

    def ssh(self, remote_cmd: str, *, timeout: float, input_bytes: bytes | None = None
            ) -> subprocess.CompletedProcess:
        try:
            out = self._run(self._ssh_argv(remote_cmd), input=input_bytes, capture_output=True,
                            timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise PodInfraError(f"ssh: {type(e).__name__}") from e
        if out.returncode != 0:
            raise PodInfraError(f"ssh rc={out.returncode}")
        return out

    def hello(self) -> dict:
        out = self.ssh(f"cd {self.remote_root}/code && .venv/bin/python -P -m "
                       "cascade.laneb_arch.pod_job hello", timeout=180)
        try:
            return json.loads(out.stdout.decode().strip().splitlines()[-1])
        except (ValueError, IndexError) as e:
            raise PodInfraError("hello unparseable") from e

    def push_code(self, bundle: bytes, head: str) -> None:
        """The release code as a git bundle checked out at ``head`` (the
        handshake then proves the tree)."""
        r = shlex.quote(self.remote_root)
        cmd = (f"mkdir -p {r} && cat > {r}/code.bundle && rm -rf {r}/code.git && "
               f"git clone -q --no-checkout {r}/code.bundle {r}/code.git && "
               f"git -C {r}/code.git checkout -q {shlex.quote(head)} && "
               f"mkdir -p {r}/code && cp -a {r}/code.git/. {r}/code/ && "
               f"(test -x {r}/code/.venv/bin/python || ln -s /opt/cascade/.venv {r}/code/.venv)")
        self.ssh(cmd, timeout=600, input_bytes=bundle)

    def push_dir(self, local: Path, remote_name: str) -> None:
        """``local`` streamed as tar straight into the pod (``tar | ssh``):
        never held in box memory. A job dir carries two ~2.5 GB weight files
        (the lane D king + the entry); buffering them OOMs the 7 GB box."""
        self._push_tar(local, remote_name)

    def push_score(self, local: Path) -> None:
        """Owner 2026-12-30 (:mod:`.pod_scores`): the targets + score request,
        pushed to ``score/`` only AFTER the job's forecasts were pulled."""
        self._push_tar(local, "score")

    def _push_tar(self, local: Path, remote_name: str) -> None:
        r = shlex.quote(f"{self.remote_root}/{remote_name}")
        remote = self._ssh_argv(f"rm -rf {r} && mkdir -p {r} && tar -C {r} -xf -")
        pipe = (f"set -o pipefail; tar -C {shlex.quote(str(local))} -cf - . | "
                f"{shlex.join(remote)}")
        try:
            out = self._run(["bash", "-c", pipe], capture_output=True, timeout=1800)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise PodInfraError(f"push_dir: {type(e).__name__}") from e
        if out.returncode != 0:
            raise PodInfraError(f"push_dir rc={out.returncode}")

    def ssh_argv(self, remote_cmd: str) -> list[str]:
        """The ssh argv that runs ``remote_cmd`` on this pod (for a pipe)."""
        return self._ssh_argv(remote_cmd)

    def _pipe(self, pipe: str, *, timeout: float, what: str) -> None:
        try:
            out = self._run(["bash", "-c", pipe], capture_output=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise PodInfraError(f"{what}: {type(e).__name__}") from e
        if out.returncode != 0:
            tail = (out.stderr or b"")[-300:]
            tail = tail.decode("utf-8", "replace") if isinstance(tail, bytes) else str(tail)
            raise PodInfraError(f"{what} rc={out.returncode}: {tail.strip()}")

    def push_code_stream(self, release_root: Path, head: str, *, timeout: float = 900) -> None:
        """:meth:`push_code` with the git bundle streamed (``git bundle |
        ssh``), never held in box memory (owner 2026-12-26: the bench driver
        runs beside the validator on the 7.9 GB box)."""
        r = shlex.quote(self.remote_root)
        cmd = (f"mkdir -p {r} && cat > {r}/code.bundle && rm -rf {r}/code.git && "
               f"git clone -q --no-checkout {r}/code.bundle {r}/code.git && "
               f"git -C {r}/code.git checkout -q {shlex.quote(head)} && "
               f"mkdir -p {r}/code && cp -a {r}/code.git/. {r}/code/ && "
               f"(test -x {r}/code/.venv/bin/python || ln -s /opt/cascade/.venv {r}/code/.venv)")
        bundle = shlex.join(["git", "-C", str(release_root), "bundle", "create", "-", "HEAD"])
        self._pipe(f"set -o pipefail; {bundle} | {shlex.join(self._ssh_argv(cmd))}",
                   timeout=timeout, what="push_code")

    def push_stream(self, source_argv: list[str], remote_name: str, *,
                    timeout: float = 3600) -> None:
        """Unpack the tar stream ``source_argv`` writes on stdout (a local
        ``tar -cf -`` or an ssh to another host running one) into
        ``<remote_root>/<remote_name>``: ``source | ssh pod tar -x``, nothing
        staged on the box disk or held in its memory."""
        r = shlex.quote(f"{self.remote_root}/{remote_name}")
        remote = self._ssh_argv(f"rm -rf {r} && mkdir -p {r} && tar -C {r} -xf -")
        self._pipe(f"set -o pipefail; {shlex.join(source_argv)} | {shlex.join(remote)}",
                   timeout=timeout, what=f"push {remote_name}")

    def fetch_file(self, remote_path: str, local: Path, *, timeout: float = 600) -> None:
        """``remote_path`` (relative to ``remote_root``) streamed into
        ``local`` (``ssh cat > file``; never in box memory)."""
        p = shlex.quote(f"{self.remote_root}/{remote_path}")
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_name(local.name + ".part")
        try:
            with tmp.open("wb") as fh:
                out = self._run(self._ssh_argv(f"cat {p}"), stdout=fh,
                                stderr=subprocess.PIPE, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as e:
            tmp.unlink(missing_ok=True)
            raise PodInfraError(f"fetch {remote_path}: {type(e).__name__}") from e
        if out.returncode != 0:
            tmp.unlink(missing_ok=True)
            raise PodInfraError(f"fetch {remote_path} rc={out.returncode}")
        tmp.replace(local)

    def run_job(self, *, timeout: float) -> None:
        r = self.remote_root
        self.ssh(f"cd {r}/code && .venv/bin/python -P -m cascade.laneb_arch.pod_job run "
                 f"--req {r}/req --out {r}/out", timeout=timeout)

    def run_score(self, *, timeout: float) -> None:
        """Owner 2026-12-30 (:mod:`.pod_scores`): the trusted parent scores
        every window of the pulled job against the targets the box pushed to
        ``score/`` (after the pull) into ``score_out/scores.npz``."""
        r = self.remote_root
        self.ssh(f"cd {r}/code && .venv/bin/python -P -m cascade.laneb_arch.pod_job score "
                 f"--req {r}/req --out {r}/out --score {r}/score --dest {r}/score_out",
                 timeout=timeout)

    def scrub_command(self) -> str:
        """The remote command :meth:`scrub` runs: the job request (entry,
        king and reference files, histories), the job output, the bench dir
        and every sandbox / base-model stage the job left under ``/tmp``."""
        r = self.remote_root
        dirs = " ".join(shlex.quote(f"{r}/{d}") for d in SCRUB_DIRS)
        return f"rm -rf {dirs} {' '.join(SCRUB_STAGE_GLOBS)}"

    def scrub(self, *, timeout: float = 120) -> None:
        """Owner 2026-12-26 (a third-party Lium host can copy what it holds):
        delete the entry and any private king files from the pod right after
        the pull, before it is terminated (belt and braces: the pod is
        terminated anyway, but a terminate can fail and leave it running)."""
        self.ssh(self.scrub_command(), timeout=timeout)

    def pull(self, local: Path, *, timeout: float = 1800) -> None:
        """The job's ``reply.json`` and forecast files, streamed ``ssh tar |
        tar -x`` straight onto the box disk (2026-12-29 dry run, box memory:
        the whole tar used to be held in memory first). Only ``reply.json``
        and ``*.npz`` members are extracted, and anything else in ``local``
        is refused; the ssh's own exit status decides (a missing optional
        member only makes the local tar complain)."""
        r = shlex.quote(f"{self.remote_root}/out")
        # owner 2026-12-28 ~23:40 (.disguise shadow): the shadow launches'
        # forecasts travel in their own optional file
        remote = self._ssh_argv(f"tar -C {r} -cf - reply.json $(test -f {r}/forecasts.npz && "
                                f"echo forecasts.npz) $(test -f {r}/shadow_dis.npz && "
                                "echo shadow_dis.npz)")
        local.mkdir(parents=True, exist_ok=True)
        untar = ["tar", "-C", str(local), "-xf", "-", "--no-same-owner",
                 "--no-same-permissions", "--wildcards", "reply.json", "*.npz"]
        pipe = (f"{shlex.join(remote)} | {shlex.join(untar)}; "
                'exit "${PIPESTATUS[0]}"')
        try:
            out = self._run(["bash", "-c", pipe], capture_output=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise PodInfraError(f"pull: {type(e).__name__}") from e
        if out.returncode != 0:
            raise PodInfraError(f"ssh rc={out.returncode}")
        if not (local / "reply.json").is_file():
            raise PodInfraError("pull: no reply.json")
        names = sorted(p.name for p in local.iterdir())
        if any(n not in ("reply.json", "forecasts.npz", "shadow_dis.npz") for n in names):
            raise PodInfraError(f"pull: unexpected files {names}")


def release_bundle(release_root: Path, *, run: Runner = subprocess.run) -> tuple[bytes, str]:
    """``(git bundle bytes, HEAD)`` of the box's release tree."""
    head = run(["git", "-C", str(release_root), "rev-parse", "HEAD"], capture_output=True,
               text=True, check=False)
    b = run(["git", "-C", str(release_root), "bundle", "create", "-", "HEAD"],
            capture_output=True, check=False)
    if head.returncode != 0 or b.returncode != 0:
        raise PodInfraError("cannot bundle the release tree")
    return b.stdout, head.stdout.strip()
