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

Transport hardening (2026-12-31: 5 of 9 jobs since 03:14 UTC lost ~1 h of
finished GPU work each to ``pull: TimeoutExpired`` at 0.7-1.4 MB/s,
``ssh: TimeoutExpired`` on the blocking run ssh, or ``ssh rc=255``):

* the job runs DETACHED (:meth:`Transport.run_job`): one launch guarded by an
  atomic ``mkdir`` lock (a re-sent launch never starts a second run), then
  short polls for its exit code; an ssh drop no longer kills the run;
* the pull (:meth:`Transport.pull`) states each file's size + sha256 on the
  pod first, then fetches it in resumable byte-range chunks sized to the
  bytes (floor :data:`PULL_MIN_RATE_BPS`), retried on the same pod and
  verified against the pod's statement;
* idempotent commands (hello, the pushes, fetch_file, the manifest, the
  polls) retry a connection failure (rc 255 / OSError) with backoff; the
  short ones a timeout too. NOT repeated: the job itself (only via the
  locked launch) and the pod's ``score`` step (its failure already falls
  back to box scoring). The scrub stays single-shot: it never delays the
  terminate.

Renting is an injected :class:`PodProvider` (this build ships no live
provider and rents nothing; the Lium adapter is wired by the operator).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shlex
import subprocess
import time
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
SCRUB_DIRS = ("req", "out", "bench", "score", "score_out",   # score: 2026-12-30
              "run")                                         # run: 2026-12-31
SCRUB_STAGE_GLOBS = ("/tmp/_laneb_arch_*", "/tmp/laneb-base-*")

_log = logging.getLogger("cascade.laneb_arch.pod")

# 2026-12-31 transport hardening (module docstring)
SSH_TRIES = 3                          # one command, on the same pod
SSH_BACKOFF_S = (30.0, 90.0)           # between the tries: ~2 min + the timeouts
RUN_DIR = "run"                        # the detached job's lock dir, exit code, log
RUN_POLL_S = 30.0
RUN_POLL_TIMEOUT_S = 60.0
RUN_POLL_FAILURES = 10                 # consecutive unreachable polls before infra
PULL_FILES = ("reply.json", "forecasts.npz", "shadow_dis.npz",
              "materialised.safetensors")   # the allowlist (the last: hardening only)
PULL_MIN_RATE_BPS = 500_000            # under 2026-12-31's slowest pod (0.7 MB/s)
PULL_CHUNK_BYTES = 128 << 20           # one resumable range read
PULL_CHUNK_SLACK_S = 60.0
PULL_SLACK_S = 300.0                   # + bytes / PULL_MIN_RATE_BPS = the pull's bound
PULL_TRIES = 4                         # consecutive chunk failures without progress
PULL_BACKOFF_S = (10.0, 30.0, 60.0)
PULL_MAX_BYTES = 64 << 30              # a stated size past this is refused
MANIFEST_TIMEOUT_S = 300.0
SLOW_PULL_AFTER_S = 120.0              # log a host under SLOW_PULL_BPS past this
SLOW_PULL_BPS = 5_000_000
_SHA_RE = re.compile(r"[0-9a-f]{64}")


class PodInfraError(RuntimeError):
    """Rental / ssh / transfer failure: provably ours, retried.

    ``kind`` (2026-12-31): ``"conn"`` (ssh rc 255 / OSError) or ``"timeout"``
    (the local timeout fired) mark a transient transport failure an
    idempotent command may repeat on the same pod; anything else is final."""

    def __init__(self, *args, kind: str | None = None) -> None:
        super().__init__(*args)
        self.kind = kind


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
                 remote_root: str = REMOTE_ROOT, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.pod = pod
        self._run = run
        self.remote_root = remote_root
        self._sleep = sleep
        self._clock = clock

    def _where(self) -> str:
        return f"{self.pod.host}:{self.pod.port} (pod {self.pod.pod_id})"

    def _retrying(self, what: str, fn: Callable[[], object], *, timeouts: bool = True,
                  tries: int = SSH_TRIES, backoff: tuple[float, ...] = SSH_BACKOFF_S):
        """``fn()`` (an IDEMPOTENT pod command), repeated on this same pod
        after a transient failure: a connection failure always, a timeout
        only when ``timeouts`` (a bulk push that timed out already spent its
        whole bound). The last failure is raised as is."""
        for i in range(max(1, int(tries))):
            try:
                return fn()
            except PodInfraError as e:
                again = e.kind == "conn" or (timeouts and e.kind == "timeout")
                if not again or i + 1 >= tries:
                    raise
                wait = float(backoff[min(i, len(backoff) - 1)]) if backoff else 0.0
                _log.warning("lane B pod %s: %s failed (%s); try %d/%d in %.0f s",
                             self._where(), what, e, i + 2, tries, wait)
                self._sleep(wait)
        raise AssertionError("unreachable")  # pragma: no cover

    def _ssh_argv(self, remote_cmd: str) -> list[str]:
        argv = ["ssh", *SSH_OPTIONS, "-p", str(self.pod.port)]
        for k in self.pod.key_paths:
            argv += ["-i", k]
        return [*argv, f"{self.pod.user}@{self.pod.host}", remote_cmd]

    def ssh(self, remote_cmd: str, *, timeout: float, input_bytes: bytes | None = None
            ) -> subprocess.CompletedProcess:
        """One ssh command, never repeated (see :meth:`ssh_retry`)."""
        try:
            out = self._run(self._ssh_argv(remote_cmd), input=input_bytes, capture_output=True,
                            timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise PodInfraError(f"ssh: {type(e).__name__}", kind=_kind(e)) from e
        if out.returncode != 0:
            raise PodInfraError(f"ssh rc={out.returncode}",
                                kind="conn" if out.returncode == 255 else None)
        return out

    def ssh_retry(self, remote_cmd: str, *, timeout: float, what: str,
                  input_bytes: bytes | None = None, timeouts: bool = True
                  ) -> subprocess.CompletedProcess:
        """:meth:`ssh` for an IDEMPOTENT command: repeated on a transient
        failure (:meth:`_retrying`)."""
        return self._retrying(what, lambda: self.ssh(remote_cmd, timeout=timeout,
                                                     input_bytes=input_bytes),
                              timeouts=timeouts)

    def free_bytes(self) -> int:
        """Free bytes on the job's work dir (``remote_root``, created first:
        ``df`` of where the request, the reply and the verifier's stage land).
        2027-01-02 (ceb8d7e7 dry run 2): a Lium host's /workspace was a 6.5 GB
        volume and the job died writing the verifier's stage (ENOSPC)."""
        r = shlex.quote(self.remote_root)
        out = self.ssh_retry(f"mkdir -p {r} && df -B1 --output=avail {r} | tail -1",
                             timeout=60, what="df")
        try:
            return int(out.stdout.decode().strip().splitlines()[-1])
        except (ValueError, IndexError) as e:
            raise PodInfraError("df unparseable") from e

    def hello(self) -> dict:
        out = self.ssh_retry(f"cd {self.remote_root}/code && .venv/bin/python -P -m "
                             "cascade.laneb_arch.pod_job hello", timeout=180, what="hello")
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
        # idempotent (the clone and the copy are redone from the bundle)
        self.ssh_retry(cmd, timeout=600, input_bytes=bundle, what="push_code", timeouts=False)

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

        def once() -> None:
            try:
                out = self._run(["bash", "-c", pipe], capture_output=True, timeout=1800)
            except (OSError, subprocess.TimeoutExpired) as e:
                raise PodInfraError(f"push_dir: {type(e).__name__}", kind=_kind(e)) from e
            if out.returncode != 0:
                raise PodInfraError(f"push_dir rc={out.returncode}",
                                    kind="conn" if out.returncode == 255 else None)

        # idempotent (``rm -rf`` + a fresh unpack); a timed-out push is final
        self._retrying(f"push {remote_name}", once, timeouts=False)

    def ssh_argv(self, remote_cmd: str) -> list[str]:
        """The ssh argv that runs ``remote_cmd`` on this pod (for a pipe)."""
        return self._ssh_argv(remote_cmd)

    def _pipe(self, pipe: str, *, timeout: float, what: str) -> None:
        """One ``bash -c`` pipeline into the pod, repeated after a connection
        failure (every caller's pipe is idempotent: a re-sent bundle / a
        ``rm -rf`` + fresh unpack); a timed-out one is final."""
        def once() -> None:
            try:
                out = self._run(["bash", "-c", pipe], capture_output=True, timeout=timeout)
            except (OSError, subprocess.TimeoutExpired) as e:
                raise PodInfraError(f"{what}: {type(e).__name__}", kind=_kind(e)) from e
            if out.returncode != 0:
                tail = (out.stderr or b"")[-300:]
                tail = tail.decode("utf-8", "replace") if isinstance(tail, bytes) else str(tail)
                raise PodInfraError(f"{what} rc={out.returncode}: {tail.strip()}",
                                    kind="conn" if out.returncode == 255 else None)

        self._retrying(what, once, timeouts=False)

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

        def once() -> None:              # read-only on the pod: repeated whole
            try:
                with tmp.open("wb") as fh:
                    out = self._run(self._ssh_argv(f"cat {p}"), stdout=fh,
                                    stderr=subprocess.PIPE, timeout=timeout)
            except (OSError, subprocess.TimeoutExpired) as e:
                tmp.unlink(missing_ok=True)
                raise PodInfraError(f"fetch {remote_path}: {type(e).__name__}",
                                    kind=_kind(e)) from e
            if out.returncode != 0:
                tmp.unlink(missing_ok=True)
                raise PodInfraError(f"fetch {remote_path} rc={out.returncode}",
                                    kind="conn" if out.returncode == 255 else None)

        self._retrying(f"fetch {remote_path}", once)
        tmp.replace(local)

    def run_command(self) -> str:
        """The remote command that starts the job DETACHED (2026-12-31): it
        outlives an ssh drop, and its exit code lands in ``run/rc``. The
        ``mkdir`` of ``run/`` is the lock: a launch that finds it (a re-sent
        launch after an ambiguous ssh failure, a box restart mid-run) starts
        nothing. A lock whose run exited non-zero is cleared first (that run
        is over; the pod's own ``reply.json`` re-attach decides a re-run)."""
        r = self.remote_root
        d = shlex.quote(f"{r}/{RUN_DIR}")
        py = (f".venv/bin/python -P -m cascade.laneb_arch.pod_job run "
              f"--req {r}/req --out {r}/out")
        inner = f"{py}; echo $? > {r}/{RUN_DIR}/rc.tmp && mv {r}/{RUN_DIR}/rc.tmp {r}/{RUN_DIR}/rc"
        return (f"cd {shlex.quote(r + '/code')} && "
                f"if test -f {d}/rc && test \"$(cat {d}/rc)\" != 0; then rm -rf {d}; fi; "
                f"if mkdir {d} 2>/dev/null; then "
                f"(setsid nohup sh -c {shlex.quote(inner)} > {d}/log 2>&1 < /dev/null &); "
                f"echo started; else echo attached; fi")

    def poll_command(self) -> str:
        d = shlex.quote(f"{self.remote_root}/{RUN_DIR}")
        return (f"if test -f {d}/rc; then echo RC $(cat {d}/rc); "
                f"elif test -d {d}; then echo RUNNING; else echo NONE; fi")

    def run_state(self) -> str | int | None:
        """The detached job's state: ``None`` (none launched), ``"running"``
        or its exit code (one idempotent poll, repeated when transient)."""
        out = self.ssh_retry(self.poll_command(), timeout=RUN_POLL_TIMEOUT_S, what="poll")
        return _parse_state(out.stdout)

    def run_job(self, *, timeout: float) -> None:
        """Run the job on the pod within ``timeout`` s (2026-12-31: detached
        + polled; was one blocking ssh that an ssh drop or a hung channel
        turned into a lost hour). A non-zero exit is ``run rc=N`` (infra, as
        the ssh's own rc was); the bound passing is infra too."""
        end = self._clock() + float(timeout)
        line = self.ssh_retry(self.run_command(), timeout=120, what="launch").stdout
        how = (line.decode("utf-8", "replace") if isinstance(line, bytes) else str(line)).strip()
        if how.endswith("attached"):
            _log.info("lane B pod %s: the job was already launched; waiting on it",
                      self._where())
        fails = 0
        while True:
            try:
                out = self.ssh(self.poll_command(), timeout=RUN_POLL_TIMEOUT_S)
                state, fails = _parse_state(out.stdout), 0
            except PodInfraError as e:
                if e.kind not in ("conn", "timeout"):
                    raise
                fails += 1
                if fails >= RUN_POLL_FAILURES:
                    raise PodInfraError(f"run: pod unreachable for {fails} polls ({e})",
                                        kind=e.kind) from e
                _log.warning("lane B pod %s: poll failed (%s), %d/%d", self._where(), e,
                             fails, RUN_POLL_FAILURES)
                state = "running"
            if isinstance(state, int):
                if state != 0:
                    self._log_tail()
                    raise PodInfraError(f"run rc={state}")
                return
            if state is None:
                raise PodInfraError("run: the job's run dir vanished on the pod")
            if self._clock() >= end:
                self._log_tail()
                raise PodInfraError(f"run: still running at the {float(timeout):.0f} s bound",
                                    kind="deadline")
            self._sleep(RUN_POLL_S)

    def _log_tail(self) -> None:
        """Best effort: the detached job's last log lines (untrusted pod text,
        sanitised) for the operator."""
        try:
            out = self.ssh(f"tail -c 600 {shlex.quote(self.remote_root + '/' + RUN_DIR)}/log "
                           "2>/dev/null || true", timeout=RUN_POLL_TIMEOUT_S)
        except PodInfraError:
            return
        txt = re.sub(r"[^ -~]+", " | ", (out.stdout or b"").decode("utf-8", "replace"))
        _log.warning("lane B pod %s: run log tail: %s", self._where(), txt.strip()[-600:])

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

    def manifest_command(self) -> str:
        """Each allowlisted reply file that exists on the pod: ``name size
        sha256`` (the pod's statement; the box verifies what it pulled
        against it)."""
        r = shlex.quote(f"{self.remote_root}/out")
        names = " ".join(PULL_FILES)
        return (f"cd {r} && for f in {names}; do if test -f \"$f\"; then "
                f"echo \"$f $(wc -c < \"$f\") $(sha256sum \"$f\" | cut -d' ' -f1)\"; fi; done")

    def manifest(self) -> dict[str, tuple[int, str]]:
        out = self.ssh_retry(self.manifest_command(), timeout=MANIFEST_TIMEOUT_S,
                             what="pull manifest")
        return _parse_manifest(out.stdout)

    def pull(self, local: Path) -> None:
        """The job's ``reply.json`` and forecast files onto the box disk.

        2026-12-31 (``pull: TimeoutExpired`` at 0.7-1.4 MB/s against a fixed
        1800 s tar stream): the pod first states each allowlisted file's size
        and sha256 (:meth:`manifest`); each file is then fetched in byte-range
        chunks (``tail -c +N | head -c n``) appended to ``<name>.part``, so a
        failed chunk is resumed from the bytes already on disk, retried on
        this same pod (:data:`PULL_TRIES` consecutive failures without
        progress), all inside ``PULL_SLACK_S + bytes / PULL_MIN_RATE_BPS``;
        then its size and sha256 must equal the statement. Only the
        allowlisted names are ever asked for or written; anything else in
        ``local`` is refused. Streamed straight to disk, never held in box
        memory (2026-12-29)."""
        local = Path(local)
        local.mkdir(parents=True, exist_ok=True)
        files = self.manifest()
        if "reply.json" not in files:
            raise PodInfraError("pull: no reply.json")
        total = sum(n for n, _ in files.values())
        if total > PULL_MAX_BYTES:
            raise PodInfraError(f"pull: the pod states {total} bytes (> {PULL_MAX_BYTES})")
        t0 = self._clock()
        end = t0 + PULL_SLACK_S + total / PULL_MIN_RATE_BPS
        prog = {"bytes": 0, "slow_logged": False, "t0": t0}
        try:
            for name in PULL_FILES:                       # reply.json first
                if name in files:
                    size, sha = files[name]
                    self._pull_file(local, name, size, sha, end=end, prog=prog)
        except BaseException:
            for name in PULL_FILES:
                (local / f"{name}.part").unlink(missing_ok=True)
            raise
        names = sorted(p.name for p in local.iterdir())
        if any(n not in PULL_FILES for n in names):
            raise PodInfraError(f"pull: unexpected files {names}")
        rate = prog["bytes"] / max(self._clock() - t0, 1e-9)
        _log.info("lane B pod %s: pulled %d bytes at %.1f MB/s", self._where(), prog["bytes"],
                  rate / 1e6)

    def _pull_file(self, local: Path, name: str, size: int, sha: str, *, end: float,
                   prog: dict) -> None:
        part = local / f"{name}.part"
        part.unlink(missing_ok=True)
        remote = shlex.quote(f"{self.remote_root}/out/{name}")
        restarted = False
        fails = 0
        while True:
            have = part.stat().st_size if part.exists() else 0
            if have > size:
                raise PodInfraError(f"pull: {name} longer than the pod stated")
            if have == size:
                if _sha256(part) == sha:
                    part.replace(local / name)
                    return
                if restarted:
                    raise PodInfraError(f"pull: {name} sha256 differs from the pod's statement")
                _log.warning("lane B pod %s: %s sha256 mismatch; fetching it again",
                             self._where(), name)
                part.unlink()
                restarted = True
                continue
            left = end - self._clock()
            if left <= 0:
                raise PodInfraError(f"pull: {name} at {have}/{size} bytes past the "
                                    f"{end - prog['t0']:.0f} s bound", kind="deadline")
            n = min(PULL_CHUNK_BYTES, size - have)
            cmd = f"tail -c +{have + 1} {remote} | head -c {n}"
            t = min(PULL_CHUNK_SLACK_S + n / PULL_MIN_RATE_BPS, left)
            err = None
            try:
                with part.open("ab") as fh:
                    out = self._run(self._ssh_argv(cmd), stdout=fh, stderr=subprocess.PIPE,
                                    timeout=t)
                if out.returncode != 0:
                    # 2027-01-01 dry judge: a box-side ssh killed by a signal
                    # (negative rc: the OOM killer, an operator's kill) lost
                    # the chunk, not the pod's file; it is resumed like a
                    # dropped link (rc 255), never ends the attempt
                    err = PodInfraError(f"pull: {name} rc={out.returncode}",
                                        kind="conn" if out.returncode == 255
                                        or out.returncode < 0 else None)
            except (OSError, subprocess.TimeoutExpired) as e:
                err = PodInfraError(f"pull: {type(e).__name__}", kind=_kind(e))
            got = (part.stat().st_size if part.exists() else 0) - have
            prog["bytes"] += max(got, 0)
            self._slow_check(prog)
            if err is None and got <= 0:
                err = PodInfraError(f"pull: {name} short read at {have}/{size}", kind="conn")
            if err is None:
                fails = 0
                continue
            if err.kind not in ("conn", "timeout"):
                raise err
            fails = 0 if got > 0 else fails + 1
            if fails >= PULL_TRIES:
                raise err
            wait = PULL_BACKOFF_S[min(max(fails - 1, 0), len(PULL_BACKOFF_S) - 1)]
            _log.warning("lane B pod %s: %s chunk at %d/%d failed (%s); resuming in %.0f s",
                         self._where(), name, have + max(got, 0), size, err, wait)
            self._sleep(wait)

    def _slow_check(self, prog: dict) -> None:
        """Log (once a pull) a pod that delivers under ``SLOW_PULL_BPS`` past
        ``SLOW_PULL_AFTER_S``: its host, so bad Lium hosts show up."""
        dt = self._clock() - prog["t0"]
        if prog["slow_logged"] or dt < SLOW_PULL_AFTER_S:
            return
        rate = prog["bytes"] / dt
        if rate < SLOW_PULL_BPS:
            prog["slow_logged"] = True
            _log.warning("lane B pod slow pull: %.2f MB/s (%d bytes in %.0f s) from %s",
                         rate / 1e6, prog["bytes"], dt, self._where())


def _kind(e: BaseException) -> str:
    return "timeout" if isinstance(e, subprocess.TimeoutExpired) else "conn"


def _parse_state(stdout) -> str | int | None:
    line = (stdout.decode("utf-8", "replace") if isinstance(stdout, bytes)
            else str(stdout or "")).strip().splitlines()
    last = line[-1].strip() if line else ""
    if last == "RUNNING":
        return "running"
    if last == "NONE":
        return None
    if last.startswith("RC "):
        try:
            return int(last[3:].strip())
        except ValueError:
            pass
    raise PodInfraError(f"run: unparseable poll {last[:80]!r}")


def _parse_manifest(stdout) -> dict[str, tuple[int, str]]:
    """The pod's ``name size sha256`` lines; anything outside the allowlist,
    a repeated name, a bad size or a bad hash is refused (untrusted text)."""
    txt = stdout.decode("utf-8", "replace") if isinstance(stdout, bytes) else str(stdout or "")
    files: dict[str, tuple[int, str]] = {}
    for raw in txt.splitlines():
        parts = raw.split()
        if not parts:
            continue
        if len(parts) != 3 or parts[0] not in PULL_FILES or parts[0] in files \
                or not parts[1].isdigit() or not _SHA_RE.fullmatch(parts[2]):
            raise PodInfraError(f"pull: bad manifest line {raw[:120]!r}")
        files[parts[0]] = (int(parts[1]), parts[2])
    return files


def _sha256(f: Path) -> str:
    h = hashlib.sha256()
    with f.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def release_bundle(release_root: Path, *, run: Runner = subprocess.run) -> tuple[bytes, str]:
    """``(git bundle bytes, HEAD)`` of the box's release tree."""
    head = run(["git", "-C", str(release_root), "rev-parse", "HEAD"], capture_output=True,
               text=True, check=False)
    b = run(["git", "-C", str(release_root), "bundle", "create", "-", "HEAD"],
            capture_output=True, check=False)
    if head.returncode != 0 or b.returncode != 0:
        raise PodInfraError("cannot bundle the release tree")
    return b.stdout, head.stdout.strip()
