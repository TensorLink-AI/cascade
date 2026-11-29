"""GPU offload for all four public benchmarks and opt-in private inference.

Public sweeps return reports; only the designated main validator computes the
validator-sourced GIFT-Eval/BOOM/TIME/FEV rows, then other validators replay the
signed evidence. The legacy GIFT-only gate uses the same transport.

Private offload is separately authorized: selected histories and a hash-bound
checkpoint cross to an operator-owned host, samples return, and targets and
score computation stay local. A missing or invalid reply is infrastructure
failure. Neither path forwards wallets or provider keys.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import shlex
import tempfile
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path

from ..eval.benchmarks import bench_uv_args, bench_workers_arg, gift_rows_from_report
from ..shared.pod_data_root import (
    DATA_MOUNT_CANDIDATES,
    alternative_mounts_command,
    alternatives_text,
    base_dir,
    parse_alternatives,
    place_on_data_mount_command,
)
from ..trainer.remote import (
    RemoteDispatchError,
    RemoteHost,
    build_ssh_argv,
    load_hosts,
    run_ssh,
)

log = logging.getLogger("cascade.validator.eval_offload")

# uv on the pod (runs the benchmarks/ sidecar's own locked env), matching
# cascade.trainer.bench_hook.BenchPlan.uv_bin.
DEFAULT_UV_BIN = "~/.local/bin/uv"
# #903: the default is resolved ON the host (the Lium template has /usr/local/bin/uv,
# the worker image /bin/uv): PATH first, the bootstrap-era path as the fallback.
UV_RESOLVE = '"$(command -v uv 2>/dev/null || echo ~/.local/bin/uv)"'


class PrivateEvalUnavailable(RuntimeError):
    """A trusted GPU transport failed; never a miner-caused rejection."""


# Seconds the pre-upload compatibility probe may take.
WORKER_PROBE_SECONDS = 60
# Tail of a failed step's stderr kept in the validator's log.
# Checkpoints stay on the private host between evals, keyed by the sha256 of
# their files and re-verified with sha256sum before every reuse, so a duel
# re-run (a held round, the next settlement's king) uploads nothing. The
# PRIVATE_CACHE_KEEP most recently used entries are kept.
PRIVATE_CACHE_DIR = "_private_eval_offload/cache"
PRIVATE_CACHE_KEEP = 4
# Abandoned partial uploads older than this are removed by the next eval.
PRIVATE_PART_MAX_MINUTES = 360
STEP_STDERR_TAIL = 600
# What the host's code accepts, asked of the code itself so the probe also
# answers on a host that predates it. Run from ``host.workdir`` like the worker,
# so it imports the same package the worker would.
WORKER_PROBE = (
    "import dataclasses, json\n"
    "from cascade.shared.config.training import TrainingContractConfig as T\n"
    "from cascade.validator import private_worker as w\n"
    "print(json.dumps({'contract_fields': [f.name for f in dataclasses.fields(T)],\n"
    "                  'schemas': [getattr(w, 'SCHEMA', ''), getattr(w, 'SCHEMA_QUANTILES', ''),\n"
    "                              getattr(w, 'SCHEMA_QUANTILES_BATCHED', ''),\n"
    "                              getattr(w, 'SCHEMA_PAD_MASK', '')]}))\n"
)


def _ensure_host_release(host, role: str) -> None:
    """The host's ``cascade/`` vs this release before the run (retro P4,
    ``release_sync`` on the host entry): a sync that cannot land holds the
    round, never runs it on the host's old code."""
    from ..shared.release_fp import ReleaseSyncFailed, ReleaseUnreachable, ensure_release

    try:
        ensure_release(host, role=role)
    except (ReleaseSyncFailed, ReleaseUnreachable) as e:
        log.error("private eval host %s: %s — the round holds", getattr(host, "name", host), e)
        raise PrivateEvalUnavailable(f"private evaluation host release sync failed: {e}") from e


def check_private_worker(host, contract, *, quantile_levels=None, run=None,
                         timeout_s=WORKER_PROBE_SECONDS, quantile_batch=1,
                         pad_mask=False) -> None:
    """Refuse before any upload when ``host`` provably cannot serve this request.

    The worker rebuilds the contract with ``TrainingContractConfig(**fields)``,
    so a host on older code dies with a TypeError on every attempt, after the
    checkpoint has crossed the wire (2026-11-09: 8 hours of held rounds). The
    round holds either way; this names the cause once per attempt.

    Only a clear answer refuses. A probe that fails or returns nothing readable
    logs a warning and the eval proceeds exactly as it would have. A host that
    knows MORE fields than this validator only warns: the worker fills them
    from its defaults, as it always has.
    """
    run = run or run_ssh
    command = (f"cd {shlex.quote(host.workdir)} && "
               f"{shlex.quote(host.remote_python)} -c {shlex.quote(WORKER_PROBE)}")
    try:
        proc = run(build_ssh_argv(host, command), timeout_s)
        if proc.returncode:
            log.warning("private eval host %s: compatibility probe failed (exit %s): %s",
                        host.name, proc.returncode, _stderr_tail(proc))
            return
        info = json.loads(proc.stdout.strip().splitlines()[-1])
        remote_fields = {str(f) for f in info["contract_fields"]}
        remote_schemas = {str(s) for s in info["schemas"]}
    except Exception as e:  # noqa: BLE001 — the probe never decides a round on its own failure
        log.warning("private eval host %s: compatibility probe unreadable (%s: %s)",
                    host.name, type(e).__name__, e)
        return
    local_fields = set(asdict(contract))
    missing = sorted(local_fields - remote_fields)
    needs_quantiles = quantile_levels is not None
    from .private_worker import SCHEMA_PAD_MASK, SCHEMA_QUANTILES, SCHEMA_QUANTILES_BATCHED

    if pad_mask and SCHEMA_PAD_MASK not in remote_schemas:
        log.error("private eval host %s cannot score with the pad mask ([eval] / "
                  "[lane_b] pad_mask_from_block) — deploy this validator's release to the host; "
                  "the round holds until then", host.name)
        raise PrivateEvalUnavailable("private evaluation worker is out of date")
    needs_batched = needs_quantiles and int(quantile_batch) > 1
    if needs_batched and SCHEMA_QUANTILES_BATCHED not in remote_schemas:
        log.error("private eval host %s cannot decode in fixed batches (DEC-CA-0068 "
                  "shared ladder, batch %d) — deploy this validator's release to the host; "
                  "the round holds until then", host.name, int(quantile_batch))
        raise PrivateEvalUnavailable("private evaluation worker is out of date")
    if missing or (needs_quantiles and SCHEMA_QUANTILES not in remote_schemas):
        log.error("private eval host %s runs code older than this validator (contract fields "
                  "it lacks: %s; quantile requests supported: %s) — deploy this validator's "
                  "release to the host; the round holds until then",
                  host.name, ", ".join(missing) or "none", SCHEMA_QUANTILES in remote_schemas)
        raise PrivateEvalUnavailable("private evaluation worker is out of date")
    extra = sorted(remote_fields - local_fields)
    if extra:
        log.warning("private eval host %s runs code newer than this validator (extra contract "
                    "fields: %s)", host.name, ", ".join(extra))


def private_cache_key(hashes: dict) -> str:
    """Cache entry name for a checkpoint: the sha256 of its file hashes."""
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:32]


def private_cache_setup_command(base: str, cache_root: str, key: str) -> str:
    """Make the run dir and the cache; prune the cache to the most recently used
    entries plus ``key`` and drop stale partial uploads; then print the
    sha256sum of ``key``'s files, if cached, after marking it used. A prune or
    hash failure never fails the step (no output = no reusable copy)."""
    from .private_worker import CHECKPOINT_FILES

    q = shlex.quote
    files = " ".join(q(f) for f in CHECKPOINT_FILES)
    prune = (f"cd {q(cache_root)} && "
             f"find . -maxdepth 1 -name '*.part-*' -mmin +{PRIVATE_PART_MAX_MINUTES} "
             "-exec rm -rf {} + ; "
             f"ls -1t | grep -v -e '[.]part-' -e {q('^' + key + '$')} "
             f"| tail -n +{PRIVATE_CACHE_KEEP} | xargs -r rm -rf --")
    return (f"umask 077 && mkdir -p {q(base)} {q(cache_root)} && "
            f"{{ ( {prune} ) || true; }} && "
            f"{{ cd {q(cache_root + '/' + key)} 2>/dev/null && touch . && "
            f"sha256sum -- {files} 2>/dev/null || true; }}")


def parse_sha256sum(text: str | None) -> dict:
    """``{name: hex}`` from sha256sum output; anything unparseable is skipped."""
    out = {}
    for line in (text or "").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 64:
            out[parts[1].lstrip("*")] = parts[0].lower()
    return out


def _stderr_tail(proc) -> str:
    return (getattr(proc, "stderr", "") or "")[-STEP_STDERR_TAIL:]


def forecasts_via_host(host, checkpoint, windows, *, contract, num_samples,
                       workers=1, timeout_s=3600, runner=None, quantile_levels=None,
                       quantile_batch=1, pad_mask=False):
    """Send only histories to an explicitly configured operator-owned host.

    Score returned samples locally against the original targets. A missing,
    corrupt, stale or partial reply holds the round; it never invents scores
    or silently switches a consensus comparison to another execution mode.
    ``quantile_levels`` set (DEC-CA-0067 ``quantile_head_after``) ⇒ the host is
    asked for each window's ``(C, H, num_q)`` quantiles at those levels
    instead of samples; a worker from before the knob refuses the request and
    the round holds — the validator never falls back to the sample path.
    """
    from ..eval.checkpoint_guard import CheckpointTampered, verify_checkpoint
    from .evaluator import EvaluatorError
    from .private_worker import CHECKPOINT_FILES, check_forecasts, checkpoint_hashes, write_request

    try:
        verify_checkpoint(checkpoint, contract)
    except CheckpointTampered as e:
        raise EvaluatorError(f"checkpoint_tampered: {e}") from e
    run = runner or run_ssh
    deadline = time.monotonic() + timeout_s
    work = f"_private_eval_offload/{uuid.uuid4().hex}"
    base = f"{host.workdir}/{work}"
    part = ""

    def step(argv, what):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise PrivateEvalUnavailable("private evaluation deadline expired")
        proc = run(argv, remaining)
        if proc.returncode:
            log.error("private eval %s failed on %s (exit %s): %s",
                      what, host.name, proc.returncode, _stderr_tail(proc))
            raise PrivateEvalUnavailable("private evaluation transport/worker failed")
        return proc

    _ensure_host_release(host, "private-eval")
    tmpdir = tempfile.TemporaryDirectory(prefix="cascade-private-eval-")
    try:
        check_private_worker(host, contract, quantile_levels=quantile_levels, run=run,
                             timeout_s=max(1, min(WORKER_PROBE_SECONDS,
                                                  deadline - time.monotonic())),
                             quantile_batch=quantile_batch, pad_mask=pad_mask)
        local = Path(tmpdir.name)
        request = local / "request.npz"
        hashes = checkpoint_hashes(Path(checkpoint))
        identity = write_request(request, checkpoint, windows, contract=contract,
                                 num_samples=num_samples, quantile_levels=quantile_levels,
                                 hashes=hashes, quantile_batch=quantile_batch,
                                 pad_mask=pad_mask)
        key = private_cache_key(hashes)
        cache_root = f"{host.workdir}/{PRIVATE_CACHE_DIR}"
        cached = f"{cache_root}/{key}"
        part = f"{cached}.part-{uuid.uuid4().hex[:12]}"
        # the worker runs from the workdir on relative paths: the dir stays
        # <workdir>/_private_eval_offload, linked onto the data mount
        setup = step(build_ssh_argv(host, _placement(
            host, f"{host.workdir}/_private_eval_offload", always=True)
            + private_cache_setup_command(base, cache_root, key)), "workdir setup")
        if parse_sha256sum(setup.stdout) == hashes:
            log.info("private eval: checkpoint %s already on %s (sha256 verified) — upload skipped",
                     key[:16], host.name)
        else:
            started = time.monotonic()
            # count-pruned cache (PRIVATE_CACHE_KEEP) is not a byte budget: evict
            # LRU entries until this upload + headroom fits, or hold loudly
            need = (sum((Path(checkpoint) / n).stat().st_size for n in CHECKPOINT_FILES)
                    + BENCH_DISK_HEADROOM_BYTES)
            room = step(build_ssh_argv(host, bench_make_room_command(cache_root, [key], need)),
                        "cache space check")
            if not _room_ok(host, room, need, f"the private upload of {key[:16]}"):
                raise PrivateEvalUnavailable("private evaluation host disk short")
            step(build_ssh_argv(host, f"umask 077 && mkdir -p {shlex.quote(part)}"),
                 "cache setup")
            for name in CHECKPOINT_FILES:
                step(build_scp_argv(host, str(Path(checkpoint) / name), f"{part}/{name}"),
                     f"upload of {name}")
            step(build_ssh_argv(host, f"rm -rf {shlex.quote(cached)} && "
                                f"mv {shlex.quote(part)} {shlex.quote(cached)}"),
                 "cache publish")
            log.info("private eval: uploaded checkpoint %s (%.1f GB) to %s in %.0fs",
                     key[:16], sum((Path(checkpoint) / n).stat().st_size
                                   for n in CHECKPOINT_FILES) / 1e9,
                     host.name, time.monotonic() - started)
        step(build_scp_argv(host, str(request), f"{base}/request.npz"), "upload of the request")
        argv = [host.remote_python, "-m", "cascade.validator.private_worker",
                f"{PRIVATE_CACHE_DIR}/{key}", f"{work}/request.npz", f"{work}/samples.npz",
                "--device", "cuda", "--workers", str(workers)]
        env = "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        if host.cuda_device is not None:
            env += f"CUDA_VISIBLE_DEVICES={shlex.quote(host.cuda_device)} "
        command = (f"cd {shlex.quote(host.workdir)} && " + env
                   + f"timeout --signal=TERM --kill-after=15s {max(1, int(deadline - time.monotonic()) - 15)}s "
                   + " ".join(shlex.quote(a) for a in argv))
        step(build_ssh_argv(host, command), "worker")
        size = step(build_ssh_argv(host, f"stat -c %s {shlex.quote(base + '/samples.npz')}"),
                    "reply size check")
        depth = len(quantile_levels) if quantile_levels is not None else int(num_samples)
        budget = (sum(w.n_channels * depth * w.horizon * 8 for w in windows)
                  + (len(windows) + 1) * 8192)
        if not 0 < int(size.stdout.strip()) <= budget:
            raise PrivateEvalUnavailable("private evaluation response exceeds its shape budget")
        output = local / "samples.npz"
        download = build_scp_argv(host, "unused", "unused")
        download[-2:] = [f"{host.user}@{host.host}:{base}/samples.npz", str(output)]
        step(download, "download of the reply")
        # Validate EVERY window first (a corrupt/partial reply still holds
        # the round as infrastructure, never a miner fault), then stream
        # the samples one window at a time into the scorer: the full
        # duel's samples never sit in the validator's RAM at once.
        check_forecasts(output, identity, windows, num_samples, quantile_levels)
        streamed = StreamedForecasts(output, windows, num_samples, tmpdir,
                                     quantile_levels=quantile_levels)
        tmpdir = None              # owned by ``streamed`` now
        return streamed
    except PrivateEvalUnavailable:
        raise
    except Exception as e:
        raise PrivateEvalUnavailable(f"private evaluation response unavailable: {type(e).__name__}") from e
    finally:
        try:
            doomed = shlex.quote(base) + (f" {shlex.quote(part)}" if part else "")
            cleanup = run(build_ssh_argv(host, f"rm -rf {doomed}"), 15)
            if cleanup.returncode:
                log.warning("private eval cleanup failed on %s; remove %s", host.name, base)
        except Exception:
            log.warning("private eval cleanup unavailable on %s; remove %s", host.name, base)
        if tmpdir is not None:
            tmpdir.cleanup()


class StreamedForecasts:
    """The validated forecast samples of one private eval, yielded in window
    order straight from the downloaded NPZ (identical arrays and order to the
    old in-memory list). Owns the local temp dir; :meth:`close` (or exhausting
    the iterator) removes it. A read failure here is infrastructure
    (:class:`PrivateEvalUnavailable`) — the reply was already validated."""

    def __init__(self, path, windows, num_samples, tmpdir, quantile_levels=None):
        self.path, self.windows, self.num_samples = Path(path), list(windows), int(num_samples)
        self.quantile_levels = None if quantile_levels is None else tuple(quantile_levels)
        self._tmpdir = tmpdir
        self._gen = None

    def __len__(self) -> int:
        return len(self.windows)

    def __iter__(self):
        from .private_worker import iter_forecasts

        if self._tmpdir is None:
            raise PrivateEvalUnavailable("private evaluation samples already released")

        def gen():
            try:
                yield from iter_forecasts(self.path, self.windows, self.num_samples,
                                          self.quantile_levels)
            except Exception as e:  # noqa: BLE001 — validated already: never a miner fault
                raise PrivateEvalUnavailable(
                    f"private evaluation samples unreadable: {type(e).__name__}") from e
            finally:
                self.close()

        self._gen = gen()
        return self._gen

    def close(self) -> None:
        gen, self._gen = self._gen, None
        if gen is not None:
            with contextlib.suppress(Exception):
                gen.close()
        tmp, self._tmpdir = self._tmpdir, None
        if tmp is not None:
            with contextlib.suppress(Exception):
                tmp.cleanup()

    def __del__(self):
        self.close()


def make_eval_host_fn(path: Path | str, *, local_fallback: bool = True) -> Callable[[], RemoteHost | None]:
    """A resolver that re-reads the eval-hosts file AT EACH offloaded eval.

    The eval pod is elastic: the provisioner rents it when a round's manifest
    appears and publishes/clears ``path`` as the pod comes and goes, so a
    startup-time load would pin the validator to a box that may already be
    torn down — or miss one rented minutes later. Each call re-resolves:
    missing file, empty/cleared file, or no ``final``/``any``-stage entry ⇒
    ``None`` ⇒ that eval runs locally on the validator's own device. An
    unparseable file logs a WARNING and also falls back local — a bad hosts
    file must degrade an eval, never crash the validator. A static
    hand-maintained file that never changes behaves exactly like the old
    one-shot startup load. Appear/disappear/change transitions are logged
    once (INFO) per change, not per eval.
    """
    last_seen: str | None = None

    def resolve() -> RemoteHost | None:
        nonlocal last_seen
        host: RemoteHost | None = None
        p = Path(path)
        if p.is_file():
            try:
                cands = [h for h in load_hosts(p) if h.stage in ("any", "final")]
                host = cands[0] if cands else None
                if host is not None:
                    # Provisioned fleets fan out one entry per GPU. Public
                    # sweeps can use ALL visible cards of the selected VM,
                    # rather than silently pinning the first card only.
                    def endpoint(h):
                        return (h.host, h.port, h.user, h.key_path, h.workdir,
                                h.remote_python, h.ssh_options)

                    peers = [h for h in cands if endpoint(h) == endpoint(host)]
                    devices = list(dict.fromkeys(
                        d.strip() for h in peers for d in (h.cuda_device or "").split(",")
                        if d.strip()))
                    mask = (",".join(devices) if all(h.cuda_device is not None for h in peers)
                            else None)
                    host = replace(host, cuda_device=mask or None)
            except RemoteDispatchError as e:
                # Zero [[host]] entries is the provisioner's explicit
                # "no pod right now" clear — normal, not an error.
                log.debug("eval-hosts %s has no usable host (%s)", p, e)
            except Exception as e:  # noqa: BLE001 — a bad hosts file degrades, never crashes
                log.warning("eval-hosts %s unreadable (%s); %s", p, e,
                            "this eval runs locally" if local_fallback else "private evaluation waits")
        key = f"{host.name}@{host.host}:{host.port}/{host.cuda_device}" if host is not None else None
        if key != last_seen:
            if host is None:
                log.info("eval-offload host gone (%s); %s", p,
                         "heavy evals run locally" if local_fallback else "private evaluation waits")
            else:
                log.info("eval-offload host now %s (%s); heavy evals offload there "
                         "(wallet + consensus stay local)", host.name, host.host)
            last_seen = key
        return host

    return resolve


def build_scp_argv(host: RemoteHost, local_path: str | list[str],
                   remote_path: str) -> list[str]:
    """The local ``scp -r`` argv that copies ``local_path`` (one path, or a list
    of files into the ``remote_path`` directory) → ``host:remote_path``,
    mirroring :func:`cascade.trainer.remote.build_ssh_argv`'s connection options.
    Note ``scp`` uses ``-P`` (capital) for the port, unlike ``ssh``'s ``-p``."""
    argv = ["scp", "-r", "-P", str(host.port), "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=accept-new"]
    if host.key_path:
        argv += ["-i", str(Path(host.key_path).expanduser())]
    for opt in host.ssh_options:
        argv += ["-o", opt]
    argv += ([str(x) for x in local_path] if isinstance(local_path, list) else [local_path])
    argv += [f"{host.user}@{host.host}:{remote_path}"]
    return argv


# What the benchmark sidecar reads from a checkpoint (the wrapper loads
# config.json + weights.safetensors; model.py is its import). A trained
# checkpoint also carries optimizer.safetensors + weights_stable.safetensors
# (the warm-start lineage branch) — 2/3 of its bytes, never read by a bench,
# and with them a 2-checkpoint sweep spent ~3.5 h of its 4 h budget on scp
# (2026-11-03). Same set the private eval pod receives.
BENCH_UPLOAD_FILES = ("config.json", "forecast_wrapper.py", "model.py", "weights.safetensors")
# Upload budget per checkpoint, separate from the benchmark's own timeout.
BENCH_UPLOAD_SECONDS_PER_CKPT = 7200
# Content-addressed checkpoints kept on the pod between sweeps (a retried or
# re-held settlement re-uses them instead of uploading again).
BENCH_CACHE_KEEP = 6
_UPLOAD_MANIFEST = ".cascade_upload_manifest"


def bench_upload_files(ckpt_dir: str | Path) -> list[Path]:
    """The files of ``ckpt_dir`` a bench needs, in :data:`BENCH_UPLOAD_FILES`
    order (absent ones skipped)."""
    root = Path(str(ckpt_dir))
    return [root / f for f in BENCH_UPLOAD_FILES if (root / f).is_file()]


def bench_upload_manifest(files: list[Path]) -> str:
    """``name size`` per file — what a cached copy on the pod must match."""
    return "".join(f"{f.name} {f.stat().st_size}\n" for f in files)


def _cacheable(ckpt_dir: str | Path) -> bool:
    # only content-addressed fetch dirs (sha256-<digest>) are safe to key by name
    name = Path(str(ckpt_dir)).name
    return name.startswith("sha256-") and len(name) > len("sha256-") + 16


# Free bytes the pod must keep beyond an upload (and before the sidecar runs):
# its report, logs and dataset-cache writes. 2026-11-15: a count-only cache
# (6 × 4.6 GB on a 43 GB disk) filled the bench pod, the KING sweep died with
# "sidecar produced no report" and a +0.14 LCB clearer was judged infra.
BENCH_DISK_HEADROOM_BYTES = 4 << 30
# Run dirs (``_eval_offload/<name>-<uuid>``) older than this are abandoned
# (a killed validator never reached its ``finally``) and are removed.
BENCH_STALE_RUN_MINUTES = 24 * 60
# Every offloaded sweep's raw sidecar reports + stderr are kept on THIS box
# (the run dir on the pod is deleted after the reports are read). A suite that
# comes back partial / errored is otherwise unexplainable after the fact
# (2026-11-16: a pool clearer was held INFRA on "gift-eval:partial" twice and
# the skipped configs + reasons were lost). Operator-local evidence only —
# never read by scoring, so no consensus effect. Relative to the validator's
# cwd unless CASCADE_BENCH_EVIDENCE_DIR is set; the newest
# BENCH_EVIDENCE_KEEP sweeps are kept.
BENCH_EVIDENCE_DIR_ENV = "CASCADE_BENCH_EVIDENCE_DIR"
BENCH_EVIDENCE_DEFAULT_DIR = "_bench_evidence"
BENCH_EVIDENCE_KEEP = 60
BENCH_EVIDENCE_STDERR_MAX = 2 << 20
# How many skipped configs a sweep's warning names (the file has them all).
BENCH_SKIP_LOG_MAX = 8
# While the sidecar runs, ``on_wait`` (the validator's weight keep-alive) is
# called this often so a multi-hour sweep never starves the weight loop.
BENCH_WAIT_TICK_SECONDS = 60.0


def run_ssh_ticking(argv: list[str], timeout: float, tick: Callable[[], None],
                    every: float = BENCH_WAIT_TICK_SECONDS):
    """:func:`run_ssh` that calls ``tick()`` every ``every`` seconds while the
    command runs. Same result (a text-mode ``CompletedProcess``) and the same
    ``subprocess.TimeoutExpired`` past ``timeout`` (the child is killed). A
    raising ``tick`` is logged and ignored — it can never fail the command."""
    import subprocess

    end = time.monotonic() + max(0.0, float(timeout))
    with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True) as proc:
        while True:
            left = end - time.monotonic()
            if left <= 0:
                proc.kill()
                out, err = proc.communicate()
                raise subprocess.TimeoutExpired(argv, timeout, output=out, stderr=err)
            try:
                out, err = proc.communicate(timeout=min(every, left))
            except subprocess.TimeoutExpired:
                try:
                    tick()
                except Exception as e:  # noqa: BLE001 — a tick never fails the sweep
                    log.warning("eval-offload: wait tick failed: %s", e)
                continue
            return subprocess.CompletedProcess(argv, proc.returncode, out, err)


def bench_report_problems(report: dict | None) -> list[str]:
    """Human-readable problems in one sidecar report: a suite whose status is
    not ``ok``, or any skipped config (``full`` / ``stage`` / ``reason``).
    FEV's declared multivariate scope skips (``stage == "scope"``) are not
    problems. ``["no report"]`` for ``None``. Never raises."""
    if report is None:
        return ["no report"]
    out: list[str] = []
    try:
        for s in report.get("suites", []) or []:
            name = s.get("suite")
            if s.get("status") != "ok":
                detail = str(s.get("detail") or "").strip().splitlines()
                out.append(f"{name}: status={s.get('status')}"
                           + (f" ({detail[0][:200]})" if detail else ""))
            for k in s.get("skipped") or []:
                if isinstance(k, dict):
                    if name == "fev" and k.get("stage") == "scope":
                        continue
                    out.append(f"{name}: skipped {k.get('full')} at {k.get('stage')}: "
                               f"{str(k.get('reason'))[:200]}")
                else:
                    out.append(f"{name}: skipped {str(k)[:200]}")
    except Exception as e:  # noqa: BLE001 — evidence must never fail a sweep
        out.append(f"unparseable report: {e}")
    return out


def record_bench_evidence(label: str, *, reports: list[dict | None], proc=None,
                          note: str = "", root: str | Path | None = None) -> Path | None:
    """Write one sweep's evidence (raw reports, the sidecar's exit code and
    stderr, a problems summary) to ``<root>/<utc>-<label>.json`` and prune to
    the newest :data:`BENCH_EVIDENCE_KEEP`. Logs a WARNING naming the first
    skipped configs when any report has problems. Returns the path, or
    ``None`` when nothing could be written. Never raises."""
    import datetime
    import os

    try:
        problems = [f"report {i}: {p}" for i, r in enumerate(reports)
                    for p in bench_report_problems(r)]
        stderr = str(getattr(proc, "stderr", "") or "") if proc is not None else ""
        if problems:
            log.warning("eval-offload: sweep %s has %d problem(s): %s%s", label,
                        len(problems), "; ".join(problems[:BENCH_SKIP_LOG_MAX]),
                        " …" if len(problems) > BENCH_SKIP_LOG_MAX else "")
            tail = stderr.strip()[-STEP_STDERR_TAIL:]
            if tail:
                log.warning("eval-offload: sweep %s sidecar stderr tail: %s", label, tail)
        base = Path(root or os.environ.get(BENCH_EVIDENCE_DIR_ENV) or BENCH_EVIDENCE_DEFAULT_DIR)
        base.mkdir(parents=True, exist_ok=True)
        stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in label)[:120]
        path = base / f"{stamp}-{safe}-{uuid.uuid4().hex[:6]}.json"
        payload = {
            "label": label, "note": note, "problems": problems,
            "returncode": getattr(proc, "returncode", None) if proc is not None else None,
            "stderr": stderr[-BENCH_EVIDENCE_STDERR_MAX:],
            "reports": reports,
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, default=str))
        tmp.replace(path)
        kept = sorted(base.glob("*.json"), key=lambda p: p.name, reverse=True)
        for old in kept[BENCH_EVIDENCE_KEEP:]:
            with contextlib.suppress(OSError):
                old.unlink()
        return path
    except Exception as e:  # noqa: BLE001 — evidence must never fail a sweep
        log.warning("eval-offload: could not record bench evidence for %s: %s", label, e)
        return None
_FREE_TAG = "CASCADE_FREE="


def bench_make_room_command(cache: str, keep: list[str], need_bytes: int) -> str:
    """Shell (run on the pod) that evicts least-recently-used cached
    checkpoints — never one in ``keep`` nor an in-flight ``.part-`` upload —
    until the cache's filesystem has ``need_bytes`` free, then prints
    ``CASCADE_FREE=<bytes>``. Cache hits ``touch`` their dir, so mtime is LRU."""
    excl = " ".join(f"-e {shlex.quote(k)}" for k in keep if k) or "-e ''"
    avail = "df -PB1 . | awk 'NR==2{print $4}'"
    return (f"cd {shlex.quote(cache)} && while :; do f=$({avail}); "
            f"[ \"${{f:-0}}\" -ge {int(need_bytes)} ] && break; "
            f"v=$(ls -1tr | grep -v -e '\\.part-' | grep -vxF {excl} | head -n 1); "
            "[ -n \"$v\" ] || break; rm -rf -- \"$v\"; done; "
            f"{alternative_mounts_command('.')}; echo {_FREE_TAG}$({avail})")


def bench_free_bytes(stdout: str | None) -> int | None:
    """The ``CASCADE_FREE=`` figure a make-room step printed (``None`` when
    absent or unparseable — the caller then proceeds, as before this guard)."""
    for line in reversed(str(stdout or "").splitlines()):
        if line.startswith(_FREE_TAG):
            try:
                return int(line[len(_FREE_TAG):].strip())
            except ValueError:
                return None
    return None


def _placement(host: RemoteHost, link: str, *, always: bool = False) -> str:
    """The pod-side step putting ``link`` on the pod's large data mount
    (none when the host names its own ``cache_root`` — the paths are rooted
    there — unless ``always``: then the host's ``cache_root`` is the
    preferred mount)."""
    root = str(getattr(host, "cache_root", "") or "").strip()
    if root and not always:
        return ""
    cands = ((root,) if root else ()) + DATA_MOUNT_CANDIDATES
    return place_on_data_mount_command(link, candidates=cands) + "; "


def _room_ok(host: RemoteHost, proc, need_bytes: int, what: str) -> bool:
    free = bench_free_bytes(getattr(proc, "stdout", ""))
    if getattr(proc, "returncode", 1) != 0 or free is None or free >= need_bytes:
        return True
    alt = alternatives_text(parse_alternatives(getattr(proc, "stdout", "")), need_bytes)
    log.error("BENCH DISK SHORT on %s before %s: %.1f GB free after evicting the "
              "bench cache, need %.1f GB%s — clean the pod (non-cascade files?) "
              "and re-run the settlement", host.name, what, free / 1e9, need_bytes / 1e9,
              alt)
    return False


def build_bench_remote_command(
    host: RemoteHost, remote_ckpt: str, remote_report: str, *,
    suites: str, num_samples: int = 100, batch_size: int = 512, max_series: int = 0,
    datasets: str = "", data_dir: str | None = None, device: str = "cuda",
    uv_bin: str = DEFAULT_UV_BIN, workers: str | int | None = None,
    extra: tuple[tuple[str, str], ...] = (),
    timeout_s: int | None = None,
) -> str:
    """The remote shell string that benchmarks ``remote_ckpt`` on the pod and
    writes ``remote_report``. Pure — safe to unit test. Mirrors the arg
    construction of :mod:`cascade.eval.benchmarks` so the report is identical to
    the local one. ``max_series`` (cascade bench) and ``datasets`` (gift gate's
    config subset) are emitted only when set; ``workers`` (the sidecar's
    ``--workers``) only when not the sequential 1; ``extra`` = further
    ``(remote_ckpt, remote_report)`` pairs swept in the same pass."""
    argv = [
        "cascade-benchmark", remote_ckpt, remote_report,
        "--suites", suites,
        "--num-samples", str(num_samples),
        "--device", device,
        "--batch-size", str(batch_size),
    ]
    if max_series:
        argv += ["--max-series", str(max_series)]
    if datasets:
        argv += ["--gifteval-datasets", datasets]
    if data_dir:
        argv += ["--data-dir", data_dir]
    argv += bench_workers_arg(workers)
    for ck, rep in extra:
        argv += ["--extra-checkpoint", ck, rep]
    quoted = " ".join(shlex.quote(a) for a in argv)
    prefix = ""
    if host.cuda_device is not None:
        prefix = f"CUDA_VISIBLE_DEVICES={shlex.quote(host.cuda_device)} "
    return (
        prefix
        + (f"timeout --signal=TERM --kill-after=15s {max(1, timeout_s)}s " if timeout_s else "")
        + f"{UV_RESOLVE if uv_bin == DEFAULT_UV_BIN else uv_bin} run --project {shlex.quote(f'{host.workdir}/benchmarks')} "
        + " ".join(bench_uv_args(suites)) + " "
        + quoted
    )


def run_bench_via_host(
    host: RemoteHost, ckpt_dir: str | Path, *, suites: str,
    num_samples: int = 100, batch_size: int = 512, max_series: int = 0,
    datasets: str = "", data_dir: str | None = None, device: str = "cuda",
    timeout_s: int = 3600, runner=None, workers: str | int | None = None,
) -> dict | None:
    """Benchmark one already-fetched ``ckpt_dir`` on ``host`` (GPU) and return the
    parsed ``cascade-benchmark`` report dict, or ``None`` on any failure.

    ``scp`` the checkpoint to the pod, run the sidecar, ``cat`` the report back.
    Never raises. ``runner`` is the subprocess bridge (defaults to
    :func:`cascade.trainer.remote.run_ssh`, which runs any argv — ssh or scp —
    under a timeout); injectable for tests.
    """
    return run_bench_via_host_many(
        host, [ckpt_dir], suites=suites, num_samples=num_samples, batch_size=batch_size,
        max_series=max_series, datasets=datasets, data_dir=data_dir, device=device,
        timeout_s=timeout_s, runner=runner, workers=workers)[0]


def run_bench_via_host_many(
    host: RemoteHost, ckpt_dirs: list[str | Path], *, suites: str,
    num_samples: int = 100, batch_size: int = 512, max_series: int = 0,
    datasets: str = "", data_dir: str | None = None, device: str = "cuda",
    timeout_s: int = 3600, runner=None, workers: str | int | None = None,
    upload_timeout_s: int | None = None, on_wait: Callable[[], None] | None = None,
    evidence_label: str = "",
) -> list[dict | None]:
    """:func:`run_bench_via_host` for several checkpoints in ONE paired
    sidecar pass on the pod (``--extra-checkpoint``) — one report (or
    ``None``) per checkpoint, each identical to its solo sweep. Never raises.

    Only :data:`BENCH_UPLOAD_FILES` are uploaded. Content-addressed
    checkpoints (``sha256-…`` dirs) go to a per-digest cache on the pod and
    are re-used when a previous upload of the same files completed, so a
    retried settlement does not upload again. The upload has its own budget
    (``upload_timeout_s``, default :data:`BENCH_UPLOAD_SECONDS_PER_CKPT` per
    checkpoint); ``timeout_s`` is the benchmark's, counted from when the
    uploads finish.

    ``on_wait`` (no ``runner`` only) is called every
    :data:`BENCH_WAIT_TICK_SECONDS` while the sidecar runs — the validator's
    weight keep-alive. Whatever comes back (reports, exit code, stderr) is
    kept by :func:`record_bench_evidence` under ``evidence_label``."""
    run = runner or run_ssh
    n = len(ckpt_dirs)
    out: list[dict | None] = [None] * n
    if n == 0:
        return out
    up_budget = (int(upload_timeout_s) if upload_timeout_s
                 else BENCH_UPLOAD_SECONDS_PER_CKPT * n)
    deadline = time.monotonic() + up_budget

    def step(argv, cap=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("public benchmark offload deadline expired")
        return run(argv, min(remaining, cap) if cap else remaining)
    name = Path(str(ckpt_dirs[0])).name or "ckpt"
    # 2026-11-27: the cache dirs live on the pod's large data mount — the
    # host's cache_root, else <workdir>/<dir> linked onto /workspace
    parent = f"{base_dir(host)}/_eval_offload"
    base = f"{parent}/{name}-{uuid.uuid4().hex}" + (f"-paired{n}" if n > 1 else "")
    cache = f"{parent}/cache"
    tag = uuid.uuid4().hex[:12]
    keys = [Path(str(d)).name if _cacheable(d) else "" for d in ckpt_dirs]
    if n == 1:
        scratch, reports = [f"{base}/checkpoint"], [f"{base}/report.json"]
    else:
        scratch = [f"{base}/checkpoint-{i}" for i in range(n)]
        reports = [f"{base}/report-{i}.json" for i in range(n)]
    ckpts = [f"{cache}/{k}" if k else s for k, s in zip(keys, scratch, strict=True)]
    try:
        # prep: the run dir, the cache, and a prune of old cache entries /
        # abandoned partial uploads (never the ones this sweep uses)
        keep = " ".join(f"-e {shlex.quote(k)}" for k in keys if k) or "-e ''"
        prune = (f"cd {shlex.quote(cache)} && rm -rf -- *.part-* && "
                 f"ls -1t | grep -vxF {keep} | tail -n +{BENCH_CACHE_KEEP} "
                 "| xargs -r rm -rf -- ; "
                 # trailing slash: find descends a symlinked parent too
                 f"find {shlex.quote(parent + '/')} -mindepth 1 -maxdepth 1 ! -name cache "
                 f"! -path {shlex.quote(base)} -mmin +{BENCH_STALE_RUN_MINUTES} "
                 "-exec rm -rf -- {} +")
        prep = step(build_ssh_argv(
            host, _placement(host, parent)
            + f"rm -rf {shlex.quote(base)} && mkdir -p {shlex.quote(base)} "
            + " ".join(shlex.quote(c) for k, c in zip(keys, ckpts, strict=True) if not k)
            + f" {shlex.quote(cache)} && ({prune} || true)"), 120)
        if prep.returncode != 0:
            log.warning("eval-offload prep failed on %s: %s", host.name, (prep.stderr or "")[-200:])
            return out
        for local, remote, key in zip(ckpt_dirs, ckpts, keys, strict=True):
            files = bench_upload_files(local)
            if not files:
                # not a checkpoint layout we know — copy the whole dir (legacy)
                scp = step(build_scp_argv(host, f"{str(local).rstrip('/')}/.", remote))
                if scp.returncode != 0:
                    log.warning("eval-offload scp to %s failed: %s", host.name,
                                (scp.stderr or "")[-300:])
                    return out
                continue
            manifest = bench_upload_manifest(files)
            if key:
                probe = step(build_ssh_argv(
                    host, f"head -c 65536 {shlex.quote(remote + '/' + _UPLOAD_MANIFEST)} "
                    f"2>/dev/null && touch {shlex.quote(remote)}"), 60)
                if probe.returncode == 0 and (probe.stdout or "") == manifest:
                    log.info("eval-offload: %s already on %s — upload skipped",
                             key[-24:], host.name)
                    continue
            need = sum(f.stat().st_size for f in files) + BENCH_DISK_HEADROOM_BYTES
            room = step(build_ssh_argv(host, bench_make_room_command(cache, keys, need)), 300)
            if not _room_ok(host, room, need, f"uploading {Path(str(local)).name[-24:]}"):
                return out
            dest = f"{remote}.part-{tag}" if key else remote
            if key:
                mk = step(build_ssh_argv(host, f"mkdir -p {shlex.quote(dest)}"), 60)
                if mk.returncode != 0:
                    log.warning("eval-offload prep failed on %s: %s", host.name,
                                (mk.stderr or "")[-200:])
                    return out
            t0 = time.monotonic()
            scp = step(build_scp_argv(host, [str(f) for f in files], dest + "/"))
            if scp.returncode != 0:
                log.warning("eval-offload scp to %s failed: %s", host.name,
                            (scp.stderr or "")[-300:])
                return out
            log.info("eval-offload: uploaded %d file(s), %.1f GB of %s to %s in %.0fs",
                     len(files), sum(f.stat().st_size for f in files) / 1e9,
                     Path(str(local)).name[-24:], host.name, time.monotonic() - t0)
            if key:
                # publish atomically: the manifest is written last, inside the
                # partial dir, then the dir replaces any stale cached copy
                fin = step(build_ssh_argv(
                    host, f"printf %s {shlex.quote(manifest)} > "
                    f"{shlex.quote(dest + '/' + _UPLOAD_MANIFEST)} && rm -rf {shlex.quote(remote)} "
                    f"&& mv {shlex.quote(dest)} {shlex.quote(remote)}"), 120)
                if fin.returncode != 0:
                    log.warning("eval-offload cache publish failed on %s: %s", host.name,
                                (fin.stderr or "")[-200:])
                    return out
        room = step(build_ssh_argv(
            host, bench_make_room_command(cache, keys, BENCH_DISK_HEADROOM_BYTES)), 300)
        if not _room_ok(host, room, BENCH_DISK_HEADROOM_BYTES, "the benchmark"):
            return out
        # the benchmark's own budget starts now, not at the first scp
        deadline = time.monotonic() + timeout_s
        cmd = build_bench_remote_command(
            host, ckpts[0], reports[0], suites=suites,
            num_samples=num_samples, batch_size=batch_size, max_series=max_series,
            datasets=datasets, data_dir=data_dir, device=device, workers=workers,
            extra=tuple(zip(ckpts[1:], reports[1:], strict=True)),
            timeout_s=max(1, int(deadline - time.monotonic()) - 15),
        )
        label = evidence_label or "+".join(Path(str(d)).name[-24:] for d in ckpt_dirs)
        bench_argv = build_ssh_argv(host, cmd)
        if on_wait is not None and runner is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("public benchmark offload deadline expired")
            proc = run_ssh_ticking(bench_argv, remaining, on_wait)
        else:
            proc = step(bench_argv)
        if proc.returncode != 0:
            log.warning("eval-offload benchmark (%s) failed on %s (exit %s): %s",
                        suites, host.name, proc.returncode, (proc.stderr or "")[-400:])
            record_bench_evidence(label, reports=list(out), proc=proc,
                                  note=f"sidecar exit {proc.returncode} on {host.name}")
            return out
        for i, rep in enumerate(reports):
            deadline = max(deadline, time.monotonic() + 120)
            cat = step(build_ssh_argv(host, f"cat {shlex.quote(rep)}"), 120)
            if cat.returncode != 0:
                log.warning("eval-offload report missing on %s: %s", host.name,
                            (cat.stderr or "")[-200:])
                continue
            out[i] = json.loads(cat.stdout)
        record_bench_evidence(label, reports=list(out), proc=proc, note=f"on {host.name}")
        return out
    except Exception as e:  # noqa: BLE001 — an eval helper must never raise into a round
        log.warning("eval-offload errored on %s: %s", host.name, e)
        record_bench_evidence(evidence_label or "sweep", reports=[None] * n,
                              note=f"errored on {host.name}: {type(e).__name__}: {e}")
        return [None] * n
    finally:
        with contextlib.suppress(Exception):
            # the run dir (reports + uncached copies) and this sweep's partial
            # uploads; the cache itself stays for the next sweep
            run(build_ssh_argv(host, f"rm -rf {shlex.quote(base)} "
                               f"{shlex.quote(cache)}/*.part-{tag}"), 15)


def gift_rows_via_host(
    host: RemoteHost, ckpt_dir: str | Path, *,
    datasets: str = "", num_samples: int = 100, batch_size: int = 512,
    data_dir: str | None = None, device: str = "cuda", timeout_s: int = 3600,
    runner=None,
) -> dict | None:
    """GIFT-Eval gate rows for one checkpoint, run on ``host`` (GPU). Semantics
    match :func:`cascade.eval.benchmarks.run_gift_rows`: ``None`` ⇒ the gate is
    uncomputable; a ``status`` other than ``"ok"`` ⇒ gift-eval skipped/errored."""
    report = run_bench_via_host(
        host, ckpt_dir, suites="gift-eval", num_samples=num_samples,
        batch_size=batch_size, datasets=datasets, data_dir=data_dir,
        device=device, timeout_s=timeout_s, runner=runner,
    )
    return gift_rows_from_report(report)
