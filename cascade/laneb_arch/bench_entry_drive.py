"""Box-side driver of the full public bench of ONE lane B (Track A) entry
(owner 2026-12-26: "I want the full gift score not a subsample").

    python -P -m cascade.laneb_arch.bench_entry_drive \\
        --digest <entry digest> --hotkey <ss58> --suites gift [--dry-run]

Rents ONE judge pod through :class:`.dispatch.LiumJudgeProvider` (the
operator's Lium account; the lane B SKU ladder, VRAM / RAM floors, price
cap and ``min_balance_usd``; the pinned judge image ``pod_image``), and on it:

1. pushes this release tree (git bundle STREAMED: ``git bundle | ssh``) and
   runs the lane B handshake (:func:`.handshake.check_hello`: code identity,
   torch 2.4.1+cu124, GPU type, no credentials, sandbox available, host RAM);
2. streams the entry (``tar | ssh``) from the box cache
   (``<work-dir>/entries/<digest>``; re-checked with
   :func:`.artifact.check_entry` and its digest) or, with ``--chain-toml``,
   fetched from the private vault (:func:`.intake.fetch_entry`);
3. streams each requested suite's data from ``--data-src`` (default
   ``/root/bench_data``, the pinned GIFT-Eval / BOOM / TIME revisions) or,
   with ``--data-ssh``, straight from another host (e.g. the lane D eval
   pod's ``/data/bench``, which also holds FEV): ``ssh src tar | ssh pod``,
   nothing staged on the box disk. ``--data-revision-override LABEL`` benches a
   DISGUISED copy instead (gift / boom / time whose markers carry LABEL; the
   result is marked ``disguised``: a diagnostic, never the benchmark);
4. starts :mod:`.bench_entry` detached on the pod (it installs the sidecar's
   own venv, opens the entry in the lane B sandbox and runs the official
   harness), polls it, pulls ``bench.json`` + the raw report, and
5. ALWAYS terminates the pod (``finally``; also on Ctrl-C / SIGTERM; the
   Lium TTL is the backstop) -- unless ``--keep-pod``.

Re-runs (owner 2026-12-26 "do the speed ups"): ``--keep-pod`` leaves the pod
this run rented up and prints its Lium name; ``--pod NAME`` runs on such a
kept pod (name ``laneb-bench-*`` only: never a dispatcher judge pod or the
lane D eval host) and NEVER terminates it (this run did not rent it; ``lium
rm NAME`` when done; its rent-time Lium TTL still applies). On a reused pod
the lane B handshake runs again, and work already there is skipped, each
skip logged:

* the code push, when the pod's hello already reports our release HEAD and
  package hash (the handshake proves the tree); otherwise it is pushed and
  stale files from an older release are cleaned (the sidecar venv kept);
* the sidecar ``uv sync``, when the venv's stamp (``uv.lock`` /
  ``pyproject.toml`` sha256 + the exact sync args = extras) matches
  (:func:`.bench_entry.venv_current`, decided on the pod);
* a suite's data stream, when the pod's push stamp (written only after a
  complete stream) and its on-pod marker (``_cascade_revision.json``; FEV
  ``manifest.json``) both equal the source marker's sha256.

Suites of one run share ONE sidecar process and ONE sandboxed entry (a
single child; :class:`.bench_entry.ForecastServer` serialises its batches
under a lock, one socket per sidecar process). Concurrency on one pod is the
sidecar's own ``--workers`` (cross-suite interleaved units, the report
identical for every value; default ``1``): the GPU half still runs through
the one sandbox child. With ``--workers 1`` suites run sequentially;
wall-clock parallelism beyond that is separate pods (one run per suite).

Nothing large is held in box memory (bundle, entry and data are streamed;
the pulled JSON is a few MB). The base config and parameter cap are the
lane B judge's: the pinned ``[lane_b_arch.reference]`` (cached under
``<work-dir>/reference/<digest>``) or ``--base-dir``. Display only: the
result is never a verdict, a crown or pay.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import shlex
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace

from .bench_entry import (
    DEFAULT_SETTINGS,
    OVERRIDE_RE,
    OVERRIDE_SUITES,
    REQUEST_SCHEMA,
    RESULT_FILE,
    SUITE_NAMES,
    checked_request,
    pinned_revisions,
)
from .pod import REMOTE_ROOT, PodHandle, PodInfraError, Transport

log = logging.getLogger("cascade.laneb_arch.bench_entry_drive")

DEFAULT_WORK_DIR = Path("/root/cascade/laneb_arch_work")
DEFAULT_ARCH_CONFIG = Path("/root/cascade/laneb_arch.toml")
DEFAULT_DATA_SRC = Path("/root/bench_data")
BENCH_DIR = "bench"                      # under the pod's REMOTE_ROOT
POLL_S = 60.0
MAX_POLL_FAILURES = 15                   # consecutive ssh failures before giving up
TTL_MARGIN_HOURS = 2.0                   # rent + install + pushes on top of the sweep
MARKER = "_cascade_revision.json"
FEV_MARKER = "manifest.json"
POD_LABEL_PREFIX = "laneb-bench-"        # every pod this tool rents; --pod accepts only these
RUNNER_PATTERN = "[c]ascade.laneb_arch.bench_entry run"   # bracket: pgrep never self-matches


class BenchRefused(RuntimeError):
    """A box-side check failed before anything was rented."""


# ── box-side preparation (no pod) ───────────────────────────────────────────


def release_root() -> Path:
    import cascade

    return Path(cascade.__file__).resolve().parent.parent


def release_identity(root: Path, *, run: Callable = subprocess.run) -> dict:
    """``{"git_head", "package_hash"}`` of the tree pushed to the pod; a
    tree with uncommitted changes under ``cascade/`` or ``benchmarks/`` is
    refused (the pod checks out HEAD, so the handshake would refuse it after
    a paid rent)."""
    from ..eval.lane_d_handshake import local_identity

    st = run(["git", "-C", str(root), "status", "--porcelain", "--", "cascade", "benchmarks"],
             capture_output=True, text=True, check=False)
    if st.returncode != 0:
        raise BenchRefused(f"{root} is not a git tree")
    if st.stdout.strip():
        raise BenchRefused(f"{root} has uncommitted changes under cascade/ or benchmarks/ "
                           "(the pod runs HEAD; the handshake would refuse it)")
    ident = local_identity(root)
    return {"git_head": ident.git_head, "package_hash": ident.package_hash}


def resolve_base(cfg, work_dir: Path, base_dir: Path | None) -> tuple[Path, dict, int]:
    """``(base dir, base moe table, param cap)``: the lane B judge's base
    (the pinned reference, else ``--base-dir``, e.g. a lane D king)."""
    from .artifact import sha256_file
    from .config import lane_d_param_cap, reference_digest

    if base_dir is None:
        if not cfg.reference:
            raise BenchRefused("no [lane_b_arch.reference] pinned: pass --base-dir")
        base_dir = Path(work_dir) / "reference" / reference_digest(cfg.reference)
        if not (base_dir / "config.json").is_file():
            raise BenchRefused(f"the pinned reference is not cached at {base_dir} (the "
                               "dispatcher fetches it at a settlement): pass --base-dir")
        if sha256_file(base_dir / "config.json") != str(cfg.reference["config_sha256"]):
            raise BenchRefused(f"{base_dir}/config.json is not the pinned reference config")
    conf = json.loads((Path(base_dir) / "config.json").read_text(encoding="utf-8"))
    moe = conf.get("moe") if isinstance(conf, dict) else None
    if not isinstance(moe, dict) or not moe:
        raise BenchRefused(f"{base_dir}/config.json has no moe table")
    _params, cap = lane_d_param_cap(cfg, Path(base_dir) / "weights.safetensors")
    return Path(base_dir), moe, int(cap)


def resolve_entry(digest: str, hotkey: str, work_dir: Path, entry_dir: Path | None,
                  vault=None) -> Path:
    """The entry's directory: ``--entry-dir``, else the box cache, else
    (``vault`` given) a fresh fetch into the cache."""
    if entry_dir is not None:
        return Path(entry_dir)
    cached = Path(work_dir) / "entries" / digest
    if (cached / "entry.json").is_file():
        return cached
    if vault is None:
        raise BenchRefused(f"entry {digest[:16]} is not cached at {cached}: pass --chain-toml "
                           "(vault fetch) or --entry-dir")
    from .intake import fetch_entry

    return fetch_entry(vault, hotkey, digest, cached)


def check_local_data(src: Path, suites: Sequence[str], pinned: Mapping[str, str]) -> dict:
    """``{suite: local dir}``; every dir present with the pinned revision's
    download marker (FEV: its hash manifest present; the pod verifies it)."""
    out = {}
    for s in suites:
        d = Path(src) / SUITE_NAMES[s]
        if not d.is_dir():
            raise BenchRefused(f"no {s} data at {d} (use --data-ssh for a host that has it)")
        if s == "fev":
            if not (d / "manifest.json").is_file():
                raise BenchRefused(f"{d}/manifest.json missing (FEV is hash-pinned)")
        else:
            try:
                rev = json.loads((d / MARKER).read_text(encoding="utf-8")).get("revision")
            except (OSError, ValueError):
                rev = None
            if rev != pinned.get(s):
                raise BenchRefused(f"{d}: revision {rev!r} is not the pinned {pinned.get(s)!r}")
        out[s] = d
    return out


def build_request(*, art, digest: str, hotkey: str, suites: Sequence[str], settings: Mapping,
                  base_moe: Mapping, param_cap: int, contexts: Sequence[int], root: Path,
                  host_mem_cap_mb: int, timeout_s: int,
                  data_revision_override: str | None = None) -> dict:
    from .moe_rule import pyramid_sha256

    req = {"schema": REQUEST_SCHEMA, "digest": digest, "hotkey": hotkey,
           "suites": list(suites), "settings": dict(settings),
           "entry": {"context": int(art.context), "format": art.format_id,
                     "side_inputs": list(art.side_inputs)},
           "contexts": sorted({int(c) for c in contexts} | {int(art.context)}),
           "base_moe": dict(base_moe), "param_cap": int(param_cap),
           # the file hash only: the box never imports the torch-backed module
           "pyramid_sha256": pyramid_sha256(SimpleNamespace(
               __file__=str(Path(root) / "cascade" / "trainer" / "pyramid_model.py"))),
           "host_mem_cap_mb": int(host_mem_cap_mb), "timeout_s": int(timeout_s)}
    if data_revision_override is not None:
        req["data_revision_override"] = str(data_revision_override)
    return checked_request(req)


# ── the pod ─────────────────────────────────────────────────────────────────


def pod_label(digest: str, *, token: str | None = None) -> str:
    """A pod name prefix UNIQUE per run. Lium pods are addressed by name
    (``get_ip`` / ``lium rm``): two benches of one digest at once (live
    2026-12-26: two disguised GIFT runs beside a BOOM/TIME/FEV run of the
    same entry) shared ``laneb-bench-<digest10>-0``, so one run's handshake
    reached the other run's pod and its terminate removed a third pod."""
    return f"{POD_LABEL_PREFIX}{digest[:10]}-{token or uuid.uuid4().hex[:8]}"


def judge_provider(cfg, work_dir: Path, *, ttl_hours: float):
    """:class:`.dispatch.LiumJudgeProvider` with the lane B judge's rental
    rules (ladder, floors, price cap, balance floor) and a TTL that covers
    the sweep. The eval-host fields of the dispatch config are unused here."""
    from .dispatch import DispatchConfig, LiumJudgeProvider
    from .handshake import POD_MEM_HEADROOM_MB

    dc = DispatchConfig(eval_hosts=Path("/dev/null"), eval_host_name="", eval_cache_dir="",
                        eval_pool_root="", pool_pins=Path("/dev/null"), public_indexes={},
                        work_dir=Path(work_dir), intake_state_dir=Path("/dev/null"),
                        min_host_ram_mb=int(cfg.host_mem_cap_mb) + POD_MEM_HEADROOM_MB,
                        ttl_hours=float(ttl_hours))
    return LiumJudgeProvider(dc)


def marker_name(suite: str) -> str:
    """The file that pins a suite's data dir (its identity for skips)."""
    return FEV_MARKER if suite == "fev" else MARKER


def local_marker_sha(d: Path, suite: str) -> str | None:
    import hashlib

    try:
        return hashlib.sha256((Path(d) / marker_name(suite)).read_bytes()).hexdigest()
    except OSError:
        return None


def remote_marker_sha(src: PodHandle, suite: str, src_root: str = "/data/bench",
                      *, transport: Callable = Transport) -> str | None:
    """sha256 of ``suite``'s marker on a ``--data-ssh`` host (None if absent)."""
    path = f"{src_root.rstrip('/')}/{SUITE_NAMES[suite]}/{marker_name(suite)}"
    try:
        out = transport(src).ssh(f"sha256sum {shlex.quote(path)} 2>/dev/null || true",
                                 timeout=120)
    except PodInfraError:
        return None
    word = out.stdout.decode("utf-8", "replace").split()
    return word[0] if word and len(word[0]) == 64 else None


def _data_stamp(tr, suite: str) -> str:
    return f"{tr.remote_root}/{BENCH_DIR}/data/.{SUITE_NAMES[suite]}.pushed"


def pod_data_current(tr, suite: str, want: str | None) -> bool:
    """True iff the pod holds a COMPLETE push of ``suite`` whose marker is
    ``want``: the push stamp (written only after the stream finished) and
    the on-pod marker both hash to it."""
    if not want:
        return False
    d = f"{tr.remote_root}/{BENCH_DIR}/data/{SUITE_NAMES[suite]}/{marker_name(suite)}"
    try:
        out = tr.ssh(f"cat {shlex.quote(_data_stamp(tr, suite))} 2>/dev/null; echo; "
                     f"sha256sum {shlex.quote(d)} 2>/dev/null || true", timeout=120)
    except PodInfraError:
        return False
    lines = out.stdout.decode("utf-8", "replace").splitlines() + ["", ""]
    stamp, on_pod = lines[0].strip(), (lines[1].split() or [""])[0]
    return stamp == want and on_pod == want


def push_suite_data(tr, suite: str, argv: list[str], want: str | None, *,
                    reused: bool, stamp: bool = True) -> bool:
    """Stream ``suite``'s data unless a reused pod already has it (logged);
    True when it was streamed. The push stamp is cleared first and written
    only after a complete stream, so an interrupted push is never skipped.
    ``stamp`` False (a pod this run rents and terminates): just the stream."""
    name = SUITE_NAMES[suite]
    if not stamp:
        log.info("bench: streaming %s data to the pod", suite)
        tr.push_stream(argv, f"{BENCH_DIR}/data/{name}")
        return True
    if reused and pod_data_current(tr, suite, want):
        log.info("bench: %s data already on the pod (marker sha256 %s): stream skipped",
                 suite, want[:12])
        return False
    stamp = shlex.quote(_data_stamp(tr, suite))
    tr.ssh(f"mkdir -p {tr.remote_root}/{BENCH_DIR}/data && rm -f {stamp}", timeout=120)
    log.info("bench: streaming %s data to the pod", suite)
    tr.push_stream(argv, f"{BENCH_DIR}/data/{name}")
    if want:
        tr.ssh(f"cat > {stamp}", timeout=120, input_bytes=want.encode())
    return True


def data_source_argv(suite: str, *, local: Mapping[str, Path] | None = None,
                     src: PodHandle | None = None, src_root: str = "/data/bench") -> list[str]:
    """The argv writing ``suite``'s data dir as a tar stream on stdout."""
    name = SUITE_NAMES[suite]
    if src is not None:
        path = f"{src_root.rstrip('/')}/{name}"
        return Transport(src).ssh_argv(f"tar -C {shlex.quote(path)} -cf - .")
    return ["tar", "-C", str(local[suite]), "-cf", "-", "."]


POD_DATA_ROOT = "/data/bench"


def runner_command(remote_root: str = REMOTE_ROOT) -> str:
    """Start :mod:`.bench_entry` DETACHED on the pod (it outlives an ssh
    drop); its exit code lands in ``bench/exit_code``. The pushed data is
    linked at :data:`POD_DATA_ROOT` first: FEV's pinned ``tasks.yaml`` names
    its datasets by absolute ``/data/bench/fev/...`` paths (the eval host's
    layout); a fresh pod has no ``/data/bench`` (a real dir there refuses)."""
    b = f"{remote_root}/{BENCH_DIR}"
    py = shlex.join([".venv/bin/python", "-P", "-m", "cascade.laneb_arch.bench_entry", "run",
                     "--req", f"{b}/request.json", "--entry", f"{b}/entry",
                     "--data", POD_DATA_ROOT, "--out", f"{b}/out"])
    inner = f"{py}; echo $? > {shlex.quote(b + '/exit_code')}"
    # a reused pod still holds the previous run's out/ (status, report,
    # bench.json): never read back as this run's
    d = shlex.quote(POD_DATA_ROOT)
    link = (f"if [ -e {d} ] && [ ! -L {d} ]; then echo '{POD_DATA_ROOT} exists' >&2; exit 1; "
            f"fi; mkdir -p {shlex.quote(str(Path(POD_DATA_ROOT).parent))} && "
            f"ln -sfn {shlex.quote(b + '/data')} {d}")
    return (f"{link} && cd {shlex.quote(remote_root + '/code')} && "
            f"rm -rf {shlex.quote(b + '/exit_code')} {shlex.quote(b + '/out')} "
            f"&& (setsid nohup sh -c {shlex.quote(inner)} > {shlex.quote(b + '/run.log')} 2>&1 "
            f"< /dev/null &) && echo started")


def wait_done(tr, *, deadline_s: float, sleep: Callable[[float], None] = time.sleep,
              clock: Callable[[], float] = time.monotonic, poll_s: float = POLL_S) -> str:
    """Poll the pod until the runner's exit code exists; returns it
    (``PodInfraError`` on the deadline or too many ssh failures)."""
    b = f"{tr.remote_root}/{BENCH_DIR}"
    cmd = (f"if test -f {b}/exit_code; then echo EXIT $(cat {b}/exit_code); "
           f"else echo RUNNING $(cat {b}/out/status.json 2>/dev/null | head -c 400); fi")
    end = clock() + float(deadline_s)
    fails, last = 0, ""
    while True:
        try:
            line = tr.ssh(cmd, timeout=120).stdout.decode("utf-8", "replace").strip()
            fails = 0
        except PodInfraError as e:
            fails += 1
            if fails >= MAX_POLL_FAILURES:
                raise PodInfraError(f"pod unreachable for {fails} polls ({e})") from e
            line = ""
        if line.startswith("EXIT"):
            return line.split(maxsplit=1)[1].strip() if " " in line else "?"
        if line and line != last:
            log.info("bench: %s", line[:300])
            last = line
        if clock() >= end:
            raise PodInfraError(f"bench still running at the deadline ({deadline_s:.0f} s)")
        sleep(poll_s)


def _tail(tr, rel: str, n: int = 40) -> str:
    try:
        out = tr.ssh(f"tail -n {int(n)} {tr.remote_root}/{BENCH_DIR}/{rel} 2>/dev/null || true",
                     timeout=120)
        return out.stdout.decode("utf-8", "replace")
    except PodInfraError:
        return ""


def sku_of_gpu(gpu_model: str, cfg) -> str:
    """The allowed GPU type a reused pod reports (longest name first, so
    ``L40S`` wins over ``L40``); "" when none (the handshake then refuses)."""
    from .config import ALLOWED_SKUS

    model = str(gpu_model or "").lower().replace(" ", "")
    for sku in sorted(ALLOWED_SKUS, key=len, reverse=True):
        if sku.lower() in model:
            return sku
    return ""


def _hello_or_none(tr) -> dict | None:
    try:
        got = tr.hello()
    except PodInfraError:
        return None
    return got if isinstance(got, dict) else None


def check_idle(tr) -> None:
    """A reused pod must not be running a bench already (another run's
    out/ and data would be overwritten under it)."""
    out = tr.ssh(f"pgrep -f {shlex.quote(RUNNER_PATTERN)} >/dev/null && echo BUSY || echo IDLE",
                 timeout=120)
    if b"BUSY" in out.stdout:
        raise PodInfraError("a bench runner is already running on this pod")


def clean_code_command(remote_root: str = REMOTE_ROOT) -> str:
    """After a push onto a reused pod: drop files of an older release that
    ``cp -a`` left in ``code/`` (they would change the package hash), keeping
    the judge-venv link and the sidecar venv."""
    c = shlex.quote(f"{remote_root}/code")
    return (f"git -C {c} checkout -q -f HEAD -- . && "
            f"git -C {c} clean -q -ffdx -e /.venv -e /benchmarks/.venv")


def push_code(tr, root: Path, ident: Mapping, *, reused: bool) -> dict:
    """The release on the pod; returns its hello. A reused pod already at our
    HEAD + package hash is not pushed again (logged)."""
    if reused:
        hello = _hello_or_none(tr)
        if hello and hello.get("git_head") == ident["git_head"] \
                and hello.get("package_hash") == ident["package_hash"]:
            log.info("bench: pod already runs release %s (package %s): code push skipped",
                     ident["git_head"][:12], ident["package_hash"][:12])
            return hello
    tr.push_code_stream(root, ident["git_head"])
    if reused:
        tr.ssh(clean_code_command(tr.remote_root), timeout=300)
    return tr.hello()


def run_on_pod(tr, *, pod: PodHandle, cfg, ident: Mapping, root: Path, entry_dir: Path,
               request: Mapping, sources: Mapping[str, list[str]], out: Path,
               deadline_s: float, sleep=time.sleep, clock=time.monotonic,
               reused: bool = False,
               data_ids: Mapping[str, Callable[[], str | None]] | None = None) -> dict:
    """Everything after the rent (the caller terminates the pod, or not).
    ``reused``: a pod of an earlier run (``--pod``): checked idle, and the
    code / data already there are skipped (module docstring). ``data_ids``:
    per suite, the source marker's sha256 (computed lazily); given for a pod
    that outlives this run (``--pod`` / ``--keep-pod``), whose data pushes
    are then stamped; None = the plain streams of a pod terminated after."""
    from .handshake import check_hello

    if reused:
        check_idle(tr)
    hello = push_code(tr, root, ident, reused=reused)
    sku = pod.sku or (sku_of_gpu(hello.get("gpu_model", ""), cfg) if reused else "")
    pod_ident = check_hello(hello, expected_git_head=ident["git_head"],
                            expected_package_hash=ident["package_hash"], cfg=cfg,
                            expected_sku=sku)
    log.info("bench: handshake ok (%s, %s)", pod_ident["pod_gpu"], pod_ident["pod_code_hash"][:12])
    tr.push_dir(Path(entry_dir), f"{BENCH_DIR}/entry")
    streamed = []
    for s, argv in sources.items():
        want = (data_ids or {}).get(s)
        if push_suite_data(tr, s, argv, want() if want else None, reused=reused,
                           stamp=data_ids is not None):
            streamed.append(s)
    b = f"{tr.remote_root}/{BENCH_DIR}"
    tr.ssh(f"mkdir -p {b} && cat > {b}/request.json", timeout=120,
           input_bytes=json.dumps(request, sort_keys=True).encode())
    tr.ssh(runner_command(tr.remote_root), timeout=120)
    log.info("bench: runner started on %s", pod.pod_id)
    code = wait_done(tr, deadline_s=deadline_s, sleep=sleep, clock=clock)
    out.parent.mkdir(parents=True, exist_ok=True)
    stem = out.with_suffix("")
    got: dict = {"exit_code": code, "pod": {"sku": sku or pod.sku, **dict(pod_ident)},
                 "streamed": streamed}
    try:
        tr.fetch_file(f"{BENCH_DIR}/out/status.json", Path(f"{stem}.status.json"))
        got["status"] = json.loads(Path(f"{stem}.status.json").read_text(encoding="utf-8"))
    except (PodInfraError, OSError, ValueError):
        got["status"] = None
    try:
        tr.fetch_file(f"{BENCH_DIR}/out/{RESULT_FILE}", out)
        got["result"] = json.loads(out.read_text(encoding="utf-8"))
    except (PodInfraError, OSError, ValueError):
        got["result"] = None
    with contextlib.suppress(PodInfraError, OSError):
        tr.fetch_file(f"{BENCH_DIR}/out/report.json", Path(f"{stem}.report.json"))
    if got["result"] is None or code != "0":
        got["run_log"] = _tail(tr, "run.log")
        got["sidecar_log"] = _tail(tr, "out/sidecar.log")
    return got


def summary_lines(result: Mapping | None) -> list[str]:
    if not isinstance(result, Mapping):
        return ["no result"]
    lines = []
    if result.get("disguised"):
        lines.append(f"DISGUISED data {result.get('data_revision_override')} (not the "
                     f"benchmark; pinned {result.get('pinned_revisions')})")
    for s, rec in (result.get("suites") or {}).items():
        lines.append(f"{s}: crps {rec.get('crps')} mase {rec.get('mase')} "
                     f"n_items {rec.get('n_items')} partial {rec.get('partial')} "
                     f"status {rec.get('status')} method {rec.get('bench_method')} "
                     f"data {str(rec.get('data_revision') or '')[:12]}")
    fc = result.get("forecast") or {}
    lines.append(f"complete {result.get('complete')}; forecast calls {fc.get('calls')} "
                 f"series {fc.get('series')} errors {fc.get('errors')} "
                 f"pad_keys {fc.get('pad_keys')}")
    return lines


# ── CLI ─────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -P -m cascade.laneb_arch.bench_entry_drive",
                                description="Full public bench of one lane B (Track A) entry "
                                            "on a rented judge pod (display only).")
    p.add_argument("--digest", required=True)
    p.add_argument("--hotkey", required=True)
    p.add_argument("--suites", default="gift",
                   help="comma list of " + ",".join(SUITE_NAMES) + " (default gift)")
    p.add_argument("--arch-config", type=Path, default=DEFAULT_ARCH_CONFIG)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--entry-dir", type=Path, default=None)
    p.add_argument("--base-dir", type=Path, default=None,
                   help="base checkpoint dir (config.json + weights.safetensors); default "
                        "the pinned [lane_b_arch.reference] in <work-dir>/reference")
    p.add_argument("--chain-toml", type=Path, default=None,
                   help="the validator's chain toml: vault fetch of an uncached entry and "
                        "the [lane_d] contexts")
    p.add_argument("--data-src", type=Path, default=DEFAULT_DATA_SRC)
    p.add_argument("--data-ssh", default=None,
                   help="user@host:port of a host holding the data (streamed host -> pod)")
    p.add_argument("--data-key", action="append", default=None,
                   help="ssh key for --data-ssh (repeatable; default the pod keys)")
    p.add_argument("--data-root", default="/data/bench")
    p.add_argument("--data-revision-override", default=None, metavar="LABEL",
                   help="bench a DISGUISED copy of the suites (gift/boom/time) whose data "
                        "markers carry LABEL (e.g. disguised-mix-<manifest sha256>) instead "
                        "of the pinned revision; the result is marked disguised (a "
                        "diagnostic, never the benchmark)")
    p.add_argument("--num-samples", type=int, default=DEFAULT_SETTINGS["num_samples"])
    p.add_argument("--batch-size", type=int, default=DEFAULT_SETTINGS["batch_size"])
    p.add_argument("--max-series", type=int, default=DEFAULT_SETTINGS["max_series"],
                   help="0 = the full benchmark (default; anything else is a smoke run)")
    p.add_argument("--workers", default=DEFAULT_SETTINGS["workers"])
    p.add_argument("--timeout-hours", type=float, default=6.0)
    p.add_argument("--out", type=Path, default=None,
                   help="result JSON (default <work-dir>/bench/<digest>.json)")
    p.add_argument("--dry-run", action="store_true",
                   help="every box-side check and the request; rent nothing")
    p.add_argument("--pod", default=None, metavar="NAME",
                   help="run on an already-rented judge pod (its Lium name, laneb-bench-*, "
                        "e.g. one an earlier --keep-pod run left up); never terminated by "
                        "this run; code / sidecar venv / data already on it are skipped")
    p.add_argument("--keep-pod", action="store_true",
                   help="do not terminate the pod this run rents; its name is printed for "
                        "--pod (remove it with lium rm NAME; its Lium TTL still applies)")
    return p


def _ssh_host(spec: str, keys) -> PodHandle:
    user, _, rest = spec.rpartition("@")
    host, _, port = rest.partition(":")
    kw = {"key_paths": tuple(keys)} if keys else {}
    return PodHandle(pod_id="data-src", host=host, port=int(port or 22), user=user or "root", **kw)


def _vault(chain_toml: Path):
    from ..lane_d.hippius_vault import S3VaultStorage, VaultClient, VaultEndpoint
    from ..shared.config import load_chain_config
    from ..shared.config.lane_d_ops import lane_d_ops_config

    cfg = load_chain_config(chain_toml)
    ops = lane_d_ops_config(cfg)
    vault = S3VaultStorage(VaultClient(VaultEndpoint.from_storage(cfg.storage,
                                                                 bucket=ops.vault_bucket)))
    return vault, tuple(int(c) for c in cfg.lane_d.contexts)


def drive(args, *, provider=None, transport: Callable | None = None, root: Path | None = None,
          run: Callable = subprocess.run, sleep=time.sleep, clock=time.monotonic) -> dict:
    """The CLI's body (injectable for tests). Returns ``{"request", "plan",
    "outcome"?}``; raises :class:`BenchRefused` before any rent."""
    from ..eval.lane_d_scorer import SCORER_CONTEXTS
    from .artifact import ArtifactRefused, check_entry
    from .config import load_arch_config

    digest, hotkey = str(args.digest).strip(), str(args.hotkey).strip()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise BenchRefused("--digest must be 64 lower-case hex")
    suites = [s.strip() for s in str(args.suites).split(",") if s.strip()]
    bad = [s for s in suites if s not in SUITE_NAMES]
    if bad or not suites or len(set(suites)) != len(suites):
        raise BenchRefused(f"--suites: unknown or repeated {bad or suites}")
    cfg = load_arch_config(args.arch_config)
    if not cfg.pod_image:
        raise BenchRefused(f"{args.arch_config}: no pod_image pinned")
    root = Path(root) if root is not None else release_root()
    ident = release_identity(root, run=run)
    vault, contexts = (None, tuple(SCORER_CONTEXTS))
    if args.chain_toml is not None:
        vault, contexts = _vault(args.chain_toml)
    base_dir, base_moe, cap = resolve_base(cfg, args.work_dir, args.base_dir)
    entry_dir = resolve_entry(digest, hotkey, args.work_dir, args.entry_dir, vault)
    try:
        art = check_entry(entry_dir, cfg, param_cap=cap, contexts=tuple(SCORER_CONTEXTS))
    except ArtifactRefused as e:
        raise BenchRefused(f"entry refused: {e}") from e
    if art.entry_digest != digest:
        raise BenchRefused(f"{entry_dir} is entry {art.entry_digest[:16]}, not {digest[:16]}")
    if art.side_inputs:
        raise BenchRefused(f"entry declares side inputs {list(art.side_inputs)}: the public "
                           "suites carry none")
    pinned = pinned_revisions(root)
    override = args.data_revision_override
    if override is not None:
        override = str(override).strip()
        if not OVERRIDE_RE.match(override):
            raise BenchRefused(f"--data-revision-override must match {OVERRIDE_RE.pattern}")
        if any(s not in OVERRIDE_SUITES for s in suites):
            raise BenchRefused(f"--data-revision-override covers only {list(OVERRIDE_SUITES)} "
                               "(FEV is pinned by its manifest hashes)")
        if override in pinned.values():
            raise BenchRefused("--data-revision-override names a pinned revision")
        log.warning("bench: DISGUISED data: suites %s must carry revision %s (the result is "
                    "marked disguised, never the benchmark)", ",".join(suites), override)
    expected = {s: override for s in suites} if override else pinned
    settings = {"num_samples": int(args.num_samples), "batch_size": int(args.batch_size),
                "max_series": int(args.max_series), "workers": str(args.workers)}
    timeout_s = int(float(args.timeout_hours) * 3600)
    request = build_request(art=art, digest=digest, hotkey=hotkey, suites=suites,
                            settings=settings, base_moe=base_moe, param_cap=cap,
                            contexts=contexts, root=root, host_mem_cap_mb=cfg.host_mem_cap_mb,
                            timeout_s=timeout_s, data_revision_override=override)
    if args.data_ssh:
        src = _ssh_host(args.data_ssh, args.data_key)
        sources = {s: data_source_argv(s, src=src, src_root=args.data_root) for s in suites}
        # each suite's marker sha256 (the data skip on a reused pod), read lazily
        data_ids = {s: (lambda s=s: remote_marker_sha(src, s, args.data_root)) for s in suites}
        data_desc = f"{args.data_ssh}:{args.data_root}"
    else:
        local = check_local_data(args.data_src, suites, expected)
        sources = {s: data_source_argv(s, local=local) for s in suites}
        data_ids = {s: (lambda s=s: local_marker_sha(local[s], s)) for s in suites}
        data_desc = str(args.data_src)
    reuse = str(getattr(args, "pod", None) or "").strip()
    keep = bool(getattr(args, "keep_pod", False))
    if reuse and not reuse.startswith(POD_LABEL_PREFIX):
        raise BenchRefused(f"--pod {reuse!r}: only a {POD_LABEL_PREFIX}* pod this tool rented "
                           "can be reused (never a dispatcher judge pod or an eval host)")
    # a disguised result never replaces the entry's real bench file
    stem = f"{digest}.{override}" if override else digest
    out = Path(args.out) if args.out else Path(args.work_dir) / "bench" / f"{stem}.json"
    plan = {"digest": digest, "hotkey": hotkey, "suites": suites, "settings": settings,
            "entry_dir": str(entry_dir), "context": art.context, "base_dir": str(base_dir),
            "param_cap": cap, "data": data_desc, "release": {"root": str(root), **ident},
            "pod": {"sku": cfg.pod_sku, "image": cfg.pod_image, "reuse": reuse or None,
                    "keep": keep}, "out": str(out),
            "timeout_s": timeout_s, "max_series": settings["max_series"],
            "data_revision_override": override}
    if args.dry_run:
        return {"request": request, "plan": plan}
    provider = provider if provider is not None else judge_provider(
        cfg, args.work_dir, ttl_hours=float(args.timeout_hours) + TTL_MARGIN_HOURS)
    transport = transport or (lambda pod: Transport(pod))
    if reuse:
        # NOT rented here: never terminated here, whatever happens
        pod = provider.attach(reuse)
        log.warning("bench: reusing %s at %s:%s; it is NOT terminated by this run "
                    "(lium rm %s when done)", pod.pod_id, pod.host, pod.port, pod.pod_id)
    else:
        label = pod_label(digest)
        pod = provider.rent(sku=cfg.pod_sku, image=cfg.pod_image, label=label)
        log.warning("bench: rented %s (%s) at %s:%s; %s", pod.pod_id, pod.sku, pod.host,
                    pod.port, "KEPT after this run (--keep-pod)" if keep
                    else "it is terminated when this command ends")
    outcome: dict = {"pod_id": pod.pod_id, "rented": not reuse}
    try:
        outcome.update(run_on_pod(transport(pod), pod=pod, cfg=cfg, ident=ident, root=root,
                                  entry_dir=entry_dir, request=request, sources=sources,
                                  out=out, deadline_s=timeout_s + 3600, sleep=sleep,
                                  clock=clock, reused=bool(reuse),
                                  data_ids=data_ids if (reuse or keep) else None))
    except Exception as e:  # noqa: BLE001 — reported; the pod still goes (unless kept)
        outcome["error"] = f"{type(e).__name__}: {e}"[:1000]
    finally:
        if reuse or keep:
            outcome["terminated"] = False
            outcome["kept"] = True
            log.warning("bench: pod %s left running (%s); next run: --pod %s",
                        pod.pod_id, "reused" if reuse else "--keep-pod", pod.pod_id)
        else:
            try:
                provider.terminate(pod.pod_id)
                outcome["terminated"] = True
            except Exception as e:  # noqa: BLE001 — loud: a pod may be left running
                outcome["terminated"] = False
                outcome["terminate_error"] = f"{type(e).__name__}: {e}"
                log.error("bench: TERMINATE FAILED for %s (%s): remove it by hand (lium rm)",
                          pod.pod_id, e)
    return {"request": request, "plan": plan, "outcome": outcome}


def _sigterm(_signum, _frame):  # pragma: no cover — turns SIGTERM into the finally path
    raise SystemExit(143)


def main(argv: list[str] | None = None) -> int:  # pragma: no cover — box CLI
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    signal.signal(signal.SIGTERM, _sigterm)
    try:
        got = drive(args)
    except BenchRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    if args.dry_run:
        print(json.dumps(got["plan"], indent=1, sort_keys=True))
        return 0
    oc = got["outcome"]
    for line in summary_lines(oc.get("result")):
        print(line)
    if oc.get("error"):
        print(f"error: {oc['error']}", file=sys.stderr)
    for k in ("run_log", "sidecar_log"):
        if oc.get(k):
            print(f"--- {k} (tail) ---\n{oc[k]}", file=sys.stderr)
    if oc.get("kept"):
        print(f"pod {oc.get('pod_id')} is still running: reuse it with --pod {oc.get('pod_id')}"
              f"; remove it with: lium rm {oc.get('pod_id')}", file=sys.stderr)
    elif not oc.get("terminated"):
        print(f"WARNING: pod {oc.get('pod_id')} may still be running", file=sys.stderr)
    print(f"result: {got['plan']['out']}", file=sys.stderr)
    return 0 if oc.get("result") and oc["result"].get("complete") else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = ["BenchRefused", "build_parser", "build_request", "check_idle", "check_local_data",
           "clean_code_command", "data_source_argv", "drive", "judge_provider",
           "local_marker_sha", "pod_data_current", "pod_label", "push_code", "push_suite_data",
           "release_identity", "remote_marker_sha", "resolve_base", "resolve_entry",
           "run_on_pod", "runner_command", "sku_of_gpu", "summary_lines", "wait_done"]
