"""The judge pod's job entry point (pod only; torch is imported by the
sandboxed children, never by this trusted parent).

    python -P -m cascade.laneb_arch.pod_job hello
    python -P -m cascade.laneb_arch.pod_job run --req <dir> --out <dir>

``<req>`` (pushed by the box; NO targets, NO scores, NO credentials)::

    request.json    the job spec (:data:`REQUEST_SCHEMA`)
    histories.npz   h0..h{n-1}: every window's history, live, public and the
                    smoke set MIXED in the box's shuffled order, so a model
                    cannot tell a smoke batch from a scored one; ``(L,)`` or
                    ``(C, L)`` (lane D's channel pick already applied)

Owner 2026-12-11 (judged like lane D): ``request.json`` ``horizons`` gives
every window its own ``h`` (lane D's GIFT bands); each batch of ``order``
holds ONE ``h`` and one model call forecasts it jointly (a ``(C, L)``
window is C rows of the recipe's output, :func:`split_batch`). Every
model's forecasts are written to ``forecasts.npz`` FLAT (``(sum C_i * h_i,
9)``, :func:`.stats.pack`); the box unpacks them with the shapes it built.
The smoke (export / verifier) windows stay univariate at ONE horizon
(``smoke_horizon``): the exported graph is traced at one shape.
    ref/            the lane D king checkpoint (wall reference; the bar
                    while the arch slot is vacant), or the pinned lane B
                    reference (owner 2026-12-21; ``ref.sha256`` in the
                    request, re-hashed here before it loads)
    king/           the sitting arch king's entry files (only when one sits)
    entry/          the entry's model/ package, weights.safetensors, config.json

Three SEPARATE sandbox launches, one model each:

1. the lane D king (repo code): the wall reference, and the bar while the
   slot is vacant; then, when an arch king sits, the arch king (its own
   launch) as the bar; per-batch walls measured by this parent;
2. the entry: forecasts every batch under the hard wall bound (per batch
   ``<= batch_slack x k_arch x`` the bar's wall on the same batch, plus the
   ``k_arch`` bound on the total), GPU memory measured outside; then exports
   its graph on the smoke windows;
3. the trusted verifier (``which = verify``, no miner code): the MoE rule
   on the exported graph (:mod:`.verify`).

Blame (security audit 2026-12-08, incentive audit): an entry fault — build,
MoE rule, timeout, its own NaN / inf, malformed output, wall or memory cap —
is a CHARGED LOSS (``entry.ok = false``, never retried). A bar fault on a
window is kept as a non-finite row (the box scores it as the bar losing that
window); a bar that cannot run at all is ``king.ok = false`` (the box
strikes / vacates it and re-pairs against the lane D king). Only provably
OUR faults (``SandboxInfraError``: isolation, spawn, nvidia-smi) are
``infra`` and retried.

Re-attach: a finished ``<out>/reply.json`` for the same job key is returned
as is (a restarted box never re-runs a judged job on the pod).

Owner 2026-12-09 additions:

* ``ref_q`` (the lane D king's forecasts) is returned whenever an arch king
  sits: the box judges the entry against BOTH kings.
* Window independence: after its scored batches every MINER model (entry
  and arch king) re-forecasts the box-chosen hidden ``audit`` windows one at
  a time; a relative difference above ``audit_tol`` (or a different
  finite / non-finite pattern) is ``batch_coupled`` — a charged loss for the
  entry, a bar fault for the king. Owner 2026-12-29 (:mod:`.coupling`): a
  mismatch only FLAGS the window; :func:`_confirm` re-runs every flagged
  window in a second launch (alone and in a batch of another composition)
  and only a ``systematic`` or ``gross`` result is ``batch_coupled``
  (routing-flip noise is recorded as ``flip``, no fault). The reply's
  ``coupling`` record carries the numbers.
* ``defence``: the entry slot holds the sitting arch king (re-check against
  the lane D king): its window faults are kept as rows, no wall cap / export
  / verifier (all passed when it was crowned).
* Side information (``req/side.json``): ``graph/1`` is computed here (numpy,
  :func:`.side.graph_features`, misaligned cohorts refused); ``text/1`` /
  ``vision/1`` by the pinned encoders in their own trusted sandbox launch
  (``which = encode``) from :data:`ENCODER_CACHE` (files staged only when
  their sha256 equals the pin; else ``infra``). Every miner model gets the
  same arrays, only for its declared channels.

Owner 2026-12-28 ~23:40 (:mod:`.disguise`): a ``retro`` request (``kings/<slot>/``,
``retro.kings``, ``retro.audit``) scores every past arch king, each in its own
launch with the run check (batches, finite output, the singleton audit), and the
reference on disguised copies only (:func:`_retro_kings`).

Owner 2026-12-10 (option A): ``request.json`` ``base`` (the
``base_model`` pin: repo, files, runtime, params) makes the pod run the
base model (e.g. Chronos-3, torch >= 2.7) in ITS OWN pinned runtime image
(``runtime = <repo>@sha256:...``, :func:`compute_base`, the standalone
:mod:`.base_runner`), from :data:`BASE_CACHE` (files staged only when their
sha256 equals the pin), no network. Its forecasts are ``base_q``; any base
failure is ``infra`` (ours, retried). Contestant models keep the pinned
torch 2.4.1 environment.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from .stats import pack

# /3 + /2 (owner 2026-12-11, judged like lane D): every window its own
# horizon (``horizons``, batches of one h) and maybe (C, L) multichannel;
# forecasts.npz holds each model's ragged forecasts flat (.stats.pack).
REQUEST_SCHEMA = "laneb-arch-request/3"
REPLY_SCHEMA = "laneb-arch-reply/2"
# the external-screen hardening's materialised state (only when the request asks)
MATERIALISED_FILE = "materialised.safetensors"
# POD-TIME TODO (owner): the pod image (or the job push) carries the pinned
# encoder files at <ENCODER_CACHE>/<repo with "/" -> "__">/<file>.
ENCODER_CACHE = os.environ.get("CASCADE_LANEB_ENCODERS", "/opt/cascade-encoders")
# Owner 2026-12-10 (option A): the base model's pinned files live at
# <BASE_CACHE>/<repo with "/" -> "__">/<file>; it runs in its own pinned
# runtime image (base_model.runtime) through this container CLI.
BASE_CACHE = os.environ.get("CASCADE_LANEB_BASE_MODELS", "/opt/cascade-base-models")
BASE_DOCKER = os.environ.get("CASCADE_LANEB_BASE_DOCKER", "docker")
BASE_TIMEOUT_S = 3600
# The container's read-only inputs are staged HERE, never under the job dir:
# Lium pods mount /root as gocryptfs (FUSE) and dockerd cannot bind-mount
# from it ("change mount propagation ... no such file", 2026-12-10 e2e).
BASE_STAGE = os.environ.get("CASCADE_LANEB_BASE_STAGE", "/tmp")


class BaseModelError(RuntimeError):
    """The base model could not produce finite forecasts: always OUR fault
    (``infra``, retried), never charged to a miner."""


# Production pods (2026-12-12): a freshly rented judge pod has no model
# files. The TRUSTED parent (never the sandbox) fetches each pinned public
# file from the Hugging Face Hub at the pin's ``revision`` when it is missing
# or not the pinned sha256, writes it atomically and re-checks the sha256.
# No credential is used (public, Apache-2.0 repos). 0 = never fetch.
FETCH_PINNED = os.environ.get("CASCADE_LANEB_FETCH_PINNED", "1") != "0"
HF_ENDPOINT = os.environ.get("CASCADE_LANEB_HF_ENDPOINT", "https://huggingface.co")


def _sha256_file(f: Path) -> str:
    h = hashlib.sha256()
    with f.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_pinned(repo: str, revision: str, files: dict, cache: Path, *,
                  fetch: bool | None = None, opener=None) -> list[str]:
    """Make ``cache/<repo with "/" -> "__">/<name>`` hold every pinned file
    at its sha256: fetch a missing or mismatched one from the Hub at the
    pinned ``revision`` (a 40-hex commit, never a branch). Returns the names
    fetched. Raises ``ValueError`` when a file cannot be brought to its pin."""
    import re
    import urllib.request

    fetch = FETCH_PINNED if fetch is None else fetch
    src = cache / str(repo).replace("/", "__")
    got = []
    for name, sha in sorted(files.items()):
        f = src / name
        if f.is_file() and _sha256_file(f) == sha:
            continue
        if not fetch:
            raise ValueError(f"{repo}: {name} missing or not the pinned sha256")
        if not re.fullmatch(r"[0-9a-f]{40}", str(revision or "")):
            raise ValueError(f"{repo}: {name} missing or not the pinned sha256, and the pin "
                             "has no 40-hex revision to fetch it at")
        url = f"{HF_ENDPOINT}/{repo}/resolve/{revision}/{name}"
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f.name + ".part")
        try:
            with (opener or urllib.request.urlopen)(url, timeout=600) as r, tmp.open("wb") as out:
                shutil.copyfileobj(r, out, 1 << 22)
        except OSError as e:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"{repo}: fetch {name} failed ({type(e).__name__})") from e
        if _sha256_file(tmp) != sha:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"{repo}: fetched {name} is not the pinned sha256")
        tmp.replace(f)
        got.append(name)
    return got


def ref_pin_problem(ref_dir: Path, pins) -> str | None:
    """Owner 2026-12-21: with a pinned lane B reference the request's
    ``ref.sha256`` names both files; the trusted parent re-hashes what the
    box pushed into ``ref/`` before anything loads it. ``None`` when every
    file matches (or no pins were sent: the lane D king rule, whose files
    the box checked against the lane D manifest)."""
    if not pins:
        return None
    if not isinstance(pins, dict):
        return "ref.sha256 is not a table"
    for name, sha in sorted(pins.items()):
        f = Path(ref_dir) / str(name)
        if "/" in str(name) or not f.is_file():
            return f"reference {name} missing"
        if _sha256_file(f) != str(sha):
            return f"reference {name} is not the pinned sha256"
    return None


def _stage_base(base: dict, dest: Path, cache: Path) -> None:
    """Copy the base model's pinned files (sha256-checked) into ``dest``."""
    try:
        ensure_pinned(str(base["repo"]), str(base.get("revision") or ""), base["files"], cache)
    except ValueError as e:
        raise BaseModelError(f"base model: {e}") from e
    src = cache / str(base["repo"]).replace("/", "__")
    dest.mkdir(parents=True, exist_ok=True)
    for name, sha in sorted(base["files"].items()):
        f = src / name
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != sha:
            raise BaseModelError(f"base model: {name} missing or not the pinned sha256")
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest / name)


def base_docker_argv(runtime: str, bin_dir: Path, in_dir: Path, *,
                     docker: str = BASE_DOCKER, gpu: bool = True) -> list[str]:
    """The container launch: the pinned image by digest, no network, a
    read-only root, the runner + inputs mounted read-only and NO writable
    host path (the reply is the npz on stdout)."""
    argv = [docker, "run", "--rm", "--network", "none", "--read-only",
            "--tmpfs", "/tmp", "--ipc", "host",
            "-v", f"{bin_dir}:/job/bin:ro", "-v", f"{in_dir}:/job/in:ro",
            "-e", "HF_HUB_OFFLINE=1", "-e", "TRANSFORMERS_OFFLINE=1"]
    if gpu:
        argv += ["--gpus", "all"]
    return argv + ["--entrypoint", "python", runtime, "/job/bin/base_runner.py", "/job/in"]


def _tail(b) -> str:
    return (b.decode("utf-8", "replace") if isinstance(b, bytes) else str(b or ""))[-300:]


def base_rows(hists, horizons) -> tuple[list[np.ndarray], list[int]]:
    """The base model's univariate rows: a univariate window is one row, a
    ``(C, L)`` window its C channels as C independent rows (owner
    2026-12-11: the base model is a univariate forecaster and lane D has no
    univariate-model path; each kept channel is forecast on its own
    history), each at its window's ``h``. Row order = window order,
    channels ascending, so the rows' ``(h, 9)`` blocks concatenated are the
    windows' :func:`.stats.pack` layout. Pure."""
    from ..eval.lane_d_scorer import forecast_rows

    rows, hs = [], []
    for hist, h in zip(hists, horizons, strict=True):
        a = np.asarray(hist, dtype=np.float64)
        if forecast_rows([a])[0] == 1:
            rows.append(a.reshape(-1))
            hs.append(int(h))
        else:
            rows += [a[c] for c in range(a.shape[0])]
            hs += [int(h)] * a.shape[0]
    return rows, hs


def compute_base(work: Path, base: dict, hists, horizons, *, run=None,
                 cache: Path | None = None, docker: str | None = None,
                 stage: str | None = None) -> np.ndarray:
    """The pinned base model's forecasts of every window at its own ``h``
    (:func:`base_rows`), flat ``(sum C_i * h_i, 9)`` (the
    :func:`.stats.pack` layout), from its own runtime image (trusted, no
    miner code). ``horizons``: one ``h`` per window (an int = every window).
    Any failure, a wrong shape or a non-finite value is :class:`BaseModelError`."""
    import subprocess
    import tempfile

    root = work / "base"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    st = Path(tempfile.mkdtemp(prefix="laneb-base-", dir=stage or BASE_STAGE))
    try:
        hz = ([int(horizons)] * len(hists) if np.ndim(horizons) == 0
              else [int(h) for h in horizons])
        rows, row_h = base_rows(hists, hz)
        return _run_base(root, st, base, rows, row_h, run=run or subprocess.run,
                         cache=cache, docker=docker)
    finally:
        shutil.rmtree(st, ignore_errors=True)


def _run_base(root: Path, st: Path, base: dict, hists, row_h: list[int], *, run, cache,
              docker) -> np.ndarray:
    import subprocess

    runtime = str(base["runtime"])
    bin_dir, in_dir = st / "bin", st / "in"
    for d in (bin_dir, in_dir):
        d.mkdir(parents=True)
    shutil.copyfile(Path(__file__).with_name("base_runner.py"), bin_dir / "base_runner.py")
    _stage_base(base, in_dir / "model", Path(cache or BASE_CACHE))
    np.savez(in_dir / "histories.npz", **{f"h{i}": np.asarray(h) for i, h in enumerate(hists)})
    (in_dir / "spec.json").write_text(json.dumps(
        {"n": len(hists), "prediction_lengths": [int(h) for h in row_h], "device": "cuda",
         "quantile_levels": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
         "params": dict(base.get("params") or {})}, sort_keys=True), encoding="utf-8")
    dk = docker or BASE_DOCKER
    try:
        pull = run([dk, "pull", "-q", runtime], capture_output=True, timeout=1800)
        if pull.returncode != 0:
            raise BaseModelError(f"base model: pull {runtime} failed: {_tail(pull.stderr)}")
        res = run(base_docker_argv(runtime, bin_dir, in_dir, docker=dk),
                  capture_output=True, timeout=BASE_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise BaseModelError(f"base model: container failed: {e}") from e
    if res.returncode != 0:
        raise BaseModelError(f"base model: exit {res.returncode}: {_tail(res.stderr)}")
    import io

    try:
        with np.load(io.BytesIO(res.stdout or b""), allow_pickle=False) as z:
            q = np.array(z["base_q"])
            (root / "meta.json").write_text(str(z["meta"]), encoding="utf-8")
    except (ValueError, KeyError, OSError, EOFError) as e:
        raise BaseModelError(f"base model: no readable reply ({type(e).__name__})") from e
    if q.shape != (int(sum(row_h)), 9):
        raise BaseModelError(f"base model: shape {q.shape} != {(int(sum(row_h)), 9)}")
    if not np.isfinite(q).all():
        raise BaseModelError("base model: non-finite forecasts")
    return q.astype(np.float64)


class TimestralError(RuntimeError):
    """The pinned Timestral reference could not forecast the copies: always
    OUR fault (``infra``, retried), never charged to a miner."""


# Owner 2026-12-30 (lane B judging scales across pods): the duel rule's
# Timestral-209M reference runs ON the judge pod (the judge image's frozen
# uv.lock environment carries the [marketcast] extra: timestral a534bdbd on
# torch 2.4.1), in its own process (the trusted parent never imports torch),
# instead of serially on the lane D eval host. Its pinned files are fetched
# by the trusted parent like the base model's (``ensure_pinned``).
TIMESTRAL_CACHE = os.environ.get("CASCADE_LANEB_TIMESTRAL", BASE_CACHE)
TIMESTRAL_TIMEOUT_S = 3600          # unless the request's timestral.timeout_s says less


def compute_timestral(work: Path, tspec: dict, hists, horizons, *, run=None,
                      cache: Path | None = None, python: str | None = None) -> np.ndarray:
    """The pinned reference's forecasts of ``hists`` (each at its own
    ``horizons[i]``), flat ``(sum C_i * h_i, 9)`` (the :func:`.stats.pack`
    layout), by :mod:`.host_reference` (the very code the eval host ran) in a
    subprocess over a local snapshot whose files are the pin's sha256s
    (``tspec``: ``name``, ``repo``, ``revision``, ``files`` ``{name: sha256}``).
    Any failure is :class:`TimestralError`."""
    import subprocess

    from .host_reference import request_items
    from .service import savez_streamed

    root = Path(work) / "timestral"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    c = Path(cache or TIMESTRAL_CACHE)
    try:
        ensure_pinned(str(tspec["repo"]), str(tspec.get("revision") or ""),
                      dict(tspec["files"]), c)
    except (ValueError, KeyError) as e:
        raise TimestralError(f"pin: {e}") from e
    snap = c / str(tspec["repo"]).replace("/", "__")
    inp, outp = root / "in.npz", root / "out.npz"
    hz = [int(h) for h in horizons]
    savez_streamed(inp, request_items([{"history": h} for h in hists], hz, str(tspec["name"])))
    argv = [python or sys.executable, "-P", "-m", "cascade.laneb_arch.host_reference",
            "--in", str(inp), "--out", str(outp), "--device", "cuda", "--snapshot", str(snap)]
    try:
        to = min(float(tspec.get("timeout_s") or TIMESTRAL_TIMEOUT_S), TIMESTRAL_TIMEOUT_S * 4)
        res = (run or subprocess.run)(argv, capture_output=True, timeout=to)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise TimestralError(f"run: {type(e).__name__}") from e
    lines = [ln for ln in (res.stdout or b"").decode("utf-8", "replace").splitlines()
             if ln.strip()]
    try:
        rep = json.loads(lines[-1])
    except (IndexError, ValueError):
        raise TimestralError(f"exit {res.returncode}: {_tail(res.stderr)}") from None
    if not rep.get("ok") or int(rep.get("windows", -1)) != len(hz):
        raise TimestralError(str(rep.get("error") or "window count")[:300])
    try:
        with np.load(outp, allow_pickle=False) as z:
            q = np.array(z["ref_q"], dtype=np.float64)
    except (OSError, KeyError, ValueError) as e:
        raise TimestralError(f"no readable forecasts ({type(e).__name__})") from e
    _rows, row_h = base_rows(hists, hz)
    want = int(sum(row_h))
    if q.shape != (want, 9):
        raise TimestralError(f"shape {q.shape} != {(want, 9)}")
    shutil.rmtree(root, ignore_errors=True)
    return q


def audit_problem(batch_q: np.ndarray, single_q: np.ndarray, tol: float) -> float | None:
    """Relative mean-absolute difference of a window's batched forecast vs
    its singleton re-run; ``inf`` when the finite pattern differs; None
    when both are entirely non-finite (nothing to compare). Pure
    (:func:`.coupling.rel_diff`)."""
    from .coupling import rel_diff

    return rel_diff(batch_q, single_q)


def _gross(what: str, i: int, kind: str):
    """A finite-pattern / shape mismatch: ``batch_coupled`` at once, never
    noise (:mod:`.coupling`, verdict ``gross``); the record names the window."""
    from .coupling import classify
    from .sandbox import EntryFault

    e = EntryFault("batch_coupled", f"gross: {what} (window {int(i)})")
    e.coupling = classify([{"i": int(i), "kind": kind, "d1": float("inf")}], audit_n=0,
                          tol=0.0, gross_reason=what)
    return e


def other_batch(i: int, batches, horizons: list[int]) -> list[int]:
    """A batch of a DIFFERENT composition holding window ``i`` (the confirm
    re-run, :mod:`.coupling`): the next batch of the same horizon that does
    not hold ``i`` (cyclic, in ``batches`` order), ``i`` placed in its
    middle and one member dropped to keep the size; without another batch of
    that horizon, ``i``'s own batch-mates reversed, half of them. Pure."""
    h = horizons[i]
    own_at = next((k for k, b in enumerate(batches) if i in b), None)
    own = list(batches[own_at]) if own_at is not None else [i]
    n = len(batches)
    start = 0 if own_at is None else own_at + 1
    for k in range(n):
        b = list(batches[(start + k) % n])
        if b and i not in b and horizons[b[0]] == h:
            keep = b[:max(1, len(own) - 1)]
            mid = len(keep) // 2
            return keep[:mid] + [i] + keep[mid:]
    mates = [j for j in own if j != i][::-1]
    mates = mates[:max(1, len(mates) // 2)] if mates else []
    mid = len(mates) // 2
    return mates[:mid] + [i] + mates[mid:]


def _confirm(work: Path, code_root: Path, model_dir: Path, mspec: dict, hists, horizons,
             flags: list, batches, q, singles: dict, *, limits, gpu_mem_cap_mb: int,
             side_arrays, timeout, audit_n: int, tol: float, gross_tol: float,
             max_fraction: float, min_windows: int,
             deadline_at: float | None = None) -> dict:
    """Owner 2026-12-29 (:mod:`.coupling`): every flagged window (up to
    ``CONFIRM_MAX``, largest first) is re-run after the model's other
    launches are closed (the GPU to itself; no wall recorded) in TWO new
    sandbox launches: a SECOND SINGLETON launch (``s2``, alone) and then a
    SECOND BATCH launch, the window inside a batch of a different
    composition (:func:`other_batch`, ``b2``). ``d2 = rel(b2, s2)`` and
    ``s_rel = rel(s1, s2)`` compare ACROSS launches, so a model that caches
    by input hash inside a launch cannot answer its own re-run. Returns the
    coupling record when the flags are noise (``clean`` / ``flip``); raises
    ``batch_coupled`` (``e.coupling`` = the record) when they are
    ``systematic`` or ``gross``. No flag = no launch. ``deadline_at``
    (re-audit 4, N2: a retro king's total deadline): every confirm call's
    timeout and both launches' boots are bounded by the time left;
    overrunning it is the king's own ``retro_deadline``."""
    from .coupling import CONFIRM_MAX, classify, coupled, detail
    from .sandbox import EntryFault
    from .sandbox import launch as _launch

    def launch(work, **kw):
        if deadline_at is not None:
            lim = kw.get("limits")
            boot = _left(deadline_at, float(getattr(lim, "boot_seconds", 600.0)))
            if lim is not None and boot < float(lim.boot_seconds):
                kw["limits"] = dataclasses.replace(lim, boot_seconds=float(boot))
        return _launch(work, **kw)

    flags = [dict(f) for f in flags]
    if flags:
        pick = sorted(range(len(flags)), key=lambda k: (-float(flags[k]["d1"]),
                                                        int(flags[k]["i"])))[:CONFIRM_MAX]
        side_inputs = tuple(mspec.get("side_inputs") or ())
        s2: dict = {}
        sess = launch(work, code_root=code_root, model_dir=model_dir, spec=mspec,
                      limits=limits, gpu_mem_cap_mb=gpu_mem_cap_mb)
        try:                                  # the second singleton launch
            for k in pick:
                i = int(flags[k]["i"])
                one = sess.forecast([hists[i]], horizons[i],
                                    timeout=_left(deadline_at, timeout),
                                    record_wall=False,
                                    side=model_side(side_arrays or {}, side_inputs, [i]))
                ref = np.asarray(q[i])
                s2[i] = one.reshape(ref.shape) if one.size == ref.size else one
        finally:
            sess.close()
        sess = launch(work, code_root=code_root, model_dir=model_dir, spec=mspec,
                      limits=limits, gpu_mem_cap_mb=gpu_mem_cap_mb)
        try:                                  # the second batch launch
            for k in pick:
                f = flags[k]
                i = int(f["i"])
                h = horizons[i]
                b2 = other_batch(i, batches, horizons)
                out = sess.forecast([hists[j] for j in b2], h,
                                    timeout=_left(deadline_at, timeout),
                                    record_wall=False,
                                    side=model_side(side_arrays or {}, side_inputs, b2))
                got = split_batch(out, [hists[j] for j in b2], h)
                if got is None:
                    raise EntryFault("forecast_malformed", f"confirm batch: shape {out.shape}")
                f["d2"] = audit_problem(got[b2.index(i)], s2[i], tol) or 0.0
                f["b2_n"] = len(b2)
                if i in singles:
                    f["s_rel"] = audit_problem(singles[i], s2[i], tol) or 0.0
        finally:
            sess.close()
    rec = classify(flags, audit_n=audit_n, tol=tol, gross_tol=gross_tol,
                   max_fraction=max_fraction, min_windows=min_windows)
    if coupled(rec):
        e = EntryFault("batch_coupled", detail(rec))
        e.coupling = rec
        raise e
    return rec


def coupling_terms(spec: dict) -> dict:
    """The request's coupling thresholds (absent = the module defaults)."""
    from .coupling import GROSS_TOL, MAX_FRACTION, MIN_WINDOWS

    mf = spec.get("coupled_max_fraction")
    return {"tol": float(spec.get("audit_tol") or 0.0),
            "gross_tol": float(spec.get("coupled_gross_tol") or GROSS_TOL),
            "max_fraction": float(MAX_FRACTION if mf is None else mf),
            "min_windows": int(spec.get("coupled_min_windows") or MIN_WINDOWS)}


def _phase(flags, phase: str) -> list:
    """The flags of one launch, tagged with its phase (main audit, the
    fresh launch's audits and decoys, the retro run check)."""
    return [{**f, "phase": phase} for f in flags]


def _flags_of(sess, phase: str) -> tuple[list, dict]:
    """``(flags tagged with phase, first singletons)`` of a closed pass."""
    return (_phase(getattr(sess, "audit_flags", ()), phase),
            dict(getattr(sess, "audit_singles", {}) or {}))


def _fault(e) -> dict:
    """A model's fault record in the reply (with its coupling record)."""
    rec = {"ok": False, "code": e.code, "detail": e.detail}
    if getattr(e, "coupling", None) is not None:
        rec["coupling"] = e.coupling
    return rec


def _stage_encoders(side: dict, dest: Path, cache: Path) -> None:
    """Copy each used encoder's pinned files (sha256-checked) into ``dest``."""
    from .side import ENCODED

    for ch in side["channels"]:
        if ch not in ENCODED:
            continue
        pin = side["pins"][ch]
        try:
            ensure_pinned(str(pin["repo"]), str(pin.get("revision") or ""), pin["files"], cache)
        except ValueError as e:
            from .sandbox import SandboxInfraError

            raise SandboxInfraError(f"encoder {ch}: {e}") from e
        src = cache / str(pin["repo"]).replace("/", "__")
        sub = dest / ch.split("/")[0]
        sub.mkdir(parents=True, exist_ok=True)
        for name, sha in pin["files"].items():
            f = src / name
            if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != sha:
                from .sandbox import SandboxInfraError

                raise SandboxInfraError(f"encoder {ch}: {name} missing or not the pinned sha256")
            shutil.copyfile(f, sub / name)


def compute_side(work: Path, code_root: Path, req: Path, hists, lim) -> dict:
    """The per-window side arrays of the job (trusted; no miner code):
    ``anchor_ts`` / ``step_s`` (calendar), ``graph`` (numpy, here), ``text``
    / ``vision`` (the encode launch). ``{}`` when no side request exists."""
    path = req / "side.json"
    if not path.is_file():
        return {}
    from .side import ENCODED, GRAPH, graph_features

    side = json.loads(path.read_text(encoding="utf-8"))
    n = len(hists)
    if any(len(side[k]) != n for k in ("anchor_ts", "step_s", "cohort")):
        raise ValueError("side request is not window-aligned")
    out = {"anchor_ts": np.asarray(side["anchor_ts"], dtype=np.int64),
           "step_s": np.asarray(side["step_s"], dtype=np.int64)}
    if GRAPH in side["channels"]:
        out["graph"] = graph_features(hists, side["cohort"], side["anchor_ts"], side["step_s"])
    if set(side["channels"]) & set(ENCODED):
        from .sandbox import launch

        edir = work / "encode_in"
        shutil.rmtree(edir, ignore_errors=True)
        edir.mkdir(parents=True)
        shutil.copyfile(path, edir / "side.json")
        shutil.copyfile(req / "histories.npz", edir / "histories.npz")
        _stage_encoders(side, edir, Path(ENCODER_CACHE))
        es = launch(work, code_root=code_root, model_dir=edir,
                    spec={"which": "encode", "n": n}, limits=lim, gpu=side.get("device") == "cuda")
        try:
            got = dict(es.ready_arrays)
        finally:
            es.close()
        for k in ("text", "vision"):
            if k in got:
                if got[k].shape[0] != n or not np.isfinite(got[k]).all():
                    raise ValueError(f"encoder {k}: bad output {got[k].shape}")
                out[k] = got[k]
    return out


def model_side(side_arrays: dict, side_inputs, idx) -> dict | None:
    """One batch's side arrays for a model's declared channels."""
    if not side_inputs:
        return None
    from .sandbox_child import side_payload

    return side_payload(tuple(side_inputs), side_arrays, idx)


def _batches(order: list[list[int]], n: int, horizons: list[int]) -> list[list[int]]:
    seen = sorted(i for b in order for i in b)
    if seen != list(range(n)):
        raise ValueError("batch order must cover every window exactly once")
    if any(len({horizons[i] for i in b}) != 1 for b in order):
        raise ValueError("every batch must hold windows of one horizon")
    return [list(b) for b in order]


def split_orders(spec: dict, n: int, horizons: list[int]):
    """``(main order, fresh)`` of a request. Without ``fresh`` the main order
    covers every window (unchanged). With it (owner 2026-12-26 augmentation
    guard, red team): the main order covers every window except the aug
    windows; ``fresh["order"]`` covers the aug windows and the ``decoys``
    (plain windows forecast again) exactly once; ``fresh["audit"]`` (every
    singleton re-run of the job) indexes any window. Pure; raises
    ``ValueError`` on a malformed layout."""
    fresh = spec.get("fresh")
    if not fresh:
        return _batches(spec["order"], n, horizons), None
    main = [list(map(int, b)) for b in spec["order"]]
    forder = [list(map(int, b)) for b in fresh["order"]]
    decoys = sorted(int(i) for i in fresh.get("decoys") or ())
    audit = [int(i) for i in fresh.get("audit") or ()]
    m_seen = sorted(i for b in main for i in b)
    f_seen = sorted(i for b in forder for i in b)
    if len(set(m_seen)) != len(m_seen) or len(set(f_seen)) != len(f_seen):
        raise ValueError("a window is batched twice in one pass")
    aug = sorted(set(f_seen) - set(decoys))
    if not set(decoys) <= set(m_seen) or not set(decoys) <= set(f_seen):
        raise ValueError("decoys must be main windows batched again in the fresh pass")
    if sorted(m_seen + aug) != list(range(n)):
        raise ValueError("main + aug windows must cover every window exactly once")
    if any(not 0 <= i < n for i in audit) or len(set(audit)) != len(audit):
        raise ValueError("fresh audit indices out of range or repeated")
    if any(len({horizons[i] for i in b}) != 1 for b in main + forder):
        raise ValueError("every batch must hold windows of one horizon")
    return main, {"order": forder, "decoys": decoys, "audit": sorted(audit), "aug": aug}


def _fresh_pass(work: Path, code_root: Path, model_dir: Path, mspec: dict, hists, horizons,
                fresh: dict, q_main: list, *, limits, gpu_mem_cap_mb: int, timeouts,
                side_arrays, audit_tol: float, audit_timeout):
    """A NEW sandbox launch of a miner model (owner 2026-12-26 red team: no
    process or state shared with the main pass, so a model that caches by
    input hash gains nothing): the aug windows mixed with the decoys, then
    every singleton audit re-run (against the main pass's forecasts for a
    plain window, this launch's for an aug one). A decoy whose fresh
    forecast differs from its main one beyond ``audit_tol`` is FLAGGED
    (owner 2026-12-29, :mod:`.coupling`: confirmed in a second launch by
    :func:`_confirm`; a finite-pattern change is ``batch_coupled`` at once).
    Returns ``(merged forecasts, walls, peak_mb, audit_max_rel, flags,
    singles)``: aug windows from this launch, the rest from main."""

    sess, fq = _run_model(work, code_root, model_dir, mspec, hists, fresh["order"], horizons,
                          limits=limits, gpu_mem_cap_mb=gpu_mem_cap_mb, timeouts=timeouts,
                          side_arrays=side_arrays, audit=fresh["audit"], audit_tol=audit_tol,
                          audit_timeout=audit_timeout, q0=q_main)
    try:
        worst = sess.audit_max_rel or 0.0
        flags, _ = _flags_of(sess, "fresh")
        for i in fresh["decoys"]:
            d = audit_problem(q_main[i], fq[i], audit_tol)
            if d is None:
                continue
            if not math.isfinite(d):
                raise _gross("a decoy's finite pattern depends on its launch", i, "decoy")
            worst = max(worst, d)
            if not d <= audit_tol:
                # owner 2026-12-29: a flag, confirmed in a second launch
                # (.coupling), never batch_coupled on its own
                flags.append({"i": int(i), "kind": "decoy", "phase": "fresh", "d1": d})
        aug = set(fresh["aug"])
        merged = [fq[i] if i in aug else q_main[i] for i in range(len(q_main))]
        return (merged, list(sess.walls), int(sess.peak_mb), worst, flags,
                dict(getattr(sess, "audit_singles", {})))
    finally:
        sess.close()


def split_batch(out: np.ndarray, hists, h: int) -> list[np.ndarray] | None:
    """One batch's forecast (the recipe's rows: 1 per univariate window, C
    per ``(C, L)`` one, ``(rows, h, 9)``) as per-window ``(h, 9)`` /
    ``(C, h, 9)`` arrays; ``None`` when the row count or shape is wrong."""
    from ..eval.lane_d_scorer import forecast_rows

    rows = forecast_rows(hists)
    out = np.asarray(out, dtype=np.float64)
    if out.shape != (sum(rows), int(h), 9):
        return None
    res, at = [], 0
    for r in rows:
        blk = out[at:at + r]
        res.append(blk[0] if r == 1 else blk)
        at += r
    return res


def _left(deadline_at: float | None, t):
    """The call's timeout under a total deadline (re-audit 3, H-A): past the
    deadline the KING's own ``retro_deadline`` fault."""
    if deadline_at is None:
        return t
    from .sandbox import EntryFault

    rem = float(deadline_at) - time.monotonic()
    if rem <= 0.0:
        raise EntryFault("retro_deadline", "past its retro deadline (its own wall)")
    return rem if t is None else min(float(t), rem)


def _run_model(work: Path, code_root: Path, model_dir: Path, spec: dict, hists, order,
               horizons: list[int], *, limits, gpu_mem_cap_mb: int, timeouts=None,
               side_arrays: dict | None = None, audit=(), audit_tol: float = 0.0,
               audit_timeout: float | None = None, q0=None, deadline_at: float | None = None):
    from .sandbox import EntryFault, launch
    from .stats import window_shapes

    sess = launch(work, code_root=code_root, model_dir=model_dir, spec=spec, limits=limits,
                  gpu_mem_cap_mb=gpu_mem_cap_mb)
    side_inputs = tuple(spec.get("side_inputs") or ())
    try:
        shapes = window_shapes([{"history": hh, "h": h}
                                for hh, h in zip(hists, horizons, strict=True)])
        # q0: another launch's forecasts (the fresh pass audits against them)
        q = ([np.array(x, dtype=np.float64) for x in q0] if q0 is not None
             else [np.full(s, np.nan) for s in shapes])
        for j, b in enumerate(order):
            t = _left(deadline_at, None if timeouts is None else timeouts[j])
            h = horizons[b[0]]
            out = sess.forecast([hists[i] for i in b], h, timeout=t,
                                side=model_side(side_arrays or {}, side_inputs, b))
            got = split_batch(out, [hists[i] for i in b], h)
            if got is None:
                raise EntryFault("forecast_malformed", f"batch {j}: shape {out.shape}")
            for i, g in zip(b, got, strict=True):
                q[i] = g
        worst = 0.0
        flags, singles = [], {}
        for i in audit:                     # hidden singleton re-runs (window independence)
            one = sess.forecast([hists[i]], horizons[i],
                                timeout=_left(deadline_at, audit_timeout), record_wall=False,
                                side=model_side(side_arrays or {}, side_inputs, [i]))
            one = one.reshape(q[i].shape) if one.size == q[i].size else one
            d = audit_problem(q[i], one, audit_tol)
            if d is None:
                continue
            if not math.isfinite(d):
                raise _gross("a window's finite pattern / shape depends on its batch", i, "audit")
            worst = max(worst, d)
            if not d <= audit_tol:
                # owner 2026-12-29 (.coupling): a FLAG, confirmed by
                # _confirm in a second launch; never batch_coupled on its own
                flags.append({"i": int(i), "kind": "audit", "d1": d})
                singles[int(i)] = np.array(one, dtype=np.float64)
        sess.audit_max_rel = worst if len(audit) else None
        sess.audit_flags, sess.audit_singles = flags, singles
        return sess, q
    except BaseException:
        sess.close()
        raise


def _export_smoke(sess, spec: dict, hists, horizons, side_arrays, ent_spec: dict):
    """The verifier's graph export of the entry on the request's smoke
    windows (univariate public windows at ``smoke_horizon``)."""
    from .sandbox import SandboxInfraError

    smoke = [int(i) for i in spec["smoke"]]
    smoke_h = int(spec["smoke_horizon"])
    if not smoke or any(np.ndim(hists[i]) != 1 or horizons[i] != smoke_h for i in smoke):
        raise SandboxInfraError("smoke windows must be univariate at smoke_horizon")
    return sess.export([hists[i] for i in smoke], smoke_h,
                       side=model_side(side_arrays, ent_spec["side_inputs"], smoke))


def run_job(req: Path, out: Path, *, code_root: Path) -> dict:
    import time

    from .sandbox import EntryFault, Limits, SandboxInfraError

    t_start = time.monotonic()

    spec = json.loads((req / "request.json").read_text(encoding="utf-8"))
    if spec.get("schema") != REQUEST_SCHEMA:
        raise ValueError("not a laneb-arch request")
    done = out / "reply.json"
    if done.is_file():
        prev = json.loads(done.read_text(encoding="utf-8"))
        if prev.get("job_key") == spec["job_key"]:
            return prev                                        # re-attach, never re-run
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    with np.load(req / "histories.npz", allow_pickle=False) as z:
        hists = [np.array(z[f"h{i}"], dtype=np.float64) for i in range(int(spec["n"]))]
    horizons = [int(h) for h in spec["horizons"]]
    if len(horizons) != len(hists):
        raise ValueError("one horizon per window")
    order, fresh = split_orders(spec, len(hists), horizons)
    defence = bool(spec.get("defence"))
    audit = [int(i) for i in spec.get("audit") or ()]
    if fresh and (audit or defence):
        raise ValueError("a fresh pass carries every audit and never a defence")
    # the trusted ref forecasts the main batches, then the fresh ones (its
    # walls line up with the miner models' main + fresh walls)
    ref_order = order + (fresh["order"] if fresh else [])
    audit_tol = float(spec.get("audit_tol") or 0.0)
    # owner 2026-12-29 (.coupling): the confirm thresholds, every batch a
    # window was forecast in (the confirm picks another composition) and the
    # number of windows each miner model is audited on (audits + decoys)
    cterms = coupling_terms(spec)
    all_batches = order + (fresh["order"] if fresh else [])
    audit_n = len(audit) + (len(fresh["audit"]) + len(fresh["decoys"]) if fresh else 0)
    lim = Limits(mem_mb=int(spec["host_mem_cap_mb"]))
    common = {"pyramid_sha256": spec["pyramid_sha256"], "base_moe": spec["base_moe"],
              "contexts": spec["contexts"], "device": "cuda", "param_cap": spec["param_cap"]}
    reply: dict = {"schema": REPLY_SCHEMA, "job_key": spec["job_key"]}
    arrays: dict = {}
    # 0. the side information (trusted; computed once, identical for every model)
    try:
        side_arrays = compute_side(work, code_root, req, hists, lim)
    except (SandboxInfraError, EntryFault, ValueError) as e:
        reply["infra"] = f"side: {e}"
        return _write(out, reply, arrays)
    # 0b. the pinned base model (owner 2026-12-10, option A): its own runtime
    #     image, no miner code; the box's base_skill statistic needs base_q
    if spec.get("base"):
        try:
            arrays["base_q"] = compute_base(work, spec["base"], hists, horizons)
        except BaseModelError as e:
            reply["infra"] = str(e)
            return _write(out, reply, arrays)
    # 0c. owner 2026-12-30: the pinned Timestral reference on the disguised
    #     copies (``timestral.idx``; trusted, no miner code, before any model
    #     launch): ``tim_q`` flat over those windows in that order
    if spec.get("timestral"):
        try:
            tix = [int(i) for i in spec["timestral"].get("idx") or range(len(hists))]
            arrays["tim_q"] = compute_timestral(work, spec["timestral"],
                                                [hists[i] for i in tix],
                                                [horizons[i] for i in tix])
        except (TimestralError, IndexError, TypeError, ValueError) as e:
            reply["infra"] = f"timestral: {e}"
            return _write(out, reply, arrays)
    # 1. the lane D king: the wall REFERENCE always (k_arch is "x the lane D
    #    king forward"), and the bar while the arch slot is vacant. Repo code
    #    only (which = king): a fault here is ours.
    ref_spec = {**common, "which": "king", "context": spec["ref"]["context"]}
    why = ref_pin_problem(req / "ref", spec["ref"].get("sha256"))
    if why is not None:                       # ours (the box pushed it): infra, retried
        reply["infra"] = f"ref: {why}"
        return _write(out, reply, arrays)
    try:
        sess, rq = _run_model(work, code_root, req / "ref", ref_spec, hists, ref_order,
                              horizons, limits=lim, gpu_mem_cap_mb=0)
        reply["ref"] = {"ok": True, "walls": sess.walls, "peak_mb": sess.peak_mb}
        sess.close()
    except (SandboxInfraError, EntryFault) as e:
        reply["infra"] = f"ref: {e}"
        return _write(out, reply, arrays)
    kw = np.asarray(reply["ref"]["walls"], dtype=np.float64)
    k_arch, slack = float(spec["k_arch"]), float(spec["batch_slack"])
    timeouts = [max(float(spec["min_batch_timeout"]), slack * k_arch * float(w) + 30.0)
                for w in kw]
    a_timeout = max(float(spec["min_batch_timeout"]), float(max(timeouts)) if timeouts else 0.0)
    t_main, t_fresh = timeouts[:len(order)], timeouts[len(order):]
    if spec.get("retro"):
        # owner 2026-12-28 ~23:40 (.disguise): the retro replay's ONE pod
        # scores every past arch king on the disguised copies
        return _retro_kings(work, code_root, req, out, spec, hists, horizons, order, reply,
                            arrays, rq, common=common, lim=lim, timeouts=t_main,
                            side_arrays=side_arrays)
    # 1b. the sitting arch king (miner code, its own launch), when there is one
    if spec.get("king"):
        king_spec = {**common, "which": "entry", "context": spec["king"]["context"],
                     "side_inputs": list(spec["king"].get("side_inputs") or ())}
        try:
            sess, kq = _run_model(work, code_root, req / "king", king_spec, hists, order,
                                  horizons, limits=lim,
                                  gpu_mem_cap_mb=int(spec["gpu_mem_cap_mb"]), timeouts=t_main,
                                  side_arrays=side_arrays, audit=audit, audit_tol=audit_tol,
                                  audit_timeout=a_timeout)
            reply["king"] = {"ok": True, "walls": sess.walls, "peak_mb": sess.peak_mb,
                             "audit_max_rel": sess.audit_max_rel}
            kflags, ksingles = _flags_of(sess, "main")
            sess.close()
            if fresh:
                kq, fw, fpk, famr, fflags, fsingles = _fresh_pass(
                    work, code_root, req / "king", king_spec, hists, horizons, fresh, kq,
                    limits=lim, gpu_mem_cap_mb=int(spec["gpu_mem_cap_mb"]), timeouts=t_fresh,
                    side_arrays=side_arrays, audit_tol=audit_tol, audit_timeout=a_timeout)
                reply["king"].update(walls=list(reply["king"]["walls"]) + fw,
                                     peak_mb=max(int(reply["king"]["peak_mb"]), fpk),
                                     audit_max_rel=famr, fresh_walls=fw)
                kflags, ksingles = kflags + fflags, {**ksingles, **fsingles}
            # owner 2026-12-29 (.coupling): flagged windows confirmed in a
            # second launch; noise (flip) is recorded and the king stands
            reply["king"]["coupling"] = _confirm(
                work, code_root, req / "king", king_spec, hists, horizons, kflags, all_batches,
                kq, ksingles, limits=lim, gpu_mem_cap_mb=int(spec["gpu_mem_cap_mb"]),
                side_arrays=side_arrays, timeout=a_timeout, audit_n=audit_n, **cterms)
            arrays["bar_q"] = pack(kq)            # non-finite rows = the bar's window faults
            arrays["ref_q"] = pack(rq)            # the entry must beat BOTH kings
        except SandboxInfraError as e:
            reply["infra"] = f"king: {e}"
            return _write(out, reply, arrays)
        except EntryFault as e:
            reply["king"] = _fault(e)
            return _write(out, reply, arrays)
    else:
        arrays["bar_q"] = pack(rq)
    # 2. the entry (defence: the sitting arch king itself)
    ent_spec = {**common, "which": "entry", "context": spec["entry"]["context"],
                "side_inputs": list(spec["entry"].get("side_inputs") or ())}
    try:
        sess, eq = _run_model(work, code_root, req / "entry", ent_spec, hists, order, horizons,
                              limits=lim, gpu_mem_cap_mb=int(spec["gpu_mem_cap_mb"]),
                              timeouts=t_main, side_arrays=side_arrays, audit=audit,
                              audit_tol=audit_tol, audit_timeout=a_timeout)
        smoke = [int(i) for i in spec.get("smoke") or ()]
        smoke_h = int(spec["smoke_horizon"]) if spec.get("smoke_horizon") is not None else 0
        pre = None
        fresh_walls: list = []
        try:
            ew_main, peak, amr = list(sess.walls), int(sess.peak_mb), sess.audit_max_rel
            eflags, esingles = _flags_of(sess, "main")
            report = sess.report
            if fresh:
                # the fresh launch needs the GPU to itself (one model at a time):
                # export the smoke graph from THIS session first, then close it
                pre = _export_smoke(sess, spec, hists, horizons, side_arrays, ent_spec)
        except BaseException:
            sess.close()
            raise
        if fresh:
            sess.close()
            eq, fresh_walls, fpk, amr, fflags, fsingles = _fresh_pass(
                work, code_root, req / "entry", ent_spec, hists, horizons, fresh, eq,
                limits=lim, gpu_mem_cap_mb=int(spec["gpu_mem_cap_mb"]), timeouts=t_fresh,
                side_arrays=side_arrays, audit_tol=audit_tol, audit_timeout=a_timeout)
            peak = max(peak, fpk)
            eflags, esingles = eflags + fflags, {**esingles, **fsingles}
        try:
            ew = np.asarray(ew_main + fresh_walls, dtype=np.float64)
            ratio = float(ew.sum() / max(kw.sum(), 1e-9))
            worst = float(np.max(ew / np.maximum(kw, 1e-9)))
            reply["entry"] = {"ok": True, "walls": list(ew_main) + fresh_walls, "peak_mb": peak,
                              "report": report, "wall_ratio": ratio,
                              "worst_batch_ratio": worst, "audit_max_rel": amr}
            if fresh:
                reply["entry"]["fresh_walls"] = fresh_walls
            if defence:
                graph = None
            else:
                if not all(np.isfinite(x).all() for x in eq):
                    raise EntryFault("forecast_nonfinite", "the entry's own forecast")
                if ratio > k_arch:
                    raise EntryFault("too_slow", f"wall {ratio:.2f} x the lane D king > k_arch "
                                                 f"{k_arch}")
                if worst > slack * k_arch:
                    raise EntryFault("too_slow", f"a batch ran {worst:.2f} x the lane D king")
                graph, consts = pre if fresh else _export_smoke(sess, spec, hists, horizons,
                                                                side_arrays, ent_spec)
        finally:
            if not fresh:
                sess.close()
        # owner 2026-12-29 (.coupling): every model launch of the entry is
        # closed; its flagged windows are confirmed in a second launch
        # (systematic / gross = the charged batch_coupled loss; a flip is
        # recorded only)
        reply["entry"]["coupling"] = _confirm(
            work, code_root, req / "entry", ent_spec, hists, horizons, eflags, all_batches, eq,
            esingles, limits=lim, gpu_mem_cap_mb=int(spec["gpu_mem_cap_mb"]),
            side_arrays=side_arrays, timeout=a_timeout, audit_n=audit_n, **cterms)
        arrays["entry_q"] = pack(eq)
        if graph is not None:
            # 3. the trusted verifier (no miner code)
            vdir = out / "verify_in"
            shutil.rmtree(vdir, ignore_errors=True)
            (out / MATERIALISED_FILE).unlink(missing_ok=True)
            vdir.mkdir(parents=True)
            (vdir / "graph.json").write_bytes(graph)
            np.savez(vdir / "constants.npz", **consts)
            shutil.copyfile(req / "entry" / "weights.safetensors", vdir / "weights.safetensors")
            sm = model_side(side_arrays, ent_spec["side_inputs"], smoke) or {}
            np.savez(vdir / "smoke.npz", entry_q=np.stack([eq[i] for i in smoke]),
                     **{f"h{j}": hists[i] for j, i in enumerate(smoke)},
                     **{f"s_{k}": v for k, v in sm.items()})
            v_spec = {**common, "which": "verify", "context": spec["entry"]["context"],
                      "horizon": smoke_h, "n_smoke": len(smoke),
                      "side_inputs": ent_spec["side_inputs"], **spec["verify"]}
            from .sandbox import launch
            from .verify import verify_fault_is_entry

            try:
                vs = launch(work, code_root=code_root, model_dir=vdir, spec=v_spec, limits=lim)
            except EntryFault as e:
                if verify_fault_is_entry(e.code):
                    raise
                # the verifier runs no miner code: its crash / timeout is ours
                raise SandboxInfraError(f"verifier {e.code}: {e.detail}") from e
            reply["verify"] = vs.report
            mat = getattr(vs, "ready_arrays", None)
            if mat and (spec.get("verify") or {}).get("materialise"):
                # external-screen hardening (default off): the trusted
                # verifier's materialised state, screened on the box
                from .materialise import write_safetensors

                n = write_safetensors(out / MATERIALISED_FILE, mat)
                reply["verify"].setdefault("materialised", {})["bytes"] = int(n)
            vs.close()
    except SandboxInfraError as e:
        reply["infra"] = f"entry: {e}"
    except EntryFault as e:
        if e.code == "infra_pyramid":
            reply["infra"] = f"verify: {e}"
        else:
            reply["entry"] = {**reply.get("entry", {}), **_fault(e)}
            arrays.pop("entry_q", None)
    _write(out, reply, arrays)
    # owner direction 2026-12-29 (.disguise shadow): AFTER the job's whole
    # flow, its reply already written; nothing below can change it
    main_s = time.monotonic() - t_start
    return _shadow_dis(work, code_root, req, out, spec, reply, lim=lim, common=common,
                       t_start=t_start, main_s=main_s)


def _shadow_dis(work: Path, code_root: Path, req: Path, out: Path, spec: dict, reply: dict,
                *, lim, common: dict, t_start: float, main_s: float = 0.0) -> dict:
    """The SHADOW disguised copies (``spec["shadow_dis"]``, ``req/shadow_dis/``):
    run only after a job whose entry ran clean, each model in its OWN new
    launch (the trusted ref, the base model, the arch king when one sits,
    the entry), every fault, timeout or skip (past ``deadline_s`` of the job)
    caught and recorded as ``reply["shadow_dis"][model] = {"ok", "code"}``;
    the forecasts go to ``shadow_dis.npz``. Their walls are never part of
    ``wall_ratio`` / ``worst_batch_ratio`` / ``too_slow``, there is no audit,
    decoy, export or verifier, and the job's own reply fields are left as
    they were: a shadow launch can never charge an entry or fault a king."""
    import time

    sd = spec.get("shadow_dis")
    if not isinstance(sd, dict):
        return reply
    # the job's own flow time: the box refuses the job as off would have
    # (a timeout) when it ran past job_timeout_seconds, whatever the shadow did
    rec: dict = {"main_elapsed_s": round(float(main_s), 3)}
    arrays: dict = {}
    if reply.get("infra") or not (reply.get("entry") or {}).get("ok"):
        rec["skipped"] = "the job's entry did not run clean"
        return _finish_shadow(out, reply, rec, arrays)

    def left() -> float:
        return float(sd.get("deadline_s") or 0.0) - (time.monotonic() - float(t_start))

    def fault(e: Exception) -> dict:
        return {"ok": False, "code": str(getattr(e, "code", "") or type(e).__name__),
                "detail": str(getattr(e, "detail", "") or e)[:200]}

    d = req / "shadow_dis"
    try:
        with np.load(d / "histories.npz", allow_pickle=False) as z:
            hists = [np.array(z[f"h{i}"], dtype=np.float64) for i in range(int(sd["n"]))]
        horizons = [int(h) for h in sd["horizons"]]
        order = _batches([list(map(int, b)) for b in sd["order"]], len(hists), horizons)
    except Exception as e:  # noqa: BLE001 — shadow: recorded only
        rec["request"] = fault(e)
        return _finish_shadow(out, reply, rec, arrays)
    side_arrays: dict = {}
    try:
        side_arrays = compute_side(work / "shadow_dis", code_root, d, hists, lim)
    except Exception as e:  # noqa: BLE001
        rec["side"] = fault(e)
    kw = [float(w) for w in (reply.get("ref") or {}).get("walls") or [0.0]]
    batch_t = max(float(spec["min_batch_timeout"]),
                  float(spec["batch_slack"]) * float(spec["k_arch"]) * max(kw) + 30.0)
    if spec.get("base"):
        try:
            arrays["base_q"] = pack(compute_base(work / "shadow_dis", spec["base"], hists,
                                                 horizons))
            rec["base"] = {"ok": True}
        except Exception as e:  # noqa: BLE001
            rec["base"] = fault(e)
    if sd.get("timestral"):
        # owner 2026-12-30: the Timestral reference on the copies, on this pod
        try:
            arrays["tim_q"] = compute_timestral(work / "shadow_dis", sd["timestral"], hists,
                                                horizons)
            rec["timestral"] = {"ok": True}
        except Exception as e:  # noqa: BLE001 — shadow: recorded only
            rec["timestral"] = fault(e)

    def run(name: str, model_dir: Path, mspec: dict, gpu: int) -> None:
        if left() <= 0.0:
            rec[name] = {"ok": False, "code": "deadline", "detail": "past deadline_s"}
            return
        # every batch bounded so the whole launch fits what is left
        t = min(batch_t, max(1.0, left() / max(1, len(order))))
        try:
            sess, q = _run_model(work / "shadow_dis", code_root, model_dir, mspec, hists, order,
                                 horizons, limits=lim, gpu_mem_cap_mb=gpu,
                                 timeouts=[t] * len(order), side_arrays=side_arrays)
            walls = list(sess.walls)
            sess.close()
            arrays[f"{name}_q"] = pack(q)
            rec[name] = {"ok": True, "walls": walls,
                         "finite": bool(all(np.isfinite(x).all() for x in q))}
        except Exception as e:  # noqa: BLE001 — shadow: recorded only
            rec[name] = fault(e)

    run("ref", req / "ref", {**common, "which": "king", "context": spec["ref"]["context"]}, 0)
    gpu = int(spec["gpu_mem_cap_mb"])
    if spec.get("king"):
        run("king", req / "king", {**common, "which": "entry",
                                   "context": spec["king"]["context"],
                                   "side_inputs": list(spec["king"].get("side_inputs") or ())},
            gpu)
    run("entry", req / "entry", {**common, "which": "entry",
                                 "context": spec["entry"]["context"],
                                 "side_inputs": list(spec["entry"].get("side_inputs") or ())},
        gpu)
    return _finish_shadow(out, reply, rec, arrays)


def _finish_shadow(out: Path, reply: dict, rec: dict, arrays: dict) -> dict:
    """The shadow record joins the (already written) reply; its arrays go
    to their own file. The job's fields are untouched."""
    if arrays:
        np.savez(out / "shadow_dis.npz", **arrays)
    reply = {**reply, "shadow_dis": rec}
    tmp = out / "reply.json.tmp"
    tmp.write_text(json.dumps(reply, sort_keys=True, allow_nan=False), encoding="utf-8")
    tmp.replace(out / "reply.json")
    return reply


def _retro_kings(work: Path, code_root: Path, req: Path, out: Path, spec: dict, hists,
                 horizons, order, reply: dict, arrays: dict, rq, *, common: dict, lim,
                 timeouts, side_arrays) -> dict:
    """The disguise retro request (owner 2026-12-28 ~23:40, :mod:`.disguise`):
    the reference's forecasts are ``ref_q``; every past arch king in
    ``kings/<slot>/`` runs in ITS OWN sandbox launch over every window
    (``<slot>_q``). A king's own fault (``EntryFault``: it cannot build, run
    or finish, or forecasts non-finite) is ``kings[slot] = {"ok": false,
    "code"}`` (its crown fails on the box); our sandbox / isolation failure is
    ``infra`` (the whole job is retried). No wall cap, no export, no verifier:
    every king passed them when it was crowned; each batch's timeout is twice
    the main pass's. The RUN CHECK (owner direction 2026-12-29): after its
    pass every king re-forecasts the box's hidden ``retro.audit`` windows one
    at a time, the window-independence audit a sitting king gets; a
    difference beyond ``audit_tol`` is ``batch_coupled`` (its own fault)."""
    from .sandbox import EntryFault, SandboxInfraError

    if spec["retro"].get("ref_out", True):
        # audit H1 (box disk): only the first retro pod returns the reference's
        # forecasts (every pod still runs it: its walls are this pod's timeouts)
        arrays["ref_q"] = pack(rq)
    reply["kings"] = {}
    audit = [int(i) for i in spec["retro"].get("audit") or ()]
    if any(not 0 <= i < len(horizons) for i in audit) or len(set(audit)) != len(audit):
        reply["infra"] = "retro: audit indices out of range or repeated"
        return _write(out, reply, arrays)
    tol = float(spec.get("audit_tol") or 0.0)
    a_to = 2.0 * max([float(t) for t in timeouts] or [float(spec["min_batch_timeout"])])
    for k in spec["retro"].get("kings") or []:
        slot = str(k["slot"])
        if not slot.replace("_", "").isalnum():
            reply["infra"] = f"retro: bad slot {slot!r}"
            return _write(out, reply, arrays)
        kspec = {**common, "which": "entry", "context": int(k["context"]),
                 "side_inputs": list(k.get("side_inputs") or ())}
        # re-audit 3 (H-A): each king has its OWN total deadline (the box's,
        # from the job's wall cap for this many windows); overrunning it is the
        # king's own fault, never the pod's
        kd = float(spec["retro"].get("king_deadline_s") or 0.0)
        dl = time.monotonic() + kd if kd > 0.0 else None
        try:
            sess, q = _run_model(work, code_root, req / "kings" / slot, kspec, hists, order,
                                 horizons, limits=lim,
                                 gpu_mem_cap_mb=int(spec["gpu_mem_cap_mb"]),
                                 timeouts=[2.0 * float(t) for t in timeouts],
                                 side_arrays=side_arrays, audit=audit, audit_tol=tol,
                                 audit_timeout=a_to, deadline_at=dl)
            walls, peak = list(sess.walls), int(sess.peak_mb)
            amr = getattr(sess, "audit_max_rel", None)
            flags, singles = _flags_of(sess, "retro")
            sess.close()
            if not all(np.isfinite(x).all() for x in q):
                raise EntryFault("forecast_nonfinite", "the king's own forecast")
            # owner 2026-12-29 (.coupling): a flip is noise, never a failed crown
            coup = _confirm(work, code_root, req / "kings" / slot, kspec, hists, horizons, flags,
                            order, q, singles, limits=lim,
                            gpu_mem_cap_mb=int(spec["gpu_mem_cap_mb"]),
                            side_arrays=side_arrays, timeout=a_to, deadline_at=dl,
                            audit_n=len(audit), **coupling_terms(spec))
            arrays[f"{slot}_q"] = pack(q)
            reply["kings"][slot] = {"ok": True, "walls": walls, "peak_mb": peak,
                                    "audit_n": len(audit), "audit_max_rel": amr,
                                    "coupling": coup}
        except SandboxInfraError as e:
            reply["infra"] = f"retro {slot}: {e}"
            return _write(out, reply, arrays)
        except EntryFault as e:
            reply["kings"][slot] = _fault(e)
    return _write(out, reply, arrays)


def _write(out: Path, reply: dict, arrays: dict) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if arrays:
        np.savez(out / "forecasts.npz", **arrays)
    tmp = out / "reply.json.tmp"
    tmp.write_text(json.dumps(reply, sort_keys=True, allow_nan=False), encoding="utf-8")
    tmp.replace(out / "reply.json")
    return reply


def main(argv: list[str] | None = None) -> int:  # pragma: no cover — pod CLI
    ap = argparse.ArgumentParser(prog="cascade.laneb_arch.pod_job")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("hello")
    r = sub.add_parser("run")
    r.add_argument("--req", required=True)
    r.add_argument("--out", required=True)
    sc = sub.add_parser("score")
    for a in ("--req", "--out", "--score", "--dest"):
        sc.add_argument(a, required=True)
    args = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    if args.cmd == "hello":
        from .handshake import pod_hello

        print(json.dumps(pod_hello(str(root)), sort_keys=True))
        return 0
    if args.cmd == "score":
        # owner 2026-12-30 (.pod_scores): numpy only, after the box pulled
        # every forecast; the box verifies a secret sample before any use
        from .pod_scores import score_rows

        print(json.dumps(score_rows(Path(args.req), Path(args.out), Path(args.score),
                                    Path(args.dest)), sort_keys=True))
        return 0
    reply = run_job(Path(args.req), Path(args.out), code_root=root)
    print(json.dumps({"job_key": reply["job_key"], "done": True}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
