"""The full public bench of a lane B (Track A) entry: the judge-pod runner.

Owner 2026-12-26: "I want the full gift score not a subsample". The lane B
verdict's public half is a rotating draw scored by a per-window statistic
(``stats.half_stat``), which is NOT the benchmark aggregation. This runner
scores an entry on the WHOLE suites (GIFT-Eval first; BOOM / TIME / FEV the
same way) with the official harness and aggregation (the ``benchmarks/``
sidecar: gift-eval / gluonts / fev, ``max_series = 0``), so its CRPS / MASE
compare with the lane D king bench (``lane_d_king_bench/<digest>.json``).
Display only: never a verdict, a crown, pay or a signed value.

    python -P -m cascade.laneb_arch.bench_entry run \\
        --req <request.json> --entry <entry dir> --data <bench data root> --out <dir>

Run on a lane B judge pod (the judge image's venv, pushed release code), by
:mod:`.bench_entry_drive` from the box. Miner code runs ONLY in the lane B
sandbox: one :func:`.sandbox.launch` of the entry exactly as
``pod_job._run_model`` opens it (``which = entry``: the pinned pyramid, the
MoE rule, strict safetensors load, no network, ``nobody``). Two processes:

1. this TRUSTED parent (judge venv) holds the sandboxed session and serves it
   on a root-only unix socket (:class:`ForecastServer`);
2. the sidecar (``uv run --project benchmarks cascade-benchmark``, its own
   locked venv, ``--device cpu``: it never touches the GPU) sweeps a
   synthetic checkpoint dir whose ``forecast_wrapper.py`` is
   :mod:`.bench_client` (release code), which forwards every batch here.

Settings = the lane D king bench's (``lane_d_bench_host.bench_settings``,
OPSLOG 2026-12-23 "100 samples / batch 512 / full"): ``--num-samples 100
--batch-size 512 --max-series 0 --bench-method observed_mask/3``, the pinned
data revisions. Inside the sandbox each batch runs the ``observed_mask/3``
context convention on the entry's model (:mod:`.bench_mask`: NaN and left
padding 0.0 + unobserved, joint multivariate, leading padding never an
attention key — natively or by never feeding a whole-padding patch; the mode
is recorded as ``pad_keys``).

Output ``<out>/bench.json`` (:data:`RESULT_SCHEMA`): the lane D king bench's
fields (``suites.{gift,...}.{crps, mase, n_items, partial, status,
bench_method, data_revision}``, ``gifteval_crps`` ... flat keys,
``data_revisions``, ``complete``) plus the per-item rows and the forecast
counters; ``<out>/report.json`` is the sidecar's raw report.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REQUEST_SCHEMA = "laneb-entry-bench-request/1"
RESULT_SCHEMA = "laneb-entry-bench/1"
# gate key -> sidecar suite name (cascade.eval.benchmarks.ITEM_SUITE_KEY inverted)
SUITE_NAMES = {"gift": "gift-eval", "boom": "boom", "time": "time", "fev": "fev"}
# gate key -> lane A's BenchScores prefix (the lane D king bench's flat keys)
FLAT_PREFIX = {"gift": "gifteval", "boom": "boom", "time": "time", "fev": "fev"}
# The lane D king bench's sidecar settings (lane_d_bench_host.bench_settings
# from chain.validator.toml: num_samples 100, cascade_bench_max_series 0,
# batch 512). ``workers`` is the sidecar's CPU-side parallelism here (the
# report is identical for every value).
DEFAULT_SETTINGS = {"num_samples": 100, "batch_size": 512, "max_series": 0, "workers": "1"}
SETTINGS_KEYS = tuple(DEFAULT_SETTINGS)
CONF_FILE = "laneb_bench.json"
STATUS_FILE = "status.json"
RESULT_FILE = "bench.json"
REPORT_FILE = "report.json"
SIDECAR_LOG = "sidecar.log"
DEFAULT_TIMEOUT_S = 6 * 3600
INSTALL_TIMEOUT_S = 3600
# The sandbox child for a whole-suite sweep: one launch serves every batch,
# so its CPU-time limit covers hours of forward passes (4 threads), and one
# 512-series batch at a long context is a few seconds on a 48 GB card.
CALL_SECONDS = 1800.0
BOOT_SECONDS = 900.0


# A DISGUISED (transformed) copy of a suite instead of the pinned benchmark
# (owner 2026-12-26, the lane B king memorisation test: the same layout and
# configs with every series mixed / augmented). Its data dir's download marker
# carries this label in place of the pinned HF revision; the result then
# expects the label, keeps the real pins beside it and says ``disguised``.
# FEV is pinned by its manifest's file hashes, so it cannot be disguised.
OVERRIDE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:+-]{7,127}$")
OVERRIDE_SUITES = ("gift", "boom", "time")
# ``model = "reference"``: the pinned lane B reference (config.json + weights,
# no miner code) opened as the judge opens it (``pod_job``: ``which = king``,
# the release's pyramid through lane_d_scorer._load_model). Default: an entry.
MODELS = ("entry", "reference")
REFERENCE_FORMAT = "lane-b-reference"
# Side inputs on the public suites (owner 2026-12-26: "adapt the benchmark to
# an entry's declared side inputs if it stays within the rules and adds no
# leakage"): supplied EXACTLY as the lane B judge supplies them to its PUBLIC
# half (side.side_request: a public window has no known origin or step, so
# anchor_ts = step_s = 0 and every window is its own graph cohort):
# calendar/1 = all zeros ("unknown", side.calendar_features at anchor 0) and
# graph/1 = [X, X, X] of the window's own history (side.graph_features, a
# singleton cohort). Both are functions of the HISTORY the sidecar sends and
# nothing else: the bench server never receives a target, a timestamp or a
# series id. text/1 / vision/1 need the judge's pinned encoders: refused.
BENCH_SIDE_CHANNELS = ("calendar/1", "graph/1")
# OPT-IN diagnostic (owner 2026-12-26 "what timestamps are worth"):
# ``side_calendar = "timestamps"`` gives calendar/1 the real forecast origin
# from GIFT-Eval's own metadata (item start + freq, :mod:`.bench_anchor`),
# looked up by the history; never the judge's rule, always labelled.
SIDE_CALENDARS = ("public", "timestamps")
CALENDAR_TIMESTAMPS = ("timestamps (DIAGNOSTIC, not the judge's rule): GIFT-Eval item start + "
                       "freq, origin = the first target period (bench_anchor index by history)")
ANCHOR_FILE = "anchors.json"
SIDE_RULE = {"calendar/1": "judge public-half rule: unknown origin and step -> all-zero "
                           "features (side.calendar_features, anchor_ts = step_s = 0)",
             "graph/1": "judge public-half rule: singleton cohort -> [X, X, X] of the "
                        "window's own history (side.graph_features)"}


def public_side(histories, channels, *, anchors=None) -> dict:
    """The side arrays (``sandbox_child.SIDE_KEYS`` names) of one bench batch
    under the judge's public-half rule (:data:`SIDE_RULE`). Reads the
    histories only; ``{}`` for an entry without side inputs. ``anchors``
    (the opt-in timestamps diagnostic): a :mod:`.bench_anchor` index, the
    calendar origin and step looked up by each history (a miss = unknown)."""
    from .side import GRAPH, graph_features

    chans = tuple(channels or ())
    if not chans:
        return {}
    n = len(histories)
    zeros = [0] * n
    out = {"anchor_ts": np.zeros(n, dtype=np.int64), "step_s": np.zeros(n, dtype=np.int64)}
    if anchors is not None:
        from .bench_anchor import window_key

        for i, h in enumerate(histories):
            a, st = anchors.get(window_key(h), (0, 0))
            out["anchor_ts"][i], out["step_s"][i] = int(a), int(st)
    if GRAPH in chans:
        out["graph"] = graph_features(list(histories), [-1] * n, zeros, zeros)
    return out


# ── the request ─────────────────────────────────────────────────────────────


def checked_request(doc) -> dict:
    """The validated request (``ValueError`` names the first problem)."""
    if not isinstance(doc, Mapping) or doc.get("schema") != REQUEST_SCHEMA:
        raise ValueError(f"not a {REQUEST_SCHEMA} request")
    for k in ("digest", "hotkey", "pyramid_sha256"):
        if not isinstance(doc.get(k), str) or not doc[k]:
            raise ValueError(f"request {k} must be a non-empty string")
    suites = doc.get("suites")
    if not isinstance(suites, list) or not suites or len(set(suites)) != len(suites) \
            or any(s not in SUITE_NAMES for s in suites):
        raise ValueError(f"request suites must be unique names from {sorted(SUITE_NAMES)}")
    st = doc.get("settings")
    if not isinstance(st, Mapping) or set(st) != set(SETTINGS_KEYS):
        raise ValueError(f"request settings must have exactly {list(SETTINGS_KEYS)}")
    for k in ("num_samples", "batch_size"):
        if type(st[k]) is not int or st[k] < 1:
            raise ValueError(f"settings {k} must be a positive int")
    if type(st["max_series"]) is not int or st["max_series"] < 0:
        raise ValueError("settings max_series must be an int >= 0")
    if not isinstance(st["workers"], str) or not st["workers"]:
        raise ValueError("settings workers must be a string ('1', 'auto', N)")
    if doc.get("side_calendar", "public") not in SIDE_CALENDARS:
        raise ValueError(f"request side_calendar must be one of {list(SIDE_CALENDARS)}")
    if doc.get("side_calendar") == "timestamps" and list(doc.get("suites") or []) != ["gift"]:
        raise ValueError("side_calendar = timestamps is GIFT-Eval only (bench_anchor)")
    ent = doc.get("entry")
    if not isinstance(ent, Mapping) or type(ent.get("context")) is not int:
        raise ValueError("request entry.context must be an int")
    side_in = ent.get("side_inputs") or []
    if not isinstance(side_in, list) or len(set(side_in)) != len(side_in) \
            or any(c not in BENCH_SIDE_CHANNELS for c in side_in):
        raise ValueError(f"entry side_inputs must be unique channels from "
                         f"{list(BENCH_SIDE_CHANNELS)} (text / vision need the judge's "
                         "pinned encoders)")
    ctxs = doc.get("contexts")
    if not isinstance(ctxs, list) or not ctxs or not all(type(c) is int for c in ctxs) \
            or ent["context"] not in ctxs:
        raise ValueError("request contexts must list ints including entry.context")
    if not isinstance(doc.get("base_moe"), Mapping) or not doc["base_moe"]:
        raise ValueError("request base_moe must be the base config's moe table")
    for k in ("param_cap", "host_mem_cap_mb", "timeout_s"):
        if type(doc.get(k)) is not int or doc[k] < 1:
            raise ValueError(f"request {k} must be a positive int")
    if doc.get("model", "entry") not in MODELS:
        raise ValueError(f"request model must be one of {list(MODELS)}")
    ov = doc.get("data_revision_override")
    if ov is not None:
        if not isinstance(ov, str) or not OVERRIDE_RE.match(ov):
            raise ValueError("request data_revision_override must match "
                             f"{OVERRIDE_RE.pattern}")
        if any(s not in OVERRIDE_SUITES for s in suites):
            raise ValueError(f"data_revision_override covers only {list(OVERRIDE_SUITES)} "
                             "(FEV is pinned by its manifest hashes)")
    return dict(doc)


def sandbox_spec(req: Mapping) -> dict:
    """The entry's sandbox spec: ``pod_job.run_job``'s ``common`` + the
    entry fields (``which = entry``) and its declared side inputs."""
    return {"pyramid_sha256": req["pyramid_sha256"], "base_moe": dict(req["base_moe"]),
            "contexts": [int(c) for c in req["contexts"]], "device": "cuda",
            "param_cap": int(req["param_cap"]),
            "which": "king" if req.get("model") == "reference" else "entry",
            "context": int(req["entry"]["context"]),
            "side_inputs": list(req["entry"].get("side_inputs") or [])}


def pinned_revisions(code_root: Path) -> dict[str, str]:
    """``{gate key: pinned HF revision}`` from the sidecar's own
    ``datasets.py`` (loaded by path: plain dataclasses, no imports beyond the
    stdlib). FEV is pinned by its manifest hash instead (absent here)."""
    path = Path(code_root) / "benchmarks" / "cascade_benchmark" / "datasets.py"
    spec = importlib.util.spec_from_file_location("cascade_bench_datasets_pins", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"no sidecar datasets.py at {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    names = {v: k for k, v in SUITE_NAMES.items()}
    return {names[n]: d.revision for n, d in mod.DATASETS.items() if n in names}


# ── the trusted forecast server (judge venv; holds the sandboxed session) ────


class ForecastServer:
    """Serves ``session.bench(histories, horizon)`` on a unix socket to the
    sidecar's :mod:`.bench_client` (one connection per sidecar process; the
    session is one sandboxed child, so batches are serialised). A batch the
    entry fails (``EntryFault``: its own error, NaN, timeout) is answered
    ``ok = false`` and counted; the sidecar then drops that dataset."""

    def __init__(self, session, path, *, timeout: float | None = None,
                 side_inputs=(), anchors: dict | None = None) -> None:
        self.session = session
        self.side_inputs = tuple(side_inputs or ())
        self.anchors = anchors
        self.anchor_hits = 0
        self.anchor_misses = 0
        self.path = str(path)
        self.timeout = timeout
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._threads: list[threading.Thread] = []
        self.calls = 0
        self.series = 0
        self.errors = 0
        self.seconds = 0.0
        self.pad_keys: set[str] = set()
        self.counts: dict[str, int] = {}
        self.first_error = ""

    def start(self) -> ForecastServer:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.bind(self.path)
        os.chmod(self.path, 0o600)
        s.listen(16)
        s.settimeout(0.5)
        self._sock = s
        t = threading.Thread(target=self._accept, name="laneb-bench-accept", daemon=True)
        t.start()
        self._threads.append(t)
        return self

    def _accept(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            t = threading.Thread(target=self._serve, args=(conn,), daemon=True,
                                 name="laneb-bench-conn")
            t.start()
            self._threads.append(t)

    def answer(self, header: Mapping, arrays: Mapping) -> tuple[dict, dict]:
        """One request -> ``(reply header, reply arrays)``. Never raises."""
        from .sandbox import EntryFault

        if header.get("op") != "forecast":
            return {"op": "forecast", "ok": False, "code": "bad_op",
                    "detail": str(header.get("op"))[:40]}, {}
        try:
            n, h = int(header["n"]), int(header["horizon"])
            hists = [np.asarray(arrays[f"h{i}"], dtype=np.float64) for i in range(n)]
        except (KeyError, TypeError, ValueError) as e:
            return {"op": "forecast", "ok": False, "code": "bad_request",
                    "detail": str(e)[:200]}, {}
        t0 = time.perf_counter()
        with self._lock:
            try:
                if self.side_inputs:
                    side = public_side(hists, self.side_inputs, anchors=self.anchors)
                    if self.anchors is not None:
                        hit = int(np.count_nonzero(side["anchor_ts"]))
                        self.anchor_hits += hit
                        self.anchor_misses += len(hists) - hit
                    q, info = self.session.bench(hists, h, timeout=self.timeout, side=side)
                else:
                    q, info = self.session.bench(hists, h, timeout=self.timeout)
                err = None
            except EntryFault as e:
                err = (e.code, e.detail)
            except (OSError, ValueError) as e:          # a dead child's pipe
                err = ("child_died", f"{type(e).__name__}: {e}")
            self.seconds += time.perf_counter() - t0
            self.calls += 1
            self.series += n
            if err is not None:
                self.errors += 1
                if not self.first_error:
                    self.first_error = f"{err[0]}: {err[1]}"[:300]
                return {"op": "forecast", "ok": False, "code": err[0],
                        "detail": str(err[1])[:300]}, {}
            self.pad_keys.add(str(info.get("pad_keys") or "none"))
            for k, v in dict(info.get("counts") or {}).items():
                self.counts[k] = self.counts.get(k, 0) + int(v)
        return {"op": "forecast", "ok": True}, {"q": q}

    def _serve(self, conn: socket.socket) -> None:
        from .sandbox_child import _reader, decode_frame, encode_frame

        f = conn.makefile("rwb")
        try:
            read = _reader(f)
            while not self._stop.is_set():
                try:
                    header, arrays = decode_frame(read)
                except (EOFError, OSError, ValueError):
                    return
                rh, ra = self.answer(header, arrays)
                f.write(encode_frame(rh, ra))
                f.flush()
        except OSError:
            return
        finally:
            for c in (f, conn):
                with contextlib.suppress(OSError):
                    c.close()

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
        for t in self._threads:
            t.join(timeout=5)
        with contextlib.suppress(OSError):
            os.unlink(self.path)

    def stats(self) -> dict:
        return {"calls": self.calls, "series": self.series, "errors": self.errors,
                "seconds": round(self.seconds, 3), "pad_keys": sorted(self.pad_keys),
                "counts": dict(sorted(self.counts.items())), "first_error": self.first_error,
                **({"anchor_hits": self.anchor_hits, "anchor_misses": self.anchor_misses}
                   if self.anchors is not None else {})}


# ── the sidecar ─────────────────────────────────────────────────────────────


def write_checkpoint_dir(ck: Path, *, socket_path: str, code_root: Path) -> Path:
    """The synthetic checkpoint dir the sidecar sweeps: :mod:`.bench_client`
    as ``forecast_wrapper.py`` + :data:`CONF_FILE` (socket + codec path). No
    weights and no miner file: the model stays in the sandbox."""
    ck = Path(ck)
    ck.mkdir(parents=True, exist_ok=True)
    here = Path(code_root) / "cascade" / "laneb_arch"
    shutil.copyfile(here / "bench_client.py", ck / "forecast_wrapper.py")
    (ck / CONF_FILE).write_text(json.dumps({"socket": str(socket_path),
                                            "codec": str(here / "sandbox_child.py")},
                                           sort_keys=True), encoding="utf-8")
    return ck


def sidecar_env(base: Mapping[str, str], project: Path) -> dict[str, str]:
    """The sidecar's environment. ``UV_PROJECT_ENVIRONMENT`` is FORCED to the
    sidecar's own venv: the judge image sets it to the judge venv
    (``/opt/cascade/.venv``), and a ``uv sync`` there would replace the
    pinned torch 2.4.1 the sandbox runs on. No subset / method override
    leaks in from the host (the full battery, the method on the argv)."""
    env = {k: v for k, v in base.items()
           if k not in ("CASCADE_BENCH_GIFTEVAL_DATASETS", "CASCADE_BENCH_METHOD",
                        "VIRTUAL_ENV", "PYTHONPATH")}
    env["UV_PROJECT_ENVIRONMENT"] = str(Path(project) / ".venv")
    env["HF_HUB_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    return env


def install_argv(uv: str, project: Path, suites: Sequence[str]) -> list[str]:
    from ..eval.benchmarks import bench_uv_args

    return [uv, "sync", "--project", str(project),
            *bench_uv_args([SUITE_NAMES[s] for s in suites])]


def sidecar_argv(uv: str, project: Path, ck: Path, report: Path, suites: Sequence[str],
                 settings: Mapping, data_dir: Path) -> list[str]:
    """``run_bench_reports``' exact tail (the lane D king bench's argv) with
    ``--device cpu`` (the model is in the sandbox) and the method explicit."""
    from ..eval.benchmarks import (
        BENCH_METHOD,
        bench_method_arg,
        bench_uv_args,
        bench_workers_arg,
    )

    names = [SUITE_NAMES[s] for s in suites]
    return [uv, "run", "--project", str(project), *bench_uv_args(names), "cascade-benchmark",
            str(ck), str(report),
            "--suites", ",".join(names),
            "--num-samples", str(int(settings["num_samples"])),
            "--max-series", str(int(settings["max_series"])),
            "--device", "cpu",
            "--batch-size", str(int(settings["batch_size"])),
            "--data-dir", str(data_dir),
            *bench_workers_arg(settings["workers"]),
            *bench_method_arg(BENCH_METHOD)]


# ── the result (the lane D king bench's fields) ─────────────────────────────


def _positive(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) and f > 0 else None


def _suite_record(rows_entry: Mapping | None, agg: Mapping | None) -> dict:
    """``lane_d_king_bench._suite_record`` of one suite (same fields, same
    rules; not imported: ``cascade.validator`` pulls the validator stack)."""
    e = rows_entry if isinstance(rows_entry, Mapping) else {}
    a = agg if isinstance(agg, Mapping) else {}
    status = a.get("status", e.get("status"))
    rows = e.get("rows")
    rec = {"status": status if isinstance(status, str) else None,
           "crps": _positive(a.get("crps")), "mase": _positive(a.get("mase")),
           "partial": bool(a.get("partial") or e.get("partial")),
           "n_items": len(rows) if isinstance(rows, list) else 0}
    method = a.get("bench_method") or e.get("bench_method")
    if isinstance(method, str) and method:
        rec["bench_method"] = method
    rev = a.get("data_revision") or e.get("data_revision")
    if isinstance(rev, str) and rev:
        rec["data_revision"] = rev
    return rec


def _usable(rec: Mapping) -> bool:
    return (rec.get("status") == "ok" and not rec.get("partial")
            and _positive(rec.get("crps")) is not None and _positive(rec.get("mase")) is not None)


def summarise(report: Mapping | None, req: Mapping, *, pinned: Mapping[str, str] | None = None,
              server: Mapping | None = None, extra: Mapping | None = None,
              as_of: str | None = None) -> dict:
    """The :data:`RESULT_SCHEMA` record of one sidecar report (``None``:
    every suite ``status = None``). Never raises."""
    from ..eval.benchmarks import item_rows_from_report
    from ..eval.lane_d_bench_sweep import suite_aggregates

    rows = item_rows_from_report(dict(report)) if isinstance(report, Mapping) else None
    aggs = suite_aggregates(report) if isinstance(report, Mapping) else {}
    suites: dict[str, dict] = {}
    flat: dict[str, float] = {}
    out_rows: dict[str, list] = {}
    methods, revisions, mismatched = set(), {}, []
    for s in req["suites"]:
        r = (rows or {}).get(s)
        rec = _suite_record(r, aggs.get(s))
        want = (pinned or {}).get(s)
        if want and rec.get("data_revision") and rec["data_revision"] != want:
            rec["data_revision_pinned"] = want
            mismatched.append(s)
        suites[s] = rec
        out_rows[s] = list((r or {}).get("rows") or [])
        if rec.get("bench_method"):
            methods.add(rec["bench_method"])
        if rec.get("data_revision"):
            revisions[s] = rec["data_revision"]
        if _usable(rec) and s not in mismatched:
            flat[f"{FLAT_PREFIX[s]}_crps"] = float(rec["crps"])
            flat[f"{FLAT_PREFIX[s]}_mase"] = float(rec["mase"])
    doc = {"schema": RESULT_SCHEMA, "track": "laneb_arch", "digest": req["digest"],
           "hotkey": req["hotkey"], "context": int(req["entry"]["context"]),
           "as_of": as_of or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "suites": suites, "bench_method": methods.pop() if len(methods) == 1 else None,
           "data_revisions": revisions, "data_revision_mismatch": mismatched,
           "complete": len(flat) == 2 * len(req["suites"]), **flat,
           "settings": dict(req["settings"]), "rows": out_rows,
           "forecast": dict(server or {})}
    doc.update(dict(extra or {}))
    json.dumps(doc, allow_nan=False)
    return doc


# ── the run ─────────────────────────────────────────────────────────────────


def build_anchors(uv, project: Path, code_root: Path, data_dir: Path, out: Path, env,
                  runner, log) -> dict:
    """The :mod:`.bench_anchor` index of the GIFT-Eval test windows, built in
    the sidecar's venv (gift_eval lives there) into ``<out>/anchors.json``."""
    from ..eval.benchmarks import bench_uv_args

    here = Path(code_root) / "cascade" / "laneb_arch"
    dest = Path(out) / ANCHOR_FILE
    argv = [uv, "run", "--project", str(project), *bench_uv_args([SUITE_NAMES["gift"]]),
            "python", "-P",
            str(here / "bench_anchor.py"), "--data", str(Path(data_dir) / SUITE_NAMES["gift"]),
            "--side-py", str(here / "side.py"), "--out", str(dest)]
    r = runner(argv, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=INSTALL_TIMEOUT_S,
               check=False)
    if r.returncode != 0 or not dest.is_file():
        raise RuntimeError(f"bench_anchor failed (rc={r.returncode}); see {SIDECAR_LOG}")
    return {k: tuple(v) for k, v in json.loads(dest.read_text(encoding="utf-8")).items()}


def _write_json(path: Path, doc: Mapping) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, sort_keys=True, indent=1, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def run(req_path: Path, entry_dir: Path, data_dir: Path, out: Path, *, code_root: Path,
        launch: Callable | None = None, runner: Callable = subprocess.run,
        uv: str | None = None, environ: Mapping[str, str] | None = None) -> dict:
    """Answer one request (module docstring) and return the written result.
    ``launch`` / ``runner`` are injectable (tests: a stub session and a fake
    sidecar); errors are written to :data:`STATUS_FILE`, never swallowed."""
    from .sandbox import EntryFault, Limits, SandboxInfraError

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    status = {"state": "starting", "pid": os.getpid()}
    _write_json(out / STATUS_FILE, status)

    def stage(name: str, **kw) -> None:
        status.update(state=name, at=time.time(), **kw)
        _write_json(out / STATUS_FILE, status)

    req = checked_request(json.loads(Path(req_path).read_text(encoding="utf-8")))
    code_root = Path(code_root)
    project = code_root / "benchmarks"
    uv = uv or shutil.which("uv") or "/bin/uv"
    env = sidecar_env(os.environ if environ is None else environ, project)
    suites = list(req["suites"])
    pinned = pinned_revisions(code_root)
    override = req.get("data_revision_override")
    # a disguised run expects ITS label in every suite's marker (a pinned
    # copy, or a mangled one, is then a mismatch: never a silent mix)
    expected = {s: override for s in suites} if override else pinned
    disguise = ({"disguised": True, "data_revision_override": override,
                 "pinned_revisions": {s: pinned.get(s) for s in suites}} if override else {})
    t_start = time.time()
    log = (out / SIDECAR_LOG).open("ab")
    try:
        stage("install")
        r = runner(install_argv(uv, project, suites), env=env, stdout=log,
                   stderr=subprocess.STDOUT, timeout=INSTALL_TIMEOUT_S, check=False)
        if r.returncode != 0:
            stage("error", error=f"sidecar install failed (uv sync rc={r.returncode}); "
                                 f"see {SIDECAR_LOG}")
            return status
        side_in = tuple(req["entry"].get("side_inputs") or ())
        anchors = None
        stamps = req.get("side_calendar") == "timestamps" and "calendar/1" in side_in
        if stamps:
            stage("anchors")
            anchors = build_anchors(uv, project, code_root, Path(data_dir), out, env, runner,
                                    log)
        stage("sandbox")
        work = out / "work"
        lim = Limits(mem_mb=int(req["host_mem_cap_mb"]), cpu_seconds=int(req["timeout_s"]) * 8,
                     boot_seconds=BOOT_SECONDS, call_seconds=CALL_SECONDS)
        if launch is None:
            from .sandbox import launch
        try:
            sess = launch(work, code_root=code_root, model_dir=Path(entry_dir),
                          spec=sandbox_spec(req), limits=lim, gpu_mem_cap_mb=0)
        except EntryFault as e:
            stage("error", error=f"entry build failed in the sandbox: {e.code}: {e.detail}",
                  code=e.code)
            return status
        except SandboxInfraError as e:
            stage("error", error=f"sandbox unavailable: {e}")
            return status
        sock_dir = Path(tempfile.mkdtemp(prefix="laneb-bench-"))
        os.chmod(sock_dir, 0o700)
        server = ForecastServer(sess, sock_dir / "sock", timeout=CALL_SECONDS,
                                side_inputs=side_in, anchors=anchors).start()
        report_path = out / "sidecar-report.json"
        rc = None
        try:
            ck = write_checkpoint_dir(out / "ckpt", socket_path=server.path, code_root=code_root)
            stage("sweep", suites=suites)
            t0 = time.time()
            try:
                r = runner(sidecar_argv(uv, project, ck, report_path, suites, req["settings"],
                                        Path(data_dir)),
                           env=env, stdout=log, stderr=subprocess.STDOUT,
                           timeout=int(req["timeout_s"]), check=False)
                rc = r.returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
            sweep_s = time.time() - t0
        finally:
            server.stop()
            try:
                sess.close()
            finally:
                shutil.rmtree(sock_dir, ignore_errors=True)
        report = None
        if report_path.is_file():
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
                shutil.copyfile(report_path, out / REPORT_FILE)
            except ValueError:
                report = None
        doc = summarise(report, req, pinned=expected, server=server.stats(),
                        extra={"sidecar": {"rc": rc, "seconds": round(sweep_s, 1)},
                               "wall_s": round(time.time() - t_start, 1), **disguise,
                               "side_inputs": {c: (CALENDAR_TIMESTAMPS if stamps and
                                                   c == "calendar/1" else SIDE_RULE[c])
                                               for c in side_in},
                               **({"side_calendar": "timestamps"} if stamps else {})})
        _write_json(out / RESULT_FILE, doc)
        if report is None:
            stage("error", error=f"the sidecar wrote no report (rc={rc}); see {SIDECAR_LOG}")
        else:
            stage("done", complete=doc["complete"])
        return doc
    except Exception as e:  # noqa: BLE001 — recorded for the box, then re-raised
        stage("error", error=f"{type(e).__name__}: {e}"[:500])
        raise
    finally:
        log.close()


def main(argv: list[str] | None = None) -> int:  # pragma: no cover — pod CLI
    ap = argparse.ArgumentParser(prog="python -P -m cascade.laneb_arch.bench_entry")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="bench one entry (judge pod)")
    r.add_argument("--req", required=True, type=Path)
    r.add_argument("--entry", required=True, type=Path)
    r.add_argument("--data", required=True, type=Path)
    r.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    doc = run(args.req, args.entry, args.data, args.out, code_root=root)
    return 0 if doc.get("schema") == RESULT_SCHEMA else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = ["DEFAULT_SETTINGS", "BENCH_SIDE_CHANNELS", "ForecastServer", "MODELS", "SIDE_CALENDARS", "SIDE_RULE",
           "build_anchors", "OVERRIDE_RE", "OVERRIDE_SUITES",
           "REFERENCE_FORMAT",
           "REQUEST_SCHEMA", "RESULT_SCHEMA",
           "SUITE_NAMES", "checked_request", "install_argv", "pinned_revisions", "public_side", "run",
           "sandbox_spec", "sidecar_argv", "sidecar_env", "summarise", "write_checkpoint_dir"]
