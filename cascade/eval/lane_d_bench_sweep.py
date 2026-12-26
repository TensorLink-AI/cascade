"""The bench host's end of the lane D gate sweep (LANE_D_PLAN rev6.13, W3b6a;
``tests/accept/w3b6a/README.md``).

The box (:class:`cascade.validator.lane_d_bench_host.SSHBenchHost`) sends one
request per sweep: digests, gate suites, each digest's effective context and
its presigned GET grant (never weights, D12 / §10.2). Here, per digest in
request order:

1. the W15 :class:`~cascade.eval.lane_d_cache.PrefetchCache` (the eval host's
   rule, :func:`cascade.eval.lane_d_forecasts._checkpoint`): a verified hit is
   used as is, a miss with a grant fills through W4 ingest; a miss of the
   house (``house_sources``: the lane A king pointer the box read from the
   house pointer's ``.source.json``) is built here exactly as the eval host's
   house is (``python -P -m cascade.lane_d.house_source build --cache-dir``:
   the king fetched from the Hub, the D47 BF16 cast,
   :func:`~cascade.lane_d.house_source.build_house_entry`) and admitted only
   when it hashes to the requested digest (live bug 2026-12-01: the house was
   never on the bench host, so every gate sweep held);
2. the entry (already lane A's sidecar layout: W4 admits exactly
   ``config.json``, ``forecast_wrapper.py``, ``model.py``,
   ``weights.safetensors`` with the release's own code) is materialised into
   ``work_dir/<digest>-c<context>`` with ``config.json``'s ``context_length``
   set to the effective context; the cache entry is never modified;
3. ONE paired sidecar pass over every materialised dir (``--extra-checkpoint``,
   :func:`cascade.eval.benchmarks.run_bench_reports`), each report parsed by
   :func:`~cascade.eval.benchmarks.item_rows_from_report`.

**Masked, canonical, the same for every entry (owner 2026-12-01: "it's meant
to mask NaN").** The materialised ``model.py`` / ``forecast_wrapper.py`` are
this release's own bytes (:func:`canonical_code`), never the entry's copies
(W4 already admits only those bytes; writing them from the release makes the
rule independent of when an entry was admitted). The pass runs under
:data:`~cascade.eval.benchmarks.BENCH_METHOD` passed EXPLICITLY (never the
host's ``$CASCADE_BENCH_METHOD``): the sidecar wraps the pyramid wrapper in
:class:`cascade.eval.pad_mask.ObservedMaskWrapper`, so NaN / inf and left
padding are filled with 0.0 and passed to the model as unobserved (scaler,
patch mask; fully padded patches never attention keys) on every suite, the
gate's and the king full bench's alike. A report stamped with another method
fails the sweep (``sweep_failed``, the gate holds): never a silent impute.

**Faults.** Infrastructure fails the whole sweep (:class:`LaneDBenchSweepError`,
nothing swept; the box raises, the gate holds): a miss without a grant or a
house source, a failed fetch or house build (or one that does not hash to its
digest), a vault / disk / budget fault (``checkpoint_unavailable``), a
pass with no report at all (``sweep_failed``). The miner's bytes (a W4
refusal) and a digest the sidecar gave no report for get ``{"status":
"error", "rows": []}`` on every suite: the gate's ``checkpoint_fault`` on a
candidate, a hold on a reference.

Torch-free at import (the sidecar runs in its own environment).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import math
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

log = logging.getLogger("cascade.eval.lane_d_bench_sweep")

REQUEST_SCHEMA = "lane-d-bench-request/1"
REPLY_SCHEMA = "lane-d-bench-reply/1"
SWEEP_ERROR_CODES = ("checkpoint_unavailable", "sweep_failed")
SIDECAR_FILES = ("config.json", "forecast_wrapper.py", "model.py", "weights.safetensors")
# Lane A's DEC-CA-0063 sidecar settings, as the box sends them
# (cascade.validator.lane_d_bench_host.bench_settings).
SETTINGS_KEYS = ("num_samples", "max_series", "batch_size", "workers", "data_dir")
_REPO = Path(__file__).resolve().parents[2]


class LaneDBenchSweepError(RuntimeError):
    """The sweep cannot run on this host (infrastructure, never the miner)."""

    def __init__(self, code: str, detail: str = ""):
        if code not in SWEEP_ERROR_CODES:
            raise ValueError(f"LaneDBenchSweepError: unknown code {code!r}")
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


def _gate_keys() -> dict[str, str]:
    """``{gate key: sidecar suite name}`` (``gift`` -> ``gift-eval``, …)."""
    from .benchmarks import ITEM_SUITE_KEY

    return {key: name for name, key in ITEM_SUITE_KEY.items()}


def _checked(request) -> tuple[list[str], list[str], dict[str, int], dict]:
    from .lane_d_scorer import SCORER_CONTEXTS

    if not isinstance(request, Mapping) or request.get("schema") != REQUEST_SCHEMA:
        raise ValueError(f"not a {REQUEST_SCHEMA} request")
    digests, suites = request.get("digests"), request.get("suites")
    contexts, grants = request.get("contexts"), request.get("grants")
    if not isinstance(digests, list) or not digests \
            or not all(isinstance(d, str) and d for d in digests) \
            or len(set(digests)) != len(digests):
        raise ValueError("request digests must be a non-empty list of unique digests")
    known = _gate_keys()
    if not isinstance(suites, list) or not suites or len(set(suites)) != len(suites) \
            or not all(isinstance(s, str) and s in known for s in suites):
        raise ValueError(f"request suites must be a non-empty list of {sorted(known)}")
    if not isinstance(contexts, Mapping) or set(contexts) != set(digests) or not all(
            type(contexts[d]) is int and contexts[d] in SCORER_CONTEXTS for d in digests):
        raise ValueError("request contexts must give every digest a scorer context")
    if not isinstance(grants, Mapping) or set(grants) != set(digests) or not all(
            grants[d] is None or isinstance(grants[d], Mapping) for d in digests):
        raise ValueError("request grants must give every digest a grant object or null")
    return (list(digests), list(suites), {d: int(contexts[d]) for d in digests}, dict(grants),
            _checked_settings(request.get("settings")))


def _checked_house_sources(request: Mapping, digests: list[str]) -> dict[str, str]:
    """``{digest: lane A king pointer}`` from the optional ``house_sources``
    (absent: none). Every key is a requested digest whose value names it."""
    raw = request.get("house_sources")
    if raw is None:
        return {}
    if not isinstance(raw, Mapping) or not set(raw) <= set(digests) or not all(
            isinstance(v, Mapping) and v.get("digest") == d
            and isinstance(v.get("king_pointer"), str) and v["king_pointer"]
            for d, v in raw.items()):
        raise ValueError("request house_sources must map requested digests to "
                         '{"digest", "king_pointer"}')
    return {str(d): str(v["king_pointer"]) for d, v in raw.items()}


def build_house(king_pointer: str, out_dir) -> dict:
    """The eval host's house build (``cascade.lane_d.house_source build``
    without the documents): fetch ``king_pointer``'s checkpoint from the Hub
    into ``out_dir/king`` and cast it to the house entry ``out_dir/entry``.
    Returns :func:`~cascade.lane_d.house_source.build_house_entry`'s
    ``{"digest", "manifest", "cast"}`` plus ``"dir"``."""
    from ..lane_d.house_source import build_house_entry, king_ref
    from ..shared.hippius import fetch_from_hub

    out = Path(out_dir)
    king_dir = out / "king"
    fetch_from_hub(king_ref(king_pointer), king_dir)
    entry_dir = out / "entry"
    shutil.rmtree(entry_dir, ignore_errors=True)
    return {**build_house_entry(king_dir, entry_dir), "dir": entry_dir}


def _house_entry(cache, digest: str, king_pointer: str, work_dir, *,
                 build: Callable) -> Path:
    """Admit the house ``digest`` to ``cache`` from ``build(king_pointer,
    dir)``; raises :class:`LaneDBenchSweepError` (``checkpoint_unavailable``)
    on any fault, including a build that does not hash to ``digest``."""
    tmp = Path(work_dir) / f".house-{digest}"
    try:
        built = build(king_pointer, tmp)
        if built.get("digest") != digest:
            raise ValueError(f"the house built from {king_pointer!r} is "
                             f"{str(built.get('digest'))[:16]}, not {digest[:16]}")
        src = Path(built["dir"])

        def fill(staging: Path) -> None:
            for name in sorted(p.name for p in src.iterdir() if p.is_file()):
                shutil.copyfile(src / name, Path(staging) / name)

        return Path(cache.put(digest, fill))
    except Exception as e:  # noqa: BLE001 — the house is ours: never the miner's fault
        raise LaneDBenchSweepError("checkpoint_unavailable",
                                   f"{digest[:16]}: house build failed "
                                   f"({type(e).__name__}: {e})") from e
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _pos_int(v, floor: int) -> bool:
    return type(v) is int and v >= floor


def _checked_settings(s) -> dict:
    """The sidecar settings lane A's sweep uses, sent by the box (exact keys)."""
    if not isinstance(s, Mapping) or set(s) != set(SETTINGS_KEYS):
        raise ValueError(f"request settings must be an object with exactly {list(SETTINGS_KEYS)}")
    if not (_pos_int(s["num_samples"], 1) and _pos_int(s["batch_size"], 1)
            and _pos_int(s["max_series"], 0) and isinstance(s["workers"], str)
            and (s["data_dir"] is None or isinstance(s["data_dir"], str))):
        raise ValueError(f"request settings are malformed: {dict(s)!r}")
    return {k: s[k] for k in SETTINGS_KEYS}


def canonical_code() -> dict[str, bytes]:
    """The release's ``model.py`` / ``forecast_wrapper.py`` bytes (every lane
    D entry's code, :func:`cascade.miner.lane_d.repo_code`)."""
    from ..miner.lane_d import repo_code

    return repo_code()


def materialise(entry_dir, work_dir, *, digest: str, context: int,
                code: Mapping[str, bytes] | None = None) -> Path:
    """``work_dir/<digest>-c<context>``: the entry's ``config.json`` (its
    ``context_length`` set to ``context``) and ``weights.safetensors``, with
    the release's code files (``code``, default :func:`canonical_code`) in
    place of the entry's copies (rebuilt each call; the entry is only read)."""
    src, out = Path(entry_dir), Path(work_dir) / f"{digest}-c{int(context)}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{src}/config.json is not an object")
    cfg["context_length"] = int(context)
    (out / "config.json").write_text(json.dumps(cfg, sort_keys=True, indent=1),
                                     encoding="utf-8")
    code = canonical_code() if code is None else code
    for name in SIDECAR_FILES[1:]:
        if name in code:
            (out / name).write_bytes(bytes(code[name]))
        else:
            shutil.copyfile(src / name, out / name)
    return out


def _default_sidecar(device: str = "cuda") -> Callable:
    def run(dirs, suites, settings):
        from .benchmarks import BENCH_METHOD, run_bench_reports

        return run_bench_reports(list(dirs), project_dir=_REPO / "benchmarks",
                                 bench_method=BENCH_METHOD,
                                 suites=tuple(suites), device=device,
                                 num_samples=int(settings["num_samples"]),
                                 max_series=int(settings["max_series"]),
                                 batch_size=int(settings["batch_size"]),
                                 workers=settings["workers"],
                                 data_dir=settings["data_dir"] or None)
    return run


def probe_fingerprint() -> dict:
    """The host's hardware fingerprint (GPU model, driver), best effort."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True,
                             timeout=30, check=False).stdout.strip().splitlines()
        gpu, driver = (x.strip() for x in out[0].split(",", 1)) if out else ("", "")
    except Exception:  # noqa: BLE001 — a fingerprint is telemetry, never a verdict
        gpu, driver = "", ""
    return {"gpu": gpu, "driver": driver}


def _error_rows(suites: Sequence[str]) -> dict:
    return {s: {"status": "error", "rows": []} for s in suites}


def _positive(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) and f > 0 else None


def suite_aggregates(report: Mapping | None) -> dict:
    """Each suite's aggregate CRPS / MASE of one sidecar report, keyed by gate
    key: ``{"gift": {"status", "crps", "mase", "partial"[, "data_revision"]
    [, "bench_method"]}, …}``. The suite-level ``metrics`` lane A's six
    numbers come from (:func:`cascade.eval.benchmarks.extract_bench_scores`:
    same metric aliases, same coverage rule), so a lane D king's public
    numbers compare with the lane A king's signed ones. Display only (the
    gate pairs item rows, never these). A non-finite or non-positive metric
    is ``None``; ``{}`` for a missing report. Never raises."""
    if not isinstance(report, Mapping):
        return {}
    from .benchmarks import (
        _CRPS_ALIASES,
        _MASE_ALIASES,
        ITEM_SUITE_KEY,
        _pick_metric,
        suite_incomplete,
    )

    out: dict[str, dict] = {}
    try:
        method = report.get("bench_method")
        revisions = report.get("data_revisions") or {}
        for s in report.get("suites") or []:
            key = ITEM_SUITE_KEY.get(s.get("suite")) if isinstance(s, Mapping) else None
            if key is None:
                continue
            m = s.get("metrics") if isinstance(s.get("metrics"), Mapping) else {}
            agg = {"status": s.get("status"),
                   "crps": _positive(_pick_metric(dict(m), _CRPS_ALIASES)),
                   "mase": _positive(_pick_metric(dict(m), _MASE_ALIASES)),
                   "partial": bool(suite_incomplete(dict(s)))}
            rev = revisions.get(s.get("suite")) if isinstance(revisions, Mapping) else None
            if rev:
                agg["data_revision"] = str(rev)
            if isinstance(method, str) and method:
                agg["bench_method"] = method
            out[key] = agg
    except Exception as e:  # noqa: BLE001 — display numbers, never a verdict
        log.warning("lane_d_bench: could not parse suite aggregates: %s", e)
        return {}
    return out


def serve_sweep(request, *, cache, work_dir, contract=None, expect=None,
                sidecar: Callable | None = None, fingerprint: Mapping | None = None,
                house_build: Callable | None = None) -> dict:
    """Answer one :data:`REQUEST_SCHEMA` request (see the module docstring).
    ``ValueError`` on a malformed request; :class:`LaneDBenchSweepError` when
    the sweep cannot run here. ``house_build(king_pointer, dir)`` defaults to
    :func:`build_house`.

    Owner 2026-12-26 (a third-party Lium host can copy what it holds): every
    digest's W15 lease is held until the sidecar pass ends, so no process
    sharing the cache root evicts or purges it (or its copy) mid-sweep, and
    the materialised copies in ``work_dir`` are removed when the sweep ends,
    whatever its outcome (the cache side is the box's purge,
    :meth:`~cascade.eval.lane_d_cache.PrefetchCache.purge`)."""
    dirs: list[tuple[str, Path]] = []
    with contextlib.ExitStack() as held:
        try:
            return _serve_sweep(request, cache=cache, work_dir=work_dir, contract=contract,
                                expect=expect, sidecar=sidecar, fingerprint=fingerprint,
                                house_build=house_build, held=held, dirs=dirs)
        finally:
            for _dg, d in dirs:
                shutil.rmtree(d, ignore_errors=True)


def _serve_sweep(request, *, cache, work_dir, contract, expect, sidecar, fingerprint,
                 house_build, held: contextlib.ExitStack, dirs: list) -> dict:
    from .lane_d_forecasts import LaneDForecastError, _checkpoint, _scoring_lease

    digests, suites, contexts, grants, settings = _checked(request)
    houses = _checked_house_sources(request, digests)
    names = _gate_keys()
    rows: dict[str, dict] = {}
    aggregates: dict[str, dict] = {}
    for dg in digests:
        # W15 lease, held (``held``) until the sweep ends
        held.enter_context(_scoring_lease(cache, dg))
        try:
            entry = _checkpoint(cache, dg, grants[dg], contract=contract, expect=expect)
        except LaneDForecastError as e:
            if e.code == "checkpoint_unavailable" and grants[dg] is None and dg in houses:
                entry = _house_entry(cache, dg, houses[dg], work_dir,
                                     build=build_house if house_build is None
                                     else house_build)
            elif e.code != "checkpoint_refused":
                raise LaneDBenchSweepError("checkpoint_unavailable",
                                           f"{dg[:16]}: {e}") from e
            else:
                log.warning("lane_d_bench_refused digest=%s detail=%s", dg[:16], e)
                rows[dg] = _error_rows(suites)
                continue
        try:
            dirs.append((dg, materialise(entry, work_dir, digest=dg, context=contexts[dg])))
        except (OSError, ValueError) as e:
            raise LaneDBenchSweepError("checkpoint_unavailable",
                                       f"{dg[:16]}: cannot materialise ({e})") from e
    if dirs:
        run = _default_sidecar() if sidecar is None else sidecar
        reports = list(run([d for _, d in dirs], tuple(names[s] for s in suites), settings))
        if len(reports) != len(dirs) or all(r is None for r in reports):
            raise LaneDBenchSweepError("sweep_failed", "the sidecar pass returned no report")
        from .benchmarks import BENCH_METHOD, item_rows_from_report

        for (dg, _), rep in zip(dirs, reports, strict=True):
            stamp = rep.get("bench_method") if isinstance(rep, Mapping) else None
            if stamp is not None and stamp != BENCH_METHOD:
                raise LaneDBenchSweepError("sweep_failed",
                                           f"{dg[:16]}: the sidecar ran {stamp!r}, not the "
                                           f"masked {BENCH_METHOD!r}")
            got = item_rows_from_report(rep)
            rows[dg] = _error_rows(suites) if got is None else got
            agg = suite_aggregates(rep)
            if agg:
                aggregates[dg] = {s: agg[s] for s in suites if s in agg}
    fp = probe_fingerprint() if fingerprint is None else dict(fingerprint)
    # ``aggregates`` (the lane D king's public numbers, display only) rides
    # beside ``rows``: the gate reads ``rows`` alone, so a box that predates
    # it reads this reply unchanged.
    reply = {"schema": REPLY_SCHEMA, "rows": {dg: rows[dg] for dg in digests},
             "aggregates": {dg: aggregates[dg] for dg in digests if dg in aggregates},
             "fingerprint": fp}
    json.dumps(reply, allow_nan=False)
    return reply


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m cascade.eval.lane_d_bench_sweep")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep", help="answer one request (JSON on stdin)")
    s.add_argument("--cache-dir", required=True)
    s.add_argument("--budget-bytes", type=int, required=True)
    s.add_argument("--work-dir", default="")
    s.add_argument("--chain-toml", default=None)
    s.add_argument("--device", default="cuda")
    sub.add_parser("hello", help="print the host fingerprint")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    if args.cmd == "hello":
        print(json.dumps({"schema": REPLY_SCHEMA, "fingerprint": probe_fingerprint()}))
        return 0
    from .lane_d_cache import PrefetchCache

    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    cache = PrefetchCache(args.cache_dir, budget_bytes=int(args.budget_bytes))
    work = Path(args.work_dir) if args.work_dir else Path(args.cache_dir).parent / "lane_d_bench"
    contract = None
    if isinstance(request, dict) and any(g is not None for g in
                                         (request.get("grants") or {}).values()):
        from .lane_d_forecasts import _lane_d_contract

        try:
            contract = _lane_d_contract(args.chain_toml)
        except Exception as e:  # noqa: BLE001 — this host's config, not the miner's bytes
            print(f"lane_d_bench: no lane D contract to ingest against ({e})", file=sys.stderr)
            return 1
    try:
        reply = serve_sweep(request, cache=cache, work_dir=work, contract=contract,
                            sidecar=_default_sidecar(args.device))
    except (LaneDBenchSweepError, ValueError) as e:
        print(f"lane_d_bench: {e}", file=sys.stderr)
        return 1
    print(json.dumps(reply, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["REPLY_SCHEMA", "REQUEST_SCHEMA", "SWEEP_ERROR_CODES", "LaneDBenchSweepError",
           "canonical_code", "materialise", "probe_fingerprint", "serve_sweep", "suite_aggregates"]
