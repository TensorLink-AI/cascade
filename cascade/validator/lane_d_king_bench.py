"""The lane D king's full public bench (owner 2026-12-01: "if someone is
crowned we score them"). Main validator only, DISPLAY ONLY.

When a settlement leaves a miner KING_D without a stored bench, the
production step (:class:`cascade.validator.lane_d_wiring.LaneDStep`) hands
the king to :meth:`KingBench.schedule` AFTER the settlement is published.
One full sweep of that king on all four public suites
(:data:`FULL_SUITES`: GIFT-Eval, BOOM, TIME, FEV) then runs on a daemon
thread on the lane D bench host, through a
:class:`~cascade.validator.lane_d_bench.SweepSession` over
:meth:`~cascade.validator.lane_d_bench_host.SSHBenchHost.sweep_full` (lane
A's DEC-CA-0063 sidecar settings, so the numbers compare with the lane A
king's signed ones). The result (per-suite aggregate CRPS / MASE, the bench
method, the data revisions, the digest, ``as_of``) is persisted at
``<lane D state dir>/lane_d_king_bench/<digest>.json`` and published in the
unsigned ``status/lane_d.json`` as ``king.bench`` (prior kings keep theirs),
with the six/eight numbers under lane A's ``BenchScores`` key convention
(``gifteval_crps``, ``gifteval_mase``, ``boom_*``, ``time_*``, ``fev_*``):
the keys ``cascade/website`` reads.

Never part of the gate, the crown, pay, the signed report or any consensus
value; external validators never run it (no bench host is wired there).

Timing: the sweep never blocks the step (its own thread, one at a time) and
its SSH allowance ends :data:`GUARD_S` before the next settlement boundary
(chain time: the boundary's on-chain timestamp plus the grid's blocks), so
it never overlaps the next settlement's gate sweep on the bench host. With
less than :data:`MIN_RUN_S` left it is not started. A failure (host down,
timeout, a reply without aggregates) is logged and the king is retried at
the next settlement; a sweep that completed without all four suites is kept
(published, ``complete: false``) and retried up to :data:`MAX_ATTEMPTS`
completed sweeps. The house is never benched here.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

log = logging.getLogger("cascade.validator.lane_d")

SCHEMA = "lane-d-king-bench/1"
STORE_DIR = "lane_d_king_bench"
SESSION_PREFIX = "lane-d-king-bench"
FULL_SUITES = ("gift", "boom", "time", "fev")
# gate key -> lane A's BenchScores prefix (the website's key convention)
FLAT_PREFIX = {"gift": "gifteval", "boom": "boom", "time": "time", "fev": "fev"}
GUARD_S = 3600.0          # the sweep's allowance ends this long before the next boundary
MIN_RUN_S = 900.0         # less time left than this: not started (retried next settlement)
MAX_ATTEMPTS = 4          # completed-but-incomplete sweeps before the partial result stands
_HEX64 = re.compile(r"[0-9a-f]{64}")


class KingBenchError(RuntimeError):
    """The sweep answered nothing publishable (retried next settlement)."""


# ── the store ───────────────────────────────────────────────────────────────


def bench_dir(state_dir) -> Path:
    return Path(state_dir) / STORE_DIR


def bench_path(state_dir, digest: str) -> Path:
    if not isinstance(digest, str) or not _HEX64.fullmatch(digest):
        raise ValueError(f"lane D king bench: {digest!r} is not a 64-hex digest")
    return bench_dir(state_dir) / f"{digest}.json"


def _attempts_path(state_dir, digest: str) -> Path:
    return bench_path(state_dir, digest).with_suffix(".attempts.json")


def _read(path: Path) -> dict | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _write(path: Path, doc: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    tmp.write_text(json.dumps(doc, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_bench(state_dir, digest: str) -> dict | None:
    """The stored bench of ``digest`` (``None``: none, or unreadable). Never
    raises."""
    try:
        doc = _read(bench_path(state_dir, digest))
    except ValueError:
        return None
    if doc is None or doc.get("schema") != SCHEMA or doc.get("digest") != digest:
        return None
    return doc


def load_benches(state_dir, digests: Iterable[str]) -> dict[str, dict]:
    out = {}
    for dg in digests:
        doc = load_bench(state_dir, dg) if isinstance(dg, str) else None
        if doc is not None:
            out[dg] = doc
    return out


def attach_benches(doc: dict | None, benches: Mapping[str, Mapping]) -> dict | None:
    """``doc`` (a ``status/lane_d.json`` document) with ``king.bench`` for a
    miner king and ``bench`` on each prior king that has a stored one.
    Mutates and returns ``doc``; ``None`` stays ``None``."""
    if doc is None:
        return None
    king = doc.get("king")
    if isinstance(king, dict) and not king.get("house") and king.get("digest") in benches:
        king["bench"] = json.loads(json.dumps(benches[king["digest"]]))
    for p in doc.get("prior_kings") or []:
        if isinstance(p, dict) and p.get("digest") in benches:
            p["bench"] = json.loads(json.dumps(benches[p["digest"]]))
    return doc


# ── the record ──────────────────────────────────────────────────────────────


def _positive(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) and f > 0 else None


def summarise(suites: Mapping[str, Mapping], *, digest: str, boundary: int,
              as_of: str) -> dict:
    """The stored / published bench of one sweep record's ``suites``
    (``{suite: {"status", "rows", "aggregate"?, …}}``). Raises
    :class:`KingBenchError` when no suite has an aggregate pair (e.g. a bench
    host that predates aggregates)."""
    per: dict[str, dict] = {}
    flat: dict[str, float] = {}
    methods: set[str] = set()
    revisions: dict[str, str] = {}
    for s in FULL_SUITES:
        e = suites.get(s) if isinstance(suites, Mapping) else None
        e = e if isinstance(e, Mapping) else {}
        agg = e.get("aggregate") if isinstance(e.get("aggregate"), Mapping) else {}
        status = agg.get("status", e.get("status"))
        crps, mase = _positive(agg.get("crps")), _positive(agg.get("mase"))
        partial = bool(agg.get("partial") or e.get("partial"))
        rows = e.get("rows")
        rec = {"status": status if isinstance(status, str) else None, "crps": crps,
               "mase": mase, "partial": partial,
               "n_items": len(rows) if isinstance(rows, list) else 0}
        method = agg.get("bench_method") or e.get("bench_method")
        if isinstance(method, str) and method:
            methods.add(method)
            rec["bench_method"] = method
        rev = agg.get("data_revision") or e.get("data_revision")
        if isinstance(rev, str) and rev:
            revisions[s] = rev
            rec["data_revision"] = rev
        per[s] = rec
        if status == "ok" and not partial and crps is not None and mase is not None:
            flat[f"{FLAT_PREFIX[s]}_crps"] = crps
            flat[f"{FLAT_PREFIX[s]}_mase"] = mase
    if not flat:
        raise KingBenchError("the sweep returned no suite aggregate (a bench host that "
                             f"predates them?): {json.dumps(per, sort_keys=True)[:300]}")
    return {"schema": SCHEMA, "digest": digest, "boundary": int(boundary), "as_of": as_of,
            "suites": per, "bench_method": methods.pop() if len(methods) == 1 else None,
            "data_revisions": revisions,
            "complete": len(flat) == 2 * len(FULL_SUITES), **flat}


# ── the runner ──────────────────────────────────────────────────────────────


def _thread(fn: Callable[[], None]) -> None:
    threading.Thread(target=fn, name="lane-d-king-bench", daemon=True).start()


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(float(ts), UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class KingBench:
    """Schedules and runs the lane D king's full bench (module docstring).
    ``host`` is the lane D bench host (``sweep_full`` and ``context_of``:
    :class:`~cascade.validator.lane_d_bench_host.SSHBenchHost`); ``spawn``
    runs the sweep (default: a daemon thread); ``now`` is wall-clock
    seconds."""

    def __init__(self, host: Any, *, state_dir, suites: Iterable[str] = FULL_SUITES,
                 guard_s: float = GUARD_S, min_run_s: float = MIN_RUN_S,
                 max_attempts: int = MAX_ATTEMPTS,
                 spawn: Callable[[Callable[[], None]], None] | None = None,
                 now: Callable[[], float] = time.time):
        self.host = host
        self.state_dir = Path(state_dir)
        self.suites = tuple(suites)
        self.guard_s = float(guard_s)
        self.min_run_s = float(min_run_s)
        self.max_attempts = int(max_attempts)
        self._spawn = spawn or _thread
        self._now = now
        self._lock = threading.Lock()
        self._running: str | None = None

    @property
    def running(self) -> str | None:
        """The digest being swept (``None``: idle)."""
        with self._lock:
            return self._running

    def _attempts(self, digest: str) -> int:
        doc = _read(_attempts_path(self.state_dir, digest)) or {}
        n = doc.get("attempts", 0)
        return int(n) if isinstance(n, int) and not isinstance(n, bool) else 0

    def due(self, digest: str) -> bool:
        """``digest`` still needs a sweep: none stored, or an incomplete one
        with completed attempts left."""
        stored = load_bench(self.state_dir, digest)
        if stored is not None and stored.get("complete") is True:
            return False
        return self._attempts(digest) < self.max_attempts

    def schedule(self, *, digest: str, boundary: int, deadline_ts: float,
                 on_done: Callable[[dict], None] | None = None) -> bool:
        """Start one full sweep of ``digest`` (crowned / held at ``boundary``)
        when it is due, none is running and at least ``min_run_s`` remain
        before ``deadline_ts`` (wall-clock seconds; the allowance ends
        there). ``on_done(bench)`` gets the stored record. True when
        started. Never raises."""
        try:
            if not self.due(digest):
                return False
            budget = float(deadline_ts) - float(self._now())
            if budget < self.min_run_s:
                log.info("lane_d_king_bench_deferred settlement %d king %s: %.0f s left before "
                         "the pre-settlement guard; retried next settlement", int(boundary),
                         digest[:16], budget)
                return False
            context_of = getattr(self.host, "context_of", None)
            context = context_of(digest) if callable(context_of) else None
            if context is None:
                log.warning("lane_d_king_bench_deferred settlement %d king %s: no effective "
                            "context; retried next settlement", int(boundary), digest[:16])
                return False
            with self._lock:
                if self._running is not None:
                    return False
                self._running = digest
        except Exception as e:  # noqa: BLE001 — display only, never the settlement
            log.warning("lane_d_king_bench_failed settlement %s: not scheduled (%s)",
                        boundary, e)
            return False

        def run() -> None:
            self._run(digest, int(boundary), int(context), budget, on_done)

        try:
            self._spawn(run)
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self._running = None
            log.warning("lane_d_king_bench_failed settlement %d: could not start (%s)",
                        int(boundary), e)
            return False
        log.info("lane_d_king_bench_started settlement %d king %s (allowance %.0f s)",
                 int(boundary), digest[:16], budget)
        return True

    def _run(self, digest: str, boundary: int, context: int, timeout_s: float,
             on_done: Callable[[dict], None] | None) -> None:
        from .lane_d_bench import SweepSession

        try:
            def sweep(digests, suites):
                return self.host.sweep_full(digests, suites, contexts={digest: context},
                                            timeout_s=timeout_s)

            session = SweepSession(f"{SESSION_PREFIX}/{boundary}/{digest}", sweep)
            rec, _, _ = session.paired(digest, digest, digest, suites=self.suites)
            doc = summarise(rec["suites"], digest=digest, boundary=boundary,
                            as_of=_iso(self._now()))
            _write(bench_path(self.state_dir, digest), doc)
            if not doc["complete"]:
                _write(_attempts_path(self.state_dir, digest),
                       {"attempts": self._attempts(digest) + 1, "boundary": boundary})
            log.info("lane_d_king_bench_done settlement %d king %s complete=%s gift "
                     "crps=%s mase=%s", boundary, digest[:16], doc["complete"],
                     doc.get("gifteval_crps"), doc.get("gifteval_mase"))
        except Exception as e:  # noqa: BLE001 — retried next settlement
            log.warning("lane_d_king_bench_failed settlement %d king %s: %s: %s; retried next "
                        "settlement (display only: the crown and pay stand)", boundary,
                        digest[:16], type(e).__name__, e)
            return
        finally:
            with self._lock:
                self._running = None
        if on_done is not None:
            try:
                on_done(doc)
            except Exception as e:  # noqa: BLE001
                log.warning("lane_d_king_bench: status republish failed (%s)", e)


__all__ = ["FLAT_PREFIX", "FULL_SUITES", "GUARD_S", "MAX_ATTEMPTS", "MIN_RUN_S", "SCHEMA",
           "STORE_DIR", "KingBench", "KingBenchError", "attach_benches", "bench_path",
           "load_bench", "load_benches", "summarise"]
