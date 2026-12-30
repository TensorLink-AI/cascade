"""Per-window row scores computed ON the judge pod; the box verifies and
aggregates (owner 2026-12-30 ~07:10, "why is so fucking slow" / "14 eval
pods to clear the deck": the box, 7.9 GB and 4 cores, scored every window of
every job itself and held every job's windows in memory while its pod ran).

The primitive every lane B half is built from is lane D's
``score_window(forecast, target, history, seasonal_period) -> (crps, mase)``
(:func:`.stats.score_half`, :func:`.stats._timestral_half`). A job's (or a
retro shard's) pod computes it for every window and every model forecast it
returned; the box keeps its own lane B aggregation (halves, bootstraps,
guards, the verdict) unchanged and takes each window's ``(crps, mase)`` from
the pod's table instead of computing it.

Ordering (the pod never holds a target while a model runs):

1. the pod runs every model and writes its forecasts (``out/``), the box
   PULLS them (the box now holds every forecast it will score);
2. only then the box pushes the targets (``score/``: ``targets.npz`` +
   ``request.json``) and the trusted parent runs ``pod_job score`` (numpy
   only, no model, no miner code), writing ``score_out/scores.npz``;
3. the box fetches that small file and VERIFIES it before any use: each entry
   is bound to the box's own copy of the forecast by a digest of its bytes,
   and a secret uniform sample of ``max(SCORE_CHECK_MIN, SCORE_CHECK_FRACTION
   x entries)`` entries (at most ``SCORE_CHECK_MAX``) is re-scored on the box
   and must agree BIT FOR BIT (audit M2). A pod that forges ``f`` of the
   entries the verdict uses passes with probability at most ``(1 -
   fraction)^f`` (0.8^f), which is weak for a small ``f`` (3-5 forged entries
   pass with ~33-51 %), so a verdict within :data:`NEAR_BAND` of any of its
   thresholds is ALWAYS re-scored entirely on the box (audit M4,
   :func:`near_threshold`): a few forged entries can only move a verdict that
   is near a threshold, and that one never uses the pod's numbers. Any failure (the phase, a missing file, a
   digest or a score that does not match) means the table is not used: the
   box scores the job itself exactly as before (never a verdict change,
   never a charge, logged ``laneb_pod_scores_rejected``).

A table entry is only ever used for the window position, scale flag and
forecast BYTES it was computed for (:meth:`PodScores.lookup`): a forecast
the pod did not score, or a window the box did not spill
(:func:`spill`), is a miss and is scored on the box as before.

Box memory (:func:`spill`): right after a job's request is written, every
window is replaced by a :class:`SpilledRecord`: its history is read back from
the request's own ``histories.npz``, its target from ``targets.npz`` beside
it, only when a field is used (never cached); its scalars stay in memory. A
job in flight holds kilobytes, not its ~0.5 GB of windows.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import math
import secrets
import threading
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

log = logging.getLogger("cascade.laneb_arch.pod_scores")

SCHEMA = "laneb-arch-score/1"
SCORE_CHECK_FRACTION = 0.20       # audit M4: 10 % -> 20 %
SCORE_CHECK_MIN = 400
# audit M4: a signed verdict whose LCB (or a guard's) is within this band of its
# threshold is re-scored ENTIRELY on the box. Moving an LCB by 0.03 takes
# f >= 0.03 n / (2 clip w) forged entries in a half of n windows (each x is
# clipped to +-clip; w the half's weight): ~47 at n = 5,000, clip 2, w 0.8,
# which pass the 20 % sample with probability 0.8^47 < 3e-5
NEAR_BAND = 0.03
SCORE_CHECK_MAX = 50_000           # audit L1: 10 % up to 500k entries (a retro pod <= ~110k)
# audit M2: the check is EXACT (bit-equal): any difference, even one ULP from
# another CPU's SIMD path, rejects the table and the box scores the job itself
# (so a used pod value is always the value the box would have computed)
SCORE_TIMEOUT_S = 1800.0
OK, UNSCORABLE = 0, 1             # score_window returned / raised ValueError

_ACTIVE: contextvars.ContextVar = contextvars.ContextVar("laneb_pod_scores", default=None)


def digest(q) -> bytes:
    """The 16-byte identity of one forecast: its float64 bytes and shape."""
    a = np.ascontiguousarray(np.asarray(q, dtype="<f8"))
    h = hashlib.blake2b(digest_size=16)
    h.update(repr(tuple(int(x) for x in a.shape)).encode())
    h.update(a.tobytes())
    return h.digest()


def score_one(q, target, history, seasonal_period, *, scaled: bool) -> tuple[int, float, float]:
    """``(code, crps, mase)`` of one forecast, exactly as :func:`.stats.
    score_half` scores it: the target cut to the forecast's ``h``, the
    forecast cut to the target, ``scale_history`` on a public window."""
    from ..eval.lane_d_scorer import score_window

    hist = history
    if scaled:
        from ..validator.lane_d_public import scale_history

        hist = scale_history(history)
    q = np.asarray(q, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)[..., :q.shape[-2]]
    try:
        c, m = score_window(q[..., :tgt.shape[-1], :], tgt, hist, int(seasonal_period))
    except ValueError:
        return UNSCORABLE, float("nan"), float("nan")
    return OK, float(c), float(m)


# ── box: disk (audit H1) ────────────────────────────────────────────────────

# never let lane B's pulls take the box below this much free disk (the
# validator's state writes, journald, the trainer)
DISK_MARGIN_BYTES = 6 * 2 ** 30


class DiskReservation:
    """Audit H1: the box disk a job's (or a retro pod's) pulled reply will
    take, reserved before anything is rented. Every reservation of the
    process counts, so 16 jobs in flight are checked together; ``check`` re-
    reads the free space before the pull. A shortfall is ``PodInfraError``
    (ours: retried, never charged)."""

    _lock = threading.Lock()
    _held: dict = {}

    def __init__(self, path, key: str, nbytes: int, *, margin: int | None = None) -> None:
        self.path, self.key, self.nbytes = Path(path), f"{key}|{id(self)}", int(nbytes)
        self.margin = DISK_MARGIN_BYTES if margin is None else int(margin)
        with self._lock:
            others = sum(self._held.values())
            free = self._free()
            if free - others < self.nbytes + self.margin:
                raise _infra(f"disk: {self.nbytes / 2 ** 30:.1f} GiB needed for {key} + "
                             f"{self.margin / 2 ** 30:.0f} GiB margin, "
                             f"{free / 2 ** 30:.1f} GiB free, "
                             f"{others / 2 ** 30:.1f} GiB reserved by other pulls")
            self._held[self.key] = self.nbytes

    def _free(self) -> int:
        import shutil

        return int(shutil.disk_usage(self.path).free)

    def check(self, stage: str) -> None:
        check_free(self.path, self.nbytes, stage, margin=self.margin)

    def reduce(self, nbytes: int) -> None:
        """Re-audit N4: ``nbytes`` of the reply have landed on the disk (now in
        the free space): no longer reserved on top of it."""
        with self._lock:
            left = max(0, self.nbytes - int(nbytes))
            self.nbytes = left
            if self.key in self._held:
                self._held[self.key] = left

    def release(self) -> None:
        with self._lock:
            self._held.pop(self.key, None)


def check_free(path, nbytes: int, stage: str, *, margin: int | None = None) -> None:
    """Audit H1: ``nbytes`` (+ the margin) free on ``path``'s disk right now,
    else ``PodInfraError`` (ours: retried, never charged)."""
    import shutil

    m = DISK_MARGIN_BYTES if margin is None else int(margin)
    free = int(shutil.disk_usage(Path(path)).free)
    if free < int(nbytes) + m:
        raise _infra(f"disk before the {stage}: {int(nbytes) / 2 ** 30:.1f} GiB needed + "
                     f"{m / 2 ** 30:.0f} GiB margin, {free / 2 ** 30:.1f} GiB free")


def _infra(why: str):
    return DiskShort(why)


def _disk_short_cls():
    from .pod import PodInfraError

    class DiskShort(PodInfraError):
        """Re-audit N3: the box disk cannot take a reply (ours; never counted
        against a job's attempts or the retro's attempt cap)."""

    return DiskShort


DiskShort = _disk_short_cls()


class MemShort(DiskShort):
    """Audit 1163: the box lacks memory for a lane B phase beside a lane D
    step (ours; never counted, the job is deferred)."""


class TimCheckUnavailable(RuntimeError):
    """Re-audit N2: the eval host could not answer the Timestral spot check
    (its lock, ssh, a timeout): never a code bug, never a pass."""


def reply_bytes(rows: int, models: int) -> int:
    """A pulled reply of ``models`` flat ``(rows, 9)`` float64 members."""
    return int(rows) * int(models) * 9 * 8


# ── box: the boundary's pull gate (audit 1162 M3, jobs) ─────────────────────

class PullGate:
    """Audit 1162 M3 residual / audit 1163 B1: a boundary's jobs share windows
    (the public half is every job's), so a job's targets go to its pod only
    when EVERY other job of the boundary (``expected``: the started ones and
    the queued ones alike) has pulled its forecasts or ended. A job that
    pulled earlier never waits with a paid pod: its pod is terminated and the
    box scores it (so in practice the last job(s) of a boundary are scored on
    their pods)."""

    def __init__(self, expected=()) -> None:
        self._lock = threading.Lock()
        self._expected = {str(k) for k in expected}
        self._settled: set[str] = set()

    def pulled(self, key: str) -> None:
        with self._lock:
            self._expected.add(str(key))
            self._settled.add(str(key))

    done = pulled                     # the job ended (judged, failed, abandoned)

    def ready(self, key: str) -> bool:
        """True when every other job of the boundary has pulled or ended."""
        with self._lock:
            return not (self._expected - self._settled - {str(key)})


# ── box: memory beside a lane D step (audit 1163) ───────────────────────────

MEM_MIN_AVAIL = 3 * 2 ** 30


def mem_available_bytes() -> int | None:
    """``MemAvailable`` from ``/proc/meminfo`` (None when unreadable)."""
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


# final audit of #1163 (MED-5): how long a phase AFTER the pod's work (the
# pull, a box re-score) waits for memory beside a lane D step before the job
# is deferred (paid pod work is kept rather than discarded), re-checking
MEM_WAIT_S = 600.0
MEM_POLL_S = 30.0


def mem_guard(lane_d_running, stage: str, *, read=None, wait_s: float = 0.0,
              sleep=None, clock=None) -> None:
    """Audit 1163: while a lane D step runs, every memory-heavy lane B phase
    (a job's start, its pull, a box re-score) needs :data:`MEM_MIN_AVAIL`
    available, else :class:`MemShort` (ours: the job is deferred, never an
    attempt spent). ``wait_s`` (final audit MED-5): re-check every
    :data:`MEM_POLL_S` for up to that long first; it returns as soon as the
    memory is there or lane D's step has ended."""
    import time as _t

    sleep = sleep or _t.sleep
    clock = clock or _t.monotonic
    t0 = clock()
    while True:
        if not callable(lane_d_running) or not lane_d_running():
            return
        avail = (read or mem_available_bytes)()
        if avail is not None and avail >= MEM_MIN_AVAIL:
            return
        left = float(wait_s) - (clock() - t0)
        if left <= 0:
            raise MemShort(f"memory before the {stage} beside a lane D step: "
                           f"{(avail or 0) / 2 ** 30:.1f} GiB available < "
                           f"{MEM_MIN_AVAIL / 2 ** 30:.0f} GiB")
        sleep(min(MEM_POLL_S, left))


class BesideLimiter:
    """Final audit of #1163 (MED-6): at most ``width`` lane B jobs hold a pod
    at once WHILE a lane D step runs, re-evaluated before every job attempt
    (a lane D step that starts mid-boundary narrows it; one that ends widens
    it again). A waiting job re-checks every ``poll_s``."""

    def __init__(self, lane_d_running, width: int, poll_s: float = MEM_POLL_S):
        self._running = lane_d_running
        self.width = max(1, int(width))
        self.poll_s = float(poll_s)
        self._cv = threading.Condition()
        self.active = 0

    def _narrow(self) -> bool:
        try:
            return bool(self._running()) if callable(self._running) else False
        except Exception:  # noqa: BLE001 — unknown: treat as running (guarded)
            return True

    def acquire(self) -> None:
        with self._cv:
            while self._narrow() and self.active >= self.width:
                self._cv.wait(self.poll_s)
            self.active += 1

    def release(self) -> None:
        with self._cv:
            self.active = max(0, self.active - 1)
            self._cv.notify_all()


# ── box: the Timestral spot check (audit M5) ────────────────────────────────

TIM_SPOT_MIN = 64                  # audit 1163 MED-A2: >= 5 %, at least 64, at most 600
TIM_SPOT_MAX = 600
TIM_SPOT_FRACTION = 0.05
# re-audit N2: the tolerance is scaled by what the duel statistic measures, the
# forecast's own spread (the eval host's mean 10-90 % band) or the history's
# naive one-step error, whichever is larger, never by the series' level: a
# sampled copy may differ by at most TIM_SPOT_RTOL of that (GPU fp32 noise is
# orders of magnitude below it), plus TIM_SPOT_LEVEL_RTOL of the level
TIM_SPOT_RTOL = 0.02
TIM_SPOT_LEVEL_RTOL = 1e-6


def tim_spot_check(q, wins: Sequence[Mapping], forecast, *, rng=None) -> str:
    """``""`` when a secret sample of the copies, re-forecast by ``forecast``
    (the eval host's pinned Timestral, histories only), matches the pod's
    Timestral forecasts ``q`` (per window, ``wins`` order), else why not."""
    n = len(wins)
    if n == 0:
        return ""
    k = min(n, max(TIM_SPOT_MIN, int(math.ceil(TIM_SPOT_FRACTION * n))), TIM_SPOT_MAX)
    r = rng or secrets.SystemRandom()
    idx = sorted(r.sample(range(n), k))
    got = forecast([{k_: v for k_, v in (("history", wins[i]["history"]),
                                         ("h", wins[i].get("h")),
                                         ("window_id", f"spot{j}")) if v is not None}
                    for j, i in enumerate(idx)])
    if len(got) != len(idx):
        # audit 1163 LOW: the eval host's fault, never the pod's
        raise TimCheckUnavailable(f"the eval host returned {len(got)} of {len(idx)} sampled "
                                  "copies")
    for i, a in zip(idx, got, strict=True):
        a, b = np.asarray(a, dtype=np.float64), np.asarray(q[i], dtype=np.float64)
        if a.shape != b.shape or not np.array_equal(np.isfinite(a), np.isfinite(b)):
            return f"copy {i}: shape / finite pattern differs"
        fin = np.isfinite(b)
        if fin.any():
            tol = spot_tolerance(a, wins[i]["history"])
            d = float(np.max(np.abs(a[fin] - b[fin])))
            if not d <= tol:
                return f"copy {i}: max |pod - eval host| {d:.3g} > tolerance {tol:.3g}"
    return ""


def spot_tolerance(host_q, history) -> float:
    """Re-audit N2: :data:`TIM_SPOT_RTOL` x max(the eval host forecast's mean
    10-90 % band, the history's mean absolute one-step change) +
    :data:`TIM_SPOT_LEVEL_RTOL` x its level (``host_q``: ``(..., h, 9)``)."""
    q = np.asarray(host_q, dtype=np.float64)
    band = q[..., -1] - q[..., 0]
    spread = float(np.nanmean(np.abs(band))) if np.isfinite(band).any() else 0.0
    h = np.asarray(history, dtype=np.float64)
    dh = np.abs(np.diff(h, axis=-1))
    naive = float(np.nanmean(dh)) if np.isfinite(dh).any() else 0.0
    fin = q[np.isfinite(q)]
    level = float(np.max(np.abs(fin))) if fin.size else 0.0
    return TIM_SPOT_RTOL * max(spread, naive, 1e-12) + TIM_SPOT_LEVEL_RTOL * level


# ── box: the spilled windows ────────────────────────────────────────────────


class SpilledRecord(Mapping):
    """One window whose ``history`` / ``target`` live in npz files on the box
    disk (read on use, a fresh array each time, never cached); every other
    field stays in memory. ``score_pos`` names it in a pod score table;
    ``forecast_rows`` is its forecast's row count (so a shape check never
    reads the history)."""

    __slots__ = ("_meta", "_hist", "_tgt", "score_pos", "forecast_rows")

    def __init__(self, meta: Mapping, hist, tgt, pos: tuple, rows: int) -> None:
        self._meta = dict(meta)
        self._hist, self._tgt = hist, tgt
        self.score_pos = pos
        self.forecast_rows = int(rows)

    def __getitem__(self, k):
        if k == "history":
            return self._hist()
        if k == "target":
            return self._tgt()
        return self._meta[k]

    def __iter__(self):
        yield from self._meta
        yield "history"
        if self._tgt is not None:
            yield "target"

    def __len__(self) -> int:
        return len(self._meta) + 1 + (self._tgt is not None)

    def __contains__(self, k) -> bool:
        return k == "history" or (k == "target" and self._tgt is not None) or k in self._meta

    def __repr__(self) -> str:
        return f"SpilledRecord({self._meta.get('window_id')!r}, pos={self.score_pos})"


class _Member:
    """One member of a stored npz, read when called."""

    __slots__ = ("_store", "_name")

    def __init__(self, store: _Store, name: str) -> None:
        self._store, self._name = store, name

    def __call__(self):
        return self._store.read(self._name)


class _Store:
    """One npz on the box disk, opened once, read one member at a time (the
    retro's pods verify their tables from several threads)."""

    def __init__(self, path: Path) -> None:
        import threading

        self.path = Path(path)
        self._z = None
        self._lock = threading.Lock()

    def read(self, name: str):
        with self._lock:
            if self._z is None:
                self._z = np.load(self.path, allow_pickle=False)
            return np.array(self._z[name])


def write_targets(path: Path, windows: Sequence[Mapping], *, prefix: str = "t") -> None:
    """Every window's target, one array at a time (``t<i>``)."""
    from .service import savez_streamed

    savez_streamed(Path(path), ((f"{prefix}{i}", np.asarray(w["target"]))
                                for i, w in enumerate(windows)))


def spill(windows: Sequence[Mapping], *, hist_npz: Path, tgt_npz: Path, set_name: str,
          hist_prefix: str = "h") -> list[SpilledRecord]:
    """The windows as :class:`SpilledRecord` over ``hist_npz`` (``h<i>``: the
    request's own histories, written from these windows) and ``tgt_npz``
    (written here). Position ``i`` of ``windows`` is ``(set_name, i)``."""
    from ..eval.lane_d_scorer import forecast_rows

    write_targets(tgt_npz, windows)
    hs, ts = _Store(hist_npz), _Store(tgt_npz)
    out = []
    for i, w in enumerate(windows):
        meta = {k: w[k] for k in w if k not in ("history", "target")}
        rows = getattr(w, "forecast_rows", None)
        if rows is None:
            rows = forecast_rows([w["history"]])[0]
        out.append(SpilledRecord(meta, _Member(hs, f"{hist_prefix}{i}"), _Member(ts, f"t{i}"),
                                 (str(set_name), i), int(rows)))
    return out


# ── box: the score request and the table ────────────────────────────────────


def score_set(name: str, *, hist: str, targets: str, forecasts: str, windows, horizons,
              models: Sequence[Mapping], scaled: Sequence[bool]) -> dict:
    """One set of a score request: ``hist`` (relative to the pod's ``req/``),
    ``targets`` (``score/``), ``forecasts`` (``out/``); ``models``:
    ``[{"key", "idx"?}]`` (``idx`` = the positions a subset key holds, in
    order, e.g. the Timestral forecasts of the copies)."""
    return {"name": str(name), "hist": str(hist), "targets": str(targets),
            "forecasts": str(forecasts), "n": len(windows),
            "horizons": [int(h) for h in horizons],
            "sp": [int(w["seasonal_period"]) for w in windows],
            "scaled": [bool(s) for s in scaled],
            "models": [{"key": str(m["key"]), **({"idx": [int(i) for i in m["idx"]]}
                                                  if m.get("idx") is not None else {})}
                       for m in models]}


def write_request(score_dir: Path, *, key: str, sets: Sequence[Mapping]) -> None:
    Path(score_dir).mkdir(parents=True, exist_ok=True)
    (Path(score_dir) / "request.json").write_text(json.dumps(
        {"schema": SCHEMA, "job_key": str(key), "sets": list(sets)}, sort_keys=True),
        encoding="utf-8")


class PodScores:
    """A verified table: ``(set, position, scaled, forecast digest) -> (code,
    crps, mase)``."""

    def __init__(self) -> None:
        self._at: dict[bytes, int] = {}
        self._code: list[int] = []
        self._c: list[float] = []
        self._m: list[float] = []
        self.entries: list[tuple] = []       # (set, model, local j, pos, scaled, digest)
        self.used = 0

    @staticmethod
    def _key(set_name: str, pos: int, scaled: bool, d: bytes) -> bytes:
        return f"{set_name}\0{int(pos)}\0{int(bool(scaled))}\0".encode() + bytes(d)

    def add(self, set_name, model, j, pos, scaled, d, code, c, m) -> None:
        self._at[self._key(set_name, pos, scaled, d)] = len(self._code)
        self._code.append(int(code))
        self._c.append(float(c))
        self._m.append(float(m))
        self.entries.append((str(set_name), str(model), int(j), int(pos), bool(scaled),
                             bytes(d)))

    def merge(self, other: PodScores) -> None:
        for (s, mo, j, pos, sc, d), code, c, m in zip(other.entries, other._code, other._c,
                                                     other._m, strict=True):
            self.add(s, mo, j, pos, sc, d, code, c, m)

    def __len__(self) -> int:
        return len(self._code)

    def lookup(self, w, scaled: bool, q):
        """``(crps, mase)`` for this window's forecast ``q``, ``ValueError``
        when the pod found it unscorable, None = not in the table."""
        pos = getattr(w, "score_pos", None)
        if pos is None:
            return None
        i = self._at.get(self._key(pos[0], pos[1], scaled, digest(q)))
        if i is None:
            return None
        self.used += 1
        if self._code[i] == UNSCORABLE:
            raise ValueError("unscorable (pod score)")
        return self._c[i], self._m[i]

    def value(self, i: int) -> tuple[int, float, float]:
        return self._code[i], self._c[i], self._m[i]


def load(path: Path, request: Mapping) -> PodScores:
    """The pod's ``scores.npz`` for ``request`` (shapes checked; ``ValueError``
    when it does not fit)."""
    t = PodScores()
    with np.load(path, allow_pickle=False) as z:
        for s in request["sets"]:
            for mo in s["models"]:
                base = f"{s['name']}|{mo['key']}|"
                if base + "d" not in z.files:
                    continue
                idx = mo.get("idx")
                pos = list(range(int(s["n"]))) if idx is None else [int(i) for i in idx]
                d = np.asarray(z[base + "d"])
                code, c, m = (np.asarray(z[base + k]) for k in ("e", "c", "m"))
                if d.shape != (len(pos), 16) or any(a.shape != (len(pos),)
                                                     for a in (code, c, m)):
                    raise ValueError(f"scores.npz: {base} does not match the request")
                sc = s["scaled"]
                for j, p in enumerate(pos):
                    if int(code[j]) not in (OK, UNSCORABLE):
                        raise ValueError(f"scores.npz: {base} bad code")
                    t.add(s["name"], mo["key"], j, p, bool(sc[p]), d[j].tobytes(),
                          int(code[j]), float(c[j]), float(m[j]))
    return t


def _close(a: float, b: float) -> bool:
    """Bit-equal (audit M2); two NaNs are equal (an unscorable entry)."""
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return float(a) == float(b)


def verify(table: PodScores, *, windows: Mapping[str, Sequence[Mapping]],
           forecasts: Mapping[tuple, Sequence], rng=None) -> str:
    """``""`` when a secret uniform sample of the table re-scores on the box
    to the same numbers from the box's OWN forecasts (``forecasts[(set,
    model)]``: per-window arrays in that key's order, e.g. :class:`.stats.
    LazyRows`; ``windows[set]``: the set's windows by position), else why
    not. An entry whose forecast the box does not hold is a mismatch."""
    n = len(table)
    if n == 0:
        return "empty table"
    k = min(n, max(SCORE_CHECK_MIN, int(math.ceil(SCORE_CHECK_FRACTION * n))),
            SCORE_CHECK_MAX)
    r = rng or secrets.SystemRandom()
    for i in sorted(r.sample(range(n), k)):
        s, mo, j, pos, scaled, d = table.entries[i]
        fc = forecasts.get((s, mo))
        if fc is None or j >= len(fc):
            return f"{s}|{mo}: the box holds no such forecast"
        q = fc[j]
        if digest(q) != d:
            return f"{s}|{mo}[{j}]: not the forecast the box pulled"
        w = windows[s][pos]
        code, c, m = table.value(i)
        got = score_one(q, w["target"], w["history"], w["seasonal_period"], scaled=scaled)
        if got[0] != code or not (_close(got[1], c) and _close(got[2], m)):
            # audit 1163 MED-A3: a difference at floating-point rounding scale
            # (another CPU's SIMD path) is not forgery: the table is still not
            # used (bit-equal or nothing), but nobody is quarantined
            tag = "ulp" if got[0] == code and _near(got[1], c) and _near(got[2], m) \
                else "score"
            return f"{tag} {s}|{mo}[{j}]: {(code, c, m)} != box {got}"
    return ""


ULP_RTOL = 1e-9


def _near(a: float, b: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= ULP_RTOL * max(1.0, abs(a), abs(b))


def is_forgery(why: str) -> bool:
    """Audit 1163 MED-A3: a rejected table whose mismatch is beyond rounding
    (or scored forecasts the box never pulled): its pod's host is quarantined."""
    w = str(why)
    if w.startswith("verification: "):
        w = w[len("verification: "):]
    return not w.startswith("ulp ")


def near_threshold(row: Mapping, *, terms, cfg) -> str:
    """Audit M4: why the signed ``row`` is within :data:`NEAR_BAND` of any
    threshold its verdict compared against, or ``""``: the combined LCB vs
    ``gain_margin`` and ``disguise_margin``, the public half's LCB vs
    ``-tau_public``, the live guard, the aug guard's combined LCB."""
    def near(v, t) -> bool:
        try:
            v, t = float(v), float(t)
        except (TypeError, ValueError):
            return False
        return math.isfinite(v) and abs(v - t) <= NEAR_BAND

    lcb = row.get("target_lcb")
    for t in {float(terms.gain_margin), float(getattr(cfg, "disguise_margin", 0.0) or 0.0)}:
        if t and near(lcb, t):
            return f"target_lcb {lcb} near {t}"
    pub = (row.get("public_lcbs") or {}).get("public")
    if near(pub, -float(terms.tau_public)):
        return f"public lcb {pub} near {-float(terms.tau_public)}"
    tau = getattr(cfg, "live_guard_tau", None)
    if tau is not None and float(tau) >= 0.0 and near(row.get("live_lcb"), -float(tau)):
        return f"live lcb {row.get('live_lcb')} near {-float(tau)}"
    if near(row.get("aug_combined_lcb"), float(terms.gain_margin)):
        return f"aug lcb {row.get('aug_combined_lcb')} near {float(terms.gain_margin)}"
    return ""


def near_verdict(v, *, terms, cfg) -> str:
    """Re-audit N6: :func:`near_threshold` of one :class:`.stats.Verdict`
    (each verdict ``judge_both`` combines, the non-binding one too)."""
    return near_threshold({"target_lcb": getattr(v, "target_lcb", None),
                           "public_lcbs": {"public": getattr(v, "public_lcb", None)},
                           "live_lcb": getattr(v, "live_lcb", None)}, terms=terms, cfg=cfg)


def near_steps(out: Mapping, *, margin: float, tau_public: float) -> str:
    """Audit M4 for the retro replay: a judged step whose seed LCB is within
    :data:`NEAR_BAND` of the bar, or whose disguised LCB is within it of
    ``-tau_public``, or ``""``."""
    for st in out.get("steps") or []:
        for r in (st.get("judge") or st).get("seeds") or []:
            for v, t in ((r.get("lcb"), margin),
                         ((r.get("disguised") or {}).get("lcb"), -float(tau_public))):
                try:
                    if math.isfinite(float(v)) and abs(float(v) - float(t)) <= NEAR_BAND:
                        return f"a step's lcb {v} near {t}"
                except (TypeError, ValueError):
                    continue
    return ""


@contextlib.contextmanager
def active(table: PodScores | None):
    """The table the scorers in this context take (re)scores from."""
    tok = _ACTIVE.set(table)
    try:
        yield table
    finally:
        _ACTIVE.reset(tok)


def current() -> PodScores | None:
    return _ACTIVE.get()


# ── pod: the score run (trusted parent, numpy only) ─────────────────────────


def _forecast_shape(hist_shape, h: int) -> tuple[int, ...]:
    rows = int(hist_shape[0]) if len(hist_shape) == 2 and int(hist_shape[0]) > 1 else 1
    return (int(h), 9) if rows == 1 else (rows, int(h), 9)


def _score_chunk(args) -> dict:
    """One chunk of positions ``[lo, hi)`` of one set (a worker process, or
    in-process): ``{key: (key-order j, d, e, c, m)}``."""
    from .stats import LazyRows, unpack

    req, out, score, s, lo, hi = args
    fpath = Path(out) / s["forecasts"]
    with np.load(fpath, allow_pickle=False) as z:
        files = set(z.files)
    res: dict = {}
    with np.load(Path(req) / s["hist"], allow_pickle=False) as hist, \
            np.load(Path(score) / s["targets"], allow_pickle=False) as tgts:
        shape_of: dict = {}

        def shape(p: int) -> tuple:
            if p not in shape_of:
                shape_of[p] = _forecast_shape(np.shape(hist[f"h{p}"]), int(s["horizons"][p]))
            return shape_of[p]

        for mo in s["models"]:
            if mo["key"] not in files:
                continue
            idx = mo.get("idx")
            pos = list(range(int(s["n"]))) if idx is None else [int(i) for i in idx]
            shp = [shape(p) for p in pos]
            q = LazyRows.open(fpath, mo["key"], shp)
            if q is None:
                with np.load(fpath, allow_pickle=False) as z:
                    q = unpack(np.array(z[mo["key"]]), shp)
            if q is None:
                raise ValueError(f"{fpath.name}: {mo['key']} does not hold the request's "
                                 "windows")
            js = [j for j, p in enumerate(pos) if lo <= p < hi]
            res[mo["key"]] = {"q": q, "at": {pos[j]: k for k, j in enumerate(js)}, "js": js,
                              "d": np.zeros((len(js), 16), dtype=np.uint8),
                              "e": np.zeros(len(js), dtype=np.int8),
                              "c": np.full(len(js), np.nan), "m": np.full(len(js), np.nan)}
        for p in range(lo, hi):
            here = [(r, r["at"][p]) for r in res.values() if p in r["at"]]
            if not here:
                continue
            h, t = np.array(hist[f"h{p}"]), np.array(tgts[f"t{p}"])
            sc = bool(s["scaled"][p])
            for r, k in here:
                q = r["q"][r["js"][k]]
                r["d"][k] = np.frombuffer(digest(q), dtype=np.uint8)
                r["e"][k], r["c"][k], r["m"][k] = score_one(q, t, h, s["sp"][p], scaled=sc)
    return {key: (r["js"], r["d"], r["e"], r["c"], r["m"]) for key, r in res.items()}


def score_rows(req: Path, out: Path, score: Path, dest: Path, *, workers: int | None = None,
               chunk: int = 512) -> dict:
    """The pod's ``score`` step: every set's every model forecast scored per
    window (``score_window``), written to ``dest/scores.npz`` (per set and
    model: ``d`` digests, ``e`` codes, ``c`` crps, ``m`` mase in the key's
    order). Returns ``{"ok", "entries"}``."""
    import os

    spec = json.loads((Path(score) / "request.json").read_text(encoding="utf-8"))
    if spec.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} request")
    jobs = []
    for s in spec["sets"]:
        n = int(s["n"])
        if len(s["horizons"]) != n or len(s["sp"]) != n or len(s["scaled"]) != n:
            raise ValueError(f"set {s['name']}: one horizon, period and flag per window")
        jobs += [(str(req), str(out), str(score), s, lo, min(n, lo + chunk))
                 for lo in range(0, n, chunk)]
    w = int(workers if workers is not None else max(1, (os.cpu_count() or 2) - 1))
    if w > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=min(w, len(jobs))) as ex:
            parts = list(ex.map(_score_chunk, jobs))
    else:
        parts = [_score_chunk(j) for j in jobs]
    merged: dict = {}
    for (_r, _o, _s, s, _lo, _hi), part in zip(jobs, parts, strict=True):
        for key, (js, d, e, c, m) in part.items():
            got = merged.setdefault((s["name"], key), {})
            for k, j in enumerate(js):
                got[j] = (d[k], e[k], c[k], m[k])
    from .service import savez_streamed

    def items() -> Iterable:
        for (name, key), got in sorted(merged.items()):
            js = sorted(got)
            if js != list(range(len(js))):
                raise ValueError(f"{name}|{key}: positions missing")
            base = f"{name}|{key}|"
            yield base + "d", np.stack([got[j][0] for j in js]) if js else \
                np.zeros((0, 16), np.uint8)
            yield base + "e", np.asarray([got[j][1] for j in js], dtype=np.int8)
            yield base + "c", np.asarray([got[j][2] for j in js], dtype=np.float64)
            yield base + "m", np.asarray([got[j][3] for j in js], dtype=np.float64)

    Path(dest).mkdir(parents=True, exist_ok=True)
    tmp = Path(dest) / "scores.npz.tmp"
    savez_streamed(tmp, items())
    tmp.replace(Path(dest) / "scores.npz")
    return {"ok": True, "entries": int(sum(len(g) for g in merged.values()))}


__all__ = ["MemShort", "PullGate", "is_forgery", "mem_available_bytes", "mem_guard", "near_verdict", "DiskReservation", "DiskShort", "TimCheckUnavailable", "check_free",
           "spot_tolerance", "NEAR_BAND", "PodScores", "SCHEMA", "reply_bytes",
           "tim_spot_check", "near_steps", "near_threshold", "SpilledRecord", "active", "current", "digest", "load",
           "score_one", "score_rows", "score_set", "spill", "verify", "write_request",
           "write_targets"]
