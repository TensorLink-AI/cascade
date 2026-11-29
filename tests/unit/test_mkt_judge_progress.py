"""A long lane C judge call is visible and is not cut off while it works.

2026-11-29: one entry's judge_rows needs about three hours on a 24 GB card.
It ran with nothing in the validator log, was cut at JUDGE_CALL_TIMEOUT_S,
and every retry started the round over. The worker now reports progress on
stderr; the session copies it into the log and lets a judge call live while
it comes (bounded). Every 64-row batch also failed once before running as
32 + 32: the model wrapper remembers what did not fit.

Fakes only: no pod, ssh, torch or chain."""

from __future__ import annotations

import contextlib
import io
import logging
import os
import tempfile
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from cascade.trainer.remote import RemoteHost
from cascade.validator import mkt_offload as M
from cascade.validator import mkt_worker as W

# ── the worker's progress line ───────────────────────────────────────────────


def test_progress_lines_are_rate_limited_and_say_how_far_the_call_is():
    now = [100.0]
    out = io.StringIO()
    p = W._Progress(clock=lambda: now[0], out=out)
    p.begin("judge_rows round 7 5Cu2sxnd mkt:returns/judge")
    p.plan(windows=1000, forecasts=3000)             # said at once: the size of the job
    now[0] += 10.0
    p.rows(64, 8192)                                 # 10 s after a line: nothing printed
    assert len(out.getvalue().splitlines()) == 1
    now[0] += W.PROGRESS_EVERY_S
    p.split(known=False)
    p.split(known=True)
    p.rows(32, 8192)
    lines = out.getvalue().splitlines()
    assert len(lines) == 2 and all(x.startswith(W.PROGRESS_PREFIX) for x in lines)
    assert "0/3000 window forecasts" in lines[0] and "over 1000 windows" in lines[0]
    assert "96/3000 window forecasts (3.2%)" in lines[1]
    assert "left at this rate" in lines[1] and "T=8192" in lines[1]
    assert "1 after a failed forward, 1 up front" in lines[1]
    p.end()
    assert out.getvalue().splitlines()[-1].count(", done") == 1
    p.rows(64, 8192)                                 # no call running: counted, never printed
    assert len(out.getvalue().splitlines()) == 3


def test_a_call_that_forecast_nothing_prints_nothing():
    out = io.StringIO()
    p = W._Progress(out=out)
    p.begin("judge_holder round 7")
    p.end()
    assert out.getvalue() == ""


# ── the batch size that did not fit is remembered ────────────────────────────

class OutOfMemoryError(RuntimeError):
    """Named as torch's: the worker recognises a GPU OOM by type name."""


class _Gpu:
    """Holds at most ``cells`` context cells (rows x T) a forward; each row's
    forecast depends on that row's inputs only."""

    quantile_levels = (0.1, 0.5, 0.9)

    def __init__(self, cells: int):
        self.cells, self.calls = cells, []

    def forecast_batch(self, contexts, horizon, *, past_covariates=None, future_covariates=None):
        self.calls.append(len(contexts))
        if contexts.shape[0] * contexts.shape[1] > self.cells:
            raise OutOfMemoryError("CUDA out of memory. Tried to allocate 13.60 GiB.")
        base = np.nansum(contexts, axis=1)
        if past_covariates is not None:
            base = base + np.nansum(past_covariates, axis=(1, 2))
        return base[:, None, None] * np.ones((1, int(horizon), 3)) * np.array([0.9, 1.0, 1.1])


def _ctx(n, T, seed=0):
    return np.random.default_rng(seed).normal(size=(n, T))


def test_a_batch_size_that_failed_is_split_up_front_the_next_time():
    gpu = _Gpu(cells=4 * 10)                         # 4 rows of T=10 fit, 8 do not
    fc = W.PodForecaster(gpu)
    a, b = _ctx(8, 10, 1), _ctx(8, 10, 2)
    want_a = W.PodForecaster(_Gpu(10**9)).forecast_batch(a, 3)
    want_b = W.PodForecaster(_Gpu(10**9)).forecast_batch(b, 3)
    np.testing.assert_array_equal(fc.forecast_batch(a, 3), want_a)
    assert gpu.calls == [8, 4, 4]                    # one failed forward, then the halves
    gpu.calls.clear()
    np.testing.assert_array_equal(fc.forecast_batch(b, 3), want_b)
    assert gpu.calls == [4, 4]                       # the SAME halves, no doomed forward
    gpu.calls.clear()
    fc.forecast_batch(_ctx(9, 12, 3), 3)             # larger in rows and width: also known
    assert gpu.calls[0] != 9 and max(gpu.calls) <= 4


def test_only_a_batch_at_least_as_large_is_presumed_too_big():
    gpu = _Gpu(cells=4 * 10)
    fc = W.PodForecaster(gpu)
    fc.forecast_batch(_ctx(8, 10), 3)
    gpu.calls.clear()
    fc.forecast_batch(_ctx(8, 5), 3)                 # narrower: it fits, and is tried whole
    assert gpu.calls == [8]
    gpu.calls.clear()
    fc.forecast_batch(_ctx(6, 10), 3)                # fewer rows: tried, fails, remembered
    assert gpu.calls == [6, 3, 3]
    gpu.calls.clear()
    fc.forecast_batch(_ctx(8, 10), 3, past_covariates=np.zeros((8, 2, 10)))
    assert gpu.calls[0] == 8                         # another input shape: its own memory
    gpu.calls.clear()
    fc.forecast_batch(_ctx(8, 10), 4)                # another horizon: its own memory
    assert gpu.calls[0] == 8


def test_the_memory_is_per_model_wrapper_and_one_row_still_fails_loudly():
    gpu = _Gpu(cells=4 * 10)
    W.PodForecaster(gpu).forecast_batch(_ctx(8, 10), 3)
    gpu.calls.clear()
    W.PodForecaster(gpu).forecast_batch(_ctx(8, 10), 3)   # a new wrapper knows nothing
    assert gpu.calls == [8, 4, 4]
    none = _Gpu(cells=0)
    fc = W.PodForecaster(none)
    for _ in range(2):                               # remembered or not: never a loop
        with pytest.raises(M.MktOffloadError, match="OutOfMemoryError"):
            fc.forecast_batch(_ctx(4, 10), 3)
    assert none.calls == [4, 2, 1, 1]


def test_splits_and_forecasts_reach_the_progress_count(monkeypatch):
    out = io.StringIO()
    p = W._Progress(out=out)
    monkeypatch.setattr(W, "PROGRESS", p)
    p.begin("judge_rows round 7")
    fc = W.PodForecaster(_Gpu(cells=4 * 10))
    fc.forecast_batch(_ctx(8, 10), 3)
    fc.forecast_batch(_ctx(8, 10), 3)
    assert (p.done, p.tried_split, p.known_split) == (16, 1, 1)


# ── the session: relay, and a deadline that moves with progress ──────────────

class _Proc:
    """A worker stand-in: reads one request, then runs ``script(proc)``."""

    def __init__(self, sess, script):
        a_r, a_w = os.pipe()
        b_r, b_w = os.pipe()
        self.stdin, self.stdout = os.fdopen(a_w, "wb"), os.fdopen(b_r, "rb")
        self._in, self._out = os.fdopen(a_r, "rb"), os.fdopen(b_w, "wb")
        self.sess, self.stop = sess, threading.Event()
        self.t = threading.Thread(target=self._run, args=(script,), daemon=True)
        self.t.start()

    def say(self, text: str) -> None:                # the worker's stderr
        os.write(self.sess._err.fileno(), text.encode())

    def reply(self) -> None:
        self._out.write(W.encode_frame({"ok": True}))
        self._out.flush()

    def _run(self, script):
        (n,) = W._LEN.unpack(self._in.read(W._LEN.size))
        self._in.read(n)
        with contextlib.suppress(OSError, ValueError):
            script(self)

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.stop.set()


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setattr(M, "STDERR_RELAY_EVERY_S", 0.05)
    made = []

    def make(script):
        s = M.MktSession(RemoteHost(name="pod", host="h"), ship_code=False)
        s._err = tempfile.TemporaryFile()  # noqa: SIM115 — closed by the fixture
        s.proc = _Proc(s, script)
        made.append(s)
        return s

    yield make
    for s in made:
        s.proc.stop.set()
        s._err.close()


def _progress_for(seconds, *, then_reply):
    def script(p):
        end = time.monotonic() + seconds
        k = 0
        while time.monotonic() < end and not p.stop.is_set():
            k += 1
            p.say(f"{W.PROGRESS_PREFIX}judge_rows round 7: {k}/100 window forecasts\n")
            time.sleep(0.1)
        if then_reply:
            p.reply()
    return script


def test_a_silent_worker_times_out_as_before(session):
    s = session(lambda p: (p.stop.wait(3.0), None)[1])
    t0 = time.monotonic()
    with pytest.raises(M.MktOffloadError, match="worker reply timed out.*no progress"):
        s.call({"op": "judge_rows"}, timeout_s=0.3, progress_extends_s=5.0, max_s=30.0)
    assert time.monotonic() - t0 < 2.0


def test_a_worker_that_reports_progress_is_not_cut_off(session, caplog):
    s = session(_progress_for(1.2, then_reply=True))
    with caplog.at_level(logging.INFO, logger="cascade.validator.mkt_offload"):
        t0 = time.monotonic()
        reply, _ = s.call({"op": "judge_rows"}, timeout_s=0.3, progress_extends_s=1.0,
                          max_s=30.0)
    assert reply["ok"] and time.monotonic() - t0 >= 1.0      # well past the first 0.3 s
    said = [r.getMessage() for r in caplog.records]
    assert any("pod: judge_rows round 7: 1/100 window forecasts" in m for m in said)
    assert sum("window forecasts" in m for m in said) >= 5   # the log follows the call


def test_progress_stops_and_the_call_ends_one_grace_later(session):
    s = session(_progress_for(0.5, then_reply=False))
    t0 = time.monotonic()
    with pytest.raises(M.MktOffloadError, match="last progress line"):
        s.call({"op": "judge_rows"}, timeout_s=0.2, progress_extends_s=0.4, max_s=30.0)
    assert 0.6 <= time.monotonic() - t0 < 3.0


def test_progress_never_carries_a_call_past_its_maximum(session):
    s = session(_progress_for(30.0, then_reply=False))
    t0 = time.monotonic()
    with pytest.raises(M.MktOffloadError, match="worker reply timed out"):
        s.call({"op": "judge_rows"}, timeout_s=0.2, progress_extends_s=5.0, max_s=1.0)
    assert 0.9 <= time.monotonic() - t0 < 3.0


def test_a_call_that_did_not_ask_keeps_its_fixed_timeout(session):
    s = session(_progress_for(30.0, then_reply=False))
    t0 = time.monotonic()
    with pytest.raises(M.MktOffloadError, match="worker reply timed out"):
        s.call({"op": "forecast"}, timeout_s=0.3)            # progress lines change nothing
    assert time.monotonic() - t0 < 2.0


def test_other_worker_lines_are_copied_capped_and_the_tail_is_kept(session, caplog, monkeypatch):
    monkeypatch.setattr(M, "STDERR_RELAY_LINES_MAX", 3)

    def script(p):
        for k in range(6):
            p.say(f"mkt worker: pod: 64-row batch (T=8192) ran out of GPU memory #{k}\n")
        p.say("half a li")                           # unfinished: not logged yet
        time.sleep(0.3)
        p.reply()

    s = session(script)
    with caplog.at_level(logging.INFO, logger="cascade.validator.mkt_offload"):
        s.call({"op": "judge_rows"}, timeout_s=5.0)
    said = [r.getMessage() for r in caplog.records]
    assert sum("ran out of GPU memory" in m for m in said) == 3
    assert sum("more lines in this call are not copied" in m for m in said) == 1
    assert not any("half a li" in m for m in said)
    fd = s._err.fileno()
    at = os.lseek(fd, 0, os.SEEK_CUR)
    assert s._stderr_tail().endswith("half a li")    # the error tail still has everything
    assert os.lseek(fd, 0, os.SEEK_CUR) == at        # the worker's write position untouched


def test_the_judge_asks_for_the_progress_deadline():
    calls = []
    sess = SimpleNamespace(host=SimpleNamespace(name="fake-mkt-0"),
                           call=lambda header, arrays=None, **kw: (calls.append(kw), ({}, {}))[1])
    j = M.PodJudge(sess, SimpleNamespace(model="base"), load_ft=None)
    j.snapshot, j.round_id = "snap-x", "7"
    j._call({"op": "judge_rows"})
    (kw,) = calls
    assert kw["timeout_s"] == M.JUDGE_CALL_TIMEOUT_S         # a silent pod: unchanged
    assert kw["progress_extends_s"] == M.JUDGE_PROGRESS_GRACE_S > 10 * W.PROGRESS_EVERY_S
    assert kw["max_s"] == M.JUDGE_CALL_MAX_S > M.JUDGE_CALL_TIMEOUT_S
