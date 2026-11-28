"""Lane D public pass, 2026-11-28 (settlement 9608400): the pass died on every
retry and, when it did not die, took 18 minutes to read one draw.

Four defects, one per test group (no pyarrow, no torch: the box runs these):

* the per-series hash copied the whole series (``tobytes``) and held the
  interpreter lock while 16 reader threads queued behind it;
* ``window_pick`` rebuilt ``set(empty)`` for every channel (quadratic, under
  the lock) and ``pick_cut`` rebuilt ``set(used)`` for every slot;
* a native crash on the eval host reached the box as the last 600 characters
  of faulthandler's dump (another thread's idle frames) or as nothing at all.

The allocator crash itself needs pyarrow: tests/accept/w6p.
"""
from __future__ import annotations

import faulthandler
import hashlib
import time

import numpy as np
import pytest


def _legacy_values_sha256(a) -> str:
    """The hash as the shard maps were BUILT with (before this change)."""
    x = np.asarray(a, dtype=np.float64)
    x = x.reshape(1, -1) if x.ndim == 1 else x
    x = np.ascontiguousarray(x)
    nan = np.isnan(x)
    if nan.any():
        x = x.copy()
        x[nan] = np.nan
    h = hashlib.sha256(f"{x.shape[0]}x{x.shape[1]}:".encode())
    h.update(x.astype("<f8", copy=False).tobytes())
    return h.hexdigest()


def _series():
    rng = np.random.default_rng(7)
    payload = np.frombuffer(np.array([0x7FF8000000000123], dtype="<u8").tobytes(), dtype="<f8")[0]
    with_nan = rng.standard_normal((3, 50))
    with_nan[1, 4:9] = payload                              # a NaN with a payload
    with_nan[2, :] = np.nan
    return {
        "1-D float64": rng.standard_normal(257),
        "float32": rng.standard_normal((2, 33)).astype(np.float32),
        "ints": np.arange(24).reshape(4, 6),
        "NaN payloads": with_nan,
        "not contiguous": rng.standard_normal((4, 64))[:, ::2],
        "big-endian": rng.standard_normal((2, 17)).astype(">f8"),
        "read-only": np.frombuffer(rng.standard_normal(40).tobytes(), dtype="<f8"),
        "empty": np.zeros((1, 0)),
    }


@pytest.mark.parametrize("name", sorted(_series()))
def test_the_in_place_hash_is_the_hash_the_shard_maps_carry(name):
    from cascade.eval import lane_d_public_mirror as pm

    a = _series()[name]
    want = _legacy_values_sha256(a)
    assert pm.values_sha256(a) == want
    x = pm.canonical_series(a)
    assert pm._canonical_sha256(x) == want, "the reader's verify step (canonical once, hashed in place)"


def test_the_hash_does_not_copy_the_series(monkeypatch):
    """69M-value rmisc series: a ``tobytes`` copy is 550 MB per read, on 16
    threads, made while holding the interpreter lock."""
    from cascade.eval import lane_d_public_mirror as pm

    class NoCopy(np.ndarray):
        def tobytes(self, *a, **k):                         # noqa: ARG002
            raise AssertionError("the series was copied to hash it")

    x = pm.canonical_series(np.random.default_rng(1).standard_normal((2, 4096))).view(NoCopy)
    assert pm._canonical_sha256(x) == _legacy_values_sha256(np.asarray(x))


def test_window_pick_of_a_wide_series_is_linear_in_its_channels():
    """rmisc has series with tens of thousands of channels; ``set(empty)``
    rebuilt per channel held the lock for minutes (py-spy, eval host)."""
    from cascade.eval import lane_d_channels as ch

    c = 40_000
    h = np.ones((c, 4))
    h[::2] = np.nan                                         # every other channel is empty
    t0 = time.perf_counter()
    pick = ch.window_pick({"history": h, "series_id": "wide", "window_id": "s:wide:0"},
                          "0x" + "ab" * 32, 8)
    took = time.perf_counter() - t0
    assert pick.n_raw == c and len(pick.empty) == c // 2
    assert len(pick.channels) == 8 and all(k % 2 == 1 for k in pick.channels)
    assert pick.channels == ch.pick_channels("0x" + "ab" * 32, "wide", range(1, c, 2), 8)
    assert took < 5.0, f"window_pick took {took:.1f}s on {c} channels (quadratic again?)"


def test_pick_cut_draws_the_same_cut_as_the_slot_by_slot_rule():
    from cascade.validator import lane_d_public as pub

    def reference(seed, ordinal, r, length, horizon, min_history, used):
        L, h, m = int(length), int(horizon), int(min_history)
        k = pub.series_slots(L, h, m)
        o = pub._hint(seed, "offset", ordinal, 0) % (L - m - k * h + 1)
        unused = [m + o + j * h for j in range(k) if m + o + j * h not in set(used)]
        return unused[pub._hint(seed, "slot", ordinal, r) % len(unused)]

    for length, horizon, min_history in ((5000, 64, 256), (777, 8, 32), (130, 64, 64)):
        for ordinal in (0, 3, 91):
            used: list[int] = []
            for r in range(min(6, pub.series_slots(length, horizon, min_history))):
                got = pub.pick_cut("seed", ordinal, r, length, horizon, min_history, True, used)
                assert got == reference("seed", ordinal, r, length, horizon, min_history, used)
                assert got not in used
                used.append(got)


def test_a_fatal_dump_keeps_the_signal_and_the_crashing_threads_frames():
    from cascade.validator.lane_d_inputs import STDERR_TAIL_CHARS, stderr_excerpt

    idle = ('Thread 0x00007f{:02x} (most recent call first):\n  File "threading.py", line 327 in '
            'wait\n  File "queue.py", line 180 in get\n\n')
    dump = ("2026-11-28 22:33:01 INFO lane D public: reading 2 draws\n"
            "Fatal Python error: Segmentation fault\n\n"
            + "".join(idle.format(i) for i in range(8))
            + 'Current thread 0x00007f99 (most recent call first):\n'
              '  File "pyarrow/parquet/core.py", line 483 in read_row_group\n'
              '  File "cascade/eval/lane_d_public_mirror.py", line 533 in read_row_group_series\n\n'
            + "".join(idle.format(i) for i in range(8, 30))
            + "Extension modules: numpy._core._multiarray_umath (total: 1)\n")
    assert "read_row_group" not in dump[-STDERR_TAIL_CHARS:], "the fixture hides it in the tail"
    got = stderr_excerpt(dump.encode())
    assert got.startswith("Fatal Python error: Segmentation fault | Current thread")
    assert "line 483 in read_row_group" in got and "read_row_group_series" in got
    assert got.endswith(dump[-STDERR_TAIL_CHARS:])
    assert len(got) < 2000, "an error message, not the dump"


def test_an_ordinary_failure_still_reports_the_stderr_tail():
    from cascade.validator.lane_d_inputs import STDERR_TAIL_CHARS, stderr_excerpt

    text = "x" * 5000 + "lane D public refused: no index"
    assert stderr_excerpt(text.encode()) == text[-STDERR_TAIL_CHARS:]
    assert stderr_excerpt(None) == "" and stderr_excerpt(b"short") == "short"
    short = "Fatal Python error: Aborted\n\nCurrent thread 0x1 (most recent call first):\n  x\n"
    assert stderr_excerpt(short.encode()) == short, "a dump that fits is kept whole, once"
    no_thread = "Fatal Python error: Bus error\n" + "y" * 3000
    assert stderr_excerpt(no_thread.encode()).startswith("Fatal Python error: Bus error | yyy")


def test_the_eval_host_entry_point_dumps_its_threads_on_a_native_crash(monkeypatch):
    """Without faulthandler a segfault exits 139 with an empty stderr."""
    from cascade.eval import lane_d_forecasts

    calls = []
    monkeypatch.setattr(faulthandler, "enable", lambda **kw: calls.append(kw))
    with pytest.raises(SystemExit):
        lane_d_forecasts.main(["--help"])
    assert len(calls) == 1 and calls[0].get("all_threads") is True


def test_a_stderr_without_a_file_descriptor_does_not_stop_the_entry_point(monkeypatch, capsys):
    """Captured or redirected stderr has no ``fileno``: the dump is lost, the
    call still runs."""
    import io

    from cascade.eval import lane_d_forecasts

    monkeypatch.setattr("sys.stderr", io.StringIO())
    with pytest.raises(SystemExit) as e:
        lane_d_forecasts.main(["--help"])
    assert e.value.code == 0
