"""cascade.trainer.prefetch: read-ahead keeps the loop's order, errors and
consumed prefix (the receipt's corpus digest covers exactly what was read)."""

from __future__ import annotations

import threading
import time

import pytest

from cascade.trainer.prefetch import BatchPrefetcher


class Counting:
    """An iterator that records how many items were read from it."""

    def __init__(self, n, fail_at=None, delay=0.0):
        self.n, self.fail_at, self.delay = n, fail_at, delay
        self.read = 0
        self.lock = threading.Lock()

    def __iter__(self):
        return self

    def __next__(self):
        if self.delay:
            time.sleep(self.delay)
        with self.lock:
            i = self.read
            if i >= self.n:
                raise StopIteration
            if self.fail_at is not None and i == self.fail_at:
                self.read += 1
                raise RuntimeError(f"bad batch {i}")
            self.read += 1
            return i


def _settle(src, want, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end and src.read < want:
        time.sleep(0.005)
    time.sleep(0.05)                   # nothing more should arrive


def test_same_items_in_the_same_order():
    src = Counting(25)
    with BatchPrefetcher(src, depth=3) as pf:
        assert list(pf) == list(range(25))


def test_read_ahead_is_bounded_by_depth():
    src = Counting(100)
    pf = BatchPrefetcher(src, depth=3, poll_s=0.01)
    assert next(pf) == 0
    _settle(src, 4)
    assert src.read == 1 + 3            # the requested batch + depth ahead
    assert next(pf) == 1
    _settle(src, 5)
    assert src.read == 2 + 3
    pf.close()


def test_never_reads_past_the_last_batch():
    # the loop stops on its own after batch 4 (step count / token budget):
    # the consumed prefix must be exactly batches 0..4
    src = Counting(100)
    pf = BatchPrefetcher(src, depth=4, last=lambda i, _b: i == 4, poll_s=0.01)
    got = [next(pf) for _ in range(5)]
    _settle(src, 5)
    assert got == [0, 1, 2, 3, 4]
    assert src.read == 5
    pf.close()
    assert src.read == 5


def test_withheld_read_ahead_reads_only_on_request():
    # near the wall deadline the loop's stop depends on timing: no read-ahead
    src = Counting(100)
    allow = {"ok": False}
    pf = BatchPrefetcher(src, depth=4, ahead_ok=lambda: allow["ok"], poll_s=0.01)
    for want in range(3):
        assert next(pf) == want
        _settle(src, want + 1)
        assert src.read == want + 1
    allow["ok"] = True
    _settle(src, 3 + 4)
    assert src.read == 3 + 4
    pf.close()


def test_an_error_surfaces_at_its_batch_after_the_earlier_ones():
    src = Counting(10, fail_at=3)
    pf = BatchPrefetcher(src, depth=2)
    assert [next(pf) for _ in range(3)] == [0, 1, 2]
    with pytest.raises(RuntimeError, match="bad batch 3"):
        next(pf)
    pf.close()


def test_exhaustion_is_stop_iteration():
    pf = BatchPrefetcher(Counting(2), depth=5)
    assert list(pf) == [0, 1]
    with pytest.raises(StopIteration):
        next(pf)


def test_close_stops_a_waiting_producer():
    src = Counting(1000)
    pf = BatchPrefetcher(src, depth=2, poll_s=0.01)
    next(pf)
    _settle(src, 3)
    pf.close(timeout=2)
    assert not pf._thread.is_alive()
    read = src.read
    time.sleep(0.05)
    assert src.read == read


def test_consumer_stall_is_measured():
    pf = BatchPrefetcher(Counting(3, delay=0.05), depth=1)
    list(pf)
    assert pf.stall_s > 0.0


def test_depth_must_be_positive():
    with pytest.raises(ValueError):
        BatchPrefetcher(iter(()), depth=0)
