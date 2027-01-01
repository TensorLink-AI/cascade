"""Batch read-ahead for the training loop (torch-free).

The pyramid step is short enough on a fast GPU that building the next batch
on the training thread (corpus read, crop, stack) left the device idle for a
large share of every step. :class:`BatchPrefetcher` builds batches on ONE
producer thread while the trainer runs the current step.

Nothing the run records may change, so the read-ahead is bounded:

* **Same order, one reader.** Only the producer thread advances the wrapped
  iterator, in order; the consumer receives batch ``i`` as the ``i``-th item,
  exactly as a plain ``for`` loop would.
* **Same consumed prefix.** The stream's rolling digest (the receipt's
  ``corpus_digest``) covers exactly the series read. The producer never reads
  a batch the loop would not have asked for: ``last(i, batch)`` marks the batch
  after which the loop stops on its own deterministic rules (step count, token
  budget), and ``ahead_ok()`` withholds read-ahead near a wall-clock deadline,
  where the loop's stop depends on timing. A batch the consumer explicitly
  asks for is always read, as the plain loop would read it.
* **Same errors.** An exception raised while producing batch ``i`` is raised
  in the consumer when it asks for batch ``i`` (batches before it are served
  first).

``close()`` stops the producer; a producer blocked inside the wrapped
iterator is a daemon thread and is abandoned after ``timeout`` seconds.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Iterator
from typing import Any

__all__ = ["BatchPrefetcher"]


class BatchPrefetcher:
    """Iterate ``it`` with up to ``depth`` batches read ahead on a thread.

    ``last(i, batch) -> bool`` (optional): True when the loop will stop
    after batch ``i`` without asking for another; no read-ahead past it.
    ``ahead_ok() -> bool`` (optional): False withholds read-ahead (reads only
    on request) — re-polled every ``poll_s`` seconds while waiting.
    ``stall_s`` is the time the consumer spent waiting for a batch.
    """

    def __init__(self, it: Iterable[Any], *, depth: int = 2,
                 last: Callable[[int, Any], bool] | None = None,
                 ahead_ok: Callable[[], bool] | None = None,
                 poll_s: float = 0.5, name: str = "batch-prefetch") -> None:
        if int(depth) < 1:
            raise ValueError("prefetch depth must be >= 1")
        self._it: Iterator[Any] = iter(it)
        self._depth = int(depth)
        self._last = last
        self._ahead_ok = ahead_ok
        self._poll = float(poll_s)
        self._cond = threading.Condition()
        self._items: dict[int, Any] = {}
        self._requested = 0          # the consumer has asked for batches [0, _requested)
        self._end: int | None = None  # index the wrapped iterator ended at
        self._error: tuple[int, BaseException] | None = None
        self._capped = False
        self._stop = False
        self.stall_s = 0.0
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    # ── producer ──────────────────────────────────────────────────────────
    def _may_read(self, i: int) -> bool:
        if i < self._requested:
            return True                       # asked for: the plain loop reads it
        if self._capped or i >= self._requested + self._depth:
            return False
        try:
            return self._ahead_ok is None or bool(self._ahead_ok())
        except Exception:  # noqa: BLE001 - a broken policy only disables read-ahead
            return False

    def _run(self) -> None:
        i = 0
        while True:
            with self._cond:
                while not self._stop and not self._may_read(i):
                    self._cond.wait(self._poll)
                if self._stop:
                    return
            try:
                item = next(self._it)
            except StopIteration:
                with self._cond:
                    self._end = i
                    self._cond.notify_all()
                return
            except BaseException as e:  # noqa: BLE001 - re-raised in the consumer
                with self._cond:
                    self._error = (i, e)
                    self._cond.notify_all()
                return
            capped = False
            if self._last is not None:
                try:
                    capped = bool(self._last(i, item))
                except BaseException as e:  # noqa: BLE001 - surfaces at the next request
                    with self._cond:
                        self._items[i] = item
                        self._error = (i + 1, e)
                        self._cond.notify_all()
                    return
            with self._cond:
                self._items[i] = item
                self._capped = self._capped or capped
                self._cond.notify_all()
            i += 1

    # ── consumer ──────────────────────────────────────────────────────────
    def __iter__(self) -> BatchPrefetcher:
        return self

    def __next__(self) -> Any:
        with self._cond:
            idx = self._requested
            self._requested += 1
            self._cond.notify_all()
            t0 = time.perf_counter()
            while True:
                if idx in self._items:
                    self.stall_s += time.perf_counter() - t0
                    return self._items.pop(idx)
                if self._error is not None and idx >= self._error[0]:
                    raise self._error[1]
                if self._end is not None and idx >= self._end:
                    raise StopIteration
                if self._stop:
                    raise StopIteration
                self._cond.wait()

    def close(self, timeout: float = 30.0) -> None:
        """Stop reading ahead and wait up to ``timeout`` s for the producer."""
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._thread is not threading.current_thread():
            self._thread.join(timeout)

    def __enter__(self) -> BatchPrefetcher:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
