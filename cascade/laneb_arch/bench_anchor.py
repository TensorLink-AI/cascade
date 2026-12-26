"""Forecast-origin index of the GIFT-Eval test windows, for an OPT-IN bench
diagnostic (owner 2026-12-26): ``calendar/1`` from GIFT-Eval's own metadata
(each item's ``start`` + ``freq``) instead of the judge's public-half rule
(all zeros). Never used by the judge; the default bench stays the judge's rule.

The bench server receives histories only (the sidecar's wrapper interface).
This index maps a history to the timestamp of its first TARGET step (the
cut, ``start + len(history)`` periods) and the step implied by ``freq``.
Only the history and the item's start / freq are read; target values never
enter the key or the value. A history seen with two different origins is
marked ambiguous (``0, 0``: unknown, the calendar is then zero).

Standalone on purpose: it runs in the sidecar's own venv (``uv run
--project benchmarks python -P bench_anchor.py``), where ``gift_eval`` is
installed and ``cascade`` is not. numpy + stdlib at import.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Iterable

import numpy as np

KEY_TAIL = 2048            # points of the history tail in the key (+ its length)


def history_key(history) -> str:
    """The lookup key of one 1-D history: its length and the sha1 of its last
    :data:`KEY_TAIL` points (float64, NaN canonical)."""
    a = np.asarray(history, dtype=np.float64).reshape(-1)
    tail = a[-KEY_TAIL:].copy()
    tail[np.isnan(tail)] = np.nan
    return f"{a.size}:{hashlib.sha1(tail.tobytes()).hexdigest()}"


def window_key(window) -> str:
    """A ``(C, L)`` window's key is its first row's (every row of one item
    shares the origin)."""
    a = np.asarray(window, dtype=np.float64)
    return history_key(a[0] if a.ndim == 2 else a)


def build_index(instances: Iterable[tuple[int, int, np.ndarray]]) -> dict[str, list[int]]:
    """``{key: [anchor_ts, step_s]}`` from ``(anchor_ts, step_s, history)``
    triples (``history`` 1-D or ``(C, L)``: every row is indexed). Conflicting
    origins for one key -> ``[0, 0]``."""
    out: dict[str, list[int]] = {}
    for anchor, step, hist in instances:
        a = np.asarray(hist, dtype=np.float64)
        rows = a if a.ndim == 2 else a[None]
        val = [int(anchor), int(step)]
        for r in rows:
            k = history_key(r)
            if k in out and out[k] != val:
                out[k] = [0, 0]
            else:
                out.setdefault(k, val)
    return out


def _gift_instances(names_terms, step_of):
    """``(anchor_ts, step_s, history)`` of every GIFT-Eval test window (the
    sidecar's own Dataset build: ``to_univariate=False``)."""
    import pandas as pd
    from gift_eval.data import Dataset

    for name, term in names_terms:
        ds = Dataset(name=name, term=term, to_univariate=False)
        step = step_of(ds.freq)
        for inp, _label in ds.test_data:
            hist = np.asarray(inp["target"], dtype=np.float64)
            cut = inp["start"] + hist.shape[-1]          # the first target period
            ts = pd.Period(cut).to_timestamp()
            yield int(ts.value // 10**9), step, hist


def main(argv=None) -> int:  # pragma: no cover — runs in the sidecar venv on the pod
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="the GIFT-Eval dir (GIFT_EVAL)")
    ap.add_argument("--side-py", required=True, help="cascade/laneb_arch/side.py (step_seconds)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.environ["GIFT_EVAL"] = a.data
    import importlib.util

    spec = importlib.util.spec_from_file_location("laneb_side_steps", a.side_py)
    side = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(side)
    from cascade_benchmark.suites.gifteval import _name_term_pairs

    pairs = list(_name_term_pairs(None))          # the sidecar's own 97 configs
    idx = build_index(_gift_instances(pairs, side.step_seconds))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(idx, f)
    print(json.dumps({"keys": len(idx), "ambiguous": sum(1 for v in idx.values() if v == [0, 0])}))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
