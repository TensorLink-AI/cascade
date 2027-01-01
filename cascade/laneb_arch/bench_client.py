"""The ``forecast_wrapper.py`` the benchmark sidecar loads for a lane B entry
(copied into a synthetic checkpoint dir by :mod:`.bench_entry`; TRUSTED code
of this release, never the entry's).

The sidecar (``benchmarks/cascade_benchmark/predictor.py``) imports
``forecast_wrapper.Wrapper(checkpoint_dir, device)`` from a checkpoint dir and
reads its quantile head. This Wrapper holds no model: it forwards every batch
over a unix socket to :class:`.bench_entry.ForecastServer`, the trusted
judge-venv process that owns the entry's SANDBOXED session (miner code only
ever runs inside the lane B sandbox). It advertises:

* ``quantile_levels`` = the 9 benchmark levels (0.1 .. 0.9), so the sidecar's
  exact-match pick is the identity;
* ``handles_missing = True``: the suites hand it the RAW history (NaN, short
  series); the sandbox applies the ``observed_mask/3`` fill + mask
  (:mod:`.bench_mask`);
* ``forecast_quantiles_joint``: multivariate series are forecast jointly, as
  ``observed_mask/3`` does for the lane D king.

Stdlib + numpy only (the sidecar's environment has no ``cascade``); the frame
codec is :mod:`.sandbox_child`'s, loaded by path from the file named in
``laneb_bench.json``.
"""

from __future__ import annotations

import importlib.util
import json
import socket
import sys
from pathlib import Path

import numpy as np

CONF_FILE = "laneb_bench.json"
LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _codec(path: str):
    name = "cascade_laneb_bench_codec"
    have = sys.modules.get(name)
    if have is not None:
        return have
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"lane B bench: no frame codec at {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class EntryForecastError(RuntimeError):
    """The entry's sandboxed forecast of one batch failed (the sidecar drops
    that dataset / config and records it as skipped)."""


class Wrapper:
    handles_missing = True
    quantile_levels = list(LEVELS)

    def __init__(self, checkpoint_dir, device: str = "cpu") -> None:
        conf = json.loads((Path(checkpoint_dir) / CONF_FILE).read_text(encoding="utf-8"))
        self._c = _codec(str(conf["codec"]))
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.connect(str(conf["socket"]))
        self._f = self._sock.makefile("rwb")
        self.device = device

    def _call(self, windows, horizon: int) -> np.ndarray:
        arrays = {f"h{i}": np.asarray(w, dtype=np.float64) for i, w in enumerate(windows)}
        self._f.write(self._c.encode_frame({"op": "forecast", "n": len(arrays),
                                            "horizon": int(horizon)}, arrays))
        self._f.flush()
        header, out = self._c.decode_frame(self._c._reader(self._f))
        if not header.get("ok"):
            raise EntryForecastError(f"{header.get('code')}: {header.get('detail') or ''}")
        q = out.get("q")
        if q is None:
            raise EntryForecastError("no forecast array")
        return np.asarray(q, dtype=np.float64)

    def forecast_quantiles_batch(self, histories, horizon):
        hs = [np.asarray(h, dtype=np.float64).reshape(-1) for h in histories]
        q = self._call(hs, horizon)
        want = (len(hs), int(horizon), len(LEVELS))
        if q.shape != want:
            raise EntryForecastError(f"forecast shape {q.shape}, expected {want}")
        return q

    def forecast_quantiles(self, history, horizon):
        return self.forecast_quantiles_batch([history], horizon)

    def forecast_quantiles_joint(self, windows, horizon):
        ws = [np.asarray(w, dtype=np.float64) for w in windows]
        if not ws:
            return np.empty((0, 0, int(horizon), len(LEVELS)), dtype=np.float64)
        c = int(ws[0].shape[0]) if ws[0].ndim == 2 else -1
        if c < 1 or any(w.ndim != 2 or int(w.shape[0]) != c for w in ws):
            raise ValueError("forecast_quantiles_joint takes (C, L) windows of one C")
        q = self._call(ws, horizon)
        want = (len(ws), c, int(horizon), len(LEVELS))
        if q.shape != want:
            raise EntryForecastError(f"forecast shape {q.shape}, expected {want}")
        return q

    def close(self) -> None:
        try:
            self._f.close()
        finally:
            self._sock.close()
