"""W6-S8 fixtures: hand-written band ``pool_d/1`` snapshots whose stored
history is long (or short), under a chosen ``metadata.history_length``. Small
synthetic arrays only: the longest history here is ~132k float32 points
(0.5 MB)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from tests.accept.w_hz.helpers import need, values, write_npz

HORIZON = 64
MINUTE, HOUR = 60, 3600
T0 = 1_790_000_000
REGION = 736                      # a minutely series' longest band (64 / 480 / 736)
SLACK = REGION - HORIZON          # what the earliest cut sits before the newest one
LEGACY, LONG = 16_384, 131_072
BANDS = ("short", "medium", "long")
CONTEXTS = (4096, 8192, 16384, 32768, 65536, 131072)


def series(series_id: str, stored: int, *, source: str | None = None, region: int = REGION,
           start: int = T0, step: int = MINUTE) -> dict:
    """One minutely series: ``stored`` history points, then the fixed target;
    the last ``region`` points of the two are its band target region."""
    ts = [int(start + i * step) for i in range(region)]
    seen = [t + 30 for t in ts]
    full = values(series_id, stored + HORIZON).astype(np.float32)
    rec = {"series_id": series_id, "source": source or series_id, "feed": source or series_id,
           "freq": "min", "seasonal_period": 1, "target_ts": ts[-HORIZON:],
           "first_seen_ts": seen[-HORIZON:], "first_target_ts": ts[-HORIZON],
           "end_ts": ts[-1], "history_len": int(stored), "target_points": int(region),
           "frontier": []}
    return {"rec": rec, "full": full, "clk": np.asarray([ts, seen], dtype=np.int64)}


def truncated(s: dict, history_length: int) -> dict:
    """The same series as a ``history_length`` build stored it: the newest
    ``history_length`` history points (and the same target, region, clocks)."""
    n = min(int(s["rec"]["history_len"]), int(history_length))
    return {"rec": {**s["rec"], "history_len": n}, "full": s["full"][-(n + HORIZON):],
            "clk": s["clk"]}


def write_pool(directory: Path, members: list[dict], *, history_length: int,
               snapshot: str = "s8", as_of: int | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    feeds = {f: {"mirror_lag_hours": 1.0, "forecast_product": False, "embargo_hours": 0.0}
             for f in sorted({s["rec"]["feed"] for s in members})}
    write_npz(directory / "hist.npz", {s["rec"]["series_id"]: s["full"][:-HORIZON]
                                       for s in members})
    write_npz(directory / "tgt.npz", {s["rec"]["series_id"]: s["full"][-HORIZON:]
                                      for s in members})
    write_npz(directory / "clk.npz", {s["rec"]["series_id"]: s["clk"] for s in members})
    meta = {"schema": "pool_d/1", "snapshot": snapshot, "horizon": HORIZON,
            "history_length": int(history_length), "feeds": feeds,
            "series": [dict(s["rec"]) for s in members],
            "as_of_ts": as_of or max(s["rec"]["end_ts"] for s in members) + HOUR,
            "first_seen_roots": [], "embargo_hours_global": 48.0,
            "clocks": {"file": "clk.npz", "sha256": sha(directory / "clk.npz")},
            "horizon_bands": list(BANDS), "max_horizon": 2048}
    (directory / "metadata.json").write_text(json.dumps(meta, sort_keys=True))
    return directory


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot_sha(directory: Path) -> str:
    """The snapshot digest, by the whole-file formula."""
    return hashlib.sha256("".join(sha(Path(directory) / n) for n in
                                  ("metadata.json", "hist.npz", "tgt.npz")).encode()).hexdigest()


def load(directory: Path) -> dict:
    """The validator's band loader, exactly as the settlement calls it."""
    ld = need("cascade.validator.lane_d", "load_pool")
    return ld.load_pool(directory, HORIZON, BANDS, max_horizon=2048, slots=1)


def by_band(pool: dict, series_id: str) -> dict:
    return {w["band"]: w for w in pool["windows"] if w["window_id"].startswith(series_id + ":")}


def build():
    return need("cascade.pool.pool_d_build", "MEMBERSHIP_HISTORY", "_extend_back",
                "long_history_counts", "readiness_doc")
