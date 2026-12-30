"""Lane B's REFERENCE forecasts on the disguised copies (owner 2026-12-29
~13:00 UTC, the duel rule: one statistic in both lanes, the difference in
Timestral units, :func:`cascade.shared.disguise.timestral_x`). Runs on the
lane D eval host, which holds the pinned mistralai/Timestral-209M snapshot
(:mod:`cascade.shared.retest_reference`, the honest panel runner of #1153);
lane B's judge image had no Timestral runner. Owner 2026-12-30: the judge
pod runs this module itself (``--snapshot``, :func:`.pod_job.compute_timestral`),
so lane B judging no longer queues on the eval host's shared lock.

The box streams the copies' HISTORIES only (never a target, never a
transform name: hidden copies are opaque arrays) as an npz (``h<i>`` per
window, ``meta`` = JSON bytes ``{"schema", "horizons", "reference"}``) to
the host's stdin; the host forecasts each window at its own horizon (the
reference's context, its weights' sha256 checked before load) and writes ONE
flat ``ref_q`` array in window order (:func:`.stats.pack`, ``(sum C_i h_i,
9)``), which the box reads per window (:class:`.stats.LazyRows`) and scores
with lane B's own scorer, so the reference is scored exactly as the entry
and its bar are.

``python -P -m cascade.laneb_arch.host_reference --in REQ.npz --out OUT.npz``
prints one JSON line ``{"ok", "windows", "seconds"}``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

SCHEMA = "laneb-arch-reference/1"


def request_items(windows: Sequence[Mapping], horizons: Sequence[int], reference: str):
    """The request npz's members, one array at a time (box side)."""
    meta = {"schema": SCHEMA, "horizons": [int(h) for h in horizons],
            "reference": str(reference)}
    yield "meta", np.frombuffer(json.dumps(meta, sort_keys=True).encode(), dtype=np.uint8)
    for i, w in enumerate(windows):
        yield f"h{i}", np.asarray(w["history"], dtype=np.float64)


def forecast_file(inp: Path, out: Path, *, device: str,
                  forecast: Callable | None = None, snapshot: str | None = None) -> dict:
    """Forecast every window of the request ``inp`` with the pinned reference
    and write ``out`` (module docstring). ``forecast`` (tests):
    ``forecast(rows, horizon) -> (rows, horizon, 9)``. ``snapshot`` (owner
    2026-12-30, the judge pod): a local directory holding the pin's
    ``config.json`` + ``model.safetensors`` (its weights' sha256 is still
    checked before load) instead of the Hub cache."""
    import dataclasses

    from ..shared.aug_panel import BUILTIN
    from ..validator.lane_d_aug_adaptive import honest_forecaster
    from .service import savez_streamed

    t0 = time.monotonic()
    with np.load(inp, allow_pickle=False) as z:
        meta = json.loads(bytes(np.asarray(z["meta"], dtype=np.uint8)).decode())
        if meta.get("schema") != SCHEMA:
            raise ValueError(f"not a {SCHEMA} request")
        ref = str(meta["reference"])
        if ref not in BUILTIN:
            raise ValueError(f"unknown reference {ref!r}")
        model = BUILTIN[ref]
        if snapshot:
            model = dataclasses.replace(model, repo=str(snapshot))
        fc = honest_forecaster(model, device=device, forecast=forecast)
        horizons = [int(h) for h in meta["horizons"]]
        blocks: list[np.ndarray | None] = [None] * len(horizons)
        by_h: dict[int, list[int]] = {}
        for i, h in enumerate(horizons):
            by_h.setdefault(h, []).append(i)
        for h, idx in sorted(by_h.items()):
            cut = [{"window_id": str(i), "history": np.asarray(z[f"h{i}"])} for i in idx]
            arr = np.asarray(fc(cut, h), dtype=np.float64)
            at = 0
            for i, w in zip(idx, cut, strict=True):
                k = 1 if np.ndim(w["history"]) == 1 else int(np.shape(w["history"])[0])
                blocks[i] = arr[at:at + k].reshape(-1, arr.shape[-1])
                at += k
            if at != arr.shape[0]:
                raise ValueError("reference forecast rows do not match the windows")
    flat = np.concatenate(blocks, axis=0) if blocks else np.zeros((0, 9))
    savez_streamed(out, [("ref_q", flat)])
    return {"ok": True, "windows": len(horizons), "seconds": round(time.monotonic() - t0, 3)}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="laneb-arch-host-reference")
    p.add_argument("--in", dest="inp", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--snapshot", default=None)
    a = p.parse_args(argv)
    try:
        rep = forecast_file(a.inp, a.out, device=a.device, snapshot=a.snapshot)
    except Exception as e:  # noqa: BLE001 — one JSON line, the box retries
        rep = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
    print(json.dumps(rep, sort_keys=True))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["SCHEMA", "forecast_file", "main", "request_items"]
