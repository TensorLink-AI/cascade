"""Lane B v2 base model runner (owner 2026-12-10, option A): runs INSIDE the
pinned base-model runtime image (``base_model.runtime``, its own torch /
transformers, e.g. Chronos-3 needs torch >= 2.7), never in the judge pod's
torch 2.4.1 environment and never on the box.

Standalone on purpose: it imports nothing from ``cascade`` (the image does
not carry the release), only numpy, torch and the base model's package. The
judge pod mounts this file, the staged model files and the histories
read-only, with no network::

    python /job/bin/base_runner.py /job/in

``/job/in``: ``spec.json`` (``prediction_lengths``: one ``h`` per row,
``quantile_levels``, ``params``), ``histories.npz`` (``h0..h{n-1}``: 1-D
univariate rows; the pod splits a ``(C, L)`` window into its C channels,
``pod_job.base_rows``), ``model/`` (the pinned files, sha256-checked by the
pod before staging). The reply is ONE ``.npz`` on stdout: ``base_q`` float32
``(sum h_r, len(quantile_levels))`` (every row's ``(h_r, Q)`` block in row
order, :func:`row_offsets`) and ``meta`` (package versions, JSON). Rows are
forecast in batches of one ``h`` (owner 2026-12-11: per-window GIFT band
horizons, one ``prediction_length`` per call). The container gets no writable host
path at all (2026-12-10 e2e: Lium DinD refuses rw bind mounts anyway);
library chatter is redirected to stderr so stdout carries only the reply.
Trusted code with no miner input: the histories are pool windows and the
model is the pinned one.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def _tail(h: np.ndarray, context: int | None) -> np.ndarray:
    h = np.asarray(h, dtype=np.float64)
    return h[-context:] if context else h


def scaled(h: np.ndarray) -> tuple[np.ndarray, float]:
    """``(h / s as float32, s)`` with ``s`` = the series' own max |finite|
    value (1 when none / 0). The base model normalises every series itself,
    so this changes nothing but the float32 range: 2026-12-10 e2e, a BTC
    hashrate series (~1.3e21) overflowed Chronos-3's float32 statistics and
    turned its whole batch of 64 into NaN. Forecasts are multiplied back by
    ``s``. Pure numpy."""
    h = np.asarray(h, dtype=np.float64)
    f = np.isfinite(h)
    s = float(np.max(np.abs(h[f]))) if f.any() else 0.0
    s = s if s > 0 and np.isfinite(s) else 1.0
    return (h / s).astype(np.float32), s


def row_offsets(lengths) -> np.ndarray:
    """Start row of each row's block in the flat reply (pure)."""
    return np.concatenate([[0], np.cumsum([int(h) for h in lengths])]).astype(np.int64)


def h_groups(lengths, batch: int) -> list[list[int]]:
    """Row batches of ONE prediction length each (ascending ``h``, rows in
    order, at most ``batch`` per call). Pure."""
    by: dict[int, list[int]] = {}
    for i, h in enumerate(lengths):
        by.setdefault(int(h), []).append(i)
    b = max(1, int(batch))
    return [ix[j:j + b] for h in sorted(by) for ix in (by[h],) for j in range(0, len(ix), b)]


def main(argv: list[str]) -> int:  # pragma: no cover — runs in the base image
    import torch

    inp = Path(argv[1])
    reply = sys.stdout.buffer
    sys.stdout = sys.stderr                   # only the npz reaches stdout
    spec = json.loads((inp / "spec.json").read_text(encoding="utf-8"))
    params = dict(spec.get("params") or {})
    n = int(spec["n"])
    lengths = ([int(h) for h in spec["prediction_lengths"]] if "prediction_lengths" in spec
               else [int(spec["prediction_length"])] * n)
    levels = [float(q) for q in spec.get("quantile_levels") or QUANTILES]
    batch = int(params.get("batch_size", 64))
    context = int(params["context"]) if params.get("context") else None
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    with np.load(inp / "histories.npz", allow_pickle=False) as z:
        hists = [_tail(z[f"h{i}"], context) for i in range(n)]
    from chronos import BaseChronosPipeline

    pipe = BaseChronosPipeline.from_pretrained(str(inp / "model"), device_map=spec.get("device",
                                                                                      "cuda"))
    sc = [scaled(h) for h in hists]
    off = row_offsets(lengths)
    q = np.full((int(off[-1]), len(levels)), np.nan, dtype=np.float64)

    def predict(idx: list[int], horizon: int) -> np.ndarray:
        ctx = [torch.as_tensor(sc[i][0]) for i in idx]
        qq, _mean = pipe.predict_quantiles(ctx, prediction_length=horizon,
                                           quantile_levels=levels)
        arr = np.asarray(qq, dtype=np.float64)
        if arr.ndim == 4 and arr.shape[1] == 1:       # Chronos-3: (B, variates=1, H, Q)
            arr = arr[:, 0]
        return arr * np.array([sc[i][1] for i in idx])[:, None, None]

    with torch.inference_mode():
        for idx in h_groups(lengths, batch):
            h = lengths[idx[0]]
            arr = predict(idx, h)
            if not np.isfinite(arr).all():            # never let one window spoil its batch
                arr = np.concatenate([predict([i], h) for i in idx])
            for j, i in enumerate(idx):
                q[off[i]:off[i + 1]] = arr[j]
    q = q.astype(np.float32)
    import io

    import chronos
    import transformers

    meta = {"torch": torch.__version__, "transformers": transformers.__version__,
            "chronos": getattr(chronos, "__version__", None), "pipeline": type(pipe).__name__}
    buf = io.BytesIO()
    np.savez(buf, base_q=q, meta=np.array(json.dumps(meta, sort_keys=True)))
    reply.write(buf.getvalue())
    reply.flush()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main(sys.argv))
