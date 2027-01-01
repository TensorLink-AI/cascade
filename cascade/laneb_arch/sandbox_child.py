"""Track A sandbox RUNNER: the code that executes inside the pod sandbox
(after :mod:`.sandbox_boot` dropped privileges) and the frame codec both ends
share. Imported box-side only for :func:`encode_frame` / :func:`decode_frame`
(stdlib + numpy at import time; torch only inside :func:`main`).

Inside the sandbox the layout is fixed (all read-only)::

    /job/spec.json        what to build (written by the trusted parent)
    /job/code/cascade/    the pod's release tree (handshake-verified)
    /job/model/           the model dir: the lane D king checkpoint, or the
                          entry (model/ package, weights.safetensors, config.json)

The runner imports the REPO pyramid module first, checks its sha256 against
the spec, fingerprints the MoE (:func:`.moe_rule.snapshot`), only then
imports the miner's package (entries only), builds, checks the MoE rule,
loads ``weights.safetensors`` with safetensors (``load_model``, strict; never
``torch.load`` / pickle), and serves forecasts over stdin/stdout frames. NaN
and short histories are FILLED AND MASKED by the trusted lane D recipe
(``cascade.eval.lane_d_scorer._forward``: ``observed_rows`` -> scaler mask ->
the model's patch mask) before the model sees them: a miner model receives
the same ``(patches, mask=..., with_parameters=True)`` call as the lane D
pyramid on every path. Nothing the child writes is trusted by the parent.

Side information (``laneb-arch/2``, owner 2026-12-09): a model whose spec
declares ``side_inputs`` is called ``model(z, mask=..., with_parameters=True,
side={channel: tensor})`` with ONLY its declared channels: ``calendar/1``
built here by the trusted recipe (:func:`.side.calendar_features`, from the
window's cut time and step, aligned to the model input), ``text/1`` /
``vision/1`` / ``graph/1`` the harness's precomputed per-window encoder
outputs. Without side inputs the lane D recipe runs unchanged
(``lane_d_scorer._forward_chunked``). ``which = encode`` runs the pinned
trusted encoders (:mod:`.encoders`); it never imports miner code.
"""

from __future__ import annotations

import io
import json
import struct
import sys

import numpy as np

MAX_HEADER = 1 << 20
MAX_PAYLOAD = 1 << 31


def encode_frame(header: dict, arrays: dict | None = None) -> bytes:
    h = json.dumps(header, sort_keys=True, allow_nan=False).encode()
    payload = b""
    if arrays:
        buf = io.BytesIO()
        np.savez(buf, **{k: np.asarray(v) for k, v in arrays.items()})
        payload = buf.getvalue()
    return struct.pack("<IQ", len(h), len(payload)) + h + payload


def decode_frame(read_exact) -> tuple[dict, dict]:
    hl, pl = struct.unpack("<IQ", read_exact(12))
    if hl > MAX_HEADER or pl > MAX_PAYLOAD:
        raise ValueError("frame too large")
    header = json.loads(read_exact(hl).decode())
    if not isinstance(header, dict):
        raise ValueError("frame header is not an object")
    arrays = {}
    if pl:
        with np.load(io.BytesIO(read_exact(pl)), allow_pickle=False) as z:
            arrays = {k: np.asarray(z[k]) for k in z.files}
    return header, arrays


def _reader(f):
    def read_exact(n: int) -> bytes:
        out = b""
        while len(out) < n:
            chunk = f.read(n - len(out))
            if not chunk:
                raise EOFError("pipe closed")
            out += chunk
        return out
    return read_exact


SIDE_KEYS = {"calendar/1": ("anchor_ts", "step_s"), "text/1": ("text",),
             "vision/1": ("vision",), "graph/1": ("graph",)}


def side_payload(channels, arrays: dict, idx) -> dict:
    """The frame side arrays (``s_<name>`` keys stripped) for windows
    ``idx`` and the declared ``channels`` only."""
    out = {}
    for ch in channels:
        for k in SIDE_KEYS[ch]:
            out[k] = np.asarray(arrays[k])[list(idx)]
    return out


def _side_tensors(channels, side: dict, idx, length: int, n_future: int, device: str) -> dict:
    """``{channel: tensor}`` for the windows ``idx`` of one forward."""
    import torch

    from cascade.laneb_arch.side import calendar_features

    out = {}
    for ch in channels:
        if ch == "calendar/1":
            cal = np.stack([calendar_features(int(side["anchor_ts"][i]), int(side["step_s"][i]),
                                              int(length), int(n_future)) for i in idx])
            out[ch] = torch.as_tensor(cal, dtype=torch.float32, device=device)
        else:
            key = SIDE_KEYS[ch][0]
            out[ch] = torch.as_tensor(np.asarray(side[key])[list(idx)], dtype=torch.float32,
                                      device=device)
    return out


def _forward_side(pm, cfg, model, rows: np.ndarray, horizon: int, device: str,
                  side_t: dict) -> np.ndarray:
    """``lane_d_scorer._forward`` step for step (lane-B-local copy: the lane D
    consensus path is never touched), plus ``side=side_t`` on the model call."""
    import torch

    from cascade.eval import lane_d_scorer as S

    ps = int(cfg.patch_size)
    rows = np.asarray(rows)
    uni = rows.ndim == 2
    b, c, length = (rows.shape[0], 1, rows.shape[1]) if uni else rows.shape
    count = (int(horizon) + ps - 1) // ps
    values, observed = S.observed_rows(rows, ps)
    context = torch.as_tensor(values, dtype=torch.float64, device=device)
    seen = torch.as_tensor(observed, dtype=torch.bool, device=device)
    context, seen = (context[:, None], seen[:, None]) if uni else (context, seen)
    x = torch.cat([context, context.new_zeros(b, c, count * ps)], -1)
    mask = torch.cat([~seen, seen.new_ones(b, c, count * ps)], -1)
    flat = x.reshape(b * c, -1)
    z, loc, scale = pm.causal_standardize(flat, mask.reshape_as(flat))
    z = z.masked_fill(mask.reshape_as(flat), 0).float().reshape(b, c, -1, ps)
    params = model(z, mask=mask.reshape(b, c, -1, ps), with_parameters=True, side=side_t)
    start = length // ps - 1
    params = params[:, :, start:start + count]
    loc = loc.reshape(b, c, -1, ps)[:, :, start:start + count, -1].float()
    scale = scale.reshape(b, c, -1, ps)[:, :, start:start + count, -1].float()
    q = pm.quantiles(params) * scale[..., None, None] + loc[..., None, None]
    if uni:
        out = q[:, 0].reshape(b, -1, q.shape[-1])[:, :int(horizon)]
    else:
        out = q.reshape(b, c, -1, q.shape[-1])[:, :, :int(horizon)]
    return out.cpu().numpy().astype(np.float64)


def _forward_chunked_side(pm, cfg, model, rows, horizon: int, device: str, max_tokens: int,
                          channels, side: dict, idx) -> np.ndarray:
    """``lane_d_scorer._forward_chunked``'s fixed micro-batch cut, with the
    side tensors of each micro-batch's windows."""
    from cascade.eval import lane_d_scorer as S

    rows = np.asarray(rows)
    ps = int(cfg.patch_size)
    n_future = ((int(horizon) + ps - 1) // ps) * ps
    channels_n = int(np.prod(rows.shape[1:-1], dtype=np.int64)) if rows.ndim > 2 else 1
    step = S.forward_batch_size(rows.shape[-1], horizon, ps, channels=channels_n,
                                max_tokens=max_tokens)
    outs = []
    for i in range(0, rows.shape[0], step):
        sub = list(idx)[i:i + step]
        st = _side_tensors(channels, side, sub, rows.shape[-1], n_future, device)
        outs.append(_forward_side(pm, cfg, model, rows[i:i + step], horizon, device, st))
    return np.concatenate(outs, axis=0)


def forecast_loaded(pm, cfg, model, histories, *, context: int, contexts, horizon: int,
                    device: str, side_inputs=(), side: dict | None = None) -> np.ndarray:
    """``cascade.eval.lane_d_scorer.forecast_quantiles`` on an already-built
    model: the same no-pad plan, micro-batches, NaN fill + mask and level
    pick, step for step (that function loads the model from a checkpoint dir;
    this one takes it built)."""
    import torch

    from cascade.eval import lane_d_scorer as S

    ctx = S.declared_context(context, contexts)
    h = S._checked_horizon(horizon)
    rows = [S._as_window(x, i) for i, x in enumerate(histories)]
    ps = int(cfg.patch_size)
    n_ch = [1 if r.ndim == 1 else int(r.shape[0]) for r in rows]
    plans = {}
    for c in sorted(set(n_ch)):
        members = [i for i, k in enumerate(n_ch) if k == c]
        sub = S.batch_plan([rows[i].shape[-1] for i in members], context=ctx, patch_size=ps)
        plans[c] = {length: [members[j] for j in idx] for length, idx in sub.items()}
    for plan in plans.values():
        for length, idx in plan.items():
            for i in idx:
                if not np.isfinite(rows[i][..., -length:]).any():
                    raise ValueError(f"window {i}: no finite point in its model input")
    offsets = np.concatenate([[0], np.cumsum(n_ch)]).astype(np.int64)
    picks = np.asarray(S.level_indices(pm.QUANTILE_LEVELS), dtype=np.int64)
    out = np.empty((int(offsets[-1]), h, len(picks)), dtype=np.float64)
    with torch.no_grad():
        for c, plan in plans.items():
            for length, idx in plan.items():
                stack = np.stack([rows[i][..., -length:] for i in idx])
                if side_inputs:
                    q = _forward_chunked_side(pm, cfg, model, stack, h, device,
                                              S.MAX_FORWARD_TOKENS, tuple(side_inputs),
                                              side or {}, idx)
                else:
                    q = S._forward_chunked(pm, cfg, model, stack, h, device,
                                           S.MAX_FORWARD_TOKENS)
                if c == 1:
                    out[offsets[idx]] = q[:, :, picks]
                    continue
                for j, i in enumerate(idx):
                    out[offsets[i]:offsets[i + 1]] = q[j][:, :, picks]
    return out


def _build(spec: dict):
    """``(pm, cfg, model, report)`` for the spec (king or entry)."""
    import importlib

    import torch
    from safetensors.torch import load_model

    from cascade.eval import lane_d_scorer as S
    from cascade.laneb_arch import moe_rule
    from cascade.trainer import pyramid_model as pm

    if moe_rule.pyramid_sha256(pm) != spec["pyramid_sha256"]:
        raise RuntimeError("the pyramid source is not the pinned one")
    base = pm.CascadeMoEConfig.from_dict(dict(spec["base_moe"]))
    if spec["which"] == "king":
        pm2, cfg, model = S._load_model(__import__("pathlib").Path("/job/model"),
                                        int(spec["context"]), spec["device"])
        return pm2, cfg, model.eval(), {"kind": "king"}
    snap = moe_rule.snapshot(pm)
    torch.manual_seed(0)
    sys.path.insert(0, "/job/model")
    miner = importlib.import_module("model")
    with open("/job/model/config.json", encoding="utf-8") as f:
        conf = json.loads(f.read())
    built = miner.build_model(conf, pm)
    report = moe_rule.check_build(built, pm, snap, base, int(spec["param_cap"]))
    missing, unexpected = load_model(built, "/job/model/weights.safetensors", strict=True)
    if missing or unexpected:
        raise moe_rule.MoERuleViolation("weights_keys", f"{missing[:3]} {unexpected[:3]}")
    moe_rule.verify_snapshot(pm, snap)
    model = built.to(device=spec["device"], dtype=torch.float32).eval()
    report.update(kind="entry", snap=snap)
    return pm, base, model, report


class _Recorder:
    """Records the first ``(z, mask[, side])`` the forecast recipe hands the
    model (the export example inputs) and forwards the call."""

    def __init__(self, model) -> None:
        self.model = model
        self.args = None
        self.side = None

    def __call__(self, z, mask=None, with_parameters=True, side=None):
        if self.args is None:
            self.args = (z.detach().clone(), mask.detach().clone())
            self.side = None if side is None else {k: v.detach().clone()
                                                   for k, v in side.items()}
        if side is None:
            return self.model(z, mask=mask, with_parameters=with_parameters)
        return self.model(z, mask=mask, with_parameters=with_parameters, side=side)


def _fault(op: str, e: BaseException) -> bytes:
    code = getattr(e, "code", type(e).__name__)
    return encode_frame({"op": op, "ok": False, "code": str(code), "detail": str(e)[:300]})


def _verify_main(spec: dict, out) -> int:  # pragma: no cover — pod sandbox only
    from cascade.laneb_arch import verify

    try:
        report = verify.run(spec, {"graph": "/job/model/graph.json",
                                   "constants": "/job/model/constants.npz",
                                   "weights": "/job/model/weights.safetensors",
                                   "smoke": "/job/model/smoke.npz"})
        arrays = report.pop(verify.MATERIALISED_KEY, None) or None
        out.write(encode_frame({"op": "ready", "ok": True, "report": report}, arrays))
    except Exception as e:  # noqa: BLE001
        out.write(_fault("ready", e))
    out.flush()
    return 0


def _encode_main(spec: dict, out) -> int:  # pragma: no cover — pod sandbox only
    from cascade.laneb_arch import encoders

    try:
        arrays = encoders.run(spec, "/job/model")
        out.write(encode_frame({"op": "ready", "ok": True,
                                "report": {"channels": sorted(arrays)}}, arrays))
    except Exception as e:  # noqa: BLE001
        out.write(_fault("ready", e))
    out.flush()
    return 0


def main(argv: list[str]) -> int:  # pragma: no cover — runs inside the pod sandbox only
    sys.path.insert(0, "/job/code")
    with open("/job/spec.json", encoding="utf-8") as f:
        spec = json.loads(f.read())
    out = sys.stdout.buffer
    read_exact = _reader(sys.stdin.buffer)
    sys.stdout = sys.stderr                  # nothing the model prints reaches the frame pipe
    if spec["which"] == "verify":
        return _verify_main(spec, out)
    if spec["which"] == "encode":
        return _encode_main(spec, out)
    side_inputs = tuple(spec.get("side_inputs") or ())
    try:
        import torch  # noqa: F401

        from cascade.laneb_arch import moe_rule

        pm, cfg, model, report = _build(spec)
        counter = moe_rule.CallCounter(model, pm) if spec["which"] == "entry" else None
        snap = report.pop("snap", None)
        out.write(encode_frame({"op": "ready", "ok": True, "report": report}))
        out.flush()
    except Exception as e:  # noqa: BLE001 — reported as the model's build fault
        out.write(_fault("ready", e))
        out.flush()
        return 3
    while True:
        try:
            header, arrays = decode_frame(read_exact)
        except EOFError:
            return 0
        op = header.get("op")
        if op == "close":
            return 0
        try:
            hists = [arrays[f"h{i}"] for i in range(int(header["n"]))]
            side = {k[2:]: v for k, v in arrays.items() if k.startswith("s_")}
            if op == "export" and counter is not None:
                rec = _Recorder(model)
                forecast_loaded(pm, cfg, rec, hists, context=int(spec["context"]),
                                contexts=tuple(spec["contexts"]),
                                horizon=int(header["horizon"]), device=spec["device"],
                                side_inputs=side_inputs, side=side)
                graph, consts = moe_rule.export_graph(model, pm, *rec.args, side=rec.side)
                names = sorted(consts)
                arrs = {"graph": np.frombuffer(graph, dtype=np.uint8)}
                arrs.update({f"c{i}": consts[n] for i, n in enumerate(names)})
                out.write(encode_frame({"op": "export", "ok": True, "constants": names}, arrs))
                out.flush()
                continue
            if op == "bench":
                # the public-bench path (owner 2026-12-26, bench_mask.py):
                # the sidecar's observed_mask/3 contexts, display only
                from cascade.laneb_arch.bench_mask import bench_quantiles

                if counter is not None:
                    counter.reset()
                q, info = bench_quantiles(pm, cfg, model, hists, context=int(spec["context"]),
                                          horizon=int(header["horizon"]),
                                          device=spec["device"],
                                          contexts=tuple(spec["contexts"]),
                                          side_inputs=side_inputs, side=side)
                if counter is not None:
                    counter.check()
                    moe_rule.verify_snapshot(pm, snap)
                out.write(encode_frame({"op": "bench", "ok": True, **info}, {"q": q}))
                out.flush()
                continue
            if counter is not None:
                counter.reset()
            q = forecast_loaded(pm, cfg, model, hists, context=int(spec["context"]),
                                contexts=tuple(spec["contexts"]), horizon=int(header["horizon"]),
                                device=spec["device"], side_inputs=side_inputs, side=side)
            if counter is not None:
                counter.check()
                moe_rule.verify_snapshot(pm, snap)
            out.write(encode_frame({"op": "forecast", "ok": True}, {"q": q}))
        except Exception as e:  # noqa: BLE001
            out.write(_fault(str(op), e))
        out.flush()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main(sys.argv))
