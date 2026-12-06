"""MarketCast train hook — the runner INSIDE the sandbox, and the wire format.

This file is copied into the sandbox's read-only ``/hook`` directory and run
there as ``python -I /hook/runner.py /hook/tree`` by
:mod:`cascade.trainer.train_hook_boot`, after the boot has chrooted, dropped
to an unprivileged uid and verified the isolation. It must stay
self-contained: stdlib + numpy only (torch is imported lazily, and only when
the miner's ``train.py`` defines a torch ``loss``). It never imports
``cascade``.

Everything this process does is UNTRUSTED from the trainer's side: the
runner shares its interpreter with the miner's code, so the parent
(:class:`cascade.trainer.train_hook.HookSession`) validates every frame it
reads (sizes, shapes, finiteness, bounds). The runner exists for
convenience (the contract's calling convention), not for enforcement.

Wire format (both directions, no pickle ever): ``b"CTH1"`` + a 4-byte
big-endian header length + a JSON header (``allow_nan`` off) whose
``arrays`` lists ``{"name", "shape"}``, then each array's raw little-endian
float64 bytes in that order.

The miner's ``train.py`` (the contract, version 1) defines exactly one of

* ``loss(pred, target, context, ctx_info) -> 0-dim torch tensor`` — torch
  CPU float64; ``pred`` ``(B, S, K)`` requires grad, ``target`` ``(B, S)``
  and ``context`` ``(B, T)`` carry NaN where missing; the runner
  back-propagates to ``pred`` and returns ``(loss, dloss/dpred)``;
* ``loss_and_grad(pred, target, context, ctx_info) -> (float, ndarray)`` —
  the numpy form: the miner returns the gradient w.r.t. ``pred`` itself;

and optionally ``transform(context, target, ctx_info) -> (context,
target)`` (numpy, same shapes, the same NaN positions). ``ctx_info`` is a
dict: ``levels`` (the quantile knots of ``pred``'s last axis), ``suite``,
``horizon``, ``freq_minutes``, ``step`` and ``samples`` (per sample
``synthetic`` / ``cls`` / ``asset`` / ``t_end``, the unix end of the
sample's target, None for a synthetic sample).
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import traceback

import numpy as np

MAGIC = b"CTH1"
MAX_HEADER_BYTES = 256 * 1024
MAX_FRAME_ARRAY_BYTES = 256 * 1024 * 1024
MAX_ARRAY_DIMS = 4
DTYPE = "<f8"
HOOK_FUNCTIONS = ("loss", "loss_and_grad", "transform")


class FrameError(ValueError):
    """A malformed frame."""


def encode_frame(header: dict, arrays: dict | None = None) -> bytes:
    """One frame's bytes (arrays in sorted name order)."""
    specs, blobs = [], []
    for name in sorted(arrays or {}):
        a = np.ascontiguousarray(np.asarray(arrays[name], dtype=np.float64)).astype(DTYPE,
                                                                                     copy=False)
        specs.append({"name": str(name), "shape": [int(x) for x in a.shape]})
        blobs.append(a.tobytes())
    h = json.dumps({**header, "arrays": specs}, sort_keys=True, separators=(",", ":"),
                   allow_nan=False).encode()
    if len(h) > MAX_HEADER_BYTES:
        raise FrameError(f"frame header is {len(h)} bytes > {MAX_HEADER_BYTES}")
    return MAGIC + struct.pack(">I", len(h)) + h + b"".join(blobs)


def decode_frame(read_exact) -> tuple[dict, dict]:
    """``(header, {name: float64 array})`` read through ``read_exact(n) ->
    bytes`` (which raises on EOF / timeout). Bounded: header size, array
    dimensions, total array bytes."""
    if read_exact(4) != MAGIC:
        raise FrameError("bad frame magic")
    (n,) = struct.unpack(">I", read_exact(4))
    if n > MAX_HEADER_BYTES:
        raise FrameError(f"frame header {n} bytes > {MAX_HEADER_BYTES}")
    try:
        header = json.loads(read_exact(n).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise FrameError("frame header is not JSON") from e
    if not isinstance(header, dict):
        raise FrameError("frame header is not an object")
    specs = header.pop("arrays", [])
    if not isinstance(specs, list):
        raise FrameError("frame arrays is not a list")
    arrays: dict = {}
    total = 0
    for spec in specs:
        if not isinstance(spec, dict) or not isinstance(spec.get("name"), str) \
                or not isinstance(spec.get("shape"), list):
            raise FrameError("bad array spec")
        shape = spec["shape"]
        if len(shape) > MAX_ARRAY_DIMS or not all(
                isinstance(x, int) and not isinstance(x, bool) and x >= 0 for x in shape):
            raise FrameError("bad array shape")
        count = math.prod(shape) if shape else 1
        total += 8 * count
        if total > MAX_FRAME_ARRAY_BYTES:
            raise FrameError("frame arrays too large")
        if spec["name"] in arrays:
            raise FrameError("repeated array name")
        arrays[spec["name"]] = np.frombuffer(read_exact(8 * count), dtype=DTYPE).reshape(
            tuple(shape)).astype(np.float64)
    return header, arrays


# ── the runner (inside the sandbox) ──────────────────────────────────────────


def _reader(f):
    def read_exact(n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            got = f.read(n - len(buf))
            if not got:
                raise EOFError("protocol stream closed")
            buf += got
        return buf
    return read_exact


def _load(tree: str):
    import importlib.util

    sys.path.insert(0, tree)
    spec = importlib.util.spec_from_file_location("train", os.path.join(tree, "train.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train"] = mod
    spec.loader.exec_module(mod)
    return mod


def _ctx_info(header: dict, t_end) -> dict:
    samples = []
    for i, s in enumerate(header.get("samples") or []):
        t = float(t_end[i]) if t_end is not None and i < len(t_end) else float("nan")
        samples.append({**dict(s), "t_end": t if math.isfinite(t) else None})
    return {"levels": tuple(header.get("levels") or ()), "suite": header.get("suite"),
            "horizon": header.get("horizon"), "freq_minutes": header.get("freq_minutes"),
            "step": header.get("step"), "samples": samples}


def _loss(mod, arrays: dict, info: dict) -> dict:
    pred, target, context = arrays["pred"], arrays["target"], arrays["context"]
    if hasattr(mod, "loss_and_grad"):
        val, grad = mod.loss_and_grad(pred.copy(), target.copy(), context.copy(), info)
        return {"loss": np.asarray([float(val)]), "grad": np.asarray(grad, dtype=np.float64)}
    import torch

    p = torch.tensor(pred, dtype=torch.float64, requires_grad=True)
    out = mod.loss(p, torch.tensor(target, dtype=torch.float64),
                   torch.tensor(context, dtype=torch.float64), info)
    if not isinstance(out, torch.Tensor) or out.dim() != 0:
        raise TypeError("loss must return a 0-dim torch tensor")
    out.backward()
    g = p.grad if p.grad is not None else torch.zeros_like(p)
    return {"loss": np.asarray([float(out.detach())]), "grad": g.detach().numpy()}


def main(argv: list[str]) -> int:
    tree = argv[1]
    # the protocol keeps private copies of fds 0/1; the miner's prints (fd 1)
    # land in stderr (private, truncated by the parent) and stdin reads EOF
    proto_in = os.fdopen(os.dup(0), "rb", buffering=0)
    proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    nul = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nul, 0)
    os.close(nul)
    read_exact = _reader(proto_in)

    def send(header: dict, arrays: dict | None = None) -> None:
        proto_out.write(encode_frame(header, arrays))

    try:
        mod = _load(tree)
    except BaseException:  # noqa: BLE001 — anything the miner's import does
        traceback.print_exc()
        send({"op": "error", "stage": "import"})
        return 3
    fns = [f for f in HOOK_FUNCTIONS if callable(getattr(mod, f, None))]
    send({"op": "hello", "functions": fns})
    while True:
        try:
            header, arrays = decode_frame(read_exact)
        except EOFError:
            return 0
        op = header.get("op")
        if op == "bye":
            return 0
        try:
            info = _ctx_info(header, arrays.get("t_end"))
            if op == "loss":
                send({"op": "loss"}, _loss(mod, arrays, info))
            elif op == "transform":
                c, y = mod.transform(arrays["context"].copy(), arrays["target"].copy(), info)
                send({"op": "transform"}, {"context": np.asarray(c, dtype=np.float64),
                                           "target": np.asarray(y, dtype=np.float64)})
            else:
                send({"op": "error", "stage": "protocol"})
                return 3
        except BaseException:  # noqa: BLE001 — the miner's code failed
            traceback.print_exc()
            send({"op": "error", "stage": str(op)[:16]})
            return 3


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
