"""The entry's MATERIALISED state (lane B external-weights screen hardening,
``[lane_b_arch] external_screen_materialised``; default off). Pod only: runs
inside the TRUSTED verifier's sandbox (:mod:`.verify`), on the entry's
exported graph (ATen ops, data only) with the weights the verifier already
loaded. It never imports or runs miner Python.

What it computes: every tensor the graph computes from its STATE alone
(parameters, buffers, the code-generated constants, and ops with no input at
all) at the point where that tensor first meets a value derived from the
forecast input: the FRONTIER of the input-independent subgraph. Those are
the effective weights the forward multiplies, adds or gathers with, however
they were stored (any decoding, re-assembly, mask or transform the graph
applies to its state before use is already applied). A frontier tensor that
is a stored tensor unchanged (the same values, or a reshape, dtype cast,
copy or 2-D transpose of one stored tensor) is left out: the intake screen
has already read the stored file.

The result goes back to the box as ``materialised.safetensors`` (float32;
small tensors concatenated, in graph order, into one ``__pool__`` tensor),
where :func:`.external_stream.screen_materialised` runs rule 1 on it. A
random op (``rand*``, ``normal``, ``bernoulli``, dropout, ``empty``) is
never input-independent here (it is not reproducible).
"""

from __future__ import annotations

import operator
from collections.abc import Mapping

import numpy as np

POOL_NAME = "__pool__"
POOL_BELOW = 4096                  # frontier tensors smaller than this are pooled
MIN_ELEMS = 32                     # smaller frontier tensors are left out
# a chain of these from ONE stored tensor leaves its values (and their flat
# order, or the 2-D transpose) unchanged
# (a reshape keeps the flat order; a 2-D transpose of the stored tensor
# itself is its column order, which the intake reads too)
SAME = frozenset({"aten.alias", "aten.detach", "aten.clone", "aten.contiguous",
                  "aten._to_copy", "aten.to", "aten.lift_fresh_copy", "aten.lift_fresh"})
RESHAPE = frozenset({"aten.view", "aten._unsafe_view", "aten.reshape", "aten.flatten",
                     "aten.unsqueeze", "aten.squeeze"})
TRANSPOSE = frozenset({"aten.t"})
LAYOUT = SAME | RESHAPE | TRANSPOSE
_RANDOM_WORDS = ("rand", "normal", "bernoulli", "dropout", "uniform", "exponential",
                 "multinomial", "poisson", "cauchy", "geometric", "log_normal", "empty")


def opname(target) -> str:
    """``aten.view`` for ``torch.ops.aten.view.default`` (the packet)."""
    if target is operator.getitem:
        return "getitem"
    s = str(target)
    parts = s.split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else s


def is_random(target) -> bool:
    n = opname(target)
    return n.startswith(("aten.", "prims.")) and any(w in n for w in _RANDOM_WORDS)


def _is_tensor(x) -> bool:
    import torch

    return isinstance(x, torch.Tensor)


class MaterialiseError(RuntimeError):
    """The input-independent subgraph could not be evaluated within the caps."""


def derived_state(mod, stored: set[str] | frozenset, *, max_elems: int,
                  max_tensor: int | None = None) -> tuple[dict, dict]:
    """``({name: float32 array}, report)`` of ``mod`` (the verifier's
    unlifted exported module, on the device it was traced on). ``stored``: the ``get_attr`` targets
    whose values are the entry's stored weights (or the repo's trusted
    buffers). Raises :class:`MaterialiseError` past ``max_elems`` frontier
    elements (or one tensor past ``max_tensor``)."""
    import torch
    from torch.fx.node import map_arg

    def fetch(target: str):
        obj = mod
        for part in target.split("."):
            obj = getattr(obj, part)
        return obj

    g = mod.graph
    nodes = list(g.nodes)
    const: dict = {}
    for n in nodes:
        if n.op == "placeholder" or n.op == "output":
            const[n] = False
        elif n.op == "get_attr":
            const[n] = True
        elif n.op in ("call_function", "call_method"):
            const[n] = (not is_random(n.target)) and all(const.get(i, False)
                                                         for i in n.all_input_nodes)
        else:
            const[n] = False
    frontier = [n for n in nodes if const[n] and any(not const.get(u, False) for u in n.users)]
    # a frontier node that is a layout-only chain of one stored get_attr:
    # its state "plain" (the stored order), "flat" (reshaped: the same flat
    # order) or "cols" (the stored 2-D tensor's column order)
    source: dict = {}

    def stored_ndim(target: str) -> int:
        try:
            return int(fetch(target).dim())
        except AttributeError:
            return -1

    for n in nodes:
        if not const[n]:
            continue
        src = None
        if n.op == "get_attr":
            src = "plain" if str(n.target) in stored else None
            if src:
                source[n] = (src, stored_ndim(str(n.target)))
                continue
        elif n.op == "call_function" and opname(n.target) in LAYOUT and \
                len(n.all_input_nodes) == 1 and source.get(n.all_input_nodes[0]):
            st, nd = source[n.all_input_nodes[0]]
            op = opname(n.target)
            if op in SAME:
                src = st
            elif op in RESHAPE:
                src = "flat" if st in ("plain", "flat") else "cols"
            elif st == "plain" and nd == 2:
                src = "cols"
            if src:
                source[n] = (src, nd)
                continue
        source[n] = None
    want = [n for n in frontier if source.get(n) is None]
    # evaluate only the ancestors of the wanted frontier, freeing each value
    # after its last use
    need: set = set()
    stack = list(want)
    while stack:
        n = stack.pop()
        if n in need:
            continue
        need.add(n)
        stack.extend(n.all_input_nodes)
    order = [n for n in nodes if n in need]
    last = {}
    for i, n in enumerate(order):
        for a in n.all_input_nodes:
            last[a] = i
    wanted = set(want)
    env: dict = {}
    out: dict[str, np.ndarray] = {}
    pool: list[np.ndarray] = []
    total = 0
    cap_t = int(max_tensor or max_elems)

    with torch.no_grad():
        for i, n in enumerate(order):
            if n.op == "get_attr":
                v = fetch(str(n.target))
            else:
                args = map_arg(n.args, lambda a: env[a])
                kwargs = map_arg(n.kwargs, lambda a: env[a])
                v = n.target(*args, **kwargs)
            if _is_tensor(v) and v.numel() > cap_t:
                raise MaterialiseError(f"{n.name}: {v.numel()} elements > {cap_t}")
            env[n] = v
            if n in wanted and _is_tensor(v) and v.is_floating_point() and \
                    v.numel() >= MIN_ELEMS:
                a = v.detach().to(torch.float32).cpu().contiguous().numpy()
                total += a.size
                if total > int(max_elems):
                    raise MaterialiseError(f"frontier elements > {max_elems}")
                if a.size < POOL_BELOW:
                    pool.append(a.reshape(-1))
                else:
                    out[f"n.{n.name}"] = a
            for a in n.all_input_nodes:
                if last.get(a) == i:
                    env.pop(a, None)
            if n not in last:
                env.pop(n, None)
    if pool:
        out[POOL_NAME] = np.concatenate(pool)
    report = {"frontier": len(frontier), "screened": len(out) - (1 if pool else 0),
              "pooled": len(pool), "elems": int(total), "stored_views": len(frontier) - len(want)}
    return out, report


def write_safetensors(path, arrays: Mapping[str, np.ndarray]) -> int:
    """float32 safetensors of ``arrays`` (numpy only; the trusted parent
    writes it). Returns the byte size."""
    import json
    import struct

    header, blobs, off = {}, [], 0
    for name in sorted(arrays):
        b = np.ascontiguousarray(arrays[name], dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(np.shape(arrays[name])),
                        "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)
    return 8 + len(h) + off
