"""The "keep the base cascade_pyramid MoE" rule (owner 2026-12-08): the build-time and
run-time rule a Track A model must satisfy. Runs INSIDE the pod sandbox
(torch); never on the box.

Miners may change anything OUTSIDE the MoE internals: masking, RoPE /
positional encoding, attention, looping / weight-tied depth, hyper-
connections, residual wiring. The MoE itself must be the repo's:

1. **Identity.** At least ``len(base.moe_blocks)`` distinct module instances
   whose class IS ``cascade.trainer.pyramid_model.MoEFFN`` (exact type, no
   subclass), loaded from the pinned pyramid source (its sha256 is checked
   before the miner's code is imported: :func:`pyramid_sha256`).
2. **Geometry.** Each instance has the base ``d_model``, ``expert_hidden``,
   ``shared_hidden`` and ``top_k``; its router is exactly ``nn.Linear`` and
   its shared expert exactly ``pyramid_model._DenseFFN``; the multiset of
   their expert counts contains the base ``experts_per_layer``.
3. **No rebinding.** The code objects of ``MoEFFN`` / ``_DenseFFN`` methods,
   ``nn.Linear.forward``, ``nn.Module.__call__`` / ``_call_impl`` and
   ``torch.nn.functional.linear`` are fingerprinted BEFORE the miner's code
   is imported (:func:`snapshot`) and must be unchanged after the build AND
   after every forward; no MoE instance (or its router / shared expert) may
   carry an instance-level override of those methods.
4. **Used, not decorative.** Every MoE instance must be CALLED in every
   forward (forward hooks count calls; :class:`CallCounter`).
5. **Experts live in the MoE.** No parameter outside the MoE instances is
   shaped like a stacked expert bank: ``(..., d_model, expert_hidden)`` or
   ``(..., expert_hidden, d_model)`` with at least two stacked matrices
   (:func:`expert_bank_shape`). Any other parameter is free, whatever its
   rank: the base ``DilatedConvEmbed`` (``nn.Conv1d`` weights ``(C, 2|C,
   k)``) passes, and miners may change or replace the embedding (owner
   2026-12-09). A bank stored 2-D (or flat) and reshaped at forward time is
   NOT caught here by design; the trusted graph verifier (:mod:`.verify`:
   repo MoE triples on the path + material ablations) and the unique-param
   cap are the expert-bank defence. Router / expert / shared params are the
   instances' own.
6. **Unique parameters** (tied / looped weights counted once, by storage) are
   at most ``param_cap``.

Limitation (reported, by design): an in-process check cannot stop a
deliberately hostile model from, e.g., patching a C extension after the
checks. The security boundary is the sandbox (no network, no credentials,
unprivileged, read-only); this module enforces the COMPETITION rule against
honest-but-creative entries, and promotion to lane D adds owner code review.
"""

from __future__ import annotations

import hashlib
import marshal
from collections import Counter
from pathlib import Path

CHECKED_METHODS = ("__init__", "route", "forward", "expert_mm", "expert_single",
                   "update_bias")


class MoERuleViolation(ValueError):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


def pyramid_sha256(pm) -> str:
    return hashlib.sha256(Path(pm.__file__).read_bytes()).hexdigest()


def _code_digest(fn) -> str:
    fn = getattr(fn, "__func__", fn)
    code = getattr(fn, "__code__", None)
    if code is None:
        return f"id:{id(fn)}"
    return hashlib.sha256(marshal.dumps(code)).hexdigest()


def snapshot(pm) -> dict:
    """Fingerprints of every function the MoE rule depends on."""
    import torch
    import torch.nn.functional as F

    out = {}
    for cls in (pm.MoEFFN, pm._DenseFFN):
        for name in CHECKED_METHODS:
            fn = cls.__dict__.get(name)
            if fn is not None:
                out[f"{cls.__name__}.{name}"] = _code_digest(fn)
    out["Linear.forward"] = _code_digest(torch.nn.Linear.forward)
    out["Module.__call__"] = _code_digest(torch.nn.Module.__call__)
    out["Module._call_impl"] = _code_digest(torch.nn.Module._call_impl)
    out["F.linear"] = f"id:{id(F.linear)}"
    out["classes"] = f"{id(pm.MoEFFN)}:{id(pm._DenseFFN)}:{id(torch.nn.Linear)}"
    return out


def verify_snapshot(pm, snap: dict) -> None:
    now = snapshot(pm)
    bad = sorted(k for k in snap if now.get(k) != snap[k])
    if bad:
        raise MoERuleViolation("moe_rebound", f"{bad[:4]} changed after the miner code loaded")


def expert_bank_shape(shape: tuple, d_model: int, expert_hidden: int) -> bool:
    """Rule 5 (pure, torch-free): is ``shape`` a stacked expert bank of the
    base geometry, i.e. rank >= 3 whose last two dims are ``(d_model,
    expert_hidden)`` or ``(expert_hidden, d_model)`` and whose leading dims
    stack at least two such matrices? Conv / embedding / attention weights
    of any rank are not."""
    shape = tuple(int(x) for x in shape)
    if len(shape) < 3:
        return False
    lead = 1
    for x in shape[:-2]:
        lead *= x
    return lead >= 2 and shape[-2:] in ((int(d_model), int(expert_hidden)),
                                        (int(expert_hidden), int(d_model)))


def check_build(model, pm, snap: dict, base_cfg, param_cap: int) -> dict:
    """Rules 1-3, 5, 6 on a freshly built ``model``; returns the report the
    verdict row records. ``base_cfg`` is the lane D king's
    ``CascadeMoEConfig``."""
    import torch

    if not isinstance(model, torch.nn.Module):
        raise MoERuleViolation("not_a_module", type(model).__name__)
    verify_snapshot(pm, snap)
    seen = {}
    for m in model.modules():
        if isinstance(m, pm.MoEFFN):
            if type(m) is not pm.MoEFFN:
                raise MoERuleViolation("moe_subclass", type(m).__name__)
            seen[id(m)] = m
    moes = list(seen.values())
    need = len(tuple(base_cfg.moe_blocks))
    if len(moes) < need:
        raise MoERuleViolation("moe_missing", f"{len(moes)} repo MoE blocks < base {need}")
    for m in moes:
        c = m.cfg
        for f in ("d_model", "expert_hidden", "shared_hidden", "top_k"):
            if getattr(c, f) != getattr(base_cfg, f):
                raise MoERuleViolation("moe_geometry", f"{f} {getattr(c, f)} != base "
                                                       f"{getattr(base_cfg, f)}")
        if type(m.router) is not torch.nn.Linear or type(m.shared) is not pm._DenseFFN:
            raise MoERuleViolation("moe_geometry", "router / shared expert replaced")
        if tuple(m.w_in.shape) != (m.num_experts, c.d_model, c.expert_hidden) or \
                tuple(m.w_out.shape) != (m.num_experts, c.expert_hidden, c.d_model):
            raise MoERuleViolation("moe_geometry", "expert weight shapes")
        for obj in (m, m.router, m.shared):
            hit = [n for n in CHECKED_METHODS if n in vars(obj)]
            if hit:
                raise MoERuleViolation("moe_rebound", f"instance override {hit}")
    have = Counter(int(m.num_experts) for m in moes)
    want = Counter(int(e) for e in base_cfg.experts_per_layer)
    if want - have:
        raise MoERuleViolation("moe_geometry", f"expert counts {dict(have)} lack base "
                                               f"{dict(want - have)}")
    inside = {id(p) for m in moes for p in m.parameters()}
    d, h = int(base_cfg.d_model), int(base_cfg.expert_hidden)
    banks = [n for n, p in model.named_parameters()
             if id(p) not in inside and expert_bank_shape(tuple(p.shape), d, h)]
    if banks:
        raise MoERuleViolation("experts_outside_moe", f"{banks[:3]}")
    storages, unique = set(), 0
    for p in model.parameters():           # parameters() already de-duplicates by identity
        key = (p.untyped_storage().data_ptr(), p.storage_offset(), tuple(p.shape))
        if key in storages:
            continue
        storages.add(key)
        unique += p.numel()
    if unique > int(param_cap):
        raise MoERuleViolation("param_cap", f"{unique} unique params > cap {param_cap}")
    return {"n_moe": len(moes), "unique_params": int(unique), "param_cap": int(param_cap),
            "experts": sorted(have.elements())}


class CallCounter:
    """Rule 4: forward hooks counting each MoE instance's calls."""

    def __init__(self, model, pm) -> None:
        self.counts: dict[int, int] = {}
        self.handles = []
        seen = set()
        for m in model.modules():
            if type(m) is pm.MoEFFN and id(m) not in seen:
                seen.add(id(m))
                self.counts[id(m)] = 0
                self.handles.append(m.register_forward_hook(self._hook))

    def _hook(self, module, _inp, _out):
        self.counts[id(module)] = self.counts.get(id(module), 0) + 1

    def reset(self) -> None:
        for k in self.counts:
            self.counts[k] = 0

    def check(self) -> None:
        idle = [k for k, v in self.counts.items() if v == 0]
        if idle:
            raise MoERuleViolation("moe_unused", f"{len(idle)} repo MoE block(s) not called "
                                                 "in the forward")


# ── export mode: a graph of the entry for the TRUSTED verifier ──────────────
#
# The miner process is not trusted to report on itself (security audit
# 2026-12-08: isinstance / source hashes / __file__ can be faked; a kept but
# bypassed block passes in-process checks). So the entry child EXPORTS its
# forward as an aten graph (``torch.export``, no Python left in it) and a
# SEPARATE sandbox launch that never imports miner code (:mod:`.verify`)
# re-runs that graph with the entry's own weights, checks it against the
# entry's forecasts and ablates the repo MoE blocks. The checks above
# (:func:`check_build`) stay as a fast first filter only.
#
# The repo ``MoEFFN.forward`` is data-dependent (``counts.max().item()``), so
# export swaps in :func:`dense_moe_forward`: the same arithmetic over all
# experts (no capacity drop exists in the sparse path, so the two agree up
# to fp32 summation order).


def dense_moe_forward(self, x, seq_len: int):
    import torch
    import torch.nn.functional as F

    idx, w, _s, _logits = self.route(x)
    gate = torch.zeros(x.shape[0], self.num_experts, dtype=w.dtype, device=x.device)
    gate = gate.scatter(1, idx, w)
    hid = F.gelu(torch.einsum("nd,edh->enh", x, self.w_in.to(x.dtype)))
    out = torch.einsum("enh,ehd->end", hid, self.w_out.to(x.dtype))
    y = torch.einsum("ne,end->nd", gate.to(out.dtype), out)
    return y + self.shared(x)


def export_graph(model, pm, z, mask, side=None) -> tuple[bytes, dict]:
    """``(exported program JSON bytes, {constant name: numpy array})`` of
    ``model(z, mask=mask, with_parameters=True[, side=side])``. Only the
    graph JSON and the code-generated constants leave the miner process;
    parameters and buffers are re-read by the verifier from the entry's
    weights file. ``side`` (laneb-arch/2) is a graph INPUT, never state."""
    import torch
    from torch._export.serde.serialize import serialize

    kwargs = {"mask": mask, "with_parameters": True}
    if side is not None:
        kwargs["side"] = dict(side)
    orig = pm.MoEFFN.forward
    pm.MoEFFN.forward = dense_moe_forward
    try:
        ep = torch.export.export(model, (z,), kwargs, strict=False)
    finally:
        pm.MoEFFN.forward = orig
    art = serialize(ep)
    consts = {}
    for name, t in ep.constants.items():
        if isinstance(t, torch.Tensor):
            t = t.detach().cpu()
            consts[name] = (t.float() if t.dtype == torch.bfloat16 else t).numpy()
    return bytes(art.exported_program), consts
