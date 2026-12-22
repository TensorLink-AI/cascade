"""The ladder's five-step bf16 NorMuon and width-corrected AdamW groups."""
from __future__ import annotations

import torch

from .moe_trainer import BatchedNorMuonAdamW


def orthogonalise(gradient):
    x = gradient.bfloat16()
    transpose = x.shape[-2] > x.shape[-1]
    if transpose:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(5):
        a = x @ x.mT
        x = 3.4445 * x + (-4.775 * a + 2.0315 * (a @ a)) @ x
    return x.mT if transpose else x


class PyramidOptimizer(BatchedNorMuonAdamW):
    """Retain the named, pickle-free optimizer persistence interface."""

    # Data-parallel sharding (pyramid_dp.Gang): ``muon_owner`` maps a muon
    # param's index to the rank that steps it; every rank holds identical
    # all-reduced gradients, so each owner's update is exactly the update rank
    # 0 would compute. None = one process steps everything.
    muon_owner: list[int] | None = None
    rank: int = 0

    @torch.no_grad()
    def step(self):
        self.step_muon(self.param_groups[0]["lr"])
        if self.adamw is not None:
            self.adamw.step()

    @torch.no_grad()
    def step_muon(self, lr):
        """One NorMuon step for every owned muon param. Params whose stepped
        matrices share a shape are stepped as ONE stack (a 3-D expert tensor
        contributes its E matrices): one batched Newton-Schulz and one set of
        row-variance / norm ops per shape, instead of one per param. Every
        matrix is still orthogonalised and normalised on its own; the
        per-param momentum and row-variance buffers keep their shapes."""
        by_shape: dict[tuple, list] = {}
        for i, p in enumerate(self.muon_params):
            if p.grad is None or (self.muon_owner is not None and self.muon_owner[i] != self.rank):
                continue
            grad = p.grad.mT if p.ndim == 3 else p.grad
            by_shape.setdefault((tuple(grad.shape[-2:]), grad.dtype, grad.device), []).append(p)
        for (shape, dtype, _), ps in by_shape.items():
            self._step_stack(ps, shape, dtype, lr)

    def _step_stack(self, ps, shape, dtype, lr):
        grads = [p.grad.mT if p.ndim == 3 else p.grad for p in ps]
        views = [p.mT if p.ndim == 3 else p for p in ps]
        moms = []
        for p, g in zip(ps, grads, strict=True):
            m = self._bufs.get(p)
            if m is None:
                m = self._bufs[p] = torch.zeros_like(g)
            moms.append(m)
        torch._foreach_lerp_(moms, grads, 0.04)
        sizes = [g.numel() // (shape[0] * shape[1]) for g in grads]
        stack = torch.cat([g.reshape(-1, *shape) for g in grads])
        stack.mul_(0.04).add_(torch.cat([m.reshape(-1, *shape) for m in moms]), alpha=0.96)
        update = orthogonalise(stack).to(dtype)
        del stack
        norm = update.norm(dim=(-2, -1), keepdim=True)
        variances = []
        for p, g in zip(ps, grads, strict=True):
            v = self._row_v.get(p)
            if v is None:
                v = self._row_v[p] = torch.zeros(*g.shape[:-1], 1, device=g.device, dtype=dtype)
            variances.append(v)
        variance = torch.cat([v.reshape(-1, shape[0], 1) for v in variances])
        variance.lerp_(update.square().mean(-1, keepdim=True), 0.001)
        for t, v in zip(variances, variance.split(sizes), strict=True):
            t.copy_(v.view_as(t))
        update = update / (variance.sqrt() + 1e-10)
        update = update * (norm / (update.norm(dim=(-2, -1), keepdim=True) + 1e-10))
        update = update * max(1, shape[0] / shape[1]) ** 0.5
        parts = [u.view_as(g) for u, g in zip(update.split(sizes), grads, strict=True)]
        torch._foreach_mul_(views, 1 - lr * 2e-8)
        torch._foreach_add_(views, parts, alpha=-lr)


def assign_muon_owners(params, world: int) -> list[int]:
    """Deterministic greedy split of the muon params over ``world`` ranks by
    element count (largest first, ties by index); the same on every rank."""
    load = [0] * world
    owner = [0] * len(params)
    for i in sorted(range(len(params)), key=lambda i: (-params[i].numel(), i)):
        r = min(range(world), key=lambda r: (load[r], r))
        owner[i] = r
        load[r] += params[i].numel()
    return owner


def build_optimizer(model, width):
    muon, groups = [], {"head": [], "router": [], "other": []}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "router" in name:
            groups["router"].append(p)
        elif name.startswith("head."):
            groups["head"].append(p)
        elif name.startswith("patch_embed.") or p.ndim != 2 and not name.endswith(("w_in", "w_out")):
            groups["other"].append(p)
        else:
            muon.append(p)
    adam = [{"params": params, "lr_scale": 512 / width if key == "head" else 1.0,
             "weight_decay": 0.0 if key == "router" else 0.05, "betas": (0.91, 0.972)}
            for key, params in groups.items() if params]
    opt = PyramidOptimizer(muon, adam, lr=0.002125, weight_decay=2e-8,
                           momentum=0.96, beta2=0.999)
    opt.param_groups[0]["base_lr"] = 0.002125 * (width / 512) ** 0.42
    if opt.adamw:
        for group in opt.adamw.param_groups:
            group["base_lr"] = 0.000425 * group["lr_scale"]
    return opt


def schedule_factor(step, total_steps=27500):
    """Exact reference endpoints; shortened local legs keep an explicit cooldown."""
    cooldown = max(1, round(total_steps / 11))
    start = total_steps - cooldown
    warmup = min(80, max(1, start))
    if step < warmup:
        return step / warmup
    if step >= start:
        return 0.0 if cooldown == 1 else max(0, 1 - (step - start) / (cooldown - 1))
    return 1.0
