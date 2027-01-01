"""Training-time kernels for the pyramid model, bound onto a model instance.

``pyramid_model.py`` is the architecture: its source bytes are folded into the
LOCKED ``base_arch_digest`` that validators check, and validators evaluate
checkpoints with it. It stays byte-identical. This module re-implements two of
its forwards as the SAME operators with faster kernels and binds them onto a
lane-A training model with :func:`accelerate`; parameters, buffers and the
checkpoint are untouched.

* :func:`moe_forward` — ``MoEFFN.forward`` with load-binned expert dispatch
  (the reference takes a per-expert Python loop whenever routing is skewed:
  every production call on 2026-10-31) and an optional deferred balance term.
* :func:`conv_embed_forward` — ``DilatedConvEmbed.forward`` with each causal
  dilated conv as one im2col matmul (cuDNN picks a ~10x slower kernel).

Lane B (role=expert, 2026-11-27): :func:`accelerate_experts` binds the same
two kernels onto an expert leg's model, the MoE one as
:func:`selected_moe_forward` (the load-binned dispatch through the
selected-row matmul, so only the selected leaves get weight gradients).
Without it an expert leg ran the reference per-expert loop: ~5x slower per
step than lane A on 8xH200. :func:`accelerate` and the lane A kernels are
unchanged.
"""
from __future__ import annotations

import types

import numpy as np
import torch
import torch.nn.functional as F

from .pyramid_model import CascadeMoEModel, DilatedConvEmbed, MoEFFN


def accelerate(model: CascadeMoEModel) -> CascadeMoEModel:
    """Bind the fast forwards onto ``model``'s own MoE and conv-embed modules
    (exact class matches only: a lane-B compact layer keeps its forward)."""
    for module in model.modules():
        if type(module) is MoEFFN:
            module.forward = types.MethodType(moe_forward, module)
        elif type(module) is DilatedConvEmbed:
            module.forward = types.MethodType(conv_embed_forward, module)
    model.fast_training = True
    return model


# ── conv embed ────────────────────────────────────────────────────────────────


def causal_conv(h: torch.Tensor, conv: torch.nn.Conv1d, dilation: int) -> torch.Tensor:
    """``conv(F.pad(h, ((k - 1) * dilation, 0)))`` as one matmul: the k dilated
    taps stacked (im2col) against the flattened ``(O, C*k)`` weight."""
    k, length = conv.kernel_size[0], h.shape[-1]
    padded = F.pad(h, ((k - 1) * dilation, 0))
    if h.is_cuda and torch.backends.cudnn.benchmark and not torch.backends.cudnn.deterministic:
        # fast-kernel training (pyramid_trainer.enable_fast_kernels): the tuned
        # cuDNN conv, without the k-slice im2col copy (and its k full-size
        # zero-filled slice backwards). The ~10x slower cuDNN pick was under
        # cudnn.deterministic / benchmark=False.
        weight, bias = conv.weight, conv.bias
        if torch.is_autocast_enabled():
            dtype = torch.get_autocast_gpu_dtype()
            padded, weight = padded.to(dtype), weight.to(dtype)
            bias = bias.to(dtype) if bias is not None else None
        return F.conv1d(padded, weight, bias, dilation=dilation)
    cols = torch.stack([padded[..., j * dilation:j * dilation + length] for j in range(k)], 2)
    weight = conv.weight.reshape(conv.weight.shape[0], -1)
    if torch.is_autocast_enabled():
        dtype = torch.get_autocast_gpu_dtype() if h.is_cuda else torch.get_autocast_cpu_dtype()
        weight, cols = weight.to(dtype), cols.to(dtype)
    out = torch.matmul(weight, cols.flatten(1, 2).to(weight.dtype))
    return out + conv.bias.to(out.dtype)[:, None] if conv.bias is not None else out


def conv_embed_forward(self: DilatedConvEmbed, x2: torch.Tensor) -> torch.Tensor:
    n, p, _ = x2.shape
    ps = self.patch_size
    h = torch.stack([x2[..., :ps], 1 - x2[..., ps:]], dim=1).reshape(n, 2, p * ps)
    for conv, dilation in zip(self.convs, self.dilations, strict=True):
        h = F.gelu(causal_conv(h, conv, dilation))
    return self.proj(h.reshape(n, h.shape[1], p, ps).mean(-1).transpose(1, 2))


# ── MoE ───────────────────────────────────────────────────────────────────────


def binned_experts(self: MoEFFN, x, tok, starts, counts):
    """Every routed assignment through its expert, in expert-sorted order.

    Experts are ranked by load and cut into bins whose members carry at least
    half the bin's largest load; each bin is one padded ``bmm``. A bin pads
    under 2x its real rows (a collapsed router included), with one host sync
    and one index upload per layer, and one token / weight gather per layer
    (a per-bin weight gather would back-propagate into a full-size zero
    gradient for every bin; split backward is one cat). Each row's result
    depends only on its own expert's weights."""
    sizes = counts.tolist()                       # the layer's one host sync
    total = sum(sizes)
    if not total:
        return x.new_zeros(0, x.shape[1])
    ranked = sorted((e for e, n in enumerate(sizes) if n), key=lambda e: (-sizes[e], e))
    bins, current = [], []
    for e in ranked:
        if current and 2 * sizes[e] < sizes[current[0]]:
            bins.append(current)
            current = []
        current.append(e)
    bins.append(current)
    # host-side layout: slot = row of the bin's flattened (members x cap)
    # buffer, src = the assignment's index in expert-sorted order
    n_of = np.asarray(sizes, dtype=np.int64)
    first = np.cumsum(n_of) - n_of
    slot, src, ids, shape = [], [], [], []
    for members in bins:
        m = np.asarray(members, dtype=np.int64)
        n = n_of[m]
        within = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
        slot.append(np.repeat(np.arange(len(m)) * int(n[0]), n) + within)
        src.append(np.repeat(first[m], n) + within)
        ids.append(m)
        shape.append((len(m), int(n[0]), int(n.sum())))
    index = torch.from_numpy(np.concatenate([*slot, *src, *ids])).to(x.device)
    slot_t, src_t, ids_t = index[:total], index[total:2 * total], index[2 * total:]
    x_bins = x[tok[src_t]].split([n for _, _, n in shape])
    w_in = self.w_in.index_select(0, ids_t).split([k for k, _, _ in shape])
    w_out = self.w_out.index_select(0, ids_t).split([k for k, _, _ in shape])
    parts, at = [], 0
    for (k, cap, n), xb, wi, wo in zip(shape, x_bins, w_in, w_out, strict=True):
        rows = slot_t[at:at + n]
        buf = xb.new_zeros(k * cap, xb.shape[1]).index_put((rows,), xb)
        hid = F.gelu(self.expert_mm(buf.view(k, cap, -1), wi.to(buf.dtype), "w_in"))
        out = self.expert_mm(hid, wo.to(buf.dtype), "w_out")
        parts.append(out.reshape(k * cap, -1)[rows])
        at += n
    out = torch.cat(parts)
    return out.new_zeros(total, out.shape[1]).index_put((src_t,), out)


# Tiled dispatch: rows per tile, and the cap on the per-tile gathered weight
# copies (fp32 bytes per matmul) above which the binned dispatch is kept (the
# large presets: there the matmuls, not the launches, dominate).
EXPERT_TILE_ROWS = 256
EXPERT_TILE_WEIGHT_BYTES = 512 * 2**20


def tiled_eligible(self: MoEFFN, assignments: int, device) -> bool:
    if not str(device).startswith("cuda"):
        return False
    tiles = assignments // EXPERT_TILE_ROWS + self.num_experts
    d, h = self.w_in.shape[1], self.w_in.shape[2]
    return tiles * d * h * 4 <= EXPERT_TILE_WEIGHT_BYTES


class _UniqueGather(torch.autograd.Function):
    """``src.index_select(0, index)`` for an INJECTIVE ``index``: the backward
    is a plain scatter (``index_copy_``) into zeros, not the atomic
    ``index_add`` the generic backward must use for repeated indices."""

    @staticmethod
    def forward(ctx, src, index):
        ctx.save_for_backward(index)
        ctx.rows = src.shape[0]
        return src.index_select(0, index)

    @staticmethod
    def backward(ctx, grad):
        (index,) = ctx.saved_tensors
        out = grad.new_zeros(ctx.rows, *grad.shape[1:])
        out.index_copy_(0, index, grad)
        return out, None


class _TileWeights(torch.autograd.Function):
    """``weight.index_select(0, tile_expert).to(dtype)``, gathered from ONE
    low-precision copy of the (small) expert stack instead of casting the
    (tiles x larger) fp32 gather; the backward still accumulates each expert's
    tile gradients in fp32."""

    @staticmethod
    def forward(ctx, weight, tile_expert, dtype):
        ctx.save_for_backward(tile_expert)
        ctx.shape, ctx.wdtype = weight.shape, weight.dtype
        return weight.to(dtype).index_select(0, tile_expert)

    @staticmethod
    def backward(ctx, grad):
        (tile_expert,) = ctx.saved_tensors
        out = torch.zeros(ctx.shape, device=grad.device, dtype=ctx.wdtype)
        out.index_add_(0, tile_expert, grad.to(ctx.wdtype))
        return out, None, None


def tiled_experts(self: MoEFFN, x, idx, w):
    """The routed experts' gate-weighted sum per token, with NO host sync.

    Each expert's assignments fill fixed ``EXPERT_TILE_ROWS``-row tiles (its
    last tile zero-padded); every tile carries its expert's weights (one
    gather) and each of the two expert matmuls is ONE ``bmm`` over a
    statically bounded tile count (``A // T + E`` >= the tiles any routing can
    need). Assignment ``n·K + k`` goes straight to its tile row ``dest`` and
    back (injective both ways: scatter / gather backwards, no atomics). A
    row's result depends only on its own expert's weights; padded / unused
    tiles are zero rows."""
    T = EXPERT_TILE_ROWS
    E = self.num_experts
    N, K = idx.shape
    d = x.shape[1]
    A = N * K
    flat_e = idx.reshape(-1)
    counts = torch.bincount(flat_e, minlength=E)
    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    max_tiles = A // T + E
    tiles_e = (counts + (T - 1)) // T
    tile_end = torch.cumsum(tiles_e, 0)
    tile_start = tile_end - tiles_e
    starts = torch.cumsum(counts, 0) - counts
    pos = torch.arange(A, device=x.device) - starts[sorted_e]
    slot = (tile_start[sorted_e] + torch.div(pos, T, rounding_mode="floor")) * T + pos % T
    dest = torch.empty_like(slot)
    dest[order] = slot                               # assignment n·K+k -> its tile row
    tile_expert = torch.searchsorted(tile_end, torch.arange(max_tiles, device=x.device),
                                     right=True).clamp_max(E - 1)
    x_rep = x.unsqueeze(1).expand(N, K, d).reshape(A, d)
    buf = x.new_zeros(max_tiles * T, d)
    buf.index_copy_(0, dest, x_rep)                  # in place: no full-size clone
    w_in = _TileWeights.apply(self.w_in, tile_expert, buf.dtype)
    w_out = _TileWeights.apply(self.w_out, tile_expert, buf.dtype)
    hid = F.gelu(self.expert_mm(buf.view(max_tiles, T, d), w_in, "w_in"))
    out = self.expert_mm(hid, w_out, "w_out")
    y = _UniqueGather.apply(out.reshape(max_tiles * T, -1), dest).view(N, K, -1)
    return (y * w.to(y.dtype).unsqueeze(-1)).sum(dim=1), counts


def moe_forward(self: MoEFFN, x: torch.Tensor, seq_len: int) -> torch.Tensor:
    """``MoEFFN.forward`` with :func:`binned_experts`. With ``defer_balance``
    set, the balance term's differentiable inputs are kept for
    :func:`finish_aux` instead of being finished against a pre-pass count."""
    N, d = x.shape
    K = self.cfg.top_k
    idx, w, s, logits = self.route(x)
    if tiled_eligible(self, N * K, x.device):
        y, counts = tiled_experts(self, x, idx, w)
    else:
        flat_e = idx.reshape(-1)                              # (N·K,)
        order = torch.argsort(flat_e, stable=True)
        counts = torch.bincount(flat_e, minlength=self.num_experts)
        starts = torch.cumsum(counts, 0) - counts
        tok = order // K
        y_sorted = binned_experts(self, x, tok, starts, counts)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=x.device)
        y = y_sorted[inv].view(N, K, d)
        y = (y * w.to(y.dtype).unsqueeze(-1)).sum(dim=1)
    y = y + self.shared(x)

    self.last_load = counts.detach()
    self.last_topk = idx.detach()
    if self.training and getattr(self, "defer_balance", False):
        # same expressions as MoEFFN._aux_loss, minus the global load
        self.pending_balance = ((s / s.sum(-1, keepdim=True).clamp_min(1e-20)).mean(0),
                                torch.logsumexp(logits, dim=-1).pow(2).mean())
        self.last_aux = None
    elif self.training:
        self.last_aux = self._aux_loss(idx, s, logits, seq_len)
    else:
        self.last_aux = None
    return y


# ── head: quantiles + copula sampler (training losses) ───────────────────────

_PREFIX: dict = {}


def _prefix_matrix(n: int, device, dtype) -> torch.Tensor:
    """``(n, n+1)`` with ``[i, j] = 1`` for ``i < j``: ``gaps @ it`` is the
    exclusive-then-inclusive prefix sum ``cat([0], gaps.cumsum(-1))``."""
    key = (n, str(device), dtype)
    m = _PREFIX.get(key)
    if m is None:
        m = torch.ones(n, n + 1, device=device, dtype=dtype).triu(1)
        _PREFIX[key] = m
    return m


def head_parts(params: torch.Tensor):
    """The unified head's channels as ONE split ``(anchor, gaps, diag,
    factor)`` (each ``[..., k]``): a single SplitBackward instead of one
    full-size zero-filled SliceBackward per channel slice."""
    from .pyramid_model import COPULA_RANK, HEAD_CHANNELS, NUM_QUANTILES

    if params.shape[-1] != HEAD_CHANNELS or COPULA_RANK != 1:
        raise ValueError(f"expected {HEAD_CHANNELS} unified-head channels (copula rank 1)")
    return params.split([1, NUM_QUANTILES - 1, 1, 1], dim=-1)


def fast_quantiles(parts) -> torch.Tensor:
    """:func:`~.pyramid_model.quantiles` from :func:`head_parts`: the 20-wide
    prefix sum as one small matmul instead of an innermost-dim scan (the
    scan kernel ran ~16 ms per call on (rows x 20) tensors)."""
    from .pyramid_model import MEDIAN_INDEX

    anchor, raw_gaps = parts[0], parts[1]
    gaps = F.softplus(raw_gaps) + 1e-4
    prefix = gaps @ _prefix_matrix(gaps.shape[-1], gaps.device, gaps.dtype)
    return anchor + prefix - prefix[..., MEDIAN_INDEX:MEDIAN_INDEX + 1]


def fast_copula_paths(parts, q, n_samples, *, generator=None, groups=None):
    """:func:`~.pyramid_model.sample_copula_paths` with the head given as
    :func:`head_parts` and its quantiles ``q`` already computed — the same
    operations and the same generator draws in the same order."""
    from .pyramid_model import NUM_QUANTILES, QUANTILE_LEVELS, _dct_project

    diag_raw, factor_raw = parts[2].squeeze(-1), parts[3].squeeze(-1)
    diag = F.softplus(_dct_project(diag_raw)) + 1e-4
    diag = diag.square().mean(-1, keepdim=True).sqrt().expand_as(diag)
    factor = 0.1 * _dct_project(factor_raw)
    budget = factor.square().mean(-1, keepdim=True)
    direction = factor / factor.abs().clamp_min(1e-6)
    tiny = torch.finfo(diag_raw.dtype).tiny
    factor = direction * (budget / direction.square().mean(-1, keepdim=True).clamp_min(tiny)).clamp_min(tiny).sqrt()
    t = torch.arange(diag_raw.shape[-1], device=diag_raw.device, dtype=diag_raw.dtype)
    kernel = 0.99 * torch.exp(-0.5 * ((t[:, None] - t[None]) / 8).square())
    kernel = kernel + 0.01 * torch.eye(t.numel(), device=t.device, dtype=t.dtype)
    chol = torch.linalg.cholesky(kernel)
    shape = (*diag.shape[:-1], n_samples, diag.shape[-1])
    noise = torch.randn(shape, device=diag_raw.device, dtype=diag_raw.dtype, generator=generator) @ chol.T
    latent_shape = list(shape[:-1]) + [1]
    latent_shape[1] = 1
    if groups is None or bool((groups == 0).all()):
        latent = torch.randn(latent_shape, device=diag_raw.device, dtype=diag_raw.dtype, generator=generator)
    else:
        lead = diag_raw.shape[:2]
        if groups.shape != lead or groups.dtype not in (torch.uint8, torch.int32, torch.int64):
            raise ValueError("groups must be integer (B, C) labels")
        groups = groups.to(device=diag_raw.device, dtype=torch.long)
        if bool((groups < 0).any()) or int(groups.max()) >= lead[1]:
            raise ValueError("group labels outside channel range")
        latent_shape[1] = int(groups.max()) + 1
        independent = torch.randn(latent_shape, device=diag_raw.device, dtype=diag_raw.dtype,
                                  generator=generator)
        index_shape = (*groups.shape, *((1,) * (independent.ndim - 2)))
        channel_index = groups.reshape(index_shape).expand(lead[0], lead[1], *independent.shape[2:])
        latent = independent.gather(1, channel_index)
    z = (diag[..., None, :] * noise + factor[..., None, :] * latent)
    z = z / (diag.square() + factor.square()).sqrt()[..., None, :]
    knots = torch.special.ndtri(q.new_tensor(QUANTILE_LEVELS))
    index = torch.bucketize(z.contiguous(), knots).sub(1).clamp(0, NUM_QUANTILES - 2)
    expanded = q.unsqueeze(-3).expand(*z.shape, NUM_QUANTILES)
    lo = expanded.gather(-1, index[..., None]).squeeze(-1)
    hi = expanded.gather(-1, (index + 1)[..., None]).squeeze(-1)
    return lo + (hi - lo) * ((z - knots[index]) / (knots[index + 1] - knots[index]))


def finish_balance(layer: MoEFFN, pending, global_load: torch.Tensor) -> torch.Tensor:
    """``MoEFFN._aux_loss`` from a deferred forward's kept terms: the value
    that forward computes with ``balance_load_override = global_load``."""
    p, z = pending
    f = global_load.float() / global_load.sum().clamp_min(1)
    bal = layer.num_experts * (f * p).sum()
    return layer.cfg.balance_loss_coef * bal + layer.cfg.router_z_loss_coef * z


def finish_aux(model: CascadeMoEModel, pending, loads) -> torch.Tensor:
    """The forward's ``aux_loss`` for a deferred-balance forward, summed in
    block order from a float32 zero exactly as ``CascadeMoEModel.forward``."""
    layers = model.moe_layers()
    aux = loads[0].new_zeros((), dtype=torch.float32)
    for layer, kept, load in zip(layers, pending, loads, strict=True):
        aux = aux + finish_balance(layer, kept, load)
    return aux / len(layers)


# ── lane B (role=expert): the same kernels on an ExpertSlices model ──────────


def accelerate_experts(model: CascadeMoEModel) -> CascadeMoEModel:
    """Bind the fast forwards onto a lane-B expert leg's model, after
    :class:`~.expert_training.ExpertSlices` swapped its selected layers in:
    each selected layer gets :func:`selected_moe_forward`, each frozen MoE
    layer :func:`moe_forward`, the conv embed :func:`conv_embed_forward`.

    ``fast_training`` is NOT set: an expert leg keeps the counting pre-pass of
    :func:`~.pyramid_dp.micro_batch_pass` (one micro-batch graph alive at a
    time, the memory its context-length lever was measured at) and the
    routing (``route``, ``_aux_loss``) is the layer's own, called unchanged.
    :func:`accelerate` (lane A) is not touched by this function."""
    from .expert_training import _SelectedPyramidFFN

    for module in model.modules():
        kind = type(module)
        if kind is _SelectedPyramidFFN:
            module.forward = types.MethodType(selected_moe_forward, module)
        elif kind is MoEFFN:
            module.forward = types.MethodType(moe_forward, module)
        elif kind is DilatedConvEmbed:
            module.forward = types.MethodType(conv_embed_forward, module)
    model.fast_experts = True
    return model


def selected_binned_experts(self, x, tok, counts):
    """:func:`binned_experts` for a lane-B selected layer. The bins, the one
    host sync and the one index upload are lane A's; each bin's two matmuls
    go through :class:`~.expert_training._ExpertMatmul` with the bin's
    selected members' compact leaves, so a weight gradient reaches only the
    selected leaves (the frozen canonical rows carry none), exactly as the
    reference dispatch. A bin without a selected member is a plain ``bmm`` on
    frozen rows (input gradient only)."""
    from .expert_training import _ExpertMatmul

    sizes = counts.tolist()                       # the layer's one host sync
    total = sum(sizes)
    if not total:
        return x.new_zeros(0, x.shape[1])
    ranked = sorted((e for e, n in enumerate(sizes) if n), key=lambda e: (-sizes[e], e))
    bins, current = [], []
    for e in ranked:
        if current and 2 * sizes[e] < sizes[current[0]]:
            bins.append(current)
            current = []
        current.append(e)
    bins.append(current)
    pick = self.selected_index                   # canonical row -> leaf index
    n_of = np.asarray(sizes, dtype=np.int64)
    first = np.cumsum(n_of) - n_of
    slot, src, ids, local, leaf, shape = [], [], [], [], [], []
    for members in bins:
        m = np.asarray(members, dtype=np.int64)
        n = n_of[m]
        within = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
        slot.append(np.repeat(np.arange(len(m)) * int(n[0]), n) + within)
        src.append(np.repeat(first[m], n) + within)
        ids.append(m)
        chosen = [(j, pick[e]) for j, e in enumerate(members) if e in pick]
        local.append(np.asarray([j for j, _ in chosen], dtype=np.int64))
        leaf.append(np.asarray([i for _, i in chosen], dtype=np.int64))
        shape.append((len(m), int(n[0]), int(n.sum()), len(chosen)))
    index = torch.from_numpy(np.concatenate([*slot, *src, *ids, *local, *leaf])).to(x.device)
    n_ids = sum(k for k, _, _, _ in shape)
    n_sel = sum(s for _, _, _, s in shape)
    slot_t, src_t = index[:total], index[total:2 * total]
    at = 2 * total
    ids_t, local_t, leaf_t = (index[at:at + n_ids], index[at + n_ids:at + n_ids + n_sel],
                              index[at + n_ids + n_sel:])
    per_bin = [k for k, _, _, _ in shape]
    per_sel = [s for _, _, _, s in shape]
    _, leaf_in, leaf_out = self.slices
    x_bins = x[tok[src_t]].split([n for _, _, n, _ in shape])
    w_in = self.w_in.index_select(0, ids_t).split(per_bin)
    w_out = self.w_out.index_select(0, ids_t).split(per_bin)
    s_in = leaf_in.index_select(0, leaf_t).split(per_sel)
    s_out = leaf_out.index_select(0, leaf_t).split(per_sel)
    local_bins = local_t.split(per_sel)

    def mm(h, frozen, selected, rows):
        frozen = frozen.to(h.dtype)
        if not rows.numel():
            return torch.bmm(h, frozen)
        return _ExpertMatmul.apply(h, frozen, selected.to(h.dtype), rows)

    parts, at = [], 0
    for (k, cap, n, _), xb, wi, wo, si, so, rows_local in zip(
            shape, x_bins, w_in, w_out, s_in, s_out, local_bins, strict=True):
        rows = slot_t[at:at + n]
        buf = xb.new_zeros(k * cap, xb.shape[1]).index_put((rows,), xb).view(k, cap, -1)
        hid = F.gelu(mm(buf, wi, si, rows_local))
        out = mm(hid, wo, so, rows_local)
        parts.append(out.reshape(k * cap, -1)[rows])
        at += n
    out = torch.cat(parts)
    return out.new_zeros(total, out.shape[1]).index_put((src_t,), out)


def selected_moe_forward(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
    """``_SelectedPyramidFFN.forward`` with :func:`selected_binned_experts`:
    the same ``route`` (top-k picks, gate weights), the same stable combine,
    the same ``_aux_loss`` (``balance_load_override`` from the pre-pass) and
    the same differentiable zero on the leaves (zero, never ``None``,
    gradients when no token reaches a selected expert)."""
    N, d = x.shape
    K = self.cfg.top_k
    idx, w, s, logits = self.route(x)
    flat_e = idx.reshape(-1)                                  # (N·K,)
    order = torch.argsort(flat_e, stable=True)
    counts = torch.bincount(flat_e, minlength=self.num_experts)
    tok = order // K
    y_sorted = selected_binned_experts(self, x, tok, counts)
    inv = torch.empty_like(order)
    inv[order] = torch.arange(order.numel(), device=x.device)
    y = y_sorted[inv].view(N, K, d)
    y = (y * w.to(y.dtype).unsqueeze(-1)).sum(dim=1) + self.shared(x)
    self.last_load, self.last_topk = counts.detach(), idx.detach()
    self.last_aux = self._aux_loss(idx, s, logits, seq_len) if self.training else None
    _, wi, wo = self.slices
    return y + 0 * (wi.reshape(-1)[0] + wo.reshape(-1)[0])
