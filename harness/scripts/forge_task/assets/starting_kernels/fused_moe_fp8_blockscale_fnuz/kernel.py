"""Starting point for fused_moe_fp8_blockscale_fnuz: the routed experts of an fp8 MoE at a scale per 128 x 128
block on gfx942's e4m3fnuz, in two Triton grouped GEMMs over the (token, slot) pairs sorted by expert.

- Routing, in torch: global expert ids to w1's slots through expert_mask (another rank's expert is dropped), the
  pairs sorted by expert and each expert's run padded to BLOCK_M rows, at an upper bound of the block count so
  that nothing waits on the host.
- The input, in torch: hidden_states in bf16, each 1 x 128 group in e4m3fnuz at a scale of its amax / 240.
- Stage 1: per block of an expert's rows and 128 intermediate columns, gate and up from w1 (fp8 dot, the
  activation's group scale times w1's 128 x 128 block scale), the SiLU clamp when given, silu(gate) * up, rounded
  to bf16 and requantized in the epilogue: 128 columns are exactly one quantization group.
- Stage 2: per block of rows and 128 output columns, the down projection from w2, times each pair's routing
  weight, added with atomics into an fp32 sum per token, cast to the output's dtype at the end.

The weights are read as sglang holds them for aiter (shuffle_weight's 16 x 16 tiles, 16-byte vectors): the element
at row n, column k of an expert's [N, K] matrix is at
(n // 16) * 16 * K + (k // 32) * 512 + ((k % 32) // 16) * 256 + (n % 16) * 16 + k % 16."""

import torch
import triton
import triton.language as tl

GROUP = 128
FNUZ_MAX = 240.0
BLOCK_M = 64


@triton.jit
def _shuffled_tile(w_ptr, offs_n, offs_k, K):
    # a (BLOCK_K, BLOCK_N) tile of w^T, w [N, K] in shuffle_weight's 16 x 16 tiles
    n = offs_n[None, :]
    k = offs_k[:, None]
    off = (n // 16) * 16 * K + (k // 32) * 512 + ((k % 32) // 16) * 256 + (n % 16) * 16 + (k % 16)
    return tl.load(w_ptr + off)


@triton.jit
def _stage1_kernel(
    xq_ptr,
    xs_ptr,
    w1_ptr,
    w1s_ptr,
    rows_ptr,
    block_expert_ptr,
    hq_ptr,
    hs_ptr,
    limit_ptr,
    TOPK: tl.constexpr,
    MODEL_DIM: tl.constexpr,
    INTER_DIM: tl.constexpr,
    HAS_LIMIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)
    expert = tl.load(block_expert_ptr + pid_b)
    if expert < 0:
        return
    offs_m = pid_b * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = tl.load(rows_ptr + offs_m)
    live = rows >= 0
    token = tl.where(live, rows // TOPK, 0).to(tl.int64)
    offs_k = tl.arange(0, 128)
    offs_n = pid_n * 128 + tl.arange(0, 128)
    K_BLOCKS: tl.constexpr = MODEL_DIM // 128
    w1_e = w1_ptr + expert.to(tl.int64) * (2 * INTER_DIM * MODEL_DIM)
    w1s_e = w1s_ptr + expert.to(tl.int64) * ((2 * INTER_DIM // 128) * K_BLOCKS)
    up_row: tl.constexpr = INTER_DIM // 128
    acc_g = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
    for kb in range(0, K_BLOCKS):
        a = tl.load(xq_ptr + token[:, None] * MODEL_DIM + kb * 128 + offs_k[None, :], mask=live[:, None], other=0.0)
        a_s = tl.load(xs_ptr + token * K_BLOCKS + kb, mask=live, other=0.0)
        bg = _shuffled_tile(w1_e, offs_n, kb * 128 + offs_k, MODEL_DIM)
        bu = _shuffled_tile(w1_e, INTER_DIM + offs_n, kb * 128 + offs_k, MODEL_DIM)
        sg = tl.load(w1s_e + pid_n * K_BLOCKS + kb)
        su = tl.load(w1s_e + (up_row + pid_n) * K_BLOCKS + kb)
        acc_g += tl.dot(a, bg) * (a_s[:, None] * sg)
        acc_u += tl.dot(a, bu) * (a_s[:, None] * su)
    if HAS_LIMIT:
        limit = tl.load(limit_ptr)
        acc_g = tl.minimum(acc_g, limit)
        acc_u = tl.minimum(tl.maximum(acc_u, -limit), limit)
    h = acc_g / (1.0 + tl.exp(-acc_g)) * acc_u
    h = h.to(tl.bfloat16).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(h), axis=1) / 240.0, 1.1754943508222875e-38)
    q = (h / scale[:, None]).to(hq_ptr.dtype.element_ty)
    offs_m64 = offs_m.to(tl.int64)
    tl.store(hq_ptr + offs_m64[:, None] * INTER_DIM + offs_n[None, :], q)
    tl.store(hs_ptr + offs_m64 * (INTER_DIM // 128) + pid_n, scale)


@triton.jit
def _stage2_kernel(
    hq_ptr,
    hs_ptr,
    w2_ptr,
    w2s_ptr,
    rows_ptr,
    block_expert_ptr,
    topk_weights_ptr,
    acc_ptr,
    TOPK: tl.constexpr,
    MODEL_DIM: tl.constexpr,
    INTER_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_n = tl.program_id(1)
    expert = tl.load(block_expert_ptr + pid_b)
    if expert < 0:
        return
    offs_m = pid_b * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_m64 = offs_m.to(tl.int64)
    rows = tl.load(rows_ptr + offs_m)
    live = rows >= 0
    offs_k = tl.arange(0, 128)
    offs_n = pid_n * 128 + tl.arange(0, 128)
    K_BLOCKS: tl.constexpr = INTER_DIM // 128
    w2_e = w2_ptr + expert.to(tl.int64) * (MODEL_DIM * INTER_DIM)
    w2s_e = w2s_ptr + expert.to(tl.int64) * ((MODEL_DIM // 128) * K_BLOCKS)
    acc = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
    for kb in range(0, K_BLOCKS):
        a = tl.load(hq_ptr + offs_m64[:, None] * INTER_DIM + kb * 128 + offs_k[None, :])
        a_s = tl.load(hs_ptr + offs_m64 * K_BLOCKS + kb)
        b = _shuffled_tile(w2_e, offs_n, kb * 128 + offs_k, INTER_DIM)
        s = tl.load(w2s_e + pid_n * K_BLOCKS + kb)
        acc += tl.dot(a, b) * (a_s[:, None] * s)
    safe = tl.where(live, rows, 0).to(tl.int64)
    weight = tl.load(topk_weights_ptr + safe, mask=live, other=0.0)
    acc = acc * weight[:, None]
    token = safe // TOPK
    tl.atomic_add(acc_ptr + token[:, None] * MODEL_DIM + offs_n[None, :], acc, mask=live[:, None], sem="relaxed")


def _route(topk_ids, expert_mask, n_experts, block_m):
    """The (token, slot) pairs, as flat indices into topk_ids, sorted by w1's slot and padded per expert to
    block_m rows (-1 pads), and each block's expert (-1 past the last), at an upper bound of the block count."""
    ids = topk_ids.reshape(-1).long()
    if expert_mask is not None:
        local = expert_mask.long()
        slot = local.cumsum(0) - 1
        ids = torch.where(local[ids] == 1, slot[ids], torch.full_like(ids, -1))
    # no host sync and no copy from the host: the call is timed inside a CUDA graph capture
    device = ids.device
    n_pairs = ids.numel()
    max_blocks = triton.cdiv(n_pairs, block_m) + n_experts
    size = max_blocks * block_m
    keyed = torch.where(ids >= 0, ids, torch.full_like(ids, n_experts))
    order = torch.argsort(keyed, stable=True)
    sorted_e = keyed[order]
    counts = torch.zeros(n_experts + 1, dtype=torch.long, device=device)
    counts.scatter_add_(0, keyed, torch.ones_like(keyed))
    counts = counts[:n_experts]
    blocks = (counts + block_m - 1) // block_m
    block_end = torch.cumsum(blocks, 0)
    block_start = block_end - blocks
    pair_start = torch.cumsum(counts, 0) - counts
    live = sorted_e < n_experts
    e = sorted_e.clamp(max=n_experts - 1)
    position = torch.arange(n_pairs, device=device) - pair_start[e]
    # a pair of another rank goes to the dump slot past the end
    dest = torch.where(live, block_start[e] * block_m + position, torch.full_like(position, size))
    rows = torch.full((size + 1,), -1, dtype=torch.int32, device=device)
    rows.scatter_(0, dest, order.to(torch.int32))
    block_expert = torch.searchsorted(block_end, torch.arange(max_blocks, device=device), right=True)
    block_expert = torch.where(block_expert < n_experts, block_expert, torch.full_like(block_expert, -1))
    return rows[:size], block_expert.to(torch.int32), max_blocks


def _quantize(x):
    """x in bf16, each 1 x 128 group in e4m3fnuz at a scale of its amax / 240."""
    groups = x.bfloat16().float().unflatten(-1, (-1, GROUP))
    scale = (groups.abs().amax(-1, keepdim=True) / FNUZ_MAX).clamp(min=torch.finfo(torch.float32).tiny)
    q = (groups / scale).to(torch.float8_e4m3fnuz).flatten(-2)
    return q.contiguous(), scale.squeeze(-1).contiguous()


def run(
    *,
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    expert_mask=None,
    swiglu_limit=None,
    out_dtype=None,
    out=None,
):
    n_tokens, model_dim = hidden_states.shape
    n_experts, gate_up_rows, _ = w1.shape
    inter_dim = gate_up_rows // 2
    topk = topk_ids.shape[1]
    if out is None:
        out = torch.empty((n_tokens, model_dim), dtype=out_dtype or hidden_states.dtype, device=hidden_states.device)
    rows, block_expert, max_blocks = _route(topk_ids, expert_mask, n_experts, BLOCK_M)
    xq, xs = _quantize(hidden_states)
    hq = torch.empty((max_blocks * BLOCK_M, inter_dim), dtype=torch.float8_e4m3fnuz, device=out.device)
    hs = torch.empty((max_blocks * BLOCK_M, inter_dim // GROUP), dtype=torch.float32, device=out.device)
    # the bound in a device buffer, filled on the device: a tensor is never read back to the host
    if isinstance(swiglu_limit, torch.Tensor):
        limit = swiglu_limit.reshape(1).to(device=out.device, dtype=torch.float32)
    else:
        limit = torch.full((1,), float(swiglu_limit or 0.0), dtype=torch.float32, device=out.device)
    _stage1_kernel[(max_blocks, inter_dim // GROUP)](
        xq,
        xs,
        w1,
        w1_scale.contiguous(),
        rows,
        block_expert,
        hq,
        hs,
        limit,
        TOPK=topk,
        MODEL_DIM=model_dim,
        INTER_DIM=inter_dim,
        HAS_LIMIT=swiglu_limit is not None,
        BLOCK_M=BLOCK_M,
        num_warps=8,
        num_stages=2,
    )
    acc = torch.zeros((n_tokens, model_dim), dtype=torch.float32, device=out.device)
    _stage2_kernel[(max_blocks, model_dim // GROUP)](
        hq,
        hs,
        w2,
        w2_scale.contiguous(),
        rows,
        block_expert,
        topk_weights.reshape(-1).float().contiguous(),
        acc,
        TOPK=topk,
        MODEL_DIM=model_dim,
        INTER_DIM=inter_dim,
        BLOCK_M=BLOCK_M,
        num_warps=4,
        num_stages=2,
    )
    out.copy_(acc)
