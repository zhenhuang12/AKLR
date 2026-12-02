"""Starting point for fp8_mqa_logits: aiter's Triton kernel (aiter/ops/triton/_triton_kernels/attention/
fp8_mqa_logits.py, MIT) with the launch aiter gives it on gfx942. One program per query row walks the row's
window in tiles of BLOCK_KV keys: an fp8 dot of the row's heads with the tile, the key scales, relu, the head
weights, and the sum over heads stored into the row's logits. The queries and keys are read in the fp8 format
the call holds them in (FNUZ on gfx942), which is the format the arch's fp8 MFMA reads."""

import triton
import triton.language as tl

BLOCK_KV = 64


@triton.jit
def _fp8_mqa_logits_kernel(
    q_ptr,
    kv_ptr,
    kv_scales_ptr,
    weights_ptr,
    cu_start_ptr,
    cu_end_ptr,
    logits_ptr,
    n_k,
    stride_q_s: tl.int64,
    stride_kv_s: tl.int64,
    stride_w_s: tl.int64,
    stride_logits_s: tl.int64,
    NUM_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # the last rows first: they have the longest windows in a prefill
    row = tl.num_programs(0) - tl.program_id(0) - 1
    heads = tl.arange(0, NUM_HEADS)[:, None]
    dims = tl.arange(0, HEAD_SIZE)
    q = tl.load(q_ptr + row * stride_q_s + heads * HEAD_SIZE + dims[None, :], cache_modifier=".cg")
    w = tl.load(weights_ptr + row * stride_w_s + heads, cache_modifier=".cg").to(tl.float32)
    start = tl.maximum(tl.load(cu_start_ptr + row), 0)
    end = tl.minimum(tl.load(cu_end_ptr + row), n_k)
    n_full = (end - start) // BLOCK * BLOCK
    cols = tl.arange(0, BLOCK) + start
    kv_ptrs = kv_ptr + cols[None, :] * stride_kv_s + dims[:, None]
    scale_ptrs = kv_scales_ptr + cols
    logits_ptrs = logits_ptr + row * stride_logits_s + cols
    for _ in tl.range(0, n_full, BLOCK):
        scores = tl.dot(q, tl.load(kv_ptrs)) * tl.load(scale_ptrs)[None, :]
        tl.store(logits_ptrs, tl.sum(tl.maximum(scores, 0.0) * w, axis=0))
        kv_ptrs += BLOCK * stride_kv_s
        scale_ptrs += BLOCK
        logits_ptrs += BLOCK
        cols += BLOCK
    # the window's last, partial tile
    live = cols < end
    scores = tl.dot(q, tl.load(kv_ptrs, mask=live[None, :], other=0.0))
    scores = scores * tl.load(scale_ptrs, mask=live, other=0.0)[None, :]
    tl.store(logits_ptrs, tl.sum(tl.maximum(scores, 0.0) * w, axis=0), mask=live)


def run(*, q, kv, kv_scales, weights, cu_starts, cu_ends, logits, no_values=None):
    n_q, n_heads, head_size = q.shape
    _fp8_mqa_logits_kernel[(n_q,)](
        q,
        kv,
        kv_scales,
        weights,
        cu_starts,
        cu_ends,
        logits,
        kv.shape[0],
        q.stride(0),
        kv.stride(0),
        weights.stride(0),
        logits.stride(0),
        NUM_HEADS=n_heads,
        HEAD_SIZE=head_size,
        BLOCK=BLOCK_KV,
        num_warps=4,
        num_stages=1,
        waves_per_eu=2,
        matrix_instr_nonkdim=16 if n_q <= 1024 else 32,
    )
    return logits.new_empty(0) if no_values is None else no_values
