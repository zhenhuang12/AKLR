"""sparse_mla_verify_fnuz@1.0 on gfx942: sglang's DSA sparse MLA on float8_e4m3fnuz.

Each head of each token attends the KV pool rows (512 latent values, then rope_dim RoPE values: 64, or
none on GLM-5.3-Flash) its
token's top-k slots name (-1: none) with scores q . row * sm_scale, on the fp8 values as held;
the output is the softmax-weighted sum of the rows' latent parts, 0 for a token that reads no row.
A plain starting kernel: one program per token and block of heads, an online softmax over blocks
of top-k slots, fp8 values widened to bf16 (exactly) for the matrix products, fp32 accumulation.
"""

import torch
import triton
import triton.language as tl

LATENT = 512


@triton.jit
def _sparse_mla_fnuz(
    Q,
    KV,
    IDX,
    OUT,
    scale,
    topk,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    LAT: tl.constexpr,
    RP: tl.constexpr,
    HAS_ROPE: tl.constexpr,
):
    token = tl.program_id(0)
    hb = tl.program_id(1)
    width: tl.constexpr = LAT + RP if HAS_ROPE else LAT
    heads = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    hmask = heads < HEADS
    d = tl.arange(0, LAT)
    qrow = (token.to(tl.int64) * HEADS + heads) * width
    q = tl.load(Q + qrow[:, None] + d[None, :], mask=hmask[:, None], other=0.0).to(tl.float32).to(tl.bfloat16)
    if HAS_ROPE:
        r = tl.arange(0, RP)
        qr = tl.load(Q + qrow[:, None] + LAT + r[None, :], mask=hmask[:, None], other=0.0).to(tl.float32).to(tl.bfloat16)

    m = tl.full((BLOCK_H,), float("-inf"), tl.float32)
    l = tl.zeros((BLOCK_H,), tl.float32)
    acc = tl.zeros((BLOCK_H, LAT), tl.float32)
    kk = tl.arange(0, BLOCK_K)
    for start in range(0, topk, BLOCK_K):
        pos = start + kk
        slot = tl.load(IDX + token.to(tl.int64) * topk + pos, mask=pos < topk, other=-1)
        valid = slot >= 0
        row = tl.where(valid, slot, 0).to(tl.int64) * width
        kv = tl.load(KV + row[:, None] + d[None, :], mask=valid[:, None], other=0.0).to(tl.float32).to(tl.bfloat16)
        s = tl.dot(q, tl.trans(kv))
        if HAS_ROPE:
            kr = tl.load(KV + row[:, None] + LAT + r[None, :], mask=valid[:, None], other=0.0).to(tl.float32).to(tl.bfloat16)
            s += tl.dot(qr, tl.trans(kr))
        s = s * scale
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m - m_safe)
        p = tl.exp(s - m_safe[:, None])
        l = l * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kv)
        m = m_new
    out = tl.where(l[:, None] > 0, acc / tl.where(l > 0, l, 1.0)[:, None], 0.0)
    orow = (token.to(tl.int64) * HEADS + heads) * LAT
    tl.store(OUT + orow[:, None] + d[None, :], out.to(tl.bfloat16), mask=hmask[:, None])


def run(*, q, kv_cache, topk_indices, sm_scale, native, rope_dim, output):
    """Writes ``output`` [n_tokens, n_heads, 512] bf16; ``native`` names the sglang kernel the call
    replaces and does not change the result. Rows are addressed with 64-bit offsets: an MI300X rank's
    pool is 8589056 rows of 512 bytes, past 32 bits."""
    tokens, heads, width = q.shape
    assert width == LATENT + rope_dim and kv_cache.shape[-1] == width
    assert q.dtype == torch.float8_e4m3fnuz and kv_cache.dtype == torch.float8_e4m3fnuz
    if tokens == 0:
        return
    topk = topk_indices.shape[-1]
    block_h = 16
    grid = (tokens, triton.cdiv(heads, block_h))
    _sparse_mla_fnuz[grid](
        q,
        kv_cache,
        topk_indices,
        output,
        float(sm_scale),
        topk,
        HEADS=heads,
        BLOCK_H=block_h,
        BLOCK_K=32,
        LAT=LATENT,
        RP=max(rope_dim, 16),
        HAS_ROPE=rope_dim > 0,
        num_warps=4,
    )
