"""Starting point for mhc_pre_torch_prefill: the kernel AKLR serves for mhc_pre_torch@1.0 (a decode step's tokens,
mhc_pre_torch_hidden_size4096 of aklr/plugins/sglang/layers/mhc_torch), with more token groups for a prefill's
thousands of tokens. mHC pre (sglang's _mhc_pre_torch) in two Triton launches.

Launch A (_proj_partial): split-K projection of the flattened bf16 streams [T, 16384] onto the 24 fp32 projection
rows with tl.dot (fp32, ieee), plus the partial sum of squares, written per (token, K block) as one 32-float row of
a workspace (columns 0..23 the dot, column 24 the sum of squares). Each program holds one K block of the weight and
walks a strided set of 16-token chunks.

Launch B (_finish): per token, a fixed-order reduction of the partials (deterministic), the RMS scale, the pre and
post sigmoids, the softmax plus Sinkhorn normalizations of the 4x4 combination mix in registers (one hardware
reciprocal per row or column sum), the post/comb
stores, and the pre-weighted sum of the four streams (layer_input) over a block of the hidden dimension.
"""

import functools

import torch
import triton
import triton.language as tl

_H = 4096
_K = 4 * _H


@triton.jit
def _proj_partial(res, w, part, T, NCHUNK, K: tl.constexpr, NKB: tl.constexpr, BT: tl.constexpr,
                  BK: tl.constexpr, TG: tl.constexpr):
    tg = tl.program_id(0)
    kb = tl.program_id(1)
    offs_k = kb * BK + tl.arange(0, BK)
    offs_n = tl.arange(0, 32)
    # weight-stationary: this K block of the 24 projection rows is read once and reused for every token chunk
    wt = tl.load(w + offs_n[None, :] * K + offs_k[:, None], mask=offs_n[None, :] < 24, other=0.0)
    for c in range(tg, NCHUNK, TG):
        offs_t = c * BT + tl.arange(0, BT)
        tmask = offs_t < T
        x = tl.load(res + offs_t[:, None] * K + offs_k[None, :], mask=tmask[:, None], other=0.0).to(tl.float32)
        acc = tl.dot(x, wt, input_precision="ieee")
        s = tl.sum(x * x, axis=1)
        acc = tl.where(offs_n[None, :] == 24, s[:, None], acc)
        tl.store(part + (offs_t[:, None] * NKB + kb) * 32 + offs_n[None, :], acc, mask=tmask[:, None])


@triton.jit
def _rcp(x):
    # v_rcp_f32 (1 ulp): the precise fp32 divide expands to a div_scale/div_fmas chain that serializes on VCC
    return tl.inline_asm_elementwise("v_rcp_f32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _finish(res, part, scale, bias, post_mix, comb_mix, layer_input, rms_eps, pre_eps, sk_eps, post_mult,
            NKB: tl.constexpr, ITERS: tl.constexpr, H: tl.constexpr, BH: tl.constexpr):
    t = tl.program_id(0)
    hb = tl.program_id(1)
    i4 = tl.arange(0, 4)
    offs_h = hb * BH + tl.arange(0, BH)
    x = tl.load(res + t * 4 * H + i4[:, None] * H + offs_h[None, :]).to(tl.float32)

    kk = tl.arange(0, NKB)
    base = part + (t * NKB + kk) * 32
    mpre = tl.sum(tl.load(base[:, None] + i4[None, :]), axis=0)
    mpost = tl.sum(tl.load(base[:, None] + 4 + i4[None, :]), axis=0)
    ss = tl.sum(tl.load(base + 24), axis=0)

    r = 1.0 / tl.sqrt(ss / (4 * H) + rms_eps)
    s0 = tl.load(scale)
    s1 = tl.load(scale + 1)
    s2 = tl.load(scale + 2)
    pre = tl.sigmoid(mpre * r * s0 + tl.load(bias + i4)) + pre_eps
    li = tl.sum(pre[:, None] * x, axis=0)
    tl.store(layer_input + t * H + offs_h, li.to(tl.bfloat16))

    if hb == 0:
        post = post_mult * tl.sigmoid(mpost * r * s1 + tl.load(bias + 4 + i4))
        tl.store(post_mix + t * 4 + i4, post)
        mcomb = tl.sum(tl.load(base[:, None, None] + 8 + i4[None, :, None] * 4 + i4[None, None, :]), axis=0)
        c = mcomb * (r * s2) + tl.load(bias + 8 + i4[:, None] * 4 + i4[None, :])
        c = tl.exp(c - tl.max(c, axis=1)[:, None])
        c = c * _rcp(tl.sum(c, axis=1))[:, None] + sk_eps
        c = c * _rcp(tl.sum(c, axis=0) + sk_eps)[None, :]
        for _ in tl.static_range(ITERS - 1):
            c = c * _rcp(tl.sum(c, axis=1) + sk_eps)[:, None]
            c = c * _rcp(tl.sum(c, axis=0) + sk_eps)[None, :]
        tl.store(comb_mix + t * 16 + i4[:, None] * 4 + i4[None, :], c)


@functools.cache
def _config(n_tokens):
    # (BT, BK, warps_a, BH, warps_b, TG, stages_a): raced offline at n_tokens 48, 156, 249 for the decode kernel;
    # a prefill's chunks are many, so up to 32 token groups share each K block of the weight, not 4
    return 16, 128, 2, 4096, 4, min(32, triton.cdiv(n_tokens, 16)), 2


def run(
    *,
    residual,
    proj_weight,
    mix_scale,
    mix_bias,
    rms_eps,
    pre_eps,
    sinkhorn_eps,
    post_multiplier,
    sinkhorn_iters,
    norm_eps,
    post_mix,
    comb_mix,
    layer_input,
):
    T = residual.shape[0]
    BT, BK, wa, BH, wb, TG, sa = _config(T)
    NKB = _K // BK
    part = torch.empty(T * NKB * 32, dtype=torch.float32, device=residual.device)
    _proj_partial[(TG, NKB)](residual, proj_weight, part, T, triton.cdiv(T, BT), _K, NKB, BT, BK, TG,
                                 num_warps=wa, num_stages=sa)
    _finish[(T, _H // BH)](residual, part, mix_scale, mix_bias, post_mix, comb_mix, layer_input,
                           rms_eps, pre_eps, sinkhorn_eps, post_multiplier,
                           NKB, int(sinkhorn_iters), _H, BH, num_warps=wb)
