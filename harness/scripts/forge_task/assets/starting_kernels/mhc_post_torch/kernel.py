"""Starting point for mhc_post_torch: sglang's _mhc_post_torch fused into one Triton launch.

out[t, j, h] = post_mix[t, j] * x[t, h] + sum_i comb_mix[t, i, j] * residual[t, i, h], in float32 and rounded once
to bfloat16, as sglang's type_as(x) rounds. One program a token and a block of the hidden dimension: it reads the
layer output's block, the four streams' blocks and the token's 4 + 16 mixes, and writes the four new streams'
blocks. The incumbent broadcasts a float32 [tokens, 4, 4, hidden] product and sums it, which at a prefill chunk is
gigabytes of traffic; this reads and writes each element once."""

import triton
import triton.language as tl


@triton.jit
def _mhc_post(x, res, post, comb, out, H: tl.constexpr, BH: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    offs_h = tl.program_id(1) * BH + tl.arange(0, BH)
    hmask = offs_h < H
    i4 = tl.arange(0, 4)
    xv = tl.load(x + t * H + offs_h, mask=hmask, other=0.0).to(tl.float32)
    r = tl.load(res + t * 4 * H + i4[:, None] * H + offs_h[None, :], mask=hmask[None, :], other=0.0).to(tl.float32)
    p = tl.load(post + t * 4 + i4)
    c = tl.load(comb + t * 16 + i4[:, None] * 4 + i4[None, :])
    acc = p[:, None] * xv[None, :] + tl.sum(c[:, :, None] * r[:, None, :], axis=0)
    tl.store(out + t * 4 * H + i4[:, None] * H + offs_h[None, :], acc.to(out.dtype.element_ty), mask=hmask[None, :])


def run(*, x, residual, post_mix, comb_mix, out):
    n_tokens, hidden = x.shape
    if n_tokens == 0:
        return
    block_h = min(1024, triton.next_power_of_2(hidden))
    _mhc_post[(n_tokens, triton.cdiv(hidden, block_h))](
        x, residual, post_mix, comb_mix, out, hidden, block_h, num_warps=4
    )
