"""Starting point for mhc_pre_torch: the op in torch as sglang's _mhc_pre_torch computes it, written into the
call's outputs. It is the incumbent's arithmetic and its cost, about 170 short launches a call (the 20 Sinkhorn
normalizations of the [tokens, 4, 4] mixes are 39 sums, 39 adds and 39 divides), so every launch a kernel of the
schema's language takes over is the campaign's gain. aiter's HIP kernel of the same op (aiter/ops/mhc.py and
csrc/kernels/mhc_kernels.cu, MIT) is a design to read: one launch for the projection and the mixes' statistics,
one for the mixes and the layer input."""

import torch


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
    n_tokens, streams, _ = residual.shape
    flat = residual.view(n_tokens, -1).float()
    rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + rms_eps)
    mixes = torch.nn.functional.linear(flat, proj_weight) * rsqrt
    pre = torch.sigmoid(mixes[:, :streams] * mix_scale[0] + mix_bias[:streams]) + pre_eps
    post = post_multiplier * torch.sigmoid(
        mixes[:, streams : 2 * streams] * mix_scale[1] + mix_bias[streams : 2 * streams]
    )
    comb = mixes[:, 2 * streams :].view(n_tokens, streams, streams) * mix_scale[2]
    comb = comb + mix_bias[2 * streams :].view(streams, streams)
    comb = comb.softmax(-1) + sinkhorn_eps
    comb = comb / (comb.sum(-2, keepdim=True) + sinkhorn_eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + sinkhorn_eps)
        comb = comb / (comb.sum(-2, keepdim=True) + sinkhorn_eps)
    post_mix.copy_(post.unsqueeze(-1))
    comb_mix.copy_(comb)
    layer_input.copy_((pre.unsqueeze(-1) * residual.float()).sum(dim=1))
