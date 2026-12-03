# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.22 and 0.5.23 run for mHC pre where aiter's mHC is off (every HIP arch but
gfx950): torch ops, one launch each. A call is about 170 of them, the 20 Sinkhorn normalizations
alone 39 aten::sum, 39 aten::add and 39 aten::div of a [tokens, 4, 4] tensor."""

from __future__ import annotations

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MhcPreTorchBaseline"]


class MhcPreTorchBaseline(OpBaseline):
    def baseline(
        self,
        *,
        residual,
        proj_weight,
        mix_scale,
        mix_bias,
        rms_eps=1e-6,
        pre_eps=1e-6,
        sinkhorn_eps=1e-6,
        post_multiplier=1.0,
        sinkhorn_iters=20,
        norm_weight=None,
        norm_eps=1e-6,
        post_mix=None,
        comb_mix=None,
        layer_input=None,
    ):
        """sglang's _mhc_pre_torch, statement for statement; it returns the outputs in the
        contract's order."""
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
        layer_input = (pre.unsqueeze(-1) * residual.float()).sum(dim=1).to(residual.dtype)
        return {"post_mix": post.unsqueeze(-1), "comb_mix": comb, "layer_input": layer_input}
