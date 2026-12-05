# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.mhc_pre_torch_prefill.contract import MHC_PRE_TORCH_PREFILL
from aklr.plugins.sglang.layers.mhc_torch.api import mhc_pre_torch
from aklr.plugins.sglang.layers.mhc_torch.contract import MAX_TOKENS

__all__ = ["mhc_pre_torch_prefill"]


@api(MHC_PRE_TORCH_PREFILL)
def mhc_pre_torch_prefill(
    residual,
    proj_weight,
    mix_scale,
    mix_bias,
    *,
    rms_eps=1e-6,
    pre_eps=1e-6,
    sinkhorn_eps=1e-6,
    post_multiplier=1.0,
    sinkhorn_iters=20,
    norm_eps=1e-6,
): ...


# sglang's mHC pre where neither aiter's nor TileLang's is on: _mhc_pre_dispatch reads it from the
# module at every call, in a decode step's graph capture as in an eager prefill
@sglang_route("sglang.kernels.ops.layernorm.mhc._mhc_pre_torch", versions=("0.5.22", "0.5.23"))
def _mhc_pre_torch(
    residual,
    fn,
    hc_scale,
    hc_base,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
):
    """The mixes and the layer input as one op call, returned in sglang's order (post, comb,
    layer_input): a decode step's tokens to mhc_pre_torch@1.0, a prefill's to
    mhc_pre_torch_prefill@1.0."""
    op = mhc_pre_torch if residual.shape[0] <= MAX_TOKENS else mhc_pre_torch_prefill
    return op(
        residual,
        fn,
        hc_scale,
        hc_base,
        rms_eps=rms_eps,
        pre_eps=hc_pre_eps,
        sinkhorn_eps=hc_sinkhorn_eps,
        post_multiplier=hc_post_mult_value,
        sinkhorn_iters=sinkhorn_repeat,
    )
