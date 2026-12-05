# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.sglang.layers.mhc_torch.contract import MHC_PRE_TORCH

__all__ = ["mhc_pre_torch"]

# the route of sglang's _mhc_pre_torch is in aklr.plugins.sglang.layers.mhc_pre_torch_prefill.api, which
# hands a decode step's tokens to this op and a prefill's to mhc_pre_torch_prefill@1.0


@api(MHC_PRE_TORCH)
def mhc_pre_torch(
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
