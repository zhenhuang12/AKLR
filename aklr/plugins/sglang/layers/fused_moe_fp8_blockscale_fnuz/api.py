# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.sglang.layers.fused_moe_fp8_blockscale_fnuz.contract import FUSED_MOE_FP8_BLOCKSCALE_FNUZ

__all__ = ["fused_moe_fp8_blockscale_fnuz"]


@api(FUSED_MOE_FP8_BLOCKSCALE_FNUZ)
def fused_moe_fp8_blockscale_fnuz(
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
): ...
