# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4's MoE experts, rank-local with the shared expert fused last, as one op call. Its route is moe_topk's
on sglang's ``AiterRunnerCore.run`` (``moe_topk/dsv4_moe_experts_route.py``), which offers DeepSeek-V4.1-Flash's
target call to this op before ``fused_moe``."""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.sglang.layers.dsv4_moe_experts.contract import DEEPSEEK_V4_MOE_EXPERTS

__all__ = ["deepseek_v4_moe_experts"]


@api(DEEPSEEK_V4_MOE_EXPERTS)
def deepseek_v4_moe_experts(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    swiglu_limit,
    out=None,  # the caller's output buffer; None: dispatch allocates it
): ...
