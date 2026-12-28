# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools

from aklr.core.contract.baseline import OpBaseline

__all__ = ["DeepseekV4MoeExpertsBaseline"]


@functools.cache
def _shared_column(topk, device):
    """[topk] bools, true at the last column: where the engine's ids hold the shared expert."""
    import torch

    return torch.arange(topk, device=device) == topk - 1


class DeepseekV4MoeExpertsBaseline(OpBaseline):
    def baseline(
        self,
        *,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        w1_scale,
        w2_scale,
        swiglu_limit,
        out=None,
    ):
        """What sglang 1.0.0 runs for these experts with AKLR's plugin on (moe_topk's route on
        AiterRunnerCore.run): AKLR's fused_moe where a kernel of it is served, else aiter's fused_moe as
        AiterRunnerCore.run calls it for DeepSeek-V4.1 on gfx950 (interleaved gate and up, the clamped SwiGLU,
        fp8 activations, sglang's sorting policy and small-batch sort). Both take the ids as the engine hands
        them: the shared expert, number n_routed, in the last column, set here in one launch."""
        import torch

        from aklr.core.runtime.dispatch import FallbackReason
        from aklr.plugins.aiter.provider.fused_moe.api import fused_moe

        n_routed = w1.shape[0] - 1
        ids = torch.where(_shared_column(topk_ids.shape[-1], topk_ids.device), n_routed, topk_ids)
        result = fused_moe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=ids,
            activation="silu",
            quant_type="per_1x32",
            doweight_stage1=False,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            swiglu_limit=swiglu_limit,
            gate_mode="interleave",
        )
        if isinstance(result, FallbackReason):
            result = _aiter_fused_moe(
                hidden_states, w1, w2, topk_weights, ids, w1_scale, w2_scale, swiglu_limit
            )
        return {"out": result}


def _aiter_fused_moe(hidden_states, w1, w2, topk_weights, topk_ids, w1_scale, w2_scale, swiglu_limit):
    """aiter's fused_moe with the arguments AiterRunnerCore.run passes for this call: no bias, no activation
    scale, no padding (the contract's weights have none), aiter's own output buffer."""
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import fused_moe
    from aiter.ops.flydsl.moe_common import GateMode
    from sglang.kernels.ops.moe.moe_sorting_small import apply_aiter_small_moe_sort_patch
    from sglang.srt.layers.moe.moe_runner import aiter as runner

    apply_aiter_small_moe_sort_patch()  # as AiterRunnerCore.__init__ does
    return fused_moe(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        topk_weight=topk_weights,
        topk_ids=topk_ids,
        quant_type=QuantType.per_1x32,
        activation=ActivationType.Silu,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        doweight_stage1=False,
        gate_mode=GateMode.INTERLEAVE.value,
        swiglu_limit=swiglu_limit,
        moe_sorting_dispatch_policy=runner._MOE_SORTING_DISPATCH_POLICY,
        quant_dtype_a=dtypes.fp8,
    )
