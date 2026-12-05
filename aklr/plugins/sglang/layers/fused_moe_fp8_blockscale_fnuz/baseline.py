# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.22 runs on MI300X for an fp8 MoE layer at a scale per 128 x 128 block (GLM-5.3-Flash
FP8 under expert parallelism): aiter's ``fused_moe`` with silu, ``QuantType.per_128x128``, separated gate
and up rows, GLM-5.3-Flash's SiLU clamp (swiglu_limit) when given, the experts as sglang holds them for aiter."""

from __future__ import annotations

from aklr.core.contract.baseline import OpBaseline

__all__ = ["FusedMoeFp8BlockscaleFnuzBaseline"]


class FusedMoeFp8BlockscaleFnuzBaseline(OpBaseline):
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
        expert_mask=None,
        swiglu_limit=None,
        out_dtype=None,
        out=None,
    ):
        """aiter's fused_moe as sglang's aiter runner calls it, into ``out`` when given."""
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe

        result = fused_moe(
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            expert_mask=expert_mask,
            activation=ActivationType.Silu,
            quant_type=QuantType.per_128x128,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            swiglu_limit=swiglu_limit,
            dtype=out_dtype if out is None else out.dtype,
            output=out,
        )
        return {"out": result}
