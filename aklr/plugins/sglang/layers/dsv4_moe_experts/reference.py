# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch.nn.functional as F

from aklr.core.contract.reference import OpReference
from aklr.plugins.aiter.provider.fused_moe.reference import mxfp4_weight, mxfp8

__all__ = ["DeepseekV4MoeExpertsReference"]


class DeepseekV4MoeExpertsReference(OpReference):
    def reference(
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
        **_,
    ):
        """Each token through its routed experts and the shared one, weighted by its routing weights, summed.

        The last column is the shared expert, the one after the routed ones, whatever topk_ids holds there. Both
        stages' activations are rounded to MXFP8 per 1 x 32, the gated product to hidden_states' dtype first.
        """
        n_routed = w1.shape[0] - 1
        ids = topk_ids.long().clone()  # .long() may return topk_ids itself, and ids is written
        ids[:, -1] = n_routed
        x = mxfp8(hidden_states.float())
        out = x.new_zeros((*ids.shape, x.shape[-1]))
        for expert in ids.unique().tolist():
            routed = ids == expert
            tokens = routed.nonzero(as_tuple=True)[0]  # an expert is picked once a row at most
            projected = x[tokens] @ mxfp4_weight(w1[expert], w1_scale[expert]).mT
            gate, up = projected.chunk(2, dim=-1)  # row-major w1 holds [gate | up] along its rows
            gate, up = gate.clamp(max=swiglu_limit), up.clamp(-swiglu_limit, swiglu_limit)
            gated = (F.silu(gate) * up).to(hidden_states.dtype).float()
            out[routed] = mxfp8(gated) @ mxfp4_weight(w2[expert], w2_scale[expert]).mT
        out = out * topk_weights.float().unsqueeze(-1)
        return {"out": out.sum(dim=1).to(hidden_states.dtype)}
