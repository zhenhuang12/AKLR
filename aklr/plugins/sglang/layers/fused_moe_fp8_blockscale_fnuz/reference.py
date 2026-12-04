# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["FusedMoeFp8BlockscaleFnuzReference", "fnuz_linear"]

_BLOCK = 128
_FNUZ = torch.float8_e4m3fnuz


def fnuz_linear(x, weight, scale):
    """x weight^T of an e4m3fnuz weight [n, k] at a scale per 128 x 128 block, x taken as aiter's
    per_128x128 fp8 MoE quantizes it on gfx942: in bf16, then each 1 x 128 group in e4m3fnuz at a scale
    of its amax / 240."""
    n, k = weight.shape
    block_scale = scale.float().repeat_interleave(_BLOCK, 0)[:n].repeat_interleave(_BLOCK, 1)[:, :k]
    weight = weight.float() * block_scale
    groups = x.bfloat16().float().unflatten(-1, (-1, _BLOCK))
    group_scale = groups.abs().amax(-1, keepdim=True) / torch.finfo(_FNUZ).max
    group_scale = group_scale.clamp(min=torch.finfo(torch.float32).tiny)
    x = ((groups / group_scale).to(_FNUZ).float() * group_scale).flatten(-2)
    return x @ weight.T


class FusedMoeFp8BlockscaleFnuzReference(OpReference):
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
        expert_mask=None,
        swiglu_limit=None,
        **_,
    ):
        """Each token through its top-k experts, down(silu(gate(x)) * up(x)) of each (gate clamped to at
        most swiglu_limit and up to within +/- it first, when given), weighted by
        topk_weights and summed; an expert another rank holds adds nothing. Rounding points: each linear's
        input to bf16, then to e4m3fnuz per 1 x 128 group (fnuz_linear); the sum to hidden_states' dtype."""
        ids = topk_ids.long().clone()
        if expert_mask is not None:
            # a global id to its slot in w1, as aiter's sorting maps it; -1 off this rank
            local = expert_mask.long()
            slot = local.cumsum(0) - 1
            ids = torch.where(local[ids] == 1, slot[ids], -1)
        x = hidden_states.float()
        weights = topk_weights.float()
        out = x.new_zeros((*ids.shape, x.shape[-1]))
        for expert in ids.unique().tolist():
            if expert < 0:
                continue
            routed = ids == expert
            tokens = routed.nonzero(as_tuple=True)[0]  # topk_ids rows are distinct
            gate, up = fnuz_linear(x[tokens], w1[expert], w1_scale[expert]).chunk(2, dim=-1)
            if swiglu_limit is not None:  # aiter's torch_moe_stage1 order: clamp, then activate
                gate, up = gate.clamp(max=swiglu_limit), up.clamp(-swiglu_limit, swiglu_limit)
            out[routed] = fnuz_linear(torch.nn.functional.silu(gate) * up, w2[expert], w2_scale[expert])
        out = (out * weights.unsqueeze(-1)).sum(dim=1)
        return {"out": out.to(hidden_states.dtype)}
