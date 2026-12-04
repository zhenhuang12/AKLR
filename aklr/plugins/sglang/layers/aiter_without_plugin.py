# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Routes: aiter's Triton block-scaled fp8 GEMM and its fused MoE, taken on sglang's side.

``gemm_a8w8_blockwise_scaled@1.0`` and ``fused_moe@1.0`` are ops of the AITER provider, which AKLR
serves through ``aiter.plugin``. The aiter of sglang 0.5.22's ROCm image (ROCm/aiter ``e7d2453``) has
no such module, so none of aiter's calls reaches AKLR there: a GLM-5.3-Flash FP8 server on it spends
about a fifth of each speculative verify step in each of these two, and AKLR records no call of either.
These routes take the two calls by their aiter names. sglang's hook rebinds every module global that
is the same function, so ``fp8_utils``'s ``triton_gemm_a8w8_blockscale`` and the ``fused_moe`` that
sglang's aiter runner imports at each call both reach them.

What each route takes is what the provider's selector of the same aiter op takes
(``aiter/provider/gemm/selector.py`` for ``gemm_a8w8_blockscale_out``,
``aiter/provider/fused_moe/selector.py`` for ``fused_moe``), stated on the public signature that this
aiter has; anything else stays on aiter, as does a call the op has no kernel for. With an aiter that has
the plugin, the call the route returns to aiter is offered to the provider there as before.
"""

from __future__ import annotations

import math

import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.aiter.provider.fused_moe.api import fused_moe
from aklr.plugins.aiter.provider.fused_moe.selector import op_kwargs
from aklr.plugins.aiter.provider.gemm.api import gemm_a8w8_blockwise_scaled
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.fused_moe_fp8_blockscale_fnuz.api import fused_moe_fp8_blockscale_fnuz
from aklr.plugins.sglang.layers.gemm_a8w8_blockscale_fnuz.api import gemm_a8w8_blockscale_fnuz

__all__: list[str] = []


def _fp32_scales(x_scale, w_scale) -> bool:
    """aiter also takes e8m0 scales per 32; the contract has fp32 per 128 only."""
    return x_scale.dtype == torch.float32 and w_scale.dtype == torch.float32


@sglang_route("aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale.gemm_a8w8_blockscale", versions=("0.5.22",))
def _gemm_a8w8_blockscale(
    x,
    w,
    x_scale,
    w_scale,
    dtype=torch.bfloat16,
    y=None,
    config=None,
    skip_reduce=False,
    kernel_type="bandwidth_bound",
    backend=None,
):
    """Y = X @ W^T at a fp32 scale per 1 x 128 of X and per 128 x 128 of W, as one op call, into ``y``
    when given. ``config`` and ``kernel_type`` pick aiter's schedule, not the result. A Gluon backend,
    a split-K partial left unreduced and a strided ``x_scale`` (aiter reads it through its strides) stay
    on aiter."""
    out_dtype = dtype if y is None else y.dtype
    if (
        skip_reduce
        or backend is not None
        or out_dtype is None
        or not _fp32_scales(x_scale, w_scale)
        or not x_scale.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    if x.dtype == torch.float8_e4m3fnuz and w.dtype == torch.float8_e4m3fnuz:
        # gfx942: sglang holds the fp8 checkpoint in e4m3fnuz, which only the fnuz op states
        return gemm_a8w8_blockscale_fnuz(x, w, x_scale, w_scale, out_dtype=out_dtype, out=y)
    return gemm_a8w8_blockwise_scaled(
        x, w, x_scale, w_scale, out_dtype=out_dtype, out=y, operand_format="none:none"
    )


def _drop_presort() -> None:
    """A sort a caller registered for aiter's next fused MoE: this call does not reach aiter, and the
    next one aiter computes often holds this call's routing buffers."""
    try:
        from aiter.presorted_moe import pop_presorted_moe
    except ImportError:
        return
    pop_presorted_moe()


@sglang_route("aiter.fused_moe.fused_moe", versions=("0.5.22",))
def _fused_moe(
    hidden_states,
    w1,
    w2,
    topk_weight,
    topk_ids,
    expert_mask=None,
    activation=None,
    quant_type=None,
    doweight_stage1=False,
    w1_scale=None,
    w2_scale=None,
    a1_scale=None,
    a2_scale=None,
    block_size_M=None,
    num_local_tokens=None,
    moe_sorting_dispatch_policy=0,
    dtype=None,
    hidden_pad=0,
    intermediate_pad=0,
    bias1=None,
    bias2=None,
    splitk=0,
    swiglu_limit=None,
    beta=None,
    linear_beta=None,
    gate_mode="separated",
    shared_w1=None,
    shared_w2=None,
    shared_w1_scale=None,
    shared_w2_scale=None,
    shared_expert_id=-1,
    stage2_scatter=None,
    output=None,
    quant_type_a=None,
    quant_dtype_a=None,
    quant_dtype_a2=None,
    clamp_shared=True,
    herd_topk=0,
    herd_routed_scaling_factor=1.0,
    deterministic=False,
):
    """The routed experts as one ``fused_moe`` op call, [tokens, model_dim], in ``output`` when given.
    aiter's sorting policy and split of K only schedule its own kernels. A pinned tile, padding, an
    activation scale or bias, the shared expert fused in, expert parallelism's stage-2 scatter and a
    quantization of the activations the caller names stay on aiter, as do HERD's top-k and a fixed order
    of the top-k sums (``deterministic``), which the op's is not. The last four parameters are those of
    the aiter AKLR's stack pins, which sglang 0.5.22 never passes; ``clamp_shared`` concerns the shared
    expert only, which stays on aiter."""
    if (
        block_size_M is not None
        or hidden_pad
        or intermediate_pad
        or a1_scale is not None
        or a2_scale is not None
        or bias1 is not None
        or bias2 is not None
        or any(t is not None for t in (shared_w1, shared_w2, shared_w1_scale, shared_w2_scale))
        or shared_expert_id != -1
        or stage2_scatter is not None
        or quant_type_a is not None
        or quant_dtype_a is not None
        or quant_dtype_a2 is not None
        or herd_topk
        or deterministic
    ):
        return FallbackReason.OUT_OF_CONTRACT
    if w1.dtype == torch.float8_e4m3fnuz:
        out = _fused_moe_fnuz(
            hidden_states,
            w1,
            w2,
            topk_weight,
            topk_ids,
            expert_mask=expert_mask,
            activation=activation,
            quant_type=quant_type,
            doweight_stage1=doweight_stage1,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            num_local_tokens=num_local_tokens,
            dtype=dtype,
            swiglu_limit=swiglu_limit,
            beta=beta,
            linear_beta=linear_beta,
            gate_mode=gate_mode,
            output=output,
        )
    else:
        out = _fused_moe_mxfp4(
            hidden_states,
            w1,
            w2,
            topk_weight,
            topk_ids,
            expert_mask=expert_mask,
            activation=activation,
            quant_type=quant_type,
            doweight_stage1=doweight_stage1,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            num_local_tokens=num_local_tokens,
            dtype=dtype,
            swiglu_limit=swiglu_limit,
            beta=beta,
            linear_beta=linear_beta,
            gate_mode=gate_mode,
            output=output,
        )
    if not isinstance(out, FallbackReason):
        # aiter computed nothing, so the sort a caller registered for this call is not consumed
        _drop_presort()
    return out


def _name(member) -> str | None:
    """An aiter enum member's name; None stays None."""
    return None if member is None else getattr(member, "name", str(member))


def _fused_moe_fnuz(
    hidden_states,
    w1,
    w2,
    topk_weight,
    topk_ids,
    *,
    expert_mask,
    activation,
    quant_type,
    doweight_stage1,
    w1_scale,
    w2_scale,
    num_local_tokens,
    dtype,
    swiglu_limit,
    beta,
    linear_beta,
    gate_mode,
    output,
):
    """gfx942's fp8 experts at a scale per 128 x 128 block (sglang holds the checkpoint in e4m3fnuz): silu
    on separated gate and up rows, weighted after stage 2, every row received. aiter's default activation
    is silu. A SiLU clamp (GLM-5.3-Flash's swiglu_limit of 10) goes to the op; aiter reads 0 and inf as
    none."""
    if (
        _name(activation) not in (None, "Silu")
        or _name(quant_type) != "per_128x128"
        or doweight_stage1
        or gate_mode != "separated"
        or num_local_tokens is not None
        or beta is not None
        or linear_beta is not None
        or w1_scale is None
        or w2_scale is None
    ):
        return FallbackReason.OUT_OF_CONTRACT
    if swiglu_limit is not None and (swiglu_limit == 0 or math.isinf(swiglu_limit)):
        swiglu_limit = None
    out_dtype = output.dtype if output is not None else (dtype or hidden_states.dtype)
    return fused_moe_fp8_blockscale_fnuz(
        hidden_states,
        w1,
        w2,
        topk_weight,
        topk_ids,
        w1_scale,
        w2_scale,
        expert_mask=expert_mask,
        swiglu_limit=None if swiglu_limit is None else float(swiglu_limit),
        out_dtype=out_dtype,
        out=output,
    )


def _fused_moe_mxfp4(hidden_states, w1, w2, topk_weight, topk_ids, **kwargs):
    """What fused_moe@1.0 states, by the aiter provider's selector."""
    call = op_kwargs(hidden_states, w1, **kwargs)
    if isinstance(call, FallbackReason):
        return call
    return fused_moe(hidden_states, w1, w2, topk_weight, topk_ids, **call)
