# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The routed experts of an fp8 MoE layer at a scale per 128 x 128 block, as sglang calls aiter's
``fused_moe`` for them on MI300X (gfx942), where it holds the checkpoint in float8_e4m3fnuz."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    DType,
    ExpertMaskDistribution,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    Preshuffle,
    SqnrBound,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.layers.fused_moe_fp8_blockscale_fnuz.baseline import (
    FusedMoeFp8BlockscaleFnuzBaseline,
)
from aklr.plugins.sglang.layers.fused_moe_fp8_blockscale_fnuz.reference import (
    FusedMoeFp8BlockscaleFnuzReference,
)

__all__ = ["CONTRACTS", "FUSED_MOE_FP8_BLOCKSCALE_FNUZ"]

_FNUZ = DTypeSpec(any_of=(DType.FLOAT8_E4M3FNUZ,))
_F32 = DTypeSpec(any_of=(DType.FLOAT32,))
# the 128 x 128 block scales of an fp8 linear, as gemm_a8w8_blockwise_scaled and deepseek_v2_fp8_moe draw them
_BLOCK_SCALE = LogUniformDistribution(log2_lo="-3", log2_hi="0")


def _facts(shuffled: bool) -> tuple[LayoutFact, ...]:
    return tuple(
        LayoutFact(location="tensor_attr", name=f"{w}.is_shuffled", expected_value=shuffled)
        for w in ("w1", "w2")
    )


# Not fused_moe@1.0 (MXFP4 weights at e8m0 scales per 32) nor deepseek_v2_fp8_moe@1.0 (e4m3fn, and the
# router and the shared expert with the experts): this is the call sglang 0.5.22 makes on gfx942, which
# the factory may not add to either (an existing op's contract is a judge).
FUSED_MOE_FP8_BLOCKSCALE_FNUZ = OpContract(
    contract_id="fused_moe_fp8_blockscale_fnuz@1.0",
    description=(
        "Routed experts of an fp8 MoE at a scale per 128 x 128 block, on float8_e4m3fnuz weights: each token"
        " through its top-k experts, each expert down(silu(gate(x)) * up(x)), with swiglu_limit L first gate(x)"
        " clamped to at most L and up(x) to within +/- L, w1 holding the gate rows then the"
        " up rows, each linear taking its input as aiter's per_128x128 scheme quantizes it on gfx942 (in bf16,"
        " then each 1 x 128 group in e4m3fnuz at a scale of its amax / 240), weighted by topk_weights and"
        " summed; under expert parallelism topk_ids are global ids and an expert expert_mask does not hold adds"
        " nothing"
    ),
    op_type="fused_moe_fp8_blockscale_fnuz",
    axes={
        "n_tokens": axis("Tokens routed in this call.", 1, 65536, is_var=True),
        "model_dim": axis("Hidden size.", 128, 16384, multiple_of=128),
        "n_experts": axis("Local experts on this rank.", 1, 1024),
        "topk": axis("Experts per token.", 1, 32),
        "inter_dim": axis("Expert intermediate size on this rank.", 128, 16384, multiple_of=128),
        "global_experts": axis("Experts of the whole expert-parallel group.", 1, 4096),
        "gate_up_rows": derived_axis("w1 rows: gate and up concatenated.", "2 * inter_dim"),
        "model_blocks": derived_axis("128-blocks of the hidden size.", "model_dim // 128"),
        "gate_up_blocks": derived_axis("128-blocks of w1's rows.", "gate_up_rows // 128"),
        "inter_blocks": derived_axis("128-blocks of the intermediate size.", "inter_dim // 128"),
    },
    attrs={
        "has_expert_mask": attr("Whether expert_mask is passed.", False, True, default=False),
        # GLM-5.3-Flash clamps its SiLU at 10 (sglang hands aiter swiglu_limit=10.0)
        "has_swiglu_limit": attr(
            "Whether swiglu_limit is passed.", False, True, default=False, optional=True
        ),
    },
    constraints=(
        "has_expert_mask or topk <= n_experts",
        "(not has_expert_mask) or topk <= global_experts",
        "(not has_expert_mask) or n_experts <= global_experts",
    ),
    inputs={
        "hidden_states": TensorSpec(
            description="Token activations.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        "w1": TensorSpec(
            description="Gate-up projection per expert: gate rows, then up rows.",
            shape=("n_experts", "gate_up_rows", "model_dim"),
            dtype=_FNUZ,
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            lifetime="weight",
        ),
        "w2": TensorSpec(
            description="Down projection per expert.",
            shape=("n_experts", "model_dim", "inter_dim"),
            dtype=_FNUZ,
            distribution=LecunNormalDistribution(fan_in="inter_dim"),
            lifetime="weight",
        ),
        "topk_weights": TensorSpec(
            description="Routing weight of each chosen expert.",
            shape=("n_tokens", "topk"),
            dtype=_F32,
            distribution=LogUniformDistribution(log2_lo="-6", log2_hi="0"),
        ),
        "topk_ids": TensorSpec(
            description="Chosen experts per token, distinct within a row; global ids under expert parallelism.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=(
                ("has_expert_mask", IntRangeDistribution(lo="0", hi="global_experts - 1", distinct=True)),
                (None, IntRangeDistribution(lo="0", hi="n_experts - 1", distinct=True)),
            ),
        ),
        "w1_scale": TensorSpec(
            description="w1's dequant scale per 128 x 128 block.",
            shape=("n_experts", "gate_up_blocks", "model_blocks"),
            dtype=_F32,
            distribution=_BLOCK_SCALE,
            lifetime="weight",
        ),
        "w2_scale": TensorSpec(
            description="w2's dequant scale per 128 x 128 block.",
            shape=("n_experts", "model_blocks", "inter_blocks"),
            dtype=_F32,
            distribution=_BLOCK_SCALE,
            lifetime="weight",
        ),
        "expert_mask": TensorSpec(
            description="1 for the experts this rank holds, in the order w1 holds them.",
            shape=("global_experts",),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            present_when="has_expert_mask",
            distribution=ExpertMaskDistribution(local_experts="n_experts"),
            lifetime="weight",
        ),
        "swiglu_limit": ScalarSpec(
            description="Clamped SiLU bound: gate at most this, up within +/- this, before silu(gate) * up.",
            dtype=DType.FLOAT32,
            # aiter reads 0 and inf as no clamp, which is has_swiglu_limit False here
            interval=(1.0, DTYPE_TRAITS["float32"].largest_finite_value),
            present_when="has_swiglu_limit",
        ),
    },
    outputs={
        "out": TensorSpec(
            description="Routing-weighted sum of the chosen experts' outputs; under expert parallelism, this rank's share.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(same_as_tensor="hidden_states", param_name="out_dtype"),
            # deepseek_v2_fp8_moe@1.0's bound for the same scheme in e4m3fn: implementations round the second
            # linear's input to fp8 from values rounded at other points than the reference, which flips some
            # fp8 codes; e4m3fnuz has e4m3fn's mantissa, so the same bound
            error_bounds=SqnrBound(min_sqnr_db=30.0),
        )
    },
    # row-major, or as sglang holds the experts for aiter: shuffle_weight's 16 x 16 tiles, the scales as the
    # checkpoint stores them
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_facts(False)),
            "shuffled_16x16": LayoutVariant(
                layouts=dict.fromkeys(("w1", "w2"), Preshuffle(tile=(16, 16))),
                detect_facts=_facts(True),
            ),
        }
    ),
    # bounded: stage 2 may combine the top-k with atomics
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=FusedMoeFp8BlockscaleFnuzReference(),
    baseline=FusedMoeFp8BlockscaleFnuzBaseline(),
)

CONTRACTS = (FUSED_MOE_FP8_BLOCKSCALE_FNUZ,)
