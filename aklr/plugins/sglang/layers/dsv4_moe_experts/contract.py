# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    MOE_MXFP8_SNR,
    DType,
    FiniteDistribution,
    GateUpInterleavedScales,
    GateUpInterleavedWeight,
    LogUniformDistribution,
    SkewedRowsDistribution,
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
    axis,
    derived_axis,
)
from aklr.plugins.sglang.layers.dsv4_moe_experts.baseline import DeepseekV4MoeExpertsBaseline
from aklr.plugins.sglang.layers.dsv4_moe_experts.reference import DeepseekV4MoeExpertsReference

__all__ = ["CONTRACTS", "DEEPSEEK_V4_MOE_EXPERTS"]

_FP4 = DTypeSpec(any_of=(DType.FLOAT4_E2M1,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_FINITE = FiniteDistribution()


def _e8m0_scale_distribution(fan_in: str):
    """fused_moe@1.0's: scales that keep a dot product over ``fan_in`` of order one."""
    return LogUniformDistribution(
        log2_lo=f"-5 - bit_length({fan_in}) // 2",
        log2_hi=f"1 - bit_length({fan_in}) // 2",
    )


def _facts(shuffled: bool, scale_rank: int) -> tuple[LayoutFact, ...]:
    """How fused_moe@1.0's layout variants are told apart."""
    facts = {"w1.is_shuffled": shuffled, "w2.is_shuffled": shuffled, "w1_scale.ndim": scale_rank}
    return tuple(LayoutFact(location="tensor_attr", name=n, expected_value=v) for n, v in facts.items())


DEEPSEEK_V4_MOE_EXPERTS = OpContract(
    contract_id="deepseek_v4_moe_experts@1.0",
    description=(
        "DeepSeek-V4's MoE experts on one rank without expert parallelism: n_routed routed experts and the "
        "shared one fused after them (expert n_routed), MXFP4 weights. Each row goes through the topk - 1 routed "
        "experts of its first topk - 1 columns of topk_ids and through the shared expert. The last column is the "
        "shared expert whatever topk_ids holds there: the engine writes n_routed into it, a kernel takes n_routed "
        "without reading it. Per expert: x = MXFP8(hidden_states) per 1 x 32; [gate | up] = x @ w1.T; the clamped "
        "SwiGLU silu(min(gate, swiglu_limit)) * clamp(up, -swiglu_limit, swiglu_limit), rounded to bf16, then to "
        "MXFP8 per 1 x 32; times w2.T. out is the sum over a row's columns of its routing weight times its "
        "expert's output. The math and the arguments are fused_moe@1.0's for this call (gate_mode 'interleave', "
        "silu, per_1x32, weighted in stage 2, aiter's gate_up_interleaved preshuffle of weights and scales), so "
        "that fused_moe's kernels start from it.\n"
        "The benchmark draws the routing as decode on DeepSeek-V4.1-Flash routes, not uniformly: a few hot experts "
        "take most picks and a long tail takes one to three each. Measured on the served workload (288 rows x 6 "
        "routed picks, 40 layers): 155 distinct routed experts a layer on average (p10 101, p50 155, p90 207); the "
        "k-th hottest expert has 176 picks at k=1, 137 at 2, 76 at 5, 42 at 10, 21 at 20, 9 at 40, 3 at 80; the "
        "shared expert has one pick a row (288). The drawn routing has the same counts within a few percent, each "
        "row drawn on its own, and which experts are hot changes with the seed. A kernel may not assume which "
        "experts are hot, that any is, nor that none is hotter than measured: "
        "any ids in [0, n_routed - 1], distinct within a row's "
        "routed columns, are valid. The layers of the workload differ much from the one drawn here: some route to "
        "about 100 experts, some to about 245. A kernel made for the drawn 157 alone was faster on most layers and "
        "slower on those with the most experts, by 2% to 15%, mostly in its gate-up launch, which cost most of its "
        "gain in the engine. Time a kernel at about 100, 157 and 245 distinct experts, and keep it no slower than "
        "the baseline at each. Rows padded by the engine route to expert 0 at weight 0. The engine zero-pads "
        "the intermediate size to a multiple of 128 (576 of 640 at TP4: gate, up and down weights and scales are "
        "zero past it); a kernel may skip columns whose weights are zero but may not assume where they start."
    ),
    op_type="dsv4_moe_experts",
    axes={
        "n_tokens": axis("Rows routed in this call.", 1, 65536, is_var=True),
        "model_dim": axis("Hidden size.", 128, 16384, multiple_of=128),
        "n_experts": axis("Experts in w1 and w2: the routed ones, then the shared one.", 2, 1025),
        "topk": axis("Columns of topk_ids: the routed picks of a row, then the shared expert.", 2, 32),
        "inter_dim": axis("Expert intermediate size.", 128, 16384, multiple_of=128),
        "n_routed": derived_axis(
            "Routed experts; the shared expert, number n_routed, follows them.", "n_experts - 1"
        ),
        "gate_up_rows": derived_axis("w1 rows: gate and up, interleaved in storage.", "2 * inter_dim"),
        "model_blocks": derived_axis("w1 scale columns.", "model_dim // 32"),
        "inter_blocks": derived_axis("w2 scale columns.", "inter_dim // 32"),
    },
    attrs={},
    constraints=("topk <= n_experts",),
    inputs={
        "hidden_states": TensorSpec(
            description="Rows to route, bf16; quantized to MXFP8 inside.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=_FINITE,
        ),
        "w1": TensorSpec(
            description="Gate-up projection per expert, the shared expert last: gate rows, then up rows.",
            shape=("n_experts", "gate_up_rows", "model_dim"),
            dtype=_FP4,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "w2": TensorSpec(
            description="Down projection per expert, the shared expert last.",
            shape=("n_experts", "model_dim", "inter_dim"),
            dtype=_FP4,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "topk_weights": TensorSpec(
            description="Routing weight of each column, the shared expert's last.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=_FINITE,
        ),
        "topk_ids": TensorSpec(
            description=(
                "Routed experts per row in the first topk - 1 columns, in [0, n_routed - 1] and distinct within a "
                "row; the last column stands for the shared expert n_routed whatever it holds. Drawn with "
                "a few hot experts and a long tail; a kernel may not assume that, nor any bound on how often an "
                "expert is picked."
            ),
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=SkewedRowsDistribution(lo=0, hi="n_experts - 2"),
        ),
        "w1_scale": TensorSpec(
            description="Per 1 x 32 block of w1.",
            shape=("n_experts", "gate_up_rows", "model_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scale_distribution("model_dim"),
            lifetime="weight",
        ),
        "w2_scale": TensorSpec(
            description="Per 1 x 32 block of w2.",
            shape=("n_experts", "model_dim", "inter_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scale_distribution("inter_dim"),
            lifetime="weight",
        ),
        "swiglu_limit": ScalarSpec(
            description="Clamped SwiGLU bound: gate at most this, up within +/- this (DeepSeek-V4's 10).",
            dtype=DType.FLOAT32,
            # fused_moe@1.0 validates its interleaved SwiGLU from DeepSeek-V4's 10 only
            interval=(10.0, DTYPE_TRAITS["float32"].largest_finite_value),
        ),
    },
    outputs={
        "out": TensorSpec(
            description="Routing-weighted sum of each row's routed experts' and the shared expert's outputs.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(same_as_tensor="hidden_states"),
            error_bounds=MOE_MXFP8_SNR,
        )
    },
    layout_variants=LayoutVariantsSpec(
        by_name={
            # every registered contract's first; the engine hands this op aiter's preshuffle alone
            "row_major": LayoutVariant(layouts={}, detect_facts=_facts(False, 3)),
            "gate_up_interleaved": LayoutVariant(
                layouts={
                    "w1": GateUpInterleavedWeight(gate_up=True),
                    "w2": GateUpInterleavedWeight(gate_up=False),
                    "w1_scale": GateUpInterleavedScales(gate_up=True),
                    "w2_scale": GateUpInterleavedScales(gate_up=False),
                },
                detect_facts=_facts(True, 2),
            ),
        }
    ),
    # Bounded, not bitwise: the down projection may sum a row's experts with atomics.
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=DeepseekV4MoeExpertsReference(),
    baseline=DeepseekV4MoeExpertsBaseline(),
)

CONTRACTS = (DEEPSEEK_V4_MOE_EXPERTS,)
