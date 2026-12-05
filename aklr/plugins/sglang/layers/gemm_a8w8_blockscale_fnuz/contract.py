# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The block-scaled fp8 linear sglang runs on MI300X (gfx942), where it holds an fp8 checkpoint in
float8_e4m3fnuz: ``fp8_utils.triton_gemm_a8w8_blockscale``, aiter's Triton GEMM."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    GEMM_FP8_E4M3_SNR,
    DType,
    FiniteDistribution,
    LogUniformDistribution,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.layers.gemm_a8w8_blockscale_fnuz.baseline import GemmA8w8BlockscaleFnuzBaseline
from aklr.plugins.sglang.layers.gemm_a8w8_blockscale_fnuz.reference import GemmA8w8BlockscaleFnuzReference

__all__ = ["CONTRACTS", "GEMM_A8W8_BLOCKSCALE_FNUZ"]

_FNUZ = DTypeSpec(any_of=(DType.FLOAT8_E4M3FNUZ,))
_F32 = DTypeSpec(any_of=(DType.FLOAT32,))
# sglang's per-token-group quantization and the checkpoint's block scales, doubled where sglang
# normalizes e4m3fn to e4m3fnuz: positive, within a few binades of one
_SCALES = LogUniformDistribution(log2_lo="-3", log2_hi="0")

# Not gemm_a8w8_blockwise_scaled@1.0: that contract states e4m3fn and e5m2 operands, and every call of
# this workload is e4m3fnuz, which the factory may not add to it (an existing op's contract is a judge).
GEMM_A8W8_BLOCKSCALE_FNUZ = OpContract(
    contract_id="gemm_a8w8_blockscale_fnuz@1.0",
    description=(
        "fp8 gemm dequantized per block on float8_e4m3fnuz operands: out = (a * a_scale) @ (b * b_scale)^T,"
        " a fp32 scale per 1 x 128 of a (K-major, (m, ceil(k / 128))) and per 128 x 128 of b, b as (n, k),"
        " tail blocks partial, no bias; sglang's block-scaled fp8 linear on gfx942"
    ),
    op_type="gemm_a8w8_blockscale_fnuz",
    axes={
        "m": axis("Tokens.", 1, 2**20, is_var=True),
        "n": axis("Output columns.", 16, 262144, multiple_of=16),
        "k": axis("Reduction length.", 128, 65536, multiple_of=128),
        "scale_rows": derived_axis("Weight-scale rows.", "ceil_div(n, 128)"),
        "scale_columns": derived_axis("Scale columns.", "ceil_div(k, 128)"),
    },
    inputs={
        "a": TensorSpec(
            description="Activations, quantized per 1 x 128.",
            shape=("m", "k"),
            dtype=_FNUZ,
            distribution=FiniteDistribution(),
        ),
        "b": TensorSpec(
            description="Weights, (n, k).",
            shape=("n", "k"),
            dtype=_FNUZ,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "a_scale": TensorSpec(
            description="Per 1 x 128 block of a.",
            shape=("m", "scale_columns"),
            dtype=_F32,
            distribution=_SCALES,
        ),
        "b_scale": TensorSpec(
            description="Per 128 x 128 block of b.",
            shape=("scale_rows", "scale_columns"),
            dtype=_F32,
            distribution=_SCALES,
            lifetime="weight",
        ),
    },
    outputs={
        "out": TensorSpec(
            description="a @ b^T, scaled.",
            shape=("m", "n"),
            dtype=DTypeSpec(
                any_of=(DType.BFLOAT16, DType.FLOAT16), default=DType.BFLOAT16, param_name="out_dtype"
            ),
            error_bounds=GEMM_FP8_E4M3_SNR,
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=GemmA8w8BlockscaleFnuzReference(),
    baseline=GemmA8w8BlockscaleFnuzBaseline(),
)

CONTRACTS = (GEMM_A8W8_BLOCKSCALE_FNUZ,)
