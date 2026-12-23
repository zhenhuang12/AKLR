# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sum of a row block over the ranks of a tensor-parallel group, out of place, as sglang's
``GroupCoordinator._all_reduce_out_place`` computes it on its custom all-reduce (``srt/distributed/parallel_state.py``;
aiter's ``CustomAllreduce`` on ROCm): every partial sum a layer leaves to the group, such as a row-parallel
projection's output or an MoE layer's before its post-experts sum. In a decode step these are small transfers, a few
MB each, whose time is the collective's latency.

It has ``ranks="tp_size"``: every rank of the group calls it once, on its own rows, and gets the same sum."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, SqnrBound
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.sglang.distributed.tp_all_reduce.baseline import TpAllReduceBaseline
from aklr.plugins.sglang.distributed.tp_all_reduce.reference import TpAllReduceReference

__all__ = ["CONTRACTS", "TP_ALL_REDUCE"]

TP_ALL_REDUCE = OpContract(
    contract_id="tp_all_reduce@1.0",
    description=(
        "Every rank r of the tensor-parallel group calls the op once, with its own inp of the same shape and dtype. "
        "out = the sum over the ranks of inp, each element summed in float32 and rounded to the dtype of inp once, "
        "bitwise the same on every rank. inp is not changed."
    ),
    op_type="tp_all_reduce",
    axes={
        "n_tokens": axis("Rows of the call, the same on every rank.", 1, 65536, is_var=True),
        # sglang's custom all-reduce takes a call of whole 16-byte vectors only (aiter's should_custom_ar); a width
        # of 8 elements' multiple is one at any row count and dtype, and a call of another width stays sglang's
        "hidden_size": axis("Width of a row.", 8, 65536, multiple_of=8),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the tensor-parallel group.", 8, 1, 2, 4, default=8, param_name="tp_size", abbrev="tp"
        ),
    },
    inputs={
        "inp": TensorSpec(
            description="This rank's partial sum.",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16, DType.FLOAT16, DType.FLOAT32)),
            distribution=FiniteDistribution(),
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The sum over the ranks, bitwise the same on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(same_as_tensor="inp"),
            # another order of the float32 sum, rounded once: past 60 dB in bf16; a sum rounded to bf16 after each
            # rank, about 49; a missing or doubled rank, under 20
            error_bounds=((None, SqnrBound(min_sqnr_db=45.0)),),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=TpAllReduceReference(),
    baseline=TpAllReduceBaseline(),
)

CONTRACTS = (TP_ALL_REDUCE,)
