# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The sum of a row block over the ranks of a tensor-parallel group, as sglang's ``GroupCoordinator._all_reduce_in_place``
computes it with ``torch.distributed.all_reduce`` (``srt/distributed/parallel_state.py``): every partial sum a layer
leaves to the group that sglang's custom all-reduce does not take, such as a prefill step's row-parallel projection
output or MoE output, or the vocabulary-parallel embedding's rows. These are bulk transfers, tens to hundreds of MB,
whose time is the links' bandwidth.

The math is ``tp_all_reduce@1.0``'s; what sglang runs for it, and so the baseline, is not. It has
``ranks="tp_size"``: every rank of the group calls it once, on its own rows, and gets the same sum."""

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
from aklr.plugins.sglang.distributed.tp_all_reduce_bulk.baseline import TpAllReduceBulkBaseline
from aklr.plugins.sglang.distributed.tp_all_reduce_bulk.reference import TpAllReduceBulkReference

__all__ = ["CONTRACTS", "TP_ALL_REDUCE_BULK"]

TP_ALL_REDUCE_BULK = OpContract(
    contract_id="tp_all_reduce_bulk@1.0",
    description=(
        "Every rank r of the tensor-parallel group calls the op once, with its own inp of the same shape and dtype. "
        "out = the sum over the ranks of inp, each element summed in float32 and rounded to the dtype of inp once, "
        "bitwise the same on every rank. inp is not changed."
    ),
    op_type="tp_all_reduce_bulk",
    axes={
        "n_tokens": axis("Rows of the call, the same on every rank.", 1, 65536, is_var=True),
        # torch.distributed takes a row of any width
        "hidden_size": axis("Width of a row.", 1, 65536),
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
            # another order of the float32 sum, rounded once: past 60 dB in bf16; NCCL's ring, rounding each partial
            # sum to bf16, about 49; a missing or doubled rank, under 20
            error_bounds=((None, SqnrBound(min_sqnr_db=45.0)),),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=TpAllReduceBulkReference(),
    baseline=TpAllReduceBulkBaseline(),
)

CONTRACTS = (TP_ALL_REDUCE_BULK,)
