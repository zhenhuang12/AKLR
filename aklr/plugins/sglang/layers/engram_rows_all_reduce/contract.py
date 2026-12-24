# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The tensor-parallel group's sum of the rows of an Engram lookup as 32-bit words, as SGLang 1.0.0 runs
it on ROCm for DeepSeek-V4.1-Flash at TP4. Every rank holds a contiguous part of the Engram table; a prefill's lookup
writes, on every rank, the rows of the hashed ids its part owns and zeros elsewhere (bf16 [tokens, 24 heads, 256]),
and SGLang sums those rows over the group as int32 words (``EngramEmbedding._reduce_owned_rows``): exactly one rank
owns a row, so the integer sum is that rank's bits. In a 16384-token prefill that is [16384, 3072] int32 words,
201 MB, twice a step (the model's two Engram layers).

It has ``ranks="tp_size"``: every rank of the group calls it once, on its own rows, and every rank gets the sum. SGLang
sums in place; the op writes the sum to its own output, which the route returns in the rows' place."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, IntRangeDistribution, ToleranceBound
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
from aklr.plugins.sglang.layers.engram_rows_all_reduce.baseline import EngramRowsAllReduceBaseline
from aklr.plugins.sglang.layers.engram_rows_all_reduce.reference import EngramRowsAllReduceReference

__all__ = ["CONTRACTS", "ENGRAM_ROWS_ALL_REDUCE"]

ENGRAM_ROWS_ALL_REDUCE = OpContract(
    contract_id="engram_rows_all_reduce@1.0",
    description=(
        "Every rank r of the tensor-parallel group calls the op once, with its own inp, rows of 32-bit words. out = "
        "the sum over ranks of inp, each word summed as a two's-complement integer modulo 2**32, bitwise the same "
        "on every rank. At one rank nothing crosses: out = inp. The words are bf16 values two by two (a row of an "
        "Engram lookup, its heads' values in order); where the op is called, every word is nonzero on at most one "
        "rank (the rank whose part of the table owns the row), so the sum is that rank's word, but the op sums "
        "whatever words it is given."
    ),
    op_type="engram_rows_all_reduce",
    axes={
        # a kernel streams the rows' bytes whatever their count: a schema serving one count serves them all
        "n_tokens": axis("Rows of the call, the same on every rank.", 1, 65536, is_var=True, any_size=True),
        "width": axis("32-bit words of a row: its heads times their values, halved.", 1, 65536),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the tensor-parallel group.", 4, 1, 2, 8, default=4, param_name="tp_size", abbrev="tp"
        ),
    },
    inputs={
        "inp": TensorSpec(
            description="This rank's rows as 32-bit words.",
            shape=("n_tokens", "width"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            # any word: the sum wraps
            distribution=IntRangeDistribution(lo=-(2**31), hi=2**31 - 1),
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The sum over ranks, bitwise the same on every rank.",
            shape=("n_tokens", "width"),
            dtype=DTypeSpec(same_as_tensor="inp"),
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=EngramRowsAllReduceReference(),
    baseline=EngramRowsAllReduceBaseline(),
)

CONTRACTS = (ENGRAM_ROWS_ALL_REDUCE,)
