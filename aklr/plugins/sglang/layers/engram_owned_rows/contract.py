# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The rows of a hash-embedding table split over a tensor-parallel group by hash column, put together on every rank,
as sglang 1.0.0's Engram lookup puts them together (``EngramEmbedding._reduce_owned_rows``,
``srt/layers/engram.py``): every rank looks up the same hash ids, each column's in a sub-table that one rank holds, and
the group combines the rows. sglang zeroes the rows of the columns a rank does not own and sums the ranks' rows as
int32 words over torch.distributed, which moves every row twice; the math is that each column's rows are its owner's.

It has ``ranks="tp_size"``: every rank of the group calls it once, on its own rows, and gets the same rows."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, ToleranceBound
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
from aklr.plugins.sglang.layers.engram_owned_rows.baseline import EngramOwnedRowsBaseline
from aklr.plugins.sglang.layers.engram_owned_rows.reference import EngramOwnedRowsReference

__all__ = ["CONTRACTS", "ENGRAM_OWNED_ROWS"]

ENGRAM_OWNED_ROWS = OpContract(
    contract_id="engram_owned_rows@1.0",
    description=(
        "Every rank r of the tensor-parallel group calls the op once, with its own values of the same shape and "
        "dtype. Rank r owns the hash columns [r * k, (r + 1) * k), k = n_cols / tp_size. out[t, c, :] = "
        "values[t, c, :] of the rank that owns column c, bitwise, the same on every rank. A rank's values in the "
        "columns it does not own are not read. values is not changed."
    ),
    op_type="engram_owned_rows",
    axes={
        "n_tokens": axis("Rows of hash ids of the call, the same on every rank.", 1, 1 << 20, is_var=True),
        "n_cols": axis("Hash columns of a token: n-gram sizes times heads.", 1, 256),
        "dim": axis("Width of an embedding row.", 1, 4096),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the tensor-parallel group.", 4, 1, 2, 8, default=4, param_name="tp_size", abbrev="tp"
        ),
    },
    constraints=("n_cols % tp_size == 0",),
    inputs={
        "values": TensorSpec(
            description="This rank's rows of every hash column: those of the columns it owns looked up.",
            shape=("n_tokens", "n_cols", "dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
    },
    outputs={
        "out": TensorSpec(
            description="Every hash column's rows, each its owner's, bitwise the same on every rank.",
            shape=("n_tokens", "n_cols", "dim"),
            dtype=DTypeSpec(same_as_tensor="values"),
            error_bounds=((None, ToleranceBound(absolute_tolerance=0, relative_tolerance=0)),),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=EngramOwnedRowsReference(),
    baseline=EngramOwnedRowsBaseline(),
)

CONTRACTS = (ENGRAM_OWNED_ROWS,)
