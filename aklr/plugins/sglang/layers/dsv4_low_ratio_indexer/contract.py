# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's low-ratio (1 and 2) indexer on decode and target verify as sglang 1.0.0 runs it on gfx950
(low_ratio_index_topk_hip_decode): each row's FP4 index query scored against the FP4 index keys of its request's
pages, then the row's top-k positions as slots of the pool, -1 padded. sglang runs the scores and the selection as
two launches (aiter's row-group FP4 MQA logits, then its paged top-k v2) with [rows, context] float32 logits
between them; here they are one op, the logits its own.

The keys are the pool as sglang keeps it, a 64-slot page as payload [1, 4, 64, 32] E2M1 and scale [1, 4, 64] E8M0
(one per 32 dims), in one of two byte orders inside a page (``page8``). The page table is the row-group workspace's:
each row's pages, then padding columns, the last four columns a lookahead guard."""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    LogUniformDistribution,
    SharedPageRowsDistribution,
    ToleranceBound,
)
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
from aklr.plugins.sglang.layers.dsv4_low_ratio_indexer.baseline import Dsv4LowRatioIndexerDecodeTopkBaseline
from aklr.plugins.sglang.layers.dsv4_low_ratio_indexer.reference import (
    GUARD_COLUMNS,
    HEAD_DIM,
    PAGE_SLOTS,
    Dsv4LowRatioIndexerDecodeTopkReference,
)

__all__ = ["CONTRACTS", "DSV4_LOW_RATIO_INDEXER_DECODE_TOPK"]

_INT32 = DTypeSpec(any_of=(DType.INT32,))
_FP4 = DTypeSpec(any_of=(DType.FLOAT4_E2M1,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
# a request's verify rows: DSpark's draft tokens, one for decode
_ROWS_PER_REQUEST = (1, 2, 3, 4, 5, 6, 7, 8)
# the keys the 8K-in / 1K-out workload's rows reach at ratio 1 (fewer at ratio 2): what a benchmark draws
_DRAWN_KEYS = 9216
# E8M0 scales that keep an FP4 dot product over 128 dims of order one
_SCALES = LogUniformDistribution(log2_lo=-5, log2_hi=-2)


def _shared_by_request(lo: str | int, hi: str | int):
    """A value a row, the same for the rows of a request (sglang's verify rows share their request's table row),
    by ``rows_per_request``."""
    return tuple(
        (f"rows_per_request == {group}", SharedPageRowsDistribution(lo=lo, hi=hi, group=group))
        for group in _ROWS_PER_REQUEST[1:]
    ) + ((None, SharedPageRowsDistribution(lo=lo, hi=hi, group=1)),)


DSV4_LOW_RATIO_INDEXER_DECODE_TOPK = OpContract(
    contract_id="dsv4_low_ratio_indexer_decode_topk@1.0",
    description=(
        "DeepSeek-V4.1's low-ratio indexer on decode and target verify (sglang's low_ratio_index_topk_hip_decode: "
        "aiter's row-group FP4 paged MQA logits, then the paged top-k). Row r sees the first seq_lens[r] keys of "
        "its pages, key j in slot j % 64 of page page_table[r, j // 64]. Its score of key j is "
        "sum_h weights[r, h] * relu(q[r, h] . k_j), q and k decoded as E2M1 times their E8M0 scale per 32 dims. "
        "out[r] holds the slots page_table[r, j // 64] * 64 + j % 64 of the row's selected keys, in any order, "
        "then -1: every visible key when seq_lens[r] <= topk, else the topk best scored."
    ),
    op_type="dsv4_low_ratio_indexer",
    axes={
        "n_rows": axis(
            "Rows of the call: a request's rows_per_request verify rows back to back (one a request on decode).",
            1,
            65536,
            is_var=True,
        ),
        "n_heads": axis(
            "Index heads, all of them on every rank (DeepSeek-V4.1-Flash: 32).", 16, 64, multiple_of=16
        ),
        "n_pages": axis(
            "64-slot pages of the ratio's index-K pool: any size (a schema serving one serves them all).",
            1,
            1 << 24,
            is_var=True,
            any_size=True,
        ),
        "n_columns": axis(
            "Page-table columns: the server's widest context at the ratio, in pages, padded, then four guard "
            "columns (8260 for 528384 keys).",
            GUARD_COLUMNS + 1,
            1 << 20,
        ),
        "topk": axis("Keys a row selects: index_topk.", 512, 2048, multiple_of=512),
    },
    attrs={
        "rows_per_request": attr(
            "Consecutive rows sharing one request's pages, which they hold as the same table row: the row-group "
            "workspace's rows a sequence (its verify rows, once there are four requests or more, else 1).",
            *_ROWS_PER_REQUEST,
            default=1,
            param_name="rows_per_request",
            abbrev="rpr",
        ),
        "page8": attr(
            "The pool's byte order inside a page: False, sglang's page-64 layout; True, aiter's row-group layout "
            "of eight 8-slot pages (SGLANG_HIP_DSV41_INDEX_K_PAGE8, ratio 1). See reference.py.",
            False,
            True,
            default=False,
            param_name="page8",
        ),
    },
    constraints=("n_rows % rows_per_request == 0",),
    inputs={
        "q_fp4": TensorSpec(
            description="Each row's index query per head, 128 dims, the lower nibble the even dim.",
            shape=("n_rows", "n_heads", HEAD_DIM),
            dtype=_FP4,
            distribution=FiniteDistribution(),
        ),
        "q_scale": TensorSpec(
            description=(
                "The query's E8M0 scale of head h and dims [32 c, 32 c + 32) at [row, 0, c, h % 16, h // 16]; "
                "the slots of heads past n_heads are not read."
            ),
            shape=("n_rows", 1, 4, 16, 4),
            dtype=_E8M0,
            distribution=_SCALES,
        ),
        "weights": TensorSpec(
            description="Each row's head weights, the head-weight scale already applied.",
            shape=("n_rows", "n_heads"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        "k_payload": TensorSpec(
            description="The index keys' E2M1 codes, 64 slots a page, in the page8 attr's byte order.",
            shape=("n_pages", 1, 4, PAGE_SLOTS, 32),
            dtype=_FP4,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "k_scale": TensorSpec(
            description="The index keys' E8M0 scales, one a key per 32 dims, in the page8 attr's byte order.",
            shape=("n_pages", 1, 4, PAGE_SLOTS),
            dtype=_E8M0,
            distribution=_SCALES,
            lifetime="weight",
        ),
        "page_table": TensorSpec(
            description=(
                "Each row's pages, then padding and four guard columns, every entry a page of the pool; a "
                "request's rows hold the same row, a kernel may read the first of them."
            ),
            shape=("n_rows", "n_columns"),
            dtype=_INT32,
            distribution=_shared_by_request(0, "n_pages - 1"),
        ),
        "seq_lens": TensorSpec(
            description=(
                "Each row's visible keys, at most (n_columns - 4) * 64; non-decreasing over a request's rows. "
                "Drawn the same over a request's rows, up to the 9216 keys of the 8K-in / 1K-out workload."
            ),
            shape=("n_rows",),
            dtype=_INT32,
            distribution=_shared_by_request(
                0, f"min({_DRAWN_KEYS}, (n_columns - {GUARD_COLUMNS}) * {PAGE_SLOTS})"
            ),
        ),
    },
    outputs={
        "out": TensorSpec(
            description="Each row's selected slots in any order, then -1.",
            shape=("n_rows", "topk"),
            dtype=_INT32,
            # reference.py's check: a slot whose score ties with the reference's selection within the scores'
            # rounding is right
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    # the order of a row's selection, and which of tied keys fill its last slots, are the kernel's
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=Dsv4LowRatioIndexerDecodeTopkReference(),
    baseline=Dsv4LowRatioIndexerDecodeTopkBaseline(),
)

CONTRACTS = (DSV4_LOW_RATIO_INDEXER_DECODE_TOPK,)
