# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs on gfx950 for dsv4_low_ratio_indexer_decode_topk (low_ratio_index_topk_hip_decode on a
row-group decode workspace): aiter_fp4_paged_mqa_logits on the workspace, which runs aiter's row-group FP4 MQA
logits kernel into fresh [rows, (n_columns - 4) * 64] float32 logits, then topk_transform_paged_hip, the paged
top-k v2 with its plan. The workspace is the one sglang builds per step: the guarded table, its width in keys,
and each request's first row."""

from __future__ import annotations

import functools

from aklr.core.contract.baseline import OpBaseline

__all__ = ["Dsv4LowRatioIndexerDecodeTopkBaseline"]

_GUARD_COLUMNS = 4
_PAGE_SLOTS = 64


@functools.lru_cache(maxsize=16)
def _query_start_loc(rows: int, rows_per_request: int, device):
    """The workspace's sequence bounds, built once a shape as sglang builds them once a step outside the hotspot."""
    import torch

    return torch.arange(0, rows + 1, rows_per_request, dtype=torch.int32, device=device)


class Dsv4LowRatioIndexerDecodeTopkBaseline(OpBaseline):
    def baseline(
        self, *, q_fp4, q_scale, weights, k_payload, k_scale, page_table, seq_lens, out, rows_per_request=1,
        page8=False,
    ):  # fmt: skip
        """sglang's two launches as low_ratio_index_topk_hip_decode makes them, into the caller's ``out``. sglang
        also passes the step's raw-index buffer, which the top-k then writes as well; no step that takes this path
        reads it."""
        from sglang.kernels.ops.attention.dsv4.candidate_blocks_hip import topk_transform_paged_hip
        from sglang.kernels.ops.attention.dsv4.fp4_indexer_hip import (
            LOW_RATIO_PAGE_TABLE_BUCKET,
            FP4RowgroupDecodeWorkspace,
            aiter_fp4_paged_mqa_logits,
        )

        rows, columns = page_table.shape
        workspace = FP4RowgroupDecodeWorkspace(
            page_table,
            (columns - _GUARD_COLUMNS) * _PAGE_SLOTS,
            _query_start_loc(rows, rows_per_request, page_table.device),
            rows_per_request,
        )
        logits = aiter_fp4_paged_mqa_logits(
            q_fp4=q_fp4,
            q_scale=q_scale,
            k_payload=k_payload,
            k_scale=k_scale,
            weights=weights,
            page_table=page_table,
            c4_seq_lens=seq_lens,
            weight_scale=1.0,
            page_table_bucket=LOW_RATIO_PAGE_TABLE_BUCKET,
            is_decode=True,
            decode_workspace=workspace,
            page8=page8,
            rowgroup_table_columns=columns,
        )
        topk_transform_paged_hip(logits, seq_lens, page_table, out, _PAGE_SLOTS, None)
        return {"out": out}
