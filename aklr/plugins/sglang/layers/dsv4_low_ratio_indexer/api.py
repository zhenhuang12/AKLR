# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import sys

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.dsv4_low_ratio_indexer.contract import DSV4_LOW_RATIO_INDEXER_DECODE_TOPK

__all__ = ["dsv4_low_ratio_indexer_decode_topk"]


@api(DSV4_LOW_RATIO_INDEXER_DECODE_TOPK)
def dsv4_low_ratio_indexer_decode_topk(
    q_fp4, q_scale, weights, k_payload, k_scale, page_table, seq_lens, out, rows_per_request=1, page8=False
): ...


# DeepSeek-V4.1's low-ratio indexer on decode and target verify on gfx950 (sglang 1.0.0). The function prepares the
# FP4 query and head weights, then calls aiter_fp4_paged_mqa_logits (sglang's wrapper of aiter's row-group FlyDSL
# kernel, which the aiter the image ships does not route) and topk_transform_paged_hip (sglang's own top-k v2); the
# route replaces the function and hands both to one op. It takes the configuration the VERIFY graphs capture: a
# row-group decode workspace of the call's rows, and a layer that is one-level or whose rows all fit the candidate
# span (sglang then runs the plain top-k, a candidate source publishing nothing). It asks the op on empty stand-ins
# of the query before preparing it, so that a declined call costs no launch. The op writes the ratio's page indices;
# the raw indices sglang's top-k also writes are read by the prefill attention only (DeepseekV4HipRadixBackend.
# _opus_compressed_inputs and the sparse prefill's layer_inputs, both on extend without speculation), so the route
# leaves them as they are.
_LOW = "sglang.srt.layers.attention.dsv4.low_ratio_backend_hip"


@sglang_route(f"{_LOW}.low_ratio_index_topk_hip_decode", versions=("1.0.0",))
def _low_ratio_index_topk_hip_decode(backend, layer, x, q_lora, pos, forward_batch):
    """low_ratio_index_topk_hip_decode with the logits and top-k as one op call; returns None as it does."""
    import torch

    low = sys.modules[_LOW]
    mode = forward_batch.forward_mode
    if not (mode.is_decode() or mode.is_target_verify()):
        return FallbackReason.OUT_OF_CONTRACT
    pool = backend.token_to_kv_pool
    metadata = backend.forward_metadata
    core = metadata.core_metadata
    ratio = layer.compress_ratio
    indexer = layer.indexer
    indexer_metadata = metadata.low_ratio_indexer_metadata(ratio)
    workspace = metadata.fp4_low_ratio_decode_workspaces.get(ratio)
    rows = x.shape[0]
    if (
        indexer_metadata is None
        # sglang's score-free branch: nothing to score
        or low.low_ratio_decode_rows_are_identity(backend, forward_batch, ratio)
        # the logits kernel on aiter's schedule, or a workspace of other rows that sglang rebuilds
        or not isinstance(workspace, low.FP4RowgroupDecodeWorkspace)
        or workspace.guarded_page_table.shape[0] != rows
        or indexer.n_local_heads != indexer.n_heads
    ):
        return FallbackReason.OUT_OF_CONTRACT
    two_level = indexer.is_candidate_source or indexer.uses_candidates
    if two_level and not low.low_ratio_decode_rows_fit_candidate_span(backend, forward_batch):
        # level-one candidate blocks: another selection than the op's
        return FallbackReason.OUT_OF_CONTRACT
    page_indices = core.sparse_page_indices(ratio)
    page8 = bool(pool.low_ratio_index_k_page8(layer.layer_id))
    arguments = {
        "k_payload": pool.get_index_k_fp4_payload_buffer(layer.layer_id),
        "k_scale": pool.get_index_k_fp4_scale_buffer(layer.layer_id),
        "page_table": workspace.guarded_page_table,
        "seq_lens": indexer_metadata.compressed_seq_lens,
        "out": page_indices,
        "rows_per_request": workspace.rows_per_seq,
        "page8": page8,
    }
    heads = indexer.n_heads
    stand_ins = {
        "q_fp4": x.new_empty((rows, heads, 64), dtype=torch.uint8),
        "q_scale": x.new_empty((rows, 1, 4, 16, 4), dtype=torch.uint8),
        "weights": x.new_empty((rows, heads), dtype=torch.bfloat16),
    }
    reason = dsv4_low_ratio_indexer_decode_topk.fallback_reason(**stand_ins, **arguments)
    if reason is not None:
        return reason
    if indexer.is_candidate_source:
        # every block is a candidate: the source publishes nothing
        backend.candidate_masks = None
    q_fp4, q_scale, weights = low._indexer_inputs(layer, x, q_lora, pos)
    # sglang keeps the query's E2M1 bytes as int8
    q_fp4 = q_fp4.view(torch.uint8)
    result = dsv4_low_ratio_indexer_decode_topk(q_fp4=q_fp4, q_scale=q_scale, weights=weights, **arguments)
    if isinstance(result, FallbackReason):
        # sglang's two launches on the inputs already prepared
        logits = low.aiter_fp4_paged_mqa_logits(
            q_fp4=q_fp4,
            q_scale=q_scale,
            k_payload=arguments["k_payload"],
            k_scale=arguments["k_scale"],
            weights=weights,
            page_table=indexer_metadata.page_table,
            c4_seq_lens=indexer_metadata.compressed_seq_lens,
            weight_scale=1.0,
            page_table_bucket=low.LOW_RATIO_PAGE_TABLE_BUCKET,
            is_decode=True,
            decode_workspace=workspace,
            page8=page8,
            rowgroup_table_columns=low.rowgroup_table_columns(
                backend.max_context_len, ratio, low.LOW_RATIO_PAGE_TABLE_BUCKET
            ),
        )
        low.topk_transform_paged_hip(
            logits,
            indexer_metadata.compressed_seq_lens,
            indexer_metadata.page_table,
            page_indices,
            indexer_metadata.compressed_page_size,
            core.sparse_raw_indices(ratio),
        )
    return None
