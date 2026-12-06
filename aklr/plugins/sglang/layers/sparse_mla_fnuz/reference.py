# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""sparse_mla_verify_fnuz@1.0's reference, in torch, in fp32: the float8_e4m3fnuz queries and KV rows
decoded exactly by the pool's own dtype, nothing rounded in between."""

from __future__ import annotations

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["SparseMlaVerifyFnuzReference"]

# tokens a step: a chunk gathers [tokens, topk, kv_dim] rows
_CHUNK_TOKENS = 16


class SparseMlaVerifyFnuzReference(OpReference):
    def reference(self, *, q, kv_cache, topk_indices, sm_scale, rope_dim=64, **_):
        """Each head's softmax over the scores q . row * sm_scale of the rows its token's top-k slots
        name (-1: none, never a weight), weighing the rows' latent parts (all but the last rope_dim
        values), in float32; 0 for a token that reads no row."""
        latent = q.shape[-1] - rope_dim
        q = q.float()
        # gathered as bytes: the fp8 rows decode only where a token reads them
        pool = kv_cache.view(torch.uint8)
        slots = topk_indices.long()
        output = q.new_zeros((*q.shape[:2], latent))
        for start in range(0, q.shape[0], _CHUNK_TOKENS):
            chunk = slice(start, start + _CHUNK_TOKENS)
            picked = slots[chunk]
            rows = pool[picked.clamp(min=0)].view(kv_cache.dtype).float()
            scores = torch.einsum("thc,tkc->thk", q[chunk], rows) * sm_scale
            scores = scores.masked_fill((picked < 0)[:, None], -torch.inf)
            # a token that reads no row gets 0
            weights = scores.softmax(-1).nan_to_num(0.0)
            output[chunk] = torch.einsum("thk,tkr->thr", weights, rows[..., :latent])
        return {"output": output.to(torch.bfloat16)}
