# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.22 and 0.5.23 run on gfx942 (MI300X, whose fp8 is float8_e4m3fnuz) for a speculative
step's DSA sparse MLA: DeepseekSparseAttnBackend._forward_tilelang's tilelang_sparse_fwd on the fnuz pool."""

from __future__ import annotations

from aklr.core.contract.baseline import OpBaseline

__all__ = ["SparseMlaVerifyFnuzBaseline"]


class SparseMlaVerifyFnuzBaseline(OpBaseline):
    def baseline(self, *, q, kv_cache, topk_indices, sm_scale, native="tilelang", rope_dim=64, output=None):
        """tilelang_sparse_fwd as the backend calls it, the pool as [rows, 1, kv_dim], the top-k as
        [tokens, 1, topk] padded with -1 to 64 entries a block, and d_v the latent's width."""
        import torch
        from sglang.kernels.ops.attention.dsa.tilelang_kernel import tilelang_sparse_fwd

        kv = kv_cache.view(kv_cache.shape[0], 1, -1)
        padding = (-topk_indices.shape[-1]) % 64
        if padding:
            topk_indices = torch.nn.functional.pad(topk_indices, (0, padding), value=-1)
        attended = tilelang_sparse_fwd(
            q=q, kv=kv, indices=topk_indices.unsqueeze(1), sm_scale=sm_scale, d_v=q.shape[-1] - rope_dim
        )
        # [1, tokens, heads, latent], as the backend returns it
        return {"output": attended.squeeze(0)}
