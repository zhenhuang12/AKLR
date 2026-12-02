# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["Fp8MqaLogitsReference"]

# Per-head logits per chunk of rows: 1 GiB of float32
_CHUNK_ELEMENTS = 2**28


class Fp8MqaLogitsReference(OpReference):
    def reference(self, *, q, kv, kv_scales, weights, cu_starts, cu_ends, logits, no_values=None):
        """Nothing, and logits with each row's window rewritten, the scale applied before relu as
        aiter does."""
        q, kv = q.float(), kv.float()
        starts, ends = cu_starts.long(), cu_ends.long()
        out = logits.clone()
        n_q, n_heads = q.shape[:2]
        n_k = kv.shape[0]
        columns = torch.arange(n_k, device=q.device)
        n_rows = max(1, _CHUNK_ELEMENTS // (n_k * n_heads))
        for start in range(0, n_q, n_rows):
            rows = slice(start, start + n_rows)
            scores = torch.einsum("rhd,kd->rhk", q[rows], kv) * kv_scales
            values = torch.einsum("rhk,rh->rk", scores.relu(), weights[rows])
            window = (columns >= starts[rows, None]) & (columns < ends[rows, None])
            out[rows, :n_k] = torch.where(window, values, out[rows, :n_k])
        return {"no_values": torch.zeros(0, device=out.device), "logits": out}
