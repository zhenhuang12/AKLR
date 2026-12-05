# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.22 and 0.5.23 run for mHC post where aiter's mHC is off (every HIP arch but
gfx950): four torch ops over a float32 [tokens, 4, 4, hidden] broadcast."""

from __future__ import annotations

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MhcPostTorchBaseline"]


class MhcPostTorchBaseline(OpBaseline):
    def baseline(self, *, x, residual, post_mix, comb_mix, out=None):
        """sglang's _mhc_post_torch, statement for statement (sglang/kernels/ops/layernorm/mhc.py
        of 0.5.22); like sglang it returns a new tensor."""
        out = post_mix * x.unsqueeze(1) + (comb_mix.unsqueeze(-1) * residual.unsqueeze(2)).sum(dim=1)
        return {"out": out.type_as(x)}
