# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.contract.reference import OpReference

__all__ = ["GemmA8w8BlockscaleFnuzReference"]

_BLOCK = 128


class GemmA8w8BlockscaleFnuzReference(OpReference):
    def reference(self, *, a, b, a_scale, b_scale, out_dtype, **_):
        """(a * a_scale) @ (b * b_scale)^T in float32, a scale per 1 x 128 of a and per 128 x 128 of b, the
        tail blocks partial; rounded once, to out_dtype."""
        (_, k), (n, _) = a.shape, b.shape
        a_scale = a_scale.float().repeat_interleave(_BLOCK, dim=1)[:, :k]
        b_scale = b_scale.float().repeat_interleave(_BLOCK, dim=0).repeat_interleave(_BLOCK, dim=1)[:n, :k]
        out = (a.float() * a_scale) @ (b.float() * b_scale).mT
        return {"out": out.to(out_dtype)}
