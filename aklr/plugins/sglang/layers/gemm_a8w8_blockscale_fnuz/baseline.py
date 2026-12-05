# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.22 runs on MI300X for a block-scaled fp8 linear with aiter's Triton GEMM
(``fp8_utils.triton_gemm_a8w8_blockscale``): aiter's ``gemm_a8w8_blockscale`` of
``aiter/ops/triton/gemm/basic/gemm_a8w8_blockscale.py`` on e4m3fnuz operands, at its default config."""

from __future__ import annotations

from aklr.core.contract.baseline import OpBaseline

__all__ = ["GemmA8w8BlockscaleFnuzBaseline"]


class GemmA8w8BlockscaleFnuzBaseline(OpBaseline):
    def baseline(self, *, a, b, a_scale, b_scale, out_dtype=None, out=None):
        """aiter's Triton block-scaled GEMM as sglang calls it: ``(x, w, x_scale, w_scale, dtype)``, into
        ``out`` when given."""
        from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale import gemm_a8w8_blockscale

        dtype = out_dtype if out is None else out.dtype
        return {"out": gemm_a8w8_blockscale(a, b, a_scale, b_scale, dtype=dtype, y=out)}
