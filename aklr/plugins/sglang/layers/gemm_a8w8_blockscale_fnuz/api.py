# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.sglang.layers.gemm_a8w8_blockscale_fnuz.contract import GEMM_A8W8_BLOCKSCALE_FNUZ

__all__ = ["gemm_a8w8_blockscale_fnuz"]


@api(GEMM_A8W8_BLOCKSCALE_FNUZ)
def gemm_a8w8_blockscale_fnuz(a, b, a_scale, b_scale, out_dtype=None, out=None): ...
