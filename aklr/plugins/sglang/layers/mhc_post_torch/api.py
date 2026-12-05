# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.mhc_post_torch.contract import MHC_POST_TORCH

__all__ = ["mhc_post_torch"]


@api(MHC_POST_TORCH)
def mhc_post_torch(x, residual, post_mix, comb_mix): ...


# sglang's mHC post where neither aiter's nor TileLang's is on: _mhc_post_dispatch reads it from the
# module at every call, in a decode step's graph capture as in an eager prefill
@sglang_route("sglang.kernels.ops.layernorm.mhc._mhc_post_torch", versions=("0.5.22", "0.5.23"))
def _mhc_post_torch(x, residual, post_layer_mix, comb_res_mix):
    """The new streams as one op call; a call no kernel serves stays on sglang's torch."""
    return mhc_post_torch(x, residual, post_layer_mix, comb_res_mix)
