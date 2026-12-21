# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The op the tilelang sparse MLA route (aklr.plugins.sglang.layers.sparse_mla.api._forward_tilelang)
hands a speculative step to when the pool is float8_e4m3fnuz."""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.sglang.layers.sparse_mla_fnuz.contract import SPARSE_MLA_VERIFY_FNUZ

__all__ = ["sparse_mla_verify_fnuz"]


@api(SPARSE_MLA_VERIFY_FNUZ)
def sparse_mla_verify_fnuz(q, kv_cache, topk_indices, sm_scale, native="tilelang", rope_dim=64): ...
