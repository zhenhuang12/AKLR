# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.22 and 0.5.23 run for mHC pre where aiter's mHC is off (every HIP arch but
gfx950), at a prefill's tokens: the same torch statements as at a decode step's."""

from __future__ import annotations

from aklr.plugins.sglang.layers.mhc_torch.baseline import MhcPreTorchBaseline

__all__ = ["MhcPreTorchPrefillBaseline"]


class MhcPreTorchPrefillBaseline(MhcPreTorchBaseline):
    """sglang's _mhc_pre_torch, statement for statement, as mhc_pre_torch@1.0 times it."""
