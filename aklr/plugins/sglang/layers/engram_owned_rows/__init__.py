# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""An Engram layer's rows, looked up by the TP ranks that own their hash columns, put together on every rank."""

from aklr.plugins.sglang.layers.engram_owned_rows.api import engram_owned_rows

__all__ = ["engram_owned_rows"]
