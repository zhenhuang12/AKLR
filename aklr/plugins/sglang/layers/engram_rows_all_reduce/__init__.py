# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The tensor-parallel group's in-place sum of an Engram lookup's rows as 32-bit words (every rank holding the rows
its part of the table owns), and its route from SGLang's ``EngramEmbedding._reduce_owned_rows``."""

from aklr.plugins.sglang.layers.engram_rows_all_reduce.api import engram_rows_all_reduce

__all__ = ["engram_rows_all_reduce"]
