# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The tensor-parallel group's all-reduce of sglang's partial sums, in one kernel a rank."""

from aklr.plugins.sglang.distributed.tp_all_reduce.api import tp_all_reduce

__all__ = ["tp_all_reduce"]
