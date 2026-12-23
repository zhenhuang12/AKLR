# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The tensor-parallel group's all-reduce of sglang's large partial sums, which sglang leaves to torch.distributed, in
one kernel a rank."""

from aklr.plugins.sglang.distributed.tp_all_reduce_bulk.api import tp_all_reduce_bulk

__all__ = ["tp_all_reduce_bulk"]
