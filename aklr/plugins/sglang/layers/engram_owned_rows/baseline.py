# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs on ROCm for the calls the route takes: ``EngramEmbedding._reduce_owned_rows`` with the rows
of the columns this rank does not own zero (as ``_owned_rows`` leaves them), that is ``inplace_all_reduce`` of the rows
viewed as int32 words, ``GroupCoordinator._all_reduce_in_place``: ``torch.distributed.all_reduce`` over the group's
device group (NCCL, RCCL on ROCm), validation's default group. Exactly one rank's word of each element is not zero, so
the integer sum is its owner's bits.

The op is out of place; here ``out`` is written with this rank's own columns and zeroes elsewhere, which the engine's
lookup writes, before the in-place all-reduce, so that both sides write the rows once and the remaining difference is
the collective's."""

import torch
import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["EngramOwnedRowsBaseline"]


class EngramOwnedRowsBaseline(DistOpBaseline):
    def baseline(self, *, values, tp_size=4, out=None):
        """sglang's combined rows of ``values`` over the group, in ``out`` (a new tensor when None); with one rank,
        ``values``' rows (every column is this rank's)."""
        if tp_size > 1 and dist.get_world_size() != tp_size:
            raise NotImplementedError(f"the Engram owned rows need a group of {tp_size} ranks")
        result = torch.empty_like(values) if out is None else out
        if tp_size == 1:
            return {"out": result.copy_(values)}
        k = values.shape[1] // tp_size
        own = slice(dist.get_rank() * k, (dist.get_rank() + 1) * k)
        result.zero_()
        result[:, own] = values[:, own]
        dist.all_reduce(result.view(torch.int32) if result.shape[-1] % 2 == 0 else result)
        return {"out": result}
