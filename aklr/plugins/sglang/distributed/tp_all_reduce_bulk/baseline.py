# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs for the calls the route takes: ``GroupCoordinator._all_reduce_in_place`` with its pynccl
communicator disabled (as it is outside a graph capture) and no symmetric-memory communicator taking the call, that is
``torch.distributed.all_reduce`` of the tensor in place over the group's device group (NCCL, RCCL on ROCm): validation's
default group, whose CUDA backend is NCCL.

The op is out of place and the route copies its ``out`` back into sglang's tensor; here the copy is the other way round,
``inp`` into ``out`` before the in-place all-reduce, so that both sides pay one copy of the rows and the remaining
difference is the collective's."""

import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["TpAllReduceBulkBaseline"]


class TpAllReduceBulkBaseline(DistOpBaseline):
    def baseline(self, *, inp, tp_size=8, out=None):
        """sglang's sum of ``inp`` over the group, in ``out`` (a new tensor when None); with one rank, ``inp``'s
        rows (sglang's ``all_reduce`` returns them without a collective)."""
        if tp_size > 1 and dist.get_world_size() != tp_size:
            raise NotImplementedError(f"the TP all-reduce needs a group of {tp_size} ranks")
        result = inp.clone() if out is None else out.copy_(inp)
        if tp_size > 1:
            dist.all_reduce(result)
        return {"out": result}
