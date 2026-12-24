# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What SGLang 1.0.0 runs for such a call: ``inplace_all_reduce`` -> ``GroupCoordinator._all_reduce_in_place``, which
on DeepSeek-V4.1-Flash's TP group at prefill (no pynccl communicator enabled outside a graph, no symmetric-memory
all-reduce) is ``torch.distributed.all_reduce`` of the int32 words in place on the group's device group
(``c10d::allreduce_``): one RCCL ``ncclAllReduce`` (sum) of the words, its send buffer its receive buffer.

The op writes the sum to its own output and leaves its input as it is, so here the same RCCL call runs out of place,
from ``inp`` to ``out``, through SGLang's ``PyNcclCommunicator`` (``outplace_all_reduce``) over a gloo group of
validation's ranks, torch.distributed's default group, built once a process and device at the first call: an in-place
sum on a copy would add the copy's time, which SGLang does not spend."""

from __future__ import annotations

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["EngramRowsAllReduceBaseline"]


class EngramRowsAllReduceBaseline(DistOpBaseline):
    def __init__(self) -> None:
        # by device: SGLang's pynccl communicator over validation's ranks
        self._comms: dict = {}

    def teardown(self) -> None:
        self._comms.clear()

    def _comm(self, tp_size: int, device):
        """SGLang's pynccl communicator of the ``tp_size`` ranks on ``device``, built at the first call (every rank's
        first call together: its construction is collective)."""
        if device not in self._comms:
            import torch.distributed as dist
            from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator

            if not dist.is_initialized() or dist.get_world_size() != tp_size:
                raise NotImplementedError(f"SGLang's all-reduce needs a group of {tp_size} ranks")
            comm = PyNcclCommunicator(group=dist.new_group(backend="gloo"), device=device)
            if not comm.available:
                raise NotImplementedError("RCCL is not available on these ranks")
            self._comms[device] = comm
        return self._comms[device]

    def baseline(self, *, inp, tp_size=4, out=None):
        """The sum of ``inp`` over the ranks, the same on every rank; one rank's rows as they are."""
        if tp_size == 1:
            return {"out": inp.clone() if out is None else out.copy_(inp)}
        comm = self._comm(tp_size, inp.device)
        with comm.change_state(enable=True):
            result = comm.outplace_all_reduce(inp, out)
        return {"out": result}
