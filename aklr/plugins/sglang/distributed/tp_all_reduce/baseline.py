# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs for the calls the route takes: its TP group's custom all-reduce
(``GroupCoordinator._all_reduce_out_place`` with method ``ca``: ``ca_comm.custom_all_reduce``), the communicator
built as ``GroupCoordinator.__init__`` builds it, the class sglang's ``dispatch_custom_allreduce`` picks (on ROCm
aiter's ``CustomAllreduce``) over a gloo group of the ranks. The timing's graphs are captured inside the
communicator's ``capture()``, as sglang's ``GroupCoordinator.graph_capture`` captures its decode graphs, so that a
replay reads its input in place, as a decode graph's does, not through the copy into the communicator's own buffer
an eager call takes."""

import contextlib
from unittest import mock

import torch
import torch.distributed as dist

from aklr.core.contract.baseline import DistOpBaseline

__all__ = ["TpAllReduceBaseline"]


class TpAllReduceBaseline(DistOpBaseline):
    _comm = None

    def setup(self):
        """With more than one rank, sglang's TP group's custom all-reduce over a gloo group of the ranks. It trades its
        IPC handles through the default store, which it takes to be a TCPStore (sglang's is): it gets one of the
        group's, rank 0 hosting it."""
        from sglang.srt.distributed.device_communicators.custom_all_reduce import dispatch_custom_allreduce

        rank, world_size = dist.get_rank(), dist.get_world_size()
        if world_size == 1:
            return
        store = (
            dist.TCPStore("127.0.0.1", 0, world_size, is_master=True, wait_for_workers=False)
            if rank == 0
            else None
        )
        port = [store.port if store else None]
        dist.broadcast_object_list(port)
        store = store or dist.TCPStore("127.0.0.1", port[0], world_size, is_master=False)
        device = torch.device("cuda", torch.cuda.current_device())
        group = dist.new_group(backend="gloo")
        with mock.patch.object(dist.distributed_c10d, "_get_default_store", return_value=store):
            self._comm = dispatch_custom_allreduce(group=group, device=device)(group=group, device=device)

    def teardown(self):
        """Frees the custom all-reduce's buffers."""
        if self._comm is not None:
            self._comm.close()
            self._comm = None

    def profile(self, fn):
        """DistOpBaseline's, its graphs captured inside the communicator's ``capture()`` (sglang's
        ``graph_capture``): it registers the buffers a graph reads as that context ends. Only the captures: the
        timing's eager calls take the communicator's eager path. The capture helper is put back afterwards."""
        if self._comm is None:
            return super().profile(fn)
        from aklr.core.utils import testing

        capture, comm = testing.cuda_graph_without_gc, self._comm

        @contextlib.contextmanager
        def in_sglang_graph_capture(graph, stream=None, **kwargs):
            with comm.capture(), capture(graph, stream=stream, **kwargs) as g:
                yield g

        testing.cuda_graph_without_gc = in_sglang_graph_capture
        try:
            return super().profile(fn)
        finally:
            testing.cuda_graph_without_gc = capture

    def baseline(self, *, inp, tp_size=8, out=None):
        """sglang's sum of ``inp`` over the group, a new tensor; with one rank, ``inp`` itself (sglang's
        ``all_reduce`` returns it without a collective)."""
        if tp_size == 1:
            result = inp
        else:
            if dist.get_world_size() != tp_size:
                raise NotImplementedError(f"the TP all-reduce needs a group of {tp_size} ranks")
            if self._comm is None or self._comm.disabled or not self._comm.should_custom_ar(inp):
                raise NotImplementedError("sglang does not take this call on its custom all-reduce")
            result = self._comm.custom_all_reduce(inp)
        return {"out": result if out is None else out.copy_(result)}
