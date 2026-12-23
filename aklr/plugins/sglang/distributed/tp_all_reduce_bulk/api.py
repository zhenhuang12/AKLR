# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The bulk TP all-reduce's api, and its route from sglang 1.0.0's ``GroupCoordinator._all_reduce_in_place``.

sglang sums a layer's partial outputs over its TP group through ``GroupCoordinator.all_reduce``: a row-parallel
projection's (``RowParallelLinear.forward``), an MoE layer's (``_post_experts_sum``) and the vocabulary-parallel
embedding's. A call that none of its out-of-place communicators takes (its custom all-reduce declines a prefill step's
hundreds of MB) is ``inplace_all_reduce``, which runs ``_all_reduce_in_place``: pynccl where that communicator is
enabled (inside a graph capture), a symmetric-memory all-reduce where one takes the call, else
``torch.distributed.all_reduce`` over the group's device group. The route takes that last case on a group that is
torch.distributed's whole world in rank order (TP alone), the group validation runs the op's kernels on, and writes the
op's sum back into sglang's tensor, which ``_all_reduce_in_place`` changes in place and returns None. Every other call,
and every call the op does not take, is sglang's.

A kernel of the op waits inside itself on every other rank of the group, so every rank must call it at the same point
with the same shape and take the dispatcher's verdict alike. At a shape's first eager call each rank asks its
dispatcher, the ranks agree over the group's CPU group, and the verdict is kept for the process: the op runs where
every rank serves the shape with the same kernel. Inside a graph capture the route asks the group nothing: a shape
agreed at an eager call runs the op, any other is sglang's.

``AKLR_DISABLE=tp_all_reduce_bulk@1.0`` leaves every call to sglang. While exporting (``AKLR_EXPORT``) the dispatcher
sees every eager call of a shape the group declined too, so the export counts every such all-reduce the model makes."""

from __future__ import annotations

import logging

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.distributed.tp_all_reduce_bulk.contract import TP_ALL_REDUCE_BULK
from aklr.plugins.sglang.hook import sglang_route

__all__ = ["forget", "tp_all_reduce_bulk"]

_LOGGER = logging.getLogger(__name__)
# the group's verdict on a call by (device, shape, dtype, ranks): None where the op runs it, else why not
_AGREED: dict[tuple, FallbackReason | None] = {}


@api(TP_ALL_REDUCE_BULK)
def tp_all_reduce_bulk(inp, tp_size=8, out=None): ...


def forget() -> None:
    """Forget the group's verdicts: the route asks the group again at each shape's next eager call. Every rank of the
    group forgets them at the same point, or none does."""
    _AGREED.clear()


@sglang_route(
    "sglang.srt.distributed.parallel_state.GroupCoordinator._all_reduce_in_place", versions=("1.0.0",)
)
def _all_reduce_in_place(self, input_):
    """sglang's torch.distributed all-reduce of a contiguous partial sum over a group that is the whole world, as
    ``tp_all_reduce_bulk`` on its rows (its last dimension wide), written back into ``input_``, where the group agreed
    to; else sglang's."""
    import torch

    if (
        _sglang_takes_elsewhere(self, input_)
        or input_.dim() == 0
        or input_.numel() == 0
        or not input_.is_contiguous()
        or not _whole_world(self)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    inp = input_ if input_.dim() == 2 else input_.view(-1, input_.shape[-1])
    key = (inp.device, tuple(inp.shape), inp.dtype, self.world_size)
    capturing = torch.cuda.is_current_stream_capturing()
    first = key not in _AGREED
    if first:
        # the group agrees only at an eager call: a capture asks it nothing
        if capturing:
            return FallbackReason.NOT_WARMED
        _AGREED[key] = _agree(self, inp)
    reason = _AGREED[key]
    if reason is not None:
        if env.AKLR_EXPORT and not first and not capturing:
            tp_all_reduce_bulk.serving(inp, tp_size=self.world_size)
        return reason
    out = tp_all_reduce_bulk(inp, tp_size=self.world_size)
    if isinstance(out, FallbackReason):
        # the other ranks have launched it and wait in it for this one
        raise RuntimeError(
            f"aklr bulk TP all-reduce: this rank's dispatcher declines ({out.value}) a call every TP rank agreed "
            f"to serve ({TP_ALL_REDUCE_BULK.contract_id} in AKLR_DISABLE runs sglang's)"
        )
    inp.copy_(out)
    return None


def _sglang_takes_elsewhere(group, input_) -> bool:
    """Whether sglang's ``_all_reduce_in_place`` sends ``input_`` to pynccl or a symmetric-memory all-reduce, not to
    torch.distributed: the same on every rank, which enable and size them alike."""
    pynccl = group.get_available_pynccl_comm()
    if pynccl is not None and not pynccl.disabled:
        return True
    symm_mem = group.torch_symm_mem_comm
    return symm_mem is not None and not symm_mem.disabled and symm_mem.should_torch_symm_mem_allreduce(input_)


def _whole_world(group) -> bool:
    """Whether ``group``'s ranks are torch.distributed's whole world in rank order: the same on every rank."""
    import torch.distributed as dist

    return (
        dist.is_initialized()
        and group.world_size == dist.get_world_size()
        and list(group.ranks) == list(range(group.world_size))
    )


def _agree(group, inp) -> FallbackReason | None:
    """The group's verdict on calls like ``inp``: None where every rank's dispatcher serves them with the same
    kernel, else this rank's own reason, or OUT_OF_CONTRACT where another rank's declines or the ranks' kernels
    differ. Collective over the group's CPU group: every rank makes the call at the same point."""
    import torch.distributed as dist

    served = tp_all_reduce_bulk.serving(inp, tp_size=group.world_size)
    own = served if isinstance(served, FallbackReason) else None
    verdict = (own.value, None) if own is not None else (None, served.content_hash)
    verdicts = [None] * group.world_size
    dist.all_gather_object(verdicts, verdict, group=group.cpu_group)
    if own is not None:
        return own
    declined = next((reason for reason, _ in verdicts if reason is not None), None)
    if declined is None and len({kernel for _, kernel in verdicts}) == 1:
        _LOGGER.info("aklr bulk TP all-reduce: %s rows of %s %s on tp_all_reduce_bulk", *inp.shape, inp.dtype)
        return None
    _LOGGER.warning(
        "aklr bulk TP all-reduce: %s rows of %s %s stay sglang's: %s",
        *inp.shape,
        inp.dtype,
        f"a rank declines ({declined})" if declined else "the ranks serve them with different kernels",
    )
    return FallbackReason.OUT_OF_CONTRACT
