# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Engram owned rows' api, and its route from sglang 1.0.0's ``EngramEmbedding._reduce_owned_rows``.

An Engram layer's hash table is split over the TP group on its hash columns where the columns divide by the ranks
(``shard_range``): rank r holds the sub-tables of columns [r * k, (r + 1) * k). Where every rank looks up the same hash
ids (``_lookup``, the prefill context-parallel lookup, the DP global-buffer lookup), each rank looks up the rows of its
own columns, zeroes the others (``_owned_rows``) and ``_reduce_owned_rows`` sums the ranks' rows: on ROCm an
``inplace_all_reduce`` of them viewed as int32 words. The route hands those rows to ``engram_owned_rows``, whose math
is that every column's rows are its owner's, and returns the op's rows in the shape sglang passed (``[*ids, dim]``, or
``[rows, columns * dim]`` from the DP global-buffer lookup); sglang's callers use the returned rows. A table split into
equal row ranges (the columns do not divide by the ranks) has an owner per row, not per column, and stays sglang's, as
does a group that is not torch.distributed's whole world in rank order (TP alone), the group validation runs the op's
kernels on.

A kernel of the op waits inside itself on every other rank of the group, so every rank must call it at the same point
with the same shape and take the dispatcher's verdict alike. At a shape's first eager call each rank asks its
dispatcher, the ranks agree over the group's CPU group, and the verdict is kept for the process: the op runs where
every rank serves the shape with the same kernel. Inside a graph capture the route asks the group nothing: a shape
agreed at an eager call runs the op, any other is sglang's.

``AKLR_DISABLE=engram_owned_rows@1.0`` leaves every call to sglang. While exporting (``AKLR_EXPORT``) the dispatcher
sees every eager call of a shape the group declined too, so the export counts every such lookup the model makes."""

from __future__ import annotations

import logging

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.engram_owned_rows.contract import ENGRAM_OWNED_ROWS

__all__ = ["engram_owned_rows", "forget"]

_LOGGER = logging.getLogger(__name__)
# the group's verdict on a call by (device, shape, dtype, ranks): None where the op runs it, else why not
_AGREED: dict[tuple, FallbackReason | None] = {}


@api(ENGRAM_OWNED_ROWS)
def engram_owned_rows(values, tp_size=4, out=None): ...


def forget() -> None:
    """Forget the group's verdicts: the route asks the group again at each shape's next eager call. Every rank of the
    group forgets them at the same point, or none does."""
    _AGREED.clear()


@sglang_route("sglang.srt.layers.engram.EngramEmbedding._reduce_owned_rows", versions=("1.0.0",))
def _reduce_owned_rows(self, values):
    """sglang's sum over the TP group of the rows each rank looked up in its own hash columns, as
    ``engram_owned_rows`` on them viewed as [rows, columns, dim], where the group agreed to; else sglang's."""
    import torch
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    group = parallel.tp_group
    k = self._cols_per_rank
    if k is None or self.tp_size != group.world_size or parallel.tp_rank != group.rank_in_group:
        return FallbackReason.OUT_OF_CONTRACT
    n_cols = k * self.tp_size
    if (
        values.numel() == 0
        or not values.is_contiguous()
        or values.shape[-1] not in (self.dim, n_cols * self.dim)
        or (values.shape[-1] == self.dim and (values.dim() < 3 or values.shape[-2] != n_cols))
        or not _whole_world(group)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    rows = values.view(-1, n_cols, self.dim)
    key = (rows.device, tuple(rows.shape), rows.dtype, self.tp_size)
    capturing = torch.cuda.is_current_stream_capturing()
    first = key not in _AGREED
    if first:
        # the group agrees only at an eager call: a capture asks it nothing
        if capturing:
            return FallbackReason.NOT_WARMED
        _AGREED[key] = _agree(group, rows)
    reason = _AGREED[key]
    if reason is not None:
        if env.AKLR_EXPORT and not first and not capturing:
            engram_owned_rows.serving(rows, tp_size=self.tp_size)
        return reason
    out = engram_owned_rows(rows, tp_size=self.tp_size)
    if isinstance(out, FallbackReason):
        # the other ranks have launched it and wait in it for this one
        raise RuntimeError(
            f"aklr Engram owned rows: this rank's dispatcher declines ({out.value}) a call every TP rank agreed "
            f"to serve ({ENGRAM_OWNED_ROWS.contract_id} in AKLR_DISABLE runs sglang's)"
        )
    return out.view(values.shape)


def _whole_world(group) -> bool:
    """Whether ``group``'s ranks are torch.distributed's whole world in rank order: the same on every rank."""
    import torch.distributed as dist

    return (
        dist.is_initialized()
        and group.world_size == dist.get_world_size()
        and list(group.ranks) == list(range(group.world_size))
    )


def _agree(group, rows) -> FallbackReason | None:
    """The group's verdict on calls like ``rows``: None where every rank's dispatcher serves them with the same
    kernel, else this rank's own reason, or OUT_OF_CONTRACT where another rank's declines or the ranks' kernels
    differ. Collective over the group's CPU group: every rank makes the call at the same point."""
    import torch.distributed as dist

    served = engram_owned_rows.serving(rows, tp_size=group.world_size)
    own = served if isinstance(served, FallbackReason) else None
    verdict = (own.value, None) if own is not None else (None, served.content_hash)
    verdicts = [None] * group.world_size
    dist.all_gather_object(verdicts, verdict, group=group.cpu_group)
    if own is not None:
        return own
    declined = next((reason for reason, _ in verdicts if reason is not None), None)
    if declined is None and len({kernel for _, kernel in verdicts}) == 1:
        _LOGGER.info(
            "aklr Engram owned rows: %s rows of %s x %s %s on engram_owned_rows", *rows.shape, rows.dtype
        )
        return None
    _LOGGER.warning(
        "aklr Engram owned rows: %s rows of %s x %s %s stay sglang's: %s",
        *rows.shape,
        rows.dtype,
        f"a rank declines ({declined})" if declined else "the ranks serve them with different kernels",
    )
    return FallbackReason.OUT_OF_CONTRACT
