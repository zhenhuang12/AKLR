# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Engram rows' all-reduce's api, and its route from SGLang 1.0.0's Engram lookup.

A DeepSeek-V4.1-Flash prefill step at TP4 looks up the rows of its two Engram layers with every rank holding a part
of the table (``EngramEmbedding._lookup``): each rank writes the rows its part owns, zeros elsewhere, and
``EngramEmbedding._reduce_owned_rows`` sums them over the TP group. On ROCm it hands ``values.view(torch.int32)`` to
``inplace_all_reduce``, a generic NCCL all-reduce in place (``GroupCoordinator._all_reduce_in_place`` ->
``torch.distributed.all_reduce``): [16384, 24, 128] int32 words, 201 MB, about 1.84 ms a call.

The route takes ``_reduce_owned_rows`` where SGLang sums the words (rows on a ROCm GPU, that view possible: rows
contiguous, of at least two dimensions, a row a whole number of words from a word's boundary); it hands them to
``engram_rows_all_reduce`` as [rows, words] and returns its sum as ``values``' dtype and shape. SGLang returns
``values`` summed in place; both its callers (``_lookup``, ``_dp_global_buffer_lookup``) read only the returned
rows, so the route leaves ``values`` as they are and returns the op's output. Every other call is SGLang's. Every
decision reads what every rank of the group has alike (the shapes, the capture state, the group's verdicts), so the
ranks take the same path.

The op's kernel waits inside itself on every other rank of the group, so every rank must take the dispatcher's
verdict alike: at a width's first call, every rank's at the same point, the group agrees on its ranks' verdicts over
its CPU group, and the serving kernel's group is set up through its package's ``runtime.setup(cpu_group, rank, world,
device)`` (once a package, group and device; None where it cannot be), its waits given up no sooner than
``WAIT_SECONDS``, its ``health[0]`` voted on after every call outside a graph (tp_all_reduce's ``failstop``). A width
any rank declines, or whose kernel group any rank cannot set up, stays SGLang's. Inside a graph capture only a width
agreed outside one is taken (``not_warmed`` otherwise). ``AKLR_DISABLE=engram_rows_all_reduce@1.0`` turns the route
off. While exporting (``AKLR_EXPORT``) the agreement's probe is the call's own rows and every later call of a declined
width is still asked, so the export counts every call the route takes."""

from __future__ import annotations

import importlib
import logging
import math

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.distributed.tp_all_reduce import failstop
from aklr.plugins.sglang.distributed.tp_all_reduce.api import _capturing, _gathered
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.engram_rows_all_reduce.contract import ENGRAM_ROWS_ALL_REDUCE

__all__ = ["WAIT_SECONDS", "engram_rows_all_reduce", "forget"]

_LOGGER = logging.getLogger(__name__)
# an in-kernel wait gives up after this long: a prefill rank can be late by more than a kernel's own default
WAIT_SECONDS = 600
# bytes of a word
_WORD = 4
# the group's verdict on rows of a width: the kernel's group state by (group, device, width), or None
_AGREED: dict[tuple, object | None] = {}
# kernel groups by (group, device, the kernel's package), None where it could not be set up
_GROUPS: dict[tuple, object | None] = {}


@api(ENGRAM_ROWS_ALL_REDUCE)
def engram_rows_all_reduce(inp, tp_size=4, out=None): ...


def forget() -> None:
    """Forget every width's verdict and every kernel group set up (a test's fresh process)."""
    _AGREED.clear()
    _GROUPS.clear()


def _tp_group():
    """SGLang's TP group coordinator, whose all-reduce ``_reduce_owned_rows`` calls."""
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().tp_group


def _words(values: torch.Tensor) -> torch.Tensor | None:
    """``values`` as [rows, words] int32 sharing its storage, as SGLang's ``view(torch.int32)`` reads it; None
    where that view cannot be."""
    if values.dim() < 2 or not values.is_contiguous():
        return None
    size = values.element_size()
    if (values.shape[-1] * size) % _WORD or (values.storage_offset() * size) % _WORD:
        return None
    return values.view(torch.int32).view(values.shape[0], math.prod(values.shape[1:]) * size // _WORD)


def _kernel_group(group, x: torch.Tensor):
    """The kernel group serving ``x``'s width on every rank, or None; asked once a width, every rank at the same
    call. The probe is one row (the op's rows are any count), the call's own while exporting."""
    key = (group.unique_name, x.device, x.shape[1])
    if key not in _AGREED:
        _AGREED[key] = _agree(group, x if env.AKLR_EXPORT else x[:1])
    return _AGREED[key]


def _agree(group, probe: torch.Tensor):
    """``_kernel_group``'s verdict: the ranks' dispatchers' verdicts and kernels agreed, then the kernel's group set
    up on every rank."""
    served = engram_rows_all_reduce.serving(probe, tp_size=group.world_size)
    if isinstance(served, FallbackReason):
        why, package = served.value, None
    else:
        why, package = "", served.misc["module_name"].rpartition(".")[0]
    verdicts = _gathered(group, (why, package))
    why = next((w for w, _ in verdicts if w), "")
    if not why and len({p for _, p in verdicts}) != 1:
        why = "the ranks' dispatchers serve it with different kernels"
    kernel = None
    if not why:
        kernel = _set_up(group, probe.device, package)
        if not all(_gathered(group, kernel is not None)):
            why, kernel = "a rank's kernel group could not be set up", None
    width = probe.shape[1]
    if kernel is None:
        _LOGGER.warning("aklr engram_rows_all_reduce: rows of %s words stay SGLang's (%s)", width, why)
    else:
        _LOGGER.warning(
            "aklr engram_rows_all_reduce: rows of %s words on %s by %s", width, group.unique_name, package
        )
    return kernel


def _set_up(group, device: torch.device, package: str):
    """The kernel package's group over SGLang's group on ``device``, set up and watched once."""
    key = (group.unique_name, device, package)
    if key not in _GROUPS:
        runtime = importlib.import_module(f"{package}.runtime")
        kernel = runtime.setup(group.cpu_group, group.rank_in_group, group.world_size, device)
        if kernel is not None:
            kernel.wait_seconds = max(kernel.wait_seconds, WAIT_SECONDS)
            failstop.watch(kernel, group.unique_name, device)
        _GROUPS[key] = kernel
    return _GROUPS[key]


@sglang_route("sglang.srt.layers.engram.EngramEmbedding._reduce_owned_rows", versions=("1.0.0",))
def _reduce_owned_rows(self, values):
    """The TP group's sum of a lookup's rows as words through ``engram_rows_all_reduce``, in ``values``' dtype and
    shape; every other call is SGLang's."""
    # SGLang sums the words on a GPU under ROCm (its ``_is_hip and values.is_cuda``), the values elsewhere
    x = _words(values) if torch.version.hip is not None and values.is_cuda else None
    if x is None:
        return FallbackReason.OUT_OF_CONTRACT
    if ENGRAM_ROWS_ALL_REDUCE.contract_id in env.disabled_contracts():
        return FallbackReason.DISABLED
    if x.shape[0] == 0:
        # nothing to sum, on every rank alike
        return values
    group = _tp_group()
    capturing = _capturing()
    first = (group.unique_name, x.device, x.shape[1]) not in _AGREED
    if first and capturing:
        # no agreement inside a capture: an eager call of the width outside one makes it
        return FallbackReason.NOT_WARMED
    if _kernel_group(group, x) is None:
        if env.AKLR_EXPORT and not first:
            # a width the group declined: the dispatcher still sees the call, so the export counts it
            engram_rows_all_reduce.serving(x, tp_size=group.world_size)
        return FallbackReason.NO_WORKLOAD
    out = engram_rows_all_reduce(x, tp_size=group.world_size)
    if isinstance(out, FallbackReason):
        # the other ranks have launched it and wait in it for this one
        raise RuntimeError(
            f"aklr engram_rows_all_reduce: this rank's dispatcher declines ({out.value}) the rows every rank of "
            f"{group.unique_name} agreed to serve ({ENGRAM_ROWS_ALL_REDUCE.contract_id} in AKLR_DISABLE runs "
            "SGLang's)"
        )
    if not capturing:
        try:
            failstop.check(group.unique_name, x.device, group.cpu_group)
        except RuntimeError as e:
            raise RuntimeError(
                f"aklr engram_rows_all_reduce: {e} ({ENGRAM_ROWS_ALL_REDUCE.contract_id} in AKLR_DISABLE runs "
                "SGLang's Engram all-reduce)"
            ) from e
    return out.view(values.dtype).view(values.shape)
