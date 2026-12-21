# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import logging

from aklr.core.platform.device import DeviceTarget
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.mqa_logits.contract import FP8_MQA_LOGITS, ROW_ALIGN

__all__ = ["fp8_mqa_logits"]

_LOGGER = logging.getLogger(__name__)
_described = False


def _as_op_takes(t, dtype=None):
    """``t`` as the op's row-major layout takes it: contiguous, 16-byte aligned, a window bound as
    int32 (aiter takes int64 too), a per-key scale as one dimension."""
    import torch

    if dtype is torch.int32 and t.dtype == torch.int64:
        t = t.to(torch.int32)
    if t.dim() == 2 and t.shape[-1] == 1 and dtype is torch.float32:
        t = t.reshape(-1)
    if not t.is_contiguous() or t.data_ptr() % 16 != 0:
        t = t.contiguous() if not t.is_contiguous() else t.clone()
    return t


def _describe_once(reason, arguments):
    """One warning per process naming each argument's dtype, shape, strides and alignment, for
    the first call dispatch finds no Point for."""
    global _described
    if _described or reason is not FallbackReason.OUT_OF_CONTRACT:
        return
    _described = True
    _LOGGER.warning(
        "[aklr fp8_mqa_logits] out_of_contract: %s",
        " ".join(
            f"{name}={tuple(t.shape)}:{t.dtype}:{t.stride()}:{t.data_ptr() % 16}"
            for name, t in arguments.items()
        ),
    )


@api(FP8_MQA_LOGITS)
def fp8_mqa_logits(q, kv, kv_scales, weights, cu_starts, cu_ends, logits, no_values=None): ...


# sglang imports it under aiter's compatibility name inside the DSA indexer's ragged top-k, the
# prefill (extend without speculation) logits
@sglang_route("aiter.ops.triton.fp8_mqa_logits.fp8_mqa_logits", versions=("0.5.22", "0.5.23"))
def _fp8_mqa_logits(
    Q, KV, kv_scales, weights, cu_starts, cu_ends, clean_logits=True, out=None, out_offsets=None
):
    """The logits as one op call into the [rows, keys rounded up to 256] float32 buffer aiter
    allocates, returned as aiter returns it: its first keys columns, -inf outside the windows
    when the call asks for clean logits. On gfx942 queries and keys that are FN reach the op as
    aiter recasts them there: halved into FNUZ, each doubling the scales (the key-pool path
    labels its keys FN on every arch). A call (a newer aiter's) writing into the caller's
    buffer stays on aiter."""
    import torch

    if out is not None or out_offsets is not None:
        return FallbackReason.OUT_OF_CONTRACT
    # the key-pool path slices rows, keys and their scales out of larger tensors at any offset
    cu_starts, cu_ends = (_as_op_takes(t, torch.int32) for t in (cu_starts, cu_ends))
    kv_scales, weights = (_as_op_takes(t, torch.float32) for t in (kv_scales, weights))
    Q, KV = _as_op_takes(Q), _as_op_takes(KV)
    n_keys = KV.shape[0]
    width = -(-n_keys // ROW_ALIGN) * ROW_ALIGN
    logits = torch.empty((Q.shape[0], width), dtype=torch.float32, device=Q.device)
    fn, fnuz = torch.float8_e4m3fn, torch.float8_e4m3fnuz
    is_gfx942 = DeviceTarget.current(Q.device).arch == "gfx942"
    recast_q, recast_kv = (is_gfx942 and t.dtype == fn for t in (Q, KV))
    arguments = dict(
        q=Q.view(fnuz) if recast_q else Q,
        kv=KV.view(fnuz) if recast_kv else KV,
        kv_scales=kv_scales,
        weights=weights,
        cu_starts=cu_starts,
        cu_ends=cu_ends,
        logits=logits,
    )
    if recast_q or recast_kv or clean_logits:
        # asked first, on stand-ins of the recast tensors: a call aiter keeps pays for neither
        # the recast nor the fill
        reason = fp8_mqa_logits.fallback_reason(**arguments)
        if reason is not None:
            _describe_once(reason, arguments)
            return reason
        if recast_q:
            arguments["q"] = (Q.to(torch.float32) * 0.5).to(fnuz)
        if recast_kv:
            arguments["kv"] = (KV.to(torch.float32) * 0.5).to(fnuz)
        if recast_q or recast_kv:
            arguments["kv_scales"] = kv_scales.to(torch.float32) * (2.0 ** (recast_q + recast_kv))
        if clean_logits:
            logits.fill_(float("-inf"))
    result = fp8_mqa_logits(**arguments)
    if isinstance(result, FallbackReason):
        _describe_once(result, arguments)
        return result
    return logits[:, :n_keys]
