# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.platform.device import DeviceTarget
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.mqa_logits.contract import FP8_MQA_LOGITS, ROW_ALIGN

__all__ = ["fp8_mqa_logits"]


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
    # the chunked path slices the window bounds at any row; ops take 16-byte aligned tensors
    cu_starts, cu_ends = (t if t.data_ptr() % 16 == 0 else t.clone() for t in (cu_starts, cu_ends))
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
        return result
    return logits[:, :n_keys]
