# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.models.deepseek_v4_q_proj.contract import DEEPSEEK_V4_Q_PROJ

__all__ = ["MODEL", "deepseek_v4_q_proj"]

MODEL = "sglang.srt.models.deepseek_v4"
_VERSIONS = ("1.0.0",)
# from this many rows sglang's aiter route hands a GEMM to its FlyDSL kernel (fp8_hip._FLYDSL_MXFP8_MIN_M)
_FLYDSL_MIN_ROWS = 2048


@api(DEEPSEEK_V4_Q_PROJ)
def deepseek_v4_q_proj(
    x,
    x_scale,
    wqkv_a,
    wqkv_a_scale,
    q_norm_weight,
    wq_b,
    wq_b_scale,
    kv_norm_weight,
    freqs,
    positions,
    swa_loc,
    swa_cache,
    layout="row_major",
    q_norm_eps=1e-6,
    kv_norm_eps=1e-6,
    q=None,
    q_lora=None,
    q_lora_scale=None,
): ...


def _on_aiter_gemm(linear, rows: int) -> bool:
    """Whether sglang runs ``linear`` on aiter's MXFP8 GEMM (fp8_hip.apply_dense's aiter route), with no bias,
    and not on its FlyDSL kernel at this many rows."""
    method = getattr(linear, "quant_method", None)
    backend = getattr(method, "mxfp8_dense_backend", None)
    return (
        backend is not None
        and not getattr(method, "use_marlin", False)
        and getattr(method, "block_fp8_as_mxfp8", False)
        and backend.is_gfx95()
        and backend.is_gfx95_mxfp8_aiter()
        and getattr(linear, "block_fp8_mxfp8_ready", False)
        and getattr(linear, "bias", None) is None
        and not (getattr(linear, "weight_scale_mx_flydsl", None) is not None and rows >= _FLYDSL_MIN_ROWS)
    )


def _weight(linear):
    """``linear``'s fp8 weight as the op reads it: a view marked ``is_shuffled`` when sglang keeps it in aiter's
    (16, 16) shuffle, which sglang's parameter may not carry after copy_or_rebind_param."""
    weight = linear.weight
    if not getattr(linear, "mxfp8_aiter_preshuffled", False) or getattr(weight, "is_shuffled", False) is True:
        return weight
    marked = weight.view(weight.shape)
    marked.is_shuffled = True
    return marked


_RECORD = 584  # a V4 record's bytes: 576 of data, then 8 of scales


def _pages(cache, records: int):
    """sglang's V4 SWA buffer, uint8 [pages, page bytes] of ``records`` records a page padded to 576 bytes, as the
    op takes it: a (pages, records, 1, 584) view of its pages; None for another buffer."""
    import torch

    if not (
        cache.dtype == torch.uint8
        and cache.dim() == 2
        and cache.is_contiguous()
        and cache.shape[1] == -(-records * _RECORD // 576) * 576
    ):
        return None
    return cache.as_strided((cache.shape[0], records, 1, _RECORD), (cache.stride(0), _RECORD, _RECORD, 1))


def _declines(self, x_quant, q_out, forward_batch) -> bool:
    """Whether sglang takes another branch of _forward_prepare than the op's: the HIP one that projects q / kv with
    wqkv_a on aiter's MXFP8 GEMM of the input norm's MXFP8 operand, quantizes the query norm for wq_b
    (q_norm_fake_quant) and has the K store rope the query (compute_q_b > wq_b_unroped, _compute_kv_to_cache)."""
    import sys

    from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import Mxfp8Activation
    from sglang.srt.layers.attention.dsv4.unified_kv_gate import is_unified_kv_triton
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_hip import fuses_q_rope_into_k_store
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.utils import is_gfx95_supported, is_hip, is_npu

    model = sys.modules[MODEL]
    if not (is_hip() and is_gfx95_supported()) or is_npu():
        return True
    if not isinstance(x_quant, Mxfp8Activation) or not self.fuse_wqa_wkv:
        return True
    # fused qk norm-rope (a query head norm, or the unified KV), context parallel, the replay-tail graph's store
    if self.use_fused_qk_norm_rope or is_unified_kv_triton() or model.is_cp_active(forward_batch):
        return True
    if forward_batch.forward_mode.is_idle() or model.in_replay_tail_graph():
        return True
    # wq_b without the RoPE, which the K store applies (also off for the bf16 kv quant source)
    if not fuses_q_rope_into_k_store(self, q_out, unified=False, use_cp=False):
        return True
    if not getattr(self, "fused_rmsnorm_fake_quant", False):
        return True
    # a low-ratio layer's sources in an extend's breakable graph, which sglang may run as an eager break
    if _low_ratio(self) and forward_batch.forward_mode.is_extend() and is_in_breakable_cuda_graph():
        return True
    rows = x_quant.q.shape[0]
    if not (_on_aiter_gemm(self.wqkv_a, rows) and _on_aiter_gemm(self.wq_b, rows)):
        return True
    # the op sums in an order of its own
    return bool(get_exec().deterministic.enable_deterministic_inference)


def _swa_cache(self):
    """The layer's SWA cache as the op takes it, or None where the pool stores otherwise."""
    import sys

    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

    pool = sys.modules[MODEL].get_token_to_kv_pool()
    if getattr(pool, "uniform_fp8", False) or getattr(pool, "kv_layout", None) is not KVLayout.V4:
        return None
    return _pages(pool.get_swa_raw_buffer(self.layer_id), pool.swa_page_size)


def _low_ratio(self) -> bool:
    """Whether the layer's indexer and compressor run as sglang's low-ratio (1 or 2) sources."""
    return self.compress_ratio in (1, 2) and (self.compressor is not None or self.indexer is not None)


def _sources(self, x, q_lora, positions, forward_batch, attn_backend) -> None:
    """The rest of sglang's _forward_prepare on this branch: the indexer and the compressors, which read the
    quantized q_lora (no context parallel; a low-ratio layer's sources in the graph, _declines keeps the eager
    break on sglang)."""
    if _low_ratio(self):
        attn_backend.forward_low_ratio_sources(
            layer=self, x=x, q_lora=q_lora, positions=positions, forward_batch=forward_batch
        )
        return
    if self.indexer is not None:
        self.indexer(
            x=x, q_lora=q_lora, forward_batch=forward_batch, attn_backend=attn_backend, q_lora_quant=None
        )
    if self.compressor is not None:
        attn_backend.forward_core_compressor(x, forward_batch, self.layer_id, self.compressor)


@sglang_route(f"{MODEL}.MQALayer._forward_prepare", versions=_VERSIONS)
def _forward_prepare(
    self,
    x,
    positions,
    forward_batch,
    attn_backend,
    q_out=None,
    x_quant=None,
    q_rope_out=None,
    k_nope_out=None,
    k_rope_out=None,
):
    """The query projection of the gfx950 decode / verify (its four launches: wqkv_a, the query norm's MXFP8
    quant, wq_b and the K store that ropes the query) in the op, then sglang's indexer and compressors on the
    quantized q_lora, as sglang hands them on; (q, None) as sglang returns it here. Every other branch, and a call
    the op declines, stays on sglang's code, its routes on the single GEMMs included."""
    import torch

    if _declines(self, x_quant, q_out, forward_batch):
        return FallbackReason.OUT_OF_CONTRACT
    cache = _swa_cache(self)
    if cache is None:
        return FallbackReason.OUT_OF_CONTRACT
    from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import Mxfp8Activation

    out = deepseek_v4_q_proj(
        x=x_quant.q,
        x_scale=x_quant.scale,
        wqkv_a=_weight(self.wqkv_a),
        wqkv_a_scale=self.wqkv_a.weight_scale_mx_e8m0,
        q_norm_weight=self.q_norm.weight.data,
        wq_b=_weight(self.wq_b),
        wq_b_scale=self.wq_b.weight_scale_mx_e8m0,
        kv_norm_weight=self.kv_norm.weight.data,
        freqs=torch.view_as_real(self.freqs_cis).flatten(-2),
        positions=positions,
        swa_loc=attn_backend.get_swa_out_cache_loc(forward_batch),
        swa_cache=cache,
        layout="padded_pages",
        q_norm_eps=float(self.q_norm.variance_epsilon),
        kv_norm_eps=float(self.eps),
    )
    if isinstance(out, FallbackReason):
        return out
    q, q_lora, q_lora_scale = out
    _sources(self, x, Mxfp8Activation(q_lora, q_lora_scale), positions, forward_batch, attn_backend)
    return q, None
