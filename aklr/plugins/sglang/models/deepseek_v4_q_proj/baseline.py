# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.contract.baseline import OpBaseline

__all__ = ["QProjBaseline"]


def _held(tensor, name, make):
    """``make(tensor)``, made once per tensor, as sglang holds it across calls."""
    held = getattr(tensor, name, None)
    if held is None:
        held = make(tensor)
        setattr(tensor, name, held)
    return held


class QProjBaseline(OpBaseline):
    def baseline(
        self, *, x, x_scale, wqkv_a, wqkv_a_scale, q_norm_weight, wq_b, wq_b_scale, kv_norm_weight, freqs,
        positions, swa_loc, swa_cache, q_norm_eps=1e-6, kv_norm_eps=1e-6, **_,
    ):  # fmt: skip
        """What sglang 1.0.0's MQALayer._forward_prepare runs on gfx950 for this part, through sglang's functions:
        wqkv_a on aiter's MXFP8 GEMM (fp8_hip.apply_dense > aiter_mxfp8_blockscaled_linear) of the input norm's
        operand, q_norm_fake_quant's rmsnorm_fake_quant_fp8 emitting MXFP8 for wq_b (its bf16 norm too, as sglang
        asks for it), wq_b on the same GEMM (wq_b_unroped), then _compute_kv_to_cache's
        fused_k_norm_rope_flashmla on the kv half, roping the query heads in place (the V4 pool's
        set_swa_key_buffer_radix_fused_norm_rope with q). The cache is written in place."""
        import torch
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.kernels.ops.attention.dsv4.norm_rope import fused_k_norm_rope_flashmla
        from sglang.kernels.ops.gemm.mxfp8_aiter_gfx95 import aiter_mxfp8_blockscaled_linear
        from sglang.kernels.ops.layernorm.rmsnorm_fake_quant_amd_gfx95 import rmsnorm_fake_quant_fp8

        q_rank = q_norm_weight.shape[0]
        qkv = aiter_mxfp8_blockscaled_linear(
            x,
            wqkv_a,
            wqkv_a_scale.view(torch.uint8),
            input_scale=x_scale.view(torch.uint8),
            weight_preshuffled=getattr(wqkv_a, "is_shuffled", False),
        )
        quant, _ = rmsnorm_fake_quant_fp8(qkv[:, :q_rank], q_norm_weight, q_norm_eps, emit_fp8=True)
        q = aiter_mxfp8_blockscaled_linear(
            quant.q,
            wq_b,
            wq_b_scale.view(torch.uint8),
            input_scale=quant.scale,
            weight_preshuffled=getattr(wq_b, "is_shuffled", False),
        )
        q = q.view(q.shape[0], -1, 512)
        freqs_cis = _held(
            freqs, "_aklr_sglang_cis", lambda t: torch.view_as_complex(t.view(t.shape[0], -1, 2)).contiguous()
        )
        pages = swa_cache.shape[0]
        fused_k_norm_rope_flashmla(
            kv=qkv[:, q_rank:], kv_weight=kv_norm_weight, eps=kv_norm_eps, freqs_cis=freqs_cis, positions=positions,
            out_loc=swa_loc, kvcache=swa_cache.as_strided((pages, swa_cache.stride(0)), (swa_cache.stride(0), 1)),
            page_size=swa_cache.shape[1], layout=KVLayout.V4, q=q,
        )  # fmt: skip
        return {"q": q, "q_lora": quant.q, "q_lora_scale": quant.scale}
