# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import to_float32

# a V4 record's bytes and how the pool lays them out are deepseek_v41's (its DSpark KV inject writes the same records)
from aklr.plugins.sglang.models.deepseek_v41.reference import RECORD, _pool_failure, _write_records

__all__ = ["HEAD_DIM", "KV_DIM", "RECORD", "ROPE_DIM", "QProjReference"]

HEAD_DIM = 512  # a query head's width
KV_DIM = 512  # the kv half of wqkv_a: one 512-wide head
ROPE_DIM = 64  # the dims RoPE turns, the last of a head


def _dequant(codes, scales, block_rows: int):
    """fp8 e4m3 codes in float32 times their ue8m0 scale, one per block_rows x 32."""
    values = to_float32(codes, "float8_e4m3fn")
    s = to_float32(scales, "float8_e8m0").repeat_interleave(block_rows, dim=0)[: values.shape[0]]
    return (values.unflatten(-1, (-1, 32)) * s.unsqueeze(-1)).flatten(-2)


def _mxfp8(y):
    """Each 32 consecutive columns of float32 y over the smallest power of two >= their amax / 448 (amax floored at
    1e-10, exponent clamped to [1, 254]), clamped to +-448, as fp8 e4m3; (codes, exponent bytes, scales)."""
    grouped = y.unflatten(-1, (-1, 32))
    raw = (grouped.abs().amax(-1).clamp_min(1e-10) * (1.0 / 448.0)).contiguous().view(torch.int32)
    exponent = (((raw >> 23) & 0xFF) + ((raw & 0x7FFFFF) != 0).int()).clamp(1, 254)
    scale = (exponent << 23).contiguous().view(torch.float32)
    codes = (grouped / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).flatten(-2)
    return codes, exponent.to(torch.uint8), scale


def _rms_norm(x, weight, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.float()


def _rope(x, freqs):
    """GPT-J style on the last ROPE_DIM dims of x [rows, ..., width]: pair 2i, 2i + 1 turned by (cos, sin) =
    freqs[:, 2i], freqs[:, 2i + 1] (one row of freqs a row of x)."""
    cos, sin = freqs[:, 0::2], freqs[:, 1::2]
    while cos.dim() < x.dim():
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    head, tail = x[..., :-ROPE_DIM], x[..., -ROPE_DIM:]
    even, odd = tail[..., 0::2], tail[..., 1::2]
    turned = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
    return torch.cat((head, turned), dim=-1)


class QProjReference(OpReference):
    """Its check: the SWA cache by its decoded records (deepseek_v41's ``_pool_failure``)."""

    def reference(
        self, *, x, x_scale, wqkv_a, wqkv_a_scale, q_norm_weight, wq_b, wq_b_scale, kv_norm_weight, freqs,
        positions, swa_loc, swa_cache, q_norm_eps=1e-6, kv_norm_eps=1e-6, **_,
    ):  # fmt: skip
        """The GEMMs from exactly dequantized operands in float32, each rounded once to bf16; the norms, the
        quantization and the rotations in float32 as the contract states."""
        q_rank = q_norm_weight.shape[0]
        qkv = (_dequant(x, x_scale, 1) @ _dequant(wqkv_a, wqkv_a_scale, 32).T).to(torch.bfloat16).float()
        normed = _rms_norm(qkv[:, :q_rank], q_norm_weight, q_norm_eps).to(torch.bfloat16).float()
        codes, exponent, scale = _mxfp8(normed)
        operand = (codes.float().unflatten(-1, (-1, 32)) * scale.unsqueeze(-1)).flatten(-2)
        q = (operand @ _dequant(wq_b, wq_b_scale, 32).T).to(torch.bfloat16).float()
        pair = freqs.float()[positions.long()]
        q = _rope(q.unflatten(-1, (-1, HEAD_DIM)), pair).to(torch.bfloat16)
        kv = _rope(_rms_norm(qkv[:, q_rank:], kv_norm_weight, kv_norm_eps), pair)
        cache = swa_cache.clone()
        slots = swa_loc.long()
        _write_records(cache, slots, kv)
        return {"q": q, "q_lora": codes, "q_lora_scale": exponent, "swa_cache": cache, "written_slots": slots}

    def check(self, outputs, expected, schema):
        failures = super().check({**outputs, "swa_cache": expected["swa_cache"]}, expected, schema)
        if why := _pool_failure(outputs["swa_cache"], expected["swa_cache"], expected["written_slots"]):
            failures["swa_cache"] = why
        return failures
