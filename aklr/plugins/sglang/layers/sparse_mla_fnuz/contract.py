# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""sparse_mla_verify@1.0 on gfx942's fp8: the KV pool and the query sglang holds as float8_e4m3fnuz, which
that contract does not state (its q and kv_cache are float8_e4m3fn), and a row with or without a RoPE part
(GLM-5.3-Flash's MLA has none: qk_rope_head_dim 0, a row is its 512-value latent)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    SqnrBound,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.layers.sparse_mla_fnuz.baseline import SparseMlaVerifyFnuzBaseline
from aklr.plugins.sglang.layers.sparse_mla_fnuz.reference import SparseMlaVerifyFnuzReference

__all__ = ["CONTRACTS", "ROPE_DIMS", "SPARSE_MLA_VERIFY_FNUZ"]

_FNUZ = DTypeSpec(any_of=(DType.FLOAT8_E4M3FNUZ,))
_FINITE = FiniteDistribution()
_POSITIVE_FLOAT32 = (2.0**-149, DTYPE_TRAITS["float32"].largest_finite_value)
# A row's RoPE part: the DSA models' 64 values, or none (GLM-5.3-Flash)
ROPE_DIMS = (64, 0)
# The pool's bytes: sglang's GLM-5.3-Flash pool on an MI300X rank is 8589056 rows of 512 (4.4 GB), past
# 32-bit offsets, so a kernel addresses rows with 64-bit offsets
_POOL_BYTES = 2**40

SPARSE_MLA_VERIFY_FNUZ = OpContract(
    contract_id="sparse_mla_verify_fnuz@1.0",
    description=(
        "sglang's DSA sparse MLA on one rank, kv_b_proj absorbed, as its speculative "
        "decoding's target_verify, draft_extend and draft decode steps run it through "
        "tilelang_sparse_fwd on gfx942: each head of each token attends the KV "
        "pool rows its top-k slots name (-1: none) with scores q . row * sm_scale over the whole row, "
        "q and the rows the float8_e4m3fnuz values sglang holds, unscaled; the output is the "
        "softmax-weighted sum of the rows' latent parts (a row less its last rope_dim values), "
        "0 for a token that reads no row."
    ),
    op_type="sparse_mla_fnuz",
    axes={
        "n_tokens": axis("Tokens in this call, one query each.", 1, 65536, is_var=True),
        "n_heads": axis("Query heads on this rank.", 1, 128),
        "kv_dim": axis("A query head and a KV row: the latent, then rope_dim RoPE values.", 128, 576),
        "topk": axis("Top-k entries per token.", 1, 65536),
        "n_slots": axis("Rows of the KV pool.", 1, 2**31 - 1, is_var=True, any_size=True),
        "kv_lora_rank": derived_axis(
            "The latent's width: a row's first part, and the output's.",
            "kv_dim - rope_dim",
        ),
    },
    attrs={
        "native": attr(
            "The sglang kernel the call replaces, the baseline: tilelang_sparse_fwd.",
            "tilelang",
            default="tilelang",
            param_name="native",
        ),
        "rope_dim": attr(
            "A row's RoPE part, its last values: 64, or 0 (GLM-5.3-Flash).",
            *ROPE_DIMS,
            default=64,
            param_name="rope_dim",
        ),
    },
    constraints=(
        "kv_lora_rank % 128 == 0",
        # distinct top-k entries, -1 among them
        "topk <= n_slots + 1",
        f"n_slots * kv_dim <= {_POOL_BYTES}",
    ),
    inputs={
        "q": TensorSpec(
            description=(
                "Each token's query per head: q_nope times W_UK (the latent's basis), then the RoPE'd q_pe."
            ),
            shape=("n_tokens", "n_heads", "kv_dim"),
            dtype=_FNUZ,
            distribution=_FINITE,
        ),
        "kv_cache": TensorSpec(
            description="This layer's KV pool: a row per slot, the latent then the RoPE part.",
            shape=("n_slots", "kv_dim"),
            dtype=_FNUZ,
            distribution=_FINITE,
        ),
        "topk_indices": TensorSpec(
            description="The slots each token attends; -1: none.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            # drawn with replacement: a distinct draw keys every slot of the pool for every token
            # (n_tokens x n_slots int64, 520 GiB for a prefill chunk of 8192 tokens on GLM-5.3-Flash's
            # 8.6M-slot pool), and a repeated slot is weighed twice alike by the reference and a kernel
            distribution=IntRangeDistribution(lo=-1, hi="n_slots - 1"),
        ),
        "sm_scale": ScalarSpec(
            description="Multiplies every score.",
            dtype=DType.FLOAT32,
            interval=_POSITIVE_FLOAT32,
            default=0.0625,
        ),
    },
    outputs={
        "output": TensorSpec(
            description=(
                "Each head's output in the latent's basis: the rows' latent parts "
                "weighed by the softmax of their scores."
            ),
            shape=("n_tokens", "n_heads", "kv_lora_rank"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            # sglang's kernels round the softmax weights to bf16 or fp8: about 33 dB on these inputs
            error_bounds=SqnrBound(min_sqnr_db=20.0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=SparseMlaVerifyFnuzReference(),
    baseline=SparseMlaVerifyFnuzBaseline(),
)

CONTRACTS = (SPARSE_MLA_VERIFY_FNUZ,)
