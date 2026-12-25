# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4's attention query projection on SGLang's gfx950 HIP path, as ``MQALayer._forward_prepare`` runs it
for a 32 x 32-block ue8m0 fp8 checkpoint (V4.1) on aiter's MXFP8 GEMM, with the K store that ropes the query (the
paged, non-unified SWA cache): the merged q/kv down-projection (wqkv_a) of the input norm's MXFP8 operand, the
query's RMSNorm quantized to MXFP8 (wq_b's operand, and the indexer's), wq_b, then the kv half's RMSNorm and RoPE
written into the SWA cache as V4 records, the query heads' RoPE dims turned in the same launch."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    GEMM_BF16_SNR,
    Deepseekv4Fp8KvCacheDistribution,
    Deepseekv4KvPages,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LogUniformDistribution,
    Preshuffle,
    SqnrBound,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.models.deepseek_v4_q_proj.baseline import QProjBaseline
from aklr.plugins.sglang.models.deepseek_v4_q_proj.reference import HEAD_DIM, KV_DIM, RECORD, QProjReference

__all__ = ["CONTRACTS", "DEEPSEEK_V4_Q_PROJ"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP8 = DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))
_F32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FINITE = FiniteDistribution()
_SCALES = LogUniformDistribution(log2_lo=-8, log2_hi=8)


def _fp8_weight(what: str, rows: str, cols: str, blocks: tuple[str, str]) -> dict[str, TensorSpec]:
    return {
        f"{what}": TensorSpec(
            description=f"{what}'s weight, [{rows}, {cols}] fp8 e4m3: in aiter's (16, 16) shuffle or row-major.",
            shape=(rows, cols),
            dtype=_FP8,
            distribution=_FINITE,
            lifetime="weight",
        ),
        f"{what}_scale": TensorSpec(
            description=(
                f"{what}'s scale per 32 x 32 block, compact row-major: one row per 32 weight rows (sglang's "
                "weight_scale_mx_e8m0)."
            ),
            shape=blocks,
            dtype=_E8M0,
            distribution=_SCALES,
            lifetime="weight",
        ),
    }


def _facts(shuffled: bool, layout: str) -> tuple[LayoutFact, ...]:
    return (
        LayoutFact(location="tensor_attr", name="wqkv_a.is_shuffled", expected_value=shuffled),
        LayoutFact(location="tensor_attr", name="wq_b.is_shuffled", expected_value=shuffled),
        LayoutFact(location="arg", name="layout", expected_value=layout),
    )


_SHUFFLED = {"wqkv_a": Preshuffle(tile=(16, 16)), "wq_b": Preshuffle(tile=(16, 16))}

DEEPSEEK_V4_Q_PROJ = OpContract(
    contract_id="deepseek_v4_q_proj@1.0",
    description=(
        "With dequant(v, s) an fp8 e4m3 value times its ue8m0 scale 2**(byte - 127) (one per 1 x 32 of an "
        "activation, per 32 x 32 block of a weight): qkv = bf16(dequant(x) @ dequant(wqkv_a).T); the query "
        "half qkv[:, :q_rank] RMS-normalized in f32 (eps q_norm_eps) times q_norm_weight, rounded to bf16, then "
        "each 32 consecutive columns quantized to fp8 e4m3 by the smallest power of two >= their amax / 448 "
        "(amax floored at 1e-10, exponent clamped to [1, 254], values clamped to +-448): q_lora the codes, "
        "q_lora_scale the exponent bytes. q = bf16(dequant(q_lora) @ dequant(wq_b).T) as n_heads heads of 512, "
        "the last 64 of each head turned GPT-J style (pair 2i, 2i + 1 by (cos, sin) = (freqs[position, 2i], "
        "freqs[position, 2i + 1]), in f32) and rounded to bf16. The kv half qkv[:, q_rank:] (512 wide) "
        "RMS-normalized in f32 (eps kv_norm_eps) times kv_norm_weight, its last 64 turned the same way, is "
        "written at slot swa_loc[t] of swa_cache as a V4 record: the 448 nope values E4M3 at a 64-block's E8M0 "
        "scale ceil(log2(max(amax, 1e-4) / 448)), the 64 rope values bf16. A row with a negative slot writes "
        "nothing; its query is turned all the same."
    ),
    op_type="deepseek_v4_q_proj",
    axes={
        "n_tokens": axis("Rows in this call.", 1, 65536, is_var=True),
        "hidden": axis("The reduction of wqkv_a: the model's hidden size.", 128, 65536, multiple_of=32),
        "q_rank": axis(
            "The query's LoRA rank: wqkv_a's query rows and wq_b's reduction.", 32, 16384, multiple_of=32
        ),
        "q_cols": axis(
            "wq_b's rows: the query heads on this rank, 512 wide each.", 512, 131072, multiple_of=512
        ),
        "n_positions": axis("Rows of the rotary table.", 1, 2**21, is_var=True, any_size=True),
        "n_swa_pages": axis("Pages of the SWA cache.", 1, 2**24, is_var=True, any_size=True),
        "swa_page": axis("Records a SWA page.", 1, 2**12, is_var=True, any_size=True),
        "qkv_rows": derived_axis("wqkv_a's rows: the query's, then the kv's 512.", f"q_rank + {KV_DIM}"),
        "qkv_blocks": derived_axis(
            "Rows of wqkv_a's scales: one per 32 weight rows.", f"(q_rank + {KV_DIM}) // 32"
        ),
        "hidden_blocks": derived_axis(
            "Scales per row of x and of wqkv_a: one per 32 columns.", "hidden // 32"
        ),
        "q_rank_blocks": derived_axis(
            "Scales per row of q_lora and of wq_b: one per 32 columns.", "q_rank // 32"
        ),
        "n_heads": derived_axis("Query heads on this rank.", f"q_cols // {HEAD_DIM}"),
        "q_col_blocks": derived_axis("Rows of wq_b's scales: one per 32 weight rows.", "q_cols // 32"),
    },
    # every row its own slot
    constraints=("n_swa_pages * swa_page >= n_tokens",),
    inputs={
        "x": TensorSpec(
            description="The attention input's MXFP8 codes, which the input norm wrote (sglang's x_quant.q).",
            shape=("n_tokens", "hidden"),
            dtype=_FP8,
            distribution=_FINITE,
        ),
        "x_scale": TensorSpec(
            description="x's scale per 1 x 32 (sglang's x_quant.scale).",
            shape=("n_tokens", "hidden_blocks"),
            dtype=_E8M0,
            distribution=_SCALES,
        ),
        **_fp8_weight("wqkv_a", "qkv_rows", "hidden", ("qkv_blocks", "hidden_blocks")),
        "q_norm_weight": TensorSpec(
            description="q_norm's weight.",
            shape=("q_rank",),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
        **_fp8_weight("wq_b", "q_cols", "q_rank", ("q_col_blocks", "q_rank_blocks")),
        "kv_norm_weight": TensorSpec(
            description="kv_norm's weight.",
            shape=(KV_DIM,),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "freqs": TensorSpec(
            description="Per position, the 32 rotary (cos, sin) pairs (sglang's freqs_cis as real pairs).",
            shape=("n_positions", 64),
            dtype=_F32,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "positions": TensorSpec(
            description="Each row's position.",
            shape=("n_tokens",),
            dtype=DTypeSpec(any_of=(DType.INT64, DType.INT32)),
            distribution=IntRangeDistribution(lo=0, hi="n_positions - 1"),
        ),
        "swa_loc": TensorSpec(
            description="Each row's slot in the SWA cache, page swa_loc // swa_page; negative: no write.",
            shape=("n_tokens",),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=IntRangeDistribution(lo=0, hi="n_swa_pages * swa_page - 1", distinct=True),
        ),
        "swa_cache": TensorSpec(
            description=(
                f"The layer's SWA cache, a page's bytes its records' data ({RECORD - 8} B: 448 E4M3 nope values "
                "and 64 bf16 rope values) then each record's 8 B (7 E8M0 codes, a code a 64-value block of the "
                "nope values, and a pad byte)."
            ),
            shape=("n_swa_pages", "swa_page", 1, RECORD),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            distribution=Deepseekv4Fp8KvCacheDistribution(),
            mutable=True,
            # the reference's check decodes the records the rows wrote and compares their values
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
        "q_norm_eps": ScalarSpec(
            description="q_norm's epsilon.", dtype=DType.FLOAT32, interval=(0.0, 1.0), default=1e-6
        ),
        "kv_norm_eps": ScalarSpec(
            description="kv_norm's epsilon (the attention's eps).",
            dtype=DType.FLOAT32,
            interval=(0.0, 1.0),
            default=1e-6,
        ),
    },
    outputs={
        "q": TensorSpec(
            description="The query heads, their last 64 dims turned, bf16.",
            shape=("n_tokens", "n_heads", HEAD_DIM),
            dtype=_BF16,
            error_bounds=GEMM_BF16_SNR,
        ),
        # Two correct kernels sum qkv in other fp32 orders: a bf16 value can round to its neighbour, and a group's
        # amax can cross a power of two, which halves or doubles its 32 codes. The codes' SQNR bound leaves room
        # for that, a scale may move by one.
        "q_lora": TensorSpec(
            description="The normalized query's MXFP8 codes: wq_b's operand, and the indexer's.",
            shape=("n_tokens", "q_rank"),
            dtype=_FP8,
            error_bounds=SqnrBound(min_sqnr_db=25.0),
        ),
        "q_lora_scale": TensorSpec(
            description="The ue8m0 exponent byte of each 32 columns' scale of q_lora: scale = 2**(byte - 127).",
            shape=("n_tokens", "q_rank_blocks"),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            error_bounds=ToleranceBound(absolute_tolerance=1, relative_tolerance=0),
        ),
    },
    # sglang's: its SWA pool's padded pages, the weights in aiter's (16, 16) shuffle when
    # SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE is on, else row-major (row_major for a contract's first)
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(detect_facts=_facts(False, "row_major")),
            "padded_pages": LayoutVariant(
                layouts={"swa_cache": Deepseekv4KvPages()}, detect_facts=_facts(False, "padded_pages")
            ),
            "shuffled_padded_pages": LayoutVariant(
                layouts={**_SHUFFLED, "swa_cache": Deepseekv4KvPages()},
                detect_facts=_facts(True, "padded_pages"),
            ),
        }
    ),
    reference=QProjReference(),
    baseline=QProjBaseline(),
)

CONTRACTS = (DEEPSEEK_V4_Q_PROJ,)
