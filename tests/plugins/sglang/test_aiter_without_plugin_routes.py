# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The routes that take aiter's Triton block-scaled fp8 GEMM and its fused MoE on sglang's side, for an
image whose aiter has no plugin interface (sglang 0.5.22's): what the op is given, what the caller gets
back, and the calls that stay on aiter, on a stand-in of each op."""

import enum

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers import aiter_without_plugin as routes

GEMM_TARGET = "aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale.gemm_a8w8_blockscale"
MOE_TARGET = "aiter.fused_moe.fused_moe"
DECLARED = {declared.target: declared for declared in hook.routes()}
FNUZ = torch.float8_e4m3fnuz


class Activation(enum.Enum):
    Silu = 0
    Gelu = 1


class Quant(enum.Enum):
    per_1x32 = 3
    per_128x128 = 4


class Op:
    """An op stand-in that records its calls and returns ``result``, or serves nothing for ``reason``."""

    def __init__(self, result=None, reason=None):
        self.result, self.reason, self.calls, self.asked = result, reason, [], []

    def fallback_reason(self, *args, **kwargs):
        self.asked.append((args, kwargs))
        return self.reason

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.reason if self.reason is not None else self.result


def test_both_routes_are_declared_for_sglang_0_5_22_only():
    for target in (GEMM_TARGET, MOE_TARGET):
        assert DECLARED[target].versions == ("0.5.22",)


# --- the GEMM ------------------------------------------------------------------------------------


def gemm_inputs(m=4, n=256, k=512):
    x = torch.zeros(m, k).to(FNUZ)
    w = torch.zeros(n, k).to(FNUZ)
    x_scale = torch.ones(m, k // 128)
    w_scale = torch.ones(n // 128, k // 128)
    return x, w, x_scale, w_scale


@pytest.fixture
def gemm_op(monkeypatch):
    """The fnuz op, which every call of sglang on gfx942 is for."""
    stand_in = Op(result=torch.full((4, 256), 7.0, dtype=torch.bfloat16))
    monkeypatch.setattr(routes, "gemm_a8w8_blockscale_fnuz", stand_in)
    return stand_in


@pytest.fixture
def gemm_fn_op(monkeypatch):
    stand_in = Op(result=torch.full((4, 256), 5.0, dtype=torch.bfloat16))
    monkeypatch.setattr(routes, "gemm_a8w8_blockwise_scaled", stand_in)
    return stand_in


def test_gemm_hands_the_op_aiters_operands_and_dtype(gemm_op, gemm_fn_op):
    x, w, x_scale, w_scale = gemm_inputs()
    out = DECLARED[GEMM_TARGET].route(x, w, x_scale, w_scale, torch.bfloat16)
    assert torch.equal(out, gemm_op.result)
    ((args, kwargs),) = gemm_op.calls
    assert all(a is b for a, b in zip(args, (x, w, x_scale, w_scale)))
    assert kwargs == {"out_dtype": torch.bfloat16, "out": None}
    assert gemm_fn_op.calls == []


def test_gemm_on_e4m3fn_goes_to_the_blockwise_scaled_op(gemm_op, gemm_fn_op):
    x, w, x_scale, w_scale = gemm_inputs()
    x, w = x.float().to(torch.float8_e4m3fn), w.float().to(torch.float8_e4m3fn)
    out = DECLARED[GEMM_TARGET].route(x, w, x_scale, w_scale, torch.bfloat16)
    assert torch.equal(out, gemm_fn_op.result)
    ((_, kwargs),) = gemm_fn_op.calls
    assert kwargs == {"out_dtype": torch.bfloat16, "out": None, "operand_format": "none:none"}
    assert gemm_op.calls == []


def test_gemm_with_the_callers_buffer_writes_into_it(gemm_op):
    x, w, x_scale, w_scale = gemm_inputs()
    y = torch.empty(4, 256, dtype=torch.float16)
    DECLARED[GEMM_TARGET].route(x, w, x_scale, w_scale, torch.bfloat16, y)
    ((_, kwargs),) = gemm_op.calls
    # aiter's dtype only sizes a new buffer: the given one's is the result's
    assert kwargs["out"] is y and kwargs["out_dtype"] == torch.float16


@pytest.mark.parametrize(
    "change",
    [
        {"skip_reduce": True},
        {"backend": "gluon"},
        {"dtype": None},
    ],
)
def test_gemm_calls_outside_the_contract_stay_on_aiter(gemm_op, change):
    x, w, x_scale, w_scale = gemm_inputs()
    arguments = {"dtype": torch.bfloat16, **change}
    assert DECLARED[GEMM_TARGET].route(x, w, x_scale, w_scale, **arguments) is FallbackReason.OUT_OF_CONTRACT
    assert gemm_op.calls == []


def test_gemm_with_e8m0_or_strided_scales_stays_on_aiter(gemm_op):
    x, w, x_scale, w_scale = gemm_inputs()
    route = DECLARED[GEMM_TARGET].route
    e8m0 = x_scale.to(torch.uint8)
    assert route(x, w, e8m0, w_scale, torch.bfloat16) is FallbackReason.OUT_OF_CONTRACT
    strided = torch.ones(x_scale.shape[1], x_scale.shape[0]).t()
    assert route(x, w, strided, w_scale, torch.bfloat16) is FallbackReason.OUT_OF_CONTRACT
    assert gemm_op.calls == []


def test_gemm_an_op_that_serves_nothing_returns_its_reason(monkeypatch):
    monkeypatch.setattr(routes, "gemm_a8w8_blockwise_scaled", Op(reason=FallbackReason.NO_SCHEMA))
    x, w, x_scale, w_scale = gemm_inputs()
    assert DECLARED[GEMM_TARGET].route(x, w, x_scale, w_scale, torch.bfloat16) is FallbackReason.NO_SCHEMA


# --- the fused MoE -------------------------------------------------------------------------------


def moe_inputs(tokens=3, experts=4, dim=256, inter=128, topk=2):
    hidden = torch.zeros(tokens, dim, dtype=torch.bfloat16)
    w1 = torch.zeros(experts, 2 * inter, dim).to(FNUZ)
    w2 = torch.zeros(experts, dim, inter).to(FNUZ)
    topk_weight = torch.ones(tokens, topk)
    topk_ids = torch.zeros(tokens, topk, dtype=torch.int32)
    w1_scale = torch.ones(experts, 2 * inter // 128, dim // 128)
    w2_scale = torch.ones(experts, dim // 128, inter // 128)
    return hidden, w1, w2, topk_weight, topk_ids, w1_scale, w2_scale


@pytest.fixture
def moe_op(monkeypatch):
    stand_in = Op(result=torch.full((3, 256), 5.0, dtype=torch.bfloat16))
    monkeypatch.setattr(routes, "fused_moe_fp8_blockscale_fnuz", stand_in)
    monkeypatch.setattr(routes, "_drop_presort", lambda: None)
    return stand_in


def moe_call(**change):
    hidden, w1, w2, topk_weight, topk_ids, w1_scale, w2_scale = moe_inputs()
    arguments = {"activation": Activation.Silu, "quant_type": Quant.per_128x128, **change}
    return DECLARED[MOE_TARGET].route(
        hidden_states=hidden,
        w1=w1,
        w2=w2,
        topk_weight=topk_weight,
        topk_ids=topk_ids,
        w1_scale=w1_scale,
        w2_scale=w2_scale,
        moe_sorting_dispatch_policy=1,
        **arguments,
    )


def test_moe_hands_the_fnuz_op_sglangs_call(moe_op):
    expert_mask = torch.ones(8, dtype=torch.int32)
    out = moe_call(dtype=torch.bfloat16, expert_mask=expert_mask)
    assert torch.equal(out, moe_op.result)
    ((args, kwargs),) = moe_op.calls
    assert len(args) == 7 and args[0].dtype == torch.bfloat16 and args[1].dtype == FNUZ
    assert args[5].shape == (4, 2, 2) and args[6].shape == (4, 2, 1)
    assert kwargs == {
        "expert_mask": expert_mask,
        "swiglu_limit": None,
        "out_dtype": torch.bfloat16,
        "out": None,
    }


def test_moe_hands_the_fnuz_op_glm_5_3_flashs_silu_clamp(moe_op):
    """sglang 0.5.22 passes GLM-5.3-Flash's swiglu_limit=10.0 on every MoE call of the model."""
    moe_call(swiglu_limit=10.0)
    ((_, kwargs),) = moe_op.calls
    assert kwargs["swiglu_limit"] == 10.0


@pytest.mark.parametrize("limit", [0.0, float("inf")])
def test_moe_a_limit_aiter_reads_as_none_is_none(moe_op, limit):
    moe_call(swiglu_limit=limit)
    ((_, kwargs),) = moe_op.calls
    assert kwargs["swiglu_limit"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"quant_type": Quant.per_1x32},
        {"activation": Activation.Gelu},
        {"doweight_stage1": True},
        {"gate_mode": "interleave"},
        {"num_local_tokens": torch.ones(1, dtype=torch.int32)},
    ],
)
def test_moe_fnuz_calls_the_op_does_not_state_stay_on_aiter(moe_op, change):
    assert moe_call(**change) is FallbackReason.OUT_OF_CONTRACT
    assert moe_op.calls == []


def test_moe_with_the_callers_buffer_passes_it_on(moe_op):
    output = torch.empty(3, 256, dtype=torch.bfloat16)
    moe_call(output=output)
    ((_, kwargs),) = moe_op.calls
    assert kwargs["out"] is output


@pytest.mark.parametrize(
    "change",
    [
        {"block_size_M": 32},
        {"a1_scale": torch.ones(1)},
        {"a2_scale": torch.ones(1)},
        {"bias1": torch.ones(1)},
        {"hidden_pad": 64},
        {"intermediate_pad": 64},
        {"shared_w1": torch.ones(1)},
        {"shared_expert_id": 3},
        {"stage2_scatter": object()},
        {"quant_type_a": Quant.per_128x128},
        {"quant_dtype_a": torch.float8_e4m3fnuz},
        {"quant_dtype_a2": torch.float8_e4m3fnuz},
        {"herd_topk": 8},
        {"deterministic": True},
    ],
)
def test_moe_calls_outside_the_contract_stay_on_aiter(moe_op, change):
    assert moe_call(**change) is FallbackReason.OUT_OF_CONTRACT
    assert moe_op.calls == []


def test_moe_an_op_that_serves_nothing_returns_its_reason(monkeypatch):
    monkeypatch.setattr(routes, "fused_moe_fp8_blockscale_fnuz", Op(reason=FallbackReason.NO_SCHEMA))
    dropped = []
    monkeypatch.setattr(routes, "_drop_presort", lambda: dropped.append(True))
    assert moe_call() is FallbackReason.NO_SCHEMA
    # aiter computes the call, and the sort a caller registered for it is aiter's to consume
    assert dropped == []
