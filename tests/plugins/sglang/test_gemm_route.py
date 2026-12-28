# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's MoE gate (deepseek_v2.MoEGate) computes its router logits on ROCm through
aiter_dsv3_router_gemm, aiter's tuned 16-bit GEMM (tgemm.mm) with the logits in the activations' dtype.
The aiter of sglang's ROCm image cannot hand that call to AKLR, so the sglang plugin routes the
call site itself to AKLR's gemm. What the op declines stays sglang's."""

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import aiter_gemm, hook

TARGET = "sglang.srt.models.deepseek_v2.aiter_dsv3_router_gemm"
(ROUTER,) = (declared for declared in hook.routes() if declared.target == TARGET)

M, N, K = 3, 16, 128


class Op:
    """AKLR's gemm: takes every call, records what it was handed."""

    def __init__(self, result):
        self.result, self.calls = result, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


@pytest.fixture
def op(monkeypatch):
    op = Op("AKLR's logits")
    monkeypatch.setattr(aiter_gemm, "gemm", op)
    return op


def test_the_route_is_declared_on_the_sglang_it_was_traced_on():
    assert not ROUTER.around
    assert hook.sglang_version_matches("1.0.0", ROUTER.versions)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_the_router_gemm_is_aklrs_gemm_of_the_weight_in_the_activations_dtype(op, dtype):
    hidden_states = torch.zeros(M, K, dtype=dtype)
    weight = torch.nn.Parameter(torch.zeros(N, K, dtype=dtype), requires_grad=False)
    assert ROUTER.route(hidden_states, weight) == "AKLR's logits"
    ((a, b), kwargs) = op.calls[0]
    # tgemm.mm(hidden_states, weight.detach(), otype=hidden_states.dtype): b as (n, k)
    assert a is hidden_states
    assert b.data_ptr() == weight.data_ptr() and tuple(b.shape) == (N, K)
    assert kwargs == {"out_dtype": dtype}


def test_what_the_op_declines_is_the_routes_answer(monkeypatch):
    monkeypatch.setattr(aiter_gemm, "gemm", Op(FallbackReason.NO_WORKLOAD))
    hidden_states, weight = torch.zeros(M, K, dtype=torch.bfloat16), torch.zeros(N, K, dtype=torch.bfloat16)
    assert ROUTER.route(hidden_states, weight) is FallbackReason.NO_WORKLOAD
