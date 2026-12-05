# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route of sglang's mHC pre in torch (_mhc_pre_torch, what a HIP arch without aiter's mHC runs): what
the op is given and what sglang gets back, on a stand-in of the op."""

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.mhc_pre_torch_prefill import api

TARGET = "sglang.kernels.ops.layernorm.mhc._mhc_pre_torch"
ROUTE = {declared.target: declared.route for declared in hook.routes()}[TARGET]
STREAMS, HIDDEN = 4, 8
SCALARS = (1e-6, 2e-6, 3e-6, 2.0, 20)


class Op:
    """An op stand-in that records its calls and returns ``result``."""

    def __init__(self, result):
        self.result, self.calls = result, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


def inputs(n_tokens):
    residual = torch.zeros(n_tokens, STREAMS, HIDDEN, dtype=torch.bfloat16)
    return residual, torch.zeros(24, STREAMS * HIDDEN), torch.ones(3), torch.zeros(24)


def test_a_decode_steps_call_is_one_op_call_returned_in_sglangs_order(monkeypatch):
    served = (torch.zeros(2, STREAMS, 1), torch.zeros(2, STREAMS, STREAMS), torch.zeros(2, HIDDEN))
    op = Op(served)
    monkeypatch.setattr(api, "mhc_pre_torch", op)
    tensors = inputs(2)
    assert ROUTE(*tensors, *SCALARS) is served
    ((args, kwargs),) = op.calls
    assert all(given is tensor for given, tensor in zip(args, tensors, strict=True))
    assert kwargs == {
        "rms_eps": 1e-6,
        "pre_eps": 2e-6,
        "sinkhorn_eps": 3e-6,
        "post_multiplier": 2.0,
        "sinkhorn_iters": 20,
    }


def test_a_call_no_kernel_serves_stays_on_sglangs_torch(monkeypatch):
    monkeypatch.setattr(api, "mhc_pre_torch", Op(FallbackReason.NO_SCHEMA))
    assert ROUTE(*inputs(2), *SCALARS) is FallbackReason.NO_SCHEMA


@pytest.mark.parametrize("n_tokens", [257, 8192])
def test_a_prefills_tokens_go_to_the_prefill_op_not_the_decode_op(monkeypatch, n_tokens):
    served = object()
    decode, prefill = Op(None), Op(served)
    monkeypatch.setattr(api, "mhc_pre_torch", decode)
    monkeypatch.setattr(api, "mhc_pre_torch_prefill", prefill)
    tensors = inputs(n_tokens)
    assert ROUTE(*tensors, *SCALARS) is served
    assert not decode.calls
    ((args, kwargs),) = prefill.calls
    assert all(given is tensor for given, tensor in zip(args, tensors, strict=True))
    assert kwargs["sinkhorn_iters"] == 20 and kwargs["post_multiplier"] == 2.0


def test_a_prefill_no_kernel_serves_stays_on_sglangs_torch(monkeypatch):
    monkeypatch.setattr(api, "mhc_pre_torch_prefill", Op(FallbackReason.NO_SCHEMA))
    assert ROUTE(*inputs(257), *SCALARS) is FallbackReason.NO_SCHEMA
