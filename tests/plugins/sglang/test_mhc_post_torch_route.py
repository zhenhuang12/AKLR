# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route of sglang's mHC post in torch (_mhc_post_torch, what a HIP arch without aiter's mHC runs): what
the op is given and what sglang gets back, on a stand-in of the op."""

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.mhc_post_torch import api

TARGET = "sglang.kernels.ops.layernorm.mhc._mhc_post_torch"
ROUTE = {declared.target: declared.route for declared in hook.routes()}[TARGET]
STREAMS, HIDDEN = 4, 8


class Op:
    """An op stand-in that records its calls and returns ``result``."""

    def __init__(self, result):
        self.result, self.calls = result, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


def inputs(n_tokens):
    return (
        torch.zeros(n_tokens, HIDDEN, dtype=torch.bfloat16),
        torch.zeros(n_tokens, STREAMS, HIDDEN, dtype=torch.bfloat16),
        torch.zeros(n_tokens, STREAMS, 1),
        torch.zeros(n_tokens, STREAMS, STREAMS),
    )


@pytest.mark.parametrize("n_tokens", [2, 8192])
def test_a_call_is_one_op_call_with_sglangs_tensors(monkeypatch, n_tokens):
    served = torch.zeros(n_tokens, STREAMS, HIDDEN, dtype=torch.bfloat16)
    op = Op(served)
    monkeypatch.setattr(api, "mhc_post_torch", op)
    tensors = inputs(n_tokens)
    assert ROUTE(*tensors) is served
    ((args, kwargs),) = op.calls
    assert all(given is tensor for given, tensor in zip(args, tensors, strict=True))
    assert kwargs == {}


def test_a_call_no_kernel_serves_stays_on_sglangs_torch(monkeypatch):
    monkeypatch.setattr(api, "mhc_post_torch", Op(FallbackReason.NO_SCHEMA))
    assert ROUTE(*inputs(2)) is FallbackReason.NO_SCHEMA
