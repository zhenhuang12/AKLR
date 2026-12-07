# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route of aiter's fp8_mqa_logits as sglang's DSA indexer calls it (0.5.22's key-pool path asks for -inf
outside the windows and labels its keys FN on every arch): what the op is given and what the caller gets back,
on a stand-in of the op."""

import pytest
import torch

from aklr.core.platform.device import DeviceTarget
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.mqa_logits import api

ROWS, KEYS, HEADS, DIM = 4, 300, 2, 128
TARGET = "aiter.ops.triton.fp8_mqa_logits.fp8_mqa_logits"
ROUTE = {declared.target: declared.route for declared in hook.routes()}[TARGET]
FN, FNUZ = torch.float8_e4m3fn, torch.float8_e4m3fnuz


class Op:
    """An op stand-in that records its calls and writes each row's number inside the row's window, or
    serves nothing for ``reason``."""

    def __init__(self, reason=None):
        self.reason, self.calls, self.asked = reason, [], []

    def fallback_reason(self, **kwargs):
        self.asked.append(kwargs)
        return self.reason

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.reason is not None:
            return self.reason
        for row, (start, end) in enumerate(zip(kwargs["cu_starts"].tolist(), kwargs["cu_ends"].tolist())):
            kwargs["logits"][row, start:end] = float(row)
        return torch.empty(0)


@pytest.fixture
def op(monkeypatch):
    stand_in = Op()
    monkeypatch.setattr(api, "fp8_mqa_logits", stand_in)
    return stand_in


@pytest.fixture
def arch(monkeypatch):
    """Sets the arch of the device the route reads; gfx942 until a test says otherwise."""

    def set_arch(name):
        monkeypatch.setattr(
            DeviceTarget, "current", classmethod(lambda cls, device=None: DeviceTarget(arch=name))
        )

    set_arch("gfx942")
    return set_arch


def inputs(q_dtype=FNUZ, kv_dtype=FNUZ):
    q = torch.ones(ROWS, HEADS, DIM).to(q_dtype)
    kv = torch.full((KEYS, DIM), 3.0).to(kv_dtype)
    kv_scales = torch.full((KEYS,), 0.25)
    weights = torch.ones(ROWS, HEADS)
    cu_starts = torch.tensor([0, 10, 0, 299], dtype=torch.int32)
    cu_ends = torch.tensor([300, 20, 1, 300], dtype=torch.int32)
    return q, kv, kv_scales, weights, cu_starts, cu_ends


def test_clean_logits_are_minus_infinity_outside_each_rows_window(op, arch):
    logits = ROUTE(*inputs(), clean_logits=True)
    expected = torch.full((ROWS, KEYS), float("-inf"))
    expected[0, :] = 0.0
    expected[1, 10:20] = 1.0
    expected[2, :1] = 2.0
    expected[3, 299:] = 3.0
    assert torch.equal(logits, expected)
    # the op's buffer is aiter's: the keys rounded up to 256 columns
    assert op.calls[0]["logits"].shape == (ROWS, 512)


def test_logits_not_asked_clean_are_the_ops_inside_each_window(op, arch):
    logits = ROUTE(*inputs(), clean_logits=False)
    assert logits.shape == (ROWS, KEYS)
    assert torch.equal(logits[1, 10:20], torch.ones(10))


def test_gfx942_gives_the_op_fn_keys_as_aiter_recasts_them(op, arch):
    """aiter on gfx942 halves keys that are not FNUZ into FNUZ and doubles their scales."""
    q, kv, kv_scales, *rest = inputs(kv_dtype=FN)
    ROUTE(q, kv, kv_scales, *rest, clean_logits=True)
    (kwargs,) = op.calls
    assert kwargs["kv"].dtype == FNUZ and kwargs["q"] is q
    assert torch.equal(kwargs["kv"].float(), torch.full((KEYS, DIM), 1.5))
    assert torch.equal(kwargs["kv_scales"], torch.full((KEYS,), 0.5))


def test_gfx942_gives_the_op_fn_queries_as_aiter_recasts_them(op, arch):
    q, kv, kv_scales, *rest = inputs(q_dtype=FN, kv_dtype=FN)
    ROUTE(q, kv, kv_scales, *rest, clean_logits=True)
    (kwargs,) = op.calls
    assert kwargs["q"].dtype == FNUZ and kwargs["kv"].dtype == FNUZ
    assert torch.equal(kwargs["q"].float(), torch.full((ROWS, HEADS, DIM), 0.5))
    assert torch.equal(kwargs["kv_scales"], torch.full((KEYS,), 1.0))


def test_other_archs_give_the_op_the_callers_keys(op, arch):
    arch("gfx950")
    q, kv, kv_scales, *rest = inputs(q_dtype=FN, kv_dtype=FN)
    ROUTE(q, kv, kv_scales, *rest, clean_logits=True)
    (kwargs,) = op.calls
    assert kwargs["q"] is q and kwargs["kv"] is kv and kwargs["kv_scales"] is kv_scales


def test_a_call_no_kernel_serves_stays_on_aiter_and_runs_nothing(monkeypatch, arch):
    """The op is asked with the dtypes it would be given, and not run: aiter fills its own buffer."""
    stand_in = Op(FallbackReason.NO_SCHEMA)
    monkeypatch.setattr(api, "fp8_mqa_logits", stand_in)
    assert ROUTE(*inputs(kv_dtype=FN), clean_logits=True) is FallbackReason.NO_SCHEMA
    assert not stand_in.calls
    assert stand_in.asked[0]["kv"].dtype == FNUZ and stand_in.asked[0]["logits"].shape == (ROWS, 512)


def test_a_call_writing_into_the_callers_buffer_stays_on_aiter(op, arch):
    out = torch.empty(ROWS, KEYS)
    assert ROUTE(*inputs(), clean_logits=True, out=out) is FallbackReason.OUT_OF_CONTRACT
    assert not op.calls


def test_key_pool_slices_reach_the_op_in_its_layout(op, arch):
    """The key-pool path hands int64 window bounds and keys and scales cut out of a wider pool: the
    op gets them int32, contiguous and 16-byte aligned, with the same values."""
    q, kv, kv_scales, weights, cu_starts, cu_ends = inputs()
    pool = torch.zeros(KEYS + 1, DIM + 4).to(FNUZ)
    pool[1:, :DIM] = kv.float().to(FNUZ)
    scales = torch.zeros(KEYS + 1, 2)
    scales[1:, 0] = kv_scales
    logits = ROUTE(
        q, pool[1:, :DIM], scales[1:, :1], weights, cu_starts.long(), cu_ends.long(), clean_logits=True
    )
    (kwargs,) = op.calls
    for name in ("q", "kv", "kv_scales", "weights", "cu_starts", "cu_ends"):
        assert kwargs[name].is_contiguous() and kwargs[name].data_ptr() % 16 == 0, name
    assert kwargs["cu_starts"].dtype == torch.int32 and kwargs["cu_ends"].dtype == torch.int32
    assert kwargs["kv_scales"].shape == (KEYS,) and torch.equal(kwargs["kv_scales"], kv_scales)
    assert torch.equal(kwargs["kv"].float(), kv.float())
    assert logits[1, 10] == 1.0 and logits[1, 9] == float("-inf")


def test_a_call_dispatch_finds_no_point_for_is_described_once(monkeypatch, arch, caplog):
    stand_in = Op(FallbackReason.OUT_OF_CONTRACT)
    monkeypatch.setattr(api, "fp8_mqa_logits", stand_in)
    monkeypatch.setattr(api, "_described", False)
    with caplog.at_level("WARNING"):
        ROUTE(*inputs(), clean_logits=True)
        ROUTE(*inputs(), clean_logits=True)
    lines = [r for r in caplog.records if "out_of_contract" in r.getMessage()]
    assert len(lines) == 1 and "cu_starts=(4,):torch.int32" in lines[0].getMessage()
