# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The TP all-reduce route (GroupCoordinator._all_reduce_out_place, sglang 1.0.0) on a stand-in group: the custom
all-reduce's calls of a group that is torch.distributed's whole world go to tp_all_reduce, once every rank's
dispatcher agreed at an eager call of the shape; every other call is sglang's."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.distributed.tp_all_reduce import api

TARGET = "sglang.srt.distributed.parallel_state.GroupCoordinator._all_reduce_out_place"
(ROUTE,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

WORLD, ROWS, WIDTH = 4, 6, 64


class Op:
    """tp_all_reduce's api: serves by ``verdict`` (None: kernel ``kernel``), records its calls in ``calls``."""

    def __init__(self):
        self.verdict, self.kernel, self.declines = None, "k", None
        self.asked, self.calls = [], []

    def serving(self, inp, tp_size=8, out=None):
        self.asked.append((tuple(inp.shape), tp_size))
        if self.verdict is not None:
            return self.verdict
        return SimpleNamespace(content_hash=self.kernel)

    def __call__(self, inp, tp_size=8, out=None):
        self.calls.append((inp, tp_size))
        if self.declines is not None:
            return self.declines
        return inp.float().mul(WORLD).to(inp.dtype)


@pytest.fixture
def ar(monkeypatch):
    """Rank 0 of a four-rank TP group that is the default world; ``others`` are the other ranks' verdicts in the
    agreement (None: as this rank's), ``gathers`` counts the agreements."""
    op = Op()
    monkeypatch.setattr(api, "tp_all_reduce", op)
    api.forget()
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: WORLD)
    state = SimpleNamespace(op=op, others=None, gathers=0, capturing=False)

    def all_gather_object(out, obj, group=None):
        assert group is state.group.cpu_group
        state.gathers += 1
        out[:] = [obj, *(state.others or [obj] * (WORLD - 1))]

    monkeypatch.setattr(dist, "all_gather_object", all_gather_object)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)
    state.group = SimpleNamespace(
        world_size=WORLD, ranks=list(range(WORLD)), rank_in_group=0, cpu_group=object(), unique_name="tp:0"
    )
    state.x = torch.ones(ROWS, WIDTH, dtype=torch.bfloat16)
    state.run = lambda x=None, method="ca": ROUTE(state.group, state.x if x is None else x, method)
    yield state
    api.forget()


def test_an_eager_call_agrees_over_the_group_then_runs_the_op(ar):
    out = ar.run()
    assert ar.gathers == 1 and ar.op.asked == [((ROWS, WIDTH), WORLD)]
    ((inp, tp_size),) = ar.op.calls
    assert inp is ar.x and tp_size == WORLD
    assert torch.equal(out, torch.full((ROWS, WIDTH), WORLD, dtype=torch.bfloat16))


def test_a_shape_agreed_once_asks_the_group_nothing_again(ar):
    ar.run()
    ar.run()
    assert ar.gathers == 1 and len(ar.op.calls) == 2


def test_rows_of_another_shape_are_rows_of_its_last_dimension(ar):
    x = torch.ones(2, 3, WIDTH, dtype=torch.bfloat16)
    out = ar.run(x)
    ((inp, _),) = ar.op.calls
    assert inp.shape == (6, WIDTH) and out.shape == x.shape


@pytest.mark.parametrize("method", ["qr", "pynccl", "torch_symm_mem", "pymscclpp", "pcie_ipc", "auto"])
def test_a_call_sglang_sends_past_its_custom_all_reduce_is_sglangs(ar, method):
    assert ar.run(method=method) is FallbackReason.OUT_OF_CONTRACT
    assert ar.gathers == 0 and not ar.op.asked


@pytest.mark.parametrize(
    "change",
    [
        {"world_size": 2, "ranks": [0, 1]},  # a part of the world
        {"ranks": [1, 0, 2, 3]},  # the world in another order
    ],
)
def test_a_group_that_is_not_the_default_world_in_order_is_sglangs(ar, change):
    for name, value in change.items():
        setattr(ar.group, name, value)
    assert ar.run() is FallbackReason.OUT_OF_CONTRACT
    assert ar.gathers == 0 and not ar.op.calls


def test_a_strided_input_is_sglangs(ar):
    assert ar.run(torch.ones(WIDTH, ROWS, dtype=torch.bfloat16).t()) is FallbackReason.OUT_OF_CONTRACT
    assert ar.gathers == 0


def test_a_shape_this_rank_declines_is_sglangs_on_every_rank(ar):
    ar.op.verdict = FallbackReason.NO_SCHEMA
    assert ar.run() is FallbackReason.NO_SCHEMA
    assert ar.run() is FallbackReason.NO_SCHEMA
    assert ar.gathers == 1 and not ar.op.calls


def test_a_shape_another_rank_declines_is_sglangs_here_too(ar):
    ar.others = [(None, "k"), ("no_schema", None), (None, "k")]
    assert ar.run() is FallbackReason.OUT_OF_CONTRACT
    assert not ar.op.calls


def test_ranks_serving_with_different_kernels_are_sglangs(ar):
    ar.others = [(None, "k"), (None, "other"), (None, "k")]
    assert ar.run() is FallbackReason.OUT_OF_CONTRACT
    assert not ar.op.calls


def test_inside_a_capture_only_a_shape_agreed_eagerly_runs_the_op(ar):
    ar.capturing = True
    assert ar.run() is FallbackReason.NOT_WARMED
    assert ar.gathers == 0 and not ar.op.asked
    ar.capturing = False
    ar.run()
    ar.capturing = True
    ar.run()
    assert ar.gathers == 1 and len(ar.op.calls) == 2


def test_the_op_declining_after_the_group_agreed_raises(ar):
    ar.op.declines = FallbackReason.NOT_WARMED
    with pytest.raises(RuntimeError, match="every TP rank agreed"):
        ar.run()
