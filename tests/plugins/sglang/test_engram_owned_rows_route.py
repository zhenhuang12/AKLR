# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Engram owned rows route (EngramEmbedding._reduce_owned_rows, sglang 1.0.0) on a stand-in layer and group: the
rows a rank looked up in the hash columns it owns go to engram_owned_rows, once every rank's dispatcher agreed at an
eager call of the shape, and the op's rows are returned in the shape sglang passed; every other call is sglang's."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.engram_owned_rows import api

TARGET = "sglang.srt.layers.engram.EngramEmbedding._reduce_owned_rows"
(ROUTE,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

WORLD, TOKENS, COLS_PER_RANK, DIM = 4, 5, 2, 8
COLS = WORLD * COLS_PER_RANK


class Op:
    """engram_owned_rows' api: serves by ``verdict`` (None: kernel ``kernel``), records its calls in ``calls``."""

    def __init__(self):
        self.verdict, self.kernel, self.declines = None, "k", None
        self.asked, self.calls = [], []

    def serving(self, values, tp_size=8, out=None):
        self.asked.append((tuple(values.shape), tp_size))
        if self.verdict is not None:
            return self.verdict
        return SimpleNamespace(content_hash=self.kernel)

    def __call__(self, values, tp_size=8, out=None):
        self.calls.append((values, tp_size))
        if self.declines is not None:
            return self.declines
        return values + 1


class Layer:
    """sglang's EngramEmbedding as the route reads it: its TP size, its row width and the hash columns a rank owns
    (None: the table is split into equal row ranges)."""

    def __init__(self, cols_per_rank=COLS_PER_RANK):
        self.tp_size, self.dim, self._cols_per_rank = WORLD, DIM, cols_per_rank


@pytest.fixture
def rows(monkeypatch):
    """Rank 0's Engram layer of a four-rank TP group that is the default world, each rank owning two hash columns of
    rows 8 wide; ``others`` are the other ranks' verdicts in the agreement (None: as this rank's), ``gathers`` counts
    the agreements."""
    op = Op()
    monkeypatch.setattr(api, "engram_owned_rows", op)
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
    state.parallel = SimpleNamespace(tp_group=state.group, tp_rank=0)
    context = ModuleType("sglang.srt.runtime_context")
    context.get_parallel = lambda: state.parallel
    monkeypatch.setitem(sys.modules, context.__name__, context)
    state.layer = Layer()
    state.x = torch.zeros(TOKENS, COLS, DIM, dtype=torch.bfloat16)
    state.run = lambda x=None: ROUTE(state.layer, state.x if x is None else x)
    yield state
    api.forget()


def test_an_eager_call_agrees_over_the_group_then_returns_the_ops_rows(rows):
    out = rows.run()
    assert rows.gathers == 1 and rows.op.asked == [((TOKENS, COLS, DIM), WORLD)]
    ((values, tp_size),) = rows.op.calls
    assert values.shape == (TOKENS, COLS, DIM) and values.data_ptr() == rows.x.data_ptr() and tp_size == WORLD
    assert out.shape == rows.x.shape and torch.equal(out, torch.ones_like(rows.x))


def test_a_shape_agreed_once_asks_the_group_nothing_again(rows):
    rows.run()
    rows.run()
    assert rows.gathers == 1 and len(rows.op.calls) == 2


def test_flattened_rows_are_the_rows_of_their_hash_columns(rows):
    # the DP global-buffer lookup's [rows, columns * dim]
    x = torch.zeros(TOKENS, COLS * DIM, dtype=torch.bfloat16)
    out = rows.run(x)
    ((values, _),) = rows.op.calls
    assert values.shape == (TOKENS, COLS, DIM) and out.shape == (TOKENS, COLS * DIM)


def test_a_table_split_by_rows_not_columns_is_sglangs(rows):
    # the column count does not divide by the ranks: sglang's equal-row split, an owner per row, not per column
    rows.layer = Layer(cols_per_rank=None)
    assert rows.run() is FallbackReason.OUT_OF_CONTRACT
    assert rows.gathers == 0 and not rows.op.asked


@pytest.mark.parametrize(
    "x",
    [
        torch.zeros(0, COLS, DIM, dtype=torch.bfloat16),
        torch.zeros(TOKENS, COLS, 2 * DIM, dtype=torch.bfloat16)[..., ::2],
        torch.zeros(TOKENS, COLS * DIM + DIM, dtype=torch.bfloat16),
        torch.zeros(TOKENS, COLS + 1, DIM, dtype=torch.bfloat16),
    ],
    ids=["empty", "strided", "not_whole_columns", "another_column_count"],
)
def test_rows_that_are_not_the_layers_hash_columns_are_sglangs(rows, x):
    assert rows.run(x) is FallbackReason.OUT_OF_CONTRACT
    assert rows.gathers == 0 and not rows.op.asked


@pytest.mark.parametrize(
    "change",
    [
        {"world_size": 2, "ranks": [0, 1]},  # a part of the world
        {"ranks": [1, 0, 2, 3]},  # the world in another order
    ],
)
def test_a_group_that_is_not_the_default_world_in_order_is_sglangs(rows, change):
    for name, value in change.items():
        setattr(rows.group, name, value)
    assert rows.run() is FallbackReason.OUT_OF_CONTRACT
    assert rows.gathers == 0 and not rows.op.calls


def test_a_shard_of_another_rank_than_the_groups_is_sglangs(rows):
    rows.parallel.tp_rank = 1
    assert rows.run() is FallbackReason.OUT_OF_CONTRACT
    assert rows.gathers == 0


def test_a_layer_of_another_tp_size_than_the_groups_is_sglangs(rows):
    rows.layer.tp_size = 2
    assert rows.run() is FallbackReason.OUT_OF_CONTRACT
    assert rows.gathers == 0


def test_a_shape_this_rank_declines_is_sglangs_on_every_rank(rows):
    rows.op.verdict = FallbackReason.NO_SCHEMA
    assert rows.run() is FallbackReason.NO_SCHEMA
    assert rows.run() is FallbackReason.NO_SCHEMA
    assert rows.gathers == 1 and not rows.op.calls


def test_a_shape_another_rank_declines_is_sglangs_here_too(rows):
    rows.others = [(None, "k"), ("no_schema", None), (None, "k")]
    assert rows.run() is FallbackReason.OUT_OF_CONTRACT
    assert not rows.op.calls


def test_ranks_serving_with_different_kernels_are_sglangs(rows):
    rows.others = [(None, "k"), (None, "other"), (None, "k")]
    assert rows.run() is FallbackReason.OUT_OF_CONTRACT
    assert not rows.op.calls


def test_inside_a_capture_only_a_shape_agreed_eagerly_runs_the_op(rows):
    rows.capturing = True
    assert rows.run() is FallbackReason.NOT_WARMED
    assert rows.gathers == 0 and not rows.op.asked
    rows.capturing = False
    rows.run()
    rows.capturing = True
    rows.run()
    assert rows.gathers == 1 and len(rows.op.calls) == 2


def test_while_exporting_every_eager_call_of_a_declined_shape_is_asked(rows, monkeypatch):
    from aklr.core.platform import env

    monkeypatch.setenv("AKLR_EXPORT", "1")
    env.reset_cache()
    try:
        rows.op.verdict = FallbackReason.NO_SCHEMA
        for _ in range(3):
            assert rows.run() is FallbackReason.NO_SCHEMA
        assert rows.gathers == 1 and len(rows.op.asked) == 3
    finally:
        monkeypatch.delenv("AKLR_EXPORT")
        env.reset_cache()


def test_the_op_declining_after_the_group_agreed_raises(rows):
    rows.op.declines = FallbackReason.NOT_WARMED
    with pytest.raises(RuntimeError, match="every TP rank agreed"):
        rows.run()
