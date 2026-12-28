# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang 1.0.0's Engram lookup on ROCm, where every TP rank holds the rows its shard of the table owns (zero
elsewhere) and ``EngramEmbedding._reduce_owned_rows`` sums them in place over the TP group as 32-bit words
(``inplace_all_reduce`` of ``values.view(torch.int32)``, a generic NCCL all-reduce): served by AKLR's
``engram_rows_all_reduce`` on the rows' words. The ranks agree on the dispatcher's verdict once a width, outside a
graph capture, the serving kernel's group is set up through its runtime and watched; every other call stays
sglang's."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import DeterminismLevel
from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.distributed.tp_all_reduce import failstop
from aklr.plugins.sglang.layers.engram_rows_all_reduce import api

TARGET = "sglang.srt.layers.engram.EngramEmbedding._reduce_owned_rows"
(DECLARED,) = (declared for declared in hook.routes() if declared.target == TARGET)
ROUTE = DECLARED.route
CONTRACT_ID = "engram_rows_all_reduce@1.0"
# DeepSeek-V4.1-Flash's Engram rows shrunk: 4 heads of 32 bf16 values, 64 words a row
HEADS, DIM = 4, 32
WORDS = HEADS * DIM // 2
PACKAGE = "aklr.plugins.sglang.layers.engram_rows_all_reduce.impls.flydsl.k"


class Op:
    """AKLR's engram_rows_all_reduce: ``serving`` answers ``verdict`` (a kernel's metadata, else a FallbackReason)
    and records the probe; a call records its arguments and returns its words doubled, or ``result``."""

    def __init__(self, verdict=None, result=None):
        self.verdict = verdict or SimpleNamespace(misc={"module_name": f"{PACKAGE}.kernel"})
        self.result, self.calls, self.asked = result, [], []

    def serving(self, inp, tp_size=4, out=None):
        self.asked.append((tuple(inp.shape), inp.dtype, tp_size))
        return self.verdict

    def __call__(self, inp, tp_size=4, out=None):
        self.calls.append((inp, tp_size))
        return self.result if self.result is not None else inp * 2


class KernelGroup:
    """A kernel's group state as its runtime's ``setup`` returns it."""

    def __init__(self):
        self.wait_seconds = 10
        self.health = torch.zeros(4, dtype=torch.int32)


class Runtime:
    """A kernel package's runtime: ``setup`` returns ``group`` and counts its calls."""

    def __init__(self, group):
        self.group, self.calls = group, []

    def setup(self, cpu_group, rank, world, device):
        self.calls.append((cpu_group, rank, world, device))
        return self.group


def install(monkeypatch, runtime):
    """``runtime`` as the kernel package's runtime module."""
    module = ModuleType(f"{PACKAGE}.runtime")
    module.setup = runtime.setup
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return runtime


def coordinator(world=4, cpu_group=None):
    """sglang's TP GroupCoordinator as the route reads it: no CPU group (one process stands for the ranks)."""
    return SimpleNamespace(unique_name="tp:0", world_size=world, rank_in_group=0, cpu_group=cpu_group)


def install_tp_group(monkeypatch, group):
    """sglang's runtime context (``get_parallel``), its TP group ``group``."""
    for name in ("sglang", "sglang.srt"):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or ModuleType(name))
    context = ModuleType("sglang.srt.runtime_context")
    context.get_parallel = lambda: SimpleNamespace(tp_group=group)
    monkeypatch.setitem(sys.modules, context.__name__, context)


class GpuRows(torch.Tensor):
    """Rows on a GPU, as the route sees them: a CPU tensor that says it is on one."""

    is_cuda = True


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    """No width agreed, no group set up or watched, ROCm's torch, sglang's TP group of 4 ranks."""
    api.forget()
    failstop.WATCHES.clear()
    monkeypatch.setattr(torch.version, "hip", "7.0.0")
    install_tp_group(monkeypatch, coordinator())
    yield
    api.forget()
    failstop.WATCHES.clear()


@pytest.fixture
def op(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "engram_rows_all_reduce", op)
    return op


@pytest.fixture
def runtime(monkeypatch):
    return install(monkeypatch, Runtime(KernelGroup()))


@pytest.fixture
def capturing(monkeypatch):
    """The current stream capturing a CUDA graph."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)


def values(tokens=8, heads=HEADS, dim=DIM):
    """An Engram lookup's rows as sglang allocates them (``new_rows``): bf16 [tokens, heads, dim]."""
    rows = torch.arange(tokens * heads * dim, dtype=torch.float32).bfloat16().view(tokens, heads, dim)
    return rows.as_subclass(GpuRows)


def embedding():
    return SimpleNamespace(tp_size=4)


def test_the_route_is_declared_for_sglang_1_0_0_with_its_targets_parameters():
    assert DECLARED.versions == ("1.0.0",) and not DECLARED.around
    assert list(inspect.signature(ROUTE).parameters) == ["self", "values"]


def test_the_contract_sums_each_ranks_words_bitwise():
    contract = ContractRegistry.default().get(CONTRACT_ID)
    assert contract.ranks == "tp_size" and set(contract.attrs["tp_size"].values) == {1, 2, 4, 8}
    inp = contract.inputs["inp"]
    assert not inp.mutable and [d.value for d in inp.dtype.any_of] == ["int32"]
    ((_, bound),) = contract.outputs["out"].error_bounds
    assert bound.absolute_tolerance == 0 and bound.relative_tolerance == 0
    assert contract.compare.determinism == DeterminismLevel.BITWISE


def test_a_lookups_rows_are_summed_as_words_and_returned_as_rows(op, runtime):
    x = values()
    before = x.clone()
    out = ROUTE(embedding(), x)
    ((inp, tp_size),) = op.calls
    assert (tuple(inp.shape), inp.dtype, tp_size) == ((8, WORDS), torch.int32, 4)
    # the op reads the rows' own words, and its sum comes back as the rows' dtype and shape
    assert inp.data_ptr() == x.data_ptr()
    assert out.dtype == x.dtype and out.shape == x.shape
    assert torch.equal(out.view(torch.int32), before.view(torch.int32) * 2)
    # the width's agreement asked a probe of one row, and set the kernel's group up once
    assert op.asked == [((1, WORDS), torch.int32, 4)] and len(runtime.calls) == 1
    assert runtime.group.wait_seconds >= api.WAIT_SECONDS


def test_a_dp_lookups_flat_rows_are_served_at_their_width(op, runtime):
    x = values().view(8, HEADS * DIM)
    assert ROUTE(embedding(), x).shape == x.shape
    assert tuple(op.calls[0][0].shape) == (8, WORDS)


def test_the_width_is_agreed_once_and_its_kernel_group_set_up_once(op, runtime):
    ROUTE(embedding(), values())
    ROUTE(embedding(), values(tokens=16))
    ROUTE(embedding(), values(heads=2 * HEADS))
    assert len(op.calls) == 3 and len(op.asked) == 2 and len(runtime.calls) == 1


def test_no_rows_are_returned_as_they_are(op, runtime):
    x = values(tokens=0)
    assert ROUTE(embedding(), x) is x
    assert not op.calls and not op.asked


def test_a_width_agreed_outside_a_capture_is_served_inside_it_without_a_vote(op, runtime, monkeypatch):
    ROUTE(embedding(), values())
    checks = []
    monkeypatch.setattr(failstop, "check", lambda *args: checks.append(args))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert ROUTE(embedding(), values(tokens=32)).shape == (32, HEADS, DIM)
    assert len(op.calls) == 2 and len(op.asked) == 1 and len(runtime.calls) == 1 and not checks


def test_a_width_first_called_inside_a_capture_stays_sglangs_without_an_agreement(op, runtime, capturing):
    assert ROUTE(embedding(), values()) is FallbackReason.NOT_WARMED
    assert not op.asked and not op.calls and not runtime.calls


@pytest.mark.parametrize(
    "x",
    [
        pytest.param(values().transpose(0, 1), id="not-contiguous"),
        pytest.param(values().view(-1), id="one-dimensional"),
        pytest.param(values(dim=DIM + 1), id="odd-bytes"),
        pytest.param(values().view(-1)[1:-1].view(8 * HEADS * DIM // 2 - 1, 2), id="half-a-word-in"),
    ],
)
def test_rows_the_words_cannot_view_stay_sglangs(op, runtime, x):
    assert ROUTE(embedding(), x) is FallbackReason.OUT_OF_CONTRACT
    assert not op.calls and not op.asked


def test_rows_off_a_rocm_gpu_stay_sglangs(op, runtime, monkeypatch):
    # sglang sums them as values there (tensor_model_parallel_all_reduce), not as words
    assert ROUTE(embedding(), values().as_subclass(torch.Tensor)) is FallbackReason.OUT_OF_CONTRACT
    monkeypatch.setattr(torch.version, "hip", None)
    assert ROUTE(embedding(), values()) is FallbackReason.OUT_OF_CONTRACT
    assert not op.asked


def test_the_contract_disabled_stays_sglangs(op, runtime, monkeypatch):
    monkeypatch.setenv("AKLR_DISABLE", CONTRACT_ID)
    env.reset_cache()
    assert ROUTE(embedding(), values()) is FallbackReason.DISABLED
    assert not op.asked


def test_a_width_the_dispatcher_declines_stays_sglangs_without_asking_again(monkeypatch, runtime):
    op = Op(verdict=FallbackReason.NO_SCHEMA)
    monkeypatch.setattr(api, "engram_rows_all_reduce", op)
    x = values()
    before = x.clone()
    assert ROUTE(embedding(), x) is FallbackReason.NO_WORKLOAD
    assert ROUTE(embedding(), x) is FallbackReason.NO_WORKLOAD
    assert len(op.asked) == 1 and not op.calls and not runtime.calls
    assert torch.equal(x.view(torch.int32), before.view(torch.int32))


def test_while_exporting_every_call_of_a_declined_width_is_asked_with_its_rows(monkeypatch, runtime):
    monkeypatch.setenv("AKLR_EXPORT", "1")
    env.reset_cache()
    op = Op(verdict=FallbackReason.NO_SCHEMA)
    monkeypatch.setattr(api, "engram_rows_all_reduce", op)
    ROUTE(embedding(), values(tokens=16))
    ROUTE(embedding(), values(tokens=32))
    assert [shape for shape, *_ in op.asked] == [(16, WORDS), (32, WORDS)]


def test_ranks_whose_dispatchers_serve_different_kernels_stay_sglangs(op, runtime, monkeypatch):
    def gather(values, value, group):
        # the other rank's dispatcher serves another package's kernel; every rank's group is set up
        values[:] = [value, (value[0], "another.package") if isinstance(value, tuple) else value]

    install_tp_group(monkeypatch, coordinator(world=2, cpu_group=object()))
    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    assert ROUTE(embedding(), values()) is FallbackReason.NO_WORKLOAD
    assert not op.calls and not runtime.calls


def test_a_group_that_cannot_be_set_up_stays_sglangs(op, monkeypatch):
    install(monkeypatch, Runtime(None))
    assert ROUTE(embedding(), values()) is FallbackReason.NO_WORKLOAD
    assert not op.calls


def test_a_rank_whose_dispatcher_declines_an_agreed_width_raises(monkeypatch, runtime):
    op = Op(result=FallbackReason.NOT_QUALIFIED)
    monkeypatch.setattr(api, "engram_rows_all_reduce", op)
    with pytest.raises(RuntimeError, match="engram_rows_all_reduce"):
        ROUTE(embedding(), values())


def test_a_wait_that_gave_up_stops_the_rank_at_its_next_call(op, runtime):
    ROUTE(embedding(), values())
    runtime.group.health[0] = 1
    # the call after the failing one queues its word; the one after reads it
    ROUTE(embedding(), values())
    with pytest.raises(RuntimeError, match=CONTRACT_ID):
        ROUTE(embedding(), values())
    assert failstop.WATCHES
