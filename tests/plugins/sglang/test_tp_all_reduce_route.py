# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang 1.0.0's tensor-parallel all-reduce of DeepSeek-V4.1-Flash's prefill rows, where its group hands a call to
its quick all-reduce (``GroupCoordinator._all_reduce_out_place`` with method ``qr``), served by AKLR's
``tp_all_reduce`` at the group's codec: the ranks agree on the dispatcher's verdict once a width, the serving kernel's
group is set up through its runtime and watched; every other call stays sglang's."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.registry import ContractRegistry
from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.distributed.tp_all_reduce import api, failstop
from aklr.plugins.sglang.models.deepseek_v41.api import Built

TARGET = "sglang.srt.distributed.parallel_state.GroupCoordinator._all_reduce_out_place"
(DECLARED,) = (declared for declared in hook.routes() if declared.target == TARGET)
ROUTE = DECLARED.route
WIDTH = 256
PACKAGE = "aklr.plugins.sglang.distributed.tp_all_reduce.impls.flydsl.k"


class Op:
    """AKLR's tp_all_reduce: ``serving`` answers ``verdict`` (a kernel's metadata, else a FallbackReason) and records
    the probe's shape; a call records its arguments and returns its rows doubled, or ``result``."""

    def __init__(self, verdict=None, result=None):
        self.verdict = verdict or SimpleNamespace(misc={"module_name": f"{PACKAGE}.kernel"})
        self.result, self.calls, self.asked = result, [], []

    def serving(self, inp, tp_size=4, codec="int6", out=None):
        self.asked.append((tuple(inp.shape), inp.dtype, tp_size, codec))
        return self.verdict

    def __call__(self, inp, tp_size=4, codec="int6", out=None):
        self.calls.append((inp, tp_size, codec))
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


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    """No width agreed, no group set up or watched, DeepSeek-V4.1-Flash built, no graph captured."""
    api.forget()
    monkeypatch.setattr(Built, "flash", True)
    yield
    api.forget()


@pytest.fixture
def op(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "tp_all_reduce", op)
    return op


def install(monkeypatch, runtime):
    """``runtime`` as the kernel package's runtime module."""
    module = ModuleType(f"{PACKAGE}.runtime")
    module.setup = runtime.setup
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return runtime


@pytest.fixture
def runtime(monkeypatch):
    return install(monkeypatch, Runtime(KernelGroup()))


def coordinator(regime="INT6", fp16=1, world=4, resolved="qr"):
    """sglang's GroupCoordinator as the route reads it: its quick all-reduce at ``regime``, no CPU group (one
    process stands for the ranks)."""
    return SimpleNamespace(
        unique_name="tp:0",
        world_size=world,
        rank_in_group=0,
        cpu_group=None,
        qr_comm=SimpleNamespace(
            disabled=False, qr_quant_level=SimpleNamespace(name=regime), use_fp16_kernels=fp16
        ),
        _resolve_outplace_all_reduce_method=lambda inp: resolved,
    )


def rows(*shape, dtype=torch.bfloat16):
    return torch.ones(*(shape or (8, WIDTH)), dtype=dtype)


def test_the_route_is_declared_for_sglang_1_0_0_with_its_targets_parameters():
    assert DECLARED.versions == ("1.0.0",) and not DECLARED.around
    assert list(inspect.signature(ROUTE).parameters) == ["self", "input_", "outplace_all_reduce_method"]


def test_the_contract_states_the_tp_groups_codecs():
    contract = ContractRegistry.default().get("tp_all_reduce@1.0")
    assert contract.ranks == "tp_size"
    assert contract.attrs["codec"].values == ("int6", "int8", "int4")
    assert set(contract.attrs["tp_size"].values) == {1, 2, 4, 8}


def test_the_sum_is_every_ranks_rows_in_float32_rounded_once():
    contract = ContractRegistry.default().get("tp_all_reduce@1.0")
    calls = [
        {"inp": torch.full((2, WIDTH), v, dtype=torch.bfloat16)} for v in (1.0, 2.0**-9, 2.0**-9, 2.0**-9)
    ]
    outs = [contract.reference.reference(calls, rank)["out"] for rank in range(4)]
    expected = torch.full((2, WIDTH), 1.0 + 3 * 2.0**-9).bfloat16()
    assert all(out.dtype == torch.bfloat16 and torch.equal(out, expected) for out in outs)


def test_a_quick_all_reduce_call_is_served_as_rows_at_the_groups_codec(op, runtime):
    x = rows(2, 4, WIDTH)
    out = ROUTE(coordinator(), x, "qr")
    ((inp, tp_size, codec),) = op.calls
    assert (tuple(inp.shape), tp_size, codec) == ((8, WIDTH), 4, "int6")
    assert out.shape == x.shape and torch.equal(out, x * 2)
    # the width's agreement asked a probe of one row, and set the kernel's group up once
    assert op.asked == [((1, WIDTH), torch.bfloat16, 4, "int6")] and len(runtime.calls) == 1
    assert runtime.group.wait_seconds >= api.WAIT_SECONDS


def test_the_width_is_agreed_once_and_its_kernel_group_set_up_once(op, runtime):
    ROUTE(coordinator(), rows(), "qr")
    ROUTE(coordinator(), rows(16, WIDTH), "qr")
    ROUTE(coordinator(), rows(4, 2 * WIDTH), "qr")
    assert len(op.calls) == 3 and len(op.asked) == 2 and len(runtime.calls) == 1


@pytest.mark.parametrize("regime", ["INT8", "INT6", "INT4"])
def test_the_codec_is_the_groups_regime(op, runtime, regime):
    ROUTE(coordinator(regime=regime), rows(), "qr")
    assert op.calls[0][2] == regime.lower()


def test_auto_takes_the_call_where_sglang_resolves_it_to_quick_all_reduce(op, runtime):
    ROUTE(coordinator(resolved="qr"), rows(), "auto")
    assert len(op.calls) == 1
    assert ROUTE(coordinator(resolved="ca"), rows(), "auto") is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize(
    ("group", "x", "method"),
    [
        pytest.param(coordinator(), rows(), "ca", id="custom-all-reduce"),
        pytest.param(coordinator(), rows(), "pynccl", id="pynccl"),
        pytest.param(coordinator(regime="FP"), rows(), "qr", id="unquantized"),
        pytest.param(coordinator(fp16=0), rows(), "qr", id="bf16-kernels"),
        pytest.param(coordinator(), rows(WIDTH), "qr", id="one-dimensional"),
        pytest.param(coordinator(), rows(WIDTH, 8).t(), "qr", id="not-contiguous"),
    ],
)
def test_another_configuration_stays_sglangs(op, runtime, group, x, method):
    assert ROUTE(group, x, method) is FallbackReason.OUT_OF_CONTRACT
    assert not op.calls and not op.asked


def test_another_model_stays_sglangs(op, runtime, monkeypatch):
    monkeypatch.setattr(Built, "flash", False)
    assert ROUTE(coordinator(), rows(), "qr") is FallbackReason.OUT_OF_CONTRACT
    assert not op.asked


def test_a_graph_capture_stays_sglangs(op, runtime, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert ROUTE(coordinator(), rows(), "qr") is FallbackReason.OUT_OF_CONTRACT
    assert not op.asked


def test_the_contract_disabled_stays_sglangs(op, runtime, monkeypatch):
    monkeypatch.setenv("AKLR_DISABLE", "tp_all_reduce@1.0")
    env.reset_cache()
    assert ROUTE(coordinator(), rows(), "qr") is FallbackReason.DISABLED
    assert not op.asked


def test_a_width_the_dispatcher_declines_stays_sglangs_without_asking_again(monkeypatch, runtime):
    op = Op(verdict=FallbackReason.NO_SCHEMA)
    monkeypatch.setattr(api, "tp_all_reduce", op)
    assert ROUTE(coordinator(), rows(), "qr") is FallbackReason.NO_WORKLOAD
    assert ROUTE(coordinator(), rows(), "qr") is FallbackReason.NO_WORKLOAD
    assert len(op.asked) == 1 and not op.calls and not runtime.calls


def test_while_exporting_every_call_of_a_declined_width_is_asked_with_its_rows(monkeypatch, runtime):
    monkeypatch.setenv("AKLR_EXPORT", "1")
    env.reset_cache()
    op = Op(verdict=FallbackReason.NO_SCHEMA)
    monkeypatch.setattr(api, "tp_all_reduce", op)
    ROUTE(coordinator(), rows(16, WIDTH), "qr")
    ROUTE(coordinator(), rows(32, WIDTH), "qr")
    assert [shape for shape, *_ in op.asked] == [(16, WIDTH), (32, WIDTH)]


def test_a_group_that_cannot_be_set_up_stays_sglangs(op, monkeypatch):
    install(monkeypatch, Runtime(None))
    assert ROUTE(coordinator(), rows(), "qr") is FallbackReason.NO_WORKLOAD
    assert not op.calls


def test_a_rank_whose_dispatcher_declines_an_agreed_width_raises(monkeypatch, runtime):
    op = Op(result=FallbackReason.NOT_QUALIFIED)
    monkeypatch.setattr(api, "tp_all_reduce", op)
    with pytest.raises(RuntimeError, match="tp_all_reduce"):
        ROUTE(coordinator(), rows(), "qr")


def test_a_wait_that_gave_up_stops_the_rank_at_its_next_call(op, runtime):
    ROUTE(coordinator(), rows(), "qr")
    runtime.group.health[0] = 1
    # the call after the failing one queues its word; the one after reads it
    ROUTE(coordinator(), rows(), "qr")
    with pytest.raises(RuntimeError, match="gave up"):
        ROUTE(coordinator(), rows(), "qr")
    assert failstop.WATCHES
