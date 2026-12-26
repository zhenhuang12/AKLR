# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's MoE experts on sglang's aiter runner: the route offers the target's rank-local call to
``deepseek_v4_moe_experts`` first and goes on to ``fused_moe`` as before where that op has no kernel; every other
call never reaches the op. Stand-ins of sglang's aiter runner, as in ``layers/moe_topk/test_dsv4_moe_experts_route``;
the routed tensors are on the meta device, so a decision that read them would fail."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.moe_topk import dsv4_moe_experts_route as route
from tests.op_case import OpCase

TARGET = "sglang.srt.layers.moe.moe_runner.aiter.AiterRunnerCore.run"
(RUN,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

ROWS = 288  # the VERIFY graph's rows at concurrency 48
CONTRACT_ID = "deepseek_v4_moe_experts@1.0"


class Op:
    """An op's api: ``reason`` from fallback_reason and from the call (None: it serves), the calls recorded."""

    def __init__(self, reason=None):
        self.reason = reason
        self.asked = []
        self.calls = []

    def fallback_reason(self, **kwargs):
        self.asked.append(kwargs)
        return self.reason

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.reason is not None:
            return self.reason
        return torch.ones(kwargs["hidden_states"].shape, dtype=torch.bfloat16)


@pytest.fixture(autouse=True)
def runner(monkeypatch):
    """sglang's aiter runner module, environment and runtime context on a gfx95 server serving the interleaved
    gate-up layout."""
    module = ModuleType("sglang.srt.layers.moe.moe_runner.aiter")
    module.AiterQuantType = SimpleNamespace(PER_1X32="per_1x32")
    module.AiterRunnerOutput = lambda hidden_states: SimpleNamespace(hidden_states=hidden_states)
    environ = ModuleType("sglang.srt.environ")
    environ.envs = SimpleNamespace(SGLANG_USE_AITER_MOE_GU_ITLV=SimpleNamespace(get=lambda: True))
    utils = ModuleType("sglang.srt.utils")
    utils.is_gfx95_supported = lambda: True
    context = ModuleType("sglang.srt.runtime_context")
    exec_config = SimpleNamespace(deterministic=SimpleNamespace(enable_deterministic_inference=False))
    context.get_exec = lambda: exec_config
    for stand_in in (module, environ, utils, context):
        monkeypatch.setitem(sys.modules, stand_in.__name__, stand_in)


def ops(monkeypatch, experts_reason=None, fused_reason=None):
    """The route's two ops replaced by recorders: deepseek_v4_moe_experts, then fused_moe."""
    experts, fused = Op(experts_reason), Op(fused_reason)
    monkeypatch.setattr(route, "deepseek_v4_moe_experts", experts)
    monkeypatch.setattr(route, "fused_moe", fused)
    return experts, fused


def call(experts=385, topk=7, model_dim=5120, inter_dim=640, global_experts=None, **overrides):
    """One AiterRunnerCore.run call as DeepSeek-V4.1-Flash's MXFP4 experts reach it at TP4: the target's 384 routed
    experts and the fused shared one, top 6 and the shared column; ``global_experts`` set: under expert parallelism
    with SGLang's expert mask."""
    mask = None
    if global_experts is not None:
        mask = torch.zeros(global_experts, dtype=torch.int32)
        mask[:experts] = 1
    runner_input = SimpleNamespace(
        hidden_states=torch.empty(ROWS, model_dim, dtype=torch.bfloat16, device="meta"),
        topk_ids=torch.empty(ROWS, topk, dtype=torch.int32, device="meta"),
        topk_weights=torch.empty(ROWS, topk, dtype=torch.float32, device="meta"),
        quant_type="per_1x32",
        a1_scale=None,
        num_local_tokens=None,
        output=None,
        output_dtype=None,
    )
    quant_info = SimpleNamespace(
        w13_weight=torch.empty(experts, 2 * inter_dim, model_dim // 2, dtype=torch.uint8, device="meta"),
        w2_weight=torch.empty(experts, model_dim, inter_dim // 2, dtype=torch.uint8, device="meta"),
        w13_scale=torch.empty(experts * 2 * inter_dim, model_dim // 32, dtype=torch.uint8, device="meta"),
        w2_scale=torch.empty(experts * model_dim, inter_dim // 32, dtype=torch.uint8, device="meta"),
        expert_mask=mask,
        fp8_activations=True,
        swiglu_limit=10.0,
        doweight_stage1=False,
        b13=None,
        b2=None,
        a13_scale=None,
        a2_scale=None,
        hidden_pad=0,
        fused_moe_kwargs=None,
    )
    for name, value in overrides.items():
        setattr(runner_input if hasattr(runner_input, name) else quant_info, name, value)
    runner = SimpleNamespace(
        config=SimpleNamespace(no_combine=False, activation="silu", gate_up_interleaved=True)
    )
    return RUN(runner, runner_input, quant_info, {}), runner_input, quant_info


def test_target_call_is_served_by_the_experts_op(monkeypatch):
    experts, fused = ops(monkeypatch)

    out, runner_input, quant_info = call()

    assert out.hidden_states.shape == (ROWS, 5120)
    assert fused.asked == [] and fused.calls == []
    (handed,) = experts.calls
    assert experts.asked == [handed]
    assert handed == {
        "hidden_states": runner_input.hidden_states,
        "w1": quant_info.w13_weight,
        "w2": quant_info.w2_weight,
        "topk_weights": runner_input.topk_weights,
        "topk_ids": runner_input.topk_ids,
        "w1_scale": quant_info.w13_scale,
        "w2_scale": quant_info.w2_scale,
        "swiglu_limit": 10.0,
    }
    # the tensors themselves, not copies: the call is inside the VERIFY graph
    assert all(handed[name] is value for name, value in handed.items() if isinstance(value, torch.Tensor))


@pytest.mark.parametrize("asked", [True, False], ids=["declined-when-asked", "declined-when-called"])
def test_target_call_without_an_experts_kernel_goes_on_to_fused_moe(monkeypatch, asked):
    experts, fused = ops(monkeypatch, experts_reason=FallbackReason.NO_SCHEMA)
    if not asked:  # it says it serves, then its dispatch falls back
        monkeypatch.setattr(experts, "fallback_reason", lambda **kwargs: None)

    out, runner_input, quant_info = call()

    assert out.hidden_states.shape == (ROWS, 5120)
    (handed,) = fused.calls
    assert handed["topk_ids"] is runner_input.topk_ids
    assert handed["w1"] is quant_info.w13_weight
    assert (handed["gate_mode"], handed["activation"], handed["quant_type"]) == (
        "interleave",
        "silu",
        "per_1x32",
    )
    assert "expert_mask" not in handed
    assert experts.calls == ([] if asked else [experts.calls[0]])


def test_target_call_neither_op_serves_stays_on_sglang(monkeypatch):
    ops(monkeypatch, experts_reason=FallbackReason.NO_SCHEMA, fused_reason=FallbackReason.NO_SCHEMA)

    out, _, _ = call()

    assert out is FallbackReason.NO_SCHEMA


@pytest.mark.parametrize(
    ("shape", "global_experts", "overrides"),
    [
        ((129, 4, 5120), None, {}),
        ((96, 6, 5120), 384, {}),
        ((385, 7, 5120), None, {"doweight_stage1": True}),
    ],
    ids=["dspark-draft-experts", "expert-parallel", "weighted-in-stage-1"],
)
def test_other_calls_never_reach_the_experts_op(monkeypatch, shape, global_experts, overrides):
    experts, fused = ops(monkeypatch)
    n_experts, topk, model_dim = shape

    call(n_experts, topk, model_dim, global_experts=global_experts, **overrides)

    assert experts.asked == [] and experts.calls == []
    assert len(fused.calls) == 1  # as before the experts op


def test_aside_leaves_the_call_to_sglang(monkeypatch):
    experts, fused = ops(monkeypatch)

    with route.stand_aside():
        out, _, _ = call()

    assert out is FallbackReason.OUT_OF_CONTRACT
    assert experts.asked == [] and fused.asked == []


def test_contract_draws_routed_ids_shared_by_groups_of_rows():
    """The routed columns' ids lie in [0, n_routed - 1] and repeat over each group of nine rows, as the verify
    rows of a request share most of their picks."""
    case = OpCase.of(CONTRACT_ID)

    ids = case.inputs()["topk_ids"]

    n_routed = case.point.axes["n_experts"] - 1
    assert ids.dtype == torch.int32
    assert int(ids.min()) >= 0 and int(ids.max()) <= n_routed - 1
    assert all(len(set(row)) == ids.shape[1] for row in ids.tolist())
    assert torch.equal(ids[1:9], ids[:1].expand(8, -1))
