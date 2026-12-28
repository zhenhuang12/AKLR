# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4's query projection on sglang 1.0.0's gfx950 HIP path (MQALayer._forward_prepare, the branch that
projects q / kv with wqkv_a on aiter's MXFP8 GEMM, quantizes the query norm for wq_b and has the K store rope the
query): the four launches go to deepseek_v4_q_proj, then sglang's indexer and compressors take the quantized q_lora;
every other branch, and a call the op declines, stays on sglang's code."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.registry import ContractRegistry
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v4_q_proj import api
from tests.plugins.sglang.cases import SMALL_POINTS

TARGET = "sglang.srt.models.deepseek_v4.MQALayer._forward_prepare"
(DECLARED,) = (declared for declared in hook.routes() if declared.target == TARGET)
ROUTE = DECLARED.route
# DeepSeek-V4.1-Flash at TP4 shrunk: hidden 256, query rank 64, two heads of 512; 6 rows, pages of 64 records
ROWS, HIDDEN, Q_RANK, HEADS, PAGES, PAGE = 6, 256, 64, 2, 3, 64
PAGE_BYTES = -(-PAGE * 584 // 576) * 576


class Mxfp8Activation:
    def __init__(self, q, scale):
        self.q, self.scale = q, scale


class KVLayout:
    V4, V41 = "v4", "v41"


class Backend:
    """sglang's MXFP8 dense backend of a linear: aiter's unless told otherwise."""

    def __init__(self, aiter=True):
        self.aiter = aiter

    def is_gfx95(self):
        return True

    def is_gfx95_mxfp8_aiter(self):
        return self.aiter


def linear(rows, cols, *, shuffled=True):
    return SimpleNamespace(
        weight=torch.zeros(rows, cols, dtype=torch.float8_e4m3fn),
        weight_scale_mx_e8m0=torch.zeros(rows // 32, cols // 32, dtype=torch.uint8),
        mxfp8_aiter_preshuffled=shuffled,
        weight_scale_mx_flydsl=None,
        block_fp8_mxfp8_ready=True,
        bias=None,
        quant_method=SimpleNamespace(
            use_marlin=False, block_fp8_as_mxfp8=True, mxfp8_dense_backend=Backend()
        ),
    )


class Pool:
    def __init__(self):
        self.uniform_fp8, self.kv_layout, self.swa_page_size = False, KVLayout.V4, PAGE
        self.buffers = {7: torch.zeros(PAGES, PAGE_BYTES, dtype=torch.uint8)}

    def get_swa_raw_buffer(self, layer_id):
        return self.buffers[layer_id]


class AttnBackend:
    def __init__(self):
        self.calls, self.swa_loc = [], torch.arange(ROWS, dtype=torch.int32)

    def get_swa_out_cache_loc(self, forward_batch):
        self.calls.append("swa_loc")
        return self.swa_loc

    def forward_low_ratio_sources(self, **kwargs):
        self.calls.append(("low_ratio", kwargs))

    def forward_core_compressor(self, x, forward_batch, layer_id, compressor):
        self.calls.append(("compressor", x, layer_id, compressor))


@pytest.fixture
def sglang(monkeypatch):
    """sglang 1.0.0's modules the route reads, set to the branch the op takes; ``state`` changes them."""
    state = SimpleNamespace(
        hip=True, npu=False, gfx95=True, unified=False, cp=False, tail=False, fuse_q_rope=True,
        deterministic=False, breakable=False, pool=Pool(),
    )  # fmt: skip
    model = ModuleType(api.MODEL)
    model.is_cp_active = lambda forward_batch: state.cp
    model.in_replay_tail_graph = lambda: state.tail
    model.get_token_to_kv_pool = lambda: state.pool
    utils = ModuleType("sglang.srt.utils")
    utils.is_hip, utils.is_npu = lambda: state.hip, lambda: state.npu
    utils.is_gfx95_supported = lambda: state.gfx95
    graph = ModuleType("sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context")
    graph.is_in_breakable_cuda_graph = lambda: state.breakable
    hip = ModuleType("sglang.srt.models.deepseek_common.amd.deepseek_v4_hip")
    hip.fuses_q_rope_into_k_store = lambda attn, q_out, *, unified, use_cp: (
        state.fuse_q_rope and q_out is None
    )
    quant = ModuleType("sglang.kernels.ops.quantization.mxfp8_amd_gfx95")
    quant.Mxfp8Activation = Mxfp8Activation
    gate = ModuleType("sglang.srt.layers.attention.dsv4.unified_kv_gate")
    gate.is_unified_kv_triton = lambda: state.unified
    layout = ModuleType("sglang.kernels.ops.attention.dsv4.kv_layout")
    layout.KVLayout = KVLayout
    context = ModuleType("sglang.srt.runtime_context")
    context.get_exec = lambda: SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=state.deterministic)
    )
    for module in (model, hip, quant, gate, layout, context, utils, graph):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return state


class Op:
    """deepseek_v4_q_proj: records each call, returns ``result``, else its outputs as the api allocates them."""

    def __init__(self):
        self.calls, self.result = [], None

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.result is not None:
            return self.result
        return (
            torch.empty(ROWS, HEADS, 512, dtype=torch.bfloat16),
            torch.empty(ROWS, Q_RANK, dtype=torch.float8_e4m3fn),
            torch.empty(ROWS, Q_RANK // 32, dtype=torch.uint8),
        )


@pytest.fixture
def op(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "deepseek_v4_q_proj", op)
    return op


class Indexer:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)


def layer(**overrides):
    """An MQALayer of DeepSeek-V4.1 on the op's branch: q / kv merged, the gfx950 fake-quant norm, no head norm."""
    attrs = dict(
        layer_id=7, fuse_wqa_wkv=True, use_fused_qk_norm_rope=False, fused_rmsnorm_fake_quant=True,
        wqkv_a=linear(Q_RANK + 512, HIDDEN), wq_b=linear(HEADS * 512, Q_RANK),
        q_norm=SimpleNamespace(weight=torch.ones(Q_RANK, dtype=torch.bfloat16), variance_epsilon=1e-20),
        kv_norm=SimpleNamespace(weight=torch.ones(512, dtype=torch.bfloat16)), eps=1e-20,
        freqs_cis=torch.zeros(32, 32, dtype=torch.complex64), compress_ratio=4, compressor="compressor",
        indexer=Indexer(),
    )  # fmt: skip
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def call(attn, *, x_quant="mxfp8", q_out=None, idle=False, extend=False):
    """ROUTE's arguments as sglang's forward passes them in a decode / verify step."""
    x = torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16)
    if x_quant == "mxfp8":
        x_quant = Mxfp8Activation(
            torch.zeros(ROWS, HIDDEN, dtype=torch.float8_e4m3fn),
            torch.zeros(ROWS, HIDDEN // 32, dtype=torch.uint8),
        )
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: idle, is_extend=lambda: extend))
    backend = AttnBackend()
    positions = torch.arange(ROWS)
    return dict(
        self=attn,
        x=x,
        positions=positions,
        forward_batch=batch,
        attn_backend=backend,
        q_out=q_out,
        x_quant=x_quant,
    )


def test_the_route_takes_forward_prepares_parameters():
    assert list(inspect.signature(ROUTE).parameters) == [
        "self", "x", "positions", "forward_batch", "attn_backend", "q_out", "x_quant", "q_rope_out", "k_nope_out",
        "k_rope_out",
    ]  # fmt: skip
    assert DECLARED.versions == ("1.0.0",) and not DECLARED.around


def test_the_four_launches_go_to_the_op_and_the_indexer_and_compressor_take_its_q_lora(sglang, op):
    attn = layer()
    args = call(attn)
    q, kv = ROUTE(**args)
    ((got,),) = [op.calls]
    x_quant, backend = args["x_quant"], args["attn_backend"]
    assert got["x"] is x_quant.q and got["x_scale"] is x_quant.scale
    # sglang's shuffled weights as views marked is_shuffled, its parameters left unmarked
    for name in ("wqkv_a", "wq_b"):
        w = getattr(attn, name)
        assert got[name].is_shuffled is True and got[name].data_ptr() == w.weight.data_ptr()
        assert not hasattr(w.weight, "is_shuffled") and got[f"{name}_scale"] is w.weight_scale_mx_e8m0
    assert got["q_norm_weight"].data_ptr() == attn.q_norm.weight.data_ptr()
    assert got["kv_norm_weight"].data_ptr() == attn.kv_norm.weight.data_ptr()
    assert got["freqs"].shape == (32, 64) and got["freqs"].data_ptr() == attn.freqs_cis.data_ptr()
    assert got["positions"] is args["positions"] and got["swa_loc"] is backend.swa_loc
    # the layer's SWA buffer as (pages, records, 1, 584) records, each page padded to 576 bytes
    cache = got["swa_cache"]
    assert cache.shape == (PAGES, PAGE, 1, 584) and cache.stride() == (PAGE_BYTES, 584, 584, 1)
    assert cache.data_ptr() == sglang.pool.buffers[7].data_ptr()
    assert (got["layout"], got["q_norm_eps"], got["kv_norm_eps"]) == ("padded_pages", 1e-20, 1e-20)
    # sglang's return here: the roped query, no kv (the K store wrote it)
    assert q.shape == (ROWS, HEADS, 512) and kv is None
    ((index,),) = [attn.indexer.calls]
    assert isinstance(index["q_lora"], Mxfp8Activation) and index["q_lora"].q.shape == (ROWS, Q_RANK)
    assert index["q_lora"].scale.shape == (ROWS, Q_RANK // 32) and index["q_lora_quant"] is None
    assert index["x"] is args["x"] and index["attn_backend"] is backend
    assert backend.calls == ["swa_loc", ("compressor", args["x"], 7, "compressor")]


def test_a_row_major_weight_goes_as_sglangs_parameter(sglang, op):
    attn = layer(
        wqkv_a=linear(Q_RANK + 512, HIDDEN, shuffled=False), wq_b=linear(HEADS * 512, Q_RANK, shuffled=False)
    )
    ROUTE(**call(attn))
    ((got,),) = [op.calls]
    assert got["wqkv_a"] is attn.wqkv_a.weight and got["wq_b"] is attn.wq_b.weight


@pytest.mark.parametrize(("extend", "breakable"), [(False, False), (False, True), (True, False)])
def test_a_low_ratio_layers_sources_take_the_q_lora(sglang, op, extend, breakable):
    sglang.breakable = breakable
    attn = layer(compress_ratio=1)
    args = call(attn, extend=extend)
    ROUTE(**args)
    assert not attn.indexer.calls
    ((_, kwargs),) = args["attn_backend"].calls[1:]
    assert kwargs["layer"] is attn and kwargs["x"] is args["x"] and kwargs["positions"] is args["positions"]
    assert isinstance(kwargs["q_lora"], Mxfp8Activation) and kwargs["forward_batch"] is args["forward_batch"]


def test_the_ops_fallback_reason_leaves_the_call_to_sglang(sglang, op):
    op.result = FallbackReason.NO_WORKLOAD
    attn = layer()
    assert ROUTE(**call(attn)) is FallbackReason.NO_WORKLOAD
    assert not attn.indexer.calls


def _not_aiter(attn):
    attn.wq_b.quant_method.mxfp8_dense_backend.aiter = False


def _bias(attn):
    attn.wqkv_a.bias = torch.zeros(Q_RANK + 512)


def _flydsl(attn):
    attn.wqkv_a.weight_scale_mx_flydsl = torch.zeros(1)


# sglang's other branches of _forward_prepare and the configurations whose launches are not the op's
DECLINES = {
    "not_hip": dict(state={"hip": False}),
    "npu": dict(state={"npu": True}),
    "not_gfx950": dict(state={"gfx95": False}),
    "a_bf16_input": dict(call={"x_quant": None}),
    "separate_q_and_kv": dict(layer={"fuse_wqa_wkv": False}),
    "a_query_head_norm": dict(layer={"use_fused_qk_norm_rope": True}),
    "unified_kv": dict(state={"unified": True}),
    "context_parallel": dict(state={"cp": True}),
    "idle": dict(call={"idle": True}),
    "replay_tail_graph": dict(state={"tail": True}),
    "a_padded_query_buffer": dict(call={"q_out": torch.zeros(1)}),
    "no_fused_q_rope": dict(state={"fuse_q_rope": False}),
    "no_fake_quant_norm": dict(layer={"fused_rmsnorm_fake_quant": False}),
    "wq_b_off_aiter": dict(edit=_not_aiter),
    "a_bias": dict(edit=_bias),
    "flydsl_rows": dict(edit=_flydsl, rows=2048),
    "deterministic": dict(state={"deterministic": True}),
    # sglang may run them as an eager break of the graph
    "low_ratio_sources_in_an_extends_breakable_graph": dict(
        state={"breakable": True}, layer={"compress_ratio": 2}, call={"extend": True}
    ),
}


@pytest.mark.parametrize("case", list(DECLINES))
def test_another_branch_stays_on_sglang_before_any_launch(sglang, op, monkeypatch, case):
    spec = DECLINES[case]
    for name, value in spec.get("state", {}).items():
        setattr(sglang, name, value)
    attn = layer(**spec.get("layer", {}))
    if "edit" in spec:
        spec["edit"](attn)
    monkeypatch.setattr(sys.modules[__name__], "ROWS", spec.get("rows", ROWS))
    args = call(attn, **spec.get("call", {}))
    assert ROUTE(**args) is FallbackReason.OUT_OF_CONTRACT
    assert not op.calls and not attn.indexer.calls and args["attn_backend"].calls == []


def test_the_flydsl_kernel_below_its_rows_is_not_sglangs(sglang, op):
    attn = layer()
    _flydsl(attn)
    ROUTE(**call(attn))
    assert len(op.calls) == 1


@pytest.mark.parametrize("pool", ["uniform_fp8", "v41_layout", "request_window_buffer"])
def test_a_pool_that_stores_otherwise_stays_on_sglang(sglang, op, pool):
    if pool == "uniform_fp8":
        sglang.pool.uniform_fp8 = True
    elif pool == "v41_layout":
        sglang.pool.kv_layout = KVLayout.V41
    else:
        sglang.pool.buffers[7] = torch.zeros(PAGES, PAGE, 584, dtype=torch.uint8)
    args = call(layer())
    assert ROUTE(**args) is FallbackReason.OUT_OF_CONTRACT
    assert not op.calls and args["attn_backend"].calls == []


def test_the_op_has_a_small_point_inside_its_domain():
    contract = ContractRegistry.default().get("deepseek_v4_q_proj@1.0")
    (point,) = [p for p in SMALL_POINTS if p.contract_id == contract.contract_id]
    contract.check_point(point)
    assert contract.domain.contains(point)
    assert contract.mutable_inputs == ("swa_cache",)
    assert contract.allocated_outputs == ("q", "q_lora", "q_lora_scale")
