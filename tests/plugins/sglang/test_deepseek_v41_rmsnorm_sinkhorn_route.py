# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's RMSNorm with the pending mHC coefficients (sglang's ``rmsnorm_with_sinkhorn``, the
input_layernorm and post_attention_layernorm launches of its gfx950 dense path): which calls the
deepseek_v41_rmsnorm_sinkhorn ops serve, returned as sglang returns them, and which stay on sglang, on stand-ins
of sglang's modules."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v41 import api

TARGET = "sglang.kernels.ops.layernorm.mhc_boundary_hip.rmsnorm_with_sinkhorn"
ROUTE = {declared.target: declared for declared in hook.routes()}[TARGET]
# DeepSeek-V4.1-Flash: hidden 5120 (shrunk), four copies, 24 mixing statistics; a TP4 verify step of 48 x 6 rows
HIDDEN, HC, MIX, SLICES, ROWS = 256, 4, 24, 4, 288
OPS = {
    "norm": "deepseek_v41_rmsnorm_sinkhorn",
    "fp8_grid": "deepseek_v41_rmsnorm_sinkhorn_fp8_grid",
    "mxfp8": "deepseek_v41_rmsnorm_sinkhorn_mxfp8",
}
# sglang's (emit_fp8, fake_quant) of each op's call
MODES = {"norm": dict(fake_quant=False), "fp8_grid": dict(), "mxfp8": dict(emit_fp8=True)}


class Fp8GridActivation:
    def __init__(self, x):
        self.x = x


class Mxfp8Activation:
    def __init__(self, q, scale):
        self.q, self.scale = q, scale


@pytest.fixture
def sglang(monkeypatch):
    """sglang's runtime context and MXFP8 activation types; returns the state whose ``deterministic`` says whether
    deterministic inference is on."""
    state = SimpleNamespace(deterministic=False)
    context = ModuleType("sglang.srt.runtime_context")
    context.get_exec = lambda: SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=state.deterministic)
    )
    quant = ModuleType("sglang.kernels.ops.quantization.mxfp8_amd_gfx95")
    quant.Fp8GridActivation, quant.Mxfp8Activation = Fp8GridActivation, Mxfp8Activation
    for module in (context, quant):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return state


@pytest.fixture
def ops(monkeypatch):
    """The three ops and deepseek_v41_hc_sinkhorn, each recording its calls and returning its ``results`` entry,
    else the outputs it was handed."""
    state = SimpleNamespace(calls=[], results={})

    def stand_in(name):
        def call(*args, **kwargs):
            state.calls.append((name, args, kwargs))
            if name in state.results:
                return state.results[name]
            return tuple(
                v for k, v in kwargs.items() if k in ("quantized", "scales", "norm", "pre", "post", "comb")
            )

        return call

    for name in (*OPS.values(), "deepseek_v41_hc_sinkhorn"):
        monkeypatch.setattr(api, name, stand_in(name))
    return state


class Orig:
    """sglang's own rmsnorm_with_sinkhorn, recording its calls."""

    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return "sglang"


class HcCoefficients:
    """sglang's HcCoefficients as the boundary leaves them: [slices, rows, 24] and [slices, rows] partials, and the
    pre / post / comb buffers the norm launch writes, which its public pre / post / comb return once materialized
    (the stand-in launches nothing)."""

    def __init__(self, rows=ROWS, materialized=False):
        self.part_mix = torch.zeros(SLICES, rows, MIX)
        self.part_sq = torch.ones(SLICES, rows)
        self.hc_scale = torch.ones(3)
        self.hc_base = torch.zeros(MIX)
        self.k, self.rms_eps, self.hc_eps = HC * HIDDEN, 1e-6, 1e-6
        self.mix, self.hc_mult, self.num_slices, self.sinkhorn_iters = MIX, HC, SLICES, 20
        self.num_rows = rows
        self._pre = torch.empty(rows, HC)
        self._post = torch.empty(rows, HC)
        self._comb = torch.empty(rows, HC, HC)
        self.materialized = materialized

    @property
    def pre(self):
        return self._pre

    @property
    def post(self):
        return self._post

    @property
    def comb(self):
        return self._comb


def coefficients(rows=ROWS, materialized=False, **changed):
    """An HcCoefficients stand-in; ``changed`` replaces what the route reads."""
    c = HcCoefficients(rows, materialized)
    vars(c).update(changed)
    return c


def norm_input(rows=ROWS):
    return torch.randn(rows, HIDDEN, dtype=torch.bfloat16), torch.ones(HIDDEN, dtype=torch.bfloat16)


@pytest.mark.parametrize("mode", list(OPS))
def test_a_pending_launch_runs_the_op_of_its_outputs_and_returns_them_as_sglang_does(sglang, ops, mode):
    x, weight = norm_input()
    c, orig = coefficients(), Orig()
    quant, norm = ROUTE.route(orig, x, weight, 1e-6, c, **MODES[mode])
    ((name, args, kwargs),) = ops.calls
    assert name == OPS[mode] and not orig.calls
    assert args[:3] == (x, weight, 1e-6)
    assert args[3] is c.part_mix and args[4] is c.part_sq and args[5] is c.hc_scale and args[6] is c.hc_base
    assert args[7:] == (c.rms_eps, c.hc_eps, c.k, c.sinkhorn_iters)
    assert kwargs["pre"] is c.pre and kwargs["post"] is c.post and kwargs["comb"] is c.comb
    assert kwargs["norm"] is norm and norm.shape == (ROWS, HIDDEN) and norm.dtype == torch.bfloat16
    assert c.materialized
    if mode == "norm":
        assert quant is None and "quantized" not in kwargs
    elif mode == "fp8_grid":
        assert isinstance(quant, Fp8GridActivation) and quant.x is kwargs["quantized"]
        assert quant.x.shape == (ROWS, HIDDEN) and quant.x.dtype == torch.bfloat16
    else:
        assert isinstance(quant, Mxfp8Activation)
        assert quant.q is kwargs["quantized"] and quant.scale is kwargs["scales"]
        assert quant.q.shape == (ROWS, HIDDEN) and quant.q.dtype == torch.float8_e4m3fn
        assert quant.scale.shape == (ROWS, HIDDEN // 32) and quant.scale.dtype == torch.uint8


@pytest.mark.parametrize("mode", list(OPS))
def test_the_ops_fallback_reason_leaves_the_launch_and_its_coefficients_to_sglang(sglang, ops, mode):
    ops.results[OPS[mode]] = FallbackReason.NO_WORKLOAD
    x, weight = norm_input()
    c, orig = coefficients(), Orig()
    assert ROUTE.route(orig, x, weight, 1e-6, c, **MODES[mode]) == "sglang"
    assert orig.calls == [((x, weight, 1e-6, c), {"emit_fp8": False, "fake_quant": True, **MODES[mode]})]
    assert not c.materialized


def test_coefficients_already_materialized_leave_the_plain_norm_to_sglang(sglang, ops):
    x, weight = norm_input()
    orig = Orig()
    assert ROUTE.route(orig, x, weight, 1e-6, coefficients(materialized=True)) == "sglang"
    assert not ops.calls and len(orig.calls) == 1


def test_deterministic_inference_keeps_sglangs_launch(sglang, ops):
    """The op reduces the partials in an order of its own, the same at every batch size, but not sglang's."""
    sglang.deterministic = True
    x, weight = norm_input()
    orig = Orig()
    assert ROUTE.route(orig, x, weight, 1e-6, coefficients()) == "sglang"
    assert not ops.calls and len(orig.calls) == 1


@pytest.mark.parametrize(
    "case",
    [
        lambda x: (x[:, : HIDDEN // 2], coefficients()),
        lambda x: (torch.empty(HIDDEN, ROWS, dtype=torch.bfloat16).T, coefficients()),
        lambda x: (x, coefficients(part_mix=torch.zeros(ROWS, SLICES, MIX).transpose(0, 1))),
    ],
    ids=["strided_rows", "column_major", "strided_partials"],
)
def test_a_layout_the_ops_do_not_take_stays_on_sglang(sglang, ops, case):
    x, weight = norm_input()
    x, c = case(x)
    orig = Orig()
    assert ROUTE.route(orig, x, weight[: x.shape[1]], 1e-6, c) == "sglang"
    assert not ops.calls and len(orig.calls) == 1


def test_from_the_split_rows_the_coefficients_go_to_their_own_op_and_sglang_runs_the_norm(sglang, ops):
    rows = api.MIN_FUSED_NORM_ROWS
    x, weight = norm_input(rows)
    c, orig = coefficients(rows), Orig()
    assert ROUTE.route(orig, x, weight, 1e-6, c, emit_fp8=True) == "sglang"
    assert [name for name, _, _ in ops.calls] == ["deepseek_v41_hc_sinkhorn"]
    assert c.materialized and len(orig.calls) == 1
