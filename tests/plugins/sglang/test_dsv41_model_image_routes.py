# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's decode routes on the model image InferenceX serves it from.

InferenceX's MI355X recipe for DeepSeek-V4.1-Flash (``lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261021``)
installs sglang ``0.5.22.dev20261021``, a development build before 0.5.22. ``==0.5.22`` and ``==0.5.23``
admit none of it, so the server started with every route outside its version policy and AKLR served
nothing (AKLR-shepherd#141). The targets of the routes below, and the decode step the recording mode marks,
have on that build the parameters the routes take (``sglang/srt/layers/moe/moe_runner/aiter.py``,
``sglang/kernels/ops/layernorm/mhc_boundary_hip.py``, ``sglang/srt/model_executor/model_runner.py``).
The sparse decode route stays on 0.5.23: it calls aiter directly, with no op whose check could vouch for it."""

import importlib

import pytest

from aklr.plugins.sglang import hook

MODEL_IMAGE = "0.5.22.dev20261021"

ROUTES = {
    "sglang.srt.layers.moe.moe_runner.aiter.AiterRunnerCore.run": "aklr.plugins.sglang.layers.moe_topk.dsv4_moe_experts_route",
    "sglang.kernels.ops.layernorm.mhc_boundary_hip._hc_boundary_partials": "aklr.plugins.sglang.models.deepseek_v4_hc_boundary.api",
    "sglang.kernels.ops.layernorm.mhc_boundary_hip.hc_mix_reduce_sinkhorn_vec": "aklr.plugins.sglang.models.deepseek_v4_hc_sinkhorn.api",
    "sglang.kernels.ops.layernorm.mhc_boundary_hip.rmsnorm_with_sinkhorn": "aklr.plugins.sglang.models.deepseek_v4_hc_sinkhorn.api",
}


def declared():
    for module in set(ROUTES.values()):
        importlib.import_module(module)
    return {d.target: d for d in hook.routes()}


@pytest.mark.parametrize("target", sorted(ROUTES))
def test_the_route_is_hooked_on_the_model_image(target):
    versions = declared()[target].versions
    assert hook.sglang_version_matches(MODEL_IMAGE, versions)


@pytest.mark.parametrize("target", sorted(ROUTES))
def test_the_route_stays_on_the_release_ci_runs(target):
    assert hook.sglang_version_matches("0.5.23", declared()[target].versions)


@pytest.mark.parametrize("other", ["0.5.22.dev20261001", "0.5.22.dev20261120", "0.5.21"])
def test_no_other_build_is_admitted(other):
    for target in ROUTES:
        assert not hook.sglang_version_matches(other, declared()[target].versions)


def test_a_recording_run_marks_the_decode_step_of_the_model_image():
    from aklr.plugins.sglang import eager_decode

    assert hook.sglang_version_matches(MODEL_IMAGE, eager_decode._VERSIONS)
    assert hook.sglang_version_matches("0.5.22", eager_decode._VERSIONS)
