# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR_SGLANG_EAGER_DECODE=1: a recording run's server starts with its decode CUDA graphs off, and the calls
of the steps it would have replayed are marked as such; on sglang's hook registry, AKLR's start stood in."""

import pkgutil
import sys
from types import ModuleType, SimpleNamespace

import pytest

import aklr.plugins.sglang as plugin
from aklr.core.runtime.dispatch import is_in_replayed_step
from aklr.plugins.sglang import hook

FORWARD = "sglang.srt.model_executor.model_runner.ModelRunner._forward_raw"
FLAG = "--cuda-graph-backend-decode"


@pytest.fixture
def sglang_hooks(monkeypatch):
    registered = {}
    registry = ModuleType("sglang.srt.plugins.hook_registry")
    registry.HookType = SimpleNamespace(AROUND="around", AFTER="after")
    registry.HookRegistry = SimpleNamespace(
        register=lambda target, fn, kind: registered.setdefault(target, []).append((fn, kind))
    )
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    monkeypatch.setattr(hook, "version", lambda dist: "0.5.22")
    monkeypatch.setattr(pkgutil, "resolve_name", lambda target: lambda *a, **k: None)
    monkeypatch.setattr(plugin, "register_sglang_plugin", lambda: None)
    monkeypatch.setenv("AKLR_SGLANG_PLUGIN", "1")
    return registered


def _batch(is_graph_step, counted=12, is_idle=False):
    """A forward batch of sglang with expert parallelism: ``counted`` of its tokens are real."""
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_cuda_graph=lambda: is_graph_step, is_idle=lambda: is_idle),
        global_num_token_non_padded=f"tensor({counted})",
        global_num_token_non_padded_cpu=counted,
        num_token_non_padded=None,
    )


def test_the_server_starts_with_its_decode_graphs_off(monkeypatch, sglang_hooks):
    monkeypatch.setenv("AKLR_SGLANG_EAGER_DECODE", "1")
    monkeypatch.setattr(
        sys, "argv", ["launch_server.py", "--model-path", "/model", FLAG, "full", f"{FLAG}=full"]
    )
    plugin.register()
    assert sys.argv == ["launch_server.py", "--model-path", "/model", FLAG, "disabled"]
    plugin.register()
    assert sys.argv == ["launch_server.py", "--model-path", "/model", FLAG, "disabled"]


PREPARE = "sglang.srt.server_args.prepare_server_args"


def test_sglang_serve_parses_with_its_decode_graphs_off(monkeypatch, sglang_hooks):
    """``sglang serve`` takes its argv before it loads the plugins and parses that copy with
    ``prepare_server_args``: the arguments it is given lose the flag's value and gain ``disabled``."""
    monkeypatch.setenv("AKLR_SGLANG_EAGER_DECODE", "1")
    monkeypatch.setattr(sys, "argv", ["sglang", "serve"])
    plugin.register()
    around, kind = sglang_hooks[PREPARE][-1]
    assert kind == "around"
    parsed = around(lambda argv: argv, ["--model-path", "/model", FLAG, "full", f"{FLAG}=full", "--tp", "4"])
    assert parsed == ["--model-path", "/model", "--tp", "4", FLAG, "disabled"]


def test_a_step_the_engine_would_replay_is_marked(monkeypatch, sglang_hooks):
    monkeypatch.setenv("AKLR_SGLANG_EAGER_DECODE", "1")
    monkeypatch.setattr(sys, "argv", ["launch_server.py"])
    plugin.register()
    around, kind = sglang_hooks[FORWARD][-1]
    assert kind == "around"
    seen = []

    def forward_raw(self, forward_batch, **kwargs):
        seen.append(is_in_replayed_step())
        return "logits"

    assert around(forward_raw, "runner", _batch(True)) == "logits"
    assert around(forward_raw, "runner", forward_batch=_batch(False)) == "logits"
    assert seen == [True, False]
    assert not is_in_replayed_step()


@pytest.mark.parametrize(
    ("batch", "count"),
    [
        (_batch(True, counted=0), None),
        (_batch(True, counted=12), "tensor(12)"),
        (_batch(True, counted=0, is_idle=True), "tensor(0)"),
        (_batch(False, counted=0), "tensor(0)"),
    ],
    ids=["draft", "verify", "idle", "prefill"],
)
def test_a_draft_step_masks_no_row_as_the_graph_it_stands_for(monkeypatch, sglang_hooks, batch, count):
    """sglang counts no real token for a draft batch, and the eager forward would mask every MoE row."""
    monkeypatch.setenv("AKLR_SGLANG_EAGER_DECODE", "1")
    monkeypatch.setattr(sys, "argv", ["launch_server.py"])
    plugin.register()
    around, _ = sglang_hooks[FORWARD][-1]

    def forward_raw(self, forward_batch):
        return forward_batch.global_num_token_non_padded

    assert around(forward_raw, "runner", batch) == count
    assert batch.num_token_non_padded is None


def test_unset_leaves_the_server_as_it_was_launched(monkeypatch, sglang_hooks):
    monkeypatch.setattr(sys, "argv", ["launch_server.py", FLAG, "full"])
    plugin.register()
    assert sys.argv == ["launch_server.py", FLAG, "full"]


def test_a_sglang_whose_decode_step_is_unknown_does_not_start(monkeypatch, sglang_hooks):
    monkeypatch.setenv("AKLR_SGLANG_EAGER_DECODE", "1")
    monkeypatch.setattr(hook, "version", lambda dist: "0.4.0")
    monkeypatch.setattr(sys, "argv", ["launch_server.py"])
    with pytest.raises(SystemExit, match="AKLR_SGLANG_EAGER_DECODE"):
        plugin.register()
