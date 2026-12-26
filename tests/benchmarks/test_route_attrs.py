# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route attribute probe, on a stand-in engine and plugin tree in a process of its own (no GPU)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

PROBE = Path(__file__).resolve().parents[2] / "benchmarks" / "workload" / "route_probe"
pytestmark = pytest.mark.skipif(sys.version_info < (3, 12), reason="the probe needs sys.monitoring")

FILES = {
    "aklr/__init__.py": "",
    "aklr/plugins/__init__.py": "",
    "aklr/plugins/sglang/__init__.py": "",
    "aklr/plugins/vllm/__init__.py": "",
    "aklr/dispatch.py": """
        import enum

        class FallbackReason(enum.Enum):
            OUT_OF_CONTRACT = "out_of_contract"
    """,
    "aklr/core/__init__.py": "",
    "aklr/core/runtime/__init__.py": "",
    "aklr/core/runtime/builder/__init__.py": "",
    "aklr/core/runtime/builder/runnable.py": """
        class Runnable:
            def __call__(self, **call):
                return call["x"]
    """,
    "aklr/plugins/aiter/provider/thing/selector.py": """
        def _rows(value):
            if value.dim() != 2:
                return None
            return value.shape[0]

        def _select_thing(args, kwargs):
            lhs, rhs, factor = args
            if factor is not None:
                return None
            length = _rows(rhs)
            if length is None:
                return None
            return length
    """,
    "aklr/plugins/sglang/kept.py": """
        import threading

        from aklr.core.runtime.builder.runnable import Runnable
        from aklr.dispatch import FallbackReason

        class Call(threading.local):
            ctx = None

        _CALL = Call()
        _KERNEL = Runnable()

        def sglang_route(target, *, versions, around=False):
            return lambda route: route

        def rows_of(x):
            if x.dim() != 2:
                return None
            return x.shape[0]

        @sglang_route("sglang.srt.model.Gate.forward", versions=("0",))
        def gate(self, x):
            ctx = _CALL.ctx
            if ctx is None or ctx.length != rows_of(x):
                return FallbackReason.OUT_OF_CONTRACT
            return ctx.length

        @sglang_route("sglang.srt.model.Block.front", versions=("0",))
        def front(self, x):
            ctx = self.canonical(x)
            if ctx.length is None:
                return FallbackReason.OUT_OF_CONTRACT
            address = x.data_ptr()
            if address == 0:
                return x
            return _KERNEL(x=x)

        @sglang_route("sglang.srt.model.Block.moved", versions=("0",))
        def moved(self, x, size):
            if size > 4:
                return FallbackReason.OUT_OF_CONTRACT
            size = size * 2
            total = size
            if total > 100:
                return FallbackReason.OUT_OF_CONTRACT
            total = total + 1
            if size > 6 or total > 0:
                return x

        @sglang_route("sglang.srt.model.Block.wrapped", versions=("0",), around=True)
        def wrapped(orig, self, x):
            if self.kernel:
                x = _KERNEL(x=x)
            return orig(self, x)
    """,
    "aklr/plugins/sglang/blocks.py": """
        def experts_fall_back(experts, formats):
            if experts.scheme not in formats:
                return True
            return experts.dispatcher is None
    """,
    "aklr/plugins/sglang/route.py": """
        from sglang.srt.state import get_lora, get_parallel

        from aklr.dispatch import FallbackReason
        from aklr.plugins.sglang import blocks

        LIMIT = 8

        def sglang_route(target, *, versions, around=False):
            return lambda route: route

        @sglang_route("sglang.srt.model.Block.forward", versions=("0",))
        def block(self, x, rows):
            if get_parallel().moe_ep_size != 1 or self.shared != 0:
                return FallbackReason.OUT_OF_CONTRACT
            if self.norm.activation == "sigmoid" and blocks.experts_fall_back(self.experts, ("fp8",)):
                return FallbackReason.OUT_OF_CONTRACT
            if rows > LIMIT or get_lora().enabled:
                raise ValueError("too many rows")
            return x

        @sglang_route("sglang.srt.model.Block.lazy", versions=("0",))
        def lazy(self, x):
            if self.cheap or self.expensive:
                return x
            return self.own

        @sglang_route("sglang.srt.model.Block.step", versions=("0",), around=True)
        def step(orig, self, x):
            if x.shape[0] > 2 and self.path == "/a/b/c":
                return orig(self, x)
            return x
    """,
    "aklr/plugins/vllm/hook.py": """
        _SAVED = {}

        def original(route, callee=None):
            return _SAVED[route]
    """,
    "aklr/plugins/vllm/route.py": """
        from aklr.plugins.vllm.hook import original

        def vllm_route(caller, *callees, versions):
            return lambda route: route

        @vllm_route("vllm.model.forward", "vllm.model.linear", versions=("0",))
        def linear(x, mode):
            if mode == "native":
                return original(linear)(x)
            return x
    """,
    "sglang/__init__.py": "",
    "sglang/srt/__init__.py": "",
    "sglang/srt/state.py": """
        class Parallel:
            moe_ep_size = 1

        class Lora:
            enabled = False

        def get_parallel():
            return Parallel

        def get_lora():
            return Lora
    """,
    "sglang/srt/model.py": """
        from aklr.plugins.sglang import route

        class Model:
            def forward(self, block, x):
                return route.block(block, x, 4)

        def run_block(block, x, rows):
            return route.block(block, x, rows)

        def run_lazy(block, x):
            return route.lazy(block, x)

        def native_step(block, x):
            return x + 1

        def run_step(block, x, orig=native_step):
            return route.step(orig, block, x)

        def run_gate(x):
            from aklr.plugins.sglang import kept
            return kept.gate(None, x)

        def run_front(block, x):
            from aklr.plugins.sglang import kept
            return kept.front(block, x)

        def engine_kernel(block, x):
            from aklr.core.runtime.builder.runnable import Runnable
            return Runnable()(x=x)

        def run_moved(x, size):
            from aklr.plugins.sglang import kept
            return kept.moved(None, x, size)

        def run_wrapped(block, x):
            from aklr.plugins.sglang import kept
            return kept.wrapped(engine_kernel, block, x)

        def run_thing(*args, **kwargs):
            from aklr.plugins.aiter.provider.thing import selector
            return selector._select_thing(args, kwargs)
    """,
}

PRELUDE = """
import importlib.util, json, sys, types
import torch
spec = importlib.util.spec_from_file_location("ps_route_attrs", {probe!r})
m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m; spec.loader.exec_module(m)
probe = m.start({out!r}, every=3600)
from sglang.srt import model
from aklr.plugins.sglang import route as routes

class Experts:
    def __init__(self, scheme="fp8"):
        self.scheme, self.dispatcher = scheme, object()

class Block:
    def __init__(self, activation="relu", shared=0, experts=None):
        self.norm = types.SimpleNamespace(activation=activation)
        self.shared, self.experts = shared, experts or Experts()

x = torch.zeros(4, 8, dtype=torch.float32)
"""


def run(tmp_path: Path, body: str, env: dict | None = None, out: str = "out") -> tuple[dict, str]:
    tree = tmp_path / "tree"
    for name, text in FILES.items():
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text(textwrap.dedent(text).lstrip("\n"))
    script = tmp_path / "main.py"
    said = tmp_path / out
    prelude = PRELUDE.format(probe=str(PROBE / "ps_route_attrs.py"), out=str(said))
    script.write_text(prelude + textwrap.dedent(body) + "\nprobe.flush()\n")
    done = subprocess.run(
        [sys.executable, "-B", str(script)],
        env={**os.environ, "PYTHONPATH": str(tree), **(env or {})},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    written = sorted(said.glob("route_attrs.*.json"))
    doc = json.loads(written[0].read_text()) if written else {"routes": []}
    assert not doc.get("errors"), doc["errors"]
    return {r["function"]: r for r in doc["routes"]} | {"": doc}, done.stdout


def values(group: dict, source: str) -> list:
    (read,) = [r for r in group["reads"] if r["source"] == source]
    return [v["value"] for v in read["values"]]


def missing(group: dict, source: str) -> str | None:
    (read,) = [r for r in group["reads"] if r["source"] == source]
    return read["missing"]


def returned(group: dict) -> list:
    return [(r["kind"], r["reason"]) for r in group["returned"]]


def line_of(file: str, text: str, nth: int = 0) -> str:
    """ "file:line" of the ``nth`` line of a stand-in file that reads ``text``."""
    lines = textwrap.dedent(FILES[file]).lstrip("\n").split("\n")
    return f"{file}:{[n for n, line in enumerate(lines, 1) if line.strip() == text][nth]}"


KEPT = "aklr/plugins/sglang/kept.py"
SELECTOR = "aklr/plugins/aiter/provider/thing/selector.py"


def test_a_value_the_route_computed_is_read_as_it_returns(tmp_path):
    routes, _ = run(
        tmp_path,
        """
        from aklr.plugins.sglang import kept
        model.run_gate(x)
        kept._CALL.ctx = types.SimpleNamespace(length=4)
        model.run_gate(x)
        """,
    )
    unset, held = routes["gate"]["groups"]
    assert values(unset, "ctx") == [None] and missing(unset, "ctx.length") == "ctx is None"
    assert values(held, "ctx.length") == [4]
    assert unset["returned"][0]["at"] == line_of(KEPT, "return FallbackReason.OUT_OF_CONTRACT")
    assert held["returned"][0]["at"] == line_of(KEPT, "return ctx.length")
    assert returned(held) == [("answered", None)]
    assert held["returned"][0]["inner"] == []


def test_a_name_assigned_again_is_not_read_for_the_condition_before(tmp_path):
    routes, _ = run(tmp_path, "model.run_moved(x, 4)")
    (group,) = routes["moved"]["groups"]
    reads = {(r["at"], r["source"]): r for r in group["reads"]}

    def read(line, source):
        return reads[line_of(KEPT, line), source]

    # the parameter before the function assigns it: what was passed
    assert read("if size > 4:", "size")["values"][0]["value"] == 4
    # after: what it holds as the function returns
    assert read("if size > 6 or total > 0:", "size")["values"][0]["value"] == 8
    before = read("if total > 100:", "total")
    assert before["values"] == [] and before["missing"].startswith("assigned again after this line")
    assert read("if size > 6 or total > 0:", "total")["values"][0]["value"] == 9


def test_served_is_only_a_call_that_launched_a_kernel(tmp_path):
    routes, _ = run(
        tmp_path,
        """
        class Block:
            def __init__(self, length):
                self.length = length
            def canonical(self, x):
                return types.SimpleNamespace(length=self.length)
        model.run_front(Block(None), x)
        model.run_front(Block(3), x)
        """,
    )
    declined, launched = routes["front"]["groups"]
    assert values(declined, "ctx.length") == [None] and values(launched, "ctx.length") == [3]
    assert returned(declined) == [("fallback", "OUT_OF_CONTRACT")] and returned(launched) == [
        ("served", None)
    ]
    assert launched["returned"][0]["at"] == line_of(KEPT, "return _KERNEL(x=x)")
    # an address is not a setting: it would also make a group of every call
    assert values(launched, "address") == [{"redacted": "address"}]
    assert missing(declined, "address") == "not assigned on the path this call took"


def test_a_kernel_launched_inside_the_engines_own_call_is_not_the_routes(tmp_path):
    routes, _ = run(
        tmp_path,
        """
        for kernel in (False, True):
            model.run_wrapped(types.SimpleNamespace(kernel=kernel), x)
        """,
    )
    native, own = routes["wrapped"]["groups"]
    assert returned(native) == [("native", None)]
    assert returned(own) == [("served", None)]


def test_a_selector_is_told_by_the_tensors_it_was_handed(tmp_path):
    routes, _ = run(
        tmp_path,
        """
        model.run_thing(x, x[:2], None, extra=x[:1])
        model.run_thing(x, x, 2.0)
        model.run_thing(x, x[0], None)
        """,
    )
    taken, scaled, flat = routes["_select_thing"]["groups"]
    assert [(a["name"], a["shape"]) for a in taken["args"]] == [
        ("lhs", [4, 8]),
        ("rhs", [2, 8]),
        ("extra", [1, 8]),
    ]
    assert values(taken, "factor") == [None] and values(scaled, "factor") == [2.0]
    assert returned(taken) == [("value", "2")] and returned(flat) == [("value", "null")]
    gave = {"at": line_of(SELECTOR, "return None"), "function": "_rows", "gave": "None"}
    assert flat["returned"][0]["inner"] == [gave]
    assert scaled["returned"][0]["at"] != flat["returned"][0]["at"]


def test_each_answer_says_the_line_it_left_from_and_what_the_helpers_gave(tmp_path):
    routes, _ = run(
        tmp_path,
        """
        model.run_block(Block(shared=1), x, 4)
        model.run_block(Block("sigmoid", experts=Experts("int4")), x, 4)
        """,
    )
    shared, scheme = routes["block"]["groups"]
    ((first,), (second,)) = (shared["returned"], scheme["returned"])
    assert first["at"] != second["at"] and first["inner"] == []
    helper = "aklr/plugins/sglang/blocks.py"
    assert second["inner"] == [{"at": f"{helper}:3", "function": "experts_fall_back", "gave": "True"}]


def test_two_activations_are_two_groups_with_their_own_answers(tmp_path):
    routes, _ = run(
        tmp_path,
        """
        for _ in range(3):
            model.run_block(Block("relu"), x, 4)
        model.run_block(Block("sigmoid", experts=Experts("int4")), x, 4)
        """,
    )
    relu, sigmoid = routes["block"]["groups"]
    assert values(relu, "self.norm.activation") == ["relu"] and values(sigmoid, "self.norm.activation") == [
        "sigmoid"
    ]
    assert relu["calls"] == {"window": 0, "capture": 0, "all": 3} and sigmoid["calls"]["all"] == 1
    assert returned(relu) == [("answered", None)]
    assert returned(sigmoid) == [("fallback", "OUT_OF_CONTRACT")]
    assert relu["caller"].startswith("sglang/srt/model.py:") and relu["caller"].endswith(" run_block")
    assert relu["args"] == [{"name": "x", "shape": [4, 8], "dtype": "float32"}]
    assert values(relu, "get_parallel().moe_ep_size") == [1]
    assert values(relu, "LIMIT") == [8]


def test_what_a_short_circuit_skipped_is_said_to_be_unseen(tmp_path):
    routes, _ = run(tmp_path, 'model.run_block(Block("relu", shared=1), x, 4)')
    (group,) = routes["block"]["groups"]
    assert returned(group) == [("fallback", "OUT_OF_CONTRACT")]
    helper = 'blocks.experts_fall_back(self.experts, ("fp8",))'
    assert values(group, helper) == [] and "not reached" in missing(group, helper)
    assert values(group, "get_lora()") == [] and "not reached" in missing(group, "get_lora()")


def test_a_helper_that_ran_gives_its_answer_and_its_own_reads(tmp_path):
    routes, _ = run(tmp_path, 'model.run_block(Block("sigmoid"), x, 4)')
    (group,) = routes["block"]["groups"]
    assert values(group, 'blocks.experts_fall_back(self.experts, ("fp8",))') == [False]
    assert values(group, "experts.scheme") == ["fp8"]
    (read,) = [r for r in group["reads"] if r["source"] == "experts.scheme"]
    assert read["at"] == "aklr/plugins/sglang/blocks.py:2" and read["expr"] == "self.experts.scheme"
    assert returned(group) == [("answered", None)]


def test_a_property_the_route_did_not_read_is_never_run(tmp_path):
    routes, out = run(
        tmp_path,
        """
        ran = []
        class Lazy:
            cheap = True
            own = 0
            @property
            def expensive(self):
                ran.append(1)
                raise RuntimeError("side effect")
        assert model.run_lazy(Lazy(), x) is x
        print(len(ran))
        """,
    )
    (group,) = routes["lazy"]["groups"]
    assert out.strip() == "0"
    assert missing(group, "self.expensive") == "property, not read by the probe"


def test_the_route_behaves_as_without_the_probe(tmp_path):
    _, out = run(
        tmp_path,
        """
        ran = []
        class Lazy:
            own = "own"
            cheap = False
            @property
            def expensive(self):
                ran.append(1)
                return False
        print(model.run_lazy(Lazy(), x), len(ran))
        try:
            model.run_block(Block(), x, 99)
        except ValueError as error:
            print("raised", error)
        print(model.run_block(Block(shared=1), x, 4).name)
        """,
    )
    assert out.split("\n")[:3] == ["own 1", "raised too many rows", "OUT_OF_CONTRACT"]


def test_a_raise_is_an_answer(tmp_path):
    routes, _ = run(
        tmp_path,
        """
        try:
            model.run_block(Block(), x, 99)
        except ValueError:
            pass
        model.run_block(Block(), x, 4)
        """,
    )
    groups = routes["block"]["groups"]
    assert [returned(g) for g in groups] == [[("raised", "ValueError")], [("answered", None)]]


def test_two_ranks_each_write_what_they_saw(tmp_path):
    body = """
    import os
    model.run_block(Block(shared=int(os.environ["RANK"])), x, 4)
    """
    seen = {}
    for rank in ("0", "1"):
        routes, _ = run(tmp_path, body, env={"RANK": rank}, out=f"rank{rank}")
        (group,) = routes["block"]["groups"]
        seen[routes[""]["rank"]] = (values(group, "self.shared"), returned(group))
    assert seen == {0: ([0], [("answered", None)]), 1: ([1], [("fallback", "OUT_OF_CONTRACT")])}


def test_a_route_around_the_engines_call_says_whether_it_ran_it(tmp_path):
    routes, _ = run(
        tmp_path,
        """
        class Holder:
            path = "/a/b/c"
        model.run_step(Holder(), x)
        model.run_step(Holder(), x[:2])
        """,
    )
    ran, served = routes["step"]["groups"]
    assert returned(ran) == [("native", None)] and returned(served) == [("answered", None)]
    assert values(ran, "self.path") == values(served, "self.path") == [{"redacted": "path"}]


def test_a_vllm_route_that_asks_for_the_original_is_not_called_served(tmp_path):
    routes, _ = run(
        tmp_path,
        """
        from aklr.plugins.vllm import hook, route as vllm_routes
        from aklr.core.runtime.builder.runnable import Runnable
        hook._SAVED[vllm_routes.linear] = lambda value: Runnable()(x=value)
        vllm_routes.linear(x, "native")
        vllm_routes.linear(x, "own")
        """,
    )
    native, served = routes["linear"]["groups"]
    # the kernel the saved callable launched is the engine's path, not the route's
    assert returned(native) == [("native", None)] and returned(served) == [("answered", None)]


def test_calls_under_the_profiler_and_in_a_capture_are_counted_apart(tmp_path):
    routes, _ = run(
        tmp_path,
        """
        model.run_block(Block(), x, 4)
        with torch.profiler.profile(with_stack=True):
            model.run_block(Block(), x, 4)
            model.run_block(Block(), x, 4)
        torch.cuda.is_initialized = lambda: True
        torch.cuda.is_current_stream_capturing = lambda: True
        model.run_block(Block(), x, 4)
        """,
    )
    (group,) = routes["block"]["groups"]
    assert group["calls"] == {"window": 2, "capture": 1, "all": 4}
    assert sum(group["returned"][0]["window_seconds"].values()) == 2
    (read,) = [r for r in group["reads"] if r["source"] == "self.shared"]
    assert read["values"] == [{"value": 0, "calls": group["calls"]}]


def test_a_window_that_is_only_timed_is_not_looked_at(tmp_path):
    routes, out = run(
        tmp_path,
        """
        import sys
        def events():
            return sys.monitoring.get_events(probe.tool)
        model.run_block(Block(), x, 4)
        with torch.profiler.profile():
            model.run_block(Block(shared=7), x, 4)
            model.run_block(Block(), x, 4)
            print(events())
        print(events() != 0)  # the warm-up allowance is not used up
        with torch.profiler.profile(with_stack=True):
            model.run_block(Block(), x, 4)
        with torch.profiler.profile():
            model.run_block(Block(), x, 4)
        model.run_block(Block(), x, 4)
        """,
    )
    assert out.split()[-2:] == ["0", "True"]
    (group,) = routes["block"]["groups"]  # the call only the timed window made (shared=7) is in no group
    assert group["calls"] == {"window": 1, "capture": 0, "all": 3}


def test_past_the_warm_up_the_events_are_off_until_a_stacked_window_or_a_capture(tmp_path):
    routes, out = run(
        tmp_path,
        """
        import sys, torch.cuda.graphs
        class CUDAGraph:
            def capture_begin(self):
                torch.cuda.is_initialized = lambda: True
                torch.cuda.is_current_stream_capturing = lambda: True
            def capture_end(self):
                torch.cuda.is_current_stream_capturing = lambda: False
        torch.cuda.graphs.CUDAGraph = CUDAGraph
        graph, probe.warm = CUDAGraph(), 2
        def on():
            return sys.monitoring.get_events(probe.tool) != 0
        for _ in range(5):
            model.run_block(Block(), x, 4)
        print(on())
        with torch.profiler.profile(with_stack=True):
            print(on())
            model.run_block(Block(), x, 4)
        print(on())
        model.run_block(Block(), x, 4)
        graph.capture_begin()
        print(on())
        model.run_block(Block(), x, 4)
        graph.capture_end()
        print(on())
        model.run_block(Block(), x, 4)
        with torch.profiler.profile():
            print(on())
        """,
    )
    assert out.split() == ["False", "True", "False", "True", "False", "False"]
    (group,) = routes["block"]["groups"]
    # two of the warm-up, one in the window, one in the capture
    assert group["calls"] == {"window": 1, "capture": 1, "all": 4}


def test_a_call_open_while_a_timed_window_starts_is_dropped(tmp_path):
    routes, _ = run(
        tmp_path,
        """
        import aklr.plugins.sglang.blocks as blocks
        profiler, original = torch.profiler.profile(), blocks.experts_fall_back

        def and_start_a_window(experts, formats):
            profiler.start()
            return original(experts, formats)

        blocks.experts_fall_back = and_start_a_window
        model.run_block(Block("sigmoid"), x, 4)
        profiler.stop()
        blocks.experts_fall_back = original
        model.run_block(Block(), x, 4)
        """,
    )
    (group,) = routes["block"]["groups"]
    assert values(group, "self.norm.activation") == ["relu"] and group["calls"]["all"] == 1


def test_the_caller_is_named_with_its_class(tmp_path):
    routes, _ = run(tmp_path, "model.Model().forward(Block(), x)")
    (group,) = routes["block"]["groups"]
    at, name = group["caller"].split(" ")
    assert name == "Model.forward" and at.startswith("sglang/srt/model.py:")


def test_past_the_limit_warm_up_groups_make_way_for_sampled_ones(tmp_path):
    routes, _ = run(
        tmp_path,
        """
        m.GROUPS = 4
        for n in range(6):
            model.run_block(Block(shared=n), x, 4)
        with torch.profiler.profile(with_stack=True):
            model.run_block(Block(shared=100), x, 4)
        """,
    )
    route = routes["block"]
    assert [values(g, "self.shared")[0] for g in route["groups"]] == [1, 2, 3, 100]
    assert route["truncated"] == {"window": 0, "capture": 0, "all": 3}


def test_a_sampled_call_with_no_group_to_drop_is_counted_in_its_window(tmp_path):
    routes, _ = run(
        tmp_path,
        """
        m.GROUPS = 2
        with torch.profiler.profile(with_stack=True):
            for n in range(3):
                model.run_block(Block(shared=n), x, 4)
        """,
    )
    assert routes["block"]["truncated"] == {"window": 1, "capture": 0, "all": 1}


def test_a_window_is_seen_from_another_thread_than_the_profilers(tmp_path):
    routes, _ = run(
        tmp_path,
        """
        import threading
        def ask():
            worker = threading.Thread(target=model.run_block, args=(Block(), x, 4))
            worker.start(), worker.join()
        ask()
        with torch.profiler.profile(with_stack=True):
            ask()
        ask()
        """,
    )
    (group,) = routes["block"]["groups"]
    assert group["calls"] == {"window": 1, "capture": 0, "all": 3}


def test_nothing_is_written_where_no_route_is_asked(tmp_path):
    routes, _ = run(tmp_path, "from sglang.srt import state; state.get_parallel()")
    assert set(routes) == {""} and not (tmp_path / "out").exists()


def test_a_server_gets_the_probe_from_sitecustomize(tmp_path):
    tree = tmp_path / "tree"
    for name, text in FILES.items():
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text(textwrap.dedent(text).lstrip("\n"))
    script = tmp_path / "main.py"
    script.write_text(
        "import types\nfrom sglang.srt import model\n"
        "block = types.SimpleNamespace(shared=1, norm=None, experts=None)\nmodel.run_block(block, 0, 4)\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(PROBE), str(tree)])}
    for out, extra in (("on", {"PS_ROUTE_ATTRS_DIR": str(tmp_path / "on")}), ("off", {})):
        done = subprocess.run(
            [sys.executable, "-B", str(script)],
            env={**env, **extra},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert done.returncode == 0 and "Exception" not in done.stderr and "not started" not in done.stderr, (
            done.stderr
        )
        written = list((tmp_path / out).glob("route_attrs.*.json"))
        assert len(written) == (1 if extra else 0)
