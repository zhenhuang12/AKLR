"""Write a small synthetic SGLang decode sample, for the tests and for trying the packer without a GPU.
With --prefill it holds a prefill window beside the decode one.

    python3 -B synthetic.py <out> [--tree <AKLR checkout>] [--prefill]
    bash ../pack.sh <out>/capture <pack dir> --tree <AKLR checkout> (--campaign <dir> | --evidence-only)

The kernels, shapes and timings are invented; it is no profiler output. The Python frames name real functions at the
lines where they are defined: AKLR's in the given checkout, SGLang's and AITER's in the small stand-in packages written
beside the sample. So the checks of the frames against the sources run for real.
"""

import argparse
import ast
import functools
import gzip
import json
import subprocess
from pathlib import Path

WORKLOAD = "glm52-fp8/mi355x/sglang/8k1k"
RANKS = 8
BATCH = 48
STEPS = 16
LAYERS = 2
# the prefill window: fewer and longer steps, run without a graph
PREFILL_STEPS, PREFILL_TOKENS, PREFILL_SLOWER = 4, 4096, 4.0
HOST = 1000
SITE = "/usr/local/lib/python3.12/dist-packages"
AKLR = "/opt/aklr"
TREE = Path(__file__).resolve().parents[7]

# The stand-ins: just enough of each module for its frames to have somewhere to point at.
SGLANG = {
    "sglang/__init__.py": '"""A stand-in for SGLang in a synthetic sample."""\n',
    "sglang/srt/model_executor/model_runner.py": """\
class ModelRunner:
    def forward_decode(self, batch):
        return self.graphs.replay(batch)
""",
    "sglang/srt/model_executor/cuda_graph_runner.py": """\
class DecodeCudaGraphRunner:
    def replay(self, batch):
        return self.graphs[batch.size].replay()

    def capture_one_batch_size(self, batch_size):
        return self.model.forward(self.dummy_input(batch_size))
""",
    "sglang/srt/models/demo_moe.py": """\
class DemoForCausalLM:
    def forward(self, input_ids):
        hidden = self.embed(input_ids)
        for layer in self.layers:
            hidden = layer.forward(hidden)
        return self.logits_processor.forward(self.norm.forward(hidden))


class DemoDecoderLayer:
    def forward(self, hidden):
        hidden = self.norm.forward(hidden)
        experts = select_experts(hidden, self.gate(hidden), self.topk_config)
        out = self.experts.forward(hidden, experts)
        return tensor_model_parallel_all_reduce(out)
""",
    "sglang/srt/layers/layernorm.py": """\
from aiter.ops import rmsnorm


class RMSNorm:
    def forward(self, x):
        return rmsnorm.rms_norm(x, self.weight, self.eps)
""",
    "sglang/srt/layers/moe/topk.py": """\
from aiter.ops import topk as aiter_topk

_use_aiter = True
_is_hip = True


def select_experts(hidden_states, router_logits, topk_config, **kwargs):
    return _topk_softmax(router_logits, topk_config)


def _topk_softmax(router_logits, topk_config):
    return aiter_topk.softmax_topk(router_logits, topk_config.top_k)


def has_per_rank_fused_shared_slots(n_shared):
    return False


def is_expert_remapping_enabled():
    return False
""",
    "sglang/srt/layers/moe/experts.py": """\
from aiter.ops import moe


class ExpertRunner:
    def forward(self, hidden, experts):
        order = hidden[experts.order]
        return moe.fused_experts(order, self.w13, self.w2)
""",
    "sglang/srt/layers/logits_processor.py": """\
class LogitsProcessor:
    def forward(self, hidden):
        return hidden @ self.lm_head
""",
    "sglang/srt/distributed/tensor_model_parallel.py": """\
def tensor_model_parallel_all_reduce(x):
    torch.distributed.all_reduce(x)
    return x
""",
    "sglang/srt/plugins/hook_registry.py": """\
class HookRegistry:
    hooks = {}


def wrap_around(original, hook):
    def wrapper(*args, **kwargs):
        return hook(original, *args, **kwargs)

    return wrapper
""",
}
# what the prefill window's frames need beside the files above
EXTEND = {
    "sglang/srt/model_executor/model_runner.py": SGLANG["sglang/srt/model_executor/model_runner.py"]
    + """
    def forward_extend(self, batch):
        return self.model.forward(batch.input_ids)
"""
}
AITER = {
    "aiter/__init__.py": '"""A stand-in for AITER in a synthetic sample."""\n',
    "aiter/plugin.py": '"""AITER\'s plugin interface; the readers only look whether it is there."""\n',
    "aiter/ops/rmsnorm.py": """\
def rms_norm(x, weight, eps):
    return _kernel("rms_norm_kernel")(x, weight, eps)
""",
    "aiter/ops/topk.py": """\
def softmax_topk(logits, k):
    return _kernel("softmax_topk_kernel")(logits, k)
""",
    "aiter/ops/moe.py": """\
def fused_experts(x, w13, w2):
    return _kernel("fused_experts_kernel")(x, w13, w2)
""",
}


def write_package(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    for folder in {p.parent for p in root.rglob("*.py")}:
        while folder != root:
            (folder / "__init__.py").touch()
            folder = folder.parent


def def_line(root, rel, name, inside=None):
    """The line a frame of ``name`` is recorded at: that of its first decorator, or of its def."""
    tree = ast.parse((Path(root) / rel).read_text())
    if inside:
        tree = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == inside)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return min([node.lineno, *(d.lineno for d in node.decorator_list)])
    raise LookupError(f"{rel} defines no {name}")


class Calls:
    """The call trees of one step: ("frame", (path, line, function), children),
    ("op", name, [(shape, dtype)], children) and ("launch", kernel, grid, block, us)."""

    def __init__(self, tree, sglang, aiter, rows=BATCH):
        self.tree, self.sglang, self.aiter, self.rows = tree, sglang, aiter, rows

    def framework(self, rel, name, *children):
        return ("frame", (f"{SITE}/{rel}", def_line(self.sglang, rel, name), name), children)

    def library(self, rel, name, *children):
        return ("frame", (f"{SITE}/{rel}", def_line(self.aiter, rel, name), name), children)

    def aklr(self, rel, name, *children, inside=None):
        return ("frame", (f"{AKLR}/{rel}", def_line(self.tree, rel, name, inside), name), children)

    def norm(self):
        return self.framework(
            "sglang/srt/layers/layernorm.py",
            "forward",
            self.library(
                "aiter/ops/rmsnorm.py",
                "rms_norm",
                (
                    "op",
                    "aiter::rms_norm",
                    [([self.rows, 6144], "c10::BFloat16"), ([6144], "c10::BFloat16")],
                    [("launch", "aiter::rms_norm_kernel", [self.rows * 64, 1, 1], [64, 1, 1], 320.0)],
                ),
            ),
        )

    def router(self):
        """SGLang's select_experts behind AKLR's hook: the route is asked, hands the call back, SGLang's own runs."""
        topk, hook = "sglang/srt/layers/moe/topk.py", "aklr/plugins/sglang/hook.py"
        route = "aklr/plugins/sglang/layers/moe_topk/api.py"
        original = self.framework(
            topk,
            "select_experts",
            self.framework(
                topk,
                "_topk_softmax",
                self.library(
                    "aiter/ops/topk.py",
                    "softmax_topk",
                    (
                        "op",
                        "aiter::softmax_topk",
                        [([self.rows, 256], "float"), ([], "Scalar")],
                        [
                            (
                                "launch",
                                "aiter::softmax_topk_kernel",
                                [self.rows * 256, 1, 1],
                                [256, 1, 1],
                                610.0,
                            )
                        ],
                    ),
                ),
            ),
        )
        asked = self.aklr(route, "_select_experts", self.aklr(route, "_falls_back"))
        return self.framework(
            "sglang/srt/plugins/hook_registry.py",
            "wrapper",
            self.aklr(hook, "around", self.aklr(hook, "serve", asked, original), inside="_around"),
        )

    def experts(self):
        return self.framework(
            "sglang/srt/layers/moe/experts.py",
            "forward",
            (
                "op",
                "aten::index",
                [([self.rows * 8, 6144], "c10::BFloat16"), ([self.rows * 8], "long int")],
                [
                    (
                        "launch",
                        "at::native::index_elementwise_kernel",
                        [self.rows * 8 * 64, 1, 1],
                        [256, 1, 1],
                        240.0,
                    )
                ],
            ),
            self.library(
                "aiter/ops/moe.py",
                "fused_experts",
                (
                    "op",
                    "aiter::fused_experts",
                    [
                        ([self.rows * 8, 6144], "c10::BFloat16"),
                        ([256, 4096, 6144], "c10::BFloat16"),
                        ([256, 6144, 2048], "c10::BFloat16"),
                    ],
                    [
                        (
                            "launch",
                            "aiter::fused_experts_kernel",
                            [6144, self.rows * 8, 1],
                            [256, 1, 1],
                            1750.0,
                        )
                    ],
                ),
            ),
        )

    def all_reduce(self):
        return self.framework(
            "sglang/srt/distributed/tensor_model_parallel.py",
            "tensor_model_parallel_all_reduce",
            (
                "op",
                "nccl:all_reduce",
                [([self.rows, 6144], "c10::BFloat16")],
                [("launch", "ncclDevKernel_Generic_0", [1024, 1, 1], [64, 1, 1], 880.0)],
            ),
        )

    def model(self):
        layer = self.framework(
            "sglang/srt/models/demo_moe.py",
            "forward",
            self.norm(),
            self.router(),
            self.experts(),
            self.all_reduce(),
        )
        head = self.framework(
            "sglang/srt/layers/logits_processor.py",
            "forward",
            (
                "op",
                "aten::mm",
                [([self.rows, 6144], "c10::BFloat16"), ([6144, 151552], "c10::BFloat16")],
                [("launch", "Cijk_Ailk_Bljk_BB_synthetic", [37888, self.rows, 1], [256, 1, 1], 2900.0)],
            ),
        )
        # DemoForCausalLM.forward is the first function called "forward" in the stand-in's file
        model = "sglang/srt/models/demo_moe.py"
        return (
            "frame",
            (f"{SITE}/{model}", def_line(self.sglang, model, "forward"), "forward"),
            [layer] * LAYERS + [self.norm(), head],
        )


class Events:
    """The events of one trace, in the form of torch's profiler."""

    def __init__(self):
        self.events = []
        self.correlation = self.python = 0

    def span(self, category, name, ts, dur, **args):
        event = {"ph": "X", "cat": category, "name": name, "pid": HOST, "tid": HOST, "ts": ts, "dur": dur}
        self.events.append(event | {"args": args})
        return event

    def runtime(self, name, ts, **args):
        self.correlation += 1
        args = {"correlation": self.correlation, "External id": self.correlation} | args
        self.span("cuda_runtime", name, ts, 4.0, **args)
        return self.correlation

    def kernel(self, name, ts, us, correlation, grid=None, block=None):
        sizes = {"grid": grid, "block": block} if grid else {}
        args = {"correlation": correlation, "External id": correlation, "stream": 7} | sizes
        event = {"ph": "X", "cat": "kernel", "name": name, "pid": 0, "tid": 7, "ts": ts, "dur": us}
        self.events.append(event | {"args": args})

    def walk(self, node, ts, on_launch):
        """Lay ``node`` out from ``ts``; its end."""
        if node[0] == "launch":
            on_launch(node, ts)
            return ts + 8.0
        at = ts + 1.0
        for child in node[-1]:
            at = self.walk(child, at, on_launch) + 1.0
        if node[0] == "frame":
            path, line, function = node[1]
            self.python += 1
            self.span(
                "python_function", f"{path}({line}): {function}", ts, at - ts, **{"Python id": self.python}
            )
        else:
            shapes = node[2]
            self.span(
                "cpu_op",
                node[1],
                ts,
                at - ts,
                **{
                    "External id": 100000 + len(self.events),
                    "Input Dims": [s for s, _ in shapes],
                    "Input type": [t for _, t in shapes],
                },
            )
        return at

    def document(self, **meta):
        return {
            "traceEvents": sorted(self.events, key=lambda e: (e["ts"], -e["dur"])),
            "baseTimeNanoseconds": 0,
            **meta,
        }


def graph_capture(calls):
    """The graph's launches as the runner records them: stacks and shapes, and no kernel runs."""
    out, launches = Events(), []

    def launch(node, ts):
        _, kernel, grid, block, us = node
        out.runtime("hipModuleLaunchKernel", ts, kernel=kernel, grid=grid, block=block)
        launches.append((kernel, grid, block, us))

    capture = calls.framework(
        "sglang/srt/model_executor/cuda_graph_runner.py", "capture_one_batch_size", calls.model()
    )
    out.walk(capture, 1000.0, launch)
    return out.document(with_stack=True, record_shapes=True), launches


def timed_trace(calls, launches, rank):
    """One rank's steps: the runner copies the step's input, then replays the graph, whose kernels run."""
    out = Events()
    runner = "sglang/srt/model_executor/cuda_graph_runner.py"
    model_runner = "sglang/srt/model_executor/model_runner.py"
    feed = (
        "op",
        "aten::copy_",
        [([BATCH], "long int"), ([BATCH], "long int")],
        [("launch", "__amd_rocclr_copyBuffer", None, None, 9.0)],
    )
    replay = calls.framework(runner, "replay", ("launch", None, None, None, 0.0))  # the graph as a whole
    step_call = calls.framework(model_runner, "forward_decode", feed, replay)

    def launched(step, node, ts):
        _, kernel, _, _, us = node
        if kernel:
            out.kernel(kernel, ts + 20.0, us, out.runtime("hipMemcpyAsync", ts))
            return
        correlation, at = out.runtime("hipGraphLaunch", ts), ts + 300.0
        for i, (name, grid, block, base) in enumerate(launches):
            took = round(base * (1.0 + 0.01 * ((rank + step + i) % 3)), 1)
            out.kernel(name, at, took, correlation, grid, block)
            at += took + 6.0

    for step in range(STEPS):
        start = 1_000_000.0 + step * 12_500.0
        out.span(
            "user_annotation", f"step[DECODE bs={BATCH} toks={BATCH} forward_id={step}]", start, 11_800.0
        )
        out.walk(step_call, start + 5.0, functools.partial(launched, step))
    return out.document(
        with_stack=True, record_shapes=True, distributedInfo={"rank": rank, "world_size": RANKS}
    )


def prefill_trace(calls, rank):
    """One rank's prefill steps: the whole model runs eagerly, every kernel launched by itself."""
    out = Events()
    feed = (
        "op",
        "aten::copy_",
        [([calls.rows], "long int"), ([calls.rows], "long int")],
        [("launch", "__amd_rocclr_copyBuffer", None, None, 9.0)],
    )
    model_runner = "sglang/srt/model_executor/model_runner.py"
    step_call = calls.framework(model_runner, "forward_extend", feed, calls.model())
    free = [0.0]  # when the card is free again

    def launched(step, node, ts):
        _, kernel, grid, block, us = node
        name = "hipModuleLaunchKernel" if grid else "hipMemcpyAsync"
        took = round(us * PREFILL_SLOWER * (1.0 + 0.01 * ((rank + step) % 3)), 1)
        at = max(free[0], ts + 20.0)
        out.kernel(kernel, at, took, out.runtime(name, ts), grid, block)
        free[0] = at + took + 6.0

    for step in range(PREFILL_STEPS):
        start = 500_000.0 + step * 60_000.0
        out.span(
            "user_annotation",
            f"step[EXTEND bs=1 toks={calls.rows} forward_id={step}]",
            start,
            55_000.0,
        )
        out.walk(step_call, start + 5.0, functools.partial(launched, step))
    return out.document(
        with_stack=True, record_shapes=True, distributedInfo={"rank": rank, "world_size": RANKS}
    )


def dump(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(document).encode(), mtime=0))
    return path.stat().st_size


def commit_of(tree):
    done = subprocess.run(
        ["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return done.stdout.strip() if done.returncode == 0 else None


def write(out, tree=TREE, prefill=False):
    """The sample under ``out``: capture/ (what the packer reads) and step_time.json beside it. Returns capture/.
    ``prefill``: with a prefill window beside the decode one."""
    out, tree = Path(out).resolve(), Path(tree).resolve()
    root = out / "capture"
    sglang, aiter = root / "sources" / "sglang", root / "sources" / "aiter"
    write_package(sglang, SGLANG | (EXTEND if prefill else {}))
    write_package(aiter, AITER)
    calls = Calls(tree, sglang, aiter)

    captured, launches = graph_capture(calls)
    graph_file = f"graph_capture_profile/DecodeCudaGraphRunner_bs_{BATCH}_rank0.pt.trace.json.gz"
    manifest = {
        "workload": WORKLOAD,
        "requests_in_flight": BATCH,
        "switches": {"AKLR_DISABLE": "0", "AKLR_SGLANG_PLUGIN": "1", "AKLR_AITER_PLUGIN": "1"},
        "windows": [{"phase": "decode", "steps": STEPS}],
        "traces": [],
        "graph_captures": [{"file": graph_file, "bytes": dump(root / graph_file, captured)}],
    }
    for rank in range(RANKS):
        document = timed_trace(calls, launches, rank)
        file = f"traces/decode_rank{rank}.pt.trace.json.gz"
        manifest["traces"].append(
            {
                "phase": "decode",
                "rank": rank,
                "file": file,
                "bytes": dump(root / file, document),
                "kernels": sum(e["cat"] == "kernel" for e in document["traceEvents"]),
                "steps": {"DECODE": STEPS},
            }
        )
    if prefill:
        extend = Calls(tree, sglang, aiter, PREFILL_TOKENS)
        manifest["windows"].insert(0, {"phase": "prefill", "steps": PREFILL_STEPS})
        for rank in range(RANKS):
            document = prefill_trace(extend, rank)
            file = f"traces/prefill_rank{rank}.pt.trace.json.gz"
            manifest["traces"].append(
                {
                    "phase": "prefill",
                    "rank": rank,
                    "file": file,
                    "bytes": dump(root / file, document),
                    "kernels": sum(e["cat"] == "kernel" for e in document["traceEvents"]),
                    "steps": {"EXTEND": PREFILL_STEPS},
                }
            )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (root / "measured.json").write_text(json.dumps({"baseline": {"p90_ttft_ms": 900.0, "p90_tpot_ms": 13.0}}))
    (root / "sources.json").write_text(
        json.dumps(
            {
                "tree": {"path": str(tree), "commit": commit_of(tree)},
                "sglang": "sources/sglang",
                "aiter": "sources/aiter",
            },
            indent=1,
        )
    )
    commit = commit_of(tree)
    record = [
        {
            "model_process": True,
            "pid": 4000 + rank,
            "rank": rank,
            "env": manifest["switches"],
            "imports": {
                "sglang": {"file": f"{SITE}/sglang/__init__.py", "version": "1.0.0", "commit": None},
                "amd-aiter": {"file": f"{SITE}/aiter/__init__.py", "version": "0.0.0", "commit": None},
                "aklr": {"file": f"{AKLR}/aklr/__init__.py", "version": "0.0.0", "commit": commit},
            },
            "plugin": {"registered": True},
            "aiter": {"interface": True, "enabled": ["aklr"]},
        }
        for rank in range(RANKS)
    ]
    (root / "server" / "preflight").mkdir(parents=True, exist_ok=True)
    (root / "server" / "preflight" / "runtime_check.json").write_text(json.dumps({"processes": record}))
    (root / "server" / "server.log").write_text("a synthetic sample: no server ran\n")
    step = {"usable": True, "share_denominator_ms": 12.5} | (
        {"prefill_denominator_ms": 50.0} if prefill else {}
    )
    (out / "step_time.json").write_text(json.dumps(step))
    return root


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tree", type=Path, default=TREE, help="the AKLR checkout the frames are taken from")
    ap.add_argument("--prefill", action="store_true", help="a prefill window beside the decode one")
    args = ap.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        ap.error(f"{args.out} is not empty")
    print(write(args.out, args.tree, args.prefill))


if __name__ == "__main__":
    main()
