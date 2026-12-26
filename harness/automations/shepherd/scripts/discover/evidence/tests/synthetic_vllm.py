"""A small synthetic vLLM sample of the two-window eager capture, for the tests and for trying the packer without a
GPU.

    python3 -B synthetic_vllm.py <out> [--tree <AKLR checkout>]
    python3 -B ../pack.py <out>/capture <tree> <out>/capture/sources/vllm <out>/capture/sources/aiter <pack> --evidence-only

The kernels, shapes and timings are invented; it is no profiler output, and a real two-window capture can differ in ways
this cannot show. The Python frames name real functions at the lines where they are defined: AKLR's in the given
checkout, vLLM's and AITER's in the small stand-in packages written beside the sample.

One step launches a native kernel, a kernel of a call AKLR's route was asked about and handed back to vLLM (through the
hook wrapper that lives under aklr/core/runtime/), a native attention kernel and one runtime copy, which has no grid.
"""

import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic import TREE, commit_of, def_line, write_package  # noqa: E402

WORKLOAD = "minimaxm3-fp8/mi355x/vllm/8k1k"
RANKS = 4
DECODE_STEPS, PREFILL_REQUESTS = 16, 6
HOST = 111
SITE = "/usr/local/lib/python3.12/dist-packages"
AKLR = "/opt/aklr"


# The stand-ins: just enough of each module for its frames to have somewhere to point at.
VLLM = {
    "vllm/__init__.py": '"""A stand-in for vLLM in a synthetic sample."""\n',
    "vllm/v1/worker/gpu_worker.py": """\
class Worker:
    def execute_model(self, scheduler_output):
        return self.model(scheduler_output)
""",
    "vllm/model_executor/layers/utils.py": """\
def rocm_unquantized_gemm_impl(x, weight, bias=None):
    return wvSplitKrc(x, weight, cu_count(), bias)
""",
    "vllm/_custom_ops.py": """\
def wvSplitKrc(a, b, cu_count, bias=None):
    return torch.ops._ROCM_C.wvSplitKrc(a, b, cu_count, bias)
""",
}
AITER = {
    "aiter/__init__.py": '"""A stand-in for AITER in a synthetic sample."""\n',
    "aiter/plugin.py": '"""AITER\'s plugin interface; the readers only look whether it is there."""\n',
    "aiter/ops/shuffle.py": """\
def shuffle_weight(weight, layout):
    return weight
""",
}
AITER_COMMIT = "0" * 40


def frames_of(tree, vllm, aiter):
    """The stacks of the three launch kinds, each [(path, line, function)] outermost first."""

    def frame(base, root, rel, name):
        return f"{base}/{rel}", def_line(root, rel, name), name

    step = frame(SITE, vllm, "vllm/v1/worker/gpu_worker.py", "execute_model")
    gemm = frame(SITE, vllm, "vllm/model_executor/layers/utils.py", "rocm_unquantized_gemm_impl")
    wrapper = frame(AKLR, tree, "aklr/core/runtime/_vllm_hook_registry.py", "wrapped")
    around = frame(AKLR, tree, "aklr/plugins/vllm/hook.py", "around")
    route = frame(AKLR, tree, "aklr/plugins/vllm/layers/utils/api.py", "_wv_split_krc")
    original = frame(SITE, vllm, "vllm/_custom_ops.py", "wvSplitKrc")
    library = frame(SITE, aiter, "aiter/ops/shuffle.py", "shuffle_weight")
    return {
        "native": [step],
        "handed_back": [step, gemm, wrapper, around],
        "route": route,
        "original": original,
        "attention": [step, library],
    }


# (name, grid, block, us, stack kind, argument shapes)
KERNELS = (
    ("native_norm_kernel", [4096, 48, 1], [64, 1, 1], 3000.0, "native", [[48, 4096], [4096]]),
    ("skinny_gemm_kernel", [256, 48, 1], [256, 1, 1], 2000.0, "handed_back", [[48, 4096], [4096, 4096]]),
    ("attention_kernel", [512, 48, 1], [128, 1, 1], 5000.0, "attention", [[48, 12, 128], [48, 12, 128]]),
    ("__amd_rocclr_copyBuffer", None, None, 8.0, "native", None),
)


class Events:
    def __init__(self, frames, stacked):
        self.events, self.frames, self.stacked = [], frames, stacked
        self.correlation = self.python = 0

    def span(self, category, name, ts, dur, **args):
        self.events.append(
            {
                "ph": "X",
                "cat": category,
                "name": name,
                "pid": HOST,
                "tid": HOST,
                "ts": ts,
                "dur": dur,
                "args": args,
            }
        )

    def frame(self, at, ts, dur):
        self.python += 1
        path, line, name = at
        self.span("python_function", f"{path}({line}): {name}", ts, dur, **{"Python id": self.python})

    def launch(self, kernel, at):
        name, grid, block, dur, kind, shapes = kernel
        self.correlation += 1
        ids = {"correlation": self.correlation, "External id": self.correlation}
        if self.stacked:
            for depth, outer in enumerate(self.frames[kind]):
                self.frame(outer, at - 60 + 2 * depth, 120 - 4 * depth)
            if kind == "handed_back":  # the route answers that it declines, then the hook calls vLLM's own
                self.frame(self.frames["route"], at - 40, 15)
                self.frame(self.frames["original"], at - 20, 60)
            if shapes:
                self.span(
                    "cpu_op",
                    "vllm::op",
                    at - 5,
                    20,
                    **{
                        "External id": ids["External id"],
                        "Input Dims": shapes,
                        "Input type": ["float"] * len(shapes),
                    },
                )
        self.span("cuda_runtime", "hipLaunchKernel", at, 4, **ids)
        sizes = {"grid": grid, "block": block} if grid else {}
        self.events.append(
            {
                "ph": "X",
                "cat": "kernel",
                "name": name,
                "pid": 0,
                "tid": 7,
                "ts": at + 30,
                "dur": dur,
                "args": {"stream": 7, **ids, **sizes},
            }
        )


def window(frames, stacked, phase, rank):
    out = Events(frames, stacked)
    if phase == "decode":
        count, label, apart = DECODE_STEPS, "execute_context_0(0)_generation_48(48)", 20000.0
    else:  # one request at a time on an idle server: a wait lies between two steps
        count, label, apart = PREFILL_REQUESTS, "execute_context_1(8192)_generation_0(0)", 90000.0
    for step in range(count):
        start = 1_000_000.0 + step * apart
        out.span("user_annotation", label, start, 18000.0)
        for n, kernel in enumerate(KERNELS):
            out.launch(kernel, start + 500.0 + 5000.0 * n)
    return {
        "traceEvents": sorted(out.events, key=lambda e: e["ts"]),
        "with_stack": stacked,
        "record_shapes": stacked,
        "distributedInfo": {"rank": rank, "world_size": RANKS},
        "baseTimeNanoseconds": 0,
    }


def write(out, tree=TREE, change=None):
    """The sample under ``out``: capture/, which the packer reads. ``change(manifest, traces)`` edits it before it is
    written; traces: {(window name, rank): trace document}. Returns capture/."""
    root, tree = Path(out).resolve() / "capture", Path(tree).resolve()
    vllm, aiter = root / "sources" / "vllm", root / "sources" / "aiter"
    write_package(vllm, VLLM)
    write_package(aiter, AITER)
    commit = commit_of(tree)
    frames = frames_of(tree, vllm, aiter)
    manifest = {
        "workload": WORKLOAD,
        "requests_in_flight": 48,
        "graph_mode": "eager",
        "switches": {"AKLR_DISABLE": "0", "AKLR_VLLM_PLUGIN": "1", "AKLR_AITER_PLUGIN": "1"},
        "profiler": {"decode_steps_per_window": DECODE_STEPS},
        "prefill": {"prompt_tokens": 8192, "output_tokens": 1, "count": PREFILL_REQUESTS},
        "windows": [],
    }
    traces = {}
    for phase in ("prefill", "decode"):
        for kind in ("timed", "stacks"):
            name = f"{phase}-{kind}"
            load = {"requests_one_at_a_time": PREFILL_REQUESTS} if phase == "prefill" else {"concurrency": 48}
            manifest["windows"].append(
                {
                    "window": name,
                    "phase": phase,
                    "kind": kind,
                    "used": True,
                    "load": load,
                    "server_processes": [{"pid": 4242, "started_epoch": 1798255442.5}],
                    "traces": [],
                }
            )
            for rank in range(RANKS):
                traces[name, rank] = window(frames, kind == "stacks", phase, rank)
    if change:
        change(manifest, traces)
    (root / "traces").mkdir(parents=True, exist_ok=True)
    for one in manifest["windows"]:
        for (name, rank), document in sorted(traces.items()):
            if name != one["window"]:
                continue
            file = f"traces/{name}_rank{rank}.1.pt.trace.json.gz"
            events = document["traceEvents"]
            (root / file).write_bytes(gzip.compress(json.dumps(document).encode(), mtime=0))
            one["traces"].append(
                {
                    "file": file,
                    "bytes": (root / file).stat().st_size,
                    "kernels": sum(e["cat"] == "kernel" for e in events),
                    "steps": [
                        {"name": e["name"], "pid": e["pid"], "ts": e["ts"]}
                        for e in events
                        if e["cat"] == "user_annotation"
                    ],
                }
            )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (root / "measured.json").write_text(
        json.dumps({"baseline": {"p90_ttft_ms": 3000.0, "p90_tpot_ms": 20.0}})
    )
    record = [
        {
            "model_process": True,
            "pid": 4242 + rank,
            "rank": rank,
            "env": manifest["switches"],
            "imports": {
                "vllm": {"file": f"{SITE}/vllm/__init__.py", "version": "0.35.0", "commit": None},
                "amd-aiter": {
                    "file": f"{SITE}/aiter/__init__.py",
                    "version": "0.1.30",
                    "commit": AITER_COMMIT,
                },
                "aklr": {"file": f"{AKLR}/aklr/__init__.py", "version": "0.1", "commit": commit},
            },
            "plugin": {"registered": True},
            "aiter": {"interface": True, "enabled": ["aklr"]},
        }
        for rank in range(RANKS)
    ]
    (root / "server" / "preflight").mkdir(parents=True)
    (root / "server" / "preflight" / "runtime_check.json").write_text(json.dumps({"processes": record}))
    (root / "server" / "server.log").write_text("a synthetic sample: no server ran\n")
    (root / "sources.json").write_text(
        json.dumps(
            {
                "tree": {"path": str(tree), "commit": commit_of(tree)},
                "vllm": "sources/vllm",
                "aiter": "sources/aiter",
            },
            indent=1,
        )
    )
    return root


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--tree", type=Path, default=TREE, help="the AKLR checkout the frames are taken from")
    args = ap.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        ap.error(f"{args.out} is not empty")
    print(write(args.out, args.tree))


if __name__ == "__main__":
    main()
