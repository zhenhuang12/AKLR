USAGE = """The standalone timing of a kernel's captured case.

Usage: reproduce_kernel.py --reduction reduction.json --kernel NAME --output standalone.json
           [--exec 'docker exec SERVER'] [--python python3] [--trace NAME] [--phase PHASE] [--case INDEX]
           [--body FILE] [--calls 200] [--repeats 7]

Takes one case of one kernel from a reduction (reduce_trace.py: the op that launched it, its input shapes and
dtypes), runs that op alone where the server runs, and times it twice: by the clock with nothing attached, and
under the torch profiler that made the server's trace. verify_hotspot.py --reproducer compares the result with
the kernel's in-situ time per call. This is the one script that puts work on a GPU: run it on an idle device (the
server's own once its load has stopped, or another one through --exec), never beside a measured run.

--exec is a command that runs its arguments where the server's Python and libraries are, as describe_server.py
takes it: `docker exec SERVER`, or `docker run --rm -e HIP_VISIBLE_DEVICES=N IMAGE` for a free device; with
none the program runs here. The program is sent as an argument; nothing is written where it runs.

The case   the kernel named by --kernel (a substring of exactly one kernel of the trace, or its row in the
           trace's kernel table counted from 1), in --phase or the phase
           that holds most of its time, and of its cases the one with the most calls, or --case by position.
The call   an `aten::` op is called through torch.ops.aten with random tensors of the captured shapes and
           dtypes (integer tensors are zeros); arguments from the first that is not a tensor on take the op's
           defaults. Any other op (a library's own entry point), or one whose result depends on its values,
           takes --body: Python that defines `call()` and may use `torch` and `device`. So does a kernel
           the trace records no op for (a library that launches its kernels itself): the body is its case.
The clock  a kernel the server replays from a graph is captured into a graph of --calls calls and replayed, so
           that no launch is in the time; one the server launches directly is called --calls times and
           synchronized once. standalone_us is the median over --repeats of the time per call; `spread` its
           least and most. When the op launches several kernels per call, `share_of_call` is this kernel's part
           of their device time under the profiler and standalone_us is scaled by it.
The trace  the same calls five times more under torch.profiler with CPU and device activities: `profiled` lists
           the kernels they launched with the events recorded and the median microseconds of one (the tracer
           drops and slows the first events after it starts). profiled_us is this kernel's; when the
           op launched no kernel of that name the case is not the server's, and the script says which it did.
           profiled_us less standalone_us is what the profiler adds to the reading of one call of this
           kernel; profiled_clock_us is the clock again while the profiler is attached: what the call then
           takes, which tells a longer reading from a slower kernel.
"""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

PROBE = r"""
import gzip, json, os, statistics, sys, tempfile, time
import torch
ask = json.loads(sys.argv[1])
TYPES = {"c10::BFloat16": torch.bfloat16, "c10::Half": torch.float16, "float": torch.float32,
         "double": torch.float64, "long int": torch.int64, "long": torch.int64, "int": torch.int32,
         "short": torch.int16, "signed char": torch.int8, "unsigned char": torch.uint8, "bool": torch.bool}
device, note = torch.device("cuda"), None
if ask["body"]:
    scope = {"torch": torch, "device": device}
    exec(ask["body"], scope)
    call = scope["call"]
else:
    tensors = []
    for shape, kind in zip(ask["shapes"], ask["dtypes"]):
        if kind not in TYPES:  # a scalar or an absent argument: the op's own default from here on
            break
        dtype = TYPES[kind]
        tensors.append(torch.randn(shape, device=device).to(dtype) if dtype.is_floating_point
                       else torch.zeros(shape, dtype=dtype, device=device))
    op = getattr(torch.ops.aten, ask["op"].split("::", 1)[1])
    call = lambda: op(*tensors)
with torch.no_grad():
    call()
    torch.cuda.synchronize()
    step = None
    if ask["graph"]:
        try:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(ask["calls"]):
                    kept = call()
            step = graph.replay
        except Exception as error:
            note = f"graph capture failed ({str(error)[:120]}): timed by direct calls, their launches included"
    if step is None:
        def step():
            for _ in range(ask["calls"]):
                call()
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    samples = []
    for _ in range(ask["repeats"]):
        begin = time.perf_counter()
        step()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - begin) / ask["calls"] * 1e6)
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    traced = []
    with torch.profiler.profile(activities=activities) as profiler:
        for _ in range(ask["passes"]):  # the tracer drops the events of its first milliseconds
            begin = time.perf_counter()
            step()
            torch.cuda.synchronize()
            traced.append((time.perf_counter() - begin) / ask["calls"] * 1e6)
    path = os.path.join(tempfile.mkdtemp(), "probe.json")
    profiler.export_chrome_trace(path)
    kernels = {}
    for event in json.load(open(path)).get("traceEvents", []):
        if event.get("cat") == "kernel":
            kernels.setdefault(event["name"], []).append(event.get("dur", 0))
    os.remove(path)
print(json.dumps({"samples_us": samples, "traced_us": statistics.median(traced[1:]), "note": note,
                  "replayed": ask["graph"] and note is None,
                  "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
                  "kernels": [{"kernel": name, "calls": len(times), "us": statistics.median(times)}
                              for name, times in sorted(kernels.items(), key=lambda item: -sum(item[1]))]}))
"""


class Case:
    def __init__(self, reduction, kernel, trace=None, phase=None, index=None, written=False):
        traces = json.loads(reduction.read_text())["traces"]
        chosen = next((row for row in traces if trace in (None, row["trace"])), None)
        if chosen is None:
            sys.exit(
                f"reproduce_kernel: no trace {trace} in {reduction}; it holds "
                f"{', '.join(row['trace'] for row in traces)}"
            )
        matches = [row for row in chosen["kernels"] if kernel in row["kernel"] or kernel in row["symbol"]]
        if kernel.isdigit() and 0 < int(kernel) <= len(chosen["kernels"]):
            matches = [chosen["kernels"][int(kernel) - 1]]
        if len(matches) != 1:
            sys.exit(
                f"reproduce_kernel: --kernel {kernel!r} matches {len(matches)} kernels of {chosen['trace']}; "
                "name exactly one: "
                + "; ".join(row["kernel"][:70] for row in (matches or chosen["kernels"])[:8])
            )
        self.kernel = matches[0]
        self.part = next((part for part in self.kernel["phases"] if phase in (None, part["phase"])), None)
        if self.part is None:
            sys.exit(
                f"reproduce_kernel: the kernel did not run in {phase}; its phases are "
                f"{', '.join(part['phase'] for part in self.kernel['phases'])}"
            )
        cases = [case for case in self.part["cases"] if case.get("op")]
        if not cases and written:
            cases = [
                {
                    "op": "(the body's call)",
                    "input_dims": None,
                    "input_types": None,
                    "calls": self.part["calls"],
                }
            ]
        if not cases:
            sys.exit(
                f"reproduce_kernel: no op is recorded for {self.kernel['kernel'][:60]} in {self.part['phase']}: "
                "reduce with the graph-capture trace, capture a window with record_shapes, or give --body"
            )
        cases.sort(key=lambda case: -(case.get("calls") or case.get("capture_calls") or 0))
        if index is not None and not 0 <= index < len(cases):
            sys.exit(
                f"reproduce_kernel: --case {index}: the kernel has {len(cases)} case(s) in {self.part['phase']}"
            )
        self.case = cases[index or 0]

    def time(self, prefix, python, body, calls, repeats):
        shapes, dtypes = self.case.get("input_dims"), self.case.get("input_types")
        if not body and (not self.case["op"].startswith("aten::") or not shapes or not dtypes):
            sys.exit(
                f"reproduce_kernel: {self.case['op']} "
                + (
                    "is not a torch op this script can call from shapes alone"
                    if shapes
                    else "was recorded without shapes (capture a window with record_shapes, or reduce with the "
                    "graph-capture trace)"
                )
                + "; give --body FILE defining call() for this case: "
                + json.dumps({"op": self.case["op"], "input_dims": shapes, "input_types": dtypes})
            )
        passes = 5
        ask = {
            "op": self.case["op"],
            "shapes": shapes,
            "dtypes": dtypes,
            "body": body,
            "calls": calls,
            "repeats": repeats,
            "passes": passes,
            "graph": self.part["launch"] == "graph",
        }
        ran = subprocess.run([*prefix, python, "-c", PROBE, json.dumps(ask)], capture_output=True, text=True)
        if ran.returncode:
            said = [line for line in ran.stderr.splitlines() if line.strip() and not line.startswith(" ")]
            sys.exit(
                f"reproduce_kernel: the case did not run ({' '.join([*prefix, python])}): "
                + (said or ["no output"])[-1][:400]
            )
        answer = json.loads(ran.stdout.strip().splitlines()[-1])
        samples = sorted(answer["samples_us"])
        mine = next((row for row in answer["kernels"] if row["kernel"] == self.kernel["symbol"]), None)
        whole = sum(row["calls"] * row["us"] for row in answer["kernels"])
        share = mine["calls"] * mine["us"] / whole if mine and whole else None
        per_call = max(1, round(mine["calls"] / calls / passes)) if mine else None
        clock = samples[len(samples) // 2] * (share or 1.0) / (per_call or 1)
        return {
            "kernel": self.kernel["kernel"],
            "symbol": self.kernel["symbol"],
            "phase": self.part["phase"],
            "op": self.case["op"],
            "shapes": shapes,
            "dtypes": dtypes,
            "case_calls": self.case.get("calls") or self.case.get("capture_calls"),
            "cases_from": self.part.get("cases_from"),
            "in_situ_us": self.part["mean_us"],
            "launch": self.part["launch"],
            "replayed": answer["replayed"],
            "calls": calls,
            "repeats": repeats,
            "standalone_us": round(clock, 3),
            "spread": [
                round(value * (share or 1.0) / (per_call or 1), 3) for value in (samples[0], samples[-1])
            ],
            "share_of_call": share and round(share, 4),
            "kernels_per_call": per_call,
            "profiled_us": mine and round(mine["us"], 3),
            "profiler_adds_us": mine and round(mine["us"] - clock, 3),
            "profiled_clock_us": round(answer["traced_us"] * (share or 1.0) / (per_call or 1), 3),
            "profiled": [{**row, "us": round(row["us"], 3)} for row in answer["kernels"][:8]],
            "ran": {
                "where": " ".join([*prefix, python]),
                "torch": answer["torch"],
                "device": answer["device"],
            },
            "note": answer["note"]
            if mine
            else (
                f"the op launched no kernel named like the trace's: not the server's case. It launched "
                f"{', '.join(row['kernel'][:60] for row in answer['kernels'][:3]) or 'none'}"
            ),
        }


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reduction", type=Path, required=True, help="reduce_trace.py --output")
    parser.add_argument(
        "--kernel",
        required=True,
        help="a substring of exactly one kernel name of the trace, or the kernel's row number",
    )
    parser.add_argument("--trace", help="which trace of the reduction (default: the first)")
    parser.add_argument(
        "--phase", help="the phase to take the case from (default: where most of its time is)"
    )
    parser.add_argument("--case", type=int, help="the case by position, most calls first (default: 0)")
    parser.add_argument(
        "--exec",
        dest="prefix",
        default="",
        metavar="COMMAND",
        help="a command that runs its arguments where the server's Python is; default: here",
    )
    parser.add_argument("--python", default="python3", help="the interpreter there (default: %(default)s)")
    parser.add_argument("--body", type=Path, help="Python defining call() for an op that is not an aten:: op")
    parser.add_argument("--calls", type=int, default=200, help="calls per timed pass (default: %(default)s)")
    parser.add_argument("--repeats", type=int, default=7, help="timed passes (default: %(default)s)")
    parser.add_argument("--output", type=Path, required=True, help="write the document here as JSON")
    args = parser.parse_args()
    for path in (args.reduction, args.body):
        if path and not path.is_file():
            parser.error(f"file not found: {path}")
    case = Case(args.reduction, args.kernel, args.trace, args.phase, args.case, bool(args.body))
    found = case.time(
        shlex.split(args.prefix),
        args.python,
        args.body.read_text() if args.body else None,
        args.calls,
        args.repeats,
    )
    args.output.write_text(json.dumps(found, indent=1) + "\n")
    print(
        f"== {found['kernel'][:70]}: {found['op']} {found['shapes']} in {found['phase']} "
        f"({found['case_calls']} calls in the window, {found['cases_from'] or 'recorded with the kernel'})"
    )
    print(
        f"standalone {found['standalone_us']} us per call by the clock [{found['spread'][0]}, {found['spread'][1]}]"
        f" over {found['repeats']} passes of {found['calls']} calls, "
        f"{'replayed from a graph' if found['replayed'] else 'launched directly'} on {found['ran']['device']}; "
        f"in the server {found['in_situ_us']} us per call: x{found['standalone_us'] / found['in_situ_us']:.2f}"
    )
    if found["profiled_us"] is not None:
        print(
            f"under the profiler the kernel reads {found['profiled_us']} us per call standalone: the profiler adds "
            f"{found['profiler_adds_us']:+.3f} us to a call of this kernel; by the clock the call then takes "
            f"{found['profiled_clock_us']} us"
        )
    for row in found["profiled"]:
        print(f"  launched: {row['calls']:6} x {row['us']:10.3f} us  {row['kernel'][:90]}")
    if found["note"]:
        print(f"note: {found['note']}")


if __name__ == "__main__":
    main()
