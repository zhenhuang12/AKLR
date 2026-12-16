USAGE = """The engine code a window's time belongs to: Kineto traces with Python stacks, by function.

Usage: attribute_code.py TRACE [TRACE ...] [--graph-capture TRACE] [--package NAME ...] [--top 30]
           [--output code.json]

TRACE is a torch.profiler export of one window taken with Python stacks and shapes, every rank of the window
together: `observe_window.py --profile --profile-arg with_stack=true --profile-arg record_shapes=true`. Stacks
multiply what the profiler costs, so such a window is one of its own beside the plain profiled ones: it says
whose the time is, the plain windows say how much it is.

Engine code is a Python function whose file lies in a package directory named sglang, vllm, aiter or aklr
(--package adds a name). The trace holds every Python call as a `python_function` event named
`path(line): function`; only those of engine code are kept. On each thread the innermost engine frame open at
a moment owns that moment, so time spent in torch or in the runtime below it is the engine function's.

- gpu_ms: the device time of the kernels a function launched. A kernel belongs to the function open on the
  launching thread when its runtime call was made (the device event's `correlation`), as reduce_trace.py places
  a kernel in a stratum, and each kernel is clipped at the next start on its stream.
- A kernel replayed from a CUDA/HIP graph is launched by one runtime call for the whole graph, under the
  function that replays it and not the one that built it. Its function is looked up where the same code ran
  eagerly: the launches of the eager steps of the same traces, and of --graph-capture (a trace of the
  framework's graph-capture pass, with stacks), in launch order. A launch is read off its runtime call, which
  names its kernel, so a capture pass counts although its kernels never ran. A replayed kernel takes the function and op
  of the eager launch that has the same kernel with the same three kernels before and after it; failing
  that two, then one (`replay_by_order_ms`); failing that the functions that launch a kernel of that name, in
  proportion (`replay_by_name_ms`, an estimate). What is found nowhere stays with the function that launched
  the graph (`replay_unplaced_ms`).
- host_ms: the time a function was the innermost engine frame on its thread. idle_ms: the part of it, on the
  launching thread, during which no kernel ran on the device: host work the device waited for. A wait for the
  device (a synchronize, a blocking copy) is host_ms and not idle_ms.
- A stratum is that of reduce_trace.py: the `name[MODE detail]` span around the launch, as `name[MODE]`. Per
  stratum: steps, span_ms (the time of its spans), gpu_ms and idle_ms, summed over the traces given, and
  `functions`, largest first by gpu_ms plus idle_ms. share is the function's part of the stratum's gpu_ms
  plus idle_ms: the parts of a stratum, `no_engine_frame` and `outside` included, add up to one.
- Each function: package, file (from the package directory), path (as the trace names it), line, function,
  frames (the engine frames above it, outermost first, as its calls most often had them), calls, its kernels
  (symbol, calls, gpu_ms) and its ops: the torch op called from the function, not one nested in another op,
  with input shapes and dtypes when the trace recorded them, its calls, and the device time of the kernels
  launched under it. An op of replayed kernels is a row of its own, marked `cases_from`: a replay records no
  op, so the op is that of the eager launch the kernels were placed by and the shapes are the eager step's.
- no_engine_frame is the time under no engine function, and `outside` the functions below --top: reported,
  never dropped.

A trace without Python stacks has no `python_function` event: the document says so (`stacks` false), every
kernel is under no_engine_frame, and the command that takes a window with stacks is printed.
"""

import argparse
import bisect
import collections
import json
import re
import sys
from pathlib import Path

import reduce_trace

PACKAGES = ("sglang", "vllm", "aiter", "aklr")
FRAME = re.compile(r"^(.*)\((\d+)\): (.+)$")
CONTEXTS = (7, 5, 3, 1)
CHAIN = 6
EAGER = "the eager launch its replayed kernels were placed by: the op is the replay's, the shapes are the eager step's"
RETAKE = (
    "observe_window.py --up up.json --seconds 10 --profile --profile-arg with_stack=true "
    "--profile-arg record_shapes=true --profile-arg output_dir=DIR --output WINDOW --reason WHY"
)


def _engine(name, packages, seen):
    if name not in seen:
        found, where = FRAME.match(name), None
        if found:
            parts = found[1].split("/")
            at = max((index for index, part in enumerate(parts[:-1]) if part in packages), default=None)
            if at is not None:
                where = (parts[at], "/".join(parts[at:]), found[1], int(found[2]), found[3])
        seen[name] = where
    return seen[name]


def _pieces(frames, chains):
    out, stack = [], []

    def close(until):
        while stack and stack[-1][1] <= until:
            start, end, key = stack.pop()
            if end > start:
                out.append((start, end, key))
            if stack:
                stack[-1][0] = max(stack[-1][0], end)

    for start, end, key in sorted(frames, key=lambda frame: (frame[0], -frame[1])):
        close(start)
        if stack and start > stack[-1][0]:
            out.append((stack[-1][0], start, stack[-1][2]))
        chains[key][tuple(frame[2] for frame in stack[-CHAIN:])] += 1
        stack.append([start, end, key])
    close(float("inf"))
    return sorted(out)


def _cover(pieces, window, blank):
    out, cursor = [], window[0]
    for start, end, label in pieces:
        start, end = max(start, window[0]), min(end, window[1])
        if end <= cursor:
            continue
        if start > cursor:
            out.append((cursor, start, blank))
        out.append((max(start, cursor), end, label))
        cursor = end
    if window[1] > cursor:
        out.append((cursor, window[1], blank))
    return out


def _cross(first, second):
    index = 0
    for start, end, label in first:
        while index < len(second) and second[index][1] <= start:
            index += 1
        look = index
        while look < len(second) and second[look][0] < end:
            low, high = max(start, second[look][0]), min(end, second[look][1])
            if high > low:
                yield low, high, label, second[look][2]
            look += 1


def _at(starts, rows, moment):
    index = bisect.bisect_right(starts, moment) - 1
    return rows[index] if index >= 0 and rows[index][1] > moment else None


class Stacks(reduce_trace.Trace):
    def __init__(self, path, packages, seen):
        self.path, self.base_ns, self.window = path, 0, None
        self.device, self.launch = [], {}
        self.spans, self.frames, self.ops = (collections.defaultdict(list) for _ in range(3))
        self.python, self.shapes = 0, False
        for event in self.events():
            if event.get("ph") != "X":
                continue
            category, args = event.get("cat"), event.get("args") or {}
            start, end = event["ts"], event["ts"] + event.get("dur", 0)
            thread = (event.get("pid"), event.get("tid"))
            if category in reduce_trace.DEVICE:
                self.device.append(
                    (
                        start,
                        end,
                        event["name"],
                        (args.get("device"), args.get("stream")),
                        args.get("correlation"),
                    )
                )
            elif category == "python_function":
                self.python += 1
                where = _engine(event["name"], packages, seen)
                if where:
                    self.frames[thread].append((start, end, where))
            elif category == "cuda_runtime":
                if "correlation" in args:
                    self.launch[args["correlation"]] = (thread, start, event["name"], args.get("kernel"))
            elif category == "cpu_op":
                self.shapes |= bool(args.get("Input Dims"))
                self.ops[thread].append(
                    (
                        start,
                        end,
                        (
                            event["name"],
                            json.dumps(args.get("Input Dims")),
                            json.dumps(args.get("Input type")),
                        ),
                    )
                )
            elif category == "user_annotation":
                self.spans[thread].append((start, end, event["name"]))
            elif category == "Trace":
                self.window = (start, end)
        if not self.device and not self.spans and not self.frames:
            sys.exit(
                f"{path}: no device event, no span and no Python frame: not a torch.profiler trace of a "
                "serving window"
            )
        if self.window is None:
            every = self.device + [
                row for rows in (*self.spans.values(), *self.frames.values()) for row in rows
            ]
            self.window = (min(row[0] for row in every), max(row[1] for row in every))

    def eager(self, chains):
        self.pieces = {thread: _pieces(frames, chains) for thread, frames in self.frames.items()}
        self.tops = {}
        for thread, ops in self.ops.items():
            tops, until = [], float("-inf")
            for start, end, case in sorted(ops, key=lambda op: (op[0], -op[1])):
                if start >= until:
                    tops.append((start, end, case))
                    until = end
            self.tops[thread] = tops
        self.strata = {thread: reduce_trace._segments(spans) for thread, spans in self.spans.items()}
        starts = {
            name: {thread: [row[0] for row in rows] for thread, rows in table.items()}
            for name, table in (("pieces", self.pieces), ("tops", self.tops), ("strata", self.strata))
        }

        def placed(thread, moment):
            frame = _at(starts["pieces"].get(thread, ()), self.pieces.get(thread, ()), moment)
            op = _at(starts["tops"].get(thread, ()), self.tops.get(thread, ()), moment)
            stratum = _at(starts["strata"].get(thread, ()), self.strata.get(thread, ()), moment)
            return stratum[3] if stratum else "(no span)", frame and frame[2], op and op[2]

        streams = collections.defaultdict(list)
        for event in self.device:
            streams[event[3]].append(event)
        self.direct, self.replays, self.busy = [], collections.defaultdict(list), []
        launched = collections.defaultdict(list)
        for events in streams.values():
            events.sort()
            for index, (start, end, symbol, _, correlation) in enumerate(events):
                took = (min(end, events[index + 1][0]) if index + 1 < len(events) else end) - start
                self.busy.append((start, start + took))
                if correlation not in self.launch:
                    self.direct.append(("(launch not recorded)", None, None, symbol, took))
                    continue
                thread, moment, call, named = self.launch[correlation]
                stratum, frame, op = placed(thread, moment)
                if "Graph" in call:
                    self.replays[(correlation, stratum, frame)].append((start, symbol, took))
                else:
                    self.direct.append((stratum, frame, op, symbol, took))
                    if not named:
                        launched[thread].append((moment, symbol, frame, op))
        for thread, moment, call, named in self.launch.values():
            if named and "Graph" not in call:
                launched[thread].append((moment, named, *placed(thread, moment)[1:]))
        return [[row[1:] for row in sorted(rows, key=lambda row: row[0])] for rows in launched.values()]

    def host(self):
        counted = collections.Counter(self.launch[key][0] for key in self.launch)
        main = (
            counted.most_common(1)[0][0]
            if counted
            else max(self.frames, key=lambda thread: len(self.frames[thread]), default=None)
        )
        idle, cursor = [], self.window[0]
        for start, end in sorted(self.busy):
            if start > cursor:
                idle.append((cursor, start, None))
            cursor = max(cursor, end)
        if self.window[1] > cursor:
            idle.append((cursor, self.window[1], None))
        for thread in set(self.frames) | set(self.spans):
            frames = _cover(self.pieces.get(thread, ()), self.window, None)
            strata = _cover(
                [(start, end, phase) for start, end, _, phase in self.strata.get(thread, ())],
                self.window,
                "(no span)",
            )
            cut = [(low, high, (stratum, frame)) for low, high, frame, stratum in _cross(frames, strata)]
            for low, high, (stratum, frame) in cut:
                yield stratum, frame, "host_ms", (high - low) / 1e3
            for low, high, (stratum, frame), _ in _cross(cut, idle) if thread == main and self.busy else ():
                yield stratum, frame, "idle_ms", (high - low) / 1e3

    def steps(self):
        for spans in self.spans.values():
            for start, end, name in spans:
                yield reduce_trace._stratum(name), (end - start) / 1e3


class Attribution:
    def __init__(self, packages):
        self.packages, self.seen = packages, {}
        self.chains = collections.defaultdict(collections.Counter)
        self.rows = collections.defaultdict(
            lambda: {
                "calls": 0,
                "gpu_ms": 0.0,
                "host_ms": 0.0,
                "idle_ms": 0.0,
                "kernels": collections.defaultdict(lambda: [0.0, 0.0]),
                "ops": collections.defaultdict(lambda: [0, 0.0, 0.0]),
                "replay_by_order_ms": 0.0,
                "replay_by_name_ms": 0.0,
                "replay_unplaced_ms": 0.0,
            }
        )
        self.strata = collections.defaultdict(lambda: {"steps": 0, "span_ms": 0.0})
        self.contexts = {size: collections.defaultdict(collections.Counter) for size in CONTEXTS}
        self.traces, self.python, self.shapes = [], 0, False

    def learn(self, sequences):
        for sequence in sequences:
            symbols = [row[0] for row in sequence]
            for size in CONTEXTS:
                half = size // 2
                for index in range(half, len(sequence) - half):
                    self.contexts[size][tuple(symbols[index - half : index + half + 1])][
                        sequence[index][1:]
                    ] += 1

    def give(self, stratum, frame, op, symbol, took, calls=1.0, basis=None):
        row = self.rows[(stratum, frame)]
        row["gpu_ms"] += took / 1e3
        row["kernels"][symbol][0] += calls
        row["kernels"][symbol][1] += took / 1e3
        if op:
            row["ops"][(op, bool(basis))][2] += took / 1e3
        if basis:
            row[basis] += took / 1e3

    def add(self, trace):
        self.learn(trace.eager(self.chains))
        self.traces.append(trace.path.name)
        self.python += trace.python
        self.shapes |= trace.shapes
        for stratum, frame, op, symbol, took in trace.direct:
            self.give(stratum, frame, op, symbol, took)
        places = {}
        for (_, stratum, launcher), kernels in trace.replays.items():
            kernels.sort()
            symbols = tuple(symbol for _, symbol, _ in kernels)
            if symbols not in places:
                places[symbols] = [self.place(symbols, index) for index in range(len(symbols))]
            for (_, symbol, took), (found, basis) in zip(kernels, places[symbols]):
                if not found:
                    self.give(stratum, launcher, None, symbol, took, basis="replay_unplaced_ms")
                for (frame, op), weight in found:
                    self.give(stratum, frame, op, symbol, took * weight, weight, basis)
        for stratum, frame, key, time in trace.host():
            self.rows[(stratum, frame)][key] += time
        for stratum, time in trace.steps():
            self.strata[stratum]["steps"] += 1
            self.strata[stratum]["span_ms"] += time
        for thread, tops in trace.tops.items():
            starts = [row[0] for row in trace.pieces.get(thread, ())]
            begun = [row[0] for row in trace.strata.get(thread, ())]
            for start, end, case in tops:
                frame = _at(starts, trace.pieces.get(thread, ()), start)
                stratum = _at(begun, trace.strata.get(thread, ()), start)
                op = self.rows[(stratum[3] if stratum else "(no span)", frame and frame[2])]["ops"][
                    (case, False)
                ]
                op[0] += 1
                op[1] += (end - start) / 1e3
        for thread, frames in trace.frames.items():
            begun = [row[0] for row in trace.strata.get(thread, ())]
            for start, _, key in frames:
                stratum = _at(begun, trace.strata.get(thread, ()), start)
                self.rows[(stratum[3] if stratum else "(no span)", key)]["calls"] += 1

    def place(self, symbols, index):
        for size in CONTEXTS:
            half = size // 2
            if index < half or index + half >= len(symbols):
                continue
            found = self.contexts[size].get(symbols[index - half : index + half + 1])
            if found:
                total = sum(found.values())
                return (
                    [(key, count / total) for key, count in found.items()],
                    "replay_by_order_ms" if size > 1 else "replay_by_name_ms",
                )
        return (), None

    def function(self, frame, row, whole):
        chain = self.chains[frame].most_common(1)[0][0] if self.chains.get(frame) else ()
        return {
            "package": frame[0],
            "file": frame[1],
            "path": frame[2],
            "line": frame[3],
            "function": frame[4],
            "frames": [
                {"package": above[0], "file": above[1], "line": above[3], "function": above[4]}
                for above in chain
            ],
            **self.times(row, whole),
        }

    @staticmethod
    def times(row, whole):
        return {
            "calls": row["calls"],
            "gpu_ms": round(row["gpu_ms"], 3),
            "host_ms": round(row["host_ms"], 3),
            "idle_ms": round(row["idle_ms"], 3),
            "share": round((row["gpu_ms"] + row["idle_ms"]) / whole, 4) if whole else None,
            **{
                key: round(row[key], 3)
                for key in ("replay_by_order_ms", "replay_by_name_ms", "replay_unplaced_ms")
                if row[key]
            },
            "kernels": [
                {
                    "kernel": _readable(symbol),
                    "symbol": symbol,
                    "calls": round(calls),
                    "gpu_ms": round(time, 3),
                }
                for symbol, (calls, time) in sorted(row["kernels"].items(), key=lambda item: -item[1][1])[:8]
            ],
            "kernels_outside": {
                "kernels": max(0, len(row["kernels"]) - 8),
                "gpu_ms": round(
                    sum(sorted((time for _, time in row["kernels"].values()), reverse=True)[8:]), 3
                ),
            },
            "ops": [
                {
                    "op": case[0],
                    "input_dims": json.loads(case[1]),
                    "input_types": json.loads(case[2]),
                    "calls": calls,
                    "host_ms": round(host, 3),
                    "gpu_ms": round(gpu, 3),
                    **({"cases_from": EAGER} if replayed else {}),
                }
                for (case, replayed), (calls, host, gpu) in sorted(
                    row["ops"].items(), key=lambda item: (-item[1][2], -item[1][1])
                )[:8]
            ],
        }

    def document(self, top):
        strata = []
        for stratum in sorted({key[0] for key in self.rows} | set(self.strata)):
            rows = {frame: row for (name, frame), row in self.rows.items() if name == stratum}
            gpu, idle = (sum(row[key] for row in rows.values()) for key in ("gpu_ms", "idle_ms"))
            ranked = sorted(
                (frame for frame in rows if frame),
                key=lambda frame: (
                    -(rows[frame]["gpu_ms"] + rows[frame]["idle_ms"]) - rows[frame]["host_ms"] * 1e-9
                ),
            )
            cut = ranked[top:]
            strata.append(
                {
                    "stratum": stratum,
                    "steps": self.strata[stratum]["steps"] if stratum in self.strata else None,
                    "span_ms": round(self.strata[stratum]["span_ms"], 3) if stratum in self.strata else None,
                    "gpu_ms": round(gpu, 3),
                    "idle_ms": round(idle, 3),
                    "host_ms": round(sum(row["host_ms"] for row in rows.values()), 3),
                    **{
                        key: round(sum(row[key] for row in rows.values()), 3)
                        for key in ("replay_by_order_ms", "replay_by_name_ms", "replay_unplaced_ms")
                    },
                    "functions": [self.function(frame, rows[frame], gpu + idle) for frame in ranked[:top]],
                    "no_engine_frame": self.times(rows[None], gpu + idle) if None in rows else None,
                    "outside": {
                        "functions": len(cut),
                        **{
                            key: round(sum(rows[frame][key] for frame in cut), 3)
                            for key in ("gpu_ms", "host_ms", "idle_ms")
                        },
                    },
                }
            )
        strata.sort(key=lambda row: -row["gpu_ms"] - row["idle_ms"])
        return {
            "trace_files": self.traces,
            "ranks": len(self.traces),
            "packages": list(self.packages),
            "stacks": bool(self.python),
            "shapes": self.shapes,
            "python_frames": self.python,
            "retake": None if self.python else RETAKE,
            "strata": strata,
        }


def _readable(symbol):
    rest = symbol[3:] if symbol.startswith("_ZN") else symbol[2:] if symbol.startswith("_Z") else ""
    names = []
    while found := re.match(r"\d+", rest):
        size = int(found[0])
        names.append(rest[found.end() : found.end() + size])
        rest = rest[found.end() + size :]
    return "::".join(names) or symbol


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument(
        "--graph-capture", type=Path, help="trace of the graph-capture pass, recorded with stacks"
    )
    parser.add_argument(
        "--package", action="append", default=[], help="one more package of engine code; repeat"
    )
    parser.add_argument(
        "--top", type=int, default=30, help="functions kept per stratum (default: %(default)s)"
    )
    parser.add_argument("--output", type=Path, help="write the document here as JSON")
    args = parser.parse_args()
    for path in [*args.traces, *filter(None, [args.graph_capture])]:
        if not path.is_file():
            parser.error(f"trace not found: {path}")
    found = Attribution((*PACKAGES, *args.package))
    if args.graph_capture:
        found.learn(Stacks(args.graph_capture, found.packages, found.seen).eager(found.chains))
    for path in args.traces:
        found.add(Stacks(path, found.packages, found.seen))
    document = found.document(args.top)
    if args.output:
        args.output.write_text(json.dumps(document, indent=1) + "\n")
    print(
        f"== {len(document['trace_files'])} trace(s), {document['python_frames']} Python frames, shapes "
        f"{'recorded' if document['shapes'] else 'not recorded'}; engine code: {', '.join(document['packages'])}"
    )
    if not document["stacks"]:
        print(
            f"no Python stacks in these traces: every kernel is under no engine frame. Take a window with "
            f"stacks: {RETAKE}"
        )
    for row in document["strata"]:
        if not row["gpu_ms"] + row["idle_ms"]:
            continue
        print(
            f"-- {row['stratum']}: {row['steps'] or 0} step(s), device {row['gpu_ms']} ms, host with the device "
            f"idle {row['idle_ms']} ms; replayed kernels placed by order {row['replay_by_order_ms']} ms, by name "
            f"{row['replay_by_name_ms']} ms, not placed {row['replay_unplaced_ms']} ms"
        )
        print("   share    gpu_ms   idle_ms  calls  function (file:line), under")
        for entry in row["functions"][:12]:
            above = " > ".join(frame["function"] for frame in entry["frames"][-3:])
            print(
                f"  {entry['share']:6.1%} {entry['gpu_ms']:9.1f} {entry['idle_ms']:9.1f} {entry['calls']:6}  "
                f"{entry['function']} ({entry['file']}:{entry['line']})"
                + (f", under {above}" if above else "")
            )
        rest = row["no_engine_frame"]
        if rest:
            print(
                f"  {rest['share']:6.1%} {rest['gpu_ms']:9.1f} {rest['idle_ms']:9.1f}         (no engine frame)"
            )
        if row["outside"]["functions"]:
            print(
                f"   and {row['outside']['functions']} more functions: device {row['outside']['gpu_ms']} ms, "
                f"idle {row['outside']['idle_ms']} ms"
            )


if __name__ == "__main__":
    main()
