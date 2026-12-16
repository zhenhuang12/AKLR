USAGE = """The hotspot reduction of Kineto (torch.profiler) Chrome traces, one per rank.

Usage: reduce_trace.py TRACE [TRACE ...] [--graph-capture TRACE] [--output reduction.json] [--top 20]

TRACE is a *.json or *.json.gz export of torch.profiler with CPU and GPU activities, as the serving frameworks'
/start_profile writes per rank. Give every rank of one window together: what the ranks have in common is
measured only then. Each trace is read as a stream: memory holds its device and host events as tuples, never
the JSON, and Python-frame events are skipped.

For each trace the reduction gives, on the device timeline: the window's wall time split into GPU-busy time per
phase and GPU-idle time; what the launching host thread was doing while the GPU was idle, each activity with
the category of its host event and the strata of the steps it happened in; the copies between host and device
per phase and direction; and the kernels
ranked by exclusive device time, one row per kernel with its total over the phases and, under `phases`, its
breakdown per phase: time per call, launch path (direct or graph replay), launching torch op and that op's
input shapes and dtypes when the trace recorded them. --top cuts the kernels by their totals, and nothing is
dropped by the cut: `tail` is the kernels outside the table as one row (how many, their calls and time, per
phase with the cross-rank floor), and `small_kernels` is every call shorter than 10 us, in or out of the table:
when those hold much of the device time, no single kernel is heavy and the cost is the number of calls.

- A kernel belongs to the phase whose host span contains its launch: it runs after its launch returns, so its
  own timestamps say nothing about which span asked for it. The phase is the nearest enclosing record_function
  span named `name[MODE detail]`, shortened to `name[MODE]`, else the outermost span.
- Exclusive time clips a kernel at the next kernel start on its stream. The clipped-away part is reported as
  overlap, which on one stream can only be a timestamp fault.
- A phase is also a stratum: a span that is not `name[MODE detail]` keeps its name with every standalone integer
  replaced by its power-of-two floor (`context_1(5012)` becomes `context_1+(4096+)`), so steps of similar size
  rank together and steps of different size apart. period_ms is the median time from the start of one step of
  the stratum to the start of its next: how long the step takes under the profiler, to hold against the
  server's own timing of the same step in an unprofiled window. slot_ms is the median time from a step's start
  to the start of the next span of any name on its thread: the part of the timeline that is the step's own,
  so that spans nested in one another or following one another within an iteration add up to it. fastest_ms
  is the shortest span of the stratum's steps: the step with nothing else in it.
- mean_us, a kernel's device time per call within its phase, carries a 95% interval from a bootstrap over 20
  equal time blocks of the window (blocks, because consecutive steps are correlated). It is the quantity to
  compare across windows and ranks: a share has every other kernel in its denominator, one that waits included.
  No interval is given when the kernel ran in fewer than 5 blocks: capture more of that phase.
- floor_ms is the kernel's time in the phase had every call taken what it took on the fastest rank: the k-th
  call of the kernel is matched across the traces given, and the shortest is summed. Ranks of one server run
  the same calls, so compute costs every rank the same and the floor is near the kernel's own time, while a
  kernel that waits for its peers ends when the last rank arrives and the floor is far below the time of the
  ranks that waited. It is null with one trace, or when the traces do not hold the same number of calls.
- A copy's host_ms and a kernel's launch_host_us are the time of the runtime call that launched it, counted for
  direct launches only: a graph launch is one call for every kernel it replays. A blocking copy's call lasts
  until the device has finished, so its host_ms is a wait. A copy's direction is the kind its runtime call
  asked for when the trace recorded it, else the device event's: on ROCm the device event of a device-to-host
  copy has been seen labelled DtoD.
- A kernel replayed from a CUDA/HIP graph has no launching op in the trace, and its device event carries no
  launch grid either. --graph-capture names a trace of the framework's graph-capture pass recorded with shapes.
  A graph replays its kernels in the order the capture pass launched them, so each replayed sequence is looked
  up in the capture's launch order and a kernel takes the op and shapes launched at its position; where several
  passes launched the same sequence (one per captured batch size), the pass is the one whose kernels took,
  position by position, what the replay takes. Such cases count the calls the window replayed and are marked
  cases_from "graph capture, by position in the replayed graph". A kernel with a replay that is found in no
  pass lists every case the capture ran under its name, each with the capture's own count as capture_calls,
  marked "graph capture, every captured case": a superset of what the window ran. With no capture trace, a
  replayed kernel that the same trace also ran eagerly (a phase the framework does not replay, recorded with
  shapes) lists the cases of those phases, each with its `phase`, marked "another phase of this trace, by kernel
  name": the op is the kernel's, the shapes are the other phase's and not this one's.
- A host activity's idle time says where it was spent: `phases` splits it by the stratum of the step span it
  fell in, `(no span)` outside every step. `stretches` lists the 20 longest uninterrupted stretches of GPU idle
  under one host event of the launching thread, each with its event, its stratum and its offset in the
  window: time in which the profiler recorded nothing, neither a kernel nor another host event. Idle spread
  over thousands of calls is what a profiler adds to each of them; one call that keeps the device idle for
  longer than a whole step is something the call did once (a kernel compiled at its first use, a file loaded,
  a lock). In a capture of host activity alone the device's state is not known: there the stretches are the
  thread's longest uninterrupted times under one event, the device idle or not.
- The host activity during GPU idle is the launching thread's. `idle_on_other_threads` is what the trace's other
  host threads had open during the idle time that thread left unnamed, and `threads` lists every host thread
  the trace holds. A trace holds the threads the profiler saw events on in one process: the server's other
  processes and its threads that call neither torch nor the runtime are in no trace (`unseen` says so), and
  their CPU time is in observe_window.py's per-thread series.
- start_unix is the window's start as Unix time (the trace's time base, or its timestamps when they are of the
  epoch), the clock that joins the trace to a window's samples and to the client's request records. pid is the
  process the trace is of, as that process sees it: nspid in describe_server.py's manifest. blocks cuts the
  window into 20 equal parts: device time per phase and steps started per stratum in each, the window in time.
  A stratum's `sizes` are the integers of its step spans' names, each summed over its steps by position: the
  amounts the steps carried (requests, tokens), to hold against what the server counted.
"""

import argparse
import array
import bisect
import collections
import gzip
import heapq
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

DEVICE = ("kernel", "gpu_memcpy", "gpu_memset")
HOST = ("user_annotation", "cpu_op", "cuda_runtime")
ASKED = {"1": "HtoD", "2": "DtoH", "3": "DtoD"}
SPAN = re.compile(r"^([^\[]+)\[(\w+)([^\]]*)\]$")
INTEGER = re.compile(r"(?<![A-Za-z\d])\d+(?![A-Za-z\d])")
BLOCKS, DRAWS = 20, 1000
SMALL = 10.0
STRETCHES = 20


def _stratum(name):
    if SPAN.match(name):
        return SPAN.sub(r"\1[\2]", name)
    return INTEGER.sub(
        lambda m: "0" if m[0].strip("0") == "" else f"{1 << (int(m[0]).bit_length() - 1)}+", name
    )


def _segments(spans):
    out, stack = [], []

    def close(until):
        while stack and stack[-1][1] <= until:
            start, end, name, phase = stack.pop()
            if end > start:
                out.append((start, end, name, phase))
            if stack:
                stack[-1][0] = max(stack[-1][0], end)

    for start, end, name in sorted(spans, key=lambda span: (span[0], -span[1])):
        close(start)
        if stack and start > stack[-1][0]:
            out.append((stack[-1][0], start, stack[-1][2], stack[-1][3]))
        inherited = stack and not SPAN.match(name)
        stack.append([start, end, name, stack[-1][3] if inherited else _stratum(name)])
    close(float("inf"))
    return sorted(out)


def _table(title, columns, rows):
    widths = [max(len(str(row[i])) for row in [columns, *rows]) for i in range(len(columns))]
    lines = [
        "  ".join(
            str(cell).ljust(width) if i == 0 else str(cell).rjust(width)
            for i, (cell, width) in enumerate(zip(row, widths))
        )
        for row in [columns, *rows]
    ]
    return "\n".join([f"-- {title}", *lines])


class Trace:
    def __init__(self, path):
        self.path = path
        self.device, self.host, self.launch, self.ops = [], collections.defaultdict(list), {}, {}
        self.copies = {}
        self.calls = {}
        self.graphs = {}
        self.window, self.base_ns = None, 0
        for event in self.events():
            category, args = event.get("cat"), event.get("args") or {}
            if event.get("ph") != "X":
                continue
            start, end = event["ts"], event["ts"] + event.get("dur", 0)
            if category in DEVICE:
                self.device.append(
                    (
                        start,
                        end,
                        event["name"],
                        (args.get("device"), args.get("stream")),
                        args.get("correlation"),
                        args.get("External id"),
                    )
                )
                if category == "gpu_memcpy":
                    self.copies.setdefault(
                        args.get("correlation"),
                        (args.get("kind") or event["name"], int(args.get("bytes") or 0)),
                    )
            elif category in HOST:
                thread = (event["pid"], event["tid"])
                self.host[thread].append((start, end, event["name"], category))
                if category == "cuda_runtime" and "correlation" in args:
                    self.launch[args["correlation"]] = (thread, start, event["name"], end - start)
                    if str(args.get("kind")) in ASKED:
                        self.copies[args["correlation"]] = (
                            ASKED[str(args["kind"])],
                            int(args.get("bytes") or 0),
                        )
                elif category == "cpu_op" and "External id" in args:
                    self.ops[args["External id"]] = (
                        event["name"],
                        json.dumps(args.get("Input Dims")),
                        json.dumps(args.get("Input type")),
                    )
            elif category == "Trace":
                self.window = (start, end)
        if not self.device and not any(
            span[3] == "user_annotation" for spans in self.host.values() for span in spans
        ):
            sys.exit(
                f"{path}: no device events (kernel, gpu_memcpy, gpu_memset) and no span; the profiler ran "
                "without GPU activity on a framework that names no span, or the workload did nothing in this "
                "window"
            )
        if self.window is None:
            every = self.device + [span for spans in self.host.values() for span in spans]
            self.window = (min(e[0] for e in every), max(e[1] for e in every))

    def events(self):
        opener = gzip.open if self.path.suffix == ".gz" else open
        decoder = json.JSONDecoder()
        with opener(self.path, "rt") as stream:
            buffer = stream.read(1 << 22)
            key = buffer.find('"traceEvents"')
            position = (
                buffer.index("[", max(key, 0)) + 1 if key >= 0 or buffer.lstrip().startswith("[") else None
            )
            base = re.search(r'"baseTimeNanoseconds":\s*(\d+)', buffer[: max(key, 0)])
            self.base_ns = int(base[1]) if base else 0
            if position is None:
                sys.exit(f"{self.path}: no traceEvents array in the first 4 MB; not a Chrome trace")
            while True:
                while position < len(buffer) and buffer[position] in " \t\r\n,":
                    position += 1
                if position < len(buffer) and buffer[position] == "]":
                    return
                try:
                    if position == len(buffer):
                        raise ValueError
                    event, position = decoder.raw_decode(buffer, position)
                except ValueError:
                    chunk = stream.read(1 << 22)
                    if not chunk:
                        sys.exit(f"{self.path}: truncated or malformed trace near character {position}")
                    buffer, position = buffer[position:] + chunk, 0
                    continue
                yield event

    def reduce(self, top):
        wall = self.window[1] - self.window[0]
        streams = collections.defaultdict(list)
        for event in self.device:
            streams[event[3]].append(event)
        kernels, raw, exclusive_total, busy = [], 0.0, 0.0, collections.defaultdict(list)
        for stream, events in streams.items():
            events.sort()
            for index, (start, end, name, _, correlation, external) in enumerate(events):
                clipped = min(end, events[index + 1][0]) if index + 1 < len(events) else end
                raw += end - start
                exclusive_total += clipped - start
                kernels.append((start, clipped, name, correlation, external))
                busy[stream[0]].append((start, clipped))
        kernels.sort()
        idle, busy_time = [], 0.0
        for intervals in busy.values():
            cursor = self.window[0]
            for start, end in sorted(intervals):
                if start > cursor:
                    idle.append((cursor, start))
                if end > cursor:
                    busy_time += end - max(start, cursor)
                    cursor = end
            if self.window[1] > cursor:
                idle.append((cursor, self.window[1]))
        devices = max(len(busy), 1)
        busy_time /= devices

        launches = collections.Counter(launch[0] for launch in self.launch.values())
        annotations = {
            thread: _segments([span[:3] for span in spans if span[3] == "user_annotation"])
            for thread, spans in self.host.items()
        }
        starts = {thread: [segment[0] for segment in segments] for thread, segments in annotations.items()}
        rows = collections.defaultdict(
            lambda: {
                "calls": 0,
                "ms": 0.0,
                "launch": collections.Counter(),
                "launch_ms": 0.0,
                "cases": collections.Counter(),
            }
        )
        copies = collections.defaultdict(
            lambda: {"calls": 0, "bytes": 0, "gpu_ms": 0.0, "host_ms": 0.0, "ops": collections.Counter()}
        )
        phase_time = collections.Counter()
        small = collections.defaultdict(lambda: [0, 0.0])
        timeline = [{"gpu_ms": collections.Counter(), "steps": collections.Counter()} for _ in range(BLOCKS)]
        blocks = collections.defaultdict(lambda: [[0.0, 0] for _ in range(BLOCKS)])
        self.calls = collections.defaultdict(lambda: array.array("d"))
        replays = collections.defaultdict(list)
        for start, end, name, correlation, external in kernels:
            phase, via, cost = "(launch not recorded)", "?", 0.0
            if correlation in self.launch:
                thread, moment, api, cost = self.launch[correlation]
                via = "graph" if "Graph" in api else "direct"
                cost = cost / 1e3 if via == "direct" else 0.0
                index = bisect.bisect_right(starts[thread], moment) - 1 if thread in starts else -1
                phase = "(no span)"
                if index >= 0 and annotations[thread][index][1] > moment:
                    phase = annotations[thread][index][3]
            row = rows[(phase, name)]
            row["calls"] += 1
            row["ms"] += (end - start) / 1e3
            row["launch"][via] += 1
            row["launch_ms"] += cost
            if correlation in self.copies:
                copy = copies[(phase, self.copies[correlation][0])]
                copy["calls"] += 1
                copy["bytes"] += self.copies[correlation][1]
                copy["gpu_ms"] += (end - start) / 1e3
                copy["host_ms"] += cost
                copy["ops"][(self.ops.get(external) or [None])[0]] += 1
            row["cases"][self.ops.get(external)] += 1
            if via == "graph":
                replays[(correlation, phase)].append((name, end - start))
            self.calls[(phase, name)].append(end - start)
            phase_time[phase] += (end - start) / 1e3
            block = min(BLOCKS - 1, max(0, int((start - self.window[0]) * BLOCKS / wall)))
            blocks[(phase, name)][block][0] += (end - start) / 1e3
            blocks[(phase, name)][block][1] += 1
            timeline[block]["gpu_ms"][phase] += (end - start) / 1e3
            if end - start < SMALL:
                small[name][0] += 1
                small[name][1] += (end - start) / 1e3

        self.graphs = {}
        for (_, phase), sequence in replays.items():
            graph = self.graphs.setdefault(
                tuple(symbol for symbol, _ in sequence),
                {"launches": collections.Counter(), "us": [0.0] * len(sequence)},
            )
            graph["launches"][phase] += 1
            graph["us"] = [total + time for total, (_, time) in zip(graph["us"], sequence)]

        steps = collections.defaultdict(
            lambda: {
                "steps": 0,
                "host_ms": 0.0,
                "detail": collections.defaultdict(list),
                "periods": [],
                "slots": [],
                "sizes": collections.Counter(),
                "fastest": float("inf"),
            }
        )
        for spans in self.host.values():
            last, before = {}, None
            for start, end, name, category in sorted(spans):
                if category == "user_annotation":
                    stratum = _stratum(name)
                    step = steps[stratum]
                    step["steps"] += 1
                    step["host_ms"] += (end - start) / 1e3
                    step["fastest"] = min(step["fastest"], (end - start) / 1e3)
                    step["sizes"].update(
                        {index: int(found) for index, found in enumerate(INTEGER.findall(name))}
                    )
                    timeline[min(BLOCKS - 1, max(0, int((start - self.window[0]) * BLOCKS / wall)))]["steps"][
                        stratum
                    ] += 1
                    if stratum in last:
                        step["periods"].append(start - last[stratum])
                    if before:
                        steps[before[0]]["slots"].append(start - before[1])
                    last[stratum], before = start, (stratum, start)
                    for key, value in re.findall(r"(\w+)=(-?\d+)", (SPAN.match(name) or [""] * 4)[3]):
                        step["detail"][key].append(int(value))
        phases = [
            {
                "phase": phase,
                "steps": steps[phase]["steps"] if phase in steps else None,
                "host_ms": round(steps[phase]["host_ms"], 3) if phase in steps else None,
                "fastest_ms": round(steps[phase]["fastest"], 3) if phase in steps else None,
                "period_ms": round(statistics.median(steps[phase]["periods"]) / 1e3, 3)
                if phase in steps and len(steps[phase]["periods"]) >= 3
                else None,
                "slot_ms": round(statistics.median(steps[phase]["slots"]) / 1e3, 3)
                if phase in steps and steps[phase]["slots"]
                else None,
                "gpu_ms": round(time, 3),
                "share_wall": round(time * 1e3 / wall, 4),
                "sizes": [steps[phase]["sizes"][index] for index in range(len(steps[phase]["sizes"]))]
                if phase in steps
                else [],
                "detail": {
                    key: [min(values), sorted(values)[len(values) // 2], max(values)]
                    for key, values in steps[phase]["detail"].items()
                }
                if phase in steps
                else {},
            }
            for phase, time in phase_time.most_common()
            or [(phase, 0.0) for phase in sorted(steps, key=lambda phase: -steps[phase]["host_ms"])]
        ]

        main = launches.most_common(1)[0][0] if launches else max(self.host, key=lambda t: len(self.host[t]))
        activity, host = collections.Counter(), _segments([span[:3] for span in self.host[main]])
        categories = {_stratum(name): category for _, _, name, category in self.host[main]}
        cursor, unnamed = 0, []
        inside = collections.Counter()
        around, begun = annotations.get(main, []), starts.get(main, [])
        pieces = []
        for start, end in sorted(idle):
            covered, free = 0.0, start
            while cursor < len(host) and host[cursor][1] <= start:
                cursor += 1
            index = cursor
            while index < len(host) and host[index][0] < end:
                since = max(start, host[index][0])
                overlap = min(end, host[index][1]) - since
                activity[_stratum(host[index][2])] += overlap / 1e3
                step = bisect.bisect_right(begun, since) - 1
                inside[
                    (
                        _stratum(host[index][2]),
                        around[step][3] if step >= 0 and around[step][1] > since else "(no span)",
                    )
                ] += overlap / 1e3
                pieces.append((overlap, since, host[index][2]))
                covered += overlap
                if host[index][0] > free:
                    unnamed.append((free, host[index][0]))
                free = max(free, host[index][1])
                index += 1
            if end > free:
                unnamed.append((free, end))
            activity["(no host event)"] += (end - start - covered) / 1e3
            inside[("(no host event)", "(no span)")] += (end - start - covered) / 1e3
        elsewhere, threads = collections.Counter(), []
        for thread, spans in self.host.items():
            segments = _segments([span[:3] for span in spans])
            kinds = {_stratum(name): category for _, _, name, category in spans}
            threads.append(
                {
                    "tid": thread[1],
                    "launching": thread == main,
                    "events": len(spans),
                    "launches": launches[thread],
                    "host_ms": round(sum(end - start for start, end, _, _ in segments) / 1e3, 3),
                }
            )
            index = 0
            for start, end in unnamed if thread != main else ():
                while index < len(segments) and segments[index][1] <= start:
                    index += 1
                look = index
                while look < len(segments) and segments[look][0] < end:
                    name = _stratum(segments[look][2])
                    elsewhere[(thread[1], name, kinds[name])] += (
                        min(end, segments[look][1]) - max(start, segments[look][0])
                    ) / 1e3
                    look += 1
        if not busy:
            pieces = [(end - start, start, name) for start, end, name, _ in host]
        stretches = []
        for length, start, name in heapq.nlargest(STRETCHES, pieces):
            step = bisect.bisect_right(begun, start) - 1
            stretches.append(
                {
                    "host": _stratum(name),
                    "category": categories.get(_stratum(name), "none"),
                    "phase": around[step][3] if step >= 0 and around[step][1] > start else "(no span)",
                    "at_ms": round((start - self.window[0]) / 1e3, 3),
                    "ms": round(length / 1e3 / devices, 3),
                }
            )
        idle_time = sum(end - start for start, end in idle) / devices
        runtime = collections.defaultdict(lambda: [0, 0.0])
        for start, end, name, category in self.host[main]:
            if category == "cuda_runtime":
                runtime[name][0] += 1
                runtime[name][1] += (end - start) / 1e3

        totals = collections.defaultdict(list)
        for (phase, symbol), row in rows.items():
            totals[symbol].append((phase, row))
        ranked = sorted(totals.items(), key=lambda item: -sum(row["ms"] for _, row in item[1]))
        ranked, cut = ranked[:top], ranked[top:]
        outside = collections.defaultdict(lambda: [0, 0.0])
        for _, parts in cut:
            for phase, row in parts:
                outside[phase] = [outside[phase][0] + row["calls"], outside[phase][1] + row["ms"]]
        chance, table = random.Random(0), []
        for symbol, parts in ranked:
            rest = symbol[3:] if symbol.startswith("_ZN") else symbol[2:] if symbol.startswith("_Z") else ""
            names = []
            while match := re.match(r"\d+", rest):
                size = int(match[0])
                names.append(rest[match.end() : match.end() + size])
                rest = rest[match.end() + size :]
            time, calls, breakdown = (
                sum(row["ms"] for _, row in parts),
                sum(row["calls"] for _, row in parts),
                [],
            )
            for phase, row in sorted(parts, key=lambda part: -part[1]["ms"]):
                live = [block for block in blocks[(phase, symbol)] if block[1]]
                ratios = (
                    sorted(
                        1e3 * sum(b[0] for b in draw) / sum(b[1] for b in draw)
                        for draw in (chance.choices(live, k=len(live)) for _ in range(DRAWS))
                    )
                    if len(live) >= 5
                    else None
                )
                breakdown.append(
                    {
                        "phase": phase,
                        "calls": row["calls"],
                        "gpu_ms": round(row["ms"], 3),
                        "share_phase": round(row["ms"] / phase_time[phase], 4),
                        "mean_us": round(row["ms"] * 1e3 / row["calls"], 2),
                        "mean_us_ci95": ratios
                        and [round(ratios[DRAWS // 40], 2), round(ratios[-DRAWS // 40], 2)],
                        "floor_ms": None,
                        "launch": row["launch"].most_common(1)[0][0],
                        "launch_host_us": round(row["launch_ms"] * 1e3 / row["launch"]["direct"], 2)
                        if row["launch"]["direct"]
                        else None,
                        "cases": [
                            {
                                "op": case[0],
                                "input_dims": json.loads(case[1]),
                                "input_types": json.loads(case[2]),
                                "calls": count,
                            }
                            for case, count in row["cases"].most_common(8)
                            if case
                        ],
                    }
                )
            table.append(
                {
                    "kernel": "::".join(names) or symbol,
                    "symbol": symbol,
                    "calls": calls,
                    "gpu_ms": round(time, 3),
                    "share_wall": round(time * 1e3 / wall, 4),
                    "share_busy": round(time * 1e3 / max(exclusive_total, 1e-9), 4),
                    "mean_us": round(time * 1e3 / calls, 2),
                    "phases": breakdown,
                }
            )
        pids = collections.Counter(thread[0] for thread, spans in self.host.items() for _ in spans)
        moment = (self.base_ns / 1e3 + self.window[0]) / 1e6
        return {
            "trace": self.path.name,
            "pid": pids.most_common(1)[0][0] if pids else None,
            "start_unix": round(moment, 6) if moment > 1e9 else None,
            "wall_ms": round(wall / 1e3, 3),
            "gpu_busy_ms": round(busy_time / 1e3, 3) if busy else None,
            "gpu_idle_ms": round(idle_time / 1e3, 3) if busy else None,
            "busy_share": round(busy_time / wall, 4) if busy else None,
            "integrity": {
                "device_events": len(self.device),
                "devices": len(busy),
                "streams": len(streams),
                "launch_recorded_share": round(
                    sum(e[4] in self.launch for e in self.device) / max(len(self.device), 1), 4
                ),
                "graph_replay_share": round(
                    sum(row["launch"]["graph"] for row in rows.values()) / max(len(self.device), 1), 4
                ),
                "overlap_ms": round((raw - exclusive_total) / 1e3, 3),
                "overlap_share_of_raw": round((raw - exclusive_total) / max(raw, 1e-9), 4),
            },
            "phases": phases,
            "host_during_gpu_idle": [
                {
                    "host": name,
                    "category": categories.get(name, "none"),
                    "ms": round(time / devices, 3),
                    "share_wall": round(time * 1e3 / devices / wall, 4),
                    "phases": [
                        {"phase": phase, "ms": round(part / devices, 3)}
                        for (host, phase), part in inside.most_common()
                        if host == name
                    ],
                }
                for name, time in activity.most_common()
                if time > 0
            ],
            "stretches": stretches,
            "idle_on_other_threads": [
                {"tid": tid, "host": name, "category": category, "ms": round(time / devices, 3)}
                for (tid, name, category), time in elsewhere.most_common(12)
                if time > 0
            ],
            "threads": sorted(threads, key=lambda row: -row["events"]),
            "unseen": f"the trace holds {len(threads)} host thread(s) of process "
            f"{pids.most_common(1)[0][0] if pids else '?'}: its threads without torch or runtime calls, "
            "and every other process of the server, are in no trace",
            "runtime_calls": [
                {"name": name, "calls": calls, "host_ms": round(time, 3)}
                for name, (calls, time) in sorted(runtime.items(), key=lambda item: -item[1][1])[:8]
            ],
            "transfers": [
                {
                    "phase": phase,
                    "kind": kind,
                    "calls": copy["calls"],
                    "bytes": copy["bytes"],
                    "gpu_ms": round(copy["gpu_ms"], 3),
                    "host_ms": round(copy["host_ms"], 3),
                    "op": copy["ops"].most_common(1)[0][0],
                }
                for (phase, kind), copy in sorted(
                    copies.items(), key=lambda item: -item[1]["gpu_ms"] - item[1]["host_ms"]
                )
            ],
            "kernels": table,
            "tail": {
                "kernels": len(cut),
                "calls": sum(calls for calls, _ in outside.values()),
                "gpu_ms": round(sum(time for _, time in outside.values()), 3),
                "share_wall": round(sum(time for _, time in outside.values()) * 1e3 / wall, 4),
                "share_busy": round(
                    sum(time for _, time in outside.values()) * 1e3 / max(exclusive_total, 1e-9), 4
                ),
                "largest_ms": round(
                    max((sum(row["ms"] for _, row in parts) for _, parts in cut), default=0.0), 3
                ),
                "phases": [
                    {"phase": phase, "calls": calls, "gpu_ms": round(time, 3), "floor_ms": None}
                    for phase, (calls, time) in sorted(outside.items(), key=lambda item: -item[1][1])
                ],
            },
            "small_kernels": {
                "under_us": SMALL,
                "kernels": len(small),
                "calls": sum(calls for calls, _ in small.values()),
                "calls_share": round(sum(calls for calls, _ in small.values()) / max(len(self.device), 1), 4),
                "calls_per_s": round(sum(calls for calls, _ in small.values()) * 1e6 / wall, 1),
                "gpu_ms": round(sum(time for _, time in small.values()), 3),
                "share_wall": round(sum(time for _, time in small.values()) * 1e3 / wall, 4),
                "share_busy": round(
                    sum(time for _, time in small.values()) * 1e3 / max(exclusive_total, 1e-9), 4
                ),
                "largest": [
                    {"symbol": symbol, "calls": calls, "gpu_ms": round(time, 3)}
                    for symbol, (calls, time) in sorted(small.items(), key=lambda item: -item[1][1])[:5]
                ],
            },
            "blocks": [
                {
                    "t_ms": round(index * wall / BLOCKS / 1e3, 3),
                    "gpu_ms": {phase: round(time, 3) for phase, time in block["gpu_ms"].most_common()},
                    "steps": dict(block["steps"]),
                }
                for index, block in enumerate(timeline)
            ],
        }

    def replayed(self, capture):
        launched = sorted(
            (capture.launch[correlation][1], symbol, capture.ops.get(external), end - start)
            for start, end, symbol, _, correlation, external in capture.device
            if correlation in capture.launch
        )
        names = [symbol for _, symbol, _, _ in launched]
        found, missed = collections.defaultdict(collections.Counter), set()
        for sequence, graph in self.graphs.items():
            size, launches = len(sequence), sum(graph["launches"].values())
            passes = [
                offset
                for offset in range(len(names) - size + 1)
                if names[offset] == sequence[0] and tuple(names[offset : offset + size]) == sequence
            ]
            if not passes:
                missed.update((phase, symbol) for phase in graph["launches"] for symbol in sequence)
                continue
            best = min(
                passes,
                key=lambda offset: sum(
                    abs(
                        math.log(
                            max(graph["us"][index] / launches, 0.01) / max(launched[offset + index][3], 0.01)
                        )
                    )
                    for index in range(size)
                ),
            )
            for index, symbol in enumerate(sequence):
                for phase, count in graph["launches"].items():
                    found[(phase, symbol)][launched[best + index][2]] += count
        return {key: cases for key, cases in found.items() if key not in missed}

    @staticmethod
    def floors(ranks):
        shared = set(ranks[0]).intersection(*ranks[1:]) if len(ranks) > 1 else ()
        return {
            key: sum(map(min, *(rank[key] for rank in ranks))) / 1e3
            for key in shared
            if len({len(rank[key]) for rank in ranks}) == 1
        }


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="+", type=Path)
    parser.add_argument(
        "--graph-capture", type=Path, help="trace of the graph-capture pass, recorded with shapes"
    )
    parser.add_argument("--output", type=Path, help="write the full reduction here as JSON")
    parser.add_argument(
        "--top", type=int, default=20, help="kernels kept and host activities printed per trace"
    )
    args = parser.parse_args()
    for path in [*args.traces, *filter(None, [args.graph_capture])]:
        if not path.is_file():
            parser.error(f"trace not found: {path}")
    capture = Trace(args.graph_capture) if args.graph_capture else None
    captured = collections.defaultdict(collections.Counter)
    for _, _, symbol, _, _, external in capture.device if capture else ():
        if external in capture.ops:
            captured[symbol][capture.ops[external]] += 1
    reductions, ranks, replays = [], [], []
    for path in args.traces:
        trace = Trace(path)
        reductions.append(trace.reduce(args.top))
        ranks.append(trace.calls)
        replays.append(trace.replayed(capture) if capture else {})
    floors = Trace.floors(ranks)
    for reduction, replayed, calls in zip(reductions, replays, ranks):
        reduction["ranks"] = len(reductions)
        table = {kernel["symbol"] for kernel in reduction["kernels"]}
        for part in reduction["tail"]["phases"]:
            keys = [key for key in calls if key[0] == part["phase"] and key[1] not in table]
            if keys and all(key in floors for key in keys):
                part["floor_ms"] = round(sum(floors[key] for key in keys), 3)
        for kernel in reduction["kernels"]:
            own = [
                {
                    **{key: case[key] for key in ("op", "input_dims", "input_types")},
                    "phase": part["phase"],
                    "phase_calls": case["calls"],
                }
                for part in kernel["phases"]
                for case in part["cases"]
            ]
            for part in kernel["phases"]:
                floor = floors.get((part["phase"], kernel["symbol"]))
                part["floor_ms"] = floor if floor is None else round(floor, 3)
                if not part["cases"] and not captured[kernel["symbol"]] and own:
                    part["cases_from"] = "another phase of this trace, by kernel name"
                    part["cases"] = own[:8]
                if part["cases"] or not captured[kernel["symbol"]]:
                    continue
                cases = replayed.get((part["phase"], kernel["symbol"]), {})
                if any(cases):
                    part["cases_from"] = "graph capture, by position in the replayed graph"
                    part["cases"] = [
                        {
                            "op": case[0],
                            "input_dims": json.loads(case[1]),
                            "input_types": json.loads(case[2]),
                            "calls": calls,
                        }
                        for case, calls in cases.most_common(8)
                        if case
                    ]
                else:
                    part["cases_from"] = "graph capture, every captured case"
                    part["cases"] = [
                        {
                            "op": case[0],
                            "input_dims": json.loads(case[1]),
                            "input_types": json.loads(case[2]),
                            "capture_calls": calls,
                        }
                        for case, calls in captured[kernel["symbol"]].most_common(8)
                    ]
    if args.output:
        args.output.write_text(json.dumps({"traces": reductions}, indent=1) + "\n")
    for r in reductions:
        check = r["integrity"]
        if not check["device_events"]:
            print(
                f"== {r['trace']}: wall {r['wall_ms']} ms, host activity alone: no device events, so no kernel, "
                f"no launch and no GPU-idle time; {sum(p['steps'] or 0 for p in r['phases'])} spans of "
                f"{len(r['phases'])} strata"
            )
            continue
        print(
            f"== {r['trace']}: wall {r['wall_ms']} ms, GPU busy {r['busy_share']:.1%}, idle "
            f"{r['gpu_idle_ms']} ms; {check['device_events']} device events on {check['streams']} stream(s), "
            f"launch recorded {check['launch_recorded_share']:.1%}, graph replay "
            f"{check['graph_replay_share']:.1%}, same-stream overlap {check['overlap_ms']} ms "
            f"({check['overlap_share_of_raw']:.1%} of raw kernel time)"
        )
    first = reductions[0]
    print(
        _table(
            f"phases of {first['trace']} (gpu_ms: device time of kernels launched in the phase; period_ms: "
            "median start to start of its steps; slot_ms: to the start of the next span)",
            (
                "phase",
                "steps",
                "host_ms",
                "fastest_ms",
                "period_ms",
                "slot_ms",
                "gpu_ms",
                "%wall",
                "detail min/median/max",
            ),
            [
                (
                    p["phase"],
                    p["steps"] or "",
                    p["host_ms"] or "",
                    p["fastest_ms"] or "",
                    p["period_ms"] or "",
                    p["slot_ms"] or "",
                    p["gpu_ms"],
                    f"{p['share_wall']:.1%}",
                    " ".join(f"{k}={v[0]}/{v[1]}/{v[2]}" for k, v in p["detail"].items()),
                )
                for p in first["phases"]
            ],
        )
    )
    if not first["integrity"]["device_events"]:
        for row in first["stretches"][:5]:
            print(
                f"-- {row['ms']} ms uninterrupted under {row['host'][:60]} ({row['category']}) in {row['phase']}, "
                f"at {row['at_ms']} ms"
            )
        return
    print(
        _table(
            "launching host thread while the GPU is idle",
            ("host activity", "category", "ms", "%wall"),
            [
                (h["host"][:70], h["category"], h["ms"], f"{h['share_wall']:.1%}")
                for h in first["host_during_gpu_idle"][: args.top]
            ],
        )
    )
    for row in first["stretches"][:3]:
        print(
            f"-- the GPU idle for {row['ms']} ms without a break under {row['host'][:60]} ({row['category']}) in "
            f"{row['phase']}, at {row['at_ms']} ms"
        )
    print(
        _table(
            "runtime calls on that thread (host time; a *Synchronize or blocking copy is a wait for the GPU)",
            ("call", "calls", "host_ms"),
            [(c["name"], c["calls"], c["host_ms"]) for c in first["runtime_calls"]],
        )
    )
    print(
        _table(
            "copies (host_ms: time of the launching call; a blocking copy's call waits for the device)",
            ("phase", "kind", "calls", "bytes", "gpu_ms", "host_ms", "op"),
            [
                (t["phase"], t["kind"], t["calls"], t["bytes"], t["gpu_ms"], t["host_ms"], t["op"] or "")
                for t in first["transfers"][: args.top]
            ],
        )
    )
    rows = []
    for k in first["kernels"]:
        part, known = k["phases"][0], [p for p in k["phases"] if p["floor_ms"] is not None]
        rows.append(
            (
                k["kernel"][:60],
                k["calls"],
                k["gpu_ms"],
                f"{k['share_wall']:.1%}",
                f"{k['share_busy']:.1%}",
                f"{sum(p['floor_ms'] for p in known) / sum(p['gpu_ms'] for p in known):.0%}" if known else "",
                part["phase"] + (f" (+{len(k['phases']) - 1})" if len(k["phases"]) > 1 else ""),
                f"{part['mean_us']} "
                + ("[{}, {}]".format(*part["mean_us_ci95"]) if part["mean_us_ci95"] else "[too few blocks]"),
                part["launch"],
                (part["cases"][0]["op"] + ("*" if "cases_from" in part else "")) if part["cases"] else "",
            )
        )
    print(
        _table(
            "kernels by exclusive device time over every phase (floor: the fastest rank's share of it, call "
            "by call; phase: where most of it is, +N more in the JSON; op*: not recorded in this phase, see "
            "cases_from)",
            (
                "kernel",
                "calls",
                "gpu_ms",
                "%wall",
                "%busy",
                "floor",
                "phase",
                "mean_us [95% interval]",
                "launch",
                "op",
            ),
            rows,
        )
    )
    tail, tiny = first["tail"], first["small_kernels"]
    print(
        f"-- outside the table: {tail['kernels']} kernels, {tail['calls']} calls, {tail['gpu_ms']} ms, "
        f"{tail['share_wall']:.1%} of the wall and {tail['share_busy']:.1%} of kernel time; the largest "
        f"{tail['largest_ms']} ms (--top {args.top})"
    )
    print(
        f"-- calls under {tiny['under_us']:.0f} us, in or out of the table: {tiny['calls']} of {tiny['kernels']} "
        f"kernels, {tiny['calls_share']:.1%} of device events, {tiny['calls_per_s']:.0f} per second, "
        f"{tiny['gpu_ms']} ms, {tiny['share_busy']:.1%} of kernel time"
    )
    for row in first["idle_on_other_threads"][:5]:
        print(
            f"-- during idle the launching thread leaves unnamed, thread {row['tid']} had {row['host']} "
            f"({row['category']}) open for {row['ms']} ms"
        )
    print(f"-- {first['unseen']}")
    if len(reductions) > 1:
        print(
            _table(
                "ranks",
                ("trace", "busy", "top kernel and its %wall"),
                [
                    (
                        r["trace"],
                        f"{r['busy_share']:.1%}",
                        f"{r['kernels'][0]['kernel'][:40]} {r['kernels'][0]['share_wall']:.1%}",
                    )
                    for r in reductions
                    if r["kernels"]
                ],
            )
        )


if __name__ == "__main__":
    main()
