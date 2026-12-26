"""A sample on disk: which files belong to which phase, and what one trace file holds.

A sample is data from somewhere else: nothing in it is run or imported, and a name it gives (or a link in it) that
leads outside its folder is not read.

Three layouts are read: the worker's ``profile`` output (manifest.json, traces/, results.json), a folder with a
capture.json ({"workload": id, "loads": [{"name": phase, "traces": [...]}], "stacks": [...]}), and the eager two-window
capture (manifest.json with "graph_mode": "eager" and windows of kind "timed" and "stacks": each phase is recorded
twice on one server, once for its kernel times without Python stacks and once for stacks and shapes).
"""

import bisect
import collections
import gzip
import json
import os
import re
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from trace_count import upstream  # noqa: E402

# the step parser of the repository's op census
steps_of = upstream()

FRAME = re.compile(r"^(.*)\((\d+)\): (.+)$")
# the kernel cache's directory of a launch names the kernel by the hash of its sources
CACHED = re.compile(r"/aklr-kernels/\w+/_aklr_\w+?_([0-9a-f]{16})/")
PACKAGES = ("aklr", "aiter", "sglang", "vllm")
# the engines among them: every list of frameworks in this directory is read from here
FRAMEWORKS = tuple(p for p in PACKAGES if p not in ("aklr", "aiter"))
PHASES = ("prefill", "decode")
# A frame that was already running when the profiler started is recorded at the line it was executing. Such frames
# start with the trace; a frame entered later must be recorded at its function's first line.
ALREADY_RUNNING_US = 1000.0
# what the readers of a sample open by a name of their own, beside the traces its listing names
OPENED_BY_NAME = (
    "results.json",
    "manifest.json",
    "capture.json",
    "sources.json",
    "measured.json",
    "client/dry-run/result.json",
    "route_attrs",
    "route_attrs/route_attrs.*.json",
    "**/preflight/runtime_check.json",
    "processes",
    "processes/process.*.json",
    "**/server.log",
)


class Unreadable(Exception):
    """The folder or one of its files cannot be read as a sample."""


@dataclass
class Sample:
    root: Path
    layout: str  # "manifest", "capture" or "eager"
    workload: str | None
    requests_in_flight: int | None
    traces: dict  # {phase: [{"path", "rank" or None, "bytes" or None, "kernels" or None, "steps" or None}]}
    captures: list  # [{"path", "bytes" or None}]
    window_steps: dict  # {phase: steps the profiler was asked for}
    results: dict | None  # the worker's results.json
    # the eager layout alone: ``traces`` holds the timing windows, ``evidence`` the windows with stacks and shapes
    evidence: dict = field(default_factory=dict)  # as ``traces``
    eager: dict | None = (
        None  # {"windows": {(phase, kind): the manifest's used window}, "prefill": its request record}
    )


def inside(root, name):
    """``root / name``, the file a name of the sample's stands for; Unreadable when following its links leads outside
    the sample's folder."""
    path = Path(root) / name
    try:
        held = path.resolve().is_relative_to(Path(root).resolve())
    except (OSError, RuntimeError, ValueError) as error:  # a loop of links, or no file name at all
        raise Unreadable(f"{name}: {type(error).__name__}: {error}") from error
    if not held:
        raise Unreadable(f"{name}: leads outside the sample's folder, and is not read")
    return path


def leaving(capture_dir, directory):
    """A source directory that lies in the sample is part of it: the first path, the directory itself or one under it,
    that leads outside the sample's folder, or None. A directory outside the sample is the caller's own choice."""
    root, given = Path(capture_dir).resolve(), Path(os.path.abspath(directory))
    stated = given.is_relative_to(root) or given.is_relative_to(os.path.abspath(capture_dir))
    if not stated and not given.resolve().is_relative_to(root):
        return None
    if not given.resolve().is_relative_to(root):
        return given
    for base, folders, files in os.walk(given.resolve()):
        for name in [*folders, *files]:
            path = Path(base) / name
            if path.is_symlink() and not path.resolve().is_relative_to(root):
                return path
    return None


def _json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise Unreadable(f"{path.name}: {type(error).__name__}: {error}") from error


def load(folder):
    try:
        return _load(folder)
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
    ) as error:  # a field that is not there or of another kind
        raise Unreadable(f"the sample's listing cannot be read: {type(error).__name__}: {error}") from error


def _load(folder):
    root = Path(folder).resolve()
    if not root.is_dir():
        raise Unreadable(f"{folder} is not a folder")
    for pattern in OPENED_BY_NAME:
        for found in root.glob(pattern):
            inside(root, found.relative_to(root))
    results = _json(root / "results.json") if (root / "results.json").is_file() else None
    traces = collections.defaultdict(list)
    if (root / "manifest.json").is_file():
        said = _json(root / "manifest.json")
        if any("kind" in w for w in said.get("windows") or []):
            if said.get("graph_mode") != "eager":
                raise Unreadable(
                    f"manifest.json: windows of two kinds in graph mode {said.get('graph_mode')!r}: the two "
                    "windows are read from an eager capture alone"
                )
            return _eager(root, said, results)
        for t in said.get("traces") or []:
            traces[t.get("phase")].append(
                {
                    "path": inside(root, t["file"]),
                    "rank": t.get("rank"),
                    "bytes": t.get("bytes"),
                    "kernels": t.get("kernels"),
                    "steps": t.get("steps"),
                }
            )
        captures = [
            {"path": inside(root, g["file"]), "bytes": g.get("bytes")}
            for g in said.get("graph_captures") or []
        ]
        windows = {w["phase"]: w["steps"] for w in said.get("windows") or []}
        return Sample(
            root,
            "manifest",
            said.get("workload"),
            said.get("requests_in_flight"),
            dict(traces),
            captures,
            windows,
            results,
        )
    if (root / "capture.json").is_file():
        said = _json(root / "capture.json")
        for one in said.get("loads") or []:
            traces[one.get("name")] += [
                {"path": inside(root, p), "rank": None, "bytes": None, "kernels": None, "steps": None}
                for p in one.get("traces") or []
            ]
        captures = [{"path": inside(root, p), "bytes": None} for p in said.get("stacks") or []]
        return Sample(
            root,
            "capture",
            said.get("workload"),
            said.get("requests_in_flight"),
            dict(traces),
            captures,
            dict(said.get("window_steps") or {}),
            results,
        )
    raise Unreadable(f"{root} holds neither manifest.json nor capture.json")


def _eager(root, said, results):
    """Only the windows the manifest marks as used are read: a window captured again replaces its first attempt."""
    traces, evidence, windows = collections.defaultdict(list), collections.defaultdict(list), {}
    for window in said["windows"]:
        if not window.get("used"):
            continue
        phase, kind = window.get("phase"), window.get("kind")
        if kind not in ("timed", "stacks"):
            raise Unreadable(f"manifest.json: window {window.get('window')} is of no known kind")
        if (phase, kind) in windows:
            raise Unreadable(f"manifest.json: two {kind} windows of {phase} are marked used")
        windows[phase, kind] = window
        for t in window.get("traces") or []:
            rank = re.search(r"_rank(\d+)", Path(t["file"]).name)
            steps = None
            if t.get("steps") is not None:
                steps = dict(
                    collections.Counter(
                        found["stage"] for step in t["steps"] if (found := steps_of.parse_step(step["name"]))
                    )
                )
            (traces if kind == "timed" else evidence)[phase].append(
                {
                    "path": inside(root, t["file"]),
                    "rank": int(rank[1]) if rank else None,
                    "bytes": t.get("bytes"),
                    "kernels": t.get("kernels"),
                    "steps": steps,
                }
            )
    prefill = said.get("prefill") or {}
    asked = {
        "decode": (said.get("profiler") or {}).get("decode_steps_per_window"),
        "prefill": prefill.get("count"),
    }
    window_steps = {phase: asked.get(phase) for phase, _ in windows}
    return Sample(
        root,
        "eager",
        said.get("workload"),
        said.get("requests_in_flight"),
        dict(traces),
        [],
        window_steps,
        results,
        dict(evidence),
        {"windows": windows, "prefill": prefill},
    )


def capture_phase(path):
    """Which phase's graphs a capture trace recorded, by the runner's name."""
    name = path.name.lower()
    return "prefill" if "prefill" in name or "piecewise" in name else "decode"


def capture_size(path):
    """(runner, batch size) a capture trace's file name says, or None."""
    # a size in tokens (num_tokens_) is not told by a step's batch, so those captures are all read
    m = re.match(r"(\w+?)_bs_(\d+)", path.name)
    return (m[1], int(m[2])) if m else None


def captures_for(sample, phase, batches):
    """The capture traces to read for a phase: for every replayed batch size the captured size that serves it (the
    smallest one that holds it), of one rank -- the ranks record the same calls."""
    mine = [c["path"] for c in sample.captures if capture_phase(c["path"]) == phase]
    ranks = {p: int(m[1]) if (m := re.search(r"rank(\d+)", p.name)) else 0 for p in mine}
    if ranks:
        low = min(ranks.values())
        mine = [p for p in mine if ranks[p] == low]
    sized = collections.defaultdict(list)
    other = []
    for p in mine:
        size = capture_size(p)
        if size:
            sized[size].append(p)
        else:
            other.append(p)
    chosen = list(other)
    for runner in sorted({r for r, _ in sized}):
        have = sorted(n for r, n in sized if r == runner)
        for batch in sorted(batches):
            fits = [n for n in have if n >= batch]
            if fits:
                chosen += [p for p in sized[runner, fits[0]] if p not in chosen]
    return chosen


def read_events(path):
    """(events, metadata); Unreadable for a file that is cut short or is no trace."""
    path = Path(path)
    try:
        with gzip.open(path, "rb") if path.name.endswith(".gz") else open(path, "rb") as f:
            data = json.loads(f.read())
    except (OSError, EOFError, zlib.error, ValueError) as error:
        raise Unreadable(f"{type(error).__name__}: {str(error)[:160]}") from error
    if isinstance(data, list):
        return data, {}
    if not isinstance(data, dict) or not isinstance(data.get("traceEvents"), list):
        raise Unreadable("no traceEvents list")
    return data.pop("traceEvents"), data


def synthesized(function):
    """A frame of code the interpreter made itself, so no source line names it: lambdas, comprehensions, module bodies
    and, from Python 3.14, a function's annotations (PEP 649)."""
    return function.startswith("<") or function.split(".")[-1] == "__annotate__"


def package_path(path):
    """(package, path from the package's root) of a frame's file, or None. torch's own files are not one of these."""
    parts = Path(path).parts
    if "torch" in parts:
        return None
    found = next((p for p in PACKAGES if p in parts), None)
    if found is None:
        return None
    at = max(i for i, p in enumerate(parts) if p == found)
    return found, "/".join(parts[at:])


# the names SGLang gives the speculative stages that run the draft model
DRAFT_SPANS = ("draft", "draft_extend")


@dataclass
class Facts:
    """What one trace file holds, as far as the completeness check asks."""

    rank: int | None = None
    world: int | None = None
    with_stack: bool = False
    record_shapes: bool = False
    kernels: int = 0
    steps: list = field(default_factory=list)  # (start us, stage, batch, tokens, framework)
    draft_spans: int = (
        0  # SGLang's spans around a draft model's work, which a graph replay leaves without a step
    )
    frames: dict = field(
        default_factory=dict
    )  # {(package, rel, line, function): entered after the trace began}
    hashes: set = field(default_factory=set)  # hashes of the AKLR kernel packages whose frames ran
    python_events: int = 0
    shaped: int = 0  # events that carry argument shapes
    graph_launches: int = 0
    replays: collections.Counter = field(default_factory=collections.Counter)  # {((kernel, n), ...): times}
    launched: collections.Counter = field(
        default_factory=collections.Counter
    )  # launches a runtime call names
    stacked: set = field(default_factory=set)  # kernels with at least one launch inside a Python frame
    time_us: collections.Counter = field(default_factory=collections.Counter)  # GPU kernel time by name
    # graph launches by what the GPU recorded of them (a kernel; copies or sets alone; nothing), each by place:
    # (stage, phase, graph launches of the step, which of them), or None outside every step; and kernel launches
    # without a record, by (stage, phase) or None
    graph_recorded: collections.Counter = field(default_factory=collections.Counter)
    graph_copies: collections.Counter = field(default_factory=collections.Counter)
    graph_unrecorded: collections.Counter = field(default_factory=collections.Counter)
    kernel_unrecorded: collections.Counter = field(default_factory=collections.Counter)


def already_on_the_stack(python):
    """The ids of the events that may stand for frames already running when their thread began to be traced: the
    profiler writes a thread's open stack first, outermost outwards in, each inside the one before and at the line it
    is on, and that can take milliseconds. So it is each thread's first event, the first event within it, and so on."""
    threads = collections.defaultdict(list)
    for e in python:
        threads[e.get("pid"), e.get("tid")].append(e)
    found = set()
    for events in threads.values():
        events.sort(key=lambda e: (e["ts"], -e.get("dur", 0)))
        above = None
        for e in events:
            end = e["ts"] + e.get("dur", 0)
            if above is not None and not (e["ts"] < above and end <= above + 0.002):
                break
            found.add(id(e))
            above = end
    return found


def launch_records(marks, runtime, kernels, copies):
    """(graph launches with a GPU kernel, with copies or sets alone, with nothing; kernel launches without a record),
    each counted by the step it was launched in. ``marks``: {thread: [(start, end, parsed step name)]}; ``kernels``,
    ``copies``: the correlations that have such a record."""
    steps, spans = [], collections.defaultdict(list)  # thread -> [(start, end, Step)]
    for start, end, thread, parsed in sorted(
        ((s, e, t, p) for t, mine in marks.items() for s, e, p in mine), key=lambda m: m[0]
    ):
        steps.append(steps_of.Step(index=len(steps), cpu_start=start, **parsed))
        spans[thread].append((start, end, steps[-1]))
    steps_of.assign_phases(steps)
    begun = {thread: [s[0] for s in mine] for thread, mine in spans.items()}

    def step_at(launch):
        thread = launch.get("pid"), launch.get("tid")
        i = bisect.bisect_right(begun.get(thread, []), launch["ts"]) - 1
        return spans[thread][i][2] if i >= 0 and launch["ts"] <= spans[thread][i][1] else None

    graphs, unrecorded = collections.defaultdict(list), collections.Counter()
    for correlation, launch in runtime.items():
        name = launch.get("name", "")
        if "GraphLaunch" in name:
            step = step_at(launch)
            graphs[step and step.index].append((launch["ts"], correlation))
        elif correlation not in kernels and steps_of.KERNEL_LAUNCH.search(name):
            step = step_at(launch)
            unrecorded[step and (step.stage, step.phase)] += 1
    with_kernel, copied, nothing = collections.Counter(), collections.Counter(), collections.Counter()
    for index, mine in graphs.items():
        for place, (_, correlation) in enumerate(sorted(mine)):
            key = None if index is None else (steps[index].stage, steps[index].phase, len(mine), place)
            held = with_kernel if correlation in kernels else copied if correlation in copies else nothing
            held[key] += 1
    return with_kernel, copied, nothing, unrecorded


def facts_of(path):
    events, meta = read_events(path)
    info = meta.get("distributedInfo") or {}
    out = Facts(
        rank=info.get("rank"),
        world=info.get("world_size"),
        with_stack=bool(meta.get("with_stack")),
        record_shapes=bool(meta.get("record_shapes")),
    )
    runtime, spans, kernel_events, python = {}, collections.defaultdict(list), [], []
    copies = set()  # correlations with a GPU copy or set
    marks = collections.defaultdict(list)  # (pid, tid) -> the step annotations
    for e in events:
        cat, args = e.get("cat"), e.get("args") or {}
        if cat == "kernel":
            kernel_events.append(e)
        elif cat in ("gpu_memcpy", "gpu_memset"):
            copies.add(args.get("correlation"))
        elif cat in ("cuda_runtime", "cuda_driver"):
            if "correlation" in args:
                runtime[args["correlation"]] = e
        elif cat == "python_function" and e.get("ph") == "X":
            python.append(e)
            spans[e.get("pid"), e.get("tid")].append((e["ts"], e["ts"] + e.get("dur", 0)))
        if e.get("ph") == "X" and (step := steps_of.step_of(e)) and cat == "user_annotation":
            out.steps.append((e["ts"], step["stage"], step["bs"], step["tokens"], step["framework"]))
            marks[e.get("pid"), e.get("tid")].append((e["ts"], e["ts"] + e.get("dur", 0), step))
        if e.get("ph") == "X" and cat == "user_annotation" and e.get("name") in DRAFT_SPANS:
            out.draft_spans += 1
        if args.get("Input Dims") is not None:
            out.shaped += 1
    del events
    out.steps.sort()
    out.kernels, out.python_events = len(kernel_events), len(python)

    began = min((e["ts"] for e in python), default=0.0)
    running = already_on_the_stack(python)
    seen = {}
    for e in python:
        name = e["name"]
        if cached := CACHED.search(name):
            out.hashes.add(cached[1])
        late = e["ts"] - began >= ALREADY_RUNNING_US and id(e) not in running
        if name in seen:
            key = seen[name]
        else:
            m = FRAME.match(name)
            where = m and not synthesized(m[3]) and package_path(m[1])
            key = seen[name] = (where[0], where[1], int(m[2]), m[3]) if where else None
        if key:
            out.frames[key] = out.frames.get(key, False) or late

    # whether a launch sits inside any Python frame of its thread: the furthest end of the frames begun before it
    reach = {}
    for key, found in spans.items():
        found.sort()
        ends, high = [], float("-inf")
        for _, end in found:
            high = max(high, end)
            ends.append(high)
        reach[key] = ([s for s, _ in found], ends)

    def inside(launch):
        starts, ends = reach.get((launch.get("pid"), launch.get("tid")), ([], []))
        i = bisect.bisect_right(starts, launch["ts"]) - 1
        return i >= 0 and ends[i] >= launch["ts"]

    graph = {c for c, e in runtime.items() if "GraphLaunch" in e.get("name", "")}
    out.graph_launches = len(graph)
    kernels = {(e.get("args") or {}).get("correlation") for e in kernel_events}
    out.graph_recorded, out.graph_copies, out.graph_unrecorded, out.kernel_unrecorded = launch_records(
        marks, runtime, kernels, copies
    )
    replayed = collections.defaultdict(collections.Counter)
    for e in kernel_events:
        name, corr = e["name"].removesuffix(".kd"), (e.get("args") or {}).get("correlation")
        out.time_us[name] += e.get("dur", 0)
        if corr in graph:
            replayed[corr][name] += 1
        elif corr in runtime and inside(runtime[corr]):
            out.stacked.add(name)
    for found in replayed.values():
        out.replays[tuple(sorted(found.items()))] += 1
    for launch in runtime.values():
        if kernel := (launch.get("args") or {}).get("kernel"):
            name = kernel.removesuffix(".kd")
            out.launched[name] += 1
            if inside(launch):
                out.stacked.add(name)
    return out
