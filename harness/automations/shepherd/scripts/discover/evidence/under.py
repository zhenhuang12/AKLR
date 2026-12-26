"""items[].under: for each framework function on a hot spot's stacks, what each of its calls ran.

A call is one python_function event of a function of SGLang or vLLM, told apart by its time: nesting is read from the
times of one thread's frames. Only counts are written; a call whose counts may be short says why in "incomplete".
"""

import bisect
import collections
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import capture  # noqa: E402
import untool  # noqa: E402

ROUNDING = 0.002  # microseconds: two frames that end in the same nanosecond may differ by a rounding


class Frame:
    __slots__ = ("ts", "end", "parent", "package", "rel", "line", "function")

    def __init__(self, ts, end, package, rel, line, function):
        self.ts, self.end, self.parent = ts, end, None
        self.package, self.rel, self.line, self.function = package, rel, line, function


def what_is(name, seen):
    if name not in seen:
        m = capture.FRAME.match(name)
        where = m and capture.package_path(m[1])
        seen[name] = (where[0], where[1], int(m[2]), m[3]) if where else (None, None, None, name)
    return seen[name]


def nest(frames):
    """Set each frame's caller from the times; ``frames`` are one thread's."""
    running = []
    for f in sorted(frames, key=lambda f: (f.ts, -f.end)):
        while running and (running[-1].end <= f.ts or running[-1].end < f.end - ROUNDING):
            running.pop()
        f.parent = running[-1] if running else None
        running.append(f)


def read(events):
    """({thread: frames by start}, [(thread, ts, kernel, innermost frame or None)], (first, last) of the frames)."""
    events = untool.strip(events)
    threads, seen = collections.defaultdict(list), {}
    kernels = {
        (e.get("args") or {}).get("correlation"): e["name"] for e in events if e.get("cat") == "kernel"
    }
    launches = []
    for e in events:
        if e.get("cat") == "python_function" and e.get("ph") == "X":
            package, rel, line, function = what_is(e["name"], seen)
            threads[e.get("pid"), e.get("tid")].append(
                Frame(e["ts"], e["ts"] + e.get("dur", 0), package, rel, line, function)
            )
        elif e.get("cat") in ("cuda_runtime", "cuda_driver") and "GraphLaunch" not in e.get("name", ""):
            args = e.get("args") or {}
            name = kernels.get(args.get("correlation")) or args.get("kernel")
            if name:
                launches.append(((e.get("pid"), e.get("tid")), e["ts"], name.removesuffix(".kd")))
    for found in threads.values():
        nest(found)
    starts = {k: [f.ts for f in sorted(v, key=lambda f: (f.ts, -f.end))] for k, v in threads.items()}
    ordered = {k: sorted(v, key=lambda f: (f.ts, -f.end)) for k, v in threads.items()}
    out = []
    for thread, ts, kernel in launches:
        frame = None
        if thread in ordered:
            i = bisect.bisect_right(starts[thread], ts) - 1
            frame = ordered[thread][i] if i >= 0 else None
            while frame is not None and frame.end < ts:
                frame = frame.parent
        out.append((thread, ts, kernel, frame))
    spans = [(f.ts, f.end) for v in threads.values() for f in v]
    bounds = (min(a for a, _ in spans), max(b for _, b in spans)) if spans else (0.0, 0.0)
    return ordered, out, bounds


def dotted(frame):
    module = frame.rel.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
    return f"{module}.{frame.function}"


def calls_of(events):
    """{frame of a framework function: {"launches": [kernel], "outside": [kernel], "aiter": [name], "why": [..]}} for
    every call with a launch under it."""
    threads, launches, (first, last) = read(events)
    calls = {}

    def held(frame):
        if frame not in calls:
            calls[frame] = {"launches": [], "outside": [], "aiter": [], "why": set()}
            if frame.ts - first < capture.ALREADY_RUNNING_US:
                calls[frame]["why"].add("the call was already running when the trace began")
        return calls[frame]

    for _, _, kernel, frame in launches:
        through_aiter = False
        while frame is not None:
            if frame.package in capture.FRAMEWORKS and not capture.synthesized(frame.function):
                call = held(frame)
                call["launches"].append(kernel)
                if not through_aiter:
                    call["outside"].append(kernel)
            through_aiter = through_aiter or frame.package == "aiter"
            frame = frame.parent
    # the outermost aiter frames under each call, whether or not they launched anything
    for frames in threads.values():
        for frame in frames:
            if frame.package != "aiter" or capture.synthesized(frame.function):
                continue
            above = frame.parent
            while above is not None and above.package != "aiter":
                if above in calls:
                    calls[above]["aiter"].append(dotted(frame))
                above = above.parent
    # a launch on another thread, with no Python around it, while the call ran cannot be told to be its own or not
    bare = sorted(ts for thread, ts, _, frame in launches if frame is None)
    for frame, call in calls.items():
        i = bisect.bisect_left(bare, frame.ts)
        if i < len(bare) and bare[i] <= frame.end:
            call["why"].add("a kernel was launched with no Python stack while the call ran (another thread?)")
    return calls


def spread(values):
    return {"min": min(values), "max": max(values)}


def of_items(traces, items, source):
    """{item id: under}. ``items``: {id: traced kernel name}; ``source``: {package: evidence_pack.Source} for the
    qualified name and the def line of a function."""
    groups = collections.defaultdict(list)  # (item, rel, qualified, def line) -> calls
    for path in traces:
        events, _ = capture.read_events(path)
        calls = calls_of(events)
        del events
        wanted = {name: item for item, name in items.items()}
        for frame, call in calls.items():
            for name in set(call["launches"]) & set(wanted):
                qualified, def_line = place(source.get(frame.package), frame)
                groups[wanted[name], frame.rel, qualified, def_line].append(call)
    out = collections.defaultdict(list)
    for (item, rel, qualified, def_line), calls in sorted(
        groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][3] or 0)
    ):
        row = {
            "file": rel,
            "function": qualified,
            "def_line": def_line,
            "calls": len(calls),
            "launches": spread([len(c["launches"]) for c in calls]),
            "aiter_entries": spread([len(c["aiter"]) for c in calls])
            | {"functions": sorted({n for c in calls for n in c["aiter"]})},
            "outside_aiter": spread([len(c["outside"]) for c in calls])
            | {"kernels": sorted({k for c in calls for k in c["outside"]})[:24]},
        }
        if why := sorted({w for c in calls for w in c["why"]}):
            row["incomplete"] = "; ".join(why)
        out[item].append(row)
    return out


def place(source, frame):
    """(qualified name, def line) of a frame from the source that was checked against the sample."""
    if source is not None:
        held = source.functions(frame.rel).get(frame.function.split(".")[-1], [])
        for first, _, name, def_line in held:
            if frame.line in (first, def_line):
                return name, def_line
        inside = sorted(
            (end - first, name, def_line) for first, end, name, def_line in held if first <= frame.line <= end
        )
        if inside:
            return inside[0][1], inside[0][2]
    return frame.function, None
