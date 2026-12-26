"""How much of a window's kernel time that AKLR did not dispatch has readable argument shapes and types, and whether
each graph replay is the captured sequence.

    python3 -I coverage.py <trace with stacks and shapes>... [--captures <folder or files>] [--all-steps] [--json f]

The admission rule of a sample is 95% of that time. A launch is AKLR's where a frame under aklr/core/runtime/ is open
around its launch call; those are outside the count. A launch's arguments are readable where a dispatcher op or a
record around the launch call, or a kernel_shapes:: record written on its thread since the launch before, has argument
shapes with types (the rule evidence_pack.py reads arguments by). Steady steps only, unless --all-steps.

A kernel a graph replayed has no launch call of its own: it takes its stack and shapes from the graph's capture, by
position. A replay is matched only when (a) a capture holds the same number of kernel launches with the same names in
the same order and (b) the replay ran on one stream (a capture does not say which stream a launch went to). The
runtime's own copies (__amd_*) are no launches of a capture and are left out of the matching; their time, and the time
of every replay that is not matched, counts as not readable. Positions whose kernel name runs with more than one shape
in the same graph are listed. With --captures a folder, the files are those of the lowest rank at the smallest captured
size that holds each batch of the steps, per runner.

--ratios prints numbers only (no kernel, function or file of the sample): for a sample whose content the one running
this is not to see. The details go to --json.

Standard library only: it goes onto the node with the capture script, so a window short of 95% is captured again at once.
Exit 0 at or above 95% on every trace, 3 below, 2 where nothing can be counted.
"""

import argparse
import bisect
import collections
import gzip
import json
import re
import statistics
import sys
from pathlib import Path

NEEDED = 0.95
# A frame under aklr/core/runtime/ marks a launch as AKLR's, but the file that wraps vLLM's functions with AKLR's
# hooks lives there too: it is on the stack of every hooked call, those handed back to vLLM as well.
HOOK_WRAPPER = "aklr/core/runtime/_vllm_hook_registry.py"
STEP = re.compile(r"^step\[(?P<stage>[A-Z_]+)(?:.*?\bbs=(?P<bs>\d+))?")
VLLM_STEP = re.compile(r"^execute_(?:\d+_)?context_(\d+)\([^)]*\)_generation_(\d+)\(")
LAUNCH = ("cuda_runtime", "cuda_driver")
SIZED = re.compile(
    r"(\w+?)_bs_(\d+)"
)  # a size in tokens (num_tokens_) is not told by a step's batch: all read


def stage_of(name):
    if found := STEP.match(name):
        return None if found["stage"] in ("IDLE",) else found["stage"]
    if found := VLLM_STEP.match(name):
        context, generation = int(found[1]), int(found[2])
        return (
            "MIXED"
            if context and generation
            else "CONTEXT"
            if context
            else "GENERATION"
            if generation
            else None
        )
    return None


def steady_windows(events):
    """[(start, end)] of the steps of the most common stage that lasted no more than three times the median."""
    spans = sorted(
        {
            (e["ts"], e["ts"] + e.get("dur", 0), stage)
            for e in events
            if e.get("cat") == "user_annotation" and e.get("ph") == "X" and (stage := stage_of(e["name"]))
        }
    )
    if not spans:
        return []
    drafted = {"DRAFT", "VERIFY"} <= {s[2] for s in spans}
    heads = [i for i, s in enumerate(spans) if not drafted or s[2] == spans[0][2] or i == 0]
    steps = [
        (
            spans[i][0],
            spans[heads[n + 1]][0] if n + 1 < len(heads) else max(s[1] for s in spans[i:]),
            tuple(s[2] for s in spans[i : heads[n + 1] if n + 1 < len(heads) else len(spans)]),
        )
        for n, i in enumerate(heads)
    ]
    usual = collections.Counter(s[2] for s in steps).most_common(1)[0][0]
    median = statistics.median(end - start for start, end, _ in steps)
    return [(start, end) for start, end, kind in steps if kind == usual and end - start <= 3 * median]


def read(path):
    with gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb") as f:
        data = json.loads(f.read())
    return data if isinstance(data, list) else data["traceEvents"]


class Launches:
    """The launch calls of one trace and what was open or written around each."""

    def __init__(self, events):
        self.kernels, self.calls, self.spans = (
            collections.defaultdict(list),
            {},
            collections.defaultdict(list),
        )
        for e in events:
            cat, args = e.get("cat"), e.get("args") or {}
            if cat == "kernel":
                self.kernels[args.get("correlation")].append(e)
            elif cat in LAUNCH and "correlation" in args:
                self.calls[args["correlation"]] = e
            elif cat in ("cpu_op", "user_annotation", "python_function") and e.get("ph") == "X":
                self.spans[e.get("pid"), e.get("tid")].append(e)
        self.starts, self.parents, self.records = {}, {}, {}
        for key, found in self.spans.items():
            found.sort(key=lambda e: (e["ts"], -e.get("dur", 0)))
            self.starts[key] = [e["ts"] for e in found]
            above, held = self.parents.setdefault(key, []), []
            for i, e in enumerate(found):
                while held and found[held[-1]]["ts"] + found[held[-1]].get("dur", 0) < e["ts"] + e.get(
                    "dur", 0
                ):
                    held.pop()
                above.append(held[-1] if held else -1)
                held.append(i)
            self.records[key] = [
                e for e in found if e.get("cat") == "cpu_op" and e["name"].startswith("kernel_shapes::")
            ]
        self.issued = collections.defaultdict(list)
        for correlation, launch in self.calls.items():
            if correlation in self.kernels or (launch.get("args") or {}).get("kernel"):
                self.issued[launch.get("pid"), launch.get("tid")].append(launch["ts"])
        for found in self.issued.values():
            found.sort()
        self.by_external = {
            e["args"]["External id"]: e
            for found in self.spans.values()
            for e in found
            if e.get("cat") == "cpu_op" and "External id" in (e.get("args") or {})
        }

    def of(self, launch, external):
        """(dispatched by AKLR, argument shapes and types or None, any Python frame) of one launch call."""
        key = launch.get("pid"), launch.get("tid")
        found, end = self.spans.get(key, []), launch["ts"] + launch.get("dur", 0)
        i, around = bisect.bisect_right(self.starts.get(key, []), launch["ts"]) - 1, []
        while i >= 0:
            if found[i]["ts"] + found[i].get("dur", 0) >= end:
                around.append(found[i])
            i = self.parents[key][i]
        frames = [e["name"] for e in around if e.get("cat") == "python_function"]
        near = [e for e in around if e.get("cat") in ("cpu_op", "user_annotation")]
        own = self.by_external.get(external)
        if own is not None:
            near.append(own)
        issued = self.issued.get(key, [])
        at = bisect.bisect_left(issued, launch["ts"])
        after = issued[at - 1] if at else float("-inf")
        near += [e for e in self.records.get(key, []) if after < e["ts"] <= launch["ts"]]
        shapes = None
        for e in near:
            args = e.get("args") or {}
            dims, types = args.get("Input Dims"), args.get("Input type")
            if dims and types and any(dims) and any(types):
                shapes = json.dumps([dims, types])
                break
        by_aklr = any("aklr/core/runtime/" in f and HOOK_WRAPPER not in f for f in frames)
        return by_aklr, shapes, bool(frames)


def captured(path):
    """The kernel launches a graph capture recorded, in order: those named that never ran."""
    events = read(path)
    held = Launches(events)
    calls = sorted(
        (
            c
            for correlation, c in held.calls.items()
            if (c.get("args") or {}).get("kernel") and correlation not in held.kernels
        ),
        key=lambda c: c["ts"],
    )
    out = {"file": Path(path).name, "names": [], "correlations": [], "positions": [], "problem": None}
    if len({(c.get("pid"), c.get("tid")) for c in calls}) > 1:
        out["problem"] = "launches were captured on more than one thread: their order is not one sequence"
    for c in calls:
        args = c["args"]
        aklr, shapes, stacked = held.of(c, args.get("External id"))
        out["names"].append(args["kernel"].removesuffix(".kd"))
        out["correlations"].append(args.get("correlation"))
        out["positions"].append(
            {
                "aklr": aklr,
                "readable": shapes is not None,
                "stacked": stacked,
                "shape": (json.dumps(args.get("grid")), json.dumps(args.get("block")), shapes),
            }
        )
    return out


def replayed(held):
    """[(launch call, {stream: [kernel events in order]}, [the runtime's copies among them])] of a trace."""
    out = []
    for correlation, launch in sorted(held.calls.items(), key=lambda x: x[1]["ts"]):
        if "GraphLaunch" not in launch.get("name", ""):
            continue
        streams, copies = collections.defaultdict(list), []
        for k in sorted(held.kernels.get(correlation, []), key=lambda k: k["ts"]):
            if k["name"].startswith("__amd_"):
                copies.append(k)
            else:
                streams[(k.get("args") or {}).get("stream")].append(k)
        out.append((launch, streams, copies))
    return out


def match(streams, captures):
    """(the captures a replay is the sequence of, why none is)."""
    if len(streams) != 1:
        return [], f"ran on {len(streams)} streams and a capture does not say which launch went to which"
    (kernels,) = streams.values()
    names = [k["name"].removesuffix(".kd") for k in kernels]
    usable = [c for c in captures if not c["problem"]]
    if found := [c for c in usable if c["names"] == names]:
        return found, None
    if not usable:
        return [], "no capture that can be read"
    same = [c for c in usable if len(c["names"]) == len(names)]
    if not same:
        near = min(usable, key=lambda c: abs(len(c["names"]) - len(names)))
        return (
            [],
            f"no capture holds {len(names)} launches (the closest, {near['file']}, holds {len(near['names'])})",
        )
    near = min(same, key=lambda c: sum(a != b for a, b in zip(c["names"], names)))
    at = next(i for i, (a, b) in enumerate(zip(near["names"], names)) if a != b)
    return [], f"position {at} is {names[at][:80]} and {near['file']} has {near['names'][at][:80]}"


def varying_shapes(capture):
    """{kernel name: positions} of the names the graph launches with more than one shape."""
    by = collections.defaultdict(list)
    for i, (name, position) in enumerate(zip(capture["names"], capture["positions"])):
        by[name].append((i, position["shape"]))
    return {name: [i for i, _ in rows] for name, rows in by.items() if len({s for _, s in rows}) > 1}


def of_trace(path, captures=(), all_steps=False, events=None, only=None):
    """One timed trace's coverage, its graph replays matched against ``captures`` (from ``captured``). ``only``: count
    just these launches (correlation numbers), whatever step they are in."""
    events = read(path) if events is None else events
    held = Launches(events)
    windows = None if all_steps or only is not None else steady_windows(events)
    begins = [w[0] for w in windows or []]

    def steady(launch):
        if windows is None:
            return True
        i = bisect.bisect_right(begins, launch["ts"]) - 1
        return i >= 0 and launch["ts"] < windows[i][1]

    total = aklr = have = unmatched = 0.0
    lacking, stacked = collections.Counter(), False
    graphs = {"replays": 0, "matched": collections.Counter(), "unmatched": collections.Counter(), "copies": 0}
    for launch, streams, copies in replayed(held):
        if not steady(launch):
            continue
        graphs["replays"] += 1
        graphs["copies"] += len(copies)
        found, why = match(streams, captures)
        for k in copies:
            total += k.get("dur", 0.0)
            lacking[k["name"].removesuffix(".kd")] += k.get("dur", 0.0)
        kernels = sorted((k for s in streams.values() for k in s), key=lambda k: k["ts"])
        if not found:
            graphs["unmatched"][len(kernels), why] += 1
            for k in kernels:
                total += k.get("dur", 0.0)
                unmatched += k.get("dur", 0.0)
                lacking[k["name"].removesuffix(".kd")] += k.get("dur", 0.0)
            continue
        graphs["matched"][",".join(c["file"] for c in found)] += 1
        stacked = stacked or any(p["stacked"] for c in found for p in c["positions"])
        for i, k in enumerate(kernels):
            dur = k.get("dur", 0.0)
            total += dur
            positions = [c["positions"][i] for c in found]  # two graphs of one sequence: both have to say so
            if all(p["aklr"] for p in positions):
                aklr += dur
            elif all(p["readable"] for p in positions):
                have += dur
            else:
                lacking[k["name"].removesuffix(".kd")] += dur
    graph_calls = {c for c, e in held.calls.items() if "GraphLaunch" in e.get("name", "")}
    for correlation, kernels in held.kernels.items():
        launch = held.calls.get(correlation)
        if launch is None or correlation in graph_calls or not steady(launch):
            continue
        if only is not None and correlation not in only:
            continue
        for kernel in kernels:
            by_aklr, shapes, framed = held.of(launch, (kernel.get("args") or {}).get("External id"))
            stacked = stacked or framed
            dur = kernel.get("dur", 0.0)
            total += dur
            if by_aklr:
                aklr += dur
            elif shapes is not None:
                have += dur
            else:
                lacking[kernel["name"].removesuffix(".kd")] += dur
    native = total - aklr
    return {
        "trace": str(path),
        "kernel_us": round(total, 1),
        "through_aklr_us": round(aklr, 1),
        "native_us": round(native, 1),
        "native_readable_us": round(have, 1),
        "has_stacks": stacked,
        "share": have / native if native else None,
        "steady_steps": None if windows is None else len(windows),
        "graphs": {
            "replays": graphs["replays"],
            "runtime_copies": graphs["copies"],
            "matched": dict(graphs["matched"]),
            "unmatched": [
                {"kernels": n, "replays": times, "why": why}
                for (n, why), times in graphs["unmatched"].items()
            ],
            "unmatched_share_of_native": round(unmatched / native, 4) if native else None,
        },
        "lacking_share_of_native": {n: round(us / native, 4) for n, us in lacking.most_common(30)},
    }


def batches_of(traces):
    found = set()
    for path in traces:
        for e in read(path):
            if e.get("cat") == "user_annotation" and (step := STEP.match(e.get("name", ""))) and step["bs"]:
                found.add(int(step["bs"]))
    return found


def choose(files, batches):
    """Of a run's many captures, those that serve the batches: per runner the smallest captured size that holds each, of
    the lowest rank; files that name no size are all read."""
    ranks = {p: int(m[1]) if (m := re.search(r"rank(\d+)", p.name)) else 0 for p in files}
    files = [p for p in files if ranks[p] == min(ranks.values())] if files else []
    sized, chosen = collections.defaultdict(list), []
    for p in files:
        if m := SIZED.match(p.name):
            sized[m[1], int(m[2])].append(p)
        else:
            chosen.append(p)
    for runner in sorted({r for r, _ in sized}):
        have = sorted(n for r, n in sized if r == runner)
        for batch in sorted(batches):
            if fits := [n for n in have if n >= batch]:
                chosen += [p for p in sized[runner, fits[0]] if p not in chosen]
    return sorted(chosen)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+", type=Path)
    ap.add_argument("--captures", nargs="+", type=Path, default=[])
    ap.add_argument("--all-steps", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--ratios", action="store_true")
    args = ap.parse_args(argv)
    files = []
    for given in args.captures:
        files += sorted(given.glob("*.json*")) if given.is_dir() else [given]
    captures = [captured(p) for p in choose(files, batches_of(args.traces))]
    said = [of_trace(path, captures, args.all_steps) for path in args.traces]
    graphs = [
        {
            "file": c["file"],
            "launches": len(c["names"]),
            "problem": c["problem"],
            "positions_with_varying_shape": sum(map(len, varying_shapes(c).values())),
            "names_with_varying_shape": varying_shapes(c),
        }
        for c in captures
    ]
    if args.json:
        with open(args.json, "w") as out:
            json.dump({"needed": NEEDED, "traces": said, "captures": graphs}, out, indent=1)
    worst = 0
    if args.ratios:
        for number, row in enumerate(said):
            if not row["has_stacks"] or row["share"] is None:
                print(f"trace {number}: nothing to count")
                return 2
            g = row["graphs"]
            print(
                f"trace {number}: readable {row['share']:.6f} replays {g['replays']} matched "
                f"{sum(g['matched'].values())} unmatched_share {g['unmatched_share_of_native'] or 0:.4f}"
            )
            worst = max(worst, 3 if row["share"] < NEEDED else 0)
        print(
            f"captures {len(graphs)} unusable {sum(bool(c['problem']) for c in graphs)} "
            f"positions_with_varying_shape {sum(c['positions_with_varying_shape'] for c in graphs)}"
        )
        return worst
    for row in said:
        if not row["has_stacks"] or row["share"] is None:
            print(
                f"{Path(row['trace']).name}: nothing to count "
                f"({'no Python stacks' if not row['has_stacks'] else 'no kernel'})"
            )
            return 2
        g = row["graphs"]
        missing = ", ".join(f"{n} {s:.1%}" for n, s in list(row["lacking_share_of_native"].items())[:8])
        replays = (
            f"; {sum(g['matched'].values())} of {g['replays']} replays match a capture by position, "
            f"unmatched {g['unmatched_share_of_native']:.1%}"
            if g["replays"]
            else ""
        )
        print(
            f"{Path(row['trace']).name}: {row['share']:.4%} of {row['native_us'] / 1000:.1f} ms not dispatched by "
            f"AKLR has readable arguments (AKLR: {row['through_aklr_us'] / 1000:.1f} ms){replays}"
            f"{'; lacking: ' + missing if missing else ''}"
        )
        for u in g["unmatched"]:
            print(f"  unmatched: {u['replays']} replays of {u['kernels']} kernels: {u['why']}")
        worst = max(worst, 3 if row["share"] < NEEDED else 0)
    for c in graphs:
        print(
            f"capture {c['file']}: {c['launches']} launches, {c['positions_with_varying_shape']} positions of "
            f"{len(c['names_with_varying_shape'])} names run with more than one shape"
            + (f"; NOT USABLE: {c['problem']}" if c["problem"] else "")
        )
    return worst


if __name__ == "__main__":
    sys.exit(main())
