#!/usr/bin/env python3
"""Evidence pack: the facts about each hot spot of a sample, each with where it was read. It decides nothing.

    python3 -B evidence_pack.py --capture <folder with capture.json> --tree <AKLR checkout> \
        --framework sglang=<dir> [--framework aiter=<dir>] --out <new or empty dir> [--min-share 0.002]

Output (FORMAT.md): index.json and items/hNN.json. One item a kernel name. Nothing here names a model, an
operator or a kernel. A source whose function lines do not all match the sample's own stack frames is not read.
"""

import argparse
import ast
import bisect
import collections
import concurrent.futures
import fnmatch
import functools
import gzip
import hashlib
import json
import queue
import re
import shutil
import statistics
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
FIND = Path(__file__).resolve().parent
sys.path.append(str(FIND))
import binding  # noqa: E402
import by_function  # noqa: E402
import capture  # noqa: E402
import find  # noqa: E402
import fit  # noqa: E402
import inputs  # noqa: E402
import locate  # noqa: E402
import parallel  # noqa: E402
import routes  # noqa: E402
import takeover  # noqa: E402
import untool  # noqa: E402

FRAME = re.compile(r"^(.*)\((\d+)\): (.+)$")
PACKAGES = ("aklr", "aiter", "sglang", "vllm")
PLAIN = {
    "forward",
    "__call__",
    "wrapper",
    "_wrapped_call_impl",
    "_call_impl",
    "call",
    "run",
    "fn",
    "inner",
    "_forward",
}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_trace(path):
    with gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb") as f:
        data = json.loads(f.read())
    if isinstance(data, list):
        return untool.strip(data), {}
    return untool.strip(data.pop("traceEvents")), data


# ----------------------------------------------------------------------------------------------------------- sources


class Source:
    """One source root: which file a frame's path is, and the functions each file defines."""

    def __init__(self, label, root):
        self.label, self.root, self.parsed, self.found = label, Path(root), {}, {}
        self.usable, self.frames = True, []

    def rel(self, path):
        if path not in self.found:
            parts = [p for p in Path(path).parts if p != "/"]
            self.found[path] = next(
                (
                    "/".join(parts[i:])
                    for i, p in enumerate(parts)
                    if p == self.label and (self.root / "/".join(parts[i:])).is_file()
                ),
                None,
            )
        return self.found[path]

    def functions(self, rel):
        """{name: [(first line, last line, qualified name)]}; a decorated function starts at its first decorator."""
        if rel not in self.parsed:
            out = collections.defaultdict(list)
            try:
                tree = ast.parse((self.root / rel).read_text(errors="replace"))
            except (OSError, SyntaxError, ValueError):
                tree = None

            def walk(node, above):
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        name = f"{above}.{child.name}" if above else child.name
                        if not isinstance(child, ast.ClassDef):
                            first = min([child.lineno, *(d.lineno for d in child.decorator_list)])
                            out[child.name].append((first, child.end_lineno, name, child.lineno))
                        walk(child, name)
                    else:
                        walk(child, above)

            if tree is not None:
                walk(tree, "")
            self.parsed[rel] = out
        return self.parsed[rel]

    def place(self, rel, function, line):
        """("start" | "body", qualified name) of a frame, or (None, None): the file has no function of that name
        around that line. The profiler records a frame that was already running when it started, or a resumed
        generator, at the line then executing, so a line inside the function is as good a sign as its first."""
        held = self.functions(rel).get(function.split(".")[-1], [])
        for first, _, name, def_line in held:
            if line in (first, def_line):
                return "start", name
        inside = [(last - first, name) for first, last, name, _ in held if first <= line <= last]
        return ("body", min(inside)[1]) if inside else (None, None)


def frame_of(name, sources):
    """One python_function event's name as a frame."""
    m = FRAME.match(name)
    if not m:
        return {"file": None, "line": None, "function": name, "package": "other", "rel": None}
    path, line, function = m[1], int(m[2]), m[3]
    parts = Path(path).parts
    package = (
        "torch"
        if "torch" in parts
        else next((p for p in PACKAGES if p in parts), None)
        or ("python" if path.startswith("<") or re.search(r"/python3[.\d]*/", path) else "other")
    )
    source = sources.get(package)
    rel = source.rel(path) if source else None
    if rel is None and package in PACKAGES:
        rel = "/".join(parts[max(i for i, p in enumerate(parts) if p == package) :])
    return {"file": path, "line": line, "function": function, "package": package, "rel": rel}


def check_sources(names, sources):
    """{package: where the sample's frames fall in the given source}. Only a frame outside every function of its name
    says the source is not the one that ran."""
    seen = collections.defaultdict(set)
    for name in names:
        f = frame_of(name, sources)
        if f["file"] and f["package"] in PACKAGES and not capture.synthesized(f["function"]):
            seen[f["package"]].add((f["file"], f["line"], f["function"]))
    out = {}
    for package in sorted(set(seen) | set(sources)):
        frames, source = seen.get(package, set()), sources.get(package)
        if not source:
            out[package] = {"frames": len(frames), "usable": False, "why": "no source given"}
            continue
        where = collections.Counter()
        outside = []
        for path, line, function in sorted(frames):
            rel = source.rel(path)
            kind = source.place(rel, function, line)[0] if rel else None
            where[kind or "outside"] += 1
            if kind is None:
                outside.append({"file": path, "rel": rel, "line": line, "function": function})
        source.frames = [
            {"file": p, "rel": source.rel(p), "line": n, "function": f} for p, n, f in sorted(frames)
        ]
        source.usable = bool(frames) and not outside
        out[package] = {
            "root": str(source.root),
            "frames": len(frames),
            "matched": where["start"] + where["body"],
            "at_first_line": where["start"],
            "inside_the_function": where["body"],
            "mismatched": outside,
            "usable": source.usable,
            **({} if frames else {"why": "no frame of this package in the sample, so nothing confirms it"}),
        }
    return out


# ------------------------------------------------------------------------------------------------------------- stacks


def profiler_params(meta):
    """{op: [parameter names]} of the shape profiler's own schemas, where the trace carries them."""
    said = meta.get("generic_shape_profiler_schemas") or {}
    if isinstance(said, str):
        said = ast.literal_eval(said)
    aliases = meta.get("generic_shape_profiler_aliases") or {}
    if isinstance(aliases, str):
        aliases = ast.literal_eval(aliases)
    out = {k: [x[0] for x in v] for k, v in said.items()}
    return out | {k: out[v] for k, v in aliases.items() if v in out}


def launches_of(path, sources, seen):
    """{kernel: {stack key: stack}} of one trace with Python stacks, and how many launches had none to read."""
    events, meta = read_trace(path)
    params = profiler_params(meta)
    runtime, spans, kernels, by_id = {}, collections.defaultdict(list), {}, {}
    for e in events:
        cat, args = e.get("cat"), e.get("args", {})
        if cat == "kernel":
            kernels[args.get("correlation")] = e
        elif cat in ("cuda_runtime", "cuda_driver") and "correlation" in args:
            runtime[args["correlation"]] = e
        elif cat in ("cpu_op", "user_annotation", "python_function") and e.get("ph") == "X":
            if cat == "python_function":
                seen.add(e["name"])
            spans[e.get("pid"), e.get("tid")].append(e)
            if cat == "cpu_op" and "External id" in args:
                by_id[args["External id"]] = e
    del events
    starts, parents = {}, {}
    for key, found in spans.items():
        found.sort(key=lambda e: (e["ts"], -e["dur"]))
        starts[key] = [e["ts"] for e in found]
        above, held = parents.setdefault(key, []), []
        for i, e in enumerate(found):
            while held and found[held[-1]]["ts"] + found[held[-1]]["dur"] < e["ts"] + e["dur"]:
                held.pop()
            above.append(held[-1] if held else -1)
            held.append(i)

    def chain(launch):
        """The spans open around a launch, innermost first."""
        key = launch.get("pid"), launch.get("tid")
        found = spans.get(key, [])
        i, end, out = (
            bisect.bisect_right(starts.get(key, []), launch["ts"]) - 1,
            launch["ts"] + launch.get("dur", 0),
            [],
        )
        while i >= 0:
            if found[i]["ts"] + found[i]["dur"] >= end:
                out.append(found[i])
            i = parents[key][i]
        return out

    # the shape profiler writes a launch's record before the launch, not around it: a launch owns the records
    # written on its thread since the launch before
    records, launched = collections.defaultdict(list), collections.defaultdict(list)
    for key, found in spans.items():
        records[key] = [e for e in found if e["cat"] == "cpu_op" and e["name"].startswith("kernel_shapes::")]
    for correlation, launch in runtime.items():
        if correlation in kernels or launch["args"].get("kernel"):
            launched[launch.get("pid"), launch.get("tid")].append(launch["ts"])
    for found in launched.values():
        found.sort()

    def records_of(launch):
        key = launch.get("pid"), launch.get("tid")
        i = bisect.bisect_left(launched[key], launch["ts"])
        after = launched[key][i - 1] if i else float("-inf")
        return [e for e in records.get(key, []) if after < e["ts"] <= launch["ts"]]

    out, without = collections.defaultdict(dict), collections.Counter()
    for correlation, launch in runtime.items():
        kernel = kernels.get(correlation)
        name = (kernel["name"] if kernel else launch["args"].get("kernel") or "").removesuffix(".kd")
        if not name:
            continue
        if "Graph" in launch["name"]:
            without[name] += 1
            continue
        around = chain(launch)
        ops = [e for e in around if e["cat"] == "cpu_op"]
        own = by_id.get((kernel or launch).get("args", {}).get("External id"))
        if own is not None and all(own is not e for e in ops):
            ops.insert(0, own)
        frames = [frame_of(e["name"], sources) for e in around if e["cat"] == "python_function"]
        if not frames:
            without[name] += 1
            continue
        key = json.dumps([[e["name"] for e in ops], [(f["file"], f["line"], f["function"]) for f in frames]])
        stack = out[name].setdefault(
            key,
            {
                "launches": 0,
                "trace": Path(path).name,
                "correlation": correlation,
                "external_id": (kernel or launch).get("args", {}).get("External id"),
                "launched_in_graph_capture": kernel is None,
                "ops": [e["name"] for e in ops],
                "frames": frames,
                "annotations": [e["name"] for e in around if e["cat"] == "user_annotation"],
                "native": {},
                "at": [],  # each of its launches: how a timed launch is paired with it
            },
        )
        stack["launches"] += 1
        stack["at"].append([str(path), correlation])
        symbol = re.sub(r"_\d+$", "", name)
        found = [
            (
                e,
                "operator around the launch" if e["cat"] == "cpu_op" else "annotation around the launch",
                level,
                len(around),
                None,
            )
            for level, e in enumerate(
                x
                for x in [*([own] if own is not None and all(own is not y for y in around) else []), *around]
                if x["cat"] in ("cpu_op", "user_annotation")
            )
        ]
        for e in records_of(launch):
            tail = e["name"].split("::", 1)[1]
            found.append(
                (
                    e,
                    "kernel shape record before the launch",
                    None,
                    None,
                    "the record is named for this kernel"
                    if tail in (name, symbol) or tail in name
                    else "no other launch lies between the record and this one",
                )
            )
        any_args = False
        for e, source, level, levels, paired in found:
            if e.get("args", {}).get("Input Dims") is None:
                continue
            args, names = locate.sample_of(e), params.get(e["name"], [])
            if not args:
                continue
            any_args = True
            held = stack["native"].setdefault(
                json.dumps([e["name"], source, level, args]),
                {
                    "op": e["name"],
                    "source": source,
                    "level": level,
                    "paired_by": paired,
                    "events": 0,
                    "trace": Path(path).name,
                    "correlation": correlation,
                    "external_id": e["args"].get("External id"),
                    "params": names,
                    "args": args,
                },
            )
            held["events"] += 1
        stack["launches_without_recorded_arguments"] = stack.get("launches_without_recorded_arguments", 0) + (
            not any_args
        )
    return out, without


def stacks_of(sources, path):
    """launches_of one trace, with the frames it saw: what a process of its own hands back."""
    seen = set()
    found, none = launches_of(path, sources, seen)
    return found, none, seen


def merge_stacks(into, more):
    for name, stacks in more.items():
        for key, stack in stacks.items():
            held = into[name].get(key)
            if held is None:
                into[name][key] = stack
                continue
            held["launches"] += stack["launches"]
            held["at"] += stack["at"]
            held["launches_without_recorded_arguments"] += stack["launches_without_recorded_arguments"]
            for k, v in stack["native"].items():
                if k in held["native"]:
                    held["native"][k]["events"] += v["events"]
                else:
                    held["native"][k] = v


def natives_of(stacks):
    """The distinct argument sets of these stacks, the dispatcher's first, then by how often."""
    natives = {}
    for stack in stacks:
        for key, held in stack["native"].items():
            natives.setdefault(key, dict(held, events=0))["events"] += held["events"]
    return sorted(natives.values(), key=lambda h: (h["level"] is None, h["level"] or 0, -h["events"]))


# --------------------------------------------------------------------------------------------------------------- time


def timed_one(path):
    """(rank, world size, the time its times count from, [((rank, kernel), one launch)]) of one timed trace."""
    events, meta = read_trace(path)
    rank = inputs.counter.rank_of(path, meta)
    world = (meta.get("distributedInfo") or {}).get("world_size")
    base = int(meta.get("baseTimeNanoseconds") or 0)
    ids = {
        e["args"]["correlation"]: e
        for e in events
        if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {})
    }
    rows = []
    for e in events:
        if e.get("cat") != "kernel":
            continue
        args = e.get("args", {})
        launch = ids.get(args.get("correlation"), {})
        row = {
            "trace": Path(path).name,
            "correlation": args.get("correlation"),
            "external_id": args.get("External id"),
            "ts": e["ts"],
            "dur_us": e["dur"],
            "stream": args.get("stream"),
            "grid": args.get("grid"),
            "block": args.get("block"),
            "launched_by": launch.get("name"),
        }
        rows.append(((rank, e["name"].removesuffix(".kd")), row))
    return rank, world, base, rows


def timed(paths):
    """{rank: what the timed traces of one rank hold} -- per kernel time by step kind, and each launch's own."""
    by_rank = collections.defaultdict(list)
    launches, base = {}, {}
    for path, (rank, world, counted_from, rows) in zip(paths, parallel.each(timed_one, paths)):
        by_rank[rank].append(path)
        base[rank] = counted_from
        for key, row in rows:
            launches.setdefault(key, []).append(row)
    ranks = {}
    of_each = sorted(by_rank.items())
    read = parallel.each(functools.partial(inputs.read_traces, sizes=[]), [files for _, files in of_each])
    for (rank, files), said in zip(of_each, read):
        steps = sum(k["n"] for k in said["kinds"].values())
        ranks[rank] = {
            "world_size": world,
            "base_ns": base[rank],
            "traces": [Path(f).name for f in files],
            "kinds": said["kinds"],
            "steps": steps,
            "busy_us": said["busy_us"],
            "set_aside": said["waiting"]["long_steps"],
        }
    return ranks, launches


def time_of(name, ranks, launches):
    out = []
    for rank, r in ranks.items():
        kinds = {
            " ".join(str(x) for x in key[:2]) + f" rows={key[2]}": {
                "steps": kind["n"],
                "launches": kind["kernels"][name][0],
                "us": round(kind["kernels"][name][1], 1),
                "launches_per_step": round(kind["kernels"][name][0] / kind["n"], 3),
                "us_per_step": round(kind["kernels"][name][1] / kind["n"], 3),
            }
            for key, kind in r["kinds"].items()
            if name in kind["kernels"]
        }
        us, n = sum(k["us"] for k in kinds.values()), sum(k["launches"] for k in kinds.values())
        durations = [x["dur_us"] for x in launches.get((rank, name), [])]
        out.append(
            {
                "rank": rank,
                "launches": n,
                "launches_per_step": round(n / r["steps"], 3),
                "us": round(us, 1),
                "us_per_step": round(us / r["steps"], 3),
                "denominator_us": round(r["busy_us"], 1),
                "steps": r["steps"],
                "share": us / r["busy_us"],
                "by_step_kind": kinds,
                "one_launch_us": {
                    "min": min(durations),
                    "median": statistics.median(durations),
                    "max": max(durations),
                    "count": len(durations),
                    "of": "every launch in the traced window",
                }
                if durations
                else None,
            }
        )
    return out


PAIR_US = 10.0  # the cards of one collective leave it together: what ends further apart is not the same call


def paired(per):
    """The launches of one kernel that every card holds, as ([{rank: us inside}], [how far apart their ends are]).
    ``per``: {rank: [(end us, us inside)]}, ends on one clock. Matched by time and not by place in the list, so that a
    card traced a moment longer does not shift every pair."""
    first, *others = list(per)
    ends = {r: sorted(per[r]) for r in per}
    at, out, spread = dict.fromkeys(others, 0), [], []
    for end, inside in ends[first]:
        one, far = {first: inside}, 0.0
        for r in others:
            held, i = ends[r], at[r]
            while i + 1 < len(held) and abs(held[i + 1][0] - end) <= abs(held[i][0] - end):
                i += 1
            at[r] = i
            if i < len(held) and abs(held[i][0] - end) <= PAIR_US:
                one[r], far, at[r] = held[i][1], max(far, abs(held[i][0] - end)), i + 1
        if len(one) == len(per):
            out.append(one)
            spread.append(far)
    return out, spread


def collective_of(name, stacks, ranks, launches):
    ops = sorted({o for s in stacks for o in s["ops"]})
    if not re.search(
        r"allreduce|all_reduce|allgather|all_gather|reduce_scatter|all_to_all|alltoall|reduce_2stage|"
        r"lamport|ncclDev|collective|broadcast",
        name + " " + " ".join(ops),
        re.I,
    ):
        return None
    said = {
        "matched_on": "the kernel's name or an operator around it names a collective",
        "ops": ops,
        "note": "one launch's time above its shortest is time the card may have spent waiting",
    }
    if len(ranks) < 2:
        return said | {
            "last_arriving_rank": None,
            "why": "only one rank was timed: who arrived last cannot be told",
        }
    zero = next(iter(ranks.values()))["base_ns"]
    per = {
        r: [
            (x["ts"] + x["dur_us"] + (ranks[r]["base_ns"] - zero) / 1000, x["dur_us"])
            for x in launches.get((r, name), [])
        ]
        for r in ranks
    }
    held = {r: len(v) for r, v in per.items()}
    pairs, spread = paired(per)
    if not pairs or len(pairs) < 0.8 * min(held.values()):
        return said | {
            "last_arriving_rank": None,
            "launches_by_rank": held,
            "launches_paired": len(pairs),
            "why": f"the ranks' launches do not end together (within {PAIR_US} us) often enough to pair them",
        }
    last = [min((inside, r) for r, inside in one.items()) for one in pairs]
    # medians: the traced window also holds launches outside the counted steps, some waiting for seconds
    once = statistics.median(d for d, _ in last)
    per_step = {
        r: sum(k["kernels"][name][0] for k in v["kinds"].values() if name in k["kernels"]) / v["steps"]
        for r, v in ranks.items()
    }
    estimate = once * statistics.mean(per_step.values())
    measured = {
        r: sum(k["kernels"][name][1] for k in v["kinds"].values() if name in k["kernels"]) / v["steps"]
        for r, v in ranks.items()
    }
    times = collections.Counter(r for _, r in last)
    return said | {
        "last_arriving_rank": {
            "read_as": "of the launches paired by when they ended, the rank that spent least inside the kernel",
            "most_often": times.most_common(1)[0][0],
            "times_each_rank_was_last": dict(times),
            "launches_paired": len(pairs),
            "launches_by_rank": held,
            "end_spread_us_median": round(statistics.median(spread), 3),
            "us_per_launch_median": round(once, 3),
            "us_per_step_estimate": round(estimate, 3),
            "estimate_is": "that median times the launches per counted step",
            "waiting_us_per_launch_median": {
                r: round(statistics.median(one[r] - d for one, (d, _) in zip(pairs, last)), 3) for r in per
            },
            "by_rank": {
                r: {
                    "us_per_step": round(measured[r], 3),
                    "beyond_estimate_us_per_step": round(measured[r] - estimate, 3),
                }
                for r in ranks
            },
        }
    }


# ---------------------------------------------------------------------------------------------------------- AKLR side


def overlay(tree, into):
    """The tree's aklr/ with measured/schemas read in place of the committed files, as the service reads them."""
    shutil.copytree(tree / "aklr", into / "aklr", ignore=shutil.ignore_patterns("__pycache__"))
    measured, used = tree / "measured" / "schemas", []
    for path in sorted(measured.rglob("*.json")) if measured.is_dir() else []:
        rel = path.relative_to(measured)
        if (into / rel).is_file():
            shutil.copyfile(path, into / rel)
            used.append(str(rel))
    return used


def schema_states(contracts, root, used):
    """{contract: every schema file of it with how many of its points carry a passed measurement}."""
    out = {}
    for name, schemas in contracts.items():
        rows = []
        for s in schemas:
            d = json.loads((root / s["path"]).read_text())
            rows.append(
                {
                    "schema": s["path"],
                    "from_measured_dir": s["path"] in used,
                    "points": [
                        {"axes": w.get("axes"), "accuracy": w.get("accuracy"), "speedup": w.get("speedup")}
                        for w in d.get("workloads") or []
                    ],
                }
            )
        out[name] = rows
    return out


def binder_args(args):
    """The sampled arguments as AKLR is asked about them: shape, type and strides, a tensor list as its tensors."""
    out = []
    for a in args:
        dims, strides = a.get("dims"), a.get("strides")
        if isinstance(dims, list) and dims and all(isinstance(x, list) for x in dims):
            out += [
                {
                    "dims": d,
                    "dtype": a.get("dtype"),
                    "strides": strides[i]
                    if isinstance(strides, list) and i < len(strides) and isinstance(strides[i], list)
                    else None,
                }
                for i, d in enumerate(dims)
            ]
        else:
            out.append({k: a.get(k) for k in ("dims", "dtype", "strides")})
    return out


def requests_of(natives, name):
    """{request: the argument records that share it}: every distinct set of shapes, types and strides."""
    out = {}
    for held in natives:
        sample = binder_args(held["args"])
        if not any(x.get("dims") for x in sample):
            continue
        carried = fit.formats([name, *(a.get("dtype") for a in held["args"])])
        out.setdefault(json.dumps([sample, sorted(carried)], default=str), []).append(held)
    return out


def ask_all(root, requests, workers=10):
    """{request: AKLR's answer}, asked of several processes holding the tree."""
    spare, every = queue.SimpleQueue(), []
    for _ in range(min(workers, max(len(requests), 1))):
        binder = binding.Binder(root)
        spare.put(binder)
        every.append(binder)

    def one(request):
        binder = spare.get()
        try:
            sample, carried = json.loads(request)
            return request, binder.ask(sample, set(carried), every_value=True)
        finally:
            spare.put(binder)

    with concurrent.futures.ThreadPoolExecutor(len(every)) as pool:
        out = dict(pool.map(one, requests))
    declared = every[0].declared()
    for binder in every:
        binder.close()
    return out, declared


def contracts_said(answers, natives, name, states, root):
    """What the tree's AKLR answers to every distinct set of sampled arguments."""
    out = []
    for request, held in requests_of(natives, name).items():
        sample, carried = json.loads(request)
        said = json.loads(json.dumps(answers[request]))
        row = {
            "op": held[0]["op"],
            "events": held[0]["events"],
            "shapes": [a.get("dims") for a in sample],
            "from": [
                {k: h[k] for k in ("op", "source", "level", "events", "trace", "correlation")} for h in held
            ],
            "formats_seen": carried,
        }
        if "unread" in said:
            out.append(row | {"unread": said["unread"]})
            continue
        taken = []
        for t in said["taken"]:
            contract = t["contract_id"].split("@")[0]
            for p in t["points"]:
                if schema := p["point"].get("schema"):
                    p["point"]["schema"] = (
                        str(Path(schema).relative_to(root)) if str(schema).startswith(str(root)) else schema
                    )
            taken.append(
                t
                | {
                    "accepted": bool(t["points"]),
                    "schemas_of_contract": [
                        {
                            "schema": s["schema"],
                            "points": len(s["points"]),
                            "points_measured_passed": sum(p["accuracy"] == "passed" for p in s["points"]),
                            "from_measured_dir": s["from_measured_dir"],
                        }
                        for s in states.get(contract, [])
                    ],
                }
            )
        out.append(
            row
            | {
                "taken": taken,
                "contracts_tried": said["contracts"],
                "could_not_be_asked": said["skipped"],
                "note": "accepted: AKLR's key function takes the arguments (whether the tree has a measured point there is in points[].point.status); a contract not listed was refused by the key function, which gives no reason",
            }
        )
    return out


# ------------------------------------------------------------------------------- does the tree hold what was dispatched


def code_of(root, path, held={}):  # noqa: B006 -- a cache kept across calls
    """The kernel sources of one schema, with the tree's own modules they import."""
    if path not in held:
        d, texts, seen = json.loads((root / path).read_text()), [], set()
        for s in (d.get("kernel") or {}).get("sources") or []:
            beside = (root / path).parent / s.get("path", "")
            texts.append(
                s["content"]
                if "content" in s
                else beside.read_text(errors="replace")
                if beside.is_file()
                else ""
            )
        todo = list(texts)
        while todo:
            for m in re.finditer(
                r"^[ \t]*from[ \t]+(aklr[\w.]*)[ \t]+import[ \t]+\(?([\w, \t\n]+)", todo.pop(), re.M
            ):
                base = m[1].replace(".", "/")
                for cand in [
                    base + ".py",
                    base + "/__init__.py",
                    *(f"{base}/{n.split()[0]}.py" for n in m[2].split(",") if n.split()),
                ]:
                    if cand not in seen and (root / cand).is_file():
                        seen.add(cand)
                        texts.append((root / cand).read_text(errors="replace"))
                        todo.append(texts[-1])
        _, _, found = inputs._explain((str(root / path), None))
        literal, shapes = found.get("built", (set(), set()))
        literal, shapes = set(literal) | set(found["symbols"]) | set(found["maybe"]), set(shapes)
        for t in texts:
            a, b = inputs.built_names(t)
            literal |= a
            shapes |= b
        held[path] = literal, shapes, found["patterns"], "\n".join(texts)
    return held[path]


def writes(root, path, raw, symbol):
    """Whether the sources of one schema define or build a kernel of this name."""
    literal, shapes, patterns, text = code_of(root, path)
    stem = re.sub(r"_\d+$", "", symbol)
    return bool(
        {raw, symbol, stem} & literal
        or any(len(p.strip("*")) >= 8 and fnmatch.fnmatchcase(raw, p) for p in patterns)
        or re.search(rf"(?:\bdef\s+|\bvoid\s+){re.escape(stem)}\s*[(<\[]", text)
        or any(inputs.fits(x, raw) for x in shapes)
    )


# A frame under aklr/core/runtime/ marks a launch as AKLR's, but the file that wraps vLLM's functions with AKLR's
# hooks lives there too: it is on the stack of every hooked call, those handed back to vLLM as well.
def dispatcher_frame(rel):
    return str(rel).startswith("aklr/core/runtime/") and not str(rel).endswith("/_vllm_hook_registry.py")


def dispatched_source(root, walker, contracts, stacks, raw, full):
    """For a kernel that ran through AKLR's dispatcher: the contracts the calling plugin function can call, and which of
    their schemas write a kernel of this name. None: it never ran through the dispatcher."""
    through = [
        s for s in stacks if any(f["package"] == "aklr" and dispatcher_frame(f["rel"]) for f in s["frames"])
    ]
    if not through:
        return None
    called = collections.Counter()
    for stack in through:
        for f in stack[
            "frames"
        ]:  # innermost first: the plugin function nearest the dispatch that reaches a contract
            if f["package"] != "aklr" or not str(f["rel"]).startswith("aklr/plugins/"):
                continue
            module = walker.modules.get(takeover.dotted(f["rel"]))
            function = module and module.functions.get(f["function"])
            calls = function and walker.walk(module, function, 0, set())[0]
            if calls:
                called[f"{f['rel']}:{f['line']} {f['function']}", tuple(sorted(calls))] += stack["launches"]
                break
    names = sorted({c for _, cs in called for c in cs})
    paths = [x["path"] for c in names for x in contracts.get(c, [])]
    by = [p for p in paths if writes(root, p, raw, locate.symbol_of(full))]
    return {
        "launches_dispatched": sum(s["launches"] for s in through),
        "called_from": [
            {"frame": f, "contracts": list(c), "launches": n} for (f, c), n in called.most_common()
        ],
        "schemas_checked": len(paths),
        "written_by": by[:8],
        "written_by_count": len(by),
        "library_kernel": full.replace("void ", "").startswith("at::"),
    }


def targets_hit(route, frame, source):
    """(target, how it matched) of a route against one frame of the framework or the kernel library, else None."""
    if frame["package"] not in ("sglang", "vllm", "aiter") or not frame["rel"]:
        return None
    module, function = takeover.dotted(frame["rel"]), frame["function"].split(".")[-1]
    confirmed = source is not None and source.usable
    qualified = source.place(frame["rel"], function, frame["line"])[1] if confirmed else None
    for target in route["targets"]:
        if qualified and target == f"{module}.{qualified}":
            return target, "module and qualified name, from a source confirmed against the sample"
        if target.startswith(module + ".") and target.split(".")[-1] == function:
            return target, "module and function name only: the class is not confirmed by a source"
    return None


def body_of(root, file, line, most=90):
    """The function at a line of a tree file, as written."""
    lines = (root / file).read_text(errors="replace").split("\n")
    nodes = [
        n
        for n in ast.walk(ast.parse("\n".join(lines)))
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.lineno == line
    ]
    if not nodes:
        return None
    first = min([nodes[0].lineno, *(d.lineno for d in nodes[0].decorator_list)])
    last = nodes[0].end_lineno
    out = [f"{n}: {lines[n - 1]}" for n in range(first, min(last, first + most - 1) + 1)]
    return out + ([f"... {last - first + 1 - most} more lines"] if last - first + 1 > most else [])


def routes_said(tree_routes, stacks, sources):
    out = {}

    def row_of(route):
        return out.setdefault(
            route["at"],
            {
                "file": route["at"].rsplit(":", 1)[0],
                "line": int(route["at"].rsplit(":", 1)[1]),
                "function": route["function"],
                "kind": route["kind"],
                "target": route["targets"],
                "ops_called": route["operands"],
                "targets_on_stack": {},
                "launches_with_target_on_stack": 0,
                "launches_with_route_function_on_stack": 0,
                "hands_back": [{"condition": g["condition"], "at": g["at"]} for g in route["gates"]],
            },
        )

    for stack in stacks:
        for route in tree_routes.routes:
            hit = None
            for frame in stack["frames"]:
                if found := targets_hit(route, frame, sources.get(frame["package"])):
                    hit = found, frame
                    break
            file = route["at"].rsplit(":", 1)[0]
            own = any(
                f["package"] == "aklr" and f["rel"] == file and f["function"] == route["function"]
                for f in stack["frames"]
            )
            if hit:
                (target, how), frame = hit
                row = row_of(route)
                row["targets_on_stack"][target] = {
                    "frame": f"{frame['rel']}:{frame['line']}",
                    "matched_by": how,
                }
                row["launches_with_target_on_stack"] += stack["launches"]
            if own:
                row_of(route)["launches_with_route_function_on_stack"] += stack["launches"]
    return list(out.values())


def grep(root, sub, word, most=6, suffixes=(".py",)):
    """[{file, line, excerpt}] of a word under a root, as a whole identifier."""
    pattern, out = re.compile(rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])"), []
    for path, lines in texts(root / sub, suffixes):
        for n, line in enumerate(lines, 1):
            if word in line and pattern.search(line):
                out.append({"file": str(path.relative_to(root)), "line": n, "excerpt": line.strip()[:200]})
                if len(out) >= most:
                    return out
    return out


HELD = {}


def texts(folder, suffixes):
    if (folder, suffixes) not in HELD:
        HELD[folder, suffixes] = (
            [
                (p, p.read_text(errors="replace").split("\n"))
                for p in sorted(folder.rglob("*"))
                if p.suffix in suffixes and p.is_file()
            ]
            if folder.is_dir()
            else []
        )
    return HELD[folder, suffixes]


def unsettled_origin(symbol, defines, defined, written, sources, stacks):
    """(kind, basis) of a kernel that neither its name's namespace nor a single defining source settles. Where the sample
    still does not settle it, the basis says which case it is and how to read it."""
    launchers = [next((f for f in s["frames"] if f["package"] in PACKAGES), None) for s in stacks]
    from_files = sorted({(f["package"], f["rel"]) for f in launchers if f and f["rel"]})
    ops = [[o for o in s["ops"] if o.startswith(("aten::", "nccl:"))] for s in stacks]

    def writes_it(package, rel):
        source = sources.get(package)
        if package == "aklr" or not source or not source.usable or not (source.root / rel).is_file():
            return False
        return any(
            defines.search(line) for line in (source.root / rel).read_text(errors="replace").split("\n")
        )

    if from_files and all(launchers) and all(writes_it(*at) for at in from_files):
        packages = {package for package, _ in from_files}
        if len(packages) == 1:
            package = packages.pop()
            return (
                "aiter" if package == "aiter" else "framework",
                "several sources define a function of this name; every launch of it comes from a file that defines "
                f"one ({', '.join(rel for _, rel in from_files)})",
            )
    if symbol.startswith("ncclDevKernel") or (
        ops and all(any(o.startswith("nccl:") for o in one) for one in ops)
    ):
        return "torch", "an NCCL / RCCL collective kernel that torch's collective library issues"
    if not defined and ops and all(any(o.startswith("aten::") for o in one) for one in ops):
        under = sorted({one[-1] for one in ops})
        return (
            "torch",
            f"no source writes this name and every launch of it is under a torch operator ({', '.join(under[:4])}): "
            "torch, or a library it calls (MIOpen, rocBLAS, the runtime's copy), supplies the kernel; a change would "
            "replace the call at launched_from",
        )
    where = ", ".join(rel for _, rel in from_files) or "no frame of a sampled package"
    if defined:
        said = ", ".join(sorted({h["file"] for hits in defined.values() for h in hits}))
        return (
            "unknown",
            f"not settled: {said} each define a function of this name and the launches come from {where}, which does "
            "not settle which one is called. Read the function at launched_from before saying whose kernel it is",
        )
    seen = "only mentions it (name_written_in)" if written else "never writes it"
    return (
        "unknown",
        f"not settled: no source defines this name, the sources {seen}, and no torch operator surrounds every launch: "
        "a built or generated kernel. Judge it by the call at launched_from, which is what a change would replace, and "
        "do not assume it is torch's or AITER's",
    )


LIBRARY_NAMESPACES = {"aiter": "aiter", "at": "torch", "sglang": "framework", "vllm": "framework"}


def emitted_by_aklr(stack):
    """Whether AKLR's Runnable launched it. Another frame of AKLR's says nothing (its hooks are on the stack of every
    call they wrap, those handed back to the framework too), and what a torch operator launches inside a Runnable is
    torch's."""
    return any(
        f["package"] == "aklr"
        and dispatcher_frame(f["rel"])
        and str(f["rel"]).endswith("/runnable.py")
        and f["function"] == "__call__"
        for f in stack["frames"]
    ) and not any(o.startswith(("aten::", "nccl:")) for o in stack["ops"])


# frames that compile and dispatch on a caller's behalf, between it and the card
LAUNCH_WRAPPERS = ("aiter/jit/", "aklr/core/jit/")
# a torch operator, or a library's registered one: what is launched inside it is that library's
OPERATORS = ("aten::", "nccl:", "aiter::")


def launched_by_aklr_code(stack):
    """The frame of AKLR's that launches the kernel itself, without a Runnable; None where the launching frame (the
    innermost library frame, compile wrappers aside) is the engine's or AITER's, whatever AKLR hook or route is above."""
    if emitted_by_aklr(stack) or any(o.startswith(OPERATORS) for o in stack["ops"]):
        return None
    frame = next(
        (
            f
            for f in stack["frames"]
            if f["package"] in PACKAGES and not str(f["rel"]).startswith(LAUNCH_WRAPPERS)
        ),
        None,
    )
    if frame is None or frame["package"] != "aklr" or str(frame["rel"]).endswith("hook_registry.py"):
        return None
    return frame


def origin_of(full, raw, tree_data, sources, root, stacks):
    """Whose kernel this is, from what can show it, strongest first: the name's own namespace; the launching stacks
    (AKLR's through its Runnable.__call__, or launched by AKLR's own code a kernel AKLR's tree defines); the one sampled
    source that defines the name. That AKLR's tree has a kernel of the name, and more so that a schema's pattern fits
    it, is a clue kept in aklr_schema_match and never settles the owner by itself.

    kind aklr_schema (via runnable) has a contract behind it; aklr_direct (via direct) is AKLR's kernel with none, and
    nothing measured it."""
    symbol = locate.symbol_of(full).removesuffix(".kd")
    namespace = full.replace("void ", "").split("::")[0] if "::" in full.split("<")[0].split("(")[0] else None
    if m := re.match(r"_ZN(\d+)", full):  # a name left mangled still writes its outermost namespace
        namespace = full[m.end() : m.end() + int(m[1])]
    schemas, how = inputs.aklr_of(tree_data, raw.removesuffix(".kd"))
    stem = re.sub(r"_\d+$", "", symbol)
    defines = re.compile(rf"(?:\bdef\s+|\bvoid\s+|__global__[^;(]*\s){re.escape(stem)}\b")
    written, defined = {}, {}
    for label, at, sub in [("aklr", root, "aklr")] + [
        (k, v.root, k if (v.root / k).is_dir() else ".")
        for k, v in sources.items()
        if k != "aklr" and v.usable
    ]:
        # every mention: a definition of a common word can come after any number of other lines that have it
        hits = grep(at, sub, stem, sys.maxsize, (".py", ".cu", ".cpp", ".h", ".cuh", ".hpp"))
        if hits:
            written[label] = hits[:4]
        if found := [h for h in hits if defines.search(h["excerpt"])]:
            defined[label] = found[:4]
    launched = next((f for s in stacks[:1] for f in s["frames"] if f["package"] in PACKAGES), None)
    libraries = {k: v for k, v in defined.items() if k != "aklr"}
    total = sum(s["launches"] for s in stacks)
    through = sum(s["launches"] for s in stacks if emitted_by_aklr(s))
    # condition two of a direct launch: the kernel's source is AKLR's too (a schema's pattern counts only where the
    # function it was read from has exactly this name)
    patterned = how == "name pattern" and any(p.strip("*") == symbol for p, _ in tree_data["patterns"])
    aklr_defines = bool(defined.get("aklr")) or patterned or how not in (None, "name pattern")
    direct = [(s, f) for s in stacks if (f := launched_by_aklr_code(s))] if aklr_defines else []
    direct_launches = sum(s["launches"] for s, _ in direct)
    # a library defining the same name leaves it open which of the two the file launched, unless the file itself defines it
    own_files = {h["file"] for h in defined.get("aklr", [])}
    which_one = bool(direct) and bool(libraries) and any(f["rel"] not in own_files for _, f in direct)
    via, launched_at = None, []
    clue = f"; AKLR's tree fits the name ({how})" if how else ""
    if namespace in LIBRARY_NAMESPACES:
        kind, basis = LIBRARY_NAMESPACES[namespace], "the kernel name's namespace"
    elif which_one:
        kind = "unknown"
        files = ", ".join(sorted({f["rel"] for _, f in direct}))
        basis = (
            f"not settled: {files} of AKLR's launches it, and both AKLR and {', '.join(sorted(libraries))} define "
            "the name: which of the two it launched is not shown"
        )
    elif through + direct_launches and through + direct_launches == total:
        if direct:
            kind, via = "aklr_direct", "direct"
            launched_at = sorted({f"{f['rel']}:{f['line']} {f['function']}" for _, f in direct})
            basis = (
                f"AKLR's own code launches it ({', '.join(launched_at[:3])}), {direct_launches} of {total} launches "
                f"with a stack, not through Runnable.__call__: no contract, nothing measured{clue}"
            )
        else:
            kind, via = "aklr_schema", "runnable"
            basis = f"AKLR's Runnable.__call__ is on all {total} launches with a stack{clue}"
    elif through + direct_launches:
        kind = "unknown"
        basis = (
            f"not settled: AKLR emits {through + direct_launches} of {total} launches with a stack and the others "
            "come from elsewhere. Read both callers"
        )
    elif len(libraries) == 1 and (total or how in (None, "name pattern")):
        source = next(iter(libraries))
        kind = "aiter" if source == "aiter" else "framework"
        basis = "only that source defines a function of this name" + (
            f"; {how} of AKLR's also fits, and no launch went through AKLR's Runnable" if how else ""
        )
    elif not total and how:
        kind = "unknown"
        said = (
            f"{', '.join(sorted(libraries))} define it too" if libraries else "no sampled source defines it"
        )
        basis = (
            f"not settled: AKLR's tree fits the name ({how}) and {said}. Missing: a launch with a stack, to see "
            "whether AKLR's Runnable.__call__ launched it"
        )
    elif (
        not defined
        and launched
        and launched["package"] == "aiter"
        and not any(launched_by_aklr_code(s) for s in stacks)
    ):
        kind, basis = (
            "aiter",
            "no source writes this name (generated); the frame that launched it is the kernel library's",
        )
    else:
        kind, basis = "unknown", "no single source settles it: see defined_in and launched_from"
        # held to vLLM samples: the SGLang packs stay what they were
        if "vllm" in sources:
            kind, basis = unsettled_origin(symbol, defines, defined, written, sources, stacks)
    return {
        "kind": kind,
        "basis": basis,
        "namespace": namespace,
        "symbol": symbol,
        "via": via,
        "launched_at": launched_at,
        "aklr_schema_match": {"how": how, "schemas": [s.get("path") for s in schemas][:6]} if how else None,
        "defined_in": defined,
        "name_written_in": written,
        "launched_from": launched and {k: launched[k] for k in ("package", "rel", "line", "function")},
        "note": "a name written in a source does not show that source built the sampled kernel",
    }


def imports_of(root):
    """[(importing file, line, module imported or "*.<last part>", conditions it sits under, what their names are)]
    for every import of the tree's plugins: a route exists only where its module gets imported."""
    out = []
    for path in sorted((root / "aklr" / "plugins").rglob("*.py")):
        try:
            tree = ast.parse(path.read_text(errors="replace"))
        except SyntaxError:
            continue
        rel = str(path.relative_to(root))
        package = (
            takeover.dotted(rel) if path.name == "__init__.py" else takeover.dotted(rel).rsplit(".", 1)[0]
        )
        assigned = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                names = node.targets[0].elts if isinstance(node.targets[0], ast.Tuple) else [node.targets[0]]
                values = node.value.elts if isinstance(node.value, ast.Tuple) else [node.value]
                for name, value in zip(names, values):
                    if isinstance(name, ast.Name):
                        assigned[name.id] = ast.unparse(value)

        def walk(node, under, package=package, rel=rel, assigned=assigned):
            found = []
            if isinstance(node, ast.ImportFrom) and node.module:
                found = [f"{node.module}.{a.name}" for a in node.names] + [node.module]
            elif isinstance(node, ast.Import):
                found = [a.name for a in node.names]
            elif (
                isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "import_module" and node.args
            ):
                arg = node.args[0]
                if isinstance(arg, ast.Constant):
                    found = [str(arg.value)]
                elif isinstance(arg, ast.JoinedStr) and isinstance(arg.values[-1], ast.Constant):
                    tail = str(arg.values[-1].value)
                    head = ast.unparse(arg.values[0])
                    found = [package + tail if "__name__" in head else "*" + tail]
            for name in found:
                names = {x.id for test, _ in under for x in ast.walk(test) if isinstance(x, ast.Name)}
                out.append(
                    (
                        rel,
                        node.lineno,
                        name,
                        [t for _, t in under],
                        {n: assigned[n] for n in sorted(names) if n in assigned},
                    )
                )
            if isinstance(node, ast.If):
                test = ast.unparse(node.test)
                for child in node.body:
                    walk(child, [*under, (node.test, test)])
                for child in node.orelse:
                    walk(child, [*under, (node.test, f"not ({test})")])
                for child in ast.iter_child_nodes(node.test):
                    walk(child, under)
                return
            for child in ast.iter_child_nodes(node):
                walk(child, under)

        walk(tree, [])
    return out


def imported_under(imports, file):
    module = takeover.dotted(file)
    return [
        {"at": f"{rel}:{line}", "if": under, "where": names}
        for rel, line, name, under, names in imports
        if name == module or (name.startswith("*.") and module.endswith(name[1:]))
    ]


def aklr_on(stacks, found_routes):
    """The AKLR frames the launching stacks really hold: hooks and routes apart from the dispatcher's."""
    hooks, dispatch, through = collections.Counter(), collections.Counter(), 0
    total = sum(s["launches"] for s in stacks)
    for stack in stacks:
        # each frame once, in stack order: a set's order changes from process to process, and equal counts keep it
        own = dict.fromkeys(
            (f["rel"], f["line"], f["function"]) for f in stack["frames"] if f["package"] == "aklr"
        )
        core = [f for f in own if dispatcher_frame(f[0])]
        through += stack["launches"] * bool(core)
        for f in core:
            dispatch[f] += stack["launches"]
        for f in own:
            if str(f[0]).startswith("aklr/plugins/"):
                hooks[f] += stack["launches"]
    routed = {(r["file"], r["function"]) for r in found_routes}
    row = lambda k, n: {"file": k[0], "line": k[1], "function": k[2], "launches": n}
    return {
        "hook_frames": [
            row(k, n) | {"is_a_registered_route": (k[0], k[2]) in routed} for k, n in hooks.most_common()
        ],
        "registered_not_on_stack": [
            {
                "file": r["file"],
                "line": r["line"],
                "function": r["function"],
                "targets_on_stack": sorted(r["targets_on_stack"]),
                "launches_with_target_under_an_aklr_hook_frame": sum(
                    s["launches"]
                    for s in stacks
                    if any(f["package"] == "aklr" and str(f["rel"]).endswith("/hook.py") for f in s["frames"])
                    and any(
                        f"{f['rel']}:{f['line']}" == hit["frame"]
                        for f in s["frames"]
                        for hit in r["targets_on_stack"].values()
                    )
                ),
                "module_imported_under": r["module_imported_under"],
            }
            for r in found_routes
            if not r["launches_with_route_function_on_stack"]
        ],
        "registered_not_on_stack_note": "registered in the tree's source, not necessarily in the sampled process: see "
        "module_imported_under. A route that hands a call back returns before the "
        "original runs, so its frame is absent from the launch stack although it may "
        "have been reached: see hands_back and route_decisions.json",
        "through_dispatcher": {
            "launches_through": through,
            "launches_with_a_stack": total,
            "frames": [row(k, n) for k, n in dispatch.most_common()],
        },
    }


def paths_of(stacks):
    """The stacks again with only the frames of the framework, the kernel library and AKLR, equal ones counted."""
    out = {}
    for stack in stacks:
        path = tuple(
            f"{f['package']}:{f['rel']}:{f['line']} {f['function']}"
            for f in stack["frames"]
            if f["package"] in PACKAGES
        )
        out[path] = out.get(path, 0) + stack["launches"]
    return [{"launches": n, "frames": list(k)} for k, n in sorted(out.items(), key=lambda x: -x[1])]


def fused_of(stacks, root, full):
    """Places under the tree's plugins that carry a name the framework's stack or the kernel carries."""
    words = []
    for stack in stacks[:3]:
        words += [
            f["function"]
            for f in stack["frames"]
            if f["package"] in ("sglang", "vllm", "aiter")
            and f["function"] not in PLAIN
            and not f["function"].startswith(("<", "_call"))
        ][:3]
    stem = re.sub(r"_\d+$", "", locate.symbol_of(full)).strip("_")
    words.append(stem.removesuffix("_kernel"))
    out = []
    for word in dict.fromkeys(w.strip("_") for w in words if len(w.strip("_")) >= 6):
        out += [h | {"matched_on": word} for h in grep(root, "aklr/plugins", word, 4)]
    return out[:16]


# --------------------------------------------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--capture", required=True, type=Path)
    ap.add_argument("--tree", required=True, type=Path)
    ap.add_argument("--framework", action="append", default=[], help="NAME=source directory")
    ap.add_argument("--out", type=Path)
    ap.add_argument(
        "--check-only",
        action="store_true",
        help="say whether the sources, the tree and the ranks fit the sample; write nothing",
    )
    ap.add_argument("--min-share", type=float, default=0.002)
    a = ap.parse_args(argv)
    if not a.check_only and a.out is None:
        ap.error("--out is needed")
    if not a.check_only and any((a.out / x).exists() for x in ("index.json", "items", "source_frames.json")):
        raise SystemExit(f"{a.out} holds a pack already: a pack is written once")
    said = json.loads((a.capture / "capture.json").read_text())
    load = said["loads"][0]
    here = lambda x: str((a.capture / x).resolve())
    timed_traces = [here(p) for p in load["traces"]]
    stack_traces = [here(p) for p in said.get("stacks", [])]
    sources = {k: Source(k, v) for k, v in (x.split("=", 1) for x in a.framework)}
    sources["aklr"] = Source("aklr", a.tree)

    ranks, launches = timed(timed_traces)
    stacks, without = collections.defaultdict(dict), collections.Counter()
    every_frame = set()
    # a timing window recorded without Python stacks gives no launch stacks: they all come from the stacks traces
    stacked = stack_traces if said.get("timed_without_stacks") else [*timed_traces, *stack_traces]
    for found, none, seen in parallel.each(functools.partial(stacks_of, sources), stacked):
        merge_stacks(stacks, found)
        without.update(none)
        every_frame |= seen
    source_check = check_sources(every_frame, sources)

    # a kernel launched from several framework functions is one item per function: what each was of the timed launches
    pairs = json.loads(Path(here(said["pairs"])).read_text()) if said.get("pairs") else {}

    def function_of_stack(stack):
        return by_function.function_of(paths_of([stack]))

    function_at = {
        by_function.place(trace, correlation): function
        for found in stacks.values()
        for stack in found.values()
        for function in [function_of_stack(stack)]
        for trace, correlation in stack["at"]
    }
    paired_of = by_function.measured(pairs, function_at)

    names = sorted({n for r in ranks.values() for k in r["kinds"].values() for n in k["kernels"]})
    plain = find.demangle(names)
    of_rank = {
        rank: {
            n: sum(k["kernels"].get(n, [0, 0])[1] for k in r["kinds"].values()) / r["busy_us"] for n in names
        }
        for rank, r in ranks.items()
    }
    # the share is the lowest rank's, the one the steps are timed on; the mean over the ranks stands beside it, and a
    # kernel either of the two puts over the line is listed
    share = of_rank[min(of_rank)]
    share_mean = {n: statistics.mean(shares[n] for shares in of_rank.values()) for n in names}
    listed = sorted(
        (n for n in names if max(share[n], share_mean[n]) >= a.min_share), key=lambda n: -share[n]
    )

    if not a.check_only:
        (a.out / "items").mkdir(parents=True, exist_ok=True)
    index, collectives = [], []
    with tempfile.TemporaryDirectory(prefix="evidence_tree_") as temp:
        root = Path(temp)
        used = overlay(a.tree.resolve(), root)
        tree_data = inputs.read_tree(str(root))
        contracts = fit.contracts_of(root)
        states = schema_states(contracts, root, set(used))
        tree_routes = routes.Tree(root, contracts)
        imports = imports_of(root)
        gathered = {}
        for name in names:
            gathered[name] = natives_of(stacks.get(name, {}).values())
        requests = (
            []
            if a.check_only
            else sorted({r for n in listed for r in requests_of(gathered[n], plain.get(n, n))})
        )
        if requests:
            print(f"asking AKLR about {len(requests)} distinct argument sets", flush=True)
        answers, declared = ask_all(root, requests)
        walker = routes.Tree(
            root, set(contracts) | set(declared)
        )  # a contract with no schema is still a callee
        in_tree = {
            n: found
            for n in names
            if (
                found := dispatched_source(
                    root, walker, contracts, list(stacks.get(n, {}).values()), n, plain.get(n, n)
                )
            )
        }
        for i, name in enumerate([] if a.check_only else listed, 1):
            full = plain.get(name, name)
            whole = sorted(stacks.get(name, {}).values(), key=lambda s: -s["launches"])
            split, untimed = None, []
            if pairs:
                split, untimed = by_function.parts(whole, paired_of.get(name), function_of_stack)
            for part in split or [None]:
                number = f"h{i:02d}"
                item_id = number + (part["suffix"] if part else "")
                mine = sorted(part["stacks"], key=lambda s: -s["launches"]) if part else whole
                natives = natives_of(mine) if part else gathered[name]
                of_us = {r: by_function.fraction_of(part, r)["us"] if part else 1.0 for r in of_rank}
                item_share = share[name] * of_us[min(of_rank)]
                item_mean = statistics.mean(of_rank[r][name] * of_us[r] for r in of_rank)
                missing = []
                if part and part["apportioned"][min(part["apportioned"])] > by_function.SAID_PAST:
                    missing.append(
                        f"{part['apportioned'][min(part['apportioned'])]:.0%} of this kernel's timed time has no launch "
                        "with a stack paired with it: it is apportioned to the kernel's functions in the ratio of "
                        "the paired part"
                    )
                if untimed:
                    missing.append(
                        "the kernel's stacks also pass through "
                        + ", ".join(f"{rel} {function}" for rel, function in untimed)
                        + ": no timed launch was paired with those, so they have no time of their own"
                    )
                if not mine:
                    missing.append(
                        "no launch of this kernel with a Python stack in any trace: stacks, operator, "
                        "arguments, contracts and routes are all unread"
                    )
                elif not natives:
                    missing.append(
                        "no operator around a launch and no shape record before one carries argument shapes: "
                        "contracts not asked"
                    )
                if bare := sum(s["launches_without_recorded_arguments"] for s in mine):
                    missing.append(
                        f"{bare} launches with a stack have no recorded argument shapes at any level; kernel and "
                        "runtime events carry only the grid and block"
                    )
                missing += [
                    f"source of {k} not read: {v.get('why') or 'frames do not match'}"
                    for k, v in source_check.items()
                    if not v["usable"] and k != "aklr"
                ]
                kernel_args = collections.Counter(
                    json.dumps([x["grid"], x["block"]])
                    for (r, n), v in launches.items()
                    if n == name
                    for x in v
                )
                events = [x for (r, n), v in launches.items() if n == name for x in v[:4]][:8]
                item = {
                    "schema": "evidence/v1",
                    "id": item_id,
                    "kernels": [
                        {
                            "name": full,
                            "traced_name": name,
                            "launches": round(
                                sum(len(v) for (r, n), v in launches.items() if n == name)
                                * (by_function.fraction_of(part, min(of_rank))["launches"] if part else 1)
                            ),
                        }
                    ],
                    "grid_block": [
                        {"grid_block": json.loads(k), "launches": v} for k, v in kernel_args.most_common(8)
                    ],
                    "time": {
                        "ranks": [
                            by_function.scale_time(entry, part) if part else entry
                            for entry in time_of(name, ranks, launches)
                        ],
                        "denominator": "all kernel durations of that rank in the steps that ran as usual",
                        "per_step": "the rank-level figures divide by every counted step of every kind; by_step_kind has each kind alone",
                    },
                    "collective": collective_of(name, mine, ranks, launches),
                    "launch_events": events,
                    "framework_paths": paths_of(mine),
                    "stacks": [{k: v for k, v in s.items() if k not in ("native", "at")} for s in mine],
                    "launches_without_a_stack": without.get(name, 0),
                    "native_args": [
                        {
                            "op": h["op"],
                            "source": h["source"],
                            "level": h["level"],
                            "paired_by": h["paired_by"],
                            "events": h["events"],
                            "trace": h["trace"],
                            "correlation": h["correlation"],
                            "external_id": h["external_id"],
                            "args": [
                                {
                                    "position": p,
                                    "param": h["params"][p] if p < len(h["params"]) else None,
                                    "shape": x.get("dims"),
                                    "dtype": x.get("dtype"),
                                    "stride": x.get("strides"),
                                    "value": x.get("value"),
                                }
                                for p, x in enumerate(h["args"])
                            ],
                        }
                        for h in natives
                    ],
                    "contracts": contracts_said(answers, natives, full, states, root),
                    "source_in_tree": in_tree.get(name),
                    "routes": routes_said(tree_routes, mine, sources),
                    "routes_note": "hands_back lists the route body's conditions that return without calling an op, as written",
                    "aklr_frames_on_stack": sorted(
                        {
                            f"{f['rel'] or f['file']}:{f['line']} {f['function']}"
                            for s in mine
                            for f in s["frames"]
                            if f["package"] == "aklr"
                        }
                    ),
                    "origin": origin_of(full, name, tree_data, sources, root, mine),
                    "time_basis": by_function.basis(part, min(part["apportioned"]))
                    if part
                    else {"matched": 1.0, "apportioned": 0.0},
                    "fused_clues": fused_of(mine, root, full),
                    "missing": missing,
                }
                for route in item["routes"]:
                    route["source"] = body_of(root, route["file"], route["line"])
                    route["module_imported_under"] = imported_under(imports, route["file"])
                item |= aklr_on(mine, item["routes"])
                if part:
                    item["source_in_tree"] = dispatched_source(root, walker, contracts, mine, name, full)
                    item["split"] = {
                        "of": number,
                        "function": {"file": part["function"][0], "function": part["function"][1]},
                        "kernel_share": share[name],
                        "fraction": {str(r): by_function.fraction_of(part, r) for r in of_rank},
                        "kernel_wide": [
                            "grid_block",
                            "launch_events",
                            "collective",
                            "time.ranks[].one_launch_us",
                        ],
                    }
                (a.out / "items" / f"{item_id}.json").write_text(json.dumps(item, indent=1))
                if said_of := item["collective"]:
                    collectives.append(
                        {
                            "id": item["id"],
                            "kernel": full,
                            "share": item_share,
                            "share_mean": item_mean,
                            "last_arriving_rank": said_of["last_arriving_rank"],
                            **({"why": said_of["why"]} if "why" in said_of else {}),
                        }
                    )
                index.append(
                    {
                        "id": item["id"],
                        "file": f"items/{item_id}.json",
                        "kernel": full,
                        "share": item_share,
                        "share_mean": item_mean,
                        "us_per_step": {t["rank"]: t["us_per_step"] for t in item["time"]["ranks"]},
                    }
                )
                print(
                    f"{item_id} {item_share:6.2%} stacks={len(mine)} args={len(natives)} "
                    f"routes={len(item['routes'])} {full[:70]}",
                    flush=True,
                )
    lost = [
        {
            "kernel": plain.get(n, n),
            "id": next((x["id"] for x in index if x["kernel"] == plain.get(n, n)), None),
            "launches_dispatched": f["launches_dispatched"],
            "called_from": f["called_from"],
        }
        for n, f in in_tree.items()
        if not f["written_by_count"] and not f["library_kernel"]
    ]
    tree_check = {
        "rule": "every kernel that ran through AKLR's dispatcher is written by a kernel source of a schema of a contract "
        "its calling plugin function can call",
        "dispatched_kernels": len(in_tree),
        "library_kernels": [plain.get(n, n) for n, f in in_tree.items() if f["library_kernel"]],
        "without_source": lost,
        "tree_may_be_wrong": bool(lost),
    }

    world = next(iter(ranks.values()))["world_size"]
    problems = [
        f"source of {k}: {len(v.get('mismatched', []))} of {v['frames']} frames outside their function"
        + (f" ({v['why']})" if v.get("why") else "")
        for k, v in source_check.items()
        if v.get("mismatched") or (v["frames"] and not v["usable"])
    ]
    if not every_frame:
        problems.append("no trace holds Python stacks")
    if lost:
        problems.append("the tree may be wrong, no source for: " + ", ".join(x["kernel"][:50] for x in lost))
    if world and len(ranks) < world:
        problems.append(f"{len(ranks)} of {world} ranks timed")
    if a.check_only:
        for k, v in source_check.items():
            print(
                f"source {k}: {v['frames']} frames, {len(v.get('mismatched', []))} outside, usable={v['usable']}"
            )
        print(
            f"ranks timed: {sorted(ranks)} of world size {world}; steps {[v['steps'] for v in ranks.values()]}"
        )
        print(f"tree: {len(in_tree)} dispatched kernels, {len(lost)} without source")
        print("CHECK PASSED" if not problems else "CHECK FAILED: " + "; ".join(problems))
        return 3 if problems else 0

    pack = {
        "schema": "evidence/v1",
        "phase": "+".join(sorted({str(k[0]) for r in ranks.values() for k in r["kinds"]})),
        "load": load["name"],
        "inputs": {
            "traces": [
                {"path": p, "sha256": digest(p), "role": role}
                for role, files in (("timed", timed_traces), ("stacks", stack_traces))
                for p in files
            ],
            "tree": {"path": str(a.tree), "commit": commit_of(a.tree), "measured_files": used},
            "sources": {k: {"root": str(v.root)} for k, v in sources.items() if k != "aklr"},
            "program_sha256": digest(__file__),
        },
        "source_check": source_check,
        "tree_check": tree_check,
        "problems": problems,
        "collectives": collectives,
        "sample": {
            "ranks": list(ranks),
            "world_size": world,
            "ranks_not_timed": world - len(ranks) if world else None,
            "steps": {r: v["steps"] for r, v in ranks.items()},
            "kernel_us": {r: round(v["busy_us"], 1) for r, v in ranks.items()},
            "step_kinds": {
                r: [{"kind": list(map(str, k)), "steps": v["n"]} for k, v in x["kinds"].items()]
                for r, x in ranks.items()
            },
            "set_aside_steps": {r: v["set_aside"] for r, v in ranks.items()},
        },
        "items": index,
        "rest": [
            {
                "kernel": plain.get(n, n),
                "share": share[n],
                "share_mean": share_mean[n],
                "us": {
                    r: round(sum(k["kernels"].get(n, [0, 0])[1] for k in v["kinds"].values()), 1)
                    for r, v in ranks.items()
                },
            }
            for n in sorted(names, key=lambda n: -share[n])
            if max(share[n], share_mean[n]) < a.min_share
        ],
    }
    (a.out / "index.json").write_text(json.dumps(pack, indent=1))
    (a.out / "source_frames.json").write_text(json.dumps({k: v.frames for k, v in sources.items()}, indent=0))
    print(f"{len(index)} items, {len(pack['rest'])} kernels below {a.min_share:.1%} -> {a.out}")
    print(
        f"tree: {len(in_tree)} dispatched kernels, {len(lost)} without source"
        + ("" if not lost else " -- the tree may be wrong: " + ", ".join(x["kernel"][:50] for x in lost))
    )
    if problems:
        print("PROBLEMS: " + "; ".join(problems))
    for k, v in source_check.items():
        print(
            f"source {k}: first line {v.get('at_first_line')}, inside {v.get('inside_the_function')}, "
            f"outside {len(v.get('mismatched', []))} of {v['frames']}, usable={v['usable']}"
        )


def commit_of(tree):
    head = tree / ".git" / "HEAD"
    try:
        text = head.read_text().strip()
        if text.startswith("ref: "):
            return (tree / ".git" / text[5:]).read_text().strip()
        return text
    except OSError:
        return None


if __name__ == "__main__":
    sys.exit(main())
