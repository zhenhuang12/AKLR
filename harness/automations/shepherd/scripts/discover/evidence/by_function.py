"""A kernel launched from several framework functions is one hot spot per function: whose time is whose.

A kernel's time is measured on the timed traces, where a launch may have no stack of its own: the eager capture's
timing window records none, and a graph's replay has no launch call. ``pairs`` gives each timed launch the launch
that does have one, by its place among the steady step's launches (align.py) or by its position in the captured graph
(coverage.py). ``parts`` then tells the paired time by the function that launched it. What has no pair is shared out
in the ratio of what has one, and every part says how much of it that is.

The split is by the innermost model or layer function of a launch's stack (groups.function_of), not by shape.
"""

import collections
import os
import string

import groups

# past this share of a kernel's timed time apportioned, its parts say so among what they are missing
SAID_PAST = 0.2
# the time fields of an item in time.json; the launch count goes by the launches, the rest by the time
TIMES = (
    "us_per_step",
    "off_critical_path",
    "step_share",
    "share_of_kernel_time",
    "exclusive_us_per_step",
    "share_of_busy_time",
    "ceiling_step_share",
    "waiting_us_per_step",
    "compute_us_per_step",
)


def place(trace, correlation):
    return os.path.realpath(trace), correlation


# ----------------------------------------------------------------------------- the packer's side: which launch is which


def with_sizes(events, found):
    """``found`` (align.steps of ``events``) with each copy told apart by what it moves. A copy has neither grid nor
    workgroup, and align pairs no launch without them; its time goes by its bytes, so leaving it to be shared out by
    launch counts would be far off. Only the split reads pairs made this way; the gate on the two windows does not."""
    moved = {
        e["args"]["correlation"]: (e["args"]["bytes"],)
        for e in events
        if e.get("cat") == "kernel" and {"bytes", "correlation"} <= set(e.get("args") or {})
    }
    return [
        (
            kind,
            [
                ((key[0], moved[n], moved[n]) if n in moved and not key[1] else key, us, n)
                for key, us, n in launches
            ],
        )
        for kind, launches in found
    ]


def eager_pairs(timed, evidence):
    """{rank: [[kernel, us, trace with its stack or None, correlation there]]} of an eager capture's two windows."""
    import align
    import capture

    def steps(path):
        events = capture.read_events(path)[0]
        return with_sizes(events, align.steps(events)[0])

    out = {}
    for rank, path in sorted(timed.items()):
        slow, stacked = steps(path), steps(evidence[rank])
        pairs = align.match(slow, stacked)["pairs"]
        out[rank] = [
            [key[0], us, str(evidence[rank]) if launch in pairs else None, pairs.get(launch)]
            for _, launches in slow
            for key, us, launch in launches
        ]
    return out


def graph_pairs(timed, captures):
    """The same where steps replay graphs: a replayed kernel is the captured launch at its position; a launch of its
    own carries its stack in the timed trace itself."""
    import coverage

    held = [(path, coverage.captured(path)) for path in captures]
    graphs = [graph for _, graph in held]
    out = {}
    for rank, path in sorted(timed.items()):
        launches = coverage.Launches(coverage.read(path))
        rows, replays = [], set()
        for launch, streams, copies in coverage.replayed(launches):
            replays.add(launch["args"]["correlation"])
            found = coverage.match(streams, graphs)[0]
            kernels = [k for stream in streams.values() for k in stream]
            if found:
                source, graph = next(x for x in held if x[1] is found[0])
                paired = [(str(source), correlation) for correlation in graph["correlations"]]
            else:
                paired = [(None, None)] * len(kernels)
            for kernel, (trace, correlation) in zip(kernels, paired):
                rows.append([kernel["name"].removesuffix(".kd"), kernel.get("dur", 0.0), trace, correlation])
            rows += [[k["name"].removesuffix(".kd"), k.get("dur", 0.0), None, None] for k in copies]
        for correlation, kernels in launches.kernels.items():
            if correlation not in replays:
                rows += [
                    [k["name"].removesuffix(".kd"), k.get("dur", 0.0), str(path), correlation]
                    for k in kernels
                ]
        out[rank] = rows
    return out


# ----------------------------------------------------------------------------- the evidence program's side: the parts


def function_of(stack_paths):
    """The function a launch stack is one of; ``stack_paths``: evidence_pack.paths_of([stack])."""
    return groups.function_of({"framework_paths": stack_paths})


def measured(pairs, function_at):
    """{kernel: {rank: (us, launches, {function: us}, {function: launches})}} of the paired timed launches.
    ``function_at``: {place(trace, correlation): function}."""
    out = {}
    for rank, rows in pairs.items():
        for kernel, us, trace, correlation in rows:
            total = out.setdefault(kernel, {}).setdefault(
                int(rank), [0.0, 0, collections.Counter(), collections.Counter()]
            )
            total[0] += us
            total[1] += 1
            function = None if trace is None else function_at.get(place(trace, correlation))
            if function is not None:
                total[2][function] += us
                total[3][function] += 1
    return out


def parts(stacks, of_kernel, function_of_stack):
    """The hot spots of one kernel: [{"suffix", "function", "stacks", "fraction": {rank: {"us", "launches"}},
    "apportioned": {rank: share of the kernel's time}}], the largest first; None where it is one hot spot.

    ``stacks``: the kernel's launch stacks; ``of_kernel``: its entry of ``measured`` (None: no launch was paired)."""
    by_function = collections.defaultdict(list)
    for stack in stacks:
        by_function[function_of_stack(stack)].append(stack)
    if len(by_function) < 2:
        return None, []
    ranks = sorted(of_kernel or {})
    seen = {f: sum(of_kernel[r][2][f] for r in ranks[:1]) for f in by_function} if ranks else {}
    if sum(seen.values()):
        timed = [f for f in by_function if seen[f] > 0]
    else:  # no launch of it was paired: by the launches the stacks count, all of it apportioned
        seen = {f: sum(s["launches"] for s in found) for f, found in by_function.items()}
        timed, ranks = list(by_function), ranks or [0]
        of_kernel = None
    untimed = sorted(f for f in by_function if f not in timed)
    if len(timed) < 2:
        return None, untimed
    out = []
    for function in sorted(timed, key=lambda f: (-seen[f], f)):
        fraction, apportioned = {}, {}
        for rank in ranks:
            us, _, by_us, by_launches = of_kernel[rank] if of_kernel else (0.0, 0, {}, {})
            paired_us, paired_n = sum(by_us.values()), sum(by_launches.values())
            if (
                not paired_us
            ):  # this rank paired none: it goes by the ratio the first rank, or the stacks, give
                first = of_kernel[ranks[0]] if of_kernel else None
                by_us = first[2] if first else seen
                by_launches = first[3] if first else seen
                paired_n = sum(by_launches.values())
            fraction[rank] = {
                "us": by_us[function] / sum(by_us.values()),
                "launches": by_launches[function] / paired_n if paired_n else 0.0,
            }
            apportioned[rank] = 1.0 - paired_us / us if us else 1.0
        out.append(
            {
                "function": function,
                "stacks": by_function[function],
                "fraction": fraction,
                "apportioned": apportioned,
            }
        )
    for part, letter in zip(out, suffixes()):
        part["suffix"] = letter
    return out, untimed


def suffixes():
    yield from string.ascii_lowercase
    for first in string.ascii_lowercase:
        for second in string.ascii_lowercase:
            yield first + second


def basis(part, rank):
    apportioned = round(max(0.0, part["apportioned"][rank]), 4)  # the sums differ in the last place
    return {"matched": round(1.0 - apportioned, 4), "apportioned": apportioned}


def fraction_of(part, rank):
    """A rank the pairs hold nothing of goes by the first rank's ratio."""
    return part["fraction"].get(rank) or part["fraction"][min(part["fraction"])]


def scale_time(rank_entry, part):
    """One rank's entry of an item's "time" (evidence_pack.time_of), cut to the part."""
    f = fraction_of(part, rank_entry["rank"])
    out = dict(rank_entry)
    for field in ("us", "us_per_step", "share"):
        out[field] = out[field] * f["us"]
    for field in ("launches", "launches_per_step"):
        out[field] = round(out[field] * f["launches"], 3)
    out["by_step_kind"] = {
        kind: held
        | {
            "us": round(held["us"] * f["us"], 1),
            "us_per_step": round(held["us_per_step"] * f["us"], 3),
            "launches": round(held["launches"] * f["launches"], 3),
            "launches_per_step": round(held["launches_per_step"] * f["launches"], 3),
        }
        for kind, held in out["by_step_kind"].items()
    }
    return out


def scale_times(said, items):
    """time.json as times.build made it from the kernel names: each part gets its share of its kernel's numbers."""
    split = {i: item["split"]["fraction"] for i, item in items.items() if item.get("split")}
    ranks = [(said["rank"], said["items"])]
    ranks += [(int(rank), held["items"]) for rank, held in said.get("other_ranks", {}).items() if held]
    for rank, numbers in ranks:
        for item, fraction in split.items():
            if item not in numbers:
                continue
            f = fraction.get(str(rank)) or fraction[min(fraction, key=int)]
            for field in TIMES:
                if numbers[item].get(field) is not None:
                    numbers[item][field] = round(numbers[item][field] * f["us"], 6)
            numbers[item]["launches_per_step"] = round(numbers[item]["launches_per_step"] * f["launches"], 3)
    return said
