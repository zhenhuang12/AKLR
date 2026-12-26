"""time.json: what a step of each rank takes, what each hot spot takes of it, and what part of a request the phase is.

A step is one turn of the engine's loop: in SGLang with a draft model, a DRAFT and the VERIFY beside it; else one step
span. It lasts from its own start to the next one's start. A steady step has the usual stages and is not over three
times the median. Nothing here is filled in: a number the sample does not give is left out.
"""

import bisect
import collections
import json
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import capture  # noqa: E402

FLOOR_PERCENTILE = 5
LONG_STEP = 3.0
IDLE = {"IDLE", "EMPTY"}
SINGLE_STEP = (
    "median over steady steps of: this step's start to its last kernel's end -- the requests of this window "
    "were sent one at a time, so the time to the next step holds the wait for the next request"
)
DEFINITIONS = {
    "step_us_median": "median over steady steps of: this step's start to the next step's start (CPU step spans)",
    "us_per_step": "sum of the kernel's launch durations in steady steps / number of steady steps",
    "launch_floor_us": f"percentile {FLOOR_PERCENTILE} (nearest rank) of all kernel launch durations in steady steps",
    "one_launch_us_median": "median launch duration of the kernel in steady steps",
    "off_critical_path": "per step, time of this kernel's launches on streams other than the main one (the stream with "
    "most kernel time) while the main stream was busy; null when streams are not recorded",
    "step_share": "us_per_step / the step time step_from names: the baseline server's (step_us_baseline) or "
    "step_us_median of the sampled window",
    "share_of_kernel_time": "the kernel's time / all kernel time of the steady steps: not the same number as step_share",
    "exclusive_us_per_step": "per step, time in which this kernel was the only one running on the card",
    "share_of_busy_time": "us_per_step / the time per step in which any kernel ran: beside step_share, not instead",
    "ceiling_step_share": "step_share * (1 - launch_floor_us / one_launch_us_median), 0 when the median is at the floor",
}


def client_metrics(root):
    """The TTFT and TPOT the sample folder holds, with where they came from; None when it holds neither."""
    root = Path(root)
    for name, key, statistic, note in (
        ("measured.json", "baseline", "p90", ""),
        (
            "client/dry-run/result.json",
            None,
            "mean",
            "the profile run's own warm-up wave: it may include first-time compiles",
        ),
    ):
        path = root / name
        if not path.is_file():
            continue
        said = json.loads(path.read_text())  # a file that is there and cannot be read stops the pack
        said = said.get(key) if key else said
        if not said or f"{statistic}_ttft_ms" not in said or f"{statistic}_tpot_ms" not in said:
            continue  # this source does not report the two times
        ttft, tpot = float(said[f"{statistic}_ttft_ms"]), float(said[f"{statistic}_tpot_ms"])
        if ttft > 0 and tpot > 0:
            return {"source": name, "statistic": statistic, "ttft_ms": ttft, "tpot_ms": tpot, "note": note}
    return None


def request_of(metrics, phase, output_tokens):
    if not metrics or not output_tokens or output_tokens < 2:
        return None
    before = metrics["ttft_ms"]
    after = (output_tokens - 1) * metrics["tpot_ms"]
    prefill = before / (before + after)
    basis = (
        f"{metrics['statistic']} TTFT {before:.1f} ms and TPOT {metrics['tpot_ms']:.3f} ms of {metrics['source']}, "
        f"{output_tokens} output tokens: prefill = TTFT / (TTFT + (output - 1) x TPOT), queueing included; decode "
        "is the rest" + (f"; {metrics['note']}" if metrics["note"] else "")
    )
    return {"phase_fraction": round(prefill if phase == "prefill" else 1 - prefill, 4), "basis": basis}


def percentile(values, part):
    values = sorted(values)
    return values[max(0, -(-part * len(values) // 100) - 1)]


def iterations(events):
    """[{"start", "stages", "launches": [(kernel, ts, dur, stream)], "issued": [(launch call's ts, (kernel, grid,
    block), dur, host pid, correlation)]}] of one trace, in order."""
    runtime, spans, kernels = {}, [], []
    for e in events:
        cat = e.get("cat")
        if cat == "kernel":
            kernels.append(e)
        elif cat in ("cuda_runtime", "cuda_driver"):
            if "correlation" in (e.get("args") or {}):
                runtime[e["args"]["correlation"]] = e
        elif cat == "user_annotation" and e.get("ph") == "X" and (step := capture.steps_of.step_of(e)):
            spans.append((e["ts"], (e.get("pid"), e.get("tid")), step["stage"], step["framework"]))
    spans.sort()
    busy = [s for s in spans if s[2] not in IDLE]
    if not busy:
        return []
    drafted = busy[0][3] == "sglang" and {"DRAFT", "VERIFY"} <= {s[2] for s in busy}
    anchor = busy[0][2] if drafted else None
    out, owner, starts = [], {}, collections.defaultdict(list)
    for ts, thread, stage, _ in spans:
        if stage not in IDLE and (anchor is None or stage == anchor or not out):
            out.append({"start": ts, "stages": [], "launches": [], "issued": []})
        if not out:
            continue
        if stage not in IDLE:
            out[-1]["stages"].append(stage)
        owner[thread, len(starts[thread])] = len(out) - 1
        starts[thread].append(ts)
    for e in kernels:
        args = e.get("args") or {}
        launch = runtime.get(args.get("correlation"))
        if launch is None:
            continue
        thread = launch.get("pid"), launch.get("tid")
        i = bisect.bisect_right(starts.get(thread, []), launch["ts"]) - 1
        if i >= 0:
            step, name = out[owner[thread, i]], e["name"].removesuffix(".kd")
            step["launches"].append((name, e["ts"], e.get("dur", 0.0), args.get("stream")))
            shape = tuple(tuple(args.get(k) or ()) for k in ("grid", "block"))
            step["issued"].append(
                (launch["ts"], (name, *shape), e.get("dur", 0.0), thread[0], args.get("correlation"))
            )
    return out


def steady(found, own=False):
    """(the steady steps, [their walls], how many were set aside and why). ``own``: a step lasts to its own last
    kernel's end, not to the next step's start -- for steps sent one at a time, with a wait between them."""
    if not found:
        return [], [], {}
    usual = collections.Counter(tuple(x["stages"]) for x in found).most_common(1)[0][0]
    if own:
        walls = {
            i: max(ts + dur for _, ts, dur, _ in a["launches"]) - a["start"]
            for i, a in enumerate(found)
            if a["launches"]
        }
    else:
        walls = {i: b["start"] - a["start"] for i, (a, b) in enumerate(zip(found, found[1:]))}
    median = statistics.median(walls.values()) if walls else None
    keep, lasted, aside = [], [], collections.Counter()
    for i, step in enumerate(found):
        if tuple(step["stages"]) != usual:
            aside["other stages"] += 1
        elif not step["launches"]:
            aside["no kernel"] += 1
        elif median and walls.get(i, 0) > LONG_STEP * median:
            aside["over three times the median"] += 1
        else:
            keep.append(step)
            if i in walls:
                lasted.append(walls[i])
    return keep, lasted, dict(aside)


def sweep(launches):
    """({kernel: us it ran alone}, union us, main stream, merged intervals of the main stream)."""
    points = sorted(
        [(ts, 1, i) for i, (_, ts, _, _) in enumerate(launches)]
        + [(ts + dur, -1, i) for i, (_, ts, dur, _) in enumerate(launches)]
    )
    alone, running, last, union = collections.Counter(), set(), None, 0.0
    for at, what, i in points:
        if running:
            union += at - last
        if len(running) == 1:
            alone[launches[next(iter(running))][0]] += at - last
        running.add(i) if what > 0 else running.discard(i)
        last = at
    by_stream = collections.Counter()
    for _, _, dur, stream in launches:
        if stream is not None:
            by_stream[stream] += dur
    main = by_stream.most_common(1)[0][0] if by_stream else None
    merged = []
    for ts, end in sorted((ts, ts + dur) for _, ts, dur, stream in launches if stream == main):
        if merged and ts <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([ts, end])
    return alone, union, main, merged


def covered(merged, starts, ts, end):
    i, total = max(bisect.bisect_right(starts, ts) - 1, 0), 0.0
    while i < len(merged) and merged[i][0] < end:
        total += max(0.0, min(end, merged[i][1]) - max(ts, merged[i][0]))
        i += 1
    return total


def baseline_of(capture_dir):
    """step_time.json beside the sample's folder (the parent of the capture's), or None. A sample it calls unusable is
    refused: its sampling disturbed the server it was taken from."""
    path = Path(capture_dir).resolve().parent / "step_time.json"
    if not path.is_file():
        return None
    if not path.resolve().is_relative_to(path.parent):
        raise ValueError(f"{path}: leads elsewhere, and is not read")
    said = json.loads(path.read_text())
    if said.get("usable") is False:
        raise ValueError(f"{path}: usable is false, this sample is not to be packed")
    return said


def baseline_step_us(said, phase):
    """The baseline server's step of a phase in microseconds, or None: share_denominator_ms is the decode step (from
    the median inter-token latency); prefill has its own field, where the sample holds one."""
    value = (said or {}).get("share_denominator_ms" if phase == "decode" else "prefill_denominator_ms")
    return float(value) * 1000.0 if value else None


def rank_times(events, names, own=False, baseline=None):
    """The numbers of one rank; ``names``: {item id: traced kernel name}. None when the trace has no steady step.
    ``baseline``: the step, in microseconds, that shares are of; else the median step of the trace."""
    keep, walls, aside = steady(iterations(events), own)
    if not keep or not walls:
        return None
    every = [x for step in keep for x in step["launches"]]
    n, wall = len(keep), statistics.median(walls)
    floor = percentile([x[2] for x in every], FLOOR_PERCENTILE)
    alone, union, main, merged = sweep(every)
    starts = [a for a, _ in merged]
    total = sum(x[2] for x in every)
    mine = collections.defaultdict(list)
    for x in every:
        mine[x[0]].append(x)
    anywhere = collections.defaultdict(list)
    for e in events:
        if e.get("cat") == "kernel":
            anywhere[e["name"].removesuffix(".kd")].append(e.get("dur", 0.0))
    items = {}
    for item, name in names.items():
        held = mine.get(name, [])
        durations = [x[2] for x in held] or anywhere.get(name)
        if not durations:
            continue
        us, median = sum(x[2] for x in held) / n, statistics.median(durations)
        off = None
        if main is not None and all(x[3] is not None for x in held):
            off = sum(covered(merged, starts, ts, ts + dur) for _, ts, dur, s in held if s != main) / n
        share = us / (baseline or wall)
        items[item] = {
            "us_per_step": round(us, 3),
            "one_launch_us_median": round(median, 3),
            "off_critical_path": None if off is None else round(off, 3),
            "launches_per_step": round(len(held) / n, 3),
            "step_share": round(share, 6),
            "share_of_kernel_time": round(sum(x[2] for x in held) / total, 6),
            "exclusive_us_per_step": round(alone[name] / n, 3),
            "share_of_busy_time": round(sum(x[2] for x in held) / union, 6) if union else None,
            "ceiling_step_share": round(share * max(0.0, 1 - floor / median), 6) if median > 0 else 0.0,
        }
        if not held:
            items[item]["note"] = "no launch in a steady step: the median is over every launch of the window"
    return {
        "step_us_median": round(wall, 1),
        "launch_floor_us": round(floor, 3),
        "steady_steps": n,
        "step_walls_measured": len(walls),
        "steps_set_aside": aside,
        "kernel_busy_us_per_step": round(union / n, 1),
        "idle_us_per_step": round(max(0.0, wall - union / n), 1),
        "stages_of_a_step": keep[0]["stages"],
        "items": items,
    }


def build(timed, phase, items, collectives, metrics, output_tokens, single_requests=False, baseline=None):
    """The document for one phase. ``timed``: {rank: trace path}; ``items``: {id: traced name};
    ``collectives``: {id: the pack's collective block}; ``baseline``: baseline_step_us of the phase."""
    ranks = {}
    for rank, path in sorted(timed.items()):
        events, _ = capture.read_events(path)
        ranks[rank] = rank_times(events, items, single_requests, baseline)
        del events
    first = min(ranks)
    if ranks[first] is None:
        raise ValueError(f"{phase}: rank {first} has no two steady steps to measure a step by")
    top = ranks[first]
    for item, said in (collectives or {}).items():
        last = (said or {}).get("last_arriving_rank")
        if item in top["items"] and said:
            waiting = (
                max(0.0, top["items"][item]["us_per_step"] - last["us_per_step_estimate"]) if last else None
            )
            top["items"][item] |= {
                "collective": True,
                "waiting_us_per_step": None if waiting is None else round(waiting, 3),
                "compute_us_per_step": last and last["us_per_step_estimate"],
            }
    out = {
        "schema": "aklr-times/1",
        "rank": first,
        "phase": phase,
        "step_us_median": top["step_us_median"],
        "step_from": "baseline" if baseline else "window",
        "launch_floor_us": top["launch_floor_us"],
        "items": top["items"],
    }
    if baseline:
        out["step_us_baseline"] = round(baseline, 1)
    if request := request_of(metrics, phase, output_tokens):
        out["request"] = request
    out["definitions"] = DEFINITIONS | ({"step_us_median": SINGLE_STEP} if single_requests else {})
    out["of_rank"] = {k: v for k, v in top.items() if k not in ("items", "step_us_median", "launch_floor_us")}
    out["other_ranks"] = {str(r): v for r, v in ranks.items() if r != first}
    out["profiled"] = "durations and step times were taken with the profiler on, which lengthens steps"
    return out
