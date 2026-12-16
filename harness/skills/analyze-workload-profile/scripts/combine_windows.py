USAGE = """The hotspots of a run over its profiled windows: hotspot.json, the one file the analysis hands on.

Usage: combine_windows.py --profile WINDOW_JSON REDUCTION FINDINGS [--profile ...] [--code WINDOW CODE_JSON ...]
           [--window WINDOW_JSON ...] [--prediction prediction.json] [--run-start metrics.prom]
           [--trace-file WINDOW PATH ...] [--floor 0.01] [--output hotspot.json]

`hotspots` is what an optimizer acts on without reading anything else: one entry per hotspot over all the
windows, largest first by its share of a step of the stratum it is in.

- kind: `code`, an engine function (attribute_code.py on a window taken with stacks, given as --code WINDOW
  CODE_JSON); `kernel`, a GPU kernel no engine function is known for (the kernels of diagnose.py, one entry per
  kernel and stratum; and its kernel-fragmented finding, which is the same device time seen by call length and
  says so under `overlaps`); `host`, time the device waited for the host (host-bound, launch-bound,
  transfer-sync, off-server); `stall` (a host-bound finding with a stall, compile-bound).
- where: package, file, line, function and frames (the engine frames above it, outermost first), null where a
  window with stacks has not named them; for a kernel, `symbol`; for host time, `host`.
- stratum, and feeds, the request metrics that stratum's step reaches: a decode step (a DECODE or VERIFY span,
  or a stratum the per-token histogram times) inter-token latency and output throughput; a prefill step (an
  EXTEND or PREFILL span, or one that carries prompt tokens) the time to first token and input throughput.
- share_of_step: min, median and max over the windows, and `of`, what it is a share of: `unprofiled step`
  where an anchor times the stratum's step (share_step of diagnose.py; for a function, the device time of its
  kernels per step over that step), else `profiled step` (the device time of the kernels launched in the
  stratum under the profiler; for a function, that plus host time with the device idle), else `profiled
  window`. Only the windows of the best basis are in the range, and `windows` under it names them.
  ms_per_step is the same time per step. Entries are ranked within their basis, the unprofiled step first:
  shares of different things are not one order. `rank` is the place in the list.
- kernels (kernel, symbol, calls, gpu_ms) and ops (op, input_dims, input_types, calls) are those of the window
  where the share is largest.
- windows: every window it was seen in. status: `confirmed` when two or more of them have no failed closure
  or timestamps check, or, for a function seen in one window with stacks, when the kernels carrying at least
  half of its device time are confirmed in that stratum (`confirmed_by` says which); `overturned` when a
  later window gives a kernel the verdict wait after work, or when a hotspot of 5% or more is absent from
  the two latest windows that hold its stratum; else `seen once`.
- verdict: work, wait or not established, as diagnose.py gives it per kernel; for a function, work when
  kernels with that verdict carry 80% of its device time, wait when waiting ones carry half.
- predicted_gain (--prediction, the document of predict_gain.py): the finding it is the prediction of and, for
  each metric the stratum feeds, the baseline and the metric with the cause removed entirely as [near, middle,
  far]: a limit, not a forecast. Null where predict_gain.py has no finding for it: a function names the
  findings of its kernels under `gaps`, for `predict_gain.py --experiment`.
- gaps: what is still unknown about it.

`strata` lists each stratum with what it feeds, its windows, those with stacks, its step time and which kind
of entry describes it (`view`). `timeline` lists every window of the run in time (--window adds the plain
ones): profiled or not, with stacks or not, why it was taken, and the confirmed hotspots it holds. `stacks`
says which windows had Python stacks, and when none had, the command that takes one. Entries under --floor in
every window are counted in `below_floor` and not listed.

`weighted` says whether the windows are weighed by the run (a server histogram matched the traces' steps and
their sizes). `coverage_warnings` lists, in short sentences, an unweighted handoff and each stratum with under
20 profiled steps or under two windows with stacks: what an optimizer reads there is thin.

The rest of the document is the run-wide kernel estimate.

A profiled window is a few seconds of a run that lasts minutes to hours, and the steps it holds are not the
run's mix. This weighs what the windows found by what the run did, and says what they did not see. Give every
profiled window of one run: its window.json (observe_window.py --profile, beside its two scrapes), its
reduction (reduce_trace.py) and its findings (diagnose.py, with the checks, so that steps are anchored).

- `by_window` preserves each window's ranked findings and kernel measurements even if scrapes or step
  counts are unavailable. Each --trace-file WINDOW PATH adds a raw trace path relative to the output.
- The run's steps are counted by the server: the histogram that counts engine steps is the one whose count, in
  each profiled window, is the number of steps the trace holds (within 25%), and its bins are sizes of a step.
  The run is what it counted from --run-start (a scrape saved when the measured phase began; without it, from
  the server's start, warm-up included) to the last window's end.
- A stratum of a trace is placed in the run's bins by its steps' size: the integers of its step spans' names
  (`sizes` of reduce_trace.py) that add up, over the windows together, to what the histogram summed in them
  (within 35%; a span may count scheduled tokens where the server counts generated ones).
  The strata one timing histogram anchors are one class with every bin up to theirs: such steps differ in what
  the server counts as their size, not in what they are. Each larger bin is a class of its own.
- Per class: the run's steps and amount (count times bin bound; the last bin takes the rest of the sum), the
  steps the windows profiled, the time of one step (the unprofiled step of the anchor, a histogram's or a
  capture of host activity's; for steps neither times, the span's time under the profiler, an upper bound,
  marked `anchored: false`), and so the run's time in the class. expected_per_window is how many such steps
  one more window like these would hold, and windows_for_four how many windows give the four steps a period
  needs.
- `kernels` ranks run-wide hotspots by each kernel's work per step in each class (from the findings' verdicts:
  a wait is not work), times the run's steps of the class. share_of_run is of the run's time in the classes the
  windows cover. Kernels launched outside every step span are spread over a window's steps.
- `uncovered` lists the classes the run spent steps in and no window holds, with their share of the run's steps
  and amount: the hotspots in these classes are unknown. `capture_next` says what to capture, largest amount first.
- `load` is the share of the run's steps and amount per class, which later weighs a prediction by regime.
- `unnamed` is what still has no name, largest first, each part with what it is a share of and what would
  name it. Of the windows' wall time, added over the windows (`unnamed` of each findings document): GPU idle
  under no host event, stalls with no reading, kernels with no verdict, and steps no anchor reaches (named,
  and sized under the profiler only). Of the run: the steps and the amount in size classes no window holds,
  the time in classes the windows hold and no anchor times, and the kernels with no verdict weighed by the
  run's steps. A server whose steps no histogram counts has the windows' parts alone, and the row of the
  classes no window holds says so.

A server with no histogram of its steps (the document says which were tried) leaves the windows unweighted.
"""

import argparse
import collections
import hashlib
import itertools
import json
import os
import re
import statistics
import sys
from pathlib import Path


class Windows:
    def __init__(self, profiles, run_start):
        self.profiles = []
        scrapes = {}
        for window, reduction, findings in profiles:
            found = json.loads(findings.read_text())
            ranks = json.loads(reduction.read_text())["traces"]
            trace = next((t for t in ranks if t["trace"] == found["trace"]), None)
            if trace is None:
                sys.exit(
                    f"combine_windows: {findings} is of trace {found['trace']}, which {reduction} does not hold"
                )
            self.profiles.append(
                {
                    "window": window.parent.name,
                    "ranks": [t["trace"] for t in ranks],
                    "seconds": json.loads(window.read_text())["wall_s"],
                    "trace": trace,
                    "taken": json.loads(window.read_text()),
                    "findings": found,
                    "first": window.with_name("metrics-first.prom"),
                    "last": window.with_name("metrics-last.prom"),
                }
            )
        paths = [p[key] for p in self.profiles for key in ("first", "last")]
        self.missing = [f"{path.parent.name}/{path.name}" for path in paths if not path.is_file()]
        self.since = "--run-start" if run_start else "the server's start, warm-up included"
        self.histogram, self.positions, self.size_error, self.tried = None, None, None, {}
        if self.missing:
            return
        for path in paths + [run_start]:
            table = scrapes[path] = collections.defaultdict(collections.Counter)
            for line in path.read_text().splitlines() if path else []:
                match = re.match(r"(\S+?)_(bucket|sum)(?:\{(.*)\})? (\S+)$", line)
                if match and not re.search(r"second|time|latency|duration", match[1]):
                    bound = re.search(r'(?:^|,)le="([^"]+)"', match[3] or "")
                    if bound or match[2] == "sum":
                        table[match[1]][float(bound[1]) if bound else "sum"] += float(match[4])
        for profile in self.profiles:
            profile["counted"] = {
                name: {
                    key: value - scrapes[profile["first"]].get(name, {}).get(key, 0.0)
                    for key, value in counts.items()
                }
                for name, counts in scrapes[profile["last"]].items()
            }
            rows = [row for row in profile["findings"]["strata"] if "capture" not in row]
            anchored = {phase for row in rows for phase in row["phases"]}
            profile["anchored"] = anchored
            profile["iterations"] = sum(row["steps"] for row in rows) + sum(
                phase["steps"]
                for phase in profile["trace"]["phases"]
                if phase["steps"] and phase["phase"] not in anchored
            )
        latest = max(
            (scrapes[profile["last"]] for profile in self.profiles),
            key=lambda table: sum(counts.get(float("inf"), 0.0) for counts in table.values()),
        )
        self.run = {
            name: {
                key: value - scrapes[run_start].get(name, {}).get(key, 0.0) for key, value in counts.items()
            }
            for name, counts in latest.items()
        }
        tried = {
            name: max(
                abs(
                    profile["counted"].get(name, {}).get(float("inf"), 0.0) / max(profile["iterations"], 1)
                    - 1
                )
                for profile in self.profiles
            )
            for name, counts in latest.items()
            if len([key for key in counts if key != "sum"]) > 2
        }
        self.tried = {
            name: round(error, 3) for name, error in sorted(tried.items(), key=lambda item: item[1])
        }
        self.histogram = min(tried, key=tried.get) if tried and min(tried.values()) <= 0.25 else None
        if self.histogram:
            width = max(
                (
                    len(phase.get("sizes", []))
                    for profile in self.profiles
                    for phase in profile["trace"]["phases"]
                ),
                default=0,
            )
            errors = {}
            summed = sum(profile["counted"][self.histogram]["sum"] for profile in self.profiles)
            for count in range(1, min(width, 6) + 1):
                for positions in itertools.combinations(range(min(width, 6)), count):
                    errors[positions] = abs(
                        sum(
                            phase["sizes"][index]
                            for profile in self.profiles
                            for phase in profile["trace"]["phases"]
                            for index in positions
                            if index < len(phase.get("sizes", []))
                        )
                        / max(summed, 1e-9)
                        - 1
                    )
            if errors and min(errors.values()) <= 0.35:
                self.positions = min(errors, key=errors.get)
            self.size_error = round(min(errors.values()), 3) if errors else None

    def classes(self):
        counts = self.run[self.histogram]
        bounds = sorted(bound for bound in counts if bound != "sum")
        below = [counts[bound] for bound in bounds]
        steps = [after - before for before, after in zip([0.0, *below], below)]
        amount = [count * bound for count, bound in zip(steps[:-1], bounds)]
        amount.append(max(counts["sum"] - sum(amount), steps[-1] * bounds[-2]))
        placed = []
        for profile in self.profiles:
            where = {}
            for phase in profile["trace"]["phases"]:
                if phase["steps"] and phase.get("sizes") and self.positions:
                    size = sum(
                        phase["sizes"][index] for index in self.positions if index < len(phase["sizes"])
                    )
                    where[phase["phase"]] = next(
                        index for index, bound in enumerate(bounds) if size / phase["steps"] <= bound
                    )
            placed.append(where)
        merged = max(
            (
                index
                for profile, where in zip(self.profiles, placed)
                for phase, index in where.items()
                if phase in profile["anchored"]
            ),
            default=-1,
        )
        rows = [{"bins": [0, merged]}] * (merged >= 0) + [
            {"bins": [index, index]} for index in range(merged + 1, len(bounds))
        ]
        for row in rows:
            low, high = row["bins"]
            row.update(
                {
                    "class": f"({bounds[low - 1] if low else 0}, {bounds[high]}]",
                    "run_steps": sum(steps[low : high + 1]),
                    "run_amount": sum(amount[low : high + 1]),
                    "profiled_steps": 0,
                    "windows": 0,
                    "step_ms_total": 0.0,
                    "anchored": True,
                    "phases": set(),
                    "work": collections.Counter(),
                    "verdicts": collections.defaultdict(collections.Counter),
                }
            )
        for profile, where in zip(self.profiles, placed):
            of = {
                phase: next(row for row in rows if row["bins"][0] <= index <= row["bins"][1])
                for phase, index in where.items()
            }
            anchors = {
                phase: row["unprofiled_step_ms"]
                for row in profile["findings"]["strata"]
                for phase in row["phases"]
            }
            seen = collections.Counter()
            for phase in profile["trace"]["phases"]:
                if phase["phase"] in of:
                    row = of[phase["phase"]]
                    row["profiled_steps"] += phase["steps"]
                    seen[row["class"]] += phase["steps"]
                    row["phases"].add(phase["phase"])
                    row["anchored"] &= phase["phase"] in anchors
                    row["step_ms_total"] += (
                        phase["steps"] * anchors[phase["phase"]]
                        if phase["phase"] in anchors
                        else phase["host_ms"]
                    )
            for row in rows:
                row["windows"] += row["class"] in seen
            for kernel in profile["findings"]["kernels"]:
                for part in kernel["phases"]:
                    if part["phase"] in of:
                        shares = {of[part["phase"]]["class"]: 1.0}
                    elif part["phase"] in profile["anchored"] and merged >= 0:
                        shares = {rows[0]["class"]: 1.0}
                    else:
                        shares = {name: count / sum(seen.values()) for name, count in seen.items()}
                    for name, share in shares.items():
                        row = next(row for row in rows if row["class"] == name)
                        row["work"][kernel["symbol"]] += share * part["work_ms"]
                        row["verdicts"][kernel["symbol"]][kernel["verdict"]] += 1
                        row.setdefault("names", {})[kernel["symbol"]] = kernel["kernel"]
        return rows

    def hotspot(self, top):
        document = {
            "windows": len(self.profiles),
            "since": self.since,
            "step_histogram": self.histogram,
            "histograms_tried": self.tried,
            "size_positions": self.positions and list(self.positions),
            "size_error": self.size_error,
            "weighted": bool(self.histogram and self.positions),
            "classes": [],
            "kernels": [],
            "uncovered": [],
            "capture_next": [],
        }
        document["by_window"] = []
        for profile in self.profiles:
            found = profile["findings"]
            document["by_window"].append(
                {
                    "window": profile["window"],
                    "rank_traces": profile["ranks"],
                    "reference_trace": found["trace"],
                    "wall_ms": found["wall_ms"],
                    "findings": found.get("findings", []),
                    "kernels": [
                        {
                            key: kernel[key]
                            for key in ("kernel", "symbol", "calls", "gpu_ms", "verdict")
                            if key in kernel
                        }
                        for kernel in found["kernels"]
                    ],
                }
            )
        if self.missing:
            document["capture_next"].append(
                "Run-wide weights are unavailable. Collect the missing metrics scrapes: "
                + ", ".join(self.missing)
            )
        elif not self.histogram:
            document["capture_next"].append(
                "no histogram of the server counts the engine's steps as the traces do (closest: "
                f"{list(self.tried.items())[:3]}): the windows are not weighed by the run; a server metric observed "
                "once per engine step, with the step's size, would do it"
            )
        elif not self.positions:
            detail = (
                f"closest within {self.size_error:.0%}"
                if self.size_error is not None
                else "no step sizes recorded"
            )
            document["capture_next"].append(
                f"{self.histogram} counts the steps, but no integers of the step spans' names add up to what it "
                f"summed ({detail}): the strata are not placed in its bins"
            )
        else:
            rows = self.classes()
            steps, amount = sum(row["run_steps"] for row in rows), sum(row["run_amount"] for row in rows)
            per_window = statistics.mean(profile["iterations"] for profile in self.profiles)
            seconds = statistics.mean(profile["seconds"] for profile in self.profiles)
            covered = [row for row in rows if row["profiled_steps"]]
            whole = sum(row["run_steps"] * row["step_ms_total"] / row["profiled_steps"] for row in covered)
            totals, names, verdicts = collections.Counter(), {}, collections.defaultdict(collections.Counter)
            for row in rows:
                step = row["step_ms_total"] / row["profiled_steps"] if row["profiled_steps"] else None
                expected = row["run_steps"] / max(steps, 1) * per_window
                entry = {
                    "class": row["class"],
                    "run_steps": int(row["run_steps"]),
                    "run_steps_share": round(row["run_steps"] / max(steps, 1), 4),
                    "run_amount_share": round(row["run_amount"] / max(amount, 1e-9), 4),
                    "profiled_steps": row["profiled_steps"],
                    "windows": row["windows"],
                    "step_ms": step and round(step, 3),
                    "anchored": bool(row["profiled_steps"]) and row["anchored"],
                    "run_time_ms": step and round(row["run_steps"] * step, 1),
                    "run_time_share": step and round(row["run_steps"] * step / max(whole, 1e-9), 4),
                    "expected_per_window": round(expected, 2),
                    "windows_for_four": round(4 / expected, 1) if expected else None,
                    "phases": sorted(row["phases"]),
                }
                document["classes"].append(entry)
                for symbol, work in row["work"].items() if row["profiled_steps"] else ():
                    totals[symbol] += row["run_steps"] * work / row["profiled_steps"]
                    names[symbol] = row["names"][symbol]
                    verdicts[symbol].update(row["verdicts"][symbol])
                if row["run_steps"] and not row["profiled_steps"]:
                    document["uncovered"].append(
                        {
                            key: entry[key]
                            for key in (
                                "class",
                                "run_steps",
                                "run_steps_share",
                                "run_amount_share",
                                "expected_per_window",
                                "windows_for_four",
                            )
                        }
                    )
            document["kernels"] = [
                {
                    "kernel": names[symbol],
                    "symbol": symbol,
                    "run_ms": round(time, 1),
                    "share_of_run": round(time / max(whole, 1e-9), 4),
                    "verdict": "wait"
                    if verdicts[symbol]["wait"]
                    else "work"
                    if set(verdicts[symbol]) == {"work"}
                    else "not established",
                    "verdicts": dict(verdicts[symbol]),
                }
                for symbol, time in totals.most_common(top)
            ]
            document["kernels_outside"] = {
                "kernels": max(0, len(totals) - top),
                "run_ms": round(sum(time for _, time in totals.most_common()[top:]), 1),
            }
            document["covered"] = {
                "run_steps_share": round(sum(row["run_steps"] for row in covered) / max(steps, 1), 4),
                "run_amount_share": round(sum(row["run_amount"] for row in covered) / max(amount, 1e-9), 4),
                "run_time_ms": round(whole, 1),
            }
            document["load"] = {
                entry["class"]: [entry["run_steps_share"], entry["run_amount_share"]]
                for entry in document["classes"]
                if entry["run_steps"]
            }
            thin = [
                entry
                for entry in sorted(document["classes"], key=lambda entry: -entry["run_amount_share"])
                if entry["run_steps"] and entry["profiled_steps"] < 4
            ]
            for entry in thin:
                document["capture_next"].append(
                    f"steps of {entry['class']}: {entry['run_amount_share']:.1%} of the run's amount and "
                    f"{entry['run_steps'] / steps:.1%} of its steps, {entry['profiled_steps']} profiled: one more "
                    f"{seconds:.0f} s window is expected to hold {entry['expected_per_window']}, so about "
                    f"{entry['windows_for_four']:.0f} windows, or one of {entry['windows_for_four'] * seconds:.0f} s, "
                    "for the four a period needs; `observe_window.py --when` on a waiting or prefill series starts "
                    "one when such a step is due"
                )
            doubtful = sum(
                time for symbol, time in totals.items() if set(verdicts[symbol]) - {"work", "wait"}
            )
            loose = [
                entry for entry in document["classes"] if entry["profiled_steps"] and not entry["anchored"]
            ]
            held = "the run's time in the size classes the windows hold"
            run = [
                {
                    "what": "steps of size classes no window holds",
                    "of": "the run's steps",
                    "share": round(sum(entry["run_steps_share"] for entry in document["uncovered"]), 4),
                    "amount_share": round(
                        sum(entry["run_amount_share"] for entry in document["uncovered"]), 4
                    ),
                    "classes": len(document["uncovered"]),
                    "closes": "a profiled window when such a step is due (capture_next); their time alone, from a "
                    "capture of host activity alone that holds them",
                },
                {
                    "what": "steps of size classes no anchor times",
                    "of": held,
                    "classes": len(loose),
                    "share": round(sum(entry["run_time_share"] for entry in loose), 4),
                    "closes": "a capture of host activity alone on the same load, given to verify_hotspot.py as "
                    "--anchor: until then their step is the span under the profiler, an upper limit",
                },
                {
                    "what": "kernels with no verdict, weighed by the run",
                    "of": held,
                    "share": round(doubtful / max(whole, 1e-9), 4),
                    "closes": "the measurement each such kernel's finding names: every rank together, an "
                    "unprofiled window, a second window with its stratum, or the kernel alone",
                },
            ]
        wall = sum(profile["findings"]["wall_ms"] for profile in self.profiles)
        parts = {}
        for profile in self.profiles:
            block = profile["findings"].get("unnamed") or {"parts": []}
            for part in [*block["parts"], *([block["unanchored"]] if "unanchored" in block else [])]:
                row = parts.setdefault(
                    part["what"],
                    {
                        "what": part["what"],
                        "of": "the profiled windows' wall time",
                        "ms": 0.0,
                        "closes": part["closes"],
                    },
                )
                row["ms"] = round(row["ms"] + part["ms"], 3)
        for row in parts.values():
            row["share"] = round(row["ms"] / wall, 4)
        rows = [
            *parts.values(),
            *(
                run
                if document["classes"]
                else [
                    {
                        "what": "steps of size classes no window holds",
                        "of": "the run's steps",
                        "share": None,
                        "closes": "not known: the windows are not weighed by the run (capture_next)",
                    }
                ]
            ),
        ]
        document["unnamed"] = {
            "windows_wall_ms": round(wall, 3),
            "parts": sorted(rows, key=lambda row: -(row["share"] or 0.0)),
            "largest": max(rows, key=lambda row: row["share"] or 0.0)["what"]
            if any(row["share"] for row in rows)
            else None,
        }
        return document


DECODE = ["latency.itl.*", "latency.tpot.*", "latency.intvty.*", "throughput.output.tokens_per_second"]
PREFILL = ["latency.ttft.*", "throughput.input.tokens_per_second"]
KERNELS = ("kernel-heavy", "kernel-wait")
TITLES = {
    "transfer-sync": "synchronize calls and blocking copies",
    "launch-bound": "launch overhead of torch ops",
    "off-server": "nothing to run on the server",
}
RETAKE = (
    "observe_window.py --up up.json --seconds 10 --profile --profile-arg with_stack=true "
    "--profile-arg record_shapes=true --profile-arg output_dir=DIR --output WINDOW --reason WHY"
)


def _feeds(stratum, histogram, detail):
    mode = re.match(r"^[^\[]+\[(\w+)\]$", stratum or "")
    for words, metrics in ((("DECODE", "VERIFY"), DECODE), (("EXTEND", "PREFILL"), PREFILL)):
        if mode and any(word in mode[1].upper() for word in words):
            return metrics
    if histogram and re.search(r"inter_token|per_output_token|decode", histogram):
        return DECODE
    if (histogram and re.search(r"first_token|prefill", histogram)) or "toks" in (detail or {}):
        return PREFILL
    return []


def _short(symbol):
    name = re.sub(r"^(void|int|bool) ", "", symbol)
    sizes = re.match(r"[^<(]*<(\d[\d, ]*\d|\d)", name)
    functor = re.search(r"(\w*Functor\w*|\w+_kernel_cuda)", name)
    name = "::".join(re.split(r"[<(]", name, maxsplit=1)[0].split("::")[-2:]) or symbol[:60]
    return name + (f"<{sizes[1]}>" if sizes else "") + (f" {functor[1]}" if functor else "")


def _range(values):
    values = [value for value in values if value is not None]
    return (
        {
            "min": round(min(values), 4),
            "median": round(statistics.median(values), 4),
            "max": round(max(values), 4),
        }
        if values
        else None
    )


THIN_STEPS, THIN_STACKS = 20, 2


def coverage_warnings(strata, weighted=None):
    warnings = []
    if weighted is False:
        warnings.append(
            "the windows are unweighted across the run: no histogram of the server matched the steps "
            "the traces count"
        )
    for row in strata:
        steps, stacks = row.get("profiled_steps") or 0, len(row.get("stack_windows") or [])
        if steps < THIN_STEPS or stacks < THIN_STACKS:
            warnings.append(
                f"{row['stratum']}: {steps} profiled steps (under {THIN_STEPS} is thin), {stacks} window(s) "
                f"with stacks (under {THIN_STACKS} names no function twice)"
            )
    return warnings


class Handoff:
    BASES = ("unprofiled step", "profiled step", "profiled window")

    def __init__(self, profiles, code, plain, prediction, floor):
        self.profiles, self.code, self.plain, self.prediction, self.floor = (
            profiles,
            code,
            plain,
            prediction,
            floor,
        )
        self.entries, self.strata = {}, {}
        self.order = [
            profile["window"]
            for profile in sorted(
                profiles, key=lambda profile: profile["taken"].get("started_at_unix") or 0.0
            )
        ]
        for profile in profiles:
            self.window(profile)

    def seen(self, key, window, share, of, ms, **more):
        entry = self.entries.setdefault(key, {"seen": []})
        entry["seen"].append({"window": window, "share": share, "of": of, "ms": ms, **more})

    def window(self, profile):
        name, found, trace = profile["window"], profile["findings"], profile["trace"]
        phases = {phase["phase"]: phase for phase in trace["phases"]}
        anchors = {phase: row for row in found["strata"] for phase in row["phases"]}
        cases = {
            (kernel["symbol"], part["phase"]): part
            for kernel in trace["kernels"]
            for part in kernel["phases"]
        }
        gaps = {
            finding["location"].get("symbol"): finding.get("gaps", [])
            for finding in found.get("findings", [])
            if finding["class"] in KERNELS
        }
        verdicts = {kernel["symbol"]: kernel["verdict"] for kernel in found["kernels"]}
        code = self.code.get(name)
        for phase, row in phases.items():
            anchor = anchors.get(phase)
            stratum = self.strata.setdefault(
                phase,
                {
                    "feeds": _feeds(phase, anchor and anchor.get("histogram"), row.get("detail")),
                    "windows": [],
                    "stack_windows": [],
                    "steps": 0,
                    "unprofiled": [],
                    "profiled": [],
                    "histogram": None,
                    "no_engine_frame": [],
                    "outside": [],
                },
            )
            stratum["windows"].append(name)
            stratum["steps"] += row["steps"] or 0
            if anchor:
                stratum["unprofiled"].append(anchor["unprofiled_step_ms"])
                stratum["histogram"] = anchor.get("histogram") or stratum["histogram"]
            if row["steps"] and row["host_ms"] is not None:
                stratum["profiled"].append(row["host_ms"] / row["steps"])
        for kernel in found["kernels"]:
            for part in kernel["phases"]:
                phase, span = part["phase"], phases.get(part["phase"]) or {}
                if "share_step" in part:
                    share, of, ms = part["share_step"], self.BASES[0], part["ms_per_step"]
                elif span.get("steps") and span.get("gpu_ms"):
                    share, of = part["gpu_ms"] / span["gpu_ms"], self.BASES[1]
                    ms = part["gpu_ms"] / span["steps"]
                else:
                    continue
                case = cases.get((kernel["symbol"], phase)) or {}
                self.seen(
                    ("kernel", kernel["symbol"], phase),
                    name,
                    share,
                    of,
                    ms,
                    verdict=kernel["verdict"],
                    kernels=[
                        {
                            "kernel": kernel["kernel"],
                            "symbol": kernel["symbol"],
                            "calls": case.get("calls"),
                            "gpu_ms": part["gpu_ms"],
                        }
                    ],
                    ops=[
                        {
                            key: row[key]
                            for key in (
                                "op",
                                "input_dims",
                                "input_types",
                                "calls",
                                "phase_calls",
                                "capture_calls",
                            )
                            if key in row
                        }
                        | ({"cases_from": case["cases_from"]} if "cases_from" in case else {})
                        for row in case.get("cases", [])
                    ],
                    gaps=gaps.get(kernel["symbol"], [])[:3],
                )
        for finding in found.get("findings", []):
            if finding["class"] in KERNELS:
                continue
            place = finding["location"]
            stall = place.get("stall") if isinstance(place.get("stall"), dict) else None
            kind = (
                "stall"
                if stall or finding["class"] == "compile-bound"
                else "kernel"
                if finding["class"] == "kernel-fragmented"
                else "host"
            )
            host = place.get("host") if isinstance(place.get("host"), str) else None
            phase = finding.get("phase") or ((stall or {}).get("phases") or [None])[0]
            unprofiled = finding.get("share_unprofiled")
            self.seen(
                (kind, finding["class"], host or "", phase or ""),
                name,
                finding.get("share_wall") if unprofiled is None else unprofiled,
                self.BASES[2] if unprofiled is None else self.BASES[0],
                None,
                finding=finding,
                gaps=finding.get("gaps", [])[:3],
            )
        for row in (code or {}).get("strata", []) if (code or {}).get("stacks") else ():
            phase, anchor = row["stratum"], anchors.get(row["stratum"])
            if phase not in self.strata:
                continue
            self.strata[phase]["stack_windows"].append(name)
            for key in ("no_engine_frame", "outside"):
                rest = row[key] or {"gpu_ms": 0.0, "idle_ms": 0.0}
                whole = row["gpu_ms"] + row["idle_ms"]
                self.strata[phase][key].append((rest["gpu_ms"] + rest["idle_ms"]) / whole if whole else 0.0)
            for function in row["functions"]:
                device = function["gpu_ms"] >= function["idle_ms"] and function["gpu_ms"] > 0
                if anchor and device:
                    ms = function["gpu_ms"] / code["ranks"] / anchor["steps"]
                    share, of = (
                        ms / max(anchor["unprofiled_step_ms"], anchor["work_ms_per_step"]),
                        self.BASES[0],
                    )
                elif row["steps"]:
                    share, of = function["share"], self.BASES[1]
                    ms = (function["gpu_ms"] + function["idle_ms"]) / row["steps"]
                else:
                    continue
                weights = collections.Counter()
                for kernel in function["kernels"]:
                    weights[verdicts.get(kernel["symbol"], "not established")] += kernel["gpu_ms"]
                total = sum(weights.values())
                verdict = (
                    None
                    if not total
                    else "work"
                    if weights["work"] >= 0.8 * total
                    else "wait"
                    if weights["wait"] >= 0.5 * total
                    else "not established"
                )
                placed = sum(function.get(key, 0.0) for key in ("replay_by_order_ms", "replay_by_name_ms"))
                self.seen(
                    ("code", function["package"], function["file"], function["function"], phase),
                    name,
                    share,
                    of,
                    ms,
                    verdict=verdict,
                    function=function,
                    kernels=function["kernels"],
                    ops=function["ops"],
                    time="device" if device else "device and host with the device idle",
                    gaps=[
                        f"{placed:.1f} of its {function['gpu_ms']:.1f} ms of device time is of kernels "
                        "replayed from a graph, placed here by their order in the eager steps "
                        f"({function.get('replay_by_name_ms', 0.0):.1f} ms by kernel name alone): a trace of "
                        "the graph-capture pass with stacks (attribute_code.py --graph-capture) places "
                        "them exactly"
                    ]
                    * (placed > 0)
                    + [
                        f"{function['idle_ms']:.1f} ms of host time with the device idle is not in a share "
                        "of the unprofiled step: stacks stretch host time; a plain profiled window's "
                        "host-bound finding bounds it"
                    ]
                    * (of == self.BASES[0] and function["idle_ms"] > 0),
                )

    def clean(self, window):
        checks = next(
            profile["findings"].get("checks") or {}
            for profile in self.profiles
            if profile["window"] == window
        )
        return "fail" not in (checks.get("closure"), checks.get("timestamps"))

    def predicted(self, kind, key, feeds):
        if not self.prediction:
            return None
        klass, place = (
            (None, key[1])
            if kind == "kernel" and key[1] not in ("kernel-fragmented",)
            else (key[1], key[2] or None)
        )
        row = next(
            (
                row
                for row in self.prediction.get("findings", [])
                if row.get("where") == place
                and (klass is None or row["class"] == klass)
                and (klass or row["class"] in KERNELS)
            ),
            None,
        )
        if not row or not isinstance(row.get("bound"), dict):
            return None
        baseline = self.prediction["baseline"]["metrics"]
        metrics = {
            name: {"baseline": baseline.get(name), "removed": bound}
            for name, bound in row["bound"].items()
            if any(re.fullmatch(pattern.replace(".", r"\.").replace("*", ".*"), name) for pattern in feeds)
        }
        return {
            "finding": row["id"],
            "reach": row.get("reach"),
            "metrics": metrics,
            "note": "the cause removed entirely, [near, middle, far]: a limit, not a forecast; for a kernel, "
            "over every stratum it runs in",
        }

    def entry(self, key, seen):
        kind, stratum = key[0], key[-1] or None
        basis = next(basis for basis in self.BASES if any(row["of"] == basis for row in seen))
        used = [row for row in seen if row["of"] == basis]
        best = max(used, key=lambda row: row["share"] or 0.0)
        windows = sorted({row["window"] for row in seen}, key=self.order.index)
        verdicts = [
            row["verdict"]
            for row in sorted(seen, key=lambda row: self.order.index(row["window"]))
            if row.get("verdict")
        ]
        feeds = self.strata.get(stratum, {}).get("feeds", [])
        function, finding = best.get("function"), best.get("finding")
        if kind == "code":
            title = f"{function['function']} ({function['file']})"
            where = {key: function[key] for key in ("package", "file", "line", "function", "frames")}
        else:
            where = {"package": None, "file": None, "line": None, "function": None, "frames": []}
            if finding:
                place = finding["location"]
                where["host"] = key[2] or None
                title = (
                    f"stall under {key[2]}"
                    if kind == "stall" and key[2]
                    else f"kernel calls under {place.get('under_us', 0):g} us each, {place.get('kernels', '?')} kernels"
                    if key[1] == "kernel-fragmented"
                    else f"host time under {key[2]}"
                    if key[2]
                    else TITLES.get(key[1], key[1])
                )
            else:
                op = next((row["op"] for row in best["ops"] if row.get("op")), None)
                title = (
                    "kernels outside the table of the largest"
                    if key[1].startswith("(")
                    else f"{op} ({_short(best['kernels'][0]['kernel'])})"
                    if op
                    else _short(best["kernels"][0]["kernel"])
                )
                where["symbol"] = key[1]
                where["package"] = next(
                    (
                        package
                        for prefix, package in (
                            ("aiter::", "aiter"),
                            ("void aiter::", "aiter"),
                            ("at::native", "torch"),
                            ("void at::native", "torch"),
                            ("sglang::", "sglang"),
                        )
                        if key[1].startswith(prefix)
                    ),
                    None,
                )
        entry = {
            "id": f"{kind}-{hashlib.sha1('|'.join(map(str, key)).encode()).hexdigest()[:8]}",
            "kind": kind,
            "title": title,
            "where": where,
            "stratum": stratum,
            "feeds": feeds,
            "share_of_step": {
                **_range([row["share"] for row in used]),
                "of": basis,
                "windows": [row["window"] for row in used],
            },
            "ms_per_step": _range([row["ms"] for row in used]),
            "kernels": best.get("kernels", []),
            "ops": best.get("ops", []),
            "windows": windows,
            "status": "seen once",
            "verdict": (
                None
                if not verdicts
                else "wait"
                if "wait" in verdicts
                else "work"
                if set(verdicts) == {"work"}
                else "not established"
            ),
            "predicted_gain": self.predicted(kind, key, feeds),
            "gaps": list(dict.fromkeys(gap for row in seen for gap in row.get("gaps", [])))[:4],
        }
        if kind == "code":
            entry["time"] = best["time"]
        if key[1] == "kernel-fragmented":
            entry["overlaps"] = (
                "the kernel entries: the same device time seen by call length, never to be added to them"
            )
        if len([window for window in windows if self.clean(window)]) >= 2:
            entry["status"], entry["confirmed_by"] = "confirmed", "two or more windows"
        holds = [
            window
            for window in self.order
            if window
            in self.strata.get(stratum, {}).get("stack_windows" if kind == "code" else "windows", self.order)
        ]
        later = holds[holds.index(windows[-1]) + 1 :] if windows[-1] in holds else []
        if "wait" in verdicts and "work" in verdicts[: verdicts.index("wait")]:
            entry["status"], entry["overturned_by"] = "overturned", "a later window gives the verdict wait"
        elif len(later) >= 2 and entry["share_of_step"]["median"] >= 0.05:
            entry["status"] = "overturned"
            entry["overturned_by"] = (
                f"absent from the later windows {', '.join(later)}, which hold its stratum"
            )
        return entry

    def document(self, weighted=None):
        entries = [self.entry(key, value["seen"]) for key, value in self.entries.items()]
        kernels = {
            (entry["where"].get("symbol"), entry["stratum"]): entry
            for entry in entries
            if entry["kind"] == "kernel" and "symbol" in entry["where"]
        }
        for entry in entries:
            if entry["kind"] != "code":
                continue
            carried = [
                (kernels.get((kernel["symbol"], entry["stratum"])), kernel["gpu_ms"])
                for kernel in entry["kernels"]
            ]
            whole = sum(time for _, time in carried)
            held = [(other, time) for other, time in carried if other and other["status"] == "confirmed"]
            if entry["status"] == "seen once" and whole and sum(time for _, time in held) >= 0.5 * whole:
                entry["status"] = "confirmed"
                entry["confirmed_in"] = sorted(
                    {window for other, _ in held for window in other["windows"]}, key=self.order.index
                )
                entry["confirmed_by"] = "its kernels, confirmed in windows " + ", ".join(
                    entry["confirmed_in"]
                )
            findings = sorted(
                {
                    other["predicted_gain"]["finding"]
                    for other, _ in carried
                    if other and other.get("predicted_gain")
                }
            )
            if findings:
                entry["gaps"].append(
                    "no prediction of its own: predict_gain.py predicts per finding; its kernels "
                    f"are the findings {', '.join(findings)} (predict_gain.py --experiment)"
                )
        listed = [entry for entry in entries if entry["share_of_step"]["max"] >= self.floor]
        listed.sort(
            key=lambda entry: (
                "overlaps" in entry,
                self.BASES.index(entry["share_of_step"]["of"]),
                -entry["share_of_step"]["median"],
            )
        )
        for rank, entry in enumerate(listed, 1):
            entry["rank"] = rank
        stacked = [name for name in self.order if (self.code.get(name) or {}).get("stacks")]
        strata = []
        for name, row in self.strata.items():
            inside = [entry for entry in listed if entry["stratum"] == name]
            strata.append(
                {
                    "stratum": name,
                    "feeds": row["feeds"],
                    "windows": row["windows"],
                    "stack_windows": row["stack_windows"],
                    "profiled_steps": row["steps"],
                    "step_ms": {
                        "unprofiled": _range(row["unprofiled"]),
                        "profiled": _range(row["profiled"]),
                        "histogram": row["histogram"],
                    },
                    "view": "code" if any(entry["kind"] == "code" for entry in inside) else "kernel",
                    "no_engine_frame_share": _range(row["no_engine_frame"]),
                    "functions_outside_share": _range(row["outside"]),
                    "hotspots": [entry["id"] for entry in inside],
                }
            )
        strata.sort(
            key=lambda row: (
                -sum(
                    entry["share_of_step"]["median"]
                    for entry in listed
                    if entry["stratum"] == row["stratum"] and "overlaps" not in entry
                )
            )
        )
        missing = [row["stratum"] for row in strata if row["hotspots"] and not row["stack_windows"]]
        timeline = []
        for name, taken in [(profile["window"], profile["taken"]) for profile in self.profiles] + self.plain:
            asked = (taken.get("profile") or {}).get("request") or {}
            timeline.append(
                {
                    "window": name,
                    "started_at": taken.get("started_at"),
                    "started_at_unix": taken.get("started_at_unix"),
                    "ended_at_unix": taken.get("ended_at_unix"),
                    "seconds": taken.get("wall_s"),
                    "profiled": bool(taken.get("profiled")),
                    "stacks": name in stacked,
                    "stacks_asked": bool(asked.get("with_stack")),
                    "shapes_asked": bool(asked.get("record_shapes")),
                    "reason": taken.get("reason"),
                    "hotspots": len([entry for entry in listed if name in entry["windows"]]),
                    "confirmed": [
                        entry["id"]
                        for entry in listed
                        if name in entry["windows"] and entry["status"] == "confirmed"
                    ],
                }
            )
        timeline.sort(key=lambda row: row["started_at_unix"] or 0.0)
        return {
            "hotspots": listed,
            "below_floor": {"floor": self.floor, "entries": len(entries) - len(listed)},
            "strata": strata,
            "timeline": timeline,
            "coverage_warnings": coverage_warnings(strata, weighted),
            "stacks": {
                "windows": stacked,
                "strata_without": missing,
                "note": None
                if not missing
                else (
                    (
                        "no window had Python stacks: "
                        if not stacked
                        else "no window with stacks holds these strata: "
                    )
                    + "no engine function is named there, the entries are kernels and host time. A window taken "
                    "with stacks and shapes, analysed by attribute_code.py, names the code"
                ),
                "command": RETAKE if missing else None,
            },
        }


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--profile",
        action="append",
        nargs=3,
        type=Path,
        required=True,
        metavar=("WINDOW_JSON", "REDUCTION", "FINDINGS"),
        help="one profiled window; repeat",
    )
    parser.add_argument(
        "--run-start", type=Path, help="a /metrics scrape saved when the measured phase began"
    )
    parser.add_argument("--top", type=int, default=20, help="kernels listed")
    parser.add_argument(
        "--trace-file",
        nargs=2,
        action="append",
        default=[],
        metavar=("WINDOW", "PATH"),
        help="link a raw rank trace to its window in the handoff; repeat per file",
    )
    parser.add_argument(
        "--code",
        nargs=2,
        action="append",
        default=[],
        metavar=("WINDOW", "CODE_JSON"),
        help="attribute_code.py's document of a window taken with stacks; repeat",
    )
    parser.add_argument(
        "--window",
        action="append",
        type=Path,
        default=[],
        metavar="WINDOW_JSON",
        help="a window that was not profiled, for the timeline; repeat",
    )
    parser.add_argument("--prediction", type=Path, help="predict_gain.py's document, for predicted_gain")
    parser.add_argument(
        "--floor",
        type=float,
        default=0.01,
        help="hotspots under this share of a step in every window are counted, not listed",
    )
    parser.add_argument("--output", type=Path, help="write the document here as JSON")
    args = parser.parse_args()
    for path in [path for profile in args.profile for path in profile] + [
        args.run_start,
        args.prediction,
        *args.window,
        *(Path(path) for _, path in args.code),
    ]:
        if path and not path.is_file():
            parser.error(f"file not found: {path}")
    windows = Windows(args.profile, args.run_start)
    document = windows.hotspot(args.top)
    known = {profile["window"] for profile in windows.profiles}
    for name, _ in args.code:
        if name not in known:
            parser.error(f"--code names a window that is no --profile: {name}")
    document = {
        **Handoff(
            windows.profiles,
            {name: json.loads(Path(path).read_text()) for name, path in args.code},
            [
                (path.parent.name, json.loads(path.read_text()))
                for path in args.window
                if path.parent.name not in known
            ],
            json.loads(args.prediction.read_text()) if args.prediction else None,
            args.floor,
        ).document(document["weighted"]),
        **document,
    }
    by_window = {row["window"]: row for row in document["by_window"]}
    for name, path in args.trace_file:
        if name not in by_window or not Path(path).is_file():
            parser.error(f"unknown window or missing raw trace: {name} {path}")
        relative = os.path.relpath(path, args.output.parent if args.output else Path.cwd())
        by_window[name].setdefault("trace_files", []).append(relative)
    if args.output:
        args.output.write_text(json.dumps(document, indent=1) + "\n")
    print(
        f"== {document['windows']} profiled window(s); the run since {document['since']}; steps counted by "
        f"{document['step_histogram']} (within {min(windows.tried.values(), default=0):.0%} of the traces' steps), "
        f"sizes from span integers {document['size_positions']} (within {document['size_error']})"
    )
    if document["classes"]:
        print(
            "class (step size)      run steps  %steps  %amount  profiled  windows  step_ms  anchored  %run time  "
            "expected per window"
        )
        for row in document["classes"]:
            if row["run_steps"] or row["profiled_steps"]:
                print(
                    f"{row['class']:22} {row['run_steps']:9} {row['run_steps_share']:7.1%} "
                    f"{row['run_amount_share']:8.1%} {row['profiled_steps']:9} {row['windows']:8} "
                    f"{row['step_ms'] or '':>8} "
                    f"{'yes' if row['anchored'] else 'no' if row['profiled_steps'] else '':>9} "
                    f"{'' if row['run_time_share'] is None else format(row['run_time_share'], '.1%'):>10}  "
                    f"{row['expected_per_window']}"
                )
        cover = document["covered"]
        print(
            f"the windows cover classes with {cover['run_steps_share']:.1%} of the run's steps and "
            f"{cover['run_amount_share']:.1%} of its amount; {len(document['uncovered'])} class(es) uncovered"
        )
        print(
            "run_ms      %run  verdict          kernel (work per step of each class, times the run's steps)"
        )
        for row in document["kernels"]:
            print(
                f"{row['run_ms']:9.1f} {row['share_of_run']:6.1%}  {row['verdict']:15}  {row['kernel'][:80]}"
            )
    print(
        "no name, largest first: "
        + "; ".join(
            f"{row['what']} "
            + ("not known" if row["share"] is None else f"{row['share']:.1%}")
            + f" of {row['of']}"
            + (f" ({row['amount_share']:.1%} of its amount)" if "amount_share" in row else "")
            for row in document["unnamed"]["parts"]
        )
    )
    print(
        f"hotspots: {len(document['hotspots'])} listed, {document['below_floor']['entries']} under "
        f"{args.floor:.0%} of a step; "
        + (document["stacks"]["note"] or "windows with stacks: " + ", ".join(document["stacks"]["windows"]))
    )
    print("rank  share of step (median)  of                status      kind    stratum         hotspot")
    for row in document["hotspots"][:12]:
        print(
            f"{row['rank']:4}  {row['share_of_step']['median']:22.1%}  {row['share_of_step']['of']:16}  "
            f"{row['status']:10}  {row['kind']:6}  {str(row['stratum'])[:14]:14}  {row['title'][:70]}"
        )
    for line in document["capture_next"][:4]:
        print(f"capture next: {line}")
    for line in document["coverage_warnings"]:
        print(f"coverage: {line}")
    if len(document["capture_next"]) > 4:
        print(
            f"capture next: {len(document['capture_next']) - 4} more classes with under four steps profiled, in "
            "the JSON"
        )


if __name__ == "__main__":
    main()
