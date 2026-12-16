USAGE = """The bottleneck findings of a window's hotspot reduction, rank by rank.

Usage: diagnose.py --reduction reduction.json [--trace NAME] [--checks checks.json] [--stacks stacks.json]
           [--manifest manifest.json] [--window window.json] [--no-work REGEX] [--floor 0.02]
           [--output findings.json]

Reads what reduce_trace.py wrote and names the causes of lost wall time in every trace of the window, each as a
finding with a class, the time it bounds, where it is, the rows of the reduction that show it, and what is
still unknown about it. The document's own fields are those of one trace, the first or --trace, and `ranks`
holds every trace beside it. findings.json is what the optimizer acts on. It carries no version
and has no schema: this text defines it, and a field may be added or changed when a reader needs it.

class          what the reduction shows                                              profiled_ms
off-server     the GPU idle under a host span matching --no-work: nothing to run     that idle time
host-bound     the GPU idle under a framework span, or under no host event at all;   that idle time
               and a stall: idle without a break under one torch op or span for
               longer than a whole step of the loop takes unprofiled
compile-bound  a stall inside which the server wrote machine code (--manifest:       that idle time
               the `compiled` rows of describe_server.py): a kernel compiled at
               its first use, in a step and not before the server was ready
launch-bound   the GPU idle under torch ops and launch calls: dispatch overhead      that idle time
transfer-sync  the GPU idle under a synchronize or blocking copy, and the device     that idle time plus the
               time of host-to-device and device-to-host copies                      copies' device time
kernel-heavy   one kernel's device time over every phase, when it is its own work    that device time
kernel-wait    one kernel's device time, when most of it is waiting for other ranks  that device time
kernel-fragmented  device time in calls under 10 us each, over every kernel: no      that device time, less the
               single kernel is heavy, the cost is how many calls there are          profiler's cost per call

A trace is taken under a profiler, and a kernel that waits reads as a busy GPU. Before anything is ranked, every
kernel of the reduction gets a verdict from measurements, never from its name, listed under `kernels` with its
evidence:

- cross_rank: floor_share, the fastest rank's share of the kernel's time call by call (floor_ms of
  reduce_trace.py, which needs every rank of the window). At 0.8 or more the time is the same on every rank:
  work. Under 0.5 most of it is absent on the rank that arrived last: wait, and the kernel's work is the floor.
- unprofiled: the anchor rows of --checks give the unprofiled time of a step per stratum. A kernel whose time
  per step alone exceeds it cannot be work: wait, with at most what the step leaves. With no cross-rank
  evidence a kernel is work when the kernel time of its strata fits their unprofiled steps and
- cross_window: its time per call held in the traces of another window (the interval rows of --checks).
- standalone: the reproducer rows of --checks (reproduce_kernel.py, then verify_hotspot.py --reproducer). Alone
  on its captured case the kernel takes, by a clock no trace made, the time it takes in the server (within
  20%): the time is its own, so a kernel that no other measurement settles is work. A kernel's time per call
  that follows its input (an attention kernel's the context) fails the hold-out of another window and passes
  this. It never overrules a wait the ranks measured.
- Anything else is not established, and its finding says which measurement is missing.

`strata` lists the anchored steps: unprofiled_step_ms, the kernel time per step in the trace before and after
the waits are taken out, the share of the unprofiled step that work explains, and room_ms, what the step
leaves for every wait, launch and host activity together. Work above the unprofiled step is the profiler's cost
inside kernel times, or an unprofiled window that ran lighter steps than the trace: excess_us_per_call spreads
it over the device events of a step, excess_us_per_short_call over the calls under 10 us alone, where the
reduction counts them: a profiler lengthens a short call and leaves a long one as it is (reproduce_kernel.py
measures what it adds to one kernel). A kernel still fits its step when the stratum is at most 25% over and
that cost is at most 15% of the kernel's own time per call: nothing for a kernel of 10 us per call or more,
the short calls' part for a shorter one. The strata one
histogram times are one row, the steps of one loop: strata that alternate, and spans nested in one another or
in a row within an iteration. Its `steps` are the iterations: the time the strata's slots span (slot_ms of
reduce_trace.py) over the period of the most frequent one, or the steps of the stratum that holds the kernel
time when that is more, as when spans of no stratum hide part of the timeline. Kernels launched outside every
step span are spread evenly over the steps of the loop. A stratum that a capture of host activity alone times
(verify_hotspot.py --anchor: prefill, where no histogram times it) is a row of its own, `histogram` null and
`capture` its traces: its steps are the stratum's, its unprofiled step the shortest span of its size class,
and its kernels are stated against that step like the loop's. capture_stretch says what the capture itself
did to the server (1.0: nothing); above 1.1 that unprofiled step is an upper bound.

- profiled_ms is the time as the trace shows it and share_wall its share of the trace's wall. bound_ms is what
  goes away from the unprofiled server if the cause is removed entirely: an upper limit, and by Amdahl the limit
  on what fixing it can return. It differs from profiled_ms where a measurement says the profiler added time,
  and only there. What an anchored step takes unprofiled, less its kernels' work, is its room: all that the
  unprofiled server spends in it on waits, launches and host work together. Time is held against the room of
  the step it was spent in (reduce_trace.py gives each host activity's idle per stratum): the strata one
  histogram times share one room, with what runs between their spans; a stratum a capture times has its own.
  The room is divided among the waits of waiting kernels and the idle inside those steps in proportion to
  what the trace shows of each: a waiting kernel keeps its work and its part (none in steps nothing anchors),
  and so do the idle under a step's span, under the torch ops and runtime calls inside it, and the copies
  launched there. When anchored strata hold four fifths of the kernel time the loop's room also speaks for
  what lies between its spans: idle under spans that launch nothing (one that polls for requests), under ops
  and calls outside every step, and unnamed idle inside the steps' periods; unnamed idle outside those
  periods is then an off-server finding: no step was running. Idle inside a step of a stratum that nothing
  anchors is held against no room: the unprofiled time of that step is not known, so it is kept as the trace
  shows. share_unprofiled is the anchored part of bound_ms over the unprofiled time of the anchored steps,
  null where no anchor applies. share_loop is the part inside the loop's steps over the unprofiled time of
  those alone: the share of the step a histogram times, which is what a request's token waits for. The two
  are one number unless a capture anchors further strata. Findings are ranked by bound_ms; one is kept when
  its share of the wall or either of these reaches --floor, so an anchor for more strata drops none.
- A stall is set apart from all of that: a stretch in which the GPU idled without a break under one torch op
  or span (`stretches` of the reduction) for longer than a whole step of the loop takes unprofiled (where no
  histogram times the loop, as without --checks or in a window whose stalls sit between its tokens: longer
  than an iteration under the profiler, the longest period among the trace's strata). The
  profiler adds to a step through its many events and recorded none in such a stretch, and the unprofiled
  time of a step describes the step without it, so no room caps it: each host activity that stalls is a
  host-bound finding of its own with the stretches under `location.stall`, bound at what the trace shows, and
  `stalls` lists every such stretch, under the floor or not. `stall.unprofiled` is what the unprofiled server
  showed under the same activity in a capture of host activity alone (verify_hotspot.py --anchor): how many
  such stretches, their time and the longest, in how many seconds; null when no capture was given. A stretch
  under a runtime call is not a stall: the device tracer works inside the call, a wait is a wait, and its
  time stays with the step's room. --manifest reads each stall against the machine code the server wrote
  (`compiled` of describe_server.py, taken after the window): files whose last write lies inside the stretch
  make the finding compile-bound, with their names, how many were written (one per process that compiled the
  kernel), the time one's stages' files span (span_ms: least, median, most) and the time all of them span
  together (files_ms) under `location.compiled`; a stall with none stays host-bound
  and says whether the listing reached it. `stall.ranks` is on how many ranks of the window the same activity
  stalls at the same moment: every rank at once is something the step does (a first use), one rank alone is
  that rank's delay. A window holds the stalls it happened to catch: what compilations cost a run is
  read_run.py --manifest, and predict_gain.py states it in AgentX's metrics.
- `steps_timed` lists the strata a histogram times by count (verify_hotspot.py: too few steps for a period,
  as with prefill): the histogram, the steps, the kernel time of one in the trace, what the histogram read in
  the profiled window, `explained`, the kernels' share of that, work_ms, the stratum's kernel work with the
  waits out, and what the profiler added to it: profiler_ms, its short calls at the anchored steps' excess per
  short call, and `stretch`, the step's time over what it would be without that (null where no anchored
  stratum measures the excess). predict_gain.py reads the first token's time from these rows.
- `integrity` and `distortion` say what the trace itself is worth: same-stream overlap makes kernel times upper
  bounds, and without anchor rows the distortion is not measured and every share is of the profiled window.
- A finding is a lead. It becomes a bottleneck when the counterfactual check of verify_hotspot.py agrees;
  `checks` holds the worst verdict of each check of --checks.
- Host time in a synchronize or blocking copy while the GPU works is not lost and makes no finding: the
  document gives it as wait_under_busy_ms, and it costs only when the host had work to do meanwhile.
- A kernel is reported heavy, never slow: whether it is inefficient takes a standalone run against a bound or
  a baseline, which a trace cannot give.
- --stacks adds the top self frames of reduce_stacks.py's ranking to host-bound findings; they are of the whole
  process, not of one span.
- Nothing the reduction holds is left without a row. The kernels outside its table are the last row of
  `kernels`, judged like any other from their summed floors, so their waits no longer count as work in `strata`;
  they make no finding of their own. kernel-fragmented overlaps the kernel findings (its calls are in their
  rows): never add it to them. Its calls are not split by stratum, so it has a share of the unprofiled step
  only where the anchored strata hold four fifths of the kernel time. Idle the launching thread leaves unnamed
  carries what the trace's other threads
  had open meanwhile (`other_threads`), what the trace cannot see (`unseen`) and, with --window, the threads of
  the server that were on a CPU most in that window (`threads_on_cpu`): leads for a stack sample, not proof.
- `unnamed` is what of the trace's wall still has no name after all of this, each part once and with what
  would name it: GPU idle under no host event inside the steps' periods; stalls with no reading; the device
  time of kernels whose verdict is not established. Beside them, `unanchored`: the time in steps no anchor
  reaches (every other kernel and idle of a stratum without an unprofiled step; the whole rest of the wall
  when nothing is anchored), which has names and no size on the unprofiled server, so it is no part of the
  total. combine_windows.py adds all four over a run's windows.
- `ranks` has one row per trace: its pid, busy share, kernel work and wait, idle time, verdict counts and
  findings (id, class, bound_ms, profiled_ms, shares, symbol, and where: the kernel or the host activity), so a
  hotspot is read on every rank. `late` marks a rank whose kernels wait under two thirds as long as the median
  rank's while that median is 2% of the wall or more: the others' collectives wait for it. --manifest places
  each rank on its device (the process with the trace's pid holds its memory there) and --window, the profiled
  window, puts that device's telemetry and the process's CPU beside it; `differs` lists what is over 10% from
  the median rank. `hotspot_on_ranks` says, per finding of the first trace, on how many ranks the same finding
  stands and the range of its bound.
"""

import argparse
import collections
import json
import re
import sys
from pathlib import Path

WAIT = re.compile(r"Synchronize|WaitEvent|Memcpy(?!Async)")
ORDER = ("fail", "warn", "not run", "ok", "info")
WAITS, WORKS = 0.5, 0.8
FITS = 1.25
OWN = 0.15
ANCHORED = 0.8
LATE = 2 / 3
CLOCKS = 0.01


class Diagnosis:
    def __init__(self, trace, checks, no_work, floor, frames, threads=(), wrote=None):
        self.no_work, self.floor, self.frames, self.threads = no_work, floor, frames, threads
        self.wrote = wrote
        tail = trace.get("tail") or {"kernels": 0}
        self.trace = (
            trace
            if not tail["kernels"]
            else {
                **trace,
                "kernels": [
                    *trace["kernels"],
                    {
                        "kernel": f"({tail['kernels']} kernels outside the table)",
                        "symbol": "(tail)",
                        "calls": tail["calls"],
                        "gpu_ms": tail["gpu_ms"],
                        "share_wall": tail["share_wall"],
                        "mean_us": round(1e3 * tail["gpu_ms"] / max(tail["calls"], 1), 2),
                        "phases": [
                            {
                                **part,
                                "mean_us": round(1e3 * part["gpu_ms"] / max(part["calls"], 1), 2),
                                "mean_us_ci95": None,
                                "launch": None,
                                "launch_host_us": None,
                                "cases": [],
                            }
                            for part in tail["phases"]
                        ],
                    },
                ],
            }
        )
        self.anchors = {
            row["phase"]: row for row in checks if row["check"] == "anchor" and "unprofiled_ms" in row
        }
        self.timed = [row for row in checks if row["check"] == "anchor" and "kernel_ms_per_step" in row]
        self.held_out = {
            row["symbol"]: row for row in checks if row["check"] == "interval" and "symbol" in row
        }
        self.alone = {
            row["symbol"]: row
            for row in checks
            if row["check"] == "reproducer" and "symbol" in row and row["verdict"] == "ok"
        }
        self.seen = next((row for row in checks if row["check"] == "anchor" and "stalls" in row), None)
        self.strata, self.kernels, self.wait_under_busy_ms = [], [], None
        self.loop, self.stalls = [], []
        self.unnamed = None
        self.loop_ms = 0.0
        self.unprofiled_ms = 0.0

    def attribute(self):
        trace = self.trace
        for kernel in trace["kernels"]:
            known = [part for part in kernel["phases"] if part.get("floor_ms") is not None]
            share = (
                sum(p["floor_ms"] for p in known) / max(sum(p["gpu_ms"] for p in known), 1e-9)
                if known
                else None
            )
            held = self.held_out.get(kernel["symbol"])
            self.kernels.append(
                {
                    "kernel": kernel["kernel"],
                    "symbol": kernel["symbol"],
                    "calls": kernel["calls"],
                    "gpu_ms": kernel["gpu_ms"],
                    "share_wall": kernel["share_wall"],
                    "mean_us": kernel["mean_us"],
                    "verdict": None
                    if share is None
                    else "wait"
                    if share < WAITS
                    else "work"
                    if share >= WORKS
                    else "not established",
                    "evidence": {
                        "cross_rank": None
                        if share is None
                        else {
                            "ranks": trace.get("ranks"),
                            "floor_share": round(share, 4),
                            "floor_us": round(
                                1e3 * sum(p["floor_ms"] for p in known) / sum(p["calls"] for p in known), 2
                            ),
                        },
                        "cross_window": {
                            "phase": held["phase"],
                            "inside": held["other_windows"][0],
                            "traces": held["other_windows"][1],
                        }
                        if held and held["other_windows"][1]
                        else None,
                        "unprofiled": None,
                    },
                    "phases": [
                        {
                            "phase": part["phase"],
                            "gpu_ms": part["gpu_ms"],
                            "work_ms": part["gpu_ms"]
                            if share is None or share >= WAITS
                            else round(
                                part["floor_ms"]
                                if part.get("floor_ms") is not None
                                else part["gpu_ms"] * share,
                                3,
                            ),
                        }
                        for part in kernel["phases"]
                    ],
                }
            )

        steps = {phase["phase"]: phase for phase in trace["phases"] if phase["steps"]}
        groups = collections.defaultdict(list)
        for phase, anchor in self.anchors.items():
            if phase in steps:
                groups[anchor["histogram"] or phase].append(phase)
        iterations = {}
        for histogram, phases in groups.items():
            if not self.anchors[phases[0]]["histogram"]:
                iterations[histogram] = steps[phases[0]]["steps"]
                continue
            period = self.anchors[max(phases, key=lambda p: steps[p]["steps"])]["period_ms"]
            spanned = sum(
                steps[p]["steps"] * (steps[p].get("slot_ms") or self.anchors[p]["period_ms"]) for p in phases
            )
            heavy = sum(steps[p]["gpu_ms"] for p in phases) / 20
            iterations[histogram] = max(
                spanned / period, max(steps[p]["steps"] for p in phases if steps[p]["gpu_ms"] >= heavy)
            )
        looped = {key for key, phases in groups.items() if self.anchors[phases[0]]["histogram"]} or set(
            groups
        )
        counted = sum(iterations[key] for key in looped)
        tiny = trace.get("small_kernels") or {}
        short, under = tiny.get("calls"), tiny.get("under_us", 0.0)
        removed = collections.Counter()
        for kernel in self.kernels:
            for part in kernel["phases"]:
                removed[part["phase"]] += part["gpu_ms"] - part["work_ms"]
        outside = [phase for phase in trace["phases"] if not phase["steps"]]
        loose = (sum(p["gpu_ms"] for p in outside), sum(p["gpu_ms"] - removed[p["phase"]] for p in outside))
        for histogram, phases in groups.items():
            count, shares = iterations[histogram], histogram in looped
            step = max(self.anchors[p]["unprofiled_ms"] for p in phases)
            raw = sum(steps[p]["gpu_ms"] for p in phases) / count + shares * loose[0] / counted
            work = sum(steps[p]["gpu_ms"] - removed[p] for p in phases) / count + shares * loose[1] / counted
            for kernel in self.kernels:
                own = (
                    sum(part["work_ms"] for part in kernel["phases"] if part["phase"] in phases) / count
                    + sum(part["work_ms"] for part in kernel["phases"] if part["phase"] not in steps)
                    * shares
                    / counted
                )
                if kernel["verdict"] is None and work > FITS * step and own > step:
                    left = max(0.0, step - (work - own))
                    for part in kernel["phases"]:
                        if part["phase"] in phases or shares and part["phase"] not in steps:
                            part["work_ms"] = round(part["work_ms"] * left / own, 3)
                    kernel["verdict"], work = "wait", work - own + left
            capture = (
                {}
                if self.anchors[phases[0]]["histogram"]
                else {
                    key: self.anchors[phases[0]].get(key)
                    for key in ("capture", "capture_steps", "capture_stretch")
                }
            )
            calls = sum(
                part["calls"]
                for kernel in trace["kernels"]
                for part in kernel["phases"]
                if part["phase"] in phases
            )
            self.strata.append(
                {
                    "phases": phases,
                    "steps": round(count, 1),
                    "histogram": self.anchors[phases[0]]["histogram"],
                    **capture,
                    "unprofiled_step_ms": step,
                    "profiled_step_ms": max(self.anchors[p]["profiled_ms"] for p in phases),
                    "unmatched_step_ms": max(self.anchors[p].get("unmatched_ms", step) for p in phases),
                    "load": self.anchors[phases[0]].get("load"),
                    "period_ms": self.anchors[max(phases, key=lambda p: steps[p]["steps"])]["period_ms"],
                    "stretch": max(self.anchors[p]["stretch"] for p in phases),
                    "kernel_ms_per_step": round(raw, 3),
                    "work_ms_per_step": round(work, 3),
                    "explained": round(work / step, 4),
                    "room_ms": round(max(0.0, step - work), 3),
                    "excess_us_per_call": (
                        round(1e3 * (work - step) * count / calls, 2)
                        if capture and calls
                        else round(1e3 * (work - step) * counted / trace["integrity"]["device_events"], 2)
                    )
                    if work > step and trace["integrity"].get("device_events")
                    else None,
                    "excess_us_per_short_call": round(1e3 * (work - step) * counted / short, 2)
                    if work > step and short and not capture
                    else None,
                }
            )
        self.loop = [row for row in self.strata if row["histogram"]] or self.strata

        def charge(row, mean_us):
            if row["excess_us_per_short_call"] is None:
                return (row["excess_us_per_call"] or 0.0) / mean_us
            return row["excess_us_per_short_call"] / mean_us if mean_us < under else 0.0

        self.unprofiled_ms = sum(
            row["steps"] * max(row["unprofiled_step_ms"], row["work_ms_per_step"]) for row in self.strata
        )
        self.loop_ms = sum(
            row["steps"] * max(row["unprofiled_step_ms"], row["work_ms_per_step"]) for row in self.loop
        )
        for source, kernel in zip(trace["kernels"], self.kernels):
            inside, fits, anchored, looped = 0.0, 0.0, 0.0, 0.0
            for timed, part in zip(source["phases"], kernel["phases"]):
                row = next((row for row in self.strata if part["phase"] in row["phases"]), None)
                if row:
                    part["ms_per_step"] = round(part["work_ms"] / row["steps"], 4)
                    part["share_step"] = round(
                        part["ms_per_step"] / max(row["unprofiled_step_ms"], row["work_ms_per_step"]), 4
                    )
                    anchored += part["work_ms"]
                    looped += part["work_ms"] * (row in self.loop)
                    inside += part["gpu_ms"]
                    cost = charge(row, timed["mean_us"])
                    fits += part["gpu_ms"] * (row["explained"] <= FITS and cost <= OWN)
                    if kernel["evidence"]["unprofiled"] is None:
                        kernel["evidence"]["unprofiled"] = {
                            "phases": row["phases"],
                            "unprofiled_step_ms": row["unprofiled_step_ms"],
                            "profiled_ms_per_step": round(part["gpu_ms"] / row["steps"], 4),
                            "excess_share_of_call": round(cost, 4),
                            "fits": row["explained"] <= FITS and cost <= OWN,
                        }
                elif self.strata and part["phase"] not in steps:
                    anchored += part["work_ms"]
                    looped += part["work_ms"]
                    inside += part["gpu_ms"]
                    fits += part["gpu_ms"] * all(
                        row["explained"] <= FITS and charge(row, timed["mean_us"]) <= OWN for row in self.loop
                    )
            held, alone = kernel["evidence"]["cross_window"], self.alone.get(kernel["symbol"])
            kernel["evidence"]["standalone"] = alone and {
                key: alone[key] for key in ("phase", "standalone_us", "in_situ_us")
            }
            if kernel["verdict"] is None:
                proven = fits >= ANCHORED * kernel["gpu_ms"] and held and held["inside"] == held["traces"]
                kernel["verdict"] = "work" if proven else "not established"
            if alone and kernel["verdict"] == "not established":
                kernel["verdict"] = "work"
            kernel["work_ms"] = round(sum(part["work_ms"] for part in kernel["phases"]), 3)
            kernel["wait_ms"] = round(kernel["gpu_ms"] - kernel["work_ms"], 3)
            kernel["share_unprofiled"] = round(anchored / self.unprofiled_ms, 4) if inside else None
            kernel["share_loop"] = round(looped / self.loop_ms, 4) if looped else None

    def findings(self):
        trace, found = self.trace, []
        self.attribute()
        whole = self.unprofiled_ms
        pools = {
            phase: "loop" if row["histogram"] else row["phases"][0]
            for row in self.strata
            for phase in row["phases"]
        }
        room = collections.Counter()
        for row in self.strata:
            room[pools[row["phases"][0]]] += row["steps"] * row["room_ms"]
        anchored = sum(
            phase["gpu_ms"] for phase in trace["phases"] if not phase["steps"] or phase["phase"] in pools
        )
        capped = (
            anchored >= ANCHORED * sum(phase["gpu_ms"] for phase in trace["phases"])
            if "loop" in pools.values()
            else False
        )
        stretch = max((row["stretch"] for row in self.strata), default=None)
        caveat = (
            [
                f"measured under a profiler that stretched the step x{stretch}: an unprofiled step leaves "
                f"{sum(room.values()) / max(whole, 1e-9):.1%} of its time for every wait, launch and host "
                "activity together"
            ]
            if stretch and stretch > FITS
            else []
        )
        integrity = trace["integrity"]
        loose = (
            [
                f"same-stream overlap is {integrity['overlap_share_of_raw']:.0%} of raw kernel time: the kernel "
                "times of this trace are upper bounds"
            ]
            if integrity.get("overlap_share_of_raw", 0) > 0.05
            else []
        )

        def add(
            kind,
            profiled,
            phase,
            location,
            evidence,
            gaps,
            bound=None,
            share=None,
            kept=0.0,
            looped=None,
            **more,
        ):
            share = (
                round((bound - kept) / whole, 4)
                if bound is not None and whole and not (kept and bound <= kept)
                else share
            )
            inner = (
                share
                if self.loop_ms == whole
                else None
                if looped is None
                else round(looped / self.loop_ms, 4)
            )
            bound = profiled if bound is None else bound
            if max(profiled / trace["wall_ms"], share or 0.0, inner or 0.0) >= self.floor:
                found.append(
                    {
                        "class": kind,
                        "phase": phase,
                        "bound_ms": round(bound, 3),
                        "profiled_ms": round(profiled, 3),
                        "share_wall": round(profiled / trace["wall_ms"], 4),
                        "share_unprofiled": share,
                        "share_loop": inner,
                        **more,
                        "location": location,
                        "evidence": evidence,
                        "gaps": gaps,
                    }
                )

        steps = {phase["phase"]: phase for phase in trace["phases"] if phase["steps"]}
        away = (
            max(
                0.0,
                trace["wall_ms"]
                - sum(row["steps"] * row["period_ms"] for row in self.strata)
                - sum(
                    phase["host_ms"]
                    for name, phase in steps.items()
                    if not any(name in row["phases"] for row in self.strata)
                ),
            )
            if capped
            else 0.0
        )
        if any("category" not in row or "phases" not in row for row in trace["host_during_gpu_idle"]):
            sys.exit(
                "diagnose: the reduction has no host event categories, or does not say in which stratum's "
                "steps the GPU idled; rerun reduce_trace.py of this version"
            )
        often = max(
            (row for row in self.strata if row["histogram"]), key=lambda row: row["steps"], default=None
        )
        limit = (
            often["unprofiled_step_ms"]
            if often
            else max((phase["period_ms"] for phase in steps.values() if phase.get("period_ms")), default=None)
        )
        self.stalls = [
            dict(row)
            for row in trace.get("stretches", ())
            if limit
            and row["ms"] > limit
            and (
                row["category"] == "cpu_op"
                or row["category"] == "user_annotation"
                and not self.no_work.search(row["host"])
            )
        ]
        wrote, begin = self.wrote, trace.get("start_unix")
        written = {}
        for row in self.stalls:
            since = begin + row["at_ms"] / 1e3 if wrote and begin else None
            if since is not None and wrote["until"] >= since + row["ms"] / 1e3:
                written[row["at_ms"]] = [
                    file
                    for file in wrote["files"]
                    if since - CLOCKS <= file[1] <= since + row["ms"] / 1e3 + CLOCKS
                ]
            row["compiled"] = (
                collections.Counter(
                    file[2].rpartition("/")[2] for file in written[row["at_ms"]]
                ).most_common()
                if row["at_ms"] in written
                else None
            )
        apart = collections.Counter()
        for row in self.stalls:
            apart[(row["host"], row["phase"])] += row["ms"]
        idle = []
        for row in trace["host_during_gpu_idle"]:
            parts = [
                {**part, "ms": max(0.0, part["ms"] - apart[(row["host"], part["phase"])])}
                for part in row["phases"]
            ]
            cut = sum(apart[(row["host"], part["phase"])] for part in row["phases"])
            idle.append({**row, "ms": max(0.0, row["ms"] - cut) if cut else row["ms"], "phases": parts})

        def pool(phase, wait=False):
            if phase in pools:
                return pools[phase]
            if phase in steps:
                return None
            return "loop" if capped or wait and "loop" in pools.values() else None

        def placed(row):
            if row["category"] == "none":
                return [(pool("(no span)"), max(0.0, row["ms"] - away))]
            return [(pool(part["phase"]), part["ms"]) for part in row["phases"]]

        claims = collections.Counter()
        for kernel in self.kernels:
            for part in kernel["phases"] if kernel["verdict"] == "wait" else ():
                claims[pool(part["phase"], wait=True)] += part["gpu_ms"] - part["work_ms"]
        for row in idle:
            if not (row["category"] == "user_annotation" and self.no_work.search(row["host"])):
                for key, ms in placed(row):
                    claims[key] += ms
        for copy in trace["transfers"]:
            if copy["kind"] in ("HtoD", "DtoH"):
                claims[pool(copy["phase"])] += copy["gpu_ms"]
        scale = {key: min(1.0, room[key] / total) if total else 1.0 for key, total in claims.items()}
        scale[None] = 1.0

        def bounded(pieces):
            if all(key is None for key, _ in pieces):
                return {}
            return {
                "bound": sum(ms * scale.get(key, 1.0) for key, ms in pieces),
                "kept": sum(ms for key, ms in pieces if key is None),
                "looped": sum(ms * scale["loop"] for key, ms in pieces if key == "loop")
                if any(key == "loop" for key, _ in pieces)
                else None,
            }

        waits, dispatch = [], []
        for row in idle:
            if row["category"] == "cuda_runtime" and WAIT.search(row["host"]):
                waits.append(row)
            elif row["category"] in ("cuda_runtime", "cpu_op"):
                dispatch.append(row)
            elif row["category"] == "user_annotation" and self.no_work.search(row["host"]):
                add(
                    "off-server",
                    row["ms"],
                    None,
                    {"host": row["host"]},
                    [f"host_during_gpu_idle[host={row['host']}]"],
                    ["confirm with the window's queue and running-request gauges that nothing was waiting"],
                )
            else:
                named = row["category"] != "none"
                pieces = placed(row)
                if not named and capped:
                    add(
                        "off-server",
                        min(row["ms"], away),
                        None,
                        {"host": "(no step running)"},
                        ["host_during_gpu_idle[host=(no host event)]", "strata[].steps and period_ms"],
                        [
                            "the anchored steps' periods leave this much of the window with no step in progress; "
                            "confirm with the window's queue and running-request gauges that nothing was waiting"
                        ],
                    )
                    row = {**row, "ms": row["ms"] - min(row["ms"], away)}
                add(
                    "host-bound",
                    row["ms"],
                    None,
                    {
                        "host": row["host"],
                        **({"frames": self.frames} if self.frames else {}),
                        **(
                            {}
                            if named
                            else {
                                "other_threads": trace.get("idle_on_other_threads", [])[:5],
                                "unseen": trace.get("unseen"),
                                "threads_on_cpu": list(self.threads[:8]),
                            }
                        ),
                    },
                    [f"host_during_gpu_idle[host={row['host']}]"]
                    + ([] if named else ["idle_on_other_threads"]),
                    (
                        []
                        if named
                        else [
                            "no host event names this time: sample the process and its children "
                            "with py-spy and rank the stacks with reduce_stacks.py"
                        ]
                    )
                    + (
                        []
                        if self.frames or not named
                        else ["no stack sample: the span is named, its frames are not"]
                    )
                    + [
                        "confirm with the window's queue and running-request gauges that requests were waiting; "
                        "idle with nothing queued is load, not a bottleneck"
                    ]
                    + caveat,
                    **bounded(pieces),
                )

        for host, named in dict.fromkeys((row["host"], bool(row["compiled"])) for row in self.stalls):
            rows = [row for row in self.stalls if (row["host"], bool(row["compiled"])) == (host, named)]
            shown = None if self.seen is None else [row for row in self.seen["stalls"] if row["host"] == host]
            files = [file for row in rows for file in written.get(row["at_ms"], ())]
            spans = sorted(1e3 * (file[1] - file[0]) for file in files)
            names = collections.Counter(file[2].rpartition("/")[2] for file in files)
            merged = []
            for first, last, _ in sorted(files):
                if merged and first <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], last)
                else:
                    merged.append([first, last])
            reading = (
                [
                    f"{len(files)} file(s) of machine code were written under {', '.join(wrote['roots'])} inside the "
                    f"stretch(es): {', '.join(f'{count} x {name}' for name, count in names.most_common(4))}; the files "
                    f"of one's stages span {spans[len(spans) // 2]:.0f} ms. Kernels compiled at their first use: once "
                    "per variant, a file per process that compiled it",
                    "confirm it: relaunch with the compiler's cache directory pinned by its own setting to storage "
                    "that outlives the container (a kept copy of this directory is not where every relaunch looks) "
                    "and take the manifest with --cache DIR: the kept files are then older than the server, no "
                    "machine code is written anywhere inside a step, and a capture of host activity alone holds no "
                    "such stretch",
                    "a window holds the stalls it happened to catch: what the run's requests paid for compilations "
                    "is read_run.py --manifest, and predict_gain.py states it in AgentX's metrics",
                ]
                if named
                else [
                    "the manifest lists no machine code the server wrote (describe_server.py of this version, taken "
                    "after the window while the server runs): whether a kernel was compiled here is not read"
                    if not wrote
                    else "the manifest was taken before this stretch ended: take it again while the "
                    "server runs (describe_server.py), and diagnose again"
                    if rows[0]["compiled"] is None
                    else f"no machine code was written under {', '.join(wrote['roots'])} inside the stretch: not a "
                    "compilation that caches there (describe_server.py --cache DIR reads another directory)",
                    "a trace names the call, not what it did: sample the launching process (py-spy, then "
                    "reduce_stacks.py) and pass --stacks",
                ]
            )
            add(
                "compile-bound" if named else "host-bound",
                sum(row["ms"] for row in rows),
                None,
                {
                    "host": host,
                    **({"frames": self.frames} if self.frames else {}),
                    "stall": {
                        "stretches": len(rows),
                        "longest_ms": max(row["ms"] for row in rows),
                        "longer_than_ms": limit,
                        "phases": sorted({row["phase"] for row in rows}),
                        "at_ms": [row["at_ms"] for row in rows],
                        "unprofiled": None
                        if shown is None
                        else {
                            "capture_s": self.seen["capture_s"],
                            "stretches": len(shown),
                            "ms": round(sum(row["ms"] for row in shown), 3),
                            "longest_ms": max((row["ms"] for row in shown), default=None),
                        },
                    },
                    **(
                        {
                            "compiled": {
                                "files": len(files),
                                "names": dict(names.most_common(8)),
                                "span_ms": [
                                    round(spans[0], 1),
                                    round(spans[len(spans) // 2], 1),
                                    round(spans[-1], 1),
                                ],
                                "files_ms": round(sum(1e3 * (last - first) for first, last in merged), 1),
                                "roots": wrote["roots"],
                            }
                        }
                        if named
                        else {}
                    ),
                },
                [f"stretches[host={host}]", f"host_during_gpu_idle[host={host}]"],
                [
                    f"{len(rows)} uninterrupted stretch(es) of GPU idle under one call each, each longer than a whole "
                    f"step of the loop takes {'unprofiled' if often else 'under the profiler, no histogram timing it'}"
                    f" ({limit} ms): something the call did "
                    "once, not a cost of every call. The profiler recorded nothing in them, and no step's "
                    "unprofiled time speaks for them: the bound is what the trace shows",
                    "no capture of host activity alone was given: one on the same load (verify_hotspot.py --anchor) "
                    "shows whether the unprofiled server stalls in this call too"
                    if shown is None
                    else f"the unprofiled server stalls in this call too: {len(shown)} such stretch(es), "
                    f"{sum(row['ms'] for row in shown):.1f} ms, the longest {max(row['ms'] for row in shown)} ms, in "
                    f"{self.seen['capture_s']} s of host activity alone"
                    if shown
                    else f"{self.seen['capture_s']} s of host activity alone hold no such stretch under this call: one "
                    "event of this window, not shown on the unprofiled server",
                    *reading,
                ]
                + ([] if self.frames else ["no stack sample"]),
            )

        doubtful = [kernel for kernel in self.kernels if kernel["verdict"] == "not established"]
        blind = sum(row["ms"] for row in self.stalls if not row["compiled"])
        unsure = sum(kernel["gpu_ms"] for kernel in doubtful)
        blank = max(0.0, sum(row["ms"] for row in idle if row["category"] == "none") - away)
        beyond = [name for name in steps if name not in pools]
        adrift = (
            sum(steps[name]["gpu_ms"] for name in beyond)
            + sum(part["ms"] for row in idle for part in row["phases"] if part["phase"] in beyond)
            - sum(
                part["gpu_ms"] for kernel in doubtful for part in kernel["phases"] if part["phase"] in beyond
            )
            if self.strata
            else trace["wall_ms"] - blind - unsure - blank
        )
        parts = [
            {
                "what": what,
                "ms": round(max(0.0, ms), 3),
                "share_wall": round(max(0.0, ms) / trace["wall_ms"], 4),
                "closes": closes,
            }
            for what, ms, closes in (
                (
                    "GPU idle under no host event",
                    blank,
                    "stack samples of the server's processes while the GPU idles (py-spy, one process per run, then "
                    "reduce_stacks.py); the trace's other threads are under idle_on_other_threads",
                ),
                (
                    "stalls with no reading",
                    blind,
                    "the manifest taken after the window (describe_server.py: the machine code written meanwhile), and a "
                    "stack sample of the launching process",
                ),
                (
                    "kernels with no verdict",
                    unsure,
                    "every rank of the window reduced together, an unprofiled window beside it and a second window that "
                    "holds the kernel's stratum; or the kernel alone on its case (reproduce_kernel.py)",
                ),
                (
                    "steps no anchor reaches",
                    adrift,
                    "an unprofiled window beside the profiled one (verify_hotspot.py --unprofiled --profiled); for a "
                    "stratum no histogram times, a capture of host activity alone on the same load (--anchor)",
                ),
            )
        ]
        self.unnamed = {
            "ms": round(sum(part["ms"] for part in parts[:3]), 3),
            "share_wall": round(sum(part["share_wall"] for part in parts[:3]), 4),
            "parts": parts[:3],
            "unanchored": parts[3],
        }

        calls = {call["name"]: call for call in trace["runtime_calls"]}
        add(
            "launch-bound",
            sum(row["ms"] for row in dispatch),
            None,
            {
                "host": [{"host": row["host"], "ms": row["ms"]} for row in dispatch[:5]],
                "direct_launches": sum(
                    call["calls"] for name, call in calls.items() if "Launch" in name and "Graph" not in name
                ),
                "graph_replay_share": integrity["graph_replay_share"],
                "kernels_cheaper_than_launch": [
                    kernel["kernel"]
                    for kernel in trace["kernels"]
                    if any((part["launch_host_us"] or 0) > part["mean_us"] for part in kernel["phases"])
                ][:5],
            },
            [
                "host_during_gpu_idle[category=cpu_op|cuda_runtime]",
                "runtime_calls",
                "integrity.graph_replay_share",
            ],
            caveat,
            **bounded([piece for row in dispatch for piece in placed(row)]),
        )

        copies = [copy for copy in trace["transfers"] if copy["kind"] in ("HtoD", "DtoH")]
        waiting = [call for name, call in calls.items() if WAIT.search(name)]
        waited = sum(row["ms"] for row in waits)
        self.wait_under_busy_ms = round(max(0.0, sum(call["host_ms"] for call in waiting) - waited), 3)
        add(
            "transfer-sync",
            waited + sum(copy["gpu_ms"] for copy in copies),
            None,
            {
                "waits": [{"host": row["host"], "ms": row["ms"]} for row in waits],
                "wait_calls": waiting,
                "transfers": copies[:5],
            },
            ["host_during_gpu_idle[category=cuda_runtime]", "runtime_calls", "transfers"],
            (
                [
                    "a wait while this device is idle waits for something off its timeline (another rank, a collective, "
                    "an event): compare the ranks' traces"
                ]
                if waits
                else []
            )
            + caveat,
            **bounded(
                [piece for row in waits for piece in placed(row)]
                + [(pool(copy["phase"]), copy["gpu_ms"]) for copy in copies]
            ),
        )

        tiny = trace.get("small_kernels")
        if tiny and tiny["calls"]:
            cost = max((row["excess_us_per_short_call"] or 0.0 for row in self.strata), default=0.0)
            spread = max(0.0, tiny["gpu_ms"] - tiny["calls"] * cost / 1e3) if self.strata else None
            add(
                "kernel-fragmented",
                tiny["gpu_ms"],
                None,
                {
                    "under_us": tiny["under_us"],
                    "calls": tiny["calls"],
                    "calls_share": tiny["calls_share"],
                    "calls_per_s": tiny["calls_per_s"],
                    "kernels": tiny["kernels"],
                    "largest": tiny["largest"],
                    "outside_the_table": {
                        key: trace["tail"][key] for key in ("kernels", "calls", "gpu_ms", "share_busy")
                    }
                    if trace.get("tail")
                    else None,
                },
                ["small_kernels", "tail"],
                loose
                + [
                    "these calls are also in the kernel rows: this bound overlaps the kernel findings and is never "
                    "added to them",
                    "a call this short costs about what launching and timing it costs: fewer, larger kernels return "
                    "that, the kernels' own arithmetic stays",
                ]
                + (
                    [
                        f"of the time in the trace, {tiny['calls'] * cost / 1e3:.1f} ms is the profiler's cost: the "
                        f"anchored steps' excess over their unprofiled time, {cost} us per short call, taken out of "
                        "the bound"
                    ]
                    if cost
                    else [
                        "the profiler's cost per call is not measured (no anchored stratum over its unprofiled "
                        "step): short calls are overstated by it"
                    ]
                )
                + (
                    []
                    if capped or not self.strata
                    else [
                        "the anchored steps hold under four fifths of the kernel time and these calls lie in "
                        "every stratum: no share of an unprofiled step is stated for them"
                    ]
                ),
                bound=spread,
                kept=0.0 if capped else spread or 0.0,
            )

        for kernel, row in zip(trace["kernels"], self.kernels):
            if kernel["kernel"].startswith(("Memcpy", "Memset")) or kernel["symbol"] == "(tail)":
                continue
            part, proof = kernel["phases"][0], row["evidence"]
            verdict = {
                "verdict": row["verdict"],
                "verdict_evidence": proof,
                "work_ms": row["work_ms"],
                "wait_ms": row["wait_ms"],
            }
            location = {key: kernel[key] for key in ("kernel", "symbol", "calls", "mean_us", "phases")}
            rows = [f"kernels[symbol={kernel['symbol']}]"]
            if row["verdict"] == "wait":
                spare = sum(
                    (part["gpu_ms"] - part["work_ms"]) * scale.get(key, 1.0)
                    for part in row["phases"]
                    for key in [pool(part["phase"], wait=True)]
                    if key is not None
                )
                add(
                    "kernel-wait",
                    kernel["gpu_ms"],
                    part["phase"],
                    location,
                    rows,
                    loose
                    + [
                        f"{row['wait_ms']} ms of it is waiting in this trace; bound_ms keeps of that only "
                        + (
                            f"its share of the room the unprofiled steps leave, {spare:.1f} ms"
                            if self.strata
                            else "nothing: the unprofiled wait is not measured (verify with --unprofiled and --profiled, and "
                            "pass the checks here)"
                        ),
                        "a wait ends when the slowest rank arrives: compare the ranks' busy shares and host activity "
                        "for what delays it",
                    ]
                    + (
                        []
                        if proof["cross_rank"]
                        else [
                            "one trace: its own work is not measured, work_ms is only what the unprofiled step leaves "
                            "it; reduce every rank of the window together"
                        ]
                    ),
                    bound=row["work_ms"] + spare,
                    looped=sum(
                        part["work_ms"] + (part["gpu_ms"] - part["work_ms"]) * scale.get("loop", 1.0)
                        for part in row["phases"]
                        if pool(part["phase"], wait=True) == "loop"
                    )
                    or None,
                    **verdict,
                )
                continue
            gaps = list(loose)
            if row["verdict"] == "not established":
                gaps.append(
                    "no fixed cost established: "
                    + (
                        f"the fastest rank takes {proof['cross_rank']['floor_share']:.0%} of its time call by call, "
                        "between a wait and work"
                        if proof["cross_rank"]
                        else (
                            "the ranks of this reduction do not hold the same calls of it"
                            if (trace.get("ranks") or 1) > 1
                            else "one trace: reduce every rank of the window together to compare each call across "
                            "ranks"
                        )
                        + (
                            ""
                            if proof["unprofiled"]
                            else "; no unprofiled step time for its strata: "
                            "verify with --unprofiled and --profiled, and pass the checks here"
                        )
                        + ("" if proof["cross_window"] else "; no other window holds its phase")
                        + (
                            "; the kernel time of its strata exceeds their unprofiled step, and spread over the "
                            f"calls that is {proof['unprofiled']['excess_share_of_call']:.0%} of its time per call"
                            if proof["unprofiled"] and not proof["unprofiled"]["fits"]
                            else ""
                        )
                    )
                )
            if not part["mean_us_ci95"]:
                gaps.append(
                    "no interval: the kernel ran in fewer than 5 time blocks; capture more of this phase"
                )
            if not part["cases"]:
                gaps.append("no op or shapes: reduce again with the graph-capture trace")
            elif part.get("cases_from", "").startswith("another phase"):
                gaps.append(
                    "the op is the kernel's in an eager phase of this trace; the shapes listed are that "
                    "phase's, not this one's: a graph-capture trace or an eager window of this phase has them"
                )
            elif part.get("cases_from", "").endswith("every captured case"):
                gaps.append(
                    "the cases are every one the graph-capture pass ran under this kernel's name: its "
                    "replays were found in no captured pass"
                )
            gaps.append(
                "heavy is not slow: a standalone run on the captured cases against a bound or a baseline "
                "decides whether the kernel is inefficient"
            )
            add(
                "kernel-heavy",
                kernel["gpu_ms"],
                part["phase"],
                location,
                rows,
                gaps,
                share=row["share_unprofiled"],
                looped=row["share_loop"] and row["share_loop"] * self.loop_ms,
                **verdict,
            )

        seen = collections.Counter()
        return [
            {"id": f"{finding['class']}-{seen[finding['class']]}", **finding}
            for finding in sorted(found, key=lambda finding: -finding["bound_ms"])
            if not seen.update([finding["class"]])
        ]

    def document(self, checks):
        trace, findings = self.trace, self.findings()
        integrity = trace["integrity"]
        faults = (
            [
                f"same-stream overlap {integrity['overlap_share_of_raw']:.1%} of raw kernel time: kernel times "
                "are upper bounds"
            ]
            if integrity.get("overlap_share_of_raw", 0) > 0.05
            else []
        ) + (
            [
                f"launch recorded for {integrity['launch_recorded_share']:.1%} of device events: the rest has no phase"
            ]
            if integrity.get("launch_recorded_share", 1) < 0.95
            else []
        )
        stretch = max((row["stretch"] for row in self.strata), default=None)
        distortion = {
            "state": "not measured",
            "stretch": None,
            "note": (
                "the checks hold no anchored stratum: every share is of the profiled window"
                if checks is not None
                else "no --checks: every share is of the profiled window; verify_hotspot.py with --unprofiled and --profiled "
                "measures the unprofiled step"
            ),
        }
        if stretch:
            distortion = {
                "state": "ok" if stretch <= 1.1 else "warn" if stretch <= 1.3 else "fail",
                "stretch": stretch,
                "unprofiled_ms": round(self.unprofiled_ms, 3),
                "room_ms": round(sum(row["steps"] * row["room_ms"] for row in self.strata), 3),
                "note": f"the profiler stretched the anchored steps x{stretch}; kernel work is stated against the "
                "unprofiled step, waits and in-step idle are capped at what it leaves",
            }
        cost = max((row["excess_us_per_short_call"] or 0.0 for row in self.strata), default=0.0)
        under = (trace.get("small_kernels") or {}).get("under_us", 0.0)
        timed = []
        for row in self.timed:
            short = sum(
                part["calls"]
                for kernel in trace["kernels"]
                for part in kernel["phases"]
                if part["phase"] == row["phase"] and part["mean_us"] < under
            )
            added = short * cost / 1e3
            timed.append(
                {
                    **{
                        key: row[key]
                        for key in ("phase", "histogram", "steps", "kernel_ms_per_step", "profiled_ms")
                    },
                    "explained": round(row["kernel_ms_per_step"] / row["profiled_ms"], 4),
                    "work_ms": round(
                        sum(
                            part["work_ms"]
                            for kernel in self.kernels
                            for part in kernel["phases"]
                            if part["phase"] == row["phase"]
                        ),
                        3,
                    ),
                    "short_calls": short,
                    "profiler_ms": round(added, 3) if cost else None,
                    "stretch": round(1 / (1 - added / (row["steps"] * row["profiled_ms"])), 4)
                    if cost
                    else None,
                }
            )
        return {
            "trace": trace["trace"],
            "wall_ms": trace["wall_ms"],
            "busy_share": trace["busy_share"],
            "integrity": {"state": "warn" if faults else "ok", "notes": faults},
            "distortion": distortion,
            "strata": self.strata,
            "steps_timed": timed,
            "kernels": self.kernels,
            "wait_under_busy_ms": self.wait_under_busy_ms,
            "stalls": self.stalls,
            "unnamed": self.unnamed,
            "checks": checks,
            "findings": findings,
        }

    def rank(self, findings, placed, window):
        trace = self.trace
        pid, device = placed.get(trace.get("pid"), (None, None))
        process = window.get("series", {}).get("processes", {}).get(str(pid))
        return {
            "trace": trace["trace"],
            "pid": trace.get("pid"),
            "device": device,
            "busy_share": trace["busy_share"],
            "idle_ms": round(trace["wall_ms"] * (1 - trace["busy_share"]), 3),
            "work_ms": round(sum(row["work_ms"] for row in self.kernels), 3),
            "wait_ms": round(sum(row["wait_ms"] for row in self.kernels), 3),
            "verdicts": dict(collections.Counter(row["verdict"] for row in self.kernels)),
            "unnamed_ms": self.unnamed["ms"],
            "telemetry": {
                name: field["mean"] for name, field in window.get("gpus", {}).get(device, {}).items()
            },
            "process": process
            and {
                "pid": pid,
                "cpu_pct": round(sum(process["cpu_pct"]) / len(process["cpu_pct"]), 1),
                "wait_pct": round(sum(process["wait_pct"]) / len(process["wait_pct"]), 1),
            },
            "findings": [
                {
                    **{
                        key: finding[key]
                        for key in (
                            "id",
                            "class",
                            "bound_ms",
                            "profiled_ms",
                            "share_wall",
                            "share_unprofiled",
                        )
                    },
                    "symbol": finding["location"].get("symbol"),
                    "where": finding["location"]["host"] + " (stall)"
                    if "stall" in finding["location"]
                    else finding["location"].get("kernel") or finding["location"].get("host")
                    if isinstance(finding["location"].get("host"), (str, type(None)))
                    else None,
                }
                for finding in findings
            ],
        }


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reduction", type=Path, required=True, help="reduce_trace.py --output")
    parser.add_argument("--trace", help="the name of the trace to diagnose; default: the first")
    parser.add_argument("--checks", type=Path, help="verify_hotspot.py --output")
    parser.add_argument("--stacks", type=Path, help="reduce_stacks.py --output")
    parser.add_argument(
        "--manifest",
        type=Path,
        help="describe_server.py --output: places each rank on its device; taken after the window, "
        "its `compiled` rows read a stall as a compilation",
    )
    parser.add_argument(
        "--window", type=Path, help="the profiled window.json: device telemetry and CPU per rank"
    )
    parser.add_argument(
        "--no-work",
        default="idle",
        metavar="REGEX",
        help="host spans in which the server has nothing to run (default: %(default)s)",
    )
    parser.add_argument(
        "--floor",
        type=float,
        default=0.02,
        help="smallest share, of the trace's wall or of the unprofiled steps, worth a finding",
    )
    parser.add_argument("--output", type=Path, help="write the findings here as JSON")
    args = parser.parse_args()
    for path in (args.reduction, args.checks, args.stacks, args.manifest, args.window):
        if path and not path.is_file():
            parser.error(f"file not found: {path}")
    traces = json.loads(args.reduction.read_text())["traces"]
    chosen = [trace for trace in traces if args.trace in (None, trace["trace"])]
    if not chosen:
        parser.error(
            f"--trace {args.trace}: the reduction holds {', '.join(trace['trace'] for trace in traces)}"
        )
    if chosen[0]["kernels"] and "phases" not in chosen[0]["kernels"][0]:
        sys.exit(
            "diagnose: the reduction has one kernel row per phase; rerun reduce_trace.py of this version"
        )
    if not all(trace["integrity"].get("device_events", 1) for trace in traces):
        sys.exit(
            "diagnose: a trace of this reduction holds no device events (a capture of host activity alone): "
            "it gives strata, steps and sizes, and no kernel or GPU-idle time to diagnose"
        )
    rows = json.loads(args.checks.read_text()) if args.checks else []
    checks = None
    if args.checks:
        checks = {}
        for row in rows:
            checks[row["check"]] = min(checks.get(row["check"], "info"), row["verdict"], key=ORDER.index)
    frames = [row["frame"] for row in json.loads(args.stacks.read_text())["self"][:5]] if args.stacks else []
    window = json.loads(args.window.read_text()) if args.window else {}
    manifest = json.loads(args.manifest.read_text()) if args.manifest else {}
    placed = {}
    for process in manifest.get("server", {}).get("processes", []):
        held = process.get("gpu_vram_mib") or {}
        placed[process["nspid"]] = (process["pid"], max(held, key=held.get) if held else None)
    listing = manifest.get("compiled")
    wrote = listing and {
        "roots": listing["roots"],
        "files": listing["files"],
        "until": manifest["taken_at_unix"],
    }
    documents, ranks = {}, []
    for trace in traces:
        diagnosis = Diagnosis(
            trace, rows, re.compile(args.no_work, re.I), args.floor, frames, window.get("threads", ()), wrote
        )
        documents[trace["trace"]] = diagnosis.document(checks)
        ranks.append(diagnosis.rank(documents[trace["trace"]]["findings"], placed, window))
    middle = sorted(row["wait_ms"] for row in ranks)[len(ranks) // 2]
    for row in ranks:
        row["late"] = (
            len(ranks) > 1 and middle >= 0.02 * traces[0]["wall_ms"] and row["wait_ms"] < LATE * middle
        )
        measured = {
            **row["telemetry"],
            **{f"process_{key}": value for key, value in (row["process"] or {}).items() if key != "pid"},
            "busy_share": row["busy_share"],
            "idle_ms": row["idle_ms"],
        }
        row["differs"] = {}
        for name, value in measured.items():
            others = sorted(
                found
                for found in (
                    other["telemetry"].get(name, (other["process"] or {}).get(name[8:], other.get(name)))
                    for other in ranks
                )
                if found is not None
            )
            typical = others[len(others) // 2]
            if value is not None and typical and abs(value / typical - 1) > 0.10:
                row["differs"][name] = [value, typical]
    document = documents[chosen[0]["trace"]]
    moments = {
        trace["trace"]: [
            (row["host"], (trace.get("start_unix") or 0.0) + row["at_ms"] / 1e3, row["ms"] / 1e3)
            for row in documents[trace["trace"]]["stalls"]
        ]
        for trace in traces
    }
    for finding in document["findings"]:
        if "stall" in finding["location"]:
            mine = [row for row in moments[chosen[0]["trace"]] if row[0] == finding["location"]["host"]]
            at_once = sum(
                any(
                    host == other and start < begin + length and begin < start + lasted
                    for host, start, lasted in mine
                    for other, begin, length in theirs
                )
                for theirs in moments.values()
            )
            finding["location"]["stall"]["ranks"] = [at_once, len(traces)]
            finding["gaps"].append(
                f"the same call stalls at the same moment on {at_once} of {len(traces)} rank(s) of this reduction: "
                + (
                    "something the step does on every rank, as a first use is"
                    if at_once == len(traces) > 1
                    else "reduce every rank of the window together to tell a first use, which every rank meets at once, "
                    "from one rank's own delay"
                    if len(traces) == 1
                    else "not every rank: the others wait for these in their collectives"
                )
            )
    held = collections.defaultdict(list)
    for row in ranks:
        for finding in row["findings"]:
            held[(finding["class"], finding["symbol"] or finding["where"])].append(finding["bound_ms"])
    document["ranks"] = ranks
    document["hotspot_on_ranks"] = [
        {
            "id": finding["id"],
            "class": finding["class"],
            "ranks": len(bounds),
            "of": len(ranks),
            "bound_ms": [min(bounds), sorted(bounds)[len(bounds) // 2], max(bounds)],
        }
        for finding in ranks[traces.index(chosen[0])]["findings"]
        for bounds in [held[(finding["class"], finding["symbol"] or finding["where"])]]
    ]
    if args.output:
        args.output.write_text(json.dumps(document, indent=1) + "\n")
    trace, findings, distortion = chosen[0], document["findings"], document["distortion"]
    print(
        f"== {trace['trace']}: wall {trace['wall_ms']} ms, GPU busy {trace['busy_share']:.1%}; "
        f"{len(findings)} findings at or above {args.floor:.0%}"
        + (
            f"; checks: {', '.join(f'{check} {verdict}' for check, verdict in checks.items())}"
            if checks
            else ""
        )
    )
    print(
        f"integrity {document['integrity']['state']}"
        + "".join(f": {fault}" for fault in document["integrity"]["notes"])
    )
    print(f"distortion {distortion['state']}: {distortion['note']}")
    for row in document["strata"]:
        print(
            f"step of {' + '.join(row['phases'])}: {row['unprofiled_step_ms']} ms unprofiled ("
            + (
                f"the shortest of {row['capture_steps']} step(s) of its size class in a capture of host activity "
                f"alone and {row['steps']:.0f} here; the capture ran the server x{row['capture_stretch']} of "
                "unprofiled"
                if not row["histogram"]
                else row["histogram"]
                + (
                    f", at {row['load']['gauge']} as in the profiled window; {row['unmatched_step_ms']} ms unmatched"
                    if row.get("load")
                    else ", not load-matched"
                )
            )
            + f"), {row['profiled_step_ms']} ms profiled"
            + ("" if row["histogram"] else ", stalls included")
            + f"; kernel time per step {row['kernel_ms_per_step']} ms in the "
            f"trace, {row['work_ms_per_step']} ms of it work: {row['explained']:.0%} of the unprofiled step, "
            + (
                f"{row['room_ms']} ms left for waits and host"
                if row["excess_us_per_call"] is None
                else f"{row['excess_us_per_call']} us too much per kernel call"
                + (
                    f", {row['excess_us_per_short_call']} us per call under 10 us"
                    if row["excess_us_per_short_call"] is not None
                    else ""
                )
            )
        )
    for row in document["steps_timed"]:
        print(
            f"step of {row['phase']}: {row['steps']} step(s), {row['kernel_ms_per_step']} ms of kernel time each; "
            f"{row['histogram']} read {row['profiled_ms']} ms in the profiled window, so kernels are "
            f"{row['explained']:.0%} of it"
            + (
                ""
                if row["stretch"] is None
                else f"; the profiler added {row['profiler_ms']} ms to its "
                f"{row['short_calls']} short calls: x{row['stretch']}"
            )
        )
    print(
        f"host waited {document['wait_under_busy_ms']} ms in synchronize and blocking-copy calls while the GPU "
        "worked (no finding: free unless the host had work to overlap)"
    )
    for row in document["stalls"]:
        print(
            f"stall: the GPU idle for {row['ms']} ms without a break under {row['host'][:60]} in {row['phase']}, "
            f"at {row['at_ms']} ms of the window"
            + (
                ""
                if row["compiled"] is None
                else "; machine code written meanwhile: "
                + (", ".join(f"{count} x {name}" for name, count in row["compiled"][:3]) or "none")
            )
        )
    print(
        "verdict          gpu_ms   work_ms  %wall  %unprofiled  kernel (every ranked kernel, then the rest as one "
        "row)"
    )
    for row in document["kernels"]:
        share = "" if row["share_unprofiled"] is None else f"{row['share_unprofiled']:.1%}"
        print(
            f"{row['verdict']:15} {row['gpu_ms']:8.1f} {row['work_ms']:9.1f} {row['share_wall']:6.1%} {share:>12}  "
            f"{row['kernel'][:70]}"
        )
    for finding in findings:
        where = finding["location"].get("kernel") or finding["location"].get("host") or ""
        share = (
            "" if finding["share_unprofiled"] is None else f", {finding['share_unprofiled']:.1%} unprofiled"
        )
        print(
            f"{finding['id']:17} bound {finding['bound_ms']:10.3f} ms{share}; in the trace "
            f"{finding['profiled_ms']:.3f} ms, {finding['share_wall']:.1%} of its wall  "
            f"{where if isinstance(where, str) else ''}"[:170]
            + "".join(f"\n{'':17} gap: {gap}" for gap in finding["gaps"])
        )
    blank = document["unnamed"]
    print(
        f"no name: {blank['ms']} ms, {blank['share_wall']:.1%} of the wall"
        + "".join(f"; {part['what']} {part['ms']} ms" for part in blank["parts"] if part["ms"])
        + f"; and {blank['unanchored']['ms']} ms, {blank['unanchored']['share_wall']:.1%}, in steps no anchor "
        "reaches: named, and sized under the profiler only"
    )
    if len(ranks) > 1:
        print(
            "-- ranks (LATE: its kernels wait under two thirds of the median rank's time; the others wait for it)"
        )
        print(
            "trace                    device        busy  work_ms  wait_ms  idle_ms  findings  first finding"
            "                    differs from the median rank by over 10%"
        )
        for row in ranks:
            first = row["findings"][0] if row["findings"] else {"id": "", "where": ""}
            print(
                f"{row['trace'][:24]:24} {str(row['device'] or '?'):12} {row['busy_share']:5.1%} "
                f"{row['work_ms']:8.1f} {row['wait_ms']:8.1f} {row['idle_ms']:8.1f} {len(row['findings']):9}  "
                f"{(first['id'] + ' ' + str(first['where'] or ''))[:32]:32} {'LATE ' if row['late'] else ''}"
                + ", ".join(
                    f"{name} {value} vs {typical}" for name, (value, typical) in row["differs"].items()
                )
            )
        for row in document["hotspot_on_ranks"]:
            print(
                f"{row['id']:17} stands on {row['ranks']} of {row['of']} ranks, bound "
                f"{row['bound_ms'][0]:.1f} to {row['bound_ms'][2]:.1f} ms"
            )
        if not manifest:
            print("no --manifest: the ranks are not placed on devices; describe_server.py writes it")


if __name__ == "__main__":
    main()
