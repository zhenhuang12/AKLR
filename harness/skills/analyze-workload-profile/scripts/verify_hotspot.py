USAGE = """The evidence checks of a captured hotspot.

Usage: verify_hotspot.py --reduction reduction.json [--reduction other-window.json ...]
           [--unprofiled window.json ...] [--profiled window.json [--profiled other-window.json ...]]
           [--anchor reduction.json window.json ...] [--manifest manifest.json | --gpu ID ...]
           [--run-start metrics.prom]
           [--comparison comparison.json] [--reproducer standalone.json ...] [--output checks.json]

Reads what the other scripts wrote and prints one row per check, each with its number and a verdict: ok, warn,
fail, info for context, or not run with the input it needs. A hotspot is reported with this table. Under the
table, every check that warned, failed or did not run names its next action: what to capture or run so that
the check can be passed or the claim narrowed.

closure       share of the trace wall that is neither kernel time in a named phase nor GPU-idle time with a
              named host activity, and the share of summed device-event time the kernel table covers
timestamps    kernel time clipped away as same-stream overlap, and kernels whose launch was not recorded
distortion    every timing histogram with 100+ samples in both windows (per-token, per-step), profiler attached
              against unprofiled; the work rate instead when there is none, and always as the load match
anchor        per stratum of the first trace, the unprofiled time of its step: the timing histogram of the
              server that reads, in the --profiled window, what the trace measures as the step's period (within
              35%) times that step, and its mean in the --unprofiled window is what the step takes without the
              profiler. The two windows seldom ran at the same load, so the unprofiled time is taken at the
              profiled window's load: the windows' per-interval series are cut by the level of a load gauge
              (the integer gauge the histogram follows most in the unprofiled windows; intervals over which
              it changed are left out). Per level the unprofiled value is the median of the intervals' means,
              which one interval holding a long step of another kind does not move, from three intervals on;
              the levels are weighted by the profiled window's intervals at each. Every --unprofiled window
              is pooled for this; the first is the one beside the profiled window. An --unprofiled window of
              another server over the profiled window's own seconds (a second server on the same replay) needs
              no match: it holds the same steps, and its plain mean is the step's time. unmatched_ms is the plain
              mean of that first one; windows without series, or levels that cover under half the profiled
              window's intervals, leave the anchor unmatched and the row says so.
              diagnose.py states kernel time against the anchor. A stratum with too few steps for a period
              (a prefill step, as a rule) is matched by count instead: the timing histogram that observed as
              often as the stratum stepped in the --profiled window and reads, within 10%, the kernel time of one
              step, times that step (a histogram that reads more, such as a time to first token, times more
              than the step). Such a row names the histogram and how much of the step its kernels are.
              Its unprofiled time is that histogram in the --unprofiled window beside it, from five
              observations on (else in all of them together): a slow step is observed a few times in a
              window short enough to keep its device events, so the 30 samples of a period are not asked
              of it. Steps of such a stratum differ in size from window to window, so the reading is held
              between the step's kernel time and its time under the profiler, and the row says which of
              the three it gives. With fewer observations it carries no unprofiled time. A histogram
              observed per token under speculative decoding (inter_token with a spec_accept_length gauge)
              is taken times the tokens a step accepts, and by its median where the window has one, since
              a token's mean is raised by stalls and by steps of another kind; both windows are read so,
              each with its own accept length, and not load-matched. A stratum no
              histogram times is anchored by --anchor: the reduction and window.json of a capture of host
              activity alone (the anchor capture), taken on the same load; where the framework takes the
              profiler's activities at launch, in a second launch of the same recipe. Such a capture holds
              strata, steps and sizes and no kernel, and is held to its own proof first: a row per capture
              compares the histogram that times the loop in its window with the unprofiled windows at its
              load, ok within 10%: only then did it leave the server as unprofiled. A stratum's unprofiled
              step is then the shortest span of its size class in the capture, or in the trace when that is
              shorter (a profiler does not shorten a step, and a capture's step can hold a longer prompt of
              its class); the row gives the steps and shortest spans of both, so how well the two captures
              agree on a size class is read there. A step is timed without its stalls: the uninterrupted
              stretches under one torch op or span that outlast a whole step of the loop (the unprofiled step
              of the stratum the trace holds most often), in the trace and in the capture alike. One more row
              lists those stretches of the capture: what the unprofiled server stalls on. A stratum the
              capture does not hold stays unanchored, and its row says so
agreement     GPU busy share per device: the counters of the --profiled window against the kernel union of the
              traces of the first --reduction, which must be that window's. With --manifest (describe_server.py)
              each trace is read beside the counter of the device its process holds its memory on, whatever
              else the host's other devices run; without it the two are sorted by busy share and paired in that
              order, over the devices of --gpu or those above 1% busy. The counter marks a sampling period
              busy when anything ran in it, so it reads high where kernels are short and spaced: a pair apart
              carries the device's power in the window, which follows the work done
stability     the first trace's top kernels' device time per step of their stratum, against the same stratum
              on the other ranks of its window and in the other windows. Time per step is comparable across
              traces; a share of the wall is not, since it has the load and every other kernel in it
interval      the first trace's kernels' time per call with its 95% bootstrap interval, each in the phase
              that holds most of its time, tested against the same phase and kernel elsewhere, widened by 5%:
              the other ranks of its window, which ran the same steps, and the traces of the other --reduction
              files, which are the hold-out. A kernel outside it, or with an interval wider than a fifth of
              its mean, has no fixed cost per call established: it waits inside itself, or its input varies.
              With several ranks the row adds the fastest rank's share of the kernel's time, call by call
              (floor_ms of reduce_trace.py); under 80% the other ranks waited. The first --reduction is one
              window
coverage      for each histogram of the server that is not a timing (tokens per step, prompt length), how much
              of its distribution over the run the --profiled windows share together, by count of observations
              and by the amount they carry (count times bin bound: time follows tokens, not steps), judged on
              the lower, with the range the windows miss most. Give every profiled window of the run: the first
              --profiled is the one the first --reduction was taken in. The run is everything the server
              counted up to the last window's end, less --run-start, a scrape saved when the measured phase
              began (without it the load generator's warm-up is in the run)
counterfactual  --comparison (compare_runs.py --prediction ... --output): the measured change of the metric
              the experiment's prediction declared, against the prediction made before the candidate ran
              (predict_gain.py --experiment) and the spread of the baseline's runs; fails when the sides did
              not do equal work
reproducer    --reproducer (reproduce_kernel.py --output): a kernel's time per call run alone on its captured
              case where the server runs, against its in-situ mean per call in the first trace. The standalone
              run times the case twice, by the clock with nothing attached and under the profiler that made the
              trace. A pass requires the target symbol in the standalone profile and a clock time within 20%
              of the in-situ mean. A match only under the profiler earns warn. A missing target symbol earns
              fail, and a phase absent from this reduction earns not run.

--output writes the rows as a JSON list of {check, subject, value, verdict}, with `next` on every row that
warned, failed or did not run. Rows that diagnose.py reads carry
their numbers as further keys: anchor rows matched by count phase, histogram, steps, kernel_ms_per_step and
profiled_ms; anchor rows matched by period phase, histogram, period_ms, profiled_ms, unprofiled_ms, stretch,
unmatched_ms and load {gauge, matched_share, levels: level -> [profiled intervals, unprofiled ms, unprofiled
intervals]} (load is null when the anchor is not load-matched); anchor rows from a capture the same keys with
histogram null, and capture (its traces), steps, capture_steps, capture_stretch, period_ms and profiled_ms the
mean span of the trace's steps, unmatched_ms the capture's own shortest span; the capture's proof row capture and
capture_stretch; the stall row stalls (host, category, phase, ms, at_ms, capture), longer_than_ms and capture_s;
interval rows symbol, phase, floor_share, other_ranks and other_windows, each [inside, compared].
"""

import argparse
import collections
import json
import re
import statistics
import sys
from pathlib import Path


def _parts(trace):
    return {
        (part["phase"], kernel["symbol"]): (kernel, part)
        for kernel in trace["kernels"]
        for part in kernel["phases"]
    }


class Evidence:
    NEXT = {
        "closure": "sample the launching process while the GPU idles (py-spy record --pid NSPID --duration 10 "
        "--format raw, then reduce_stacks.py), one process per run: over an engine and all its ranks "
        "at once (--subprocesses) the sampler falls behind and holds the server up. Where the image has "
        "no sampler, from a container that has one, started in the server's process namespace with the "
        "ptrace capability. Kernel time outside a named span needs the framework's step span",
        "timestamps": "the kernel times of this trace are upper bounds: rank by diagnose.py's work, and time a top "
        "kernel alone on its case (reproduce_kernel.py) before trusting its in-situ cost",
        "distortion": "state kernel work against the anchor's unprofiled step (diagnose.py --checks), never "
        "against this window. Where a second device is free, the surest unprofiled window is a "
        "second server on the same replay observed over the same seconds: give it as "
        "--unprofiled. A lighter capture costs less and holds less: host activity alone "
        "(--profile-arg 'activities=[\"CPU\"]' where the route takes it) keeps the strata, steps "
        "and sizes and loses kernels and launches; a shorter window shortens the export's stall "
        "in proportion",
        "anchor": "give --unprofiled and --profiled windows taken side by side; for a stratum no histogram times, "
        "capture host activity alone on the same load (observe_window.py --profile --profile-arg "
        "'activities=[\"CPU\"]' where the route takes it; a second launch of the recipe with the "
        "profiler's activities set to CPU where they are taken at launch), long enough to hold steps "
        "of its size class, and pass its reduction and window.json as --anchor. A capture that "
        "warns did not leave the server as unprofiled: its step times are upper bounds. Until then "
        "the stratum's kernels are judged by the ranks alone and its shares are of the profiled window",
        "agreement": "pass --manifest so that each trace is read beside its own device, and reduce every rank of "
        "the window. A pair still apart with short, spaced kernels is the counter's sampling: read "
        "the device's power beside it, or its busy share from the trace alone",
        "stability": "read diagnose.py's verdict for the kernels named: a waiting kernel differs by design. For a "
        "working kernel compare the strata's sizes (phases[].sizes, the step span's detail): another "
        "batch or context is another regime, to be captured with --when and stated apart",
        "interval": "capture a second window that holds the phase (observe_window.py --when); a kernel outside "
        "its interval or with a wide one has no fixed cost per call: take diagnose.py's verdict, or "
        "time it alone on each of its cases (reproduce_kernel.py)",
        "coverage": "capture the range the row names (observe_window.py --when 'SERIES>=VALUE'), or what "
        "combine_windows.py lists under capture_next; else state the hotspot for the covered range",
        "counterfactual": "predict_gain.py --experiment IDS --metric NAME before the change; then unprofiled runs "
        "of both sides and compare_runs.py --prediction prediction.json --output comparison.json; "
        "pass that as --comparison. When the sides differ in work, rerun on the same replay. A "
        "change short of its prediction: look for the cause in the candidate's own records (its "
        "manifest, its run.json), it may still be there. One beyond it: the change moved more than "
        "the part, or the load (the requests in flight on both sides): profile the candidate",
        "reproducer": "reproduce_kernel.py --reduction R --kernel NAME --exec 'docker exec SERVER' --output "
        "standalone.json on an idle device, then --reproducer standalone.json. A "
        "standalone time far from the in-situ one means the case is not the server's (cache state, "
        "inputs, a wait inside the call): compare profiled_us with the trace first",
    }

    def __init__(self, reductions, unprofiled, profiled, gpus, run_start=None, manifest=None, anchors=()):
        self.windows = [json.loads(path.read_text())["traces"] for path in reductions]
        self.captures = [
            (json.loads(reduction.read_text())["traces"][0], json.loads(window.read_text()))
            for reduction, window in anchors
        ]
        self.traces = [trace for window in self.windows for trace in window]
        self.unprofileds = [json.loads(path.read_text()) for path in unprofiled]
        self.unprofiled = self.unprofileds[0] if unprofiled else None
        self.profiled = json.loads(profiled[0].read_text()) if profiled else None
        self.gpus = gpus
        self.placed = {
            process["nspid"]: max(held, key=held.get)
            for process in (json.loads(manifest.read_text()) if manifest else {})
            .get("server", {})
            .get("processes", [])
            for held in [process.get("gpu_vram_mib") or {}]
            if held
        }
        self.scrapes = (
            [
                (path.with_name("metrics-first.prom"), path.with_name("metrics-last.prom"))
                for path in profiled
            ],
            run_start,
        )

    def closure(self):
        rows = []
        for trace in self.traces:
            if not trace["integrity"].get("device_events", 1):
                rows.append(
                    (
                        "closure",
                        trace["trace"],
                        "a capture of host activity alone: its strata, steps and "
                        "sizes are read, it has no kernel time to close on",
                        "info",
                    )
                )
                continue
            loose = sum(p["gpu_ms"] for p in trace["phases"] if p["phase"].startswith("("))
            loose += sum(h["ms"] for h in trace["host_during_gpu_idle"] if h["host"].startswith("("))
            share = loose / trace["wall_ms"]
            covered = sum(k["share_busy"] for k in trace["kernels"])
            value = f"unexplained {share:.1%} of trace wall; kernel table covers {covered:.1%} of summed device-event time"
            rows.append(("closure", trace["trace"], value, "ok" if share <= 0.05 else "warn"))
        return rows

    def timestamps(self):
        rows = []
        for trace in self.traces:
            check = trace["integrity"]
            if not check.get("device_events", 1):
                continue
            bad = check["overlap_share_of_raw"] > 0.05 or check["launch_recorded_share"] < 0.95
            value = (
                f"same-stream overlap {check['overlap_share_of_raw']:.1%} of raw kernel time, launch recorded "
                f"{check['launch_recorded_share']:.1%}, graph replay {check['graph_replay_share']:.1%}"
            )
            rows.append(("timestamps", trace["trace"], value, "warn" if bad else "ok"))
        return rows

    def distortion(self, ok=0.10, warn=0.30, floor=100):
        if not (self.unprofiled and self.profiled):
            return [("distortion", "", "needs --unprofiled and --profiled", "not run")]
        off, on = self.unprofiled, self.profiled
        rows = []
        for name, before in off["histograms"].items():
            after = on["histograms"].get(name)
            timing = re.search(r"second|time|latency|duration", name)
            if timing and after and min(before["count"], after["count"]) >= floor and before["mean"] > 0:
                change = after["mean"] / before["mean"] - 1
                verdict = "ok" if abs(change) <= ok else "warn" if abs(change) <= warn else "fail"
                value = f"mean {after['mean']} profiled vs {before['mean']} unprofiled: {change:+.1%}"
                rows.append(("distortion", name, value, verdict))
        rate = f"{on['throughput']['per_s']}/s profiled vs {off['throughput']['per_s']}/s unprofiled"
        drift = f"half-window drift {on['throughput']['drift']:.0%} and {off['throughput']['drift']:.0%}"
        if not rows and off["throughput"]["per_s"] > 0:
            change = 1 - on["throughput"]["per_s"] / off["throughput"]["per_s"]
            steady = max(on["throughput"]["drift"], off["throughput"]["drift"]) <= 0.15
            rows.append(
                (
                    "distortion",
                    off["throughput"]["counter"],
                    f"{rate}: {change:+.1%} slower; {drift}",
                    "ok" if abs(change) <= ok and steady else "warn",
                )
            )
        elif rows:
            rows.append(("distortion", "load match", f"{rate}; {drift}", "info"))
        return rows or [("distortion", "", "the unprofiled window did no work", "fail")]

    def anchor(self, tolerance=0.35, floor=30, few=3, own=0.10, slow=5):
        if not (self.unprofiled and self.profiled):
            return [("anchor", "", "needs --unprofiled and --profiled", "not run")]
        off, on = self.unprofiled["histograms"], self.profiled["histograms"]
        timings = [
            name
            for name in off
            if "second" in name
            and name in on
            and off[name]["mean"] > 0
            and min(off[name]["count"], on[name]["count"]) >= floor
        ]
        seen = [
            {
                **(window.get("series") or {"gauges": {}, "histograms": {}}),
                "still": {
                    gauge: row["max"]
                    for gauge, row in window.get("gauges", {}).items()
                    if row["min"] == row["max"]
                },
            }
            for window in (*self.unprofileds, self.profiled, *(window for _, window in self.captures))
        ]
        there, here = seen[: len(self.unprofileds)], seen[len(self.unprofileds)]

        def tokens(window, name):
            accepted = [
                row["mean"]
                for gauge, row in window.get("gauges", {}).items()
                if "spec_accept_length" in gauge
            ]
            return accepted[0] if accepted and accepted[0] > 0 and "inter_token" in name else None

        def reads(window, name):
            row, each = window["histograms"][name], tokens(window, name)
            return 1e3 * (row["mean"] if each is None else (row.get("p50") or row["mean"]) * each)

        def levels(windows, name, gauge):
            held = collections.defaultdict(list)
            for window in windows:
                steps, values = window["histograms"].get(name), window["gauges"].get(gauge)
                if steps and not values and gauge in window.get("still", {}):
                    values = [window["still"][gauge]] * (len(steps["count"]) + 1)
                for before, after, count, mean in zip(
                    values or (),
                    (values or ())[1:],
                    *((steps["count"], steps["mean"]) if steps else ((), ())),
                ):
                    if before == after and count:
                        held[before].append(mean)
            return held

        def at_load(here):
            matched = {}
            for name in timings:
                gauges = [
                    gauge
                    for gauge in {*here["gauges"], *here["still"]}
                    if all(
                        float(value).is_integer()
                        for window in [here, *there]
                        for value in [*window["gauges"].get(gauge, ()), window["still"].get(gauge, 0)]
                    )
                ]
                best = None
                for gauge in gauges:
                    held = {
                        level: means
                        for level, means in levels(there, name, gauge).items()
                        if len(means) >= few
                    }
                    if not held:
                        continue
                    typical = {level: statistics.median(means) for level, means in held.items()}
                    centre = statistics.median(mean for means in held.values() for mean in means)
                    between = sum(len(held[level]) * (typical[level] - centre) ** 2 for level in held)
                    if best is None or between > best[0]:
                        best = (between, gauge, typical, held)
                if not best:
                    continue
                own = levels([here], name, best[1])
                ran = {level: len(means) for level, means in own.items()}
                shared = {level: seconds for level, seconds in ran.items() if level in best[2]}
                share = sum(shared.values()) / max(sum(ran.values()), 1)
                if share >= 0.5:
                    matched[name] = {
                        "ms": 1e3
                        * sum(seconds * best[2][level] for level, seconds in shared.items())
                        / sum(shared.values()),
                        "gauge": best[1],
                        "matched_share": round(share, 3),
                        "own_ms": 1e3
                        * sum(seconds * statistics.median(own[level]) for level, seconds in shared.items())
                        / sum(shared.values()),
                        "levels": {
                            str(int(level)): [seconds, round(1e3 * best[2][level], 3), len(best[3][level])]
                            for level, seconds in sorted(shared.items())
                        },
                    }
            return matched

        matched = at_load(here)

        begin = self.profiled.get("started_at_unix") or 0.0
        beside = [
            window
            for window in self.unprofileds
            if window.get("url") != self.profiled.get("url")
            and begin
            and window.get("started_at_unix")
            and min(window["started_at_unix"] + window["wall_s"], begin + self.profiled["wall_s"])
            - max(window["started_at_unix"], begin)
            >= 0.5 * self.profiled["wall_s"]
        ]
        rows = []
        for phase in self.windows[0][0]["phases"]:
            period = phase.get("period_ms")
            if not phase["steps"]:
                continue
            name = (
                min(timings, key=lambda name: abs(reads(self.profiled, name) / period - 1))
                if period and timings
                else None
            )
            if not name or abs(reads(self.profiled, name) / period - 1) > tolerance:
                each = phase["gpu_ms"] / phase["steps"]
                close = [
                    (abs(row["mean"] * 1e3 / each - 1), name)
                    for name, row in on.items()
                    if each > 0
                    and "second" in name
                    and row["mean"] > 0
                    and abs(row["count"] - phase["steps"]) <= 0.25 * phase["steps"]
                ]
                if close and min(close)[0] <= own:
                    name = min(close)[1]
                    took = on[name]["mean"] * 1e3
                    says = (
                        f"{phase['steps']} step(s) in the trace hold {each:.3f} ms of kernel time each and {name} "
                        f"reads {took:.3f} ms over {on[name]['count']} observation(s) in the same window, so it "
                        f"times this step, and kernels are {each / took:.0%} of it under the profiler. "
                    )
                    held = [
                        window["histograms"][name]
                        for window in self.unprofileds
                        if window["histograms"].get(name, {}).get("count")
                    ]
                    first = self.unprofiled["histograms"].get(name, {}).get("count", 0) >= slow
                    held = held[:1] if first else held
                    observed = sum(row["count"] for row in held)
                    if observed < slow:
                        rows.append(
                            (
                                "anchor",
                                phase["phase"],
                                says
                                + (
                                    f"The unprofiled windows hold {observed} observation(s) of it, under the {slow} a "
                                    "reading takes, so its unprofiled time is not read from one: what the profiler adds is "
                                    "what it adds to the step's short calls (diagnose.py)"
                                ),
                                "info",
                                {
                                    "phase": phase["phase"],
                                    "histogram": name,
                                    "steps": phase["steps"],
                                    "kernel_ms_per_step": round(each, 3),
                                    "profiled_ms": round(took, 3),
                                },
                            )
                        )
                        continue
                    alone = 1e3 * sum(row["count"] * row["mean"] for row in held) / observed
                    unprofiled = min(max(alone, each), took)
                    rows.append(
                        (
                            "anchor",
                            phase["phase"],
                            says
                            + (
                                f"Unprofiled it reads {alone:.3f} ms over {observed} observation(s) in "
                                + (
                                    "the window beside this one"
                                    if first
                                    else f"{len(held)} unprofiled window(s)"
                                )
                                + ". The steps of this stratum differ in size from window to window, and one of this "
                                "window takes no less than its kernels and no more than it took under the profiler, so "
                                f"unprofiled it takes {unprofiled:.3f} ms, "
                                + (
                                    "that reading"
                                    if unprofiled == alone
                                    else "its kernels' time, the windows without the profiler holding shorter steps"
                                    if unprofiled == each
                                    else "what it took under the profiler, the windows without it holding longer steps"
                                )
                                + (
                                    ": the profiler is not seen to stretch the step"
                                    if unprofiled == took
                                    else f": the profiler stretched the step x{took / unprofiled:.2f}"
                                    + ("" if unprofiled == alone else " at most")
                                )
                            ),
                            "info",
                            {
                                "phase": phase["phase"],
                                "histogram": name,
                                "steps": phase["steps"],
                                "period_ms": period or round(took, 3),
                                "profiled_ms": round(took, 3),
                                "unprofiled_ms": round(unprofiled, 3),
                                "stretch": round(took / unprofiled, 3),
                                "unmatched_ms": round(alone, 3),
                                "load": None,
                                "matched_by": "count",
                                "kernel_ms_per_step": round(each, 3),
                                "unprofiled_observations": observed,
                            },
                        )
                    )
                    continue
            if not period or not timings:
                rate = phase["steps"] * 1e3 / self.windows[0][0]["wall_ms"]
                why = (
                    f"{phase['steps']} step(s) in the trace: no step period, and no histogram of the server "
                    f"times one such step; at {rate:.2f} steps per second a window of {4 / rate:.1f} s holds "
                    "the four a period needs"
                    if not period
                    else f"no timing histogram with {floor}+ samples in both windows"
                )
                rows.append((phase, why))
                continue
            profiled, unmatched = reads(self.profiled, name), reads(self.unprofiled, name)
            accepted = tokens(self.profiled, name), tokens(self.unprofiled, name)
            load = None if beside or accepted[0] is not None else matched.get(name)
            same = [window for window in beside if name in window["histograms"]]
            unprofiled = (
                load["ms"]
                if load
                else unmatched
                if not same
                else sum(window["histograms"][name]["count"] * reads(window, name) for window in same)
                / sum(window["histograms"][name]["count"] for window in same)
            )
            same = [window["histograms"][name] for window in same]
            if abs(profiled / period - 1) > tolerance:
                rows.append(
                    (
                        phase,
                        f"a step every {period} ms in the trace; no timing histogram of the profiled "
                        f"window is within {tolerance:.0%} of that (closest: {name} at {profiled:.3f} ms)",
                    )
                )
                continue
            value = (
                f"a step every {period} ms in the trace and {name} reads {profiled:.3f} ms in the same "
                f"window ({on[name]['count']} samples"
                + (
                    f"; a step accepts {accepted[0]:.2f} tokens (spec_accept_length), so the "
                    + ("median" if on[name].get("p50") else "mean")
                    + f" token's {profiled / accepted[0]:.3f} ms is taken that many times"
                    if accepted[0]
                    else ""
                )
                + "), so it times this step; unprofiled it reads "
                f"{unprofiled:.3f} ms "
                + (
                    f"at the profiled window's load ({load['gauge']} at "
                    + ", ".join(
                        f"{level}: {row[0]} of its intervals, {row[1]} ms over {row[2]} unprofiled ones"
                        for level, row in load["levels"].items()
                    )
                    + f"; {load['matched_share']:.0%} of the profiled intervals matched; {unmatched:.3f} ms "
                    "over the whole unprofiled window)"
                    if load
                    else f"over the same seconds on {len(same)} other server(s) of the replay "
                    f"({sum(row['count'] for row in same)} samples)"
                    if same
                    else f"({off[name]['count']} samples at {accepted[1] or accepted[0]:.2f} tokens a step, not "
                    "load-matched: "
                    "the per-interval series hold a token's mean, which stalls and steps of another kind "
                    "raise, and not its median)"
                    if accepted[0]
                    else f"({off[name]['count']} samples, not load-matched: "
                    + (
                        f"no load level the unprofiled windows held for {few} intervals covers half the "
                        "profiled window's"
                        if name in here["histograms"]
                        and any(name in window["histograms"] for window in there)
                        else "a window has no per-interval series"
                    )
                    + ")"
                )
                + f": the profiler stretched the step x{profiled / unprofiled:.2f}"
            )
            rows.append(
                (
                    "anchor",
                    phase["phase"],
                    value,
                    "info",
                    {
                        "phase": phase["phase"],
                        "histogram": name,
                        "period_ms": period,
                        "profiled_ms": round(profiled, 3),
                        "unprofiled_ms": round(unprofiled, 3),
                        "stretch": round(profiled / unprofiled, 3),
                        "unmatched_ms": round(unmatched, 3),
                        "load": load and {key: load[key] for key in ("gauge", "matched_share", "levels")},
                        **(
                            {
                                "tokens_per_step": [
                                    round(accepted[0], 3),
                                    accepted[1] and round(accepted[1], 3),
                                ]
                            }
                            if accepted[0]
                            else {}
                        ),
                    },
                )
            )
        steps = {phase["phase"]: phase["steps"] for phase in self.windows[0][0]["phases"]}
        timed = [
            row[4] for row in rows if len(row) > 4 and row[4].get("histogram") and "unprofiled_ms" in row[4]
        ]
        loop = max(timed, key=lambda row: steps[row["phase"]], default=None)
        rows = [
            self._captured(*row, loop and loop["unprofiled_ms"]) if len(row) == 2 else row for row in rows
        ]
        stretched, stalls = {}, []
        for (trace, window), series in zip(self.captures, seen[len(self.unprofileds) + 1 :]):
            stalls += [
                {**row, "capture": trace["trace"]}
                for row in trace.get("stretches", ())
                if loop
                and row["ms"] > loop["unprofiled_ms"]
                and row["category"] in ("cpu_op", "user_annotation")
            ]
            name = loop["histogram"] if loop else None
            read = window["histograms"].get(name) or {"count": 0}
            if read["count"] < floor:
                rows.append(
                    (
                        "anchor",
                        f"capture {trace['trace']}",
                        "no histogram of the loop with "
                        f"{floor}+ samples in its window: whether it left the server as unprofiled is not "
                        "measured, and its step times are upper bounds",
                        "warn",
                        {"capture": trace["trace"], "capture_stretch": None},
                    )
                )
                continue
            level = at_load(series).get(name)
            own = series["histograms"].get(name) or {"count": (), "mean": ()}
            spread = [mean for count, mean in zip(own["count"], own["mean"]) if count]
            before, during = (
                (level["ms"], level["own_ms"])
                if level
                else (
                    off[name]["mean"] * 1e3,
                    1e3 * (statistics.median(spread) if len(spread) >= few else read["mean"]),
                )
            )
            stretched[trace["trace"]] = during / before
            rows.append(
                (
                    "anchor",
                    f"capture {trace['trace']}",
                    (
                        f"{name} reads {during:.3f} ms in its window ({read['count']} samples) against {before:.3f} ms "
                        "unprofiled, "
                        + (
                            f"both the median of the intervals at the capture's load ({level['gauge']}, "
                            f"{level['matched_share']:.0%} of its intervals matched)"
                            if level
                            else ("the median of its intervals" if len(spread) >= few else "its mean")
                            + " against the unprofiled window's mean, not load-matched"
                        )
                        + f": x{stretched[trace['trace']]:.2f}, so the capture "
                        + (
                            "left the server as unprofiled"
                            if abs(stretched[trace["trace"]] - 1) <= 0.10
                            else "did not leave the server as unprofiled: the step times it gives are upper bounds"
                        )
                    ),
                    "ok" if abs(stretched[trace["trace"]] - 1) <= 0.10 else "warn",
                    {"capture": trace["trace"], "capture_stretch": round(stretched[trace["trace"]], 3)},
                )
            )
        for row in rows:
            if len(row) > 4 and "capture_steps" in row[4]:
                row[4]["capture_stretch"] = max(
                    (round(stretched[name], 3) for name in row[4]["capture"] if name in stretched),
                    default=None,
                )
        if self.captures and loop:
            seconds = sum(trace["wall_ms"] for trace, _ in self.captures) / 1e3
            rows.append(
                (
                    "anchor",
                    "stalls of the unprofiled server",
                    (
                        f"{len(stalls)} uninterrupted stretch(es) under one torch op or span that outlast a step of the loop "
                        f"({loop['unprofiled_ms']} ms) in {seconds:.0f} s of host activity alone"
                        + "".join(
                            f"; {row['ms']} ms under {row['host'][:50]} in {row['phase']}"
                            for row in stalls[:4]
                        )
                    ),
                    "info",
                    {
                        "stalls": stalls,
                        "longer_than_ms": loop["unprofiled_ms"],
                        "capture_s": round(seconds, 1),
                    },
                )
            )
        return rows or [("anchor", "", "the first trace names no step span", "not run")]

    def _captured(self, phase, why, limit):
        held = [
            (trace, row)
            for trace, _ in self.captures
            for row in trace["phases"]
            if row["phase"] == phase["phase"] and row["steps"]
        ]
        if not held:
            return (
                "anchor",
                phase["phase"],
                f"{why}; "
                + (
                    f"none of the {len(self.captures)} capture(s) of host activity alone holds a step of this size "
                    "class; "
                    if self.captures
                    else ""
                )
                + "its shares stay those of the profiled window",
                "not run",
            )
        if any("fastest_ms" not in row for row in (phase, *(row for _, row in held))):
            sys.exit("verify_hotspot: a reduction has no fastest_ms; rerun reduce_trace.py of this version")
        clear = []
        for trace, row in [(self.windows[0][0], phase), *held]:
            stalled = sum(
                stretch["ms"]
                for stretch in trace.get("stretches", ())
                if limit
                and stretch["ms"] > limit
                and stretch["phase"] == row["phase"]
                and stretch["category"] in ("cpu_op", "user_annotation")
            )
            clear.append(min(row["fastest_ms"], (row["host_ms"] - stalled) / row["steps"]))
        traced, alone = clear[0], min(clear[1:])
        unprofiled, steps = min(alone, traced), sum(row["steps"] for _, row in held)
        names = sorted({trace["trace"] for trace, _ in held})
        value = (
            f"{phase['steps']} step(s) in the trace, the shortest {traced:.3f} ms from its span's start to "
            f"its end with its stalls out, and no histogram times them; {steps} step(s) of this size class "
            f"in {len(names)} capture(s) of host activity alone, the shortest {alone:.3f} ms: unprofiled the "
            f"step takes {unprofiled:.3f} ms, and under the profiler x{traced / unprofiled:.2f} of that"
            + (
                ""
                if alone <= traced
                else "; the capture's steps outlast the trace's (longer prompts of the "
                "class, or host time under the limit of a stall), so the trace's own shortest step bounds "
                "the unprofiled one"
            )
        )
        mean = phase["host_ms"] / phase["steps"]
        return (
            "anchor",
            phase["phase"],
            value,
            "info",
            {
                "phase": phase["phase"],
                "histogram": None,
                "capture": names,
                "steps": phase["steps"],
                "capture_steps": steps,
                "period_ms": round(mean, 3),
                "profiled_ms": round(mean, 3),
                "unprofiled_ms": round(unprofiled, 3),
                "stretch": round(traced / unprofiled, 3),
                "unmatched_ms": round(alone, 3),
                "load": None,
            },
        )

    def agreement(self, limit=0.10):
        window = self.profiled
        if not window or not window["gpu_busy_pct"]:
            return [("agreement", "", "needs --profiled with a GPU busy counter", "not run")]
        seen = [trace for trace in self.windows[0] if trace["busy_share"] is not None]
        if not seen:
            return [("agreement", "", "the first reduction holds no device events", "not run")]
        own = [
            (window["gpu_busy_pct"][gpu] / 100, gpu, trace["busy_share"], trace["trace"])
            for trace in seen
            for gpu in [self.placed.get(trace.get("pid"))]
            if gpu in window["gpu_busy_pct"]
        ]
        power = {
            gpu: row["power_w"]["mean"] for gpu, row in (window.get("gpus") or {}).items() if "power_w" in row
        }
        if own:
            apart = [row for row in own if abs(row[0] - row[2]) > limit]
            others = sorted(power.values()) if len(power) > len(own) else None
            rows = [
                (
                    "agreement",
                    f"{len(own)} rank(s), each beside its own device, {window['gpu_busy_source']}",
                    f"counter {min(row[0] for row in own):.1%} to {max(row[0] for row in own):.1%} vs trace kernel "
                    f"union {min(row[2] for row in own):.1%} to {max(row[2] for row in own):.1%}; "
                    f"{len(own) - len(apart)} within {limit:.0%}",
                    "warn" if apart else "ok",
                )
            ]
            return rows + [
                (
                    "agreement",
                    gpu,
                    f"counter {counter:.1%} vs kernel union {union:.1%} of {name}"
                    + (
                        f"; the device drew {power[gpu]:.0f} W in the window"
                        + (f" (the host's devices {others[0]:.0f} to {others[-1]:.0f} W)" if others else "")
                        if gpu in power
                        else ""
                    ),
                    "warn",
                )
                for counter, gpu, union, name in apart[:8]
            ]
        busy = sorted(
            (pct / 100, gpu)
            for gpu, pct in window["gpu_busy_pct"].items()
            if (gpu in self.gpus if self.gpus else pct > 1.0)
        )
        traces = sorted((trace["busy_share"], trace["trace"]) for trace in seen)
        if not busy:
            return [("agreement", "", "no GPU selected or busy in the window", "not run")]
        if len(busy) != len(traces):
            counter, union = (statistics.mean(share for share, _ in rows) for rows in (busy, traces))
            return [
                (
                    "agreement",
                    f"{len(busy)} GPU(s) and {len(traces)} trace(s), {window['gpu_busy_source']}",
                    f"mean counter {counter:.1%} vs mean trace kernel union {union:.1%}; reduce every rank of the "
                    "window and pass --manifest, or name the serving GPUs with --gpu, to compare device by device",
                    "ok" if abs(counter - union) <= limit else "warn",
                )
            ]
        apart = [pair for pair in zip(busy, traces) if abs(pair[0][0] - pair[1][0]) > limit]
        widest = max(abs(counter - union) for (counter, _), (union, _) in zip(busy, traces))
        rows = [
            (
                "agreement",
                f"{len(busy)} device(s) in order of busy share, {window['gpu_busy_source']}",
                f"counter {busy[0][0]:.1%} to {busy[-1][0]:.1%} vs trace kernel union {traces[0][0]:.1%} to "
                f"{traces[-1][0]:.1%}; {len(busy) - len(apart)} within {limit:.0%} of each other, the widest "
                f"pair {widest:.1%} apart",
                "warn" if apart else "ok",
            )
        ]
        return rows + [
            ("agreement", gpu, f"counter {counter:.1%} vs kernel union {union:.1%} of {name}", "warn")
            for (counter, gpu), (union, name) in apart[:4]
        ]

    def stability(self, top=5, limit=0.10):
        if len(self.traces) < 2:
            return [("stability", "", "needs a second trace: another rank or another window", "not run")]
        first, rows = self.traces[0], []
        reference = []
        for kernel in first["kernels"]:
            steps = {phase["phase"]: phase["steps"] for phase in first["phases"] if phase["steps"]}
            part = next((part for part in kernel["phases"] if part["phase"] in steps), None)
            if part and len(reference) < top:
                reference.append(
                    (
                        (part["phase"], kernel["symbol"]),
                        kernel["kernel"][:40],
                        part["gpu_ms"] / steps[part["phase"]],
                    )
                )
        if not reference:
            return [("stability", "", "the first trace's top kernels ran in no step span", "not run")]
        for group, traces in (
            ("other ranks of the window", self.windows[0][1:]),
            ("other windows", [trace for window in self.windows[1:] for trace in window]),
        ):
            apart, compared = [], 0
            for trace in traces:
                steps, parts = {p["phase"]: p["steps"] for p in trace["phases"] if p["steps"]}, _parts(trace)
                for key, name, here in reference:
                    if key in parts and key[0] in steps:
                        compared += 1
                        there = parts[key][1]["gpu_ms"] / steps[key[0]]
                        if abs(there / here - 1) > limit:
                            apart.append((abs(there / here - 1), name, there, here, key[0], trace["trace"]))
            if not compared:
                rows.append(
                    (
                        "stability",
                        group,
                        "no trace holds the top kernels' strata" if traces else "none given",
                        "not run",
                    )
                )
                continue
            value = (
                f"device time per step of the top {len(reference)} kernels in their stratum: "
                f"{compared - len(apart)} of {compared} comparisons within {limit:.0%}"
            )
            if apart:
                _, name, there, here, phase, trace = max(apart)
                value += (
                    f"; the widest: {name} {there:.3f} ms per step of {phase} on {trace} vs {here:.3f} on "
                    f"{first['trace']}; apart on {len({row[5] for row in apart})} of {len(traces)} traces, "
                    f"kernels {', '.join(sorted({row[1] for row in apart}))}"
                )
            rows.append(("stability", group, value, "warn" if apart else "ok"))
        return rows

    def interval(self, margin=0.05, wide=0.20, work=0.80):
        rows = []
        for kernel in self.windows[0][0]["kernels"]:
            part = next((part for part in kernel["phases"] if part.get("mean_us_ci95")), None)
            if not part:
                rows.append(
                    (
                        "interval",
                        kernel["kernel"][:50],
                        f"no interval in {kernel['phases'][0]['phase']}: "
                        "the kernel ran in fewer than 5 time blocks",
                        "not run",
                    )
                )
                continue
            (low, high), key = part["mean_us_ci95"], (part["phase"], kernel["symbol"])
            groups = [
                [_parts(trace)[key][1]["mean_us"] for trace in traces if key in _parts(trace)]
                for traces in (self.windows[0][1:], [t for window in self.windows[1:] for t in window])
            ]
            inside = [
                sum(low * (1 - margin) <= value <= high * (1 + margin) for value in group) for group in groups
            ]
            width = (high - low) / part["mean_us"]
            floor = None if part.get("floor_ms") is None else part["floor_ms"] / max(part["gpu_ms"], 1e-9)
            value = (
                f"{part['mean_us']} us per call in {part['phase']}, 95% interval [{low}, {high}] "
                f"({width:.0%} of the mean); inside it: {inside[0]} of {len(groups[0])} other ranks, "
                f"{inside[1]} of {len(groups[1])} traces of other windows"
            )
            if floor is not None:
                value += f"; call by call the fastest rank takes {floor:.0%} of its time here"
            if floor is not None and floor < work:
                verdict, value = "warn", f"{value}: the rest is waiting for the other ranks"
            elif inside[floor is not None :] != [len(group) for group in groups][floor is not None :]:
                elsewhere = [v for group in groups for v in group]
                verdict, value = (
                    "warn",
                    (
                        f"{value}; {min(elsewhere)} to {max(elsewhere)} us elsewhere: no fixed "
                        "cost per call, so it waits or its input differs"
                    ),
                )
            elif width > wide:
                verdict, value = "warn", f"{value}; too wide to tell a fixed cost from a varying one"
            elif not groups[1]:
                verdict, value = "not run", f"{value}; no other window holds this phase, so nothing held out"
            else:
                verdict = "ok"
            rows.append(
                (
                    "interval",
                    kernel["kernel"][:50],
                    value,
                    verdict,
                    {
                        "symbol": kernel["symbol"],
                        "phase": part["phase"],
                        "floor_share": floor and round(floor, 4),
                        "other_ranks": [inside[0], len(groups[0])],
                        "other_windows": [inside[1], len(groups[1])],
                    },
                )
            )
        return rows

    def coverage(self, floor=30, limit=0.7):
        pairs, start = self.scrapes
        if not pairs or not all(path.is_file() for pair in pairs for path in pair):
            return [
                (
                    "coverage",
                    "",
                    "needs --profiled beside its metrics-first.prom and metrics-last.prom",
                    "not run",
                )
            ]
        tables = []
        for path in [path for pair in pairs for path in pair] + [start]:
            table = collections.defaultdict(collections.Counter)
            for line in path.read_text().splitlines() if path else []:
                match = re.match(r"(\S+?)_(bucket|sum)(?:\{(.*)\})? (\S+)$", line)
                if match and not re.search(r"second|time|latency|duration", match[1]):
                    bound = re.search(r'(?:^|,)le="([^"]+)"', match[3] or "")
                    labels = re.sub(r'(?:^|,)le="[^"]+"', "", match[3] or "").strip(",")
                    if bound or match[2] == "sum":
                        table[f"{match[1]}{{{labels}}}"][float(bound[1]) if bound else "sum"] += float(
                            match[4]
                        )
            tables.append(table)
        last, first = (
            collections.defaultdict(collections.Counter),
            collections.defaultdict(collections.Counter),
        )
        for before, after in zip(tables[0:-1:2], tables[1:-1:2]):
            for series, counts in after.items():
                for bound, value in counts.items():
                    last[series][bound] = max(last[series][bound], value)
                    first[series][bound] += value - before.get(series, {}).get(bound, 0.0)
        first = {
            series: {bound: last[series][bound] - seen for bound, seen in counts.items()}
            for series, counts in first.items()
        }
        start = tables[-1]
        rows, thin = [], []
        for series, counts in last.items():
            bounds = sorted(bound for bound in counts if bound != "sum")
            if len(bounds) < 2:
                continue
            family = series.partition("{")[0]
            subject = (
                series.replace("{}", "") if sum(key.startswith(family + "{") for key in last) > 1 else family
            )
            shared = []
            for base in (first, start):
                bins = [counts[b] - base.get(series, {}).get(b, 0.0) for b in bounds]
                steps = [after - before for before, after in zip([0.0, *bins], bins)]
                total = counts["sum"] - base.get(series, {}).get("sum", 0.0)
                amount = [count * bound for count, bound in zip(steps[:-1], bounds)]
                shared.append((bins[-1], steps, [*amount, max(total - sum(amount), steps[-1] * bounds[-2])]))
            if shared[0][0] < floor:
                thin.append(subject)
                continue
            by = []
            for index in (1, 2):
                mass = [[value / max(sum(part[index]), 1e-9) for value in part[index]] for part in shared]
                gap, where = max((run - window, i) for i, (window, run) in enumerate(zip(*mass)))
                by.append(
                    (
                        sum(map(min, *mass)),
                        f"({bounds[where - 1] if where else '-inf'}, {bounds[where]}]",
                        mass[1][where],
                        mass[0][where],
                    )
                )
            value = (
                f"{len(pairs)} window(s) share {by[0][0]:.0%} of the run's observations and {by[1][0]:.0%} of "
                f"their amount; by amount the run has {by[1][2]:.0%} in {by[1][1]}, the windows {by[1][3]:.0%}"
            )
            worst = min(by[0][0], by[1][0])
            rows.append((worst, ("coverage", subject, value, "ok" if worst >= limit else "warn")))
        scope = "since --run-start" if self.scrapes[1] else "since the server started, warm-up included"
        rows = [row for _, row in sorted(rows)[:6]] + [
            ("coverage", "run", f"up to the last window's end, {scope}", "info")
        ]
        if thin:
            rows.append(
                (
                    "coverage",
                    "skipped",
                    f"{len(thin)} histograms with under {floor} observations in the "
                    f"window, {', '.join(sorted(thin)[:4])} among them",
                    "info",
                )
            )
        return (
            rows
            if len(rows) > 1 + bool(thin)
            else [
                (
                    "coverage",
                    "",
                    f"no non-timing histogram with {floor}+ observations in the window; take a longer or "
                    "busier one",
                    "not run",
                )
            ]
        )

    def counterfactual(self, comparison):
        if not comparison:
            return [
                (
                    "counterfactual",
                    "",
                    "needs --comparison: compare_runs.py --prediction ... --output",
                    "not run",
                )
            ]
        found = json.loads(comparison.read_text())
        trial, gate = found.get("experiment"), found["work"]
        if not trial:
            return [
                (
                    "counterfactual",
                    "",
                    f"{comparison} holds no prediction: make one with predict_gain.py "
                    "--experiment before the candidate runs and pass it to compare_runs.py",
                    "not run",
                )
            ]
        spread = "unknown (one baseline run)" if trial["spread"] is None else f"{trial['spread']:.1%}"
        value = (
            f"measured x{trial['measured']:.3f} over {len(found['baseline'])} baseline and "
            f"{len(found['candidate'])} candidate run(s), baseline spread {spread}; predicted before the change "
            f"for {'+'.join(trial['findings'])}: bound x{trial['bound'][1]:.3f} [{trial['bound'][0]:.3f}, "
            f"{trial['bound'][2]:.3f}]"
            + (
                f", expected x{trial['expected'][1]:.3f} [{trial['expected'][0]:.3f}, "
                f"{trial['expected'][2]:.3f}]"
                if trial["expected"]
                else ""
            )
            + f": {trial['verdict']}"
            + ("" if trial["realized"] is None else f", {trial['realized']:.0%} of the bound's gain")
            + f"; equal work {gate['verdict']}"
            + (f" ({'; '.join(gate['reasons'])})" if gate["reasons"] else "")
        )
        verdict = (
            "fail"
            if gate["verdict"] == "fail" or trial["verdict"] in ("beyond the bound", "regressed")
            else "ok"
            if trial["verdict"] in ("held", "within the bound") and gate["verdict"] == "pass"
            else "warn"
        )
        return [("counterfactual", trial["metric"], value, verdict)]

    def reproducer(self, documents, limit=0.20):
        rows = []
        for path in documents:
            alone = json.loads(path.read_text())
            matches = [k for k in self.traces[0]["kernels"] if k["symbol"] == alone["symbol"]]
            if len(matches) != 1:
                sys.exit(
                    f"verify_hotspot: --reproducer {path} is of {alone['symbol']!r}, which is "
                    f"{len(matches)} kernels of {self.traces[0]['trace']}; it must be one of this reduction"
                )
            phase = alone["phase"]
            part = next((p for p in matches[0]["phases"] if p["phase"] == phase), None)
            if part is None:
                rows.append(
                    (
                        "reproducer",
                        matches[0]["kernel"][:60],
                        f"this reduction has no {phase} case for {alone['symbol']}",
                        "not run",
                    )
                )
                continue
            ratio = alone["standalone_us"] / part["mean_us"]
            traced = alone.get("profiled_us")
            same = traced is not None and abs(traced / part["mean_us"] - 1) <= limit
            verdict = "ok" if traced is not None and abs(ratio - 1) <= limit else "warn" if same else "fail"
            value = (
                f"standalone {alone['standalone_us']} us per call by the clock on {alone['op']} "
                f"{alone['shapes']} vs in-situ {part['mean_us']} us per call in {part['phase']}: x{ratio:.2f}"
                + (
                    f"; under the profiler the same call's kernel reads {traced} us standalone, "
                    f"{traced - alone['standalone_us']:+.2f} us per call"
                    if traced is not None
                    else "; no matching kernel was recorded in the standalone profile"
                )
                + (
                    "; the case is the server's and the trace overstates this kernel by what the profiler adds"
                    if verdict == "warn"
                    else ""
                )
            )
            rows.append(
                (
                    "reproducer",
                    matches[0]["kernel"][:60],
                    value,
                    verdict,
                    {
                        "symbol": alone["symbol"],
                        "phase": part["phase"],
                        "standalone_us": alone["standalone_us"],
                        "profiled_us": traced,
                        "in_situ_us": part["mean_us"],
                    },
                )
            )
        return rows or [("reproducer", "", "needs --reproducer: reproduce_kernel.py --output", "not run")]


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reduction", action="append", type=Path, required=True)
    parser.add_argument(
        "--unprofiled",
        action="append",
        type=Path,
        default=[],
        help="observe_window.py output without --profile; repeat to match the load on more windows",
    )
    parser.add_argument(
        "--profiled",
        action="append",
        type=Path,
        default=[],
        help="observe_window.py output with --profile; repeat for every profiled window of the run",
    )
    parser.add_argument(
        "--anchor",
        action="append",
        nargs=2,
        type=Path,
        default=[],
        metavar=("REDUCTION", "WINDOW_JSON"),
        help="a capture of host activity alone on the same load: reduce_trace.py --output of its "
        "traces, ranks in the order of the first --reduction, and its window.json; repeat",
    )
    parser.add_argument(
        "--manifest", type=Path, help="describe_server.py --output: reads each trace beside its device"
    )
    parser.add_argument(
        "--gpu", action="append", default=[], help="a GPU id of the window that serves; repeat"
    )
    parser.add_argument(
        "--run-start", type=Path, help="a /metrics scrape saved when the measured phase began"
    )
    parser.add_argument(
        "--comparison", type=Path, help="compare_runs.py --prediction ... --output of the experiment"
    )
    parser.add_argument(
        "--reproducer",
        action="append",
        type=Path,
        default=[],
        metavar="STANDALONE_JSON",
        help="reproduce_kernel.py --output of a kernel of the first reduction; repeat",
    )
    parser.add_argument("--output", type=Path, help="write the checks here as JSON")
    args = parser.parse_args()
    for path in [
        *args.reduction,
        *args.unprofiled,
        *args.profiled,
        args.run_start,
        args.manifest,
        args.comparison,
        *args.reproducer,
        *(path for pair in args.anchor for path in pair),
    ]:
        if path and not path.is_file():
            parser.error(f"file not found: {path}")
    evidence = Evidence(
        args.reduction, args.unprofiled, args.profiled, args.gpu, args.run_start, args.manifest, args.anchor
    )
    rows = [
        *evidence.closure(),
        *evidence.timestamps(),
        *evidence.distortion(),
        *evidence.anchor(),
        *evidence.agreement(),
        *evidence.stability(),
        *evidence.interval(),
        *evidence.coverage(),
        *evidence.counterfactual(args.comparison),
        *evidence.reproducer(args.reproducer),
    ]
    owed = [
        check
        for check in Evidence.NEXT
        if any(row[0] == check and row[3] in ("warn", "fail", "not run") for row in rows)
    ]
    if args.output:
        args.output.write_text(
            json.dumps(
                [
                    {
                        **dict(zip(("check", "subject", "value", "verdict"), row)),
                        **(row[4] if len(row) > 4 else {}),
                        **({"next": Evidence.NEXT[row[0]]} if row[3] in ("warn", "fail", "not run") else {}),
                    }
                    for row in rows
                ],
                indent=1,
            )
            + "\n"
        )
    for check, subject, value, verdict in (row[:4] for row in rows):
        print(f"{verdict.upper():8} {check:15} {subject}{': ' if subject else ''}{value}")
    for check in owed:
        print(f"NEXT     {check:15} {Evidence.NEXT[check]}")


if __name__ == "__main__":
    main()
