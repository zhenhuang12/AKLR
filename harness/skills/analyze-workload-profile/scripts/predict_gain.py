USAGE = """The predicted gain of a profile's findings in AgentX's metrics.

Usage: predict_gain.py --run run.json --findings findings.json [--findings other-window.json ...]
           [--hotspot hotspot.json] [--output prediction.json]
           [--experiment ID[,ID...] --metric NAME [--speedup S --evidence PATH | --evidence BEFORE AFTER]]
       predict_gain.py --run run.json [--experiment compile-bound-run --metric NAME] [--output prediction.json]

Reads the run as its client saw it (read_run.py, with every profiled window as --window), the findings of every
profiled window (diagnose.py with the checks: the first file names the findings, the others are matched to it by
class and kernel or host activity) and, for the steps no histogram times, the run-wide hotspot
(combine_windows.py). Says what each finding is worth in the metrics InferenceX reports for the run.

baseline   AgentX's metrics of the run: `outside_profiling` of run.json when the run was profiled, else what
           InferenceX computed. Every prediction is one of these numbers changed.
link       how a share of a step reaches a request. The anchored step (strata of the findings: the server
           histogram that times it, and its unprofiled time over the windows) is tied to the client by count:
           the histogram's observations over the run against the chunks the client received after each first
           one (`gaps`), so one gap holds one such step. generation_share is how much of the time between
           first and last token those steps explain; the rest is steps of other requests and waits. A first
           token waits for what is left of one such step: half of one at the near end, one, and two at the far
           end. Without the count (an interrupted run, no gaps in the records) one step per gap is assumed and
           the document says so.
           queueing: the part of the run's time to first token that requests spent behind an earlier one
           still waiting for its own first token (read_run.py's queued_ms): that request's prefill, not a
           step of theirs. Which requests meet depends on when each is sent, which changes with the server's
           speed and between two runs of one server, so this part of latency.ttft is kept as the run had it
           and is not predicted. latency.ttft_own, which is not an AgentX metric, is the time to first token
           without it: the part a change to the server moves, and the one two runs of a server agree on.
           first_token: the steps a histogram times by count (`steps_timed` of the findings: prefill, where
           the server times it per request): its observations and mean over the run against the client's
           first tokens, share_of_ttft, the part of the first tokens' time those steps are, and `explained`,
           the kernels' part of such a step in the profiled windows. A kernel finding then holds
           share_of_first_token: its part of those steps' kernel work, times the two. Null where no histogram
           times such steps: the first token then carries them as the far end of its interval only.
load       the regime, and `rates`, how throughput and qps are predicted. The AgentX replay is a closed loop
           with think time over a corpus it walks: a session's next turn is sent its trace's think time after
           the previous response returned, and a lane whose session tree has drained begins the corpus's next
           one. A faster server is therefore sent requests the baseline never reached, with other sizes, and
           what a run reports is what its lanes sent within the fixed duration.
           `replayed`  the run was read with the corpus (read_run.py --corpus): the lanes are replayed request
                       by request at the requests' new times (Prediction.reach), with the client's own rules:
                       it cuts time with nothing in flight to its cap, pulling every waiting request up, and
                       drops what is still unanswered when the grace period ends. `replayed.at_its_own_times`
                       is that replay with nothing removed, which must give back the run's own requests and
                       tokens; a finding's `reach_of_bound` is what the lanes send at its near, middle and far
                       end. Each rate is the baseline's times sent over seconds, then against now.
           `law`       a client that sends the same requests again: rates rise by 1 / (1 - busy_share * (1 -
                       b)), b the ratio of the requests' time after to before and busy_share the lanes'
                       share of time with a request in flight: 1 / b when the lanes are always busy.
           null        a corpus is walked and the run was read without it: no rate is predicted (None in
                       every table), and `note` says what the records bound.
findings   per finding of the first file: its share of the anchored step as [low, middle, high] with the basis
           of the interval (the windows that hold it; the ranks, since a step ends with its slowest rank; for
           a kernel, the profiler's cost inside kernel times placed by time or by call), share_elsewhere, the
           most it can hold of the steps no histogram times (its part of their kernel work, from --hotspot),
           and the metrics:
           bound     the cause removed entirely. Each metric is [near, middle, far]: near with the low share
                     and nothing elsewhere, far with the high share, the share elsewhere and two steps before
                     a first token. A limit, not a forecast: nothing says the cause can be removed, and no
                     speedup is assumed. An expectation is one experiment's (--experiment), from a measured
                     speedup of its part.
           what_if   the middle share at speedups of 1.1 to 4: arithmetic to read a target from, not a claim.
           Every request of the run is replayed with the share taken out of its own steps and the metrics are
           computed again by InferenceX's definitions, so a percentile moves by what its requests gain.
           `overlaps` names findings that hold the same time: kernel-fragmented is the kernel findings seen by
           call length. Findings that do not overlap add up; `together` removes all of them.
           A stall is an event of a first use, not a share of a step, and a window holds the ones it happened
           to catch: a compile-bound finding of a window has no bound of its own. What compilations cost is
           read off the run: with `compilations` in run.json (read_run.py --manifest) the row
           `compile-bound-run` removes from every request the time its first token and its generation spent
           inside them. `paid` gives those times and `factor`, what a stall is over the time its stages'
           files span: near 1, the files alone, a lower limit; middle the stalls of the profiled windows'
           compile-bound findings over their files' span, all together; far the same in the window where it
           is most; 1 when no window holds one. The bound is of this
           run: compilations are paid once, so their share falls as a run gets longer. The row needs no
           window: --run alone gives it for a run that was never profiled, the baseline a measured run is.
experiment the prediction of one experiment, for the findings its mechanism addresses together (they must not
           overlap), and `predicted`, the block compare_runs.py scores for --metric (a name as in
           `baseline`, such as latency.itl.mean): `ratio` is candidate over baseline, bound and expected, each
           [near, middle, far]. An expectation needs a measured speedup of the part: --speedup with
           --evidence naming where it was measured; or --evidence with two reproduce_kernel.py documents of
           the one finding's kernel on one case, as the server runs it and as it would run (another kernel,
           or the same one after a change). The first must be the server's: the kernel of the finding, a case
           that launched it, within 20% of its time in the server. `speedup` is then [low, middle, high]: the
           two medians, and each document's least reading against the other's most. `evidence.covers` is the
           measured case's part of the kernel's time in the window: the near end and the middle move that
           case alone, the far end every call of the kernel.
"""

import argparse
import collections
import heapq
import json
import statistics
import sys
from pathlib import Path

STATS = ("mean", "p50", "p75", "p90", "p95")
SPEEDUPS = (1.1, 1.25, 1.5, 2.0, 4.0)
REACH = {
    "off-server": "the client's time: no change to the server returns it",
    "host-bound": "reachable when the host work leaves the step's path; moved to another thread it returns only "
    "while cores are free",
    "launch-bound": "reachable where one replayed graph or a fused path replaces the launches",
    "transfer-sync": "reachable for a wait under an idle device; a copy that must happen keeps its device time",
    "kernel-heavy": "never reached: the kernel's work stays and only its speed changes; read what_if, and a "
    "speedup needs a standalone measurement",
    "kernel-wait": "its own work stays; the wait goes only as far as the slowest rank gets faster",
    "kernel-fragmented": "loose: fusing removes what launching and timing a short call costs, the arithmetic stays",
    "compile-bound": "reachable: with the compiler's cache kept across launches, or every size run once before "
    "the measured phase, nothing is compiled in it; loading a kept binary is what stays",
}
HEADLINE = (
    "latency.ttft.mean",
    "latency.e2el.mean",
    "latency.itl.mean",
    "latency.intvty.p90",
    "throughput.total.tokens_per_second",
)


class Prediction:
    def __init__(self, run, windows, hotspot):
        self.windows, self.hotspot = windows, hotspot
        metrics = run["agentx_metrics"]
        quiet = bool(metrics.get("outside_profiling"))
        self.source = "outside_profiling" if quiet else "computed"
        self.baseline = {}

        def flatten(value, path):
            for key, item in value.items() if isinstance(value, dict) else ():
                flatten(item, f"{path}.{key}" if path else key)
            if (
                isinstance(value, (int, float))
                and path.rpartition(".")[2]
                in (*STATS, "tokens_per_second")
                + tuple(f"{name}_tput_tps" for name in ("input", "output", "total"))
                and (path == "qps.mean" or not path.startswith("qps."))
            ):
                self.baseline[path] = value

        flatten({key: value for key, value in metrics[self.source].items() if key != "tokens"}, "")
        if "requests" not in run or "rows" not in run["requests"]:
            sys.exit(
                "predict_gain: the run document has no request rows; read the run again with this version's "
                "read_run.py"
            )
        names = run["requests"]["columns"]
        rows = [dict(zip(names, row)) for row in run["requests"]["rows"]]
        self.every, self.quiet = rows, quiet
        self.rows = [row for row in rows if not (quiet and row["profiled"])]
        self.load = run["concurrency"]
        self.paced = (self.load.get("pacing") or {}).get("type")
        self.busy = self.load.get("lane_busy_share") if self.paced in (None, "concurrency") else None
        self.walks = (self.load.get("pacing") or {}).get("timing_mode") == "agentic_replay"
        plan = run.get("replay")
        self.plan = (
            plan
            if plan and any(entry["initial"] and entry["tree"] is not None for entry in plan["trees"])
            else None
        )
        strata = [row for window in windows for row in window["strata"] if row["histogram"]]
        self.histogram = (
            collections.Counter(row["histogram"] for row in strata).most_common(1)[0][0] if strata else None
        )
        steps = sorted(row["unprofiled_step_ms"] for row in strata if row["histogram"] == self.histogram)
        self.step = [steps[0], statistics.median(steps), steps[-1]] if steps else None
        counted = (
            ((run.get("server_metrics") or {}).get("histograms") or {}).get(self.histogram, {}).get("count")
        )
        chunks = any(row["gaps"] is not None for row in rows)
        self.gaps = {"client": sum(row["gaps"] or 0 for row in rows) if chunks else None, "server": counted}
        self.counted = bool(chunks and counted and abs(self.gaps["client"] / counted - 1) <= 0.10)
        for row in rows:
            row["gaps"] = (row["gaps"] or 0) if chunks else max((row["output_tokens"] or 1) - 1, 0)
        timed = [row for window in windows for row in window.get("steps_timed", [])]
        name = collections.Counter(row["histogram"] for row in timed).most_common(1)[0][0] if timed else None
        seen = ((run.get("server_metrics") or {}).get("histograms") or {}).get(name) or {}
        waited = sum(row["ttft_ms"] or 0.0 for row in rows)
        self.first = None
        if seen.get("count") and seen.get("mean") and waited:
            held = [row for row in timed if row["histogram"] == name]
            self.first = {
                "histogram": name,
                "observations": seen["count"],
                "mean_ms": round(seen["mean"] * 1e3, 3),
                "first_tokens": sum(bool(row["ttft_ms"]) for row in rows),
                "share_of_ttft": round(min(1.0, seen["count"] * seen["mean"] * 1e3 / waited), 4),
                "explained": round(
                    min(
                        1.0,
                        sum(row["steps"] * row["kernel_ms_per_step"] for row in held)
                        / sum(row["steps"] * row["profiled_ms"] for row in held),
                    ),
                    4,
                ),
                "windows": sum(
                    any(row["histogram"] == name for row in window.get("steps_timed", []))
                    for window in windows
                ),
                "steps": sum(row["steps"] for row in held),
            }
        self.compiled = run.get("compilations")
        self.seconds = (run.get("measured_phase") or {}).get("seconds") or 0.0
        pairs = []
        for window in windows:
            caught = [finding for finding in window["findings"] if finding["class"] == "compile-bound"]
            if sum(finding["location"]["compiled"]["files_ms"] for finding in caught):
                pairs.append(
                    (
                        sum(finding["profiled_ms"] for finding in caught),
                        sum(finding["location"]["compiled"]["files_ms"] for finding in caught),
                    )
                )
        pooled = sum(stall for stall, _ in pairs) / sum(files for _, files in pairs) if pairs else 1.0
        self.factor = [
            1.0,
            round(max(1.0, pooled), 4),
            round(max([1.0, pooled, *(stall / files for stall, files in pairs)]), 4),
        ]
        self.stalls = len(pairs)
        self.zero = self.replay(0.0)
        self.sent = self.reach(self.zero) if self.plan else None
        if any(row.get("queued_ms") is not None for row in rows):
            self.baseline.update(
                {
                    key: round(value, 6)
                    for key, value in self.zero.items()
                    if key.startswith("latency.ttft_own.")
                }
            )

    def replay(self, anchored, elsewhere=0.0, before=1, step=1, lead=0.0, spared=0.0):
        length = self.step[step] if self.step else 0.0
        series, times = collections.defaultdict(list), []
        for row in self.every:
            ttft, e2el, tokens = row["ttft_ms"] or 0.0, row["e2el_ms"] or 0.0, row["output_tokens"] or 0
            generation = max(e2el - ttft, 0.0)
            stepping = min(generation, length * row["gaps"])
            queued = min(ttft, row.get("queued_ms") or 0.0)
            waited = min(ttft - queued, before * length)
            other = elsewhere * (ttft - waited) + lead * ttft + spared * (row.get("compile_ttft_ms") or 0.0)
            first = max(0.0, ttft - anchored * waited - other)
            rest = max(
                0.0,
                generation
                - anchored * stepping
                - elsewhere * (generation - stepping)
                - spared * (row.get("compile_gen_ms") or 0.0),
            )
            times.append((first, rest))
            if self.quiet and row["profiled"]:
                continue
            if ttft > 0:
                series["ttft"].append(first / 1e3)
                if row.get("queued_ms") is not None:
                    series["ttft_own"].append(max(0.0, first - queued * (1 - min(1.0, other / ttft))) / 1e3)
            if e2el > 0:
                series["e2el"].append((first + rest) / 1e3)
                if tokens > 0:
                    series["per_output"].append((first + rest) / 1e3 / tokens)
            if (row["itl_ms"] or 0) > 0 and generation > 0:
                series["itl"].append(row["itl_ms"] * rest / generation / 1e3)
        found = {"busy": sum(series["e2el"]), "times": times}
        for name, values in series.items():
            cuts = statistics.quantiles(values, n=100, method="inclusive") if len(values) > 1 else values * 99
            row = {
                "mean": statistics.mean(values),
                **{f"p{point}": cuts[point - 1] for point in (50, 75, 90, 95)},
            }
            for stat, value in row.items():
                if name in ("ttft", "e2el", "ttft_own"):
                    found[f"latency.{name}.{stat}"] = value
                elif name == "itl":
                    found[f"latency.itl.{stat}"] = found[f"latency.tpot.{stat}"] = value
                    found[f"latency.intvty.{stat}"] = 1 / value if value > 0 else None
                else:
                    found[f"latency.e2e_norm_intvty.{stat}"] = 1 / value if value > 0 else None
        return found

    def reach(self, found):
        plan, rows, times = self.plan, self.every, found["times"]
        duration = plan["duration_s"] or max(row["start_s"] for row in rows) + 1e-3
        closes = duration + (plan["grace_s"] if plan["grace_s"] is not None else float("inf"))
        cap, limit = plan["idle_cap_s"]["system"], plan["idle_cap_s"]["tree"] or float("inf")
        tokens = max(sum(row["output_tokens"] or 0 for row in rows), 1)
        first, rest = sum(first for first, _ in times) / len(rows), sum(rest for _, rest in times) / tokens
        nodes = [
            [sum(pair) / 1e3, row.get("input_tokens") or 0, row["output_tokens"] or 0, []]
            for row, pair in zip(rows, times)
        ]
        fixed, sizes, queue = [], [], collections.deque()
        for number, entry in enumerate(plan["trees"]):
            mine = sorted(
                (row["start_s"], index) for index, row in enumerate(rows) if row["tree"] == entry["tree"]
            )
            ends = {
                index: rows[index]["start_s"] + (rows[index]["e2el_ms"] or 0.0) / 1e3 for _, index in mine
            }
            for place, (begin, index) in enumerate(mine):
                earlier = [other for _, other in mine[:place]]
                joined = [
                    other
                    for other in earlier
                    if rows[other]["session"] != rows[index]["session"] and 0 <= begin - ends[other] <= 0.1
                ]
                same = [other for other in earlier if rows[other]["session"] == rows[index]["session"]]
                flying = [other for other in earlier if ends[other] > begin]
                if joined or same or not flying and earlier:
                    on = max(joined or same or earlier, key=lambda other: ends[other])
                    nodes[on][3].append((index, "end", max(0.0, begin - ends[on])))
                elif flying:
                    on = max(flying, key=lambda other: rows[other]["start_s"])
                    nodes[on][3].append((index, "start", begin - rows[on]["start_s"]))
            base = len(nodes)
            for begin, _, tokens_in, out, on, after, gap in entry["left"]:
                nodes.append([(first + rest * out) / 1e3, tokens_in, out, []])
            for place, (begin, _, tokens_in, out, on, after, gap) in enumerate(entry["left"]):
                if on is not None or mine:
                    nodes[mine[0][1] if on is None else base + on if on >= 0 else -on - 1][3].append(
                        (base + place, after, min(gap, limit))
                    )
            head = mine[0][1] if mine else base if entry["left"] else None
            sizes.append(len(mine) + len(entry["left"]))
            for index in [*(index for _, index in mine), *range(base, len(nodes))]:
                nodes[index].append(number)
            if mine and entry["initial"]:
                fixed.append((mine[0][0], head, mine[0][0] >= limit - 1.0))
            elif head is not None and not entry["initial"]:
                queue.append((head, entry["after_s"]))
        pending = [(begins, head) for begins, head, held in fixed if not held]
        fixed = sorted(((begins, head) for begins, head, held in fixed if held), reverse=True)
        heapq.heapify(pending)
        sent, busy_until, skip, ended, drained = [0, 0, 0], 0.0, 0.0, 0.0, [0.0] * len(sizes)
        while pending or fixed:
            timer = pending[0][0] - skip if pending else float("inf")
            pulled = timer if cap is None or timer - busy_until <= cap else busy_until + cap
            if fixed and (not pending or fixed[-1][0] <= pulled):
                at, index = fixed.pop()
            elif pulled >= duration:
                break
            else:
                skip, at, index = skip + timer - pulled, pulled, heapq.heappop(pending)[1]
            if at >= duration:
                continue
            took, tokens_in, tokens_out, follow, tree = nodes[index]
            if at + took <= closes:
                sent, ended = [sent[0] + 1, sent[1] + tokens_in, sent[2] + tokens_out], max(ended, at + took)
            busy_until = max(busy_until, at + took)
            for other, after, gap in follow:
                heapq.heappush(pending, ((at + took if after == "end" else at) + gap + skip, other))
            sizes[tree], drained[tree] = sizes[tree] - 1, max(drained[tree], at + took)
            if not sizes[tree] and queue:
                head, after = queue.popleft()
                heapq.heappush(pending, (drained[tree] + after + skip, head))
        return {
            "requests": sent[0],
            "input": sent[1],
            "output": sent[2],
            "seconds": round(ended, 3),
            "skipped_s": round(skip, 3),
        }

    def metrics(
        self, low, middle, high, elsewhere=0.0, first=(0.0, 0.0, 0.0), spared=(0.0, 0.0, 0.0), reaches=None
    ):
        ends = (
            self.replay(low, 0.0, 0.5, 0, first[0], spared[0]),
            self.replay(middle, lead=first[1], spared=spared[1]),
            self.replay(high, 0.0 if any(first) else elsewhere, 2, 2, first[2], spared[2]),
        )
        sends = [self.reach(end) for end in ends] if self.plan else None
        if reaches is not None and sends:
            reaches.extend(sends)
        busy, table = self.busy, {}
        for key, value in self.baseline.items():
            if key.startswith("latency."):
                table[key] = [
                    round(value * end[key] / self.zero[key], 6)
                    if end.get(key) and self.zero.get(key)
                    else None
                    for end in ends
                ]
            elif sends:
                kinds = (
                    ["requests"]
                    if key.startswith("qps")
                    else [kind for kind in ("input", "output") if (kind in key or "total" in key)]
                )
                table[key] = sorted(
                    round(
                        value
                        * sum(send[kind] for kind in kinds)
                        / send["seconds"]
                        / sum(self.sent[kind] for kind in kinds)
                        * self.sent["seconds"],
                        6,
                    )
                    for send in sends
                )
            elif busy is not None and self.zero["busy"] and not self.walks:
                table[key] = [
                    round(value / (1 - busy * (1 - end["busy"] / self.zero["busy"])), 6) for end in ends
                ]
            else:
                table[key] = None
        return table

    def link(self):
        busy, level = self.busy, self.load.get("share_of_time_at", {})
        generation = sum(max((row["e2el_ms"] or 0) - (row["ttft_ms"] or 0), 0.0) for row in self.rows)
        gaps = sum(row["gaps"] for row in self.rows)
        elsewhere = [
            entry
            for entry in (self.hotspot or {}).get("classes", [])
            if entry["run_steps"] and not entry["anchored"]
        ]
        waited = sum(row["ttft_ms"] or 0.0 for row in self.rows)
        held = [row["queued_ms"] for row in self.rows if row.get("queued_ms")]
        queueing = (
            {
                "requests": len(held),
                "of": len(self.rows),
                "share_of_ttft": round(sum(held) / waited, 4) if waited else None,
                "note": "time to first token spent behind an earlier request that still waited for its "
                "own: that request's prefill, not this one's. Which requests meet depends on when each is sent, which "
                "changes with the server's speed and between two runs of one server, so this part of latency.ttft "
                "is kept as this run had it and not predicted; latency.ttft_own (not an AgentX metric) is the time "
                "to first token without it, the part a change to the server moves",
            }
            if any(row.get("queued_ms") is not None for row in self.rows)
            else None
        )
        rates = "replayed" if self.plan else "law" if busy is not None and not self.walks else None
        return {
            "histogram": self.histogram,
            "step_ms": self.step,
            "windows": sum(bool(window["strata"]) for window in self.windows),
            "gaps": {
                **self.gaps,
                "state": "measured: one anchored step per chunk the client received"
                if self.counted
                else "assumed: one anchored step per chunk gap, or per output token where the records have no "
                "chunks; the server's count of that histogram over the run is missing (an interrupted run, a "
                "window's histogram the run's export lacks) or differs by over 10%",
            },
            "generation_share": round(min(1.0, self.step[1] * gaps / generation), 4)
            if self.step and generation
            else None,
            "steps_before_first_token": [0.5, 1, 2],
            "queueing": queueing,
            "first_token": self.first
            and {
                **self.first,
                "state": "measured: one such step per first token"
                if abs(self.first["observations"] / max(self.first["first_tokens"], 1) - 1) <= 0.10
                else "assumed: the histogram's observations over the run and the client's first tokens differ by over "
                "10%",
            },
            "feeds": {
                "itl, tpot, intvty": "the anchored step, once per chunk gap of a request",
                "ttft": "one anchored step, at most two; and the steps a histogram times by count (first_token): "
                "a kernel's part of their kernel work, times the kernels' part of the step and the "
                "step's part of the first token's time"
                if self.first
                else "one anchored step, at most two; the steps no histogram times (prefill) for the rest, "
                "which is predicted only as the far end of an interval",
                "e2el, e2e_norm_intvty": "ttft and the generation time, request by request",
                "throughput, qps": {
                    "replayed": "the lanes replayed: each session tree's recorded stretches at the requests' new "
                    "time, then the requests the corpus holds beyond this run's, for as long as the "
                    "run lasts",
                    "law": "the requests' time through the closed loop with think time: the client sends the "
                    "same requests again",
                    None: "not predicted",
                }[rates],
            },
            "not_anchored": {
                "classes": [
                    {
                        key: entry[key]
                        for key in ("class", "run_steps", "run_amount_share", "profiled_steps", "step_ms")
                    }
                    for entry in elsewhere
                ],
                "note": "no histogram times these steps: a share in them is of the profiled window, the profiler's "
                "stretch of them is not measured, and the metrics they feed (the first token most of all) "
                "carry it as the far end of their interval only",
            }
            if self.hotspot
            else {
                "classes": None,
                "note": "no --hotspot: what a finding holds of the steps no histogram times is not predicted",
            },
            "load": {
                "regime": None if busy is None else "saturated" if busy >= 0.9 else "client-bound",
                "pacing": "closed loop with think time: the next turn of a session is sent its trace's think "
                "time after the previous response returned"
                + (
                    ""
                    if self.paced
                    else " (assumed: the run's aggregate, which records its pacing, is absent)"
                )
                if self.paced in (None, "concurrency")
                else f"the client paces by {self.paced}, not by the responses: it sets the rates",
                "recorded": self.load.get("pacing"),
                "lanes": self.load.get("configured"),
                "effective_concurrency": self.load.get("effective"),
                "lane_busy_share": busy,
                "nothing_in_flight_share": level.get("0"),
                "throughput_per_latency": busy if rates == "law" else None,
                "rates": rates,
                "replayed": self.plan
                and {
                    "corpus": self.plan["corpus"],
                    "duration_s": self.plan["duration_s"],
                    "grace_s": self.plan["grace_s"],
                    "idle_cap_s": self.plan["idle_cap_s"],
                    "trees_begun": sum(entry["tree"] is not None for entry in self.plan["trees"]),
                    "left": sum(
                        len(entry["left"]) for entry in self.plan["trees"] if entry["tree"] is not None
                    ),
                    "listed_beyond": sum(
                        len(entry["left"]) for entry in self.plan["trees"] if entry["tree"] is None
                    ),
                    "at_its_own_times": self.sent,
                    "requests": len(self.every),
                },
                "note": "rates are not predicted: the configured concurrency is unknown, or the client does not "
                "pace by the responses"
                if busy is None and not rates
                else "the lanes are replayed for the run's duration: a faster server is sent the requests the "
                "corpus holds beyond this run's, the client cuts the time with nothing in flight, and an "
                "answer still unfinished when the run closes is in no record; at this run's own times "
                f"the replay sends {self.sent['requests']} requests where the run recorded "
                f"{len(self.every)}"
                if rates == "replayed"
                else f"a request time cut by 10% raises throughput and qps by {1 / (1 - busy * 0.1) - 1:.1%}; "
                "the client sends the same requests again, so their tokens rise alike"
                if rates == "law"
                else "rates are not predicted: the client walks a corpus, and a faster server is sent "
                "requests this run never reached; their count and their tokens are in the corpus, not in "
                "the records (read_run.py --corpus). What the records bound: a faster server is sent at "
                "least this run's requests; and with the lanes busy "
                f"{busy:.0%} of their time, a request time cut by 10% frees {busy * 0.1:.1%} of it for "
                "the requests beyond them",
            },
        }

    def findings(self):
        first, rows = self.windows[0] if self.windows else {"findings": []}, []
        unanchored = {
            phase
            for entry in (self.hotspot or {}).get("classes", [])
            if not entry["anchored"]
            for phase in entry["phases"]
        }

        def key(finding):
            host = finding["location"].get("host")
            return finding["class"], finding["location"].get("symbol") or (
                host if isinstance(host, str) else None
            )

        for finding in first["findings"]:
            held, lows, highs, basis = [], [], [], []
            for window in self.windows:
                match = next((other for other in window["findings"] if key(other) == key(finding)), None)
                share = match.get("share_loop", match["share_unprofiled"]) if match else None
                if share is None:
                    continue
                proof = (match.get("verdict_evidence") or {}).get("unprofiled") or {}
                loop = [row for row in window["strata"] if row["histogram"]] or window["strata"]
                work = max(row["explained"] for row in loop)
                stretch = max(1.0, max(row["stretch"] for row in loop))
                if match["class"].startswith("kernel-"):
                    placed = work * (1 - proof.get("excess_share_of_call", 0.0)) if work > 1 else 1 / stretch
                else:
                    placed = (1 - work / stretch) / (1 - work) if work < 1 else 1.0
                ranks = next(
                    (row for row in window.get("hotspot_on_ranks", []) if row["id"] == match["id"]), None
                )
                least, typical, most = (
                    bound / match["bound_ms"] if match["bound_ms"] else 1.0
                    for bound in (ranks["bound_ms"] if ranks else [match["bound_ms"]] * 3)
                )
                if ranks and ranks["ranks"] < ranks["of"]:
                    least = 0.0
                held.append(share * typical)
                lows.append(share * least * min(1.0, placed))
                highs.append(share * most * max(1.0, placed))
            parts = []
            for window in self.windows if self.first and finding["location"].get("symbol") else ():
                timed = {
                    entry["phase"]: entry["work_ms"]
                    for entry in window.get("steps_timed", [])
                    if entry["histogram"] == self.first["histogram"]
                }
                match = next((other for other in window["findings"] if key(other) == key(finding)), None)
                if sum(timed.values()):
                    kept = (
                        match["work_ms"] / match["profiled_ms"]
                        if match and match.get("work_ms") is not None and match["profiled_ms"]
                        else 1.0
                    )
                    parts.append(
                        (
                            sum(
                                part["gpu_ms"] * kept
                                for part in match["location"].get("phases") or ()
                                if part["phase"] in timed
                            )
                            if match
                            else 0.0,
                            sum(timed.values()),
                        )
                    )
            scale = self.first["explained"] * self.first["share_of_ttft"] if parts else 0.0
            lead = (
                [
                    round(min(1.0, value * scale), 4)
                    for value in (
                        min(mine / whole for mine, whole in parts),
                        sum(mine for mine, _ in parts) / sum(whole for _, whole in parts),
                        max(mine / whole for mine, whole in parts),
                    )
                ]
                if parts
                else None
            )
            if lead and not any(lead):
                lead = None
            row = {
                "id": finding["id"],
                "class": finding["class"],
                "where": finding["location"].get("kernel") or key(finding)[1],
                "bound_ms": finding["bound_ms"],
                "reach": REACH.get(finding["class"]),
                "exclusive": finding["class"] != "kernel-fragmented",
                "overlaps": [
                    other["id"]
                    for other in first["findings"]
                    if other is not finding
                    and {finding["class"], other["class"]}
                    in ({"kernel-fragmented", "kernel-heavy"}, {"kernel-fragmented", "kernel-wait"})
                ],
            }
            row["share_of_first_token"] = lead
            if not held and not lead:
                row.update(
                    {
                        "share_of_step": None,
                        "share_elsewhere": None,
                        "bound": None,
                        "what_if": None,
                        "basis": [
                            "the time is the client's: no step was running, so nothing on the server returns "
                            "it; a faster server only widens it"
                            if finding["class"] == "off-server"
                            else "a stall is an event of a first use, not a share of a step: this window caught it, "
                            "and what compilations cost the run is "
                            + (
                                "the row compile-bound-run"
                                if self.compiled
                                else "not read (read_run.py --manifest, with the manifest taken when the run ended)"
                            )
                            if finding["class"] == "compile-bound"
                            else "a stall is an event, not a share of a step, and nothing reads what it was: no "
                            "prediction"
                            if "stall" in finding["location"]
                            else "not anchored: no window gives this finding a share of an unprofiled step (its "
                            f"share of the profiled window is {finding['share_wall']:.1%}); verify with "
                            "--unprofiled and --profiled and pass the checks to diagnose.py"
                        ],
                    }
                )
                rows.append(row)
                continue
            shares = (
                [min(1.0, value) for value in (min(lows), statistics.median(held), max(highs))]
                if held
                else [0.0, 0.0, 0.0]
            )
            basis.append(
                f"{len(held)} of {len(self.windows)} windows hold it, share {min(held):.1%} to {max(held):.1%}"
                + (
                    "; one window: how the share moves between windows is not measured"
                    if len(self.windows) == 1
                    else ""
                )
                if held
                else "no window gives it a share of the anchored step: it is predicted for the first token only"
            )
            if lead:
                basis.append(
                    f"of the kernel work in the steps {self.first['histogram']} times it is "
                    f"{lead[1] / scale:.1%} over {len(parts)} window(s); kernels are "
                    f"{self.first['explained']:.0%} of such a step and those steps "
                    f"{self.first['share_of_ttft']:.0%} of the first token's time: {lead[1]:.1%} of it"
                )
            ranks = next((r for r in first.get("hotspot_on_ranks", []) if r["id"] == finding["id"]), None)
            if ranks:
                basis.append(
                    f"on {ranks['ranks']} of {ranks['of']} ranks, bound {ranks['bound_ms'][0]:.1f} to "
                    f"{ranks['bound_ms'][2]:.1f} ms: a step ends with its slowest rank"
                )
            basis.append(
                "the profiler's time is placed both ways: its cost inside kernel times by time or by call "
                "where kernel work exceeds the unprofiled step, its stretch in the idle or in the kernels "
                "alike where the step has room"
            )
            elsewhere = None
            if unanchored and finding["location"].get("symbol"):
                work = [
                    sum(
                        part["work_ms"]
                        for window in self.windows
                        for kernel in window["kernels"]
                        if symbol in (None, kernel["symbol"])
                        for part in kernel["phases"]
                        if part["phase"] in unanchored
                    )
                    for symbol in (finding["location"]["symbol"], None)
                ]
                elsewhere = round(work[0] / work[1], 4) if work[1] else None
                basis.append(
                    f"of the kernel work in the steps no histogram times it is {elsewhere:.1%}: the most "
                    "it can hold of them, not anchored"
                    if elsewhere is not None
                    else "no window holds kernel work in a step no histogram times"
                )
            ahead, reach = lead or [0.0, 0.0, 0.0], []
            row.update(
                {
                    "share_of_step": [round(value, 4) for value in shares],
                    "share_elsewhere": elsewhere,
                    "bound": self.metrics(*shares, elsewhere or 0.0, ahead, reaches=reach),
                    "reach_of_bound": reach or None,
                    "what_if": {
                        str(speedup): {
                            name: values and values[1]
                            for name, values in self.metrics(
                                *[shares[1] * (1 - 1 / speedup)] * 3, 0.0, [ahead[1] * (1 - 1 / speedup)] * 3
                            ).items()
                        }
                        for speedup in SPEEDUPS
                    },
                    "basis": basis,
                }
            )
            rows.append(row)
        met = (self.compiled or {}).get("requests")
        if met and met["met"]:
            wrote = self.compiled
            row = {
                "id": "compile-bound-run",
                "class": "compile-bound",
                "where": f"{wrote['files']} file(s) of machine code compiled in the measured phase, "
                f"{wrote['bursts']} burst(s)",
                "bound_ms": round(1e3 * wrote["seconds"], 1),
                "reach": REACH["compile-bound"],
                "exclusive": True,
                "overlaps": [other["id"] for other in first["findings"] if other["class"] == "compile-bound"],
                "share_of_first_token": None,
                "share_of_step": [0.0, 0.0, 0.0],
                "share_elsewhere": None,
                "paid": {
                    **{
                        key: met[key]
                        for key in ("met", "of", "first_token_ms", "generation_ms", "share_of_ttft")
                    },
                    "factor": self.factor,
                },
                "bound": self.metrics(0.0, 0.0, 0.0, spared=self.factor),
                "what_if": None,
                "basis": [
                    f"{met['met']} of {met['of']} requests met a compilation: {met['first_token_ms']} ms of "
                    f"their time to first token ({met['share_of_ttft']:.1%} of all of it) and "
                    f"{met['generation_ms']} ms of their generation lie inside the stages' files of the "
                    f"compilations, {wrote['seconds']} s of the phase; each request is replayed without its own",
                    f"the files' span is a lower limit of a stall: in the profiled windows a stall is "
                    f"x{self.factor[1]:.2f} of it (x{self.factor[2]:.2f} in the window where it is most, "
                    f"{self.stalls} window(s))"
                    if self.stalls
                    else "the files' span is a lower limit of a stall and no profiled window holds a compilation: "
                    "the first stage of each, which ends with its first file, is not in the bound",
                    f"files per quarter of the phase {wrote['quarters']}: compilations are paid once, at first "
                    "uses, so this is the bound of this run and its share falls as a run gets longer"
                    + (
                        ""
                        if wrote["listed_to_s"] >= self.seconds
                        else "; the listing ends before the phase does: later compilations are not in it"
                    ),
                ],
            }
            rows.append(row)
        return rows

    def experiment(self, rows, ids, metric, speedup, evidence, source):
        chosen = [row for row in rows if row["id"] in ids]
        missing = sorted(set(ids) - {row["id"] for row in chosen})
        if missing:
            sys.exit(
                f"predict_gain: --experiment names {', '.join(missing)}; the findings are "
                f"{', '.join(row['id'] for row in rows)}"
            )
        clash = [(row["id"], other) for row in chosen for other in row["overlaps"] if other in ids]
        if clash:
            sys.exit(f"predict_gain: {clash[0][0]} and {clash[0][1]} hold the same time: never add them")
        loose = [row["id"] for row in chosen if row["share_of_step"] is None]
        spared = self.factor if any(row.get("paid") for row in chosen) else [0.0] * 3
        if metric not in self.baseline:
            sys.exit(
                f"predict_gain: --metric {metric} is not a metric of the run; choose one of "
                f"{', '.join(sorted(self.baseline))}"
            )
        shares = [
            min(1.0, sum(row["share_of_step"][index] for row in chosen if row["share_of_step"]))
            for index in range(3)
        ]
        elsewhere = min(1.0, sum(row["share_elsewhere"] or 0.0 for row in chosen))
        first = [
            min(1.0, sum((row.get("share_of_first_token") or [0.0] * 3)[index] for row in chosen))
            for index in range(3)
        ]
        reach = []
        bound = self.metrics(*shares, elsewhere, first, spared, reaches=reach)
        faster, covers, proof = [speedup] * 3 if speedup else None, 1.0, evidence and evidence[0]
        if evidence and len(evidence) == 2:
            before, after = (json.loads(Path(path).read_text()) for path in evidence)
            finding = next((found for found in self.windows[0]["findings"] if found["id"] in ids), {})
            ratio = before["standalone_us"] / before["in_situ_us"] if before.get("in_situ_us") else None
            wrong = (
                "name one finding: the two documents time one kernel"
                if len(ids) != 1
                else f"{evidence[0]} times {before['kernel'][:60]}, which is not the kernel of {ids[0]}"
                if before.get("symbol") != finding["location"].get("symbol")
                else f"{evidence[0]} is not the server's case: {before['note']}"
                if before.get("note")
                else f"{evidence[0]} does not reproduce the kernel in the server (alone it takes x{ratio:.2f} of its "
                "time there): a speedup from it is not the server's"
                if ratio is None or abs(ratio - 1) > 0.2
                else f"the two documents time different cases: {before.get('op')} {before.get('shapes')} and "
                f"{after.get('op')} {after.get('shapes')}"
                if (before.get("op"), before.get("shapes")) != (after.get("op"), after.get("shapes"))
                else None
            )
            if wrong:
                sys.exit(f"predict_gain: --evidence: {wrong}")
            faster = [
                before["spread"][0] / after["spread"][1],
                before["standalone_us"] / after["standalone_us"],
                before["spread"][1] / after["spread"][0],
            ]
            covers = (
                min(1.0, before["case_calls"] * before["in_situ_us"] / 1e3 / finding["profiled_ms"])
                if finding.get("profiled_ms")
                else 1.0
            )
            proof = {
                "before": evidence[0],
                "after": evidence[1],
                "op": before.get("op"),
                "shapes": before.get("shapes"),
                "us": [before["standalone_us"], after["standalone_us"]],
                "in_server_us": before["in_situ_us"],
                "covers": round(covers, 4),
                "another_kernel": bool(after.get("note")),
            }
        gains = [max(0.0, 1 - 1 / factor) for factor in faster] if faster else None
        parts = (covers, covers, 1.0)
        expected = (
            self.metrics(
                *[share * part * gain for share, part, gain in zip(shares, parts, gains)],
                elsewhere * gains[2],
                [share * part * gain for share, part, gain in zip(first, parts, gains)],
                [factor * gain for factor, gain in zip(spared, gains)],
            )
            if gains
            else None
        )
        ratio = {
            name: values
            and values.get(metric)
            and None not in values[metric]
            and [round(value / self.baseline[metric], 6) for value in values[metric]]
            or None
            for name, values in (("bound", bound), ("expected", expected))
        }
        if ratio["bound"] is None:
            sys.exit(
                f"predict_gain: {metric} cannot be predicted from this run: "
                + (
                    "the client walks a corpus and the run was read without it (read_run.py --corpus), or the "
                    "configured concurrency is unknown"
                    if metric[:3] in ("thr", "qps")
                    else "its requests give no such statistic"
                )
            )
        return {
            "findings": ids,
            "share_of_step": [round(share, 4) for share in shares],
            "share_elsewhere": elsewhere,
            "share_of_first_token": [round(share, 4) for share in first] if any(first) else None,
            "not_anchored": loose,
            "speedup": faster and [round(factor, 4) for factor in faster],
            "evidence": proof,
            "bound": bound,
            "reach_of_bound": reach or None,
            "expected": expected,
            "metric": metric,
            "predicted": {
                "findings": ids,
                "source": source,
                "ratio": ratio,
                "basis": f"{'+'.join(ids)}: "
                + " and ".join(
                    (
                        [f"{shares[1]:.1%} of the anchored step ({shares[0]:.1%} to {shares[2]:.1%})"]
                        if any(shares) or not any(spared)
                        else []
                    )
                    + (
                        [
                            f"the time each request spent inside compilations (x{spared[0]:.2f} to x{spared[2]:.2f} "
                            "of their files' span)"
                        ]
                        if any(spared)
                        else []
                    )
                )
                + " removed entirely is the bound; "
                + (
                    f"expected at a measured x{faster[1]:.3g} of the part (x{faster[0]:.3g} to "
                    f"x{faster[2]:.3g}; {' against '.join(evidence)}"
                    + (
                        f"; the measured case is {covers:.0%} of the kernel's time: the far end moves "
                        "every call of it"
                        if covers < 1
                        else ""
                    )
                    + ")"
                    if faster
                    else "bound only: no speedup of the part has evidence"
                )
                + (f"; {', '.join(loose)} not anchored and left out" if loose else ""),
            },
        }


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="read_run.py --output, read with the profiled windows as --window",
    )
    parser.add_argument(
        "--findings",
        action="append",
        type=Path,
        default=[],
        help="diagnose.py --output of a profiled window; repeat for every window of the run",
    )
    parser.add_argument(
        "--hotspot", type=Path, help="combine_windows.py output for the steps no histogram times"
    )
    parser.add_argument(
        "--experiment", metavar="ID[,ID...]", help="the findings one experiment addresses together"
    )
    parser.add_argument("--metric", help="the metric the experiment is held to, as named in `baseline`")
    parser.add_argument(
        "--speedup", type=float, help="a measured speedup of the experiment's part; needs --evidence"
    )
    parser.add_argument(
        "--evidence",
        nargs="+",
        metavar="PATH",
        help="where that speedup was measured (a path); or, without --speedup, "
        "two reproduce_kernel.py documents of the finding's kernel on one case: as the server "
        "runs it, then as it would run. The speedup and its interval are read from them",
    )
    parser.add_argument("--output", type=Path, help="write the document here as JSON")
    args = parser.parse_args()
    for path in (args.run, *args.findings, args.hotspot):
        if path and not path.is_file():
            parser.error(f"file not found: {path}")
    if bool(args.experiment) != bool(args.metric):
        parser.error("--experiment and --metric go together, with --run and --findings")
    if (
        args.speedup
        and not args.evidence
        or args.evidence
        and not args.experiment
        or args.evidence
        and len(args.evidence) != (1 if args.speedup else 2)
    ):
        parser.error(
            "--speedup needs --evidence and --experiment: nothing is predicted from an unmeasured speedup; "
            "--evidence alone takes two reproduce_kernel.py documents, before and after"
        )
    for path in args.evidence if args.evidence and not args.speedup else ():
        if not Path(path).is_file():
            parser.error(f"file not found: {path}")
    if args.speedup is not None and args.speedup <= 0:
        parser.error("--speedup is how many times faster the part became: a positive number")
    document = {"baseline": None, "link": None, "findings": [], "together": None, "experiment": None}
    prediction = Prediction(
        json.loads(args.run.read_text()),
        [json.loads(path.read_text()) for path in args.findings],
        json.loads(args.hotspot.read_text()) if args.hotspot else None,
    )
    apart = max(
        (
            abs(prediction.zero[key] / value - 1)
            for key, value in prediction.baseline.items()
            if value and prediction.zero.get(key)
        ),
        default=None,
    )
    rows = prediction.findings()
    additive = [row for row in rows if row["exclusive"] and row["share_of_step"]]
    shares = [min(1.0, sum(row["share_of_step"][index] for row in additive)) for index in range(3)]
    firsts = [
        min(1.0, sum((row.get("share_of_first_token") or [0.0] * 3)[index] for row in additive))
        for index in range(3)
    ]
    document.update(
        {
            "baseline": {
                "source": f"agentx_metrics.{prediction.source} of {args.run.name}",
                "requests": len(prediction.rows),
                "replayed_within": apart and round(apart, 6),
                "metrics": prediction.baseline,
            },
            "link": prediction.link(),
            "findings": rows,
            "together": additive
            and {
                "findings": [row["id"] for row in additive],
                "share_of_step": [round(share, 4) for share in shares],
                "bound": prediction.metrics(
                    *shares,
                    min(1.0, sum(row["share_elsewhere"] or 0.0 for row in additive)),
                    firsts,
                    prediction.factor if any(row.get("paid") for row in additive) else (0.0, 0.0, 0.0),
                ),
                "note": "every finding that does not overlap another, removed entirely: what this profile "
                "accounts for of the run's metrics, and no experiment's forecast",
            }
            or None,
            "experiment": prediction.experiment(
                rows,
                args.experiment.split(","),
                args.metric,
                args.speedup,
                args.evidence,
                args.output.name if args.output else "prediction.json",
            )
            if args.experiment
            else None,
        }
    )
    if args.output:
        args.output.write_text(json.dumps(document, indent=1) + "\n")

    def change(table, name):
        values, base = table.get(name), document["baseline"]["metrics"].get(name)
        if not values or None in values or not base:
            return "n/a"
        near, middle, far = (value / base - 1 for value in values)
        return f"{middle:+.1%}" + (f" [{near:+.1%}, {far:+.1%}]" if abs(far - near) >= 0.0005 else "")

    base, link, load = document["baseline"], document["link"], document["link"]["load"]
    print(
        f"== baseline: {base['source']}, {base['requests']} requests"
        + (f" (replayed within {base['replayed_within']:.4%})" if base["replayed_within"] is not None else "")
    )
    for name in ("ttft", "e2el", "itl", "intvty"):
        print(
            f"{name:7}"
            + "  ".join(
                f"{stat} {base['metrics'][f'latency.{name}.{stat}']}"
                for stat in STATS
                if f"latency.{name}.{stat}" in base["metrics"]
            )
        )
    print(
        "rates  "
        + "  ".join(
            f"{key.removeprefix('throughput.')} {value}"
            for key, value in base["metrics"].items()
            if key == "qps.mean" or key.startswith("throughput.")
        )
    )
    if link["step_ms"]:
        print(
            f"link: {link['histogram']} times the anchored step, {link['step_ms'][1]} ms unprofiled "
            f"({link['step_ms'][0]} to {link['step_ms'][2]} over {link['windows']} window(s)); gaps: client "
            f"{link['gaps']['client']}, server {link['gaps']['server']}: {link['gaps']['state']}; these steps "
            f"are {link['generation_share']:.1%} of the time between first and last token"
        )
    else:
        print(
            "link: no anchored step in the findings: nothing is predicted; verify with --unprofiled and "
            "--profiled and pass the checks to diagnose.py"
        )
    if link["first_token"]:
        ahead = link["first_token"]
        print(
            f"first token: {ahead['histogram']} times the steps before it ({ahead['steps']} in "
            f"{ahead['windows']} window(s), kernels {ahead['explained']:.0%} of one); over the run "
            f"{ahead['observations']} observations of {ahead['mean_ms']} ms beside {ahead['first_tokens']} first "
            f"tokens, {ahead['share_of_ttft']:.0%} of their time; {ahead['state']}"
        )
    print(f"steps no histogram times: {link['not_anchored']['note']}")
    print(
        f"load: {load['regime']}, {load['pacing']}; {load['lanes']} lanes, effective concurrency "
        f"{load['effective_concurrency']}, a request in flight {load['lane_busy_share']} of the lanes' time, "
        f"nothing in flight {load['nothing_in_flight_share']} of the run; {load['note']}"
    )
    print(
        "the cause removed entirely (bound): change of "
        + ", ".join(name.removeprefix("latency.").removeprefix("throughput.") for name in HEADLINE)
        + "; middle [near, far]"
    )
    for row in rows:
        if row["bound"] is None:
            print(f"{row['id']:19} no prediction: {row['basis'][0][:150]}")
            continue
        low, middle, high = row["share_of_step"]
        print(
            f"{row['id']:19} "
            + (
                f"{row['paid']['first_token_ms']} ms of {row['paid']['met']} requests' first tokens, "
                f"{row['paid']['share_of_ttft']:.1%} of all time to first token, x{row['paid']['factor'][1]:.2f} "
                f"[{row['paid']['factor'][0]:.2f}, {row['paid']['factor'][2]:.2f}]"
                if row.get("paid")
                else f"{middle:6.1%} of the step [{low:.1%}, {high:.1%}]"
            )
            + (
                f", {row['share_of_first_token'][1]:.1%} of the first token's time"
                if row["share_of_first_token"]
                else ""
            )
            + (f", {row['share_elsewhere']:.1%} elsewhere at most" if row["share_elsewhere"] else "")
            + f"  {str(row['where'] or '')[:44]}"
            + (
                "  OVERLAPS " + ",".join(row["overlaps"][:3]) + ("..." if len(row["overlaps"]) > 3 else "")
                if row["overlaps"] and not row["exclusive"]
                else ""
            )
        )
        print(f"{'':19} " + "  ".join(change(row["bound"], name) for name in HEADLINE))
        print(f"{'':19} reach: {row['reach']}")
        print(
            f"{'':19} "
            + (
                "what if x2: "
                + "  ".join(
                    f"{row['what_if']['2.0'][name] / base['metrics'][name] - 1:+.1%}"
                    for name in HEADLINE
                    if row["what_if"]["2.0"].get(name)
                )
                if row["what_if"]
                else row["basis"][-1]
            )
        )
    if document["together"]:
        print(
            f"{'together':19} {document['together']['share_of_step'][1]:6.1%} of the step in "
            f"{len(document['together']['findings'])} findings that do not overlap: "
            + "  ".join(change(document["together"]["bound"], name) for name in HEADLINE)
        )
    if document["experiment"]:
        trial = document["experiment"]
        print(f"experiment {'+'.join(trial['findings'])}: {trial['predicted']['basis']}")
        print(
            f"  {trial['metric']}: baseline {base['metrics'][trial['metric']]}, ratio at the bound "
            f"{trial['predicted']['ratio']['bound']}, expected {trial['predicted']['ratio']['expected']}"
        )


if __name__ == "__main__":
    main()
