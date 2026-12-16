USAGE = """The client-side record of one InferenceX AgentX run.

Usage: read_run.py RESULT_DIR [--result FILE] [--slice 30] [--gpus N] [--window DIR/window.json ...]
           [--manifest manifest.json] [--corpus traces.jsonl] [--output run.json]

RESULT_DIR is what InferenceX's `infx.bench agentic` wrote: aiperf_artifacts/profile_export.jsonl, one record per
request, and, once the run has finished, the result JSON with AgentX's metrics (in RESULT_DIR, or where
AGENTIC_OUTPUT_DIR pointed: --result), AIPerf's aggregate and its export of the server's metrics. The artifact
directory of a standalone `agentx profile` is read the same way, its records gzipped or not. Reads what
is there and names what is not: a run that was interrupted has the request records only. Warm-up requests and
failed requests are left out of every number, as InferenceX leaves them out, and counted under `accounting`.

agentx_metrics   InferenceX's request_metrics: latency (ttft, e2el, itl, tpot, intvty, e2e_norm_intvty, each
                 with mean, p50, p75, p90, p95, std; seconds, intvty in tokens per second), qps over 1 s windows,
                 token counts and throughput (input, output, total tokens per second, and per GPU). Computed
                 from the request records by InferenceX's definitions; with a result JSON its numbers are
                 `reported`, and `largest_difference` is how far the two are apart at most (a check of this
                 reader, and of the directory: 0 unless records and result are of different runs).
                 `outside_profiling` is the same over the requests that were not in flight during a profiled
                 --window or the export that followed it, with the time of those taken out of the duration:
                 the baseline of the unprofiled server when the run that was profiled is the only run
concurrency      configured, from benchmark_command.txt or the measured phase of AIPerf's aggregate, with that
                 phase's `pacing` (its type and timing mode, and the cap on time with nothing in flight);
                 effective: the mean number of requests in flight over
                 the measured phase and the share of its time at each level (computed from the records' start
                 and end times); AIPerf's own effective_concurrency when the aggregate is there.
                 lane_busy_share is the share of the lanes' time in which a lane's session tree (a root
                 session and its subagents) had a request in flight. The AgentX replay sends a session's next
                 turn its trace's think time after the previous response has returned and starts a new session
                 in a lane as soon as one ends, so this is the part of the run a faster server shortens; the
                 rest is think time, which it does not
requests         tails: p50, p90, p95, p99 and max of ttft, e2el, itl, input, output and cached tokens; turns:
                 the same per position of the request in its session; sessions: how many, and requests per
                 session; slowest: the ten requests with the longest ttft and the ten with the longest itl, with
                 the ids the client sent (x_request_id) to look them up in the server's logs; rows: every
                 request as `columns` name it (start_s, ttft_ms, e2el_ms, itl_ms, output_tokens, gaps: the
                 chunks it received after the first, tree: its session tree, profiled: in flight during a
                 profiled --window or its export, session and turn: which request of the replayed corpus it
                 is, the same in every run of that corpus, input_tokens, cached_tokens, compile_ttft_ms and
                 compile_gen_ms: see compilations, queued_ms: the part of its time to first token during which
                 a request sent at least a tenth of a second before it was still waiting for its own first
                 token (requests sent closer together start their prefill together)), which predict_gain.py
                 replays and compare_runs.py
                 matches between runs. `queueing` sums queued_ms: a first token that waits behind another
                 request's prefill waits for that request's size, and whether the two meet depends on when
                 each is sent, which differs between two runs of one server
replay           --corpus (the dataset the client replayed: traces.jsonl in the client's download of it, under
                 the Hugging Face cache of the host that sent the load): what the replay holds beyond this
                 run. The AgentX replay walks the corpus: its session trees are the corpus's traces whose every
                 request fits the context limit, in the corpus's order; the first of them start mid-trace
                 (`initial`: begun, and not as another tree's last response returned), and a lane whose tree
                 has drained takes the next one from its first request. A faster server gets further within
                 the same duration, into requests this run never sent. `trees` lists, in that order, each
                 tree the run started (`tree`: its number in the rows) and the ones after the last of them
                 (a trace before it that the run never began was passed over by the client: `passed_over`),
                 with `left`: the requests not sent yet as [seconds into
                 the trace, seconds the request took there, input tokens, output tokens, what it follows, at
                 its `start` or its `end`, seconds after that]. What it follows is a place in `left`, or
                 minus one minus a row of the run, or null for the tree's own beginning; it is read off the
                 trace's timeline, not from the client: a subagent's request follows the one before it in
                 its group; a request that began while one of the main sequence was in flight runs beside
                 it and follows the one beside it that ended last, else that request's start; any other
                 follows the request or group of the main sequence that ended last. `seen_to` is where in
                 the trace the run's own requests end. A tree whose lane the run handed on had
                 drained: what the corpus still lists for it was never sent (`unsent`) and nothing is left;
                 `after_s` is how long after that tree's last response the next one's first request went.
                 duration_s, grace_s (a request still unanswered that long after the duration is dropped
                 from the records), lanes, the context limit and the two idle caps (the client cuts time
                 with nothing in flight anywhere to `system`, and a tree's own idle time to `tree`) are the
                 run's, from AIPerf's aggregate or the command
slices           the measured phase cut into --slice seconds: requests in flight (mean), started, completed,
                 input tokens per second (counted when the first token arrives), output tokens per second
                 (spread over the time they were generated in), ttft of the first tokens that arrived (p50,
                 max) and itl weighted by the output tokens of the slice; `worst` names the slices with the
                 slowest itl, the slowest ttft and, among slices with a request in flight, the lowest output
server_metrics   AIPerf's export of the server's Prometheus metrics over the measured phase: per histogram
                 count, mean, estimated percentiles and buckets; per counter total and rate; per gauge mean,
                 minimum, maximum and percentiles; and per slice the mean of each series that moved
windows          for each --window (observe_window.py's window.json): the requests in flight during it, each
                 with its ids, sizes and what it was doing (waiting for its first token, or generating), so
                 that a profiled window is read with the requests it served; stalled_to_s is where the
                 profiler's export ended. Client and window must share a clock: both are Unix times
compilations     --manifest (describe_server.py, taken when the run has ended and before the server goes): the
                 machine code the server wrote during the measured phase, from its `compiled` rows. A kernel
                 compiled at its first use holds its step, and every request in flight with it. `seconds` is
                 the time the stages' files of those compilations span, all processes together (one stall is
                 as long as the slowest of them): a lower limit, since a compilation's first stage ends with
                 its first file. files and `kernels` (by file name), `bursts` with their seconds, `quarters`
                 (files per quarter of the phase), last_s and quiet_s (how long before its end the last one
                 was): whether compilations stop as the run goes on. `requests`: how many met one, the time
                 their first tokens (first_token_ms) and their generation (generation_ms) spent inside
                 compilations, that as a share of all time to first token and of theirs, and the mean time
                 to first token of those that met one and of the others. Each request's own part is in its
                 row (compile_ttft_ms, compile_gen_ms; null without the listing), each slice's in
                 compiling_s. before_phase is the same for the launch and the client's warm-up, listed_to_s
                 where the listing ends: short of the phase's end, later compilations are not in it
"""

import argparse
import collections
import gzip
import json
import re
import statistics
import sys
from pathlib import Path


def _spread(values, points=(50, 90, 95, 99)):
    data = sorted(values)
    if not data:
        return None
    row = {"count": len(data), "mean": statistics.mean(data)}
    for point in points:
        place = (len(data) - 1) * point / 100
        low = int(place)
        high = min(low + 1, len(data) - 1)
        row[f"p{point}"] = data[low] + (place - low) * (data[high] - data[low])
    return {**row, "max": data[-1]}


def _rounded(value, places=5):
    if isinstance(value, float):
        return round(value, places)
    if isinstance(value, dict):
        return {key: _rounded(item, places) for key, item in value.items()}
    return [_rounded(item, places) for item in value] if isinstance(value, list) else value


class Run:
    FILES = {
        "request records": "aiperf_artifacts/profile_export.jsonl*",
        "aggregate": "aiperf_artifacts/profile_export_aiperf.json",
        "server metrics": "aiperf_artifacts/server_metrics_export.json*",
        "command": "benchmark_command.txt",
        "result": "*.json",
    }
    GIVES = {
        "aggregate": "AIPerf's own effective concurrency and its totals",
        "server metrics": "the server's histograms, counters and gauges over the whole measured phase",
        "command": "the configured concurrency and duration",
        "result": "the metrics as InferenceX published them, and the GPU count for per-GPU throughput",
    }

    def __init__(self, directory, result=None):
        self.found = {}
        for name, pattern in self.FILES.items():
            paths = [
                path
                for path in sorted({*directory.glob(pattern), *directory.glob(pattern.rpartition("/")[2])})
                if path.is_file()
            ]
            if name == "result":
                paths = [path for path in paths if '"request_metrics"' in path.read_text(errors="replace")]
            self.found[name] = paths[0] if paths else None
        self.found["result"] = result or self.found["result"]
        if not self.found["request records"]:
            sys.exit(
                f"read_run: {directory} has no {self.FILES['request records']}; not an AgentX result directory"
            )
        self.accounting = collections.Counter()
        self.records = []
        self.every = []
        records = self.found["request records"]
        for line in (gzip.open if records.suffix == ".gz" else open)(records, "rt").read().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            meta = record.get("metadata", {})
            metrics = {
                key: value.get("value") if isinstance(value, dict) else value
                for key, value in record.get("metrics", {}).items()
            }
            warm = meta.get("benchmark_phase") not in (None, "profiling")
            self.accounting["records_total"] += 1
            self.accounting["records_warmup_dropped"] += warm
            self.accounting["records_error_dropped"] += bool(record.get("error"))
            self.accounting["records_cancelled"] += bool(meta.get("was_cancelled"))
            if warm or not meta.get("request_start_ns") or not meta.get("request_end_ns"):
                continue
            start, end = meta["request_start_ns"] / 1e9, meta["request_end_ns"] / 1e9
            self.every.append((start, end))
            if not record.get("error"):
                first = start + (metrics.get("time_to_first_token") or 0.0) / 1e3
                self.records.append(((start, min(first, end), end), metrics, meta))
        self.accounting["records_profiled"] = len(self.records)
        if not self.records:
            sys.exit(
                f"read_run: {self.found['request records']} holds no finished request of the measured phase "
                f"({dict(self.accounting)}); the run ended in its warm-up"
            )
        self.start = min(start for start, _ in self.every)
        self.end = max(end for _, end in self.every)
        trees = {}
        self.tree = [
            trees.setdefault(meta.get("root_correlation_id") or meta.get("conversation_id"), len(trees))
            for _, _, meta in self.records
        ]
        self.paid = None

    def metrics(self, gpus, records=None, less=0.0):
        records = self.records if records is None else records

        def stats(values):
            row = _spread(values, (50, 75, 90, 95))
            return (
                {
                    **{key: row[key] for key in ("mean", "p50", "p75", "p90", "p95")},
                    "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
                }
                if row
                else {}
            )

        def seconds(key):
            return [m[key] / 1e3 for _, m, _ in records if m.get(key) and m[key] > 0]

        def rate(per_token, values):
            return {
                **{key: 1 / value for key, value in per_token.items() if key != "std" and value > 0},
                "std": statistics.pstdev([1 / v for v in values]) if len(values) > 1 else 0.0,
            }

        itl = seconds("inter_token_latency")
        per_output = [
            m["request_latency"] / 1e3 / m["output_sequence_length"]
            for _, m, _ in records
            if (m.get("request_latency") or 0) > 0 and (m.get("output_sequence_length") or 0) > 0
        ]
        latency = {
            "ttft": stats(seconds("time_to_first_token")),
            "e2el": stats(seconds("request_latency")),
            "itl": stats(itl),
            "tpot": stats(itl),
            "intvty": rate(stats(itl), itl) if itl else {},
            "e2e_norm_intvty": rate(stats(per_output), per_output) if per_output else {},
        }
        ends = sorted(end for (_, _, end), _, _ in records)
        counts, cursor, moment = [], 0, ends[0]
        while moment + 1.0 <= ends[-1]:
            upto = cursor
            while upto < len(ends) and ends[upto] < moment + 1.0:
                upto += 1
            counts.append(float(upto - cursor))
            cursor, moment = upto, moment + 1.0
        tokens = {
            name: [int(m[key]) for _, m, _ in records if m.get(key) is not None]
            for name, key in (("input", "input_sequence_length"), ("output_actual", "output_sequence_length"))
        }
        duration = (
            max(end for (_, _, end), _, _ in records) - min(start for (start, _, _), _, _ in records) - less
        )
        rates = {
            name: sum(tokens[key]) / duration
            for name, key in (("input", "input"), ("output", "output_actual"))
        }
        rates["total"] = rates["input"] + rates["output"]
        return _rounded(
            {
                "qps": {"window_seconds": 1.0, "samples": len(counts), **stats(counts)},
                "latency": latency,
                "tokens": {name: stats(values) for name, values in tokens.items()},
                "throughput": {
                    **{name: {"tokens_per_second": value} for name, value in rates.items()},
                    "duration_seconds": duration,
                    "per_gpu": {f"{name}_tput_tps": value / gpus for name, value in rates.items()}
                    if gpus
                    else {},
                },
            }
        )

    def concurrency(self):
        edges = sorted([(start, 1) for start, _ in self.every] + [(end, -1) for _, end in self.every])
        level, last, held = 0, self.start, collections.Counter()
        for moment, step in edges:
            held[level] += moment - last
            level, last = level + step, moment
        whole = max(self.end - self.start, 1e-9)
        command = self.found["command"].read_text() if self.found["command"] else ""
        configured = re.search(r"--concurrency[ =](\d+)", command)
        trees, busy = collections.defaultdict(list), 0.0
        for (start, _, end), _, meta in self.records:
            trees[meta.get("root_correlation_id") or meta.get("conversation_id")].append((start, end))
        for spans in trees.values():
            reached = spans[0][0]
            for start, end in sorted(spans):
                busy += max(0.0, end - max(start, reached))
                reached = max(reached, end)
        aggregate = json.loads(self.found["aggregate"].read_text()) if self.found["aggregate"] else {}
        aiperf = aggregate.get("effective_concurrency")
        phase = next(
            (
                phase
                for phase in (aggregate.get("input_config") or {}).get("phases", [])
                if phase.get("kind") == "profiling"
            ),
            {},
        )
        configured = int(configured[1]) if configured else phase.get("concurrency")
        pacing = {key: phase.get(key) for key in ("type", "timing_mode", "system_idle_gap_cap_seconds")}
        if not phase and any(meta.get("source_trace_id") for _, _, meta in self.records):
            pacing["timing_mode"] = "agentic_replay"
        return {
            "configured": configured,
            "pacing": pacing,
            "effective": round(sum(level * time for level, time in held.items()) / whole, 3),
            "share_of_time_at": {str(level): round(time / whole, 4) for level, time in sorted(held.items())},
            "lane_busy_share": round(min(1.0, busy / (configured * whole)), 4) if configured else None,
            "session_trees": len(trees),
            "aiperf_effective_concurrency": aiperf,
        }

    def requests(self, stalls=()):
        def row(times, m, meta):
            return {
                "x_request_id": meta.get("x_request_id"),
                "conversation_id": meta.get("conversation_id"),
                "turn_index": meta.get("turn_index"),
                "start_s": round(times[0] - self.start, 3),
                "input_tokens": m.get("input_sequence_length"),
                "cached_tokens": m.get("usage_prompt_cache_read_tokens"),
                "output_tokens": m.get("output_sequence_length"),
                "ttft_ms": round(m.get("time_to_first_token") or 0.0, 1),
                "e2el_ms": round(m.get("request_latency") or 0.0, 1),
                "itl_ms": m.get("inter_token_latency") and round(m["inter_token_latency"], 3),
            }

        def tails(records):
            keys = (
                ("ttft_ms", "time_to_first_token"),
                ("e2el_ms", "request_latency"),
                ("itl_ms", "inter_token_latency"),
                ("input_tokens", "input_sequence_length"),
                ("output_tokens", "output_sequence_length"),
                ("cached_tokens", "usage_prompt_cache_read_tokens"),
            )
            return {
                name: _rounded(_spread([m[key] for _, m, _ in records if m.get(key) is not None]), 3)
                for name, key in keys
            }

        turns = collections.defaultdict(list)
        for record in self.records:
            turn = record[2].get("turn_index")
            turns[
                "unknown"
                if turn is None
                else "0"
                if turn == 0
                else "1-4"
                if turn < 5
                else "5-19"
                if turn < 20
                else "20+"
            ].append(record)
        sessions = collections.Counter(meta.get("conversation_id") for _, _, meta in self.records)
        queued, live = {}, []
        for index in sorted(range(len(self.records)), key=lambda index: self.records[index][0]):
            start, first, _ = self.records[index][0]
            ahead = [moment for moment, sent in live if moment > start and start - sent >= 0.1]
            queued[index] = round(1e3 * (min(first, max(ahead)) - start), 1) if ahead else 0.0
            live = [span for span in live if span[0] > start] + [(first, start)]
        rows = [
            [
                round(start - self.start, 3),
                m.get("time_to_first_token"),
                m.get("request_latency"),
                m.get("inter_token_latency"),
                m.get("output_sequence_length"),
                len(m["inter_chunk_latency"]) if isinstance(m.get("inter_chunk_latency"), list) else None,
                self.tree[index],
                any(start < to and end > begin for begin, to in stalls),
                meta.get("conversation_id"),
                meta.get("turn_index"),
                m.get("input_sequence_length"),
                m.get("usage_prompt_cache_read_tokens"),
                *paid,
                queued[index],
            ]
            for index, (((start, _, end), m, meta), paid) in enumerate(
                zip(self.records, self.paid or [(None, None)] * len(self.records))
            )
        ]
        waited = sum(m.get("time_to_first_token") or 0.0 for _, m, _ in self.records)
        return {
            "count": len(self.records),
            "tails": tails(self.records),
            "turns": {
                name: tails(turns[name]) for name in ("0", "1-4", "5-19", "20+", "unknown") if turns[name]
            },
            "sessions": {
                "count": len(sessions),
                "requests_per_session": _rounded(_spread(list(sessions.values())), 2),
            },
            "slowest": {
                name: [
                    row(*record)
                    for record in sorted(self.records, key=lambda record: -(record[1].get(key) or 0.0))[:10]
                ]
                for name, key in (("ttft", "time_to_first_token"), ("itl", "inter_token_latency"))
            },
            "queueing": {
                "requests": sum(value > 0 for value in queued.values()),
                "ms": round(sum(queued.values()), 1),
                "share_of_ttft": round(sum(queued.values()) / max(waited, 1e-9), 5),
            },
            "columns": [
                "start_s",
                "ttft_ms",
                "e2el_ms",
                "itl_ms",
                "output_tokens",
                "gaps",
                "tree",
                "profiled",
                "session",
                "turn",
                "input_tokens",
                "cached_tokens",
                "compile_ttft_ms",
                "compile_gen_ms",
                "queued_ms",
            ],
            "rows": rows,
        }

    def slices(self, seconds):
        count = max(1, int((self.end - self.start) / seconds + 0.999))
        rows = [
            {
                "t_s": round(index * seconds, 3),
                "in_flight": 0.0,
                "started": 0,
                "completed": 0,
                "input_tps": 0.0,
                "output_tps": 0.0,
                "ttft": [],
                "itl": [0.0, 0.0],
            }
            for index in range(count)
        ]

        def cover(begin, end):
            first, last = int((begin - self.start) / seconds), int((end - self.start) / seconds)
            for index in range(max(0, first), min(count, last + 1)):
                low = self.start + index * seconds
                overlap = min(end, low + seconds) - max(begin, low)
                if overlap > 0:
                    yield rows[index], overlap

        for begin, end in self.every:
            for row, overlap in cover(begin, end):
                row["in_flight"] += overlap / seconds
        for (start, first, end), m, _ in self.records:
            place = lambda moment: rows[min(count - 1, int((moment - self.start) / seconds))]
            place(start)["started"] += 1
            place(end)["completed"] += 1
            place(first)["input_tps"] += (m.get("input_sequence_length") or 0) / seconds
            place(first)["ttft"].append(m.get("time_to_first_token") or 0.0)
            for row, overlap in cover(first, end):
                made = (m.get("output_sequence_length") or 0) * overlap / max(end - first, 1e-9)
                row["output_tps"] += made / seconds
                if m.get("inter_token_latency"):
                    row["itl"] = [row["itl"][0] + made * m["inter_token_latency"], row["itl"][1] + made]
        for row in rows:
            ttft, (weighted, made) = sorted(row.pop("ttft")), row.pop("itl")
            row.update(
                {
                    "in_flight": round(row["in_flight"], 3),
                    "input_tps": round(row["input_tps"], 1),
                    "output_tps": round(row["output_tps"], 1),
                    "ttft_ms_p50": round(ttft[len(ttft) // 2], 1) if ttft else None,
                    "ttft_ms_max": round(ttft[-1], 1) if ttft else None,
                    "itl_ms": round(weighted / made, 3) if made else None,
                }
            )
        served = [row for row in rows if row["in_flight"] >= 0.5]
        worst = {
            "itl_ms": sorted((r for r in rows if r["itl_ms"]), key=lambda r: -r["itl_ms"])[:3],
            "ttft_ms_p50": sorted((r for r in rows if r["ttft_ms_p50"]), key=lambda r: -r["ttft_ms_p50"])[:3],
            "output_tps": sorted(served, key=lambda r: r["output_tps"])[:3],
        }
        return rows, {name: [row["t_s"] for row in found] for name, found in worst.items()}

    def server(self, seconds, rows):
        if not self.found["server metrics"]:
            return None
        path = self.found["server metrics"]
        export = json.loads((gzip.open if path.suffix == ".gz" else open)(path, "rt").read())
        table = {"phase": export.get("metrics_phase"), "histograms": {}, "counters": {}, "gauges": {}}
        for name, metric in sorted(export.get("metrics", {}).items()):
            for series in metric.get("series", []):
                labels = series.get("labels") or {}
                shared = [s.get("labels") or {} for s in metric["series"]]
                varying = [key for key in sorted(labels) if len({other.get(key) for other in shared}) > 1]
                key = name + ("{" + ",".join(f"{k}={labels[k]}" for k in varying) + "}" if varying else "")
                stats = series.get("stats") or {}
                if metric.get("type") == "histogram":
                    if not stats.get("count"):
                        continue
                    table["histograms"][key] = {
                        "count": stats["count"],
                        "mean": stats.get("avg"),
                        **{f"p{point}": stats.get(f"p{point}_estimate") for point in (50, 90, 95, 99)},
                        "buckets": series.get("buckets"),
                    }
                    moved = [
                        (piece["start_ns"], piece.get("avg"))
                        for piece in series.get("timeslices", [])
                        if piece.get("count")
                    ]
                elif metric.get("type") == "counter":
                    if not stats.get("total"):
                        continue
                    table["counters"][key] = {"total": stats["total"], "per_s": stats.get("rate")}
                    moved = [(piece["start_ns"], piece.get("rate")) for piece in series.get("timeslices", [])]
                else:
                    if stats.get("min") == stats.get("max"):
                        if stats.get("max"):
                            table["gauges"][key] = {"value": stats["max"]}
                        continue
                    table["gauges"][key] = {
                        field: stats.get(field) for field in ("avg", "min", "max", "p50", "p95")
                    }
                    moved = [(piece["start_ns"], piece.get("avg")) for piece in series.get("timeslices", [])]
                sums = collections.defaultdict(list)
                for moment, value in moved:
                    index = int((moment / 1e9 - self.start) / seconds)
                    if value is not None and 0 <= index < len(rows):
                        sums[index].append(value)
                for index, values in sums.items():
                    rows[index].setdefault("server", {})[key] = round(statistics.mean(values), 6)
        return table

    def compilations(self, manifest, seconds, rows):
        listing = manifest.get("compiled")
        if not listing:
            return None
        spans = []
        for first, last, _ in sorted(listing["files"]):
            if spans and first <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], last)
            else:
                spans.append([first, last])

        def inside(begin, end, within=None):
            return sum(
                max(0.0, min(end, to) - max(begin, since))
                for since, to in spans
                if within is None or since < within[1] and to > within[0]
            )

        phase = [span for span in spans if span[1] > self.start and span[0] < self.end]
        files = [row for row in listing["files"] if self.start < row[1] and row[0] < self.end]
        self.paid = [
            (round(1e3 * inside(start, first), 1), round(1e3 * inside(first, end), 1))
            for (start, first, end), _, _ in self.records
        ]
        for row in rows:
            row["compiling_s"] = round(inside(self.start + row["t_s"], self.start + row["t_s"] + seconds), 3)
        met = [(paid, m) for paid, (_, m, _) in zip(self.paid, self.records) if sum(paid)]
        waited = [m.get("time_to_first_token") or 0.0 for _, m, _ in self.records]
        quarter = (self.end - self.start) / 4
        early = [span for span in spans if span[1] <= self.start]
        return {
            "roots": listing["roots"],
            "listed_to_s": round(manifest["taken_at_unix"] - self.start, 3),
            "before_phase": {
                "files": sum(row[1] <= self.start for row in listing["files"]),
                "seconds": round(sum(to - since for since, to in early), 3),
            },
            "files": len(files),
            "bursts": len(phase),
            "seconds": round(inside(self.start, self.end), 3),
            "share_of_phase": round(inside(self.start, self.end) / (self.end - self.start), 5),
            "kernels": dict(collections.Counter(row[2].rpartition("/")[2] for row in files).most_common(12)),
            "quarters": [
                sum(
                    self.start + index * quarter < row[1] <= self.start + (index + 1) * quarter
                    for row in files
                )
                for index in range(4)
            ],
            "last_s": round(phase[-1][1] - self.start, 3) if phase else None,
            "quiet_s": round(self.end - phase[-1][1], 3) if phase else None,
            "events": [
                {
                    "from_s": round(since - self.start, 3),
                    "to_s": round(to - self.start, 3),
                    "files": sum(since <= row[1] <= to for row in files),
                    "names": sorted({row[2].rpartition("/")[2] for row in files if since <= row[1] <= to}),
                }
                for since, to in phase
            ],
            "requests": {
                "met": len(met),
                "of": len(self.records),
                "first_token_ms": round(sum(paid[0] for paid, _ in met), 1),
                "generation_ms": round(sum(paid[1] for paid, _ in met), 1),
                "share_of_ttft": round(sum(paid[0] for paid, _ in met) / max(sum(waited), 1e-9), 5),
                "share_of_their_ttft": round(
                    sum(paid[0] for paid, _ in met)
                    / max(sum(m.get("time_to_first_token") or 0.0 for paid, m in met if paid[0]), 1e-9),
                    5,
                ),
                "ttft_ms_met": _rounded(
                    _spread([m.get("time_to_first_token") or 0.0 for paid, m in met if paid[0]]), 1
                ),
                "ttft_ms_others": _rounded(
                    _spread(
                        [
                            m.get("time_to_first_token") or 0.0
                            for paid, (_, m, _) in zip(self.paid, self.records)
                            if not paid[0]
                        ]
                    ),
                    1,
                ),
            },
        }

    def replay(self, corpus):
        config = (json.loads(self.found["aggregate"].read_text()) if self.found["aggregate"] else {}).get(
            "input_config"
        ) or {}
        phase = next((phase for phase in config.get("phases", []) if phase.get("kind") == "profiling"), {})
        dataset = next(iter(config.get("datasets", [])), {})
        command = self.found["command"].read_text() if self.found["command"] else ""
        asked = {
            flag: re.search(rf"--{flag}[ =]([\d.]+)", command)
            for flag in ("max-context-length", "benchmark-duration", "concurrency")
        }
        limit = (
            dataset.get("max_context_length")
            or asked["max-context-length"]
            and float(asked["max-context-length"][1])
        )
        lanes = phase.get("concurrency") or asked["concurrency"] and int(asked["concurrency"][1])
        sent, trace = collections.defaultdict(dict), {}
        for row, (tree, (_, _, meta)) in enumerate(zip(self.tree, self.records)):
            sent[tree][(meta.get("source_outer_idx"), meta.get("source_inner_idx"))] = row
            trace[tree] = meta.get("source_trace_id")
        waiting = collections.defaultdict(list)
        for tree in sorted(trace):
            waiting[trace[tree]].append(tree)
        trees, later = [], 0
        with open(corpus) as lines:
            for line in lines:
                if not waiting and later >= 4 * len(self.records):
                    break
                record = json.loads(line)
                flat = []
                for outer, request in enumerate(record["requests"]):
                    for inner, part in enumerate(request.get("requests") or [None]):
                        one = part or request
                        if "in" in one:
                            flat.append(
                                (
                                    one["t"],
                                    one.get("api_time") or 0.0,
                                    one["in"],
                                    one["out"],
                                    outer,
                                    inner if part else None,
                                )
                            )
                if not flat or limit and any(row[2] + row[3] > limit for row in flat):
                    continue
                for tree in waiting.pop(record["id"], [None]):
                    rows = sent.get(tree, {})
                    mine = [row for row in flat if (row[4], row[5]) in rows]
                    since = min((row[0] for row in mine), default=0.0)
                    live = [row for row in flat if row[0] >= since]
                    place = {
                        (row[4], row[5]): number
                        for number, row in enumerate(row for row in live if (row[4], row[5]) not in rows)
                    }
                    side, main = set(), []
                    for row in sorted(row for row in live if row[5] is None):
                        if any(other[0] <= row[0] < other[0] + other[1] for other in main):
                            side.add(row[4])
                        else:
                            main.append(row)
                    left = []
                    for row in live:
                        begin, took, tokens_in, out, outer, inner = row
                        if (outer, inner) in rows:
                            continue
                        earlier = [other for other in live if other is not row and other[0] <= begin]
                        before = [
                            other
                            for other in earlier
                            if other[4] == outer and other[5] is not None and inner and other[5] < inner
                        ]
                        flying = [
                            other
                            for other in earlier
                            if other[5] is None
                            and begin < other[0] + other[1]
                            and (inner is not None or other[4] not in side)
                        ]
                        beside = (
                            [
                                other
                                for other in earlier
                                if other[5] is None
                                and other[4] in side
                                and flying
                                and max(flying)[0] <= other[0] + other[1] <= begin
                            ]
                            if outer in side
                            else []
                        )
                        ended = [
                            other
                            for other in earlier
                            if other[0] + other[1] <= begin and (other[5] is not None or other[4] not in side)
                        ]
                        if before:
                            on, after = max(before, key=lambda other: other[5]), "end"
                        elif beside:
                            on, after = max(beside, key=lambda other: other[0] + other[1]), "end"
                        elif flying:
                            on, after = max(flying), "start"
                        elif ended:
                            on, after = max(ended, key=lambda other: other[0] + other[1]), "end"
                        else:
                            on, after = None, "start"
                        key = on and (on[4], on[5])
                        left.append(
                            [
                                round(begin, 3),
                                round(took, 3),
                                tokens_in,
                                out,
                                None if on is None else -rows[key] - 1 if key in rows else place[key],
                                after,
                                round(
                                    max(
                                        0.0,
                                        begin
                                        - (
                                            since
                                            if on is None
                                            else on[0] + (on[1] if after == "end" else 0.0)
                                        ),
                                    ),
                                    3,
                                ),
                            ]
                        )
                    later += len(left) if tree is None else 0
                    trees.append(
                        {
                            "trace": record["id"],
                            "tree": tree,
                            "initial": tree is not None,
                            "seen_to": round(max(row[0] + row[1] for row in mine), 3) if mine else None,
                            "left": left,
                            "unsent": 0,
                            "after_s": 0.0,
                        }
                    )
        if not any(row["tree"] is not None for row in trees):
            sys.exit(
                f"read_run: {corpus} holds none of the traces this run replayed: another dataset, or the "
                "records name no trace"
            )
        last = max(number for number, row in enumerate(trees) if row["tree"] is not None)
        passed = [row["trace"] for row in trees[:last] if row["tree"] is None]
        trees = [row for number, row in enumerate(trees) if row["tree"] is not None or number > last]
        span = {}
        for tree, ((start, _, end), _, _) in zip(self.tree, self.records):
            span[tree] = (
                min(span.get(tree, (start, end))[0], start),
                max(span.get(tree, (start, end))[1], end),
            )
        for row in trees:
            if row["tree"] is None:
                continue
            ended = [
                other
                for other in trees
                if other["tree"] not in (None, row["tree"])
                and 0 <= span[row["tree"]][0] - span[other["tree"]][1] <= 1.0
            ]
            if ended:
                gone = max(ended, key=lambda other: span[other["tree"]][1])
                gone["unsent"], gone["left"] = gone["unsent"] + len(gone["left"]), []
                row["after_s"] = round(max(0.0, span[row["tree"]][0] - span[gone["tree"]][1]), 3)
                row["initial"] = False
        return {
            "corpus": corpus.name,
            "dataset": dataset.get("dataset"),
            "context_limit": limit,
            "lanes": lanes,
            "duration_s": phase.get("duration")
            or asked["benchmark-duration"]
            and float(asked["benchmark-duration"][1]),
            "grace_s": phase.get("grace_period"),
            "idle_cap_s": {
                "system": phase.get("system_idle_gap_cap_seconds"),
                "tree": dataset.get("trace_idle_gap_cap_seconds"),
            },
            "not_found": sorted(waiting),
            "passed_over": passed,
            "trees": trees,
        }

    def window(self, path):
        window = json.loads(path.read_text())
        begin = window.get("started_at_unix") or (
            window["ended_at_unix"]
            - window["wall_s"]
            - ((window.get("profile") or {}).get("export_s") or 0.0)
        )
        end, rows = begin + window["wall_s"], []
        for (start, first, finish), m, meta in self.records:
            if start < end and finish > begin:
                span = max(min(finish, end) - max(start, begin), 1e-9)
                rows.append(
                    {
                        "x_request_id": meta.get("x_request_id"),
                        "turn_index": meta.get("turn_index"),
                        "input_tokens": m.get("input_sequence_length"),
                        "cached_tokens": m.get("usage_prompt_cache_read_tokens"),
                        "output_tokens": m.get("output_sequence_length"),
                        "ttft_ms": round(m.get("time_to_first_token") or 0.0, 1),
                        "itl_ms": m.get("inter_token_latency") and round(m["inter_token_latency"], 3),
                        "in_window_s": round(span, 3),
                        "waiting_for_first_token_s": round(max(0.0, min(first, end) - max(start, begin)), 3),
                        "first_token_in_window": begin <= first < end,
                    }
                )
        return {
            "window": str(path),
            "profiled": window.get("profiled"),
            "from_s": round(begin - self.start, 3),
            "to_s": round(end - self.start, 3),
            "stalled_to_s": round(
                end - self.start + ((window.get("profile") or {}).get("export_s") or 0.0), 3
            ),
            "in_flight": round(sum(r["in_window_s"] for r in rows) / window["wall_s"], 3),
            "requests": rows,
        }


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path, help="the run's result directory")
    parser.add_argument(
        "--result", type=Path, help="the result JSON, when the run wrote it outside the directory"
    )
    parser.add_argument(
        "--slice", type=float, default=30.0, help="seconds per time slice (default: %(default)s)"
    )
    parser.add_argument(
        "--gpus", type=int, help="GPUs serving, for per-GPU throughput; default: the result JSON's"
    )
    parser.add_argument(
        "--window", action="append", type=Path, default=[], help="a window.json to join; repeat"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="describe_server.py --output, taken when the run has ended: the kernels compiled meanwhile",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        help="the replayed dataset's traces.jsonl: what the replay holds beyond this run",
    )
    parser.add_argument("--output", type=Path, help="write the document here as JSON")
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error(f"not a directory: {args.directory}")
    for path in (args.result, args.manifest, args.corpus):
        if path and not path.is_file():
            parser.error(f"file not found: {path}")
    run = Run(args.directory, args.result)
    reported = json.loads(run.found["result"].read_text()) if run.found["result"] else {}
    computed = run.metrics(args.gpus or reported.get("num_gpus"))
    apart = []

    def compare(ours, theirs, path):
        if isinstance(ours, dict) and isinstance(theirs, dict):
            for key in ours.keys() & theirs.keys():
                compare(ours[key], theirs[key], f"{path}.{key}")
        elif (
            isinstance(ours, (int, float))
            and isinstance(theirs, (int, float))
            and max(abs(ours), abs(theirs)) > 0
        ):
            apart.append((abs(ours - theirs) / max(abs(ours), abs(theirs)), path.lstrip(".")))

    compare(computed, reported.get("request_metrics", {}), "")
    rows, worst = run.slices(args.slice)
    compiled = run.compilations(
        json.loads(args.manifest.read_text()) if args.manifest else {}, args.slice, rows
    )
    windows = [run.window(path) for path in args.window]
    stalls = [
        (run.start + row["from_s"], run.start + row["stalled_to_s"]) for row in windows if row["profiled"]
    ]
    quiet = [
        record
        for record in run.records
        if not any(record[0][0] < to and record[0][2] > begin for begin, to in stalls)
    ]
    if stalls:
        run.accounting["records_outside_profiling"] = len(quiet)
    document = {
        "directory": str(args.directory),
        "sources": {name: path.name if path else None for name, path in run.found.items()},
        "absent": {name: Run.GIVES[name] for name, path in run.found.items() if not path},
        "measured_phase": {"start_unix": round(run.start, 3), "seconds": round(run.end - run.start, 3)},
        "accounting": dict(run.accounting),
        "agentx_metrics": {
            "computed": computed,
            "reported": reported.get("request_metrics"),
            "largest_difference": max(apart, default=None)
            and {"relative": round(max(apart)[0], 6), "at": max(apart)[1], "compared": len(apart)},
            "outside_profiling": run.metrics(
                args.gpus or reported.get("num_gpus"),
                quiet,
                sum(
                    max(
                        0.0,
                        min(to, max(record[0][2] for record in quiet))
                        - max(begin, min(record[0][0] for record in quiet)),
                    )
                    for begin, to in stalls
                ),
            )
            if stalls and len(quiet) > 1
            else None,
        },
        "concurrency": run.concurrency(),
        "requests": run.requests(stalls),
        "server_metrics": run.server(args.slice, rows),
        "slice_seconds": args.slice,
        "worst_slices": worst,
        "slices": rows,
        "windows": windows,
        "compilations": compiled,
        "replay": run.replay(args.corpus) if args.corpus else None,
    }
    if args.output:
        args.output.write_text(json.dumps(document, indent=1) + "\n")
    latency, load = computed["latency"], document["concurrency"]
    print(
        f"== {args.directory}: {run.accounting['records_profiled']} requests over {run.end - run.start:.0f} s of "
        f"the measured phase ({run.accounting['records_warmup_dropped']} warm-up and "
        f"{run.accounting['records_error_dropped']} failed left out)"
    )
    for name, gives in document["absent"].items():
        print(f"absent: {name} ({Run.FILES[name]}): {gives}")
    for name in ("ttft", "e2el", "itl"):
        print(f"{name:5} s  " + "  ".join(f"{key} {value}" for key, value in latency[name].items()))
    print(
        "tokens/s  "
        + "  ".join(
            f"{name} {row['tokens_per_second']:.1f}"
            for name, row in computed["throughput"].items()
            if isinstance(row, dict) and "tokens_per_second" in row
        )
        + f"; qps mean {computed['qps'].get('mean')}"
    )
    if document["agentx_metrics"]["largest_difference"]:
        gap = document["agentx_metrics"]["largest_difference"]
        print(
            f"against the result JSON: {gap['compared']} numbers, the largest difference {gap['relative']:.4%} "
            f"({gap['at']})"
        )
    quiet = document["agentx_metrics"]["outside_profiling"]
    if quiet:
        print(
            f"outside profiling ({run.accounting['records_outside_profiling']} requests, none in flight during a "
            "profiled window or its export): "
            + "  ".join(
                f"{name} mean {quiet['latency'][name]['mean']} p95 {quiet['latency'][name]['p95']}"
                for name in ("ttft", "e2el", "itl")
            )
            + f"  output {quiet['throughput']['output']['tokens_per_second']:.1f} tokens/s"
        )
    print(
        f"concurrency: configured {load['configured']}, effective {load['effective']}; share of time at "
        + ", ".join(f"{level}: {share:.0%}" for level, share in load["share_of_time_at"].items())
        + (
            f"; the lanes' session trees had a request in flight {load['lane_busy_share']:.0%} of the time"
            if load["lane_busy_share"] is not None
            else ""
        )
    )
    tails = document["requests"]["tails"]
    print(
        "tails     "
        + "  ".join(
            f"{name} p50 {tails[name]['p50']:.0f} p99 {tails[name]['p99']:.0f} max {tails[name]['max']:.0f}"
            for name in ("ttft_ms", "e2el_ms", "itl_ms")
            if tails[name]
        )
    )
    print(
        f"worst {args.slice:.0f} s slices (seconds into the measured phase): "
        + "; ".join(f"{name} at {', '.join(f'{t:.0f}' for t in found)}" for name, found in worst.items())
    )
    if compiled:
        met = compiled["requests"]
        print(
            f"compiled in the measured phase: {compiled['files']} file(s) of machine code in {compiled['bursts']} "
            f"burst(s), {compiled['seconds']} s by their stages' files ({compiled['share_of_phase']:.2%} of the "
            f"phase); per quarter {compiled['quarters']}"
            + (
                f"; the last at {compiled['last_s']:.0f} s, {compiled['quiet_s']:.0f} s before the end"
                if compiled["bursts"]
                else ""
            )
            + f"; before the phase {compiled['before_phase']['files']} file(s), "
            f"{compiled['before_phase']['seconds']} s; listed to {compiled['listed_to_s']:.0f} s"
            + (
                ""
                if compiled["listed_to_s"] >= run.end - run.start
                else ": the listing ends before the phase does, take the manifest again when the run has ended"
            )
        )
        print(
            f"compilations met {met['met']} of {met['of']} requests: {met['first_token_ms']} ms of their time to "
            f"first token, {met['share_of_ttft']:.1%} of all time to first token and "
            f"{met['share_of_their_ttft']:.1%} of theirs; {met['generation_ms']} ms of their generation"
            + (
                f"; time to first token {met['ttft_ms_met']['mean']} ms for those that met one, "
                f"{met['ttft_ms_others']['mean']} ms for the others"
                if met["ttft_ms_met"] and met["ttft_ms_others"]
                else ""
            )
        )
    queueing = document["requests"]["queueing"]
    print(
        f"first tokens that waited behind an earlier request's: {queueing['requests']} of "
        f"{document['requests']['count']} requests, {queueing['ms'] / 1e3:.1f} s, {queueing['share_of_ttft']:.1%} of "
        "all time to first token"
    )
    if document["replay"]:
        plan = document["replay"]
        began = [row for row in plan["trees"] if row["tree"] is not None]
        print(
            f"replay ({plan['corpus']}, context limit {plan['context_limit']}, {plan['lanes']} lanes, "
            f"{plan['duration_s']} s): {len(began)} session trees begun, {sum(len(row['left']) for row in began)} "
            f"of their requests not sent yet; {len(plan['trees']) - len(began)} trees after them listed, "
            f"{sum(len(row['left']) for row in plan['trees'] if row['tree'] is None)} requests"
            + (f"; NOT IN THE CORPUS: {', '.join(plan['not_found'])}" if plan["not_found"] else "")
        )
    for window in document["windows"]:
        print(
            f"window {window['window']}: {window['from_s']:.0f} to {window['to_s']:.0f} s, "
            f"{len(window['requests'])} requests, {window['in_flight']} in flight on average, "
            f"{sum(r['first_token_in_window'] for r in window['requests'])} first tokens"
        )


if __name__ == "__main__":
    main()
