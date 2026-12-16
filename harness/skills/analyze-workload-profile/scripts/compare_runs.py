USAGE = """The measured change between the two sides of one experiment.

Usage: compare_runs.py --baseline RUN [RUN ...] --candidate RUN [RUN ...] [--prediction prediction.json]
           [--screen SECONDS] [--output comparison.json]

Each RUN is one unprofiled run of the same replay: run.json as read_run.py wrote it, or the run's result
directory, which is read with the read_run.py beside this script (run.json is written into it). The baseline
runs are the A/A: give every run of the unchanged server, the more the better, since their range is the
yardstick of every verdict below. Nothing is typed by hand: samples, work counts and the prediction are read.

work        the equal-work gate. Per run: requests, errors, tokens per request and the cache-hit share (cached
            over input tokens as the client reports them, else what the server counted over the run). The replay
            is a closed loop over a fixed corpus for a fixed time, so a faster server completes more requests
            and totals need not match; what must match is the work of the requests both sides ran. Requests
            are matched by session and turn: `matched` is the share of the shorter run found in the other, and
            the matched requests must carry the same input and output tokens (within 1% and 2%, or the
            baseline's own range between its runs if that is wider) and the same cache-hit share (within 2
            points, or the baseline's range). `fail` names what differs; `unknown` when the runs carry no
            request identity (a run.json written by an older read_run.py)
metrics     AgentX's metrics, one value per run as InferenceX computes them, and latency.ttft_own, which is
            not one of them: the time to first token less what a request spent behind an earlier one that still
            waited for its own first token (read_run.py's queued_ms). Which requests meet differs between two
            runs of one server, so latency.ttft spreads by it and ttft_own does not. Per metric the baseline's median
            and spread (range over median: the A/A), the candidate's median as a ratio of it with the range of
            its runs, `separated` when every candidate run lies outside the baseline's range on one side
            (`chance` is how often runs that differ in nothing would: a third with one run against five, under
            1% with five against five), and
            `matched`: the same statistic over the requests both runs completed, as the median over every
            pair of a candidate and a baseline run, with `matched_aa`, the widest such ratio between two
            baseline runs. The whole-run value is what the benchmark reports; the matched one is the change at
            equal work, and the two differ when the faster side went on to other requests
prediction  --prediction (predict_gain.py --experiment): per predicted metric the ratio [near, middle, far] of
            the expectation, or of the bound when no speedup had evidence, and whether the measured ratio is
            inside it, widened by the spread: the ratio at equal work for a latency, since a prediction is the
            baseline's own requests made faster, the whole run's for a rate. A bound alone is a limit: inside
            means between no change and the bound. `experiment` scores the metric the prediction declared
            with predict_gain.py's verdicts (held, within the bound, fell short, exceeded, beyond the bound,
            not separable, regressed) and
            `realized`, the part of the bound's gain that was measured
screen      --screen SECONDS: the same matched comparison over the requests that started in the first SECONDS
            of the measured phase only, so that two runs of a few minutes screen a change before the full
            replays are spent on it. `aa` is the statistic between baseline runs, its own error: a change is
            `seen` when every candidate pair lies outside it. A screen does not replace the full runs: the
            first minutes hold the corpus's first turns, not the run's mix
"""

import argparse
import itertools
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

STATS = ("mean", "p50", "p75", "p90", "p95")
LATENCY = {
    "ttft": ("ttft_ms", False),
    "e2el": ("e2el_ms", False),
    "itl": ("itl_ms", False),
    "tpot": ("itl_ms", False),
    "intvty": ("itl_ms", False),
    "e2e_norm_intvty": ("e2el_ms", True),
    "ttft_own": ("own_ms", False),
}


class Comparison:
    def __init__(self, baseline, candidate):
        self.sides = {}
        for side, paths in (("baseline", baseline), ("candidate", candidate)):
            self.sides[side] = []
            for path in paths:
                if path.is_dir():
                    made = subprocess.run(
                        [
                            sys.executable,
                            str(Path(__file__).with_name("read_run.py")),
                            str(path),
                            "--output",
                            str(path / "run.json"),
                        ],
                        capture_output=True,
                        text=True,
                    )
                    if made.returncode:
                        sys.exit(f"compare_runs: read_run.py failed on {path}: {made.stderr.strip()[-300:]}")
                    path = path / "run.json"
                run = json.loads(path.read_text())
                metrics = {}

                def flatten(value, name, metrics=metrics):
                    for key, item in value.items() if isinstance(value, dict) else ():
                        flatten(item, f"{name}.{key}" if name else key)
                    last = name.rpartition(".")[2]
                    if (
                        isinstance(value, (int, float))
                        and (last in STATS or last.endswith(("_per_second", "_tps")))
                        and (name == "qps.mean" or not name.startswith("qps."))
                    ):
                        metrics[name] = value

                flatten(
                    {
                        key: value
                        for key, value in run["agentx_metrics"]["computed"].items()
                        if key != "tokens"
                    },
                    "",
                )
                names = run["requests"].get("columns", [])
                rows = [dict(zip(names, row)) for row in run["requests"].get("rows", [])]
                for row in rows if "queued_ms" in names else ():
                    row["own_ms"] = (row["ttft_ms"] or 0.0) - (row["queued_ms"] or 0.0)
                own = [row["own_ms"] / 1e3 for row in rows if row.get("own_ms") and row["own_ms"] > 0]
                metrics.update(
                    {f"latency.ttft_own.{stat}": round(self.statistic(own, stat), 5) for stat in STATS}
                    if own
                    else {}
                )
                known = bool(rows) and all(row.get("session") is not None for row in rows)
                reported = [row for row in rows if row.get("cached_tokens") is not None]
                server = run.get("server_metrics") or {}
                cache = None
                if reported:
                    cache = sum(row["cached_tokens"] for row in reported) / max(
                        sum(row["input_tokens"] or 0 for row in reported), 1
                    )
                else:
                    sums = {
                        kind: next(
                            (
                                row["count"] * row["mean"]
                                for name, row in server.get("histograms", {}).items()
                                if name.endswith(suffix) and row.get("mean") is not None
                            ),
                            None,
                        )
                        for kind, suffix in (
                            ("all", ":prompt_tokens_histogram"),
                            ("new", ":uncached_prompt_tokens_histogram"),
                        )
                    }
                    totals = {
                        kind: next(
                            (
                                row["total"]
                                for name, row in server.get("counters", {}).items()
                                if name.removesuffix("_total").endswith(suffix)
                            ),
                            None,
                        )
                        for kind, suffix in (("all", ":prompt_tokens"), ("hit", ":prompt_tokens_cached"))
                    }
                    if sums["all"] and sums["new"] is not None:
                        cache = 1 - sums["new"] / sums["all"]
                    elif totals["all"] and totals["hit"] is not None:
                        cache = totals["hit"] / totals["all"]
                count = run["accounting"]["records_profiled"]
                self.sides[side].append(
                    {
                        "run": str(path),
                        "metrics": metrics,
                        "requests": {(row["session"], row["turn"]): row for row in rows} if known else None,
                        "work": {
                            "requests": count,
                            "errors": run["accounting"].get("records_error_dropped", 0),
                            "input_tokens_per_request": round(
                                sum(row.get("input_tokens") or 0 for row in rows) / max(len(rows), 1), 1
                            )
                            if known
                            else None,
                            "output_tokens_per_request": round(
                                sum(row.get("output_tokens") or 0 for row in rows) / max(len(rows), 1), 1
                            ),
                            "cache_hit_share": cache if cache is None else round(cache, 4),
                        },
                    }
                )
        self.names = sorted(
            set.intersection(*(set(run["metrics"]) for runs in self.sides.values() for run in runs))
        )

    @staticmethod
    def statistic(values, stat):
        data = sorted(values)
        if stat == "mean":
            return statistics.mean(data)
        place = (len(data) - 1) * int(stat[1:]) / 100
        low = int(place)
        return data[low] + (place - low) * (data[min(low + 1, len(data) - 1)] - data[low])

    def paired(self, first, second, seconds=None):
        if first["requests"] is None or second["requests"] is None:
            return None
        keys = [
            key
            for key in first["requests"].keys() & second["requests"].keys()
            if seconds is None
            or (first["requests"][key]["start_s"] < seconds and second["requests"][key]["start_s"] < seconds)
        ]
        pool = [
            len([row for row in run["requests"].values() if seconds is None or row["start_s"] < seconds])
            for run in (first, second)
        ]
        found = {"requests": len(keys), "matched": len(keys) / max(min(pool), 1), "ratios": {}}
        for column in ("input_tokens", "output_tokens"):
            sums = [sum(run["requests"][key].get(column) or 0 for key in keys) for run in (first, second)]
            found[column] = sums[1] / sums[0] if sums[0] else None
        for name in self.names:
            kind, _, stat = name.removeprefix("latency.").partition(".")
            if not name.startswith("latency.") or kind not in LATENCY:
                continue
            column, per_token = LATENCY[kind]
            values = []
            for run in (first, second):
                rows = [run["requests"][key] for key in keys]
                picked = [
                    row[column] / (row["output_tokens"] if per_token else 1)
                    for row in rows
                    if (row.get(column) or 0) > 0 and (not per_token or (row.get("output_tokens") or 0) > 0)
                ]
                values.append(self.statistic(picked, stat) if picked else None)
            if values[0] and values[1]:
                ratio = values[1] / values[0]
                found["ratios"][name] = 1 / ratio if "intvty" in kind else ratio
        return found

    def work(self):
        base, other = self.sides["baseline"], self.sides["candidate"]
        within = [pair for pair in (self.paired(a, b) for a, b in itertools.combinations(base, 2)) if pair]
        across = [pair for pair in (self.paired(a, b) for a in base for b in other) if pair]
        reasons = []
        for side, runs in self.sides.items():
            for run in runs:
                if run["work"]["errors"] > 0.01 * max(run["work"]["requests"], 1):
                    reasons.append(
                        f"{run['work']['errors']} failed requests beside {run['work']['requests']} in "
                        f"{run['run']} ({side})"
                    )
        row = {
            "pairs": len(across),
            "matched": None,
            "input_tokens": None,
            "output_tokens": None,
            "aa": {"pairs": len(within), "matched": None, "input_tokens": None, "output_tokens": None},
        }
        if across:
            for name, limit in (("input_tokens", 0.01), ("output_tokens", 0.02)):
                apart = lambda pairs, name=name: max(
                    (abs(pair[name] - 1) for pair in pairs if pair[name]), default=0.0
                )
                row[name], row["aa"][name] = (
                    round(apart(across), 4),
                    round(apart(within), 4) if within else None,
                )
                if row[name] > max(limit, row["aa"][name] or 0.0):
                    reasons.append(
                        f"the matched requests carry {row[name]:.1%} other {name.replace('_', ' ')} "
                        f"(limit {max(limit, row['aa'][name] or 0.0):.1%})"
                    )
            row["matched"] = round(min(pair["matched"] for pair in across), 4)
            row["aa"]["matched"] = round(min(pair["matched"] for pair in within), 4) if within else None
            if row["matched"] < min(0.5, row["aa"]["matched"] or 0.5):
                reasons.append(
                    f"only {row['matched']:.0%} of the shorter run's requests are in the other: the "
                    "sides did not replay the same corpus in the same order"
                )
        shares = [
            [run["work"]["cache_hit_share"] for run in runs if run["work"]["cache_hit_share"] is not None]
            for runs in (base, other)
        ]
        if shares[0] and shares[1]:
            gap = abs(statistics.median(shares[1]) - statistics.median(shares[0]))
            row["cache_hit_share"] = [round(statistics.median(side), 4) for side in shares]
            if gap > max(0.02, max(shares[0]) - min(shares[0])):
                reasons.append(
                    f"cache-hit share {row['cache_hit_share'][1]:.1%} against {row['cache_hit_share'][0]:.1%}"
                )
        verdict = "fail" if reasons else "pass" if across and shares[0] and shares[1] else "unknown"
        if verdict == "unknown":
            reasons.append(
                "the runs carry no request identity: read them again with this version's read_run.py"
                if not across
                else "no cache-hit count on one side: neither the client nor the "
                "server's metrics report cached prompt tokens"
            )
        return {
            "verdict": verdict,
            "reasons": reasons,
            "between": row,
            "runs": {
                side: [{"run": run["run"], **run["work"]} for run in runs]
                for side, runs in self.sides.items()
            },
        }

    def change(self, prediction=None, seconds=None):
        base, other = self.sides["baseline"], self.sides["candidate"]
        within = [
            pair for pair in (self.paired(a, b, seconds) for a, b in itertools.permutations(base, 2)) if pair
        ]
        across = [pair for pair in (self.paired(a, b, seconds) for a in base for b in other) if pair]
        trial = (prediction or {}).get("experiment") or {}
        table = trial.get("expected") or trial.get("bound") or {}
        rows = {}
        for name in self.names:
            before, after = ([run["metrics"][name] for run in runs] for runs in (base, other))
            centre = statistics.median(before)
            if not centre:
                continue
            matched = sorted(pair["ratios"][name] for pair in across if name in pair["ratios"])
            noise = [abs(pair["ratios"][name] - 1) for pair in within if name in pair["ratios"]]
            row = {
                "matched": round(statistics.median(matched), 4) if matched else None,
                "matched_range": [round(matched[0], 4), round(matched[-1], 4)] if matched else None,
                "matched_aa": round(max(noise), 4) if noise else None,
            }
            if seconds is not None:
                if matched:
                    row["seen"] = bool(noise) and (
                        matched[0] - 1 > max(noise) or 1 - matched[-1] > max(noise)
                    )
                    rows[name] = row
                continue
            ratios = sorted(value / centre for value in after)
            spread = (max(before) - min(before)) / centre if len(before) > 1 else None
            row = {
                "baseline": before,
                "candidate": after,
                "median": centre,
                "spread": spread if spread is None else round(spread, 4),
                "ratio": round(statistics.median(ratios), 4),
                "range": [round(ratios[0], 4), round(ratios[-1], 4)],
                "separated": len(before) > 1 and (min(after) > max(before) or max(after) < min(before)),
                "chance": round(2 / math.comb(len(before) + len(after), len(after)), 4),
                **row,
            }
            ends = table.get(name)
            start = (prediction or {}).get("baseline", {}).get("metrics", {}).get(name)
            if ends and start and None not in ends:
                near, middle, far = (value / start for value in ends)
                edges = (near, far) if trial.get("expected") else (1.0, far)
                room = spread or 0.0
                row["predicted"] = [round(near, 4), round(middle, 4), round(far, 4)]
                held = row["ratio"] if row["matched"] is None else row["matched"]
                row["inside"] = min(edges) * (1 - room) <= held <= max(edges) * (1 + room)
            rows[name] = row
        return rows

    def experiment(self, rows, prediction):
        trial = prediction["experiment"]
        name, block = trial["metric"], trial["predicted"]
        if name not in rows:
            sys.exit(f"compare_runs: the prediction declares {name}, which the runs do not all have")
        row = rows[name]
        sign = -1 if any(word in name for word in ("intvty", "throughput", "qps")) else 1
        gain, room = sign * (1 - row["ratio"]), row["spread"] or 0.0
        near, middle, far = (sign * (1 - value) for value in block["ratio"]["bound"])
        hoped = block["ratio"]["expected"] and [sign * (1 - value) for value in block["ratio"]["expected"]]
        if gain < -room:
            verdict = "regressed"
        elif gain > far + room:
            verdict = "beyond the bound"
        elif abs(gain) <= room:
            verdict = "held" if (hoped[0] if hoped else middle) <= room else "not separable"
        elif hoped:
            verdict = (
                "fell short" if gain < hoped[0] - room else "exceeded" if gain > hoped[2] + room else "held"
            )
        else:
            verdict = "within the bound"
        return {
            "metric": name,
            "direction": "lower" if sign == 1 else "higher",
            "findings": block["findings"],
            "measured": row["ratio"],
            "matched": row["matched"],
            "spread": row["spread"],
            "bound": block["ratio"]["bound"],
            "expected": block["ratio"]["expected"],
            "verdict": verdict,
            "realized": round(gain / middle, 4) if middle > 0 and abs(gain) > room else None,
        }


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--baseline", type=Path, nargs="+", required=True, help="run.json or result directory, each"
    )
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--prediction", type=Path, help="predict_gain.py --experiment ... --output, made beforehand"
    )
    parser.add_argument(
        "--screen",
        type=float,
        metavar="SECONDS",
        help="also compare the requests started in the first SECONDS of the measured phase only",
    )
    parser.add_argument("--output", type=Path, help="write the comparison here as JSON")
    args = parser.parse_args()
    for path in [*args.baseline, *args.candidate, args.prediction]:
        if path and not path.exists():
            parser.error(f"not found: {path}")
    prediction = json.loads(args.prediction.read_text()) if args.prediction else None
    if prediction and not prediction.get("experiment"):
        parser.error(
            f"{args.prediction} holds no experiment: make it with predict_gain.py --experiment IDS --metric M"
        )
    comparison = Comparison(args.baseline, args.candidate)
    rows = comparison.change(prediction)
    document = {
        "baseline": [run["run"] for run in comparison.sides["baseline"]],
        "candidate": [run["run"] for run in comparison.sides["candidate"]],
        "work": comparison.work(),
        "metrics": rows,
        "experiment": comparison.experiment(rows, prediction) if prediction else None,
        "screen": {
            "seconds": args.screen,
            "metrics": comparison.change(seconds=args.screen),
            "requests": [
                pair["requests"]
                for pair in (
                    comparison.paired(a, b, args.screen)
                    for a in comparison.sides["baseline"]
                    for b in comparison.sides["candidate"]
                )
                if pair
            ],
        }
        if args.screen
        else None,
    }
    if args.output:
        args.output.write_text(json.dumps(document, indent=1) + "\n")

    gate, between = document["work"], document["work"]["between"]
    print(f"== {len(args.baseline)} baseline and {len(args.candidate)} candidate run(s)")
    for side, runs in gate["runs"].items():
        spans = {
            key: [value for value in (run[key] for run in runs) if value is not None]
            for key in runs[0]
            if key != "run"
        }
        print(
            f"{side:9} "
            + ", ".join(
                f"{key.replace('_', ' ')} "
                + (f"{min(values):g} to {max(values):g}" if min(values) != max(values) else f"{values[0]:g}")
                if values
                else f"{key.replace('_', ' ')} n/a"
                for key, values in spans.items()
            )
        )
    print(
        f"work: {gate['verdict'].upper()}"
        + (f": {'; '.join(gate['reasons'])}" if gate["reasons"] else "")
        + (
            f"; over {between['pairs']} pairs of runs at least {between['matched']:.0%} of the shorter run is "
            f"matched (between baseline runs {between['aa']['matched']}), its input tokens differ by at most "
            f"{between['input_tokens']:.2%} and its output tokens by {between['output_tokens']:.2%} (between "
            f"baseline runs {between['aa']['input_tokens']}, {between['aa']['output_tokens']})"
            if between["matched"] is not None
            else ""
        )
    )
    print(
        "metric                                 baseline   spread  candidate  [its runs]        separated  "
        "at equal work  (A/A)    predicted [near, middle, far]   inside"
    )
    for name, row in rows.items():
        if name.rpartition(".")[2] in ("p50", "p75", "p90"):
            continue
        spread = "n/a" if row["spread"] is None else f"{row['spread']:.1%}"
        equal = "n/a" if row["matched"] is None else f"x{row['matched']:.3f}"
        noise = "n/a" if row["matched_aa"] is None else f"{row['matched_aa']:.1%}"
        print(
            f"{name:38} {row['median']:9.5g} {spread:>7}  x{row['ratio']:<8.3f} [{row['range'][0]:.3f}, "
            f"{row['range'][1]:.3f}]  {'yes' if row['separated'] else 'no':9}  {equal:13}  {noise:7}  "
            + (f"{row['predicted']}  {'yes' if row['inside'] else 'NO'}" if "predicted" in row else "")
        )
    if document["experiment"]:
        trial = document["experiment"]
        print(
            f"experiment {'+'.join(trial['findings'])} on {trial['metric']}: measured x{trial['measured']:.3f} "
            f"(at equal work {trial['matched'] and 'x' + format(trial['matched'], '.3f')}, baseline spread "
            f"{'n/a' if trial['spread'] is None else format(trial['spread'], '.1%')}), bound {trial['bound']}, "
            f"expected {trial['expected']}: {trial['verdict']}"
            + ("" if trial["realized"] is None else f", {trial['realized']:.0%} of the bound's gain")
        )
    if document["screen"]:
        screen = document["screen"]
        print(
            f"screen: the first {screen['seconds']:.0f} s, {min(screen['requests'], default=0)} to "
            f"{max(screen['requests'], default=0)} matched requests per pair of runs"
        )
        for name, row in screen["metrics"].items():
            if name.endswith(".mean"):
                print(
                    f"  {name:36} x{row['matched']:.3f} [{row['matched_range'][0]:.3f}, {row['matched_range'][1]:.3f}]"
                    f", between baseline runs up to {'n/a' if row['matched_aa'] is None else format(row['matched_aa'], '.1%')}"
                    f": {'seen' if row['seen'] else 'not seen'}"
                )


if __name__ == "__main__":
    main()
