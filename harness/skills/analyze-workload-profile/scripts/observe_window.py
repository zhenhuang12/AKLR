USAGE = """One bounded observation window of a live serving process.

Usage: observe_window.py (--url http://HOST:PORT | --up up.json) --seconds 20 --output DIR --reason TEXT
           [--metrics-url URL ...] [--manifest manifest.json] [--pid PID ...] [--interval 1.0] [--throughput-suffix generation_tokens_total]
           [--profile [--profile-arg KEY=VALUE ...]] [--when 'SERIES_SUFFIX>=VALUE' [--when-timeout 600]]

Samples what a running server exposes, with no restart: its Prometheus metrics, every GPU's telemetry (the
amdgpu sysfs directory and its hwmon: busy, memory busy, VRAM, power, temperatures, clocks; nvidia-smi where
there is none), the host's CPU per core, and the CPU time of the server's processes and of each of their
threads. The processes are those of --manifest (describe_server.py's process tree) and of --pid. With
--profile the window is bracketed by POST {url}/start_profile and {url}/stop_profile, the route SGLang and
vLLM share, so the same command measures the workload with the framework profiler attached; --profile-arg sets
fields of the start request (output_dir is a path the server sees). Writes DIR/window.json plus the first and
last raw scrapes, and prints window.json without its per-series detail.

--reason is why this window is taken now (the load level it catches, the stratum the earlier windows missed, the
finding it tests); window.json keeps it as `reason` beside `started_at`, the window's time in UTC. --up names a
local JSON file in place of --url, such as the one an AKLR benchmark's --diagnostic mode writes: the server is its
`url`. When the file has a `role`, only a `diagnostic` run is profiled: a baseline or acceptance run is what a
comparison is held to. Its `profile_dir`, when present, is the default /start_profile output_dir. The file is
only read: this script starts, stops and reaches nothing else.

started_at_unix is the first sample's Unix time, the clock a trace's start_unix and the client's request
records share; ended_at_unix is when the document was written, after the profiler's export. window.json keeps
the reduced numbers and, under `series`, what was sampled each interval, so that a window can be read in time
and two windows compared second by second at the same load:
- t_s: the sample times. Levels (gpus, gauges) have one value per sample; rates (cpu, processes, threads,
  counters, histograms) one per interval between two samples.
- gpus: per device busy_pct, mem_busy_pct, vram_mib, power_w, temp_<label>_c and <label>_mhz as hwmon labels them.
- cpu_pct: `all` and per core (`cores`, a row per interval), the share of the interval not idle.
- processes and threads: cpu_pct, the time on a CPU, and wait_pct, the time runnable but waiting for one (both
  from schedstat, as shares of one core). Threads under 1% of a core over the window are counted, not listed.
- gauges, counters_per_s and histograms (count and mean per interval) of the server's metrics that moved.
A histogram of the window also carries p50, p90, p95 and p99, interpolated within its buckets as Prometheus
does, and the buckets' counts. `sampler` is what the sampling itself cost: CPU seconds of this process over the
window, and per sample.

--when holds the window back until a series is in the state worth measuring, such as a running-request gauge
at the load level to diagnose; the window, and the profiler with it, starts at the first scrape that satisfies it.
The condition is tested before the window only: started_when.held_share is the share of the window's own
scrapes that still satisfied it.
"""

import argparse
import collections
import json
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


class Window:
    def __init__(self, url, metrics_urls, pids, interval, sysfs="/sys"):
        self.url, self.metrics_urls, self.pids, self.interval = url.rstrip("/"), metrics_urls, pids, interval
        self.devices = {}
        for busy in sorted(
            Path(sysfs).glob("class/drm/card*/device/gpu_busy_percent"),
            key=lambda path: path.parent.resolve().name,
        ):
            card = busy.parent
            files = {
                "busy_pct": (busy, 1.0),
                "mem_busy_pct": (card / "mem_busy_percent", 1.0),
                "vram_mib": (card / "mem_info_vram_used", 2.0**-20),
            }
            for sensor in sorted(card.glob("hwmon/hwmon*/*_input")):
                label = sensor.with_name(sensor.name.replace("_input", "_label"))
                label = label.read_text().strip().lower() if label.is_file() else sensor.name[:-6]
                kind = re.match("[a-z]+", sensor.name)[0]
                name, scale = {
                    "power": ("power_w", 1e-6),
                    "temp": (f"temp_{label}_c", 1e-3),
                    "freq": (f"{label}_mhz", 1e-6),
                }.get(kind, (None, None))
                if name:
                    files[name] = (sensor, scale)
            self.devices[card.resolve().name] = {
                name: (os.open(path, os.O_RDONLY), scale)
                for name, (path, scale) in files.items()
                if path.is_file()
            }
        self.nvidia = None if self.devices else shutil.which("nvidia-smi")
        self.kinds, self.scrapes, self.busy, self.ticks, self.raw = {}, [], [], [], []
        self.cores, self.tasks, self.ran = [], {}, []
        self.when = None
        limit = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (limit[1], limit[1]))

    def post(self, route, body=None):
        request = urllib.request.Request(
            self.url + route,
            data=json.dumps(body or {}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            return response.read().decode().strip()

    def sample(self):
        values, text = {}, ""
        for url in self.metrics_urls:
            with urllib.request.urlopen(url, timeout=30) as response:
                text += response.read().decode()
        for line in text.splitlines():
            if line.startswith("# TYPE "):
                name, kind = line.split()[2:4]
                self.kinds[name] = kind
            elif line and not line.startswith("#"):
                series, value = line.rsplit(" ", 1)
                if not series.partition("{")[0].endswith(("_bucket", "_created")):
                    values[series] = values.get(series, 0.0) + float(value)
        self.scrapes.append((time.monotonic(), values))
        self.raw = [self.raw[0] if self.raw else text, text]
        if self.nvidia:
            keys = ("busy_pct", "mem_busy_pct", "vram_mib", "power_w", "temp_gpu_c")
            rows = subprocess.run(
                [
                    self.nvidia,
                    "--query-gpu=index,utilization.gpu,utilization.memory,memory.used,"
                    "power.draw,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.split("\n")
            self.busy.append(
                {
                    row.split(",")[0].strip(): {
                        key: float(value) if re.fullmatch(r"\s*[\d.]+\s*", value) else None
                        for key, value in zip(keys, row.split(",")[1:])
                    }
                    for row in rows
                    if row.strip()
                }
            )
        else:
            sample = {}
            for device, files in self.devices.items():
                sample[device] = {}
                for name, (handle, scale) in files.items():
                    try:
                        sample[device][name] = scale * float(os.pread(handle, 64, 0))
                    except (OSError, ValueError):
                        sample[device][name] = None
            self.busy.append(sample)
        cores = []
        for line in Path("/proc/stat").read_text().splitlines():
            if not line.startswith("cpu"):
                break
            times = list(map(int, line.split()[1:9]))
            cores.append((sum(times) - times[3] - times[4], sum(times)))
        self.cores.append(cores)
        ticks, ran = {}, {}
        for pid in self.pids:
            try:
                comm, _, rest = Path(f"/proc/{pid}/stat").read_text().partition("(")[2].rpartition(")")
                ticks[pid] = (comm, int(rest.split()[11]) + int(rest.split()[12]))
                for tid in os.listdir(f"/proc/{pid}/task"):
                    if (pid, tid) not in self.tasks:
                        self.tasks[(pid, tid)] = (
                            os.open(f"/proc/{pid}/task/{tid}/schedstat", os.O_RDONLY),
                            Path(f"/proc/{pid}/task/{tid}/comm").read_text().strip(),
                        )
            except OSError:
                continue
        for task, (handle, _) in self.tasks.items():
            try:
                ran[task] = tuple(map(int, os.pread(handle, 96, 0).split()[:2]))
            except (OSError, ValueError):
                continue
        self.ticks.append(ticks)
        self.ran.append(ran)

    def wait(self, condition, timeout):
        match = re.fullmatch(r"\s*(\S+?)\s*(>=|<=|>|<|==)\s*(-?[\d.]+)\s*", condition)
        if not match:
            sys.exit(
                f"observe_window: --when {condition!r} is not SERIES_SUFFIX OP VALUE with OP one of >= <= > < =="
            )
        test = {
            ">=": float.__ge__,
            "<=": float.__le__,
            ">": float.__gt__,
            "<": float.__lt__,
            "==": float.__eq__,
        }
        deadline, seen = time.monotonic() + timeout, None
        while True:
            self.sample()
            values = [
                value
                for series, value in self.scrapes.pop()[1].items()
                if series.partition("{")[0].endswith(match[1])
            ]
            self.busy.pop(), self.ticks.pop(), self.cores.pop(), self.ran.pop()
            self.raw = []
            if not values:
                sys.exit(f"observe_window: no series ends with {match[1]!r}")
            seen = sum(values)
            if test[match[2]](seen, float(match[3])):
                self.when = (condition, match[1], lambda value: test[match[2]](value, float(match[3])), seen)
                return
            if time.monotonic() > deadline:
                sys.exit(f"observe_window: --when {condition!r} not met in {timeout} s; last value {seen}")
            time.sleep(self.interval)

    def run(self, seconds):
        spent, self.began = time.process_time(), time.time()
        self.sample()
        end = self.scrapes[0][0] + seconds
        while time.monotonic() < end:
            time.sleep(max(0.0, min(self.interval, end - time.monotonic())))
            self.sample()
        self.spent = time.process_time() - spent

    def summary(self, throughput_suffix):
        (start, first), (end, last) = self.scrapes[0], self.scrapes[-1]
        middle, half = self.scrapes[len(self.scrapes) // 2]
        wall = end - start
        if wall <= 0:
            sys.exit("observe_window: the window holds one sample; raise --seconds or lower --interval")
        groups = collections.defaultdict(dict)
        for series in last:
            name, _, labels = series.partition("{")
            groups[name][series] = dict(re.findall(r'(\w+)="((?:[^"\\]|\\.)*)"', labels))
        buckets = collections.defaultdict(collections.Counter)
        for sign, text in zip((-1, 1), self.raw):
            for series, labels, value in re.findall(r"^(\S+?)_bucket\{(.*)\} (\S+)$", text, re.M):
                labels = dict(re.findall(r'(\w+)="((?:[^"\\]|\\.)*)"', labels))
                buckets[(series, tuple(sorted((k, v) for k, v in labels.items() if k != "le")))][
                    float(labels["le"])
                ] += sign * float(value)
        times = [moment - start for moment, _ in self.scrapes]
        spans = [max(after - before, 1e-9) for before, after in zip(times, times[1:])]
        moving = {"gauges": {}, "counters_per_s": {}, "histograms": {}}
        counters, histograms, gauges = {}, {}, {}
        for name, group in sorted(groups.items()):
            keys = sorted({key for labels in group.values() for key in labels})
            varying = [key for key in keys if len({labels.get(key) for labels in group.values()}) > 1]
            family = name.rsplit("_", 1)[0]
            for series, labels in group.items():
                label = "{" + ",".join(f"{key}={labels.get(key)}" for key in varying) + "}" if varying else ""
                delta = last[series] - first.get(series, 0.0)
                if self.kinds.get(family) in ("histogram", "summary") and name.endswith(("_sum", "_count")):
                    counted = family + "_count" + series[len(name) :]
                    count = last.get(counted, 0.0) - first.get(counted, 0.0)
                    if name.endswith("_sum") and count > 0:
                        bins = sorted(buckets.get((family, tuple(sorted(labels.items()))), {}).items())
                        quantiles = {}
                        for quantile in (50, 90, 95, 99) if bins else ():
                            rank, lower = quantile / 100 * bins[-1][1], 0.0
                            for (bound, below), (_, before) in zip(bins, [(0.0, 0.0), *bins]):
                                if below >= rank:
                                    quantiles[f"p{quantile}"] = round(
                                        lower
                                        if bound == float("inf")
                                        else lower
                                        + (bound - lower) * (rank - before) / max(below - before, 1e-9),
                                        6,
                                    )
                                    break
                                lower = bound
                        histograms[family + label] = {
                            "count": int(count),
                            "mean": round(delta / count, 6),
                            **quantiles,
                            **(
                                {
                                    "buckets": {
                                        str(bound): int(below - before)
                                        for (bound, below), (_, before) in zip(bins, [(0.0, 0.0), *bins])
                                        if below > before
                                    }
                                }
                                if bins
                                else {}
                            ),
                        }
                        counts = [scrape.get(counted, 0.0) for _, scrape in self.scrapes]
                        sums = [scrape.get(series, 0.0) for _, scrape in self.scrapes]
                        moving["histograms"][family + label] = {
                            "count": [int(b - a) for a, b in zip(counts, counts[1:])],
                            "mean": [
                                round((d - c) / (b - a), 6) if b > a else None
                                for a, b, c, d in zip(counts, counts[1:], sums, sums[1:])
                            ],
                        }
                elif "counter" in (self.kinds.get(name), self.kinds.get(family)):
                    if delta:
                        counters[name + label] = round(delta / wall, 3)
                        values = [scrape.get(series, 0.0) for _, scrape in self.scrapes]
                        moving["counters_per_s"][name + label] = [
                            round((b - a) / span, 3) for a, b, span in zip(values, values[1:], spans)
                        ]
                else:
                    values = [scrape.get(series, 0.0) for _, scrape in self.scrapes]
                    if any(values):
                        gauges[name + label] = {
                            "min": min(values),
                            "mean": round(sum(values) / len(values), 3),
                            "max": max(values),
                        }
                        if min(values) != max(values):
                            moving["gauges"][name + label] = values
        matches = sorted(name for name in groups if name.endswith(throughput_suffix))
        if len(matches) != 1:
            sys.exit(
                f"observe_window: {len(matches)} series end with {throughput_suffix!r}; set --throughput-suffix "
                f"to one of {sorted(n for n, k in self.kinds.items() if k == 'counter')} or a histogram's _count"
            )
        work = [
            sum(scrape.get(series, 0.0) for series in groups[matches[0]]) for scrape in (first, half, last)
        ]
        halves = [
            (work[1] - work[0]) / max(middle - start, 1e-9),
            (work[2] - work[1]) / max(end - middle, 1e-9),
        ]
        devices = {
            gpu: {
                name: [
                    None if sample[gpu][name] is None else round(sample[gpu][name], 1) for sample in self.busy
                ]
                for name in fields
            }
            for gpu, fields in self.busy[0].items()
        }
        telemetry = {
            gpu: {
                name: {"min": min(known), "mean": round(sum(known) / len(known), 1), "max": max(known)}
                for name, values in fields.items()
                for known in [[value for value in values if value is not None]]
                if known
            }
            for gpu, fields in devices.items()
        }
        gpus = {gpu: fields["busy_pct"]["mean"] for gpu, fields in telemetry.items() if "busy_pct" in fields}
        cores = [
            [round(100 * (b[0] - a[0]) / max(b[1] - a[1], 1), 1) for a, b in zip(before, after)]
            for before, after in zip(self.cores, self.cores[1:])
        ]
        mean = [round(sum(column) / len(column), 1) for column in zip(*cores)]
        threads, quiet = {}, [0, 0.0]
        for task, (_, comm) in self.tasks.items():
            rows = [
                (after[task][0] - before[task][0], after[task][1] - before[task][1])
                if task in before and task in after
                else (0, 0)
                for before, after in zip(self.ran, self.ran[1:])
            ]
            threads[task] = {
                "comm": comm,
                "cpu_pct": [round(ran / span / 1e7, 1) for (ran, _), span in zip(rows, spans)],
                "wait_pct": [round(waited / span / 1e7, 1) for (_, waited), span in zip(rows, spans)],
                "mean": (
                    round(sum(ran for ran, _ in rows) / wall / 1e7, 1),
                    round(sum(waited for _, waited in rows) / wall / 1e7, 1),
                ),
            }
        processes = {}
        for (pid, _), thread in threads.items():
            total = processes.setdefault(
                pid,
                {
                    "comm": self.ticks[-1].get(pid, ("",))[0],
                    "threads": 0,
                    "cpu_pct": [0.0] * len(spans),
                    "wait_pct": [0.0] * len(spans),
                },
            )
            total["threads"] += 1
            for key in ("cpu_pct", "wait_pct"):
                total[key] = [round(a + b, 1) for a, b in zip(total[key], thread[key])]
            if thread["mean"][0] < 1.0:
                quiet = [quiet[0] + 1, quiet[1] + thread["mean"][0]]
        busiest = sorted(
            (task for task in threads if threads[task]["mean"][0] >= 1.0),
            key=lambda task: -threads[task]["mean"][0],
        )
        hertz = os.sysconf("SC_CLK_TCK")
        held = self.when and [
            self.when[2](
                sum(
                    (
                        value
                        for series, value in scrape.items()
                        if series.partition("{")[0].endswith(self.when[1])
                    ),
                    0.0,
                )
            )
            for _, scrape in self.scrapes
        ]
        return {
            "started_when": self.when
            and {
                "condition": self.when[0],
                "value_at_start": self.when[3],
                "held_share": round(sum(held) / len(held), 3),
            },
            "wall_s": round(wall, 3),
            "samples": len(self.scrapes),
            "throughput": {
                "counter": matches[0],
                "per_s": round((work[2] - work[0]) / wall, 3),
                "half_per_s": [round(rate, 3) for rate in halves],
                "drift": round(abs(halves[0] - halves[1]) / max(sum(halves) / 2, 1e-9), 3),
            },
            "gpu_busy_pct": gpus if gpus else None,
            "gpu_busy_source": "nvidia-smi"
            if self.nvidia
            else "amdgpu sysfs gpu_busy_percent"
            if gpus
            else None,
            "gpus": telemetry,
            "host_cpu": {
                "cores": len(mean) - 1,
                "busy_pct": mean[0],
                "cores_over_90_pct": sum(value > 90 for value in mean[1:]),
                "busiest": sorted(enumerate(mean[1:]), key=lambda core: -core[1])[:8],
            },
            "process_cpu_pct": {
                str(pid): {
                    "comm": comm,
                    "cpu_pct": round((ticks - self.ticks[0][pid][1]) / hertz / wall * 100, 1),
                }
                for pid, (comm, ticks) in self.ticks[-1].items()
                if pid in self.ticks[0]
            },
            "threads": [
                {
                    "pid": task[0],
                    "tid": int(task[1]),
                    "comm": threads[task]["comm"],
                    "cpu_pct": threads[task]["mean"][0],
                    "wait_pct": threads[task]["mean"][1],
                }
                for task in busiest
            ],
            "threads_under_1_pct": {"threads": quiet[0], "cpu_pct": round(quiet[1], 1)},
            "sampler": {
                "cpu_s": round(self.spent, 3),
                "cpu_ms_per_sample": round(1e3 * self.spent / len(times), 2),
                "threads_sampled": len(self.tasks),
            },
            "histograms": histograms,
            "counters_per_s": counters,
            "gauges": gauges,
            "series": {
                "t_s": [round(moment, 3) for moment in times],
                "gpus": devices,
                "cpu_pct": {"all": [row[0] for row in cores], "cores": [row[1:] for row in cores]},
                "processes": {str(pid): row for pid, row in processes.items()},
                "threads": {
                    f"{task[0]}/{task[1]}": {
                        key: threads[task][key] for key in ("comm", "cpu_pct", "wait_pct")
                    }
                    for task in busiest
                },
                **moving,
            },
        }


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    server = parser.add_mutually_exclusive_group(required=True)
    server.add_argument("--url", help="the server, as http://HOST:PORT")
    server.add_argument(
        "--up",
        type=Path,
        help="a local JSON file of the run (url, role, profile_dir, ...): the server is its `url`",
    )
    parser.add_argument("--reason", required=True, help="why this window, now; kept in window.json")
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True, help="a new directory for this window")
    parser.add_argument(
        "--metrics-url", action="append", help="default: URL/metrics; repeat for every engine"
    )
    parser.add_argument(
        "--manifest", type=Path, help="describe_server.py's output: its process tree is timed"
    )
    parser.add_argument(
        "--pid", action="append", type=int, default=[], help="a server process to time; repeat"
    )
    parser.add_argument("--sys", default="/sys", help="the sysfs to read devices from (default: %(default)s)")
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between samples")
    parser.add_argument(
        "--throughput-suffix",
        default="generation_tokens_total",
        help="suffix of the monotonic series that measures work: a counter or a histogram's _count",
    )
    parser.add_argument(
        "--when",
        metavar="'SUFFIX>=VALUE'",
        help="start when this series satisfies the condition; tested before the window only",
    )
    parser.add_argument("--when-timeout", type=float, default=600.0, help="seconds to wait for --when")
    parser.add_argument(
        "--profile", action="store_true", help="attach the framework profiler for this window"
    )
    parser.add_argument(
        "--profile-arg",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="a field of the /start_profile body; VALUE is JSON, else a string",
    )
    args = parser.parse_args()
    if not args.reason.strip():
        parser.error("--reason is empty")
    if args.up:
        up = json.loads(args.up.read_text())
        if args.profile and "role" in up and up["role"] != "diagnostic":
            parser.error(f"{args.up} is the {up['role']} run: a profiler is never attached to it")
        if not up.get("url"):
            parser.error(f"{args.up} has no url: the run is not serving yet")
        args.url = up["url"]
    else:
        up = {}
    if args.profile_arg and not args.profile:
        parser.error("--profile-arg needs --profile")
    if args.output.exists():
        parser.error(f"--output {args.output} exists; name a new directory")
    tree = (
        [row["pid"] for row in json.loads(args.manifest.read_text())["server"]["processes"]]
        if args.manifest
        else []
    )
    pids = list(dict.fromkeys(args.pid + tree))
    window = Window(
        args.url, args.metrics_url or [args.url.rstrip("/") + "/metrics"], pids, args.interval, args.sys
    )
    profile = None
    if args.when:
        window.wait(args.when, args.when_timeout)
    args.output.mkdir(parents=True)
    if args.profile:
        body = {
            "activities": ["CPU", "GPU"],
            "with_stack": False,
            "record_shapes": False,
            "profile_id": args.output.name,
        }
        if up.get("profile_dir"):
            body["output_dir"] = up["profile_dir"]
        for item in args.profile_arg:
            key, _, value = item.partition("=")
            try:
                body[key] = json.loads(value)
            except json.JSONDecodeError:
                body[key] = value
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        profile = {"request": body}
    try:
        if profile:
            profile["start_response"] = window.post("/start_profile", body)
        window.run(args.seconds)
    finally:
        if profile:
            stopping = time.monotonic()
            try:
                profile["stop_response"] = window.post("/stop_profile")
            except urllib.error.HTTPError as error:
                profile["stop_error"] = f"{error.code} {error.read().decode()[:200]}"
            profile["export_s"] = round(time.monotonic() - stopping, 3)
    result = {
        "url": args.url,
        "reason": args.reason.strip(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(window.began)),
        "started_at_unix": round(window.began, 3),
        "ended_at_unix": round(time.time(), 3),
        "profiled": args.profile,
        **window.summary(args.throughput_suffix),
        "profile": profile,
    }
    text = json.dumps(result, indent=1)
    text = re.sub(r"\[\s+([^\[\]{}\"]*?)\s+\]", lambda found: "[" + " ".join(found[1].split()) + "]", text)
    (args.output / "window.json").write_text(text + "\n")
    for label, text in zip(("first", "last"), window.raw):
        (args.output / f"metrics-{label}.prom").write_text(text)
    brief = {
        key: value
        for key, value in result.items()
        if key not in ("counters_per_s", "gauges", "series", "gpus", "threads", "process_cpu_pct")
    }
    brief["histograms"] = {
        name: {key: value for key, value in row.items() if key != "buckets"}
        for name, row in result["histograms"].items()
    }
    print(
        re.sub(
            r"\[\s+([^\[\]{}\"]*?)\s+\]",
            lambda found: "[" + " ".join(found[1].split()) + "]",
            json.dumps(brief, indent=1),
        )
    )
    for gpu, fields in result["gpus"].items():
        print(
            f"gpu {gpu}  "
            + "  ".join(
                f"{name} {row['mean']}" + (f" (max {row['max']})" if "temp" in name else "")
                for name, row in fields.items()
            )
        )
    for pid, row in result["series"]["processes"].items():
        print(
            f"process {pid} {row['comm']:16} {row['threads']:4} threads  "
            f"cpu {sum(row['cpu_pct']) / len(row['cpu_pct']):6.1f}%  "
            f"waiting for a core {sum(row['wait_pct']) / len(row['wait_pct']):5.1f}%"
        )
    for row in result["threads"][:12]:
        print(
            f"thread {row['pid']}/{row['tid']} {row['comm']:16} cpu {row['cpu_pct']:5.1f}%  "
            f"waiting {row['wait_pct']:5.1f}%"
        )
    print(
        f"counters_per_s ({len(result['counters_per_s'])}), gauges ({len(result['gauges'])}), threads "
        f"({len(result['threads'])} at 1%+ of a core) and series (per sample and interval): "
        f"{args.output / 'window.json'}"
    )


if __name__ == "__main__":
    main()
