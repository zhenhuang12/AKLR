USAGE = """The readiness of a serving launch for a profile.

Usage: preflight.py --launch FILE [FILE ...] [--output preflight.json]        before the server is launched
       preflight.py --manifest manifest.json [--output preflight.json]        before a capture, on the running server

Says what a profile of this server can and cannot get, and what to add: at capture time when that is enough, at
the next launch when it is not. Run it on the launch before paying for it (a launch is 5 to 30 minutes), and
again on the running server before the first window.

--launch    the text that starts the server: the script, the `docker run` line, the recipe's server command;
            several files are read as one launch. Flags, `-e NAME=VALUE` and `NAME=VALUE` words, `-v` mounts and
            `--cap-add` are read from it.
--manifest  describe_server.py's document of the running server: its argv, environment, packages and container.
            The server is also asked: GET /metrics, OPTIONS /start_profile (405 says the route exists; a GET
            would start SGLang's profiler), `docker inspect` of its container for mounts and capabilities, and a
            listing of the profiler directory where the server runs.

One row per need: `state` is ok, missing, partial (the most this version gives), costly (it works and
costs more than it has to) or unknown (could not be read; the row says why), `when` says whether a capture
argument or only a relaunch fixes it, `without` what the profile loses, `add` what to add. `capture.commands`
are the next commands with this server's own arguments. Exit status 1 when a capture cannot be taken at all.

The rows are what SGLang 0.5.22 and vLLM 0.33 needed when they were profiled;
another framework gets the rows every server shares, and a row that depends on a flag says which version it
was read on. Where the running server can be asked, its answer decides, not the flag.
"""

import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path


class Launch:
    def __init__(self, words, environment, source):
        self.words, self.source = words, source
        self.framework = next(
            (
                name
                for name in ("sglang", "vllm")
                if any(re.search(rf"(^|[/.\s]){name}(\.launch_server|[.\s]|$)", word) for word in words)
            ),
            None,
        )
        self.flags = {}
        for index, word in enumerate(words):
            if word.startswith("--"):
                name, _, value = word.partition("=")
                following = words[index + 1] if index + 1 < len(words) else "--"
                self.flags[name] = value or (True if following.startswith("-") else following)
        self.environment = dict(environment)
        self.mounts, self.capabilities, self.privileged = [], set(), "--privileged" in words
        for index, word in enumerate(words[:-1]):
            if word in ("-e", "--env") and "=" in words[index + 1]:
                self.environment.setdefault(*words[index + 1].split("=", 1))
            elif word in ("-v", "--volume") and ":" in words[index + 1]:
                self.mounts.append(words[index + 1].split(":")[:2])
            elif word == "--cap-add":
                self.capabilities.add(words[index + 1].upper().replace("CAP_", ""))
        for word in words:
            if re.fullmatch(r"[A-Z][A-Z0-9_]*=.*", word):
                self.environment.setdefault(*word.split("=", 1))
        try:
            self.profiler = json.loads(self.flags.get("--profiler-config") or "{}")
        except (TypeError, ValueError):
            self.profiler = {}
        self.asked = {}

    @classmethod
    def planned(cls, paths):
        text = "\n".join(path.read_text() for path in paths).replace("\\\n", " ")
        return cls(shlex.split(text, comments=True), {}, " ".join(path.name for path in paths))

    @classmethod
    def running(cls, path):
        manifest = json.loads(path.read_text())
        rows = manifest["server"]["processes"]
        launch = cls(rows[0]["argv"], rows[0].get("environment") or {}, path.name)
        url, asked = (
            manifest["url"],
            {
                "url": manifest["url"],
                "manifest": str(path),
                "packages": (manifest.get("stack") or {}).get("packages"),
                "ranks": sum(max(row["gpu_vram_mib"].values(), default=0) >= 1024 for row in rows),
            },
        )
        for route, method in (("/metrics", "GET"), ("/start_profile", "OPTIONS")):
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(url + route, method=method), timeout=10
                ) as response:
                    asked[route] = (response.status, response.read(1 << 22).decode(errors="replace"))
            except urllib.error.HTTPError as error:
                asked[route] = (error.code, "")
            except OSError as error:
                asked[route] = (None, str(error))
        container, entered = manifest["server"].get("container"), manifest["server"].get("entered_with")
        if container and shutil.which("docker"):
            said = subprocess.run(["docker", "inspect", container], capture_output=True, text=True)
            if said.returncode == 0:
                inspected = json.loads(said.stdout)[0]
                launch.mounts = [[mount["Source"], mount["Destination"]] for mount in inspected["Mounts"]]
                launch.capabilities = {
                    name.upper().replace("CAP_", "") for name in inspected["HostConfig"].get("CapAdd") or ()
                }
                launch.privileged = bool(inspected["HostConfig"].get("Privileged"))
                asked["container"] = inspected["Name"].lstrip("/")
        directory = launch.directory()
        if entered is not None and directory:
            listing = subprocess.run(
                [
                    *shlex.split(entered),
                    "sh",
                    "-c",
                    f"test -w {shlex.quote(directory)} && echo "
                    f"WRITABLE && ls -1 {shlex.quote(directory)}; command -v py-spy perf; true",
                ],
                capture_output=True,
                text=True,
            )
            names = listing.stdout.split()
            asked["inside"] = names[1:] if names[:1] == ["WRITABLE"] else None
            asked["sampler"] = [name for name in names if name.endswith(("/py-spy", "/perf"))]
        asked["nspid"] = rows[0]["nspid"]
        launch.asked = asked
        return launch

    def directory(self):
        return self.profiler.get("torch_profiler_dir") or self.environment.get("SGLANG_TORCH_PROFILER_DIR")

    def rows(self):
        rows, asked, sglang, vllm = [], self.asked, self.framework == "sglang", self.framework == "vllm"

        def row(need, when, state, found, add, without):
            rows.append(
                {
                    "need": need,
                    "when": when,
                    "state": state,
                    "found": found,
                    "add": None if state == "ok" else add,
                    "without": without,
                }
            )

        metrics = asked.get("/metrics")
        row(
            "the server's Prometheus metrics",
            "launch",
            ("ok" if metrics[0] == 200 else "missing" if metrics[0] else "unknown")
            if metrics
            else "ok"
            if vllm or "--enable-metrics" in self.flags
            else "missing"
            if sglang
            else "unknown",
            f"GET /metrics: {metrics[0] or metrics[1]}"
            if metrics
            else "--enable-metrics"
            if "--enable-metrics" in self.flags
            else "no --enable-metrics"
            if sglang
            else "served by default"
            if vllm
            else "not a launch this script knows",
            "--enable-metrics (SGLang)" if sglang else "the framework's switch for its /metrics endpoint",
            "no unprofiled window: no load level, no request phases, and no step time to state kernel work against",
        )

        route = asked.get("/start_profile")
        configured = self.profiler.get("profiler") == "torch" and bool(
            self.profiler.get("torch_profiler_dir")
        )
        ignored = " (VLLM_TORCH_PROFILER_DIR alone was ignored by 0.33)" * (
            "VLLM_TORCH_PROFILER_DIR" in self.environment
        )
        row(
            "the profiler route /start_profile",
            "launch",
            ("ok" if route[0] == 405 or route[0] == 200 else "missing" if route[0] == 404 else "unknown")
            if route
            else "ok"
            if sglang or configured
            else "missing"
            if vllm
            else "unknown",
            (
                f"OPTIONS /start_profile: {route[0] or route[1]}"
                + " (the route exists; nothing was started)" * (route[0] == 405)
                if route
                else "built into SGLang"
                if sglang
                else f"--profiler-config {json.dumps(self.profiler)}"
                if configured
                else "no --profiler-config with profiler torch and torch_profiler_dir" + ignored
            ),
            '--profiler-config \'{"profiler":"torch","torch_profiler_dir":"DIR",'
            '"torch_profiler_with_stack":false,"torch_profiler_dump_cuda_time_total":false}\' (vLLM takes its '
            "profiler at launch only)"
            if vllm
            else "the framework's torch profiler route",
            "no trace: no kernel, no stratum, no GPU idle attribution; only the unprofiled windows",
        )

        directory = self.directory()
        host = next(
            (
                source
                for source, target in self.mounts
                if directory and (directory == target or directory.startswith(target.rstrip("/") + "/"))
            ),
            None,
        )
        inside = asked.get("inside")
        contained = "docker" in self.words or bool(asked.get("container"))
        row(
            "a profiler directory the server writes and you can read",
            "capture" if sglang else "launch",
            "missing"
            if not directory and not sglang or ("inside" in asked and inside is None)
            else "unknown"
            if not directory or (asked and not host and "container" not in asked and "inside" not in asked)
            else "ok"
            if host or not contained
            else "missing",
            (
                f"{directory}, mounted from {host}"
                if host
                else f"{directory}, on no mount of the container: the traces stay inside it"
                if directory and contained
                else directory or "none set"
            )
            + (
                "; not writable or absent where the server runs"
                if "inside" in asked and inside is None
                else ""
            ),
            "observe_window.py --profile-arg output_dir=DIR with a directory the server can write, mounted from the "
            "host (-v HOST:DIR)"
            if sglang
            else "-v HOST:DIR for torch_profiler_dir; files a container writes are "
            "root-owned: move or delete them from a root container",
            "the traces are written where you cannot read them, or not at all",
        )

        eager = "--disable-cuda-graph" in self.flags or self.flags.get("--enforce-eager") is True
        captured = [name for name in inside or () if name in ("graph_capture_profile", "capture_traces")]
        if eager:
            row(
                "ops and shapes of the kernels",
                "capture",
                "ok",
                "the launch runs steps op by op: a window records them with --profile-arg record_shapes=true"
                if sglang
                else "the launch runs eagerly",
                None,
                "",
            )
        elif sglang:
            flag = "--enable-profile-cuda-graph" in self.flags
            variable = self.environment.get("SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE") == "1"
            row(
                "ops and shapes of graph-replayed kernels",
                "launch",
                "ok" if captured or (flag and variable and "inside" not in asked) else "missing",
                f"{directory}/{captured[0]}"
                if captured
                else f"--enable-profile-cuda-graph {'set' if flag else 'not set'}, "
                f"SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE {'=1' if variable else 'not 1'}"
                + "; no graph_capture_profile/ in the profiler directory"
                * ("inside" in asked),
                "--enable-profile-cuda-graph and -e SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE=1 (+13 s of start-up, a "
                "3 MB trace under graph_capture_profile/); then reduce_trace.py --graph-capture THAT_TRACE",
                "most decode kernels have no op and no shape: a kernel sheet with no case to reproduce or bound",
            )
        else:
            shapes = bool(self.profiler.get("torch_profiler_record_shapes"))
            row(
                "ops and shapes of graph-replayed kernels",
                "launch",
                "ok" if captured else "partial" if shapes else "missing",
                f"{directory}/{captured[0]}"
                if captured
                else "torch_profiler_record_shapes "
                + (
                    "true: phases the server runs eagerly record ops and shapes, a replayed kernel takes its op from "
                    "them and never its shapes"
                    if shapes
                    else "not set: a replayed kernel has neither op nor shape"
                )
                + "; no capture_traces/ in the profiler directory" * ("inside" in asked),
                '"torch_profiler_record_shapes":true for the eager phases. A capture trace needs '
                '"capture_torch_profiler":true AND the older model runner, which refuses some recipes '
                "(speculative decoding among them): look for capture_traces/ once the server is up (vLLM 0.33)",
                "replayed kernels carry no shapes (and no op without record_shapes); a kernel no eager phase runs "
                "keeps neither",
            )

        if vllm:
            costs = [
                f"{name} is on by default"
                for name in ("torch_profiler_with_stack", "torch_profiler_dump_cuda_time_total")
                if self.profiler.get(name, True)
            ]
            row(
                "an export that does not stall the server longer than it must",
                "launch",
                "costly" if costs else "ok",
                "; ".join(costs) or "stacks and the device-time table are off",
                '"torch_profiler_with_stack":false,'
                '"torch_profiler_dump_cuda_time_total":false in --profiler-config; "torch_profiler_activities":'
                '["CPU"] for a capture of host activity alone, which times steps without stretching them',
                "an export stalls every rank for several times the window's length with shapes and the table, for less "
                "without the table, and for far longer with stacks",
            )

        packages = asked.get("packages")
        sampler = asked.get("sampler") or [
            name for name in packages or () if name.lower() in ("py-spy", "py_spy")
        ]
        ptrace = self.privileged or "SYS_PTRACE" in self.capabilities
        known = bool(self.mounts or self.capabilities or self.privileged) if asked else contained
        row(
            "Python stacks of the server's processes (py-spy)",
            "capture" if ptrace else "launch",
            ("ok" if sampler or not asked else "partial")
            if ptrace
            else "unknown"
            if not known
            else "missing",
            (
                "SYS_PTRACE granted"
                if ptrace
                else "no --cap-add SYS_PTRACE"
                if known
                else "capabilities not read"
                if asked
                else "not a container launch: ptrace follows the host's ptrace_scope"
            )
            + (
                f"; {sampler[0]} where the server runs"
                if sampler
                else "; no sampler in the image: sample from a sidecar"
                if asked
                else ""
            ),
            ("--cap-add SYS_PTRACE on the server's container; " * (not ptrace))
            + "an image without a sampler is "
            "sampled from one that has it: docker run --rm --pid=container:SERVER --cap-add SYS_PTRACE -v OUT:/out "
            "IMAGE py-spy record --pid NSPID --duration 10 --format raw -o /out/stacks.folded, one process per run, "
            "NSPID its `nspid` in the manifest",
            "GPU idle under no host event stays unnamed: no flame graph, and a compilation inside a step is invisible",
        )

        if asked:
            workers = max(asked["ranks"], 1)
            row(
                "each rank placed on its device",
                "capture",
                "ok" if asked["ranks"] else "unknown",
                f"{asked['ranks']} process(es) of the manifest hold device memory",
                "describe_server.py from the host, where the kfd sysfs entries of ROCm are readable",
                "ranks without a device: no per-device agreement, "
                "no telemetry beside the rank the others wait for",
            )
            tensor = (
                self.flags.get("--tensor-parallel-size")
                or self.flags.get("--tp-size")
                or self.flags.get("--tp")
            )
            if tensor not in (None, True) and int(tensor) != workers:
                rows[-1].update(
                    state="unknown",
                    found=f"{asked['ranks']} process(es) hold device memory, the launch "
                    f"asks for {tensor} ranks",
                )
        return rows

    def commands(self, rows):
        if (
            not self.asked
            or self.asked["/metrics"][0] is None
            or any(row["state"] == "missing" for row in rows[:2])
        ):
            return []
        url, manifest, text = (
            self.asked["url"],
            self.asked["manifest"],
            (self.asked.get("/metrics") or (0, ""))[1],
        )
        gauges = re.findall(r"^# TYPE (\S*(?:running|num_requests)\S*) gauge", text, re.M)
        running = next((name for name in gauges if "running" in name), None)
        per_token = next(iter(re.findall(r"^# TYPE (\S*(?:inter_token|itl)\S*) histogram", text, re.M)), None)
        when = f" --when '{running.rpartition(':')[2]}>=1'" if running else ""
        work = f" --throughput-suffix {per_token.rpartition(':')[2]}_count" if per_token else ""
        script = "python3 " + str(Path(__file__).with_name("observe_window.py"))
        output = (
            f" --profile-arg output_dir={self.directory()}"
            if self.framework == "sglang" and self.directory()
            else ""
        )
        return [
            f"curl -s {url}/metrics > run-start.prom    # once, when the load's log says the measured phase began",
            f"{script} --url {url} --seconds 30 --output u1 --manifest {manifest}{work}{when}",
            f"{script} --url {url} --seconds 10 --output p1 --manifest {manifest}{work}{when} --profile{output}",
            "python3 "
            + str(Path(__file__).with_name("describe_server.py"))
            + f" --url {url} --output {manifest}"
            "    # again after the last window, and when the run has ended: the kernels compiled meanwhile",
            "python3 "
            + str(Path(__file__).with_name("analyze_capture.py"))
            + " . --traces "
            + (next((source for source, target in self.mounts if target == self.directory()), "TRACE_DIR"))
            + " [--run RESULT_DIR --corpus TRACES_JSONL] [--anchor REDUCTION WINDOW_JSON]"
            "    # every later step, to report.html: with the replayed dataset, a capture of host activity "
            "alone on the same load",
        ]


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--launch", type=Path, nargs="+", metavar="FILE", help="the text that will start the server"
    )
    source.add_argument("--manifest", type=Path, help="describe_server.py's document of the running server")
    parser.add_argument("--output", type=Path, help="write the rows here as JSON")
    args = parser.parse_args()
    for path in args.launch or [args.manifest]:
        if not path.is_file():
            parser.error(f"not a file: {path}")
    launch = Launch.planned(args.launch) if args.launch else Launch.running(args.manifest)
    rows = launch.rows()
    blocked = [row["need"] for row in rows[:3] if row["state"] == "missing" and row["when"] == "launch"]
    if launch.asked and launch.asked["/metrics"][0] is None:
        blocked.append(f"the server at {launch.asked['url']} does not answer")
    document = {
        "source": launch.source,
        "framework": launch.framework,
        "running": bool(launch.asked),
        "rows": rows,
        "capture": {"possible": not blocked, "blocked_by": blocked, "commands": launch.commands(rows)},
        "relaunch_adds": [
            row["add"] for row in rows if row["when"] == "launch" and row["state"] in ("missing", "costly")
        ],
    }
    if args.output:
        args.output.write_text(json.dumps(document, indent=1) + "\n")
    print(
        f"== preflight of a {'running' if launch.asked else 'planned'} "
        f"{launch.framework or 'server of an unrecognised framework'} launch ({launch.source})"
    )
    for row in rows:
        print(f"{row['state']:8} {row['need']}: {row['found']}")
    for title, when in (
        ("BEFORE THE CAPTURE, no relaunch needed", "capture"),
        ("ONLY A RELAUNCH ADDS", "launch"),
    ):
        owed = [
            row for row in rows if row["when"] == when and row["state"] in ("missing", "partial", "costly")
        ]
        if owed:
            print(f"{title}:")
            for row in owed:
                print(
                    f"  [{row['state']}] {row['need']}\n      add: {row['add']}\n      without it: {row['without']}"
                )
    print("capture: " + ("possible" if not blocked else "NOT possible: " + "; ".join(blocked)))
    for command in document["capture"]["commands"]:
        print(f"NEXT  {command}")
    sys.exit(1 if blocked else 0)


if __name__ == "__main__":
    main()
