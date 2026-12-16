USAGE = """The analysis of a capture directory, from its windows and traces to the report.

Usage: analyze_capture.py DIR [--traces TRACE_DIR] [--run RESULT_DIR [--result FILE] [--corpus TRACES_JSONL]]
           [--anchor REDUCTION WINDOW_JSON ...] [--top 20] [--dry-run]

The minimum handoff in DIR is baseline.json, the raw rank traces, and hotspot.json. External traces are
copied under DIR/traces with their original bytes and modification times. Traces already inside DIR stay in
place. hotspot.json links them by relative path. baseline.json includes unprofiled window measurements
and, when available, client request metrics outside profiling and export. A missing baseline or a profiled
window with no trace leaves the handoff incomplete.

DIR is a task's artifact directory after the capture: manifest.json (describe_server.py), run-start.prom when a
scrape was saved as the measured phase began, and one subdirectory per window as observe_window.py --output
wrote it, profiled or not. This runs every later step with the arguments the directory implies, prints each
command before it runs (--dry-run prints them and runs nothing), keeps each step's table beside its document
as a .txt file, and stops at the first required step that fails. A reduction or a code attribution newer than
its traces is kept, so
running this again after adding a document (the finished run, a located or standalone kernel) takes seconds:

  per profiled window NAME
    reduce_trace.py      every rank's trace of the window                           -> reduction-NAME.json
    verify_hotspot.py    that reduction first, then the others; the unprofiled windows nearest in time first;
                         every profiled window; the manifest; the run-start scrape; each --anchor, a
                         capture of host activity alone on the same load, reduced beforehand; each
                         reproduce_kernel.py document in DIR of a kernel the window ranks     -> checks-NAME.json
    diagnose.py          the reduction, its checks, the manifest, its window         -> findings-NAME.json
    attribute_code.py    every rank's trace, when the window was taken with stacks
                         (--profile-arg with_stack=true)                             -> code-NAME.json
  over the run
    combine_windows.py   every profiled window with its reduction and findings, each code-NAME.json,
                         the plain windows, and once it is written the prediction    -> hotspot.json
    read_run.py          --run RESULT_DIR with every window, the manifest, and --corpus,
                         the replayed dataset, without which no rate is predicted     -> run.json
    predict_gain.py      the run, every findings document and the hotspot          -> prediction.json
    kernel_sheet.py      every reduction and findings, the manifest, the hotspot,
                         and any locate_kernel.py or reproduce_kernel.py document in DIR -> kernels.json
    render_report.py     DIR                                                         -> report.html

A trace belongs to the profiled window during which its file was written, the export included (--traces: the
host directory the server's profiler writes; default DIR). A trace under a directory named graph_capture_profile
or capture_traces is the capture pass, given to reduce_trace.py as --graph-capture when there is one.
Missing metrics scrapes or step counts leave the per-window hotspots available with the gap in coverage
recorded. Client-side analysis needs a result directory. Run any step again by hand
with other arguments: the scripts are beside this file and each explains itself with --help.
"""

import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


class Capture:
    def __init__(self, directory, traces):
        self.directory, self.windows = directory, []
        self.trace_root = traces
        for path in sorted(directory.glob("*/window.json")):
            document = json.loads(path.read_text())
            ended = document["ended_at_unix"]
            started = (
                document.get("started_at_unix")
                or ended - document["wall_s"] - (document.get("profile") or {}).get("export_s", 0.0) - 5.0
            )
            self.windows.append(
                {
                    "name": path.parent.name,
                    "path": path,
                    "profiled": bool(document.get("profiled")),
                    "stacks": bool(((document.get("profile") or {}).get("request") or {}).get("with_stack")),
                    "from": started,
                    "to": ended,
                    "traces": [],
                }
            )
        self.windows.sort(key=lambda window: window["from"])
        self.capture = None

        def exports(pattern):
            paths = traces.rglob(pattern)
            if traces.resolve() not in directory.resolve().parents:
                yield from paths
                return
            mirror = directory.resolve() / "traces"
            for path in paths:
                resolved = path.resolve()
                if resolved.is_relative_to(mirror):
                    original = traces.resolve() / resolved.relative_to(mirror)
                    if original.is_file():
                        continue
                yield path

        captures = [
            path
            for name in ("graph_capture_profile", "capture_traces")
            for path in sorted(exports(f"{name}/*.json*"))
        ]
        for path in sorted(
            exports("*.trace.json*"),
            key=lambda path: [
                int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name)
            ],
        ):
            if path in captures:
                continue
            written = path.stat().st_mtime
            owner = next(
                (
                    window
                    for window in self.windows
                    if window["profiled"] and window["from"] <= written <= window["to"] + 5.0
                ),
                None,
            )
            if owner:
                owner["traces"].append(path)
        if len(captures) == 1:
            self.capture = captures[0]

    def retain_trace(self, source, dry_run):
        if source.resolve().is_relative_to(self.directory.resolve()):
            return source
        target = self.directory / "traces" / source.relative_to(self.trace_root)
        if dry_run:
            return target
        original = source.stat()
        if target.is_file():
            saved = target.stat()
            if (saved.st_size, saved.st_mtime_ns) == (original.st_size, original.st_mtime_ns):
                return target
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
            staged = Path(temporary.name)
        try:
            shutil.copy2(source, staged)
            staged.replace(target)
        finally:
            staged.unlink(missing_ok=True)
        return target

    def write_baseline(self, run_path):
        windows = []
        for window in self.windows:
            if window["profiled"]:
                continue
            measured = json.loads(window["path"].read_text())
            if measured.get("profiled") is not False or not (
                measured.get("throughput") or measured.get("histograms")
            ):
                continue
            windows.append(
                {
                    "source": str(window["path"].relative_to(self.directory)),
                    **{
                        key: measured[key]
                        for key in (
                            "url",
                            "started_at_unix",
                            "ended_at_unix",
                            "wall_s",
                            "samples",
                            "throughput",
                            "histograms",
                            "gauges",
                            "gpu_busy_pct",
                        )
                        if key in measured
                    },
                }
            )
        run = json.loads(run_path.read_text()) if run_path else {}
        metrics = run.get("agentx_metrics", {}).get("outside_profiling")
        if not windows and not metrics:
            sys.exit(
                "analyze_capture: incomplete handoff, no baseline measurements. Capture a window with "
                "observe_window.py without --profile, or supply --run with at least two requests outside profiling and export."
            )
        document = {"windows": windows}
        if metrics:
            document["request_metrics"] = {
                "source": "run.json#agentx_metrics.outside_profiling",
                "requests": run["accounting"]["records_outside_profiling"],
                "metrics": metrics,
            }
        if (self.directory / "manifest.json").is_file():
            document["manifest"] = "manifest.json"
        (self.directory / "baseline.json").write_text(json.dumps(document, indent=1) + "\n")

    def steps(self, run, result, top, anchors=(), corpus=None):
        here, steps = self.directory, []
        script = Path(__file__).resolve().parent

        def step(name, output, arguments, required=True):
            steps.append(
                (here / output, [sys.executable, str(script / name), *map(str, arguments)], required)
            )

        alone, located = [], []
        for path in sorted(here.glob("*.json")):
            head = path.read_text()[:4096] if path.stat().st_size < 16 << 20 else ""
            if '"standalone_us"' in head or '"scanned_files"' in head:
                document = json.loads(path.read_text())
                alone += [path] * (isinstance(document, dict) and "standalone_us" in document)
                located += [path] * (isinstance(document, dict) and "scanned_files" in document)
        profiled = [window for window in self.windows if window["profiled"] and window["traces"]]
        plain = [window for window in self.windows if not window["profiled"]]
        manifest = ["--manifest", here / "manifest.json"] * (here / "manifest.json").is_file()
        start = ["--run-start", here / "run-start.prom"] * (here / "run-start.prom").is_file()
        for window in profiled:
            step(
                "reduce_trace.py",
                f"reduction-{window['name']}.json",
                [
                    *window["traces"],
                    *(["--graph-capture", self.capture] if self.capture else []),
                    "--top",
                    top,
                    "--output",
                    here / f"reduction-{window['name']}.json",
                ],
            )
        for window in profiled:
            name = window["name"]
            near = sorted(plain, key=lambda other: abs(other["to"] - window["from"]))
            step(
                "verify_hotspot.py",
                f"checks-{name}.json",
                [
                    "--reduction",
                    here / f"reduction-{name}.json",
                    *(
                        word
                        for other in profiled
                        if other is not window
                        for word in ("--reduction", here / f"reduction-{other['name']}.json")
                    ),
                    *(word for other in near for word in ("--unprofiled", other["path"])),
                    "--profiled",
                    window["path"],
                    *(
                        word
                        for other in profiled
                        if other is not window
                        for word in ("--profiled", other["path"])
                    ),
                    *(word for pair in anchors for word in ("--anchor", *pair)),
                    *(word for path in alone for word in ("--reproducer", path)),
                    *manifest,
                    *start,
                    "--output",
                    here / f"checks-{name}.json",
                ],
            )
            step(
                "diagnose.py",
                f"findings-{name}.json",
                [
                    "--reduction",
                    here / f"reduction-{name}.json",
                    "--checks",
                    here / f"checks-{name}.json",
                    *manifest,
                    "--window",
                    window["path"],
                    "--output",
                    here / f"findings-{name}.json",
                ],
            )
        stacked = [window for window in profiled if window["stacks"]]
        for window in stacked:
            step(
                "attribute_code.py",
                f"code-{window['name']}.json",
                [
                    *window["traces"],
                    *(["--graph-capture", self.capture] if self.capture else []),
                    "--output",
                    here / f"code-{window['name']}.json",
                ],
            )
        triples = [
            word
            for window in profiled
            for word in (
                "--profile",
                window["path"],
                here / f"reduction-{window['name']}.json",
                here / f"findings-{window['name']}.json",
            )
        ]
        raw = [
            word
            for window in profiled
            for path in window["traces"]
            for word in ("--trace-file", window["name"], path)
        ]
        combine = [
            *triples,
            *raw,
            *start,
            *(
                word
                for window in stacked
                for word in ("--code", window["name"], here / f"code-{window['name']}.json")
            ),
            *(word for window in plain for word in ("--window", window["path"])),
            "--output",
            here / "hotspot.json",
        ]
        step("combine_windows.py", "hotspot.json", combine)
        hotspot = ["--hotspot", here / "hotspot.json"]
        if run:
            step(
                "read_run.py",
                "run.json",
                [
                    run,
                    *(["--result", result] if result else []),
                    *(word for window in self.windows for word in ("--window", window["path"])),
                    *manifest,
                    *(["--corpus", corpus] if corpus else []),
                    "--output",
                    here / "run.json",
                ],
                required=False,
            )
            step(
                "predict_gain.py",
                "prediction.json",
                [
                    "--run",
                    here / "run.json",
                    *(
                        word
                        for window in profiled
                        for word in ("--findings", here / f"findings-{window['name']}.json")
                    ),
                    *hotspot,
                    "--output",
                    here / "prediction.json",
                ],
                required=False,
            )
            step(
                "combine_windows.py",
                "hotspot.json",
                [*combine[:-2], "--prediction", here / "prediction.json", *combine[-2:]],
                required=False,
            )
        step(
            "kernel_sheet.py",
            "kernels.json",
            [
                *(
                    word
                    for window in profiled
                    for word in (
                        "--reduction",
                        here / f"reduction-{window['name']}.json",
                        "--findings",
                        here / f"findings-{window['name']}.json",
                    )
                ),
                *manifest,
                *hotspot,
                *(word for path in alone for word in ("--standalone", path)),
                *(word for path in located for word in ("--located", path)),
                "--output",
                here / "kernels.json",
            ],
        )
        step("render_report.py", "report.html", [here, "--output", here / "report.html"])
        return steps


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "directory", type=Path, help="the capture directory: manifest.json and a subdirectory per window"
    )
    parser.add_argument(
        "--traces", type=Path, help="where the server wrote its traces, on this host (default: DIR)"
    )
    parser.add_argument(
        "--run", type=Path, help="the InferenceX result directory of the run, finished or not"
    )
    parser.add_argument(
        "--result", type=Path, help="the run's result JSON, when it is outside the result directory"
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        help="the replayed dataset's traces.jsonl, for read_run.py: what a faster server is sent",
    )
    parser.add_argument(
        "--anchor",
        action="append",
        nargs=2,
        type=Path,
        default=[],
        metavar=("REDUCTION", "WINDOW_JSON"),
        help="a capture of host activity alone on the same load, for verify_hotspot.py; repeat",
    )
    parser.add_argument(
        "--top", type=int, default=20, help="kernels each reduction keeps (default: %(default)s)"
    )
    parser.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    args = parser.parse_args()
    for path in filter(None, (args.directory, args.traces, args.run)):
        if not path.is_dir():
            parser.error(f"not a directory: {path}")
    capture = Capture(args.directory, args.traces or args.directory)
    profiled = [window for window in capture.windows if window["profiled"]]
    print(
        f"== {args.directory}: {len(capture.windows)} window(s), {len(profiled)} profiled; "
        + "; ".join(f"{window['name']} {len(window['traces'])} trace(s)" for window in profiled)
        + (f"; graph capture {capture.capture.name}" if capture.capture else "")
    )
    if not profiled:
        sys.exit(
            "analyze_capture: no profiled window: a window is a subdirectory with the window.json of "
            "observe_window.py, and one taken with --profile is needed"
        )
    for window in profiled:
        if not window["traces"]:
            sys.exit(
                f"analyze_capture: no trace was written during window {window['name']} under "
                f"{args.traces or args.directory}: pass --traces with the host directory the server's "
                "profiler writes (preflight.py --manifest names it), or reduce it by hand"
            )
    for window in profiled:
        window["traces"] = [capture.retain_trace(path, args.dry_run) for path in window["traces"]]
    if capture.capture:
        capture.capture = capture.retain_trace(capture.capture, args.dry_run)
    missing = []
    for output, argv, required in capture.steps(args.run, args.result, args.top, args.anchor, args.corpus):
        if not args.dry_run:
            ranked = set()
            if "--reproducer" in argv:
                first = json.loads(Path(argv[argv.index("--reduction") + 1]).read_text())["traces"][0]
                ranked = {kernel["symbol"] for kernel in first["kernels"]}
            for at in reversed([at for at, word in enumerate(argv) if word in ("--hotspot", "--reproducer")]):
                given = Path(argv[at + 1])
                if not given.is_file() or (
                    argv[at] == "--reproducer" and json.loads(given.read_text())["symbol"] not in ranked
                ):
                    del argv[at : at + 2]
        print("+ " + " ".join(shlex.quote(word) for word in argv[1:]), flush=True)
        if args.dry_run:
            continue
        if not required and any(
            not Path(word).exists()
            for word in argv[2:]
            if word.endswith((".json", ".prom")) and Path(word) != output
        ):
            missing.append(output.name)
            print(f"  skipped {output.name}: a document it reads was not written")
            continue
        if Path(argv[1]).name in ("reduce_trace.py", "attribute_code.py") and output.is_file():
            end = min(argv.index(word) for word in ("--graph-capture", "--top", "--output") if word in argv)
            ranks = [Path(word) for word in argv[2:end]]
            sources = [*ranks, capture.capture] if capture.capture else ranks
            if output.stat().st_mtime_ns > max(path.stat().st_mtime_ns for path in sources):
                kept = json.loads(output.read_text())
                if [row["trace"] for row in kept.get("traces", ())] == [
                    path.name for path in ranks
                ] or kept.get("trace_files") == [path.name for path in ranks]:
                    print(
                        f"  kept {output.name}: newer than its traces (delete it to reduce them again)",
                        flush=True,
                    )
                    continue
        began = time.monotonic()
        ran = subprocess.run(argv, capture_output=True, text=True)
        output.with_suffix(".txt").write_text(ran.stdout)
        took = f"{time.monotonic() - began:.1f} s"
        if ran.returncode == 0:
            print(
                f"  ok {output.name} ({took}): {(ran.stdout.strip().splitlines() or [''])[0][:160]}",
                flush=True,
            )
            continue
        reason = (ran.stderr.strip().splitlines() or ran.stdout.strip().splitlines() or ["no message"])[-1]
        if required:
            sys.exit(
                f"analyze_capture: {Path(argv[1]).name} failed ({took}): {reason}\n  its output is in "
                f"{output.with_suffix('.txt')}; fix the cause or run the step by hand, then run this again"
            )
        missing.append(output.name)
        print(f"  skipped {output.name}: {reason[:300]}")
    if not args.dry_run:
        capture.write_baseline(
            args.directory / "run.json" if args.run and "run.json" not in missing else None
        )
        print(
            f"== handoff: {args.directory / 'baseline.json'}, {args.directory / 'hotspot.json'} and the raw traces "
            "it lists"
        )
        print(
            f"== report: {args.directory / 'report.html'}"
            + (f"; not written: {', '.join(missing)}" if missing else "")
        )


if __name__ == "__main__":
    main()
