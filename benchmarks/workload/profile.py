# SPDX-License-Identifier: MIT
"""Capture a few prefill and decode steps of the engine while the workload's client holds the concurrency.

The capture meets what TraceLens reads from an SGLang trace (its docs/how-to/generate-perf-report-pytorch-inference.md):
shapes, stacks and detailed step annotations of every rank, unmerged, and for the kernels a CUDA graph replays, which
run no Python, the traces of the graphs' own capture. SGLang 1.0.0 has all of these without a patch.

Each phase has traces of its own with the same number of steps, because one short window can hold a single phase only.
How much of the workload's time a phase takes follows from the measurement without the profiler.
"""

from __future__ import annotations

import gzip
import json
import re
import secrets
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

from e2e_perf import client
from e2e_perf.runtime import Server, await_ready, client_target, dry_run
from utils.files import utc_now, write_json
from utils.server import start_server, stop

from workload.definition import Refused
from workload.session import Session

DEFAULT_STEPS = 16
MAX_STEPS = 64
# SGLang's names of the phases, which end the names of their files.
PHASES = {"EXTEND": "prefill", "DECODE": "decode"}
# The window opens this many waves of requests into the point, when prefills and decodes have drifted apart.
WAVES_BEFORE_WINDOW = 4
LOAD_TIMEOUT_S = 300
EXPORT_TIMEOUT_S = 1800
POLL_S = 0.5
CLIENT_STARTED = "Starting main benchmark run..."
PROFILER_ARGUMENTS = ("--enable-profile-cuda-graph",)
# SGLang's profiler endpoints take only the key its server was started with. This one is good for this process alone.
ADMIN_KEY = secrets.token_hex()
STEP = re.compile(r'"name": "step\[(\w+)')
# In a TraceLens checkout: gives shapes to the kernels that do not go through PyTorch's dispatcher (Triton, FlyDSL).
SHAPE_TOOL = Path("TraceLens/TraceUtils/generic_shape_profiler")


def check_request(plan: dict, tracelens: Path | None) -> None:
    if plan["framework"]["id"] != "sglang":
        raise Refused("profile supports SGLang only")
    if len(plan["workloads"][0]["concurrency"]) != 1:
        raise Refused("profile needs one concurrency")
    if tracelens is not None and not (tracelens / SHAPE_TOOL / "sitecustomize.py").is_file():
        raise Refused(f"{tracelens} is no TraceLens checkout, it has no {SHAPE_TOOL}")


def _request(server: Server, path: str, body: dict | None = None, timeout: float = 60) -> dict | str:
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {ADMIN_KEY}"}
    request = urllib.request.Request(server.base_url + path, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        text = response.read().decode()
    return json.loads(text) if text.startswith("{") else text


def _wait(condition: Callable[[], bool], server: Server, timeout: float, what: str) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if server.process.poll() is not None:
            raise RuntimeError(f"the server exited with code {server.process.returncode}, waiting for {what}")
        if time.monotonic() >= deadline:
            raise RuntimeError(f"no {what} after {timeout:.0f} s")
        time.sleep(POLL_S)


def _running(server: Server) -> int:
    return sum(load["num_running_reqs"] for load in _request(server, "/v1/loads")["loads"])


@contextmanager
def _load(argv: list[str], inferencex: Path, log: Path):
    """The workload's client, running; it is stopped once the window is captured."""
    env = {**client.environment(inferencex), "PYTHONUNBUFFERED": "1"}
    process = start_server(argv, env, log, inferencex)
    try:
        yield process
    finally:
        stop(process)


def _trace_file(traces: Path, profile_id: str, rank: int, phase: str) -> Path | None:
    """SGLang names it <profile id>-TP-<rank>[-DP-..][-EP-..]-<phase>.trace.json.gz."""
    return next(iter(sorted(traces.glob(f"{profile_id}-TP-{rank}-*{phase}.trace.json.gz"))), None)


def _read_trace(file: Path, out: Path, rank: int, phase: str) -> dict:
    """What a rank's trace holds; reading it whole also proves that it was written whole."""
    steps, kernels = Counter(), 0
    with gzip.open(file, "rt", errors="replace") as lines:
        for line in lines:
            kernels += '"cat": "kernel"' in line
            if '"cat": "user_annotation"' in line and (step := STEP.search(line)):
                steps[step[1]] += 1
    return {
        **_file_entry(file, out),
        "rank": rank,
        "phase": PHASES[phase],
        "steps": dict(steps),
        "kernels": kernels,
    }


def _file_entry(file: Path, out: Path) -> dict:
    return {"file": str(file.relative_to(out)), "bytes": file.stat().st_size}


def run(session: Session, steps: int, tracelens: Path | None) -> str:
    (version,), plan, host, out = session.versions, session.plan, session.host, session.out
    (workload,) = plan["workloads"]
    (conc,) = workload["concurrency"]
    traces = out / "traces"
    # A profile needs the dry run: it compiles the kernels, and times the waves the window waits for.
    waves = workload["dry_run_prompts_per_conc"] or workload["num_prompts_per_conc"]
    warm_up = {**workload, "dry_run_prompts_per_conc": waves}
    env = {"SGLANG_TORCH_PROFILER_DIR": str(traces), "SGLANG_GRAPH_BATCH_CAPTURE": "1"}
    if tracelens is not None:
        env |= {"TRACELENS_SHAPE_DISCOVERY": "1", "PYTHONPATH": str(tracelens / SHAPE_TOOL)}
    capture = {
        "output_dir": str(traces),
        "profile_id": version.label,
        "num_steps": steps,
        "profile_by_stage": True,
        "activities": ["CPU", "GPU"],
        "with_stack": True,
        "record_shapes": True,
        "detailed_annotations": True,
        "merge_profiles": False,
    }
    session.results["capture"] = {"arguments": PROFILER_ARGUMENTS, "env": env, "request": capture}
    env = {**env, "SGLANG_ADMIN_API_KEY": ADMIN_KEY}
    with session.server(version, out / "server", env, PROFILER_ARGUMENTS) as server:
        if down := await_ready(server, plan["recipe"]["runtime"], host):
            raise RuntimeError(down)
        timing = {}
        dry_run(plan, server, host, warm_up, conc, out / "client", timing)
        target = client_target(plan, server, host, workload, conc)
        argv = client.client_argv(*target, out / "client" / "result.json")
        log = out / "client" / "client.log"
        with _load(argv, host["inferencex"], log) as load:
            timeout = plan["recipe"]["runtime"]["point_timeout_s"]
            _wait(
                lambda: CLIENT_STARTED in log.read_text(), server, timeout, "start of the client's requests"
            )
            time.sleep(timing["dry_run_s"] / waves * WAVES_BEFORE_WINDOW)
            _wait(lambda: _running(server) == conc, server, LOAD_TIMEOUT_S, f"load at concurrency {conc}")
            window = {"steps": steps, "requests_in_flight": conc, "started_at": utc_now()}
            print(f"[{utc_now()}] capturing {steps} steps of each phase at concurrency {conc}", flush=True)
            _request(server, "/start_profile", capture, timeout=EXPORT_TIMEOUT_S)
            parts = [(rank, phase) for rank in range(plan["recipe"]["gpus"]) for phase in PHASES]
            _wait(
                lambda: all(_trace_file(traces, version.label, *part) for part in parts),
                server,
                EXPORT_TIMEOUT_S,
                "trace of every rank and phase",
            )
            # The profile has ended by itself after its steps, so SGLang answers this with an error, once its
            # scheduler is done with the export: the answer says that the files are complete.
            try:
                _request(server, "/stop_profile", {}, timeout=EXPORT_TIMEOUT_S)
            except urllib.error.HTTPError:
                pass
            window["exported_at"] = utc_now()
            is_load_held = load.poll() is None
    manifest = {
        "workload": session.results["workload"],
        "window": window,
        "traces": [_read_trace(_trace_file(traces, version.label, *part), out, *part) for part in parts],
        "graph_captures": [
            _file_entry(file, out) for file in sorted((traces / "graph_capture_profile").glob("*.json.gz"))
        ],
    }
    write_json(out / "manifest.json", manifest)
    problems = [f"{trace['file']} has no GPU kernel" for trace in manifest["traces"] if not trace["kernels"]]
    problems += [f"{trace['file']} has no step" for trace in manifest["traces"] if not trace["steps"]]
    if not manifest["graph_captures"]:
        problems.append("no trace of the CUDA graphs' capture")
    if not is_load_held:
        problems.append("the client ended before the window did")
    session.results["error"] = "; ".join(problems) or None
    return "failed" if problems else "captured"
