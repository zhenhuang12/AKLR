# SPDX-License-Identifier: MIT
"""Capture a few prefill and decode steps of the engine while the workload's client holds the concurrency.

The capture meets what TraceLens reads from an SGLang trace (its docs/how-to/generate-perf-report-pytorch-inference.md):
shapes, stacks and detailed step annotations of every rank, unmerged, and for the kernels a CUDA graph replays, which
run no Python, the traces of the graphs' own capture. SGLang 1.0.0 has all of these without a patch.

Beside the traces, the manifest records the switches that decide who serves a call. Two records are asked for by
name. What AKLR's routes read: route_probe/, mounted on this server alone. What a reader of the stacks needs to know of
the server: in sources/ the Python files of the engine and AITER that its environment imports, to name their lines, and
in processes/ what each of its processes says it loaded (process_record/).

Each phase has a window of its own, because one short window can hold a single phase only. How much of the workload's time
a phase takes follows from the measurement without the profiler. SGLang's own `profile_by_stage` is not used: a prefill
that ends before its number of steps overwrites the trace of the decode.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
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

# The steps of each window. A prefill step runs without a CUDA graph, so its trace is far larger.
WINDOWS = {"prefill": 4, "decode": 16}
# SGLang's name of a step of the phase. With speculative decoding a decode verifies.
STEPS = {"prefill": {"EXTEND"}, "decode": {"DECODE", "VERIFY"}}
# The first window opens this many waves of requests into the point, when prefills and decodes have drifted apart.
WAVES_BEFORE_WINDOW = 4
LOAD_TIMEOUT_S = 300
EXPORT_TIMEOUT_S = 1800
POLL_S = 0.5
# Short beside a phase.
PHASE_POLL_S = 0.05
CLIENT_STARTED = "Starting main benchmark run..."
PROFILER_ARGUMENTS = ("--enable-profile-cuda-graph",)
# SGLang's profiler endpoints take only the key its server was started with. This one is good for this process alone.
ADMIN_KEY = secrets.token_hex()
# The switches that decide who serves a call; the manifest holds the server's values, null where it has none.
SWITCHES = ("AKLR_AITER_PLUGIN", "AKLR_SGLANG_PLUGIN", "AKLR_VLLM_PLUGIN", "AKLR_DISABLE", "AITER_PLUGINS")
# where packages are, told without importing them
FIND_PACKAGES = (
    "import importlib.util, json, sys; print(json.dumps({name: (spec.submodule_search_locations or [None])[0] "
    "if (spec := importlib.util.find_spec(name)) else None for name in sys.argv[1:]}))"
)
STEP = re.compile(r'"name": "step\[(\w+)')
# In a TraceLens checkout: gives shapes to the kernels that do not go through PyTorch's dispatcher (Triton, FlyDSL).
SHAPE_TOOL = Path("TraceLens/TraceUtils/generic_shape_profiler")
# Records what AKLR's routes read when they are asked (route_probe/README.md): for a profiled server alone, when
# asked for.
ROUTE_PROBE = Path(__file__).resolve().parent / "route_probe"
# Each server process's own statement of what it runs (process_record/README.md): asked for with the sources.
PROCESS_RECORD = Path(__file__).resolve().parent / "process_record"


def check_request(
    plan: dict, tracelens: Path | None, timing_only: bool = False, route_record: bool = False
) -> None:
    if timing_only and tracelens is not None:
        raise Refused("a profile of the steps' times alone records no shapes: no --tracelens")
    if timing_only and route_record:
        raise Refused("a profile of the steps' times alone mounts no probe: no --route-record")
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


def _wait(
    condition: Callable[[], bool], server: Server, timeout: float, what: str, poll: float = POLL_S
) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if server.process.poll() is not None:
            raise RuntimeError(f"the server exited with code {server.process.returncode}, waiting for {what}")
        if time.monotonic() >= deadline:
            raise RuntimeError(f"no {what} after {timeout:.0f} s")
        time.sleep(poll)


def _is_in(phase: str, server: Server, conc: int) -> bool:
    """SGLang prefills what waits before it goes on decoding."""
    loads = _request(server, "/v1/loads")["loads"]
    if any(load["num_waiting_reqs"] for load in loads):
        return phase == "prefill"
    return phase == "decode" and sum(load["num_running_reqs"] for load in loads) == conc


@contextmanager
def _load(argv: list[str], inferencex: Path, log: Path):
    """The workload's client, running; it is stopped once the window is captured."""
    env = {**client.environment(inferencex), "PYTHONUNBUFFERED": "1"}
    process = start_server(argv, env, log, inferencex)
    try:
        yield process
    finally:
        stop(process)


def _trace_file(traces: Path, phase: str, rank: int) -> Path | None:
    """SGLang names a rank's trace <profile id>-TP-<rank>[-DP-..][-EP-..].trace.json.gz."""
    return next(iter(sorted(traces.glob(f"{phase}-TP-{rank}[.-]*trace.json.gz"))), None)


def _read_trace(file: Path, out: Path, phase: str, rank: int) -> dict:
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
        "phase": phase,
        "steps": dict(steps),
        "kernels": kernels,
    }


def _file_entry(file: Path, out: Path) -> dict:
    return {"file": str(file.relative_to(out)), "bytes": file.stat().st_size}


def _capture(phase: str, server: Server, conc: int, ranks: range, capture: dict) -> dict:
    """Capture the steps of a phase, and return once the traces of all ranks are complete."""
    _wait(
        lambda: _is_in(phase, server, conc),
        server,
        LOAD_TIMEOUT_S,
        f"{phase} at concurrency {conc}",
        PHASE_POLL_S,
    )
    window = {"phase": phase, "steps": WINDOWS[phase], "started_at": utc_now()}
    print(f"[{utc_now()}] capturing {WINDOWS[phase]} steps of {phase} at concurrency {conc}", flush=True)
    request = {**capture, "profile_id": phase, "num_steps": WINDOWS[phase]}
    _request(server, "/start_profile", request, timeout=EXPORT_TIMEOUT_S)
    traces = Path(capture["output_dir"])
    _wait(
        lambda: all(_trace_file(traces, phase, rank) for rank in ranks),
        server,
        EXPORT_TIMEOUT_S,
        f"{phase} trace of every rank",
    )
    # The profile has ended by itself after its steps, so SGLang answers this with an error, once its scheduler is done
    # with the export: the answer says that the files are complete.
    try:
        _request(server, "/stop_profile", {}, timeout=EXPORT_TIMEOUT_S)
    except urllib.error.HTTPError:
        pass
    return {**window, "exported_at": utc_now()}


def _keep_sources(env: dict[str, str], framework: str, out: Path) -> dict[str, str]:
    """Copy to sources/ the Python files of the engine and AITER that a process in the server's environment imports,
    and name them in sources.json: the stacks' line numbers are held against them. A package that is not found is
    left out."""
    asked = [sys.executable, "-c", FIND_PACKAGES, framework, "aiter"]
    found = subprocess.run(asked, env=env, cwd=out, capture_output=True, text=True, timeout=300)
    roots = json.loads(found.stdout.splitlines()[-1]) if found.returncode == 0 else {}
    kept = {}
    for package, root in roots.items():
        if root:
            shutil.copytree(root, out / "sources" / package / package, ignore=_but_python)
            kept[package] = f"sources/{package}"
    if kept:
        write_json(out / "sources.json", kept)
    return kept


def _but_python(directory: str, names: list[str]) -> list[str]:
    return [
        name
        for name in names
        if name == "__pycache__" or not (name.endswith(".py") or os.path.isdir(os.path.join(directory, name)))
    ]


def run(
    session: Session,
    tracelens: Path | None,
    waves_before_window: int = WAVES_BEFORE_WINDOW,
    timing_only: bool = False,
    route_record: bool = False,
    keep_sources: bool = False,
) -> str:
    """``timing_only``: capture the steps and the kernels for their times alone: stacks, shapes and the trace of the
    graphs' capture are left off, each of which slows the engine. ``route_record``: mount the route probe.
    ``keep_sources``: copy the engine's and AITER's Python files beside the traces, and, unless ``timing_only``, have
    each server process state what it loaded."""
    (version,), plan, host, out = session.versions, session.plan, session.host, session.out
    (workload,) = plan["workloads"]
    (conc,) = workload["concurrency"]
    traces = out / "traces"
    # A profile needs the dry run: it compiles the kernels, and times the waves the window waits for.
    waves = workload["dry_run_prompts_per_conc"] or workload["num_prompts_per_conc"]
    warm_up = {**workload, "dry_run_prompts_per_conc": waves}
    env, arguments, hooks = {"SGLANG_TORCH_PROFILER_DIR": str(traces)}, (), []
    if not timing_only:
        env["SGLANG_GRAPH_BATCH_CAPTURE"] = "1"
        arguments = PROFILER_ARGUMENTS
    if route_record:
        env["PS_ROUTE_ATTRS_DIR"] = str(out / "route_attrs")
        hooks.append(ROUTE_PROBE)
    if keep_sources and not timing_only:
        env["PS_PROCESS_RECORD_DIR"] = str(out / "processes")
        hooks.append(PROCESS_RECORD)
    if tracelens is not None:
        env["TRACELENS_SHAPE_DISCOVERY"] = "1"
        hooks.append(tracelens / SHAPE_TOOL)
    if hooks:
        # each hooks in through a sitecustomize: ours run the next one on the path, so the shape tool's comes last
        env["PYTHONPATH"] = os.pathsep.join(map(str, hooks))
    capture = {
        "output_dir": str(traces),
        "activities": ["CPU", "GPU"],
        "with_stack": not timing_only,
        "record_shapes": not timing_only,
        "detailed_annotations": True,
        "merge_profiles": False,
    }
    session.results["capture"] = {
        "arguments": arguments,
        "env": env,
        "request": capture,
        "waves_before_window": waves_before_window,
    }
    env = {**env, "SGLANG_ADMIN_API_KEY": ADMIN_KEY}
    served = session.server_environment(version, env)
    with session.server(version, out / "server", env, arguments) as server:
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
            time.sleep(timing["dry_run_s"] / waves * waves_before_window)
            ranks = range(plan["recipe"]["gpus"])
            windows = [_capture(phase, server, conc, ranks, capture) for phase in WINDOWS]
            is_load_held = load.poll() is None
    manifest = {
        "workload": session.results["workload"],
        "requests_in_flight": conc,
        "windows": windows,
        "traces": [
            _read_trace(_trace_file(traces, phase, rank), out, phase, rank)
            for phase in WINDOWS
            for rank in ranks
        ],
        "graph_captures": [
            _file_entry(file, out) for file in sorted((traces / "graph_capture_profile").glob("*.json.gz"))
        ],
        "switches": {name: served.get(name) for name in SWITCHES},
    }
    if keep_sources:
        manifest["sources"] = _keep_sources(served, plan["framework"]["id"], out)
    write_json(out / "manifest.json", manifest)
    problems = [f"{trace['file']} has no GPU kernel" for trace in manifest["traces"] if not trace["kernels"]]
    problems += [
        f"{trace['file']} has no {trace['phase']} step"
        for trace in manifest["traces"]
        if not STEPS[trace["phase"]] & set(trace["steps"])
    ]
    if not (timing_only or manifest["graph_captures"]):
        problems.append("no trace of the CUDA graphs' capture")
    if not is_load_held:
        problems.append("the client ended before the windows did")
    session.results["error"] = "; ".join(problems) or None
    return "failed" if problems else "captured"
