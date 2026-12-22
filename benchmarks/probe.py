"""One-off probe of the pilot workload: which AKLR ops are served, the baseline's noise, and one trace."""

import json
import os
import re
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from e2e_perf import client
from e2e_perf.runtime import switches
from e2e_perf.utils import metrics_of
from utils.files import hub_view, read_json, snapshot
from utils.image import execution_identity
from utils.inferencex import fetch
from utils.server import available_port, execution_env, start_server, stop, wait_gpus_idle, wait_ready

ROOT = Path(__file__).resolve().parents[1]
OUT, WORK, TRACES = ROOT / "probe-out/run", Path("/tmp/probe-work"), Path("/tmp/probe-traces")
CONC = 48
plan = read_json("/tmp/probe-plan/plan.json")
recipe, workload = plan["recipe"], plan["workloads"][0]
_, image_env = execution_identity(plan)
model = snapshot(plan["weights"], Path("/mnt/hf_cache"))
os.environ["HF_HUB_CACHE"] = str(hub_view(Path("/mnt/hf_cache"), WORK / "hf-hub"))
infx = fetch(plan["client"]["repo"], plan["client"]["sha"], WORK / "infx", ("/inferencex-e2e/infx/",),
             "inferencex-e2e/infx") / "inferencex-e2e"  # fmt: skip
OUT.mkdir(parents=True, exist_ok=True)
TRACES.mkdir(exist_ok=True)
summary = {"timings": {}, "points": [], "errors": {}}


def save():
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


def post(url, body=None):
    request = urllib.request.Request(url, json.dumps(body or {}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=1200) as response:
        return response.read().decode()


@contextmanager
def server(name, env=None, options=()):
    wait_gpus_idle()
    port = available_port()
    values = {"${E2E_MODEL_PATH}": str(model), "${E2E_PORT}": str(port)}
    command = [values.get(arg, arg) for arg in recipe["launch"]["command"]] + list(options)
    environment = {
        **execution_env(image_env),
        **recipe["launch"]["env"],
        **switches("sglang", "enabled"),
        "AKLR_MEASURED_DIR": str(ROOT / "probe-out/validation/schemas"),
        **(env or {}),
    }
    began = time.monotonic()
    process = start_server(command, environment, OUT / f"{name}.server.log")
    try:
        wait_ready(f"http://127.0.0.1:{port}", process, 7200, 5)
        summary["timings"][f"{name} start"] = round(time.monotonic() - began)
        save()
        yield f"http://127.0.0.1:{port}"
    finally:
        stop(process)


def load(url, name, dry_run=False):
    result = OUT / f"{name}.json"
    began = time.monotonic()
    argv = client.client_argv(url, recipe["served_model_name"], str(model), workload, CONC, result, dry_run=dry_run)
    code = client.run(argv, infx, OUT / f"{name}.client.log", 3600)
    summary["timings"][name] = round(time.monotonic() - began)
    if code:
        raise RuntimeError(f"{name}: client exited with {code}")
    if not dry_run:
        raw = read_json(result)
        point = metrics_of(raw, recipe["gpus"], client.num_prompts(workload, CONC))
        keys = ("total_token_throughput", "p90_ttft_ms", "p90_tpot_ms", "mean_ttft_ms", "mean_tpot_ms", "duration")
        summary["points"].append({"name": name, **{key: raw.get(key) for key in keys}, "metrics": point})
    save()


def step(name, run):
    try:
        run()
    except Exception as error:  # the later steps are worth having without this one
        summary["errors"][name] = f"{type(error).__name__}: {error}"
        print(f"{name}: {error}", flush=True)
        save()


def list_served():
    export = OUT / "export"
    env = {"AKLR_TRACE": "all", "AKLR_EXPORT": "1", "AKLR_EXPORT_DIR": str(export)}
    with server("served", env) as url:
        load(url, "served-load", dry_run=True)
    log = (OUT / "served.server.log").read_text(errors="replace")
    lines = re.findall(r"\[aklr (?:op|plugin)\] .*", log)
    (OUT / "calls.txt").write_text("\n".join(sorted({re.sub(r"pid=\d+ ", "", line) for line in lines})))
    subprocess.run(["python3", "-m", "aklr", "export", "--from", export, "--to", OUT / "exported",
                    "--language", "triton"], cwd=ROOT, check=False)  # fmt: skip


def measure(name, repeats):
    with server(name) as url:
        load(url, f"{name}-dry-run", dry_run=True)
        for index in range(repeats):
            load(url, f"{name}-{index}")


def profile():
    env = {"SGLANG_GRAPH_BATCH_CAPTURE": "1", "SGLANG_TORCH_PROFILER_DIR": str(TRACES)}
    options = ("--enable-profile-cuda-graph", "--enable-shape-discovery-for-cuda-graph-profile")
    with server("profile", env, options) as url:
        load(url, "profile-dry-run", dry_run=True)
        argv = client.client_argv(url, recipe["served_model_name"], str(model), workload, CONC, OUT / "profile.json")
        with (OUT / "profile.client.log").open("w") as log:
            running = subprocess.Popen(argv, cwd=infx, env={**execution_env(), "PYTHONPATH": str(infx)},
                                       stdout=log, stderr=log)  # fmt: skip
            try:
                time.sleep(150)
                body = {"output_dir": str(TRACES), "num_steps": 60, "activities": ["CPU", "GPU"],
                        "record_shapes": True, "with_stack": False, "shape_discovery": True,
                        "detailed_annotations": True}  # fmt: skip
                print(post(f"{url}/start_profile", body), flush=True)
                time.sleep(120)
                files = [(str(p.relative_to(TRACES)), p.stat().st_size) for p in TRACES.rglob("*") if p.is_file()]
                summary["traces"] = files
                save()
            finally:
                running.terminate()
                running.wait()


step("served", list_served)
step("baseline-a", lambda: measure("baseline-a", 3))
step("baseline-b", lambda: measure("baseline-b", 2))
step("profile", profile)
print(json.dumps(summary, indent=1))
