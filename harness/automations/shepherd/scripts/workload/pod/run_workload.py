"""Run one stage of an inference workload in its SaFE pod, as UID 65534: profile, capture or e2e-verify.

run.sh starts it with INPUT_DIR (spec.json, execution.json), OUTPUT_DIR, WORK_DIR, PROFILER_SCRIPTS and
container.env's MAIN_SHA, REPOSITORY, TIMEOUT_MINUTES and HF_HUB_DIR. It checks the repository out at the
measured commit, installs AKLR into a venv over the image's packages, plans the workload with AKLR's suite
and runs the stage; what it returns is in OUTPUT_DIR, result.json last.
"""

import argparse
import contextlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

WORKLOAD_ARTIFACT_FILES = (
    "result.json",
    "log_tail.txt",
    "hotspot.json",
    "baseline.json",
    "report.html",
    "calls_summary.json",
    "changes.patch",
    "e2e_summary.json",
    "engagement.json",
)
OUTPUT_MAX_BYTES = 16 << 20
OUTPUT_TOTAL_MAX_BYTES = 15 << 20
DROPPABLE_FILES = ("report.html", "changes.patch", "baseline.json")
STAGES = ("profile", "capture", "e2e-verify")
SUITES = ("e2e_perf", "agentx")
TARGET = "mi355x"
PLUGIN_GROUPS = {"sglang": "sglang.srt.plugins", "vllm": "vllm.general_plugins"}
CONSOLE_SCRIPTS = ("sglang", "vllm")
AITER_REPOSITORY = "https://github.com/ROCm/aiter.git"
EXPORT_LANGUAGE = "flydsl"
POLL_SECONDS = 5
DEADLINE_MARGIN_SECONDS = 300
ANALYSIS_RESERVE_SECONDS = 1800
ENGAGEMENT_RESERVE_SECONDS = 2700
UNPROFILED_SECONDS, PROFILED_SECONDS = 30, 10
WINDOW_TIMEOUT_SECONDS = 1800
SCRIPT_TIMEOUT_SECONDS = 600
STOP_GRACE_SECONDS = 180
ENGAGEMENT_DURATION_SECONDS = 120
ENGAGEMENT_PROMPTS = 8
TOP_HOTSPOTS = 10
MAX_LISTED_AXES = 64
GIT_TRIES = 3
SHA_PATTERN = re.compile(r"[0-9a-f]{40}")
HF_REPO_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
E2E_RAW_METRIC = re.compile(
    r"(?:mean|median|p[0-9]+)_(?:ttft|tpot|itl|e2el)_ms|total_token_throughput|output_throughput"
    r"|request_throughput"
)
HEADLINE_METRICS = ("tput_per_gpu", "p90_full_response_intvty")
AGENTX_LATENCY_STATS = ("mean", "p50", "p90", "p99")
CALL_FILES = "calls.pid*.jsonl"
RESEAL_AGENTX = """
import json, sys
from agentx import serving_config as sc
path, extra_env, points = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
spec = json.load(open(path))
for point in spec["points"]:
    point["launch"]["env"].update(extra_env)
selection = spec["selection"]
if points:
    selection["points"] = [point for point in selection["points"] if point in points]
    selection["points_requested"] = ",".join(selection["points"])
selection["spec_sha256"] = sc.spec_sha256(spec)
sc.seal_selection(selection)
json.dump(spec, open(path, "w"), indent=1)
"""
VERIFY_INSTALL = """
import sys
from importlib.metadata import entry_points
from pathlib import Path
import aklr
assert Path(aklr.__file__).resolve().is_relative_to(Path(sys.argv[2]).resolve()), aklr.__file__
assert any(ep.name == "aklr" for ep in entry_points(group=sys.argv[1])), f"{sys.argv[1]} has no AKLR plugin"
print("aklr", aklr.__file__, "plugin", sys.argv[1])
"""
VERIFY_AITER = """
import json, sys
from importlib.metadata import distribution
from pathlib import Path
import aiter, triton
dist = distribution("amd-aiter")
assert Path(aiter.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()), aiter.__file__
commit = json.loads(dist.read_text("direct_url.json"))["vcs_info"]["commit_id"]
assert commit == sys.argv[1], commit
assert triton.__version__ == sys.argv[2], f"the image's Triton {sys.argv[2]} became {triton.__version__}"
print("amd-aiter", dist.version, "at", aiter.__file__)
"""


class StageError(Exception):
    pass


def log(text):
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] run_workload: {text}", flush=True)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def snapshot_path(hub, weights):
    """The snapshot of the pinned revision, read directly: refs/main of a shared hub may be another."""
    repo, revision = weights.get("repo"), weights.get("revision")
    if not isinstance(repo, str) or not HF_REPO_PATTERN.fullmatch(repo) or ".." in repo:
        raise ValueError(f"weights.repo {repo!r} is not <org>/<name>")
    if not isinstance(revision, str) or not SHA_PATTERN.fullmatch(revision):
        raise ValueError(f"weights.revision {revision!r} is not a 40-character commit")
    return Path(hub) / f"models--{repo.replace('/', '--')}" / "snapshots" / revision


def relative_change(enabled, disabled):
    numbers = all(
        isinstance(value, (int, float)) and not isinstance(value, bool) for value in (enabled, disabled)
    )
    if not numbers or not math.isfinite(enabled) or not math.isfinite(disabled) or disabled <= 0:
        return None
    return enabled / disabled - 1


def geomean_change(changes):
    ratios = [1 + change for change in changes if change is not None and change > -1]
    if not ratios:
        return None
    return math.exp(sum(math.log(ratio) for ratio in ratios) / len(ratios)) - 1


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def e2e_perf_point_metrics(point):
    metrics = {name: point.get(name) for name in HEADLINE_METRICS if is_number(point.get(name))}
    raw = point.get("raw") if isinstance(point.get("raw"), dict) else {}
    metrics.update(
        {name: value for name, value in raw.items() if E2E_RAW_METRIC.fullmatch(name) and is_number(value)}
    )
    return metrics


def agentx_point_metrics(point):
    metrics = {name: point.get(name) for name in HEADLINE_METRICS if is_number(point.get(name))}
    raw = point.get("raw_data") if isinstance(point.get("raw_data"), dict) else {}
    request = raw.get("request_metrics") if isinstance(raw.get("request_metrics"), dict) else {}
    latency = request.get("latency") if isinstance(request.get("latency"), dict) else {}
    for name, stats in sorted(latency.items()):
        if isinstance(stats, dict):
            for stat in AGENTX_LATENCY_STATS:
                if is_number(stats.get(stat)):
                    metrics[f"{name}_{stat}"] = stats[stat]
    return metrics


def paired_points(suite, results):
    """(point id, disabled point, enabled point) in run order, each mode's point or None."""
    if suite == "e2e_perf":
        modes = results.get("modes") or {}
        by_mode = {
            mode: {
                f"{point.get('workload')}/c{point.get('conc')}": point
                for point in (modes.get(mode) or {}).get("points") or []
            }
            for mode in ("disabled", "enabled")
        }
    else:
        control = results.get("control") or {}
        by_mode = {
            "disabled": {
                f"{point.get('arm')}:{point.get('conc')}": point for point in control.get("points") or []
            },
            "enabled": {
                f"{point.get('arm')}:{point.get('conc')}": point for point in results.get("points") or []
            },
        }
    keys = list(dict.fromkeys([*by_mode["disabled"], *by_mode["enabled"]]))
    return [(key, by_mode["disabled"].get(key), by_mode["enabled"].get(key)) for key in keys]


def summarize_e2e(suite, results):
    """Per point, AKLR disabled and enabled as one pod measured them, and the relative change of each metric."""
    metrics_of = e2e_perf_point_metrics if suite == "e2e_perf" else agentx_point_metrics
    rows, changes_by_metric = [], {}
    for key, disabled, enabled in paired_points(suite, results):
        row = {"point": key}
        for mode, point in (("disabled", disabled), ("enabled", enabled)):
            point = point or {}
            row[mode] = {
                "status": point.get("status", "not-measured"),
                "error": point.get("error"),
                "metrics": metrics_of(point) if point.get("status") == "ok" else {},
            }
        paired = row["disabled"]["status"] == row["enabled"]["status"] == "ok"
        row["paired"] = paired
        row["change"] = {}
        if paired:
            off, on = row["disabled"]["metrics"], row["enabled"]["metrics"]
            for name in sorted(set(off) & set(on)):
                row["change"][name] = relative_change(on[name], off[name])
                changes_by_metric.setdefault(name, []).append(row["change"][name])
        rows.append(row)
    run = results.get("run") if isinstance(results.get("run"), dict) else {}
    return {
        "suite": suite,
        "run": {
            key: run.get(key)
            for key in ("id", "completed", "error", "aklr_sha", "source_dirty", "diagnostic")
        },
        "points": rows,
        "paired": sum(row["paired"] for row in rows),
        "geomean_change": {
            name: geomean_change(changes_by_metric.get(name, [])) for name in HEADLINE_METRICS
        },
    }


def summarize_calls(directory):
    """The calls AKLR_EXPORT recorded: per contract, how often a kernel served them and why they fell back."""
    contracts, unreadable = {}, 0
    for path in sorted(Path(directory).glob(CALL_FILES)) if Path(directory).is_dir() else []:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                record = json.loads(line)
                contract_id, n_calls = record["contract_id"], record["n_calls"]
                if not isinstance(contract_id, str) or not isinstance(n_calls, int) or n_calls < 1:
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                unreadable += 1
                continue
            entry = contracts.setdefault(
                contract_id,
                {
                    "n_calls": 0,
                    "served": 0,
                    "out_of_contract": 0,
                    "fallbacks": {},
                    "points": set(),
                    "axes": set(),
                },
            )
            entry["n_calls"] += n_calls
            reason, point = record.get("fallback_reason"), record.get("point")
            if reason is None:
                entry["served"] += n_calls
            else:
                entry["fallbacks"][str(reason)] = entry["fallbacks"].get(str(reason), 0) + n_calls
            if isinstance(point, dict):
                entry["points"].add(json.dumps(point, sort_keys=True))
                if isinstance(point.get("axes"), dict):
                    entry["axes"].add(json.dumps(point["axes"], sort_keys=True))
            else:
                entry["out_of_contract"] += n_calls
    summary = {}
    for contract_id, entry in sorted(contracts.items()):
        axes = sorted(entry.pop("axes"))
        summary[contract_id] = {
            **entry,
            "fallbacks": dict(sorted(entry["fallbacks"].items())),
            "points": len(entry["points"]),
            "distinct_axes": len(axes),
            "axes": [json.loads(item) for item in axes[:MAX_LISTED_AXES]],
            "outcomes": {"served": entry["served"], **dict(sorted(entry["fallbacks"].items()))},
        }
    return {
        "contracts": summary,
        "n_calls": sum(entry["n_calls"] for entry in summary.values()),
        "served": sum(entry["served"] for entry in summary.values()),
        "unreadable_lines": unreadable,
    }


def summarize_engagement(calls):
    contracts = calls["contracts"]
    return {
        **calls,
        "delivered_served": {contract_id: entry["served"] for contract_id, entry in contracts.items()},
        "contracts_served": sorted(cid for cid, entry in contracts.items() if entry["served"] > 0),
        "contracts_not_served": sorted(cid for cid, entry in contracts.items() if entry["served"] == 0),
    }


def top_hotspots(hotspot, count=TOP_HOTSPOTS):
    rows = []
    for entry in (hotspot.get("hotspots") or [])[:count]:
        if isinstance(entry, dict):
            share = entry.get("share_of_step") if isinstance(entry.get("share_of_step"), dict) else {}
            rows.append(
                {
                    **{
                        key: entry.get(key) for key in ("id", "kind", "title", "stratum", "status", "verdict")
                    },
                    "share_of_step": share.get("median"),
                }
            )
    return rows


def rewrite_console_script(text, python):
    """A console script of the image's Python, run by the venv's: the server then sees AKLR."""
    first, _, rest = text.partition("\n")
    if not first.startswith("#!") or "python" not in first:
        return None
    return f"#!{python}\n{rest}"


def enforce_output_budget(output):
    """Drop the largest optional files first, so what returns fits one campaign's artifact."""
    dropped = []
    sizes = {
        name: (output / name).stat().st_size for name in WORKLOAD_ARTIFACT_FILES if (output / name).is_file()
    }
    for name in DROPPABLE_FILES:
        if sum(sizes.values()) <= OUTPUT_TOTAL_MAX_BYTES:
            break
        if name in sizes:
            (output / name).unlink()
            dropped.append(name)
            del sizes[name]
    for name, size in list(sizes.items()):
        if size > OUTPUT_MAX_BYTES:
            (output / name).unlink()
            dropped.append(name)
    return dropped


class Workload:
    def __init__(self, spec, environ, started):
        self.spec, self.environ = spec, environ
        self.input, self.output = Path(environ["INPUT_DIR"]), Path(environ["OUTPUT_DIR"])
        self.work, self.profiler = Path(environ["WORK_DIR"]), Path(environ["PROFILER_SCRIPTS"])
        self.hub = Path(environ["HF_HUB_DIR"])
        self.deadline = started + int(environ["TIMEOUT_MINUTES"]) * 60 - DEADLINE_MARGIN_SECONDS
        self.repo, self.venv = self.work / "aklr", self.work / "venv"
        self.benchmarks, self.python = self.repo / "benchmarks", str(self.work / "venv/bin/python")
        self.sha = spec.get("branch_sha") or environ["MAIN_SHA"]
        self.run_id = spec["id"]
        self.steps, self.env = [], None

    def remaining(self):
        return self.deadline - time.monotonic()

    def run(self, name, argv, *, cwd=None, env=None, timeout=None, check=True):
        timeout = self.remaining() if timeout is None else min(timeout, self.remaining())
        if timeout <= 0:
            raise StageError(f"{name}: no time is left before the pod's timeout")
        began = time.monotonic()
        log(f"{name}: {' '.join(map(str, argv))[:400]}")
        try:
            code = subprocess.run(
                [str(arg) for arg in argv], cwd=cwd, env=env or self.env, timeout=timeout, check=False
            ).returncode
        except subprocess.TimeoutExpired:
            code = 124
        self.steps.append({"name": name, "exit_code": code, "seconds": round(time.monotonic() - began, 1)})
        if code and check:
            raise StageError(f"{name} exited {code}")
        return code

    def git(self, name, *args, check=True):
        return self.run(name, ["git", "-C", self.repo, *args], env=self.base_env(), check=check)

    def base_env(self):
        env = {key: value for key, value in self.environ.items() if key != "PYTHONHOME"}
        env.update(HOME=str(self.work / "home"), TMPDIR=str(self.work / "tmp"), GIT_TERMINAL_PROMPT="0")
        return env

    def fetch(self, sha):
        url = f"https://github.com/{self.environ['REPOSITORY']}.git"
        for attempt in range(1, GIT_TRIES + 1):
            if not self.git(f"fetch {sha[:12]}", "fetch", "-q", "--depth=1", url, sha, check=False):
                return
            time.sleep(20 * attempt)
        raise StageError(f"could not fetch {sha} of {self.environ['REPOSITORY']}")

    def check_out(self):
        for name in ("home", "tmp", "cache"):
            (self.work / name).mkdir(parents=True, exist_ok=True)
        self.repo.mkdir(parents=True)
        self.git("git init", "init", "-q")
        main_sha = self.environ["MAIN_SHA"]
        self.fetch(main_sha)
        if self.spec.get("branch"):
            self.fetch(self.spec["branch_sha"])
        self.git("checkout", "checkout", "-q", "--detach", self.sha)
        head = subprocess.run(
            ["git", "-C", self.repo, "rev-parse", "HEAD"], capture_output=True, text=True, env=self.base_env()
        ).stdout.strip()
        if head != self.sha:
            raise StageError(f"the checkout is at {head!r}, not {self.sha}")
        if self.spec.get("branch"):
            with (self.output / "changes.patch").open("wb") as patch:
                subprocess.run(
                    ["git", "-C", self.repo, "diff", "--binary", main_sha, self.sha],
                    stdout=patch,
                    env=self.base_env(),
                    check=False,
                )
        status = subprocess.run(
            ["git", "-C", self.repo, "status", "--porcelain", "--untracked-files=all"],
            capture_output=True,
            text=True,
            env=self.base_env(),
        )
        return "false" if status.returncode == 0 and not status.stdout.strip() else "true"

    def install(self, dirty):
        cache = self.work / "cache"
        env = self.base_env()
        env.update(
            VIRTUAL_ENV=str(self.venv),
            PATH=f"{self.venv / 'bin'}:{env.get('PATH', os.defpath)}",
            XDG_CACHE_HOME=str(cache),
            FLYDSL_RUNTIME_CACHE_DIR=str(cache / "flydsl-runtime"),
            FLYDSL_AUTOTUNE_CACHE_DIR=str(cache / "flydsl-autotune"),
            TRITON_CACHE_DIR=str(cache / "triton"),
            AKLR_KERNEL_CACHE_DIR=str(cache / "aklr-kernels"),
            PIP_CACHE_DIR=str(cache / "pip"),
            PIP_DISABLE_PIP_VERSION_CHECK="1",
            PIP_NO_INPUT="1",
            AKLR_COMPAT_PATCHES_STRICT="1",
            AKLR_EXECUTION_FILE=str(self.input / "execution.json"),
            AKLR_SOURCE_DIRTY=dirty,
            HF_HUB_CACHE=str(self.hub),
            HF_HUB_OFFLINE="1",
            SGLANG_SET_CPU_AFFINITY="0",
            GITHUB_SHA=self.sha,
            PYTHONUNBUFFERED="1",
        )
        self.run(
            "venv",
            [sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", self.venv],
            env=env,
        )
        pip = [self.python, "-m", "pip", "install", "--no-deps", "--no-build-isolation"]
        self.run("install AKLR", [*pip, "-e", self.repo], env=env)
        group = PLUGIN_GROUPS[self.spec["framework"]]
        self.run("check AKLR", [self.python, "-c", VERIFY_INSTALL, group, self.repo], env=env, cwd=self.work)
        for name in CONSOLE_SCRIPTS:
            self.link_console_script(name, env)
        self.env = env

    def link_console_script(self, name, env):
        found = shutil.which(name, path=env["PATH"].partition(":")[2] or None)
        if not found:
            return
        try:
            text = Path(found).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return
        script = rewrite_console_script(text, self.python)
        if script is not None:
            target = self.venv / "bin" / name
            target.write_text(script, encoding="utf-8")
            target.chmod(0o755)
            log(f"{name}: {found} runs with {self.python}")

    def install_stack_aiter(self):
        aiter_sha = read_json(self.repo / "stack.json")["aiter"]
        if not isinstance(aiter_sha, str) or not SHA_PATTERN.fullmatch(aiter_sha):
            raise StageError(f"stack.json's aiter {aiter_sha!r} is not a commit")
        triton = subprocess.run(
            [self.python, "-c", "import triton; print(triton.__version__)"],
            capture_output=True,
            text=True,
            env=self.env,
        ).stdout.strip()
        env = {**self.env, "AITER_USE_SYSTEM_TRITON": "1"}
        self.env["AITER_JIT_DIR"] = env["AITER_JIT_DIR"] = str(self.work / "cache/aiter-jit")
        requirement = f"amd-aiter @ git+{AITER_REPOSITORY}@{aiter_sha}"
        argv = [self.python, "-m", "pip", "install", "--no-deps", "--ignore-installed", requirement]
        self.run("install stack.json's AITER", argv, env=env)
        self.run("check AITER", [self.python, "-c", VERIFY_AITER, aiter_sha, triton], env=env, cwd=self.work)

    def plan(self):
        """Plan the target with the suite, narrowed to the spec's points; the plan file."""
        spec, out = self.spec, self.work / "plan"
        common = ["--out", out, "--run-id", self.run_id]
        if spec["suite"] == "e2e_perf":
            argv = [self.python, "-m", "e2e_perf", "plan", "--models", spec["model"], "--frameworks"]
            argv += [spec["framework"], "--commit", self.sha, "--gpu-runner", "aklr-safe", "--force", *common]
            self.run("plan", argv, cwd=self.benchmarks)
            plan_file = out / "models" / spec["model"] / "targets" / TARGET / "frameworks" / spec["framework"]
            plan_file = plan_file / "plan.json"
            plan = read_json(plan_file)
            if spec.get("points"):
                for workload in plan["workloads"]:
                    workload["concurrency"] = [
                        conc for conc in workload["concurrency"] if conc in spec["points"]
                    ]
                write_json(plan_file, plan)
            aiter = plan["recipe"].get("aiter", "image")
        else:
            argv = [self.python, "-m", "agentx", "plan", "--models", spec["model"], "--targets", TARGET]
            argv += ["--frameworks", spec["framework"], *common]
            if spec.get("points"):
                argv += ["--points", ",".join(spec["points"])]
            self.run("plan", argv, cwd=self.benchmarks)
            found = sorted(out.rglob("serving.json"))
            if len(found) != 1:
                raise StageError(f"the plan has {len(found)} serving.json, not one")
            plan_file = found[0]
            aiter = read_json(plan_file)["framework"].get("aiter", "image")
        if aiter == "stack":
            self.install_stack_aiter()
        return plan_file

    def derived_plan(self, plan_file, name, extra_env, single_point=False, prompts=None):
        """A copy of the plan whose servers get extra_env, narrowed to its first point when asked."""
        copy = self.work / name / plan_file.name
        copy.parent.mkdir(parents=True, exist_ok=True)
        plan = read_json(plan_file)
        if self.spec["suite"] == "e2e_perf":
            plan["recipe"]["launch"]["env"].update(extra_env)
            if single_point:
                first = next(workload for workload in plan["workloads"] if workload["concurrency"])
                first["concurrency"] = [min(first["concurrency"])]
                plan["workloads"] = [first]
            if prompts:
                for workload in plan["workloads"]:
                    workload.update(num_prompts_per_conc=1, min_num_prompts=prompts)
            write_json(copy, plan)
            return copy
        write_json(copy, plan)
        points = plan["selection"]["points"][:1] if single_point else []
        argv = [self.python, "-c", RESEAL_AGENTX, copy, json.dumps(extra_env), json.dumps(points)]
        self.run(f"reseal {name}", argv, cwd=self.benchmarks)
        return copy

    def start_sweep(self, plan_file, out, diagnostic, duration=None):
        spec = self.spec
        argv = [self.python, "-m", spec["suite"], "sweep", "--in-container", "--out", out]
        argv += ["--work", self.work / f"{out.name}-work", "--run-id", self.run_id]
        if spec["suite"] == "e2e_perf":
            argv += ["--plan", plan_file]
        else:
            argv += ["--serving", plan_file, "--model-path", snapshot_path(self.hub, spec["weights"])]
            if duration:
                argv += ["--duration", duration]
        if diagnostic:
            argv.append("--diagnostic")
        out.mkdir(parents=True, exist_ok=True)
        log(f"sweep: {' '.join(map(str, argv))[:400]}")
        return subprocess.Popen(
            [str(arg) for arg in argv], cwd=self.benchmarks, env=self.env, start_new_session=True
        )

    def stop_sweep(self, process, out):
        if process.poll() is None:
            log("stopping the sweep")
            with contextlib.suppress(ProcessLookupError):
                process.send_signal(signal.SIGINT)
            try:
                process.wait(STOP_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        for path in out.rglob("up.json"):
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                if read_json(path).get("status") == "serving":
                    os.killpg(int(read_json(path)["pid"]), signal.SIGKILL)
        return process.returncode

    def wait_sweep(self, process, out, until):
        while process.poll() is None and time.monotonic() < until:
            time.sleep(POLL_SECONDS)
        return process.returncode if process.poll() is not None else self.stop_sweep(process, out)

    def serving(self, out):
        """The newest up.json of a server still serving, and what it says."""
        found = []
        for path in out.rglob("up.json"):
            with contextlib.suppress(OSError, ValueError):
                up = read_json(path)
                if isinstance(up, dict) and up.get("status") == "serving" and up.get("url"):
                    found.append((path.stat().st_mtime, path, up))
        return max(found, key=lambda item: item[0])[1:] if found else (None, None)

    def wait_serving(self, process, out, until):
        while time.monotonic() < until:
            path, up = self.serving(out)
            if path is not None:
                return path, up
            if process.poll() is not None:
                return None, None
            time.sleep(POLL_SECONDS)
        return None, None

    def profiler_script(self, name, *args, timeout=SCRIPT_TIMEOUT_SECONDS, check=False):
        return self.run(
            name, [self.python, self.profiler / name, *args], cwd=self.work, timeout=timeout, check=check
        )

    def stage_profile(self, plan_file, result):
        out, capture = self.work / "profile-run", self.work / "capture"
        process = self.start_sweep(plan_file, out, diagnostic=True, duration=self.spec.get("duration_s"))
        try:
            up_path, up = self.wait_serving(process, out, self.deadline - ANALYSIS_RESERVE_SECONDS)
            if up_path is None:
                raise StageError("the diagnostic server never served")
            capture.mkdir()
            with contextlib.suppress(OSError, ValueError):
                with urllib.request.urlopen(f"{up['url'].rstrip('/')}/metrics", timeout=30) as response:
                    (capture / "run-start.prom").write_bytes(response.read())
            pid = ["--pid", str(up["pid"])] if isinstance(up.get("pid"), int) else []
            describe = ["--up", up_path, *pid]
            self.profiler_script(
                "describe_server.py", *describe, "--output", capture / "manifest.json", check=True
            )
            preflight = self.profiler_script(
                "preflight.py",
                "--manifest",
                capture / "manifest.json",
                "--output",
                capture / "preflight.json",
            )
            result["preflight_exit_code"] = preflight
            windows = self.take_windows(process, out, up_path, capture)
            result["windows"] = windows
            if self.serving(out)[0] == up_path and process.poll() is None:
                self.profiler_script(
                    "describe_server.py", *describe, "--output", capture / "manifest-end.json"
                )
            if not any(window["profiled"] and window["exit_code"] == 0 for window in windows):
                raise StageError("no profiled window was taken")
            self.wait_sweep(process, out, self.deadline - ANALYSIS_RESERVE_SECONDS)
        finally:
            self.stop_sweep(process, out)
        profile_dir = up.get("profile_dir") or str(capture)
        traces = ["--traces", profile_dir] if Path(profile_dir).is_dir() else []
        self.profiler_script("analyze_capture.py", capture, *traces, timeout=self.remaining(), check=True)
        for name in ("hotspot.json", "baseline.json", "report.html"):
            if (capture / name).is_file():
                shutil.copyfile(capture / name, self.output / name)
        if not (self.output / "hotspot.json").is_file():
            raise StageError("analyze_capture.py wrote no hotspot.json")
        hotspot = read_json(self.output / "hotspot.json")
        result["top_hotspots"] = top_hotspots(hotspot)
        result["coverage_warnings"] = hotspot.get("coverage_warnings") or []

    def take_windows(self, process, out, up_path, capture):
        count, windows = self.spec["profile_windows"], []
        plans = []
        for index in range(1, count + 1):
            where = f"paired window {index} of {count} at the planned load"
            plans.append(
                (f"u{index}", UNPROFILED_SECONDS, [], f"{where}: unprofiled, the baseline of p{index}")
            )
            plans.append((f"p{index}", PROFILED_SECONDS, ["--profile"], f"{where}: profiled beside u{index}"))
        stacks = ["--profile", "--profile-arg", "with_stack=true", "--profile-arg", "record_shapes=true"]
        plans.append(
            ("s0", PROFILED_SECONDS, stacks, "Python stacks and shapes of the hotspots at the planned load")
        )
        for name, seconds, extra, reason in plans:
            if process.poll() is not None or self.serving(out)[0] != up_path:
                log(f"the server stopped serving before window {name}")
                break
            if self.remaining() < ANALYSIS_RESERVE_SECONDS + WINDOW_TIMEOUT_SECONDS:
                log(f"no time is left for window {name}")
                break
            argv = ["--up", up_path, "--seconds", seconds, "--manifest", capture / "manifest.json"]
            argv += ["--output", capture / name, "--reason", reason, *extra]
            code = self.profiler_script("observe_window.py", *argv, timeout=WINDOW_TIMEOUT_SECONDS)
            windows.append({"name": name, "profiled": bool(extra), "exit_code": code})
        return windows

    def run_with_export(self, plan_file, name, minutes=None, single_point=False):
        """A diagnostic sweep whose servers record their calls; the calls' directory."""
        calls = self.work / f"{name}-calls"
        extra = {"AKLR_EXPORT": "1", "AKLR_EXPORT_DIR": str(calls)}
        prompts = ENGAGEMENT_PROMPTS if single_point else None
        derived = self.derived_plan(plan_file, name, extra, single_point=single_point, prompts=prompts)
        out = self.work / f"{name}-run"
        duration = ENGAGEMENT_DURATION_SECONDS if single_point else self.spec.get("duration_s")
        if duration is None and minutes:
            duration = minutes * 60
        process = self.start_sweep(derived, out, diagnostic=True, duration=duration)
        try:
            up_path, _ = self.wait_serving(process, out, self.deadline)
            if up_path is None:
                raise StageError(f"the {name} server never served")
            until = self.deadline if minutes is None else min(self.deadline, time.monotonic() + minutes * 60)
            self.wait_sweep(process, out, until)
        finally:
            self.stop_sweep(process, out)
        return calls

    def stage_capture(self, plan_file, result):
        calls = self.run_with_export(plan_file, "capture", minutes=self.spec["capture_minutes"])
        summary = summarize_calls(calls)
        if summary["n_calls"]:
            export = subprocess.run(
                [self.python, "-m", "aklr", "export", "--from", calls, "--to", self.work / "export"]
                + ["--language", EXPORT_LANGUAGE],
                cwd=self.work,
                env=self.env,
                capture_output=True,
                text=True,
                timeout=max(1, min(SCRIPT_TIMEOUT_SECONDS, self.remaining())),
                check=False,
            )
            summary["export"] = {"exit_code": export.returncode, "lines": export.stdout.splitlines()[:200]}
        write_json(self.output / "calls_summary.json", summary)
        result["contracts"] = {
            contract_id: {key: entry[key] for key in ("n_calls", "served", "fallbacks", "points")}
            for contract_id, entry in summary["contracts"].items()
        }
        if not summary["n_calls"]:
            raise StageError("the capture recorded no call")

    def stage_e2e_verify(self, plan_file, result):
        out = self.work / "e2e-run"
        process = self.start_sweep(plan_file, out, diagnostic=False, duration=self.spec.get("duration_s"))
        try:
            code = self.wait_sweep(process, out, self.deadline - ENGAGEMENT_RESERVE_SECONDS)
        finally:
            self.stop_sweep(process, out)
        result["sweep_exit_code"] = code
        if not (out / "results.json").is_file():
            raise StageError("the paired sweep wrote no results.json")
        summary = summarize_e2e(self.spec["suite"], read_json(out / "results.json"))
        write_json(self.output / "e2e_summary.json", summary)
        result["e2e_summary"] = {key: summary[key] for key in ("paired", "geomean_change")}
        try:
            calls = self.run_with_export(plan_file, "engage", single_point=True)
            engagement = summarize_engagement(summarize_calls(calls))
            write_json(self.output / "engagement.json", engagement)
            result["engagement"] = {
                key: engagement[key] for key in ("delivered_served", "contracts_not_served", "n_calls")
            }
        except StageError as error:
            result["engagement"] = {"error": str(error)}
        if not summary["paired"]:
            raise StageError("no point was measured with AKLR both disabled and enabled")


def base_result(spec, sha):
    return {
        "id": spec.get("id"),
        "issue": spec.get("issue"),
        "slug": spec.get("slug"),
        "stage": spec.get("stage"),
        "suite": spec.get("suite"),
        "model": spec.get("model"),
        "framework": spec.get("framework"),
        "branch": spec.get("branch"),
        "sha": sha,
        "points": spec.get("points"),
        "status": "failed",
        "error": None,
        "started_at": utc_now(),
        "ended_at": None,
        "steps": [],
        "files": [],
    }


def run_stage(spec, environ):
    started = time.monotonic()
    workload = Workload(spec, environ, started)
    result = base_result(spec, workload.sha)
    stage = {
        "profile": workload.stage_profile,
        "capture": workload.stage_capture,
        "e2e-verify": workload.stage_e2e_verify,
    }[spec["stage"]]
    try:
        dirty = workload.check_out()
        workload.install(dirty)
        stage(workload.plan(), result)
        result["status"] = "ok"
    except (StageError, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        result["error"] = f"{type(error).__name__}: {error}"[:2000]
        log(f"failed: {result['error']}")
    result["steps"], result["ended_at"] = workload.steps, utc_now()
    output = workload.output
    result["dropped"] = enforce_output_budget(output)
    result["files"] = [
        name for name in WORKLOAD_ARTIFACT_FILES if (output / name).is_file() and name != "result.json"
    ]
    write_json(output / "result.json", result)
    return 0 if result["status"] == "ok" else 1


def main(argv=None, environ=None):
    environ = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifact-names", action="store_true", help="print the files a stage may return")
    args = parser.parse_args(argv)
    if args.artifact_names:
        print("\n".join(WORKLOAD_ARTIFACT_FILES))
        return 0
    spec = read_json(Path(environ["INPUT_DIR"]) / "spec.json")
    if spec.get("stage") not in STAGES or spec.get("suite") not in SUITES:
        print(
            f"run_workload: spec.json's stage or suite is not one of {STAGES} and {SUITES}", file=sys.stderr
        )
        return 2
    return run_stage(spec, environ)


if __name__ == "__main__":
    sys.exit(main())
