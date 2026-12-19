"""Run one shard of a dispatch's campaigns on this GPU node: execute.py --shard N [--probe].

The job runs it as the unprivileged campaign user. RUNNER_TEMP/campaign holds what manager.py check wrote
(container.env, spec.json or <n>/spec.json, nodes.json) and RUNNER_TEMP/prior the checkpoints to resume.
Each target of the shard runs side by side on its own GPUs, and what it returns lands in RUNNER_TEMP/campaign/out
in check's layout, its sealed checkpoint in RUNNER_TEMP/checkpoint/<index> and their listing in
RUNNER_TEMP/checkpoints.json. --probe runs pod/probe.py in place of each campaign and checks what it reports.
"""

import argparse
import ctypes
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
from campaign import checkpoint, progress
from campaign.pod import collect_outputs
from campaign.pod.result import (
    CAMPAIGN_ARTIFACT_FILES,
    CHECKPOINT_FILE,
    LOOP_FAILURES,
    OUTPUT_MAX_BYTES,
    STEP_NAMES,
    find_failure,
    find_loop_ending,
)
from campaign.runtime.campaign_io import MIN_LOOP_MINUTES, read_deadline

RUN_SCRIPT = SCRIPTS_DIR / "campaign/pod/run.sh"
PROXY_SCRIPT = SCRIPTS_DIR / "campaign/pod/model_proxy.py"
CAMPAIGN_UID = 65534
POLL_SECONDS = 30
STOP_GRACE_SECONDS = 45
PROXY_START_SECONDS = 30
PR_SET_DUMPABLE = 4
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
MODEL_VARIABLES = ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL")
PROBE_FILE = "probe.json"
DEADLINE_FILE = "deadline"
SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSW|CREDENTIAL|AUTH|COOKIE|PRIVATE")
SECRET_MIN_CHARS = 8
VISIBILITY_VARIABLES = (
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)
TARGET_NAMES = re.compile(
    r"PATH|LD_LIBRARY_PATH|LANG|LANGUAGE|TZ|TERM|MAX_JOBS|GPU_ARCHS|PYTHONPATH|PYTHONUNBUFFERED|PYTHONIOENCODING"
    r"|PYTHONDONTWRITEBYTECODE|VIRTUAL_ENV|CONDA_PREFIX|CONDA_DEFAULT_ENV|CPATH|LIBRARY_PATH|PKG_CONFIG_PATH"
    r"|CMAKE_PREFIX_PATH|CC|CXX|SSL_CERT_FILE|SSL_CERT_DIR|REQUESTS_CA_BUNDLE"
    r"|(?:LC|HSA|HIP|ROCM|ROCR|HCC|AMD|MIOPEN|RCCL|NCCL|AITER|TORCH|PYTORCH|TRITON|SGLANG|VLLM|OMP)_[A-Z0-9_]+"
)
FORBIDDEN_TARGET_NAMES = re.compile(r"^(GITHUB_|RUNNER_|ACTIONS_|INPUT_|SHEPHERD_|GH_)")
FAILURE_EVIDENCE = {
    "prepare": "prepare_tail",
    "baseline-stress": "baseline_stress_tail",
    "agent": "agent_log_tail",
    "loop": "forge_loop_tail",
    "export-check": "export_check_tail",
    "validate": "validate_tail",
    "stress": "stress_tail",
}


class RunnerInterrupted(BaseException):
    def __init__(self, signum):
        super().__init__(signal.Signals(signum).name)
        self.signum = signum


def stop_on_signal(signum, frame):
    raise RunnerInterrupted(signum)


REDACTED_VALUES = set()


def log_message(text, to_stdout=False):
    for value in sorted(REDACTED_VALUES, key=len, reverse=True):
        text = text.replace(value, "***")
    print(f"execute.py: {text}", file=sys.stdout if to_stdout else sys.stderr, flush=True)


def start_publisher(environ):
    """Send only artifact credentials over stdin before starting the targets."""
    if not environ.get("PROGRESS_NODE"):
        return None
    context = {
        key: environ[key]
        for key in (
            "RUNNER_TEMP",
            "GITHUB_RUN_ATTEMPT",
            "ACTIONS_RUNTIME_TOKEN",
            "ACTIONS_RESULTS_URL",
            "ACTIONS_RUNTIME_URL",
        )
        if key in environ
    }
    publisher = subprocess.Popen(
        [environ["PROGRESS_NODE"], str(SCRIPTS_DIR / "progress/publish.cjs")],
        env=target_environment(environ),
        stdin=subprocess.PIPE,
        text=True,
    )
    print(json.dumps(context), file=publisher.stdin, flush=True)
    return publisher


def publish(publisher, index, phase):
    print(f"campaign-phase-{index}-{phase}", flush=True)
    if publisher:
        try:
            print(f"{index}-{phase}", file=publisher.stdin, flush=True)
        except BrokenPipeError:
            log_message("phase publisher unavailable")


def stop_publisher(publisher):
    if publisher:
        try:
            publisher.stdin.close()
        except BrokenPipeError:
            pass
        try:
            publisher.wait(timeout=30)
        except subprocess.TimeoutExpired:
            publisher.kill()
            publisher.wait()


def hide_memory():
    """Keep this process's environment and memory, which hold the keys, from the targets of the same user."""
    if ctypes.CDLL(None, use_errno=True).prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        raise OSError("cannot make execute.py non-dumpable")


def identity_problem():
    with open("/proc/self/status") as status_file:
        status = dict(line.rstrip("\n").split(":\t", 1) for line in status_file if ":\t" in line)
    if status.get("Uid", "").split() != [str(CAMPAIGN_UID)] * 4:
        return f"execute.py runs as uid {status.get('Uid')}, not {CAMPAIGN_UID}"
    if status.get("NoNewPrivs") != "1":
        return "execute.py runs without no_new_privs"
    return None


def device_problem(pod_gpus, environ):
    render_nodes = sorted(Path("/dev/dri").glob("renderD*"))
    if len(render_nodes) != pod_gpus:
        return f"the node shows {len(render_nodes)} GPUs, not POD_GPUS {pod_gpus}"
    unusable = [
        str(node) for node in [Path("/dev/kfd"), *render_nodes] if not os.access(node, os.R_OK | os.W_OK)
    ]
    if unusable:
        return f"the campaign user cannot open {', '.join(unusable)}"
    every = ",".join(map(str, range(pod_gpus)))
    limited = [name for name in VISIBILITY_VARIABLES if environ.get(name) not in (None, "", every)]
    if limited:
        return f"the job limits the GPUs with {', '.join(limited)}; the node's GPUs are given per target"
    return None


def secret_values(environ):
    return [
        value.encode()
        for name, value in environ.items()
        if SECRET_NAME.search(name.upper()) and len(value) >= SECRET_MIN_CHARS
    ]


def find_exposed(values):
    """The processes, other than this one, whose environment or command line the campaign user reads a value in."""
    exposed = []
    for process in Path("/proc").iterdir():
        if not process.name.isdigit() or int(process.name) == os.getpid():
            continue
        for name in ("environ", "cmdline"):
            try:
                content = (process / name).read_bytes()
            except OSError:
                continue
            if any(value in content for value in values):
                exposed.append(int(process.name))
                break
    return exposed


def find_leftovers(marker):
    leftovers = []
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            arguments = (process / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if marker.encode() in arguments:
            leftovers.append(int(process.name))
    return leftovers


def workspace_problem(environ):
    config = Path(environ.get("GITHUB_WORKSPACE", "")) / ".git/config"
    if environ.get("GITHUB_WORKSPACE") and config.is_file() and "extraheader" in config.read_text().lower():
        return f"{config} keeps the checkout's credentials, which the targets could read"
    return None


def target_environment(environ):
    return {
        name: value
        for name, value in environ.items()
        if TARGET_NAMES.fullmatch(name) and name not in VISIBILITY_VARIABLES and not SECRET_NAME.search(name)
    }


def collect_campaign_inputs(campaign):
    if campaign.is_symlink() or not campaign.is_dir():
        raise ValueError(f"{campaign} is not the checked campaign's directory")
    names = {entry.name for entry in campaign.iterdir()}
    for required in ("container.env", "nodes.json"):
        if required not in names:
            raise ValueError(f"{campaign} has no {required}")
    if "spec.json" in names:
        campaign_subdirs = [""]
    else:
        campaign_count = len([name for name in names if name.isdigit()])
        if campaign_count < 2:
            raise ValueError(f"{campaign} has no spec.json, nor 2 or more campaigns' <n>/spec.json")
        campaign_subdirs = [str(campaign_index) for campaign_index in range(campaign_count)]
    files = [
        "container.env",
        "nodes.json",
        *([DEADLINE_FILE] if DEADLINE_FILE in names else []),
        *(f"{subdir}/spec.json" if subdir else "spec.json" for subdir in campaign_subdirs),
    ]
    unexpected = sorted(names - {name.split("/")[0] for name in files}) + sorted(
        f"{subdir}/{name}"
        for subdir in campaign_subdirs
        if subdir and (campaign / subdir).is_dir() and not (campaign / subdir).is_symlink()
        for name in {entry.name for entry in (campaign / subdir).iterdir()} - {"spec.json"}
    )
    if unexpected:
        raise ValueError(
            f"{campaign} has what manager.py check did not write this run: {', '.join(unexpected)}"
        )
    for name in files:
        path = campaign / name
        if path.is_symlink() or not path.is_file() or (path.parent != campaign and path.parent.is_symlink()):
            raise ValueError(f"{campaign}: {name} is not a regular file")
    return campaign_subdirs


def read_container_env(campaign):
    return dict(
        line.split("=", 1) for line in (campaign / "container.env").read_text().splitlines() if "=" in line
    )


def is_whole_number(value):
    return type(value) is int and value >= 0


def read_shard_targets(nodes_path, shard, specs, pod_gpus):
    """The (index, devices) of each target nodes.json gives the shard, after checking the whole of nodes.json."""
    nodes = json.loads(nodes_path.read_text())
    rows = nodes.get("include") if isinstance(nodes, dict) else None
    well_formed = isinstance(rows, list) and all(
        isinstance(row, dict)
        and is_whole_number(row.get("shard"))
        and isinstance(row.get("targets"), list)
        and row["targets"]
        and all(
            isinstance(target, dict)
            and is_whole_number(target.get("index"))
            and isinstance(target.get("devices"), list)
            and target["devices"]
            and all(is_whole_number(device) for device in target["devices"])
            for target in row["targets"]
        )
        for row in rows
    )
    if not well_formed:
        raise ValueError(
            f"{nodes_path} is not well-formed: {{include: [{{shard, targets: [{{index, devices}}]}}]}}"
        )
    shards = [row["shard"] for row in rows]
    if len(set(shards)) != len(shards):
        raise ValueError(f"{nodes_path} names a shard twice")
    given = [target["index"] for row in rows for target in row["targets"]]
    for index in range(len(specs)):
        if given.count(index) == 0:
            raise ValueError(f"{nodes_path} gives target {index} to no shard")
        if given.count(index) > 1:
            raise ValueError(f"{nodes_path} gives target {index} to two shards")
    for row in rows:
        used = set()
        for target in row["targets"]:
            index, devices = target["index"], target["devices"]
            if index >= len(specs):
                raise ValueError(f"{nodes_path} names target {index}, which check did not write")
            for device in devices:
                if device >= pod_gpus:
                    raise ValueError(
                        f"{nodes_path} gives GPU {device}, which a node of {pod_gpus} GPUs lacks"
                    )
                if device in used:
                    raise ValueError(
                        f"{nodes_path} gives GPU {device} to two targets of shard {row['shard']}"
                    )
                used.add(device)
            ranks = specs[index].get("ranks")
            if ranks != len(devices):
                raise ValueError(
                    f"target {index} runs on {ranks!r} GPUs (ranks), but nodes.json gives it {devices}"
                )
    for row in rows:
        if row["shard"] == shard:
            return [(target["index"], target["devices"]) for target in row["targets"]]
    raise ValueError(f"{nodes_path} has no shard {shard}")


def fit_campaigns_to_deadline(campaign, specs, now):
    """Shorten TIMEOUT_MINUTES, the targets' shared limit, to what the request's deadline leaves."""
    env_path = campaign / "container.env"
    lines = env_path.read_text().splitlines()
    (planned,) = [
        int(line.removeprefix("TIMEOUT_MINUTES=")) for line in lines if line.startswith("TIMEOUT_MINUTES=")
    ]
    deadlines = [read_deadline(spec["deadline"]) for spec in specs if spec.get("deadline")]
    if not deadlines:
        log_message(f"the targets have the {planned} minutes check planned", to_stdout=True)
        return
    available = int(min(deadlines) - now) // 60
    if available < progress.min_pod_minutes(1, started=True):
        raise ValueError(
            f"{available} minutes left before the request's deadline gives each loop"
            f" under the {MIN_LOOP_MINUTES} minutes it needs"
        )
    minutes = min(planned, available - progress.POD_AFTER_CAMPAIGN_MINUTES)
    lines = [f"TIMEOUT_MINUTES={minutes}" if line.startswith("TIMEOUT_MINUTES=") else line for line in lines]
    env_path.write_text("".join(f"{line}\n" for line in lines))
    log_message(f"the targets have {minutes} of the {planned} minutes check planned", to_stdout=True)


def restore_checkpoints(indices, specs, main_sha, environ, prior_dir, restored_dir):
    restored = []
    for index in indices:
        if specs[index].get("resume") is not None:
            restored_dir.mkdir(parents=True, exist_ok=True)
            checkpoint.restore(specs[index], main_sha, environ, prior_dir, restored_dir / f"{index}.tar.gz")
            restored.append(index)
    return restored


def seal_checkpoints(indices, specs, main_sha, environ, plain_dir, checkpoint_dir):
    if not environ.get(checkpoint.KEY_VARIABLE):
        log_message(f"{checkpoint.KEY_VARIABLE} is not set: no checkpoint is kept", to_stdout=True)
        return []
    problems = []
    for index in indices:
        plain = plain_dir / str(index) / CHECKPOINT_FILE
        if not plain.is_file() or (checkpoint_dir / str(index) / checkpoint.SEALED_FILE).exists():
            continue
        try:
            checkpoint.seal(plain, specs[index], main_sha, environ, index, checkpoint_dir)
        except (ValueError, OSError) as error:
            problems.append(f"checkpoint {index} could not be kept: {error}")
    checkpoint.write_listing(checkpoint_dir, checkpoint_dir.parent / checkpoint.LISTING_FILE)
    return problems


def read_output(path, name, spec):
    if path.is_symlink() or not path.is_file():
        return None, "did not come back as a regular file"
    if path.stat().st_size > OUTPUT_MAX_BYTES:
        return None, f"is larger than {OUTPUT_MAX_BYTES} bytes"
    if name != "result.json":
        return None, None
    try:
        result = json.loads(path.read_bytes())
    except (ValueError, RecursionError):
        return None, "is not JSON"
    if not isinstance(result, dict):
        return None, "is not a JSON object"
    if any(result.get(key) != spec.get(key) for key in ("id", "issue", "target")):
        return None, "does not match the checked campaign"
    # Older pods also reported a disposition. Derive it here from the same facts for every run.
    result.pop("ended", None)
    result.pop("failure", None)
    return result, None


def is_step(step):
    return (
        isinstance(step, dict)
        and step.get("stage") in STEP_NAMES
        and ("exit_code" not in step or (type(step["exit_code"]) is int and 0 <= step["exit_code"] <= 255))
    )


def campaign_result_problem(result, label, folder):
    steps = result.get("steps")
    if not isinstance(steps, list) or not all(map(is_step, steps)):
        return f"{label}'s result.json has no well-formed steps"
    ended = find_loop_ending(result.get("loop"))
    if ended == "crashed" and isinstance(result.get("loop"), dict):
        reason = result["loop"].get("termination_reason")
        if reason in LOOP_FAILURES:
            ended = reason
    failure = find_failure(steps, ended)
    result.update(ended=ended, failure=failure)
    if failure is None:
        return None
    exit_text = "" if failure["code"] is None else f" (exit {failure['code']})"
    evidence = FAILURE_EVIDENCE.get(failure["stage"])
    where = f"{evidence} in result.json" if evidence else "log_tail.txt"
    return f"{label} failed at {failure['stage']}{exit_text}: see {where} of out/{folder} in the artifact"


def output_folder(campaign, index):
    return "" if (campaign / "spec.json").exists() else str(index)


def check_campaign_outputs(indices, specs, campaign):
    """Check what each target returned in place, removing a file that is not the checked campaign's."""
    problems = []
    for index in indices:
        folder = output_folder(campaign, index)
        missing = []
        for name in CAMPAIGN_ARTIFACT_FILES:
            path = campaign / "out" / folder / name
            if not path.exists() and not path.is_symlink():
                missing.append(name)
                continue
            content, problem = read_output(path, name, specs[index])
            if problem:
                problems.append(f"out/{folder or '.'}/{name} {problem}")
                path.unlink()
                continue
            if name == "result.json":
                problem = campaign_result_problem(content, f"campaign {folder}".strip(), folder or ".")
                if problem:
                    problems.append(problem)
                path.write_text(json.dumps(content) + "\n")
        if missing:
            problems.append(f"out/{folder or '.'} lacks {', '.join(missing)}")
    return problems


def probe_problems(report, devices, model_key):
    problems = []
    if report.get("uid") != CAMPAIGN_UID or report.get("gid") != CAMPAIGN_UID:
        problems.append(
            f"the target runs as uid {report.get('uid')} gid {report.get('gid')}, not {CAMPAIGN_UID}"
        )
    if report.get("no_new_privs") is not True or report.get("capabilities") != "0" * 16:
        problems.append("the target may gain privileges")
    expected = ",".join(map(str, devices))
    if report.get("hip_visible_devices") != expected:
        problems.append(
            f"the target has HIP_VISIBLE_DEVICES {report.get('hip_visible_devices')}, not {expected}"
        )
    names = report.get("environment") or []
    leaked = [
        name
        for name in names
        if (name != "INPUT_DIR" and FORBIDDEN_TARGET_NAMES.search(name))
        or name in VISIBILITY_VARIABLES[1:]
        or (SECRET_NAME.search(name) and name != "ANTHROPIC_API_KEY")
    ]
    if leaked:
        problems.append(f"the target holds {', '.join(leaked)}")
    if not str(report.get("model_url")).startswith("http://127.0.0.1:"):
        problems.append(
            f"the target reaches the model at {report.get('model_url')}, not through the node's forwarder"
        )
    if report.get("model_key_sha256") == hashlib.sha256(model_key.encode()).hexdigest():
        problems.append("the target holds the model key itself")
    if report.get("model_refused"):
        problems.append("the node's forwarder refused the target")
    elif type(report.get("model_status")) is not int:
        problems.append(f"the target could not reach the model: {report.get('model_error')}")
    elif not 200 <= report["model_status"] < 300:
        problems.append(f"the model answered the target with {report['model_status']}")
    for path in report.get("readable") or []:
        problems.append(f"the target can read {path}")
    if report.get("gpus") != len(devices):
        problems.append(f"the target sees {report.get('gpus')} GPUs, not {len(devices)}")
    return problems


def check_probe_outputs(targets, campaign, state_dir, model_key):
    problems = []
    for index, devices in targets:
        path = campaign / "out" / output_folder(campaign, index) / PROBE_FILE
        try:
            report = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            problems.append(f"target {index} reported nothing: {type(error).__name__}")
            continue
        problems += [f"target {index}: {problem}" for problem in probe_problems(report, devices, model_key)]
        log_message(
            f"target {index} probe: uid={report.get('uid')} devices={devices} "
            f"GPUs={report.get('gpus')} model_status={report.get('model_status')}",
            to_stdout=True,
        )
        leftovers = find_leftovers(f"shepherd-probe-{index}-{state_dir.name}")
        if leftovers:
            problems.append(f"target {index} left processes {leftovers} running after its reaper")
    return problems


def start_model_proxy(environ, work_dir):
    ready = work_dir / "model-proxy"
    token = secrets.token_hex(32)
    proxy = subprocess.Popen(
        [sys.executable, "-I", "-B", str(PROXY_SCRIPT), str(ready)],
        stdin=subprocess.PIPE,
        env={"PATH": environ.get("PATH") or os.defpath},
    )
    proxy.stdin.write(f"{environ['ANTHROPIC_API_KEY']}\n{environ['ANTHROPIC_BASE_URL']}\n{token}\n".encode())
    proxy.stdin.flush()
    give_up_at = time.monotonic() + PROXY_START_SECONDS
    while not ready.is_file():
        if proxy.poll() is not None or time.monotonic() > give_up_at:
            proxy.kill()
            raise OSError("the model forwarder did not start")
        time.sleep(0.05)
    return proxy, token, f"http://127.0.0.1:{int(ready.read_text())}"


def stop_model_proxy(proxy):
    proxy.stdin.close()
    try:
        proxy.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proxy.kill()
        proxy.wait()


def run_node(command, env, on_poll):
    """Run run.sh in its own process group, polling it; a stopped runner stops the whole group."""
    node = subprocess.Popen(command, env=env, start_new_session=True)
    previous = {signum: signal.getsignal(signum) for signum in STOP_SIGNALS}
    for signum in STOP_SIGNALS:
        signal.signal(signum, stop_on_signal)
    try:
        while node.poll() is None:
            time.sleep(POLL_SECONDS)
            on_poll()
        return node.returncode
    except RunnerInterrupted:
        for signum in STOP_SIGNALS:
            signal.signal(signum, signal.SIG_IGN)
        os.killpg(node.pid, signal.SIGTERM)
        try:
            node.wait(timeout=STOP_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            os.killpg(node.pid, signal.SIGKILL)
            node.wait()
        raise
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def execute_shard(args, environ):
    hide_memory()
    runner_temp = Path(environ.get("RUNNER_TEMP", ""))
    if not environ.get("RUNNER_TEMP") or not runner_temp.is_dir():
        raise ValueError("RUNNER_TEMP is not a directory")
    model_key, model_url = (environ.get(name, "") for name in MODEL_VARIABLES)
    if not model_key or not model_url or any(mark in model_key + model_url for mark in "\n\r\0"):
        raise ValueError("ANTHROPIC_API_KEY or ANTHROPIC_BASE_URL is empty or not one line")
    REDACTED_VALUES.update(value.decode() for value in secret_values(environ))
    campaign = runner_temp / "campaign"
    collect_campaign_inputs(campaign)
    container_env = read_container_env(campaign)
    main_sha, pod_gpus = container_env.get("MAIN_SHA", ""), int(container_env.get("POD_GPUS", "0"))
    single = (campaign / "spec.json").exists()
    count = 1 if single else len([path for path in campaign.iterdir() if path.name.isdigit()])
    specs = [
        json.loads((campaign / ("" if single else str(index)) / "spec.json").read_text())
        for index in range(count)
    ]
    targets = read_shard_targets(campaign / "nodes.json", args.shard, specs, pod_gpus)
    indices = [index for index, _ in targets]
    refusal = identity_problem() or device_problem(pod_gpus, environ) or workspace_problem(environ)
    exposed = find_exposed(secret_values(environ))
    if exposed:
        refusal = refusal or f"processes {exposed} show a key to the campaign user: run execute.py with exec"
    if refusal:
        raise ValueError(refusal)
    checkpoint_dir = runner_temp / "checkpoint"
    checkpoint.write_listing(checkpoint_dir, runner_temp / checkpoint.LISTING_FILE)
    fit_campaigns_to_deadline(campaign, [specs[index] for index in indices], time.time())
    work_dir = Path(tempfile.mkdtemp(prefix="shepherd-node-", dir=runner_temp))
    plain_dir = work_dir / "checkpoint"
    exit_code, problems, proxy = 1, [], None
    observed, tried = set(), set()
    publisher = None

    def on_poll():
        kept, phases = collect_outputs.snapshot_campaigns(work_dir / "campaign_dirs", plain_dir, tried)
        for index, phase in sorted(phases.items()):
            if (index, phase) not in observed:
                observed.add((index, phase))
                publish(publisher, index, phase)
        if kept and not args.probe:
            tried.update(kept)
            for problem in seal_checkpoints(kept, specs, main_sha, environ, plain_dir, checkpoint_dir):
                log_message(f"{problem}; it is tried again when the targets end")

    try:
        if not args.probe:
            restore_checkpoints(
                indices, specs, main_sha, environ, runner_temp / "prior", work_dir / "restored"
            )
        else:
            (work_dir / "probe_paths").write_text(f"/proc/{os.getpid()}/environ\n")
        publisher = start_publisher(environ)
        if args.probe:
            for index in indices:
                publish(publisher, index, "preparing")
        proxy, token, proxy_url = start_model_proxy(environ, work_dir)
        if args.probe:
            with (work_dir / "probe_paths").open("a") as probe_paths:
                probe_paths.write(f"/proc/{proxy.pid}/environ\n")
        env = {
            **target_environment(environ),
            "ANTHROPIC_API_KEY": token,
            "ANTHROPIC_BASE_URL": proxy_url,
            # KernelForge validates the driver byte for byte, including this path on resume.
            "TASK_PARENT": "/tmp/aklr-shepherd",
        }
        command = [
            "bash",
            str(RUN_SCRIPT),
            *(["--probe"] if args.probe else []),
            str(campaign),
            str(work_dir),
            *(f"{index}:{','.join(map(str, devices))}" for index, devices in targets),
        ]
        log_message(f"shard {args.shard} runs targets {', '.join(command[-len(targets) :])}", to_stdout=True)
        exit_code = run_node(command, env, on_poll)
        on_poll()
        log_message(f"the node's targets ended, exit {exit_code}", to_stdout=True)
    except RunnerInterrupted as stop:
        exit_code, problems = 128 + stop.signum, [f"stopped by {stop}"]
    finally:
        if proxy is not None:
            stop_model_proxy(proxy)
        stop_publisher(publisher)
        if args.probe:
            problems += check_probe_outputs(targets, campaign, work_dir, model_key)
        else:
            problems += seal_checkpoints(indices, specs, main_sha, environ, plain_dir, checkpoint_dir)
            problems += check_campaign_outputs(indices, specs, campaign)
        shutil.rmtree(work_dir, ignore_errors=True)
    for problem in problems:
        log_message(problem)
    return exit_code or (1 if problems else 0)


def main(argv, environ=None):
    environ = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(description="Run one shard of a dispatch's campaigns on this GPU node.")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument(
        "--probe", action="store_true", help="check each target's isolation in place of its campaign"
    )
    args = parser.parse_args(argv)
    try:
        return execute_shard(args, environ)
    except (OSError, ValueError, KeyError) as error:
        log_message(f"{type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
