"""Run the checked campaign of a kernel-campaign job on its GPU node, and keep what it returned.

The job runs in a container of stack.json's aiter_image on a one-shot node of the runner aklr-gpu-mi355x. pod/run.sh
runs the campaign as UID 65534; this script fits the campaign's time to the request's deadline first and checks its
outputs after, writing those that hold into --out.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
from campaign import progress
from campaign.pod.result import (
    CAMPAIGN_ARTIFACT_FILES,
    LOOP_FAILURES,
    OUTPUT_MAX_BYTES,
    STEP_NAMES,
    find_failure,
    find_loop_ending,
)
from campaign.runtime.campaign_io import read_deadline

RUN_SCRIPT = Path(__file__).resolve().parent / "pod/run.sh"
CAMPAIGN_FILES = ("container.env", "spec.json")
FAILURE_EVIDENCE = {
    "prepare": "prepare_tail",
    "baseline-stress": "baseline_stress_tail",
    "agent": "agent_log_tail",
    "loop": "forge_loop_tail",
    "export-check": "export_check_tail",
    "validate": "validate_tail",
    "stress": "stress_tail",
}


def log_message(text):
    print(f"execute.py: {text}", file=sys.stderr, flush=True)


def check_campaign_inputs(campaign):
    if campaign.is_symlink() or not campaign.is_dir():
        raise ValueError(f"{campaign} is not the checked campaign's directory")
    names = {entry.name for entry in campaign.iterdir()}
    if names != set(CAMPAIGN_FILES):
        raise ValueError(
            f"{campaign} holds {sorted(names)}, not what manager.py check wrote: {list(CAMPAIGN_FILES)}"
        )
    for name in CAMPAIGN_FILES:
        if (campaign / name).is_symlink() or not (campaign / name).is_file():
            raise ValueError(f"{campaign}: {name} is not a regular file")


def fit_to_deadline(campaign, spec, now):
    """Shorten TIMEOUT_MINUTES to what the queue for a node left before the request's deadline."""
    env_path = campaign / "container.env"
    lines = env_path.read_text().splitlines()
    (planned,) = [
        int(line.removeprefix("TIMEOUT_MINUTES=")) for line in lines if line.startswith("TIMEOUT_MINUTES=")
    ]
    minutes = planned
    if spec.get("deadline"):
        minutes = min(planned, (read_deadline(spec["deadline"]) - int(now)) // 60)
    if minutes < progress.MIN_CAMPAIGN_MINUTES:
        raise ValueError(
            f"{minutes} minutes are left before the deadline, under the {progress.MIN_CAMPAIGN_MINUTES} a campaign needs"
        )
    lines = [f"TIMEOUT_MINUTES={minutes}" if line.startswith("TIMEOUT_MINUTES=") else line for line in lines]
    env_path.write_text("".join(f"{line}\n" for line in lines))
    log_message(f"the campaign has {minutes} of the {planned} minutes check planned")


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
    return result, None


def is_step(step):
    return (
        isinstance(step, dict)
        and step.get("stage") in STEP_NAMES
        and ("exit_code" not in step or (type(step["exit_code"]) is int and 0 <= step["exit_code"] <= 255))
    )


def campaign_result_problem(result):
    steps = result.get("steps")
    if not isinstance(steps, list) or not all(map(is_step, steps)):
        return "result.json has no well-formed steps"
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
    return f"the campaign failed at {failure['stage']}{exit_text}: see {evidence or 'log_tail.txt'} in the artifact"


def keep_outputs(returned, spec, output_dir):
    problems = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in CAMPAIGN_ARTIFACT_FILES:
        path = returned / name
        if not path.exists() and not path.is_symlink():
            problems.append(f"the campaign returned no {name}")
            continue
        content, problem = read_output(path, name, spec)
        if problem:
            problems.append(f"{name} {problem}")
            continue
        if name == "result.json":
            problem = campaign_result_problem(content)
            if problem:
                problems.append(problem)
            (output_dir / name).write_text(json.dumps(content) + "\n")
        else:
            (output_dir / name).write_bytes(path.read_bytes())
    return problems


def execute_campaign(campaign, output_dir, environ):
    model_key, model_url = environ.get("ANTHROPIC_API_KEY", ""), environ.get("ANTHROPIC_BASE_URL", "")
    if not model_key or not model_url or any(mark in model_key + model_url for mark in "\n\r\0"):
        raise ValueError("ANTHROPIC_API_KEY or ANTHROPIC_BASE_URL is empty or not one line")
    check_campaign_inputs(campaign)
    spec = json.loads((campaign / "spec.json").read_text())
    fit_to_deadline(campaign, spec, time.time())
    exit_code = subprocess.run(
        ["bash", str(RUN_SCRIPT), str(campaign)], env=dict(environ), check=False
    ).returncode
    log_message(f"the campaign ended, exit {exit_code}")
    problems = keep_outputs(campaign / "out", spec, output_dir)
    for problem in problems:
        log_message(problem)
    return exit_code or (1 if problems else 0)


def main(argv, environ=None):
    environ = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--campaign", type=Path, required=True, help="the checked campaign, campaign-input-<attempt>"
    )
    parser.add_argument("--out", type=Path, required=True, help="where the outputs that hold are written")
    args = parser.parse_args(argv)
    try:
        return execute_campaign(args.campaign, args.out, environ)
    except (OSError, ValueError, KeyError) as error:
        log_message(f"{type(error).__name__}: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
