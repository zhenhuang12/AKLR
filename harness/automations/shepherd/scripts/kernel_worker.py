import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

NODE_DEVICES = 8
MAX_TARGETS = 64
TARGET_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
REQUEST = re.compile(r"(?:comment|run)-[1-9][0-9]{0,18}")
OUTCOMES = ("success", "failure", "interrupted", "stopped")
PLAN_TARGET_KEYS = {"id", "ranks", "outcome"}
PLAN_TARGET_DEFAULTS = {"ranks": 1, "outcome": "success"}
GROUP_TARGET_KEYS = {"id", "ranks", "outcome", "devices"}
INTERRUPTED_EXIT = 75
STOPPED_EXIT = 76
EXIT_OUTCOMES = {0: "success", INTERRUPTED_EXIT: "interrupted", STOPPED_EXIT: "stopped"}
FINISHED_OUTCOMES = ("success", "stopped")
DEVICE_ARCHITECTURE = "gfx950"
TARGET_COMMAND = [sys.executable, str(Path(__file__).resolve()), "target"]


def load_json_env(name):
    try:
        return json.loads(os.environ[name])
    except ValueError as error:
        raise ValueError(f"{name} is not JSON: {error}") from error


def checked_targets(targets, keys, defaults):
    if not isinstance(targets, list) or not 1 <= len(targets) <= MAX_TARGETS:
        raise ValueError(f"targets must be a JSON array of 1 to {MAX_TARGETS} targets")
    checked = []
    for target in targets:
        if not isinstance(target, dict):
            raise ValueError(f"each target must be an object: {target!r}")
        target = {**defaults, **target}
        if set(target) != keys:
            raise ValueError(f"each target must have exactly the keys {sorted(keys)}: {target!r}")
        if not isinstance(target["id"], str) or not TARGET_ID.fullmatch(target["id"]):
            raise ValueError(f"target id must be a lowercase slug of at most 64 characters: {target['id']!r}")
        ranks = target["ranks"]
        if type(ranks) is not int or not 1 <= ranks <= NODE_DEVICES:
            raise ValueError(
                f"target {target['id']} ranks must be an integer from 1 to {NODE_DEVICES}: {ranks!r}"
            )
        if target["outcome"] not in OUTCOMES:
            raise ValueError(
                f"target {target['id']} outcome must be one of {OUTCOMES}: {target['outcome']!r}"
            )
        checked.append(target)
    ids = [target["id"] for target in checked]
    if len(set(ids)) != len(ids):
        raise ValueError(f"target ids must be unique, found a duplicate in {ids}")
    return checked


def checked_request(request):
    if not isinstance(request, str) or not REQUEST.fullmatch(request):
        raise ValueError(f"REQUEST must be comment-<id> or run-<id>: {request!r}")
    return request


def planning_run():
    """The Orchestrator run in the context gh-aw passes; empty when a person dispatched the campaign."""
    if not os.environ["AW_CONTEXT"]:
        return ""
    context = load_json_env("AW_CONTEXT")
    run_id = context.get("run_id") if isinstance(context, dict) else None
    if not isinstance(run_id, str) or not re.fullmatch(r"[1-9][0-9]*", run_id):
        raise ValueError(f"AW_CONTEXT must name the calling run: {context!r}")
    return run_id


def split_into_groups(targets):
    groups = [[]]
    used_devices = 0
    for target in targets:
        if used_devices + target["ranks"] > NODE_DEVICES:
            groups.append([])
            used_devices = 0
        devices = list(range(used_devices, used_devices + target["ranks"]))
        groups[-1].append(dict(target, devices=devices))
        used_devices += target["ranks"]
    return groups


def plan():
    targets = checked_targets(load_json_env("TARGETS"), PLAN_TARGET_KEYS, PLAN_TARGET_DEFAULTS)
    issue = os.environ["ISSUE"]
    if issue and not re.fullmatch(r"[1-9][0-9]{0,9}", issue):
        raise ValueError(f"ISSUE must be empty or an issue number: {issue!r}")
    deliver = os.environ["DELIVER"]
    if deliver not in ("true", "false"):
        raise ValueError(f"DELIVER must be 'true' or 'false': {deliver!r}")
    request = checked_request(os.environ["REQUEST"])
    planned_by = planning_run()
    head = os.environ["GITHUB_SHA"]
    if not re.fullmatch(r"[0-9a-f]{40}", head):
        raise ValueError(f"GITHUB_SHA must be a full commit SHA: {head!r}")

    groups = split_into_groups(targets)
    plan_targets = [dict(target, group=index) for index, group in enumerate(groups) for target in group]
    checked_plan = {
        "request": request,
        "planned_by": planned_by,
        "issue": issue,
        "targets": plan_targets,
        "deliver": deliver == "true",
        "head": head,
    }
    Path("plan.json").write_text(json.dumps(checked_plan, indent=2) + "\n")
    matrix = {"include": [{"group": index, "targets": group} for index, group in enumerate(groups)]}
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write(f"request={request}\n")
        output.write(f"matrix={json.dumps(matrix, separators=(',', ':'))}\n")
    return 0


def check_devices(targets):
    used_devices = set()
    for target in targets:
        devices = target["devices"]
        if (
            not isinstance(devices, list)
            or len(devices) != target["ranks"]
            or any(type(device) is not int or not 0 <= device < NODE_DEVICES for device in devices)
        ):
            raise ValueError(
                f"target {target['id']} devices must be {target['ranks']} node device indexes: {devices!r}"
            )
        group = target.get("group", 0)
        if type(group) is not int or group < 0:
            raise ValueError(f"invalid group: {group!r}")
        for device in devices:
            if (group, device) in used_devices:
                raise ValueError(f"targets of a group must not share devices: {devices}")
            used_devices.add((group, device))


def finished_in_earlier_attempt(target, request, run_id, attempt):
    for path in sorted(Path("artifacts").glob(f"kernel-{run_id}-*-*/{target['id']}.json")):
        artifact = re.fullmatch(rf"kernel-{run_id}-([1-9][0-9]*)-[0-9]+", path.parent.name)
        if not artifact or int(artifact[1]) >= attempt:
            continue
        try:
            result = json.loads(path.read_text())
        except ValueError:
            continue
        if not isinstance(result, dict) or result.get("outcome") not in FINISHED_OUTCOMES:
            continue
        expected = dict(
            target, outcome=result["outcome"], request=request, run_id=run_id, attempt=int(artifact[1])
        )
        if result == expected:
            return True
    return False


def run():
    targets = checked_targets(load_json_env("GROUP_TARGETS"), GROUP_TARGET_KEYS, {})
    check_devices(targets)
    request = checked_request(os.environ["REQUEST"])
    run_id = os.environ["GITHUB_RUN_ID"]
    if not re.fullmatch(r"[1-9][0-9]*", run_id):
        raise ValueError(f"GITHUB_RUN_ID must be a run id: {run_id!r}")
    if not re.fullmatch(r"[1-9][0-9]*", os.environ["GITHUB_RUN_ATTEMPT"]):
        raise ValueError(
            f"GITHUB_RUN_ATTEMPT must be a positive integer: {os.environ['GITHUB_RUN_ATTEMPT']!r}"
        )
    attempt = int(os.environ["GITHUB_RUN_ATTEMPT"])
    rocr_devices = os.environ.get("ROCR_VISIBLE_DEVICES")
    if rocr_devices is not None and len(rocr_devices.split(",")) != NODE_DEVICES:
        raise ValueError(
            f"ROCR_VISIBLE_DEVICES must expose the node's {NODE_DEVICES} devices: {rocr_devices!r}"
        )
    for name in ("CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        if name in os.environ:
            raise ValueError(f"{name} would conflict with the HIP_VISIBLE_DEVICES each target is given")
    finished = [target for target in targets if finished_in_earlier_attempt(target, request, run_id, attempt)]
    for target in finished:
        print(
            f"{target['id']}: finished in an earlier attempt, its result stays in that attempt's artifact",
            flush=True,
        )
    targets = [target for target in targets if target not in finished]

    processes = [
        subprocess.Popen(
            [*TARGET_COMMAND, json.dumps(target)],
            env=dict(os.environ, HIP_VISIBLE_DEVICES=",".join(map(str, target["devices"]))),
        )
        for target in targets
    ]
    results = Path("results")
    results.mkdir(exist_ok=True)
    outcomes = []
    for target, process in zip(targets, processes):
        outcome = EXIT_OUTCOMES.get(process.wait(), "failure")
        result = dict(target, outcome=outcome, request=request, run_id=run_id, attempt=attempt)
        (results / f"{target['id']}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"{target['id']}: {outcome}", flush=True)
        outcomes.append(outcome)
    return 0 if set(outcomes) <= {"success", "stopped"} else 1


def probe_devices(ranks):
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != ranks:
        raise RuntimeError(f"expected {ranks} visible GPUs, torch sees {torch.cuda.device_count()}")
    for index in range(ranks):
        architecture = torch.cuda.get_device_properties(index).gcnArchName.split(":")[0]
        if architecture != DEVICE_ARCHITECTURE:
            raise RuntimeError(f"GPU {index} is {architecture}, expected {DEVICE_ARCHITECTURE}")
        device = f"cuda:{index}"
        total = torch.ones(64, device=device).sum().item()
        torch.cuda.synchronize(device)
        if total != 64:
            raise RuntimeError(f"GPU {index} summed 64 ones to {total}")


def worker_exit_code(outcome, attempt):
    if outcome == "success" or (outcome == "interrupted" and attempt >= 2):
        return 0
    return {"failure": 1, "interrupted": INTERRUPTED_EXIT, "stopped": STOPPED_EXIT}[outcome]


def target(raw_target):
    [checked] = checked_targets([json.loads(raw_target)], GROUP_TARGET_KEYS, {})
    try:
        probe_devices(checked["ranks"])
    except RuntimeError as error:
        print(f"{checked['id']}: device probe failed: {error}", flush=True)
        return 1
    return worker_exit_code(checked["outcome"], int(os.environ["GITHUB_RUN_ATTEMPT"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Plan and run the kernel campaign's test targets.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan", help="check the dispatch inputs, write plan.json and the group matrix")
    commands.add_parser("run", help="run a group's targets at once and write results/<id>.json")
    target_parser = commands.add_parser("target", help="probe one target's GPUs and run its test worker")
    target_parser.add_argument("target", help="the target as JSON")
    arguments = parser.parse_args(argv)
    if arguments.command == "target":
        return target(arguments.target)
    return {"plan": plan, "run": run}[arguments.command]()


if __name__ == "__main__":
    raise SystemExit(main())
