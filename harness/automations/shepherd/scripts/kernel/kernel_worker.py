"""Run a group's kernel targets at once on disjoint GPUs of one node. A test worker stands in for each job."""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.progress.reporter import ProgressReporter
from common.scenario import Outcome, Result
from kernel.kernel_scenario import NODE_DEVICES, KernelScenario, KernelTarget

INTERRUPTED_EXIT = 75
STOPPED_EXIT = 76
UNMET_EXIT = 77
# How each exit code ends a target: its outcome and, for a success, whether it met its goal.
EXIT_RESULTS = {
    0: (Outcome.SUCCESS, True),
    INTERRUPTED_EXIT: (Outcome.INTERRUPTED, None),
    STOPPED_EXIT: (Outcome.STOPPED, None),
    UNMET_EXIT: (Outcome.SUCCESS, False),
}
DEVICE_ARCHITECTURE = "gfx950"
TARGET_COMMAND = [sys.executable, str(Path(__file__).resolve()), "target"]


def check_device_variables():
    rocr_devices = os.environ.get("ROCR_VISIBLE_DEVICES")
    if rocr_devices is not None and len(rocr_devices.split(",")) != NODE_DEVICES:
        raise ValueError(
            f"ROCR_VISIBLE_DEVICES must expose the node's {NODE_DEVICES} devices: {rocr_devices!r}"
        )
    for name in ("CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        if name in os.environ:
            raise ValueError(f"{name} would conflict with the HIP_VISIBLE_DEVICES each target is given")


def start_targets(targets):
    """Start every target on the node's next free devices. Returns each process with its target and devices."""
    processes = {}
    next_device = 0
    for target in targets:
        devices = list(range(next_device, next_device + target.ranks))
        next_device += target.ranks
        process = subprocess.Popen(
            [*TARGET_COMMAND, json.dumps(asdict(target))],
            env=dict(os.environ, HIP_VISIBLE_DEVICES=",".join(map(str, devices))),
        )
        processes[process] = target, devices
    return processes


def run():
    check_device_variables()
    processes = start_targets(KernelScenario().unfinished_targets())
    outcomes = []
    # Each result is saved as soon as its target ends, whatever the others still do.
    with ThreadPoolExecutor(NODE_DEVICES) as pool:
        waiting = {pool.submit(process.wait): started for process, started in processes.items()}
        for ended in as_completed(waiting):
            target, devices = waiting[ended]
            outcome, goal_met = EXIT_RESULTS.get(ended.result(), (Outcome.FAILURE, None))
            Result(target=target, outcome=outcome, goal_met=goal_met, details={"devices": devices}).save()
            print(f"{target.id}: {outcome.value}", flush=True)
            outcomes.append(outcome)
    return 0 if all(outcome.is_final for outcome in outcomes) else 1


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


def simulated_exit_code(outcome, attempt):
    if outcome == "success" or (outcome == "interrupted" and attempt >= 2):
        return 0
    return {
        "failure": 1,
        "interrupted": INTERRUPTED_EXIT,
        "stopped": STOPPED_EXIT,
        "unmet": UNMET_EXIT,
    }[outcome]


def run_target(raw_target):
    target = KernelTarget.from_dict(json.loads(raw_target))
    progress = ProgressReporter()
    progress.stage(target.id, "preparing the GPUs")
    try:
        probe_devices(target.ranks)
    except RuntimeError as error:
        print(f"{target.id}: device probe failed: {error}", flush=True)
        return 1
    progress.stage(target.id, "GPUs ready")
    return simulated_exit_code(target.outcome, int(os.environ["GITHUB_RUN_ATTEMPT"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="run the targets in GROUP_TARGETS and write results/<id>.json")
    target_parser = commands.add_parser("target", help="probe one target's GPUs and run its test worker")
    target_parser.add_argument("target", help="the target as JSON")
    arguments = parser.parse_args(argv)
    return run_target(arguments.target) if arguments.command == "target" else run()


if __name__ == "__main__":
    raise SystemExit(main())
