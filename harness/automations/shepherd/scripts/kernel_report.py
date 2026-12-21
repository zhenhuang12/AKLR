"""Summarize a simulated kernel campaign from the artifacts of this workflow run.

`summary` reads the downloaded `plan-<run_id>-<attempt>/plan.json` and
`kernel-<run_id>-<attempt>-<group>/<id>.json` artifacts, checks that every result belongs to this
run, an attempt no later than the current one, and its planned group and devices, and takes each
target's result from the latest attempt that uploaded one. It writes report.md and the step summary
and appends issue, deliver, complete and status to GITHUB_OUTPUT. Evidence that does not check out
gives status=rejected and exit code 1.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

from kernel_worker import FINISHED_OUTCOMES, MAX_TARGETS, NODE_DEVICES, OUTCOMES, TARGET_ID
PLAN_FIELDS = {"issue", "targets", "deliver", "head"}
TARGET_FIELDS = {"id", "ranks", "outcome", "group", "devices"}
RESULT_FIELDS = {"id", "ranks", "outcome", "run_id", "attempt", "devices"}
NEXT_STEP = {
    "success": "done",
    "stopped": "stopped on purpose, not retried",
    "failure": "failed, rerun with the command below",
    "interrupted": "interrupted, rerun with the command below",
    "missing": "no result uploaded, rerun with the command below",
}
MISSING = {"outcome": "missing", "attempt": "-"}
TITLE = "# Kernel campaign report (simulation)"
ISSUE = re.compile(r"|[1-9][0-9]{0,9}")
PLAN = re.compile(r"plan-([1-9][0-9]*)-([1-9][0-9]*)")
KERNEL = re.compile(r"kernel-([1-9][0-9]*)-([1-9][0-9]*)-(0|[1-9][0-9]*)")


class Rejected(Exception):
    pass


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


def is_int(value):
    return type(value) is int


def read_json(path):
    require(path.is_file() and not path.is_symlink(), f"{path.parent.name}/{path.name} is not a regular file")
    try:
        return json.loads(path.read_text())
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise Rejected(f"{path.parent.name}/{path.name} is not JSON") from None


def read_artifacts(root, run_id, run_attempt):
    require(root.is_dir(), f"no artifact directory {root}")
    plans, kernels = {}, {}
    for entry in sorted(root.iterdir()):
        plan = PLAN.fullmatch(entry.name)
        kernel = KERNEL.fullmatch(entry.name)
        artifact = plan or kernel
        require(artifact and entry.is_dir() and not entry.is_symlink(), f"unexpected artifact {entry.name!r}")
        require(artifact[1] == run_id, f"{entry.name} is not from run {run_id}")
        require(int(artifact[2]) <= run_attempt, f"{entry.name} is from an attempt after {run_attempt}")
        if plan:
            require(
                [path.name for path in entry.iterdir()] == ["plan.json"],
                f"{entry.name} holds more than plan.json",
            )
            plans[int(plan[2])] = read_json(entry / "plan.json")
        else:
            kernels[int(kernel[2]), int(kernel[3])] = entry
    require(plans, f"no plan artifact for run {run_id}")
    latest = plans[max(plans)]
    require(all(plan == latest for plan in plans.values()), f"the plan artifacts of run {run_id} differ")
    return latest, kernels


def check_plan(plan, head):
    require(
        isinstance(plan, dict) and set(plan) == PLAN_FIELDS,
        f"plan.json must hold exactly {sorted(PLAN_FIELDS)}",
    )
    require(
        isinstance(plan["issue"], str) and ISSUE.fullmatch(plan["issue"]),
        "plan issue is not empty or a number",
    )
    require(type(plan["deliver"]) is bool, "plan deliver is not a boolean")
    require(plan["head"] == head, f"plan head is not this run's commit {head}")
    targets = plan["targets"]
    require(
        isinstance(targets, list) and 1 <= len(targets) <= MAX_TARGETS,
        f"plan lists not 1 to {MAX_TARGETS} targets",
    )
    taken = set()
    for target in targets:
        require(
            isinstance(target, dict) and set(target) == TARGET_FIELDS,
            f"a target must hold {sorted(TARGET_FIELDS)}",
        )
        name = target["id"]
        require(isinstance(name, str) and TARGET_ID.fullmatch(name), f"target id {name!r} is not a safe slug")
        require(
            is_int(target["ranks"]) and 1 <= target["ranks"] <= NODE_DEVICES, f"{name} ranks out of range"
        )
        require(target["outcome"] in OUTCOMES, f"{name} outcome is not one of {OUTCOMES}")
        require(is_int(target["group"]) and target["group"] >= 0, f"{name} group is not an index")
        devices = target["devices"]
        require(
            isinstance(devices, list)
            and len(devices) == target["ranks"]
            and all(is_int(device) and 0 <= device < NODE_DEVICES for device in devices),
            f"{name} devices are not {target['ranks']} GPUs of one node",
        )
        slots = {(target["group"], device) for device in devices}
        require(len(slots) == len(devices) and not slots & taken, f"{name} shares devices in its group")
        taken |= slots
    names = [target["id"] for target in targets]
    require(len(set(names)) == len(names), "plan repeats a target id")


def latest_results(kernels, plan, run_id):
    planned = {target["id"]: target for target in plan["targets"]}
    results = {}
    for (attempt, group), directory in sorted(kernels.items()):
        for path in sorted(directory.iterdir()):
            where = f"{directory.name}/{path.name}"
            target = planned.get(path.stem) if path.suffix == ".json" else None
            require(target, f"{where} is not a planned target")
            require(group == target["group"], f"{where} is not in planned group {target['group']}")
            result = read_json(path)
            require(
                isinstance(result, dict) and set(result) == RESULT_FIELDS,
                f"{where} must hold {sorted(RESULT_FIELDS)}",
            )
            require(result["outcome"] in OUTCOMES, f"{where} outcome is not one of {OUTCOMES}")
            expected = {
                "id": target["id"],
                "ranks": target["ranks"],
                "run_id": run_id,
                "attempt": attempt,
                "devices": target["devices"],
            }
            found = {key: result[key] for key in expected}
            require(
                json.dumps(found, sort_keys=True) == json.dumps(expected, sort_keys=True),
                f"{where} does not match its artifact and plan: {json.dumps(expected, sort_keys=True)}",
            )
            results[target["id"]] = result
    return results


def overall_status(outcomes):
    return next(
        status for status in ("failure", "interrupted", "missing", "stopped", "success") if status in outcomes
    )


def render(plan, rows, run_id, run_attempt, status, complete, deliver):
    issue = f"#{plan['issue']}" if plan["issue"] else "none"
    inputs = [{key: target[key] for key in ("id", "ranks", "outcome")} for target in plan["targets"]]
    targets = json.dumps(inputs, separators=(",", ":"))
    lines = [
        TITLE,
        "",
        "Simulation only: a test worker stood in for each kernel job on a real GPU runner. "
        "No kernel was validated.",
        "",
        f"- Head: `{plan['head']}`",
        f"- Run: {run_id}, attempt {run_attempt}",
        f"- Issue: {issue}",
        f"- Status: {status}",
        f"- Complete: {str(complete).lower()}",
        f"- Deliver: {str(deliver).lower()}",
        "",
        "| Target | Ranks | Outcome | Attempt | Group | Devices | Next step |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for target, result in rows:
        devices = ",".join(str(device) for device in target["devices"])
        lines.append(
            f"| {target['id']} | {target['ranks']} | {result['outcome']} | {result['attempt']} "
            f"| {target['group']} | {devices} | {NEXT_STEP[result['outcome']]} |"
        )
    lines += [
        "",
        "## Rerun",
        "",
        "Each target shows its result from the latest attempt that uploaded one.",
        "",
        f"- Resume unfinished groups: `gh run rerun {run_id} --failed`",
        f"- Start a new run of the same plan: `gh workflow run kernel-campaign.yml -f issue={plan['issue']} "
        f"-f targets='{targets}' -f deliver={str(plan['deliver']).lower()}`",
    ]
    return "\n".join(lines) + "\n"


def summarize(artifacts, run_id, run_attempt, head):
    plan, kernels = read_artifacts(artifacts, run_id, run_attempt)
    check_plan(plan, head)
    results = latest_results(kernels, plan, run_id)
    rows = [(target, results.get(target["id"], MISSING)) for target in plan["targets"]]
    outcomes = [result["outcome"] for _, result in rows]
    status = overall_status(outcomes)
    complete = all(outcome in FINISHED_OUTCOMES for outcome in outcomes)
    deliver = plan["deliver"] and status == "success"
    report = render(plan, rows, run_id, run_attempt, status, complete, deliver)
    return report, {"issue": plan["issue"], "deliver": deliver, "complete": complete, "status": status}


def summary(args):
    run_id, run_attempt = os.environ["GITHUB_RUN_ID"], int(os.environ["GITHUB_RUN_ATTEMPT"])
    exit_code = 0
    try:
        report, outputs = summarize(Path(args.artifacts), run_id, run_attempt, os.environ["GITHUB_SHA"])
    except Rejected as rejection:
        print(f"rejected: {rejection}", file=sys.stderr)
        report = f"{TITLE}\n\nRejected: {rejection}\n"
        outputs = {"issue": "", "deliver": False, "complete": False, "status": "rejected"}
        exit_code = 1
    Path(args.report).write_text(report)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as step_summary:
        step_summary.write(report)
    with open(os.environ["GITHUB_OUTPUT"], "a") as github_output:
        for name, value in outputs.items():
            github_output.write(f"{name}={json.dumps(value) if type(value) is bool else value}\n")
    return exit_code


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("summary", help="write the report and the step outputs")
    command.add_argument(
        "--artifacts", default="artifacts", help="directory the artifacts were downloaded to"
    )
    command.add_argument("--report", default="report.md", help="report file to write")
    return summary(parser.parse_args())


if __name__ == "__main__":
    sys.exit(main())
