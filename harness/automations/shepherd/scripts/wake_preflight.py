import argparse
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from github import api as github_api
from github import run_on_safe
from pr_maintenance import MAINTENANCE_MENTION_PATTERN

RUNNING_LABEL = "shepherd:running"
REQUEST_LABEL = "shepherd"
ALLOWED_REPOSITORY_PERMISSIONS = ("admin", "write")
RESUMING_WORKFLOWS = (("optimize-kernels.lock.yml", "optimize-kernels"), ("shepherd.lock.yml", "shepherd"))
RESUMED_AGENT_JOB_NAME = "agent"
DEDUPLICATION_WINDOW = timedelta(days=7)
ISSUE_NUMBER_PATTERN = re.compile(r"[1-9][0-9]{0,9}")
RUN_ID_PATTERN = re.compile(r"[1-9][0-9]{0,15}")
ATTEMPT_PATTERN = re.compile(r"[1-9][0-9]{0,3}")
CONTINUATION_INPUTS = ("running_issue", "recovery", "resume_run_id", "resume_attempt")


class StaleWakeError(Exception):
    pass


class WakeRejectedError(Exception):
    pass


def require_integer_at_least(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise WakeRejectedError(f"{name} is {value!r}, not a whole number of at least {minimum}")
    return value


def parse_wake_event(name, event):
    run = event.get("workflow_run") if name == "workflow_run" else None
    if event.get("action") != "completed" or not isinstance(run, dict):
        raise WakeRejectedError(
            f"a {name} event that is not a completed workflow run does not wake the shepherd"
        )
    run_id = require_integer_at_least(run.get("id"), "the run's id", 1)
    attempt = require_integer_at_least(run.get("run_attempt"), "the run's attempt", 1)
    return {"run_id": str(run_id), "attempt": attempt}


def authorize_wake_actor(actor, allowed_bots):
    if not isinstance(actor, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*(?:\[bot\])?", actor):
        raise WakeRejectedError(f"the actor {actor!r} is not a GitHub login")
    is_bot = actor.endswith("[bot]")
    if is_bot and actor not in allowed_bots:
        raise WakeRejectedError(f"the bot {actor} may not wake the shepherd")
    try:
        permission = github_api.get_github_json(f"/collaborators/{actor}/permission")
    except github_api.GitHubApiError as error:
        if error.code == 404:
            raise WakeRejectedError(
                f"{actor} is not installed on or a collaborator of the repository"
            ) from None
        raise
    if not is_bot and permission.get("permission") not in ALLOWED_REPOSITORY_PERMISSIONS:
        raise WakeRejectedError(f"{actor} has {permission.get('permission')} access, not write")


def validate_wake_request(wake):
    run = validate_source_run(wake)
    issue = run_on_safe.issue_number_from_title(run)
    if issue is None:
        raise StaleWakeError(f"run {wake['run_id']}'s title names no issue")
    request = github_api.get_github_json(f"/issues/{issue}")
    if request.get("pull_request"):
        raise StaleWakeError(f"#{issue} is a pull request")
    if RUNNING_LABEL not in [label.get("name") for label in request.get("labels", [])]:
        raise StaleWakeError(f"#{issue} does not have the label {RUNNING_LABEL}")
    check_not_resumed(issue, wake)
    return issue


def validate_source_run(wake):
    repository = os.environ["GITHUB_REPOSITORY"]
    run = github_api.get_github_json(f"/actions/runs/{wake['run_id']}")
    if (run.get("head_repository") or {}).get("full_name") != repository:
        raise StaleWakeError(f"run {wake['run_id']} is not of {repository}'s own code")
    if run.get("path") != run_on_safe.WORKFLOW_PATH or run.get("event") != "workflow_dispatch":
        raise StaleWakeError(f"run {wake['run_id']} is not a dispatched run of {run_on_safe.WORKFLOW_PATH}")
    if run.get("head_branch") != "main":
        raise StaleWakeError(f"run {wake['run_id']} is on {run.get('head_branch')}, not main")
    if run.get("run_attempt") != wake["attempt"]:
        raise StaleWakeError(
            f"run {wake['run_id']} is at attempt {run.get('run_attempt')}, not {wake['attempt']}"
        )
    return run


def build_resume_title(workflow_name, issue, wake):
    return f"{workflow_name} {issue} wake {wake['run_id']}-{wake['attempt']}"


def check_not_resumed(issue, wake):
    for workflow_file, workflow_name in RESUMING_WORKFLOWS:
        check_not_resumed_by(workflow_file, build_resume_title(workflow_name, issue, wake))


def check_not_resumed_by(workflow_file, title):
    runs = github_api.fetch_items_created(
        f"/actions/workflows/{workflow_file}/runs",
        "workflow_runs",
        datetime.now(timezone.utc) - DEDUPLICATION_WINDOW,
    )
    for earlier in runs:
        if earlier.get("display_title") != title:
            continue
        run_id = str(earlier["id"])
        if earlier.get("status") != "completed":
            raise StaleWakeError(f"run {run_id} of {workflow_file} is resuming the shepherd")
        jobs = github_api.fetch_paginated_items(f"/actions/runs/{run_id}/jobs", "jobs", {"filter": "all"})[0]
        resumed = {
            job.get("run_attempt")
            for job in jobs
            if job.get("name") == RESUMED_AGENT_JOB_NAME and job.get("conclusion") == "success"
        }
        for attempt in sorted(resumed):
            attempt_run = github_api.get_github_json(f"/actions/runs/{run_id}/attempts/{int(attempt)}")
            if attempt_run.get("conclusion") == "success":
                raise StaleWakeError(
                    f"run {run_id} attempt {attempt} of {workflow_file} already resumed the shepherd"
                )


def require_match(pattern, value, name):
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise WakeRejectedError(f"{name} is {value!r}, not a whole number")
    return value


def classify_comment(event):
    comment = event.get("comment") or {}
    author = comment.get("user") or {}
    issue = event.get("issue") or {}
    mentioned = MAINTENANCE_MENTION_PATTERN.search(comment.get("body") or "")
    if event.get("action") != "created" or not mentioned:
        return {"route": "ignore", "why": "the comment does not call @aklr-shepherd"}
    if author.get("type") != "User" or str(author.get("login", "")).endswith("[bot]"):
        return {"route": "ignore", "why": "a bot's comment does not call the shepherd"}
    if issue.get("pull_request"):
        return {"route": "maintain"}
    if issue.get("state") != "open":
        return {"route": "ignore", "why": f"#{issue.get('number')} is closed"}
    return {"route": "request", "issue": str(issue["number"]), "comment_id": str(comment["id"])}


def classify_label(event):
    issue = event.get("issue") or {}
    labeled = event.get("action") == "labeled" and (event.get("label") or {}).get("name") == REQUEST_LABEL
    if not labeled or issue.get("pull_request"):
        return {"route": "ignore", "why": f"not the label {REQUEST_LABEL} on an issue"}
    if issue.get("state") != "open":
        return {"route": "ignore", "why": f"#{issue.get('number')} is closed"}
    return {"route": "request", "issue": str(issue["number"])}


def classify_dispatch(inputs):
    given = {name: str(value) for name, value in inputs.items() if value not in (None, "", False, "false")}
    continuation = [name for name in CONTINUATION_INPUTS if name in given]
    requests = [name for name in ("pr", "item_number") if name in given]
    if len(requests) > 1 or (requests and continuation):
        raise WakeRejectedError("a run takes one of pr, item_number or running_issue")
    if "pr" in given:
        return {"route": "maintain"}
    if "item_number" in given:
        return {
            "route": "request",
            "issue": require_match(ISSUE_NUMBER_PATTERN, given["item_number"], "item_number"),
        }
    forward = {
        "route": "forward",
        "running_issue": "",
        "recovery": "false",
        "resume_run_id": "",
        "resume_attempt": "",
    }
    if continuation:
        forward["running_issue"] = require_match(
            ISSUE_NUMBER_PATTERN, given.get("running_issue"), "running_issue"
        )
        forward["recovery"] = str("recovery" in given).lower()
    if "resume_run_id" in given or "resume_attempt" in given:
        forward["resume_run_id"] = require_match(RUN_ID_PATTERN, given.get("resume_run_id"), "resume_run_id")
        forward["resume_attempt"] = require_match(
            ATTEMPT_PATTERN, given.get("resume_attempt"), "resume_attempt"
        )
    return forward


def classify_router_event(name, event):
    if name == "issue_comment":
        return classify_comment(event)
    if name == "issues":
        return classify_label(event)
    if name == "workflow_dispatch":
        return classify_dispatch(event.get("inputs") or {})
    raise WakeRejectedError(f"the shepherd's router does not take a {name} event")


def write_job_outputs(values):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.writelines(f"{key}={value}\n" for key, value in values.items())


def preflight(allowed_bots):
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    try:
        wake = parse_wake_event(os.environ["GITHUB_EVENT_NAME"], event)
        authorize_wake_actor(os.environ.get("GITHUB_ACTOR"), allowed_bots)
        issue = validate_wake_request(wake)
    except WakeRejectedError as rejection:
        print(f"refused: {rejection}")
        write_job_outputs({"resume": "false"})
        return 1
    except StaleWakeError as stale_wake:
        print(f"not resumed: {stale_wake}")
        write_job_outputs({"resume": "false"})
        return 0
    print(f"resume #{issue}: run {wake['run_id']} attempt {wake['attempt']} completed")
    write_job_outputs(
        {"resume": "true", "issue": issue, "run_id": wake["run_id"], "attempt": wake["attempt"]}
    )
    return 0


def route():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    try:
        decision = classify_router_event(os.environ["GITHUB_EVENT_NAME"], event)
        if decision["route"] == "request":
            comment = decision.get("comment_id")
            decision["source"] = f"comment-{comment}" if comment else f"run-{os.environ['GITHUB_RUN_ID']}"
    except WakeRejectedError as rejection:
        print(f"refused: {rejection}")
        write_job_outputs({"route": "ignore"})
        return 1
    print(json.dumps(decision))
    write_job_outputs({key: value for key, value in decision.items() if key != "why"})
    return 0


def main(argv):
    parser = argparse.ArgumentParser(
        description=(
            "Decide, before any agent runs, whether the end of one run-on-safe run attempt "
            "resumes the shepherd, and where the shepherd's router sends an event."
        )
    )
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("preflight")
    command.add_argument("--allowed-bot", action="append", required=True)
    commands.add_parser("route")
    args = parser.parse_args(argv)
    if args.command == "route":
        return route()
    return preflight(set(args.allowed_bot))


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"wake_preflight.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
