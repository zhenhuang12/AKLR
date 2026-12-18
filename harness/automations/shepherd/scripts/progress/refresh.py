"""Rebuild an issue's or pull request's Shepherd dashboard from Actions evidence and publish it."""

import argparse
import json
import re
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS_DIR))
from campaign import manager
from campaign import progress as campaign_progress
from github import run_on_safe
from github.api import GitHubApiError, GitHubClient, fetch_items_created, fetch_paginated_items
from progress import comment, dashboard

ITEM_PATTERN = re.compile(r"[1-9][0-9]{0,9}")
REQUEST_FILE = "request.json"
REQUEST_MAX_BYTES = 1 << 20
# Older requests are read only while live runs predate every request read so far.
MAX_REQUESTS = 10


def run_url(client, run_id):
    return run_on_safe.build_run_url({"GITHUB_REPOSITORY": client.repository}, int(run_id))


def read_item(client, item):
    issue = client.request("GET", f"/issues/{item}")
    kind = "pull_request" if "pull_request" in issue else "issue"
    return {"number": issue["number"], "kind": kind, "state": issue.get("state")}


def trusted_requests(client, item, now):
    """Yield the item's accepted requests, newest first, each read from a trusted Shepherd run."""
    name = f"shepherd-request-{item}"
    artifacts = fetch_paginated_items("/actions/artifacts", "artifacts", {"name": name})[0]
    seen = set()
    for artifact in sorted(artifacts, key=lambda artifact: artifact.get("created_at") or "", reverse=True):
        source = artifact.get("workflow_run") or {}
        if artifact.get("expired") or source.get("head_branch") != "main" or len(seen) >= MAX_REQUESTS:
            continue
        run = client.request("GET", f"/actions/runs/{int(source['id'])}")
        if not dashboard.is_request_run(run, item):
            continue
        try:
            files = manager.read_artifact_files([artifact], name, REQUEST_MAX_BYTES)
            request = campaign_progress.read_status(json.loads(files[REQUEST_FILE]), now)
        except (*manager.WORKLOAD_RECORD_ERRORS, TypeError) as error:
            print(f"refresh.py: request run {run['id']} is unreadable: {error}", file=sys.stderr)
            continue
        if request["issue"] != int(item) or request["started"] in seen:
            continue
        seen.add(request["started"])
        yield {"run_id": run["id"], "request": request}


def campaign_runs(client, item, since):
    runs = fetch_items_created(f"/actions/workflows/{run_on_safe.WORKFLOW}/runs", "workflow_runs", since)
    return [
        run
        for run in runs
        if run_on_safe.is_main_dispatch(run, client.repository)
        and run_on_safe.issue_number_from_title(run) == item
    ]


def planning_runs(item):
    runs = []
    for path in dashboard.REQUEST_WORKFLOWS:
        for status in ("queued", "in_progress"):
            query = {"status": status, "branch": "main"}
            try:
                runs += fetch_paginated_items(f"/actions/workflows/{Path(path).name}/runs", "workflow_runs", query, 1)[0]
            except GitHubApiError as error:
                # A repository has either workflow while it moves from the router to the playbook.
                if error.code != 404:
                    raise
    return [run for run in runs if dashboard.is_planning_run(run, item)]


def select_requests(client, item, runs_since, now, worker_run=None):
    """Read the newest request, and older ones only while a live run started before all read so far."""
    found = trusted_requests(client, item, now)
    requests = [request for request in [next(found, None)] if request]
    window = now - timedelta(hours=runs_since)
    since = window
    if requests:
        since = min(window, dashboard.parse_time(requests[0]["request"]["started"]))
    runs = campaign_runs(client, item, since)
    # The run that triggered this refresh may not be listed yet.
    if worker_run is not None and all(run["id"] != worker_run["id"] for run in runs):
        runs.append(worker_run)

    def orphaned():
        return any(
            run.get("status") != "completed" and dashboard.request_for_run(requests, run) is None for run in runs
        )

    while requests and orphaned():
        older = next(found, None)
        if older is None:
            break
        requests.append(older)
    return requests, runs


def collect(client, item, now, workdir, worker_run=None):
    config = manager.read_json_block(manager.PLAYBOOK_PATH, manager.TASK_CONFIG_SECTION)["results"]
    workspaces = manager.resources()["allowed_workspaces"]
    requests, runs = select_requests(client, item, config["created_within_hours"], now, worker_run)
    records, phases = {}, {}
    for run in runs:
        owner = dashboard.request_for_run(requests, run)
        if owner is None and run.get("status") == "completed" and requests:
            continue
        latest = run.get("run_attempt", 1)
        run = manager.campaign_attempt(run)
        run_id = str(run["id"])
        targets = None if owner is None else owner["request"]["targets"]
        record = manager.collect_run_record(
            run, workdir / run_id, config["artifact_max_mb"] << 20, workspaces, targets
        )
        if latest > record["attempt"]:
            record["rejected_attempts"] = list(range(record["attempt"] + 1, latest + 1))
        record["request_run_id"] = None if owner is None else owner["run_id"]
        records[run_id] = record
        if record["status"] != "completed":
            artifacts = fetch_paginated_items(f"/actions/runs/{run_id}/artifacts", "artifacts")[0]
            phases[run_id] = dashboard.phase_events(artifacts, record["attempt"])
    snapshots = {}
    for request in requests:
        owned = {run_id: r for run_id, r in records.items() if r["request_run_id"] == request["run_id"]}
        try:
            index = {"campaigns": owned, "complete": True}
            snapshots[request["run_id"]] = campaign_progress.calculate(request["request"], index, item, now)
        except (KeyError, TypeError, ValueError) as error:
            print(f"refresh.py: request run {request['run_id']} is unaggregated: {error}", file=sys.stderr)
    return requests, records, snapshots, phases


def refresh(item, author, now, worker_run_id=None):
    client = GitHubClient()
    # A run-on-safe event names its run. Refuse anything but a dispatched campaign of main for this item.
    worker_run = None if worker_run_id is None else run_on_safe.fetch_request_run(client, worker_run_id, item)
    details = read_item(client, item)
    with tempfile.TemporaryDirectory() as workdir:
        requests, records, snapshots, phases = collect(client, item, now, Path(workdir), worker_run)
    planning = planning_runs(item)
    groups = dashboard.build_groups(requests, records, snapshots, phases)
    body = dashboard.render(details, groups, planning, records, phases, lambda run_id: run_url(client, run_id))
    # Only an item Shepherd works on gets a new comment; an existing one is kept current.
    result = comment.publish(client, item, body, author, create=bool(groups or planning))
    events = [
        {"run_id": run_id, "attempt": records[run_id]["attempt"], **event}
        for run_id, by_index in phases.items()
        for event in by_index.values()
    ]
    return {"item": int(item), "received_at": dashboard.format_time(now), "events": events, "comment": result}


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--item", required=True, help="The issue or pull request number.")
    parser.add_argument("--author", required=True, help="The login that owns the dashboard comment.")
    parser.add_argument("--worker-run", default="", help="The run-on-safe run whose event asked for it.")
    args = parser.parse_args(argv)
    if not ITEM_PATTERN.fullmatch(args.item):
        parser.error("--item is not an issue or pull request number")
    if args.worker_run and not run_on_safe.RUN_ID_PATTERN.fullmatch(args.worker_run):
        parser.error("--worker-run is not a run id")
    now = datetime.now(timezone.utc)
    print(json.dumps(refresh(args.item, args.author, now, args.worker_run or None)))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"refresh.py: {type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(2)
