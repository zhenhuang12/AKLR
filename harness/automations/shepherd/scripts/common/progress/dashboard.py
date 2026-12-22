"""One comment per issue or pull request that shows its Worker runs.

Every refresh draws the whole comment from GitHub's runs and their snapshots, without a model, so a lost or repeated
notification does no harm.
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

from common.github import BOT, GitHubError, Repository, as_code, table_lines
from common.progress.snapshots import newest_snapshots
from common.runs.command import last_applied_action
from common.runs.worker_run import WorkerRuns

MARKER = "<!-- aklr-shepherd-dashboard -->"
MAX_RUNS = 10


def refresh_dashboard(repository, issue):
    runs = [run for run in WorkerRuns(repository).all if run.issue == issue][-MAX_RUNS:]
    body = "\n\n".join([MARKER, "### Shepherd", *map(describe_run, reversed(runs))])
    for comment in repository.list(f"issues/{issue}/comments?per_page=100"):
        if comment["user"]["login"] == BOT and comment["body"].startswith(MARKER):
            repository.send("PATCH", f"issues/comments/{comment['id']}", {"body": body})
            return
    repository.send("POST", f"issues/{issue}/comments", {"body": body})


def describe_run(run):
    url = f"https://github.com/{run.repository.name}/actions/runs/{run.id}"
    # The name by which a person pauses, resumes or cancels all of the request's runs.
    request = f" of `{run.request}`" if run.is_step else ""
    lines = [f"**[Run {run.id}]({url})**{request}, attempt {run.attempt}: {describe_status(run)}"]
    rows = [
        {
            "Target": as_code(target),
            "Now": as_code(facts.get("stage")),
            "Resume from": as_code(facts.get("checkpoint")),
            "Reported (UTC)": as_code(facts.get("at")),
        }
        for target, facts in sorted(read_progress(run).items())
    ]
    if rows:
        lines += ["", *table_lines(rows)]
    return "\n".join(lines)


def describe_status(run):
    if not run.is_finished:
        return "running"
    if run.was_denied:
        return f"refused: {as_code(run.denial_reason)}"
    if run.met_goals:
        return "every goal met"
    last_action = last_applied_action(run)
    if last_action == "pause":
        return f"paused, can be resumed until {run.rerun_deadline:%Y-%m-%d}"
    if last_action == "cancel":
        return "cancelled"
    if run.conclusion == "cancelled":
        return "cancelled by a time limit or on GitHub"
    return "goals open" if run.conclusion == "success" else "failed"


def read_progress(run):
    """What each target of the run last reported, by target. A missing or damaged part hides only itself."""
    targets = {}
    for snapshot in newest_snapshots(run.artifacts):
        with tempfile.TemporaryDirectory() as directory:
            try:
                run.repository.download_artifact(snapshot, directory)
                lines = Path(directory, "progress.jsonl").read_text(errors="replace").splitlines()
            except (GitHubError, FileNotFoundError) as error:
                print(f"::warning::A snapshot of run {run.id} cannot be read: {error}")
                continue
        for event in filter(None, map(parse_event, lines)):
            targets.setdefault(event["target"], {}).update(event)
    return targets


def parse_event(line):
    """The event of a progress line, or None when any script wrote something else there."""
    try:
        event = json.loads(line)
    except ValueError:
        return None
    is_event = isinstance(event, dict) and isinstance(event.get("target"), str)
    return event if is_event else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--issue", required=True, type=int)
    arguments = parser.parse_args()
    refresh_dashboard(Repository(os.environ["GITHUB_REPOSITORY"]), arguments.issue)


if __name__ == "__main__":
    main()
