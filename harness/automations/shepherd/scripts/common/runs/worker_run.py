"""The Worker runs of a repository. GitHub's runs and artifacts are the only record: nothing is stored here."""

import re
import tempfile
from datetime import datetime, timedelta, timezone
from functools import cached_property
from pathlib import Path

from common.github import GitHubError

EVENTS_WORKFLOW = Path(__file__).resolve().parents[3] / "workflows/shepherd-events.yml"
# The run-name of every Worker workflow and of Shepherd, which adds the Worker attempt it was woken for.
RUN_TITLE = re.compile(
    r"[^#]+ #(?P<issue>\d+) \((?P<request>(?:comment|run)-\d+)\)(?: resumes (?P<woken_for>\d+-\d+))?"
)
# GitHub lets a run be rerun for 30 days after it was created, and an attempt last 35.
RERUN_PERIOD = timedelta(days=30)
HISTORY_PERIOD = RERUN_PERIOD + timedelta(days=35)


class Refused(Exception):
    """A request or a command that may not go on, with the reason."""


class WorkerRun:
    """One Worker run, as of its latest attempt."""

    def __init__(self, repository, title, data):
        self.repository = repository
        # 0 when the request has no issue.
        self.issue = int(title["issue"])
        # Where the request is written: comment-<id> or run-<id>.
        self.request = title["request"]
        self.id = data["id"]
        self.attempt = data["run_attempt"]
        self.attempt_id = f"{self.id}-{self.attempt}"
        self.is_finished = data["status"] == "completed"
        # None until the run finished.
        self.conclusion = data["conclusion"]
        self.dispatched_by_shepherd = data["actor"]["type"] == "Bot"
        self.attempt_started_at = parse_time(data["run_started_at"])
        self.rerun_deadline = parse_time(data["created_at"]) + RERUN_PERIOD

    @cached_property
    def artifacts(self):
        return self.repository.list_artifacts(self.id)

    @property
    def met_goals(self):
        # actions/finish leaves the artifact when an attempt succeeded with a goal open.
        return self.conclusion == "success" and not self.find_artifact(f"goals-open-{self.attempt}")

    @property
    def was_denied(self):
        """Whether every attempt was denied admission, so that the run never served its request."""
        refusals = [artifact for artifact in self.artifacts if artifact["name"].startswith("refused-")]
        return self.is_finished and len(refusals) == self.attempt

    @property
    def denial_reason(self):
        with tempfile.TemporaryDirectory() as directory:
            try:
                self.repository.download_artifact(self.find_artifact(f"refused-{self.attempt}"), directory)
                return Path(directory, "refused.txt").read_text()
            except GitHubError:
                return "see the run's summary"

    def find_artifact(self, name):
        return next((artifact for artifact in self.artifacts if artifact["name"] == name), None)


class WorkerRuns:
    """The recent Worker runs on main, oldest first."""

    def __init__(self, repository):
        runs = [
            WorkerRun(repository, title, data)
            for workflow in worker_workflows()
            for title, data in recent_runs(repository, workflow)
        ]
        self.all = sorted(runs, key=lambda run: run.id)

    def find(self, run_id):
        for run in self.all:
            if str(run.id) == run_id:
                return run
        raise Refused(f"run {run_id} is not a recent Worker run on main")

    def of_request(self, request):
        """The runs that serve the request, without those that were denied admission."""
        return [run for run in self.all if run.request == request and not run.was_denied]

    def before(self, run_id, request, issue):
        """The runs before `run_id` on the same issue, or of the same request when `issue` is 0."""
        return [
            run
            for run in self.all
            if run.id < run_id and (run.issue == issue if issue else run.request == request)
        ]


def worker_workflows():
    """The Worker workflow of every scenario: those shepherd-events.yml listens to."""
    names = re.search(r"^    workflows: \[(.+)\]$", EVENTS_WORKFLOW.read_text(), re.M)[1]
    return [f"{name.strip()}.yml" for name in names.split(",")]


def recent_runs(repository, workflow):
    """The workflow's runs on main whose title names a request, each as its parsed title and GitHub's data."""
    since = (datetime.now(timezone.utc) - HISTORY_PERIOD).strftime("%Y-%m-%d")
    query = f"event=workflow_dispatch&branch=main&per_page=100&created=%3E%3D{since}"
    runs = repository.list(f"actions/workflows/{workflow}/runs?{query}", "workflow_runs")
    titled_runs = [(RUN_TITLE.fullmatch(data["display_title"]), data) for data in runs]
    return [(title, data) for title, data in titled_runs if title]


def parse_time(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))
