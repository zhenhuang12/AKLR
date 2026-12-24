"""The Worker runs of a repository. GitHub's runs and artifacts are the only record: nothing is stored here."""

import json
import re
import tempfile
from datetime import datetime, timedelta, timezone
from functools import cached_property
from itertools import takewhile
from pathlib import Path

from common.github import GitHubError

EVENTS_WORKFLOW = Path(__file__).resolve().parents[3] / "workflows/shepherd-events.yml"
# The run-name of every Worker workflow, which marks a step of a larger request, and of Shepherd, which adds the Worker
# attempt it was woken for.
RUN_TITLE = re.compile(
    r"[^#]+ #(?P<issue>\d+) \((?P<request>(?:comment|run)-\d+)\)"
    r"(?P<step> step)?(?: resumes (?P<woken_for>\d+-\d+))?"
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
        # Shepherd decides what follows a step even when it met its goals.
        self.is_step = bool(title["step"])
        self.workflow = Path(data["path"]).stem
        self.id = data["id"]
        self.attempt = data["run_attempt"]
        self.attempt_id = f"{self.id}-{self.attempt}"
        self.is_finished = data["status"] == "completed"
        # None until the run finished.
        self.conclusion = data["conclusion"]
        self.dispatched_by_shepherd = data["actor"]["type"] == "Bot"
        self.attempt_started_at = parse_time(data["run_started_at"])
        # Only for a finished run.
        self.ended_at = parse_time(data["updated_at"])
        self.created_at = parse_time(data["created_at"])
        self.rerun_deadline = self.created_at + RERUN_PERIOD

    @cached_property
    def artifacts(self):
        return self.repository.list_artifacts(self.id)

    @cached_property
    def plan(self):
        """The checked plan. Empty for a run that has none, or not yet."""
        artifact = self.find_artifact("plan")
        if not artifact:
            return {}
        with tempfile.TemporaryDirectory() as directory:
            self.repository.download_artifact(artifact, directory)
            return json.loads(Path(directory, "plan.json").read_text())

    @property
    def target_ids(self):
        targets = self.plan.get("targets")
        # A plan that was not accepted still holds the text it was given.
        return {target["id"] for target in targets} if isinstance(targets, list) else set()

    @property
    def next_step(self):
        """The `workflow` and `targets` to start once every step of the request has ended, or None."""
        return json.loads(self.plan.get("then") or "null")

    @property
    def met_goals(self):
        # actions/finish leaves the artifact when an attempt succeeded with a goal open.
        return self.conclusion == "success" and not self.find_artifact(f"goals-open-{self.attempt}")

    @property
    def names_next_step(self):
        """Whether the run met its goals and nobody has to decide what follows."""
        return self.met_goals and self.next_step is not None

    @property
    def completes_request(self):
        return self.met_goals and not self.is_step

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


class Request:
    """The runs that serve one request, oldest first, without those that were denied admission.

    With a step among them, the request has several steps: its runs may work at once, on different targets.
    """

    def __init__(self, runs):
        self.runs = runs
        self.has_steps = any(run.is_step for run in runs)

    def continuation_of(self, run):
        """The newest later run that took over the run's work, or None."""
        later = [
            other
            for other in self.runs
            if other.id > run.id and (not self.has_steps or other.target_ids & run.target_ids)
        ]
        return later[-1] if later else None

    @property
    def failures_in_a_row(self):
        """How many of the runs that ended last failed. A goal left open is no failure, and a cancelled run neither."""
        ended = [run for run in self.runs if run.is_finished and run.conclusion != "cancelled"]
        newest_first = sorted(ended, key=lambda run: run.ended_at, reverse=True)
        return len(list(takewhile(lambda run: run.conclusion != "success", newest_first)))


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
        return Request([run for run in self.all if run.request == request and not run.was_denied])

    def next_step_after(self, run):
        """The run of the step that the run names as the next one, started after it ended, or None.

        One that was denied admission counts: starting it again would be denied too.
        """
        workflow = run.next_step["workflow"]
        return next(
            (
                other
                for other in self.all
                if (other.request, other.workflow) == (run.request, workflow)
                and other.created_at >= run.ended_at
            ),
            None,
        )

    def has_started_next_step(self, run):
        next_run = self.next_step_after(run) if run.names_next_step else None
        return next_run is not None and not next_run.was_denied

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
