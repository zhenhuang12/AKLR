"""What a scenario declares, and how its targets are planned, recorded and reported.

A scenario subclasses Target and Scenario. Its Worker script saves a Result as soon as a target ends.
"""

import argparse
import json
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

from common.github import as_code, table_lines
from common.progress.reporter import ProgressReporter, replace_file
from common.runs.worker_run import worker_workflows

MAX_TARGETS = 64
# GitHub allows 65,536 characters in a comment and in the body of a pull request, which adds a few of its own.
MAX_REPORT_LENGTH = 60_000
TARGET_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
PLAN_FILE = Path("plan.json")
REPORT_FILE = Path("report.md")
RESULTS_DIRECTORY = Path("results")


@dataclass(frozen=True, kw_only=True)
class Target:
    """One unit of work. A scenario adds its fields in a subclass and checks them in `validate`."""

    id: str

    def __post_init__(self):
        self.validate()

    def validate(self):
        """Raise ValueError when a field is invalid. A subclass calls super().validate() first."""
        if not isinstance(self.id, str) or not TARGET_ID.fullmatch(self.id):
            raise ValueError(f"target id must be a lowercase slug of at most 64 characters: {self.id!r}")

    @classmethod
    def from_dict(cls, data):
        try:
            return cls(**data)
        except TypeError as error:
            raise ValueError(f"invalid target {data!r}: {error}") from error


class Outcome(str, Enum):
    """How the execution ended. Whether the goal was met is a separate fact, `Result.goal_met`."""

    SUCCESS = "success"
    STOPPED = "stopped"
    INTERRUPTED = "interrupted"
    FAILURE = "failure"

    @property
    def is_final(self):
        """Whether a rerun skips the target."""
        return self in (Outcome.SUCCESS, Outcome.STOPPED)


@dataclass(frozen=True, kw_only=True)
class Result:
    """How one target ended."""

    target: Target
    outcome: Outcome
    # A boolean for a success, None for every other outcome.
    goal_met: bool | None = None
    # Metrics, evidence and stop reason. Only the scenario reads them.
    details: dict = field(default_factory=dict)

    def __post_init__(self):
        is_success = self.outcome == Outcome.SUCCESS
        is_valid = isinstance(self.goal_met, bool) if is_success else self.goal_met is None
        if not is_valid:
            raise ValueError(f"goal_met must be a boolean for a success, else None: {self.goal_met!r}")

    @property
    def status(self):
        """The outcome, except that a success that missed its goal is `unmet`."""
        return "unmet" if self.goal_met is False else self.outcome.value

    def save(self):
        """Save the result and report it as the target's last stage."""
        path = RESULTS_DIRECTORY / f"{self.target.id}.json"
        replace_file(path, json.dumps(asdict(self), indent=2) + "\n")
        ProgressReporter().stage(self.target.id, self.status)

    @classmethod
    def load(cls, target):
        """The target's saved result, or None when there is none for exactly this target."""
        path = RESULTS_DIRECTORY / f"{target.id}.json"
        if not path.is_file():
            return None
        data = json.loads(path.read_text())
        if data["target"] != asdict(target):
            return None
        return cls(**{**data, "target": target, "outcome": Outcome(data["outcome"])})


class Scenario:
    # Declared by the scenario.
    title: str
    worker_workflow: str
    target_type = Target
    # A sentence shown under the report's title.
    notice = ""

    def group_targets(self, targets):
        """Split the targets into groups. A group shares one job; by default every target has its own.

        Raise ValueError to refuse the plan.
        """
        return [[target] for target in targets]

    def report_columns(self, target, result):
        """More columns for the target's row in the report, by heading. `result` is None when it has none."""
        return {}

    def report_details(self, target, result):
        """Rows of evidence on the target, shown in a table of their own. `result` is None when it has none."""
        return []

    # For the Worker script.

    def unfinished_targets(self):
        """The targets of the current job, without those that an earlier attempt finished."""
        unfinished = []
        for data in json.loads(os.environ["GROUP_TARGETS"]):
            target = self.target_type.from_dict(data)
            result = Result.load(target)
            if result and result.outcome.is_final:
                print(f"{target.id}: finished in an earlier attempt", flush=True)
            else:
                unfinished.append(target)
        return unfinished

    # For the workflow, which runs the scenario's module with the command `plan` or `report`.

    def main(self, argv=None):
        parser = argparse.ArgumentParser(description=self.title)
        parser.add_argument("command", choices=["plan", "report"])
        if parser.parse_args(argv).command == "plan":
            self._write_plan()
        else:
            self._write_report()

    def _write_plan(self):
        """Save the checked plan and output the matrix. A refused plan is saved with the reason."""
        inputs = json.loads(os.environ["INPUTS"])
        plan = {**inputs, "workflow": self.worker_workflow, "head": os.environ["GITHUB_SHA"]}
        try:
            targets = self._parse_targets(inputs["targets"])
            groups = self.group_targets(targets)
            check_next_step(inputs.get("then"))
        except ValueError as error:
            PLAN_FILE.write_text(json.dumps({**plan, "refused": str(error)}, indent=2) + "\n")
            sys.exit(f"The plan was refused: {error}")
        plan["targets"] = [asdict(target) for target in targets]
        PLAN_FILE.write_text(json.dumps(plan, indent=2) + "\n")
        jobs = [
            {"group": index, "targets": [asdict(target) for target in group]}
            for index, group in enumerate(groups)
        ]
        set_output("matrix", {"include": jobs})

    def _parse_targets(self, text):
        requested = json.loads(text)
        if not isinstance(requested, list) or not 1 <= len(requested) <= MAX_TARGETS:
            raise ValueError(f"targets must be a JSON array of 1 to {MAX_TARGETS} targets")
        targets = [self.target_type.from_dict(target) for target in requested]
        ids = [target.id for target in targets]
        if len(set(ids)) != len(ids):
            raise ValueError(f"target ids must be unique: {ids}")
        return targets

    def _write_report(self):
        """Write the report and output whether every target met its goal."""
        plan = json.loads(PLAN_FILE.read_text()) if PLAN_FILE.is_file() else {}
        run = f"{os.environ['GITHUB_RUN_ID']}, attempt {os.environ['GITHUB_RUN_ATTEMPT']}"
        # A plan without `head` was saved before it was checked.
        if "head" not in plan or "refused" in plan:
            reason = plan.get("refused") or "planning failed before the plan was saved; see the run's log"
            achieved = False
            lines = [f"No target was started in run {run}: {as_code(reason)}"]
        else:
            targets = [self.target_type.from_dict(target) for target in plan["targets"]]
            results = [Result.load(target) for target in targets]
            achieved = all(result and result.goal_met for result in results)
            lines = [
                *([self.notice, ""] if self.notice else []),
                f"- Run: {run}",
                f"- Commit: `{plan['head']}`",
                f"- Continues run: {plan.get('continues') or 'none'}",
                f"- Why: {as_code(plan.get('reason') or 'dispatched by a person')}",
                f"- Every goal met: {json.dumps(achieved)}",
                "",
                *table_lines([self._report_row(*pair) for pair in zip(targets, results)]),
                "",
                self._next_steps(plan, results),
            ]
            details = [row for pair in zip(targets, results) for row in self.report_details(*pair)]
            if details:
                evidence = [
                    "",
                    "<details><summary>Evidence</summary>",
                    "",
                    *table_lines(details),
                    "",
                    "</details>",
                ]
                is_too_long = len("\n".join([*lines, *evidence])) > MAX_REPORT_LENGTH
                lines += (
                    ["", "The evidence is too long to show here: see the results in the run's artifacts."]
                    if is_too_long
                    else evidence
                )
        REPORT_FILE.write_text("\n".join([f"# {self.title}", "", *lines]) + "\n")
        set_output("achieved", achieved)

    def _report_row(self, target, result):
        return {
            "Target": target.id,
            "Status": result.status if result else "missing",
            **self.report_columns(target, result),
            "Resume from": as_code(ProgressReporter().last_checkpoint(target.id)),
        }

    def _next_steps(self, plan, results):
        run_id = os.environ["GITHUB_RUN_ID"]
        issue = plan.get("issue", "")
        targets = json.dumps(plan["targets"], separators=(",", ":"))
        start_over = f"Start over with `gh workflow run {self.worker_workflow}.yml -f issue={issue} -f targets='{targets}'`."
        if all(result and result.outcome.is_final for result in results):
            return start_over
        # On a thread only the commands are named, because a rerun from outside ignores a pause.
        retry = (
            f"`/shepherd retry {run_id}`, or `/shepherd resume {run_id}` after a pause"
            if issue
            else f"`gh run rerun {run_id} --failed`"
        )
        return f"Unless the run was cancelled, run the unfinished targets again with {retry}. {start_over}"


def check_next_step(text):
    """Raise ValueError unless the input `then` is empty or names a Worker's `workflow` and its `targets` as JSON."""
    step = json.loads(text) if text else None
    is_step = isinstance(step, dict) and set(step) == {"workflow", "targets"}
    if text and not (is_step and f"{step['workflow']}.yml" in worker_workflows()):
        raise ValueError(f'then must be {{"workflow": ..., "targets": [...]}}: {text!r}')


def set_output(name, value):
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.write(f"{name}={json.dumps(value)}\n")
