"""The shared code, driven by a scenario that only declares a target field and a report column."""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from common.progress.reporter import ProgressReporter
from common.scenario import Outcome, Result, Scenario, Target


@dataclass(frozen=True, kw_only=True)
class ExampleTarget(Target):
    model: str


class ExampleScenario(Scenario):
    title = "Example report"
    worker_workflow = "example-worker"
    target_type = ExampleTarget

    def report_columns(self, target, result):
        return {"Throughput": result.details.get("throughput", "-") if result else "-"}


@pytest.fixture
def job(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_SHA", "a" * 40)
    monkeypatch.setenv("GITHUB_RUN_ID", "456")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setenv("SHEPHERD_RESULTS", str(tmp_path / "results"))
    return tmp_path


def dispatch(monkeypatch, targets, **inputs):
    monkeypatch.setenv("INPUTS", json.dumps({"issue": "7", "targets": json.dumps(targets), **inputs}))
    ExampleScenario().main(["plan"])


def outputs(job):
    text = (job / "output").read_text()
    (job / "output").unlink()
    return {name: json.loads(value) for name, value in (line.split("=", 1) for line in text.splitlines())}


def report(job):
    ExampleScenario().main(["report"])
    return outputs(job)["achieved"], (job / "report.md").read_text()


def test_a_scenario_plans_runs_resumes_and_reports(job, monkeypatch):
    dispatch(monkeypatch, [{"id": "one", "model": "m"}, {"id": "two", "model": "m"}], reason="two\nlines")
    jobs = outputs(job)["matrix"]["include"]
    assert [(entry["group"], [target["id"] for target in entry["targets"]]) for entry in jobs] == [
        (0, ["one"]),
        (1, ["two"]),
    ]
    assert json.loads((job / "plan.json").read_text())["issue"] == "7"
    worker = ExampleScenario()
    targets = []
    for entry in jobs:
        monkeypatch.setenv("GROUP_TARGETS", json.dumps(entry["targets"]))
        targets += worker.unfinished_targets()
    one, two = targets

    Result(target=one, outcome=Outcome.SUCCESS, goal_met=True, details={"throughput": 1500}).save()
    assert ProgressReporter().last_checkpoint("two") is None
    monkeypatch.setenv("SHEPHERD_EARLIER_CHECKPOINTS", str(job / "checkpoints"))
    (job / "checkpoints").mkdir()
    (job / "checkpoints/two").write_text("round-1")
    assert ProgressReporter().last_checkpoint("two") == "round-1"
    ProgressReporter().checkpoint("two", "round-3")
    assert ProgressReporter().last_checkpoint("two") == "round-3"
    Result(target=two, outcome=Outcome.INTERRUPTED).save()
    everything = [target for entry in jobs for target in entry["targets"]]
    monkeypatch.setenv("GROUP_TARGETS", json.dumps(everything))
    assert worker.unfinished_targets() == [two]
    achieved, text = report(job)
    assert not achieved
    assert "- Why: `two lines`\n" in text
    assert (
        "| Target | Status | Throughput | Resume from |\n| --- | --- | --- | --- |\n| one | success | 1500 | - |\n"
        in text
    )
    assert "| two | interrupted | - | `round-3` |\n" in text
    assert "again with `/shepherd retry 456`, or `/shepherd resume 456` after a pause." in text
    assert 'gh workflow run example-worker.yml -f issue=7 -f targets=\'[{"id":"one","model":"m"}' in text

    Result(target=two, outcome=Outcome.SUCCESS, goal_met=False).save()
    achieved, text = report(job)
    assert (achieved, "| two | unmet | - | `round-3` |\n" in text) == (False, True)
    assert "/shepherd retry" not in text
    Result(target=two, outcome=Outcome.SUCCESS, goal_met=True).save()
    assert report(job)[0]

    events = [json.loads(line) for line in (job / "results/progress.jsonl").read_text().splitlines()]
    assert [(event["target"], event["stage"]) for event in events if "stage" in event][:3] == [
        ("one", "success"),
        ("two", "interrupted"),
        ("two", "unmet"),
    ]


def test_a_plan_whose_targets_cannot_be_grouped_is_refused(job, monkeypatch):
    def group_targets(self, targets):
        raise ValueError("no node fits")

    monkeypatch.setattr(ExampleScenario, "group_targets", group_targets)
    with pytest.raises(SystemExit, match="no node fits"):
        dispatch(monkeypatch, [{"id": "one", "model": "m"}])
    assert not (job / "output").exists()
    assert "`no node fits`" in report(job)[1]


@pytest.mark.parametrize(
    "then",
    [
        "next",
        "[]",
        '{"workflow": "kernel-campaign"}',
        '{"workflow": "kernel_campaign", "targets": []}',
    ],
)
def test_a_plan_whose_next_step_could_not_be_started_is_refused(job, monkeypatch, then):
    with pytest.raises(SystemExit, match="refused"):
        dispatch(monkeypatch, [{"id": "one", "model": "m"}], then=then)
    assert not (job / "output").exists()


def test_a_result_saved_for_another_plan_does_not_count(job, monkeypatch):
    dispatch(monkeypatch, [{"id": "one", "model": "new"}])
    Result(target=ExampleTarget(id="one", model="old"), outcome=Outcome.SUCCESS, goal_met=True).save()
    assert Result.load(ExampleTarget(id="one", model="new")) is None
    outputs(job)
    achieved, text = report(job)
    assert (achieved, "| one | missing | - | - |\n" in text) == (False, True)


@pytest.mark.parametrize(
    "targets, error",
    [
        ([], "1 to 64"),
        ({"id": "one"}, "1 to 64"),
        ([{"id": f"t{index}", "model": "m"} for index in range(65)], "1 to 64"),
        (["one"], "invalid target"),
        ([{"id": "one"}], "model"),
        ([{"id": "one", "model": "m", "group": 0}], "group"),
        ([{"id": "../one", "model": "m"}], "slug"),
        ([{"id": "one", "model": "m"}] * 2, "unique"),
    ],
)
def test_an_invalid_plan_stops_before_any_resource(job, monkeypatch, targets, error):
    with pytest.raises(SystemExit, match=error):
        dispatch(monkeypatch, targets)
    assert not (job / "output").exists()
    achieved, text = report(job)
    assert not achieved and "No target was started in run 456, attempt 1: `" in text and error in text


@pytest.mark.parametrize(
    "outcome, goal_met", [(Outcome.SUCCESS, None), (Outcome.SUCCESS, "yes"), (Outcome.FAILURE, False)]
)
def test_exactly_a_success_says_whether_it_met_its_goal(outcome, goal_met):
    with pytest.raises(ValueError, match="goal_met"):
        Result(target=ExampleTarget(id="one", model="m"), outcome=outcome, goal_met=goal_met)


def test_reporting_progress_outside_a_worker_job_does_nothing(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SHEPHERD_RESULTS", raising=False)
    ProgressReporter().stage("one", "benchmarking")
    ProgressReporter().checkpoint("one", "round-3")
    assert ProgressReporter().last_checkpoint("one") is None
    assert list(tmp_path.iterdir()) == []


def test_a_run_whose_planning_failed_reports_that_nothing_started(job):
    achieved, text = report(job)
    assert not achieved and "planning failed before the plan was saved" in text
