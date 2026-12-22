"""A request is delegated once, Shepherd is woken once for each attempt that needs it, and people control their runs."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from common.github import BOT
from common.runs import command as run_command
from common.runs.command import RunCommand
from common.runs.delegation import Delegation
from common.runs.worker_run import Refused


class Repository:
    """Answers from what a test put in it and keeps what was sent."""

    def __init__(self, *runs, state="open"):
        self.runs = runs
        self.state = state
        self.artifacts = {run["id"]: ["plan", "goals-open-1"] for run in runs}
        self.comments = []
        self.sent = []

    def get(self, path):
        return {"state": self.state}

    def list(self, path, key=None):
        if key == "workflow_runs":
            return [
                run
                for run in self.runs
                if ("shepherd.lock.yml" in path) == ("shepherd.lock.yml" in run["path"])
            ]
        if key == "jobs":
            return [{"id": 1, "name": "plan"}, {"id": 2, "name": "finish"}]
        if path.endswith("/reactions"):
            applied = next(c["applied"] for c in self.comments if c["id"] == int(path.split("/")[2]))
            return [{"user": {"login": BOT if applied else "ann"}, "content": "+1"}]
        return self.comments

    def list_artifacts(self, run_id):
        return [{"name": name} for name in self.artifacts[run_id]]

    def send(self, method, path, body):
        self.sent.append((path, body))

    def say(self, id, body, applied=True):
        self.comments.append(
            {"id": id, "body": body, "applied": applied, "created_at": "a", "updated_at": "a"}
        )
        return self.comments[-1]


def run(
    id,
    request="comment-7",
    title=None,
    workflow="example.yml",
    status="completed",
    conclusion="success",
    by="Bot",
):
    return {
        "id": id,
        "run_attempt": 1,
        "display_title": title or f"Example #42 ({request})",
        "path": f".repository/workflows/{workflow}",
        "status": status,
        "conclusion": conclusion if status == "completed" else None,
        "actor": {"type": by},
        "created_at": "2026-12-01T00:00:00Z",
        "run_started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def woken(id, attempt):
    return run(id, title=f"Shepherd #42 (comment-7) resumes {attempt}", workflow="shepherd.lock.yml")


def test_a_request_is_delegated_once_and_continues_only_its_latest_finished_run():
    delegation = Delegation(Repository(run(10), run(11), run(20, "comment-8", status="in_progress")))
    assert delegation.admit("comment-9", 42, "", 99) == 4
    assert delegation.admit("comment-7", 42, "11", 99) == 2
    # The run that asks, and later ones, do not count.
    assert delegation.admit("comment-7", 42, "", 10) == 4
    for request, continues in [
        ("comment-7", ""),
        ("comment-7", "10"),
        ("comment-8", "20"),
        ("comment-9", "10"),
    ]:
        with pytest.raises(Refused):
            delegation.admit(request, 42, continues, 99)


def test_a_run_that_was_refused_delegated_nothing():
    repository = Repository(run(10), run(11, conclusion="failure"))
    repository.artifacts[11] = ["refused-1"]
    assert Delegation(repository).admit("comment-7", 42, "10", 99) == 3
    Delegation(repository).wake_shepherd()
    assert [body["inputs"]["resume_run"] for _, body in repository.sent] == ["10"]


@pytest.mark.parametrize(
    "ended, state, wakes",
    [
        ({}, "open", True),
        ({"conclusion": "failure"}, "open", True),
        # A time limit cancels a run too. Shepherd then asks a person.
        ({"conclusion": "cancelled"}, "open", True),
        ({"status": "in_progress"}, "open", False),
        ({"by": "User"}, "open", False),
        ({}, "closed", False),
    ],
)
def test_a_run_that_left_a_goal_open_wakes_shepherd_with_the_same_request(ended, state, wakes):
    repository = Repository(run(10, **ended), state=state)
    assert Delegation(repository).wake_shepherd() == []
    inputs = {"issue": "42", "request": "comment-7", "resume_run": "10", "resume_attempt": "1"}
    dispatch = ("actions/workflows/shepherd.lock.yml/dispatches", {"ref": "main", "inputs": inputs})
    assert repository.sent == ([dispatch] if wakes else [])


def test_no_wake_when_the_goals_are_met_or_a_person_cancelled_the_ended_run():
    repository = Repository(run(10))
    repository.artifacts[10] = ["plan"]
    Delegation(repository).wake_shepherd()
    repository.artifacts[10] = ["plan", "goals-open-1"]
    repository.say(1, "/shepherd cancel 10")
    Delegation(repository).wake_shepherd()
    assert repository.sent == []


def test_an_attempt_wakes_shepherd_once():
    repository = Repository(run(10, conclusion="failure"), woken(30, "10-1"), woken(31, "10-1"))
    Delegation(repository).wake_shepherd()
    assert repository.sent == []
    Delegation(repository).check_wake("10", 30)
    with pytest.raises(Refused, match="already woken"):
        Delegation(repository).check_wake("10", 31)


def test_a_resumed_run_that_only_reported_again_wakes_shepherd_again():
    second_attempt = {**run(10), "run_attempt": 2}
    repository = Repository(second_attempt, woken(30, "10-1"))
    repository.artifacts[10] = ["goals-open-1", "goals-open-2"]
    repository.say(1, "/shepherd pause 10")
    repository.say(2, "/shepherd resume 10")
    Delegation(repository).wake_shepherd()
    assert [body["inputs"]["resume_attempt"] for _, body in repository.sent] == ["2"]


RUNNING = {"status": "in_progress"}
STOPPED = {"conclusion": "cancelled"}


@pytest.mark.parametrize(
    "command, state, before, sent",
    [
        ("pause 10", RUNNING, None, "actions/runs/10/cancel"),
        ("cancel 10", RUNNING, None, "actions/runs/10/cancel"),
        ("resume 10", STOPPED, "pause", "actions/runs/10/rerun-failed-jobs"),
        ("retry 10", {"conclusion": "failure"}, None, "actions/runs/10/rerun-failed-jobs"),
        ("resume 10", STOPPED, "cancel", None),
        ("retry 10", STOPPED, "cancel", None),
        ("retry 10", STOPPED, "pause", None),
        ("resume 10", {"conclusion": "failure"}, None, None),
        ("retry 10", {}, None, None),
        ("retry 10", RUNNING, None, None),
        # The run ended with a goal open: a pause keeps Shepherd from continuing it, and a resume wakes it again.
        ("pause 10", {}, None, ""),
        ("resume 10", {}, "pause", "actions/jobs/2/rerun"),
        ("pause 11", RUNNING, None, None),
    ],
)
def test_a_control_applies_only_when_the_run_allows_it(command, state, before, sent):
    repository = Repository(run(10, **state))
    if before:
        repository.say(1, f"/shepherd {before} 10")
    # A command that was not applied counts for nothing.
    repository.say(2, "/shepherd cancel 10", applied=False)
    comment = repository.say(3, f"/shepherd {command}", applied=False)
    if sent is not None:
        RunCommand.parse(comment).apply(repository, 42)
        applied = [sent] if sent else []
        assert [path for path, _ in repository.sent] == [*applied, "issues/comments/3/reactions"]
    else:
        with pytest.raises(Refused):
            RunCommand.parse(comment).apply(repository, 42)
        assert repository.sent == []


def test_a_control_reaches_only_the_latest_run_of_its_own_thread():
    repository = Repository(run(10), run(11, **RUNNING))
    with pytest.raises(Refused, match="not a Worker run of this thread"):
        RunCommand.parse(repository.say(1, "/shepherd cancel 11")).apply(repository, 43)
    with pytest.raises(Refused, match="continued by run 11"):
        RunCommand.parse(repository.say(2, "/shepherd cancel 10")).apply(repository, 42)


def test_a_run_whose_planning_failed_is_a_delegation_that_wakes_shepherd():
    repository = Repository(run(10), run(11, conclusion="failure"), woken(30, "10-1"))
    repository.artifacts[11] = []
    Delegation(repository).wake_shepherd()
    assert [body["inputs"]["resume_run"] for _, body in repository.sent] == ["11"]


def test_a_request_stopped_while_shepherd_plans_is_not_continued():
    repository = Repository(run(10, conclusion="failure"))
    assert Delegation(repository).admit("comment-7", 42, "10", 99) == 3
    repository.say(1, "/shepherd cancel 10")
    with pytest.raises(Refused, match="stopped run 10"):
        Delegation(repository).admit("comment-7", 42, "10", 99)
    for request, continues in [("comment-7", "10"), ("comment-9", "")]:
        with pytest.raises(Refused, match="#42 is closed"):
            Delegation(Repository(run(10), state="closed")).admit(request, 42, continues, 99)


def test_only_a_person_continues_a_run_that_was_cancelled_without_a_command():
    repository = Repository(run(10, conclusion="cancelled"))
    delegation = Delegation(repository)
    assert delegation.admit("comment-7", 42, "10", 99) == 0


def test_a_run_resumed_after_weeks_still_wakes_shepherd():
    old = {**run(10), "created_at": "2026-01-01T00:00:00Z"}
    repository = Repository(old)
    Delegation(repository).wake_shepherd()
    assert len(repository.sent) == 1
    repository = Repository({**old, "run_started_at": "2026-01-01T00:00:00Z"})
    Delegation(repository).wake_shepherd()
    assert repository.sent == []


def test_a_run_that_met_its_goals_is_neither_paused_nor_rerun():
    repository = Repository(run(10))
    repository.artifacts[10] = ["plan"]
    for id, action in enumerate(("pause", "retry"), 1):
        with pytest.raises(Refused):
            RunCommand.parse(repository.say(id, f"/shepherd {action} 10", applied=False)).apply(
                repository, 42
            )


@pytest.mark.parametrize("body", ["/shepherd pause", "/shepherd pause 0", "/shepherd pause 10 now"])
def test_a_command_without_a_run_is_answered_with_the_usage(monkeypatch, tmp_path, body):
    event = {"issue": {"number": 42}, "comment": {"id": 1, "body": body, "user": {"login": "ann"}}}
    (tmp_path / "event.json").write_text(json.dumps(event))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(tmp_path / "event.json"))
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    repository = Repository(run(10, **RUNNING))
    monkeypatch.setattr(repository, "get", lambda path: {"permission": "write"})
    monkeypatch.setattr(run_command, "Repository", lambda name: repository)
    run_command.main()
    [(path, reply)] = repository.sent
    assert path == "issues/42/comments" and "@ann Not applied: use `/shepherd pause|" in reply["body"]
