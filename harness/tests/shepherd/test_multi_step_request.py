"""A request of several steps, on a GitHub kept in memory: its Workers run at once, end in any order and fail, people
pause and resume it, and Shepherd is woken for every end until the request is done."""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from common.github import BOT, GitHubError
from common.progress.evidence import save_evidence
from common.runs.command import RunCommand
from common.runs.delegation import Delegation, target_ids
from common.runs.worker_run import Refused, WorkerRuns

REQUEST = "comment-7"
WORKERS = ("kernel-campaign.yml", "inference-campaign.yml")


class GitHub:
    """Runs, artifacts and comments. What the code under test sends changes them as GitHub would."""

    name = "o/r"

    def __init__(self):
        self.runs = {}
        self.artifacts = {}
        self.comments = []
        self.now = datetime.now(timezone.utc) - timedelta(hours=1)
        self.last_id = 9

    # What the workflows do.

    def dispatch(self, *targets, continues="", step=True, then=""):
        """Shepherd dispatches a Worker, whose plan job has not started."""
        run = self._add_run(f"Example #42 ({REQUEST}){' step' if step else ''}", "kernel-campaign.yml")
        targets = json.dumps([{"id": id} for id in targets])
        run["inputs"] = {"targets": targets, "continues": str(continues), "then": then}
        return run["id"]

    def plan(self, id):
        """The Worker's plan job: whether the run was admitted, after which its plan is saved."""
        run, inputs = self.runs[id], self.runs[id]["inputs"]
        is_step = run["display_title"].endswith(" step")
        try:
            left = Delegation(self).admit(
                REQUEST, 42, inputs["continues"], id, is_step=is_step, targets=target_ids(inputs["targets"])
            )
            if left < 1:
                raise Refused("only a person may continue it")
        except Refused as reason:
            self.artifacts[id][f"refused-{run['run_attempt']}"] = {"refused.txt": str(reason)}
            self._end(run, "failure")
            return False
        plan = {**inputs, "targets": json.loads(inputs["targets"])}
        self.artifacts[id]["plan"] = {"plan.json": json.dumps(plan)}
        return True

    def delegate(self, *targets, **options):
        id = self.dispatch(*targets, **options)
        assert self.plan(id)
        return id

    def end(self, id, conclusion="success", met=True):
        run = self.runs[id]
        if conclusion == "success" and not met:
            self.artifacts[id][f"goals-open-{run['run_attempt']}"] = {}
        self.artifacts[id]["report"] = {"report.md": f"report of {id}"}
        self._end(run, conclusion)

    def wake(self):
        """The wake job: the Worker runs that Shepherd was woken for."""
        last_id = self.last_id
        assert Delegation(self).wake_shepherd() == []
        woken = [run for id, run in self.runs.items() if id > last_id and run["path"] == "shepherd.lock.yml"]
        for run in woken:
            Delegation(self).check_wake(run["resumes"], run["id"])
            self._end(run, "success")
        return [int(run["resumes"]) for run in woken]

    def say(self, text):
        self.tick()
        comment = {"id": len(self.comments) + 1, "body": f"/shepherd {text}", "applied": False}
        self.comments.append({**comment, "created_at": "a", "updated_at": "a"})
        RunCommand.parse(self.comments[-1]).apply(self, 42)

    def running(self):
        return [
            id for id, run in self.runs.items() if run["path"] in WORKERS and run["status"] != "completed"
        ]

    def tick(self):
        self.now += timedelta(seconds=1)
        return self.now.strftime("%Y-%m-%dT%H:%M:%SZ")

    def _add_run(self, title, path):
        self.last_id += 1
        self.artifacts[self.last_id] = {}
        now = self.tick()
        self.runs[self.last_id] = {
            "id": self.last_id,
            "run_attempt": 1,
            "display_title": title,
            "path": path,
            "status": "in_progress",
            "conclusion": None,
            "actor": {"type": "Bot"},
            "created_at": now,
            "run_started_at": now,
            "updated_at": now,
        }
        return self.runs[self.last_id]

    def _end(self, run, conclusion):
        run.update(status="completed", conclusion=conclusion, updated_at=self.tick())

    def _rerun(self, run):
        attempt = run["run_attempt"] + 1
        run.update(run_attempt=attempt, status="in_progress", conclusion=None, run_started_at=self.tick())

    # The API.

    def get(self, path):
        return {"state": "open"}

    def list(self, path, key=None):
        if key == "workflow_runs":
            workflow = path.split("/")[2]
            return [dict(run) for run in self.runs.values() if run["path"] == workflow]
        if key == "jobs":
            return [{"id": int(path.split("/")[2]) * 100, "name": "finish"}]
        if path.endswith("/reactions"):
            applied = self.comments[int(path.split("/")[2]) - 1]["applied"]
            return [{"user": {"login": BOT}, "content": "+1"}] if applied else []
        return self.comments

    def list_artifacts(self, run_id):
        files = self.artifacts[run_id]
        return [{"name": name, "expired": False, "files": files[name]} for name in files]

    def download_artifact(self, artifact, directory):
        for name, text in artifact["files"].items():
            path = Path(directory, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

    def send(self, method, path, body):
        parts = path.split("/")
        if path == "actions/workflows/inference-campaign.yml/dispatches":
            inputs = body["inputs"]
            step = " step" if inputs["step"] == "true" else ""
            self._add_run(
                f"Example #{inputs['issue']} ({inputs['request']}){step}", "inference-campaign.yml"
            )["inputs"] = inputs
        elif path.endswith("/dispatches"):
            inputs = body["inputs"]
            resumes = f"{inputs['resume_run']}-{inputs['resume_attempt']}"
            shepherd = self._add_run(f"Shepherd #42 ({REQUEST}) resumes {resumes}", "shepherd.lock.yml")
            shepherd["resumes"] = inputs["resume_run"]
        elif path.endswith("/reactions"):
            self.comments[int(parts[2]) - 1]["applied"] = True
        elif path.endswith("/cancel"):
            self._end(self.runs[int(parts[2])], "cancelled")
        elif path.endswith("/rerun-failed-jobs"):
            self._rerun(self.runs[int(parts[2])])
        else:
            assert parts[1] == "jobs" and parts[3] == "rerun"
            self._rerun(self.runs[int(parts[2]) // 100])


@pytest.fixture
def github():
    return GitHub()


def refusal(github, *targets, **options):
    id = github.dispatch(*targets, **options)
    assert not github.plan(id)
    return github.artifacts[id]["refused-1"]["refused.txt"]


def test_three_rounds_in_which_several_workers_end_in_any_order(github):
    measured = github.delegate("round-1")
    assert github.wake() == []
    github.end(measured)
    assert github.wake() == [measured]

    a, b, c = (github.delegate(id, continues=measured) for id in ("a", "b", "c"))
    github.end(c)
    assert github.wake() == [c]
    # The third one's end replaced the waiting wake job of the second one, which looks at every run.
    github.end(a, "failure")
    github.end(b, met=False)
    assert github.wake() == [a, b]
    assert github.wake() == []

    again, second = github.delegate("a", continues=a), github.delegate("round-2", continues=b)
    github.end(second, met=False)
    github.end(again)
    assert github.wake() == [again, second]
    # The last Worker is not a step: with its goals met the request is done.
    last = github.delegate("round-3", continues=second, step=False)
    github.end(last)
    assert github.wake() == []


NEXT = json.dumps({"workflow": "inference-campaign", "targets": [{"id": "round"}]})


def next_step(github):
    """The run of the target `round` that is working, or None."""
    return next((id for id in github.running() if "round" in github.runs[id]["inputs"]["targets"]), None)


def test_the_last_step_that_met_its_goals_starts_the_next_one_without_shepherd(github):
    a, b, c = (github.delegate(id, then=NEXT) for id in "abc")
    github.end(a)
    assert github.wake() == [] and next_step(github) is None
    # An open goal is for Shepherd to decide on.
    github.end(b, met=False)
    assert github.wake() == [b]
    again = github.delegate("b", continues=b, then=NEXT)
    github.end(c)
    assert github.wake() == [] and next_step(github) is None
    github.end(again)
    assert github.wake() == []
    round = next_step(github)
    assert github.plan(round)
    assert github.runs[round]["display_title"].endswith(" step")
    # Once, whatever ends or is lost.
    assert github.wake() == [] and github.running() == [round]
    github.end(round)
    assert github.wake() == [round] and github.running() == []

    # A round again, though the earlier one had the same target.
    d = github.delegate("d", continues=round, then=NEXT)
    github.end(d)
    assert github.wake() == []
    assert github.plan(next_step(github))


def test_the_next_step_waits_for_a_step_that_shepherd_has_to_decide_on(github):
    a, plugin = github.delegate("a", then=NEXT), github.delegate("plugin")
    github.end(a)
    github.end(plugin)
    assert github.wake() == [plugin] and next_step(github) is None


def test_shepherd_decides_when_it_was_deciding_on_the_request_already(github):
    a, plugin = github.delegate("a", then=NEXT), github.delegate("plugin")
    github.end(plugin)
    github.wake()
    shepherd = github.runs[github.last_id]
    shepherd.update(status="in_progress", conclusion=None)
    github.end(a)
    assert github.wake() == [a] and next_step(github) is None


def test_a_paused_request_starts_no_next_step(github):
    a = github.delegate("a", then=NEXT)
    github.end(a)
    github.say(f"pause {REQUEST}")
    assert github.wake() == [] and github.running() == []


def test_a_next_step_that_was_refused_is_not_started_again(github):
    a, b = github.delegate("a", then=NEXT), github.delegate("b", then=NEXT)
    github.end(a)
    for _ in range(3):
        github.end(b, "failure")
        github.wake()
        b = github.dispatch("b", continues=b, then=NEXT)
        github.plan(b)
    # Shepherd asked a person after the third failure in a row.
    assert github.wake() == [] and not github.plan(next_step(github))
    assert github.wake() == [] and github.running() == []


def test_the_next_step_waits_for_a_paused_run(github):
    a, b = github.delegate("a", then=NEXT), github.delegate("b", then=NEXT)
    github.say(f"pause {b}")
    github.end(a)
    assert github.wake() == [] and next_step(github) is None
    github.say(f"resume {b}")
    github.end(b)
    assert github.wake() == [] and next_step(github)


def test_a_worker_dispatched_while_the_wake_job_reads_is_seen(github, monkeypatch):
    plugin, a = github.delegate("plugin"), github.delegate("a", then=NEXT)
    github.end(plugin)
    github.wake()
    shepherd = github.runs[github.last_id]
    shepherd.update(status="in_progress", conclusion=None)
    github.end(a)
    read = github.list

    def read_while_shepherd_ends(path, key=None):
        found = read(path, key)
        if key == "workflow_runs" and shepherd["status"] != "completed":
            github._end(shepherd, "success")
            github.delegate("late", continues=plugin)
        return found

    monkeypatch.setattr(github, "list", read_while_shepherd_ends)
    Delegation(github).wake_shepherd()
    assert next_step(github) is None


def test_a_resumed_request_goes_on_with_its_next_step_once(github):
    a = github.delegate("a", then=NEXT)
    github.end(a)
    github.wake()
    round = next_step(github)
    assert github.plan(round)
    github.say(f"pause {REQUEST}")
    github.say(f"resume {REQUEST}")
    assert github.running() == [round]
    github.end(round)
    assert github.wake() == [round]
    assert github.wake() == [] and github.running() == []


def test_a_last_worker_that_missed_its_goal_wakes_shepherd_while_a_later_one_runs(github):
    last = github.delegate("round-1", step=False)
    github.delegate("a")
    github.end(last, met=False)
    assert github.wake() == [last]


def test_a_target_is_delegated_again_only_after_shepherd_saw_how_it_ended(github):
    first = github.delegate("round-1")
    github.end(first)
    github.wake()
    a = github.delegate("a", "b", continues=first)
    assert f"run {a} is working on b" in refusal(github, "b", "c", continues=first)
    github.end(a, "failure")
    # The same dispatch once more, before and after Shepherd was woken for the end.
    assert f"already delegated to run {a}" in refusal(github, "b", continues=first)
    assert github.wake() == [a]
    assert f"already delegated to run {a}" in refusal(github, "b", continues=first)
    github.delegate("b", continues=a)


def test_workers_dispatched_together_are_admitted_in_the_order_they_plan(github):
    first, second = github.dispatch("a"), github.dispatch("a")
    assert github.plan(second)
    assert not github.plan(first)
    github.end(second)
    # The refused one wakes nobody.
    assert github.wake() == [second]


def test_a_request_is_not_planned_twice(github):
    github.delegate("a")
    with pytest.raises(Refused, match="already delegated"):
        Delegation(github).admit(REQUEST, 42, "", 99)
    with pytest.raises(Refused, match="has no run 5"):
        Delegation(github).admit(REQUEST, 42, "5", 99)


def left(github, continues):
    return Delegation(github).admit(REQUEST, 42, str(continues), 999)


def test_only_failures_in_a_row_stop_a_request_of_several_steps(github):
    run = github.delegate("round-0")
    for round in range(1, 6):
        previous = run
        # A goal that is still open is progress: only a run that failed counts.
        github.end(run, met=False)
        assert github.wake() == [run] and left(github, run) == 3
        run = github.delegate(f"round-{round}", continues=run)

    early, late = (github.delegate(id, continues=previous) for id in ("early", "late"))
    github.end(late, "failure")
    github.end(run, "failure")
    github.wake()
    assert left(github, run) == 1
    # What counts is the order in which the runs ended.
    github.end(early)
    github.wake()
    assert left(github, early) == 3

    for expected in (2, 1, 0):
        failed = github.delegate(f"failing-{expected}", continues=early)
        github.end(failed, "failure")
        # Shepherd is woken for the last one too, to ask a person.
        assert github.wake() == [failed] and left(github, failed) == expected
    assert "only a person" in refusal(github, "more", continues=early)


def test_shepherd_reads_every_worker_of_the_request(github, tmp_path):
    a, b, c = (github.delegate(id) for id in "abc")
    github.artifacts[a]["snapshot-0-1-final"] = {"a.json": "result of a", "progress.jsonl": ""}
    github.artifacts[b]["snapshot-0-1-1"] = {"progress.jsonl": '{"target": "b", "stage": "tuning"}\n'}
    github.end(a)
    github.end(c, "failure")
    save_evidence(WorkerRuns(github), REQUEST, tmp_path)
    runs = (tmp_path / "runs.md").read_text()
    for id, status in [(a, "every goal met"), (b, "running"), (c, "failed")]:
        assert (
            f"**[Run {id}](https://github.com/o/r/actions/runs/{id})** of `{REQUEST}`, attempt 1: {status}"
            in runs
        )
        assert (tmp_path / str(id) / "plan.json").is_file()
    assert "| `b` | `tuning` |" in runs
    assert (tmp_path / str(a) / "results/a.json").read_text() == "result of a"
    assert (tmp_path / str(c) / "report.md").read_text() == f"report of {c}"


def test_pausing_a_request_stops_every_worker_and_resuming_it_loses_no_end(github):
    a, b, c = (github.delegate(id) for id in "abc")
    github.end(a)
    github.say(f"pause {REQUEST}")
    assert github.running() == []
    # Shepherd was not woken for the first, and what it had planned is refused.
    assert github.wake() == []
    assert "stopped" in refusal(github, "d")
    with pytest.raises(Refused, match=f"resume {REQUEST}"):
        github.say(f"resume {b}")

    github.say(f"resume {REQUEST}")
    assert github.running() == [a, b, c]
    # The one that had ended only reports again, which wakes Shepherd at once.
    github.end(a)
    assert github.wake() == [a]
    github.end(c)
    github.end(b)
    assert github.wake() == [b, c]


def test_a_resume_leaves_alone_what_was_cancelled_or_continued(github):
    a, b, c, d = (github.delegate(id) for id in "abcd")
    # By a time limit.
    github.end(a, "cancelled")
    github.end(d)
    github.wake()
    again = github.delegate("a", continues=d)
    github.say(f"cancel {b}")
    github.say(f"pause {REQUEST}")
    github.say(f"resume {REQUEST}")
    # The one that ended reports again.
    assert github.running() == [c, d, again]


def test_one_worker_is_stopped_while_the_others_go_on(github):
    first = github.delegate("round-1")
    github.end(first)
    github.wake()
    a, b = github.delegate("a", continues=first), github.delegate("b", continues=first)
    github.say(f"cancel {a}")
    assert github.running() == [b]
    assert github.wake() == []
    github.end(b)
    assert github.wake() == [b]
    assert "stopped" in refusal(github, "a", continues=b)
    github.delegate("c", continues=b)


def test_a_step_that_met_its_goals_while_it_was_paused_reports_again(github):
    a = github.delegate("a")
    github.end(a)
    github.say(f"pause {a}")
    assert github.wake() == []
    github.say(f"resume {a}")
    github.end(a)
    assert github.wake() == [a]


def test_a_cancelled_request_is_final(github):
    a, _ = github.delegate("a"), github.delegate("b")
    github.say(f"cancel {REQUEST}")
    assert github.running() == [] and github.wake() == []
    for text in (f"resume {REQUEST}", f"retry {a}", f"pause {REQUEST}"):
        with pytest.raises(Refused, match="cancelled"):
            github.say(text)


def test_a_worker_is_retried_unless_its_targets_were_continued(github):
    a, b = github.delegate("a"), github.delegate("b")
    github.end(a, "failure")
    github.end(b, "failure")
    github.wake()
    again = github.delegate("a", continues=a)
    with pytest.raises(Refused, match=f"continued by run {again}"):
        github.say(f"retry {a}")
    github.say(f"retry {b}")
    assert github.running() == [b, again]


@pytest.mark.parametrize("text", ["retry comment-7", "pause comment-8", "resume comment-7"])
def test_a_control_of_a_request_that_does_not_apply_is_refused(github, text):
    github.delegate("a")
    with pytest.raises(Refused):
        github.say(text)
    assert not github.comments[-1]["applied"]


def test_one_worker_that_cannot_be_cancelled_does_not_keep_the_others_running(github, monkeypatch):
    a, _ = github.delegate("a"), github.delegate("b")
    send = github.send

    def fail_once(method, path, body):
        if path == f"actions/runs/{a}/cancel":
            raise GitHubError("HTTP 409")
        send(method, path, body)

    monkeypatch.setattr(github, "send", fail_once)
    with pytest.raises(GitHubError, match=f"run {a}: HTTP 409"):
        github.say(f"pause {REQUEST}")
    assert github.running() == [a]
    # Nothing more is delegated either.
    assert "stopped" in refusal(github, "c")


@pytest.mark.parametrize("targets", ["", "not json", "{}", '["a"]', '[{"id": ["a"]}]', "3"])
def test_targets_that_the_plan_will_refuse_name_nothing(targets):
    assert target_ids(targets) == set()
