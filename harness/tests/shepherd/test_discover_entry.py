"""The request on an issue, the retained sample, the reply and the workflow of a discovery run."""

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[2]
SCRIPTS = HARNESS / "automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from common.github import BOT
from discover import intake, job, publish, reply

WORKLOAD = "model/target/sglang/8k1k"
REQUEST = f"/aklr-discover\nworkload: {WORKLOAD}\nconcurrency: 48\nsample: s1\n"
WORKFLOW = HARNESS / "automations/shepherd/workflows/discover-campaign.yml"


class GitHub:
    def __init__(self, permission="write"):
        self.permission, self.comments, self.dispatched = permission, [], []

    def get(self, path):
        assert path.startswith("collaborators/")
        return {"permission": self.permission}

    def list(self, path, key=None):
        return [dict(c) for c in self.comments]

    def send(self, method, path, body):
        if path.endswith("/dispatches"):
            self.dispatched.append((path, body))
        elif method == "PATCH":
            self.comments[int(path.rsplit("/", 1)[1])]["body"] = body["body"]
        else:
            self.comments.append({"id": len(self.comments), "user": {"login": BOT}, "body": body["body"]})


def event(body, sender="someone", comment=None):
    said = {"sender": {"login": sender}, "issue": {"number": 7, "body": body, "user": {"login": "author"}}}
    return said | ({"comment": {"id": 9, "body": comment}} if comment else {})


def test_a_request_starts_the_analysis_and_says_so():
    github = GitHub()
    targets = intake.intake(github, event(REQUEST), None, "55")
    assert targets == [{"id": "discover", "workload": WORKLOAD, "concurrency": 48, "sample": "s1"}]
    path, body = github.dispatched[0]
    assert path == "actions/workflows/discover-campaign.yml/dispatches"
    assert body["inputs"]["request"] == "run-55" and json.loads(body["inputs"]["targets"]) == targets
    assert "Taken up" in github.comments[0]["body"]


def test_a_comment_overrides_the_issue():
    asked, faults = intake.read_request(REQUEST, "/aklr-discover\nsample: s2")
    assert faults == [] and asked["sample"] == "s2" and asked["workload"] == WORKLOAD


@pytest.mark.parametrize(
    "body",
    [
        "/aklr-discover\nworkload: ../../etc\nconcurrency: 48\nsample: s1",
        "/aklr-discover\nworkload: a/b/c/d\nconcurrency: 48\nsample: /tmp/x",
        "/aklr-discover\nworkload: a/b/c/d\nconcurrency: 48",
        "/aklr-discover\nworkload: a/b/c/d\nconcurrency: 48\nsample: s1\nsample: s2",
    ],
)
def test_a_request_that_is_not_of_the_form_starts_nothing(body):
    github = GitHub()
    assert intake.intake(github, event(body), None, "55") is None
    assert not github.dispatched and "Not taken up" in github.comments[0]["body"]


@pytest.mark.parametrize(
    "permission, asked", [("admin", True), ("write", True), ("read", False), ("none", False)]
)
def test_only_whoever_can_write_is_answered(tmp_path, monkeypatch, permission, asked):
    (tmp_path / "event.json").write_text(json.dumps(event(REQUEST)))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(tmp_path / "event.json"))
    monkeypatch.setenv("GITHUB_RUN_ID", "1")
    github = GitHub(permission)
    assert intake.main([], github) == 0
    assert bool(github.dispatched) == asked and bool(github.comments) == asked


def test_the_permission_asked_is_that_of_whoever_acted(tmp_path, monkeypatch):
    (tmp_path / "event.json").write_text(json.dumps(event(REQUEST, sender="labeller")))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(tmp_path / "event.json"))
    monkeypatch.setenv("GITHUB_RUN_ID", "1")
    seen = []

    class Recording(GitHub):
        def get(self, path):
            seen.append(path)
            return super().get(path)

    intake.main([], Recording())
    assert seen == ["collaborators/labeller/permission"]


def sample(tmp_path):
    capture = tmp_path / "capture"
    (capture / "traces").mkdir(parents=True)
    (capture / "traces/a.json").write_text("{}")
    sums = tmp_path / "sums"
    sums.write_text(f"{hashlib.sha256(b'{}').hexdigest()}  ./traces/a.json\n")
    return {"id": "s1", "capture": str(capture), "sha256": str(sums)}


def test_a_retained_sample_is_the_one_its_sums_name(tmp_path):
    entry = sample(tmp_path)
    job.check_sample(entry)
    (Path(entry["capture"]) / "extra").write_text("x")
    with pytest.raises(job.Failed, match="does not name"):
        job.check_sample(entry)
    (Path(entry["capture"]) / "extra").unlink()
    (Path(entry["capture"]) / "traces/a.json").write_text("{ }")
    with pytest.raises(job.Failed, match="differs from its list"):
        job.check_sample(entry)


def test_a_sample_that_links_out_of_itself_is_refused(tmp_path):
    entry = sample(tmp_path)
    (Path(entry["capture"]) / "out").symlink_to(tmp_path / "sums")
    with pytest.raises(job.Failed, match="leads outside") as stopped:
        job.check_sample(entry)
    assert str(tmp_path) not in stopped.value.public


def test_a_missing_part_is_named(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "HERE", tmp_path)
    monkeypatch.setattr(job, "PACK", tmp_path / "evidence/pack.py")
    monkeypatch.setattr(job, "CAMPAIGN", tmp_path / "campaign")
    with pytest.raises(job.Failed, match=r"not in this repository: evidence/pack\.py, campaign"):
        job.check_parts()


def test_without_a_model_the_variables_are_named(monkeypatch):
    for name in ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "MODEL_BASE_URL", "MODEL_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("DISCOVER_MODEL_SOCKET", raising=False)
    with pytest.raises(job.Failed, match="ANTHROPIC_BASE_URL"):
        job.check_model(None)
    job.check_model("recorded")


def test_the_job_records_where_it_stopped(tmp_path):
    def steps():
        raise job.said_as_is("sample", "the runner does not have the sample s1")

    assert job.concluded(tmp_path / "out", steps) == 1
    said = json.loads((tmp_path / "out/job.json").read_text())
    why = "the runner does not have the sample s1"
    assert said == {"stage": "sample", "ok": False, "why": why, "public": why}


def question(name, **more):
    return {
        "id": name,
        "priority": "P1",
        "call_site": {"function": "forward"},
        "contract": "gemm",
        "gain_bound_of_step": 0.02,
        "gain_bound_of_request": 0.01,
    } | more


def results(tmp_path, **lists):
    (tmp_path / "job.json").write_text(json.dumps({"stage": "done", "ok": True, "why": ""}))
    rank = tmp_path / "run/decode/rank"
    rank.mkdir(parents=True)
    empty = {name: [] for name in ("reuse", "kernel", "check", "hold", "low")}
    said = {"schema": "aklr-ranked/2", "about": {"sample": "s1"}} | empty | lists
    (rank / "ranked.json").write_text(json.dumps(said))
    (rank / "report.md").write_text("## report of decode\n")
    reply.write(tmp_path)
    return tmp_path


def test_the_reply_keeps_what_is_ready_apart_from_what_is_compared_first(tmp_path):
    github = GitHub()
    held = results(tmp_path, kernel=[question("READY")], check=[question("FIRST", priority=None)])
    assert publish.publish(github, 7, held, "success", "URL")
    status, phase = (c["body"] for c in github.comments)
    ready, first = status.split("### To compare first (1)")
    assert "### To hand out (1)" in ready and "READY" in ready and "FIRST" not in ready
    assert "FIRST" in first and "READY" not in first and "report of decode" in phase
    assert publish.publish(github, 7, held, "success", "URL again")
    assert len(github.comments) == 2 and "URL again" in github.comments[0]["body"]


def test_the_tables_of_the_reply_carry_the_reminders(tmp_path):
    """The table is what most people read: a doubt to settle first and a bound counted twice belong in it."""
    marks = ["settle first: accuracy, gain", "overlaps Q3: do not add up"]
    held = results(
        tmp_path,
        kernel=[question("Q2", marks=marks), question("Q4")],
        check=[question("Q3", marks=marks[1:])],
    )
    github = GitHub()
    assert publish.publish(github, 7, held, "success", "URL")
    ready, first = github.comments[0]["body"].split("### To compare first (1)")
    rows = {line.split("|")[3].strip(): line for line in ready.splitlines() if "| Q" in line}
    assert "| settle first: accuracy, gain; overlaps Q3: do not add up |" in rows["Q2"]
    assert rows["Q4"].endswith("| — |") and "overlaps Q3: do not add up |" in first


def test_the_reply_says_that_there_is_nothing_to_hand_out(tmp_path):
    github = GitHub()
    assert publish.publish(github, 7, results(tmp_path), "success", "URL")
    assert "Nothing to hand out" in github.comments[0]["body"]


def test_the_reply_of_a_refused_sample_says_what_is_missing(tmp_path):
    (tmp_path / "job.json").write_text(
        json.dumps({"stage": "completeness gate", "ok": False, "why": "refused", "public": "refused"})
    )
    (tmp_path / "pack").mkdir()
    problem = {"id": "no-stacks", "what": "the trace has no stacks", "how": "sample with stacks"}
    (tmp_path / "pack/check.json").write_text(json.dumps({"problems": [problem]}))
    reply.write(tmp_path)
    github = GitHub()
    assert not publish.publish(github, 7, tmp_path, "failure", "URL")
    body = github.comments[0]["body"]
    assert "no list" in body and "the trace has no stacks" in body and "sample with stacks" in body


@pytest.mark.parametrize("outcome, said", [("skipped", "DISCOVER_RUNNER"), ("cancelled", "`cancelled`")])
def test_the_reply_of_a_job_that_left_nothing(tmp_path, outcome, said):
    github = GitHub()
    assert not publish.publish(github, 7, tmp_path / "none", outcome, "URL")
    assert said in github.comments[0]["body"]


def test_no_text_of_a_run_mentions_anyone_or_embeds_an_image():
    assert publish.plain("ask @someone ![x](u) <img>") == "ask @\u200bsomeone ! [x](u) &lt;img>"


def jobs_of_workflow():
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]


def test_every_job_of_the_workflow_is_off_until_the_repository_turns_it_on():
    jobs = jobs_of_workflow()
    assert set(jobs) == {"intake", "analyse", "publish"}
    for one in jobs.values():
        assert "vars.DISCOVER_ENABLED == 'true'" in one["if"]


def test_only_the_analysis_holds_secrets_and_it_cannot_write():
    jobs = jobs_of_workflow()
    assert {name for name, one in jobs.items() if "secrets." in json.dumps(one)} == {"analyse"}
    assert jobs["analyse"]["permissions"] == {"contents": "read"}
    assert "github.event_name == 'workflow_dispatch'" in jobs["analyse"]["if"]


def test_no_step_of_the_workflow_puts_what_a_request_says_into_a_script():
    for one in jobs_of_workflow().values():
        for step in one["steps"]:
            assert not re.search(r"\$\{\{\s*(inputs|github\.event)\b", step.get("run", ""))


def test_only_the_reply_file_leaves_the_runner_and_the_job_prints_nothing_in_the_log():
    steps = jobs_of_workflow()["analyse"]["steps"]
    uploads = [step["with"]["path"] for step in steps if "upload-artifact" in step.get("uses", "")]
    assert uploads == ["${{ env.WORK }}/results/reply.json"]
    ran = next(step["run"] for step in steps if "discover.job" in step.get("run", ""))
    line = next(line for line in ran.splitlines() if "discover.job" in line)
    assert '> "$work/job.log" 2>&1' in line


def test_the_shepherd_does_not_take_the_request():
    events = (HARNESS / "automations/shepherd/workflows/shepherd-events.yml").read_text()
    assert "startsWith(github.event.comment.body, '/shepherd ')" in events
    assert not "/aklr-discover".startswith("/shepherd ") and not "aklr-discover".startswith("shepherd:")


def test_the_results_of_an_earlier_run_are_never_written_over(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out/job.json").write_text("of an earlier run")
    with pytest.raises(SystemExit, match="is not empty"):
        job.concluded(tmp_path / "out", lambda: {})
    assert (tmp_path / "out/job.json").read_text() == "of an earlier run"
