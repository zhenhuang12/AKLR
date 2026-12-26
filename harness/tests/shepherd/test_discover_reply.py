"""What a discovery run lets leave its runner, and what becomes of the comments that earlier runs wrote."""

import json
import sys
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HARNESS / "automations/shepherd/scripts"))

from common.github import BOT
from discover import intake, job, publish, reply, run

# Made up, one of each kind that must not leave the runner.
PRIVATE = (
    "/home/someone/private/notes.txt",
    "/var/lib/work/run-7/pack",
    "/shared_nfs/team/models",
    "/root",
    "~/keys/id",
    "sk-ant-api03-abcdefghijklmnop",
    "ghp_abcdefghijklmnopqrstuvwxyz012345",
    "Bearer abcdefgh.ijklmnop.qrstuvwx",
    "api_key=verysecretvalue123",
    "https://llm.example.com/v1",
    "10.12.13.14",
    "someone@example.com",
    "gpu-node-17.cluster.internal",
    "build.team.example.io",
    "kv-only-the-environment-knows-this",
    "modelhost",
    "gpu-node-23_4411.pt.trace.json.gz",
)
ENVIRONMENT = {
    "MODEL_API_KEY": "kv-only-the-environment-knows-this",
    "MODEL_BASE_URL": "http://modelhost:8000",
}
# What a report is made of, which has to come through as it is.
KEPT = (
    "gemm@1.0",
    "n_tokens=151552",
    "`sglang/srt/layers/logits_processor.py:2`",
    "SQNR >= 45 dB",
    "input 2760244 tokens, output 41194 tokens",
    "torch.distributed.all_reduce",
    "self.ffn.net.weight",
    "self.model.net",
    "sglang.srt.layers.logits_processor.LogitsProcessor.forward",
    "8940b3fbf9d2",
    "and/or </details>",
)
DIRT = " | ".join(PRIVATE)


def put(path, said):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(said if isinstance(said, str) else json.dumps(said))


def ranked(where, phase="decode", **said):
    """A ranked list and report of one phase, with what is private in every text of them."""
    question = {
        "id": "Q1",
        "priority": "P1",
        "call_site": {"function": f"forward {DIRT}"},
        "contract": f"gemm {DIRT}",
        "gain_bound_of_step": 0.02,
        "gain_bound_of_request": 0.01,
    }
    about = {name: f"{name}: {DIRT} {where}/capture/traces/a.json" for name in reply.ABOUT}
    about["a key the ranking was also told"] = "not part of the reply"
    empty = {name: [] for name in ("reuse", "kernel", "check", "hold", "low")}
    put(
        where / "run" / phase / "rank/ranked.json",
        {"schema": "aklr-ranked/2", "about": about, **empty, "kernel": [question], **said},
    )
    report = f"## report of {phase}\n{DIRT}\n{where}/capture/traces/a.json\n{where}/tree/aklr/core/x.py\n"
    put(where / "run" / phase / "rank/report.md", report + "\n".join(KEPT) + "\n")


def records(where, ok, stage="done"):
    said = {"stage": stage, "ok": ok, "why": f"RAW {DIRT}", "public": "" if ok else f"It stopped. {DIRT}"}
    put(where / "job.json", said)
    put(
        where / "run/run_record.json",
        {"outcome": f"RAW {DIRT}", "stages": {"decode/inputs": {"stage": "/x/y"}}},
    )


def places(where):
    return [(where / "capture", "sample"), (where / "tree", "tree")]


def built(where):
    said = reply.build(where, places(where), ENVIRONMENT)
    put(where / reply.NAME, said)
    return json.dumps(said)


def nothing_private(text):
    for private in (*PRIVATE, "RAW"):
        assert private not in text, private


class GitHub:
    def __init__(self):
        self.comments = []

    def list(self, path, key=None):
        return [dict(c) for c in self.comments]

    def send(self, method, path, body):
        if method == "PATCH":
            self.comments[int(path.rsplit("/", 1)[1])]["body"] = body["body"]
        else:
            self.comments.append({"id": len(self.comments), "user": {"login": BOT}, "body": body["body"]})

    def bodies(self):
        return "\n".join(c["body"] for c in self.comments)


def test_nothing_of_the_runner_is_in_the_reply_of_a_run_that_finished(tmp_path):
    records(tmp_path, ok=True)
    ranked(tmp_path)
    text = built(tmp_path)
    nothing_private(text)
    assert str(tmp_path) not in text and "not part of the reply" not in text
    github = GitHub()
    assert publish.publish(github, 7, tmp_path, "success", "URL")
    nothing_private(github.bodies())
    status, report = (c["body"] for c in github.comments)
    assert "### To hand out (1)" in status
    assert "[sample]/traces/a.json" in report and "[tree]/aklr/core/x.py" in report
    for kept in KEPT:
        assert kept in report, kept


def test_nothing_of_the_runner_is_in_the_reply_of_a_run_that_stopped(tmp_path):
    records(tmp_path, ok=False, stage="completeness gate")
    problem = {"id": "no-stacks", "what": f"no stacks in {DIRT}", "how": f"sample with stacks {DIRT}"}
    put(tmp_path / "pack/check.json", {"problems": [problem]})
    nothing_private(built(tmp_path))
    github = GitHub()
    assert not publish.publish(github, 7, tmp_path, "failure", "URL")
    nothing_private(github.bodies())
    body = github.comments[0]["body"]
    assert "It stopped." in body and "no stacks in" in body and "sample with stacks" in body


@pytest.mark.parametrize("left", ["nothing", "only the job", "a list that cannot be read", "no report"])
def test_nothing_of_the_runner_is_in_the_reply_where_records_are_missing(tmp_path, left):
    github = GitHub()
    if left != "nothing":
        records(tmp_path, ok=left != "only the job", stage="analysis")
    if left == "a list that cannot be read":
        put(tmp_path / "run/decode/rank/ranked.json", f"not JSON {DIRT}")
    if left == "no report":
        ranked(tmp_path)
        (tmp_path / "run/decode/rank/report.md").unlink()
    if left != "nothing":
        nothing_private(built(tmp_path))
    published = publish.publish(github, 7, tmp_path, "success" if left == "no report" else "failure", "URL")
    assert published == (left == "no report") and len(github.comments) == 1
    nothing_private(github.bodies())


def test_the_text_of_an_error_is_not_passed_on(tmp_path):
    def steps():
        raise KeyError(f"RAW {DIRT}")

    with pytest.raises(KeyError):
        job.concluded(tmp_path / "out", steps, lambda: reply.write(tmp_path / "out"))
    text = (tmp_path / "out/reply.json").read_text()
    nothing_private(text)
    assert "unexpected error (KeyError)" in text
    assert job.Failed("evidence", f"RAW {DIRT}").public == "The reason is in the job's log on the runner."
    stop = run.Stopped("confirm.py failed", f"RAW {DIRT}")
    assert stop.why == "confirm.py failed" and "RAW" in str(stop)


def test_the_reply_does_not_name_the_samples_the_runner_keeps(tmp_path, monkeypatch):
    monkeypatch.setattr(job, "check_parts", lambda: None)
    monkeypatch.setattr(job, "check_model", lambda replay: None)
    kept = {"id": "kept-one", "workload": "secret-model/target/sglang/8k1k", "concurrency": 48}
    target = {"workload": "model/target/sglang/8k1k", "concurrency": 48, "sample": "s1"}
    with pytest.raises(job.Failed) as stopped:
        job.job({"targets": [target]}, [kept], tmp_path, job.arguments(minimal(tmp_path)), [])
    assert "kept-one" in stopped.value.why
    assert stopped.value.public == "There is no sample `s1` of this workload on the runner."


def minimal(tmp_path):
    return ["--plan", str(tmp_path / "p"), "--samples", str(tmp_path / "s"), "--out", str(tmp_path / "o")]


def test_a_new_sample_that_is_not_turned_on_is_not_said_to_be_unknown():
    request = "/aklr-discover\nworkload: a/b/sglang/d\nconcurrency: 48\nsample: new\n"
    assert intake.read_request(request, None)[1] == []
    assert intake.sample_fault([], "a/b/sglang/d", 48, "new") == intake.NOT_ENABLED
    github = GitHub()
    event = {"issue": {"number": 7, "body": request}, "sender": {"login": "who"}}
    assert intake.intake(github, event, [], "1") is None
    body = github.comments[0]["body"]
    assert "not enabled" in body and "There is no sample" not in body


# What ranked() puts into a list and a report.
RECOMMENDED = ("Q1", "forward", "gemm", "## report of")


@pytest.mark.parametrize(
    "fault, stage",
    [
        ("the job stopped", "completeness gate"),
        ("the job stopped", "analysis"),
        ("a phase has no list", "done"),
        ("a list cannot be read", "done"),
    ],
)
def test_a_run_that_did_not_finish_uploads_and_posts_no_recommendation(tmp_path, fault, stage):
    records(tmp_path, ok=fault != "the job stopped", stage=stage)
    ranked(tmp_path, "decode")  # decode was ranked in full; what went wrong is elsewhere
    for phase in ("decode", "prefill"):
        put(tmp_path / "pack" / phase / "evidence/index.json", {})
    if fault == "a list cannot be read":
        put(tmp_path / "run/prefill/rank/ranked.json", "not JSON")
    text = built(tmp_path)
    said = json.loads(text)
    assert said["ok"] is False and said["phases"] == {}
    for recommended in RECOMMENDED:
        assert recommended not in text, recommended
    github = GitHub()
    assert not publish.publish(github, 7, tmp_path, "success", "URL")
    assert len(github.comments) == 1 and "**Not completed.**" in github.bodies()
    for recommended in RECOMMENDED:
        assert recommended not in github.bodies(), recommended


@pytest.mark.parametrize("ok", [False, "false", 1, None])
def test_the_lists_of_a_file_that_does_not_say_it_finished_are_not_posted(tmp_path, ok):
    where = finished(tmp_path, "one", "decode")
    said = json.loads((where / reply.NAME).read_text())
    put(where / reply.NAME, said | {"ok": ok})
    github = GitHub()
    assert not publish.publish(github, 7, where, "success", "URL")
    assert len(github.comments) == 1 and "**Not completed.**" in github.bodies()
    for recommended in RECOMMENDED:
        assert recommended not in github.bodies(), recommended


# Comments that look like ours and are not: of a user, of another bot, and markers quoted inside a text.
OTHERS = (
    ("someone", publish.PHASE_MARKER.format("decode") + "\nmy own notes"),
    ("other-bot[bot]", publish.PHASE_MARKER.format("decode") + "\nwhat another bot wrote"),
    ("someone", "> " + publish.PHASE_MARKER.format("prefill") + "\nquoting"),
    (BOT, "See " + publish.PHASE_MARKER.format("prefill") + "\nquoted in the middle"),
)


def issue_with_others():
    github = GitHub()
    for login, body in OTHERS:
        github.comments.append({"id": len(github.comments), "user": {"login": login}, "body": body})
    return github


def finished(tmp_path, name, *phases):
    where = tmp_path / name
    put(where / "job.json", {"stage": "done", "ok": True, "why": ""})
    for phase in phases:
        put(where / "pack" / phase / "evidence/index.json", {})
        ranked(where, phase)
    put(where / reply.NAME, reply.build(where, environ={}))
    return where


def reports(github):
    """``{phase: body}`` of the phase reports this program wrote."""
    mine = github.comments[len(OTHERS) :]
    found = {publish.PHASE_COMMENT.match(c["body"]): c["body"] for c in mine}
    return {match[1]: body for match, body in found.items() if match}


def status(github):
    return next(c["body"] for c in github.comments[len(OTHERS) :] if c["body"].startswith(publish.MARKER))


def withdrawn(body):
    return publish.WITHDRAWN in body and "## report of" not in body


def untouched(github):
    assert [(c["user"]["login"], c["body"]) for c in github.comments[: len(OTHERS)]] == list(OTHERS)


def test_a_run_that_fails_after_one_that_finished_withdraws_its_reports(tmp_path):
    github = issue_with_others()
    publish.publish(github, 7, finished(tmp_path, "one", "decode", "prefill"), "success", "URL-1")
    assert not publish.publish(github, 7, tmp_path / "nothing", "failure", "URL-2")
    said = reports(github)
    assert set(said) == {"decode", "prefill"} and all(withdrawn(body) for body in said.values())
    assert all("Replaced by: URL-2" in body for body in said.values())
    assert "**Not completed.**" in status(github)
    # a later failure leaves them as they were withdrawn
    publish.publish(github, 7, tmp_path / "nothing", "failure", "URL-3")
    assert reports(github) == said
    untouched(github)


def test_a_run_of_one_phase_withdraws_the_report_of_the_other(tmp_path):
    github = issue_with_others()
    publish.publish(github, 7, finished(tmp_path, "one", "decode", "prefill"), "success", "URL-1")
    publish.publish(github, 7, finished(tmp_path, "two", "decode"), "success", "URL-2")
    said = reports(github)
    assert withdrawn(said["prefill"]) and "Replaced by: URL-2" in said["prefill"]
    assert "## report of decode" in said["decode"] and "Run: URL-2" in said["decode"]
    untouched(github)


def test_a_run_that_finishes_after_one_that_failed_writes_its_reports(tmp_path):
    github = issue_with_others()
    publish.publish(github, 7, finished(tmp_path, "one", "decode"), "success", "URL-1")
    publish.publish(github, 7, tmp_path / "nothing", "failure", "URL-2")
    count = len(github.comments)
    publish.publish(github, 7, finished(tmp_path, "three", "decode"), "success", "URL-3")
    assert len(github.comments) == count and "Not completed" not in status(github)
    assert (
        "## report of decode" in reports(github)["decode"]
        and publish.WITHDRAWN not in reports(github)["decode"]
    )
    untouched(github)


def test_two_runs_that_finish_rewrite_the_same_comments(tmp_path):
    github = issue_with_others()
    publish.publish(github, 7, finished(tmp_path, "one", "decode", "prefill"), "success", "URL-1")
    count = len(github.comments)
    publish.publish(github, 7, finished(tmp_path, "two", "decode", "prefill"), "success", "URL-2")
    assert len(github.comments) == count
    assert all("Run: URL-2" in body and publish.WITHDRAWN not in body for body in reports(github).values())
    untouched(github)
