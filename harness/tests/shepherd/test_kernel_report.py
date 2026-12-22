import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/kernel_report.py"
RUN_ID = "1234"
REQUEST = "comment-77"
HEAD = "a" * 40


def target(target_id, ranks=1, outcome="success", group=0, devices=None):
    devices = list(range(ranks)) if devices is None else devices
    return {"id": target_id, "ranks": ranks, "outcome": outcome, "group": group, "devices": devices}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def write_plan(artifacts, targets, issue="7", deliver=False, attempt=1, head=HEAD):
    plan = {
        "request": REQUEST,
        "planned_by": "1200",
        "issue": issue,
        "targets": targets,
        "deliver": deliver,
        "head": head,
    }
    write_json(artifacts / f"plan-{RUN_ID}-{attempt}/plan.json", plan)


def write_result(artifacts, uploaded_attempt, planned, outcome="success", **changes):
    result = {
        "id": planned["id"],
        "ranks": planned["ranks"],
        "outcome": outcome,
        "request": REQUEST,
        "run_id": RUN_ID,
        "attempt": uploaded_attempt,
        "devices": planned["devices"],
        **changes,
    }
    write_json(
        artifacts / f"kernel-{RUN_ID}-{uploaded_attempt}-{planned['group']}/{planned['id']}.json", result
    )


def summarize(tmp_path, attempt=1):
    summary, outputs = tmp_path / "summary.md", tmp_path / "outputs"
    env = {
        "GITHUB_RUN_ID": RUN_ID,
        "GITHUB_RUN_ATTEMPT": str(attempt),
        "GITHUB_SHA": HEAD,
        "GITHUB_STEP_SUMMARY": str(summary),
        "GITHUB_OUTPUT": str(outputs),
    }
    done = subprocess.run(
        [sys.executable, str(SCRIPT), "summary", "--artifacts", "artifacts", "--report", "report.md"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    report = (tmp_path / "report.md").read_text()
    assert summary.read_text() == report
    values = dict(line.split("=", 1) for line in outputs.read_text().splitlines())
    return done, report, values


def test_all_successful_authorized_plan_is_delivered(tmp_path):
    artifacts = tmp_path / "artifacts"
    gemm, norm = target("gemm-a", ranks=2), target("norm-b", devices=[2])
    write_plan(artifacts, [gemm, norm], deliver=True)
    write_result(artifacts, 1, gemm)
    write_result(artifacts, 1, norm)

    done, report, outputs = summarize(tmp_path)

    assert done.returncode == 0, done.stderr
    assert outputs == {"issue": "7", "deliver": "true", "complete": "true", "status": "success"}
    assert report == (
        "# Kernel campaign report (simulation)\n"
        "\n"
        "Simulation only: a test worker stood in for each kernel job on a real GPU runner. "
        "No kernel was validated.\n"
        "\n"
        "- Request: comment-77\n"
        "- Planned by run: 1200\n"
        f"- Head: `{HEAD}`\n"
        f"- Run: {RUN_ID}, attempt 1\n"
        "- Issue: #7\n"
        "- Status: success\n"
        "- Complete: true\n"
        "- Deliver: true\n"
        "\n"
        "| Target | Ranks | Outcome | Attempt | Group | Devices | Next step |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n"
        "| gemm-a | 2 | success | 1 | 0 | 0,1 | done |\n"
        "| norm-b | 1 | success | 1 | 0 | 2 | done |\n"
        "\n"
        "## Rerun\n"
        "\n"
        "Each target shows its result from the latest attempt that uploaded one.\n"
        "\n"
        f"- Resume unfinished groups: `gh run rerun {RUN_ID} --failed`\n"
        "- Start a new run of the same plan: `gh workflow run kernel-campaign.yml -f issue=7 "
        """-f targets='[{"id":"gemm-a","ranks":2,"outcome":"success"},"""
        """{"id":"norm-b","ranks":1,"outcome":"success"}]' -f deliver=true`\n"""
    )


def test_rerun_of_some_groups_keeps_earlier_finished_results(tmp_path):
    artifacts = tmp_path / "artifacts"
    resumed = target("gemm-a", outcome="interrupted", group=0)
    stopped = target("norm-b", outcome="stopped", group=0, devices=[1])
    finished = target("moe-c", ranks=8, group=1)
    write_plan(artifacts, [resumed, stopped, finished], deliver=True)
    write_result(artifacts, 1, resumed, outcome="interrupted")
    write_result(artifacts, 1, stopped, outcome="stopped")
    write_result(artifacts, 1, finished)
    write_result(artifacts, 2, resumed)

    done, report, outputs = summarize(tmp_path, attempt=2)

    assert done.returncode == 0, done.stderr
    assert outputs == {"issue": "7", "deliver": "false", "complete": "true", "status": "stopped"}
    assert "| gemm-a | 1 | success | 2 | 0 | 0 | done |\n" in report
    assert "| norm-b | 1 | stopped | 1 | 0 | 1 | stopped on purpose, not retried |\n" in report
    assert "| moe-c | 8 | success | 1 | 1 | 0,1,2,3,4,5,6,7 | done |\n" in report


def test_unfinished_targets_are_reported_with_how_to_resume(tmp_path):
    artifacts = tmp_path / "artifacts"
    failed, interrupted = (
        target("gemm-a", outcome="failure"),
        target("norm-b", outcome="interrupted", devices=[1]),
    )
    lost = target("moe-c", group=1)
    write_plan(artifacts, [failed, interrupted, lost], issue="", deliver=True)
    write_result(artifacts, 1, failed, outcome="failure")
    write_result(artifacts, 1, interrupted, outcome="interrupted")

    done, report, outputs = summarize(tmp_path)

    assert done.returncode == 0, done.stderr
    assert outputs == {"issue": "", "deliver": "false", "complete": "false", "status": "failure"}
    assert "- Issue: none\n" in report
    assert "| gemm-a | 1 | failure | 1 | 0 | 0 | failed, rerun with the command below |\n" in report
    assert "| norm-b | 1 | interrupted | 1 | 0 | 1 | interrupted, rerun with the command below |\n" in report
    assert (
        "| moe-c | 1 | missing | - | 1 | 0 | no result uploaded, rerun with the command below |\n" in report
    )


GEMM = target("gemm-a", ranks=2, group=0, devices=[0, 1])
NORM = target("norm-b", group=1, devices=[0])


def test_a_plan_downloaded_alone_reports_every_target_missing(tmp_path):
    write_plan(tmp_path / "artifacts", [GEMM], deliver=True)
    root = tmp_path / "artifacts"
    plan = root / f"plan-{RUN_ID}-1"
    (plan / "plan.json").rename(root / "plan.json")
    plan.rmdir()

    done, report, outputs = summarize(tmp_path)

    assert done.returncode == 0
    assert outputs["status"] == "missing"
    assert outputs["deliver"] == "false"
    assert "| gemm-a | 2 | missing |" in report


def change_plan(artifacts, **changes):
    path = artifacts / f"plan-{RUN_ID}-1/plan.json"
    write_json(path, {**json.loads(path.read_text()), **changes})


def change_target(artifacts, **changes):
    change_plan(artifacts, targets=[{**GEMM, **changes}, NORM])


def move(artifacts, source, destination):
    (artifacts / destination).parent.mkdir(parents=True, exist_ok=True)
    (artifacts / source).rename(artifacts / destination)


REJECTED = {
    "plan missing": lambda artifacts: move(artifacts, f"plan-{RUN_ID}-1", "elsewhere/plan"),
    "plan from another run": lambda artifacts: move(artifacts, f"plan-{RUN_ID}-1", "plan-999-1"),
    "result from another run": lambda artifacts: move(artifacts, f"kernel-{RUN_ID}-1-1", "kernel-999-1-1"),
    "unknown artifact": lambda artifacts: (artifacts / "notes").mkdir(),
    "artifact from a later attempt": lambda artifacts: move(
        artifacts, f"kernel-{RUN_ID}-1-1", f"kernel-{RUN_ID}-3-1"
    ),
    "result replayed into a later attempt": lambda artifacts: move(
        artifacts, f"kernel-{RUN_ID}-1-1", f"kernel-{RUN_ID}-2-1"
    ),
    "result in another group": lambda artifacts: move(
        artifacts, f"kernel-{RUN_ID}-1-1/norm-b.json", f"kernel-{RUN_ID}-1-0/norm-b.json"
    ),
    "result for an unplanned target": lambda artifacts: write_result(artifacts, 1, target("extra", group=1)),
    "result from another run id": lambda artifacts: write_result(artifacts, 1, NORM, run_id="999"),
    "result for another request": lambda artifacts: write_result(artifacts, 1, NORM, request="comment-78"),
    "plan without a valid request": lambda artifacts: change_plan(artifacts, request="77"),
    "plan from an unidentified run": lambda artifacts: change_plan(artifacts, planned_by="main"),
    "run id as a number": lambda artifacts: write_result(artifacts, 1, NORM, run_id=int(RUN_ID)),
    "attempt as a string": lambda artifacts: write_result(artifacts, 1, NORM, attempt="1"),
    "result on other devices": lambda artifacts: write_result(artifacts, 1, NORM, devices=[1]),
    "result with other ranks": lambda artifacts: write_result(artifacts, 1, NORM, ranks=2),
    "result named after another target": lambda artifacts: write_result(artifacts, 1, NORM, id="gemm-a"),
    "unknown outcome": lambda artifacts: write_result(artifacts, 1, NORM, outcome="passed"),
    "extra result field": lambda artifacts: write_result(artifacts, 1, NORM, note="trust me"),
    "result that is not JSON": lambda artifacts: (artifacts / f"kernel-{RUN_ID}-1-1/norm-b.json").write_text(
        "{"
    ),
    "plan for another commit": lambda artifacts: change_plan(artifacts, head="b" * 40),
    "plans that differ": lambda artifacts: write_plan(artifacts, [GEMM, NORM], deliver=False, attempt=2),
    "unsafe issue": lambda artifacts: change_plan(artifacts, issue="7\nstatus=success"),
    "deliver as a string": lambda artifacts: change_plan(artifacts, deliver="true"),
    "no targets": lambda artifacts: change_plan(artifacts, targets=[]),
    "65 targets": lambda artifacts: change_plan(
        artifacts, targets=[target(f"t{index}", group=index) for index in range(65)]
    ),
    "repeated target": lambda artifacts: change_plan(artifacts, targets=[GEMM, GEMM]),
    "unsafe target id": lambda artifacts: change_target(artifacts, id="../gemm"),
    "nine ranks": lambda artifacts: change_target(artifacts, ranks=9, devices=list(range(9))),
    "ranks as a string": lambda artifacts: change_target(artifacts, ranks="2"),
    "devices other than ranks": lambda artifacts: change_target(artifacts, devices=[0]),
    "device beyond the node": lambda artifacts: change_target(artifacts, devices=[7, 8]),
    "devices shared in a group": lambda artifacts: change_target(artifacts, group=1),
    "negative group": lambda artifacts: change_target(artifacts, group=-1),
    "planned outcome unknown": lambda artifacts: change_target(artifacts, outcome="passed"),
    "extra plan field": lambda artifacts: change_plan(artifacts, groups=2),
}


@pytest.mark.parametrize("forge", REJECTED.values(), ids=REJECTED.keys())
def test_evidence_that_does_not_belong_to_this_attempt_is_rejected(tmp_path, forge):
    artifacts = tmp_path / "artifacts"
    write_plan(artifacts, [GEMM, NORM], deliver=True)
    write_result(artifacts, 1, GEMM)
    write_result(artifacts, 1, NORM)
    forge(artifacts)

    done, report, outputs = summarize(tmp_path, attempt=2)

    assert done.returncode == 1
    assert outputs == {"issue": "", "deliver": "false", "complete": "false", "status": "rejected"}
    assert report.startswith("# Kernel campaign report (simulation)\n\nRejected: ")


def test_valid_evidence_for_the_rejection_cases_is_accepted(tmp_path):
    artifacts = tmp_path / "artifacts"
    write_plan(artifacts, [GEMM, NORM], deliver=True)
    write_result(artifacts, 1, GEMM)
    write_result(artifacts, 1, NORM)

    done, _, outputs = summarize(tmp_path, attempt=2)

    assert done.returncode == 0, done.stderr
    assert outputs["status"] == "success"
