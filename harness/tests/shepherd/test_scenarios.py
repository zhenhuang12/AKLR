"""Every scenario of the routing table is connected the way .github/aw/instructions.md asks, and the small programs in
the workflows and actions do what they say."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SHEPHERD = ROOT / "harness/automations/shepherd"
sys.path.insert(0, str(SHEPHERD / "scripts"))

from common.runs.worker_run import worker_workflows

_, FRONTMATTER, BODY = (SHEPHERD / "workflows/shepherd.md").read_text().split("---\n", 2)
FRONTMATTER = yaml.safe_load(FRONTMATTER)
EVENTS = yaml.safe_load((SHEPHERD / "workflows/shepherd-events.yml").read_text())
ROWS = [
    [cell.strip().strip("`") for cell in line.strip("|").split("|")]
    for line in BODY.splitlines()
    if line.startswith("| `")
]
SCENARIOS = [row[0] for row in ROWS]
WORKERS = FRONTMATTER["safe-outputs"]["dispatch-workflow"]["workflows"]
COMMON_INPUTS = {"issue", "targets", "deliver", "request", "reason", "continues", "aw_context"}


def test_every_scenario_has_a_row_a_playbook_and_a_worker_that_wakes_shepherd():
    assert SCENARIOS and [row[3] for row in ROWS] == WORKERS
    for _, asks, not_this, _, playbook in ROWS:
        assert asks and not_this
        assert (ROOT / playbook).parent == SHEPHERD / "playbooks" and (ROOT / playbook).is_file()
    # YAML 1.1 reads the key `on` as True.
    assert EVENTS[True]["workflow_run"]["workflows"] == WORKERS


@pytest.mark.parametrize("name", WORKERS)
def test_a_worker_takes_the_common_inputs_and_uses_the_common_steps(name):
    worker = yaml.safe_load((SHEPHERD / f"workflows/{name}.yml").read_text())
    assert worker["run-name"].endswith(
        "#${{ inputs.issue || '0' }} (${{ inputs.request || format('run-{0}', github.run_id) }})"
    )
    assert COMMON_INPUTS <= set(worker[True]["workflow_dispatch"]["inputs"])
    assert {"plan", "worker", "finish"} <= set(worker["jobs"])
    # runs/command.py finds the job by its key, which is its name on GitHub unless it has another.
    assert "name" not in worker["jobs"]["finish"]
    used = {step.get("uses") for job in worker["jobs"].values() for step in job["steps"]}
    assert {
        f"./harness/automations/shepherd/actions/{action}" for action in ("plan", "run", "finish")
    } <= used
    assert "!endsWith(github.actor, '[bot]')" in worker["jobs"].get("deliver", {}).get(
        "if", "!endsWith(github.actor, '[bot]')"
    )


def test_the_common_code_names_no_scenario():
    common = [
        path
        for directory in ("scripts/common", "actions")
        for path in (SHEPHERD / directory).rglob("*")
        if path.suffix in {".py", ".cjs", ".yml"}
    ]
    assert common
    for path in common:
        for name in SCENARIOS:
            assert name not in path.read_text().lower(), f"{path} names the scenario {name}"


def bash(script, directory, answers=None, **environment):
    """Run a step's script with a `gh` that records its calls and answers `gh <command>` from `answers`."""
    fake = directory / "bin/gh"
    fake.parent.mkdir(exist_ok=True)
    cases = "".join(
        f"  {shlex.quote(command)}*) printf '%b' {shlex.quote(answer)} ;;\n"
        for command, answer in (answers or {}).items()
    )
    fake.write_text(
        f'#!/bin/bash\necho "$*" >> {directory}/calls\ncase "$*" in\n{cases}'
        f"  'workflow run'*) cat > {directory}/dispatched ;;\nesac\n"
    )
    fake.chmod(0o755)
    environment = {**os.environ, "PATH": f"{fake.parent}:{os.environ['PATH']}", **environment}
    done = subprocess.run(["bash", "-eo", "pipefail", "-c", script], cwd=directory, env=environment)
    calls = (directory / "calls").read_text().splitlines() if (directory / "calls").exists() else []
    return done.returncode, calls


def test_the_shared_code_knows_every_worker():
    assert worker_workflows() == [f"{name}.yml" for name in WORKERS]


@pytest.mark.parametrize("title, issue", [("Example #42 (comment-7)", "42"), ("Example #0 (run-7)", None)])
def test_a_changed_run_redraws_the_dashboard_of_its_thread(tmp_path, title, issue):
    script = EVENTS["jobs"]["dashboard"]["steps"][0]["run"]
    code, calls = bash(script, tmp_path, TITLE=title, GITHUB_REPOSITORY="o/r")
    assert code == 0
    assert calls == (
        [f"workflow run shepherd-dashboard.yml --repo o/r --ref main -f issue={issue}"] if issue else []
    )


REQUEST = EVENTS["jobs"]["request"]["steps"][0]["run"]


@pytest.mark.parametrize(
    "event, scenario, request_id, item_type",
    [
        ({"issue": {"number": 42}, "label": {"name": "shepherd:kernel"}}, "kernel", "run-10", "issue"),
        (
            {"issue": {"number": 42, "pull_request": {}}, "comment": {"id": 7}},
            "",
            "comment-7",
            "pull_request",
        ),
    ],
)
def test_a_request_is_handed_to_shepherd_with_the_person_who_asked(
    tmp_path, event, scenario, request_id, item_type
):
    path = tmp_path / "event.json"
    path.write_text(json.dumps({**event, "sender": {"login": "ann"}}))
    code, calls = bash(
        REQUEST, tmp_path, GITHUB_EVENT_PATH=str(path), GITHUB_RUN_ID="10", GITHUB_REPOSITORY="o/r"
    )
    assert code == 0 and "--ref main" in calls[0]
    sent = json.loads((tmp_path / "dispatched").read_text())
    context = json.loads(sent.pop("aw_context"))
    assert sent == {"issue": "42", "scenario": scenario, "request": request_id}
    assert context["actor"] == "ann" and context["command_name"] == "shepherd"
    assert context["item_type"] == item_type and context["item_number"] == "42"


PLAN = yaml.safe_load((SHEPHERD / "actions/plan/action.yml").read_text())["runs"]["steps"]


@pytest.mark.parametrize("continues, refused", [("", False), ("10", True)])
def test_planning_keeps_the_inputs_and_marks_a_refused_request(tmp_path, continues, refused):
    environment = {
        "INPUTS": json.dumps({"targets": "[]"}),
        "GITHUB_WORKFLOW": "example",
        "GITHUB_REPOSITORY": "o/r",
        "GITHUB_RUN_ID": "20",
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary"),
        "PYTHONPATH": str(SHEPHERD / "scripts"),
        "ISSUE": "",
        "REQUEST": "comment-7",
        "CONTINUES": continues,
    }
    script = "\n".join(step["run"] for step in PLAN[:2])
    code, _ = bash(script, tmp_path, {"api": '[{"workflow_runs": []}]'}, **environment)
    assert code == 0
    assert json.loads((tmp_path / "plan.json").read_text()) == {"targets": "[]", "workflow": "example"}
    assert (tmp_path / "refused.txt").exists() == refused
    assert ((tmp_path / "output").exists() and "refused=true" in (tmp_path / "output").read_text()) == refused


GUARD = FRONTMATTER["safe-outputs"]["steps"][0]["run"]
TRUSTED = {
    "TRUSTED_ISSUE": "42",
    "TRUSTED_REQUEST": "comment-7",
    "GIVEN_TARGETS": "",
    "RESUME_RUN": "10",
}


@pytest.mark.parametrize(
    "changes, allowed",
    [
        ({}, True),
        ({"continues": ""}, False),
        ({"deliver": "true"}, False),
        ({"issue": "43"}, False),
        ({"request": "comment-8"}, False),
        ({"targets": "{}"}, False),
    ],
)
def test_shepherd_may_dispatch_only_for_the_trusted_request(tmp_path, changes, allowed):
    inputs = {
        "deliver": "false",
        "issue": "42",
        "request": "comment-7",
        "continues": "10",
        "targets": "[]",
    }
    output = tmp_path / "output.json"
    output.write_text(json.dumps({"items": [{"type": "dispatch_workflow", "inputs": {**inputs, **changes}}]}))
    code, _ = bash(GUARD, tmp_path, GH_AW_AGENT_OUTPUT=str(output), **TRUSTED)
    assert (code == 0) == allowed
