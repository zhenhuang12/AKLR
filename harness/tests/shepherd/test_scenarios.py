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
    # A playbook may use more Workers than the one its row names.
    assert SCENARIOS and {row[3] for row in ROWS} <= set(WORKERS)
    for _, asks, not_this, _, playbook in ROWS:
        assert asks and not_this
        assert (ROOT / playbook).parent == SHEPHERD / "playbooks" and (ROOT / playbook).is_file()
    # YAML 1.1 reads the key `on` as True.
    assert EVENTS[True]["workflow_run"]["workflows"] == WORKERS


@pytest.mark.parametrize("name", WORKERS)
def test_a_worker_takes_the_common_inputs_and_uses_the_common_steps(name):
    worker = yaml.safe_load((SHEPHERD / f"workflows/{name}.yml").read_text())
    inputs = set(worker[True]["workflow_dispatch"]["inputs"])
    title = "#${{ inputs.issue || '0' }} (${{ inputs.request || format('run-{0}', github.run_id) }})"
    if "step" in inputs:
        title += "${{ inputs.step == 'true' && ' step' || '' }}"
        assert worker["jobs"]["plan"]["concurrency"] == {
            "group": "shepherd-plan-${{ inputs.request || github.run_id }}",
            "queue": "max",
        }
    assert worker["run-name"].endswith(title)
    assert COMMON_INPUTS <= inputs
    assert {"plan", "worker", "finish"} <= set(worker["jobs"])
    # runs/command.py finds the job by its key, which is its name on GitHub unless it has another.
    assert "name" not in worker["jobs"]["finish"]
    used = {step.get("uses") for job in worker["jobs"].values() for step in job.get("steps", [])}
    assert {f"./harness/automations/shepherd/actions/{action}" for action in ("plan", "finish")} <= used
    *_, files, script, results = [
        step for step in worker["jobs"]["worker"]["steps"] if step.get("with", {}).get("name") != "traces"
    ]
    assert files["with"] == {"name": "worker-files"}
    assert "common/progress/publisher.cjs" in script["with"]["script"]
    assert {"COMMAND", "GROUP", "MINUTES"} <= set(script["env"])
    assert results["if"] == "always()" and results["with"]["path"] == "results/"
    assert "!endsWith(github.actor, '[bot]')" in worker["jobs"].get("deliver", {}).get(
        "if", "!endsWith(github.actor, '[bot]')"
    )


@pytest.mark.parametrize("name", WORKERS)
def test_a_step_in_a_container_needs_neither_bash_nor_a_local_action(name):
    # GitHub runs it with sh there, unless the step names a shell. The runner's host has no checkout to find an action in.
    worker = yaml.safe_load((SHEPHERD / f"workflows/{name}.yml").read_text())
    for job in worker["jobs"].values():
        for step in job.get("steps", []) if "container" in job else []:
            assert step.get("run", "bash ").startswith("bash "), step
            assert not step.get("uses", "").startswith("./"), step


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
        ({"deliver": None}, True),
        ({"issue": None}, False),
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


def test_a_request_without_an_issue_may_leave_the_issue_out(tmp_path):
    inputs = {"request": "comment-7", "continues": "10", "targets": "[]"}
    output = tmp_path / "output.json"
    output.write_text(json.dumps({"items": [{"type": "dispatch_workflow", "inputs": inputs}]}))
    code, _ = bash(GUARD, tmp_path, GH_AW_AGENT_OUTPUT=str(output), **{**TRUSTED, "TRUSTED_ISSUE": ""})
    assert code == 0


@pytest.mark.parametrize(
    "dispatches, given, allowed",
    [
        ([], '[{"id": "a"}]', True),
        ([{"targets": '[{"id": "a"}]'}], '[{"id": "a"}]', True),
        ([{"targets": '[{"id": "a"}]'}], '[{"id": "b"}]', False),
        ([{}, {}], "", False),
        ([{"step": "true"}, {}], "", False),
        ([{"step": "true"}, {"step": "true"}], "", True),
        ([{"step": "true"}, {"step": "true", "issue": "43"}], "", False),
        (
            [{"step": "true", "targets": '[{"id": "a"}]'}, {"step": "true", "targets": '[{"id": "b"}]'}],
            '[{"id": "a"}, {"id": "b"}]',
            True,
        ),
        ([{"step": "true", "targets": '[{"id": "a"}]'}] * 2, '[{"id": "a"}]', False),
    ],
)
def test_only_steps_are_dispatched_together_and_they_share_the_given_targets(
    tmp_path, dispatches, given, allowed
):
    inputs = {"deliver": "false", "issue": "42", "request": "comment-7", "continues": "10", "targets": "[]"}
    items = [{"type": "dispatch_workflow", "inputs": {**inputs, **changes}} for changes in dispatches]
    output = tmp_path / "output.json"
    output.write_text(json.dumps({"items": items}))
    code, _ = bash(GUARD, tmp_path, GH_AW_AGENT_OUTPUT=str(output), **{**TRUSTED, "GIVEN_TARGETS": given})
    assert (code == 0) == allowed


@pytest.mark.parametrize("name", ["inference-campaign", "plugin-campaign"])
def test_code_that_an_agent_wrote_runs_without_secrets_and_with_a_token_that_only_reads(name):
    text = (SHEPHERD / f"workflows/{name}.yml").read_text()
    worker = yaml.safe_load(text)["jobs"]["worker"]
    assert worker["permissions"] == {"contents": "read"} and "environment" not in worker
    assert "secrets." not in text and "github.token" not in json.dumps(worker)


@pytest.mark.parametrize(
    "agent, worker, job, file",
    [
        ("diagnose-inference", "inference-campaign", "finish", "diagnosed/diagnosis/hotspots.json"),
        ("add-aklr-plugin", "plugin-campaign", "worker", "plugin/plugin.patch"),
    ],
)
def test_a_file_that_an_agent_uploads_is_downloaded_to_where_it_is_read(agent, worker, job, file):
    source = (SHEPHERD / f"workflows/{agent}.md").read_text()
    allowed = yaml.safe_load(source.split("---")[1])["safe-outputs"]["upload-artifact"]["allowed-paths"]
    steps = yaml.safe_load((SHEPHERD / f"workflows/{worker}.yml").read_text())["jobs"][job]["steps"]
    folder = allowed[0].removesuffix("/**")
    (download,) = (step["with"] for step in steps if step.get("with", {}).get("name") == folder)
    # The artifact keeps the path of the file in the agent's workspace.
    assert Path(download.get("path", "."), folder, Path(file).name) == Path(file)
