import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

REPOSITORY = Path(__file__).resolve().parents[3]
SHEPHERD = REPOSITORY / "harness/automations/shepherd"
SOURCES = sorted((SHEPHERD / "workflows").glob("*.md"))
LOCKS = REPOSITORY / ".github/workflows"
FOREMAN, PLAYBOOK, DOCTOR = "foreman", "optimize-and-deliver-kernels", "diagnose-stops"
APP = "aklr-shepherd[bot]"
RESULTS = "Fetch what the workloads returned"
READ_TOOLS = [
    "workload_get",
    "workload_list",
    "workload_logs",
    "workload_events",
    "workload_pod_logs",
    "workspace_get",
    "flavor_avail",
]


def source(name):
    front, prompt = (SHEPHERD / f"workflows/{name}.md").read_text().removeprefix("---\n").split("\n---\n", 1)
    front = yaml.safe_load(front)
    for path in front.get("imports", []):
        text = (SHEPHERD / "workflows" / path).read_text()
        shared = text.removeprefix("---\n").split("\n---", 1)[0] if text.startswith("---\n") else ""
        for key, value in (yaml.safe_load(shared) or {}).items():
            front[key] = (
                {**value, **front[key]} if isinstance(front.get(key), dict) else front.get(key, value)
            )
    return front, prompt


def compiled(name):
    return yaml.safe_load((LOCKS / f"{name}.lock.yml").read_text())


def test_every_source_has_its_lock_and_nothing_else_is_beside_either():
    assert [path.stem for path in SOURCES] == sorted([FOREMAN, PLAYBOOK, DOCTOR])
    assert not list(LOCKS.glob("*.md")) and not list((SHEPHERD / "workflows").glob("*.lock.yml"))
    assert sorted(path.name for path in LOCKS.glob("*.lock.yml")) == [
        f"{path.stem}.lock.yml" for path in SOURCES
    ]
    assert not list(LOCKS.glob("shepherd*"))
    assert not (SHEPHERD.parent / ".github").exists()


def test_every_document_a_prompt_or_a_page_names_exists():
    pages = [*SOURCES, *SHEPHERD.glob("*.md"), SHEPHERD / "optimize-and-deliver-kernels/campaign/campaign.md"]
    named = {
        name
        for page in pages
        for name in re.findall(r"harness/automations/shepherd/([A-Z]+\.md)", page.read_text())
    } | {
        name for page in SHEPHERD.glob("*.md") for name in re.findall(r"\]\(([A-Z]+\.md)\)", page.read_text())
    }
    assert named and all((SHEPHERD / name).exists() for name in named)
    assert sorted(page.name for page in SHEPHERD.glob("*.md")) == ["README.md", "RESOURCES.md"]


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_a_lock_needs_no_source_in_dot_github(path):
    front, _ = source(path.stem)
    assert front[True]["stale-check"] is False and front["inlined-imports"] is True
    assert front["name"] == path.stem
    assert ".github/workflows/" + path.name not in (LOCKS / f"{path.stem}.lock.yml").read_text()


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_the_model_gateway_is_declared_to_gh_aws_api_proxy(path):
    front, _ = source(path.stem)
    assert front["engine"]["env"] == {
        "ANTHROPIC_API_KEY": "${{ secrets.SHEPHERD_LLM_API_KEY }}",
        "ANTHROPIC_BASE_URL": "https://llm-api.amd.com/Anthropic",
    }
    assert front["sandbox"]["agent"]["targets"] == {"anthropic": {"auth-header": "Ocp-Apim-Subscription-Key"}}
    jobs = compiled(path.stem)["jobs"]
    for name in ("agent", "detection"):
        runs = "\n".join(step.get("run", "") for step in jobs[name]["steps"])
        assert "--anthropic-api-base-path /Anthropic" in runs
        assert (
            r"\"anthropic\":{\"host\":\"llm-api.amd.com\",\"authHeader\":\"Ocp-Apim-Subscription-Key\"}"
            in runs
        )
        assert "SHEPHERD_LLM_BASE_URL" not in json.dumps(jobs[name])


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_a_step_written_by_hand_uses_an_action_at_the_version_gh_aw_does(path):
    lock = (LOCKS / f"{path.stem}.lock.yml").read_text()
    pins = {}
    for action, sha in re.findall(r"uses: (\S+)@([0-9a-f]{40})", lock):
        pins.setdefault(action, set()).add(sha)
    assert pins and not {action: shas for action, shas in pins.items() if len(shas) > 1}
    for written in (path, *(SHEPHERD / "workflows/shared").glob("*.md")):
        assert not re.findall(r"uses: \S+@[0-9a-f]{40}", written.read_text())


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_no_job_on_the_shepherds_runner_runs_what_an_agent_left_in_its_checkout(path):
    for name, job in compiled(path.stem)["jobs"].items():
        checkouts = [
            index for index, step in enumerate(job["steps"]) if "actions/checkout" in step.get("uses", "")
        ]
        if job["runs-on"] == "aklr-shepherd" and checkouts:
            names = [step.get("name") for step in job["steps"]]
            assert names.index("Start from an empty workspace") < min(checkouts), name


def test_the_shepherds_own_code_is_the_workload_and_the_campaign():
    code = sorted(
        str(path.relative_to(SHEPHERD))
        for path in SHEPHERD.rglob("*")
        if path.is_file() and path.suffix in (".py", ".sh") and "__pycache__" not in path.parts
    )
    assert code == [
        "compile_workflows.sh",
        "optimize-and-deliver-kernels/campaign/bootstrap.sh",
        "optimize-and-deliver-kernels/campaign/campaign_io.py",
        "optimize-and-deliver-kernels/campaign/entrypoint.sh",
        "optimize-and-deliver-kernels/campaign/retry.sh",
        "optimize-and-deliver-kernels/campaign/run_campaigns.sh",
        "optimize-and-deliver-kernels/workload.py",
    ]
    assert not (SHEPHERD / "scripts").exists()


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_the_agent_writes_nothing_itself_and_holds_no_key_of_safe(path):
    jobs = compiled(path.stem)["jobs"]
    assert set(jobs["agent"]["permissions"].values()) == {"read"}
    for step in jobs["agent"]["steps"]:
        if step.get("name") == RESULTS:
            assert path.stem == PLAYBOOK
            assert step["env"]["SHEPHERD_SAFE_API_KEY"] == "${{ secrets.SHEPHERD_SAFE_API_KEY }}"
            assert "SHEPHERD_SAFE_API_KEY" not in step["run"] and "workload.py results" in step["run"]
        elif "SHEPHERD_SAFE_API_KEY" in json.dumps(step) and step.get("name") not in (
            "Start MCP Gateway",
            "Redact secrets in logs",
        ):
            assert "--exclude-env SHEPHERD_SAFE_API_KEY" in step["run"], step.get("name")
    front, _ = source(path.stem)
    assert "SPUR" not in json.dumps(front) and "SHEPHERD_ALLOWED_USERS" not in json.dumps(front)
    assert "scripts/" not in (LOCKS / f"{path.stem}.lock.yml").read_text()
    lock = (LOCKS / f"{path.stem}.lock.yml").read_text()
    assert "DEPLOY_KEY" not in lock and "GIT_SSH_COMMAND" not in lock and "shepherd-push" not in lock


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_a_locks_workflow_dispatch_holds_its_inputs_only(path):
    dispatch = compiled(path.stem)[True]["workflow_dispatch"]
    assert dispatch is None or set(dispatch) <= {"inputs"}, dispatch


@pytest.mark.parametrize("name", [PLAYBOOK, DOCTOR])
def test_safes_mcp_server_has_its_read_tools_only(name):
    front, _ = source(name)
    assert front["mcp-servers"]["safe"]["allowed"] == READ_TOOLS
    lock = (LOCKS / f"{name}.lock.yml").read_text()
    (tools,) = re.findall(r'"safe": \{.*?"tools": \[(.*?)\]', lock, re.S)
    assert json.loads(f"[{tools}]") == READ_TOOLS
    assert not re.search(r"workload_(create|stop|delete|update|resume|batch)", lock)
    assert "shared/safe-mcp.md" in front["imports"]
    assert "mcp-servers" not in source(FOREMAN)[0]


def test_the_output_style_is_one_shared_fragment_and_every_commenting_agent_has_its_own_format():
    text = (SHEPHERD / "workflows/shared/output-style.md").read_text()
    assert text.startswith("## Output style\n") and "## Output format" in text
    assert not (SHEPHERD / "workflows/shared/comments-style.md").exists()
    commenting = [path.stem for path in SOURCES if "add-comment" in source(path.stem)[0]["safe-outputs"]]
    assert set(commenting) == {FOREMAN, PLAYBOOK, DOCTOR}
    for name in commenting:
        front, prompt = source(name)
        assert front["imports"][:2] == ["shared/shepherd.md", "shared/output-style.md"]
        assert front["safe-outputs"]["add-comment"]["footer"] is False
        assert prompt.count("\n## Output format\n") == 1
        assert prompt.index("\n## Output format\n") < prompt.index("\n## Never\n")
        assert "Comment style" not in prompt
        assert "## Output style" in json.dumps(compiled(name))
    readme = (SHEPHERD / "README.md").read_text()
    assert "comments-style" not in readme and "## Output style" not in readme


def test_a_playbook_is_a_flat_workflow_other_than_the_foreman_and_declares_itself_as_a_skill_does():
    for name in (FOREMAN, PLAYBOOK, DOCTOR):
        assert source(name)[0]["name"] == name
    for name in (PLAYBOOK, DOCTOR):
        description = source(name)[0]["description"]
        assert "Use when" in description
        assert not description.startswith(("A ", "The ")), "says what it does, in the third person"


def test_the_foreman_is_the_members_entry_and_starts_a_playbook_through_gh_aw():
    front, prompt = source(FOREMAN)
    assert front[True]["label_command"] == {"name": "shepherd", "events": ["issues"]}
    assert "roles" not in front[True] and "bots" not in front[True]
    assert front[True]["workflow_dispatch"] is None
    outputs = front["safe-outputs"]
    assert outputs["dispatch-workflow"] == {"workflows": [PLAYBOOK, DOCTOR], "max": 1}
    assert outputs["create-pull-request"]["draft"] is True
    assert outputs["add-comment"]["target"] == "*" and outputs["replace-label"]["target"] == "*"
    assert {"from": "shepherd:queued", "to": "shepherd:running"} in outputs["replace-label"][
        "allowed-transitions"
    ]
    assert set(outputs) - {"report-failure-as-issue", "github-app", "threat-detection"} == {
        "add-comment",
        "replace-label",
        "dispatch-workflow",
        "create-pull-request",
    }
    lock = compiled(FOREMAN)
    assert lock[True]["issues"] == {"types": ["labeled"]}
    assert set(lock[True]["workflow_dispatch"]["inputs"]) == {"aw_context", "item_number"}
    assert "inputs.item_number" in lock["concurrency"]["group"]
    assert "GH_AW_REQUIRED_ROLES: admin,maintainer,write" in yaml.safe_dump(lock["jobs"]["pre_activation"])
    assert "dispatch_workflow" in prompt and "replace_label" in prompt
    assert "never `shepherd:running`" in prompt and "unless the issue has it already" in prompt


def test_the_only_comments_on_a_request_are_the_ones_the_shepherds_app_writes():
    front, _ = source(FOREMAN)
    assert front[True]["status-comment"] is False
    for path in SOURCES:
        assert "Add comment with workflow run link" not in (LOCKS / f"{path.stem}.lock.yml").read_text()


def test_the_playbook_runs_on_a_timer_while_a_request_runs_and_starts_workloads_through_a_script():
    front, prompt = source(PLAYBOOK)
    on = front[True]
    assert on["schedule"] and set(on["workflow_dispatch"]["inputs"]) == {"issue"}
    assert on["skip-if-no-match"] == 'label:"shepherd:running"' and on["bots"] == [APP]
    assert on["permissions"] == {"issues": "read"}
    assert compiled(PLAYBOOK)["jobs"]["pre_activation"]["permissions"] == {"issues": "read"}
    outputs = front["safe-outputs"]
    assert outputs["create-pull-request"]["draft"] is True
    assert outputs["create-pull-request"]["allowed-files"] == [
        "aklr/plugins/aiter/provider/**",
        "harness/skills/kernel-optimization-book/**",
    ]
    assert outputs["create-pull-request"]["preserve-branch-name"] is True
    assert outputs["create-pull-request"]["labels"] == ["shepherd-pr"]
    push = outputs["push-to-pull-request-branch"]
    assert push["target"] == "*" and push["required-labels"] == ["shepherd-pr"]
    assert push["fallback-as-pull-request"] is False
    assert push["allowed-files"] == outputs["create-pull-request"]["allowed-files"]
    assert outputs["add-labels"]["allowed"] == ["ci:gpu"]
    assert front["checkout"]["fetch"] == ["shepherd/*"]
    assert "agentic-workflows" in front["tools"]
    assert all(t["from"] == "shepherd:running" for t in outputs["replace-label"]["allowed-transitions"])
    assert sorted(outputs["jobs"]) == ["start-workload", "stop-workload"]
    assert set(outputs["jobs"]["start-workload"]["inputs"]) == {"issue", "workspace", "campaigns"}
    assert set(outputs["jobs"]["stop-workload"]["inputs"]) == {"issue"}
    jobs = compiled(PLAYBOOK)["jobs"]
    runs = {
        name: "\n".join(s.get("run", "") for s in jobs[name]["steps"])
        for name in ("start_workload", "stop_workload")
    }
    assert 'python3 -I "$WORKLOAD" start ' in runs["start_workload"]
    assert 'python3 -I "$WORKLOAD" stop ' in runs["stop_workload"]
    for name in ("start_workload", "stop_workload"):
        assert jobs[name]["permissions"] == {"contents": "read"} and jobs[name]["runs-on"] == "aklr-shepherd"
        checkout = next(s for s in jobs[name]["steps"] if "actions/checkout" in s.get("uses", ""))
        assert checkout["with"]["ref"] == "main"
        assert "while IFS= read -r" in runs[name] and "^[1-9][0-9]{0,9}$" in runs[name]
    steps = [step.get("name") for step in jobs["agent"]["steps"]]
    assert steps.index(RESULTS) < steps.index("Execute Claude Code CLI")
    assert "/tmp/gh-aw/agent/shepherd-results" in prompt and "shepherd/<issue>-<workload>" not in prompt
    assert "shepherd/<issue>-<slug>" in prompt and "push_to_pull_request_branch" in prompt
    assert "agentic-workflows" in prompt and "once per workspace" in prompt
    assert "start_workload" in prompt and "stop_workload" in prompt


def test_the_doctor_runs_when_a_shepherd_run_fails_and_reads_its_logs_with_gh_aws_tool():
    front, prompt = source(DOCTOR)
    run = front[True]["workflow_run"]
    assert run == {"workflows": [FOREMAN, PLAYBOOK], "types": ["completed"], "branches": ["main"]}
    assert "conclusion == 'failure'" in front["if"]
    assert "agentic-workflows" in front["tools"] and front["permissions"]["actions"] == "read"
    allowed = front["safe-outputs"]["create-pull-request"]["allowed-files"]
    assert allowed == ["harness/automations/shepherd/**", "harness/tests/shepherd/**"]
    assert front["safe-outputs"]["create-pull-request"]["draft"] is True
    assert "replace-label" not in front["safe-outputs"] and "jobs" not in front["safe-outputs"]
    assert "agenticworkflows" in (LOCKS / f"{DOCTOR}.lock.yml").read_text()


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_every_request_has_one_file_in_the_shared_repo_memory_and_detection_runs_on_the_shepherds_runner(
    path,
):
    front, _ = source(path.stem)
    assert front["tools"]["repo-memory"]["branch-name"] == "memory/shepherd"
    assert front["tools"]["repo-memory"]["max-patch-size"] >= 65536
    jobs = compiled(path.stem)["jobs"]
    assert "push_repo_memory" in jobs and jobs["detection"]["runs-on"] == "aklr-shepherd"
    assert "/tmp/gh-aw/repo-memory/default/<issue>.md" in json.dumps(compiled(path.stem))


@pytest.mark.skipif(
    not shutil.which("gh") or subprocess.run(["gh", "aw", "version"], capture_output=True).returncode != 0,
    reason="gh-aw is not installed",
)
def test_the_locks_are_what_the_sources_compile_to():
    check = subprocess.run([SHEPHERD / "compile_workflows.sh", "--check"], capture_output=True, text=True)
    assert check.returncode == 0, check.stderr[-2000:]


def test_a_job_names_only_steps_and_jobs_it_has():
    for name in (FOREMAN, PLAYBOOK, DOCTOR):
        for job_name, job in compiled(name)["jobs"].items():
            text = json.dumps(job)
            steps = {step["id"] for step in job.get("steps", []) if step.get("id")}
            needs = job.get("needs") or []
            needs = {needs} if isinstance(needs, str) else set(needs)
            where = f"{name}: {job_name}"
            assert set(re.findall(r"steps\.([A-Za-z0-9_-]+)\.", text)) <= steps, where
            assert set(re.findall(r"needs\.([A-Za-z0-9_-]+)\.", text)) <= needs, where
