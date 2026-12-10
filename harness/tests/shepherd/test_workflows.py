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
CAMPAIGN = "shepherd-campaign"
RESULTS = "Fetch what the campaigns returned"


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
    assert [path.name for path in LOCKS.glob("shepherd*")] == [f"{CAMPAIGN}.yml"]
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


def test_the_shepherds_own_code_is_the_campaign_and_its_runner_autoscaler():
    code = sorted(
        str(path.relative_to(SHEPHERD))
        for path in SHEPHERD.rglob("*")
        if path.is_file() and path.suffix in (".py", ".sh", ".go") and "__pycache__" not in path.parts
    )
    assert code == [
        "compile_workflows.sh",
        "optimize-and-deliver-kernels/campaign.py",
        "optimize-and-deliver-kernels/campaign/bootstrap.sh",
        "optimize-and-deliver-kernels/campaign/campaign_io.py",
        "optimize-and-deliver-kernels/campaign/entrypoint.sh",
        "optimize-and-deliver-kernels/campaign/retry.sh",
        "optimize-and-deliver-kernels/campaign/run_campaign.sh",
        "optimize-and-deliver-kernels/runner-autoscaler/main.go",
        "optimize-and-deliver-kernels/runner-autoscaler/run-runner.sh",
        "optimize-and-deliver-kernels/runner-autoscaler/safe.go",
        "optimize-and-deliver-kernels/runner-autoscaler/safe_test.go",
        "optimize-and-deliver-kernels/runner-autoscaler/scaler.go",
        "optimize-and-deliver-kernels/runner-autoscaler/scaler_test.go",
    ]
    assert not (SHEPHERD / "scripts").exists()


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_the_agent_writes_nothing_itself_and_holds_no_key_of_the_runners(path):
    jobs = compiled(path.stem)["jobs"]
    assert set(jobs["agent"]["permissions"].values()) == {"read"}
    assert "SHEPHERD_SAFE" not in json.dumps(jobs) and "SPUR" not in json.dumps(jobs) and "node" not in jobs
    for step in jobs["agent"]["steps"]:
        if step.get("name") == RESULTS:
            assert path.stem == PLAYBOOK
            assert step["env"]["GH_TOKEN"] == "${{ github.token }}" and "campaign.py results" in step["run"]
    front, _ = source(path.stem)
    assert "mcp-servers" not in front and "SAFE" not in json.dumps(front)
    assert "SHEPHERD_ALLOWED_USERS" not in json.dumps(front)
    lock = (LOCKS / f"{path.stem}.lock.yml").read_text()
    assert "scripts/" not in lock and "SHEPHERD_SAFE" not in lock
    assert "DEPLOY_KEY" not in lock and "GIT_SSH_COMMAND" not in lock and "shepherd-push" not in lock


@pytest.mark.parametrize("path", SOURCES, ids=lambda path: path.stem)
def test_a_locks_workflow_dispatch_holds_its_inputs_only(path):
    dispatch = compiled(path.stem)[True]["workflow_dispatch"]
    assert dispatch is None or set(dispatch) <= {"inputs"}, dispatch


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
        assert front["safe-outputs"]["add-comment"].get("replace-older-comments", False) is (name == PLAYBOOK)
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
    assert front[True]["label_command"] == {"name": "shepherd", "events": ["issues"], "remove_label": False}
    assert "roles" not in front[True] and "bots" not in front[True]
    assert front[True]["workflow_dispatch"] is None
    outputs = front["safe-outputs"]
    assert outputs["dispatch-workflow"] == {"workflows": [PLAYBOOK], "max": 1}
    assert outputs["create-pull-request"]["draft"] is True
    assert outputs["add-comment"]["target"] == "*" and outputs["replace-label"]["target"] == "*"
    transitions = outputs["replace-label"]["allowed-transitions"]
    statuses = {"shepherd:running", "shepherd:done", "shepherd:needs-diagnose", "shepherd:idle"}
    assert {t["to"] for t in transitions if t["from"] == "shepherd"} == statuses
    assert {t["from"] for t in transitions} == statuses | {"shepherd", "shepherd:needs-owner"}
    assert {t["to"] for t in transitions} == statuses
    assert outputs["replace-label"]["max"] == 2 and "queued" not in str(transitions)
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
    assert "never `shepherd:running`" in prompt and "`replace_label` from `shepherd` to the status" in prompt
    assert "Remove trigger label" not in (LOCKS / f"{FOREMAN}.lock.yml").read_text()


def test_the_only_comments_on_a_request_are_the_ones_the_shepherds_app_writes():
    front, _ = source(FOREMAN)
    assert front[True]["status-comment"] is False
    for path in SOURCES:
        assert "Add comment with workflow run link" not in (LOCKS / f"{path.stem}.lock.yml").read_text()


def test_the_playbook_runs_on_a_timer_while_a_request_runs_and_starts_campaigns_through_gh_aw():
    front, prompt = source(PLAYBOOK)
    on = front[True]
    assert on["schedule"] and set(on["workflow_dispatch"]["inputs"]) == {"issue"}
    assert on["skip-if-no-match"] == 'label:"shepherd:running"' and on["bots"] == [APP]
    assert on["permissions"] == {"issues": "read"}
    assert compiled(PLAYBOOK)["jobs"]["pre_activation"]["permissions"] == {"issues": "read"}
    outputs = front["safe-outputs"]
    assert outputs["create-pull-request"]["draft"] is True
    assert outputs["create-pull-request"]["allowed-files"] == [
        "aklr/**",
        "tests/**",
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
    assert outputs["dispatch-workflow"] == {"workflows": [CAMPAIGN], "max": 32} and "jobs" not in outputs
    jobs = compiled(PLAYBOOK)["jobs"]
    steps = [step.get("name") for step in jobs["agent"]["steps"]]
    assert steps.index(RESULTS) < steps.index("Execute Claude Code CLI")
    assert "/tmp/gh-aw/agent/shepherd-campaigns" in prompt and "shepherd_campaign" in prompt
    assert "shepherd/<issue>-<slug>" in prompt and "push_to_pull_request_branch" in prompt
    assert "workload" not in prompt.replace("`workloads[].axes`", "") and "[pod](<pod>)" in prompt
    # Campaigns share a pod by default, and the request may name another number: one call has a group's targets.
    assert "`campaigns_per_pod`, at most `limits.campaigns_per_pod.max`" in prompt
    assert "A text that names no\n  number gets `limits.campaigns_per_pod.default`" in prompt
    assert "with `issue`, `model` and `targets`, and none of the\n   other arguments" in prompt
    assert "`<run id>/<n>/`" in prompt


def test_a_pass_that_a_campaign_wakes_queues_behind_the_running_one():
    front, _ = source(PLAYBOOK)
    assert front["concurrency"]["group"] == PLAYBOOK and front["concurrency"]["queue"] == "max"
    assert front["concurrency"]["cancel-in-progress"] is False
    assert compiled(PLAYBOOK)["concurrency"] == {
        "group": PLAYBOOK,
        "cancel-in-progress": False,
        "queue": "max",
    }


def test_a_campaign_runs_in_a_container_without_privileges_or_in_its_runners_pod_and_wakes_the_playbook():
    text = (LOCKS / f"{CAMPAIGN}.yml").read_text()
    workflow = yaml.safe_load(text)
    assert workflow["permissions"] == {}
    assert set(workflow[True]["workflow_dispatch"]["inputs"]) == {
        "issue",
        "schema",
        "points",
        "mode",
        "backend",
        "loop_hours",
        "model",
        "start_from",
        "targets",
    }
    assert {
        name for name, value in workflow[True]["workflow_dispatch"]["inputs"].items() if value["required"]
    } == {
        "issue",
        "model",
    }
    # The title is what the limit counts a run's campaigns from: it holds as many as a pod may have.
    manual = (SHEPHERD / "RESOURCES.md").read_text().removeprefix("---\n").split("\n---\n", 1)[0]
    most = json.loads(manual)["limits"]["campaigns_per_pod"]["max"]
    title = workflow["run-name"]
    assert f"fromJSON(inputs.targets)[{most - 1}] && {most} ||" in title and f"[{most}]" not in title
    assert title.startswith("campaign #${{ inputs.issue }} ${{ inputs.targets && format('{0} x{1}',")
    assert title.endswith("|| inputs.schema }}")
    campaign, wake = workflow["jobs"]["campaign"], workflow["jobs"]["wake"]
    assert campaign["runs-on"] == CAMPAIGN and set(campaign["permissions"].values()) == {"read"}
    names = [step.get("name") for step in campaign["steps"]]
    assert names.index("Check the campaign") < names.index("Run it without privileges")
    check, container = (
        campaign["steps"][names.index(name)] for name in ("Check the campaign", "Run it without privileges")
    )
    assert names[1:3] == ["Find the runner's pod", "Pod ${{ steps.pod.outputs.workload }}"]
    assert 'campaign.py" check' in check["run"] and check["env"]["SHEPHERD_INPUTS"] == "${{ toJSON(inputs) }}"
    assert "inputs." not in json.dumps([step.get("run") for step in campaign["steps"]])
    run = container["run"]
    assert "--cap-drop ALL" in run and "--security-opt no-new-privileges" in run
    assert not re.search(
        r"--privileged|docker\.sock|seccomp=unconfined|\s-v\s|--volume|--mount|--network",
        run.replace("command -v docker", ""),
    )
    assert "-e ANTHROPIC_API_KEY " in run and "SHEPHERD_LLM_API_KEY" not in run
    assert 'docker cp -q "$NAME:/out/." "$left"' in run and "[[ -f $file && ! -L $file ]]" in run
    pod = run.split("else\n", 1)[1].split("\nfi\n", 1)[0]
    assert "if command -v docker > /dev/null; then" in run and "docker" not in pod
    assert "work=$(mktemp -d /tmp/shepherd-campaign.XXXXXX)" in pod and "RUNNER_TEMP" not in pod
    assert 'chown -R 65534:65534 "$work"' in pod and "(( gpus == 1 ))" in pod
    assert (
        "HOME=$own INPUT=$own/campaign OUTPUT=$own/out B=$own/b setpriv --reuid 65534 --regid 65534" in pod
        and "--bounding-set -all --inh-caps -all --no-new-privs" in pod
    )
    # One campaign has the pod's directory; several have one each, one runtime and the GPU's lock.
    assert 'specs=("$dir/spec.json") owns=("$work") keeps=("$dir/out")' in pod
    assert (
        'specs=("$dir"/[0-9]/spec.json)' in pod and 'owns+=("$work/$place") keeps+=("$dir/out/$place")' in pod
    )
    assert "export RUNTIME=$work/runtime SHEPHERD_GPU_LOCK=$work/gpu.lock" in pod
    assert pod.index("export RUNTIME=") < pod.index("chown -R") < pod.index("setpriv")
    assert 'wait "$pid" || code=$?' in pod and 'mv "$file" "${keeps[place]}/$name"' in run
    assert "a runner with Docker runs one campaign" in run.split("else\n", 1)[0]
    assert 'done < "$dir/container.env"' in pod
    assert run.index("\nfi\n") < run.index("[[ -f $file && ! -L $file ]]")
    assert "SHEPHERD_APP" not in json.dumps(campaign) and "SPUR" not in text and "SAFE" not in text
    assert campaign["steps"][-1]["with"]["name"] == "campaign" and campaign["steps"][-1]["if"] == "always()"
    assert wake["needs"] == ["campaign"] and wake["if"] == "always()" and wake["runs-on"] == "aklr-shepherd"
    assert wake["steps"][0]["with"]["permission-actions"] == "write"
    assert f"{PLAYBOOK}.lock.yml" in wake["steps"][1]["with"]["script"]
    lock = (LOCKS / f"{PLAYBOOK}.lock.yml").read_text()
    versions = dict(re.findall(r"uses: (\S+)@[0-9a-f]{40} # (v[\d.]+)", lock))
    used = re.findall(r"uses: (\S+)@(\S+)", text)
    assert len(used) == 6
    for action, version in used:
        assert versions[action] == version, action


def test_a_campaign_puts_its_run_into_the_playbooks_comment_as_soon_as_it_is_dispatched():
    workflow = yaml.safe_load((LOCKS / f"{CAMPAIGN}.yml").read_text())
    job = workflow["jobs"]["track"]
    assert "needs" not in job and job["runs-on"] == "aklr-shepherd" and job["permissions"] == {}
    assert job["concurrency"] == {"group": "shepherd-track", "cancel-in-progress": False, "queue": "max"}
    token, link = job["steps"]
    assert {key for key in token["with"] if key.startswith("permission-")} == {"permission-issues"}
    assert link["env"] == {
        "ISSUE": "${{ inputs.issue }}",
        "SCHEMA": "${{ inputs.schema }}",
        "TARGETS": "${{ inputs.targets }}",
    }
    script = link["with"]["script"]
    assert "${{" not in script and "updateComment" in script and "createComment" not in script
    placeholder = f"/actions/workflows/{CAMPAIGN}.yml#"
    assert placeholder + "${schema})" in script and placeholder + "<schema>)" in source(PLAYBOOK)[1]
    assert (
        "JSON.parse(TARGETS).map(target => target.schema)" in script and "if (!left.length) return;" in script
    )
    assert f"/{PLAYBOOK} `" in script


def test_the_doctor_looks_for_failed_shepherd_runs_on_a_timer_and_starts_its_agent_only_when_it_finds_one():
    front, prompt = source(DOCTOR)
    on = front[True]
    assert "workflow_run" not in on and on["schedule"] == "every 15 minutes"
    assert on["workflow_dispatch"]["inputs"]["issue"]["required"] is False
    assert on["bots"] == ["aklr-shepherd[bot]"] and on["permissions"] == {"actions": "read"}
    (find,) = on["steps"]
    script = find["with"]["script"]
    assert find["id"] == "failures" and "'failure', 'timed_out'" in script
    assert FOREMAN not in script and PLAYBOOK not in script and ".lock.yml" in script
    assert f".github/workflows/{CAMPAIGN}.yml" in script and "${{" not in script
    outputs = front["jobs"]["pre-activation"]["outputs"]
    assert outputs == {
        "has_failure": "${{ steps.failures.outputs.has_failure }}",
        "failed_runs": "${{ steps.failures.outputs.failed_runs }}",
    }
    assert front["if"].split(" || ")[1:] == [
        "github.event.inputs.issue != ''",
        "needs.pre_activation.outputs.has_failure == 'true'",
    ]
    assert "${{ needs.pre_activation.outputs.failed_runs }}" in prompt
    jobs = compiled(DOCTOR)["jobs"]
    assert jobs["pre_activation"]["permissions"] == {"actions": "read"}
    assert "has_failure" in jobs["activation"]["if"] and "has_failure" not in jobs["pre_activation"].get(
        "if", ""
    )
    assert [entry["cron"].split()[0].split("/")[1] for entry in compiled(DOCTOR)[True]["schedule"]] == ["15"]
    assert "agentic-workflows" in front["tools"] and front["permissions"]["actions"] == "read"
    allowed = front["safe-outputs"]["create-pull-request"]["allowed-files"]
    assert allowed == ["harness/automations/shepherd/**", "harness/tests/shepherd/**"]
    assert front["safe-outputs"]["create-pull-request"]["draft"] is True
    assert "jobs" not in front["safe-outputs"]
    assert "mcp-servers" not in front
    assert "agenticworkflows" in (LOCKS / f"{DOCTOR}.lock.yml").read_text()


def test_a_request_that_cannot_go_on_goes_to_the_doctor_and_only_the_doctor_asks_its_owner():
    asks = {
        path.stem: {
            (t["from"], t["to"])
            for t in source(path.stem)[0]["safe-outputs"]["replace-label"]["allowed-transitions"]
        }
        for path in SOURCES
    }
    owner, diagnose = "shepherd:needs-owner", "shepherd:needs-diagnose"
    assert {name for name, pairs in asks.items() if any(to == owner for _, to in pairs)} == {DOCTOR}
    assert ("shepherd:running", diagnose) in asks[PLAYBOOK] and ("shepherd", diagnose) in asks[FOREMAN]
    assert asks[DOCTOR] == {
        (diagnose, owner),
        (diagnose, "shepherd:running"),
        ("shepherd:running", owner),
        ("shepherd", owner),
    }
    front, prompt = source(DOCTOR)
    assert front[True]["issues"] == {"types": ["labeled"], "names": [diagnose]}
    assert front["if"].startswith("github.event_name == 'issues' || ")
    assert front["safe-outputs"]["replace-label"]["max"] == 1
    assert "${{ github.event.issue.number }}" in prompt
    for name in (FOREMAN, PLAYBOOK):
        assert (
            owner
            not in source(name)[1]
            .replace("only it asks the owner (`shepherd:needs-owner`)", "")
            .replace("`shepherd:needs-owner` is the doctor's alone", "")
            .split("## The shepherd")[0]
        )
    assert diagnose in compiled(DOCTOR)["jobs"]["activation"]["if"]


def test_every_job_that_reads_a_secret_or_a_variable_of_the_shepherds_is_in_its_environment():
    environment = {"name": "shepherd", "deployment": False}
    workflows = [compiled(path.stem) for path in SOURCES]
    workflows.append(yaml.safe_load((LOCKS / f"{CAMPAIGN}.yml").read_text()))
    for path in SOURCES:
        assert source(path.stem)[0]["environment"] == environment
    for workflow in workflows:
        assert "SHEPHERD_" not in json.dumps({key: value for key, value in workflow.items() if key != "jobs"})
        for name, job in workflow["jobs"].items():
            reads = "secrets.SHEPHERD_" in json.dumps(job) or "vars.SHEPHERD_" in json.dumps(job)
            assert not reads or job.get("environment") == environment, name
    campaign = workflows[-1]["jobs"]
    assert all(job["environment"] == environment for job in campaign.values()) and len(campaign) == 3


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
