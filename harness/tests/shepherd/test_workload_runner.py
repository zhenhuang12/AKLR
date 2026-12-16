import contextlib
import hashlib
import importlib
import io
import json
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import zipfile
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
SHEPHERD = REPOSITORY / "harness/automations/shepherd"
SCRIPTS = SHEPHERD / "scripts"
SAFE_CONFIG = SHEPHERD / "workflows/shared/safe-mcp.md"
WORKLOAD_PLAYBOOK = SHEPHERD / "playbooks/optimize-and-deliver-inference-workload.md"
RUN_SH = SCRIPTS / "workload/pod/run.sh"
sys.path.insert(0, str(SCRIPTS))
campaign_manager = importlib.import_module("campaign.manager")
track = importlib.import_module("campaign.track")
github_api = importlib.import_module("github.api")
safe_config = importlib.import_module("safe.config")
safe_workload = importlib.import_module("safe.workload")
workload_execute = importlib.import_module("workload.execute")
workload_manager = importlib.import_module("workload.manager")
run_workload = importlib.import_module("workload.pod.run_workload")

TASK = "optimize-and-deliver-inference-workload"
KERNEL_TASK = "optimize-and-deliver-kernels"
STACK = json.loads((REPOSITORY / "stack.json").read_text())
DSV41_WEIGHTS = {
    "repo": "deepseek-ai/DeepSeek-V4.1-Flash",
    "revision": "dba1be0a40aa45a94ad051997016db3960a90277",
}
BRANCH, BRANCH_SHA = "shepherd/41-dsv41flash-e2e", "b" * 40
AGENTX_POINT = "tp2-ep1-none-spec-mtp:8"


def inputs(payload, task=TASK, **more):
    sizes = dict.fromkeys(safe_config.RESOURCE_FIELDS, "")
    return {
        "task": task,
        "issue": "41",
        "workspace": "crusoe-hyperloom-dev",
        **sizes,
        "payload": json.dumps(payload),
        **more,
    }


def payload(**more):
    value = {
        "slug": "dsv41flash-e2e",
        "stage": "profile",
        "suite": "e2e_perf",
        "model": "dsv41flash-fp4-tp4",
        "framework": "sglang",
        "branch": None,
        "points": None,
    }
    return {**value, **more}


def registry_inspection(image):
    name, digest = workload_manager.split_image(image)
    return {
        "Id": "sha256:" + "c" * 64,
        "RepoDigests": [f"{name}@{digest}"],
        "Config": {"Env": ["PATH=/usr/bin"]},
    }


@pytest.fixture
def github(monkeypatch):
    state = {
        "issue": {"state": "open", "labels": [{"name": "shepherd:running"}]},
        "branches": {BRANCH: BRANCH_SHA},
        "runs": [],
        "inspected": [],
    }

    def get_github_json(path, accept=None):
        if path == "/issues/41":
            return state["issue"]
        if path.startswith("/git/ref/heads/"):
            branch = urllib.parse.unquote(path.removeprefix("/git/ref/heads/"))
            if branch in state["branches"]:
                return {"object": {"sha": state["branches"][branch]}}
            raise github_api.GitHubApiError(f"GET {path}: 404", 404)
        raise AssertionError(path)

    def inspect(image):
        state["inspected"].append(image)
        return registry_inspection(image)

    monkeypatch.setattr(workload_manager, "get_github_json", get_github_json)
    monkeypatch.setattr(campaign_manager, "get_github_json", get_github_json)
    monkeypatch.setattr(workload_manager, "list_campaign_runs", lambda query: (state["runs"], None))
    monkeypatch.setattr(workload_manager, "fetch_registry_inspection", inspect)
    monkeypatch.setenv("GITHUB_RUN_ID", "777")
    monkeypatch.setenv("GITHUB_REPOSITORY", "AMD-AGI/AKLR")
    monkeypatch.delenv("SHEPHERD_INPUTS", raising=False)
    return state


def check(monkeypatch, capsys, out, given):
    monkeypatch.setenv("SHEPHERD_INPUTS_JSON", json.dumps(given))
    code = workload_manager.main(["check", "--playbook", str(WORKLOAD_PLAYBOOK), "--out", str(out)])
    return code, json.loads(capsys.readouterr().out)


# safe/config.py


def test_the_safe_config_keeps_the_kernel_sizes_and_adds_the_workload_pods():
    config = safe_config.read_config(SAFE_CONFIG)
    assert config["defaults"] == {
        "cpu": 12,
        "memory_gi": 64,
        "shared_memory_gi": 16,
        "ephemeral_storage_gi": 36,
        "timeout_minutes": 360,
    }
    assert config["limits"]["cpu"] == {"min": 4, "max": 32}
    assert config["workload_defaults"] == {
        "cpu": 64,
        "memory_gi": 1024,
        "shared_memory_gi": 64,
        "ephemeral_storage_gi": 200,
        "timeout_minutes": 300,
    }
    assert config["workload_limits"]["memory_gi"] == {"min": 64, "max": 1900}
    assert safe_config.resolve_resource_sizes({}, config) == config["defaults"]
    assert safe_config.resolve_resource_sizes({}, config, workload=True) == config["workload_defaults"]
    assert safe_config.resolve_resource_sizes({"cpu": "96"}, config, workload=True)["cpu"] == 96
    with pytest.raises(safe_config.ResourceRequestError, match=r"outside limits\.cpu, 4 to 32"):
        safe_config.resolve_resource_sizes({"cpu": "64"}, config)
    with pytest.raises(safe_config.ResourceRequestError, match=r"outside workload_limits\.memory_gi"):
        safe_config.resolve_resource_sizes({"memory_gi": "2048"}, config, workload=True)


def rewrite_config(tmp_path, change):
    text = SAFE_CONFIG.read_text()
    head, rest = text.split("```json\n", 1)
    block, tail = rest.split("\n```", 1)
    resources = json.loads(block)
    change(resources)
    path = tmp_path / "safe-mcp.md"
    path.write_text(f"{head}```json\n{json.dumps(resources, indent=2)}\n```{tail}")
    return path


def test_a_config_without_workload_sizes_still_reads_and_sizes_only_kernel_pods(tmp_path):
    def drop(resources):
        del resources["workload_defaults"], resources["workload_limits"]

    config = safe_config.read_config(rewrite_config(tmp_path, drop))
    assert safe_config.resolve_resource_sizes({}, config)["cpu"] == 12
    with pytest.raises(safe_config.ResourceRequestError, match="no workload_defaults"):
        safe_config.resolve_resource_sizes({}, config, workload=True)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda r: r["workload_defaults"].update(cpu=200),
            "workload_defaults.cpu is not a whole number within",
        ),
        (lambda r: r["workload_limits"]["cpu"].update(min=100), r"workload_limits\.cpu is not \{min, max\}"),
        (lambda r: r["workload_defaults"].update(gpu=8), "workload_defaults has keys it should not: gpu"),
        (lambda r: r.pop("workload_limits"), "workload_defaults or workload_limits is not an object"),
        (lambda r: r["workload_defaults"].update(cpu=True), "workload_defaults.cpu is not a whole number"),
    ],
    ids=["default-outside", "min-over-max", "extra-key", "half-pair", "bool"],
)
def test_the_workload_sizes_are_checked_as_strictly_as_the_kernel_sizes(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        safe_config.read_config(rewrite_config(tmp_path, change))


# workload/manager.py check


def test_a_profile_of_an_e2e_perf_model_writes_its_spec_pod_and_verified_image(
    github, monkeypatch, capsys, tmp_path
):
    code, printed = check(monkeypatch, capsys, tmp_path, inputs(payload(points=[1, 8])))
    assert code == 0, printed
    spec = json.loads((tmp_path / "spec.json").read_text())
    assert printed == {"workload": spec}
    assert spec == {
        "id": "w777",
        "issue": "41",
        "slug": "dsv41flash-e2e",
        "stage": "profile",
        "suite": "e2e_perf",
        "model": "dsv41flash-fp4-tp4",
        "framework": "sglang",
        "branch": None,
        "branch_sha": None,
        "points": [1, 8],
        "duration_s": None,
        "profile_windows": 4,
        "capture_minutes": 10,
        "gpus": 8,
        "image": STACK["sglang_image"],
        "hf_hub_dir": "/shared_nfs/huggingface/hub",
        "target": "mi355x",
        "weights": DSV41_WEIGHTS,
    }
    assert json.loads((tmp_path / "pod_spec.json").read_text()) == {
        "task": TASK,
        "gpu": 8,
        "image_key": "sglang_image",
        "use_workspace_storage": True,
        "workspace_storage_readonly": True,
    }
    assert json.loads((tmp_path / "execution.json").read_text()) == registry_inspection(STACK["sglang_image"])
    assert github["inspected"] == [STACK["sglang_image"]]
    env = dict(line.split("=", 1) for line in (tmp_path / "container.env").read_text().splitlines())
    assert set(env) == {"MAIN_SHA", "REPOSITORY", "TIMEOUT_MINUTES", "HF_HUB_DIR"}
    assert env["TIMEOUT_MINUTES"] == "270" and env["HF_HUB_DIR"] == "/shared_nfs/huggingface/hub"
    assert env["REPOSITORY"] == "AMD-AGI/AKLR" and len(env["MAIN_SHA"]) == 40
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "container.env",
        "execution.json",
        "pod_spec.json",
        "spec.json",
    ]


def test_a_capture_of_an_agentx_model_takes_its_recipe_points_and_the_vllm_image(
    github, monkeypatch, capsys, tmp_path
):
    given = payload(
        stage="capture",
        suite="agentx",
        model="dsv41flash-fp4",
        framework="vllm",
        points=[AGENTX_POINT],
        duration_s=600,
        capture_minutes=5,
    )
    code, printed = check(monkeypatch, capsys, tmp_path, inputs(given, timeout_minutes="120"))
    assert code == 0, printed
    spec = printed["workload"]
    assert (spec["suite"], spec["points"], spec["duration_s"], spec["capture_minutes"]) == (
        "agentx",
        [AGENTX_POINT],
        600,
        5,
    )
    assert spec["image"] == STACK["vllm_image"] and spec["gpus"] == 8 and spec["weights"] == DSV41_WEIGHTS
    assert json.loads((tmp_path / "pod_spec.json").read_text())["image_key"] == "vllm_image"
    assert "TIMEOUT_MINUTES=90\n" in (tmp_path / "container.env").read_text()


def test_an_e2e_verification_measures_the_requests_branch_at_its_tip(github, monkeypatch, capsys, tmp_path):
    given = payload(stage="e2e-verify", branch=BRANCH, points=[8])
    code, printed = check(monkeypatch, capsys, tmp_path, inputs(given))
    assert code == 0, printed
    assert (printed["workload"]["branch"], printed["workload"]["branch_sha"]) == (BRANCH, BRANCH_SHA)


@pytest.mark.parametrize(
    ("given", "reason"),
    [
        (
            inputs(payload(model="nonexistent-model")),
            "e2e_perf has no mi355x sglang run of nonexistent-model",
        ),
        (inputs(payload(framework="vllm")), "e2e_perf has no mi355x vllm run of dsv41flash-fp4-tp4"),
        (
            inputs(payload(suite="agentx", model="dsv41flash-fp4")),
            "agentx has no mi355x sglang run of dsv41flash-fp4",
        ),
        (inputs(payload(stage="deploy")), "stage 'deploy' is not one of profile, capture, e2e-verify"),
        (inputs(payload(suite="mono")), "suite 'mono' is not one of e2e_perf, agentx"),
        (inputs(payload(points=[3])), "points names 3, which is no concurrency of dsv41flash-fp4-tp4"),
        (inputs(payload(points=["8"])), "points names '8', which is no concurrency"),
        (
            inputs(payload(suite="agentx", model="dsv41flash-fp4", framework="vllm", points=["nope:1"])),
            "points are not in the recipe selection: ['nope:1']",
        ),
        (inputs(payload(points=[8, 8])), "points names a point twice"),
        (inputs(payload(profile_windows=99)), "profile_windows 99 is outside limits.profile_windows, 2 to 8"),
        (inputs(payload(capture_minutes=1)), "capture_minutes 1 is outside limits.capture_minutes, 5 to 20"),
        (inputs(payload(duration_s=600)), "duration_s is for agentx"),
        (
            inputs(payload(duration_s=7200, suite="agentx")),
            "duration_s 7200 is not a whole number of seconds",
        ),
        (inputs(payload(slug="Not A Slug")), "slug 'Not A Slug' is not lowercase words joined by hyphens"),
        (inputs(payload(targets=[])), "payload has 'targets', which is not one of"),
        (inputs(payload(branch="feature/x")), "branch 'feature/x' is not a branch shepherd/41-<slug>"),
        (
            inputs(payload(branch="shepherd/41-gone")),
            "branch 'shepherd/41-gone' does not exist in the repository",
        ),
        (inputs(payload(), task=KERNEL_TASK), f"task '{KERNEL_TASK}' is not {TASK}"),
        (inputs(payload(), timeout_minutes="45"), "timeout_minutes 45 leaves the workload under 30 minutes"),
    ],
    ids=lambda value: value if isinstance(value, str) and len(value) < 40 else None,
)
def test_a_workload_the_suites_do_not_serve_is_refused_and_writes_nothing(
    github, monkeypatch, capsys, tmp_path, given, reason
):
    code, printed = check(monkeypatch, capsys, tmp_path / "out", given)
    assert code == 1
    assert any(reason in line for line in printed["refused"]), printed
    assert not (tmp_path / "out").exists() and github["inspected"] == []


def test_the_playbooks_dispatch_example_passes_the_workload_check_with_the_whole_runtime(
    github, monkeypatch, capsys, tmp_path
):
    section = WORKLOAD_PLAYBOOK.read_text().split("### What `run-on-safe` runs\n", 1)[1]
    call = json.loads(section.split("```json\n", 1)[1].split("\n```", 1)[0].replace("<issue>", "41"))
    code, printed = check(monkeypatch, capsys, tmp_path / "check", call)
    assert code == 0, printed
    assert printed["workload"]["stage"] == "profile" and printed["workload"]["gpus"] == 8
    env = (tmp_path / "check/container.env").read_text().splitlines()
    assert f"TIMEOUT_MINUTES={workload_manager.WORKER_MAX_MINUTES}" in env
    assert workload_manager.WORKER_MAX_MINUTES == 280


def test_a_closed_or_idle_request_or_one_out_of_runs_is_refused(github, monkeypatch, capsys, tmp_path):
    github["issue"] = {"state": "closed", "labels": []}
    github["runs"] = [{"id": run, "display_title": "campaign #41 x x4"} for run in range(16)]
    code, printed = check(monkeypatch, capsys, tmp_path, inputs(payload()))
    assert code == 1
    assert printed["refused"] == [
        "issue #41 is closed, not open",
        "issue #41 does not have the label shepherd:running",
        "issue #41 has 64 campaigns, limits.campaigns_per_request is 64",
    ]


def oci(document):
    data = json.dumps(document).encode()
    return data, "sha256:" + hashlib.sha256(data).hexdigest()


def fake_docker_hub(monkeypatch, tamper=False):
    config, config_digest = oci({"config": {"Env": ["PATH=/usr/bin", "LANG=C.UTF-8"]}})
    manifest, manifest_digest = oci({"config": {"digest": config_digest}})
    arm = {"digest": "sha256:" + "d" * 64, "platform": {"os": "linux", "architecture": "arm64"}}
    amd = {"digest": manifest_digest, "platform": {"os": "linux", "architecture": "amd64"}}
    index, index_digest = oci({"manifests": [arm, amd]})
    blobs = {index_digest: index, manifest_digest: manifest, config_digest: b"{}" if tamper else config}
    requested = []

    def registry_get(url, headers):
        requested.append((url, headers.get("Authorization")))
        if url.startswith(workload_manager.DOCKER_HUB_AUTH):
            return json.dumps({"token": "pull-token"}).encode()
        return blobs[url.rsplit("/", 1)[1]]

    monkeypatch.setattr(workload_manager, "registry_get", registry_get)
    return f"lmsysorg/sglang:v1@{index_digest}", config_digest, requested


def test_without_skopeo_the_image_is_read_from_docker_hub_as_skopeo_reads_it(monkeypatch):
    image, config_digest, requested = fake_docker_hub(monkeypatch)
    inspection = workload_manager.docker_hub_inspection(image)
    assert inspection == {
        "Id": config_digest,
        "RepoDigests": [f"lmsysorg/sglang@{image.rsplit('@', 1)[1]}"],
        "Config": {"Env": ["PATH=/usr/bin", "LANG=C.UTF-8"]},
    }
    benchmarks_image = workload_manager.load_benchmarks()
    assert benchmarks_image.verify_image(image, inspection)["image_id"] == config_digest
    paths = [url.split("/v2/")[-1] for url, _ in requested[1:]]
    assert paths[0] == f"lmsysorg/sglang/manifests/{image.rsplit('@', 1)[1]}"
    assert paths[1].startswith("lmsysorg/sglang/manifests/sha256:") and paths[1] != paths[0]
    assert paths[2] == f"lmsysorg/sglang/blobs/{config_digest}"
    assert all(token == "Bearer pull-token" for _, token in requested[1:])


def test_a_registry_answer_that_is_not_its_digest_is_refused(monkeypatch):
    image, _, _ = fake_docker_hub(monkeypatch, tamper=True)
    with pytest.raises(ValueError, match="does not have the digest"):
        workload_manager.docker_hub_inspection(image)


def test_an_image_off_docker_hub_needs_skopeo():
    with pytest.raises(ValueError, match="not on Docker Hub"):
        workload_manager.docker_hub_repository("registry.example.com/team/image")
    assert workload_manager.docker_hub_repository("ubuntu") == "library/ubuntu"


def test_a_registry_redirect_to_another_host_drops_the_registry_token(monkeypatch):
    seen = []

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def open_url(request, timeout):
        seen.append((request.full_url, request.get_header("Authorization")))
        if len(seen) == 1:
            headers = {"Location": "https://cdn.example.com/blob?sig=1"}
            raise urllib.error.HTTPError(request.full_url, 307, "redirect", headers, io.BytesIO())
        return Response(b"data")

    monkeypatch.setattr(workload_manager.http_transport.OPENER, "open", open_url)
    data = workload_manager.registry_get(
        "https://registry-1.docker.io/v2/x/blobs/y", {"Authorization": "Bearer t"}
    )
    assert data == b"data"
    assert seen == [
        ("https://registry-1.docker.io/v2/x/blobs/y", "Bearer t"),
        ("https://cdn.example.com/blob?sig=1", None),
    ]


# safe/workload.py provision


class FakeSafe:
    requests = []

    def __init__(self, config, environ):
        pass

    def request(self, method, path, body=None, tolerated=()):
        FakeSafe.requests.append((method, path, body))
        if method == "GET":
            return 200, {"totalCount": 0, "items": []}
        return 200, {"workloadId": "shepherd-777-1-x7k2p"}


def provision(monkeypatch, tmp_path, given, checked=None):
    FakeSafe.requests = []
    monkeypatch.setattr(safe_workload.client, "SafeClient", FakeSafe)
    environ = {
        "SHEPHERD_INPUTS_JSON": json.dumps(given),
        "GITHUB_RUN_ID": "777",
        "GITHUB_RUN_ATTEMPT": "1",
        "GITHUB_OUTPUT": str(tmp_path / "github_output"),
    }
    argv = ["provision", "--config", str(SAFE_CONFIG), "--stack", str(REPOSITORY / "stack.json")]
    if checked is not None:
        argv += ["--checked", str(checked)]
    code = safe_workload.main(argv, environ)
    posted = [body for method, path, body in FakeSafe.requests if method == "POST"]
    return code, posted[0] if posted else None


def write_pod_spec(directory, **more):
    directory.mkdir(exist_ok=True)
    pod_spec = {
        "task": TASK,
        "gpu": 8,
        "image_key": "sglang_image",
        "use_workspace_storage": True,
        "workspace_storage_readonly": True,
        **more,
    }
    (directory / "pod_spec.json").write_text(json.dumps(pod_spec))
    return directory


KERNEL_RESOURCES = {
    "replica": 1,
    "gpu": "1",
    "cpu": "12",
    "memory": "64Gi",
    "sharedMemory": "16Gi",
    "ephemeralStorage": "36Gi",
}


@pytest.mark.parametrize("checked", [None, "kernel-check"], ids=["no-checked", "kernel-checked"])
def test_a_kernel_campaigns_pod_is_what_it_was(monkeypatch, tmp_path, checked):
    if checked:
        (tmp_path / checked).mkdir()
        (tmp_path / checked / "spec.json").write_text("{}")
        (tmp_path / checked / "container.env").write_text("MAIN_SHA=a\n")
    given = inputs({"slug": "a", "targets": []}, task=KERNEL_TASK)
    code, body = provision(monkeypatch, tmp_path, given, checked and tmp_path / checked)
    assert code == 0
    assert body["images"] == [STACK["aiter_image"]]
    assert body["useWorkspaceStorage"] is False and "workspaceStorageReadOnly" not in body
    assert "lowUtilizationExempt" not in body
    assert body["resources"] == [KERNEL_RESOURCES]
    assert body["timeout"] == 360 * 60


def test_a_workload_pod_has_a_whole_node_the_hub_read_only_and_the_frameworks_image(monkeypatch, tmp_path):
    code, body = provision(monkeypatch, tmp_path, inputs(payload()), write_pod_spec(tmp_path / "check"))
    assert code == 0
    assert body["images"] == [STACK["sglang_image"]]
    assert (body["useWorkspaceStorage"], body["workspaceStorageReadOnly"]) == (True, True)
    assert body["lowUtilizationExempt"] is True
    assert body["resources"] == [
        {
            "replica": 1,
            "gpu": "8",
            "cpu": "64",
            "memory": "1024Gi",
            "sharedMemory": "64Gi",
            "ephemeralStorage": "200Gi",
        }
    ]
    assert body["timeout"] == 300 * 60
    code, body = provision(
        monkeypatch,
        tmp_path,
        inputs(payload(), memory_gi="1900"),
        write_pod_spec(tmp_path / "v", image_key="vllm_image"),
    )
    assert (
        code == 0 and body["images"] == [STACK["vllm_image"]] and body["resources"][0]["memory"] == "1900Gi"
    )


@pytest.mark.parametrize(
    "change",
    [
        {"workspace_storage_readonly": False},
        {"gpu": 9},
        {"gpu": True},
        {"gpu": "8"},
        {"image_key": "aiter_image"},
        {"task": KERNEL_TASK},
        {"use_workspace_storage": "yes"},
    ],
    ids=[
        "writable-storage",
        "nine-gpus",
        "bool-gpu",
        "string-gpu",
        "aiter-image",
        "kernel-task",
        "string-storage",
    ],
)
def test_a_pod_spec_that_is_not_a_read_only_node_is_refused_before_safe_is_asked(
    monkeypatch, tmp_path, change
):
    code, body = provision(
        monkeypatch, tmp_path, inputs(payload()), write_pod_spec(tmp_path / "check", **change)
    )
    assert code == 2 and body is None and FakeSafe.requests == []


def test_a_task_and_a_pod_spec_that_disagree_start_no_pod(monkeypatch, tmp_path):
    code, body = provision(monkeypatch, tmp_path, inputs(payload()), tmp_path)
    assert code == 1 and body is None
    given = inputs({"slug": "a", "targets": []}, task=KERNEL_TASK)
    code, body = provision(monkeypatch, tmp_path, given, write_pod_spec(tmp_path / "check"))
    assert code == 1 and body is None
    code, body = provision(
        monkeypatch, tmp_path, inputs(payload(), cpu="200"), write_pod_spec(tmp_path / "c2")
    )
    assert code == 1 and body is None


# workload/execute.py


def checked_dir(tmp_path):
    checked = tmp_path / "campaign"
    checked.mkdir()
    (checked / "spec.json").write_text(json.dumps({"id": "w777", "stage": "profile", "gpus": 8}))
    (checked / "execution.json").write_text(json.dumps(registry_inspection(STACK["sglang_image"])))
    (checked / "container.env").write_text("MAIN_SHA=a\nTIMEOUT_MINUTES=270\n")
    write_pod_spec(checked)
    return checked


def test_the_upload_carries_the_supervisor_the_profiler_and_the_checked_inputs_only(tmp_path):
    checked = checked_dir(tmp_path)
    archive = workload_execute.build_upload_archive(
        checked, workload_execute.collect_workload_inputs(checked)
    )
    with tarfile.open(fileobj=io.BytesIO(archive)) as unpacked:
        names = {member.name: member for member in unpacked.getmembers()}
    for name in (
        "scripts/workload/pod/run.sh",
        "scripts/workload/pod/run_workload.py",
        "scripts/campaign/pod/reap.py",
        "scripts/campaign/pod/read_output.py",
        "scripts/profiler/analyze_capture.py",
        "scripts/profiler/observe_window.py",
        "campaign/spec.json",
        "campaign/execution.json",
        "campaign/container.env",
    ):
        assert name in names, name
    assert not [name for name in names if "__pycache__" in name or name.endswith(".pyc")]
    assert "campaign/pod_spec.json" not in names and "scripts/campaign/pod/run.sh" not in names
    assert names["scripts/workload/pod/run.sh"].mode == 0o700 and names["campaign/spec.json"].uid == 0
    (checked / "stray.txt").write_text("")
    with pytest.raises(ValueError, match="stray.txt"):
        workload_execute.collect_workload_inputs(checked)


def test_the_workload_starts_with_no_model_key():
    command = workload_execute.build_start_command()
    assert "ANTHROPIC" not in command and "read " not in command
    assert "bash scripts/workload/pod/run.sh" in command


class FakePod:
    def __init__(self, out, uid="65534", exit_code=0):
        self.out, self.uid, self.exit_code, self.commands = out, uid, exit_code, []

    def run_command(self, operation, command, reply, data=b""):
        self.commands.append((operation, command, data))
        if operation.startswith("uploading"):
            answer = b"uploaded\n"
        elif operation.startswith("starting"):
            answer = b"launched\n"
        elif operation.startswith("reading"):
            answer = f"ended {self.exit_code}\n".encode()
        else:
            listed = "".join(f"{path.name}\n" for path in sorted(self.out.iterdir()))
            answer = f"{self.uid}\n{listed}listed\n".encode()
        return reply.fullmatch(answer)

    def download_file(self, remote_path, local_path):
        Path(local_path).write_bytes((self.out / remote_path.rsplit("/", 1)[1]).read_bytes())


def execute(monkeypatch, tmp_path, pod):
    checked_dir(tmp_path)

    @contextlib.contextmanager
    def session(api_client, config, environ, workload_id, workload_name, work_dir):
        assert workload_name == "shepherd-777-1"
        yield pod, "pod-1"

    monkeypatch.setattr(workload_execute.ssh, "open_pod_session", session)
    environ = {
        "WORKLOAD_ID": "shepherd-777-1-x7k2p",
        "GITHUB_RUN_ID": "777",
        "GITHUB_RUN_ATTEMPT": "1",
        "RUNNER_TEMP": str(tmp_path),
        "SAFE_API_KEY": "safe-key",
    }
    return workload_execute.main(["--config", str(SAFE_CONFIG)], environ)


def pod_outputs(tmp_path, **files):
    out = tmp_path / "pod-out"
    out.mkdir()
    defaults = {"result.json": json.dumps({"stage": "profile", "status": "ok"}), "log_tail.txt": "done\n"}
    for name, text in {**defaults, **files}.items():
        if text is not None:
            (out / name).write_text(text)
    return out


def test_a_workload_runs_without_a_model_key_and_returns_its_files(monkeypatch, tmp_path):
    out = pod_outputs(
        tmp_path,
        **{
            "hotspot.json": json.dumps({"hotspots": []}),
            "e2e_summary.json": json.dumps({"paired": 1}),
            "engagement.json": json.dumps({"delivered_served": {}}),
            "report.html": "<html></html>",
        },
    )
    pod = FakePod(out)
    assert execute(monkeypatch, tmp_path, pod) == 0
    returned = sorted(path.name for path in (tmp_path / "campaign/out").iterdir())
    assert returned == [
        "e2e_summary.json",
        "engagement.json",
        "hotspot.json",
        "log_tail.txt",
        "report.html",
        "result.json",
    ]
    started = [command for operation, command, _ in pod.commands if operation.startswith("starting")]
    assert started and "scripts/workload/pod/run.sh" in started[0]
    assert all(b"ANTHROPIC" not in data for _, _, data in pod.commands)


@pytest.mark.parametrize(
    ("files", "uid", "exit_code"),
    [
        ({"log_tail.txt": None}, "65534", 0),
        ({"hotspot.json": "not json"}, "65534", 1),
        ({"result.json": "[]"}, "65534", 1),
        ({}, "0", 0),
    ],
    ids=["no-log-tail", "bad-json", "result-not-object", "root"],
)
def test_a_workload_that_returns_less_or_runs_as_root_fails(monkeypatch, tmp_path, files, uid, exit_code):
    pod = FakePod(pod_outputs(tmp_path, **files), uid=uid, exit_code=exit_code)
    assert execute(monkeypatch, tmp_path, pod) != 0


def test_an_oversized_output_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(workload_execute, "OUTPUT_MAX_BYTES", 16)
    pod = FakePod(pod_outputs(tmp_path, **{"report.html": "x" * 17}))
    assert execute(monkeypatch, tmp_path, pod) != 0
    assert not (tmp_path / "campaign/out/report.html").exists()


# campaign/manager.py collect-results and campaign/track.py


def zipped(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def test_collect_results_takes_a_workloads_files_and_nothing_else(tmp_path):
    files = {name: "{}" for name in run_workload.WORKLOAD_ARTIFACT_FILES}
    archive = zipped({**files, "evil.sh": "rm -rf /", "nested/hotspot.json": "{}", "../escape.json": "{}"})
    returned = campaign_manager.extract_campaign_artifacts(archive, tmp_path, 1 << 20, 4)
    assert sorted(returned) == sorted(run_workload.WORKLOAD_ARTIFACT_FILES)
    assert sorted(path.name for path in tmp_path.iterdir()) == sorted(run_workload.WORKLOAD_ARTIFACT_FILES)
    assert not (tmp_path.parent / "escape.json").exists()


def test_collect_results_takes_a_kernel_campaigns_files_as_before(tmp_path):
    files = {"result.json": "{}", "changes.patch": "", "log_tail.txt": "", "1/result.json": "{}", "1/x": ""}
    returned = campaign_manager.extract_campaign_artifacts(zipped(files), tmp_path, 1 << 20, 4)
    assert returned == ["result.json", "changes.patch", "log_tail.txt", "1/result.json"]


def test_collect_results_refuses_a_workload_past_the_artifact_limit(tmp_path):
    archive = zipped({"result.json": "{}", "report.html": "x" * 2048})
    with pytest.raises(ValueError, match="more than 1024 bytes"):
        campaign_manager.extract_campaign_artifacts(archive, tmp_path, 1024, 4)


RUN_URL = "https://github.com/AMD-AGI/AKLR/actions/runs/777"
LINKS = f"[777]({RUN_URL}) · [pod](https://safe/training/detail?id=w)"
LEGACY = "<!-- aklr-shepherd-track: 777-1 -->\nTrack: x"
HEADER = (
    "| Target | Stage | Metric | Measured | Gate | PR | Status | Track |\n|---|---|---|---|---|---|---|---|"
)
KERNEL_ROW = "| `aklr/plugins/x/impls/a.json` `run:k1` | kernels | mix | — | — | — | planned | — |"


def test_track_fills_the_rows_of_a_workload_run_and_leaves_kernel_rows():
    body = "\n".join(
        [
            HEADER,
            "| DeepSeek-V4.1-Flash 8k1k c8 `run:dsv41flash-e2e` | E2E | tput_per_gpu | — | +15% | — | planned | — |",
            "| DeepSeek-V4.1-Flash 8k1k c8 `run:dsv41flash-e2e` | E2E | p90 intvty | — | -2% | — | planned | — |",
            KERNEL_ROW,
        ]
    )
    edited = track.insert_track_links(body, "dsv41flash-e2e", None, LINKS, RUN_URL, LEGACY, "queued")
    lines = edited.split("\n")
    assert all(f"| queued | {LINKS} |" in line for line in lines[2:4])
    assert lines[4] == KERNEL_ROW
    assert (
        track.insert_track_links(edited, "dsv41flash-e2e", None, LINKS, RUN_URL, LEGACY, "running") != edited
    )


def test_track_falls_back_to_the_first_planned_row_that_names_the_slug():
    body = "\n".join(
        [
            HEADER,
            "| dsv41flash-e2e profile | Profile | — | — | — | — | passed | — |",
            "| dsv41flash-e2e profile | Profile | — | — | — | — | planned | — |",
            "| dsv41flash-e2e-two profile | Profile | — | — | — | — | planned | — |",
        ]
    )
    lines = track.insert_track_links(body, "dsv41flash-e2e", None, LINKS, RUN_URL, LEGACY, "queued").split(
        "\n"
    )
    assert lines[2].endswith("| passed | — |") and lines[4].endswith("| planned | — |")
    assert lines[3].endswith(f"| queued | {LINKS} |")
    with pytest.raises(track.TrackError, match="no row tagged `run:other`"):
        track.insert_track_links(body, "other", None, LINKS, RUN_URL, LEGACY, "queued")


def test_track_never_takes_a_workload_row_another_run_tracks():
    row = "| w `run:dsv41flash-e2e` | E2E | — | — | — | — | running | [1](https://x/runs/1) · [pod](y) |"
    with pytest.raises(track.TrackError, match="another run's"):
        track.insert_track_links(f"{HEADER}\n{row}", "dsv41flash-e2e", None, LINKS, RUN_URL, LEGACY, "queued")


def test_track_reads_a_workload_payload_by_its_slug_and_a_kernel_payload_by_its_targets():
    workload = {"CAMPAIGN_PAYLOAD": json.dumps(payload())}
    assert track.extract_campaign_schemas(workload) == ("dsv41flash-e2e", None)
    kernel = {"CAMPAIGN_PAYLOAD": json.dumps({"slug": "k1", "targets": [{"schema": "aklr/x/impls/a.json"}]})}
    assert track.extract_campaign_schemas(kernel) == ("k1", ["aklr/x/impls/a.json"])
    with pytest.raises(ValueError, match="no targets"):
        track.extract_campaign_schemas({"CAMPAIGN_PAYLOAD": json.dumps({"slug": "k1"})})


# workload/pod/run_workload.py


def test_the_e2e_perf_summary_pairs_each_point_and_its_relative_changes():
    def point(conc, status, tput, intvty, ttft):
        raw = {"p90_ttft_ms": ttft, "median_tpot_ms": 10.0, "completed": 80, "model_id": "x"}
        return {
            "workload": "8k1k",
            "conc": conc,
            "status": status,
            "error": None if status == "ok" else "boom",
            "tput_per_gpu": tput,
            "p90_full_response_intvty": intvty,
            "raw": raw,
        }

    results = {
        "run": {"id": "w7", "completed": True, "error": None, "aklr_sha": "a", "source_dirty": False},
        "modes": {
            "disabled": {"points": [point(8, "ok", 100.0, 50.0, 200.0), point(16, "ok", 150.0, 40.0, 300.0)]},
            "enabled": {"points": [point(8, "ok", 110.0, 55.0, 180.0), point(16, "failed", 1.0, 1.0, 1.0)]},
        },
    }
    summary = run_workload.summarize_e2e("e2e_perf", results)
    first, second = summary["points"]
    assert first["point"] == "8k1k/c8" and first["paired"] is True
    assert first["change"]["tput_per_gpu"] == pytest.approx(0.1)
    assert first["change"]["p90_full_response_intvty"] == pytest.approx(0.1)
    assert first["change"]["p90_ttft_ms"] == pytest.approx(-0.1)
    assert set(first["enabled"]["metrics"]) == {
        "tput_per_gpu",
        "p90_full_response_intvty",
        "p90_ttft_ms",
        "median_tpot_ms",
    }
    assert second["paired"] is False and second["change"] == {} and second["enabled"]["error"] == "boom"
    assert summary["paired"] == 1 and summary["geomean_change"]["tput_per_gpu"] == pytest.approx(0.1)
    assert summary["run"]["completed"] is True


def test_the_agentx_summary_pairs_the_control_and_the_enabled_points():
    def point(tput, ttft):
        latency = {"ttft": {"p50": ttft / 2, "p90": ttft}, "full_response_itl": {"p90": 0.02}}
        return {
            "arm": "tp2",
            "conc": 8,
            "status": "ok",
            "tput_per_gpu": tput,
            "p90_full_response_intvty": 50.0,
            "raw_data": {"request_metrics": {"latency": latency}},
        }

    results = {
        "run": {"diagnostic": None},
        "points": [point(120.0, 1.5)],
        "control": {"points": [point(100.0, 2.0)]},
    }
    summary = run_workload.summarize_e2e("agentx", results)
    (row,) = summary["points"]
    assert row["point"] == "tp2:8" and row["paired"]
    assert row["change"]["tput_per_gpu"] == pytest.approx(0.2)
    assert row["change"]["ttft_p90"] == pytest.approx(-0.25)
    assert row["change"]["full_response_itl_p90"] == 0
    assert summary["geomean_change"] == {"tput_per_gpu": pytest.approx(0.2), "p90_full_response_intvty": 0}


def call(contract, n_calls, reason=None, axes=None):
    point = None if axes is None else {"contract_id": contract, "axes": axes, "dtypes": {}, "attrs": {}}
    target = {"arch": "gfx950", "hardware": "MI355X"}
    record = {
        "contract_id": contract,
        "point": point,
        "scalars": {},
        "fallback_reason": reason,
        "target": target,
    }
    return json.dumps({**record, "n_calls": n_calls})


def test_the_calls_summary_counts_served_and_fallback_calls_per_contract(tmp_path):
    (tmp_path / "calls.pid1.aa.jsonl").write_text(
        "\n".join(
            [
                call("gemm.a8w8", 90, axes={"m": 1, "n": 7168}),
                call("gemm.a8w8", 10, "not_measured", axes={"m": 4096, "n": 7168}),
                call("moe.fused", 5, "out_of_contract"),
                "not json",
            ]
        )
    )
    (tmp_path / "calls.pid2.bb.jsonl").write_text(call("gemm.a8w8", 30, axes={"m": 1, "n": 7168}) + "\n")
    (tmp_path / "other.jsonl").write_text(call("ignored", 1) + "\n")
    summary = run_workload.summarize_calls(tmp_path)
    gemm, moe = summary["contracts"]["gemm.a8w8"], summary["contracts"]["moe.fused"]
    assert (gemm["n_calls"], gemm["served"], gemm["fallbacks"]) == (130, 120, {"not_measured": 10})
    assert (gemm["points"], gemm["distinct_axes"], gemm["out_of_contract"]) == (2, 2, 0)
    assert gemm["axes"] == [{"m": 1, "n": 7168}, {"m": 4096, "n": 7168}]
    assert gemm["outcomes"] == {"served": 120, "not_measured": 10}
    assert (moe["served"], moe["out_of_contract"], moe["points"]) == (0, 5, 0)
    assert (summary["n_calls"], summary["served"], summary["unreadable_lines"]) == (135, 120, 1)
    engagement = run_workload.summarize_engagement(summary)
    assert engagement["delivered_served"] == {"gemm.a8w8": 120, "moe.fused": 0}
    assert engagement["contracts_not_served"] == ["moe.fused"]
    assert run_workload.summarize_calls(tmp_path / "missing")["n_calls"] == 0


def test_agentx_is_given_the_pinned_snapshot_not_the_hubs_refs_main(tmp_path):
    snapshot = run_workload.snapshot_path("/shared_nfs/huggingface/hub", DSV41_WEIGHTS)
    assert snapshot == Path(
        "/shared_nfs/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/"
        "dba1be0a40aa45a94ad051997016db3960a90277"
    )
    for weights in ({**DSV41_WEIGHTS, "repo": "../etc"}, {**DSV41_WEIGHTS, "revision": "main"}):
        with pytest.raises(ValueError):
            run_workload.snapshot_path("/hub", weights)


def make_workload(tmp_path, **spec):
    environ = {
        "INPUT_DIR": str(tmp_path / "input"),
        "OUTPUT_DIR": str(tmp_path / "out"),
        "WORK_DIR": str(tmp_path / "w"),
        "PROFILER_SCRIPTS": str(tmp_path / "profiler"),
        "HF_HUB_DIR": "/shared_nfs/huggingface/hub",
        "TIMEOUT_MINUTES": "60",
        "MAIN_SHA": "a" * 40,
        "REPOSITORY": "AMD-AGI/AKLR",
        "PATH": "/usr/bin:/bin",
    }
    for name in ("input", "out", "w"):
        (tmp_path / name).mkdir()
    base = {"id": "w777", "stage": "capture", "weights": DSV41_WEIGHTS, "points": None, "branch": None}
    workload = run_workload.Workload({**base, **spec}, environ, time.monotonic())
    workload.python, workload.repo, workload.benchmarks = (
        sys.executable,
        REPOSITORY,
        REPOSITORY / "benchmarks",
    )
    return workload


def test_a_sweep_runs_in_the_pod_and_agentx_reads_the_pinned_snapshot(tmp_path, monkeypatch):
    started = []

    class Popen:
        def __init__(self, argv, **kwargs):
            started.append((argv, kwargs))

    monkeypatch.setattr(run_workload.subprocess, "Popen", Popen)
    agentx = make_workload(tmp_path, suite="agentx", model="dsv41flash-fp4", framework="vllm")
    agentx.start_sweep(tmp_path / "serving.json", tmp_path / "w/run", diagnostic=True, duration=600)
    argv, kwargs = started[-1]
    assert argv[1:6] == ["-m", "agentx", "sweep", "--in-container", "--out"]
    snapshot = (
        "/shared_nfs/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/"
        + "dba1be0a40aa45a94ad051997016db3960a90277"
    )
    assert argv[argv.index("--model-path") + 1] == snapshot
    assert argv[argv.index("--duration") + 1] == "600" and argv[-1] == "--diagnostic"
    assert kwargs["start_new_session"] is True and kwargs["cwd"] == REPOSITORY / "benchmarks"
    (tmp_path / "e").mkdir()
    e2e = make_workload(tmp_path / "e", suite="e2e_perf", model="dsv41flash-fp4-tp4", framework="sglang")
    e2e.start_sweep(tmp_path / "plan.json", tmp_path / "e/w/run", diagnostic=False)
    argv, _ = started[-1]
    assert "--model-path" not in argv and "--diagnostic" not in argv and "--plan" in argv


def test_an_e2e_perf_plan_is_narrowed_to_the_points_and_a_capture_plan_records_calls(tmp_path):
    workload = make_workload(
        tmp_path, suite="e2e_perf", model="dsv41flash-fp4-tp4", framework="sglang", points=[1, 8]
    )
    plan_file = workload.plan()
    plan = json.loads(plan_file.read_text())
    assert [workload_["concurrency"] for workload_ in plan["workloads"]] == [[1, 8]]
    assert plan["image"]["run"] == STACK["sglang_image"] and plan["aklr_sha"] == "a" * 40
    extra = {"AKLR_EXPORT": "1", "AKLR_EXPORT_DIR": "/calls"}
    derived = json.loads(
        workload.derived_plan(plan_file, "engage", extra, single_point=True, prompts=8).read_text()
    )
    assert derived["workloads"][0]["concurrency"] == [1] and derived["workloads"][0]["min_num_prompts"] == 8
    assert derived["recipe"]["launch"]["env"]["AKLR_EXPORT_DIR"] == "/calls"
    assert "AKLR_EXPORT" not in json.loads(plan_file.read_text())["recipe"]["launch"]["env"]


def test_an_agentx_plan_with_recorded_calls_still_passes_the_suites_seal(tmp_path):
    points = [AGENTX_POINT, "tp4-ep1-none-spec-mtp:2"]
    workload = make_workload(
        tmp_path, suite="agentx", model="dsv41flash-fp4", framework="vllm", points=points
    )
    plan_file = workload.plan()
    extra = {"AKLR_EXPORT": "1", "AKLR_EXPORT_DIR": "/calls"}
    derived = workload.derived_plan(plan_file, "engage", extra, single_point=True)
    serving_config = importlib.import_module("agentx.serving_config")
    selected = serving_config.selected_points(json.loads(derived.read_text()))
    assert [serving_config.point_id(point) for point in selected] == [AGENTX_POINT]
    assert selected[0]["launch"]["env"]["AKLR_EXPORT"] == "1"
    original = serving_config.selected_points(json.loads(plan_file.read_text()))
    assert [serving_config.point_id(point) for point in original] == points


def test_a_stage_that_fails_still_writes_its_result(tmp_path, monkeypatch):
    def fail(self):
        raise run_workload.StageError("could not fetch")

    monkeypatch.setattr(run_workload.Workload, "check_out", fail)
    workload = make_workload(tmp_path, suite="e2e_perf", model="m", framework="sglang", stage="profile")
    (tmp_path / "out/changes.patch").write_text("diff")
    assert run_workload.run_stage(workload.spec, workload.environ) == 1
    result = json.loads((tmp_path / "out/result.json").read_text())
    assert (result["stage"], result["status"], result["error"]) == (
        "profile",
        "failed",
        "StageError: could not fetch",
    )
    assert result["files"] == ["changes.patch"] and result["dropped"] == []


def test_the_output_drops_the_report_first_to_fit_one_artifact(tmp_path, monkeypatch):
    monkeypatch.setattr(run_workload, "OUTPUT_TOTAL_MAX_BYTES", 100)
    for name, size in (("report.html", 80), ("hotspot.json", 60), ("changes.patch", 10)):
        (tmp_path / name).write_text("x" * size)
    assert run_workload.enforce_output_budget(tmp_path) == ["report.html"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["changes.patch", "hotspot.json"]


def test_the_frameworks_console_scripts_run_with_the_venvs_python():
    script = "#!/usr/bin/python3\nimport sys\nfrom sglang.cli.main import main\nsys.exit(main())\n"
    assert run_workload.rewrite_console_script(script, "/w/venv/bin/python") == (
        "#!/w/venv/bin/python\nimport sys\nfrom sglang.cli.main import main\nsys.exit(main())\n"
    )
    assert run_workload.rewrite_console_script("#!/bin/sh\nexec x\n", "/p") is None
    assert run_workload.rewrite_console_script("\x7fELF", "/p") is None


@pytest.mark.parametrize("image_jit_dir", [None, "/opt/aiter/jit"], ids=["no-image-jit", "image-jit"])
def test_the_images_aiter_keeps_its_jit_dir_and_stack_aiter_builds_in_the_cache(
    tmp_path, monkeypatch, image_jit_dir
):
    workload = make_workload(tmp_path, framework="sglang")
    if image_jit_dir:
        workload.environ["AITER_JIT_DIR"] = image_jit_dir
    monkeypatch.setattr(run_workload.Workload, "run", lambda *args, **kwargs: 0)
    monkeypatch.setattr(run_workload.Workload, "link_console_script", lambda *args: None)
    workload.install("false")
    assert workload.env.get("AITER_JIT_DIR") == image_jit_dir
    monkeypatch.setattr(run_workload, "read_json", lambda path: {"aiter": "c" * 40})
    monkeypatch.setattr(
        run_workload.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "3.5.0")
    )
    workload.install_stack_aiter()
    assert workload.env["AITER_JIT_DIR"] == str(tmp_path / "w/cache/aiter-jit")


def test_the_supervisor_lists_the_files_a_stage_returns():
    listed = subprocess.run(
        [sys.executable, "-I", str(SCRIPTS / "workload/pod/run_workload.py"), "--artifact-names"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    assert tuple(listed) == run_workload.WORKLOAD_ARTIFACT_FILES
    assert set(campaign_manager.CAMPAIGN_ARTIFACT_FILES) < set(campaign_manager.RETURNED_ARTIFACT_FILES)
    assert set(run_workload.WORKLOAD_ARTIFACT_FILES) <= set(campaign_manager.RETURNED_ARTIFACT_FILES)


def test_the_supervisor_drops_to_uid_65534_keeps_the_pods_devices_and_turns_cpu_affinity_off():
    text = RUN_SH.read_text()
    assert "WORKER_UID=65534" in text and "SGLANG_SET_CPU_AFFINITY=0" in text
    assert "HIP_VISIBLE_DEVICES=" not in text and "ROCR_VISIBLE_DEVICES=" not in text
    assert "((gpu_count >= gpus))" in text and "ANTHROPIC" not in text
    assert '"$timeout_bin" -k 120s "${pod_minutes}m"' in text
