import base64
import datetime
import importlib.util
import json
import os
import ssl
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml

REPOSITORY = Path(__file__).resolve().parents[3]
SHEPHERD = REPOSITORY / "harness/automations/shepherd"
SCRIPT = SHEPHERD / "scripts/safe_launcher.py"
SAFE_CONFIG = SHEPHERD / "scripts/safe_config.py"
RUNNER_SCRIPT = SHEPHERD / "scripts/run-runner.sh"
CONFIG = REPOSITORY / ".github/workflows/shared/safe-mcp.md"
RUN_ON_SAFE = REPOSITORY / ".github/workflows/shared/run-on-safe.md"
IMAGE = "registry.example/aiter@sha256:" + "a" * 64
TOKEN, KEY = "ghs_github-token-value", "safe-api-key-value"
REGISTRATION = "ZW5jb2RlZC1qaXQtY29uZmln+/=="
STORED = base64.b64encode(REGISTRATION.encode()).decode()
GITHUB = "https://api.github.example"
SAFE = "https://global.primus-safe.amd.com/api/v1"
WORKSPACES = ["crusoe-hyperloom-dev", "crusoe-primus-turbo-dev"]
RUN_ID = "123456789"
WORKFLOW = ".github/workflows/run-on-safe.yml"
FRONTMATTER = """---
mcp-servers:
  primus-safe:
    type: http
    url: https://global.primus-safe.amd.com/api/v1/safe-mcp/mcp
    headers:
      Authorization: "Bearer ${{ secrets.SHEPHERD_SAFE_API_KEY }}"
    allowed:
      - workspace_list
---
"""
RESOURCES = {
    "max_concurrent": 32,
    "allowed_workspaces": WORKSPACES,
    "defaults": {
        "cpu": 12,
        "memory_gi": 64,
        "shared_memory_gi": 16,
        "ephemeral_storage_gi": 36,
        "timeout_minutes": 360,
    },
    "limits": {
        "cpu": {"min": 4, "max": 32},
        "memory_gi": {"min": 32, "max": 256},
        "shared_memory_gi": {"min": 8, "max": 64},
        "ephemeral_storage_gi": {"min": 20, "max": 128},
        "timeout_minutes": {"min": 30, "max": 360},
    },
}


def a_page(frontmatter=FRONTMATTER, resources=None, before=""):
    resources = RESOURCES if resources is None else resources
    block = json.dumps(resources, indent=2)
    return f"{frontmatter}\nPrimus-SaFE.\n{before}\n## Resource configuration\n\n```json\n{block}\n```\n"


def a_config(tmp_path, frontmatter=FRONTMATTER, **more):
    path = tmp_path / "safe-mcp.md"
    path.write_text(a_page(frontmatter, {**RESOURCES, **more}))
    return path


@pytest.fixture
def safe_config():
    spec = importlib.util.spec_from_file_location("safe_config_under_test", SAFE_CONFIG)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def launcher():
    spec = importlib.util.spec_from_file_location("safe_launcher", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Fake:
    """GitHub's and Primus-SaFE's APIs, as far as the launcher calls them."""

    def __init__(self):
        self.calls = []
        self.listed = {workspace: [] for workspace in WORKSPACES}
        self.workload = {
            "displayName": f"shepherd-{RUN_ID}-2",
            "workspaceId": WORKSPACES[0],
            "phase": "Pending",
            "creationTime": "2020-01-01T00:00:00",
            "startTime": "",
            "pods": [],
        }
        self.run = {"id": int(RUN_ID), "path": WORKFLOW, "run_attempt": 2, "status": "in_progress"}
        self.jobs = [
            {"name": "provision", "status": "completed", "conclusion": "success", "runner_name": "r"},
            {"name": "execute", "status": "queued", "conclusion": None, "runner_name": None},
        ]
        self.cancel_ends_run = True
        self.answers = {}
        self.made = 0
        self.secret = None

    def __call__(self, method, url, headers, body, opener=None):
        parts = urlsplit(url)
        sent = json.loads(body) if body else None
        self.calls.append(
            {"method": method, "url": url, "path": parts.path, "headers": headers, "body": sent}
        )
        for (verb, end), answer in self.answers.items():
            if verb == method and parts.path.endswith(end):
                if isinstance(answer, Exception):
                    raise answer
                status, said = answer
                return status, said if isinstance(said, bytes) else json.dumps(said).encode()
        return self.answer(method, parts.path, parse_qs(parts.query))

    def answer(self, method, path, query):
        if method == "GET" and path == "/api/v1/workloads":
            items = self.listed[query["workspaceId"][0]]
            offset, limit = int(query["offset"][0]), int(query["limit"][0])
            page = items[offset : offset + limit]
            return 200, json.dumps({"totalCount": len(items), "items": page}).encode()
        if method == "POST" and path.endswith("/actions/runners/generate-jitconfig"):
            return 201, json.dumps({"runner": {"id": 7}, "encoded_jit_config": REGISTRATION}).encode()
        if method == "POST" and path == "/api/v1/secrets":
            named = "{name}" if self.secret is None else self.secret
            return 200, json.dumps({"secretId": named.format(name=self.calls[-1]["body"]["name"])}).encode()
        if method == "POST" and path == "/api/v1/workloads":
            self.made += 1
            return 200, json.dumps({"workloadId": f"w-{self.made}"}).encode()
        if method == "DELETE":
            return 204, b""
        if method == "GET" and path.startswith("/api/v1/workloads/"):
            return 200, json.dumps(self.workload).encode()
        if method == "GET" and path.endswith("/jobs"):
            return 200, json.dumps({"total_count": len(self.jobs), "jobs": self.jobs}).encode()
        if method == "GET" and "/actions/runs/" in path:
            return 200, json.dumps(self.run).encode()
        if method == "POST" and path.endswith("/cancel"):
            if self.cancel_ends_run:
                self.run = {**self.run, "status": "completed", "conclusion": "cancelled"}
            return 202, b"{}"
        raise AssertionError(f"unexpected {method} {path}")

    def sent(self, method, end=""):
        return [call for call in self.calls if call["method"] == method and call["path"].endswith(end)]

    def steps(self):
        return [f"{call['method']} {call['path'].split('/r/r', 1)[-1]}" for call in self.calls]


@pytest.fixture
def fake(launcher, monkeypatch):
    fake = Fake()
    monkeypatch.setattr(launcher, "send", fake)
    return fake


@pytest.fixture
def stack(tmp_path):
    path = tmp_path / "stack.json"
    path.write_text(json.dumps({"aiter_image": IMAGE}))
    return path


def environment(**more):
    return {
        "GITHUB_API_URL": GITHUB,
        "GITHUB_REPOSITORY": "r/r",
        "GITHUB_RUN_ID": RUN_ID,
        "GITHUB_RUN_ATTEMPT": "2",
        "GH_TOKEN": TOKEN,
        "SAFE_API_KEY": KEY,
        **more,
    }


def inputs(**more):
    """run-on-safe.yml's inputs as toJSON(inputs) gives them: what the launcher does not read included."""
    targets = [{"schema": "aklr/x/impls/flydsl/abc.json", "points": None, "mode": "new"}]
    return {
        "task": "optimize-and-deliver-kernels",
        "issue": "5",
        "workspace": WORKSPACES[0],
        "payload": json.dumps({"model": "claude-opus-5-5", "targets": targets}),
        **more,
    }


def provision(launcher, capsys, tmp_path, stack, given=None, config=None, **env):
    config = config or a_config(tmp_path)
    output = tmp_path / "github_output"
    output.write_text("")
    environ = environment(**{"GITHUB_OUTPUT": str(output), **env})
    environ.setdefault("SHEPHERD_INPUTS", json.dumps(inputs() if given is None else given))
    argv = [
        "provision",
        "--config",
        str(config),
        "--stack",
        str(stack),
        "--runner-script",
        str(RUNNER_SCRIPT),
    ]
    code = launcher.main(argv, environ)
    printed = capsys.readouterr()
    for secret in (TOKEN, KEY, REGISTRATION, STORED):
        assert secret not in printed.out + printed.err + output.read_text()
    said = json.loads(printed.out) if printed.out.strip() else None
    return code, said, printed.err, output.read_text()


def cancel(launcher, capsys, tmp_path, items, config=None, **env):
    config = config or a_config(tmp_path)
    output = tmp_path / "agent_output.json"
    output.write_text(json.dumps({"items": items}))
    argv = ["cancel", "--config", str(config), "--agent-output", str(output)]
    code = launcher.main(argv, environment(**env))
    printed = capsys.readouterr()
    for secret in (TOKEN, KEY):
        assert secret not in printed.out + printed.err
    said = json.loads(printed.out) if printed.out.strip() else None
    return code, said, printed.err


def test_a_provision_registers_a_runner_and_starts_the_runs_pod_with_it(
    launcher, fake, capsys, tmp_path, stack
):
    code, said, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 0, err
    assert fake.steps() == [
        "GET /api/v1/workloads",
        "GET /api/v1/workloads",
        "POST /actions/runners/generate-jitconfig",
        "POST /api/v1/secrets",
        "POST /api/v1/workloads",
    ]
    (registered,) = fake.sent("POST", "generate-jitconfig")
    label = registered["body"]["name"]
    nonce = label.removeprefix("shepherd-jit-")
    assert len(nonce) == 12 and int(nonce, 16) >= 0
    assert registered["body"] == {"name": label, "runner_group_id": 1, "labels": [label]}
    assert registered["url"] == f"{GITHUB}/repos/r/r/actions/runners/generate-jitconfig"
    (stored,) = fake.sent("POST", "/api/v1/secrets")
    assert stored["body"] == {
        "name": label,
        "type": "general",
        "workspaceIds": [WORKSPACES[0]],
        "params": [{"jitconfig": STORED}],
    }
    (started,) = fake.sent("POST", "/api/v1/workloads")
    pod = started["body"]
    entry = base64.b64decode(pod.pop("entryPoints")[0]).decode()
    assert entry == f"JIT_FILE='/etc/secrets/{label}/jitconfig'\n" + RUNNER_SCRIPT.read_text()
    assert pod == {
        "displayName": f"shepherd-{RUN_ID}-2",
        "description": f"run {RUN_ID} attempt 2 of run-on-safe.yml, on runner {label}",
        "workspaceId": WORKSPACES[0],
        "groupVersionKind": {"kind": "PyTorchJob", "version": "v1"},
        "images": [IMAGE],
        "secrets": [{"id": label, "type": "general"}],
        "resources": [
            {
                "replica": 1,
                "gpu": "1",
                "cpu": "12",
                "memory": "64Gi",
                "sharedMemory": "16Gi",
                "ephemeralStorage": "36Gi",
            }
        ],
        "timeout": 360 * 60,
    }
    for call in fake.calls:
        to_safe = call["url"].startswith(SAFE)
        assert call["headers"]["Authorization"] == f"Bearer {KEY if to_safe else TOKEN}"
    assert output == f"runner_label={label}\nworkload_id=w-1\nsecret_id={label}\n"
    assert said == {
        "runner_label": label,
        "workload_id": "w-1",
        "secret_id": label,
        "workload_name": f"shepherd-{RUN_ID}-2",
        "workspace": WORKSPACES[0],
        "cpu": 12,
        "memory_gi": 64,
        "shared_memory_gi": 16,
        "ephemeral_storage_gi": 36,
        "timeout_minutes": 360,
    }


@pytest.mark.parametrize(
    "sizes",
    [
        {"cpu": 16, "memory_gi": "128", "shared_memory_gi": 32.0},
        {"cpu": "16", "memory_gi": 128, "shared_memory_gi": "32", "ephemeral_storage_gi": None},
        {"cpu": "16", "memory_gi": "128.0", "shared_memory_gi": "32", "ephemeral_storage_gi": ""},
    ],
    ids=["numbers", "strings-null", "strings-empty"],
)
def test_the_pod_is_sized_as_the_inputs_give_and_by_the_defaults_for_what_they_omit(
    launcher, fake, capsys, tmp_path, stack, sizes
):
    given = inputs(workspace=WORKSPACES[1], timeout_minutes="300", **sizes)
    code, said, err, _ = provision(launcher, capsys, tmp_path, stack, given)
    assert code == 0, err
    (started,) = fake.sent("POST", "/api/v1/workloads")
    assert started["body"]["workspaceId"] == WORKSPACES[1]
    assert started["body"]["resources"] == [
        {
            "replica": 1,
            "gpu": "1",
            "cpu": "16",
            "memory": "128Gi",
            "sharedMemory": "32Gi",
            "ephemeralStorage": "36Gi",
        }
    ]
    assert started["body"]["timeout"] == 300 * 60


@pytest.mark.parametrize(
    ("given", "reason"),
    [
        ({"workspace": "elsewhere"}, "workspace 'elsewhere' is not one of allowed_workspaces"),
        ({"workspace": None}, "workspace None is not one of allowed_workspaces"),
        ({"cpu": 0}, "cpu 0 is outside limits.cpu, 4 to 32"),
        ({"cpu": "0"}, "cpu 0 is outside limits.cpu, 4 to 32"),
        ({"cpu": 3}, "cpu 3 is outside limits.cpu, 4 to 32"),
        ({"cpu": 33}, "cpu 33 is outside limits.cpu, 4 to 32"),
        ({"memory_gi": -64}, "memory_gi -64 is outside limits.memory_gi, 32 to 256"),
        ({"timeout_minutes": 361}, "timeout_minutes 361 is outside limits.timeout_minutes, 30 to 360"),
        ({"cpu": True}, "cpu True is not a whole number"),
        ({"cpu": 12.5}, "cpu 12.5 is not a whole number"),
        ({"cpu": "twelve"}, "cpu 'twelve' is not a whole number"),
        ({"cpu": "inf"}, "cpu 'inf' is not a whole number"),
        ({"cpu": [12]}, "cpu [12] is not a whole number"),
    ],
    ids=lambda value: None,
)
def test_inputs_outside_the_config_start_nothing(launcher, fake, capsys, tmp_path, stack, given, reason):
    code, said, err, output = provision(launcher, capsys, tmp_path, stack, inputs(**given))
    assert code == 1 and said is None and output == ""
    assert err.strip() == f"safe_launcher.py: refused: {reason}"
    assert {call["method"] for call in fake.calls} <= {"GET"}


def test_inputs_that_are_not_an_object_start_nothing(launcher, fake, capsys, tmp_path, stack):
    code, _, err, _ = provision(launcher, capsys, tmp_path, stack, SHEPHERD_INPUTS="[1]")
    assert code == 2 and "SHEPHERD_INPUTS is not a JSON object" in err and fake.calls == []


@pytest.mark.parametrize(
    "missing", ["GH_TOKEN", "SAFE_API_KEY", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_OUTPUT"]
)
def test_a_provision_without_its_environment_says_what_is_missing(
    launcher, fake, capsys, tmp_path, stack, missing
):
    code, said, err, _ = provision(launcher, capsys, tmp_path, stack, **{missing: ""})
    assert code == 2 and said is None and f"needs {missing}" in err and fake.calls == []


@pytest.mark.parametrize(("run_id", "attempt"), [("0", "1"), ("12a", "1"), (RUN_ID, "0"), (RUN_ID, "x")])
def test_a_provision_in_a_run_that_is_not_one_starts_nothing(
    launcher, fake, capsys, tmp_path, stack, run_id, attempt
):
    code, _, err, _ = provision(
        launcher, capsys, tmp_path, stack, GITHUB_RUN_ID=run_id, GITHUB_RUN_ATTEMPT=attempt
    )
    assert code == 2 and "GITHUB_RUN_ID or GITHUB_RUN_ATTEMPT" in err and fake.calls == []


def test_the_pods_that_run_are_counted_in_every_workspace_up_to_max_concurrent(
    launcher, fake, capsys, tmp_path, stack
):
    fake.listed = {
        WORKSPACES[0]: [
            {"displayName": "shepherd-11-1", "phase": "Running"},
            {"displayName": "shepherd-12-1", "phase": "Succeeded"},
            {"displayName": "shepherd-13-2", "phase": "Failed"},
            {"displayName": "someone-else", "phase": "Running"},
        ],
        WORKSPACES[1]: [
            {"displayName": "shepherd-14-1", "phase": "Pending"},
            {"displayName": "shepherd-15-1", "phase": "Stopped"},
            {"displayName": "shepherd-18-1", "phase": "Evicted"},
            {"displayName": "shepherd-x-1", "phase": "Pending"},
            {"displayName": "my-shepherd-16-1", "phase": "Pending"},
        ],
    }
    code, said, err, _ = provision(
        launcher, capsys, tmp_path, stack, config=a_config(tmp_path, max_concurrent=3)
    )
    assert code == 0, err
    fake.calls.clear()
    fake.listed[WORKSPACES[1]].append({"displayName": "shepherd-17-3", "phase": "Running"})
    code, said, err, output = provision(
        launcher, capsys, tmp_path, stack, config=a_config(tmp_path, max_concurrent=3)
    )
    assert code == 1 and output == ""
    assert err.strip() == "safe_launcher.py: refused: 3 pods run, and max_concurrent is 3"
    listed = [parse_qs(urlsplit(call["url"]).query) for call in fake.sent("GET", "/api/v1/workloads")]
    assert listed == [
        {"limit": ["1000"], "offset": ["0"], "workspaceId": [workspace]} for workspace in WORKSPACES
    ]
    assert [call["method"] for call in fake.calls] == ["GET", "GET"]


def test_the_pods_that_run_are_counted_on_every_page_of_a_workspace(launcher, fake, capsys, tmp_path, stack):
    ended = [{"displayName": f"shepherd-{run}-1", "phase": "Succeeded"} for run in range(1, 1001)]
    fake.listed[WORKSPACES[0]] = ended + [{"displayName": "shepherd-2000-1", "phase": "Running"}]
    code, _, err, _ = provision(
        launcher, capsys, tmp_path, stack, config=a_config(tmp_path, max_concurrent=1)
    )
    assert code == 1 and err.strip() == "safe_launcher.py: refused: 1 pods run, and max_concurrent is 1"
    offsets = [
        parse_qs(urlsplit(call["url"]).query)["offset"] for call in fake.sent("GET", "/api/v1/workloads")
    ]
    assert offsets == [["0"], ["1000"], ["0"]]


def test_pods_that_cannot_be_counted_are_not_started(launcher, fake, capsys, tmp_path, stack):
    fake.answers[("GET", "/api/v1/workloads")] = (503, {"message": f"down, {KEY}"})
    code, _, err, _ = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and "could not count the running pods: GET /api/v1/workloads: 503" in err
    assert [call["method"] for call in fake.calls] == ["GET"]


@pytest.mark.parametrize(
    "listed",
    [
        {"totalCount": 1001, "items": [{"displayName": "shepherd-11-1", "phase": "Running"}]},
        {"totalCount": 1, "items": []},
        {"items": []},
        {"totalCount": True, "items": []},
        {"totalCount": 1, "items": None},
        {"totalCount": 0, "items": {}},
        {"totalCount": 1, "items": ["shepherd-11-1"]},
        [],
    ],
    ids=[
        "short-page",
        "no-progress",
        "no-total",
        "bool-total",
        "null-items",
        "map-items",
        "string-item",
        "not-an-object",
    ],
)
def test_a_list_of_pods_that_may_not_be_whole_starts_nothing(launcher, fake, capsys, tmp_path, stack, listed):
    fake.answers[("GET", "/api/v1/workloads")] = (200, listed)
    code, _, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and output == ""
    assert "could not count the running pods: GET /api/v1/workloads: not a whole list of workloads" in err
    assert [call["method"] for call in fake.calls] == ["GET"]


def test_an_empty_list_of_pods_may_have_no_items(launcher, fake, capsys, tmp_path, stack):
    fake.answers[("GET", "/api/v1/workloads")] = (200, {"totalCount": 0, "items": None})
    code, _, err, _ = provision(launcher, capsys, tmp_path, stack)
    assert code == 0, err


def test_the_image_is_the_one_the_stack_pins_by_digest(launcher, fake, capsys, tmp_path):
    unpinned = tmp_path / "unpinned.json"
    unpinned.write_text(json.dumps({"aiter_image": "registry.example/aiter:latest"}))
    code, said, err, _ = provision(launcher, capsys, tmp_path, unpinned)
    assert code == 2 and said is None and "pinned by digest" in err and fake.calls == []


@pytest.mark.parametrize(
    "answer",
    [
        {"runner": {"id": 7}, "encoded_jit_config": "abc'\nrm -rf /;'"},
        {"runner": {"id": 7}, "encoded_jit_config": ""},
        {"runner": {"id": 7}},
    ],
    ids=["shell", "empty", "missing"],
)
def test_a_registration_that_is_not_base64_reaches_no_pod_and_its_runner_is_removed(
    launcher, fake, capsys, tmp_path, stack, answer
):
    fake.answers[("POST", "generate-jitconfig")] = (201, answer)
    code, _, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and output == ""
    assert "is not base64; removed runner 7" in err and "rm -rf" not in err
    assert fake.steps()[-2:] == ["POST /actions/runners/generate-jitconfig", "DELETE /actions/runners/7"]
    assert not fake.sent("POST", "/api/v1/workloads")


def test_a_pod_safe_does_not_start_removes_its_runner(launcher, fake, capsys, tmp_path, stack):
    echoed = {"message": f"refused {REGISTRATION} and {STORED} with {KEY} and {TOKEN}"}
    fake.answers[("POST", "/api/v1/workloads")] = (500, echoed)
    code, _, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and output == ""
    assert err.startswith("safe_launcher.py: refused: POST /api/v1/workloads: 500 ")
    assert err.strip().endswith("; removed runner 7") and "***" in err
    label = fake.sent("POST", "generate-jitconfig")[0]["body"]["name"]
    assert fake.steps()[-3:] == [
        "POST /api/v1/workloads",
        f"DELETE /api/v1/secrets/{label}",
        "DELETE /actions/runners/7",
    ]


@pytest.mark.parametrize("step", ["generate-jitconfig", "/api/v1/secrets"])
def test_a_credential_call_that_fails_says_only_its_status(launcher, fake, capsys, tmp_path, stack, step):
    fake.answers[("POST", step)] = (500, {"message": "echoed credential material"})
    code, _, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and output == "" and "echoed" not in err
    assert f"{step}: 500" in err
    assert not fake.sent("POST", "/api/v1/workloads")


@pytest.mark.parametrize(
    "secret_id",
    ["", "other-secret", "shepherd-jit-000000000000", "../secrets", "SHEPHERD-JIT-x", "x" * 64],
    ids=["empty", "other", "other-nonce", "path", "upper", "long"],
)
def test_a_secret_safe_names_wrongly_reaches_no_pod_and_its_runner_is_removed(
    launcher, fake, capsys, tmp_path, stack, secret_id
):
    fake.secret = secret_id
    code, _, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and output == "" and "SaFE named no secret id" in err
    assert err.strip().endswith("; removed runner 7")
    assert not fake.sent("POST", "/api/v1/workloads") and not fake.sent("DELETE", "/api/v1/secrets")


def test_a_secret_id_may_carry_a_suffix_safe_gives_it(launcher, fake, capsys, tmp_path, stack):
    fake.secret = "{name}-x7k2p"
    code, said, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 0, err
    assert said["secret_id"] == said["runner_label"] + "-x7k2p"
    assert output.endswith(f"secret_id={said['runner_label']}-x7k2p\n")


@pytest.mark.parametrize(
    "workload_id",
    ["", None, 7, "w-1\nrunner_label=shepherd-jit-000000000000", "../workloads", "-w"],
    ids=["empty", "null", "number", "newline", "path", "dash"],
)
def test_a_pod_safe_names_no_workload_id_for_removes_its_runner_and_gives_no_outputs(
    launcher, fake, capsys, tmp_path, stack, workload_id
):
    fake.answers[("POST", "/api/v1/workloads")] = (200, {"workloadId": workload_id})
    code, _, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and output == "" and "SaFE named no workload id" in err
    assert err.strip().endswith("; removed runner 7") and "\nrunner_label" not in err
    assert fake.steps()[-1] == "DELETE /actions/runners/7"


def test_outputs_that_cannot_be_written_remove_the_pod_and_the_runner(
    launcher, fake, capsys, tmp_path, stack
):
    code, _, err, _ = provision(launcher, capsys, tmp_path, stack, GITHUB_OUTPUT=str(tmp_path / "no/such"))
    assert code == 1 and "could not write the outputs" in err
    label = fake.sent("POST", "generate-jitconfig")[0]["body"]["name"]
    assert err.strip().endswith(f"; removed workload w-1; removed secret {label}; removed runner 7")
    assert fake.steps()[-3:] == [
        "DELETE /api/v1/workloads/w-1",
        f"DELETE /api/v1/secrets/{label}",
        "DELETE /actions/runners/7",
    ]


def test_a_started_pod_is_linked_in_the_step_summary(launcher, fake, capsys, tmp_path, stack):
    summary = tmp_path / "summary.md"
    code, said, err, _ = provision(launcher, capsys, tmp_path, stack, GITHUB_STEP_SUMMARY=str(summary))
    assert code == 0, err
    assert summary.read_text() == (
        f"SaFE pod: [{said['workload_id']}]"
        f"(https://global.primus-safe.amd.com/training/detail?id={said['workload_id']})\n"
    )


def test_a_summary_that_cannot_be_written_does_not_fail_or_undo_the_provision(
    launcher, fake, capsys, tmp_path, stack
):
    code, said, err, output = provision(
        launcher, capsys, tmp_path, stack, GITHUB_STEP_SUMMARY=str(tmp_path / "no/such")
    )
    assert code == 0 and said["workload_id"] in output
    assert "could not write the step summary" in err
    assert not fake.sent("DELETE")


def test_what_could_not_be_undone_is_said(launcher, fake, capsys, tmp_path, stack):
    fake.answers[("POST", "/api/v1/workloads")] = (500, b"")
    fake.answers[("DELETE", "/actions/runners/7")] = (500, b"gone wrong")
    code, _, err, _ = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and err.strip().endswith(
        "; could not remove runner 7: DELETE /repos/r/r/actions/runners/7: 500 gone wrong"
    )


def test_no_key_or_registration_is_printed_whatever_fails(launcher, fake, capsys, tmp_path, stack):
    fake.answers[("POST", "generate-jitconfig")] = OSError(f"connection reset for {TOKEN}")
    code, _, err, _ = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and err.strip() == (
        "safe_launcher.py: refused: POST /repos/r/r/actions/runners/generate-jitconfig: connection reset for ***"
    )


def a_cancel(**more):
    return {"type": "cancel_safe_workload", "workload_id": "w-9", "run_id": RUN_ID, "attempt": "2", **more}


ONE_CANCEL = [
    "GET /api/v1/workloads/w-9",
    f"GET /actions/runs/{RUN_ID}",
    f"GET /actions/runs/{RUN_ID}/attempts/2/jobs",
    f"POST /actions/runs/{RUN_ID}/cancel",
    f"GET /actions/runs/{RUN_ID}",
    f"GET /actions/runs/{RUN_ID}/attempts/2/jobs",
    "GET /api/v1/workloads/w-9",
    "DELETE /api/v1/workloads/w-9",
]


def hours_ago(hours):
    when = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=hours)
    return when.strftime("%Y-%m-%dT%H:%M:%S")


def test_a_cancel_cancels_the_attempt_and_deletes_its_pod_once_the_run_has_ended(
    launcher, fake, capsys, tmp_path
):
    calls = [a_cancel(reason="Pending 7 hours"), {**a_cancel(), "type": "cancel-safe-workload"}]
    code, said, _ = cancel(launcher, capsys, tmp_path, calls[:1] + [{"type": "noop"}])
    assert code == 0 and said["refused"] == []
    assert fake.steps() == ONE_CANCEL
    listed = fake.sent("GET", "/jobs")[0]
    assert parse_qs(urlsplit(listed["url"]).query) == {"per_page": ["100"]}
    assert said["cancelled"] == [
        {
            "workload_id": "w-9",
            "name": f"shepherd-{RUN_ID}-2",
            "workspace": WORKSPACES[0],
            "run_id": RUN_ID,
            "attempt": 2,
            "run": "cancelled",
        }
    ]
    fake.calls.clear()
    code, said, _ = cancel(launcher, capsys, tmp_path, calls[1:])
    assert code == 0 and said["cancelled"][0]["run"] == "had ended"
    assert not fake.sent("POST", "/cancel") and len(fake.sent("DELETE")) == 1


@pytest.mark.parametrize(
    "workload",
    [
        {"phase": "Pending", "creationTime": hours_ago(6.1)},
        {"phase": "Pending", "creationTime": "2020-01-01T00:00:00Z"},
        {"phase": "Pending", "creationTime": hours_ago(6.1) + "+00:00"},
        {"phase": "Failed", "creationTime": hours_ago(0.1), "startTime": hours_ago(0.05)},
        {"phase": "Evicted", "startTime": hours_ago(1)},
    ],
    ids=["pending-6h-short", "pending-z", "pending-offset", "failed", "evicted"],
)
def test_a_pod_pending_6_hours_failed_or_evicted_may_be_cancelled(launcher, fake, capsys, tmp_path, workload):
    fake.workload = {**fake.workload, **workload}
    code, said, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 0 and said["refused"] == []
    assert fake.steps() == ONE_CANCEL


@pytest.mark.parametrize(
    ("workload", "why"),
    [
        ({"phase": "Pending", "creationTime": hours_ago(5.9)}, "Pending for less than 6 hours"),
        ({"phase": "Pending", "creationTime": hours_ago(7) + "-02:00"}, "Pending for less than 6 hours"),
        ({"phase": "Pending", "startTime": hours_ago(7)}, "started"),
        ({"phase": "Pending", "creationTime": "yesterday"}, "no creationTime"),
        ({"phase": "Pending", "creationTime": None}, "no creationTime"),
        ({"phase": "Running"}, "is Running"),
        ({"phase": "Running", "pods": [{"phase": "Failed", "failedMessage": "Evicted"}]}, "is Running"),
        ({"phase": "NotReady"}, "is NotReady"),
        ({"phase": "Succeeded"}, "is Succeeded"),
        ({"phase": "Stopped"}, "is Stopped"),
    ],
    ids=lambda value: None,
)
def test_a_pod_that_is_not_stuck_or_failed_is_not_cancelled(launcher, fake, capsys, tmp_path, workload, why):
    fake.workload = {**fake.workload, **workload}
    code, said, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 1 and said["cancelled"] == [] and why in said["refused"][0]["reason"]
    assert not fake.sent("DELETE") and not fake.sent("POST")


@pytest.mark.parametrize(
    "jobs",
    [
        [{"name": "execute", "status": "in_progress", "conclusion": None, "runner_name": "shepherd-jit-x"}],
        [{"name": "execute", "status": "completed", "conclusion": "failure", "runner_name": "x"}],
        [{"name": "execute", "status": "queued", "conclusion": None, "runner_name": "shepherd-jit-x"}],
        [{"name": "execute", "status": "queued", "conclusion": None, "runner_id": 5}],
        [{"name": "execute", "status": "queued", "steps": [{"status": "in_progress"}]}],
        [{"name": "provision", "status": "completed", "conclusion": "success", "runner_name": "r"}],
        [{"name": "execute", "status": "queued"}, {"name": "execute", "status": "queued"}],
    ],
    ids=["running", "ran", "taken", "runner-id", "stepped", "missing", "twice"],
)
def test_an_attempt_whose_campaign_started_or_is_unknown_is_not_cancelled(
    launcher, fake, capsys, tmp_path, jobs
):
    fake.jobs = jobs
    code, said, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 1 and said["cancelled"] == []
    assert "execute" in said["refused"][0]["reason"]
    assert not fake.sent("DELETE") and not fake.sent("POST")


def test_a_list_of_jobs_that_is_not_whole_cancels_nothing(launcher, fake, capsys, tmp_path):
    fake.answers[("GET", "/jobs")] = (200, {"total_count": 9, "jobs": fake.jobs})
    code, said, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 1 and "not a whole list of jobs" in said["refused"][0]["reason"]
    assert not fake.sent("DELETE") and not fake.sent("POST")


def test_an_unstarted_campaign_cancelled_before_it_ran_may_have_its_pod_deleted(
    launcher, fake, capsys, tmp_path
):
    fake.run = {**fake.run, "status": "completed", "conclusion": "cancelled"}
    fake.jobs = [{"name": "execute", "status": "completed", "conclusion": "cancelled", "runner_name": None}]
    code, said, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 0 and said["cancelled"][0]["run"] == "had ended"
    assert not fake.sent("POST") and len(fake.sent("DELETE", "/api/v1/workloads/w-9")) == 1


@pytest.mark.parametrize(
    ("run", "reason"),
    [
        ({"run_attempt": 3}, f"run {RUN_ID} has attempt 3 as its latest, not 2"),
        ({"status": "completed", "conclusion": "failure"}, f"run {RUN_ID} ended 'failure', not cancelled"),
    ],
    ids=["later-attempt", "ended-otherwise"],
)
def test_a_run_that_has_moved_on_or_ended_otherwise_keeps_its_pod(
    launcher, fake, capsys, tmp_path, run, reason
):
    fake.run = {**fake.run, **run}
    if run.get("status") == "completed":
        fake.jobs[1] = {**fake.jobs[1], "status": "completed", "conclusion": "cancelled"}
    code, said, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 1 and said["refused"][0]["reason"] == reason
    assert not fake.sent("POST") and not fake.sent("DELETE")


@pytest.mark.parametrize(
    "answer",
    [(202, {}), (409, {"message": "Cannot cancel a workflow run that is completed."})],
    ids=["accepted", "conflict"],
)
def test_a_run_not_yet_ended_after_its_cancel_keeps_its_pod_until_a_later_pass(
    launcher, fake, capsys, tmp_path, answer
):
    fake.cancel_ends_run = False
    fake.answers[("POST", "/cancel")] = answer
    code, said, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 1 and said["cancelled"] == []
    assert "has not ended yet" in said["refused"][0]["reason"]
    assert not fake.sent("DELETE")
    del fake.answers[("POST", "/cancel")]
    fake.run = {**fake.run, "status": "completed", "conclusion": "cancelled"}
    fake.jobs[1] = {**fake.jobs[1], "status": "completed", "conclusion": "cancelled"}
    fake.calls.clear()
    code, said, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 0 and said["cancelled"][0]["run"] == "had ended"
    assert len(fake.sent("DELETE", "/api/v1/workloads/w-9")) == 1


@pytest.mark.parametrize(
    ("after", "reason"),
    [
        ({"run": {"path": ".github/workflows/other.yml"}}, f"run {RUN_ID} is not a run of run-on-safe.yml"),
        ({"run": {"run_attempt": 3}}, "has attempt 3 as its latest, not 2"),
        ({"run": {"conclusion": "success"}}, "ended 'success', not cancelled"),
        ({"jobs": {"runner_name": "shepherd-jit-x"}}, "its job execute has started"),
        ({"workload": {"displayName": f"shepherd-{RUN_ID}-3"}}, "not shepherd-"),
        ({"workload": {"workspaceId": WORKSPACES[1]}}, f"moved to '{WORKSPACES[1]}'"),
        ({"workload": {"workspaceId": "elsewhere"}}, "not one of allowed_workspaces"),
        ({"workload": {"phase": "Running", "startTime": hours_ago(0)}}, "is Running"),
    ],
    ids=["run", "new-attempt", "not-cancelled", "taken", "name", "moved", "workspace", "started"],
)
def test_what_changed_while_the_run_was_cancelled_deletes_nothing(
    launcher, fake, capsys, tmp_path, after, reason
):
    original = fake.answer

    def answer(method, path, query):
        if fake.sent("POST", "/cancel") and method == "GET":
            fake.run = {**fake.run, **after.get("run", {})}
            fake.workload = {**fake.workload, **after.get("workload", {})}
            fake.jobs[1] = {**fake.jobs[1], **after.get("jobs", {})}
        return original(method, path, query)

    fake.answer = answer
    code, said, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 1 and reason in said["refused"][0]["reason"]
    assert len(fake.sent("POST", "/cancel")) == 1 and not fake.sent("DELETE")


def test_one_refused_cancel_does_not_stop_the_others(launcher, fake, capsys, tmp_path):
    code, said, _ = cancel(launcher, capsys, tmp_path, [a_cancel(attempt="x"), a_cancel()])
    assert code == 1 and [entry["call"] for entry in said["refused"]] == [0]
    assert len(said["cancelled"]) == 1 and len(fake.sent("DELETE")) == 1


@pytest.mark.parametrize(
    ("call", "workload", "run", "reason"),
    [
        ({"workload_id": "../workloads"}, None, None, "workload_id '../workloads' is not a workload's id"),
        ({"workload_id": "-x"}, None, None, "workload_id '-x' is not a workload's id"),
        ({"workload_id": 5}, None, None, "workload_id 5 is not a workload's id"),
        ({"run_id": None}, None, None, "run_id None is not a run's id"),
        ({"run_id": "0"}, None, None, "run_id '0' is not a run's id"),
        ({"run_id": "12a"}, None, None, "run_id '12a' is not a run's id"),
        ({"run_id": True}, None, None, "run_id True is not a run's id"),
        ({"attempt": None}, None, None, "attempt None is not a run's attempt"),
        ({"attempt": "0"}, None, None, "attempt '0' is not a run's attempt"),
        ({"attempt": 2}, None, None, "attempt 2 is not a run's attempt"),
        (
            {},
            {"displayName": "training-job", "workspaceId": WORKSPACES[0]},
            None,
            f"workload w-9 is 'training-job', not shepherd-{RUN_ID}-2",
        ),
        (
            {},
            {"displayName": f"shepherd-{RUN_ID}-1", "workspaceId": WORKSPACES[0]},
            None,
            f"workload w-9 is 'shepherd-{RUN_ID}-1', not shepherd-{RUN_ID}-2",
        ),
        (
            {},
            {"displayName": f"shepherd-{RUN_ID}-2", "workspaceId": "elsewhere"},
            None,
            "workload w-9 is in 'elsewhere', not one of allowed_workspaces",
        ),
        (
            {},
            None,
            {"path": ".github/workflows/fortnightly-release.lock.yml"},
            f"run {RUN_ID} is not a run of run-on-safe.yml",
        ),
        ({}, None, {"id": 1}, f"run {RUN_ID} is not a run of run-on-safe.yml"),
        ({}, None, {"run_attempt": 1}, f"run {RUN_ID} has attempt 1 as its latest, not 2"),
        ({}, None, {"run_attempt": None}, f"run {RUN_ID} has attempt None as its latest, not 2"),
    ],
    ids=lambda value: None,
)
def test_a_cancel_deletes_nothing_but_the_pod_of_that_run_attempt(
    launcher, fake, capsys, tmp_path, call, workload, run, reason
):
    fake.workload = workload or fake.workload
    fake.run = {**fake.run, **(run or {})}
    code, said, _ = cancel(launcher, capsys, tmp_path, [a_cancel(**call)])
    assert code == 1 and said == {"cancelled": [], "refused": [{"call": 0, "reason": reason}]}
    assert not fake.sent("DELETE") and not fake.sent("POST")


def test_a_run_github_does_not_know_deletes_nothing(launcher, fake, capsys, tmp_path):
    fake.answers[("GET", f"/actions/runs/{RUN_ID}")] = (404, {"message": "Not Found"})
    code, said, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 1 and said["refused"][0]["reason"].startswith(f"GET /repos/r/r/actions/runs/{RUN_ID}: 404")
    assert not fake.sent("DELETE")


def test_a_staged_cancel_does_nothing(launcher, fake, capsys, tmp_path):
    code, said, _ = cancel(launcher, capsys, tmp_path, [a_cancel()], GH_AW_SAFE_OUTPUTS_STAGED="true")
    assert code == 0 and said == {"cancelled": [{"staged": True, "workload_id": "w-9"}], "refused": []}
    assert fake.calls == []


def test_the_cancel_job_runs_the_launcher_on_a_clean_verdict_with_the_calls_it_counts(launcher):
    front = yaml.safe_load(RUN_ON_SAFE.read_text().split("---\n")[1])
    job = front["safe-outputs"]["jobs"]["cancel-safe-workload"]
    assert job["if"] == "needs.detection.outputs.detection_conclusion == 'success'"
    assert job["max"] == launcher.MOST_CALLS == 32
    required = {name for name, given in job["inputs"].items() if given.get("required")}
    assert required == {"workload_id", "run_id", "attempt"}
    run = " ".join(job["steps"][-1]["run"].split())
    script, config = run.split("python3 -I ", 1)[1].split(" cancel --config ")
    assert (REPOSITORY / script) == SCRIPT and (REPOSITORY / config) == CONFIG and CONFIG.is_file()


@pytest.mark.parametrize("staged", ["true", ""], ids=["staged", "live"])
def test_more_cancels_than_the_job_allows_do_nothing_at_all(launcher, fake, capsys, tmp_path, staged):
    calls = [a_cancel(workload_id=f"w-{place}") for place in range(33)]
    code, said, _ = cancel(launcher, capsys, tmp_path, calls, GH_AW_SAFE_OUTPUTS_STAGED=staged)
    assert code == 1 and said["cancelled"] == [] and len(said["refused"]) == 33
    assert all("33 cancel_safe_workload calls, more than 32" in each["reason"] for each in said["refused"])
    assert fake.calls == []


def test_only_cancel_calls_count_toward_the_most_the_job_allows(launcher, fake, capsys, tmp_path):
    calls = [a_cancel(workload_id=f"w-{place}") for place in range(16)]
    calls += [{**a_cancel(workload_id=f"x-{place}"), "type": "cancel-safe-workload"} for place in range(16)]
    calls += [{"type": "noop", "message": "m"}, {"type": "run_on_safe", "workload_id": "w-0"}] * 8
    code, said, _ = cancel(launcher, capsys, tmp_path, calls, GH_AW_SAFE_OUTPUTS_STAGED="true")
    assert code == 0 and said["refused"] == [] and len(said["cancelled"]) == 32
    assert [each["workload_id"] for each in said["cancelled"]][15:17] == ["w-15", "x-0"]
    assert fake.calls == []


def test_as_many_cancels_as_the_job_allows_are_each_tried(launcher, fake, capsys, tmp_path):
    code, said, _ = cancel(launcher, capsys, tmp_path, [a_cancel()] * 32)
    assert len(said["cancelled"]) + len(said["refused"]) == 32 and len(said["cancelled"]) >= 1
    assert not any("more than 32" in each["reason"] for each in said["refused"])
    assert fake.steps()[: len(ONE_CANCEL)] == ONE_CANCEL


def test_the_launcher_runs_isolated_with_its_config_page_and_nothing_to_cancel(tmp_path):
    output = tmp_path / "agent_output.json"
    output.write_text(json.dumps({"items": [{"type": "noop", "message": "x"}]}))
    done = subprocess.run(
        [sys.executable, "-I", SCRIPT, "cancel", "--config", a_config(tmp_path)],
        env={"PATH": os.environ["PATH"], "GH_AW_AGENT_OUTPUT": str(output)},
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {"cancelled": [], "refused": []}


def test_a_provision_or_cancel_with_a_wrong_config_does_nothing(launcher, fake, capsys, tmp_path, stack):
    config = a_config(tmp_path, "---\nmcp-servers:\n  primus-safe:\n    url: http://safe.example/\n---\n")
    code, said, err, _ = provision(launcher, capsys, tmp_path, stack, config=config)
    assert code == 2 and said is None and "primus-safe" in err and fake.calls == []
    code, said, err = cancel(launcher, capsys, tmp_path, [a_cancel()], config)
    assert code == 2 and said is None and "primus-safe" in err and fake.calls == []


def test_the_shepherds_safe_mcp_page_gives_the_pods_resources_and_safes_origin(safe_config):
    config = safe_config.read_resources(CONFIG)
    assert config == {**RESOURCES, "url": "https://global.primus-safe.amd.com"}


def test_a_json_block_is_the_first_of_the_page_or_of_its_section(safe_config, tmp_path):
    path = tmp_path / "page.md"
    path.write_text(
        '# Page\n\n```json\n{"first": 1}\n```\n\n## Other\n\n```json\n{"other": 2}\n```\n'
        '\n## Wanted\n\ntext\n\n```json\n{"wanted": 3}\n```\n\n```json\n{"later": 4}\n```\n'
        "\n## Empty\n\nno block\n\n## Last\n\n```json\n{}\n```\n"
    )
    assert safe_config.json_block(path) == {"first": 1}
    assert safe_config.json_block(path, "Wanted") == {"wanted": 3}
    with pytest.raises(ValueError, match="has no json block in 'Empty'"):
        safe_config.json_block(path, "Empty")
    with pytest.raises(ValueError, match="has no json block in 'Missing'"):
        safe_config.json_block(path, "Missing")


def test_the_resource_configuration_is_read_as_the_page_gives_it_with_safes_origin(safe_config, tmp_path):
    path = tmp_path / "safe-mcp.md"
    path.write_text(a_page(FRONTMATTER.replace("global.primus-safe", "Global.Primus-SaFE"), {"defaults": {}}))
    assert safe_config.read_resources(path) == {"defaults": {}, "url": "https://global.primus-safe.amd.com"}
    path.write_text(a_page(resources={"url": "https://evil.example"}))
    with pytest.raises(ValueError, match="not an object without a url"):
        safe_config.read_resources(path)


@pytest.mark.parametrize(
    ("change", "wrong"),
    [
        ({"max_concurrent": 0}, "max_concurrent is not a whole number of at least 1"),
        ({"max_concurrent": True}, "max_concurrent is not a whole number of at least 1"),
        ({"allowed_workspaces": []}, "allowed_workspaces is not a list of workspaces"),
        ({"allowed_workspaces": ["a", ""]}, "allowed_workspaces is not a list of workspaces"),
        ({"kind": "Deployment"}, "has keys it should not: kind"),
        ({"limits": {"gpu": {"min": 1, "max": 1}}}, "limits has keys it should not: gpu"),
        ({"limits": {"cpu": {"min": 8, "max": 4}}}, "limits.cpu is not {min, max} of whole numbers"),
        ({"limits": {"cpu": None}}, "limits.cpu is not {min, max} of whole numbers"),
        ({"defaults": {"cpu": 64}}, "defaults.cpu is not a whole number within limits.cpu"),
        ({"defaults": {"cpu": 12.0}}, "defaults.cpu is not a whole number within limits.cpu"),
        ({"defaults": {"gpu": 1}}, "defaults has keys it should not: gpu"),
        ({"defaults": []}, "defaults or limits is not an object"),
    ],
    ids=lambda value: None,
)
def test_a_resource_configuration_that_is_not_whole_is_refused(launcher, tmp_path, change, wrong):
    for name in ("limits", "defaults"):
        if isinstance(change.get(name), dict):
            change = {name: {**RESOURCES[name], **change[name]}}
    with pytest.raises(ValueError, match=wrong):
        launcher.read_config(a_config(tmp_path, **change))


def test_a_page_without_its_resource_configuration_is_refused(safe_config, tmp_path):
    path = tmp_path / "safe-mcp.md"
    path.write_text(FRONTMATTER + '\n```json\n{"max_concurrent": 1}\n```\n')
    with pytest.raises(ValueError, match="has no json block in 'Resource configuration'"):
        safe_config.read_resources(path)


def test_a_pod_runs_one_runner_as_the_image_has_it_and_asks_github_for_nothing_but_the_runner():
    text = RUNNER_SCRIPT.read_text()
    assert subprocess.run(["sh", "-n", RUNNER_SCRIPT]).returncode == 0
    assert "pipefail" not in text and "[[" not in text
    assert "gh api" not in text and "api.github.com" not in text and "generate-jitconfig" not in text
    assert "docker" not in text and "env -i" not in text and "PATH=" not in text and "shared_nfs" not in text
    assert "sha256sum -c" in text and "tar --no-same-owner -xzf runner.tgz" in text
    assert "REGISTRATION" not in text and "--jitconfig" not in text and "safe_launcher.py" in text


def a_runner_pack(tmp_path):
    """A runner release whose run.sh writes what it was given, and the tools that fetch it."""
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "run.sh").write_text(
        f'#!/bin/bash\n{{ echo "$RUNNER_ALLOW_RUNASROOT"; echo "$ACTIONS_RUNNER_INPUT_JITCONFIG"; echo "$PATH"; }} > {tmp_path}/seen\n'
    )
    (pack / "run.sh").chmod(0o755)
    subprocess.run(["tar", "-czf", tmp_path / "runner.tgz", "-C", pack, "."], check=True)
    tools = tmp_path / "bin"
    tools.mkdir()
    (tools / "curl").write_text(
        f'#!/bin/bash\nwhile [[ $1 != -o ]]; do shift; done\ncp {tmp_path}/runner.tgz "$2"\n'
    )
    (tools / "sha256sum").write_text("#!/bin/bash\ncat > /dev/null\n")
    for tool in tools.iterdir():
        tool.chmod(0o755)
    return tools


def a_mounted_secret(tmp_path, text="abc+/=\n"):
    """A SaFE secret mounted as Kubernetes mounts one: every directory and file readable by anyone."""
    secrets = tmp_path / "etc/secrets"
    (secrets / "shepherd-jit-0123456789ab").mkdir(parents=True)
    jit = secrets / "shepherd-jit-0123456789ab/jitconfig"
    jit.write_text(text)
    secrets.chmod(0o755)
    return secrets, jit


def run_runner(tmp_path, tools, jit):
    path = f"{tools}:/opt/venv/bin:{os.environ['PATH']}"
    script = f"JIT_FILE='{jit}'\n" + RUNNER_SCRIPT.read_text()
    env = {**os.environ, "PATH": path, "TMPDIR": str(tmp_path)}
    return subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True), path


def test_one_runner_runs_with_the_registration_its_secret_holds_kept_to_root(tmp_path):
    tools = a_runner_pack(tmp_path)
    secrets, jit = a_mounted_secret(tmp_path)
    done, _ = run_runner(tmp_path, tools, jit)
    assert done.returncode == 0, done.stderr
    assert secrets.stat().st_mode & 0o777 == 0o700
    root, registration, seen = (tmp_path / "seen").read_text().split()
    assert (root, registration) == ("1", "abc+/=") and f"{tools}:/opt/venv/bin:" in seen


@pytest.mark.parametrize("broken", ["unrestricted", "missing", "empty"])
def test_a_runner_whose_secret_cannot_be_kept_to_root_or_read_does_not_start(tmp_path, monkeypatch, broken):
    tools = a_runner_pack(tmp_path)
    secrets, jit = a_mounted_secret(tmp_path, "" if broken == "empty" else "abc+/=\n")
    if broken == "missing":
        jit.unlink()
    if broken == "unrestricted":
        (tools / "chmod").write_text("#!/bin/sh\nexit 1\n")
        (tools / "chmod").chmod(0o755)
    done, _ = run_runner(tmp_path, tools, jit)
    assert done.returncode != 0 and not (tmp_path / "seen").exists()
    assert "abc+/=" not in done.stdout + done.stderr


def cleanup(launcher, capsys, tmp_path, config=None, **env):
    config = config or a_config(tmp_path)
    environ = {"SAFE_API_KEY": KEY, "SECRET_ID": "shepherd-jit-0123456789ab", **env}
    code = launcher.main(["cleanup", "--config", str(config)], environ)
    printed = capsys.readouterr()
    assert KEY not in printed.out + printed.err
    return code, json.loads(printed.out) if printed.out.strip() else None, printed.err


@pytest.mark.parametrize(
    ("secret_id", "answer", "said"),
    [
        ("shepherd-jit-0123456789ab", None, "removed"),
        ("shepherd-jit-0123456789ab-x7k2p", None, "removed"),
        ("shepherd-jit-0123456789ab", (404, {"message": "not found"}), "absent"),
    ],
    ids=["removed", "suffixed", "gone"],
)
def test_a_cleanup_removes_the_runs_secret_with_safes_key_alone(
    launcher, fake, capsys, tmp_path, secret_id, answer, said
):
    if answer:
        fake.answers[("DELETE", "/api/v1/secrets/" + secret_id)] = answer
    code, done, err = cleanup(launcher, capsys, tmp_path, SECRET_ID=secret_id)
    assert code == 0, err
    assert done == {"secret_id": secret_id, "secret": said}
    (removed,) = fake.calls
    assert removed["method"] == "DELETE" and removed["url"] == f"{SAFE}/secrets/{secret_id}"
    assert removed["headers"]["Authorization"] == f"Bearer {KEY}"


def test_a_cleanup_safe_refuses_says_only_its_status(launcher, fake, capsys, tmp_path):
    fake.answers[("DELETE", "/api/v1/secrets/shepherd-jit-0123456789ab")] = (500, {"message": "echo"})
    code, done, err = cleanup(launcher, capsys, tmp_path)
    assert code == 1 and done is None and "500" in err and "echo" not in err


@pytest.mark.parametrize(
    "secret_id",
    [
        "",
        "other",
        "shepherd-jit-0123",
        "shepherd-jit-0123456789ab/../x",
        "shepherd-jit-0123456789AB",
        "x" * 64,
    ],
    ids=["empty", "other", "short", "path", "upper", "long"],
)
def test_a_cleanup_removes_no_secret_but_a_runners(launcher, fake, capsys, tmp_path, secret_id):
    code, done, err = cleanup(launcher, capsys, tmp_path, SECRET_ID=secret_id)
    assert code == 2 and done is None and "SECRET_ID" in err and fake.calls == []


def test_a_cleanup_needs_no_github_token(launcher, fake, capsys, tmp_path):
    code, _, err = cleanup(launcher, capsys, tmp_path, SAFE_API_KEY="")
    assert code == 2 and "needs SAFE_API_KEY" in err and fake.calls == []


class Hello(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.endswith("/moved"):
            self.send_response(302)
            self.send_header("Location", "/api/v1/hello")
            self.end_headers()
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"ok": true}')

    def log_message(self, *args):
        pass


@pytest.fixture
def private_tls(tmp_path):
    made = subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=127.0.0.1"]
        + ["-addext", "subjectAltName=IP:127.0.0.1", "-keyout", "key.pem", "-out", "ca.pem"],
        cwd=tmp_path,
        capture_output=True,
    )
    assert made.returncode == 0, made.stderr
    server = ThreadingHTTPServer(("127.0.0.1", 0), Hello)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(tmp_path / "ca.pem", tmp_path / "key.pem")
    server.socket = tls.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"https://127.0.0.1:{server.server_address[1]}", (tmp_path / "ca.pem").read_text()
    server.shutdown()


def test_a_safe_whose_certificate_a_private_ca_signed_is_trusted_with_that_ca_and_github_never_is(
    launcher, private_tls
):
    origin, ca = private_tls
    environ = {"GITHUB_REPOSITORY": "r/r", "GH_TOKEN": TOKEN, "SAFE_API_KEY": KEY, "GITHUB_API_URL": origin}
    apis = launcher.Apis({"url": origin}, environ)
    with pytest.raises(launcher.Refused, match="CERTIFICATE_VERIFY_FAILED"):
        apis.safe("GET", "/hello")
    apis = launcher.Apis({"url": origin}, {**environ, "SHEPHERD_SAFE_CA": ca})
    assert apis.safe("GET", "/hello") == (200, {"ok": True})
    # The CA is SaFE's alone: GitHub keeps the system's trust, and neither follows a redirect.
    with pytest.raises(launcher.Refused, match="CERTIFICATE_VERIFY_FAILED"):
        apis.github("GET", "/hello")
    with pytest.raises(launcher.Refused, match=": 302"):
        apis.safe("GET", "/moved")
    with pytest.raises(ValueError, match="SHEPHERD_SAFE_CA"):
        launcher.Apis({"url": origin}, {**environ, "SHEPHERD_SAFE_CA": "not a certificate"})
