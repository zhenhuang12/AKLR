import base64
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
SHEPHERD = REPOSITORY / "harness/automations/shepherd"
SCRIPT = SHEPHERD / "scripts/safe_launcher.py"
SAFE_CONFIG = SHEPHERD / "scripts/safe_config.py"
RUNNER_SCRIPT = SHEPHERD / "scripts/run-runner.sh"
CONFIG = SHEPHERD / "workflows/shared/safe-mcp.md"
IMAGE = "registry.example/aiter@sha256:" + "a" * 64
TOKEN, KEY = "ghs_github-token-value", "safe-api-key-value"
REGISTRATION = "ZW5jb2RlZC1qaXQtY29uZmln+/=="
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
      Authorization: "Bearer ${{ secrets.SAFE_API_KEY }}"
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
        "timeout_minutes": 540,
    },
    "limits": {
        "cpu": {"min": 4, "max": 32},
        "memory_gi": {"min": 32, "max": 256},
        "shared_memory_gi": {"min": 8, "max": 64},
        "ephemeral_storage_gi": {"min": 20, "max": 128},
        "timeout_minutes": {"min": 30, "max": 600},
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
        self.workload = {"displayName": f"shepherd-{RUN_ID}-2", "workspaceId": WORKSPACES[0]}
        self.run = {"id": int(RUN_ID), "path": WORKFLOW, "run_attempt": 2, "status": "in_progress"}
        self.answers = {}
        self.made = 0

    def __call__(self, method, url, headers, body):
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
        if method == "POST" and path == "/api/v1/workloads":
            self.made += 1
            return 200, json.dumps({"workloadId": f"w-{self.made}"}).encode()
        if method == "DELETE":
            return 204, b""
        if method == "GET" and path.startswith("/api/v1/workloads/"):
            return 200, json.dumps(self.workload).encode()
        if method == "GET" and "/actions/runs/" in path:
            return 200, json.dumps(self.run).encode()
        if method == "POST" and path.endswith("/cancel"):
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
    for secret in (TOKEN, KEY, REGISTRATION):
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
        "POST /api/v1/workloads",
    ]
    (registered,) = fake.sent("POST", "generate-jitconfig")
    label = registered["body"]["name"]
    nonce = label.removeprefix("shepherd-jit-")
    assert len(nonce) == 12 and int(nonce, 16) >= 0
    assert registered["body"] == {"name": label, "runner_group_id": 1, "labels": [label]}
    assert registered["url"] == f"{GITHUB}/repos/r/r/actions/runners/generate-jitconfig"
    (started,) = fake.sent("POST", "/api/v1/workloads")
    pod = started["body"]
    entry = base64.b64decode(pod.pop("entryPoints")[0]).decode()
    assert entry == f"REGISTRATION='{REGISTRATION}'\n" + RUNNER_SCRIPT.read_text()
    assert pod == {
        "displayName": f"shepherd-{RUN_ID}-2",
        "description": f"run {RUN_ID} attempt 2 of run-on-safe.yml, on runner {label}",
        "workspaceId": WORKSPACES[0],
        "groupVersionKind": {"kind": "PyTorchJob", "version": "v1"},
        "images": [IMAGE],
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
        "timeout": 540 * 60,
    }
    for call in fake.calls:
        to_safe = call["url"].startswith(SAFE)
        assert call["headers"]["Authorization"] == f"Bearer {KEY if to_safe else TOKEN}"
    assert output == f"runner_label={label}\nworkload_id=w-1\n"
    assert said == {
        "runner_label": label,
        "workload_id": "w-1",
        "workload_name": f"shepherd-{RUN_ID}-2",
        "workspace": WORKSPACES[0],
        "cpu": 12,
        "memory_gi": 64,
        "shared_memory_gi": 16,
        "ephemeral_storage_gi": 36,
        "timeout_minutes": 540,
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
    given = inputs(workspace=WORKSPACES[1], timeout_minutes="600", **sizes)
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
    assert started["body"]["timeout"] == 600 * 60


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
        ({"timeout_minutes": 601}, "timeout_minutes 601 is outside limits.timeout_minutes, 30 to 600"),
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
    echoed = {"message": f"refused {REGISTRATION} with {KEY} and {TOKEN}"}
    fake.answers[("POST", "/api/v1/workloads")] = (500, echoed)
    code, _, err, output = provision(launcher, capsys, tmp_path, stack)
    assert code == 1 and output == ""
    assert err.startswith("safe_launcher.py: refused: POST /api/v1/workloads: 500 ")
    assert err.strip().endswith("; removed runner 7") and "***" in err
    assert fake.steps()[-2:] == ["POST /api/v1/workloads", "DELETE /actions/runners/7"]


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
    assert err.strip().endswith("; removed workload w-1; removed runner 7")
    assert fake.steps()[-2:] == ["DELETE /api/v1/workloads/w-1", "DELETE /actions/runners/7"]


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


def test_a_cancel_deletes_the_runs_pod_and_cancels_that_attempt(launcher, fake, capsys, tmp_path):
    calls = [a_cancel(reason="Pending 7 hours"), {**a_cancel(), "type": "cancel-safe-workload"}]
    code, said, _ = cancel(launcher, capsys, tmp_path, calls + [{"type": "noop"}])
    assert code == 0 and said["refused"] == []
    assert (
        fake.steps()
        == [
            "GET /api/v1/workloads/w-9",
            f"GET /actions/runs/{RUN_ID}",
            "DELETE /api/v1/workloads/w-9",
            f"POST /actions/runs/{RUN_ID}/cancel",
        ]
        * 2
    )
    assert said["cancelled"][0] == {
        "workload_id": "w-9",
        "name": f"shepherd-{RUN_ID}-2",
        "workspace": WORKSPACES[0],
        "run_id": RUN_ID,
        "attempt": 2,
        "run": "cancelled",
    }


@pytest.mark.parametrize(
    ("run", "answer", "said"),
    [
        ({"status": "completed"}, None, "had ended"),
        ({"run_attempt": 3}, None, "a later attempt runs"),
        ({}, (409, {"message": "Cannot cancel a workflow run that is completed."}), "had ended"),
    ],
    ids=["completed", "later-attempt", "conflict"],
)
def test_a_cancel_cancels_no_attempt_but_the_pods(launcher, fake, capsys, tmp_path, run, answer, said):
    fake.run = {**fake.run, **run}
    if answer:
        fake.answers[("POST", "/cancel")] = answer
    code, done, _ = cancel(launcher, capsys, tmp_path, [a_cancel()])
    assert code == 0 and done["cancelled"][0]["run"] == said
    assert len(fake.sent("DELETE", "/api/v1/workloads/w-9")) == 1
    assert len(fake.sent("POST", "/cancel")) == (1 if answer else 0)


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
        ({}, None, {"run_attempt": 1}, f"run {RUN_ID} has no attempt 2"),
        ({}, None, {"run_attempt": None}, f"run {RUN_ID} has no attempt 2"),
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


SERVER = "mcp-servers:\n  primus-safe:\n    type: http\n"


@pytest.mark.parametrize(
    "frontmatter",
    [
        "",
        "# no frontmatter\n",
        f"---\n{SERVER}    url: https://safe.example/mcp\n",
        f"---\n{SERVER}    url: http://safe.example/mcp\n---\n",
        f"---\n{SERVER}    url: https://user:pass@safe.example/mcp\n---\n",
        f"---\n{SERVER}    url: https://safe.example:8443/mcp\n---\n",
        f"---\n{SERVER}    url: https://safe.example/mcp?x=1\n---\n",
        f"---\n{SERVER}    url: https://safe.example/mcp#x\n---\n",
        f"---\n{SERVER}    url: https:///mcp\n---\n",
        f"---\n{SERVER}    url: https://safe.example\\@evil.example/\n---\n",
        f"---\n{SERVER}    url: 'https://safe.example/mcp\n---\n",
        f"---\n{SERVER}    url: https://safe.example/mcp\n    url: https://evil.example/mcp\n---\n",
        f"---\n{SERVER}    url: https://safe.example/mcp\n  other:\n    url: https://evil.example/\n---\n",
        f"---\n{SERVER}    url: 'https://safe.example/mcp'\n---\n",
        f"---\n{SERVER}    url: https://safe.example/mcp\n  primus-safe:\n    url: https://evil.example/\n---\n",
        f"---\n{SERVER}    url: https://safe.example/mcp\nmcp-servers:\n  primus-safe:\n    url: https://e.x/\n---\n",
        f"---\n{SERVER}    headers:\n      url: https://safe.example/mcp\n---\n",
        f"---\n{SERVER}    url: >\n      https://safe.example/mcp\n---\n",
        f"---\n{SERVER}    url: ${{{{ secrets.SAFE_URL }}}}\n---\n",
        f"---\n{SERVER}\turl: https://safe.example/mcp\n---\n",
        "---\nprimus-safe:\n  url: https://safe.example/mcp\n---\n",
        "---\nmcp-servers: {primus-safe: {url: https://safe.example/mcp}}\n---\n",
        "---\nmcp-servers:\n  primus-safe: {url: https://safe.example/mcp}\n---\n",
        "---\nmcp-servers:\n  'primus-safe':\n    url: https://safe.example/mcp\n---\n",
    ],
    ids=[
        "none",
        "not-first",
        "unclosed",
        "http",
        "userinfo",
        "port",
        "query",
        "fragment",
        "no-host",
        "backslash",
        "open-quote",
        "two-urls",
        "other-url",
        "quoted",
        "two-servers",
        "two-maps",
        "nested-url",
        "folded",
        "expression",
        "tab",
        "top-level",
        "flow-map",
        "flow-server",
        "quoted-key",
    ],
)
def test_a_frontmatter_that_does_not_name_one_https_origin_for_primus_safe_is_refused(
    safe_config, tmp_path, frontmatter
):
    with pytest.raises(ValueError, match="primus-safe") as refused:
        safe_config.read_resources(a_config(tmp_path, frontmatter))
    assert "user:pass" not in str(refused.value)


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
    assert "RUNNER_ALLOW_RUNASROOT=1 ACTIONS_RUNNER_INPUT_JITCONFIG=${REGISTRATION:?} exec ./run.sh" in text
    assert "--jitconfig" not in text and "safe_launcher.py" in text


def test_one_runner_runs_with_the_registration_and_the_images_path(tmp_path):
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
    path = f"{tools}:/opt/venv/bin:{os.environ['PATH']}"
    script = "REGISTRATION='abc+/='\n" + RUNNER_SCRIPT.read_text()
    env = {**os.environ, "PATH": path, "TMPDIR": str(tmp_path)}
    done = subprocess.run(["sh", "-c", script], env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    root, registration, seen = (tmp_path / "seen").read_text().split()
    assert (root, registration) == ("1", "abc+/=") and f"{tools}:/opt/venv/bin:" in seen
