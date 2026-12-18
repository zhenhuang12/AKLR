import base64
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
sys.path.insert(0, str(ROOT / "scripts"))
from safe import provision

WORKSPACE = "crusoe-hyperloom-dev"
CONFIG = ROOT / "workflows/shared/safe-mcp.md"
JIT = base64.b64encode(b"one-time configuration").decode()


class Services:
    def __init__(self):
        self.runners = {}
        self.resources = {}
        self.fail_after = None
        self.phase = "in_progress"
        self.runner_status = "online"
        self.runner_errors = []

    def github(self, method, path, body=None):
        if path == "/actions/runners?per_page=100&page=1":
            return {"runners": list(self.runners.values())}
        if path == "/actions/runs/77/attempts/2":
            return {
                "status": self.phase,
                "actor": {"login": "aklr-shepherd[bot]"},
                "head_branch": "main",
                "event": "workflow_dispatch",
                "path": ".github/workflows/shepherd-jit.yml",
            }
        if path == "/actions/runners/generate-jitconfig":
            if self.fail_after == "permission":
                raise provision.GitHubApiError("denied " + JIT, 403)
            assert body["labels"] == [body["name"]]
            runner = {
                "name": body["name"],
                "id": 42,
                "status": "offline",
                "labels": [{"name": body["name"]}],
            }
            self.runners[42] = runner
            return {"runner": runner, "encoded_jit_config": JIT}
        if path == "/actions/runners/42" and method == "GET":
            if self.runner_errors:
                raise provision.GitHubApiError("temporary error", self.runner_errors.pop())
            return self.runners[42]
        if path.startswith("/actions/runners?name="):
            name = path.split("=", 1)[1]
            return {"runners": [r for r in self.runners.values() if r["name"] == name]}
        if method == "DELETE" and path == "/actions/runners/42":
            del self.runners[42]
            return None
        raise AssertionError((method, path))

    def safe(self, method, path, body=None, tolerated=()):
        if path.startswith("/secrets?"):
            return 200, {"items": [r for r in self.resources.values() if "secretId" in r]}
        if path == "/users/self":
            return 200, {"id": "me"}
        if method == "POST":
            key = "secretId" if path == "/secrets" else "workloadId"
            name = body["name"] if path == "/secrets" else body[key]
            self.resources[path + "/" + name] = {**body, key: name, "userId": "me"}
            if path == "/workloads":
                self.runners[42]["status"] = self.runner_status
            if path == self.fail_after:
                raise provision.SafeRequestError("response lost " + JIT)
            return 200, {key: name}
        if path not in self.resources and 404 in tolerated:
            return 404, {"errorCode": "not-found"}
        if method == "DELETE":
            del self.resources[path]
            return 200, None
        if method == "GET" and path in self.resources:
            return 200, self.resources[path]
        raise AssertionError((method, path))


@pytest.fixture
def services(monkeypatch):
    services = Services()
    monkeypatch.setattr(provision.GitHubClient, "request", lambda self, *args: services.github(*args))
    monkeypatch.setattr(
        provision.SafeClient, "request", lambda self, *args, **kwargs: services.safe(*args, **kwargs)
    )
    return services


@pytest.fixture
def env(tmp_path):
    return {
        "GITHUB_REPOSITORY": "AMD-AGI/AKLR",
        "GITHUB_REPOSITORY_ID": "1",
        "GITHUB_RUN_ID": "77",
        "GITHUB_RUN_ATTEMPT": "2",
        "JIT_LABEL": "sjit-1-77-2-112233445566",
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "WORKSPACE": WORKSPACE,
        "GH_TOKEN": "github-test",
        "ACTIONS_TOKEN": "actions-test",
        "SAFE_API_KEY": "safe-test",
    }


def run(command, env):
    return provision.main([command, "--config", str(CONFIG)], env)


def test_one_gpu_with_a_private_registration_and_a_unique_route(services, env, capsys):
    assert run("provision", env) == 0
    label = services.runners[42]["name"]
    secret = services.resources["/secrets/" + label]
    assert secret["workspaceIds"] == [WORKSPACE]
    assert base64.b64decode(secret["params"][0]["jitconfig"]).decode() == JIT
    job = next(value for key, value in services.resources.items() if key.startswith("/workloads/"))
    assert job["workloadId"] != label
    assert job["secrets"] == [{"id": label, "type": "general"}]
    assert job["resources"][0]["gpu"] == "1"
    assert job["pendingTimeout"] == 600 and job["timeout"] == 900 and job["maxRetry"] == 0
    assert job["useWorkspaceStorage"] is False
    script = base64.b64decode(job["entryPoints"][0]).decode()
    assert f"/etc/secrets/{label}/jitconfig" in script
    output = Path(env["GITHUB_OUTPUT"]).read_text()
    assert f"runner_label={label}\n" in output
    assert JIT not in script + output + "".join(capsys.readouterr())


@pytest.mark.parametrize("endpoint", ["/secrets", "/workloads"])
def test_rollback_when_a_create_succeeds_but_the_reply_is_lost(services, env, capsys, endpoint):
    services.fail_after = endpoint
    assert run("provision", env) == 1
    assert not services.resources and not services.runners
    assert JIT not in "".join(capsys.readouterr())


def test_issuer_permission_failure_is_actionable_without_printing_the_reply(services, env, capsys):
    services.fail_after = "permission"
    assert run("provision", env) == 1
    captured = "".join(capsys.readouterr())
    assert "403" in captured and "Administration" in captured and JIT not in captured
    assert not services.resources and not services.runners


def test_cleanup_is_idempotent_and_bound_to_one_attempt(services, env):
    assert run("provision", env) == 0
    env["JIT_LABEL"] = services.runners[42]["name"]
    assert run("cleanup", env | {"GITHUB_RUN_ATTEMPT": "3"}) == 1
    assert len(services.resources) == 2 and services.runners
    assert run("cleanup", env) == run("cleanup", env) == 0
    assert not services.resources and not services.runners


def test_replaying_a_live_request_cannot_replace_or_delete_it(services, env):
    assert run("provision", env) == 0
    assert run("provision", env) == 1
    assert len(services.resources) == 2 and list(services.runners) == [42]


def test_queue_timeout_reclaims_every_resource(monkeypatch, services, env, capsys):
    services.runner_status = "offline"
    clock = iter([0, 1, 721])
    monkeypatch.setattr(provision.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(provision.time, "sleep", lambda seconds: None)
    assert run("provision", env) == 1
    assert not services.resources and not services.runners
    assert "TimeoutError" in capsys.readouterr().err


def test_transient_runner_read_does_not_destroy_a_registered_pod(services, env, monkeypatch):
    services.runner_errors = [503, None]
    monkeypatch.setattr(provision.time, "sleep", lambda seconds: None)
    assert run("provision", env) == 0
    assert len(services.resources) == 2 and list(services.runners) == [42]


@pytest.mark.parametrize("resource", ["secrets", "workloads"])
def test_cleanup_refuses_a_different_safe_owner(services, env, resource):
    assert run("provision", env) == 0
    path = next(key for key in services.resources if key.startswith(f"/{resource}/"))
    services.resources[path]["userId"] = "someone-else"
    assert run("cleanup", env) == 1
    assert path in services.resources


def test_check_only_allows_configured_workspaces_and_creates_fresh_labels(env):
    assert run("check", env | {"WORKSPACE": "outside"}) == 1
    assert not Path(env["GITHUB_OUTPUT"]).exists()
    assert run("check", env) == run("check", env) == 0
    first, second = Path(env["GITHUB_OUTPUT"]).read_text().splitlines()
    assert first != second
    assert all(line.startswith("runner_label=sjit-1-77-2-") for line in (first, second))


def test_sweep_finds_cancelled_attempt_even_after_runner_has_gone(services, env):
    assert run("provision", env) == 0
    services.runners.clear()
    services.runners[7] = {"id": 7, "name": "sjit-999-77-2-112233445566"}
    assert run("sweep", env | {"GITHUB_RUN_ID": "123"}) == 0
    assert len(services.resources) == 2
    services.phase = "completed"
    assert run("sweep", env | {"GITHUB_RUN_ID": "123"}) == 0
    assert not services.resources and list(services.runners) == [7]


def test_sweep_requires_the_exact_runner_label_even_for_a_matching_name(services, env):
    services.phase = "completed"
    runner = {"id": 42, "name": env["JIT_LABEL"], "labels": [{"name": "unrelated"}]}
    services.runners[42] = runner
    assert run("sweep", env) == 0
    assert services.runners == {42: runner}
    runner["labels"] = [{"name": env["JIT_LABEL"]}]
    assert run("sweep", env) == 0
    assert not services.runners
