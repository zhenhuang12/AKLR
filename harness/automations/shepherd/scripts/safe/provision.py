"""Allocate a disposable SaFE PyTorchJob for the Shepherd JIT smoke workflow."""

import argparse
import base64
import os
import re
import secrets
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from github.api import GitHubApiError, GitHubClient
from github.run_on_safe import RUN_ATTEMPT_PATTERN, RUN_ID_PATTERN

from safe import config, workload
from safe.client import SafeClient, SafeRequestError, SafeTransientError

ROOT = Path(__file__).resolve().parents[5]
RUNNERS = "/actions/runners"
START_SECONDS = 12 * 60
ERRORS = (
    GitHubApiError,
    SafeRequestError,
    config.ResourceRequestError,
    ValueError,
    KeyError,
    OSError,
    TypeError,
    AttributeError,
)


def attempt_prefix(env):
    repo = workload.read_repository_id(env)
    run, attempt = env["GITHUB_RUN_ID"], env["GITHUB_RUN_ATTEMPT"]
    if not RUN_ID_PATTERN.fullmatch(run) or not RUN_ATTEMPT_PATTERN.fullmatch(attempt):
        raise ValueError("invalid run or attempt")
    return f"sjit-{repo}-{run}-{attempt}-"


def smoke_plan(settings, env):
    return workload.build_provision_plan(
        {"workspace": env["WORKSPACE"], "timeout_minutes": 15},
        settings,
        1,
        {"PENDING_MINUTES": "10"},
    )


def checked_label(env):
    label = env["JIT_LABEL"]
    if not re.fullmatch(attempt_prefix(env) + "[0-9a-f]{12}", label):
        raise ValueError("wrong runner label for this attempt")
    return label


def read_runners(github, suffix):
    for attempt in range(3):
        try:
            return github.request("GET", RUNNERS + suffix)
        except GitHubApiError as error:
            if attempt == 2 or (error.code not in (None, 429) and error.code < 500):
                raise
            time.sleep(2 ** (attempt + 1))


def wait_for_runner(github, safe, runner_id, label, pod):
    deadline = time.monotonic() + START_SECONDS
    while time.monotonic() < deadline:
        runner = read_runners(github, f"/{runner_id}")
        if runner.get("name") != label or runner.get("busy"):
            raise ValueError("unexpected runner identity or assignment")
        if runner.get("status") == "online":
            return
        try:
            _, job = safe.request("GET", f"/workloads/{pod}")
            if job.get("phase") in workload.TERMINAL_WORKLOAD_PHASES:
                raise ValueError("pod ended before registration")
        except SafeTransientError:
            print("SaFE status temporarily unavailable", file=sys.stderr)
        time.sleep(5)
    raise TimeoutError("runner did not come online")


def provision(github, safe, settings, env):
    plan = smoke_plan(settings, env)
    image = workload.read_aiter_image(ROOT / "stack.json")
    label = checked_label(env)
    # SaFE reserves a general secret with the workload's own name for sandbox signing.
    pod = label.replace("sjit-", "sgpu-", 1)
    if read_runners(github, f"?name={label}")["runners"]:
        raise ValueError("runner already exists")
    for path in (f"/secrets/{label}", f"/workloads/{pod}"):
        status, _ = safe.request("GET", path, tolerated=(404,))
        if status != 404:
            raise ValueError("SaFE resource already exists")
    try:
        launch(github, safe, plan, image, label, pod, env)
        print(f"Runner {label} ready on {config.build_pod_url(settings['url'], pod)}", flush=True)
    except ERRORS:
        # A POST can commit before its response is lost. Look up all three by name.
        cleanup(github, safe, settings, label, plan["workspace"])
        raise


def launch(github, safe, plan, image, label, pod, env):
    entry = (
        f"JIT_FILE='/etc/secrets/{label}/jitconfig'\n"
        + Path(__file__).with_name("start_jit_runner.sh").read_text()
    )
    spec = workload.build_workload_body(image, plan, pod, pod, entry, f"Shepherd JIT {label}")
    spec.update(maxRetry=0, secrets=[{"id": label, "type": "general"}])
    print(f"Requesting one-job runner {label}", flush=True)
    issued = github.request(
        "POST", f"{RUNNERS}/generate-jitconfig", {"name": label, "runner_group_id": 1, "labels": [label]}
    )
    runner = issued["runner"]
    registration = issued["encoded_jit_config"]
    if runner["name"] != label or not config.is_strict_integer(runner["id"]) or not registration:
        raise ValueError("invalid registration")
    base64.b64decode(registration, validate=True)
    # SaFE decodes the outer base64 layer when mounting a general secret.
    secret = {
        "name": label,
        "type": "general",
        "workspaceIds": [plan["workspace"]],
        "labels": {"shepherd-jit": env["GITHUB_REPOSITORY_ID"]},
        "params": [{"jitconfig": base64.b64encode(registration.encode()).decode()}],
    }
    print(f"Creating SaFE secret {label}", flush=True)
    _, created = safe.request("POST", "/secrets", secret)
    if created["secretId"] != label:
        raise ValueError("unexpected secret ID")
    print(f"Submitting PyTorchJob {pod} in {plan['workspace']}", flush=True)
    _, submitted = safe.request("POST", "/workloads", spec)
    if submitted["workloadId"] != pod:
        raise ValueError("unexpected workload ID")
    wait_for_runner(github, safe, runner["id"], label, pod)
    with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.write(f"runner_label={label}\nworkload_id={pod}\n")


def matches_runner(runner, label):
    return (
        runner.get("name") == label
        and config.is_strict_integer(runner.get("id"))
        and [item["name"] for item in runner.get("labels", [])] == [label]
    )


def revoke(github, label):
    runners = read_runners(github, f"?name={label}")["runners"]
    for runner in runners:
        if not matches_runner(runner, label):
            continue
        try:
            github.request("DELETE", f"{RUNNERS}/{runner['id']}")
        except GitHubApiError as error:
            if error.code != 404:
                raise


def cleanup(github, safe, settings, label, workspace):
    pod = label.replace("sjit-", "sgpu-", 1)
    try:
        owner = workload.fetch_current_user_id(safe)
        workload.delete_verified_workload(safe, settings, pod, pod, workspace, owner)
        # Keep the secret as a recovery record until workload deletion succeeds.
        path = f"/secrets/{label}"
        status, secret = safe.request("GET", path, tolerated=(404,))
        if status != 404:
            if (
                secret.get("userId") != owner
                or secret.get("type") != "general"
                or secret.get("secretId") != label
                or secret.get("workspaceIds") != [workspace]
            ):
                raise ValueError("wrong secret owner or workspace")
            safe.request("DELETE", path, tolerated=(404,))
    finally:
        revoke(github, label)


def sweep(github, safe, settings, env):
    repo = workload.read_repository_id(env)
    pattern = re.compile(rf"sjit-{repo}-([1-9][0-9]{{0,19}})-([1-9][0-9]{{0,9}})-[0-9a-f]{{12}}")
    candidates = {}
    page = 1
    while True:
        runners = read_runners(github, f"?per_page=100&page={page}")["runners"]
        for runner in runners:
            if pattern.fullmatch(runner["name"]) and matches_runner(runner, runner["name"]):
                candidates[runner["name"]] = None
        if len(runners) < 100:
            break
        page += 1
    owner = workload.fetch_current_user_id(safe)
    _, listing = safe.request("GET", f"/secrets?type=general&labels%5Bshepherd-jit%5D={repo}")
    for item in listing.get("items") or []:
        workspaces = item.get("workspaceIds") or []
        if item["userId"] == owner and pattern.fullmatch(item["secretId"]) and len(workspaces) == 1:
            candidates[item["secretId"]] = workspaces[0]

    actions = GitHubClient({**env, "GH_TOKEN": env["ACTIONS_TOKEN"]})
    failures = []
    for label, workspace in candidates.items():
        run, attempt = pattern.fullmatch(label).groups()
        try:
            detail = actions.request("GET", f"/actions/runs/{run}/attempts/{attempt}")
            if (
                detail["status"] == "completed"
                and detail["path"] == ".github/workflows/shepherd-jit.yml"
                and detail["actor"]["login"] == "aklr-shepherd[bot]"
                and detail["event"] == "workflow_dispatch"
                and detail["head_branch"] == "main"
            ):
                if workspace is None:
                    # A cancelled provision can leave just the GitHub registration.
                    revoke(github, label)
                else:
                    cleanup(github, safe, settings, label, workspace)
                print(f"Reclaimed {label}")
        except ERRORS:
            failures.append(label)
    if failures:
        print("Could not reconcile", *failures, file=sys.stderr)
        raise ValueError("incomplete sweep")


def main(argv, env=None):
    env = os.environ if env is None else env
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check", "provision", "cleanup", "sweep"])
    parser.add_argument(
        "--config", default=ROOT / "harness/automations/shepherd/workflows/shared/safe-mcp.md"
    )
    args = parser.parse_args(argv)
    try:
        settings = config.read_config(args.config)
        if args.command == "check":
            smoke_plan(settings, env)
            workload.read_aiter_image(ROOT / "stack.json")
            label = attempt_prefix(env) + secrets.token_hex(6)
            with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
                output.write(f"runner_label={label}\n")
        elif args.command == "provision":
            provision(GitHubClient(env), SafeClient(settings, env), settings, env)
        elif args.command == "sweep":
            sweep(GitHubClient(env), SafeClient(settings, env), settings, env)
        else:
            cleanup(
                GitHubClient(env), SafeClient(settings, env), settings, checked_label(env), env["WORKSPACE"]
            )
    except ERRORS as error:
        # Service errors may echo part of a secret or a signed config.
        reason = type(error).__name__
        if isinstance(error, GitHubApiError):
            reason = f"GitHub HTTP {error.code}" if error.code else "GitHub connection failed"
            if error.code == 403 and args.command in ("provision", "cleanup"):
                reason += ". Check the issuer's repository Administration write permission"
        print(f"JIT {args.command} failed ({reason})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
