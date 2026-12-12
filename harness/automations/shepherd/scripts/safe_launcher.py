"""Provision the one-GPU pod on Primus-SaFE that a run of run-on-safe.yml runs on, with a one-time GitHub
Actions runner, or cancel such a pod and its run: the provision job of run-on-safe.yml, and what the
shepherd's safe output cancel_safe_workload does once its agent has ended.

    safe_launcher.py provision --config safe-mcp.md --stack stack.json --runner-script run-runner.sh
    safe_launcher.py cancel --config safe-mcp.md

Both read GitHub at GITHUB_API_URL for GITHUB_REPOSITORY with GH_TOKEN, and Primus-SaFE with SAFE_API_KEY
at the origin of the primus-safe MCP server's url in the frontmatter of --config, workflows/shared/
safe-mcp.md; neither key, nor a runner's registration, is ever printed.

provision reads the run's inputs from SHEPHERD_INPUTS (toJSON(inputs)) and checks only the pod's: a
workspace of `allowed_workspaces`, every size within `limits`, `defaults` for a size the inputs leave
out (missing, null or empty), and fewer than `max_concurrent` pods of the shepherd's that have not ended.
The campaign's own inputs are campaign.py check's. It registers a one-time runner labeled
shepherd-jit-<12 hex digits>, starts the pod shepherd-<GITHUB_RUN_ID>-<GITHUB_RUN_ATTEMPT>, a PyTorchJob
of one GPU, with that registration, and writes runner_label and workload_id to GITHUB_OUTPUT. What a
later step refuses undoes the steps before it. It prints one line of JSON of what it started and exits
0, or says on stderr what it refused and exits 1.

cancel does every cancel_safe_workload call of the agent's output (the file GH_AW_AGENT_OUTPUT names, or
--agent-output), each naming workload_id, run_id and attempt. It deletes the workload only when it is
shepherd-<run_id>-<attempt> in an allowed workspace and GitHub has that attempt of a run of
run-on-safe.yml, then cancels the run when that attempt is its latest and has not ended. It prints one
line of JSON, what it did and what it refused, and exits 1 when it refused anything.

Either exits 2 when its configuration or environment is wrong, having done nothing.
"""

import argparse
import base64
import json
import math
import os
import re
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import safe_config  # noqa: E402

WORKFLOW = "run-on-safe.yml"
LABEL = "shepherd-jit-"
POD = re.compile(r"shepherd-[1-9][0-9]{0,19}-[1-9][0-9]{0,9}")
ENDED = ("Succeeded", "Failed", "Stopped")
RUNNER_GROUP = 1
PAGE = 1000
KIND = "PyTorchJob"
SIZES = ("cpu", "memory_gi", "shared_memory_gi", "ephemeral_storage_gi", "timeout_minutes")
KEYS = ("max_concurrent", "allowed_workspaces", "defaults", "limits")
REGISTRATION = re.compile(r"[A-Za-z0-9+/=]+")
WORKLOAD = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
RUN = re.compile(r"[1-9][0-9]{0,19}")
ATTEMPT = re.compile(r"[1-9][0-9]{0,9}")
REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
HIDDEN = set()


class Refused(Exception):
    """A call this script does not do, or a step of it that failed."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(NoRedirect)


def hide(*values):
    """Keep these strings out of everything printed."""
    HIDDEN.update(value for value in values if isinstance(value, str) and value)


def redact(text):
    for value in sorted(HIDDEN, key=len, reverse=True):
        text = text.replace(value, "***")
    return text


def send(method, url, headers, body):
    """The one call to the network: the answer's status and body."""
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with OPENER.open(request, timeout=60) as answer:
            return answer.status, answer.read(16 << 20)
    except urllib.error.HTTPError as error:
        return error.code, error.read(16 << 20)


def call(method, url, token, body=None, accept="application/json", tolerated=()):
    """An API call whose answer is JSON or nothing; Refused for any other status than 2xx and tolerated."""
    where = f"{method} {urllib.parse.urlsplit(url).path}"
    headers = {"Authorization": f"Bearer {token}", "Accept": accept, "User-Agent": "aklr-shepherd"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    try:
        status, text = send(method, url, headers, data)
    except OSError as error:
        raise Refused(redact(f"{where}: {error}")) from None
    if not 200 <= status < 300 and status not in tolerated:
        said = redact(text.decode(errors="replace"))[:300]
        raise Refused(redact(f"{where}: {status} {said}"))
    if not text.strip():
        return status, None
    try:
        return status, json.loads(text)
    except ValueError:
        raise Refused(f"{where}: {status}, and the answer is not JSON") from None


class Apis:
    def __init__(self, config, environ):
        needs(environ, "GITHUB_REPOSITORY", "GH_TOKEN", "SAFE_API_KEY")
        if not REPOSITORY.fullmatch(environ["GITHUB_REPOSITORY"]):
            raise ValueError("GITHUB_REPOSITORY is not <owner>/<repo>")
        self.github_url = environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
        self.repository = environ["GITHUB_REPOSITORY"]
        self.token, self.key = environ["GH_TOKEN"], environ["SAFE_API_KEY"]
        self.safe_url = config["url"].rstrip("/") + "/api/v1"
        hide(self.token, self.key)

    def github(self, method, path, body=None, tolerated=()):
        url = f"{self.github_url}/repos/{self.repository}{path}"
        return call(method, url, self.token, body, "application/vnd.github+json", tolerated)

    def safe(self, method, path, body=None):
        return call(method, self.safe_url + path, self.key, body)


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def needs(environ, *names):
    missing = [name for name in names if not environ.get(name)]
    if missing:
        raise ValueError(f"needs {', '.join(missing)}")


def whole(value):
    """An int, or a float or a string that is one; None for anything else."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def read_config(path):
    """The page's resource configuration, whole: what a launch and a cancel are checked against."""
    resources = safe_config.read_resources(path)
    wrong = []
    extra = sorted(set(resources) - {*KEYS, "url"})
    if extra:
        wrong.append(f"{safe_config.SECTION} has keys it should not: {', '.join(extra)}")
    most = resources.get("max_concurrent")
    if not integer(most) or most < 1:
        wrong.append("max_concurrent is not a whole number of at least 1")
    workspaces = resources.get("allowed_workspaces")
    if not isinstance(workspaces, list) or not workspaces:
        wrong.append("allowed_workspaces is not a list of workspaces")
    elif not all(isinstance(name, str) and name for name in workspaces):
        wrong.append("allowed_workspaces is not a list of workspaces")
    defaults, limits = resources.get("defaults"), resources.get("limits")
    if not isinstance(defaults, dict) or not isinstance(limits, dict):
        wrong.append("defaults or limits is not an object")
        raise ValueError(f"{path}: {'; '.join(wrong)}")
    for name, given in (("defaults", defaults), ("limits", limits)):
        extra = sorted(set(given) - set(SIZES))
        if extra:
            wrong.append(f"{name} has keys it should not: {', '.join(extra)}")
    for name in SIZES:
        bounds = limits.get(name)
        low, high = (bounds.get("min"), bounds.get("max")) if isinstance(bounds, dict) else (None, None)
        if not (integer(low) and integer(high)) or low > high:
            wrong.append(f"limits.{name} is not {{min, max}} of whole numbers")
            continue
        value = defaults.get(name)
        if not integer(value) or not low <= value <= high:
            wrong.append(f"defaults.{name} is not a whole number within limits.{name}")
    if wrong:
        raise ValueError(f"{path}: {'; '.join(wrong)}")
    return resources


def read_image(path):
    image = json.loads(Path(path).read_text(encoding="utf-8")).get("aiter_image")
    if not isinstance(image, str) or "@sha256:" not in image:
        raise ValueError("stack.json's aiter_image is not an image pinned by digest")
    return image


def agent_calls(path, kind, environ):
    """The agent's calls of one safe output, in the order it made them."""
    path = path or environ.get("GH_AW_AGENT_OUTPUT")
    if not path:
        raise ValueError("no agent output: give --agent-output or GH_AW_AGENT_OUTPUT")
    items = json.loads(Path(path).read_text(encoding="utf-8")).get("items") or []
    return [
        item
        for item in items
        if isinstance(item, dict) and str(item.get("type", "")).replace("-", "_") == kind
    ]


def sizes_of(given_inputs, config):
    sizes = {}
    for name in SIZES:
        given = given_inputs.get(name)
        given = config["defaults"][name] if given is None or given == "" else given
        value = whole(given)
        if value is None:
            raise Refused(f"{name} {given!r} is not a whole number")
        low, high = config["limits"][name]["min"], config["limits"][name]["max"]
        if not low <= value <= high:
            raise Refused(f"{name} {value} is outside limits.{name}, {low} to {high}")
        sizes[name] = value
    return sizes


def plan_of(given_inputs, config):
    workspace = given_inputs.get("workspace")
    if not isinstance(workspace, str) or workspace not in config["allowed_workspaces"]:
        raise Refused(f"workspace {workspace!r} is not one of allowed_workspaces")
    return {"workspace": workspace, "sizes": sizes_of(given_inputs, config)}


def running_pods(apis, config):
    """The shepherd's pods on SaFE that have not ended, in every allowed workspace, page by page."""
    count = 0
    for workspace in config["allowed_workspaces"]:
        offset, total = 0, None
        while total is None or offset < total:
            query = urllib.parse.urlencode({"limit": PAGE, "offset": offset, "workspaceId": workspace})
            _, listed = apis.safe("GET", f"/workloads?{query}")
            listed = listed if isinstance(listed, dict) else {}
            total, items = listed.get("totalCount"), listed.get("items")
            items = [] if items is None and total == 0 else items
            whole_page = isinstance(items, list) and all(isinstance(item, dict) for item in items)
            if not whole_page or not integer(total) or len(items) != min(PAGE, max(total - offset, 0)):
                raise Refused("GET /api/v1/workloads: not a whole list of workloads")
            for item in items:
                name, phase = item.get("displayName"), item.get("phase")
                if isinstance(name, str) and POD.fullmatch(name) and phase not in ENDED:
                    count += 1
            offset += len(items)
    return count


def undo(what, step):
    """Undo one step; what it says of it, for the reason that is given."""
    try:
        step()
    except Refused as error:
        return f"; could not remove {what}: {error}"
    return f"; removed {what}"


def remove_runner(apis, runner_id):
    if not isinstance(runner_id, int) or isinstance(runner_id, bool):
        return "; GitHub named no runner to remove"
    return undo(f"runner {runner_id}", lambda: apis.github("DELETE", f"/actions/runners/{runner_id}"))


def remove_workload(apis, workload_id):
    path = f"/workloads/{urllib.parse.quote(workload_id, safe='')}"
    return undo(f"workload {workload_id}", lambda: apis.safe("DELETE", path))


def start(apis, image, script, plan, run, output):
    """Register the runner, start its pod and give the run both; undo what was done when a step fails."""
    label, name = LABEL + secrets.token_hex(6), f"shepherd-{run[0]}-{run[1]}"
    _, made = apis.github(
        "POST",
        "/actions/runners/generate-jitconfig",
        {"name": label, "runner_group_id": RUNNER_GROUP, "labels": [label]},
    )
    made = made if isinstance(made, dict) else {}
    runner_id = (made.get("runner") or {}).get("id") if isinstance(made.get("runner"), dict) else None
    registration = made.get("encoded_jit_config")
    hide(registration)
    if not isinstance(registration, str) or not REGISTRATION.fullmatch(registration):
        raise Refused(f"GitHub's registration of {label} is not base64{remove_runner(apis, runner_id)}")
    entry = base64.b64encode(f"REGISTRATION='{registration}'\n{script}".encode()).decode("ascii")
    hide(entry)
    sizes = plan["sizes"]
    body = {
        "displayName": name,
        "description": f"run {run[0]} attempt {run[1]} of {WORKFLOW}, on runner {label}",
        "workspaceId": plan["workspace"],
        "groupVersionKind": {"kind": KIND, "version": "v1"},
        "images": [image],
        "entryPoints": [entry],
        "resources": [
            {
                "replica": 1,
                "gpu": "1",
                "cpu": str(sizes["cpu"]),
                "memory": f"{sizes['memory_gi']}Gi",
                "sharedMemory": f"{sizes['shared_memory_gi']}Gi",
                "ephemeralStorage": f"{sizes['ephemeral_storage_gi']}Gi",
            }
        ],
        "timeout": sizes["timeout_minutes"] * 60,
    }
    try:
        _, workload = apis.safe("POST", "/workloads", body)
        workload_id = workload.get("workloadId") if isinstance(workload, dict) else None
        if not isinstance(workload_id, str) or not WORKLOAD.fullmatch(workload_id):
            raise Refused(f"SaFE named no workload id for {name}")
    except Refused as error:
        raise Refused(f"{error}{remove_runner(apis, runner_id)}") from None
    try:
        with open(output, "a", encoding="utf-8") as outputs:
            outputs.write(f"runner_label={label}\nworkload_id={workload_id}\n")
    except OSError as error:
        undone = remove_workload(apis, workload_id) + remove_runner(apis, runner_id)
        raise Refused(f"could not write the outputs: {error.strerror}{undone}") from None
    return {
        "runner_label": label,
        "workload_id": workload_id,
        "workload_name": name,
        "workspace": plan["workspace"],
        **sizes,
    }


def provision(args, environ):
    config, image = read_config(args.config), read_image(args.stack)
    script = Path(args.runner_script).read_text(encoding="utf-8")
    needs(environ, "SHEPHERD_INPUTS", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_OUTPUT")
    run = (environ["GITHUB_RUN_ID"], environ["GITHUB_RUN_ATTEMPT"])
    if not RUN.fullmatch(run[0]) or not ATTEMPT.fullmatch(run[1]):
        raise ValueError("GITHUB_RUN_ID or GITHUB_RUN_ATTEMPT is not a whole number of at least 1")
    given_inputs = json.loads(environ["SHEPHERD_INPUTS"])
    if not isinstance(given_inputs, dict):
        raise ValueError("SHEPHERD_INPUTS is not a JSON object")
    apis = Apis(config, environ)
    try:
        plan = plan_of(given_inputs, config)
        try:
            running = running_pods(apis, config)
        except Refused as error:
            raise Refused(f"could not count the running pods: {error}") from None
        if running >= config["max_concurrent"]:
            raise Refused(f"{running} pods run, and max_concurrent is {config['max_concurrent']}")
        done = start(apis, image, script, plan, run, environ["GITHUB_OUTPUT"])
    except Refused as error:
        print(redact(f"safe_launcher.py: refused: {error}"), file=sys.stderr)
        return 1
    print(json.dumps(done))
    return 0


def cancel_one(apis, config, item):
    workload_id, run_id, attempt = item.get("workload_id"), item.get("run_id"), item.get("attempt")
    if not isinstance(workload_id, str) or not WORKLOAD.fullmatch(workload_id):
        raise Refused(f"workload_id {workload_id!r} is not a workload's id")
    if not isinstance(run_id, str) or not RUN.fullmatch(run_id):
        raise Refused(f"run_id {run_id!r} is not a run's id")
    if not isinstance(attempt, str) or not ATTEMPT.fullmatch(attempt):
        raise Refused(f"attempt {attempt!r} is not a run's attempt")
    expected = f"shepherd-{run_id}-{attempt}"
    _, workload = apis.safe("GET", f"/workloads/{workload_id}")
    workload = workload if isinstance(workload, dict) else {}
    name, workspace = workload.get("displayName"), workload.get("workspaceId")
    if name != expected:
        raise Refused(f"workload {workload_id} is {name!r}, not {expected}")
    if workspace not in config["allowed_workspaces"]:
        raise Refused(f"workload {workload_id} is in {workspace!r}, not one of allowed_workspaces")
    _, run = apis.github("GET", f"/actions/runs/{run_id}")
    run = run if isinstance(run, dict) else {}
    path = run.get("path")
    if (
        run.get("id") != int(run_id)
        or not isinstance(path, str)
        or path.split("@", 1)[0] != f".github/workflows/{WORKFLOW}"
    ):
        raise Refused(f"run {run_id} is not a run of {WORKFLOW}")
    latest = run.get("run_attempt")
    if not integer(latest) or latest < int(attempt):
        raise Refused(f"run {run_id} has no attempt {attempt}")
    apis.safe("DELETE", f"/workloads/{workload_id}")
    done = {
        "workload_id": workload_id,
        "name": name,
        "workspace": workspace,
        "run_id": run_id,
        "attempt": int(attempt),
    }
    if latest > int(attempt):
        done["run"] = "a later attempt runs"
    elif run.get("status") == "completed":
        done["run"] = "had ended"
    else:
        status, _ = apis.github("POST", f"/actions/runs/{run_id}/cancel", tolerated=(409,))
        done["run"] = "had ended" if status == 409 else "cancelled"
    return done


def cancel(args, environ):
    config = read_config(args.config)
    calls = agent_calls(args.agent_output, "cancel_safe_workload", environ)
    staged = environ.get("GH_AW_SAFE_OUTPUTS_STAGED") == "true"
    apis = None if staged or not calls else Apis(config, environ)
    done, refused = [], []
    for place, item in enumerate(calls):
        try:
            if staged:
                done.append({"staged": True, "workload_id": item.get("workload_id")})
                continue
            done.append(cancel_one(apis, config, item))
        except Refused as error:
            refused.append({"call": place, "reason": redact(str(error))})
    print(json.dumps({"cancelled": done, "refused": refused}))
    return 1 if refused else 0


def main(argv, environ=None):
    environ = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("provision", "cancel"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True)
        if name == "cancel":
            command.add_argument("--agent-output")
        else:
            command.add_argument("--stack", required=True)
            command.add_argument("--runner-script", required=True)
    args = parser.parse_args(argv)
    try:
        return (provision if args.command == "provision" else cancel)(args, environ)
    except (OSError, ValueError, KeyError, AttributeError) as error:
        print(redact(f"safe_launcher.py: {type(error).__name__}: {error}"), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
