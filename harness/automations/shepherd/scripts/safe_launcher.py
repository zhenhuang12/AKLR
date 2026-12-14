"""Provision the one-GPU pod on Primus-SaFE that a run of run-on-safe.yml runs on, with a one-time GitHub
Actions runner, remove the secret that held its registration, or cancel such a pod and its run: the
provision and cleanup jobs of run-on-safe.yml, and what the shepherd's safe output cancel_safe_workload
does once its agent has ended.

    safe_launcher.py provision --config safe-mcp.md --stack stack.json --runner-script run-runner.sh
    safe_launcher.py cleanup --config safe-mcp.md
    safe_launcher.py cancel --config safe-mcp.md

provision and cancel read GitHub at GITHUB_API_URL for GITHUB_REPOSITORY with GH_TOKEN; all three read
Primus-SaFE with SAFE_API_KEY at the origin of the primus-safe MCP server's url in the frontmatter of
--config, .github/workflows/shared/safe-mcp.md, trusting the PEM CA chain of SHEPHERD_SAFE_CA for SaFE alone
when one is given. No key, nor a runner's registration, is ever printed, and a call
that carries a registration says only its status when it fails.

provision reads the run's inputs from SHEPHERD_INPUTS (toJSON(inputs)) and checks only the pod's: a
workspace of `allowed_workspaces`, every size within `limits`, `defaults` for a size the inputs leave
out (missing, null or empty), and fewer than `max_concurrent` pods of the shepherd's that have not ended.
The campaign's own inputs are campaign.py check's. It registers a one-time runner labeled
shepherd-jit-<12 hex digits>, keeps its registration in a SaFE secret of that name in the pod's workspace,
starts the pod shepherd-<GITHUB_RUN_ID>-<GITHUB_RUN_ATTEMPT>, a PyTorchJob of one GPU, with the secret
mounted and only the path of its file, JIT_FILE, in the entry point, and writes runner_label, workload_id
and secret_id to GITHUB_OUTPUT. What a later step refuses undoes the steps before it. It prints one line
of JSON of what it started and exits 0, or says on stderr what it refused and exits 1.

cleanup removes the secret SECRET_ID, provision's output secret_id, which must be a runner's; one already
gone is no failure. It needs no GitHub token. It prints one line of JSON and exits 0, or says on stderr
what SaFE refused and exits 1.

cancel does every cancel_safe_workload call of the agent's output (the file GH_AW_AGENT_OUTPUT names, or
--agent-output), each naming workload_id, run_id and attempt, one by one: one refused stops no other.
More than 32 such calls, the job's max, are all refused before anything is read or done, staged or not.
It acts only on the workload shepherd-<run_id>-<attempt> in an allowed workspace whose phase is Failed or
Evicted, or Pending, never started, for more than 6 hours; only when that attempt is the latest of a run
of run-on-safe.yml and its job execute is one no runner has taken. It cancels the run unless it has ended,
then requires it ended cancelled at that same attempt with execute still not taken, reads the workload
again, still that pod in that workspace and still Failed, Evicted or stuck, and only then deletes it. A
run whose cancel GitHub has accepted but not yet done is refused, its workload kept: a later pass calls
again and deletes it. It prints one line of JSON, what it did and what it refused, and exits 1 when it
refused anything.

Each exits 2 when its configuration or environment is wrong, having done nothing.
"""

import argparse
import base64
import datetime
import json
import math
import os
import re
import secrets
import ssl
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
ENDED = ("Succeeded", "Failed", "Stopped", "Evicted")
RUNNER_GROUP = 1
PAGE = 1000
KIND = "PyTorchJob"
SIZES = safe_config.SIZES
KEYS = ("max_concurrent", "allowed_workspaces", "defaults", "limits")
REGISTRATION = re.compile(r"[A-Za-z0-9+/=]+")
WORKLOAD = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
RUN = re.compile(r"[1-9][0-9]{0,19}")
ATTEMPT = re.compile(r"[1-9][0-9]{0,9}")
SECRET = re.compile(r"shepherd-jit-[0-9a-f]{12}(?:-[a-z0-9]{1,16})?")
SECRETS = "/etc/secrets"
JOB = "execute"
MOST_CALLS = 32
WAITS = ("queued", "waiting", "pending", "requested")
STUCK = datetime.timedelta(hours=6)
REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
HIDDEN = set()


class Refused(Exception):
    """A call this script does not do, or a step of it that failed."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


OPENER = urllib.request.build_opener(NoRedirect)


def safe_opener(environ):
    """SaFE's opener: the system's trust, and the CA chain of SHEPHERD_SAFE_CA (PEM) when one is given."""
    extra = environ.get("SHEPHERD_SAFE_CA", "").strip()
    if not extra:
        return OPENER
    context = ssl.create_default_context()
    try:
        context.load_verify_locations(cadata=extra)
    except ssl.SSLError as error:
        raise ValueError(f"SHEPHERD_SAFE_CA is not a PEM certificate: {error}") from None
    return urllib.request.build_opener(NoRedirect, urllib.request.HTTPSHandler(context=context))


def hide(*values):
    """Keep these strings out of everything printed."""
    HIDDEN.update(value for value in values if isinstance(value, str) and value)


def redact(text):
    for value in sorted(HIDDEN, key=len, reverse=True):
        text = text.replace(value, "***")
    return text


def send(method, url, headers, body, opener=OPENER):
    """The one call to the network: the answer's status and body."""
    request = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with opener.open(request, timeout=60) as answer:
            return answer.status, answer.read(16 << 20)
    except urllib.error.HTTPError as error:
        return error.code, error.read(16 << 20)


def call(method, url, token, body=None, accept="application/json", tolerated=(), quiet=False, opener=OPENER):
    """An API call whose answer is JSON or nothing; Refused for any other status than 2xx and tolerated.
    A quiet call's refusal gives only the status: its answer may echo a credential."""
    where = f"{method} {urllib.parse.urlsplit(url).path}"
    headers = {"Authorization": f"Bearer {token}", "Accept": accept, "User-Agent": "aklr-shepherd"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    try:
        status, text = send(method, url, headers, data, opener=opener)
    except OSError as error:
        raise Refused(redact(f"{where}: {error}")) from None
    if not 200 <= status < 300 and status not in tolerated:
        if quiet:
            raise Refused(f"{where}: {status}")
        said = redact(text.decode(errors="replace"))[:300]
        raise Refused(redact(f"{where}: {status} {said}"))
    if not text.strip():
        return status, None
    try:
        return status, json.loads(text)
    except ValueError:
        raise Refused(f"{where}: {status}, and the answer is not JSON") from None


class Apis:
    def __init__(self, config, environ, github=True):
        needs(environ, *(("GITHUB_REPOSITORY", "GH_TOKEN") if github else ()), "SAFE_API_KEY")
        self.key, self.token = environ["SAFE_API_KEY"], None
        self.safe_url = config["url"].rstrip("/") + "/api/v1"
        self.safe_opener = safe_opener(environ)
        hide(self.key)
        if github:
            if not REPOSITORY.fullmatch(environ["GITHUB_REPOSITORY"]):
                raise ValueError("GITHUB_REPOSITORY is not <owner>/<repo>")
            self.github_url = environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
            self.repository = environ["GITHUB_REPOSITORY"]
            self.token = environ["GH_TOKEN"]
            hide(self.token)

    def github(self, method, path, body=None, tolerated=(), quiet=False):
        url = f"{self.github_url}/repos/{self.repository}{path}"
        return call(method, url, self.token, body, "application/vnd.github+json", tolerated, quiet)

    def safe(self, method, path, body=None, tolerated=(), quiet=False):
        return call(
            method,
            self.safe_url + path,
            self.key,
            body,
            tolerated=tolerated,
            quiet=quiet,
            opener=self.safe_opener,
        )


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


def delete_secret(apis, secret_id):
    """Delete a runner's secret; whether it was there."""
    status, _ = apis.safe("DELETE", f"/secrets/{secret_id}", tolerated=(404,), quiet=True)
    return status != 404


def remove_secret(apis, secret_id):
    return undo(f"secret {secret_id}", lambda: delete_secret(apis, secret_id))


def start(apis, image, script, plan, run, output):
    """Register the runner, start its pod and give the run both; undo what was done when a step fails."""
    label, name = LABEL + secrets.token_hex(6), f"shepherd-{run[0]}-{run[1]}"
    _, made = apis.github(
        "POST",
        "/actions/runners/generate-jitconfig",
        {"name": label, "runner_group_id": RUNNER_GROUP, "labels": [label]},
        quiet=True,
    )
    made = made if isinstance(made, dict) else {}
    runner_id = (made.get("runner") or {}).get("id") if isinstance(made.get("runner"), dict) else None
    registration = made.get("encoded_jit_config")
    if not isinstance(registration, str) or not REGISTRATION.fullmatch(registration):
        raise Refused(f"GitHub's registration of {label} is not base64{remove_runner(apis, runner_id)}")
    stored = base64.b64encode(registration.encode()).decode("ascii")
    hide(registration, stored)
    secret = {"name": label, "type": "general", "workspaceIds": [plan["workspace"]]}
    try:
        _, kept = apis.safe("POST", "/secrets", {**secret, "params": [{"jitconfig": stored}]}, quiet=True)
        secret_id = kept.get("secretId") if isinstance(kept, dict) else None
        if (
            not isinstance(secret_id, str)
            or not SECRET.fullmatch(secret_id)
            or not secret_id.startswith(label)
        ):
            raise Refused(f"SaFE named no secret id for {label}")
    except Refused as error:
        raise Refused(f"{error}{remove_runner(apis, runner_id)}") from None
    jit_file = f"{SECRETS}/{secret_id}/jitconfig"
    entry = base64.b64encode(f"JIT_FILE='{jit_file}'\n{script}".encode()).decode("ascii")
    sizes = plan["sizes"]
    body = {
        "displayName": name,
        "description": f"run {run[0]} attempt {run[1]} of {WORKFLOW}, on runner {label}",
        "workspaceId": plan["workspace"],
        "groupVersionKind": {"kind": KIND, "version": "v1"},
        "images": [image],
        "secrets": [{"id": secret_id, "type": "general"}],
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
        undone = remove_secret(apis, secret_id) + remove_runner(apis, runner_id)
        raise Refused(f"{error}{undone}") from None
    try:
        with open(output, "a", encoding="utf-8") as outputs:
            outputs.write(f"runner_label={label}\nworkload_id={workload_id}\nsecret_id={secret_id}\n")
    except OSError as error:
        undone = remove_workload(apis, workload_id) + remove_secret(apis, secret_id)
        undone += remove_runner(apis, runner_id)
        raise Refused(f"could not write the outputs: {error.strerror}{undone}") from None
    return {
        "runner_label": label,
        "workload_id": workload_id,
        "secret_id": secret_id,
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
    if environ.get("GITHUB_STEP_SUMMARY"):
        link = f"{config['url']}/training/detail?id={done['workload_id']}"
        try:
            with open(environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
                summary.write(f"SaFE pod: [{done['workload_id']}]({link})\n")
        except OSError as error:
            print(
                f"safe_launcher.py: warning: could not write the step summary: {error.strerror}",
                file=sys.stderr,
            )
    print(json.dumps(done))
    return 0


def created_at(text):
    """A SaFE time, RFC 3339 with or without its zone; one without is UTC. None if it is not one."""
    if not isinstance(text, str) or not text:
        return None
    try:
        when = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=datetime.timezone.utc)


def the_workload(apis, config, workload_id, expected):
    """The workload, when it is still the pod named expected in an allowed workspace."""
    _, workload = apis.safe("GET", f"/workloads/{workload_id}")
    workload = workload if isinstance(workload, dict) else {}
    name, workspace = workload.get("displayName"), workload.get("workspaceId")
    if name != expected:
        raise Refused(f"workload {workload_id} is {name!r}, not {expected}")
    if workspace not in config["allowed_workspaces"]:
        raise Refused(f"workload {workload_id} is in {workspace!r}, not one of allowed_workspaces")
    return workload


def stuck(workload_id, workload):
    """Refused unless the pod is Failed or Evicted, or never started and is Pending for more than 6 hours.
    The workload's own phase decides: a Running workload's pods may include one evicted long ago."""
    phase = workload.get("phase")
    if phase in ("Failed", "Evicted"):
        return
    if phase != "Pending":
        raise Refused(f"workload {workload_id} is {phase}, not Pending, Failed or Evicted")
    if workload.get("startTime"):
        raise Refused(f"workload {workload_id} is Pending but has started")
    created = created_at(workload.get("creationTime"))
    if created is None:
        raise Refused(f"workload {workload_id} has no creationTime")
    if datetime.datetime.now(datetime.timezone.utc) - created <= STUCK:
        raise Refused(f"workload {workload_id} is Pending for less than 6 hours")


def the_run(apis, run_id, attempt):
    """The run, when it is a run of run-on-safe.yml whose latest attempt is this one."""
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
    if latest != int(attempt) or not integer(latest):
        raise Refused(f"run {run_id} has attempt {latest!r} as its latest, not {attempt}")
    return run


def not_started(apis, run_id, attempt):
    """Refused unless the attempt's one job execute is one no runner has taken."""
    _, listed = apis.github("GET", f"/actions/runs/{run_id}/attempts/{attempt}/jobs?per_page=100")
    listed = listed if isinstance(listed, dict) else {}
    jobs, total = listed.get("jobs"), listed.get("total_count")
    if not isinstance(jobs, list) or not integer(total) or len(jobs) != total:
        raise Refused(f"run {run_id} attempt {attempt}: not a whole list of jobs")
    found = [job for job in jobs if isinstance(job, dict) and job.get("name") == JOB]
    if len(found) != 1:
        raise Refused(f"run {run_id} attempt {attempt} has {len(found)} jobs {JOB}, not one")
    job = found[0]
    status, conclusion, steps = job.get("status"), job.get("conclusion"), job.get("steps") or []
    unstarted = status in WAITS or (status == "completed" and conclusion in ("cancelled", "skipped"))
    stepped = not isinstance(steps, list) or any(
        not isinstance(step, dict) or step.get("status") != "queued" for step in steps
    )
    if job.get("runner_name") or job.get("runner_id") or stepped or not unstarted:
        raise Refused(f"run {run_id} attempt {attempt}: its job {JOB} has started")


def cancel_one(apis, config, item):
    workload_id, run_id, attempt = item.get("workload_id"), item.get("run_id"), item.get("attempt")
    if not isinstance(workload_id, str) or not WORKLOAD.fullmatch(workload_id):
        raise Refused(f"workload_id {workload_id!r} is not a workload's id")
    if not isinstance(run_id, str) or not RUN.fullmatch(run_id):
        raise Refused(f"run_id {run_id!r} is not a run's id")
    if not isinstance(attempt, str) or not ATTEMPT.fullmatch(attempt):
        raise Refused(f"attempt {attempt!r} is not a run's attempt")
    expected = f"shepherd-{run_id}-{attempt}"
    workload = the_workload(apis, config, workload_id, expected)
    stuck(workload_id, workload)
    run = the_run(apis, run_id, attempt)
    not_started(apis, run_id, attempt)
    said = "had ended"
    if run.get("status") != "completed":
        apis.github("POST", f"/actions/runs/{run_id}/cancel", tolerated=(409,))
        run = the_run(apis, run_id, attempt)
        if run.get("status") != "completed":
            raise Refused(f"run {run_id} was asked to cancel and has not ended yet: call again later")
        not_started(apis, run_id, attempt)
        said = "cancelled"
    if run.get("conclusion") != "cancelled":
        raise Refused(f"run {run_id} ended {run.get('conclusion')!r}, not cancelled")
    fresh = the_workload(apis, config, workload_id, expected)
    if fresh.get("workspaceId") != workload.get("workspaceId"):
        raise Refused(f"workload {workload_id} moved to {fresh.get('workspaceId')!r}")
    stuck(workload_id, fresh)
    apis.safe("DELETE", f"/workloads/{workload_id}")
    return {
        "workload_id": workload_id,
        "name": expected,
        "workspace": workload["workspaceId"],
        "run_id": run_id,
        "attempt": int(attempt),
        "run": said,
    }


def cleanup(args, environ):
    config = read_config(args.config)
    secret_id = environ.get("SECRET_ID", "")
    if not SECRET.fullmatch(secret_id):
        raise ValueError("SECRET_ID is not a runner's secret, shepherd-jit-<12 hex digits>")
    apis = Apis(config, environ, github=False)
    try:
        there = delete_secret(apis, secret_id)
    except Refused as error:
        print(redact(f"safe_launcher.py: refused: {error}"), file=sys.stderr)
        return 1
    print(json.dumps({"secret_id": secret_id, "secret": "removed" if there else "absent"}))
    return 0


def cancel(args, environ):
    config = read_config(args.config)
    calls = agent_calls(args.agent_output, "cancel_safe_workload", environ)
    if len(calls) > MOST_CALLS:
        reason = f"{len(calls)} cancel_safe_workload calls, more than {MOST_CALLS}: none is done"
        refused = [{"call": place, "reason": reason} for place in range(len(calls))]
        print(json.dumps({"cancelled": [], "refused": refused}))
        return 1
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
    for name in ("provision", "cleanup", "cancel"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True)
        if name == "cancel":
            command.add_argument("--agent-output")
        elif name == "provision":
            command.add_argument("--stack", required=True)
            command.add_argument("--runner-script", required=True)
    args = parser.parse_args(argv)
    try:
        return {"provision": provision, "cleanup": cleanup, "cancel": cancel}[args.command](args, environ)
    except (OSError, ValueError, KeyError, AttributeError) as error:
        print(redact(f"safe_launcher.py: {type(error).__name__}: {error}"), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
