"""Check a kernel campaign before it takes a GPU node, collect what the request's campaigns returned, and check
the shepherd's plan before its safe outputs are written.

One run of kernel-campaign is one campaign of one target, titled `campaign #<issue> <slug>`. Its check job writes the
campaign's spec.json and container.env (`check`); its GPU job returns the artifact campaign-<attempt> with
CAMPAIGN_ARTIFACT_FILES. The shepherd reads them through `collect-results`.
"""

import argparse
import functools
import io
import json
import os
import re
import subprocess
import sys
import zipfile
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign import progress
from campaign.pod.result import CAMPAIGN_ARTIFACT_FILES
from campaign.runtime.campaign_io import read_git as run_git
from github import kernel_campaign
from github.api import (
    GitHubApiError,
    GitHubClient,
    fetch_items_created,
    fetch_paginated_items,
    get_github_json,
)
from github.kernel_campaign import RUN_ID_PATTERN, WORKFLOW, issue_number_from_title, slug_from_title

TASK_ID = "optimize-and-deliver-kernels"
REQUEST_FILE = "request/request.json"
RUNNING_LABEL = "shepherd:running"
WORKFLOW_INPUT_FIELDS = {"task", "issue", "request_run_id", "payload"}
PAYLOAD_FIELDS = ("targets", "model")
LOOP_FIELDS = ("stage", "ended", "failure", "loop_started", "loop_exit_code")
CANDIDATE_FIELDS = ("candidate", "start", "head")
DEFAULT_MODEL = "claude-opus-5-5"
MODEL_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# The GPU runner aklr-gpu-mi355x accepts only an SGLang or vLLM image pinned by digest.
IMAGE_PATTERN = re.compile(r"(?:lmsysorg/sglang|vllm/vllm-openai-rocm):[A-Za-z0-9._-]+@sha256:[0-9a-f]{64}")
# A job of the GPU runner holds one node of this many GPUs.
NODE_GPUS = 8
TASK_CONFIG_SECTION = "Task configuration"
WAKE_HANDOFF_FILENAME = "shepherd-wake.json"
JSON_BLOCK_PATTERN = re.compile(r"^```json\n(.*?)\n```$", re.M | re.S)
ARTIFACT_ERRORS = (RuntimeError, OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, zlib.error)


class CampaignValidationError(ValueError):
    pass


def read_json_block(path, section):
    page = (
        ("\n" + Path(path).read_text(encoding="utf-8")).partition(f"\n## {section}\n")[2].split("\n## ", 1)[0]
    )
    match = JSON_BLOCK_PATTERN.search(page)
    if not match:
        raise ValueError(f"{path} has no json block in {section!r}")
    return json.loads(match.group(1))


def parse_github_time(value):
    value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return value.replace(tzinfo=value.tzinfo or timezone.utc)


def parse_campaign_inputs(inputs, request):
    """The campaign a dispatch asks for, of one unretired target of the request, or the reasons it is refused."""
    reasons = [
        f"has the input {name!r}, which is not a run's"
        for name in sorted(set(inputs) - WORKFLOW_INPUT_FIELDS)
    ]
    for name in ("task", "issue", "payload"):
        if not isinstance(inputs.get(name), str):
            reasons.append(f"input {name!r} is not a string")
    run_id = inputs.get("request_run_id")
    if not progress.is_text(run_id, RUN_ID_PATTERN):
        reasons.append(f"input 'request_run_id' {run_id!r} is not a run id")
    if inputs.get("task") != TASK_ID and isinstance(inputs.get("task"), str):
        reasons.append(f"task {inputs['task']!r} is not {TASK_ID}")
    try:
        payload = json.loads(inputs["payload"]) if isinstance(inputs.get("payload"), str) else None
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        return None, reasons + ["payload is not a JSON object"]
    slugs = payload.get("targets")
    if not isinstance(slugs, list) or len(slugs) != 1 or not isinstance(slugs[0], str):
        return None, reasons + ["targets must name exactly one target: one run is one campaign"]
    if request is None:
        return None, reasons + ["no request for this target"]
    for name in sorted(set(payload) - set(PAYLOAD_FIELDS)):
        reasons.append(f"payload has {name!r}, which is not one of {', '.join(PAYLOAD_FIELDS)}")
    model = payload.get("model", DEFAULT_MODEL)
    if not progress.is_text(model, MODEL_PATTERN):
        reasons.append(f"model {model!r} is not a name")
    rows = {row["slug"]: row for row in request["targets"] if row["slug"] not in request.get("retired", [])}
    (slug,) = slugs
    if slug not in rows:
        reasons.append(f"targets names {slug!r}, which is not an unretired target")
    if reasons:
        return None, reasons
    row = rows[slug]
    return {
        "slug": slug,
        "target": {"schema": row["schema"], "points": row["points"]},
        "mode": row["mode"],
        "backend": row["backend"],
        "repeat_benchmark": row.get("repeat_benchmark", False),
        "gpus": row.get("gpus"),
        "model": model,
        "goal": request["goal"],
        "deadline": request.get("deadline"),
        "loop_hours": request.get("loop_hours"),
        "max_rounds": request.get("max_rounds", 0),
    }, []


@functools.cache
def main_contracts(root):
    sys.path.insert(1, str(root))
    sys.path.insert(2, str(root / "harness/scripts"))
    from aklr.core.contract.registry import ContractRegistry
    from aklr.core.validation import OpBench

    return ContractRegistry.default(), OpBench


def schema_validation_errors(root, schema_path, data, points):
    registry, op_bench = main_contracts(root)
    try:
        schema = registry.parse_schema(data, schema_path)
        ranks = op_bench.for_op(schema.op_type).ranks(schema)
    except ValueError as error:
        return [
            f"schema {schema_path!r} is not a schema of main's contracts: {str(error).splitlines()[0]}"
        ], None
    reasons = []
    if points is not None:
        from forge_task.schema import SchemaError, Workload, scored_case_ids

        workloads = tuple(Workload(axes=workload["axes"]) for workload in json.loads(data)["workloads"])
        try:
            scored_case_ids(workloads, points)
        except SchemaError as error:
            reasons.append(str(error))
    if not kernel_campaign.is_strict_integer(ranks) or not 1 <= ranks <= NODE_GPUS:
        reasons.append(f"schema {schema_path!r} runs on {ranks!r} GPUs, not 1 to the {NODE_GPUS} of a node")
        ranks = None
    return reasons, ranks


def campaign_validation_errors(campaign, root):
    target = campaign["target"]
    source = subprocess.run(["git", "-C", str(root), "show", f"HEAD:{target['schema']}"], capture_output=True)
    if source.returncode:
        return [f"schema {target['schema']!r} is not a schema file at the baseline"], None
    expected = "reoptimize" if json.loads(source.stdout)["kernel"]["sources"] else "new"
    if campaign["mode"] != expected:
        return [f"{target['schema']} requires mode {expected}"], None
    return schema_validation_errors(root, target["schema"], source.stdout, target["points"])


def read_image(root):
    image = json.loads((root / "stack.json").read_text()).get("aiter_image")
    if not progress.is_text(image, IMAGE_PATTERN):
        raise CampaignValidationError(
            [f"stack.json's aiter_image {image!r} is not an image the GPU runner takes"]
        )
    return image


def read_request_status(issue, now):
    try:
        path = Path(os.environ["RUNNER_TEMP"]) / REQUEST_FILE
        request = progress.read_status(json.loads(path.read_text()), now)
        if request["issue"] != int(issue):
            raise ValueError(f"{REQUEST_FILE} is not issue #{issue}'s request")
        return request
    except (OSError, ValueError) as error:
        print(f"manager.py: request #{issue} is unconfigured: {error}", file=sys.stderr)
        return None


def validate_and_write_spec(config, inputs, root, output_dir):
    run = os.environ["GITHUB_RUN_ID"]
    issue = inputs.get("issue") or ""
    if not isinstance(issue, str) or not re.fullmatch(r"[1-9][0-9]{0,9}", issue):
        raise CampaignValidationError([f"the issue {issue!r} is not a number"])
    now = datetime.now(timezone.utc)
    request_status = read_request_status(issue, now)
    campaign, reasons = parse_campaign_inputs(inputs, request_status)
    request = get_github_json(f"/issues/{issue}")
    if request.get("state") != "open":
        reasons.append(f"issue #{issue} is {request.get('state')}, not open")
    if RUNNING_LABEL not in [label["name"] for label in request.get("labels", [])]:
        reasons.append(f"issue #{issue} does not have the label {RUNNING_LABEL}")
    if reasons:
        raise CampaignValidationError(reasons)
    current_sha = run_git(root, "rev-parse", "HEAD").strip()
    main_sha = request_status.get("baseline_sha", current_sha)
    baseline_root = root
    if main_sha != current_sha:
        compared = GitHubClient().request("GET", f"/compare/{main_sha}...{current_sha}")
        if compared.get("status") != "ahead":
            raise CampaignValidationError([f"{main_sha} is not in the history of main at {current_sha}"])
        baseline_root = root / "shepherd-baseline"
        if run_git(baseline_root, "rev-parse", "HEAD").strip() != main_sha:
            raise CampaignValidationError(["the baseline checkout does not match the accepted baseline"])
    reasons, ranks = campaign_validation_errors(campaign, baseline_root)
    declared = campaign.pop("gpus")
    if ranks is not None and declared is not None and ranks != declared:
        reasons.append(f"runs on {ranks} GPUs, not the declared {declared}")
    minutes = progress.MAX_CAMPAIGN_MINUTES
    if campaign["deadline"]:
        left = progress.parse_time(campaign["deadline"], "deadline") - now
        minutes = min(minutes, int(left.total_seconds() // 60))
    if minutes < progress.MIN_CAMPAIGN_MINUTES:
        reasons.append(
            f"{minutes} minutes are left, under the {progress.MIN_CAMPAIGN_MINUTES} a campaign needs"
        )
    if reasons:
        raise CampaignValidationError([f"{campaign['slug']}: {reason}" for reason in reasons])
    image = read_image(baseline_root)
    runtime = config["runtime"]
    env = {
        "MAIN_SHA": main_sha,
        "REPOSITORY": os.environ["GITHUB_REPOSITORY"],
        "TIMEOUT_MINUTES": str(minutes),
        "CLAUDE_VERSION": runtime["claude_version"],
        "EFFORT": runtime["effort"],
        "POD_GPUS": str(ranks),
    }
    spec = campaign | {"id": f"c{run}", "issue": issue, "loop_hours": campaign["loop_hours"] or minutes / 60}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "spec.json").write_text(json.dumps(spec) + "\n")
    (output_dir / "container.env").write_text("".join(f"{name}={value}\n" for name, value in env.items()))
    return {"main_sha": main_sha, "image": image, "gpus": ranks, "timeout_minutes": minutes, "campaign": spec}


def download_artifact(artifact, max_archive_bytes):
    path = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/artifacts/{int(artifact)}/zip"
    with subprocess.Popen(
        ["timeout", "--kill-after=10", "600", "gh", "api", path],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as fetch:
        data = fetch.stdout.read(max_archive_bytes + 1)
        if len(data) > max_archive_bytes:
            fetch.terminate()
            raise ValueError(f"the artifact is larger than {max_archive_bytes} bytes")
        exit_code = fetch.wait()
    if exit_code:
        raise RuntimeError(
            f"gh api {path}: exit {exit_code}" + (", timed out" if exit_code in (124, 137) else "")
        )
    return data


def read_artifact_files(artifacts, name, max_bytes):
    """Return the files in the run's one unexpired artifact `name`, or None when the run has none."""
    matching = [
        item
        for item in artifacts
        if isinstance(item, dict) and not item.get("expired") and item.get("name") == name
    ]
    if not matching:
        return None
    (artifact,) = matching
    size = artifact.get("size_in_bytes")
    if type(artifact.get("id")) is not int or type(size) is not int or not 0 < size <= max_bytes:
        raise ValueError(f"{name} is not an artifact of at most {max_bytes} bytes")
    files, unpacked = {}, 0
    with zipfile.ZipFile(io.BytesIO(download_artifact(artifact["id"], max_bytes))) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            if member.filename in files:
                raise ValueError(f"{name} repeats {member.filename}")
            unpacked += member.file_size
            if unpacked > max_bytes:
                raise ValueError(f"{name} unpacks to more than {max_bytes} bytes")
            with archive.open(member) as file:
                files[member.filename] = file.read(max_bytes + 1)
    if sum(map(len, files.values())) > max_bytes:
        raise ValueError(f"{name} unpacks to more than {max_bytes} bytes")
    return files


def collect_run_record(run, output_dir, max_bytes):
    attempt = run.get("run_attempt") or 1
    slug = slug_from_title(run)
    record = {
        "issue": issue_number_from_title(run),
        "slug": slug,
        "title": (run.get("display_title") or "")[:300],
        "status": run.get("status"),
        "conclusion": run.get("conclusion"),
        "created": run.get("created_at"),
        "updated": run.get("updated_at"),
        "url": run.get("html_url"),
        "attempt": attempt,
        "returned": [],
        "failed": None,
    }
    if record["status"] != "completed":
        return record
    try:
        artifacts = fetch_paginated_items(f"/actions/runs/{run['id']}/artifacts", "artifacts")[0]
        files = read_artifact_files(artifacts, f"campaign-{attempt}", max_bytes)
        if files is None:
            record["failed"] = "the run returned no campaign artifact"
            return record
        for name in CAMPAIGN_ARTIFACT_FILES:
            if name in files:
                output_dir.mkdir(parents=True, exist_ok=True)
                (output_dir / name).write_bytes(files[name])
                record["returned"].append(name)
        data = json.loads(files["result.json"]) if "result.json" in files else None
    except ARTIFACT_ERRORS as error:
        record["failed"] = f"{type(error).__name__}: {error}"[:1000]
        return record
    if not isinstance(data, dict):
        return record
    # Full measurements and logs live beside the patch. The index needs only the facts that decide what is next.
    evidence = {key: data.get(key) for key in LOOP_FIELDS}
    if isinstance(data.get("loop"), dict):
        evidence["iteration"] = data["loop"].get("iteration")
    validation = data.get("validation")
    if files.get("changes.patch") and isinstance(validation, dict):
        evidence.update({key: data.get(key) for key in CANDIDATE_FIELDS})
        evidence["validation"] = {key: validation.get(key) for key in ("base", "head", "problems", "scored")}
    record["results"] = {slug: evidence}
    return record


def read_wake_handoff(path):
    if not path.exists():
        return None, None
    handoff = json.loads(path.read_text())
    if isinstance(handoff, dict) and set(handoff) == {"resume", "running"}:
        resume, running = handoff["resume"], handoff["running"]
        if resume is None and (running is None or progress.is_whole_number(running, 1)):
            return None, running
        if (
            running is None
            and isinstance(resume, dict)
            and set(resume) == {"issue", "run_id", "attempt"}
            and progress.is_whole_number(resume["issue"], 1)
            and progress.is_text(resume["run_id"], RUN_ID_PATTERN)
            and progress.is_whole_number(resume["attempt"], 1)
        ):
            return resume, None
    raise ValueError(f"{path} is not a wake handoff: {{resume, running}}")


def parse_open_run_ids(text):
    run_ids = json.loads(text)
    if not isinstance(run_ids, list) or not all(progress.is_whole_number(run_id, 1) for run_id in run_ids):
        raise ValueError(f"--open-runs is {text!r}, not a JSON list of run ids")
    return [str(run_id) for run_id in run_ids]


def list_request_runs(since, issue, resume, open_run_ids):
    reasons = []
    try:
        runs = fetch_items_created(
            f"/actions/workflows/{WORKFLOW}/runs", "workflow_runs", parse_github_time(since)
        )
        repository = os.environ["GITHUB_REPOSITORY"]
        runs = [run for run in runs if kernel_campaign.is_main_dispatch(run, repository)]
    except RuntimeError as error:
        runs, reasons = [], [f"{error} runs created since {since}"]
    request_runs = {
        str(run["id"]): run for run in runs if issue is None or issue_number_from_title(run) == issue
    }
    # A wake may have queued behind a rerun. Harvest the verified current attempt once.
    if resume is not None:
        run_id = resume["run_id"]
        request_runs[run_id] = kernel_campaign.fetch_request_run(
            GitHubClient(), run_id, issue, minimum_attempt=resume["attempt"]
        )
    for run_id in open_run_ids:
        if run_id not in request_runs:
            request_runs[run_id] = kernel_campaign.fetch_request_run(GitHubClient(), run_id, issue)
    return request_runs.values(), reasons


def build_campaign_index(config, output_dir, open_run_ids):
    result_policy = config["results"]
    resume, running = read_wake_handoff(output_dir.parent / WAKE_HANDOFF_FILENAME)
    scope = resume["issue"] if resume is not None else running
    issue = None if scope is None else str(scope)
    now = datetime.now(timezone.utc)
    since = (now - timedelta(hours=result_policy["created_within_hours"])).strftime(progress.TIME_FORMAT)
    request_status = None if issue is None else read_request_status(issue, now)
    if request_status is not None:
        since = request_status["started"]
    workflow_runs, incomplete_reasons = list_request_runs(since, issue, resume, open_run_ids)
    index = {"campaigns": {}, "complete": not incomplete_reasons}
    output_dir.mkdir(parents=True, exist_ok=True)
    if incomplete_reasons:
        index["incomplete"] = "; ".join(incomplete_reasons)
        print(f"manager.py: {index['incomplete']}", file=sys.stderr)
    for run in workflow_runs:
        run_id = str(run["id"])
        if run_id.isdigit():
            index["campaigns"][run_id] = collect_run_record(
                run, output_dir / run_id, result_policy["artifact_max_mb"] << 20
            )
    if request_status:
        index.update(
            {key: request_status.get(key) for key in ("issue", "started", "baseline_sha", "targets")}
        )
    (output_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    if issue is not None:
        snapshot = progress.calculate(request_status, index, issue, now)
        if request_status:
            snapshot["launchable"] = progress.launchable(snapshot)
        (output_dir / "progress.json").write_text(json.dumps(snapshot, indent=2, allow_nan=False) + "\n")
    return index


def validate_dispatches(batch, request, snapshot):
    """Each dispatch is one launchable target, and no target is dispatched twice in a pass."""
    available = set(progress.launchable(snapshot | {"request": request}))
    selected = set()
    for inputs in batch:
        campaign, errors = parse_campaign_inputs(inputs, request)
        if errors:
            raise ValueError(errors)
        if campaign["slug"] not in available or campaign["slug"] in selected:
            raise ValueError(f"Target {campaign['slug']!r} is unknown, unavailable or dispatched twice")
        selected.add(campaign["slug"])


def defer_deliveries(items, capacity):
    """Withhold excess PRs, dependent outputs and completion while preserving independent dispatches."""
    deliveries = [item for item in items if item["type"] == "create_pull_request"]
    deferred = deliveries[capacity:]
    if not deferred:
        return items
    pending = [item for item in items if item not in deferred and item["type"] != "replace_label"]
    while deferred:
        ids = {item["output_id"] for item in deferred if item.get("output_id")}
        deferred = []
        for item in pending:
            dependencies = item.get("depends-on") or []
            if ids.intersection([dependencies] if isinstance(dependencies, str) else dependencies):
                deferred.append(item)
        pending = [item for item in pending if item not in deferred]
    return pending


def check_plan():
    temp = Path(os.environ["RUNNER_TEMP"])
    now = datetime.now(timezone.utc)
    proposal = temp / "proposed/request.json"
    request = progress.read_status(json.loads(proposal.read_text()), now)
    if request["issue"] != int(os.environ["ISSUE"]):
        raise ValueError("Wrong request")
    if not os.environ.get("CAMPAIGN"):
        source = os.environ["SOURCE_SHA256"]
        if os.environ.get("REQUEST_RUN"):
            previous = progress.read_status(
                json.loads((temp / "campaign-progress/request.json").read_text()), now
            )
            if previous["issue"] != request["issue"]:
                raise ValueError("Wrong accepted request")
            if os.environ["RELABELED"] != "true" or previous["source_sha256"] == source:
                proposal.write_text(json.dumps(previous) + "\n")
                return
        if "baseline_sha" not in request or any("gpus" not in row for row in request["targets"]):
            raise ValueError("Record baseline and ranks for all targets, with only user limits")
        if any(row["mode"] not in ("new", "reoptimize") for row in request["targets"]):
            raise ValueError("Use new or reoptimize for each target")
        proposal.write_text(json.dumps(request | {"source_sha256": source}) + "\n")
        return
    snapshot = json.loads((temp / "campaign-progress/progress.json").read_text())
    previous = snapshot["request"]
    prior = previous.pop("retired", [])
    fixed = {k: v for k, v in request.items() if k != "retired"}
    if previous != fixed or not set(prior).issubset(request.get("retired", [])):
        raise ValueError("Accepted parameters and retired targets are immutable")
    output = Path(os.environ["AGENT_OUTPUT"])
    document = json.loads(output.read_text())
    items = defer_deliveries(document["items"], int(os.environ["DELIVERY_SLOTS"]))
    batch = [item["inputs"] for item in items if item["type"] == "dispatch_workflow"]
    if batch:
        if any(item["type"] == "replace_label" and item["label_to_add"] != RUNNING_LABEL for item in items):
            raise ValueError("A dispatching request must stay running")
        validate_dispatches(batch, request, snapshot)
    if len(items) != len(document["items"]):
        output.write_text(json.dumps(document | {"items": items}))


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "collect-results"):
        command = commands.add_parser(name)
        command.add_argument("--playbook", required=True)
        command.add_argument("--out", required=True)
        if name == "collect-results":
            command.add_argument("--open-runs", default="[]")
    commands.add_parser("check-plan")
    args = parser.parse_args(argv)
    if args.command == "check-plan":
        check_plan()
        return 0
    config = read_json_block(args.playbook, TASK_CONFIG_SECTION)
    if args.command == "collect-results":
        build_campaign_index(config, Path(args.out), parse_open_run_ids(args.open_runs))
        return 0
    root = Path(run_git(Path(args.playbook).resolve().parent, "rev-parse", "--show-toplevel").rstrip("\n"))
    try:
        inputs = json.loads(os.environ["SHEPHERD_INPUTS_JSON"])
        if not isinstance(inputs, dict):
            raise CampaignValidationError(["the inputs are not a JSON object"])
        summary = validate_and_write_spec(config, inputs, root, Path(args.out))
    except CampaignValidationError as error:
        print(json.dumps({"refused": error.args[0]}))
        return 1
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        ImportError,
        GitHubApiError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"manager.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
