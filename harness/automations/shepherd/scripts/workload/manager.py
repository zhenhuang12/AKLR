import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[5]
BENCHMARKS_DIR = REPOSITORY_ROOT / "benchmarks"
sys.path.insert(0, str(SCRIPTS_DIR))
import http_transport
from campaign.manager import (
    POD_AFTER_CAMPAIGN_MINUTES,
    RUNNING_LABEL,
    SAFE_CONFIG_PATH,
    SLUG_PATTERN,
    TASK_CONFIG_SECTION,
    WORKFLOW_INPUT_FIELDS,
    CampaignValidationError,
    fetch_branch_tip_sha,
    list_campaign_runs,
    parse_cpu_count,
    run_git,
    target_branch_pattern,
)
from github.api import get_github_json
from github.run_on_safe import campaign_count_from_title, is_strict_integer, issue_number_from_title
from safe.config import RESOURCE_FIELDS, parse_integer, read_json_block
from safe.config import SECTION as RESOURCE_SECTION

TASK_ID = "optimize-and-deliver-inference-workload"
PAYLOAD_FIELDS = (
    "slug",
    "stage",
    "suite",
    "model",
    "framework",
    "branch",
    "points",
    "duration_s",
    "profile_windows",
    "capture_minutes",
)
STAGES = ("profile", "capture", "e2e-verify")
SUITES = ("e2e_perf", "agentx")
FRAMEWORKS = ("sglang", "vllm")
TARGET = "mi355x"
MAX_DURATION_SECONDS = 3600
HF_HUB_DIR = "/shared_nfs/huggingface/hub"
WORKER_MAX_MINUTES = 280
WORKER_MIN_MINUTES = 30
MODEL_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
AGENTX_POINT_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*:[1-9][0-9]{0,5}")
DOCKER_HUB_AUTH = "https://auth.docker.io/token"
DOCKER_HUB_REGISTRY = "https://registry-1.docker.io"
MANIFEST_ACCEPT = ", ".join(
    (
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    )
)
REGISTRY_MAX_BYTES = 4 << 20
REGISTRY_REDIRECTS = 5
REDIRECT_STATUSES = (301, 302, 303, 307, 308)
IMAGE_PLATFORM = {"os": "linux", "architecture": "amd64"}


def load_benchmarks():
    if str(BENCHMARKS_DIR) not in sys.path:
        sys.path.insert(0, str(BENCHMARKS_DIR))
    from utils import image

    return image


def registry_get(url, headers):
    """GET url, following a redirect without the registry's token to another host."""
    for _ in range(REGISTRY_REDIRECTS + 1):
        request = urllib.request.Request(url, headers={**headers, "User-Agent": http_transport.USER_AGENT})
        try:
            with http_transport.OPENER.open(request, timeout=60) as response:
                data = response.read(REGISTRY_MAX_BYTES + 1)
        except urllib.error.HTTPError as error:
            location = error.headers.get("Location")
            if error.code not in REDIRECT_STATUSES or not location:
                raise RuntimeError(f"GET {urllib.parse.urlsplit(url).path}: {error.code}") from None
            target = urllib.parse.urljoin(url, location)
            if urllib.parse.urlsplit(target).scheme != "https":
                raise RuntimeError(f"GET {urllib.parse.urlsplit(url).path}: redirected off https") from None
            if urllib.parse.urlsplit(target).netloc != urllib.parse.urlsplit(url).netloc:
                headers = {name: value for name, value in headers.items() if name != "Authorization"}
            url = target
            continue
        if len(data) > REGISTRY_MAX_BYTES:
            raise RuntimeError(
                f"GET {urllib.parse.urlsplit(url).path}: larger than {REGISTRY_MAX_BYTES} bytes"
            )
        return data
    raise RuntimeError(f"GET {urllib.parse.urlsplit(url).path}: more than {REGISTRY_REDIRECTS} redirects")


def split_image(image):
    name, digest = image.rsplit("@", 1)
    if ":" in name.rsplit("/", 1)[-1]:
        name = name.rsplit(":", 1)[0]
    return name, digest


def docker_hub_repository(name):
    first = name.split("/", 1)[0]
    if "/" in name and ("." in first or ":" in first or first == "localhost"):
        raise ValueError(f"{name} is not on Docker Hub, and no skopeo is here to read its registry")
    return name if "/" in name else f"library/{name}"


def fetch_verified(url, headers, digest):
    data = registry_get(url, headers)
    if "sha256:" + hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{urllib.parse.urlsplit(url).path} does not have the digest {digest}")
    return data


def docker_hub_inspection(image):
    """What `skopeo inspect --config --raw` and registry_inspection give, read from Docker Hub with urllib."""
    name, digest = split_image(image)
    repository = docker_hub_repository(name)
    query = urllib.parse.urlencode(
        {"service": "registry.docker.io", "scope": f"repository:{repository}:pull"}
    )
    token = json.loads(registry_get(f"{DOCKER_HUB_AUTH}?{query}", {})).get("token")
    if not isinstance(token, str) or not token:
        raise ValueError(f"Docker Hub gave no pull token for {repository}")
    headers = {"Authorization": f"Bearer {token}", "Accept": MANIFEST_ACCEPT}
    base = f"{DOCKER_HUB_REGISTRY}/v2/{repository}"
    manifest = json.loads(fetch_verified(f"{base}/manifests/{digest}", headers, digest))
    if isinstance(manifest.get("manifests"), list):
        chosen = [
            item
            for item in manifest["manifests"]
            if isinstance(item, dict)
            and all((item.get("platform") or {}).get(key) == value for key, value in IMAGE_PLATFORM.items())
        ]
        if not chosen:
            raise ValueError(
                f"{image} has no {IMAGE_PLATFORM['os']}/{IMAGE_PLATFORM['architecture']} manifest"
            )
        platform_digest = chosen[0]["digest"]
        manifest = json.loads(fetch_verified(f"{base}/manifests/{platform_digest}", headers, platform_digest))
    config_digest = (manifest.get("config") or {}).get("digest")
    if not isinstance(config_digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", config_digest):
        raise ValueError(f"{image}'s manifest names no config blob")
    config = json.loads(fetch_verified(f"{base}/blobs/{config_digest}", headers, config_digest))
    if not isinstance(config, dict) or not isinstance(config.get("config"), dict):
        raise ValueError(f"{image}: the image config has no config object")
    return {
        "Id": config_digest,
        "RepoDigests": [f"{name}@{digest}"],
        "Config": {"Env": config["config"].get("Env")},
    }


def fetch_registry_inspection(image):
    """The image's inspection as execution.json holds it: skopeo's when it is here, else Docker Hub's API."""
    image_module = load_benchmarks()
    if shutil.which("skopeo"):
        inspection = image_module.registry_inspection(image)
    else:
        inspection = docker_hub_inspection(image)
    image_module.verify_image(image, inspection)
    image_module.image_environment(inspection)
    return inspection


def parse_payload(inputs, limits):
    reasons = [
        f"has the input {name!r}, which is not a run's"
        for name in sorted(set(inputs) - set(WORKFLOW_INPUT_FIELDS))
    ]
    for name in WORKFLOW_INPUT_FIELDS:
        value = inputs.get(name)
        if name in RESOURCE_FIELDS:
            if value is not None and (isinstance(value, bool) or not isinstance(value, (str, int, float))):
                reasons.append(f"input {name!r} is neither a number nor a string")
            elif name == "timeout_minutes" and value not in (None, "") and parse_integer(value) is None:
                reasons.append(f"input {name!r} {value!r} is not a whole number")
            elif name == "cpu" and value not in (None, "") and parse_cpu_count(value) is None:
                reasons.append(f"input {name!r} {value!r} is not a positive whole number")
        elif not isinstance(value, str):
            reasons.append(f"input {name!r} is not a string")
    if isinstance(inputs.get("task"), str) and inputs["task"] != TASK_ID:
        reasons.append(f"task {inputs['task']!r} is not {TASK_ID}")
    try:
        payload = json.loads(inputs["payload"]) if isinstance(inputs.get("payload"), str) else None
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        return None, reasons + ["payload is not a JSON object"]
    reasons += [
        f"payload has {name!r}, which is not one of {', '.join(PAYLOAD_FIELDS)}"
        for name in sorted(set(payload) - set(PAYLOAD_FIELDS))
    ]
    slug = payload.get("slug")
    if not isinstance(slug, str) or not SLUG_PATTERN.fullmatch(slug):
        reasons.append(f"slug {slug!r} is not lowercase words joined by hyphens")
    for name, allowed in (("stage", STAGES), ("suite", SUITES), ("framework", FRAMEWORKS)):
        if payload.get(name) not in allowed:
            reasons.append(f"{name} {payload.get(name)!r} is not one of {', '.join(allowed)}")
    model = payload.get("model")
    if not isinstance(model, str) or not MODEL_PATTERN.fullmatch(model):
        reasons.append(f"model {model!r} is not a model id")
    branch = payload.get("branch")
    if branch is not None and not isinstance(branch, str):
        reasons.append("branch is not a string")
    duration = payload.get("duration_s")
    if duration is not None and (not is_strict_integer(duration) or not 0 < duration <= MAX_DURATION_SECONDS):
        reasons.append(
            f"duration_s {duration!r} is not a whole number of seconds from 1 to {MAX_DURATION_SECONDS}"
        )
    elif duration is not None and payload.get("suite") == "e2e_perf":
        reasons.append("duration_s is for agentx: an e2e_perf point runs its workload's prompts")
    values = {}
    for name in ("profile_windows", "capture_minutes"):
        value, allowed = payload.get(name), limits[name]
        if value is None:
            values[name] = allowed["default"]
        elif not is_strict_integer(value) or not allowed["min"] <= value <= allowed["max"]:
            reasons.append(f"{name} {value!r} is outside limits.{name}, {allowed['min']} to {allowed['max']}")
        else:
            values[name] = value
    points = payload.get("points")
    if points is not None:
        if not isinstance(points, list) or not points:
            reasons.append("points is neither null nor a non-empty JSON list")
            points = None
        elif len({json.dumps(point) for point in points}) != len(points):
            reasons.append("points names a point twice")
    request = {
        "slug": slug,
        "stage": payload.get("stage"),
        "suite": payload.get("suite"),
        "model": model,
        "framework": payload.get("framework"),
        "branch": branch or None,
        "points": points,
        "duration_s": duration,
        **values,
    }
    return request, reasons


def resolve_e2e_perf(request):
    from e2e_perf import model_config

    config = model_config.load_config(model_config.DEFAULT_CONFIG)
    groups = [
        group
        for group in model_config.groups(config, request["model"], request["framework"])
        if group["target"]["id"] == TARGET
    ]
    if len(groups) != 1:
        raise ValueError(
            f"e2e.yaml serves {request['model']} with {request['framework']} on {TARGET} not once"
        )
    group = groups[0]
    recipe = model_config.load_recipe(group)
    reasons, concurrency = [], group["workloads"][0]["concurrency"]
    for point in request["points"] or []:
        if not is_strict_integer(point) or point not in concurrency:
            reasons.append(
                f"points names {point!r}, which is no concurrency of {request['model']}: {concurrency}"
            )
    return {
        "hardware": group["hardware"],
        "weights": group["weights"],
        "recipe_gpus": recipe["gpus"],
    }, reasons


def resolve_agentx(request, image):
    from agentx import serving_config
    from agentx.model_config import model_config, select_runs
    from agentx.utils import DEFAULT_CONFIG, load_config

    config = load_config(DEFAULT_CONFIG)
    select_runs(config, request["model"], TARGET, request["framework"])
    definition = model_config(config, request["model"], TARGET, request["framework"])
    path = serving_config.recipe_path(DEFAULT_CONFIG, definition)
    spec = serving_config.build_run(json.loads(path.read_text(encoding="utf-8")), definition, image)
    reasons = []
    points = request["points"] or []
    bad = [
        point for point in points if not isinstance(point, str) or not AGENTX_POINT_PATTERN.fullmatch(point)
    ]
    reasons += [f"points names {point!r}, which is not an arm:conc of the recipe" for point in bad]
    if points and not bad:
        try:
            serving_config.narrow_selection(spec["selection"], ",".join(points), request["duration_s"])
        except serving_config.SelectionError as error:
            reasons.append(str(error))
    return {
        "hardware": definition["hardware"],
        "weights": definition["weights"],
        "recipe_gpus": max(point["gpus"] for point in spec["points"]),
    }, reasons


def resolve_workload(request):
    """The suite's own reading of the model, framework, points and image: refusal reasons, or the target."""
    image_module = load_benchmarks()
    image_key = image_module.KEYS[request["framework"]]
    image = image_module.ci_images()[request["framework"]]
    try:
        if request["suite"] == "e2e_perf":
            target, reasons = resolve_e2e_perf(request)
        else:
            target, reasons = resolve_agentx(request, image)
    except (ValueError, KeyError, TypeError, OSError) as error:
        return None, [
            f"{request['suite']} has no {TARGET} {request['framework']} run of {request['model']}: {error}"
        ]
    gpus = target["hardware"]["gpu_count"]
    if not is_strict_integer(gpus) or not target["recipe_gpus"] <= gpus <= 8:
        reasons.append(f"{request['model']} needs {gpus!r} GPUs, not a whole node of at most 8")
    return {**target, "gpus": gpus, "image": image, "image_key": image_key}, reasons


def resolve_worker_minutes(inputs):
    requested = inputs.get("timeout_minutes")
    if requested in (None, ""):
        requested = read_json_block(SAFE_CONFIG_PATH, RESOURCE_SECTION)["workload_defaults"][
            "timeout_minutes"
        ]
    minutes = parse_integer(requested)
    return None if minutes is None else min(WORKER_MAX_MINUTES, minutes - POD_AFTER_CAMPAIGN_MINUTES)


def validate_and_write_spec(config, inputs, root, output_dir):
    limits, run = config["limits"], os.environ["GITHUB_RUN_ID"]
    issue = inputs.get("issue") or ""
    if not isinstance(issue, str) or not re.fullmatch(r"[1-9][0-9]{0,9}", issue):
        raise CampaignValidationError([f"the issue {issue!r} is not a number"])
    request, reasons = parse_payload(inputs, limits)
    if request is None:
        raise CampaignValidationError(reasons)
    issue_state = get_github_json(f"/issues/{issue}")
    if issue_state.get("state") != "open":
        reasons.append(f"issue #{issue} is {issue_state.get('state')}, not open")
    if RUNNING_LABEL not in [label["name"] for label in issue_state.get("labels", [])]:
        reasons.append(f"issue #{issue} does not have the label {RUNNING_LABEL}")
    branch, branch_sha = request["branch"], None
    if branch is not None:
        if not target_branch_pattern(issue).fullmatch(branch):
            reasons.append(f"branch {branch!r} is not a branch shepherd/{issue}-<slug>")
        else:
            branch_sha = fetch_branch_tip_sha(issue, branch)
            if branch_sha is None:
                reasons.append(f"branch {branch!r} does not exist in the repository")
    target = None
    resolvable = request["suite"] in SUITES and request["framework"] in FRAMEWORKS
    if resolvable and isinstance(request["model"], str) and MODEL_PATTERN.fullmatch(request["model"]):
        target, target_reasons = resolve_workload(request)
        reasons += target_reasons
    minutes = resolve_worker_minutes(inputs)
    if minutes is not None and minutes < WORKER_MIN_MINUTES:
        reasons.append(
            f"timeout_minutes {inputs.get('timeout_minutes')} leaves the workload under {WORKER_MIN_MINUTES}"
            f" minutes after the pod's {POD_AFTER_CAMPAIGN_MINUTES}"
        )
    workflow_runs, incomplete_reason = list_campaign_runs({})
    earlier = sum(
        campaign_count_from_title(workflow_run)
        for workflow_run in workflow_runs
        if issue_number_from_title(workflow_run) == issue and str(workflow_run["id"]) != run
    )
    if incomplete_reason:
        reasons.append(f"{incomplete_reason} runs of the workflow: issue #{issue}'s runs cannot be counted")
    elif earlier + 1 > limits["campaigns_per_request"]:
        reasons.append(
            f"issue #{issue} has {earlier} campaigns, limits.campaigns_per_request is {limits['campaigns_per_request']}"
        )
    if reasons or target is None:
        raise CampaignValidationError(reasons or ["the workload could not be resolved"])
    execution = fetch_registry_inspection(target["image"])
    spec = {
        "id": f"w{run}",
        "issue": issue,
        **{name: request[name] for name in ("slug", "stage", "suite", "model", "framework", "branch")},
        "branch_sha": branch_sha,
        "points": request["points"],
        "duration_s": request["duration_s"],
        "profile_windows": request["profile_windows"],
        "capture_minutes": request["capture_minutes"],
        "gpus": target["gpus"],
        "image": target["image"],
        "hf_hub_dir": HF_HUB_DIR,
        "target": TARGET,
        "weights": target["weights"],
    }
    pod_spec = {
        "task": TASK_ID,
        "gpu": target["gpus"],
        "image_key": target["image_key"],
        "use_workspace_storage": True,
        "workspace_storage_readonly": True,
    }
    env = {
        "MAIN_SHA": run_git(root, "rev-parse", "HEAD"),
        "REPOSITORY": os.environ["GITHUB_REPOSITORY"],
        "TIMEOUT_MINUTES": str(minutes),
        "HF_HUB_DIR": HF_HUB_DIR,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, document in (("spec.json", spec), ("pod_spec.json", pod_spec), ("execution.json", execution)):
        (output_dir / name).write_text(json.dumps(document) + "\n")
    (output_dir / "container.env").write_text("".join(f"{name}={value}\n" for name, value in env.items()))
    return spec


def main(argv):
    parser = argparse.ArgumentParser(description="Check a run-on-safe run's inference workload stage.")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("check")
    command.add_argument("--playbook", required=True)
    command.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    config = read_json_block(args.playbook, TASK_CONFIG_SECTION)
    root = Path(run_git(Path(args.playbook).resolve().parent, "rev-parse", "--show-toplevel"))
    try:
        inputs_json = os.environ.get("SHEPHERD_INPUTS_JSON") or os.environ["SHEPHERD_INPUTS"]
        inputs = json.loads(inputs_json)
        if not isinstance(inputs, dict):
            raise CampaignValidationError(["the inputs are not a JSON object"])
        spec = validate_and_write_spec(config, inputs, root, Path(args.out))
    except CampaignValidationError as error:
        print(json.dumps({"refused": error.args[0]}))
        return 1
    print(json.dumps({"workload": spec}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"manager.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
