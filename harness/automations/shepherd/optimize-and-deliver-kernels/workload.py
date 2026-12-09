"""A request's workloads on Primus-SaFE: start one for an issue's campaigns, stop the issue's workloads, or
fetch what the shepherd's workloads that ended lately returned.

    workload.py start   --issue N --workspace NAME --campaigns FILE --config RESOURCES.md
    workload.py stop    --issue N --config RESOURCES.md
    workload.py results --config RESOURCES.md --out DIR

SaFE is at SHEPHERD_SAFE_URL, with the key SHEPHERD_SAFE_API_KEY; every list names one of job.workspaces. start
also reads the issue and the branches campaigns start from on GitHub (GITHUB_API_URL, GITHUB_REPOSITORY,
GH_TOKEN), and the target schemas from the checkout of main that holds --config. It prints {"workload": id},
or {"refused": [reasons]} and exits 1. stop prints {"stopped": [ids], "failed": {id: error}} and exits 1 when
one failed. results unpacks each block of each workload's log into DIR/<workload>/<block>/ and writes
DIR/index.json.
"""

import argparse
import base64
import binascii
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import ssl
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath

TAG = "SHEPHERD_ISSUE"
RUNNING = "shepherd:running"
ENDED = {"Succeeded", "Failed", "Stopped"}
FIELDS = {"target", "mode", "backend", "loop_hours", "model", "start_from"}
MODES = {"new", "reoptimize"}
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
WORKLOAD_ID = re.compile(r"[a-z0-9]([a-z0-9.-]{0,251}[a-z0-9])?")
REPORT_MINUTES = 20
LOG_WAIT_SECONDS = 600
MEMBERS = 16
ENTRYPOINT = "harness/automations/shepherd/optimize-and-deliver-kernels/campaign/entrypoint.sh"
MARK = re.compile(r"SHEPHERD_RESULT_(BEGIN|END) (\S{1,128}) ([0-9a-f]{64})(?: ([0-9]{1,7}))?\s*$")
CHUNK = re.compile(r"SHEPHERD_RESULT ([0-9a-f]{64}) (0|[1-9][0-9]{0,6}) ([A-Za-z0-9+/=]+)\s*$")
DONE = re.compile(r"SHEPHERD_DONE ([0-9]{1,3})\s*$")
ERROR = re.compile(r"SHEPHERD_ERROR (.*)$")


class Refused(Exception):
    pass


class Answered(RuntimeError):
    """An HTTP call that was answered with an error code."""

    def __init__(self, message, code):
        super().__init__(message)
        self.code = code


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def trusted():
    """The TLS trust of every call: the system's, and the CA of SHEPHERD_SAFE_CA (PEM) when SaFE's is private."""
    context = ssl.create_default_context()
    if extra := os.environ.get("SHEPHERD_SAFE_CA", "").strip():
        try:
            context.load_verify_locations(cadata=extra)
        except ssl.SSLError as error:
            raise ValueError(f"SHEPHERD_SAFE_CA is not a PEM certificate: {error}") from None
    return context


def call(method, url, token, body=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Authorization", f"Bearer {token}")
    request.add_header("Accept", "application/json")
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=60, context=trusted()) as answer:
            text = answer.read().decode()
    except urllib.error.HTTPError as error:
        said = error.read().decode(errors="replace")[:500]
        raise Answered(f"{method} {url.split('?')[0]}: {error.code} {said}", error.code) from None
    return json.loads(text) if text.strip() else {}


def read_config(path):
    manual = Path(path).read_text(encoding="utf-8")
    if not manual.startswith("---\n") or "\n---\n" not in manual:
        raise ValueError(f"{path} has no front matter")
    return json.loads(manual.removeprefix("---\n").split("\n---\n", 1)[0])


def github(path):
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    return call("GET", f"{api}/repos/{os.environ['GITHUB_REPOSITORY']}{path}", os.environ["GH_TOKEN"])


class Safe:
    """SaFE's workload API in the workspaces of job.workspaces, with the key SHEPHERD_SAFE_API_KEY."""

    def __init__(self, workspaces):
        self.api = os.environ["SHEPHERD_SAFE_URL"].rstrip("/") + "/api/v1"
        self.key = os.environ["SHEPHERD_SAFE_API_KEY"]
        self.workspaces = workspaces

    def call(self, method, path, body=None):
        return call(method, self.api + path, self.key, body)

    def listed(self, workspace, **query):
        query = urllib.parse.urlencode({"workspaceId": workspace, **query, "limit": 1000})
        return self.call("GET", f"/workloads?{query}")["items"]

    def download_log(self, workload, path, most):
        """SaFE dumps the whole log to S3 and answers 303 with a presigned URL, fetched without the key."""
        url = f"{self.api}/workloads/{urllib.parse.quote(workload)}/logs/download"
        body = json.dumps({"timeoutSecond": LOG_WAIT_SECONDS}).encode()
        request = urllib.request.Request(url, data=body, method="POST")
        request.add_header("Authorization", f"Bearer {self.key}")
        request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.build_opener(NoRedirect, urllib.request.HTTPSHandler(context=trusted())).open(
                request, timeout=LOG_WAIT_SECONDS + 60
            ) as answer:
                raise RuntimeError(f"POST {url}: {answer.status}, and no redirect to the log")
        except urllib.error.HTTPError as error:
            said = error.read().decode(errors="replace")[:500]
            if error.code not in (301, 302, 303, 307, 308) or not error.headers.get("Location"):
                raise Answered(f"POST {url}: {error.code} {said}", error.code) from None
            location = urllib.parse.urljoin(url, error.headers["Location"])
        if urllib.parse.urlsplit(location).scheme not in ("http", "https"):
            raise RuntimeError(f"POST {url}: the log is at {location.split('?')[0]}, not at an http URL")
        size = 0
        with (
            urllib.request.urlopen(location, timeout=600, context=trusted()) as answer,
            open(path, "wb") as out,
        ):
            while chunk := answer.read(1 << 20):
                size += len(chunk)
                if size > most:
                    raise ValueError(f"the log is larger than {most} bytes")
                out.write(chunk)


class Workload:
    """The workloads SaFE holds for one issue: those whose environment has SHEPHERD_ISSUE=<issue>."""

    def __init__(self, issue, config):
        if not re.fullmatch(r"[1-9][0-9]{0,9}", issue):
            raise ValueError(f"the issue {issue!r} is not a number")
        self.issue = issue
        self.config = config
        self.safe = Safe(config["job"]["workspaces"])

    def existing(self):
        return [
            item
            for workspace in self.safe.workspaces
            for item in self.safe.listed(workspace, envKey=TAG, envValue=self.issue)
        ]

    def stop(self):
        stopped, failed = [], {}
        for item in self.existing():
            if item["phase"] not in ENDED:
                try:
                    self.safe.call("POST", f"/workloads/{urllib.parse.quote(item['workloadId'])}/stop", {})
                    stopped.append(item["workloadId"])
                except (RuntimeError, OSError) as error:
                    failed[item["workloadId"]] = str(error)
        return stopped, failed

    def start(self, workspace, campaigns, root, issue):
        tips = branch_tips(self.issue, campaigns)
        reasons = self.refusals(workspace, campaigns, root, issue, tips)
        count, most = len(self.existing()), self.config["limits"]["workloads_per_request"]
        if count >= most:
            reasons.append(
                f"issue #{self.issue} has {count} workloads on SaFE, limits.workloads_per_request is {most}"
            )
        if reasons:
            raise Refused(reasons)
        name = f"shepherd-{self.issue}-{time.strftime('%y%m%d%H%M%S', time.gmtime())}"
        body = self.request(
            name, workspace, self.specs(name, campaigns, tips), git(root, "rev-parse", "HEAD")
        )
        return self.safe.call("POST", "/workloads", body)["workloadId"]

    def refusals(self, workspace, campaigns, root, issue, tips):
        job, limits = self.config["job"], self.config["limits"]
        reasons = []
        if workspace not in job["workspaces"]:
            reasons.append(f"workspace {workspace!r} is not one of job.workspaces {job['workspaces']}")
        if issue.get("state") != "open":
            reasons.append(f"issue #{self.issue} is {issue.get('state')}, not open")
        if RUNNING not in [label["name"] for label in issue.get("labels", [])]:
            reasons.append(f"issue #{self.issue} does not have the label {RUNNING}")
        if not isinstance(campaigns, list) or not campaigns:
            return [*reasons, "campaigns is not a list of at least one campaign"]
        if len(campaigns) > limits["campaigns_per_workload"]:
            most = limits["campaigns_per_workload"]
            reasons.append(f"{len(campaigns)} campaigns, limits.campaigns_per_workload is {most}")
        for n, item in enumerate(campaigns):
            found = campaign_refusals(item, limits, root, self.issue, tips)
            reasons += [f"campaign {n}: {reason}" for reason in found]
        return reasons

    def specs(self, name, campaigns, tips):
        hours = self.config["limits"]["loop_hours"]["default"]
        plateau = self.config["runtime"]["plateau_rounds"]
        specs = []
        for card, item in enumerate(campaigns):
            spec = {
                "id": f"{name}-c{card}",
                "card": card,
                **item,
                "loop_hours": hours if item.get("loop_hours") is None else item["loop_hours"],
                "plateau_rounds": plateau,
            }
            if item.get("start_from") is not None:
                spec["start_from"] = {"branch": item["start_from"], "sha": tips[item["start_from"]]}
            specs.append(spec)
        return specs

    def request(self, name, workspace, specs, sha):
        job, runtime = self.config["job"], self.config["runtime"]
        repository = os.environ["GITHUB_REPOSITORY"]
        env = {
            TAG: self.issue,
            "SHEPHERD_WORKLOAD": name,
            "SHEPHERD_CAMPAIGNS": json.dumps(specs),
            "SHEPHERD_MODEL_SECRET": job["model_secret"],
            "SHEPHERD_IMAGE": job["image"],
            "MAIN_SHA": sha,
            "REPOSITORY": repository,
            "TIMEOUT_MINUTES": str(job["timeout_minutes"] - REPORT_MINUTES),
            "HYPERLOOM_SHA": runtime["hyperloom_sha"],
            "CLAUDE_VERSION": runtime["claude_version"],
            "EFFORT": runtime["effort"],
        }
        resources = {"replica": 1, "cpu": str(job["cpus"]), "gpu": str(job["gpus"]), "memory": job["memory"]}
        return {
            "workloadId": name,
            "displayName": f"shepherd-{self.issue}",
            "description": f"shepherd request {repository}#{self.issue}",
            "workspaceId": workspace,
            "groupVersionKind": {"group": "", "version": "v1", "kind": "PyTorchJob"},
            "images": [job["image"]],
            "resources": [resources],
            "entryPoints": [base64.b64encode(entry(repository, sha).encode()).decode()],
            "env": env,
            "labels": {"shepherd-issue": self.issue},
            "secrets": [{"id": job["model_secret"], "type": "general"}],
            "timeout": job["timeout_minutes"] * 60,
        }


def target_branch(issue):
    return re.compile(rf"shepherd/{issue}-[a-z0-9]+(?:-[a-z0-9]+)*")


def branch_tips(issue, campaigns):
    """The tip of each well-formed start_from branch the campaigns name; None for one the repository lacks."""
    tips = {}
    for item in campaigns if isinstance(campaigns, list) else []:
        branch = item.get("start_from") if isinstance(item, dict) else None
        if isinstance(branch, str) and target_branch(issue).fullmatch(branch) and branch not in tips:
            try:
                tips[branch] = github(f"/git/ref/heads/{urllib.parse.quote(branch, safe='/')}")["object"][
                    "sha"
                ]
            except Answered as error:
                if error.code != 404:
                    raise
                tips[branch] = None
    return tips


def campaign_refusals(item, limits, root, issue, tips):
    if not isinstance(item, dict):
        return ["is not an object"]
    reasons = [f"has the field {field!r}, which is not a campaign's" for field in sorted(set(item) - FIELDS)]
    target = item.get("target")
    if (
        not isinstance(target, dict)
        or set(target) - {"schema", "points"}
        or not isinstance(target.get("schema"), str)
    ):
        reasons.append("target is not {schema, points}")
    else:
        schema = schema_on_main(root, target["schema"])
        if schema is None:
            reasons.append(f"target.schema {target['schema']!r} is not a schema file on main")
        else:
            reasons += points_refusals(target.get("points"), schema)
    if item.get("mode") not in MODES:
        reasons.append(f"mode {item.get('mode')!r} is not one of {sorted(MODES)}")
    for field in ("backend", "model"):
        if not isinstance(item.get(field), str) or not NAME.fullmatch(item[field]):
            reasons.append(f"{field} {item.get(field)!r} is not a name")
    hours, allowed = item.get("loop_hours"), limits["loop_hours"]
    if hours is not None and (
        isinstance(hours, bool)
        or not isinstance(hours, (int, float))
        or not allowed["min"] <= hours <= allowed["max"]
    ):
        reasons.append(
            f"loop_hours {hours!r} is outside limits.loop_hours, {allowed['min']} to {allowed['max']}"
        )
    branch = item.get("start_from")
    if branch is not None:
        if not isinstance(branch, str) or not target_branch(issue).fullmatch(branch):
            reasons.append(f"start_from {branch!r} is not a branch shepherd/{issue}-<slug>")
        elif tips.get(branch) is None:
            reasons.append(f"start_from {branch!r} does not exist in the repository")
    return reasons


def points_refusals(points, schema):
    if points is None:
        return []
    if not isinstance(points, list) or not points or not all(isinstance(point, dict) for point in points):
        return ["target.points is neither null nor a list of Points' axes"]
    axes = [workload.get("axes") for workload in schema.get("workloads", []) if isinstance(workload, dict)]
    reasons = [
        f"target.points names {point}, which is no Point of the schema"
        for point in points
        if point not in axes
    ]
    if len({json.dumps(point, sort_keys=True) for point in points}) != len(points):
        reasons.append("target.points names a Point twice")
    return reasons


def schema_on_main(root, schema):
    """The schema file at main's HEAD, or None when the path is not one."""
    path = PurePosixPath(schema)
    if path.is_absolute() or ".." in path.parts or path.parts[:1] != ("aklr",) or "impls" not in path.parts:
        return None
    if path.suffix != ".json":
        return None
    shown = subprocess.run(["git", "-C", str(root), "show", f"HEAD:{path}"], capture_output=True, text=True)
    try:
        found = json.loads(shown.stdout) if shown.returncode == 0 else None
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def entry(repository, sha):
    url = shlex.quote(f"https://github.com/{repository}.git")
    fetch = f'git -C "$d" fetch -q --depth 1 {url} {shlex.quote(sha)}'
    return "\n".join(
        [
            "set -e",
            'd=$(mktemp -d) && git -C "$d" init -q',
            f"for try in 1 2 3; do {fetch} && break; sleep 20; done",
            'git -C "$d" checkout -q FETCH_HEAD || { echo "SHEPHERD_ERROR the repository could not be fetched"; exit 1; }',
            f'exec bash "$d/{ENTRYPOINT}"',
        ]
    )


def blocks(lines):
    """The result blocks a workload's log holds, {name: archive}, with a reason in place of a block that is not
    whole; the code of the pod's last SHEPHERD_DONE line; and its last SHEPHERD_ERROR."""
    begins, ends, chunks, code, error = {}, set(), {}, None, None
    for line in lines:
        if found := CHUNK.search(line):
            sha, n, data = found.groups()
            chunks.setdefault(sha, {})[n] = data
        elif found := MARK.search(line):
            kind, name, sha, count = found.groups()
            if NAME.fullmatch(name) and kind == "BEGIN" and count is not None:
                begins.setdefault(name, {})[sha, int(count)] = None
            elif NAME.fullmatch(name) and kind == "END":
                ends.add((name, sha))
        elif found := DONE.search(line):
            code = int(found.group(1))
        elif found := ERROR.search(line):
            error = found.group(1).strip()[:500]
    found, judged = {}, {}
    for name, started in begins.items():
        for sha, count in reversed(started):
            if (name, sha) not in ends:
                found[name] = "the block has no end line"
                continue
            if (sha, count) not in judged:
                judged[sha, count] = whole(sha, count, chunks.get(sha, {}))
            found[name] = judged[sha, count]
            if isinstance(found[name], bytes):
                break
    return found, code, error


def whole(sha, count, parts):
    """The archive that `count` numbered lines of one sha256 make, or why they do not make it."""
    if len(parts) != count or any(str(n) not in parts for n in range(count)):
        return f"the block lacks {max(count - len(parts), 1)} of its {count} lines"
    try:
        archive = b"".join(base64.b64decode(parts[str(n)], validate=True) for n in range(count))
    except binascii.Error:
        return "the block is not base64"
    if hashlib.sha256(archive).hexdigest() != sha:
        return "the block does not match its sha256"
    return archive


def unpack(archive, out, most):
    """Write a block's files into the new directory out: plain regular files only, at most `most` bytes."""
    if len(archive) > most:
        raise ValueError(f"the block is larger than {most} bytes")
    try:
        unzipper = zlib.decompressobj(wbits=31)
        plain = unzipper.decompress(archive, most + (1 << 16))
        if unzipper.unconsumed_tail or not unzipper.eof:
            raise ValueError(f"the block unpacks to more than {most} bytes, or is cut")
        with tarfile.open(fileobj=io.BytesIO(plain), mode="r:") as packed:
            members, size = [], 0
            for member in packed:
                if not member.isreg():
                    raise ValueError(f"{member.name!r} is not a regular file")
                if not NAME.fullmatch(member.name) or member.name in [kept.name for kept in members]:
                    raise ValueError(f"{member.name!r} is not a plain file name of its own")
                size += member.size
                if size > most or len(members) >= MEMBERS:
                    raise ValueError(f"the block holds more than {most} bytes or {MEMBERS} files")
                members.append(member)
            out.parent.mkdir(parents=True, exist_ok=True)
            staged = Path(tempfile.mkdtemp(dir=out.parent, prefix=f".{out.name}."))
            try:
                for member in members:
                    (staged / member.name).write_bytes(packed.extractfile(member).read(member.size))
                staged.rename(out)
            except BaseException:
                shutil.rmtree(staged, ignore_errors=True)
                raise
    except (tarfile.TarError, EOFError, zlib.error) as error:
        raise ValueError(f"the block is not a tar.gz: {error}") from None
    return sorted(member.name for member in members)


def ended_at(item):
    text = (item.get("endTime") or item.get("creationTime") or "").removesuffix("Z")
    try:
        return datetime.fromisoformat(text).replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def results(config, out):
    safe, kept = Safe(config["job"]["workspaces"]), config["results"]
    since = datetime.now(timezone.utc) - timedelta(hours=kept["ended_within_hours"])
    index = {"workloads": {}, "errors": []}
    out.mkdir(parents=True, exist_ok=True)
    for workspace in safe.workspaces:
        try:
            items = safe.listed(workspace, envKey=TAG, phase=",".join(sorted(ENDED)))
        except RuntimeError as error:
            index["errors"].append(f"{workspace}: {error}")
            continue
        for item in items:
            name, ended = item.get("workloadId", ""), ended_at(item)
            if item.get("phase") not in ENDED or (ended is not None and ended < since):
                continue
            if not WORKLOAD_ID.fullmatch(name) or ended is None:
                index["errors"].append(
                    f"{workspace}: skipped the workload {name[:80]!r}, which ended at {ended}"
                )
                continue
            index["workloads"][name] = returned(safe, item, out / name, kept)
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return index


def returned(safe, item, out, kept):
    """Unpack what one workload returned into out, and say what it was: the workload's line of the index."""
    record = {
        "issue": None,
        "workspace": item.get("workspaceId"),
        "phase": item["phase"],
        "ended": item.get("endTime"),
        "exit_code": None,
        "pod_error": None,
        "returned": {},
        "failed": {},
        "missing": [],
        "unexpected": [],
    }
    try:
        env = safe.call("GET", f"/workloads/{urllib.parse.quote(item['workloadId'])}").get("env") or {}
        record["issue"] = env.get(TAG)
        expected = {"workload", *(spec["id"] for spec in json.loads(env.get("SHEPHERD_CAMPAIGNS") or "[]"))}
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "log"
            safe.download_log(item["workloadId"], log, kept["log_max_mb"] << 20)
            with log.open(encoding="utf-8", errors="replace") as lines:
                found, record["exit_code"], record["pod_error"] = blocks(lines)
    except (RuntimeError, OSError, ValueError, KeyError, TypeError) as error:
        record["failed"]["log"] = f"{type(error).__name__}: {error}"[:1000]
        return record
    record["unexpected"] = sorted(set(found) - expected)[:MEMBERS]
    for name in sorted(expected):
        if name not in found:
            record["missing"].append(name)
        elif isinstance(found[name], str):
            record["failed"][name] = found[name]
        else:
            try:
                record["returned"][name] = unpack(found[name], out / name, kept["block_max_mb"] << 20)
            except (ValueError, OSError) as error:
                record["failed"][name] = str(error)[:1000]
    return record


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    started, stopped, fetched = (commands.add_parser(name) for name in ("start", "stop", "results"))
    started.add_argument("--workspace", required=True)
    started.add_argument("--campaigns", required=True)
    fetched.add_argument("--out", required=True)
    for command in (started, stopped):
        command.add_argument("--issue", required=True)
    for command in (started, stopped, fetched):
        command.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    config = read_config(args.config)
    if args.command == "results":
        results(config, Path(args.out))
        return 0
    workload = Workload(args.issue, config)
    if args.command == "stop":
        done, failed = workload.stop()
        print(json.dumps({"stopped": done, "failed": failed}))
        return 1 if failed else 0
    root = Path(git(Path(args.config).resolve().parent, "rev-parse", "--show-toplevel"))
    try:
        campaigns = json.loads(Path(args.campaigns).read_text(encoding="utf-8"))
    except ValueError as error:
        print(json.dumps({"refused": [f"campaigns is not JSON: {error}"]}))
        return 1
    try:
        found = workload.start(args.workspace, campaigns, root, github(f"/issues/{args.issue}"))
    except Refused as refused:
        print(json.dumps({"refused": refused.args[0]}))
        return 1
    print(json.dumps({"workload": found}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"workload.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
