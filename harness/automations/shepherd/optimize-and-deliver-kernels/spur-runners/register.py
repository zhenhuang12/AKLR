#!/usr/bin/env python3
"""Runners for the campaigns that wait, from a job of the playbook on GitHub's side. It asks GitHub for a
one-time registration per waiting campaign (a just-in-time runner named campaign-<run>), hands them to
provision.py on Spur's login node over SSH, and removes the registrations no node holds any more.

The token that registers runners is this job's alone: Spur gets registrations, each good for one job.
With SHEPHERD_RUNNER_GROUP the runners are the organization's, in that runner group; without it they are
the repository's, in its default group.
"""

import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

WORKFLOW = "shepherd-campaign.yml"
LABEL = "shepherd-campaign"
PREFIX = "campaign-"
MOST = 64


def github(method, path, token, body=None):
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"{api}{path}", data=data, method=method)
    request.add_header("Authorization", f"Bearer {token}")
    request.add_header("Accept", "application/vnd.github+json")
    try:
        with urllib.request.urlopen(request, timeout=60) as answer:
            text = answer.read().decode()
            return json.loads(text) if text else None
    except urllib.error.HTTPError as error:
        said = error.read().decode(errors="replace")[:300]
        raise RuntimeError(f"{method} {path.split('?')[0]}: {error.code} {said}") from None


def pages(path, key, token):
    found = []
    for page in range(1, 11):
        items = github("GET", f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}", token)[key]
        found += items
        if len(items) < 100:
            break
    return found


def read_node(path):
    manual = Path(path).read_text(encoding="utf-8")
    return json.loads(manual.removeprefix("---\n").split("\n---\n", 1)[0])["node"]


def scope(repository, group, token):
    """Where the runners register and in which group: the organization's named group, or the repository's default."""
    if not group:
        return f"/repos/{repository}", 1
    owner = f"/orgs/{repository.split('/')[0]}"
    for found in pages(f"{owner}/actions/runner-groups", "runner_groups", token):
        if found["name"] == group:
            return owner, found["id"]
    raise RuntimeError(f"the organization has no runner group {group!r}")


def provision(payload):
    """Send the node and the registrations to Spur's login node; its answer names the registrations it holds."""
    done = subprocess.run(
        ["ssh", "-i", os.environ["SHEPHERD_SPUR_KEY_FILE"], "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
         "-o", "ConnectTimeout=30", "-o", "StrictHostKeyChecking=yes",
         "-o", f"UserKnownHostsFile={os.environ['SHEPHERD_SPUR_KNOWN_HOSTS_FILE']}",
         os.environ["SHEPHERD_SPUR_HOST"], "provision"],
        input=json.dumps(payload), capture_output=True, text=True, timeout=300,
    )  # fmt: skip
    if done.returncode:
        raise RuntimeError(f"Spur's login node refused: {done.stderr.strip()[-400:]}")
    return json.loads(done.stdout)


def main():
    repository = os.environ["GITHUB_REPOSITORY"]
    reader, registrar = os.environ["GH_TOKEN"], os.environ["SHEPHERD_RUNNER_TOKEN"]
    runs = pages(f"/repos/{repository}/actions/workflows/{WORKFLOW}/runs", "workflow_runs", reader)
    waiting = [run["id"] for run in runs if run["status"] not in ("completed", "in_progress")][:MOST]
    base, group = scope(repository, os.environ.get("SHEPHERD_RUNNER_GROUP", ""), registrar)
    runners = {
        runner["name"]: runner
        for runner in pages(f"{base}/actions/runners", "runners", registrar)
        if runner["name"].startswith(PREFIX)
    }
    if not waiting and not runners:
        print(json.dumps({"waiting": 0}))
        return 0
    registrations = []
    for run in waiting:
        name = f"{PREFIX}{run}"
        if name not in runners:
            body = {"name": name, "runner_group_id": group, "labels": [LABEL], "work_folder": "_work"}
            made = github("POST", f"{base}/actions/runners/generate-jitconfig", registrar, body)
            registrations.append({"name": name, "jit": made["encoded_jit_config"]})
    payload = {"node": read_node(sys.argv[1]), "registrations": registrations}
    answer = provision(payload)
    held, removed = set(answer["registrations"]), []
    for name, runner in runners.items():
        if runner["status"] == "offline" and not runner.get("busy") and name not in held:
            github("DELETE", f"{base}/actions/runners/{runner['id']}", registrar)
            removed.append(name)
    said = {"waiting": len(waiting), "registered": [item["name"] for item in registrations]}
    print(json.dumps({**said, "removed": removed, "job": answer["job"], "new": answer["new"]}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)
