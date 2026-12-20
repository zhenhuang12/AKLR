# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The state branch: Result snapshots and request documents, kept on a branch of their own.

Written through the Contents API, so a snapshot is durable as soon as the call returns, survives a
cancelled run and is readable by any later run. Layout::

    requests/<tracker_id>/request.json                 (and other documents of the request)
    requests/<tracker_id>/results/<run_id>-<attempt>-<job>.json
"""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
from typing import Callable

Transport = Callable[[str, str, "dict | None"], "tuple[int, object]"]

BRANCH = "shepherd-state"
README = "Shepherd's state: Result snapshots and request documents. Written by automation; do not edit.\n"


class GitHubError(RuntimeError):
    pass


def github_transport(token: str, api: str | None = None) -> Transport:
    """A transport that calls the GitHub REST API with ``token``."""
    base = (api or os.environ.get("GITHUB_API_URL") or "https://api.github.com").rstrip("/")

    def call(method: str, path: str, body: dict | None = None) -> tuple[int, object]:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(base + path, data=data, method=method)
        request.add_header("Authorization", f"Bearer {token}")
        request.add_header("Accept", "application/vnd.github+json")
        request.add_header("X-GitHub-Api-Version", "2022-11-28")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                raw = response.read()
                return response.status, json.loads(raw) if raw else None
        except urllib.error.HTTPError as error:
            raw = error.read()
            try:
                return error.code, json.loads(raw) if raw else None
            except json.JSONDecodeError:
                return error.code, {"message": raw.decode(errors="replace")}

    return call


def checked(transport: Transport, method: str, path: str, body: dict | None = None, ok=(200, 201, 204)):
    status, payload = transport(method, path, body)
    if status not in ok:
        message = payload.get("message") if isinstance(payload, dict) else payload
        raise GitHubError(f"{method} {path}: {status} {message}")
    return status, payload


def _encode(document: dict) -> str:
    return base64.b64encode((json.dumps(document, indent=1, sort_keys=True) + "\n").encode()).decode()


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "job"


class StateBranch:
    def __init__(self, transport: Transport, repository: str, branch: str = BRANCH, retries: int = 5) -> None:
        self.transport = transport
        self.repo = f"/repos/{repository}"
        self.branch = branch
        self.retries = retries

    # Writing.
    def put_result(self, result: dict) -> None:
        """Keep ``result`` as its run attempt's snapshot, unless a newer one is there already."""
        run = result["run"]
        name = f"{run['run_id']}-{run['run_attempt']}-{_safe(run.get('job', 'job'))}.json"
        path = f"requests/{result['tracker_id']}/results/{name}"
        self._put(path, result, keep=lambda old: old.get("progress_version", -1) > result["progress_version"])

    def put_document(self, tracker_id: str, name: str, document: dict) -> None:
        self._put(f"requests/{tracker_id}/{name}", document)

    def get_document(self, tracker_id: str, name: str) -> dict | None:
        """A document of the request, or None if it is not on the branch."""
        path = f"requests/{tracker_id}/{name}"
        status, payload = self.transport("GET", f"{self.repo}/contents/{path}?ref={self.branch}", None)
        if status == 404:
            return None
        if status != 200:
            raise GitHubError(f"GET contents/{path}: {status}")
        return json.loads(base64.b64decode(payload["content"]))

    def create_document(self, tracker_id: str, name: str, document: dict) -> bool:
        """Write the document only if it is not there yet; False if it was. The Contents API refuses a
        write without a sha to an existing file, so of two concurrent writers exactly one succeeds."""
        self._ensure_branch()
        path = f"requests/{tracker_id}/{name}"
        body = {"message": f"shepherd: {path}", "content": _encode(document), "branch": self.branch}
        status, payload = self.transport("PUT", f"{self.repo}/contents/{path}", body)
        if status == 201:
            return True
        if status in (409, 422):
            return False
        raise GitHubError(f"PUT contents/{path}: {status} {payload}")

    def delete_document(self, tracker_id: str, name: str) -> None:
        path = f"requests/{tracker_id}/{name}"
        status, existing = self.transport("GET", f"{self.repo}/contents/{path}?ref={self.branch}", None)
        if status == 404:
            return
        body = {"message": f"shepherd: remove {path}", "sha": existing["sha"], "branch": self.branch}
        checked(self.transport, "DELETE", f"{self.repo}/contents/{path}", body)

    def _put(self, path: str, document: dict, keep=lambda old: False) -> None:
        self._ensure_branch()
        content = _encode(document)
        for _ in range(self.retries):
            status, existing = self.transport("GET", f"{self.repo}/contents/{path}?ref={self.branch}", None)
            body = {"message": f"shepherd: {path}", "content": content, "branch": self.branch}
            if status == 200:
                if keep(json.loads(base64.b64decode(existing["content"]))):
                    return
                body["sha"] = existing["sha"]
            elif status != 404:
                raise GitHubError(f"GET contents/{path}: {status}")
            status, payload = self.transport("PUT", f"{self.repo}/contents/{path}", body)
            if status in (200, 201):
                return
            if status not in (409, 422):  # another writer moved the file or the branch: read again
                raise GitHubError(f"PUT contents/{path}: {status} {payload}")
        raise GitHubError(f"PUT contents/{path}: still conflicting after {self.retries} attempts")

    def _ensure_branch(self) -> None:
        status, _ = self.transport("GET", f"{self.repo}/git/ref/heads/{self.branch}", None)
        if status == 200:
            return
        if status != 404:
            raise GitHubError(f"GET git/ref/heads/{self.branch}: {status}")
        tree = [{"path": "README.md", "mode": "100644", "type": "blob", "content": README}]
        _, made = checked(self.transport, "POST", f"{self.repo}/git/trees", {"tree": tree})
        _, commit = checked(
            self.transport,
            "POST",
            f"{self.repo}/git/commits",
            {"message": "shepherd: state branch", "tree": made["sha"], "parents": []},
        )
        status, payload = self.transport(
            "POST", f"{self.repo}/git/refs", {"ref": f"refs/heads/{self.branch}", "sha": commit["sha"]}
        )
        if status not in (201, 422):  # 422: another writer created it first
            raise GitHubError(f"POST git/refs: {status} {payload}")

    # Reading.
    def _tree(self) -> list[dict]:
        status, payload = self.transport("GET", f"{self.repo}/git/trees/{self.branch}?recursive=1", None)
        if status == 404:
            return []
        if status != 200:
            raise GitHubError(f"GET git/trees/{self.branch}: {status}")
        if payload.get("truncated"):
            raise GitHubError(f"the tree of {self.branch} is too large to list in one call")
        return [e for e in payload["tree"] if e["type"] == "blob"]

    def _blob(self, sha: str) -> dict:
        _, payload = checked(self.transport, "GET", f"{self.repo}/git/blobs/{sha}")
        return json.loads(base64.b64decode(payload["content"]))

    def threads(self) -> list[str]:
        """Every thread that has a request on the branch."""
        found = set()
        for entry in self._tree():
            match = re.match(
                r"requests/((?:issue|pr)-[0-9]+|repo)-(?:comment|opened|run)-[0-9]+/", entry["path"]
            )
            if match:
                found.add(match.group(1))
        return sorted(found)

    def read_thread(self, thread: str) -> dict[str, dict]:
        """Every request opened in ``thread``: ``{tracker_id: {"request", "results", "rejected"}}``,
        ``rejected`` mapping an assignment id to the preflight's reasons."""
        requests: dict[str, dict] = {}
        pattern = re.compile(rf"requests/({re.escape(thread)}-(?:comment|opened|run)-[0-9]+)/(.+)")
        for entry in self._tree():
            match = pattern.fullmatch(entry["path"])
            if not match:
                continue
            tracker, rest = match.groups()
            request = requests.setdefault(tracker, {"results": [], "rejected": {}})
            rejected = re.fullmatch(r"assignments/(.+)\.rejected\.json", rest)
            if rest.startswith("results/"):
                request["results"].append(self._blob(entry["sha"]))
            elif rest == "request.json":
                request["request"] = self._blob(entry["sha"])
            elif rejected:
                request["rejected"][rejected.group(1)] = self._blob(entry["sha"])["reasons"]
        return requests
