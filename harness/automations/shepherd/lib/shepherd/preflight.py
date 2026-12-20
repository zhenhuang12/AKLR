# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The preflight (L1): every reason an assignment must not be dispatched, checked by code, on CPU.

``check`` is pure: the facts it needs from GitHub are gathered first by ``gather``. A scenario adds
its own checks as functions of the same shape, ``(request, assignment) -> list[str]``.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from typing import Callable

from shepherd import contracts, state

ACTIVE = ("pending", "running")
WRITERS = ("admin", "maintain", "write")


@dataclass(frozen=True)
class Facts:
    requester_permission: str
    baseline_exists: bool
    stack_images: set[str] = field(default_factory=set)


def gather(transport: state.Transport, repository: str, request: dict, assignment: dict) -> Facts:
    """What ``check`` needs to know from GitHub about the requester, the baseline and its stack.json."""
    repo = f"/repos/{repository}"
    requester = request.get("source", {}).get("requester", "")
    status, payload = transport("GET", f"{repo}/collaborators/{requester}/permission", None)
    permission = payload.get("permission", "none") if status == 200 else "none"
    sha = assignment.get("baseline", {}).get("sha", "")
    status, _ = transport("GET", f"{repo}/commits/{sha}", None)
    exists = status == 200
    images: set[str] = set()
    if exists:
        status, payload = transport("GET", f"{repo}/contents/stack.json?ref={sha}", None)
        if status == 200:
            stack = json.loads(base64.b64decode(payload["content"]))
            images = {v for k, v in stack.items() if k.endswith("_image") and isinstance(v, str)}
    return Facts(requester_permission=permission, baseline_exists=exists, stack_images=images)


def check(
    request: dict,
    assignment: dict,
    workers: dict[str, dict],
    facts: Facts,
    extra: list[Callable[[dict, dict], list[str]]] = (),
) -> list[str]:
    """Every reason not to dispatch ``assignment``; empty when it may go."""
    reasons = [f"request: {e}" for e in contracts.errors("request", request)]
    reasons += [f"assignment: {e}" for e in contracts.errors("assignment", assignment)]
    if reasons:
        return reasons
    reasons += contracts.chain_errors(request, assignment, [])
    if request["state"] not in ACTIVE:
        reasons.append(f"the request is {request['state']}: nothing more is dispatched for it")
    requester = request["source"]["requester"]
    if facts.requester_permission not in WRITERS:
        reasons.append(f"{requester} has {facts.requester_permission} access; dispatching needs write")
    if not facts.baseline_exists:
        reasons.append(f"baseline {assignment['baseline']['sha']} is not a commit of this repository")

    worker = workers.get(assignment["worker"])
    if worker is None:
        reasons.append(f"worker {assignment['worker']} is not declared in any scenario's workers.json")
        return reasons + [r for f in extra for r in f(request, assignment)]
    beyond = sorted(set(assignment["scope"].get("writes", [])) - set(worker.get("scopes", [])))
    if beyond:
        reasons.append(f"scope writes {beyond} beyond what {assignment['worker']} is granted")
    reasons += _resources(assignment, worker, facts)
    return reasons + [r for f in extra for r in f(request, assignment)]


def _resources(assignment: dict, worker: dict, facts: Facts) -> list[str]:
    resources = assignment.get("resources")
    if not worker.get("gpu"):
        return ["a CPU worker is given GPU resources"] if resources else []
    if not resources:
        return [f"{assignment['worker']} runs on GPUs: the assignment needs resources"]
    reasons = []
    if resources["hardware"] not in worker.get("hardware", []):
        reasons.append(f"{assignment['worker']} does not run on {resources['hardware']}")
    if resources["image"] not in facts.stack_images:
        reasons.append(f"image {resources['image']} is not pinned in stack.json at the baseline")
    if assignment["baseline"].get("image") not in (None, resources["image"]):
        reasons.append("the baseline image and the resources image differ")
    if resources["ranks"] > resources["gpus_per_node"]:
        reasons.append(f"{resources['ranks']} ranks do not fit {resources['gpus_per_node']} GPUs of a node")
    groups = resources.get("groups") or [assignment["targets"]]
    if len(groups) != resources["nodes"]:
        reasons.append(f"{len(groups)} groups for {resources['nodes']} nodes: one group per node")
    grouped = [t for g in groups for t in g]
    if sorted(grouped) != sorted(assignment["targets"]):
        twice = sorted({t for t in grouped if grouped.count(t) > 1})
        missing = sorted(set(assignment["targets"]) - set(grouped))
        extra = sorted(set(grouped) - set(assignment["targets"]))
        reasons.append(
            f"groups must split the targets exactly: twice {twice}, missing {missing}, extra {extra}"
        )
    return reasons
