# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The common contracts: Request, Assignment and Result, and the tracker_id that links them.

The JSON Schemas in schemas/ are the single source. A scenario adds its domain contract as the schema
of the ``domain`` field. Agent outputs declare only flat field types (gh-aw ``safe-outputs.data``);
the full check is :func:`errors`, run by deterministic code downstream.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

KINDS = ("request", "assignment", "result")
SCHEMAS = Path(__file__).resolve().parent / "schemas"
_BASE = "https://aklr.amd.com/shepherd/"

_THREAD = re.compile(r"^(issue-[0-9]+|pr-[0-9]+|repo)$")
_SOURCES = ("comment", "opened", "run")


def tracker_id(*, thread: str, source: str, source_id: int) -> str:
    """The id of the request opened in ``thread`` by one event.

    ``source`` is the event's object: ``comment`` (its comment id), ``opened`` (the issue or pull
    request id) or ``run`` (the intake run id, for schedule, dispatch and label events; a re-run keeps
    it). The same event gives the same id, so a duplicate delivery is recognized.
    """
    if not _THREAD.match(thread) or source not in _SOURCES or not isinstance(source_id, int) or source_id < 0:
        raise ValueError(f"no tracker_id for thread={thread!r} source={source!r} source_id={source_id!r}")
    return f"{thread}-{source}-{source_id}"


_TRACKER = re.compile(r"^(issue-[0-9]+|pr-[0-9]+|repo)-(comment|opened|run)-[0-9]+$")
_ASSIGNMENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def require_ids(tracker_id: str, assignment_id: str | None = None) -> None:
    """Raise unless the ids have the contracts' forms; they become paths on the state branch."""
    if not _TRACKER.match(tracker_id or ""):
        raise ValueError(f"not a tracker_id: {tracker_id!r}")
    if assignment_id is not None and (not _ASSIGNMENT.match(assignment_id) or ".." in assignment_id):
        raise ValueError(f"not an assignment_id: {assignment_id!r}")


@cache
def _registry() -> Registry:
    resources = []
    for path in SCHEMAS.glob("*.schema.json"):
        resources.append((_BASE + path.name, Resource.from_contents(json.loads(path.read_text()))))
    return Registry().with_resources(resources)


def schema(kind: str) -> dict:
    if kind not in KINDS:
        raise ValueError(f"unknown contract {kind!r}; one of {KINDS}")
    return json.loads((SCHEMAS / f"{kind}.schema.json").read_text())


def check_schema(kind: str) -> None:
    """Raise if the schema of ``kind`` is not a valid JSON Schema."""
    Draft202012Validator.check_schema(schema(kind))


def errors(kind: str, document: dict, *, domain_schema: dict | None = None) -> list[str]:
    """Every way ``document`` breaks the ``kind`` contract, and ``domain_schema`` if given; empty if none."""
    found = [
        f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
        for e in Draft202012Validator(schema(kind), registry=_registry()).iter_errors(document)
    ]
    if domain_schema is not None:
        found += [
            f"domain/{'/'.join(map(str, e.absolute_path))}: {e.message}"
            for e in Draft202012Validator(domain_schema).iter_errors(document.get("domain", {}))
        ]
    return sorted(found)


def chain_errors(request: dict, assignment: dict, results: list[dict]) -> list[str]:
    """Where an assignment and its results do not belong to ``request`` and to each other."""
    found = []
    tracker = request.get("tracker_id")
    if assignment.get("tracker_id") != tracker:
        found.append(
            f"assignment {assignment.get('assignment_id')!r} belongs to {assignment.get('tracker_id')!r}"
        )
    outside = sorted(set(assignment.get("targets", [])) - set(request.get("targets", [])))
    if outside:
        found.append(
            f"assignment {assignment.get('assignment_id')!r} assigns targets not requested: {outside}"
        )
    for result in results:
        name = f"result of run {result.get('run', {}).get('run_id')}"
        if result.get("tracker_id") != tracker:
            found.append(f"{name} belongs to {result.get('tracker_id')!r}")
        if result.get("assignment_id") != assignment.get("assignment_id"):
            found.append(f"{name} answers assignment {result.get('assignment_id')!r}")
        unassigned = sorted(
            {t.get("target") for t in result.get("targets", [])} - set(assignment.get("targets", []))
        )
        if unassigned:
            found.append(f"{name} reports targets not assigned: {unassigned}")
    return found
