# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The dispatch gate: the only way a worker starts.

The orchestrator saves the request and the assignment on the state branch, then dispatches this gate
(its only dispatch target). The gate runs the preflight; on a refusal it records the reasons, and
otherwise it creates the assignment's ``dispatched`` marker, which only one caller can create, and
dispatches the worker with the tracker and assignment ids.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

from shepherd import contracts, preflight, state

SCENARIOS = Path(__file__).resolve().parents[2] / "scenarios"


class NotSaved(RuntimeError):
    """The request or the assignment is not on the state branch: plans are saved before dispatch."""


def declared_workers(scenarios: Path = SCENARIOS) -> dict[str, dict]:
    """Every worker a scenario declares in its workers.json; a name declared twice is an error."""
    workers: dict[str, dict] = {}
    for path in sorted(Path(scenarios).glob("*/workers.json")):
        for name, grant in json.loads(path.read_text()).items():
            if name in workers:
                raise ValueError(f"worker {name} is declared twice (again in {path})")
            workers[name] = grant
    return workers


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def gate(
    transport: state.Transport,
    repository: str,
    store: state.StateBranch,
    tracker_id: str,
    assignment_id: str,
    workers: dict[str, dict],
    *,
    gate_run: dict,
    ref: str = "main",
) -> str:
    """``dispatched``, ``already dispatched`` or ``rejected``."""
    contracts.require_ids(tracker_id, assignment_id)
    request = store.get_document(tracker_id, "request.json")
    assignment = store.get_document(tracker_id, f"assignments/{assignment_id}.json")
    if request is None or assignment is None:
        raise NotSaved(f"{tracker_id}: request or assignment {assignment_id} is not on the state branch")
    facts = preflight.gather(transport, repository, request, assignment)
    reasons = preflight.check(request, assignment, workers, facts)
    if reasons:
        store.put_document(
            tracker_id,
            f"assignments/{assignment_id}.rejected.json",
            {"reasons": reasons, "gate_run": gate_run, "at": _now()},
        )
        return "rejected"
    marker = {"gate_run": gate_run, "at": _now(), "worker": assignment["worker"]}
    if not store.create_document(tracker_id, f"assignments/{assignment_id}.dispatched.json", marker):
        return "already dispatched"
    body = {"ref": ref, "inputs": {"tracker_id": tracker_id, "assignment_id": assignment_id}}
    status, payload = transport(
        "POST", f"/repos/{repository}/actions/workflows/{assignment['worker']}.yaml/dispatches", body
    )
    if status != 204:
        store.delete_document(tracker_id, f"assignments/{assignment_id}.dispatched.json")
        raise state.GitHubError(f"dispatching {assignment['worker']}: {status} {payload}")
    store.delete_document(tracker_id, f"assignments/{assignment_id}.rejected.json")
    return "dispatched"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preflight an assignment and dispatch its worker once.")
    parser.add_argument("--tracker-id", required=True)
    parser.add_argument("--assignment-id", required=True)
    args = parser.parse_args(argv)
    repository = os.environ["GITHUB_REPOSITORY"]
    transport = state.github_transport(os.environ["GITHUB_TOKEN"])
    store = state.StateBranch(transport, repository)
    gate_run = {
        "run_id": int(os.environ["GITHUB_RUN_ID"]),
        "run_attempt": int(os.environ["GITHUB_RUN_ATTEMPT"]),
    }
    outcome = gate(
        transport,
        repository,
        store,
        args.tracker_id,
        args.assignment_id,
        declared_workers(),
        gate_run=gate_run,
        ref=os.environ.get("SHEPHERD_WORKER_REF", "main"),
    )
    print(f"{args.tracker_id} {args.assignment_id}: {outcome}")
    thread = args.tracker_id.rsplit("-", 2)[0]
    payload = {"thread": thread, "tracker_id": args.tracker_id}
    transport(
        "POST",
        f"/repos/{repository}/dispatches",
        {"event_type": "shepherd-progress", "client_payload": payload},
    )
    if outcome == "rejected":
        reasons = store.get_document(args.tracker_id, f"assignments/{args.assignment_id}.rejected.json")[
            "reasons"
        ]
        for reason in reasons:
            print(f"::warning::{reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
