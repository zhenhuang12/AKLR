# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The worker template's plan step: refuse a worker the gate did not dispatch, and split the
assignment into one job per logical node."""

from __future__ import annotations

import argparse
import json
import os
import sys

from shepherd import contracts, state


class NotDispatched(RuntimeError):
    """The worker was started without passing the dispatch gate."""


def plan(store: state.StateBranch, tracker_id: str, assignment_id: str) -> dict:
    """``{"baseline": sha, "matrix": {"include": [{"job", "targets"}, ...]}, "assignment": ...}``."""
    contracts.require_ids(tracker_id, assignment_id)
    if store.get_document(tracker_id, f"assignments/{assignment_id}.dispatched.json") is None:
        raise NotDispatched(f"{tracker_id} {assignment_id} was not dispatched by the gate")
    assignment = store.get_document(tracker_id, f"assignments/{assignment_id}.json")
    groups = (assignment.get("resources") or {}).get("groups")
    if groups:
        include = [{"job": f"node-{i}", "targets": group} for i, group in enumerate(groups)]
    else:
        include = [{"job": "main", "targets": assignment["targets"]}]
    return {
        "baseline": assignment["baseline"]["sha"],
        "matrix": {"include": include},
        "assignment": assignment,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan the jobs of a dispatched assignment.")
    parser.add_argument("--tracker-id", required=True)
    parser.add_argument("--assignment-id", required=True)
    args = parser.parse_args(argv)
    repository = os.environ["GITHUB_REPOSITORY"]
    store = state.StateBranch(state.github_transport(os.environ["GITHUB_TOKEN"]), repository)
    try:
        planned = plan(store, args.tracker_id, args.assignment_id)
    except NotDispatched as error:
        print(f"::error::{error}")
        return 1
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        out.write(f"baseline={planned['baseline']}\n")
        out.write(f"matrix={json.dumps(planned['matrix'])}\n")
        out.write(f"assignment={json.dumps(planned['assignment'])}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
