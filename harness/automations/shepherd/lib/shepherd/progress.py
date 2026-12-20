# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""ProgressReporter, the only progress API a worker script uses, and the fold of its records into a Result.

The script appends records to a local JSONL file; it knows nothing of requests, runs or tokens. The
trusted wrapper (run_with_progress) folds the records into a Result snapshot, fills in the request,
assignment and run, validates it, and publishes it.
"""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

PROGRESS_FILE = "SHEPHERD_PROGRESS_FILE"


class ProgressReporter:
    """Records a worker script's stages and per-target results for the wrapper to publish."""

    def __init__(self) -> None:
        path = os.environ.get(PROGRESS_FILE)
        if not path:
            raise RuntimeError(f"{PROGRESS_FILE} is not set: run the script under run-with-progress")
        self.path = Path(path)

    def stage(self, name: str) -> None:
        """The script entered stage ``name``."""
        self._write({"op": "stage", "stage": name})

    def report(
        self,
        target: str,
        *,
        execution: str,
        business: str | None = None,
        stage: str | None = None,
        metrics: dict | None = None,
        evidence: list[dict] | None = None,
        failure_reason: str | None = None,
    ) -> None:
        """The state of ``target`` now; fields left out keep their earlier value."""
        fields = {
            "execution": execution,
            "business": business,
            "stage": stage,
            "metrics": metrics,
            "evidence": evidence,
            "failure_reason": failure_reason,
        }
        self._write({"op": "report", "target": target, **{k: v for k, v in fields.items() if v is not None}})

    def checkpoint(self, target: str, evidence: dict) -> None:
        """Where ``target`` can be resumed from."""
        self._write({"op": "checkpoint", "target": target, "checkpoint": evidence})

    def finish(self) -> None:
        """The script has finished; acceptance still checks the evidence."""
        self._write({"op": "finish"})

    def _write(self, record: dict) -> None:
        record["ts"] = time.time()
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()


def read_records(path: Path) -> list[dict]:
    """The complete records in ``path``; a torn last line (the script is mid-write) is left for later."""
    if not Path(path).exists():
        return []
    found = []
    for line in Path(path).read_text().splitlines():
        try:
            found.append(json.loads(line))
        except json.JSONDecodeError:
            break
    return found


def fold(
    records: list[dict], context: dict, *, version: int, exit_code: int | None = None
) -> tuple[dict, list[str]]:
    """The Result the records add up to, and why any record was dropped.

    ``context`` holds tracker_id, assignment_id and run. ``exit_code`` is given once the script has
    exited: the snapshot is then final, and a target still running is interrupted.
    """
    from shepherd import contracts  # here, so a worker script that only reports needs no jsonschema

    result = {**copy.deepcopy(context), "progress_version": version, "final": False, "targets": []}
    targets: dict[str, dict] = {}
    problems = []
    for number, record in enumerate(records, start=1):
        before = (copy.deepcopy(result), copy.deepcopy(targets))
        _apply(record, result, targets)
        result["targets"] = list(targets.values())
        errors = contracts.errors("result", result)
        if errors:
            result, targets = before
            problems.append(f"line {number} ({record.get('op')}) dropped: {'; '.join(errors)}")
    if exit_code is not None:
        result["final"] = True
        for target in targets.values():
            if target["execution"] == "running":
                target["execution"] = "interrupted"
                target["failure_reason"] = (
                    f"the worker script exited with code {exit_code} before it finished"
                )
        result["targets"] = list(targets.values())
    return result, problems


def _apply(record: dict, result: dict, targets: dict[str, dict]) -> None:
    op = record.get("op")
    if op == "stage":
        result["stage"] = record["stage"]
    elif op == "finish":
        result["final"] = True
    elif op in ("report", "checkpoint"):
        fields = {k: v for k, v in record.items() if k not in ("op", "ts")}
        name = fields["target"]
        targets[name] = {**targets.get(name, {"execution": "running"}), **fields}


class PublishPolicy:
    """Publish a key change at once and other changes at most every ``interval`` seconds.

    A key change is a new stage, a target's execution or business verdict, or the snapshot turning final.
    """

    def __init__(self, interval: float = 60) -> None:
        self.interval = interval
        self._last: dict | None = None
        self._at = 0.0

    def due(self, snapshot: dict, now: float) -> bool:
        if self._last is None:
            return True
        if _content(snapshot) == _content(self._last):
            return False
        return _key(snapshot) != _key(self._last) or now - self._at >= self.interval

    def published(self, snapshot: dict, now: float) -> None:
        self._last, self._at = copy.deepcopy(snapshot), now


def _content(snapshot: dict) -> str:
    return json.dumps({k: snapshot.get(k) for k in ("stage", "final", "targets")}, sort_keys=True)


def _key(snapshot: dict) -> tuple:
    verdicts = sorted(
        (t["target"], t.get("execution"), t.get("business")) for t in snapshot.get("targets", [])
    )
    return snapshot.get("stage"), snapshot.get("final"), tuple(verdicts)
