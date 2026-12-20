# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The trusted wrapper around a worker script: ProgressPublisher.

It runs the script with the tokens removed from its environment, folds the script's progress records
into Result snapshots while it runs, writes each due snapshot to the state branch and then tells the
dashboard workflow. When the script exits, or the run is cancelled, it publishes the final snapshot.
A failure to publish is logged and never stops the script.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from shepherd import progress, state

SECRET_ENV = (
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "SHEPHERD_STATE_TOKEN",
    "ACTIONS_RUNTIME_TOKEN",
    "ACTIONS_ID_TOKEN_REQUEST_TOKEN",
    "ACTIONS_ID_TOKEN_REQUEST_URL",
)
EVENT = "shepherd-progress"


def harden() -> None:
    """Keep same-user processes, the worker script among them, from reading this process's environment
    and memory (/proc/<pid>/environ, ptrace) on Linux. Not isolation: root, or sudo, still can."""
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE, 0
            _log(f"PR_SET_DUMPABLE failed (errno {ctypes.get_errno()}); the environment stays readable")
    except (OSError, AttributeError) as error:
        _log(f"cannot harden this process: {error}")


def _thread(tracker_id: str) -> str:
    return tracker_id.rsplit("-", 2)[0]


def _log(message: str) -> None:
    print(f"run-with-progress: {message}", file=sys.stderr, flush=True)


class _Publisher:
    def __init__(self, store, transport, repository, context, records, interval):
        self.store, self.transport, self.repository = store, transport, repository
        self.context, self.records = context, records
        self.policy = progress.PublishPolicy(interval)
        self.version = 0
        self.reported: set[str] = set()

    def tick(self, exit_code: int | None = None) -> None:
        snapshot, problems = progress.fold(
            progress.read_records(self.records), self.context, version=self.version + 1, exit_code=exit_code
        )
        for problem in problems:
            if problem not in self.reported:
                self.reported.add(problem)
                _log(problem)
        now = time.monotonic()
        if not self.policy.due(snapshot, now):
            return
        snapshot["published_at"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            self.store.put_result(snapshot)
        except (state.GitHubError, OSError) as error:
            _log(f"snapshot {snapshot['progress_version']} not published: {error}")
            return
        self.version = snapshot["progress_version"]
        self.policy.published(snapshot, now)
        payload = {"thread": _thread(self.context["tracker_id"]), "tracker_id": self.context["tracker_id"]}
        status, _ = self.transport(
            "POST", f"/repos/{self.repository}/dispatches", {"event_type": EVENT, "client_payload": payload}
        )
        if status != 204:
            _log(f"dashboard not notified ({status}); the scheduled refresh will catch up")


def run(
    command: list[str],
    *,
    store: state.StateBranch,
    transport: state.Transport,
    tracker_id: str,
    assignment_id: str | None,
    run: dict,
    repository: str = "AMD-AGI/AKLR",
    poll: float = 5,
    interval: float = 60,
) -> int:
    """Run ``command`` to the end and publish its progress; its exit code."""
    context = {"tracker_id": tracker_id, "run": run}
    if assignment_id:
        context["assignment_id"] = assignment_id
    with tempfile.TemporaryDirectory(prefix="shepherd-progress-") as scratch:
        records = Path(scratch) / "progress.jsonl"
        env = {k: v for k, v in os.environ.items() if k not in SECRET_ENV}
        env[progress.PROGRESS_FILE] = str(records)
        publisher = _Publisher(store, transport, repository, context, records, interval)
        # A process group of its own, so a signal reaches the script even when a shell started it.
        child = subprocess.Popen(command, env=env, start_new_session=True)

        def forward(signum, _frame):
            _log(f"signal {signum}: stopping the worker script")
            try:
                os.killpg(child.pid, signum)
            except ProcessLookupError:
                pass

        previous = {s: signal.signal(s, forward) for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            while child.poll() is None:
                publisher.tick()
                try:
                    child.wait(timeout=poll)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            for s, handler in previous.items():
                signal.signal(s, handler)
        publisher.tick(exit_code=child.returncode)
        return child.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a worker script and publish its progress.")
    parser.add_argument("--tracker-id", required=True)
    parser.add_argument("--assignment-id")
    parser.add_argument("--job", default=os.environ.get("GITHUB_JOB", "job"))
    parser.add_argument("--poll", type=float, default=5)
    parser.add_argument("--interval", type=float, default=60)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("no command to run")
    harden()
    token = os.environ.get("SHEPHERD_STATE_TOKEN") or os.environ["GITHUB_TOKEN"]
    for name in SECRET_ENV:
        os.environ.pop(name, None)
    repository = os.environ["GITHUB_REPOSITORY"]
    transport = state.github_transport(token)
    run_info = {
        "run_id": int(os.environ["GITHUB_RUN_ID"]),
        "run_attempt": int(os.environ.get("GITHUB_RUN_ATTEMPT", "1")),
        "job": args.job,
    }
    _log(f"tracker {args.tracker_id}, run {json.dumps(run_info)}")
    return run(
        command,
        store=state.StateBranch(transport, repository),
        transport=transport,
        tracker_id=args.tracker_id,
        assignment_id=args.assignment_id,
        run=run_info,
        repository=repository,
        poll=args.poll,
        interval=args.interval,
    )


if __name__ == "__main__":
    sys.exit(main())
