"""Decides that each request is delegated once, and when Shepherd is woken to continue it.

gh-aw's concurrency only queues requests, its skip-if-match searches only issues and pull requests, and its work queue
accepts only gh-aw workflows as Workers.
"""

import argparse
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from common.github import GitHubError, Repository
from common.runs.command import last_applied_action
from common.runs.worker_run import Refused, WorkerRuns, recent_runs

SHEPHERD_WORKFLOW = "shepherd.lock.yml"
MAX_CONTINUATIONS = 3
WAKE_PERIOD = timedelta(days=7)


class Delegation:
    def __init__(self, repository):
        self.repository = repository
        self.runs = WorkerRuns(repository)
        # The Shepherd runs that were woken for each Worker attempt.
        self.wakes = defaultdict(list)
        for title, data in recent_runs(repository, SHEPHERD_WORKFLOW):
            if title["woken_for"]:
                self.wakes[title["woken_for"]].append(data["id"])

    def admit(self, request, issue, continues, run_id):
        """Check that the run `run_id` may delegate the request. `continues` is the run it continues, or empty.

        Returns how many delegations are left, this one included. At 0 a person has to decide. Raises Refused for a
        repeated request and for one that a person stopped.
        """
        earlier = [run for run in self.runs.of_request(request) if run.id < run_id]
        latest = earlier[-1] if earlier else None
        if not latest and continues:
            raise Refused(f"{request} has no run {continues}")
        if latest and str(latest.id) != continues:
            raise Refused(f"{request} was already delegated to run {latest.id}")
        if latest and not latest.is_finished:
            raise Refused(f"run {latest.id} has not finished")
        stop_reason = self._stop_reason(issue, latest)
        if stop_reason:
            raise Refused(stop_reason)
        if latest and latest.conclusion == "cancelled":
            # By a time limit or by a person on GitHub's page, which cannot be told apart.
            return 0
        return MAX_CONTINUATIONS + 1 - len(earlier)

    def check_wake(self, worker_run_id, shepherd_run_id):
        """Raise Refused when the Shepherd run has nothing to decide about the Worker run."""
        run = self.runs.find(worker_run_id)
        settled_reason = self._settled_reason(run)
        if settled_reason:
            raise Refused(f"run {run.id} needs no decision: {settled_reason}")
        if any(wake < shepherd_run_id for wake in self.wakes[run.attempt_id]):
            raise Refused(f"Shepherd was already woken for {run.attempt_id}")

    def wake_shepherd(self):
        """Wake Shepherd for every recent attempt that needs a decision. Returns the errors.

        All recent runs are checked, not only the one that just ended, which makes up for lost events.
        """
        errors = []
        since = datetime.now(timezone.utc) - WAKE_PERIOD
        for run in self.runs.all:
            if run.attempt_started_at < since or self.wakes[run.attempt_id]:
                continue
            try:
                if not self._settled_reason(run):
                    self._dispatch_shepherd(run)
            except GitHubError as error:
                errors.append(f"run {run.id}: {error}")
        return errors

    def _settled_reason(self, run):
        """Why Shepherd has nothing to decide about the run, or None."""
        if not run.is_finished:
            return "it has not finished"
        if not run.dispatched_by_shepherd:
            return "a person dispatched it and decides what follows"
        if run.met_goals:
            return "it met its goals"
        if self.runs.of_request(run.request)[-1:] != [run]:
            return "it is not the request's latest run"
        if run.conclusion == "cancelled" and not run.issue:
            return "it was cancelled and has no issue to ask on"
        return self._stop_reason(run.issue, run)

    def _stop_reason(self, issue, latest):
        """How a person stopped the request, or None."""
        if issue and self.repository.get(f"issues/{issue}")["state"] != "open":
            return f"#{issue} is closed"
        if latest and last_applied_action(latest) in ("pause", "cancel"):
            return f"a person stopped run {latest.id}"
        return None

    def _dispatch_shepherd(self, run):
        inputs = {
            "issue": str(run.issue or ""),
            "request": run.request,
            "resume_run": str(run.id),
            "resume_attempt": str(run.attempt),
        }
        path = f"actions/workflows/{SHEPHERD_WORKFLOW}/dispatches"
        self.repository.send("POST", path, {"ref": "main", "inputs": inputs})


def run_admission(delegation, arguments):
    """Admit the current run: print how many delegations are left, or save why not in refused.txt."""
    run_id = int(os.environ["GITHUB_RUN_ID"])
    try:
        left = delegation.admit(arguments.request, int(arguments.issue or 0), arguments.continues, run_id)
        if arguments.by == "shepherd" and arguments.continues:
            delegation.check_wake(arguments.continues, run_id)
        # With none left Shepherd still starts, to ask a person.
        if arguments.by == "worker" and left < 1:
            raise Refused(f"{arguments.request} may only be continued by a person")
        print(left)
    except Refused as reason:
        Path("refused.txt").write_text(str(reason))
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            summary.write(f"Refused: {reason}.\n")
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            output.write("refused=true\n")
        # actions/plan still has to save the reason before it ends the job.
        if arguments.by == "shepherd":
            sys.exit(f"Refused: {reason}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("wake", help="wake Shepherd for the runs that need a decision")
    admit = commands.add_parser("admit", help="refuse a repeated or stopped request")
    admit.add_argument("--by", choices=["shepherd", "worker"], required=True, help="who asks")
    admit.add_argument("--request", required=True)
    admit.add_argument("--issue", default="")
    admit.add_argument("--continues", default="", help="the Worker run it continues")
    arguments = parser.parse_args()

    delegation = Delegation(Repository(os.environ["GITHUB_REPOSITORY"]))
    if arguments.command == "admit":
        run_admission(delegation, arguments)
    else:
        sys.exit("\n".join(delegation.wake_shepherd()) or None)


if __name__ == "__main__":
    main()
