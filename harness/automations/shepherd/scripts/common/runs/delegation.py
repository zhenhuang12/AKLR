"""Decides that no work is delegated twice, and when Shepherd is woken to continue a request.

gh-aw's concurrency only queues requests, its skip-if-match searches only issues and pull requests, and its work queue
accepts only gh-aw workflows as Workers.
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from common.github import GitHubError, Repository
from common.runs.command import last_applied_action, last_request_action
from common.runs.worker_run import Refused, WorkerRuns, recent_runs

SHEPHERD_WORKFLOW = "shepherd.lock.yml"
# Of a request of several steps, the failures in a row.
MAX_CONTINUATIONS = 3
WAKE_PERIOD = timedelta(days=7)


class Delegation:
    def __init__(self, repository, worker_repository=None):
        """`worker_repository` starts Workers, whose end has to start a workflow. By default it is the same one."""
        self.repository = repository
        self.worker_repository = worker_repository or repository
        # The Shepherd runs that were woken for each Worker attempt.
        self.wakes = defaultdict(list)
        # The requests that Shepherd is deciding on.
        self.requests_under_decision = set()
        for title, data in recent_runs(repository, SHEPHERD_WORKFLOW):
            if title["woken_for"]:
                self.wakes[title["woken_for"]].append(data["id"])
            if data["status"] != "completed":
                self.requests_under_decision.add(title["request"])
        # Read last, so that it has what a Shepherd that ended before dispatched.
        self.runs = WorkerRuns(repository)

    def admit(self, request_id, issue, continues, run_id, is_step=False, targets=None):
        """Check that the run `run_id` may delegate the request. `continues` is the run it continues, or empty.

        A Worker says whether it is a step and which `targets` it has. Returns how many delegations are left, this one
        included. At 0 a person has to decide. Raises Refused for repeated work and for what a person stopped.
        """
        request = self.runs.of_request(request_id)
        others = [run for run in request.runs if run.id != run_id]
        if is_step or request.has_steps:
            continued = self._check_step(request_id, others, continues, targets)
            left = MAX_CONTINUATIONS - request.failures_in_a_row
        else:
            earlier = [run for run in others if run.id < run_id]
            continued = self._check_only_run(request_id, earlier, continues)
            left = MAX_CONTINUATIONS + 1 - len(earlier)
        stop_reason = self._stop_reason(issue, request_id, continued)
        if stop_reason:
            raise Refused(stop_reason)
        if continued and continued.conclusion == "cancelled":
            # By a time limit or by a person on GitHub's page, which cannot be told apart.
            return 0
        return left

    def _check_only_run(self, request_id, earlier, continues):
        """One run at a time, each continuing the latest. Returns the run that is continued, or None."""
        latest = earlier[-1] if earlier else None
        if not latest and continues:
            raise Refused(f"{request_id} has no run {continues}")
        if latest and str(latest.id) != continues:
            raise Refused(f"{request_id} was already delegated to run {latest.id}")
        if latest and not latest.is_finished:
            raise Refused(f"run {latest.id} has not finished")
        return latest

    def _check_step(self, request_id, others, continues, targets):
        """Runs at once, on different targets. Returns the run whose end Shepherd was woken for, or None.

        `targets` is None when Shepherd asks, before it has planned any.
        """
        continued = next((run for run in others if str(run.id) == continues), None)
        if continues and not continued:
            raise Refused(f"{request_id} has no run {continues}")
        if continued and not continued.is_finished:
            raise Refused(f"run {continued.id} has not finished")
        if targets is None:
            if others and not continued:
                raise Refused(f"{request_id} was already delegated to run {others[-1].id}")
            return continued
        # Shepherd knew of the runs that are older than itself. A newer one with the same target is a repetition. Without
        # Shepherd, wake_shepherd started the next step, and knew of those older than the end of the run it continues.
        known = max(self.wakes[continued.attempt_id], default=None) if continued else 0
        for run in others:
            shared = ", ".join(sorted(targets & run.target_ids))
            if not shared:
                continue
            if not run.is_finished:
                raise Refused(f"run {run.id} is working on {shared}")
            is_known = run.id <= known if known is not None else run.created_at < continued.ended_at
            if not is_known:
                raise Refused(f"{shared} was already delegated to run {run.id}")
            if last_applied_action(run) in ("pause", "cancel"):
                raise Refused(f"a person stopped run {run.id}, which has {shared}")
        return continued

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

        All recent runs are checked, not only the one that just ended, which makes up for lost events. A step that met
        its goals and names the next step needs none: the last one to end starts it.
        """
        errors = []
        continued_requests = set()
        for run in self.runs.all:
            try:
                if run.request in continued_requests or not self._needs_answer(run):
                    continue
                if not run.names_next_step or run.request in self.requests_under_decision:
                    self._dispatch_shepherd(run)
                elif self._is_last_step(run):
                    self._dispatch_next_step(run)
                    continued_requests.add(run.request)
            except GitHubError as error:
                errors.append(f"run {run.id}: {error}")
        return errors

    def _needs_answer(self, run):
        """Whether the run ended lately and neither Shepherd nor a next step has followed."""
        is_recent = run.attempt_started_at >= datetime.now(timezone.utc) - WAKE_PERIOD
        return is_recent and not self.wakes[run.attempt_id] and not self._settled_reason(run)

    def _is_last_step(self, run):
        """Whether nothing of the request is running or paused, and Shepherd has no other run to decide on."""
        request = self.runs.of_request(run.request)
        return all(
            other.is_finished
            and (other.names_next_step or not self._needs_answer(other))
            and (request.continuation_of(other) or last_applied_action(other) != "pause")
            for other in request.runs
        )

    def _settled_reason(self, run):
        """Why Shepherd has nothing to decide about the run, or None."""
        if not run.is_finished:
            return "it has not finished"
        if not run.dispatched_by_shepherd:
            return "a person dispatched it and decides what follows"
        if run.was_denied:
            return "it was denied admission"
        if run.completes_request:
            return "it met its goals"
        request = self.runs.of_request(run.request)
        continuation = request.continuation_of(run)
        if continuation:
            return f"run {continuation.id} continued it"
        if run.names_next_step and (next_run := self.runs.next_step_after(run)):
            return f"run {next_run.id} is its next step"
        if run.conclusion == "cancelled" and not run.issue:
            return "it was cancelled and has no issue to ask on"
        return self._stop_reason(run.issue, run.request, run)

    def _stop_reason(self, issue, request_id, run):
        """How a person stopped the request or, unless it is None, the run. None when nobody did."""
        if issue and self.repository.get(f"issues/{issue}")["state"] != "open":
            return f"#{issue} is closed"
        if last_request_action(self.repository, issue, request_id) in ("pause", "cancel"):
            return f"a person stopped {request_id}"
        if run and last_applied_action(run) in ("pause", "cancel"):
            return f"a person stopped run {run.id}"
        return None

    def _dispatch_shepherd(self, run):
        inputs = {
            "issue": str(run.issue or ""),
            "request": run.request,
            "resume_run": str(run.id),
            "resume_attempt": str(run.attempt),
        }
        dispatch(self.repository, SHEPHERD_WORKFLOW, inputs)

    def _dispatch_next_step(self, run):
        inputs = {
            "issue": str(run.issue or ""),
            "request": run.request,
            "targets": json.dumps(run.next_step["targets"]),
            "continues": str(run.id),
            "step": "true",
            "reason": "every step before it has ended",
        }
        dispatch(self.worker_repository, f"{run.next_step['workflow']}.yml", inputs)


def dispatch(repository, workflow, inputs):
    repository.send("POST", f"actions/workflows/{workflow}/dispatches", {"ref": "main", "inputs": inputs})


def target_ids(targets):
    """The ids in the targets a Worker was given as JSON. Invalid targets have none: the plan's check refuses them."""
    try:
        return {target["id"] for target in json.loads(targets)}
    except (ValueError, TypeError, KeyError):
        return set()


def run_admission(delegation, arguments):
    """Admit the current run: print how many delegations are left, or save why not in refused.txt."""
    run_id = int(os.environ["GITHUB_RUN_ID"])
    try:
        targets = target_ids(arguments.targets) if arguments.by == "worker" else None
        left = delegation.admit(
            arguments.request,
            int(arguments.issue or 0),
            arguments.continues,
            run_id,
            is_step=arguments.step == "true",
            targets=targets,
        )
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
    commands.add_parser("wake", help="wake Shepherd, or start the next step")
    admit = commands.add_parser("admit", help="refuse a repeated or stopped request")
    admit.add_argument("--by", choices=["shepherd", "worker"], required=True, help="who asks")
    admit.add_argument("--request", required=True)
    admit.add_argument("--issue", default="")
    admit.add_argument("--continues", default="", help="the Worker run it continues")
    admit.add_argument("--step", default="", help="`true` for a Worker that is a step of a larger request")
    admit.add_argument("--targets", default="", help="the Worker's targets as JSON")
    arguments = parser.parse_args()

    repository = Repository(os.environ["GITHUB_REPOSITORY"])
    if arguments.command == "admit":
        run_admission(Delegation(repository), arguments)
    else:
        delegation = Delegation(repository, Repository(repository.name, os.environ["WORKER_TOKEN"]))
        sys.exit("\n".join(delegation.wake_shepherd()) or None)


if __name__ == "__main__":
    main()
