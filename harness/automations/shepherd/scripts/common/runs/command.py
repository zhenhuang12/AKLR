"""A person's `/shepherd pause|resume|cancel|retry <run_id>`, applied without a model.

`<request>` instead of the run, such as comment-123, pauses, resumes or cancels every run of the request. A pause and a
cancel both end a run as `cancelled`. The command's comment, with the bot's +1, records which it was.
"""

import json
import os
import re
import sys
from dataclasses import dataclass

from common.github import BOT, GitHubError, Repository
from common.runs.worker_run import Refused, WorkerRuns

COMMAND = re.compile(
    r"/shepherd (?P<action>pause|resume|cancel|retry) (?P<subject>[1-9]\d*|(?:comment|run)-\d+)"
)


@dataclass(frozen=True)
class RunCommand:
    action: str
    # The id of a run or of a request.
    subject: str
    comment_id: int

    @classmethod
    def parse(cls, comment):
        """The comment's command, or None."""
        match = COMMAND.fullmatch(comment["body"].strip())
        return cls(match["action"], match["subject"], comment["id"]) if match else None

    def apply(self, repository, issue):
        """Apply the command, written on the issue. Raises Refused with the reason to reply."""
        if self.subject.isdecimal():
            self._apply_to_run(repository, issue)
        else:
            self._apply_to_request(repository, issue)

    def _record(self, repository):
        repository.send("POST", f"issues/comments/{self.comment_id}/reactions", {"content": "+1"})

    def _apply_to_run(self, repository, issue):
        runs = WorkerRuns(repository)
        run = runs.find(self.subject)
        if run.issue != issue:
            raise Refused(f"run {run.id} is not a Worker run of this thread")
        continuation = runs.of_request(run.request).continuation_of(run)
        if continuation:
            raise Refused(f"run {run.id} was continued by run {continuation.id}; control that one")
        last_action = last_applied_action(run, before=self.comment_id)
        if last_action == "cancel":
            raise Refused(f"run {run.id} was cancelled, which is final; start a new request")

        if self.action in ("pause", "cancel"):
            self._stop(run)
        elif last_request_action(repository, issue, run.request, before=self.comment_id) == "pause":
            raise Refused(f"the whole request is paused: use `/shepherd resume {run.request}`")
        else:
            self._rerun(run, is_paused=last_action == "pause")
        self._record(repository)

    def _apply_to_request(self, repository, issue):
        runs = WorkerRuns(repository)
        request = runs.of_request(self.subject)
        if not any(run.issue == issue for run in request.runs):
            raise Refused(f"{self.subject} has no Worker run on this thread")
        last_action = last_request_action(repository, issue, self.subject, before=self.comment_id)
        if last_action == "cancel":
            raise Refused(f"{self.subject} was cancelled, which is final; start a new request")

        if self.action in ("pause", "cancel"):
            # Recorded before the runs are listed: a Worker that is not in the list yet is then denied admission.
            self._record(repository)
            cancel_all(WorkerRuns(repository).of_request(self.subject).runs)
        elif self.action == "resume" and last_action == "pause":
            self._resume_all(request, runs)
            self._record(repository)
        elif self.action == "resume":
            raise Refused(f"{self.subject} is not paused")
        else:
            raise Refused("only a single run can be retried")

    def _resume_all(self, request, runs):
        """Rerun what the pause interrupted, and have the run that ended last on its own report again.

        That wakes Shepherd, which reads every run: it may have been kept from it, or from delegating, by the pause.
        """
        paused = [
            run
            for run in request.runs
            if run.is_finished
            and not request.continuation_of(run)
            and last_applied_action(run, before=self.comment_id) == "pause"
        ]
        for run in paused:
            if run.conclusion == "cancelled":
                run.repository.send("POST", f"actions/runs/{run.id}/rerun-failed-jobs", {})
        ended = [
            run for run in paused if run.conclusion != "cancelled" and not runs.has_started_next_step(run)
        ]
        if ended:
            rerun_finish_job(max(ended, key=lambda run: run.ended_at))

    def _stop(self, run):
        """Stop a running run. For a finished one the command alone keeps Shepherd from continuing it."""
        if not run.is_finished:
            run.repository.send("POST", f"actions/runs/{run.id}/cancel", {})
        elif self.action == "pause" and run.completes_request:
            raise Refused(f"run {run.id} has finished and met its goals")

    def _rerun(self, run, is_paused):
        if self.action == "resume" and not is_paused:
            raise Refused(f"run {run.id} is not paused")
        if self.action == "retry" and is_paused:
            raise Refused(f"run {run.id} is paused: resume it")
        if not run.is_finished:
            raise Refused(f"run {run.id} is still running")
        if run.conclusion != "success":
            run.repository.send("POST", f"actions/runs/{run.id}/rerun-failed-jobs", {})
        elif self.action == "resume" and not run.completes_request:
            rerun_finish_job(run)
        else:
            raise Refused(f"run {run.id} has nothing to rerun: every job succeeded")


def cancel_all(runs):
    """Cancel those that are running. One that GitHub does not cancel is reported after the others."""
    errors = []
    for run in runs:
        if not run.is_finished:
            try:
                run.repository.send("POST", f"actions/runs/{run.id}/cancel", {})
            except GitHubError as error:
                errors.append(f"run {run.id}: {error}")
    if errors:
        raise GitHubError("; ".join(errors))


def last_applied_action(run, before=float("inf")):
    """The action of the last command applied to the run or its request by a comment older than `before`, or None."""
    return last_action_on(run.repository, run.issue, (str(run.id), run.request), before)


def last_request_action(repository, issue, request_id, before=float("inf")):
    """The same for the commands applied to the whole request."""
    return last_action_on(repository, issue, (request_id,), before)


def last_action_on(repository, issue, subjects, before):
    if not issue:
        return None
    last_action = None
    for comment in repository.list(f"issues/{issue}/comments?per_page=100"):
        command = RunCommand.parse(comment)
        if not command or command.subject not in subjects or command.comment_id >= before:
            continue
        is_edited = comment["created_at"] != comment["updated_at"]
        if not is_edited and was_applied(repository, command):
            last_action = command.action
            # Final for the run, also when its request is resumed later.
            if last_action == "cancel":
                break
    return last_action


def was_applied(repository, command):
    reactions = repository.list(f"issues/comments/{command.comment_id}/reactions")
    return any(reaction["user"]["login"] == BOT and reaction["content"] == "+1" for reaction in reactions)


def rerun_finish_job(run):
    """Report the run again, which wakes Shepherd, without running a target or taking a GPU."""
    jobs = run.repository.list(f"actions/runs/{run.id}/jobs?filter=latest&per_page=100", "jobs")
    # test_scenarios.py checks that every Worker workflow has this job.
    finish = next(job for job in jobs if job["name"] == "finish")
    run.repository.send("POST", f"actions/jobs/{finish['id']}/rerun", {})


def main():
    """Apply the command of the issue_comment event and tell its author when it was refused."""
    with open(os.environ["GITHUB_EVENT_PATH"]) as file:
        event = json.load(file)
    issue = event["issue"]["number"]
    author = event["comment"]["user"]["login"]
    repository = Repository(os.environ["GITHUB_REPOSITORY"])
    if repository.get(f"collaborators/{author}/permission")["permission"] not in ("admin", "write"):
        sys.exit(f"{author} has no write permission")
    try:
        command = RunCommand.parse(event["comment"])
        if not command:
            raise Refused(
                "use `/shepherd pause|resume|cancel <run_id or request>` or `/shepherd retry <run_id>`"
            )
        command.apply(repository, issue)
    except (Refused, GitHubError) as error:
        reason = f"GitHub refused it, {error}" if isinstance(error, GitHubError) else error
        repository.send("POST", f"issues/{issue}/comments", {"body": f"@{author} Not applied: {reason}."})


if __name__ == "__main__":
    main()
