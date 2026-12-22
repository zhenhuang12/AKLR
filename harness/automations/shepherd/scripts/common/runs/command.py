"""A person's `/shepherd pause|resume|cancel|retry <run_id>`, applied without a model.

A pause and a cancel both end a run as `cancelled`. The command's comment, with the bot's +1, records which it was.
"""

import json
import os
import re
import sys
from dataclasses import dataclass

from common.github import BOT, GitHubError, Repository
from common.runs.worker_run import Refused, WorkerRuns

COMMAND = re.compile(r"/shepherd (?P<action>pause|resume|cancel|retry) (?P<run_id>[1-9]\d*)")


@dataclass(frozen=True)
class RunCommand:
    action: str
    run_id: str
    comment_id: int

    @classmethod
    def parse(cls, comment):
        """The comment's command, or None."""
        match = COMMAND.fullmatch(comment["body"].strip())
        return cls(match["action"], match["run_id"], comment["id"]) if match else None

    def apply(self, repository, issue):
        """Apply the command, written on the issue. Raises Refused with the reason to reply."""
        runs = WorkerRuns(repository)
        run = runs.find(self.run_id)
        if run.issue != issue:
            raise Refused(f"run {run.id} is not a Worker run of this thread")
        later = [other.id for other in runs.of_request(run.request) if other.id > run.id]
        if later:
            raise Refused(f"run {run.id} was continued by run {later[-1]}; control that one")
        last_action = last_applied_action(run, before=self.comment_id)
        if last_action == "cancel":
            raise Refused(f"run {run.id} was cancelled, which is final; start a new request")

        if self.action in ("pause", "cancel"):
            self._stop(run)
        else:
            self._rerun(run, is_paused=last_action == "pause")
        repository.send("POST", f"issues/comments/{self.comment_id}/reactions", {"content": "+1"})

    def _stop(self, run):
        """Stop a running run. For a finished one the command alone keeps Shepherd from continuing it."""
        if not run.is_finished:
            run.repository.send("POST", f"actions/runs/{run.id}/cancel", {})
        elif self.action == "pause" and run.met_goals:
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
        elif self.action == "resume" and not run.met_goals:
            rerun_finish_job(run)
        else:
            raise Refused(f"run {run.id} has nothing to rerun: every job succeeded")


def last_applied_action(run, before=float("inf")):
    """The action of the last command applied to the run by a comment older than `before`, or None."""
    if not run.issue:
        return None
    last_action = None
    for comment in run.repository.list(f"issues/{run.issue}/comments?per_page=100"):
        command = RunCommand.parse(comment)
        if not command or command.run_id != str(run.id) or command.comment_id >= before:
            continue
        is_edited = comment["created_at"] != comment["updated_at"]
        if not is_edited and was_applied(run.repository, command):
            last_action = command.action
    return last_action


def was_applied(repository, command):
    reactions = repository.list(f"issues/comments/{command.comment_id}/reactions")
    return any(reaction["user"]["login"] == BOT and reaction["content"] == "+1" for reaction in reactions)


def rerun_finish_job(run):
    """Report the open goals again, which wakes Shepherd, without running a target or taking a GPU."""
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
            raise Refused("use `/shepherd pause|resume|cancel|retry <run_id>`")
        command.apply(repository, issue)
    except (Refused, GitHubError) as error:
        reason = f"GitHub refused it, {error}" if isinstance(error, GitHubError) else error
        repository.send("POST", f"issues/{issue}/comments", {"body": f"@{author} Not applied: {reason}."})


if __name__ == "__main__":
    main()
