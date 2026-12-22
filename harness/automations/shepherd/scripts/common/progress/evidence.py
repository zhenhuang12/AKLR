"""Collects what Shepherd reads before it continues a request: how all of its Worker runs stand, and what each left."""

import argparse
import os
from pathlib import Path

from common.github import Repository
from common.progress.dashboard import describe_run
from common.progress.snapshots import download_results
from common.runs.worker_run import WorkerRuns


def save_evidence(runs, request_id, directory):
    """Save runs.md and, in a directory named by its id, each run's plan.json, report.md and results."""
    # With those that were denied admission, so that Shepherd learns the reason.
    of_request = [run for run in runs.all if run.request == request_id]
    for run in of_request:
        for name in ("plan", "report"):
            artifact = run.find_artifact(name)
            if artifact and not artifact["expired"]:
                run.repository.download_artifact(artifact, directory / str(run.id))
        download_results(run.repository, run.id, directory / str(run.id) / "results")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "runs.md").write_text("\n\n".join(map(describe_run, of_request)) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--directory", required=True, type=Path)
    arguments = parser.parse_args()
    save_evidence(
        WorkerRuns(Repository(os.environ["GITHUB_REPOSITORY"])), arguments.request, arguments.directory
    )


if __name__ == "__main__":
    main()
