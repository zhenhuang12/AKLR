"""Report progress from any script of a Worker job, in Python or on the command line:

    ProgressReporter().stage("gemm-a", "benchmarking")
    python3 .../common/progress/reporter.py stage gemm-a benchmarking

The reporter only writes to the results directory, which publisher.cjs watches and publishes, so a script needs
no credentials. Outside a Worker job reporting does nothing.
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def replace_file(path, text):
    """Write the file in one step, because a snapshot may be taken at any time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    unfinished.write_text(text)
    os.replace(unfinished, path)


def directory_from_environment(variable):
    path = os.environ.get(variable)
    return Path(path) if path else None


class ProgressReporter:
    def __init__(self):
        self.results = directory_from_environment("SHEPHERD_RESULTS")
        self.earlier_checkpoints = directory_from_environment("SHEPHERD_EARLIER_CHECKPOINTS")

    def stage(self, target_id, name):
        """The target entered a stage, named by a short phrase such as `benchmarking`."""
        self._report(target_id, stage=name)

    def checkpoint(self, target_id, reference):
        """The target can be resumed from `reference`: an artifact, a branch or a commit."""
        if self.results:
            replace_file(self.results / "checkpoints" / target_id, reference)
        self._report(target_id, checkpoint=reference)

    def last_checkpoint(self, target_id):
        """The target's newest checkpoint of this run or else of an earlier one, or None.

        The script checks whether it can still be used.
        """
        current_checkpoints = self.results / "checkpoints" if self.results else None
        for directory in (current_checkpoints, self.earlier_checkpoints):
            if directory and (directory / target_id).is_file():
                return (directory / target_id).read_text()
        return None

    def _report(self, target_id, **fact):
        if not self.results:
            return
        time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        self.results.mkdir(exist_ok=True)
        # One short write in append mode, so that lines of concurrent processes do not mix.
        with open(self.results / "progress.jsonl", "a") as log:
            log.write(json.dumps({"target": target_id, **fact, "at": time}) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Report the progress of a target.")
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("stage", help="the target entered a stage")
    stage.add_argument("target")
    stage.add_argument("name")
    checkpoint = commands.add_parser("checkpoint", help="the target can be resumed from here")
    checkpoint.add_argument("target")
    checkpoint.add_argument("reference")
    last_checkpoint = commands.add_parser("last-checkpoint", help="print the newest checkpoint, or nothing")
    last_checkpoint.add_argument("target")
    arguments = parser.parse_args()

    reporter = ProgressReporter()
    if arguments.command == "stage":
        reporter.stage(arguments.target, arguments.name)
    elif arguments.command == "checkpoint":
        reporter.checkpoint(arguments.target, arguments.reference)
    else:
        print(reporter.last_checkpoint(arguments.target) or "", end="")


if __name__ == "__main__":
    main()
