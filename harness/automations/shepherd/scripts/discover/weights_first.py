"""On the machine, before anything is served: where the preflight could not see the weight cache, look for the weights
here, and sample only where the look ends with 0 and shows a licence for each repository, or the runner's owner accepted
it. The look prints what ``preflight.py weights`` prints:

    weights: <status>
      <status> <repository>: <what was found>, license <identifiers>

<record> gets what the look ended with and the status of its first line; where the licences are what stops the run, the
status is "restricted".

    python3 weights_first.py <record> <accepted repositories, as a JSON list> <the look, as one> <the sampling, as one>
"""

import json
import re
import subprocess
import sys
from pathlib import Path

# run as a file, this script's directory is on the path and the one that holds ``discover`` is not
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from discover import verdicts  # noqa: E402

REPOSITORY_LINE = re.compile(r"  (\S+) +(.+?): (.*)")


def unlicensed(printed, accepted):
    """The repositories of ``printed``, what the look said, that may not be sampled: their line names no licence and
    ``accepted`` does not have them. ``["the weights"]`` where no repository is said to be present."""
    found = [match.groups() for line in printed.split("\n") if (match := REPOSITORY_LINE.fullmatch(line))]
    if not found:
        return ["the weights"]
    return [
        repo
        for status, repo, why in found
        if repo not in accepted
        and (status != "present" or not verdicts.names_a_licence(why.partition(", license ")[2]))
    ]


def main(argv=None):
    record, accepted, look, sampling = sys.argv[1:] if argv is None else argv
    said = {"exit": 2}
    try:
        done = subprocess.run(json.loads(look), stdout=subprocess.PIPE, text=True, errors="replace")
    except OSError as error:
        print(f"the look for the weights could not be started: {error}", flush=True)
    else:
        print(done.stdout, end="", flush=True)
        said = {"exit": done.returncode}
        first = done.stdout.partition("\n")[0]
        if first.startswith("weights: "):
            said["status"] = first.removeprefix("weights: ").strip()
        if not done.returncode and (bad := unlicensed(done.stdout, json.loads(accepted))):
            print(f"the look ended with 0 and showed no licence for: {', '.join(bad)}", flush=True)
            said = {"exit": 3, "status": "restricted"}
    Path(record).write_text(json.dumps(said))
    if said["exit"]:
        return 1
    return subprocess.run(json.loads(sampling)).returncode


if __name__ == "__main__":
    sys.exit(main())
