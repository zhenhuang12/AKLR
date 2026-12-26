"""Take in a request for a discovery run without a model: read the workload off the issue and start the analysis, or
say on the issue what is wrong with it.

    /aklr-discover
    workload: <model>/<target>/<framework>/<workload>
    concurrency: 48
    sample: <id> | new       (a sample the runner keeps, or one to be taken)
    aiter_stack: image       (only for a sample taken with the image's own AITER)
    again: yes               (only with sample: new, to take one although the same measurement is kept)

The fields are read from the comment that asked, else from the issue. Only the lines of these names count, each with
its colon; every other line is left alone, so a request cannot name a path, a tree or a program. ``sample: new`` is
turned away unless the repository turns it on (DISCOVER_NEW_SAMPLES=true), and for a framework whose sampling is not
built. Run by the workflow with GITHUB_EVENT_PATH and GITHUB_REPOSITORY; who may ask is checked before anything is read.
"""

import argparse
import json
import os
import re
from pathlib import Path

from common.github import Repository, as_code
from common.runs.delegation import dispatch
from discover.publish import MARKER, upsert

WORKFLOW = "discover-campaign.yml"
FIELDS = {
    "workload": r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*){3}",
    "concurrency": r"[1-9][0-9]{0,4}",
    "sample": r"[a-z0-9][a-z0-9_-]{0,63}",
    "aiter_stack": r"stack|image",
    "again": r"yes",
}
REQUIRED = ("workload", "concurrency", "sample")
# ``sample: new`` asks for a new sample to be taken.
NEW = "new"
# The frameworks a new sample can be taken of.
CAPTURED = ("sglang",)
NOT_ENABLED = "Taking a new sample (`sample: new`) is not enabled in this repository: name a sample the runner keeps by its id."
NOT_YET = (
    "Taking a new sample (`sample: new`) is not supported yet for this framework: name a sample the runner keeps by "
    "its id."
)
# Reasons of sample_fault that name nothing the runner keeps.
SAID_AS_IS = ("Missing: sample.", NOT_ENABLED, NOT_YET)
# A field's line: its name as written above, a colon and the value, at most behind a list mark. A full-width colon is
# taken too.
FIELD = re.compile(rf"\s*(?:[-*]\s*)?({'|'.join(FIELDS)})\s*[:\uff1a](.*)")


def fields_of(text):
    """({field: value as written}, [field written twice with different values]) of a text."""
    out, clashes = {}, []
    # What an HTML comment holds is not shown on the issue, so it asks for nothing.
    shown = re.sub(r"<!--.*?(?:-->|\Z)", "", str(text or ""), flags=re.S)
    for line in shown.splitlines():
        if not (match := FIELD.fullmatch(line)):
            continue
        name, value = match[1], match[2].strip()
        if len(value) > 1 and value[0] == value[-1] == "`":
            value = value[1:-1]
        if out.setdefault(name, value) != value:
            clashes.append(name)
    return out, list(dict.fromkeys(clashes))


def read_request(issue, comment):
    """({field: value}, [fault]) of a request: the asking comment's lines over the issue's. ``comment`` is None for a
    request that is the issue itself."""
    (of_issue, twice), (of_comment, twice_there) = fields_of(issue), fields_of(comment)
    asked = of_issue | of_comment
    faults = [f"The field `{name}` has two different values." for name in dict.fromkeys(twice + twice_there)]
    if missing := [name for name in REQUIRED if name not in asked]:
        faults.append(f"Missing: {', '.join(missing)}.")
    faults += [
        f"The value of `{name}` is not of the expected form: {as_code(value)}"
        for name, value in asked.items()
        if not re.fullmatch(FIELDS[name], value)
    ]
    return asked, faults


def choose(samples, workload, concurrency, sample):
    """(the retained sample of that id, None), or (None, why it is not one of this workload)."""
    for s in samples:
        if (s["id"], s["workload"], s["concurrency"]) == (sample, workload, concurrency):
            return s, None
    return None, f"There is no sample `{sample}` of this workload. There is: {listing(samples)}."


def listing(samples):
    return (
        "; ".join(f"{s['workload']} at concurrency {s['concurrency']} ({s['id']})" for s in samples) or "none"
    )


def sample_fault(samples, workload, concurrency, sample, new_samples=False):
    """Why a run does not go for this ``sample``, or None: the one rule of the request and of the analysis.
    ``new_samples`` says whether taking one is turned on."""
    if not sample:
        return "Missing: sample."
    if sample == NEW:
        if not new_samples:
            return NOT_ENABLED
        parts = workload.split("/")
        return None if len(parts) == 4 and parts[2] in CAPTURED else NOT_YET
    return choose(samples, workload, concurrency, sample)[1]


def permitted(repository, user):
    """Whether this user can write to the repository, by the rule of the repository's other commands."""
    return repository.get(f"collaborators/{user}/permission")["permission"] in ("admin", "write")


def intake(repository, event, samples, run_id, new_samples=False):
    """Start the analysis of the event's request, or say what it lacks. Returns the targets it started, or None.
    ``samples`` is None where the workflow does not know them: the runner checks the id then."""
    issue, comment = event["issue"]["number"], event.get("comment")
    request = f"comment-{comment['id']}" if comment else f"run-{run_id}"
    asked, faults = read_request(event["issue"].get("body"), comment and (comment.get("body") or ""))
    sample = asked.get("sample")
    if not faults and (samples is not None or sample == NEW):
        why = sample_fault(samples or [], asked["workload"], int(asked["concurrency"]), sample, new_samples)
        faults = [why] if why else []
    if faults:
        why = "".join(f"\n- {fault}" for fault in faults)
        form = (
            "```\n/aklr-discover\nworkload: <model>/<target>/<framework>/<workload>\nconcurrency: 48\n"
            "sample: <id of a sample the runner keeps>\n```"
        )
        body = f"## AKLR framework opportunities\n\nNot taken up, nothing was run: {why}\n\nThe form:\n\n{form}\n"
        upsert(repository, issue, MARKER, body)
        return None
    target = {"id": "discover", "workload": asked["workload"], "concurrency": int(asked["concurrency"])}
    target["sample"] = sample
    if sample == NEW:
        # what the run writes to request.json
        target |= {"again": "again" in asked, "requested_by": event["sender"]["login"], "request": request}
    targets = [target | ({"aiter_stack": asked["aiter_stack"]} if "aiter_stack" in asked else {})]
    dispatch(repository, WORKFLOW, {"issue": str(issue), "targets": json.dumps(targets), "request": request})
    said = (
        f"## AKLR framework opportunities\n\nTaken up: workload {as_code(target['workload'])} at concurrency "
        f"{target['concurrency']}, sample {as_code(sample)}. This comment is replaced by the result.\n"
    )
    upsert(repository, issue, MARKER, said)
    return targets


def main(argv=None, repository=None):
    """``repository`` stands in for GitHub in a local simulation."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--samples", type=Path, help="the ids the runner keeps, where the workflow has a list of them"
    )
    args = parser.parse_args(argv)
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    repository = repository or Repository(os.environ["GITHUB_REPOSITORY"])
    user = event["sender"]["login"]  # who did what started this: of a label, whoever put it
    if not permitted(repository, user):
        print(f"{user} cannot write to the repository: nothing was done")
        return 0
    samples = json.loads(args.samples.read_text())["samples"] if args.samples else None
    new_samples = os.environ.get("DISCOVER_NEW_SAMPLES") == "true"
    intake(repository, event, samples, os.environ["GITHUB_RUN_ID"], new_samples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
