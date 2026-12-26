"""What has to be shown before a sample is used: the dependency preflight's verdict before a machine is asked for, and
admission's record before the sample is kept. What has to be there is listed here and nowhere else. A document of any
other shape does not pass, and nothing in one is taken on trust: it has to name the files of this run by their sums.

The ``..._fault`` functions return None for a document that passes, else ``(named, detail)``: what is not met, which
may be said outside the runner and is never empty, and what else is wrong, which stays there.
"""

import hashlib
import json
import math
import re
from pathlib import Path

PREFLIGHT = "dependency-preflight/1"
ADMITTED = "sample-admission/1"
# What the preflight has to have verified before a machine is asked for. A path AKLR cannot take is only recorded.
VERIFIED = ("image", "aiter", "plugin", "server_params")
# The checks of the preflight that its own verdict does not count.
EXCUSED = ("interface", "enabled")
# What it may say of the weights where it lets a run go on; where it did not see them, they are looked for on the machine.
WEIGHTS_SEEN = ("present",)
WEIGHTS_UNSEEN = ("deferred", "not_named")
# How a licence identifier is written, and the words that stand where none is named. The dependency check reads model
# cards with a table of its own; this one is applied to what is said here, whatever the check took it for.
LICENCE_ID = re.compile(r"(?=[0-9._+-]*[A-Za-z])[A-Za-z0-9][A-Za-z0-9._+-]*")
NOT_A_LICENCE = frozenset(
    "other unknown none null n-a na tbd todo pending undefined unspecified unlicensed true false yes no".split()
)
# What admission has to have checked, each once and passed.
ADMISSION = (
    "sample_present",
    "baseline_present",
    "capture_check",
    "lost_kernels",
    "disturbance_gate",
    "step_time",
    "route_record",
)


def read(path):
    """The JSON document of the file ``path``, or None where there is no such thing to read."""
    path = Path(path)
    try:
        if path.is_symlink() or not path.is_file():
            return None
        return json.loads(path.read_bytes())
    except (OSError, ValueError, RecursionError):
        return None


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def shown(value):
    """``value`` of a document, short enough for a log."""
    return repr(value)[:80]


def checks_of(said):
    """``({id: [its ok, once for each time it is there]}, [problem])`` of the list of checks of a document."""
    rows, held, problems = said.get("checks"), {}, []
    if not isinstance(rows, list):
        return held, ["checks is not a list"]
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("id"), str) and row["id"]:
            held.setdefault(row["id"], []).append(row.get("ok"))
        else:
            problems.append(f"a check without an id: {shown(row)}")
    problems += [f"the check {shown(name)} is there twice" for name, oks in held.items() if len(oks) > 1]
    return held, problems


def names_a_licence(said):
    """Whether ``said``, what is given as a licence, is one identifier, or several with commas between them, none of them
    a word that stands where none is named. What is written another way (a comment, a list in brackets) is not read."""
    names = [name.strip() for name in said.split(",")] if isinstance(said, str) else [""]
    return all(LICENCE_ID.fullmatch(name) and name.lower() not in NOT_A_LICENCE for name in names)


def licence_faults(weights, accepted):
    """What keeps weights the preflight says are there from being taken: each repository has to name its licence, or be
    one the runner's owner accepted."""
    repos = weights.get("repos")
    if not isinstance(repos, list) or not repos or not all(isinstance(repo, dict) for repo in repos):
        return ["it says the weights are there and lists none"]
    return [
        f"the licence of {shown(repo.get('repo'))} was not read"
        for repo in repos
        if not names_a_licence(repo.get("license")) and repo.get("repo") not in accepted
    ]


def refused(named, problems, otherwise):
    """What a ``..._fault`` function returns: a refusal always names something, ``otherwise`` where no one item does."""
    return (named or [otherwise], "; ".join(problems)[:600]) if named or problems else None


def preflight_fault(said, request_sha256, plan, accepted=()):
    """Why the preflight's document asks for no machine, or None. ``request_sha256`` is that of the file this run gave
    the preflight; ``plan`` is what it is to have looked at; ``accepted`` the repositories whose licence the runner's
    owner accepted."""
    if not isinstance(said, dict):
        return list(VERIFIED), "no readable preflight document"
    held, problems = checks_of(said)
    if said.get("schema") != PREFLIGHT:
        problems.append(f"its schema is {shown(said.get('schema'))}")
    if said.get("request_file_sha256") != request_sha256:
        problems.append("it is not the answer to the request of this run")
    if said.get("verdict") not in ("pass", "partial"):
        problems.append(f"its verdict is {shown(said.get('verdict'))}")

    verified = said.get("verified") if isinstance(said.get("verified"), dict) else {}
    passed = {name: isinstance(item, dict) and item.get("ok") is True for name, item in verified.items()}
    missing = [name for name in VERIFIED if not passed.get(name)]
    problems += [
        f"{shown(name)} is not verified" for name in passed if name not in VERIFIED and not passed[name]
    ]
    problems += [
        f"the check {shown(name)} did not pass"
        for name, oks in held.items()
        if name not in EXCUSED and not all(ok is True for ok in oks)
    ]

    weights = said.get("weights") if isinstance(said.get("weights"), dict) else {}
    status, unread = weights.get("status"), []
    if status not in WEIGHTS_SEEN + WEIGHTS_UNSEEN:
        problems.append(f"what it says of the weights is {shown(status)}")
    elif status in WEIGHTS_SEEN:
        unread = licence_faults(weights, accepted)
        problems += unread
    # the preflight may refuse them for their licence itself: that is said as much as where this program does
    if unread or status == "restricted" or not all(ok is True for ok in held.get("license", [])):
        missing.append("licence")
    if status == "missing":
        missing.append("weights")

    inputs = said.get("inputs") if isinstance(said.get("inputs"), dict) else {}
    looked_at = {"image": "image", "aklr_commit": "commit", "recipe_json_sha256": "recipe_sha256"}
    problems += [
        f"it looked at another {name}" for name, key in looked_at.items() if inputs.get(name) != plan[key]
    ]
    return refused(missing, problems, "what its document says as a whole")


def admission_fault(said, sums_sha256, step_time_sha256):
    """Why admission's record does not admit the sample, or None. The two sums are of the sample's list of sums and of
    its step_time.json (None where there is none)."""
    if not isinstance(said, dict):
        return list(ADMISSION), "no readable admission record"
    held, problems = checks_of(said)
    missing = [name for name in ADMISSION if not (len(held.get(name, [])) == 1 and held[name][0] is True)]
    problems += [
        f"the check {shown(name)} did not pass"
        for name, oks in held.items()
        if name not in ADMISSION and not all(ok is True for ok in oks)
    ]
    if said.get("schema") != ADMITTED:
        problems.append(f"its schema is {shown(said.get('schema'))}")
    if said.get("verdict") != "pass":
        problems.append(f"its verdict is {shown(said.get('verdict'))}")
    if said.get("capture_sums_sha256") != sums_sha256:
        problems.append("it is not the record of this sample")
    if step_time_sha256 is None or said.get("step_time_sha256") != step_time_sha256:
        problems.append("it is not the record of these step times")
    return refused(missing, problems, "what its record says as a whole")


def step_time_fault(said):
    """Why the step times cannot be what shares are of, or None."""

    def time(value):
        return type(value) in (int, float) and math.isfinite(value) and value > 0

    if not isinstance(said, dict) or said.get("usable") is not True:
        return "usable is not true"
    if not time(said.get("share_denominator_ms")):
        return "share_denominator_ms is no time"
    if "prefill_denominator_ms" in said and not time(said["prefill_denominator_ms"]):
        return "prefill_denominator_ms is no time"
    return None
