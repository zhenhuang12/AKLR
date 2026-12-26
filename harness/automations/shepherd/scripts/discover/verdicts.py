"""What has to be shown before a sample is used: the dependency preflight's verdict before a machine is asked for, and
admission's record before the sample is kept. What has to be there is listed here and nowhere else. A document of any
other shape does not pass, and nothing in one is taken on trust: it has to name the files of this run by their sums.

The ``..._fault`` functions return None for a document that passes, else ``(named, detail)``: the required items that
are not met, which may be said outside the runner, and what else is wrong, which stays there.
"""

import hashlib
import json
import math
from pathlib import Path

PREFLIGHT = "dependency-preflight/1"
# What the preflight has to have verified before a machine is asked for. A path AKLR cannot take is only recorded.
VERIFIED = ("image", "aiter", "plugin", "server_params")
# The checks of the preflight that its own verdict does not count.
EXCUSED = ("interface", "enabled")
# What admission has to have checked, each once and passed. PLACEHOLDER names: no admission program is in this tree yet,
# and these are to be replaced by the names it writes. Until then only the stand-in can admit a sample.
ADMISSION = ("sample_present", "baseline_present", "disturbance_gate", "lost_kernels")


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


def preflight_fault(said, request_sha256, plan):
    """Why the preflight's document asks for no machine, or None. ``request_sha256`` is that of the file this run gave
    the preflight; ``plan`` is what it is to have looked at."""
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

    inputs = said.get("inputs") if isinstance(said.get("inputs"), dict) else {}
    looked_at = {"image": "image", "aklr_commit": "commit", "recipe_json_sha256": "recipe_sha256"}
    problems += [
        f"it looked at another {name}" for name, key in looked_at.items() if inputs.get(name) != plan[key]
    ]
    return (missing, "; ".join(problems)[:600]) if missing or problems else None


def admission_fault(said, sums_sha256):
    """Why admission's record does not admit the sample whose list of sums has the sum ``sums_sha256``, or None."""
    if not isinstance(said, dict):
        return list(ADMISSION), "no readable admission record"
    held, problems = checks_of(said)
    missing = [name for name in ADMISSION if not (len(held.get(name, [])) == 1 and held[name][0] is True)]
    problems += [
        f"the check {shown(name)} did not pass"
        for name, oks in held.items()
        if name not in ADMISSION and not all(ok is True for ok in oks)
    ]
    if said.get("verdict") != "pass":
        problems.append(f"its verdict is {shown(said.get('verdict'))}")
    if said.get("capture_sums_sha256") != sums_sha256:
        problems.append("it is not the record of this sample")
    return (missing, "; ".join(problems)[:600]) if missing or problems else None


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
