import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign.pod.result import COMPLETED_ENDINGS
from campaign.runtime.campaign_io import (
    AFTER_LOOP_MINUTES,
    DEADLINE_MARGIN_MINUTES,
    MIN_LOOP_MINUTES,
    SHA_PATTERN,
    is_positive_finite,
)

TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# Allow five minutes for the ~2 minute install of the campaign's runtime.
INSTALL_MINUTES = 5
PREPARE_MINUTES = 10
# The shortest campaign: its install, preparation, a loop and the checks after it.
MIN_CAMPAIGN_MINUTES = (
    INSTALL_MINUTES + PREPARE_MINUTES + DEADLINE_MARGIN_MINUTES + MIN_LOOP_MINUTES + AFTER_LOOP_MINUTES
)
# The longest campaign one kernel-campaign job gives a target, under the GPU runner's 4-hour limit on a job.
MAX_CAMPAIGN_MINUTES = 200
REQUIRED_FIELDS = {"issue", "started", "goal", "targets"}
OPTIONAL_FIELDS = {"baseline_sha", "source_sha256", "retired", "deadline", "loop_hours", "max_rounds"}
TARGET_FIELDS = {"slug", "schema", "points", "mode", "backend"}
OPTIONAL_TARGET_FIELDS = {"gpus", "name", "repeat_benchmark"}
SCHEMA_PATTERN = re.compile(r"aklr(?:/[A-Za-z0-9_][A-Za-z0-9._-]*)+\.json")
SLUG_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def parse_time(value, name):
    try:
        parsed = datetime.strptime(value, TIME_FORMAT).replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        parsed = None
    if parsed is None or parsed.strftime(TIME_FORMAT) != value:
        raise ValueError(f"{name} {value!r} is not a UTC time like 2026-12-16T00:00:00Z")
    return parsed


def is_whole_number(value, minimum):
    return type(value) is int and value >= minimum


def is_text(value, pattern=None):
    return isinstance(value, str) and bool(value.strip() if pattern is None else pattern.fullmatch(value))


def read_status(request, now):
    try:
        json.dumps(request, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"the request is not finite JSON: {error}") from error
    fields = request.keys() if isinstance(request, dict) else set()
    if not REQUIRED_FIELDS <= fields <= REQUIRED_FIELDS | OPTIONAL_FIELDS:
        raise ValueError(f"the request needs {sorted(REQUIRED_FIELDS)} and may add {sorted(OPTIONAL_FIELDS)}")
    targets = request["targets"]
    if (
        not isinstance(targets, list)
        or not targets
        or not all(
            isinstance(target, dict)
            and TARGET_FIELDS <= target.keys() <= TARGET_FIELDS | OPTIONAL_TARGET_FIELDS
            for target in targets
        )
    ):
        raise ValueError(
            f"targets is not a non-empty list of objects with {sorted(TARGET_FIELDS)}"
            f" and optional {sorted(OPTIONAL_TARGET_FIELDS)}"
        )
    slugs = [target["slug"] for target in targets]
    retired = request.get("retired", [])
    loop_hours = request.get("loop_hours", MIN_LOOP_MINUTES / 60)
    checks = {
        "baseline_sha": "baseline_sha" not in request or is_text(request["baseline_sha"], SHA_PATTERN),
        "issue": is_whole_number(request["issue"], 1),
        "goal": is_text(request["goal"]),
        "target slugs": all(is_text(slug, SLUG_PATTERN) for slug in slugs) and len(set(slugs)) == len(slugs),
        "target schemas": all(
            is_text(target["schema"], SCHEMA_PATTERN) and "/impls/" in target["schema"] for target in targets
        ),
        "target points": all(
            points is None
            or (isinstance(points, list) and points and all(isinstance(point, dict) for point in points))
            for points in (target["points"] for target in targets)
        ),
        "target modes": all(is_text(row["mode"]) for row in targets),
        "target backends": all(row["backend"] in ("flydsl", "gluon", "triton") for row in targets),
        "target gpus": all(is_whole_number(target.get("gpus", 1), 1) for target in targets),
        "target names": all(is_text(target.get("name", "unnamed")) for target in targets),
        "target repeat_benchmark": all(
            isinstance(row.get("repeat_benchmark", False), bool) for row in targets
        ),
        "retired": isinstance(retired, list)
        and all(slug in slugs for slug in retired)
        and len(set(retired)) == len(retired),
        "loop_hours": type(loop_hours) in (int, float) and loop_hours >= MIN_LOOP_MINUTES / 60,
        "max_rounds": is_whole_number(request.get("max_rounds", 0), 0),
    }
    invalid = [name for name, valid in checks.items() if not valid]
    if invalid:
        raise ValueError(f"the request has invalid {', '.join(invalid)}")
    identities = set()
    full = set()
    for row in targets:
        identity = target_identity(row)
        if identity in identities:
            raise ValueError("duplicate target identity")
        identities.add(identity)
        if row["points"] is None:
            full.add(identity[:3])
    if any(key[:3] in full and key[3] is not None for key in identities):
        raise ValueError("all Points overlap an explicit subset")
    started = parse_time(request["started"], "started")
    deadline = request.get("deadline")
    if started > now or deadline is not None and started >= parse_time(deadline, "deadline"):
        raise ValueError("the request starts in the future or ends before it starts")
    return request


def point_set(points):
    axes = None if points is None else frozenset(json.dumps(point, sort_keys=True) for point in points)
    if points is not None and len(axes) != len(points):
        raise ValueError("duplicate scored Point")
    return axes


def target_identity(target):
    """The same schema scored at other Points is another target."""
    return target["schema"], target["mode"], target["backend"], point_set(target["points"])


def launchable(snapshot):
    if snapshot["status"] != "active":
        return []
    request = snapshot["request"]
    excluded = set(request.get("retired", []))
    for field in ("active_slugs", "insufficient_slugs", "blocked_slugs", "finished_slugs"):
        excluded.update(snapshot.get(field, []))
    return [row["slug"] for row in request["targets"] if row["slug"] not in excluded]


def measured_candidate(result, baseline, comparator):
    """Skip repeat validation only for a complete measurement of this exact candidate."""
    if result.get("stage") != "validated" or result.get("failure"):
        return None
    try:
        validation = result["validation"]
        score = validation["scored"][comparator]
        if (
            is_text(result["candidate"], SHA_PATTERN)
            and is_text(result["head"], SHA_PATTERN)
            and validation["head"] == result["head"]
            and validation["base"] == result["start"] == baseline
            and validation["problems"] == []
            and all(is_positive_finite(score[stat]) for stat in ("min", "mean", "geomean"))
        ):
            return result["candidate"]
    except (KeyError, TypeError):
        return None


def calculate(status, index, issue, now):
    """The request's state from its runs: one run of kernel-campaign is one campaign of one target.

    A target whose campaign is queued or running is active. One whose loop ended as KernelForge ends a loop is
    finished; one whose loop started and crashed is blocked until a person or the shepherd recovers it. A target
    whose run ended before its loop started may be launched again.
    """
    if status is None:
        return {"request": None, "status": "unconfigured", "active_slugs": [], "insufficient_slugs": []}
    started = parse_time(status["started"], "started")
    baseline = status.get("baseline_sha")
    deadline = status.get("deadline")
    active_slugs, blocked, finished, validated = [], set(), set(), {}
    comparison = {
        target["slug"]: "original" if target["mode"] == "reoptimize" else "provider"
        for target in status["targets"]
    }
    for run_id in sorted(index["campaigns"], key=int):
        record = index["campaigns"][run_id]
        slug = record.get("slug")
        if (
            record["issue"] != issue
            or parse_time(record["created"], "created") < started
            or slug not in comparison
        ):
            continue
        if record["status"] != "completed":
            active_slugs.append(slug)
            continue
        evidence = record.get("results", {}).get(slug, {})
        commit = measured_candidate(evidence, baseline, comparison[slug])
        if commit and "changes.patch" in record.get("returned", []):
            validated[slug] = commit
        if evidence.get("ended") in COMPLETED_ENDINGS:
            finished.add(slug)
            blocked.discard(slug)
        elif evidence.get("loop_started"):
            blocked.add(slug)
    closed = set(status.get("retired", [])) | finished
    out_of_time = deadline is not None and now + timedelta(minutes=MIN_CAMPAIGN_MINUTES) > parse_time(
        deadline, "deadline"
    )
    insufficient_slugs = [
        target["slug"]
        for target in status["targets"]
        if out_of_time and target["slug"] not in closed and target["slug"] not in active_slugs
    ]
    if not index["complete"]:
        state = "incomplete"
    elif out_of_time:
        state = "deadline"
    else:
        state = "active"
    snapshot = {
        "request": status,
        "status": state,
        "active_slugs": active_slugs,
        "insufficient_slugs": insufficient_slugs,
    }
    blocked.difference_update(closed, active_slugs)
    if blocked:
        snapshot["blocked_slugs"] = sorted(blocked)
    if finished:
        snapshot["finished_slugs"] = sorted(finished)
    if validated:
        snapshot["validated"] = validated
    return snapshot
