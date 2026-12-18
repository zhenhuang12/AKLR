"""Aggregate an item's campaign evidence into one dashboard comment, without any API call."""

import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from campaign.pod.result import LIVE_PHASES

MARKER = "<!-- aklr-shepherd-dashboard -->"
PHASE_ARTIFACT = re.compile(r"campaign-phase-([1-9][0-9]{0,9})-([0-9]{1,4})-([a-z]+)")
# The kernel playbook records requests on its own; older requests came from the Shepherd router.
REQUEST_WORKFLOWS = {
    ".github/workflows/optimize-kernels.lock.yml": "optimize-kernels",
    ".github/workflows/shepherd.lock.yml": "shepherd",
}
AGENT_JOB = "agent"
PLANNING_STEP = "Show the request as planning"
UNSAFE_TEXT = re.compile(r"[^A-Za-z0-9._/:+=-]")
TEXT_LIMIT = 120
MAX_RUN_ROWS = 50


def safe_text(value):
    """Render text from artifacts or titles inert: no Markdown, HTML or mentions."""
    return UNSAFE_TEXT.sub("?", str(value))[:TEXT_LIMIT]


def parse_time(value):
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.replace(tzinfo=parsed.tzinfo or timezone.utc)


def format_time(moment):
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def request_titles(run, item):
    """The titles a request workflow gives a pass for the item, or None for another workflow."""
    prefix = REQUEST_WORKFLOWS.get(str(run.get("path")).split("@", 1)[0])
    if prefix is None:
        return None
    return {"pass": f"{prefix} {item}", "wake": f"{prefix} {item} wake ", "pr": f"{prefix} pr {item}"}


def is_request_run(run, item):
    """Trust a request only from a successful request workflow run of main here for the item."""
    titles = request_titles(run, item)
    title = run.get("display_title") or ""
    head = run.get("head_repository") or {}
    repository = run.get("repository") or {}
    return (
        titles is not None
        and run.get("event") == "workflow_dispatch"
        and run.get("head_branch") == "main"
        and head.get("id") is not None
        and head.get("id") == repository.get("id")
        and run.get("conclusion") == "success"
        and (title == titles["pass"] or title.startswith(titles["wake"]))
    )


def is_item_pass(run, item):
    """A Router or kernel playbook run titled for the item, from main of this repository."""
    titles = request_titles(run, item)
    title = run.get("display_title") or ""
    head = run.get("head_repository") or {}
    repository = run.get("repository") or {}
    return (
        titles is not None
        and run.get("head_branch") == "main"
        and head.get("id") is not None
        and head.get("id") == repository.get("id")
        and (title in (titles["pass"], titles["pr"]) or title.startswith(titles["wake"]))
    )


def pass_received(jobs):
    """Whether a pass took up a request: its agent started, or the Router is showing or showed it as planning.

    An unrelated comment also starts the Router, which then skips both. The planning step runs before the
    agent and asks for the first refresh, so it counts while running and once it succeeded.
    """
    jobs = [job for job in jobs if isinstance(job, dict)]
    agent = any(
        job.get("name") == AGENT_JOB
        and job.get("status") in ("in_progress", "completed")
        and job.get("conclusion") != "skipped"
        for job in jobs
    )
    planning = any(
        step.get("name") == PLANNING_STEP
        and (step.get("status") == "in_progress" or step.get("conclusion") == "success")
        for job in jobs
        for step in job.get("steps") or []
        if isinstance(step, dict)
    )
    return agent or planning


def phase_events(artifacts, attempt):
    """The latest live phase of each campaign of one attempt.

    Phase artifacts are the Worker's progress events: the attempt and campaign index are the source,
    the phase order is the sequence and the artifact's creation time is the event time. A repeated or
    out-of-order event never moves a campaign back, and events of other attempts are ignored.
    """
    latest = {}
    for artifact in artifacts:
        if not isinstance(artifact, dict) or artifact.get("expired"):
            continue
        match = PHASE_ARTIFACT.fullmatch(artifact.get("name") or "")
        if not match or int(match[1]) != attempt or match[3] not in LIVE_PHASES:
            continue
        index, phase = int(match[2]), match[3]
        event = {
            "index": index,
            "phase": phase,
            "sequence": LIVE_PHASES.index(phase),
            "at": artifact.get("created_at"),
        }
        if index not in latest or event["sequence"] > latest[index]["sequence"]:
            latest[index] = event
    return latest


def request_for_run(requests, run):
    """The newest request started at or before the run; `requests` is newest first."""
    created = parse_time(run["created_at"])
    for request in requests:
        if parse_time(request["request"]["started"]) <= created:
            return request
    return None


def run_state(record):
    if record.get("status") == "completed":
        return f"Completed · {safe_text(record.get('conclusion') or 'unknown')}"
    return "Running" if record.get("status") == "in_progress" else "Queued"


def resource_state(record):
    workload = record.get("workload_id")
    if record.get("status") != "completed":
        if record.get("pod_ready"):
            state = "Pod ready"
        else:
            state = "Waiting for GPUs" if workload else "Waiting for a runner"
    elif record.get("release") == "success":
        state = "Released"
    elif record.get("release") == "failure":
        state = "Release failed"
    elif record.get("execution_skipped") and not workload:
        state = "Not created"
    else:
        state = "Release unconfirmed"
    return f"{state} · `{safe_text(workload)}`" if workload else state


def target_state(slug, request, snapshot, records, phases):
    """The state of one target from its newest run. Terminal states come only from collected results."""
    snapshot = snapshot or {}
    if slug in request.get("retired", []):
        return "Retired"
    runs = [
        (int(run_id), record) for run_id, record in records.items() if slug in (record.get("slugs") or [])
    ]
    latest_id, latest = max(runs, key=lambda pair: pair[0], default=(None, None))
    if latest is not None and latest.get("status") != "completed":
        if not latest.get("pod_ready"):
            return "Queued"
        event = phases.get(str(latest_id), {}).get(latest["slugs"].index(slug))
        phase = event["phase"] if event else "starting"
        return "Running · optimizing" if phase == "running" else f"Running · {phase}"
    validated = snapshot.get("validated", {})
    if slug in validated:
        return f"Validated · `{safe_text(validated[slug][:12])}`"
    evidence = (latest or {}).get("results", {}).get(slug)
    if slug in snapshot.get("finished_slugs", []):
        return f"Finished · {safe_text((evidence or {}).get('ended') or 'stopped')}"
    if latest is not None:
        if not evidence:
            return "Unverified · no result artifact"
        outcome = safe_text(
            evidence.get("ended") or evidence.get("failure") or evidence.get("stage") or "ended"
        )
        if slug in snapshot.get("resume", {}):
            return f"Paused · {outcome}, resumable"
        return f"Unverified · {outcome}"
    if slug in snapshot.get("insufficient_slugs", []):
        return "Waiting · not enough budget or time"
    return "Not dispatched"


def build_groups(requests, records, snapshots, phases):
    """Group runs by the request each belongs to. Show the newest request and any other with live runs."""
    groups = []
    for position, request in enumerate(requests):
        owned = {
            run_id: record
            for run_id, record in records.items()
            if record.get("request_run_id") == request["run_id"]
        }
        live = any(record.get("status") != "completed" for record in owned.values())
        if position and not live:
            continue
        snapshot = snapshots.get(request["run_id"])
        targets = [
            (target["slug"], target_state(target["slug"], request["request"], snapshot, owned, phases))
            for target in request["request"]["targets"]
        ]
        groups.append({"request": request, "snapshot": snapshot, "targets": targets, "runs": owned})
    unowned = {run_id: record for run_id, record in records.items() if record.get("request_run_id") is None}
    if unowned:
        groups.append({"request": None, "snapshot": None, "targets": [], "runs": unowned})
    return groups


def evidence_time(records, phases):
    times = [record["updated"] for record in records.values() if record.get("updated")]
    times += [event["at"] for events in phases.values() for event in events.values() if event.get("at")]
    return format_time(max(map(parse_time, times))) if times else None


def render_runs(runs, run_url):
    lines = ["| Run | Targets | Actions | Resources | GPU-min |", "| --- | --- | --- | --- | --- |"]
    ordered = sorted(runs.items(), key=lambda pair: int(pair[0]), reverse=True)
    for run_id, record in ordered[:MAX_RUN_ROWS]:
        attempt = int(record.get("attempt") or 1)
        link = f"[{int(run_id)} · attempt {attempt}]({run_url(run_id)}/attempts/{attempt})"
        if record.get("rejected_attempts"):
            link += f" (rejected attempts {', '.join(map(str, record['rejected_attempts']))})"
        slugs = ", ".join(safe_text(slug) for slug in record.get("slugs") or []) or "unknown"
        used = record.get("gpu_minutes")
        lines.append(
            f"| {link} | {slugs} | {run_state(record)} | {resource_state(record)} | "
            f"{used if isinstance(used, int) else 'unknown'} |"
        )
    if len(ordered) > MAX_RUN_ROWS:
        lines.append(f"\n{len(ordered) - MAX_RUN_ROWS} older runs are not shown.")
    return lines


def render(item, groups, passes, records, phases, run_url):
    """The whole comment body. It changes only when the evidence changes."""
    kind = "Pull request" if item["kind"] == "pull_request" else "Issue"
    lines = [MARKER, f"### Shepherd dashboard · {kind} #{int(item['number'])}", ""]
    for run in sorted(passes["planning"], key=lambda run: run["id"]):
        lines.append(f"Shepherd is planning · [run {int(run['id'])}]({run_url(run['id'])})")
    last = passes["last"]
    if last and not passes["planning"]:
        conclusion = safe_text(last.get("conclusion") or "unknown")
        lines.append(f"Last Shepherd pass · [run {int(last['id'])}]({run_url(last['id'])}) · {conclusion}")
    if passes["planning"] or last:
        lines.append("")
    if not groups:
        lines += ["No campaign request or GPU run is recorded yet.", ""]
    for group in groups:
        request, snapshot = group["request"], group["snapshot"]
        if request is None:
            lines.append("#### Runs without an accepted request")
        else:
            started = safe_text(request["request"]["started"])
            lines.append(f"#### Request started {started} · [record]({run_url(request['run_id'])})")
            if snapshot is None:
                lines.append("Budget and completion are unverified: the runs could not be aggregated.")
            else:
                remaining = snapshot.get("remaining_gpu_minutes")
                budget = "no GPU-minute limit" if remaining is None else f"{remaining} left"
                lines.append(
                    f"Status: {safe_text(snapshot['status'])} · GPU-minutes used"
                    f" {snapshot['gpu_minutes_used']}, {budget}"
                )
            lines += ["", "| Target | State |", "| --- | --- |"]
            lines += [f"| {safe_text(slug)} | {state} |" for slug, state in group["targets"]]
        if group["runs"]:
            lines += [""] + render_runs(group["runs"], run_url)
        lines.append("")
    latest = evidence_time(records, phases)
    lines.append(f"<sub>Evidence as of {latest or 'none'}, rebuilt from Actions runs and artifacts.</sub>")
    return "\n".join(lines) + "\n"
