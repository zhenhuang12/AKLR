# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The dashboard: one comment per issue or pull request, redrawn in full from the state branch.

A refresh reads every request of the thread and rewrites the whole comment, so a refresh that was
dropped (a concurrency group keeps only the newest pending run) loses nothing. It shows the time of
the last snapshot and never estimates a completion percentage.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

from shepherd import state

MARKER = "<!-- shepherd-dashboard -->"
BOT = "github-actions[bot]"
MAX_CELL = 120


def cell(value: object) -> str:
    """``value`` as inert inline code: a worker's text cannot mention, link, add HTML or break the table."""
    text = " ".join(str(value).split()).replace("`", "'")
    if len(text) > MAX_CELL:
        text = text[: MAX_CELL - 1] + "…"
    return "`" + text.replace("|", "\\|") + "`" if text else ""


def _latest_per_job(results: list[dict]) -> list[dict]:
    latest: dict[str, dict] = {}
    for result in results:
        job = result["run"].get("job", "")
        rank = (result["run"]["run_id"], result["run"]["run_attempt"], result["progress_version"])
        held = latest.get(job)
        if held is None or rank > (
            held["run"]["run_id"],
            held["run"]["run_attempt"],
            held["progress_version"],
        ):
            latest[job] = result
    return [latest[job] for job in sorted(latest)]


def _rank(result: dict) -> tuple:
    return result["run"]["run_id"], result["run"]["run_attempt"], result["progress_version"]


def target_rows(results: list[dict]) -> list[dict]:
    """One row per target, from the newest snapshot that reports it, so a retry of some targets keeps
    the earlier results of the others."""
    rows: dict[str, dict] = {}
    for result in sorted(results, key=_rank):
        for target in result["targets"]:
            rows[target["target"]] = {
                "target": target["target"],
                "execution": target["execution"],
                "business": target.get("business", ""),
                "job": result["run"].get("job", ""),
                "stage": target.get("stage", result.get("stage", "")),
            }
    return sorted(rows.values(), key=lambda r: (r["job"], r["target"]))


def counts(rows: list[dict]) -> dict:
    return {
        "targets": len(rows),
        "processed": sum(r["execution"] not in ("running",) for r in rows),
        "met": sum(r["business"] == "met" for r in rows),
        "interrupted": sum(r["execution"] == "interrupted" for r in rows),
    }


def render(thread: str, requests: dict[str, dict]) -> str | None:
    """The comment body for ``thread``, or None when it has no request."""
    if not requests:
        return None
    lines = [MARKER, "## Shepherd", ""]
    for tracker in sorted(requests):
        request = requests[tracker].get("request", {})
        results = requests[tracker]["results"]
        latest = _latest_per_job(results)
        state_name = request.get("state") or (
            "finished" if latest and all(r["final"] for r in latest) else "running"
        )
        scenario = request.get("scenario", "")
        confirmed = max((r.get("published_at", "") for r in latest), default="") or "no snapshot yet"
        rows = target_rows(results)
        c = counts(rows)
        lines += [
            f"### `{tracker}`{f' · {scenario}' if scenario else ''} · {state_name}",
            "",
            f"Last confirmed: {confirmed} · targets {c['targets']} · processed {c['processed']}"
            f" · met {c['met']} · interrupted {c['interrupted']}",
            "",
        ]
        for assignment_id, reasons in sorted(requests[tracker].get("rejected", {}).items()):
            lines.append(f"- assignment {cell(assignment_id)} refused by the preflight:")
            lines += [f"  - {cell(reason)}" for reason in reasons]
        for result in latest:
            if result.get("stage"):
                lines.append(f"- {cell(result['run'].get('job', ''))}: stage {cell(result['stage'])}")
        if rows:
            lines += ["", "| Target | Execution | Goal | Stage | Job |", "| - | - | - | - | - |"]
            lines += [
                f"| {cell(r['target'])} | {r['execution']} | {r['business']} | {cell(r['stage'])} | {cell(r['job'])} |"
                for r in rows
            ]
        lines.append("")
    return "\n".join(lines)


def _number(thread: str) -> int | None:
    kind, _, number = thread.partition("-")
    return int(number) if kind in ("issue", "pr") else None


def upsert_comment(transport: state.Transport, repository: str, number: int, body: str) -> None:
    """Rewrite this automation's dashboard comment on ``number``, or post it; a comment that cannot be
    rewritten is posted again."""
    repo = f"/repos/{repository}"
    mine = None
    page = 1
    while True:
        _, comments = state.checked(
            transport, "GET", f"{repo}/issues/{number}/comments?per_page=100&page={page}"
        )
        for comment in comments:
            if comment["body"].startswith(MARKER) and comment["user"]["login"] == BOT:
                mine = comment
        if len(comments) < 100:
            break
        page += 1
    if mine is not None:
        status, _ = transport("PATCH", f"{repo}/issues/comments/{mine['id']}", {"body": body})
        if status == 200:
            return
    state.checked(transport, "POST", f"{repo}/issues/{number}/comments", {"body": body})


def refresh(transport: state.Transport, repository: str, store: state.StateBranch, thread: str) -> None:
    number = _number(thread)
    if number is None:
        return
    body = render(thread, store.read_thread(thread))
    if body is not None:
        upsert_comment(transport, repository, number, body)


def _thread_name(value: str) -> str:
    if not re.fullmatch(r"(issue|pr)-[0-9]+|repo", value):
        raise argparse.ArgumentTypeError(f"not a thread: {value!r} (issue-N, pr-N or repo)")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Redraw the shepherd dashboard of threads.")
    parser.add_argument(
        "--thread",
        action="append",
        type=_thread_name,
        help="issue-N or pr-N; every thread on the branch if left out",
    )
    args = parser.parse_args(argv)
    repository = os.environ["GITHUB_REPOSITORY"]
    transport = state.github_transport(os.environ["GITHUB_TOKEN"])
    store = state.StateBranch(transport, repository)
    for thread in args.thread or store.threads():
        refresh(transport, repository, store, thread)
    return 0


if __name__ == "__main__":
    sys.exit(main())
