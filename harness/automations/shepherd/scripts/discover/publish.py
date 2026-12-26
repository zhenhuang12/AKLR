"""The comments of a discovery run on its issue: one status comment with the questions, and one with the report of each
phase. Each is found again by its marker and rewritten, so a rerun adds none; the report of a phase that this run wrote
nothing for is withdrawn. The status comment keeps what can be handed out apart from what has to be compared with the
native kernel first.

    python3 -m discover.publish --issue 42 --results out --outcome success --run-url URL

It reads one file, out/reply.json, which holds only what may be said outside the runner (reply.py).
"""

import argparse
import os
import re
from pathlib import Path

from common.github import BOT, Repository, as_code
from discover import reply

MARKER = "<!-- aklr-discover -->"
PHASE_MARKER = "<!-- aklr-discover phase {} -->"
PHASE_COMMENT = re.compile(r"<!-- aklr-discover phase ([\w.-]*) -->\n")
WITHDRAWN = "**Withdrawn.**"
TITLE = "## AKLR framework opportunities"
REHEARSAL = (
    "> **Rehearsal, not a result.** Stand-ins had a part in this run: no GPU sample was taken for it and nothing was "
    "measured."
)
# GitHub takes 65536 characters in one comment.
LIMIT = 64_000
READY = {"reuse": "interface reuse", "kernel": "kernel needed"}


def plain(text):
    """Text of a program or a trace, safe inside a comment: one line, no HTML, no mention, no image."""
    text = " ".join(str(text if text is not None else "").split())
    text = text.replace("<", "&lt;").replace("![", "! [")
    return re.sub(r"(^|[^\w`])@(?=\w)", "\\1@\u200b", text)


def upsert(repository, issue, marker, body):
    body = f"{marker}\n{body}"
    if len(body) > LIMIT:
        body = body[: LIMIT - 40].rsplit("\n", 1)[0] + "\n\n(Too long, the rest is cut off.)\n"
    for comment in repository.list(f"issues/{issue}/comments?per_page=100"):
        if comment["user"]["login"] == BOT and comment["body"].startswith(f"{marker}\n"):
            repository.send("PATCH", f"issues/comments/{comment['id']}", {"body": body})
            return
    repository.send("POST", f"issues/{issue}/comments", {"body": body})


def ordered(lists, names):
    """[(phase, list name, question)] of those lists. Questions of two phases compare only by what they could take off a
    whole request; where a phase does not say how much of a request it is, the phases stay apart."""
    rows = [(phase, name, q) for phase, said in lists.items() for name in names for q in said[name]]
    whole = all(q["gain_bound_of_request"] is not None for _, _, q in rows)
    phases = list(lists)

    def key(row):
        phase, _, q = row
        rank = q["priority"] or ""
        if whole:
            return rank, -q["gain_bound_of_request"], phase, q["id"]
        return phases.index(phase), rank, -q["gain_bound_of_step"], q["id"]

    return sorted(rows, key=key)


def share(value):
    return "—" if value is None else f"{value:.2%}"


def cells(phase, q):
    return [
        plain(q["id"]),
        plain(phase),
        as_code(q["call_site"].get("function")),
        as_code(q.get("contract")),
        share(q["gain_bound_of_step"]),
        share(q["gain_bound_of_request"]),
        plain("; ".join(q.get("marks") or [])) or "—",
    ]


def table(head, rows):
    return [f"| {' | '.join(row)} |" for row in (head, ["---"] * len(head), *rows)]


def summary(phases):
    """The status comment's lines of a run that ranked its questions."""
    about = next((said["about"] for said in phases.values() if said["about"]), {})
    out = [TITLE, ""]
    out += [f"- {plain(k)}: {plain(v)}" for k, v in about.items()]
    columns = [
        "Question",
        "Phase",
        "Call site",
        "Contract",
        "At most of the step",
        "At most of a request",
        "Note",
    ]
    lists = {phase: said["lists"] for phase, said in phases.items()}
    ready = ordered(lists, READY)
    out += ["", f"### To hand out ({len(ready)})", ""]
    if ready:
        rows = [[plain(q["priority"]), READY[name], *cells(p, q)] for p, name, q in ready]
        out += table(["Priority", "Kind", *columns], rows)
    else:
        out.append("Nothing to hand out. That is reported as it is and does not count as a finding.")
    first = ordered(lists, ["check"])
    out += ["", f"### To compare first ({len(first)})", ""]
    if first:
        out += [
            "Not to be handed out yet: a kernel exists, and its error has not been compared with the native one.",
            "",
        ]
        out += table(columns, [cells(p, q) for p, _, q in first])
    else:
        out.append("None.")
    hold, low = (sum(said[name] for said in phases.values()) for name in ("hold", "low"))
    out += [
        "",
        f"On hold: {hold}. Low gain: {low}. The comment of each phase has the call stacks and the reasons.",
        "Every gain is an upper bound and was not measured on a GPU.",
    ]
    return out


def stopped(said, outcome):
    """Markdown lines on where a run that produced no list stopped and what it lacks."""
    if said is None:
        if outcome == "skipped":
            return [
                "The analysis job did not run. The repository variable `DISCOVER_RUNNER` has to name the label "
                "of a runner that holds the samples."
            ]
        return [f"The analysis job left no result (it ended as {as_code(outcome)}): see the log of the run."]
    if said["ok"] is True:
        if said["unread"]:
            return [f"No ranked list could be read for: {plain(', '.join(said['unread']))}."]
        if not said["phases"]:
            return ["The run has no ranked list."]
        return [f"The analysis job ended as {as_code(outcome)} after its lists were written."]
    lines = [f"Stopped at **{plain(said['stage'])}**. {plain(said['why'])}"]
    if said["problems"]:
        lines += ["", "The completeness gate is missing:"]
        lines += [
            f"- {as_code(p['id'])} {plain(p['what'])}. To supply it: {plain(p['how'])}"
            for p in said["problems"]
        ]
    return lines


def withdraw(repository, issue, written, run_url):
    """Take the recommendations off every phase report of ours that this run does not write anew. Only comments that
    this program's account wrote and that begin with the marker are touched."""
    kept = set()
    for comment in repository.list(f"issues/{issue}/comments?per_page=100"):
        found = PHASE_COMMENT.match(comment["body"])
        if not found or comment["user"]["login"] != BOT:
            continue
        phase = found[1]
        if phase in written and phase not in kept:  # the one this run rewrites
            kept.add(phase)
        elif not comment["body"][found.end() :].startswith(WITHDRAWN):
            body = (
                f"{found[0]}{WITHDRAWN} A later run replaced this report of {as_code(phase)} and wrote none in its "
                f"place: what was recommended here no longer stands.\n\nReplaced by: {run_url}\n"
            )
            repository.send("PATCH", f"issues/comments/{comment['id']}", {"body": body})


def publish(repository, issue, results, outcome, run_url):
    """Returns whether the run produced its lists."""
    said = reply.read(Path(results) / reply.NAME)
    said = said if said and said.get("schema") == reply.SCHEMA else None
    done = outcome == "success" and said and said["ok"] is True and said["phases"] and not said["unread"]
    reports = (
        {phase: part["report"] for phase, part in said["phases"].items() if part["report"]} if done else {}
    )
    withdraw(repository, issue, reports, run_url)
    marked = [REHEARSAL, ""] if said and said.get("rehearsal") else []
    if not done:
        why = stopped(said, outcome)
        body = [
            TITLE,
            "",
            *marked,
            "**Not completed.** This run produced no list.",
            "",
            *why,
            "",
            f"Run: {run_url}",
        ]
        upsert(repository, issue, MARKER, "\n".join(body) + "\n")
        return False
    title, *rest = summary(said["phases"])
    body = [title, "", *marked, *rest[1:], "", f"Run: {run_url}"]
    upsert(repository, issue, MARKER, "\n".join(body) + "\n")
    for phase, report in reports.items():
        upsert(
            repository, issue, PHASE_MARKER.format(phase), "\n".join([*marked, f"Run: {run_url}", "", report])
        )
    return True


def main(argv=None, repository=None):
    """``repository`` stands in for GitHub in a local simulation."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--issue", required=True, type=int)
    parser.add_argument("--results", required=True)
    parser.add_argument("--outcome", required=True, help="the result of the analysis job")
    parser.add_argument("--run-url", required=True)
    args = parser.parse_args(argv)
    repository = repository or Repository(os.environ["GITHUB_REPOSITORY"])
    if not publish(repository, args.issue, args.results, args.outcome, args.run_url):
        raise SystemExit("the run produced no list")


if __name__ == "__main__":
    main()
