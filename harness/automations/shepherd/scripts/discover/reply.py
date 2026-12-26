"""What a run may say outside its runner: one file, reply.json, made from the run's records. The workflow uploads this
file and nothing else, and publish.py reads nothing else.

Only what the reply shows is taken over, and every text of it is scrubbed: a path below the sample, a tree or the results
becomes a name relative to it; other absolute paths, addresses, host names, the names of trace files and what looks like
a key are removed. The text of an error is not passed on: each stop brings the sentence written for it (job.py).
"""

import json
import os
import re
import socket
from pathlib import Path

NAME = "reply.json"
SCHEMA = "aklr-discover-reply/1"
RANKED_SCHEMA = "aklr-ranked/2"
LISTED = ("reuse", "kernel", "check")
# What the reply says a run is of. Anything else that a ranking was told stays on the runner.
ABOUT = (
    "note",
    "load",
    "model",
    "AITER",
    "phase",
    "versions",
    "AKLR tree checked against",
    "traces",
    "program commit",
    "run",
    "nature",
    "manual actions",
    "what people did",
    "analysis model and use",
    "sample",
    "sample source",
    "not covered",
    "resumed",
)
# An environment variable whose name says its value is not for others.
NOT_FOR_OTHERS = re.compile(r"KEY|TOKEN|SECRET|PASSW|AUTH|BASE_URL|SOCKET")
# Before a "/" that begins an absolute path there is no name it would belong to.
START = r"(?<![\w.\]>/<-])"
HOST, HOST_END = r"(?<![\w.])(?!self\.)", r"(?![\w(\[]|\.\w)"
PATTERNS = tuple(
    (re.compile(pattern), instead)
    for pattern, instead in (
        (r"\b[A-Za-z][A-Za-z0-9+.-]*://[^\s)\]}>`'\"|]*", "[url]"),
        # a trace file's name may say which machine wrote it
        (r"[\w.-]+\.trace\.json(?:\.gz)?", "trace"),
        (
            r"\b(?:sk-[\w-]{8,}|gh[pousr]_\w{8,}|github_pat_\w{8,}|hf_[A-Za-z0-9]{8,}|AKIA[0-9A-Z]{12,})",
            "[secret]",
        ),
        (r"\b(?:xox[abprs]-[\w-]{8,}|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{5,})", "[secret]"),
        (r"(?i)\bbearer\s+[\w.~+/=-]{8,}", "[secret]"),
        (
            r"(?i)\b([\w-]*(?:api[_-]?key|(?<![a-z])token|secret|password|passwd))(\s*[=:]\s*)[\"']?"
            r"(?=[^\s\"',;]*[A-Za-z])[^\s\"',;\[\]]{8,}",
            r"\1\2[secret]",
        ),
        (r"\b[\w.+-]+@(?:[\w-]+\.)+[A-Za-z]{2,}\b", "[email]"),
        (r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])", "[host]"),
        # host names, told from attributes (self.ffn.net.weight): lower case, no "_", and nothing follows the ending
        (HOST + r"(?:[a-z0-9-]+\.)+(?:internal|corp|lan|localdomain)" + HOST_END, "[host]"),
        (HOST + r"(?:[a-z0-9-]+\.){2,}(?:com|net|org|io|local)" + HOST_END, "[host]"),
        (START + r"/(?:[\w.@+~%=:-]+/)+[\w.@+~%=-]*", "[path]"),
        (
            START
            + r"/(?:root|home|tmp|var|workspace|shared\w*|data|opt|mnt|srv|usr|etc|nfs|scratch)(?![\w-])",
            "[path]",
        ),
        (r"(?<![\w.])~/[\w./-]+", "[path]"),
    )
)


class Scrub:
    """``places``: ``[(path, what it is)]`` of this run."""

    def __init__(self, places=(), environ=None):
        hidden = {}
        for name, value in (os.environ if environ is None else environ).items():
            if NOT_FOR_OTHERS.search(name) and len(value) >= 8:
                hidden[value] = "[secret]"
                if host := re.match(r"\w+://([^/:]+)", value):
                    hidden[host[1]] = "[host]"
        for path, what in places:
            for spelled in {str(path), os.path.realpath(path)}:
                if len(spelled := spelled.rstrip("/")) > 1:
                    hidden[spelled] = f"[{what}]"
        if len(machine := socket.gethostname()) >= 4 and machine != "localhost":
            hidden[machine] = "[runner]"
        self.known = sorted(hidden.items(), key=lambda pair: -len(pair[0]))

    def __call__(self, text):
        text = str(text if text is not None else "")
        for found, instead in self.known:
            text = text.replace(found, instead)
        for pattern, instead in PATTERNS:
            text = pattern.sub(instead, text)
        return text


def read(path):
    try:
        said = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return said if isinstance(said, dict) else None


def number(value):
    return value if isinstance(value, int | float) else None


def row(question, scrub):
    """What the status comment's tables show of one question."""
    return {
        "id": scrub(question.get("id")),
        "priority": scrub(question.get("priority")),
        "call_site": {"function": scrub((question.get("call_site") or {}).get("function"))},
        "contract": question.get("contract") and scrub(question["contract"]),
        "gain_bound_of_step": number(question.get("gain_bound_of_step")),
        "gain_bound_of_request": number(question.get("gain_bound_of_request")),
        "marks": [scrub(mark) for mark in question.get("marks") or [] if isinstance(mark, str)],
    }


def phase_of(directory, scrub):
    """One phase's part of the reply, or None where its ranked list cannot be read."""
    ranked = read(directory / "ranked.json")
    if not ranked or ranked.get("schema") != RANKED_SCHEMA:
        return None
    report = directory / "report.md"
    return {
        "about": {k: scrub(v) for k, v in (ranked.get("about") or {}).items() if k in ABOUT},
        "lists": {name: [row(q, scrub) for q in ranked[name]] for name in LISTED},
        "hold": len(ranked["hold"]),
        "low": len(ranked["low"]),
        "report": scrub(report.read_text()) if report.is_file() else None,
    }


def build(results, places=(), environ=None):
    """reply.json of the run whose records are under ``results``."""
    results = Path(results)
    job = read(results / "job.json") or {}
    stages = (read(results / "run/run_record.json") or {}).get("stages") or {}
    staged = [(s["stage"], "inputs") for s in stages.values() if isinstance(s, dict) and s.get("stage")]
    scrub = Scrub([*places, (results, "results"), *staged], environ)
    problems = (read(results / "pack/check.json") or {}).get("problems") or []
    said = {
        "schema": SCHEMA,
        "ok": job.get("ok") is True,
        "stage": scrub(job.get("stage")),
        "why": scrub(job.get("public")),
        "problems": [{k: scrub(p.get(k)) for k in ("id", "what", "how")} for p in problems],
        "phases": {},
        "unread": [],
        "rehearsal": job.get("rehearsal") is True,
    }
    for directory in sorted(results.glob("run/*/rank")):
        phase = directory.parent.name
        if part := phase_of(directory, scrub):
            said["phases"][phase] = part
        else:
            said["unread"].append(phase)
    # A phase of the pack that left no list is as unread as one whose list is broken.
    packed = {index.parents[1].name for index in results.glob("pack/*/evidence/index.json")}
    if said["ok"] and (unread := sorted({*said["unread"], *packed - said["phases"].keys()})):
        why = scrub(f"No ranked list could be read for: {', '.join(unread)}.")
        said |= {"ok": False, "stage": "rank", "why": why, "unread": unread}
    if not said["ok"]:
        # The reply posts nothing that such a run had ranked, so the file that leaves the runner holds none either.
        said["phases"] = {}
    return said


def write(results, places=()):
    (Path(results) / NAME).write_text(json.dumps(build(results, places), ensure_ascii=False, indent=1))
