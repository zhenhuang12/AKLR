"""The whole path of a request on an issue, on this machine. Nothing is sent anywhere.

    python3 -m discover.simulate --issue issue.md --capture <sample directory> \
        --framework-source <directory that holds sglang/ or vllm/> --tree <AKLR tree> --out <new directory> \
        [--replay <directory of recorded answers>]

The programs are the ones the workflow runs; files stand in for GitHub. The issue is read from --issue, the comments the
run would write go to out/issue/, the inputs of the workflow it would start to out/dispatch.json. The retained samples of
the runner are one: the sample of --capture, under the id of --sample-id. out/steps.md says of each step whether it ran
for real or what stood in for it.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from common.github import BOT
from discover import intake, job, publish, run

ISSUE = 1


class LocalRepository:
    """The part of the GitHub API this path uses, over files."""

    def __init__(self, directory):
        self.directory = directory
        self.comments, self.dispatched = [], []
        directory.mkdir(parents=True, exist_ok=True)

    def get(self, path):
        if path.startswith("collaborators/") and path.endswith("/permission"):
            return {"permission": "write"}
        raise ValueError(f"the simulation has no {path}")

    def list(self, path, key=None):
        if path.startswith(f"issues/{ISSUE}/comments"):
            return [dict(c) for c in self.comments]
        raise ValueError(f"the simulation has no list {path}")

    def send(self, method, path, body):
        if method == "POST" and path == f"issues/{ISSUE}/comments":
            number = len(self.comments) + 1
            self.comments.append({"id": number, "user": {"login": BOT}, "body": body["body"]})
        elif method == "PATCH" and path.startswith("issues/comments/"):
            number = int(path.rsplit("/", 1)[1])
            self.comments[number - 1]["body"] = body["body"]
        elif method == "POST" and path.endswith("/dispatches"):
            self.dispatched.append(body["inputs"])
            return None
        else:
            raise ValueError(f"the simulation does not do {method} {path}")
        (self.directory / f"comment-{number}.md").write_text(self.comments[number - 1]["body"])
        return {"id": number}


def files_of(directory):
    return sorted(p for p in directory.rglob("*") if p.is_file())


def retained(args, out):
    """The runner's samples.json over the one directory given, with its list of sums."""
    if not (args.capture / "manifest.json").is_file():
        raise SystemExit(
            "the simulation reads the workload and the load from <capture>/manifest.json: there is none"
        )
    manifest = json.loads((args.capture / "manifest.json").read_text())
    sums = out / "sample.sha256"
    sums.write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(args.capture)}\n"
            for p in files_of(args.capture)
        )
    )
    aiter = args.aiter_source or args.capture / "sources/aiter"
    entry = {
        "id": args.sample_id,
        "workload": manifest["workload"],
        "concurrency": manifest["requests_in_flight"],
        "capture": str(args.capture),
        "sha256": str(sums),
        "tree": {"path": str(args.tree.resolve())},
        "sglang": {"path": str(args.framework_source.resolve())},
        "aiter": {"path": str(aiter.resolve())},
        "phases": sorted({window["phase"] for window in manifest["windows"]}),
    }
    path = out / "samples.json"
    path.write_text(json.dumps({"samples": [entry]}, indent=1))
    return path


def steps_table(args, reached):
    model = "answers read from files, no model is asked" if args.replay else None
    rows = [
        ("Request on an issue", "-", "stand-in", "a file, read as the body of issue 1"),
        (
            "Who may ask",
            "intake.permitted",
            "program real",
            "the permission `write` is the stand-in's answer",
        ),
        ("Fields of the request", "intake.read_request", "real", ""),
        ("Start of the analysis workflow", "intake.intake", "program real", "its inputs go to dispatch.json"),
        (
            "Sample",
            "job.check_sample",
            "real check",
            "a directory given on the command line; nothing is sampled on a GPU",
        ),
        ("Evidence pack and completeness gate", "evidence/pack.py", "real", ""),
        ("Analysis", "run.py", "stand-in" if model else "real models", model or ""),
        ("Check of the answers", "campaign/check", "real", ""),
        ("Independent review", "run.py", "stand-in" if model else "real models", model or ""),
        ("Ranking", "campaign/rank", "real", ""),
        (
            "What may leave the runner",
            "reply.py",
            "real",
            "results/reply.json, all the reply is written from",
        ),
        ("Reply on the issue", "publish.py", "program real", "the comments go to issue/, nothing is posted"),
    ]
    out = ["# What ran in this simulation", "", f"Reached: {reached}", ""]
    out += ["| Step | Program | Ran | Stand-in |", "|---|---|---|---|"]
    out += [f"| {' | '.join(row)} |" for row in rows]
    return "\n".join(out) + "\n"


def arguments(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--issue", required=True, type=Path, help="the body of the issue")
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--framework-source", required=True, type=Path)
    parser.add_argument("--tree", required=True, type=Path, help="the AKLR tree you trust")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--aiter-source", type=Path, help="default: <capture>/sources/aiter")
    parser.add_argument("--sample-id", default="demo", help="the id the request names")
    parser.add_argument("--user", default="requester", help="the login that asked")
    parser.add_argument("--replay", type=Path, help="recorded answers to read instead of asking a model")
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    args.capture, out = args.capture.resolve(), args.out.resolve()
    run.claim(out)
    repository = LocalRepository(out / "issue")

    event = {
        "action": "opened",
        "sender": {"login": args.user},
        "issue": {"number": ISSUE, "body": args.issue.read_text(), "user": {"login": args.user}},
    }
    (out / "event.json").write_text(json.dumps(event, indent=1))
    os.environ.update(
        GITHUB_EVENT_PATH=str(out / "event.json"), GITHUB_REPOSITORY="local/simulation", GITHUB_RUN_ID="1"
    )
    intake.main([], repository)
    (out / "dispatch.json").write_text(json.dumps(repository.dispatched, indent=1))
    if not repository.dispatched:
        (out / "steps.md").write_text(steps_table(args, "the request was not taken up; see issue/"))
        print(f"not taken up: {out / 'issue'}", flush=True)
        return 1

    # What the workflow's own step does with the inputs it was started with.
    plan = out / "plan.json"
    plan.write_text(json.dumps({"targets": json.loads(repository.dispatched[0]["targets"])}))
    results = out / "results"
    argv = ["--plan", str(plan), "--samples", str(retained(args, out)), "--out", str(results)]
    argv += ["--replay", str(args.replay.resolve())] if args.replay else []
    argv += ["--manual", "operator: ran a local simulation"]
    failed = job.main(argv)
    reply = ["--issue", str(ISSUE), "--results", str(results), "--run-url", "(local simulation)"]
    try:
        publish.main([*reply, "--outcome", "failure" if failed else "success"], repository)
    except SystemExit as error:
        print(error, flush=True)
        failed = 1
    (out / "steps.md").write_text(steps_table(args, "no list, see issue/" if failed else "the reply"))
    print(f"reply: {out / 'issue'}\nsteps: {out / 'steps.md'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
