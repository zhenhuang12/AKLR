"""The path of ``sample: new`` from a request on an issue to the reply, without a GPU and without a model. The recipe,
the keeping of the sample, the evidence pack, the checker, the ranking and the reply run for real; the preflight, the
machine, the sampling and admission are stand-ins (discover/standins, fake_machine.py), and the answers are stand-ins
written from the pack. Nothing is sent anywhere.

    python3 -m discover.demo.new --out <new directory> [--fail <step>]

out/issue/ holds the replies, out/steps.md says of each step whether it ran for real, out/results/ the records and
out/kept/ the samples that were kept. --fail makes one step go wrong, to see what the reply then says.
"""

import argparse
import json
import os
import sys
from pathlib import Path

from discover import fake_machine, intake, job, publish, run, simulate
from discover.demo import __main__ as demo
from discover.demo import answers

WORKLOAD, CONCURRENCY = "glm52-fp8/mi355x/sglang/8k1k", 48  # what the synthetic sample stands in for
REQUEST = f"/aklr-discover\n\nworkload: {WORKLOAD}\nconcurrency: {CONCURRENCY}\nsample: new\n"
# What can be made to go wrong: the mode of the stand-in machine where it is the machine that does.
FAILURES = {
    "preflight": "ok",
    "no-start": "no-start",
    "never-ready": "never-ready",
    "timeout": "hangs",
    "job": "fails",
    "stop": "stop-fails",
    "unverified": "not-verified",
    "admission": "ok",
    "analysis": "ok",
}


def settings(out, tree, fail):
    """The configuration of the stand-in runner."""
    stand_in = ["{python}", "-B", "-m"]
    preflight = [*stand_in, "discover.standins.preflight", "{preflight_request}", "{preflight}"]
    capture = [*stand_in, "discover.standins.capture", "{plan}", "{out}", "--tree", "{tree}"]
    admission = [*stand_in, "discover.standins.admission", "{plan}", "{out}", "{admission}"]
    if fail == "preflight":
        preflight += ["--block", "plugin"]
    if fail == "admission":
        admission += ["--fail", "disturbance_gate"]
    limits = {"total": 1800, "preflight": 300, "start": 5, "capture": 600, "admission": 300}
    if fail in ("timeout", "stop"):
        limits["capture"] = 5
    return {
        "rehearsal": True,
        "tree": str(tree),
        "uncommitted_tree": True,  # on whatever checkout this is
        "keep": str(out / "kept"),
        "provider": "fake",
        "provider_settings": {"state": str(out / "machine"), "mode": FAILURES.get(fail, "ok")},
        "programs": {"preflight": preflight, "capture": capture, "admission": admission},
        "limits_s": limits,
        "poll_s": 0.2,
    }


def steps_table(out, fail, reached):
    try:
        record = json.loads((out / "results/new/machine.json").read_text())
    except (OSError, ValueError):
        record = None
    if record is None:
        machine = "none was asked for"
    elif record.get("handle") is None:
        made = "none was made" if record.get("state") == "not made" else "whether one was made is not known"
        machine = f"asked for, {made}"
    else:
        gone = "checked to be gone" if record.get("gone_verified") else "deletion NOT verified"
        machine = f"a process group on this host, {gone}"
    rows = [
        (
            "1 Request",
            "intake.py",
            "program real",
            "a file read as the body of issue 1; the permission is given",
        ),
        ("2 Plan", "new_sample.py", "real", "from the recipe in the tree"),
        ("3 Dependency preflight", "standins/preflight.py", "stand-in", "no image or server is looked at"),
        ("4 Machine", "provider.py", "stand-in", f"fake_machine.py: {machine}"),
        ("5 Sampling", "standins/capture.py", "stand-in", "the evidence builder's synthetic sample"),
        ("6 Admission", "standins/admission.py", "stand-in", "no throughput or lost kernel is measured"),
        ("7 Keeping", "registry.py", "real", "sealed below kept/ and listed in samples.json"),
        (
            "8 Evidence pack, check, ranking",
            "job.py",
            "real",
            "answers written from the pack stand in for models",
        ),
        ("9 Reply", "publish.py", "program real", "the comments go to issue/, nothing is posted"),
    ]
    head = ["# What ran in this rehearsal", "", f"Made to fail: {fail or 'nothing'}. Reached: {reached}", ""]
    table = ["| Step | Program | Ran | Stand-in |", "|---|---|---|---|"]
    return "\n".join(head + table + [f"| {' | '.join(row)} |" for row in rows]) + "\n"


def end_stand_in(out):
    """End a stand-in machine the run could not stop: a rehearsal leaves nothing running."""
    try:
        handle = json.loads((out / "results/new/machine.json").read_text())["handle"]
    except (OSError, ValueError, KeyError):
        return
    if handle:
        fake_machine.Provider(out / "machine").stop(handle)


def request(out, tree, body=REQUEST, config=None, fail=None):
    """One request on the issue of ``out``, to its reply. ``out`` holds the runner's samples between requests."""
    out.mkdir(parents=True, exist_ok=True)
    listed = out / "samples.json"
    if not listed.exists():
        listed.write_text(json.dumps({"samples": []}))
    (out / "config.json").write_text(json.dumps(config or settings(out, tree, fail), indent=1))
    repository = simulate.LocalRepository(out / "issue")
    event = {
        "action": "opened",
        "sender": {"login": "operator"},
        "issue": {"number": simulate.ISSUE, "body": body, "user": {"login": "operator"}},
    }
    (out / "event.json").write_text(json.dumps(event, indent=1))
    os.environ.update(
        GITHUB_EVENT_PATH=str(out / "event.json"),
        GITHUB_REPOSITORY="local/simulation",
        GITHUB_RUN_ID="1",
        DISCOVER_NEW_SAMPLES="true",
    )
    intake.main([], repository)
    if not repository.dispatched:
        print(f"not taken up: {out / 'issue'}", flush=True)
        return 1
    plan = out / "plan.json"
    plan.write_text(json.dumps({"targets": json.loads(repository.dispatched[0]["targets"])}))
    results = out / "results"
    argv = ["--plan", str(plan), "--samples", str(listed), "--out", str(results)]
    argv += ["--new-samples", str(out / "config.json"), "--manual", "operator: ran a local rehearsal"]
    argv += ["--replay", str(out / "answers")]
    failed = job.main(argv)
    reply = ["--issue", str(simulate.ISSUE), "--results", str(results), "--run-url", "(local rehearsal)"]
    try:
        publish.main([*reply, "--outcome", "failure" if failed else "success"], repository)
    except SystemExit as error:
        print(error, flush=True)
        failed = 1
    return 1 if failed else 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--tree", type=Path, default=demo.REPOSITORY, help="an AKLR checkout (default: this one)"
    )
    parser.add_argument("--fail", choices=FAILURES, help="make this step go wrong")
    args = parser.parse_args(argv)
    if lacking := demo.missing():
        raise SystemExit(
            f"the rehearsal cannot run here, missing: {', '.join(lacking)}. See discover/README.md."
        )
    out, tree = args.out.resolve(), args.tree.resolve()
    run.claim(out)
    real = job.pack_sample

    def pack_and_answer(entry, where):
        real(entry, where)
        answers.write(where, tree, out / "answers")
        if args.fail == "analysis":
            next((out / "answers").glob("*/logs/analysis/g1.answer")).unlink()

    job.pack_sample = pack_and_answer
    try:
        failed = request(out, tree, fail=args.fail)
    finally:
        job.pack_sample = real
        end_stand_in(out)
    (out / "steps.md").write_text(
        steps_table(out, args.fail, "no list, see issue/" if failed else "the reply")
    )
    print(f"reply: {out / 'issue'}\nsteps: {out / 'steps.md'}", flush=True)
    return failed


if __name__ == "__main__":
    sys.exit(main())
