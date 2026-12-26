"""The analysis job on a runner: take a retained sample, build the evidence pack behind the completeness gate, then run
the agents, the checker, the review and the ranking.

    python3 -m discover.job --plan plan.json --samples samples.json --out out

plan.json is {"targets": [{"workload": ..., "concurrency": ..., "sample": <id>}]}, as a request was taken in.
samples.json is kept on the runner by whoever runs it, never taken from a request:

    {"samples": [{"id": "...", "workload": "<model>/<target>/<framework>/<workload>", "concurrency": 48,
                  "capture": "<sample directory>", "sha256": "<list of sums of its files>",
                  "tree": {"path": "<AKLR tree the sample was served with>"},
                  "sglang": {"path": "..."}, "aiter": {"path": "..."}}]}

(``vllm`` in place of ``sglang`` for a vLLM sample; optionally ``phases``, ``aiter_stack``, ``compared`` and
``kind``.) The tree is read and its Python is imported, so it has to be one the runner's owner trusts: a request
names a sample, never a path.

Writes out/job.json: the stage it reached, whether it is done, and why not. The pack and the run's own records are
beside it, and they stay on the runner: out/reply.json is what the reply is written from (reply.py).
"""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

from discover import endpoint, intake, new_sample, registry, reply, run

HERE = Path(__file__).resolve().parent
PACK = HERE / "evidence/pack.py"
CAMPAIGN = HERE / "campaign"
# What packing and checking a sample import, AKLR's contracts among it.
MODULES = ("torch", "pydantic", "yaml")


class Failed(Exception):
    """Where a job stops. ``why`` stays on the runner; ``public`` is the sentence the reply may say, written for that:
    without one the reply says only where the reason is."""

    def __init__(self, stage, why, public=None):
        super().__init__(f"{stage}: {why}")
        self.stage, self.why = stage, why
        self.public = public or "The reason is in the job's log on the runner."


def said_as_is(stage, why):
    """A stop whose reason names nothing of the runner."""
    return Failed(stage, why, why)


def check_parts():
    """The evidence builder, the checker and the ranking are directories of their own: say which is missing."""
    needed = (PACK, CAMPAIGN / "agent/TASK.md", CAMPAIGN / "check/check.py", CAMPAIGN / "rank/rank.py")
    if missing := [str(p.relative_to(HERE)) for p in needed if not p.is_file()]:
        raise said_as_is("setup", f"not in this repository: {', '.join(missing)}")


def check_sample(entry):
    """Every file of the retained sample is the one its list of sums names, and the list names the files there. A sample
    taken here is also held to what was sealed beside its files: the step times and admission's record."""
    if "capture_sums_sha256" in entry:
        if "stand_in" not in entry:
            said = "the sample was kept by an earlier version of this program: it has to be taken again"
            raise said_as_is("sample", said)
        try:
            registry.verify(entry)
        except registry.Refused as error:
            raise said_as_is("sample", str(error)) from error
        if lacks := registry.shortfall(entry):
            said = f"the sample does not meet what admission has to hold now: {', '.join(lacks)}"
            raise said_as_is("sample", said)
    capture = Path(entry["capture"])
    sums = Path(entry["sha256"])
    if not (capture.is_dir() and sums.is_file()):
        raise said_as_is("sample", f"the runner does not have the sample {entry['id']}")
    try:
        run.confined(capture)
    except SystemExit as error:
        raise Failed("sample", str(error), "the sample holds a link that leads outside it") from error
    named = {}
    for line in sums.read_text().splitlines():
        digest, _, name = line.partition("  ")
        named[name.removeprefix("./")] = digest
    if not named:
        raise said_as_is("sample", "the sample's list of sums is empty")
    for name, digest in named.items():
        path = capture / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            said = "a file of the sample differs from its list of sums"
            raise Failed("sample", f"{said}: {name}", said)
    present = {str(p.relative_to(capture)) for p in capture.rglob("*") if p.is_file()} - {sums.name}
    if extra := sorted(present - set(named)):
        said = "the sample holds files its list does not name"
        raise Failed("sample", f"{said}: {', '.join(extra[:3])}", said)


def pack_sample(entry, out):
    """Run the completeness gate and build the pack; a refusal leaves only its check.json."""
    framework = entry.get("sglang") or entry.get("vllm")
    command = [sys.executable, "-B", str(PACK), entry["capture"], entry["tree"]["path"], framework["path"]]
    command += [entry["aiter"]["path"], str(out), "--campaign", str(CAMPAIGN)]
    # Only the phases the entry says were kept: the gate refuses a listed trace that is not there.
    for phase in entry.get("phases") or []:
        command += ["--phase", phase]
    if entry.get("aiter_stack") == "image":
        command += ["--aiter-stack", "image"]
    if "regression" in entry.get("kind", ""):  # a sample kept for that is not held to the admission line
        command.append("--regression")
    # one input, one pack: a resumed run depends on it
    env = run.quiet_environment() | {"PYTHONHASHSEED": "0"}
    done = subprocess.run(command, capture_output=True, text=True, timeout=3600, env=env)
    print(done.stdout[-4000:] + done.stderr[-4000:], flush=True)
    if done.returncode == 3:
        raise said_as_is("completeness gate", "the sample did not pass the completeness gate")
    if done.returncode:
        said = f"the evidence program failed (rc {done.returncode})"
        raise Failed("evidence", f"{said}: {done.stderr[-400:]}", f"{said}; its output is in the job's log")


def analyse(about, entry, out, args):
    """run.py over the pack; raises what it recorded where it stopped."""
    if missing := [p for p in ("prefill", "decode") if entry.get("phases") and p not in entry["phases"]]:
        about["not covered"] = f"{', '.join(missing)}: this run did not read it"
    (out / "about.json").write_text(json.dumps(about, ensure_ascii=False))
    argv = ["--pack", str(out / "pack"), "--out", str(out / "run"), "--tree", entry["tree"]["path"]]
    framework = entry.get("sglang") or entry.get("vllm")
    argv += ["--capture", entry["capture"], "--framework-source", framework["path"]]
    argv += ["--aiter-source", entry["aiter"]["path"]]
    argv += ["--rank", str(CAMPAIGN / "rank/rank.py"), "--overview", str(CAMPAIGN / "rank/overview.py")]
    argv += ["--about", str(out / "about.json"), "--run-id", os.environ.get("GITHUB_RUN_ID", "local")]
    argv += ["--nature", args.nature]
    argv += ["--compared", entry["compared"]] if entry.get("compared") else []
    argv += ["--replay", str(args.replay)] if args.replay else []
    argv += [word for one in args.manual for word in ("--manual", one)]
    if run.main(argv):
        record = json.loads((out / "run/run_record.json").read_text())
        raise Failed("analysis", record.get("outcome"), record.get("stopped"))


def check_model(replay):
    """Say which variables to set where the run has no model to ask."""
    url, key, _ = endpoint.credentials(os.environ)
    if not (replay or os.environ.get("DISCOVER_MODEL_SOCKET") or (url and key)):
        raise said_as_is(
            "model access",
            "no model: set ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY (or MODEL_BASE_URL and MODEL_API_KEY), "
            "or DISCOVER_MODEL_SOCKET",
        )


def places_of(entry):
    """``[(path, what it is)]`` of a sample: the reply names what lies below them by that."""
    framework = "sglang" if entry.get("sglang") else "vllm"
    found = [(entry.get("capture"), "sample"), (entry.get("sha256"), "sample's sums")]
    found += [((entry.get(k) or {}).get("path"), k) for k in ("tree", framework, "aiter")]
    found += [(entry.get("compared"), "compared")]
    return [(path, what) for path, what in found if path]


def missing_modules():
    return [name for name in MODULES if not importlib.util.find_spec(name)]


def taken(target, out, args):
    """``(entry, how it was had)`` of the new sample a request asks for."""
    # a sample that could not be analysed here is not worth a machine
    if lacking := missing_modules():
        said = (
            f"The analysis cannot run on this runner, so no sample was taken: it lacks {', '.join(lacking)}."
        )
        raise said_as_is("setup", said)
    try:
        return new_sample.take(target, args.new_samples, out, args.samples)
    except new_sample.Stop as stop:
        raise Failed(stop.stage, stop.why, stop.public) from stop


def job(plan, samples, out, args, places, marks=None):
    """``places`` is filled with those of the sample once it is known, ``marks`` with what every record of the run has to
    carry, however it ends."""
    marks = {} if marks is None else marks
    check_parts()
    check_model(args.replay)
    target = plan["targets"][0]
    sample = target.get("sample")
    # the runner's own configuration, not the request, says that new samples are taken here
    enabled = args.new_samples is not None
    if why := intake.sample_fault(samples, target["workload"], target["concurrency"], sample, enabled):
        # which samples the runner keeps is not for the issue
        unknown = f"There is no sample `{sample}` of this workload on the runner."
        raise Failed("sample", why, why if why in intake.SAID_AS_IS else unknown)
    about = {}
    rehearsing = enabled and new_sample.rehearses(args.new_samples)
    if sample == intake.NEW:
        if rehearsing:
            marks["rehearsal"] = True
        entry, about["sample source"] = taken(target, out, args)
    else:
        entry, _ = intake.choose(samples, target["workload"], target["concurrency"], sample)
        if entry.get("stand_in"):
            marks["rehearsal"] = True
            if not rehearsing:
                said = "the sample was made by stand-ins in a rehearsal, and this runner is not marked as one"
                raise said_as_is("sample", said)
    places += places_of(entry)
    check_sample(entry)
    if target.get("aiter_stack"):
        entry = entry | {"aiter_stack": target["aiter_stack"]}
    pack_sample(entry, out / "pack")
    about |= {"load": f"{target['workload']}, concurrency {target['concurrency']}", "sample": entry["id"]}
    analyse(about, entry, out, args)
    return entry


def arguments(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--samples", required=True, type=Path, help="the retained samples of this runner")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--new-samples",
        type=Path,
        help="the runner's configuration for taking new samples (new_sample.py); without it such a request is turned away",
    )
    parser.add_argument("--replay", type=Path, help="recorded answers to read instead of asking a model")
    parser.add_argument("--nature", default="assisted", choices=run.NATURES)
    parser.add_argument(
        "--manual", action="append", default=[], help="one thing a person did to this run, as who: what"
    )
    return parser.parse_args(argv)


def concluded(out, steps, then=None, marks=None):
    """Run ``steps()``, which returns what else to record, and write out/job.json on where it got; ``then()`` follows,
    however it ended. The exit code. ``out`` has to be new or empty: what an earlier run left there is never written
    over."""
    run.claim(out)
    said = {"stage": "setup", "ok": False, "why": ""}
    try:
        said = {"stage": "done", "ok": True, "why": "", **steps()}
    except Failed as error:
        said = {"stage": error.stage, "ok": False, "why": str(error.why), "public": error.public}
    except BaseException as error:
        public = f"The job stopped on an unexpected error ({type(error).__name__}); its log has it."
        said = {
            "stage": "job",
            "ok": False,
            "why": f"{type(error).__name__}: {error}"[:600],
            "public": public,
        }
        raise
    finally:
        said |= marks or {}
        (out / "job.json").write_text(json.dumps(said, ensure_ascii=False, indent=1))
        if then:
            then()
    print(json.dumps(said, ensure_ascii=False), flush=True)
    return 0 if said["ok"] else 1


def main(argv=None):
    args = arguments(argv)
    out = args.out.resolve()
    # the places of this run, which reply.json names by what they are
    places = [
        (HERE.parents[4], "program"),
        (args.samples.resolve(), "list of samples"),
        (Path.home(), "home"),
    ]

    def steps():
        plan = json.loads(args.plan.read_text())
        samples = json.loads(args.samples.read_text())["samples"]
        return {"sample": job(plan, samples, out, args, places, marks)["id"]}

    marks = {}
    return concluded(out, steps, lambda: reply.write(out, places), marks)


if __name__ == "__main__":
    sys.exit(main())
