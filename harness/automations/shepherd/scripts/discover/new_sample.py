"""Take a new sample for a request (``sample: new``): plan it, check what the server would depend on, get a machine,
sample, hold the sample to admission and keep it. Each step writes a file below out/new/ that the next one reads:

    request.json  plan.json  preflight_request.json  preflight.json  machine.json  capture/  admission.json

A step that does not pass ends the run: no later step starts, and nothing partial is analysed. A program passes only
where it ends with 0 and its document holds everything verdicts.py lists. discover.job calls take() and analyses the
sample it returns. The runner's owner describes the runner in a file, never a request:

    {"tree": "<the AKLR checkout the server is built from>", "keep": "<directory of the kept samples>",
     "provider": "<fake, or a Python file (provider.py)>", "provider_settings": {},
     "programs": {"preflight": [...], "capture": [...], "admission": [...]},
     "limits_s": {"total": 14400, "preflight": 900, "start": 1800, "capture": 10800, "admission": 900}}

In a program's arguments {python}, {tree}, {plan}, {preflight_request}, {preflight}, {out} and {admission} stand for the
interpreter, the checkout and the files of this run. ``capture`` runs on the machine and writes {out}/capture/;
``admission`` writes {admission} and {out}/step_time.json. "preflight_request" may add to the preflight's request what
only the runner knows: inventory, sources, jit, hub, accepted_licenses. The dependency check of the tree is run with

    ["{python}", "-B", "{tree}/benchmarks/workload/preflight.py", "check", "--request", "{preflight_request}",
     "--out", "{preflight}"]

    python3 -m discover.new_sample reap --config config.json --machine out/new/machine.json

gives back the machine of a run that was killed before it could.
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from discover import provider, registry, run, verdicts

LIMITS = {"total": 14400, "preflight": 900, "start": 1800, "capture": 10800, "admission": 900}
PROGRAMS = ("preflight", "capture", "admission")
# What the runner may add to the preflight's request: where things are on it, and the licenses its owner accepted.
OF_THE_RUNNER = ("inventory", "sources", "jit", "hub", "accepted_licenses")
RESOLVE = """
import json, sys
from e2e_perf import model_config
from workload import definition
said = definition.resolve(sys.argv[1], [int(sys.argv[2])])
said["recipe_file"] = str(model_config.recipe_path(said))
said["switches"] = definition.switches(said["framework"]["id"], "enabled")
print(json.dumps(said, default=str))
"""
# What a step that does not pass comes to, and what its program is called.
STOPPED = {
    "preflight": ("The dependency preflight did not pass, so no machine was asked for", "not verified"),
    "admission": ("The sample did not pass admission, so it is not kept", "not passed"),
}
NOT_ENDED = {
    "preflight": ("The dependency preflight", "so no machine was asked for"),
    "admission": ("Admission", "so the sample is not kept"),
}


class Stop(Exception):
    """Where taking a sample ends. ``public`` may be said outside the runner; ``why`` stays there."""

    def __init__(self, stage, public, why=""):
        super().__init__(f"{stage}: {why or public}")
        self.stage, self.public, self.why = f"new sample: {stage}", public, why or public


def write(path, said):
    Path(path).write_text(json.dumps(said, indent=1))


def settings_of(path):
    def words(command):
        return isinstance(command, list) and command and all(isinstance(word, str) for word in command)

    try:
        said = json.loads(Path(path).read_text())
        said["tree"] = str(Path(said["tree"]).resolve())
        said["keep"] = str(Path(said["keep"]).resolve())
        said["limits_s"] = LIMITS | said.get("limits_s", {})
        said.setdefault("preflight_request", {})
        missing = [name for name in PROGRAMS if not words(said["programs"].get(name))]
        wrong = [
            f"limits_s.{name}"
            for name, seconds in said["limits_s"].items()
            if type(seconds) not in (int, float) or not seconds > 0
        ]
        wrong += [
            f"preflight_request.{name}" for name in said["preflight_request"] if name not in OF_THE_RUNNER
        ]
        wrong += [] if isinstance(said["provider"], str) else ["provider"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as error:
        raise Stop(
            "setup", "The runner's configuration for new samples cannot be read.", str(error)
        ) from error
    if missing:
        raise Stop("setup", f"The runner's configuration names no program for: {', '.join(missing)}.")
    if wrong:
        public = "The runner's configuration for new samples is wrong."
        raise Stop("setup", public, f"wrong in the configuration: {', '.join(wrong)}")
    return said


def version_of(image):
    """The framework's version as the tag of the pinned image states it; the preflight holds it against what it records
    of the image."""
    matched = re.match(r"v?(\d+(?:\.\d+)+(?:\.post\d+)?)", image.split("@")[0].rsplit(":", 1)[-1])
    return matched[1] if matched else ""


def git(tree, *argv):
    return subprocess.run(["git", "-C", tree, *argv], capture_output=True, text=True, timeout=300)


def plan_of(request, settings):
    """What is to be run, from the recipe in the tree: nothing of it comes from the request but which workload."""
    tree = settings["tree"]
    commit, changes = git(tree, "rev-parse", "HEAD"), git(tree, "status", "--porcelain")
    if commit.returncode or changes.returncode:
        raise Stop("plan", "The runner's AKLR checkout cannot be read.", commit.stderr + changes.stderr)
    if changes.stdout.strip() and not settings.get("uncommitted_tree"):
        raise Stop(
            "plan", "The runner's AKLR checkout has uncommitted changes: its commit would not name it."
        )
    command = [sys.executable, "-B", "-c", RESOLVE, request["workload"], str(request["concurrency"])]
    env = run.quiet_environment() | {"PYTHONPATH": str(Path(tree, "benchmarks"))}
    done = subprocess.run(command, capture_output=True, text=True, timeout=300, env=env, cwd=tree)
    if done.returncode:
        raise Stop("plan", "The tree defines no such workload at this concurrency.", done.stderr[-600:])
    said = json.loads(done.stdout.strip().splitlines()[-1])
    source, stated = said["recipe"].get("aiter", "image"), request["aiter_stack"]
    if stated not in (None, source):
        public = f"The recipe of this workload serves on the {source} AITER, not the {stated} one the request names."
        raise Stop("plan", public)
    return {
        "schema": "discover-new-sample-plan/1",
        "request": request["request"],
        "workload": request["workload"],
        "concurrency": request["concurrency"],
        "commit": commit.stdout.strip(),
        "image": said["image"]["run"],
        "framework": {"name": said["framework"]["id"], "version": version_of(said["image"]["run"])},
        "recipe_file": str(Path(said["recipe_file"]).relative_to(tree)),
        "recipe_sha256": said["recipe_sha256"],
        "aiter_stack": source,
        "switches": said["switches"],
        "gpus": said["recipe"]["gpus"],
        "weights": said["weights"],
        "limits_s": settings["limits_s"],
    }


def run_program(settings, name, values, log, seconds):
    """Run the program the runner names for ``name``, in a process group of its own that ends with it. ``(exit code, "",
    "")``, or ``(None, what became of it, more for the log)`` where it has none."""
    command = settings["programs"][name]
    for key, value in values.items():
        command = [word.replace(f"{{{key}}}", str(value)) for word in command]
    with Path(log).open("ab") as held:
        try:
            process = subprocess.Popen(
                command, stdout=held, stderr=held, env=run.quiet_environment(), start_new_session=True
            )
        except (OSError, ValueError) as error:
            return None, "could not be started", str(error)
        try:
            return process.wait(timeout=max(1.0, seconds)), "", ""
        except subprocess.TimeoutExpired:
            return None, "passed its time limit", ""
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)  # the group started here, and no other
                process.wait(timeout=30)


def hold_to(stage, ran, fault, after=""):
    """Stop unless the program of ``stage`` ended with 0 and its document passes. ``ran`` is what run_program said,
    ``fault`` what verdicts.py said of the document, ``after`` what else to say outside the runner."""
    code, ended, more = ran
    if code == 0 and not fault:
        return
    named, detail = fault or ([], "")
    if ended:
        program, so = NOT_ENDED[stage]
        public = f"{program} {ended}, {so}."
    else:
        sentence, label = STOPPED[stage]
        public = f"{sentence}; {label}: {', '.join(named)}." if named else f"{sentence}."
    why = [f"stopped at the {stage}", f"exit code {code}", f"not met: {', '.join(named) or 'nothing listed'}"]
    why += [detail, ended, more]
    raise Stop(stage, f"{public} {after}".strip(), "; ".join(part for part in why if part))


def clear(path):
    """Nothing left of an earlier step where a program is to write its document."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def sample_on_a_machine(settings, plan, work, deadline):
    """Step 4 and 5. Returns the sentence on what became of the machine."""
    try:
        machines = provider.load(settings["provider"], settings.get("provider_settings", {}))
    except Exception as error:
        raise Stop("machine", "The runner's provider of machines cannot be loaded.", str(error)) from error
    values = {"python": sys.executable, "tree": settings["tree"], "plan": work / "plan.json", "out": work}
    command = settings["programs"]["capture"]
    for key, value in values.items():
        command = [word.replace(f"{{{key}}}", str(value)) for word in command]
    job = {
        "name": plan["request"],
        "command": command,
        "out": str(work),
        "plan": str(work / "plan.json"),
        "deadline": min(deadline, time.time() + plan["limits_s"]["capture"]),
    }
    record, path = {"provider": settings["provider"]}, work / "machine.json"
    try:
        provider.run_on(machines, job, record, path, plan["limits_s"]["start"], settings.get("poll_s", 5.0))
    except provider.MachineError as error:
        raise Stop("machine", f"{error} {provider.said_of(record)}") from error
    except (provider.Interrupted, KeyboardInterrupt) as error:
        raise Stop("machine", f"Sampling was interrupted. {provider.said_of(record)}") from error
    except Exception as error:
        public = f"The provider of machines failed. {provider.said_of(record)}"
        raise Stop("machine", public, f"{type(error).__name__}: {error}") from error
    if not (work / "capture/manifest.json").is_file():
        public = f"Sampling ended without a sample. {provider.said_of(record)}"
        raise Stop("machine", public)
    return provider.said_of(record)


def take(target, config, out, listed):
    """``(entry of samples.json, how the sample was had)`` for the request ``target``, or Stop."""
    settings = settings_of(config)
    work = Path(out).resolve() / "new"
    work.mkdir()
    request = {
        "workload": target["workload"],
        "concurrency": target["concurrency"],
        "aiter_stack": target.get("aiter_stack"),
        "again": bool(target.get("again")),
        "requested_by": target.get("requested_by"),
        "request": target.get("request") or "local",
    }
    write(work / "request.json", request)
    plan = plan_of(request, settings)
    write(work / "plan.json", plan)
    if not request["again"]:
        try:
            found = registry.find(listed, plan)
        except registry.Refused as error:
            raise Stop("reuse", str(error)) from error
        if found:
            # the checkout this runner has now is at that commit; where it was when the sample was taken does not matter
            found = found | {"tree": {"path": settings["tree"]}}
            return (
                found,
                "kept from an earlier run of the same workload, commit, image, recipe and AITER stack",
            )

    deadline = time.time() + plan["limits_s"]["total"]
    values = {
        "python": sys.executable,
        "tree": settings["tree"],
        "plan": work / "plan.json",
        "preflight_request": work / "preflight_request.json",
        "preflight": work / "preflight.json",
        "out": work,
        "admission": work / "admission.json",
    }
    asked = {
        "schema": "dependency-preflight-request/1",
        "purpose": "capture",
        "framework": plan["framework"],
        "image": plan["image"],
        "recipe": plan["recipe_file"],
        "stack": "stack.json",
        "aklr": settings["tree"],
        "aiter": plan["aiter_stack"],
        "aiter_stack": request["aiter_stack"],
        "weights": plan["weights"],
        "used": [],
        "env": plan["switches"],
        "gpus": plan["gpus"],
    }
    write(values["preflight_request"], asked | settings["preflight_request"])
    of_request = verdicts.digest(values["preflight_request"].read_bytes())
    seconds = min(plan["limits_s"]["preflight"], deadline - time.time())
    ran = run_program(settings, "preflight", values, work / "preflight.log", seconds)
    hold_to("preflight", ran, verdicts.preflight_fault(verdicts.read(values["preflight"]), of_request, plan))

    machine = sample_on_a_machine(settings, plan, work, deadline)

    for path in (values["admission"], work / "step_time.json"):
        clear(path)  # only admission writes these
    seconds = min(plan["limits_s"]["admission"], deadline - time.time())
    ran = run_program(settings, "admission", values, work / "admission.log", seconds)
    try:
        sums = registry.digest_of(work / "capture")
        hold_to("admission", ran, verdicts.admission_fault(verdicts.read(values["admission"]), sums), machine)
        entry = registry.add(listed, settings["keep"], work, plan, settings["tree"])
    except registry.Refused as error:
        raise Stop("keeping", f"{error} {machine}") from error
    except OSError as error:
        public = f"The sample could not be kept. {machine}"
        raise Stop("keeping", public, f"{type(error).__name__}: {error}") from error
    return entry, f"taken by this run. {machine}"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    reap = commands.add_parser("reap", help="give back the machine of a run that was killed")
    reap.add_argument("--config", required=True, type=Path)
    reap.add_argument("--machine", required=True, type=Path, help="the run's new/machine.json")
    args = parser.parse_args(argv)
    settings = settings_of(args.config)
    record = json.loads(args.machine.read_text())
    machines = provider.load(settings["provider"], settings.get("provider_settings", {}))
    provider.release(machines, record, args.machine)
    print(provider.said_of(record))
    return 0 if record.get("state") == "not made" or record.get("gone_verified") else 1


if __name__ == "__main__":
    sys.exit(main())
