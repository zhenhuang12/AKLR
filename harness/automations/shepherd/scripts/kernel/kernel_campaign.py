"""Optimize one schema's kernel with the commands of harness/skills/forge-loop-campaign, then validate it.

The agent and the code it writes run in the target's own sandbox, where they can read neither the model's key nor
another target. The kernel is validated afterwards in a second one, see kernel_validator.py.
The loop's records are files the agent could change: they only steer the campaign, and that validation decides.
"""

import hashlib
import json
import os
import re
import shlex
import time
from dataclasses import asdict
from pathlib import Path, PurePosixPath

from common.progress.reporter import ProgressReporter, replace_file
from common.scenario import RESULTS_DIRECTORY, Outcome, Result
from kernel.kernel_validator import WORK_DIRECTORY, CampaignError, KernelValidator, save_schema
from kernel.sandbox import HOUR, TOOLS, Sandbox
from kernel.schema_file import CODE, SchemaFile, schema_text

MODEL = "claude-opus-5-5"
POLL_SECONDS = 30
# A loop that crashes this often without finishing a round is given up.
MAX_CRASHES = 2
MIN_LOOP_HOURS = 0.5
# What the steps after the loop found, for the person who reviews the kernel.
REVIEW_REPORTS = ("ablation.md", "finalize.md")
# How long a loop may take to end its last round after its time limit.
LOOP_GRACE_HOURS = 1
ADAPT_HOURS = 3
# What forge_task says of a starting kernel that is wrong on a Point.
START_REFUSED = "does not pass the starting kernel"
STRESS_FAILED = """\
A call that `stress:` says differs from the call alone is a race: often a wait that does not cover a load, a fold that
polls other workgroups, or scratch memory that two calls share. Find it by changing one wait or one option at a time.
harness/skills/kernel-optimization-book/gemm/datapath.md § 4 and gemm/wait_free_fold.md have those that kernels here had.
"""
# A kernel often has the sizes or options of the schema it was written for in its code.
ADAPT_START = (
    """\
Change the starting kernel in {starting_kernel} until these commands, run from here, both accept it:

{prepare}
{stress}

The last lines of the first name the Points that failed. Delete {task} before each try. The kernel was written for other
sizes or options of the same op: keep its structure, and change only what the present schema needs. It has to be correct
on every Point, not fast. Do not change the schema, AKLR or forge_task. The book on kernels is
harness/skills/kernel-optimization-book/SKILL.md.

"""
    + STRESS_FAILED
)
REPAIR_KERNEL = (
    """\
The kernel in {workspace} fails this command, run from here:

{stress}

Change the kernel until it passes, and keep it as fast as you can. Change nothing else, and do not commit.

"""
    + STRESS_FAILED
)
AGENT_OPTIONS = ("--model", MODEL, "--agent-timeout-sec", 2700)
DELIVERED_FILE = re.compile(r"aklr/plugins/[\w/.-]+/impls/\w+/\w+/[0-9a-f]+\.json")
WHY_THE_LOOP_ENDED = {
    "directions_exhausted": "no direction left to try",
    "budget_exhausted": "the time limit was reached",
    "force_stop": "the loop measured the goal's speedup",
}


class KernelCampaign:
    def __init__(self, target, devices, model_url):
        self.target = target
        self.devices = devices
        self.progress = ProgressReporter()
        self.logs = RESULTS_DIRECTORY / "logs" / target.id
        self.schema_file = SchemaFile.find(target.schema)
        self.schema = self.schema_file.task(target.points, target.backend)
        self.validator = KernelValidator(target, devices)
        gpus = {"HIP_VISIBLE_DEVICES": ",".join(map(str, devices)), "GPU_ARCHS": "gfx950"}
        model = {
            "ANTHROPIC_BASE_URL": model_url,
            # The proxy replaces it.
            "ANTHROPIC_API_KEY": "none",
            "ANTHROPIC_SMALL_FAST_MODEL": MODEL,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL,
        }
        self.agent = Sandbox(WORK_DIRECTORY / target.id / "agent", {**gpus, **model})
        self.task = self.agent.directory / "run"
        self.workspace = self.task / "workspace"
        self.starting_kernel = self.agent.directory / "starting_kernel"
        self.experiments = self.workspace / "forge_experiments"
        self.state_file = Path("checkpoints") / f"{target.id}.state.tar.gz"

    def run(self):
        self.logs.mkdir(parents=True, exist_ok=True)
        self.agent.prepare()
        archive, state = self._find_saved_state()
        can_resume = state is not None and state["fingerprint"] == self._fingerprint()
        # The time limit is the request's, over all of its runs. Only a person's new request starts it again.
        is_same_request = state is not None and state["request"] == os.environ["SHEPHERD_REQUEST"]
        hours_used = state["hours_used"] if is_same_request else 0.0
        if can_resume:
            self._restore(archive)
        elif self.target.hours - hours_used < MIN_LOOP_HOURS:
            return self._result(
                Outcome.STOPPED, "the time limit was reached before the changed target could start"
            )
        else:
            if state:
                print(
                    f"{self.target.id}: the target, its schema or the stack changed; starting over",
                    flush=True,
                )
            self._prepare(hours_used)
        has_ended = can_resume and is_same_request and state["target"] == asdict(self.target)
        ending = (state["ending"] if has_ended else None) or self._optimize(hours_used)
        if not self._rounds(kept=True):
            return self._result(Outcome.STOPPED, f"{ending}, and no candidate was faster than the start")
        kernel = self._finalize()
        return self._validate(kernel, ending)

    def _result(self, outcome, reason, goal_met=None, points=()):
        details = {"devices": self.devices, "reason": reason, "points": list(points)}
        return Result(target=self.target, outcome=outcome, goal_met=goal_met, details=details)

    def _step(self, stage, command, hours=1.0, is_required=True):
        """Run one command of the campaign in the agent's sandbox, logged under its stage."""
        self.progress.stage(self.target.id, stage)
        code, _ = self.agent.run(command, hours, log=self.logs / f"{stage.replace(' ', '_')}.log")
        if code and is_required:
            raise CampaignError(f"{stage} ended with {code}")
        return code == 0

    # The skill's step 1.

    def _prepare(self, hours_used):
        self._step("checking the model", ["claude", "-p", "reply ok", "--model", MODEL], hours=0.1)
        prepare = self._write_task(self._copy_start())
        if self._step("preparing", prepare, is_required=False):
            is_accepted = self._stress(is_required=False)
        elif START_REFUSED in (self.logs / "preparing.log").read_text():
            is_accepted = False
        else:
            raise CampaignError("preparing failed")
        if not is_accepted:
            start = self._adapt_start(prepare)
            # A fresh clone, because the agent could have changed what decides.
            self.agent.prepare()
            self._step("preparing", self._write_task(start))
            self._stress()
        self._save_state(hours_used)

    @property
    def _stress_command(self):
        return ["python", self.workspace / "driver.py", "--stress"]

    def _stress(self, is_required=True):
        """Whether the kernel gives the same result with few compute units and beside a second call of its own."""
        return self._step("stress testing", self._stress_command, hours=0.5, is_required=is_required)

    def _copy_start(self):
        """The files of the kernel to start from, by name. None of them where forge_task needs none."""
        start = SchemaFile.find_start(self.target)
        if start is None:
            path = self.agent.clone / self.target.starting_kernel
            is_file = path.suffix == ".py"
            files = self._read_kernel(path.parent, path.name) if is_file else self._read_kernel(path)
            if not files:
                raise CampaignError(f"there is no starting kernel at {self.target.starting_kernel}")
            return files
        return {source["path"]: source["content"] for source in start.kernel["sources"]}

    def _read_kernel(self, directory, name="*.py"):
        _, names = self.agent.run(["find", directory, "-maxdepth", 1, "-name", name, "-printf", "%f\n"])
        return {name: self.agent.read(directory / name) for name in names.splitlines()}

    def _write_task(self, start):
        """Write the schema and the starting kernel. Returns the command that prepares the task from them."""
        # Outside the clone, because its name no longer fits its content without the kernel or some of the Points.
        schema = self.agent.directory / "schema" / self.schema_file.path
        self.agent.write(schema, schema_text(self.schema))
        options = ["--schema-file", schema, "--run-dir", self.task, "--kernel-backend", self.target.backend]
        for name, text in start.items():
            self.agent.write(self.starting_kernel / name, text)
        if start:
            options += ["--starting-kernel", self.starting_kernel]
        return ["python", "harness/scripts/forge_task", "prepare", *options]

    def _adapt_start(self, prepare):
        """Have the agent change the starting kernel until AKLR accepts it on the target's Points. Returns its files."""
        prompt = ADAPT_START.format(
            starting_kernel=self.starting_kernel,
            task=self.task,
            prepare=shlex.join(map(str, prepare)),
            stress=shlex.join(map(str, self._stress_command)),
        )
        self._ask_agent("adapting the starting kernel", prompt)
        return self._read_kernel(self.starting_kernel)

    def _ask_agent(self, stage, prompt):
        agent = ["claude", "-p", prompt, "--model", MODEL, "--dangerously-skip-permissions"]
        self._step(stage, agent, hours=ADAPT_HOURS)

    # Steps 2 to 4.

    def _optimize(self, hours_used):
        """Run forge-loop until it ends by itself, resumed after a crash. Returns why it ended."""
        crashes = 0
        while True:
            rounds = len(self._rounds())
            hours_left = self.target.hours - hours_used
            if hours_left < MIN_LOOP_HOURS:
                return WHY_THE_LOOP_ENDED["budget_exhausted"]
            started = time.time()
            self._run_loop(hours_left, hours_used)
            hours_used += (time.time() - started) / HOUR
            reason = self._loop_ending()
            ending = WHY_THE_LOOP_ENDED.get(reason)
            self._save_state(hours_used, ending)
            if ending:
                return ending
            crashes = crashes + 1 if len(self._rounds()) == rounds else 0
            if crashes == MAX_CRASHES:
                raise CampaignError(f"forge-loop crashed twice without finishing a round: {reason}")

    def _run_loop(self, hours, hours_used):
        """One forge-loop process. The state is saved whenever a round ends."""
        # The run's record exists once the loop has started.
        is_started = bool(self.agent.read(self.experiments / "run.json"))
        script = self.task / ("forge_loop_resume.sh" if is_started else "forge_loop.sh")
        # No --gpu: it would replace the devices this target was given.
        options = ["--max-hours", round(hours, 2), "--model", MODEL, "--lanes", 1]
        options += ["--no-experience-kb", "--no-kb-warmstart", "--no-pr-kb"]
        # Left by an earlier loop: its request to stop and why it ended.
        self.agent.run(["rm", "-f", self.workspace / ".stop", self.experiments / "run_state.json"])
        started = time.time()
        deadline = started + (hours + LOOP_GRACE_HOURS) * HOUR
        reported = len(self._rounds())
        self.progress.stage(self.target.id, f"optimizing, {reported} rounds done")
        with open(self.logs / "forge_loop.log", "a") as log:
            process = self.agent.start([script, *options], stdout=log, stderr=log)
            try:
                while process.poll() is None and time.time() < deadline:
                    time.sleep(POLL_SECONDS)
                    rounds = self._rounds()
                    if len(rounds) > reported:
                        reported = len(rounds)
                        self._save_state(hours_used + (time.time() - started) / HOUR)
                        self.progress.stage(self.target.id, describe_rounds(rounds))
                        if self._has_reached_goal():
                            self.agent.run(["touch", self.workspace / ".stop"])
            finally:
                process.kill()
                process.wait()

    def _rounds(self, kept=False):
        lines = self.agent.read(self.experiments / "kernelforge/rounds.jsonl").splitlines()
        rounds = [entry for entry in map(parse_json, lines) if entry]
        return [entry for entry in rounds if entry["kept"]] if kept else rounds

    def _has_reached_goal(self):
        """Whether the loop measured the goal's speedup on every Point, so that it can stop."""
        dashboard = self.agent.read(self.experiments / "dashboard.json")
        points = (parse_json(dashboard) or {}).get("cases", [])
        return self.target.speedup is not None and bool(points) and is_reached(self.target.speedup, points)

    def _loop_ending(self):
        state = self.agent.read(self.experiments / "run_state.json")
        return (parse_json(state) or {}).get("termination_reason", "it did not end by itself")

    # Steps 5 and 6.

    def _finalize(self):
        """Review the kept change, stress it and return the kernel's file as (path, text)."""
        forge = ["python", "-m", "kernelforge.cli"]
        workspace = ["--workspace", self.workspace]
        # A loop that was cut off leaves an unfinished round, which the review refuses.
        best = self._rounds(kept=True)[-1]["commit"]
        reset = ["git", "-C", self.workspace, "reset", "-q", "--hard", best]
        self._step("restoring the best kernel", reset, hours=0.05)
        # What each kept round is worth, for the review. Without it the review still runs.
        self._step(
            "ablating", [*forge, "forge-ablate", *workspace, "--max-hours", 1], hours=1.25, is_required=False
        )
        ruff = f"python -m ruff {{}} --config {self.agent.clone}/pyproject.toml"
        lint = ["--lint", ruff.format("check --no-fix"), "--lint", ruff.format("format --check")]
        is_flydsl = self.target.backend == "flydsl"
        guides = sorted((TOOLS / "review_guides").glob("*.md")) if is_flydsl else []
        review = [option for guide in guides for option in ("--review-guide", guide)]
        finalize = [*forge, "forge-finalize", *workspace, *AGENT_OPTIONS, *lint, *review]
        self._step("reviewing", finalize, hours=2.5)
        for name in REVIEW_REPORTS:
            (self.logs / name).write_text(self.agent.read(self.experiments / name))
        if not self._stress(is_required=False):
            # A round of the loop brought the race in. The validation measures what is left of the speedup.
            stress = shlex.join(map(str, self._stress_command))
            self._ask_agent("repairing", REPAIR_KERNEL.format(workspace=self.workspace, stress=stress))
            self._stress()
            identity = ["-c", "user.name=AKLR shepherd", "-c", "user.email=shepherd@users.noreply.github.com"]
            commit = ["git", "-C", self.workspace, *identity, "commit", "-qam", "repair a race"]
            self._step("committing the repair", commit, hours=0.05)
        if is_flydsl:
            self._distill(forge, workspace)
        return self._publish()

    def _distill(self, forge, workspace):
        """What the run taught, as a patch of the kernel book for a person to review. The kernel does not need it."""
        patch = self.task / "knowledge_patch"
        book = self.agent.clone / "harness/skills/kernel-optimization-book"
        lint = "python maintenance/book_lint.py --errors-only --repo-root {repo}"
        options = [*AGENT_OPTIONS, "--skill-dir", book, "--out", patch, "--reference", self.agent.clone]
        options += ["--guide", "CONTRIBUTING.md", "--lint", lint]
        self._step("distilling", [*forge, "forge-distill", *workspace, *options], is_required=False)
        text = self.agent.read(patch / "knowledge_patch.diff")
        if text:
            (self.logs / "knowledge_patch.diff").write_text(text)

    def _publish(self):
        self.progress.stage(self.target.id, "publishing")
        code, output = self.agent.run(
            ["python", "harness/scripts/forge_task", "publish", self.task], hours=0.25
        )
        published = re.search(r"^published: (\S+)$", output, re.MULTILINE)
        path = published[1] if published else ""
        expected_directory = self.schema_file.path.parents[2]
        is_expected = PurePosixPath(path).is_relative_to(expected_directory) and ".." not in path
        if code or not is_expected or not DELIVERED_FILE.fullmatch(path):
            raise CampaignError(f"forge_task publish ended with {code}: {output[-300:]}")
        text = self.agent.read(self.agent.clone / path)
        if without_kernel(parse_json(text) or {}) != without_kernel(self.schema):
            raise CampaignError(f"{path} changes the schema beside its kernel")
        return path, text

    # The independent check.

    def _validate(self, kernel, ending):
        path, text = kernel
        verdict = self.validator.compare(path, text, self.schema_file)
        if not verdict.is_judged:
            raise CampaignError(f"the kernel could not be validated: {verdict.rejection}")
        points = verdict.points
        rejection = verdict.rejection
        if not rejection and any(point["accuracy"] != "passed" for point in points):
            rejection = "it is not accurate on every Point"
        if rejection:
            reason = f"{ending}, but AKLR rejected the kernel: {rejection}"
            return self._result(Outcome.SUCCESS, reason, False, points)
        if not verdict.measured:
            raise CampaignError("aklr validate wrote no measured schema")
        # A PR delivers the kernel without its measurements, which only CI may write. Dispatch serves no kernel
        # without them, so a run of the model reads the measured schemas through AKLR_MEASURED_DIR.
        save_schema("kernels", path, text)
        save_schema("measured", path, verdict.measured)
        return self._result(Outcome.SUCCESS, ending, self._meets_goal(points, ending), points)

    def _meets_goal(self, points, ending):
        if self.target.speedup is None:
            return ending == WHY_THE_LOOP_ENDED["directions_exhausted"]
        return is_reached(self.target.speedup, points)

    # Resuming.

    def _fingerprint(self):
        """What a saved state depends on. After a change of any of these the campaign starts over."""
        inputs = [
            json.dumps(self.schema).encode(),
            # Only then, so that the states saved before a schema could have a kernel still match.
            *([json.dumps(self.schema_file.kernel).encode()] if self.schema_file.has_kernel else []),
            (CODE / "stack.json").read_bytes(),
            self.target.backend.encode(),
            (self.target.starting_kernel or "").encode(),
        ]
        return hashlib.sha256(b"\0".join(inputs)).hexdigest()

    def _save_state(self, hours_used, ending=None):
        """Save the task for a later attempt or run to resume. A round may be running: the loop then repeats it."""
        saved = self.progress.results / self.state_file
        saved.parent.mkdir(parents=True, exist_ok=True)
        unfinished = saved.with_suffix(".tmp")
        with open(unfinished, "wb") as archive:
            exclude = ["--exclude=run/aklr_validate", "--exclude=__pycache__"]
            process = self.agent.start(
                ["tar", "-czf", "-", *exclude, "-C", self.agent.directory, "run"], stdout=archive
            )
            # 1: a file changed while it was read.
            if process.wait() not in (0, 1):
                print(f"{self.target.id}: the state was not saved", flush=True)
                unfinished.unlink()
                return
        unfinished.replace(saved)
        description = {
            "fingerprint": self._fingerprint(),
            "request": os.environ["SHEPHERD_REQUEST"],
            "target": asdict(self.target),
            "hours_used": hours_used,
            "ending": ending,
        }
        replace_file(saved.with_suffix(".json"), json.dumps(description))
        self.progress.checkpoint(
            self.target.id, f"round {len(self._rounds())} of run {os.environ['GITHUB_RUN_ID']}"
        )

    def _find_saved_state(self):
        """The newest saved state and its description, or None for both."""
        for directory in (self.progress.results, self.progress.earlier_checkpoints.parent):
            archive = directory / self.state_file
            description = archive.with_suffix(".json")
            if archive.is_file() and description.is_file():
                return archive, json.loads(description.read_text())
        return None, None

    def _restore(self, archive):
        with open(archive, "rb") as file:
            process = self.agent.start(["tar", "-xzf", "-", "-C", self.agent.directory], stdin=file)
            if process.wait():
                raise CampaignError("the saved state could not be restored")


def parse_json(text):
    """The value, or None for text that a stopped process left unfinished."""
    try:
        return json.loads(text)
    except ValueError:
        return None


def without_kernel(schema):
    """What the schema asks of a kernel: all of its fields but the kernel."""
    return {name: value for name, value in schema.items() if name != "kernel"}


def is_reached(speedup, points):
    return all(point["speedup"] and point["speedup"] >= speedup for point in points)


def describe_rounds(rounds):
    kept = [entry for entry in rounds if entry["kept"] and entry["mean_case_speedup"]]
    best = f"best {kept[-1]['mean_case_speedup']:.3f}x" if kept else "none kept"
    return f"optimizing, {len(rounds)} rounds done, {best}"
