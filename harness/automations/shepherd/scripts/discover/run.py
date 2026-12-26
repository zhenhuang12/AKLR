"""From an evidence pack to a reviewed list of questions, with no hand in it: analysis agents, the deterministic
checker, reviewing agents, one second answer to the objections, the ranking and a record of the run.

    python3 run.py --pack PACK --out OUT --tree AKLR [--rank rank.py] [--manual "what a person did"]
                   [--resume EARLIER] [--replay RECORDED]

A run that stopped (its budget, an interruption) is resumed into a new OUT: the earlier one is left as it is, the
agents that finished there are not asked again, and what they spent still counts.

PACK holds one directory for each phase, or is one itself: evidence/ (index.json, items/), prompts/g*.txt and
TASK.md. The checker is this repository's campaign/check, or --check: a check/ that a pack carries is never run.
--tree is the AKLR tree you trust: the agents read it and the checker imports it, and the path the pack names is a
record only. The model's address and keys come from the environment (MODEL_BASE_URL or ANTHROPIC_BASE_URL,
MODEL_API_KEY or ANTHROPIC_API_KEY) and stay in this process.

With --replay no model is asked and no agent is started: each agent's answer is read from RECORDED, under the name
a run leaves it by (<phase>/logs/analysis/g1.answer and so on). Everything else runs as it does live.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from discover import agents, endpoint, review, sandbox

ANSWERS, REVIEW = "answers.json", "review.json"
# The checker that runs over every pack.
CHECKER = Path(__file__).resolve().parent / "campaign/check"
# How much of the run a person had a hand in.
NATURES = ("assisted", "regression", "blind", "automatic")
# What has been used of the model, a line after every change: the record is written only between steps.
LEDGER = "model_use.jsonl"


class Stopped(Exception):
    """A stage that did not produce what the next one needs. ``why`` is written for the reply; ``detail``, what a
    program printed or a path, stays in the run's record."""

    def __init__(self, why, detail=""):
        super().__init__(f"{why}: {detail}" if detail else why)
        self.why = why


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_digest(directory):
    """One digest over every file below ``directory``, by name and content."""
    out = hashlib.sha256()
    for path in sorted(p for p in Path(directory).rglob("*") if p.is_file()):
        out.update(f"{path.relative_to(directory)}\0{digest(path)}\n".encode())
    return out.hexdigest()


def confined(directory):
    """Stop where anything below ``directory`` is a link that leads out of it."""
    root = Path(directory).resolve()
    for at, directories, files in os.walk(root):
        for path in (Path(at, name) for name in directories + files):
            if path.is_symlink() and not path.resolve().is_relative_to(root):
                raise SystemExit(
                    f"{path.relative_to(root)} below {root.name} is a link that leads outside it"
                )


CLAIM = ".claim"


def claim(out):
    """Take ``out`` for one run: it has to be new or empty, and of two runs at once one gets it."""
    out.mkdir(parents=True, exist_ok=True)
    try:
        if any(out.iterdir()):
            raise FileExistsError
        (out / CLAIM).touch(exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"{out} is not empty: a run is written once") from None


def named_by_pack(path, roots, what):
    """The real place of what a pack names, where that is below one of ``roots``, the directories given to this run. A
    pack says what it likes: nothing else of this machine is copied to where the agents read."""
    real = Path(path).resolve()
    given = (
        "the sample or a source directory given to this run (--capture, --framework-source, --aiter-source)"
    )
    if not any(real.is_relative_to(root) for root in roots):
        raise Stopped(f"the pack names {what} at a place that is not below {given}", str(path))
    for at, directories, files in os.walk(real):
        directories[:] = [d for d in directories if d not in (".git", "__pycache__")]
        for found in (Path(at, name) for name in directories + files):
            if found.is_symlink() and not any(found.resolve().is_relative_to(root) for root in roots):
                raise Stopped(f"{what} holds a link that leads outside {given}", str(found))
    return real


def phases_of(directory):
    """``[(name, directory)]`` of a pack: one for each directory below it that holds evidence, or the pack itself."""
    directory = Path(directory).resolve()
    found = [(d.name, d) for d in sorted(directory.iterdir()) if (d / "evidence/index.json").is_file()]
    return found or [("", directory)]


class Pack:
    """One phase's evidence, task, checker and prompts."""

    def __init__(self, directory, task=None, check=None, prompts=None):
        self.directory = Path(directory).resolve()
        evidence = self.directory / "evidence"
        self.evidence = evidence if (evidence / "index.json").is_file() else self.directory
        self.index = json.loads((self.evidence / "index.json").read_text())
        self.task = Path(task or self.directory / "TASK.md")
        self.check = Path(check or self.directory / "check")
        found = sorted(Path(prompts or self.directory / "prompts").glob("g*.txt"))
        self.prompts = {p.stem: p.read_text() for p in found}
        for needed in (self.task, *(self.check / f"{n}.py" for n in ("check", "merge", "confirm"))):
            if not needed.is_file():
                raise SystemExit(f"there is no {needed}")
        if not self.prompts:
            raise SystemExit(f"the pack has no prompts below {self.directory}")

    def schema(self):
        """The checker's own list of verdicts, beside the task or the checker; empty where neither has it."""
        for directory in (self.task.parent, self.check):
            if (directory / "answers.schema.json").is_file():
                return json.loads((directory / "answers.schema.json").read_text())
        return {}

    def fingerprint(self):
        return {
            "pack_index": digest(self.evidence / "index.json"),
            "task": digest(self.task),
            "check": tree_digest(self.check),
            "prompts": {
                name: hashlib.sha256(text.encode()).hexdigest() for name, text in self.prompts.items()
            },
        }

    def recorded_paths(self):
        """``{name in the inputs: the path the pack was written with}``."""
        given = self.index["inputs"]
        out = {"aklr_tree": given["tree"]["path"]}
        out |= {name: source["root"] for name, source in given["sources"].items() if name != "aklr"}
        return out


def rewrite(directory, moved):
    """Replace each recorded path by its place in the inputs, the longest first, in every text file."""
    for path in (p for p in Path(directory).rglob("*") if p.is_file()):
        try:
            text = path.read_text()
        except UnicodeDecodeError:
            continue
        new = text
        for old in sorted(moved, key=len, reverse=True):
            new = new.replace(old, moved[old])
        if new != text:
            path.write_text(new)


# This pipeline, in a tree new enough to carry it: the cases of the checker's tests are answers.
PIPELINE = "harness/automations/shepherd/scripts/discover"


def tests_among(inputs, sources):
    """The test files among what the agents would read that are not a source tree's own, and this pipeline."""
    found = [p for p in inputs.rglob("test_*.py") if p.relative_to(inputs).parts[0] not in sources]
    found += [p for p in [inputs / "aklr_tree" / PIPELINE] if p.exists()]
    return sorted(str(p.relative_to(inputs)) for p in found)


def stage_inputs(stage, pack, tree, capture, sources):
    """Copy what the agents read into the stage. Returns the places their prompts may name. What the pack names as
    sources and traces is taken only from the sample's directory ``capture`` and the source directories ``sources``
    that this run was given."""
    stage.add_input(pack.evidence, "evidence")
    for extra in ("prompts", "check", "capture"):
        shutil.rmtree(stage.inputs / "evidence" / extra, ignore_errors=True)
    moved = {}
    for name, path in pack.recorded_paths().items():
        # What the pack names as AKLR's tree is a record only: what is read and imported is the caller's.
        stage.add_input(
            tree if name == "aklr_tree" else named_by_pack(path, [*sources, *capture], name), name
        )
        moved[str(path).rstrip("/")] = str(stage.inputs / name)
    shutil.rmtree(stage.inputs / "aklr_tree" / PIPELINE, ignore_errors=True)
    (stage.inputs / "capture").mkdir()
    (stage.inputs / "capture").chmod(0o755)
    for trace in pack.index["inputs"]["traces"]:
        real = named_by_pack(trace["path"], capture, "a trace")
        stage.add_input(real, f"capture/{Path(trace['path']).name}")
        moved[trace["path"]] = str(stage.inputs / "capture" / Path(trace["path"]).name)
    rewrite(stage.inputs / "evidence", moved)
    stage.add_input(pack.check, "check")
    for test in (stage.inputs / "check").glob("test_*.py"):  # their cases would show the agents answers
        test.unlink()
    places = {
        "PACK": stage.inputs / "evidence",
        "TRACES": stage.inputs / "capture",
        "SOURCES": f"{stage.inputs}/sglang, {stage.inputs}/aiter",
        "AKLR": stage.inputs / "aklr_tree",
        "SKILLS": f"{stage.inputs}/aklr_tree/harness (skills/ and automations/shepherd/playbooks/)",
        "CONTRACTS": stage.inputs / "contracts",
    }
    stage.add_input(pack.task, "TASK.md")
    task = stage.inputs / "TASK.md"
    task.write_text(agents.filled(task.read_text(), places | {"IN": stage.inputs}))
    if found := tests_among(stage.inputs, pack.recorded_paths()):
        raise Stopped(f"test files among the agents' inputs: {', '.join(found[:5])}")
    return places


def index_contracts(stage):
    """contracts/ of the inputs, where the checker has the program for it: one line per contract of the tree."""
    program = stage.inputs / "check" / "contracts_index.py"
    if not program.is_file():
        return False
    target = stage.inputs / "contracts"
    target.mkdir()
    command = [sys.executable, "-B", str(program), "--tree", str(stage.inputs / "aklr_tree")]
    command += ["--out", str(target)]
    subprocess.run(command, check=True, timeout=900, env=quiet_environment(), cwd=target)
    for found in (target, *target.rglob("*")):
        found.chmod(0o755 if found.is_dir() else 0o644)
    return True


def quiet_environment():
    """The job's environment without what names a key, for the programs this runs outside the sandbox."""
    secret = ("KEY", "TOKEN", "SECRET", "PASSW", "ANTHROPIC_", "MODEL_")
    kept = {k: v for k, v in os.environ.items() if not any(s in k for s in secret)}
    return kept | {"PYTHONDONTWRITEBYTECODE": "1", "HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""}


def model_socket(stage, budget):
    """``(server to shut down or None, the socket of the model)``: the one the runner's starter serves, else one of
    this process with the key of its own environment."""
    if isinstance(budget, endpoint.RemoteBudget):
        return None, budget.path
    url, key, subscription = endpoint.credentials(os.environ)
    if not (url and key):
        raise Stopped("no model: neither a proxy's socket (DISCOVER_MODEL_SOCKET) nor a key")
    path = stage.root / "model.sock"
    return endpoint.start_endpoint(path, url, key, agents.MODEL, budget, subscription), path


def answered(record):
    """Whether an agent left a readable answer file."""
    try:
        return isinstance(json.loads(record["answer"]), dict)
    except (ValueError, TypeError):
        return False


def replayed(recorded, phase, logs, prompts):
    """The records of agents that were not started: each answer as recorded. One that is missing stops the run: a run
    with an answer missing is not a run."""
    out = {}
    for name in prompts:
        held = recorded / phase / logs / f"{name}.answer"
        if not held.is_file():
            missing = held.relative_to(recorded)
            raise Stopped(f"no recorded answer for {name}: {missing} is not among the recorded ones")
        out[name] = {"replayed": True, "answer": held.read_bytes()}
    return out


def keep(records, directory, name):
    """Write each agent's answer and record below the output; returns the records without the answers' bytes."""
    kept = {}
    for group, record in records.items():
        record = dict(record)
        if (answer := record.pop("answer")) is not None:
            (directory / group).mkdir(parents=True, exist_ok=True)
            (directory / group / name).write_bytes(answer)
        kept[group] = record
    return kept


def merge(stage, out, groups):
    """merge.py over the groups' answers, on the inputs the agents read. Returns (exit code, what it printed)."""
    answers = [str(out / "answers" / g / ANSWERS) for g in groups]
    command = [sys.executable, "-B", str(stage.inputs / "check" / "merge.py")]
    command += ["--pack", str(stage.inputs / "evidence"), "--tree", str(stage.inputs / "aklr_tree")]
    command += ["--out", str(out / "merged"), *answers]
    done = subprocess.run(command, capture_output=True, text=True, timeout=3600, env=quiet_environment())
    (out / "merge.log").write_text(done.stdout + done.stderr)
    return done.returncode, done.stdout + done.stderr


def commit_of(directory):
    command = ["git", "-C", str(directory), "status", "--porcelain=v2", "--branch"]
    said = subprocess.run(command, capture_output=True, text=True)
    if said.returncode:
        return None
    lines = said.stdout.splitlines()
    head = next((x.split()[-1] for x in lines if x.startswith("# branch.oid")), None)
    return {"commit": head, "modified_files": sum(not x.startswith("#") for x in lines)}


# In the list of what people did to a run: nobody wrote it down. Only a fully automatic run may have no entry.
UNRECORDED = "unrecorded"


def people_did(given, nature):
    """What the record says people did to the run, each as given. A run that is not fully automatic was at least
    started by a person, so none given means none was written down, not that nobody did anything."""
    return given or ([] if nature == "automatic" else [UNRECORDED])


def about(pack, phase, record, budget, args):
    """What the report says it is of."""
    index, given = pack.index, pack.index["inputs"]
    used = budget.report()["used"]
    program = record["program"] or {}
    modified = " (with uncommitted changes)" if program.get("modified_files") else ""
    versions = {"AKLR": given["tree"].get("commit")}
    versions |= {name: s.get("commit") or s.get("version") for name, s in given["sources"].items()}
    loaded = index.get("load_info") or {}
    out = {
        # What the pack asks to be said first.
        "note": "; ".join(map(str, loaded.get("say_first") or [])),
        "load": index.get("load"),
        "model": loaded.get("model"),
        "AITER": loaded.get("aiter_stack"),
        "phase": phase or index.get("phase"),
        "versions": ", ".join(f"{k} {v}" for k, v in versions.items() if v),
        "AKLR tree checked against": (record["inputs"].get("tree") or {}).get("commit")
        or "not a git checkout",
        "traces": ", ".join(f"{Path(t['path']).name} {str(t.get('sha256'))[:12]}" for t in given["traces"]),
        "program commit": f"{program.get('commit')}{modified}",
        "run": args.run_id,
        "nature": args.nature,
        "manual actions": UNRECORDED
        if UNRECORDED in record["manual_actions"]
        else len(record["manual_actions"]),
        **({"what people did": "; ".join(record["manual_actions"])} if record["manual_actions"] else {}),
        "analysis model and use": f"{record['model']}; requests {used['requests']}, "
        f"input {used['input_tokens']} tokens, "
        + (f"weighted by cost {used['weighted_input_tokens']}, " if "weighted_input_tokens" in used else "")
        + f"output {used['output_tokens']} tokens",
    }
    if "resumed" in record:
        said = record["resumed"]
        out["resumed"] = f"from where it stopped, after {said['stopped_after']}: {said['stopped_why']}"
    out |= json.loads(args.about.read_text()) if args.about else {}
    return {k: v for k, v in out.items() if v not in (None, "")}


def spent(budget, at=""):
    """Stop the run once a request was refused: an agent was cut off, and what it left is not an answer."""
    said = budget.report()
    if said["refused"]:
        used = ", ".join(f"{name} {said['used'][name]} / {limit}" for name, limit in said["limits"].items())
        where = f"; stopped at {at}, which can be resumed" if at else ""
        raise Stopped(f"the run's model budget is spent: {used}{where}")


class Earlier:
    """The run being resumed: where it stopped, what it staged and spent, and the agents that finished there."""

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        path = self.directory / "run_record.json"
        if not path.is_file():
            raise SystemExit(f"{directory} has no run_record.json: there is no run to resume")
        self.record, self.sha256 = json.loads(path.read_text()), digest(path)
        if self.record["outcome"] == "done":
            raise SystemExit(f"the run in {directory} is done: there is nothing to resume")

    def check(self, record):
        """It must have been given what this run is given."""
        for name in ("model", "inputs"):
            if self.record.get(name) != record[name]:
                raise SystemExit(f"the run in {self.directory} had other {name} than this one")

    def used(self, names):
        """What it spent, which counts for the run that resumes it: of its record and its ledger the larger."""
        used = self.record["model_use"]["used"]
        if missing := [name for name in names if name not in used]:
            raise SystemExit(
                f"the run in {self.directory} does not say what it spent of {', '.join(missing)}"
            )
        kept = endpoint.spent_by(self.directory / LEDGER)
        return {name: max(used[name], kept.get(name, 0)) for name in names}

    def staged(self, key):
        """What it recorded of the inputs of the phase whose step is ``key``, or nothing."""
        return self.record["stages"].get(key) or {}

    def about(self):
        stages = list(self.record["stages"])
        return {
            "from": str(self.directory),
            "record_sha256": self.sha256,
            "stopped_why": f"stopped: {self.record['stopped']}" if "stopped" in self.record else "stopped",
            "stopped_after": stages[-1] if stages else None,
            "started": self.record.get("started"),
            "finished": self.record.get("finished"),
            "model_use": self.record.get("model_use"),
        }


def tally(final):
    stands = [q["review"]["stands"] for q in final["questions"] if "review" in q]
    return {"true": stands.count(True), "false": stands.count(False), "null": stands.count(None)}


def reviewers_of(ask, pack, questions, logs, suffix=""):
    """Start the reviewers over ``questions``. Returns (their records, ``{reviewer: {question id: entry}}``)."""
    skip = review.nothing_to_refute(pack.schema())
    shares = review.assignments(questions, skip)
    prompts = review.prompts(questions, skip)
    checked = ask({f"{n}{suffix}": p for n, p in prompts.items()}, logs, REVIEW)
    entries = {
        n: review.read_reviews(checked[f"{n}{suffix}"]["answer"], {q["id"] for q in shares[n]})
        for n in prompts
    }
    return checked, entries


def confirm(stage, merged, directory, reviews, target):
    """The checker's confirm.py over ``{who: entries}``; returns the reviewed list it wrote."""
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for n, (by, entries) in enumerate(reviews.items()):
        files.append(directory / f"said_{n}.json")
        files[-1].write_text(json.dumps(review.review_file(by, entries), ensure_ascii=False, indent=1))
    command = [sys.executable, "-B", str(stage.inputs / "check" / "confirm.py")]
    command += ["--pack", str(stage.inputs / "evidence"), "--tree", str(stage.inputs / "aklr_tree")]
    command += ["--merged", str(merged), "--out", str(target)]
    command += map(str, files)
    done = subprocess.run(command, capture_output=True, text=True, timeout=3600, env=quiet_environment())
    if done.returncode or not target.is_file():
        raise Stopped("confirm.py failed", (done.stdout + done.stderr)[-600:])
    return json.loads(target.read_text())


def once_more(stage, pack, out, ask, prompts, refused, second):
    """The groups whose second answers the checker rejected get its reasons back once, within the same second round.
    Returns ``(the directory whose merged answers count, what to record)``: the second answers' where the new ones
    do not merge."""
    before = {g: (second / "answers" / g / ANSWERS).read_bytes() for g in pack.prompts}
    asked = {f"{g}_fix": review.answer_rejected(prompts[f"{g}_second"], said) for g, said in refused.items()}
    given = {f"{g}_fix": {"previous.json": before[g]} for g in refused}
    ran = ask(asked, "logs/second_fix", ANSWERS, given=given)
    fixed = out / "second_fix"
    for group in pack.prompts:
        record = ran.get(f"{group}_fix")
        (fixed / "answers" / group).mkdir(parents=True)
        data = record["answer"] if record and answered(record) else before[group]
        (fixed / "answers" / group / ANSWERS).write_bytes(data)
    code, said = merge(stage, fixed, pack.prompts)
    record = {"rejected": {g: [e["id"] for e in said_] for g, said_ in refused.items()}}
    record |= {"agents": keep(ran, fixed / "replies", ANSWERS), "exit": code}
    if code:
        record["said"] = said[-600:]
    return (second if code else fixed), record


def second_round(stage, pack, out, ask, first, said_first, step):
    """Ask the groups whose conclusions were refused once more, check again and review what changed. ``first``: the
    reviewed list of the first round, ``said_first``: ``{question id: (who, entry)}`` of its reviews. Returns the
    new reviewed list, or ``first`` where nothing was refused with a place to check or the answers do not merge."""
    objections = {g: said for g, said in review.challenged(first).items() if g in pack.prompts}
    if not objections:
        return first
    previous = {g: (out / "answers" / g / ANSWERS).read_bytes() for g in pack.prompts}
    prompts = {f"{g}_second": review.answer_again(pack.prompts[g], said) for g, said in objections.items()}
    given = {f"{g}_second": {"previous.json": previous[g]} for g in objections}
    ran = ask(prompts, "logs/second", ANSWERS, given=given)
    second = out / "second"
    for group in pack.prompts:
        record = ran.get(f"{group}_second")
        data = record["answer"] if record and answered(record) else previous[group]
        (second / "answers" / group).mkdir(parents=True)
        (second / "answers" / group / ANSWERS).write_bytes(data)
    code, said = merge(stage, second, pack.prompts)
    records = keep(ran, second / "replies", ANSWERS)
    refused = sorted(q["id"] for q in first["questions"] if (q.get("review") or {}).get("stands") is False)
    if code:
        step("second", refused=refused, agents=records, exit=code, said=said[-600:], kept="the first round")
        return first
    taken, fixes = second, None
    checked = json.loads((second / "merged/checked.json").read_text())
    if rejected := review.rejected(checked, objections):
        taken, fixes = once_more(stage, pack, out, ask, prompts, rejected, second)
    merged = json.loads((taken / "merged/merged.json").read_text())
    earlier = {review.same_claim(q): said_first[q["id"]] for q in first["questions"] if q["id"] in said_first}
    reviews, unchanged = {}, set()
    for question in merged["questions"]:
        if (found := earlier.get(review.same_claim(question))) is not None:
            by, entry = found
            reviews.setdefault(by, []).append(entry | {"id": question["id"]})
            unchanged.add(question["id"])
    asked = [q for q in merged["questions"] if q["id"] not in unchanged]
    checked, entries = reviewers_of(ask, pack, asked, "logs/second_review", "_second")
    for name, held in entries.items():
        reviews.setdefault(f"{name}_second {agents.MODEL}", []).extend(held.values())
    new = confirm(stage, taken / "merged/merged.json", second / "said", reviews, second / "reviewed.json")
    reviewers = keep(checked, second / "reviews", REVIEW)
    changed = keep_both(first, new)
    settled = review.settle(first, new)
    step(
        "second",
        refused=refused,
        agents=records,
        reviewers=reviewers,
        unchanged=len(unchanged),
        changed=changed,
        **({"settled": settled} if settled else {}),
        **({"once_more": fixes} if fixes else {}),
    )
    return new


def keep_both(first, new):
    """Where asking again changed what a group concluded and the review still does not take it, what was concluded
    first and what was said of it stay with the question, in ``earlier``. Returns those questions' ids."""
    kept = []
    for question in new["questions"]:
        if (question.get("review") or {}).get("stands") is True:
            continue
        covers = set(question["covers"])
        changed = [
            {
                "id": q["id"],
                "verdict": q["verdict"],
                "covers": q["covers"],
                "why": q["originals"][0].get("why"),
                "review": q["review"],
            }
            for q in first["questions"]
            if "review" in q and covers & set(q["covers"]) and q["verdict"] != question["verdict"]
        ]
        if changed:
            question["earlier"] = changed
            kept.append(question["id"])
    return kept


def overview(program, out, phases):
    """overview.md over the phases' ranked lists."""
    ranked = [
        f"{name or pack.index.get('phase') or 'all'}={out / name / 'rank/ranked.json'}"
        for name, pack in phases
    ]
    command = [sys.executable, "-B", str(program), "--out", str(out / "overview.md"), *ranked]
    done = subprocess.run(command, capture_output=True, text=True, timeout=1800, env=quiet_environment())
    if done.returncode:
        raise Stopped("the overview failed", (done.stdout + done.stderr)[-600:])
    return {"phases": [r.split("=")[0] for r in ranked]}


def run_phase(pack, phase, out, args, record, budget, client, step, earlier):
    """Analysis, checker, review and ranking of one phase, in a stage of its own."""
    key = f"{phase}/inputs" if phase else "inputs"
    before = earlier.staged(key) if earlier else {}
    try:
        stage = sandbox.Stage(root=before.get("stage"))
    except (ValueError, FileExistsError) as error:
        raise Stopped("the stage of the run being resumed cannot be made again", str(error)) from error
    server = None
    try:
        if client[0] == "claude" and not args.replay:
            if not (found := shutil.which("claude")):
                raise Stopped("the agents' client, claude, is not on PATH")
            stage.add_tool(found, "claude")
        capture = [args.capture.resolve()] if args.capture else []
        sources = [p.resolve() for p in (args.framework_source, args.aiter_source) if p]
        places = stage_inputs(stage, pack, args.tree, capture, sources)
        indexed = index_contracts(stage)
        staged = tree_digest(stage.inputs / "evidence")
        if before and staged != before["digest"]:
            raise Stopped("the staged evidence differs from that of the run being resumed")
        step("inputs", digest=staged, contracts_index=indexed, stage=str(stage.root))
        server, socket = (None, None) if args.replay else model_socket(stage, budget)
        seconds = args.minutes * 60

        def ask(prompts, logs, answer, given=()):
            if args.replay:
                return replayed(args.replay, phase, logs, prompts)
            try:
                ran = agents.run_agents(
                    stage,
                    prompts,
                    socket,
                    out / logs,
                    answer,
                    seconds,
                    args.parallel,
                    client,
                    places=places,
                    given=given,
                    earlier=earlier.directory / phase / logs if earlier else None,
                )
            except agents.Changed as error:
                raise Stopped(str(error)) from error
            if earlier:
                for name, said in ran.items():
                    at = f"{phase}/{logs}/{name}" if phase else f"{logs}/{name}"
                    record["resumed"]["reused" if said.get("reused") else "ran"].append(at)
            spent(budget, f"{phase}/{logs}" if phase else logs)
            return ran

        ran = ask(pack.prompts, "logs/analysis", ANSWERS)
        if missing := [g for g, r in ran.items() if not answered(r)]:  # once more, from nothing
            ran_again = ask({f"{g}_again": pack.prompts[g] for g in missing}, "logs/analysis", ANSWERS)
            ran |= {g: ran_again[f"{g}_again"] | {"retried": True} for g in missing}
        ran = {g: ran[g] for g in pack.prompts}
        missing = [g for g, r in ran.items() if not answered(r)]
        step("analysis", agents=keep(ran, out / "answers", ANSWERS), no_answer=missing)
        if missing:
            raise Stopped(f"no answer of {', '.join(missing)}")
        code, said = merge(stage, out, pack.prompts)
        step("check", exit=code, said=said[-600:])
        if code:
            raise Stopped("the answers could not be merged")
        merged = json.loads((out / "merged/merged.json").read_text())
        checked, entries = reviewers_of(ask, pack, merged["questions"], "logs/review")
        by = {name: f"{name} {agents.MODEL}" for name in entries}
        reviews = {by[name]: list(held.values()) for name, held in entries.items()}
        first = confirm(stage, out / "merged/merged.json", out / "said", reviews, out / "reviewed_first.json")
        step("review", agents=keep(checked, out / "reviews", REVIEW), stands=tally(first))
        said = {key: (by[name], entry) for name, held in entries.items() for key, entry in held.items()}
        final = second_round(stage, pack, out, ask, first, said, step)
        (out / "reviewed.json").write_text(json.dumps(final, ensure_ascii=False, indent=1))
        step("reviewed", stands=tally(final))
        said_of = about(pack, phase, record, budget, args)
        (out / "about.json").write_text(json.dumps(said_of, ensure_ascii=False, indent=1))
        if args.rank:
            command = [sys.executable, "-B", str(args.rank), "--pack", str(stage.inputs / "evidence")]
            command += ["--merged", str(out / "reviewed.json"), "--out", str(out / "rank")]
            command += ["--about", str(out / "about.json"), "--tree", str(args.tree)]
            command += ["--compared", str(args.compared.resolve())] if args.compared else []
            env = quiet_environment()
            done = subprocess.run(command, capture_output=True, text=True, timeout=1800, env=env)
            step("rank", exit=done.returncode, said=(done.stdout + done.stderr)[-600:])
            if done.returncode:
                raise Stopped("the ranking failed")
    finally:
        if server:
            server.shutdown()
        stage.remove()


def arguments(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pack", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tree", required=True, type=Path, help="the AKLR tree you trust")
    parser.add_argument(
        "--capture", type=Path, help="the sample's directory: traces are read from nowhere else"
    )
    parser.add_argument(
        "--framework-source", type=Path, help="holds sglang/ or vllm/, where it is not in the sample"
    )
    parser.add_argument("--aiter-source", type=Path, help="holds aiter/, where it is not in the sample")
    parser.add_argument("--task", help="TASK.md, where it is not the pack's")
    parser.add_argument("--check", help="the checker's directory, where it is not this repository's")
    parser.add_argument("--prompts", help="the prompts' directory, where it is not the pack's")
    parser.add_argument("--rank", type=Path, help="rank.py --pack --merged --out --about --tree")
    parser.add_argument("--compared", type=Path, help="the errors of both kernels, for the ranking")
    parser.add_argument("--overview", type=Path, help="overview.py --out phase=ranked.json ...")
    parser.add_argument("--about", type=Path, help="JSON: more of what the report says it is of")
    parser.add_argument("--nature", default="assisted", choices=NATURES)
    parser.add_argument("--run-id", default=os.environ.get("GITHUB_RUN_ID", "local"))
    parser.add_argument(
        "--manual", action="append", default=[], help="one thing a person did to this run, as who: what"
    )
    parser.add_argument("--parallel", type=int, default=5)
    parser.add_argument("--minutes", type=int, default=60, help="of one agent")
    parser.add_argument(
        "--budget", type=Path, default=endpoint.LIMITS, help="what the whole run may spend (JSON)"
    )
    parser.add_argument("--resume", type=Path, help="the output of a run that stopped, to go on from")
    parser.add_argument("--replay", type=Path, help="recorded answers to read instead of asking a model")
    return parser.parse_args(argv)


def main(argv=None, client=agents.CLIENT):
    args = arguments(argv)
    args.tree = args.tree.resolve()
    if not (args.tree / "aklr").is_dir():
        raise SystemExit(f"{args.tree} is no AKLR tree: it has no aklr/")
    out = args.out.resolve()
    claim(out)
    confined(args.pack)
    phases = [
        (name, Pack(path, args.task, args.check or CHECKER, args.prompts))
        for name, path in phases_of(args.pack)
    ]
    sums = Path(args.pack) / "SHA256SUMS"
    record = {
        "model": "none: recorded answers" if args.replay else agents.MODEL,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "program": commit_of(Path(__file__).parent),
        "nature": args.nature,
        "run_id": args.run_id,
        "inputs": {
            "pack_sums": digest(sums) if sums.is_file() else None,
            "phases": {name or "all": pack.fingerprint() for name, pack in phases},
            "tree": commit_of(args.tree),
        },
        "manual_actions": people_did(args.manual, args.nature),
        "stages": {},
        "outcome": "started",
    }
    earlier = Earlier(args.resume) if args.resume else None
    if earlier:
        earlier.check(record)
        did_before = people_did(earlier.record["manual_actions"], earlier.record.get("nature"))
        record["manual_actions"] = did_before + record["manual_actions"]
        record["resumed"] = earlier.about() | {"reused": [], "ran": []}
    # A proxy that another process serves brings its own limits; the file's are for the one served here.
    if (given := os.environ.get("DISCOVER_MODEL_SOCKET")) and not args.replay:
        budget = endpoint.RemoteBudget(given)
    else:
        budget = endpoint.Budget.of(args.budget)
        if earlier:
            budget = endpoint.Budget.of(args.budget, earlier.used(budget.limits))
        budget.keep(out / LEDGER)

    def save():
        record["model_use"] = budget.report()
        (out / "run_record.json").write_text(json.dumps(record, ensure_ascii=False, indent=1))

    def stepper(phase):
        def step(name, **said):
            key = f"{phase}/{name}" if phase else name
            record["stages"][key] = {"at": time.strftime("%H:%M:%S"), **said}
            save()
            shown = json.dumps(said, ensure_ascii=False)[:300]
            print(f"[{record['stages'][key]['at']}] {key}: {shown}", flush=True)

        return step

    try:
        for name, pack in phases:
            run_phase(pack, name, out / name, args, record, budget, client, stepper(name), earlier)
        if args.overview and args.rank:
            stepper("")("overview", **overview(args.overview, out, phases))
        record["outcome"] = "done"
        return 0
    except Stopped as error:
        record["outcome"], record["stopped"] = f"stopped: {error}", error.why
        return 1
    except BaseException as error:
        record["outcome"] = f"stopped: {type(error).__name__}: {error}"[:600]
        record["stopped"] = (
            f"an unexpected error ({type(error).__name__}); the run's record on the runner has it"
        )
        raise
    finally:
        record["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        save()


if __name__ == "__main__":
    sys.exit(main())
