"""Is this sample complete, and are its versions the ones given? Nothing is filled in: what is missing stops it.

    python3 -B check.py <capture> --tree <AKLR tree> --aiter <dir> (--sglang <dir> | --vllm <dir>)
        [--phase prefill|decode]... [--aiter-stack stack|image] [--json check.json]

Exit 0: passed. Exit 3: refused; every problem and what would supply it is on stdout. Exit 2: called wrong.
A source directory is the one that holds the package (``sglang/``, ``aiter/``, ``vllm/``).
``--aiter-stack image`` is for a sample taken with the image's own AITER, which may have no plugin interface: that is
then accepted and written into the report. It is for retained regression samples and requests that say so.
"""

import argparse
import ast
import collections
import functools
import hashlib
import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import align  # noqa: E402
import capture  # noqa: E402
import parallel  # noqa: E402

EXIT_REFUSED = 3
# the step stages that are the phase's own; a draft model's steps ride along with them
STAGES = {"prefill": {"EXTEND", "CONTEXT", "MIXED"}, "decode": {"DECODE", "VERIFY", "GENERATION", "MIXED"}}
# a kernel at or over this part of a card's kernel time must be seen with a Python stack somewhere
HOT = 0.01
AITER_STACKS = ("stack", "image")
# said at the head of every report made from a sample whose AITER cannot ask AKLR
SWITCHES = ("AKLR_AITER_PLUGIN", "AITER_PLUGINS", "AKLR_DISABLE")
# AITER's "Route for <op> changed ...: <before> -> <after>" where AKLR is the provider after
ROUTED_TO_AKLR = re.compile(r"Route for \S+ changed at config generation .*-> .*'aklr'")
NO_PLUGIN_SAID = "this AITER has no plugin interface: AITER's own kernels cannot be taken over"


class Report:
    def __init__(self, aiter_stack="stack"):
        self.problems, self.waived, self.notes, self.facts = [], [], [], {}
        self.aiter_stack = aiter_stack

    def add(self, problem, what, how):
        row = {"id": problem, "what": what, "how": how}
        if problem == "aiter-no-plugin" and self.aiter_stack == "image":
            self.waived.append(row | {"said": NO_PLUGIN_SAID})
        elif row not in self.problems:
            self.problems.append(row)

    def document(self):
        return {
            "schema": "aklr-capture-check/1",
            "verdict": "refused" if self.problems else "pass",
            "aiter_stack": self.aiter_stack,
            "problems": self.problems,
            "waived": self.waived,
            "notes": self.notes,
            "facts": self.facts,
        }


def load_arg_coverage():
    spec = importlib.util.spec_from_file_location("aklr_arg_coverage", HERE / "coverage.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ARGS = load_arg_coverage()


def tree_digest(directory):
    """As benchmarks/workload/version.py records it in results.json."""
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            content = hashlib.sha256(path.read_bytes()).hexdigest()
            digest.update(f"{path.relative_to(directory)}\0{content}\n".encode())
    return digest.hexdigest()


def commit_of(tree):
    import subprocess

    done = subprocess.run(
        ["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return done.stdout.strip() if done.returncode == 0 and (tree / ".git").exists() else None


# ------------------------------------------------------------------------------------------------------- the recipe


def recipe_of(tree, workload_id):
    """What the tree's benchmarks define for a workload id, or a sentence saying why they do not."""
    import yaml

    parts = str(workload_id).split("/")
    at = tree / "benchmarks" / "e2e_perf"
    if len(parts) != 4 or not (at / "e2e.yaml").is_file():
        return f"the workload id is not <model>/<target>/<framework>/<workload>, or the tree has no {at}/e2e.yaml"
    model, target, framework, name = parts
    config = yaml.safe_load((at / "e2e.yaml").read_text())
    defined = (config.get("models") or {}).get(model)
    workload = next((w for w in config.get("workloads") or [] if w.get("id") == name), None)
    if not defined or not workload:
        return f"{at}/e2e.yaml defines no model {model} or no workload {name}"
    recipe = at / "recipes" / defined["family"] / target / framework / f"serving.{model}.json"
    if not recipe.is_file():
        return f"the tree has no recipe {recipe.relative_to(tree)}"
    said = json.loads(recipe.read_text())
    return {
        "framework": framework,
        "gpus": said["gpus"],
        "command": said["launch"]["command"],
        "env": said["launch"]["env"],
        "isl": workload["isl"],
        "osl": workload["osl"],
        "concurrency": defined["concurrency"],
        "file": str(recipe.relative_to(tree)),
    }


def served_model(tree, recipe):
    return json.loads((tree / recipe["file"]).read_text()).get("served_model_name")


def argument(command, flag):
    return (
        command[command.index(flag) + 1]
        if flag in command and command.index(flag) + 1 < len(command)
        else None
    )


# ------------------------------------------------------------------------------------------------------- the checks


def facts_or_why(path):
    """The trace's facts, or in words why it cannot be read."""
    try:
        return capture.facts_of(path)
    except capture.Unreadable as error:
        return str(error)


def read_all(report, sample, phases, traces=None, what="timed"):
    """{phase: {"timed": {rank: (path, Facts)}, "captures": [(path, Facts)]}} of what could be read."""
    out = {}
    for phase in phases:
        listed = (sample.traces if traces is None else traces).get(phase) or []
        held = out[phase] = {"timed": {}, "captures": []}
        if not listed:
            report.add(
                "no-trace",
                f"{phase}: no {what} trace is listed",
                "profile the phase again: one trace per rank with its steps",
            )
            continue
        there = [trace["path"] for trace in listed if trace["path"].is_file()]
        read = dict(zip(there, parallel.each(facts_or_why, there)))
        for trace in listed:
            path = trace["path"]
            name = path.name
            if not path.is_file():
                report.add(
                    "file-missing",
                    f"{phase}: {name} is listed and not there",
                    "copy the whole trace folder of the run; do not drop ranks",
                )
                continue
            # A copy compressed again has another size and the same content, so the size alone refuses nothing: a cut
            # file fails to decompress or parse, and a file missing events disagrees with the manifest's counts.
            if trace["bytes"] is not None and path.stat().st_size != trace["bytes"]:
                report.notes.append(
                    f"{name} is {path.stat().st_size} bytes, the manifest says {trace['bytes']}: "
                    "judged by its content"
                )
            facts = read[path]
            if isinstance(facts, str):
                report.add(
                    "file-cut",
                    f"{name} cannot be read whole: {facts}",
                    "download the file again, or profile again if the run wrote it that way",
                )
                continue
            if trace["kernels"] is not None and trace["kernels"] != facts.kernels:
                report.add(
                    "file-cut",
                    f"{name} holds {facts.kernels} GPU kernels, the manifest says {trace['kernels']}",
                    "use the trace the manifest was written for",
                )
            if trace["steps"] is not None:
                have = dict(collections.Counter(s[1] for s in facts.steps))
                if have != trace["steps"]:
                    report.add(
                        "steps",
                        f"{name} holds steps {have}, the manifest says {trace['steps']}",
                        "use the trace the manifest was written for",
                    )
            rank = facts.rank if facts.rank is not None else trace["rank"]
            if rank is None or (trace["rank"] is not None and trace["rank"] != rank):
                report.add(
                    "ranks",
                    f"{name}: its rank is {facts.rank}, the manifest says {trace['rank']}",
                    "profile again with one trace per rank and the distributed metadata",
                )
                continue
            if rank in held["timed"]:
                report.add("ranks", f"{phase}: two traces of rank {rank}", "keep the traces of one run only")
                continue
            held["timed"][rank] = (path, facts)
    return out


def check_ranks(report, phase, timed, recipe, files_name_the_rank=False):
    worlds = sorted({f.world for _, f in timed.values() if f.world is not None})
    if not timed:
        return
    if files_name_the_rank and not worlds and recipe:
        # no torch.distributed metadata: the rank is in the file's name, and the count is held against the recipe
        note = f"{phase}: the traces record no world size; the ranks in the file names are held against the recipe's cards"
        if note not in report.notes:
            report.notes.append(note)
        worlds = [recipe["gpus"]]
    elif len(worlds) != 1 or any(f.world is None for _, f in timed.values()):
        report.add(
            "ranks",
            f"{phase}: the traces do not agree on the number of ranks ({worlds or 'none recorded'})",
            "profile again: every trace needs distributedInfo.world_size of the same run",
        )
        return
    world = worlds[0]
    if missing := [r for r in range(world) if r not in timed]:
        report.add(
            "ranks",
            f"{phase}: rank(s) {missing} of {world} are not there",
            "copy every rank's trace of the run; profile again where one was not written",
        )
    if recipe and world != recipe["gpus"]:
        report.add(
            "recipe",
            f"{phase}: {world} ranks were profiled, the recipe serves on {recipe['gpus']} cards "
            f"({recipe['file']})",
            "give the workload id the server was really started with, or profile that workload",
        )


def check_steps(report, phase, timed, window):
    counts = {}
    for rank, (path, f) in timed.items():
        counts[rank] = dict(collections.Counter(s[1] for s in f.steps))
        own = sum(n for stage, n in counts[rank].items() if stage in STAGES[phase])
        if not own:
            report.add(
                "steps",
                f"{phase}: rank {rank} has no {'/'.join(sorted(STAGES[phase]))} step ({counts[rank]})",
                "profile the phase again while the load holds it",
            )
        elif window and own != window:
            report.add(
                "steps",
                f"{phase}: rank {rank} has {own} steps of the phase, {window} were asked for",
                "profile again: the window must complete",
            )
    if len({json.dumps(c, sort_keys=True) for c in counts.values()}) > 1:
        report.add(
            "steps",
            f"{phase}: the ranks hold different steps: {counts}",
            "profile again: all ranks must cover the same window",
        )


def check_stacks(report, phase, timed, captures):
    for rank, (path, f) in timed.items():
        if not f.with_stack or not f.python_events:
            report.add(
                "no-stacks",
                f"{phase}: {path.name} has no Python stacks",
                "profile with with_stack=true (the worker's profile command sets it)",
            )
        if not f.record_shapes or not f.shaped:
            report.add(
                "no-shapes", f"{phase}: {path.name} has no argument shapes", "profile with record_shapes=true"
            )
    for path, f in captures:
        if not f.python_events:
            report.add(
                "no-stacks",
                f"{path.name} (graph capture) has no Python stacks",
                "record the graphs' capture with stacks: --enable-profile-cuda-graph, with_stack=true",
            )


def check_kernel_records(report, traces):
    """Every kernel launched in the sampled steps has its GPU record. ``traces``: [(phase, rank, path, Facts)] of the
    timed and the with-stacks windows.

    A replayed graph may have no kernel because it has none: SGLang's piecewise prefill graphs have empty segments, and
    a graph may only copy. One graph is what steps of one kind, launching as many graphs, launch at one place among
    them. Where it has a kernel in any step of any rank, a replay of it without one has lost the record. Where it never
    has one, a replay that only copies is taken as such, and one with no record at all as an empty segment (which is
    said) if other graphs of those steps have kernels."""
    seen = set().union(*(f.graph_recorded for *_, f in traces))
    grouped = {key[:3] for key in seen if key}
    empty = set()
    for phase, rank, path, f in traces:
        if not f.kernels:
            report.add(
                "kernel-records",
                f"{phase}: rank {rank} records no GPU kernel at all ({path.name})",
                "profile again: the kernels of every card must be recorded",
            )
            continue
        vacant = {key for key in f.graph_unrecorded if key and key not in seen and key[:3] in grouped}
        empty |= vacant
        lost = collections.Counter({key: n for key, n in f.graph_unrecorded.items() if key not in vacant})
        lost.update({key: n for key, n in f.graph_copies.items() if key in seen})
        replays, launches = sum(lost.values()), sum(f.kernel_unrecorded.values())
        if replays or launches:
            stages = sorted({key[0] for key in [*lost, *f.kernel_unrecorded] if key})
            report.add(
                "kernel-records",
                f"{phase}: rank {rank}: {replays} graph replays and {launches} kernel launches have no GPU record, "
                f"where the same graph or a launched kernel must have one (steps: {', '.join(stages) or 'outside'}; "
                f"{path.name})",
                "profile again, with a shorter window if the profiler's buffer filled",
            )
    for stage, phase, launches, place in sorted(empty):
        report.notes.append(
            f"{phase}: graph launch {place + 1} of {launches} in {stage} steps has no kernel in any step of any "
            "rank: taken as an empty segment"
        )


def graph_capture(path):
    return ARGS.captured(path)


def replay_row(graphs, path):
    """(which of the graph captures a replay of this trace matched, coverage.py's row for it)."""
    events = ARGS.read(path)
    matched = set()
    for _, streams, _ in ARGS.replayed(ARGS.Launches(events)) if graphs else []:
        matched |= {i for i, c in enumerate(graphs) if c in ARGS.match(streams, graphs)[0]}
    return matched, ARGS.of_trace(path, graphs, events=events) | {"trace": path.name}


def check_graphs(report, phase, timed, captures, regression):
    """Every replay of a graph is matched, position by position, against the graph captures (coverage.py says how), and
    each rank's share of readable argument shapes is judged. A replay that matches none gives no stack and no shape and
    its time counts as not readable. Returns the captures some replay matched."""
    replayed = sum(f.graph_launches for _, f in timed.values())
    if replayed and not captures:
        report.add(
            "graph-capture",
            f"{phase}: the steps replay CUDA graphs and no capture of those graphs is there",
            "add the run's graph_capture_profile traces for the replayed batch sizes "
            "(SGLANG_GRAPH_BATCH_CAPTURE=1, --enable-profile-cuda-graph)",
        )
        return []
    graphs = parallel.each(graph_capture, [path for path, _ in captures]) if replayed else []
    matched, rows = set(), {}
    ranked = sorted(timed.items())
    read = parallel.each(functools.partial(replay_row, graphs), [path for _, (path, _) in ranked])
    for (rank, _), (hit, row) in zip(ranked, read):
        matched |= hit
        rows[rank] = row
    report.facts.setdefault("arg_coverage", {})[phase] = rows
    report.facts.setdefault("graphs", {})[phase] = [
        {
            "capture": c["file"],
            "launches": len(c["names"]),
            "matched_by_a_replay": i in matched,
            "problem": c["problem"],
            "positions_with_varying_shape": sum(map(len, ARGS.varying_shapes(c).values())),
            "names_with_varying_shape": ARGS.varying_shapes(c),
        }
        for i, c in enumerate(graphs)
    ]
    for rank, row in rows.items():
        unmatched = "; ".join(
            f"{u['replays']} replays of {u['kernels']} kernels: {u['why']}"
            for u in row["graphs"]["unmatched"][:3]
        )
        if unmatched:
            report.notes.append(
                f"{phase} rank {rank}: graph replays without a capture, counted as not readable: {unmatched}"
            )
        if row["share"] is None or row["share"] >= ARGS.NEEDED:
            continue
        lacking = ", ".join(f"{n[:70]} {s:.1%}" for n, s in list(row["lacking_share_of_native"].items())[:4])
        said = (
            f"{phase}: rank {rank}: {row['share']:.2%} of the kernel time AKLR did not dispatch has readable "
            f"argument shapes and types, {ARGS.NEEDED:.0%} is needed; largest lacking: {lacking}"
            + (f"; {unmatched}" if unmatched else "")
        )
        if regression:
            report.notes.append(f"a regression sample, recorded and not held: {said}")
        else:
            report.add(
                "arg-coverage",
                said,
                "record the shapes (the TraceLens shape tool) and the graphs' capture of "
                "the same run, then sample again",
            )
    return [captures[i] for i in sorted(matched)]


def check_hot_stacks(report, phase, timed, captures):
    stacked = set().union(*[f.stacked for _, f in [*timed.values(), *captures]] or [set()])
    bare = {}
    for rank, (path, f) in timed.items():
        total = sum(f.time_us.values())
        for name, us in f.time_us.items():
            if total and us / total >= HOT and name not in stacked:
                bare[name] = max(bare.get(name, 0.0), us / total)
    for name, share in sorted(bare.items(), key=lambda x: -x[1]):
        report.add(
            "no-stack-for-kernel",
            f"{phase}: {share:.1%} of a card's kernel time is {name[:90]} and no launch "
            "of it has a Python stack",
            "add the graph capture traces that launch it, or profile with stacks",
        )


def check_recipe(report, phase, timed, sample, recipe):
    if not recipe or not timed:
        return
    steps = [s for _, f in timed.values() for s in f.steps]
    if other := {s[4] for s in steps} - {recipe["framework"]}:
        report.add(
            "recipe",
            f"{phase}: the steps are {sorted(other)}'s, the workload is served by {recipe['framework']}",
            "give the workload id the server was really started with",
        )
    held = sample.requests_in_flight
    if held is None:
        report.add(
            "recipe",
            f"{phase}: the sample does not say how many requests were in flight",
            "record requests_in_flight (the worker's manifest does)",
        )
    else:
        if held not in recipe["concurrency"]:
            report.add(
                "recipe",
                f"{phase}: {held} requests in flight, the workload's concurrencies are "
                f"{recipe['concurrency']}",
                "profile at one of the workload's concurrencies",
            )
        if most := max((s[2] for s in steps if s[1] != "IDLE"), default=0):
            if most > held:
                report.add(
                    "recipe",
                    f"{phase}: a step holds {most} requests, only {held} were to be in flight",
                    "the sample is of another load: give its real workload and concurrency",
                )
    if wide := [s for s in steps if s[1] in ("EXTEND", "CONTEXT") and s[3] > s[2] * recipe["isl"]]:
        report.add(
            "recipe",
            f"{phase}: a prefill step holds {wide[0][3]} tokens in {wide[0][2]} requests, the "
            f"workload's input is {recipe['isl']} tokens",
            "give the workload that was really sent",
        )
    drafts = any(s[1] == "DRAFT" for s in steps) or any(f.draft_spans for _, f in timed.values())
    speculative = argument(recipe["command"], "--speculative-algorithm")
    if phase == "decode" and recipe["framework"] == "sglang" and drafts != bool(speculative):
        report.add(
            "recipe",
            f"decode: the recipe {'has' if speculative else 'has no'} speculative decoding and the "
            f"steps {'have none' if speculative else 'draft'}",
            "give the recipe that was really used",
        )
    if recipe["framework"] == "sglang":
        graphs = sum(f.graph_launches for _, f in timed.values())
        if (
            phase == "prefill"
            and argument(recipe["command"], "--cuda-graph-backend-prefill") == "disabled"
            and graphs
        ):
            report.add(
                "recipe",
                "prefill: the recipe disables prefill graphs and the steps replay graphs",
                "give the recipe that was really used",
            )
        if phase == "decode" and "--disable-cuda-graph" not in recipe["command"] and not graphs:
            report.add(
                "recipe",
                "decode: the recipe runs decode as CUDA graphs and no step replays one",
                "give the recipe that was really used, or profile with the graphs on",
            )


def check_windows(report, sample, phases):
    """The eager capture: both windows of every phase, all of one unrestarted server, each pair under one load."""
    windows = sample.eager["windows"]
    again = "capture all windows again on one server that is not restarted, each pair under one load"
    for phase in phases:
        for kind in ("timed", "stacks"):
            if (phase, kind) not in windows:
                report.add("windows", f"{phase}: no {kind} window is marked used", again)
    servers = set()
    for window in windows.values():
        found = tuple(
            sorted((p.get("pid"), p.get("started_epoch")) for p in window.get("server_processes") or [])
        )
        if not found or any(None in process for process in found):
            report.add(
                "windows",
                f"{window.get('window')}: the server's process ids and start times are not recorded",
                again,
            )
        servers.add(found)
    if len(servers) > 1:
        report.add(
            "windows", "the windows are not of one server process: process ids or start times differ", again
        )
    for phase in phases:
        pair = [windows.get((phase, kind)) for kind in ("timed", "stacks")]
        if not all(pair):
            continue
        if not pair[0].get("load"):
            report.add("windows", f"{phase}: the timed window does not record its load", again)
        for key in ("load", "prompt_tokens"):
            if pair[0].get(key) != pair[1].get(key):
                report.add("windows", f"{phase}: the two windows record different {key}", again)


def check_eager(report, phase, sample, timed, evidence, recipe, regression):
    """The window with stacks and shapes speaks for the timing window: launch by launch, then by readable arguments."""
    for path, f in timed.values():
        if f.python_events:
            report.add(
                "windows",
                f"{phase}: {path.name}, the timing window, was recorded with Python stacks, which "
                "lengthen the step",
                "record the timing window with with_stack off",
            )
    if any(f.graph_launches for _, f in [*timed.values(), *evidence.values()]):
        report.add(
            "windows",
            f"{phase}: the capture is said to be eager and its steps replay graphs",
            "serve eager for this capture: replayed graph kernels carry no grid",
        )
    if phase == "prefill" and recipe and sample.eager["prefill"].get("prompt_tokens") != recipe["isl"]:
        report.add(
            "recipe",
            f"prefill: the windows' requests are {sample.eager['prefill'].get('prompt_tokens')} "
            f"tokens, the workload's input is {recipe['isl']}",
            "send the workload's input length",
        )
    if phase == "prefill":
        report.notes.append(
            "prefill: the requests were single, one after the other on an idle server, not a loaded "
            "server's mixed batch"
        )
    if not timed or set(timed) != set(evidence):
        report.add(
            "ranks",
            f"{phase}: the two windows hold ranks {sorted(timed)} and {sorted(evidence)}",
            "capture every rank in both windows",
        )
        return
    speaking = {}
    problems, facts = align.judge(
        {r: capture.read_events(p)[0] for r, (p, _) in timed.items()},
        {r: capture.read_events(p)[0] for r, (p, _) in evidence.items()},
        speaking,
    )
    report.facts.setdefault("alignment", {})[phase] = facts
    for what, how in problems:
        report.add("alignment", f"{phase}: {what}", how)
    rows = report.facts.setdefault("arg_coverage", {}).setdefault(phase, {})
    report.facts.setdefault("graphs", {})[phase] = []
    for rank, (path, _) in sorted(evidence.items()):
        if rank not in speaking:
            continue
        row = rows[rank] = ARGS.of_trace(path, only=speaking[rank]) | {
            "trace": path.name,
            "of": "matched launches",
        }
        row["timing_share_matched"] = facts["ranks"][rank]["matched_share"]
        if row["share"] is None or row["share"] >= ARGS.NEEDED:
            continue
        lacking = ", ".join(f"{n[:70]} {s:.1%}" for n, s in list(row["lacking_share_of_native"].items())[:4])
        said = (
            f"{phase}: rank {rank}: {row['share']:.2%} of the matched kernel time AKLR did not dispatch has "
            f"readable argument shapes and types, {ARGS.NEEDED:.0%} is needed; largest lacking: {lacking}"
        )
        if regression:
            report.notes.append(f"a regression sample, recorded and not held: {said}")
        else:
            report.add(
                "arg-coverage", said, "record the shapes (the TraceLens shape tool) in the window with stacks"
            )


def commit_holds_no_measured(tree):
    """The tree is a checkout of a commit that has no measured/ at all, so no server of it read measured values."""
    import subprocess

    if not commit_of(tree):
        return False
    done = subprocess.run(
        ["git", "-C", str(tree), "ls-tree", "--name-only", "HEAD", "--", "measured"],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.returncode == 0 and not done.stdout.strip()


def check_measured(report, sample, tree):
    measured = tree / "measured" / "schemas"
    files = sorted(measured.rglob("*.json")) if measured.is_dir() else []
    if not files and not measured.exists() and commit_holds_no_measured(tree):
        report.notes.append("the tree's commit holds no measured/: the committed schemas alone were read")
        report.facts["measured_files"] = 0
        return
    if not files:
        report.add(
            "measured",
            f"the tree has no measured/schemas to read over the committed schemas ({tree})",
            "use a checkout that holds measured/ (a full checkout of main), of the sampled commit",
        )
        return
    if alone := [
        str(p.relative_to(measured)) for p in files if not (tree / p.relative_to(measured)).is_file()
    ]:
        report.add(
            "measured",
            f"{len(alone)} measured schema(s) have no committed schema in this tree, e.g. {alone[0]}",
            "measured/ and aklr/ are of different commits: check the tree out whole",
        )
    report.facts["measured_files"] = len(files)


def check_recorded(report, sample, tree):
    """What the run itself wrote down about the AKLR it served."""
    if not sample.results:
        report.notes.append(
            "the sample has no results.json: the AKLR tree is told by the frames and kernels alone"
        )
        return
    for label, version in (sample.results.get("versions") or {}).items():
        said, have = version.get("aklr_digest"), tree_digest(tree / "aklr")
        if said and said != have:
            report.add(
                "tree",
                f"the server loaded another AKLR tree: version {label} recorded commit "
                f"{version.get('aklr_sha')}, the given tree is {commit_of(tree)}",
                "check out the recorded commit (and its uncommitted changes)",
            )
        said = version.get("measured_digest")
        if said and said != tree_digest(tree / "measured" / "schemas"):
            report.add(
                "measured",
                f"version {label} was served with other measured schemas than the tree's",
                "give the tree whose measured/schemas the server read",
            )


def aiter_said(process):
    """(AITER has its plugin interface, AKLR is an enabled provider) as a served process says it, from either form of the
    record: the probe's own ("aiter") or the summary the dependency check writes ("plugin"). (None, False): it says
    nothing, as does a process that lists what it imported and no AITER among it, whatever else it writes."""
    if isinstance(imports := process.get("imports"), dict):
        # one that is installed and was not imported is listed with its version and without a file
        aiter = imports.get("amd-aiter") or {"file": None}
        if not aiter.get("file", "not said"):
            return None, False
    if isinstance(said := process.get("aiter"), dict):
        return said.get("interface"), "aklr" in (said.get("enabled") or [])
    if isinstance(said := process.get("plugin"), dict) and "aiter_interface" in said:
        return said["aiter_interface"], bool(said.get("provider_registered"))
    return None, False


def stated_processes(sample):
    """What served processes said of themselves: the dependency check's record, where the run kept it, and the process
    record's processes/process.<pid>.json. Each is marked with the record it is from."""
    out = []
    for path in sorted(sample.root.glob("**/preflight/runtime_check.json")):
        for process in json.loads(path.read_text()).get("processes") or []:
            out.append(process | {"record": "preflight/runtime_check.json"})
    for path in sorted(sample.root.glob("processes/process.*.json")):
        out.append(json.loads(path.read_text()) | {"record": "processes/process.*.json"})
    return out


def check_runtime(report, sample):
    """What the served processes themselves said they imported."""
    try:
        processes = stated_processes(sample)
    except (OSError, ValueError, TypeError, AttributeError) as error:
        report.add(
            "runtime-record",
            f"a record of the served processes cannot be read: {type(error).__name__}: {error}"[:300],
            "copy it again",
        )
        return []
    if not processes:
        return []
    imports = {}
    for process in processes:
        for name, said in (process.get("imports") or {}).items():
            # a helper that never imported it names no commit: that is not another installation
            if not (said.get("commit") or said.get("file") or process.get("model_process")):
                continue
            imports.setdefault(name, set()).add((said.get("version"), said.get("commit")))
    report.facts["imported_by_the_server"] = {k: sorted(map(list, v), key=str) for k, v in imports.items()}
    if any(
        aiter_said(p)[0] is False
        and "amd-aiter" in (p.get("imports") or {})
        and (p["imports"]["amd-aiter"] or {}).get("file")
        for p in processes
    ):
        report.add(
            "aiter-no-plugin",
            "the served processes imported an AITER with no plugin interface (their own record says so)",
            "serve with the stack's AITER, or say the image's AITER is meant (aiter_stack: \"image\")",
        )
    for name, found_versions in imports.items():
        if len(found_versions) > 1:
            report.add(
                "runtime-record",
                f"the served processes imported different {name}: {sorted(found_versions, key=str)}",
                "serve all ranks from one installation and profile again",
            )
    return processes


def check_readable(report, tree):
    """Every file of the tree the pack reads for a decision parses: a broken one would drop out of it silently."""
    broken = []
    for directory in (tree / "aklr", tree / "measured"):
        for path in sorted(directory.rglob("*")):
            try:
                if path.suffix == ".json":
                    json.loads(path.read_text())
                elif path.suffix == ".py" and "plugins" in path.parts:
                    ast.parse(path.read_text())
            except (OSError, ValueError, SyntaxError) as error:
                broken.append(f"{path.relative_to(tree)} ({type(error).__name__})")
    if broken:
        report.add(
            "tree",
            f"{len(broken)} files of the tree cannot be read, e.g. {', '.join(broken[:3])}",
            "check the tree out again",
        )


def same_commit(one, other):
    return bool(one and other) and (one.startswith(other) or other.startswith(one))


def check_served_aklr(report, processes, tree_commit):
    """Whether the served processes' own record shows the plugin loaded from the tree's commit in every model process:
    then a sample in which AKLR served nothing, and so has no AKLR frame, still says which AKLR ran."""
    models = [x for x in processes if x.get("model_process")]
    commits = [((x.get("imports") or {}).get("aklr") or {}).get("commit") for x in models]
    if other := sorted({c for c in commits if c and tree_commit and not same_commit(c, tree_commit)}):
        report.add(
            "version-aklr",
            f"the served processes imported AKLR of commit {other[0]}, the tree is {tree_commit[:12]}",
            "check out the commit the server ran",
        )
    return (
        bool(models)
        and all(same_commit(c, tree_commit) for c in commits)
        and all((x.get("plugin") or {}).get("registered") for x in models)
    )


def has_plugin(aiter):
    root = Path(aiter) / "aiter"
    return (root / "plugin").is_dir() or (root / "plugin.py").is_file()


def switch_records(sample, processes):
    """[(record, {switch: value, None for unset})]. A record holds a switch only where it can tell its value."""
    out = []
    manifest = sample.root / "manifest.json"
    if manifest.is_file():
        said = json.loads(manifest.read_text()).get("switches")
        if isinstance(said, dict):
            out.append(("manifest.json", {k: said[k] for k in SWITCHES if k in said}))
    for process in processes:
        if isinstance(env := process.get("env"), dict):  # every AKLR_* of the process: absent is unset
            record = process.get("record", "preflight/runtime_check.json")
            out.append((record, {k: env.get(k) for k in SWITCHES}))
    for version in ((sample.results or {}).get("versions") or {}).values():
        if env := (version.get("launch") or {}).get("env"):  # what the launch added: absent says nothing
            out.append(("results.json", {k: env[k] for k in SWITCHES if k in env}))
    return out


def check_switch(report, sample, processes, aiter):
    """Whether AITER's plugin interface was on for AKLR in the sampled processes, from their own records alone."""
    if aiter is None or not (Path(aiter) / "aiter").is_dir():
        return
    models = [x for x in processes if x.get("model_process")] or processes
    stated = {interface for interface, _ in map(aiter_said, models) if interface is not None}
    if stated - {has_plugin(aiter)}:
        report.add(
            "aiter-source",
            f"a served process says that the AITER it imported has {'no ' if has_plugin(aiter) else 'a '}plugin interface, "
            f"and the given AITER source has {'one' if has_plugin(aiter) else 'none'}",
            "give the source of the AITER that the server imported: nothing is concluded from another version's",
        )
        return
    if not has_plugin(aiter):
        report.facts["aiter_switch"] = {
            "interface": False,
            "mode": None,
            "on_eager": False,
            "on_in_decode_capture": False,
            "records": [],
        }
        return
    records = switch_records(sample, processes)
    values = {}
    for name in SWITCHES:
        said = {(record, held[name]) for record, held in records if name in held}
        if len({"0" if v is None and name != "AITER_PLUGINS" else v for _, v in said}) > 1:
            report.add(
                "plugin-switch",
                f"the records of {name} disagree: {sorted(said, key=str)}",
                "profile again with one launch environment for the server and its records",
            )
            return
        if said:
            values[name] = next(iter(said))[1]
    if not any("AKLR_AITER_PLUGIN" in held for _, held in records):
        report.add(
            "plugin-switch",
            "no record says what AKLR_AITER_PLUGIN was in the sampled server",
            'keep server/preflight/runtime_check.json, or record manifest.json "switches" at sampling time',
        )
        return
    mode = values.get("AKLR_AITER_PLUGIN") or "0"
    killed = (
        str(values.get("AITER_PLUGINS") or "1").strip().lower() in ("0", "false", "no", "off")
        or values.get("AKLR_DISABLE") == "1"
    )
    stated = {enabled for interface, enabled in map(aiter_said, models) if interface}
    logs = sorted(sample.root.glob("**/server.log"))
    routed = 0
    for path in logs:
        with path.open(errors="replace") as lines:
            routed += sum(1 for line in lines if ROUTED_TO_AKLR.search(line))
    on = mode == "1" and not killed
    basis = [*dict.fromkeys(record for record, held in records if "AKLR_AITER_PLUGIN" in held)]
    if not stated and not logs:
        report.add(
            "plugin-switch",
            "nothing of the served process itself (preflight/runtime_check.json, processes/, server.log) "
            "to hold AKLR_AITER_PLUGIN against",
            "keep the run's server folder with the sample",
        )
    elif on and stated and stated != {True}:
        report.add(
            "plugin-switch",
            "AKLR_AITER_PLUGIN=1, and a model process says AKLR is not an enabled provider",
            "the plugin did not come up in every rank: fix the server and profile again",
        )
    elif on and not stated and not routed:
        report.add(
            "plugin-switch",
            "AKLR_AITER_PLUGIN=1, and neither a model process's own statement nor a route line "
            "in server.log confirms it",
            "sample with the process record (profile --keep-sources) or keep the run's dependency record",
        )
    elif not on and True in stated:
        report.add(
            "plugin-switch",
            f"AKLR_AITER_PLUGIN={mode}{' with a kill switch set' if killed else ''}, and a model "
            "process says AKLR is an enabled provider",
            "profile again with one setting",
        )
    elif (mode == "0" or killed) and routed:
        report.add(
            "plugin-switch",
            f"the switches say off, and server.log has {routed} route changes to AKLR",
            "the server log is of another run, or the switches are wrong: profile again",
        )
    else:
        basis += ["the process's own provider list"] * bool(stated) + ["server.log"] * bool(logs)
        report.facts["aiter_switch"] = {
            "interface": True,
            "mode": "0" if killed else mode,
            "on_eager": on,
            "on_in_decode_capture": on or (mode == "capture" and not killed),
            "records": basis,
        }


def function_spans(path):
    out = collections.defaultdict(list)
    try:
        tree = ast.parse(path.read_text(errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return out
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            resumes = isinstance(node, ast.AsyncFunctionDef) or any(
                isinstance(x, (ast.Yield, ast.YieldFrom, ast.Await)) for x in ast.walk(node)
            )
            out[node.name].append((first, node.lineno, node.end_lineno, resumes))
    return out


def check_frames(report, package, frames, root):
    """Every frame of a package must be at the first line of a function of its name in the given source; inside the
    body only for a generator or a function that was already running when the trace began."""
    mine = {(rel, line, fn): late for (p, rel, line, fn), late in frames.items() if p == package}
    if not mine:
        report.add(
            f"version-{package}",
            f"no frame of {package} is in the sample, so nothing says which version ran",
            f"profile with stacks while {package} code runs, or record its version",
        )
        return
    if root is None:
        report.add(
            f"version-{package}",
            f"the sample runs {package} and no source of it was given",
            f"pass --{package} with the source of the version the server ran",
        )
        return
    parsed, wrong = {}, []
    for (rel, line, function), late in sorted(mine.items()):
        path = Path(root) / rel
        if path not in parsed:
            parsed[path] = function_spans(path)
        held = parsed[path].get(function.split(".")[-1], [])
        if any(line in (first, at) for first, at, _, _ in held):
            continue
        inside = [(end - first, resumes) for first, _, end, resumes in held if first <= line <= end]
        if inside and (min(inside)[1] or not late):
            continue
        wrong.append(f"{rel}:{line} {function}")
    report.facts[f"frames_{package}"] = {"distinct": len(mine), "wrong": len(wrong), "root": str(root)}
    if wrong:
        report.add(
            f"version-{package}",
            f"{len(wrong)} of {len(mine)} distinct {package} frames are not where the "
            f"given source has that function, e.g. {'; '.join(wrong[:3])}",
            f"give the source of the {package} that the sampled server ran (its image or stack.json version)",
        )


def kernel_hashes(tree):
    """{the hash AKLR names a kernel package by: a schema that holds the kernel}, of committed and measured schemas."""
    out = {}
    for base in (tree / "aklr", tree / "measured" / "schemas" / "aklr"):
        for path in base.rglob("*.json"):
            if "impls" not in path.parts:
                continue
            try:
                kernel = json.loads(path.read_text()).get("kernel") or {}
                sources = [
                    [s["path"], s["content"] if "content" in s else (path.parent / s["path"]).read_text()]
                    for s in kernel["sources"]
                ]
                text = json.dumps(
                    {"entry_point": kernel["entry_point"], "sources": sources},
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
            except (OSError, ValueError, KeyError, TypeError):
                continue
            out[hashlib.sha256(text.encode()).hexdigest()[:16]] = str(path.relative_to(tree))
    return out


def check_kernel_contents(report, facts, tree):
    ran = set().union(*[f.hashes for f in facts] or [set()])
    have = kernel_hashes(tree) if ran else {}
    report.facts["aklr_kernel_packages"] = {"ran": len(ran), "in_tree": len(ran & set(have))}
    if missing := sorted(ran - set(have)):
        report.add(
            "tree",
            f"{len(missing)} of {len(ran)} AKLR kernels that ran are not in the tree by their source "
            f"hash, e.g. {', '.join(missing[:3])}",
            "the tree is another commit than the server's: check out the sampled one",
        )


def check_dispatched(report, phase_traces, tree, roots):
    """Every kernel that ran through AKLR's dispatcher must be written by a schema of a contract its caller can call."""
    import evidence_pack as ev

    sources = {k: ev.Source(k, v) for k, v in roots.items() if v}
    sources["aklr"] = ev.Source("aklr", tree)
    stacks, seen = collections.defaultdict(dict), set()
    for path in phase_traces:
        found, _ = ev.launches_of(str(path), sources, seen)
        ev.merge_stacks(stacks, found)
    names = sorted(stacks)
    plain = ev.find.demangle(names)
    with tempfile.TemporaryDirectory(prefix="check_tree_") as temp:
        root = Path(temp)
        ev.overlay(tree, root)
        contracts = ev.fit.contracts_of(root)
        binder = ev.binding.Binder(root)
        declared = binder.declared()
        binder.close()
        if binder.broken:
            report.add(
                "tree",
                f"the tree's AKLR does not load: {binder.broken}",
                "install what the tree's aklr imports (torch and its pyproject.toml dependencies)",
            )
            return
        walker = ev.routes.Tree(root, set(contracts) | set(declared))
        lost = []
        total = 0
        for name in names:
            found = ev.dispatched_source(
                root, walker, contracts, list(stacks[name].values()), name, plain.get(name, name)
            )
            if found:
                total += 1
                if not found["written_by_count"] and not found["library_kernel"]:
                    lost.append(plain.get(name, name)[:60])
    report.facts["dispatched_kernels"] = {"seen": total, "without_source": len(lost)}
    if lost:
        report.add(
            "tree",
            f"{len(lost)} of {total} kernels that ran through AKLR's dispatcher have no source in the "
            f"tree, e.g. {', '.join(lost[:3])}",
            "the tree is another commit than the server's: check out the sampled one",
        )


def launch_env(sample, recipe):
    """AKLR's switches of the served process: what the run recorded, else what the recipe's AKLR-on arm sets."""
    for version in ((sample.results or {}).get("versions") or {}).values():
        if env := (version.get("launch") or {}).get("env"):
            return env, "results.json"
    framework = (recipe or {}).get("framework")
    plugin = f"AKLR_{framework.upper()}_PLUGIN" if framework in capture.FRAMEWORKS else None
    env = dict((recipe or {}).get("env") or {})
    if plugin:
        env = {plugin: "1", "AKLR_AITER_PLUGIN": "1", "AKLR_DISABLE": "0"} | env
    return env, "the recipe with AKLR on (the run recorded no launch)"


def check_plugins(report, sample, recipe, facts, aiter, loaded):
    if not recipe:
        return
    env, basis = launch_env(sample, recipe)
    if env.get("AKLR_DISABLE") == "1":
        report.add("plugin", f"AKLR was off in the sampled server ({basis})", "profile with AKLR on")
        return
    framework = recipe["framework"]
    hooked = any(
        p == "aklr" and rel.startswith(f"aklr/plugins/{framework}/")
        for f in facts
        for p, rel, _, _ in f.frames
    )
    if not hooked and not loaded:
        report.add(
            "plugin",
            f"no frame of AKLR's {framework} plugin is on any stack: the plugin was not loaded",
            f"start the server with the AKLR plugin on (AKLR_{framework.upper()}_PLUGIN=1) and profile again",
        )
    if env.get("AKLR_AITER_PLUGIN") in ("1", "capture") and aiter is not None:
        if (Path(aiter) / "aiter").is_dir() and not has_plugin(aiter):
            report.add(
                "aiter-no-plugin",
                "the sampled AITER has no plugin interface (aiter.plugin): AKLR's AITER "
                "provider was never asked, so no AITER kernel could be taken over",
                "serve with an AITER that has aiter.plugin (the stack.json version); where the request says it is "
                'the image\'s AITER on purpose, say so (aiter_stack: "image"), which is written into the pack',
            )


def note_recorded_tree(report, sample, tree):
    """sources.json may record the tree the sampling machine served ({"tree": {"path": ..., "commit": ...}}). It is a
    record: the tree read is the caller's, and another commit is only said."""
    try:
        said = json.loads((sample.root / "sources.json").read_text())["tree"]["commit"]
    except (OSError, ValueError, KeyError, TypeError):
        return
    if said != (given := commit_of(tree)):
        report.notes.append(
            f"sources.json records AKLR commit {str(said)[:80]!r}; the tree given is at {given}"
        )


def note_client(report, sample):
    import times

    said = times.client_metrics(sample.root)
    report.facts["client_metrics"] = said and said["source"]
    if not said:
        report.notes.append(
            "no client metrics (TTFT, TPOT): the part of a request's time each phase takes is left out"
        )


def run(folder, tree, roots, phases=None, aiter_stack="stack", regression=False):
    """The report of one sample. ``roots``: {"sglang" or "vllm": dir, "aiter": dir}."""
    report = Report(aiter_stack)
    tree = Path(tree).resolve()
    try:
        sample = capture.load(folder)
    except capture.Unreadable as error:
        report.add(
            "layout", str(error), "give the profile command's output folder (manifest.json and traces/)"
        )
        return report, None
    if not (tree / "aklr" / "core").is_dir():
        report.add("tree", f"{tree} is no AKLR checkout", "give the checkout of the sampled commit")
        return report, sample
    for name, root in roots.items():
        if root and (link := capture.leaving(folder, root)):
            report.add(
                "sample-unusable",
                f"the {name} sources lie in the sample and {link} leads outside it: not read",
                "copy the sources into the sample as files, or give a directory of your own outside it",
            )
            return report, sample
    note_recorded_tree(report, sample, tree)
    for name, root in roots.items():
        if root and not (Path(root) / name).is_dir():
            report.add(
                f"version-{name}",
                f"{root} holds no {name}/ package",
                f"give the directory that holds {name}/",
            )

    recipe = recipe_of(tree, sample.workload) if sample.workload else "the sample names no workload"
    if isinstance(recipe, str):
        report.add(
            "recipe", recipe, "record the workload id the server was started for (the worker's manifest does)"
        )
        recipe = None
    phases = list(phases or sorted(set(sample.traces) | set(sample.window_steps)))
    if unknown := [p for p in phases if p not in capture.PHASES]:
        report.add("layout", f"unknown phase(s) {unknown}", "phases are prefill and decode")
        phases = [p for p in phases if p in capture.PHASES]
    if not phases:
        report.add("no-trace", "the sample lists no trace at all", "profile again")
    report.facts |= {
        "layout": sample.layout,
        "workload": sample.workload,
        "phases": phases,
        "requests_in_flight": sample.requests_in_flight,
        "aklr_commit": commit_of(tree),
    }
    framework = recipe["framework"] if recipe else ("vllm" if roots.get("vllm") else "sglang")
    eager = sample.layout == "eager"
    if not eager and any(sample.root.glob("route_attrs/route_attrs.*.json")):
        report.notes.append(
            "the sampled windows had the route record on: their kernel times carry its cost, which is not measured"
        )
    if framework == "vllm" and not eager:
        report.add(
            "framework",
            "a vLLM sample is read from the eager two-window capture alone: a replayed graph's "
            "kernels carry neither stacks nor shapes",
            "capture again, eager, in two windows",
        )
    if eager:
        report.notes.append(
            "eager capture: kernel times and step times from the window without stacks, stacks and "
            "shapes from the window with them"
        )
        if framework == "vllm":
            report.notes.append(
                "the vLLM reading of samples has been verified on one real two-window capture, a single card's "
                "prefill: not its decode, nor more cards"
            )
        check_windows(report, sample, phases)

    held = read_all(report, sample, phases)
    stacks = read_all(report, sample, phases, sample.evidence, "with-stacks") if eager else {}
    windows = [(phase, by) for held_by in (held, stacks) for phase, by in held_by.items()]
    check_kernel_records(
        report, [(phase, rank, path, f) for phase, by in windows for rank, (path, f) in by["timed"].items()]
    )
    for phase in phases:
        timed = held[phase]["timed"]
        batches = {s[2] for _, f in timed.values() for s in f.steps}
        if any(f.graph_launches for _, f in timed.values()):
            for path in capture.captures_for(sample, phase, batches):
                if not path.is_file():
                    report.add(
                        "graph-capture",
                        f"{phase}: graph capture {path.name} is listed and not there",
                        "copy the run's graph_capture_profile folder",
                    )
                    continue
                try:
                    held[phase]["captures"].append((path, capture.facts_of(path)))
                except capture.Unreadable as error:
                    report.add(
                        "file-cut", f"{path.name} cannot be read whole: {error}", "download the file again"
                    )
        captures = held[phase]["captures"]
        check_ranks(report, phase, timed, recipe, eager)
        check_steps(report, phase, timed, sample.window_steps.get(phase))
        if eager:
            evidence = stacks[phase]["timed"]
            check_ranks(report, phase, evidence, recipe, eager)
            check_steps(report, phase, evidence, sample.window_steps.get(phase))
            check_stacks(report, phase, evidence, [])
            check_eager(report, phase, sample, timed, evidence, recipe, regression)
            held[phase]["replayed"], held[phase]["evidence"] = [], evidence
            check_hot_stacks(report, phase, timed, list(evidence.values()))
        else:
            check_stacks(report, phase, timed, captures)
            held[phase]["replayed"], held[phase]["evidence"] = (
                check_graphs(report, phase, timed, captures, regression),
                {},
            )
            check_hot_stacks(report, phase, timed, held[phase]["replayed"])
        check_recipe(report, phase, timed, sample, recipe)

    facts = [
        f
        for p in phases
        for _, f in [*held[p]["timed"].values(), *held[p]["replayed"], *held[p]["evidence"].values()]
    ]
    frames = {}
    for f in facts:
        for key, late in f.frames.items():
            frames[key] = frames.get(key, False) or late
    check_readable(report, tree)
    check_measured(report, sample, tree)
    check_recorded(report, sample, tree)
    processes = check_runtime(report, sample)
    check_switch(report, sample, processes, roots.get("aiter"))
    loaded = check_served_aklr(report, processes, report.facts.get("aklr_commit"))
    if facts and any(f.python_events for f in facts):
        for package in dict.fromkeys([framework, "aiter", "aklr"]):
            if package == "aklr" and loaded and not any(p == "aklr" for p, _, _, _ in frames):
                report.notes.append(
                    "AKLR served nothing of this load: its version is told by the served processes' "
                    "record alone"
                )
                continue
            check_frames(report, package, frames, tree if package == "aklr" else roots.get(package))
        check_kernel_contents(report, facts, tree)
        check_plugins(report, sample, recipe, facts, roots.get("aiter"), loaded)
    note_client(report, sample)

    if not report.problems:  # the costly check, only for a sample that passed everything else
        chosen = []
        for phase in phases:
            stacked = held[phase]["evidence"] or held[phase]["timed"]
            chosen += [stacked[min(stacked)][0]] + [path for path, _ in held[phase]["replayed"]]
        check_dispatched(report, chosen, tree, roots)
    report.facts["traces"] = {
        p: {
            "timed": {r: str(x[0]) for r, x in sorted(held[p]["timed"].items())},
            "captures": [str(x[0]) for x in held[p]["replayed"]],
            "evidence": {r: str(x[0]) for r, x in sorted(held[p]["evidence"].items())},
        }
        for p in phases
    }
    return report, sample


def parser(description=__doc__):
    ap = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tree", type=Path, required=True, help="the AKLR checkout the server ran")
    ap.add_argument("--aiter", type=Path, required=True, help="directory holding the sampled aiter/")
    for name in capture.FRAMEWORKS:
        ap.add_argument(f"--{name}", type=Path, help=f"directory holding the sampled {name}/")
    ap.add_argument(
        "--phase", action="append", choices=capture.PHASES, help="default: every phase of the sample"
    )
    ap.add_argument(
        "--aiter-stack",
        choices=AITER_STACKS,
        default="stack",
        help="image: the sample was taken with the image's AITER, on purpose",
    )
    ap.add_argument(
        "--regression",
        action="store_true",
        help="a regression sample: the 95%% share of readable arguments is recorded, not held",
    )
    return ap


def roots_of(args):
    # links are kept until run() has seen where they lead
    return {k: v.absolute() for k in (*capture.FRAMEWORKS, "aiter") if (v := getattr(args, k))}


def said(document):
    lines = [f"CHECK {'PASSED' if document['verdict'] == 'pass' else 'REFUSED'}"]
    for row in document["problems"]:
        lines += [f"- [{row['id']}] {row['what']}", f"    to supply: {row['how']}"]
    for row in document["waived"]:
        lines.append(f"- accepted as asked [{row['id']}] {row['what']} ({row['said']})")
    lines += [f"note: {n}" for n in document["notes"]]
    return "\n".join(lines)


def main(argv=None):
    ap = parser()
    ap.add_argument("capture", type=Path)
    ap.add_argument("--json", type=Path, help="also write the report here")
    args = ap.parse_args(argv)
    if sum(bool(getattr(args, name)) for name in capture.FRAMEWORKS) != 1:
        ap.error("pass exactly one of " + " and ".join(f"--{name}" for name in capture.FRAMEWORKS))
    if args.json and args.json.exists():
        ap.error(f"--json {args.json} is there: it is not written over")
    report, _ = run(args.capture, args.tree, roots_of(args), args.phase, args.aiter_stack, args.regression)
    document = report.document()
    if args.json:
        with args.json.open("x") as f:
            f.write(json.dumps(document, indent=1))
    print(said(document))
    return EXIT_REFUSED if report.problems else 0


if __name__ == "__main__":
    sys.exit(main())
