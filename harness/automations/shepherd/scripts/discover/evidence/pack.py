"""One sample in, one evidence pack out -- or a refusal that says what is missing.

    python3 -B pack.py <capture> <AKLR tree> <sglang or vllm dir> <aiter dir> <out> \\
        (--campaign <dir> | --evidence-only) [--phase p]... [--aiter-stack stack|image]

Exit 0: written. Exit 3: refused, <out> holds only check.json. Exit 2: called wrong, or <out> holds something.

The pack is built in a directory of this run's own beside <out> and moved into place whole: what is there already,
another run's pack included, is left as it is.

<out>/check.json, phases.json, SHA256SUMS
<out>/<phase>/TASK.md, answers.schema.json, prompts/g*.txt, check/, evidence/

--campaign names the directory with the analysis task (agent/TASK.md, agent/answers.schema.json) and the answer
checker (check/). --evidence-only writes <out>/<phase>/evidence/ alone; the contract listing (contracts.md,
contracts/) is made by the checker's program, so it is there only when --campaign is given as well.
"""

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import by_function  # noqa: E402
import capture  # noqa: E402
import check  # noqa: E402
import contracts_table  # noqa: E402
import groups  # noqa: E402
import providers  # noqa: E402
import route_record  # noqa: E402
import times  # noqa: E402
import under  # noqa: E402

SECRET = ("ANTHROPIC", "KEY", "TOKEN", "SECRET", "PASSWORD")


class Stopped(Exception):
    """A step after the check found the sample or the inputs wanting: nothing of the pack is kept."""


def environment(tree=None):
    env = {k: v for k, v in os.environ.items() if not any(w in k.upper() for w in SECRET)}
    env |= {
        "HIP_VISIBLE_DEVICES": "",
        "CUDA_VISIBLE_DEVICES": "",
        "ROCR_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
    }
    if tree:
        env["PYTHONPATH"] = str(tree)
    return env


def program(what, argv, env=None):
    done = subprocess.run(
        [sys.executable, "-B", *map(str, argv)],
        capture_output=True,
        text=True,
        env=env or environment(),
        check=False,
        timeout=7200,
    )
    if done.returncode:
        raise Stopped(f"{what} failed (rc {done.returncode}): {(done.stderr or done.stdout)[-1200:]}")
    return done.stdout


# programs that run beside this one: nothing they write is read before their answer is taken
BESIDE = concurrent.futures.ThreadPoolExecutor(2)


def evidence_module():
    import evidence_pack

    return evidence_pack


def under_of(stacks, named, items, sources):
    """under.of_items by kernel name, the parts of a split kernel each keeping the rows of its own stacks' frames."""
    by_name = {}
    for item_id, name in named.items():
        by_name.setdefault(name, []).append(item_id)
    found = under.of_items(stacks, {ids[0]: name for name, ids in by_name.items()}, sources)
    out = {}
    for ids in by_name.values():
        for item_id in ids:
            rows = found.get(ids[0], [])
            if items[item_id].get("split"):
                own = {
                    (f["rel"], f["function"].split(".")[-1])
                    for stack in items[item_id]["stacks"]
                    for f in stack["frames"]
                }
                rows = [r for r in rows if (r["file"], r["function"].split(".")[-1]) in own]
            if rows:
                out[item_id] = rows
    return out


def pack_phase(phase, out, traces, args, roots, sample, report, recipe, campaign, index_from):
    framework = recipe["framework"]
    timed = {int(r): p for r, p in traces["timed"].items()}
    captures = traces["captures"]
    eager = sample.layout == "eager"
    # the traces that hold stacks and shapes: the eager capture's second window; else the timed traces and the graphs'
    stacked = [traces["evidence"][r] for r in sorted(traces["evidence"], key=int)] if eager else []
    evidence = out / "evidence"
    listing = None
    if campaign and not index_from.get("listed"):
        # the contract index asks nothing of the traces: it is made while they are read, and moved in afterwards
        listing = index_from["scratch"] / "listed"
        listing.mkdir()
        made = BESIDE.submit(
            program,
            "the contract index",
            [campaign / "check" / "contracts_index.py", "--tree", args.tree, "--out", listing],
        )
    with tempfile.TemporaryDirectory(prefix="pack_in_") as temp:
        stage = Path(temp)
        # each timed launch beside the launch that has a stack, for the items a kernel is split into by function
        ordered = {r: timed[r] for r in sorted(timed)}
        paired = (
            by_function.eager_pairs(ordered, {int(r): p for r, p in traces["evidence"].items()})
            if eager
            else by_function.graph_pairs(ordered, captures)
        )
        (stage / "pairs.json").write_text(json.dumps(paired))
        del paired
        (stage / "capture.json").write_text(
            json.dumps(
                {
                    "loads": [
                        {
                            "name": f"{phase}-c{sample.requests_in_flight}",
                            "traces": [timed[r] for r in sorted(timed)],
                        }
                    ],
                    "stacks": stacked if eager else captures,
                    "pairs": str(stage / "pairs.json"),
                    "timed_without_stacks": eager,
                }
            )
        )
        program(
            "the evidence program",
            [
                HERE / "evidence_pack.py",
                "--capture",
                stage,
                "--tree",
                args.tree,
                "--out",
                evidence,
                "--framework",
                f"{framework}={roots[framework]}",
                "--framework",
                f"aiter={roots['aiter']}",
            ],
        )
    index = json.loads((evidence / "index.json").read_text())
    if index["problems"]:
        raise Stopped(f"{phase}: the evidence program found: {'; '.join(index['problems'])}")
    if not index["items"]:
        raise Stopped(f"{phase}: no hot spot at all")
    items = {e["id"]: json.loads((evidence / e["file"]).read_text()) for e in index["items"]}
    named = {i: item["kernels"][0]["traced_name"] for i, item in items.items()}

    switch = report.facts["aiter_switch"]
    mode = switch["mode"] or check.launch_env(sample, recipe)[0].get("AKLR_AITER_PLUGIN", "0")
    stacks = stacked[:1] if eager else [timed[min(timed)], *captures]
    release = []
    if framework == "vllm":
        said = report.facts.get("imported_by_the_server", {}).get("vllm") or []
        if len(said) != 1 or not said[0][0]:
            raise Stopped(
                f"{phase}: no one record of the vLLM release the server imported ({said}): which routes were "
                "installed cannot be told"
            )
        release = ["--framework-version", said[0][0]]
    # reads the items as the evidence program wrote them: they are written again only once it has answered
    routed = BESIDE.submit(
        program,
        "the route program",
        [
            HERE / "route_decisions.py",
            "--tree",
            args.tree,
            "--sglang",
            roots[framework],
            "--framework",
            framework,
            *release,
            "--aiter",
            roots["aiter"],
            "--aiter-plugin",
            mode,
            "--items",
            evidence / "items",
            "--out",
            evidence / "route_decisions.json",
            *(stacked if eager else [*[timed[r] for r in sorted(timed)], *captures]),
        ],
        environment(args.tree),
    )

    ev = evidence_module()
    sources = {framework: ev.Source(framework, roots[framework])}
    for item_id, rows in under_of(stacks, named, items, sources).items():
        items[item_id]["under"] = rows
    routed.result()
    providers.add(items, args.tree, roots["aiter"], switch, phase)
    for item_id, item in items.items():
        item.setdefault("under", [])
        (evidence / "items" / f"{item_id}.json").write_text(json.dumps(item, indent=1))

    (evidence / "contracts.json").write_text(
        json.dumps(
            {
                "schema": "aklr-contracts-asked/1",
                "items": contracts_table.table(index_from["served"], items, ev),
            },
            indent=1,
        )
    )
    if listing:
        made.result()
        index_from["listed"] = listing
    if campaign:
        shutil.copytree(index_from["listed"] / "contracts", evidence / "contracts")
        shutil.copy(index_from["listed"] / "contracts.md", evidence / "contracts.md")

    said = by_function.scale_times(
        times.build(
            timed,
            phase,
            named,
            {i: item.get("collective") for i, item in items.items()},
            times.client_metrics(sample.root),
            recipe["osl"],
            eager and phase == "prefill",
            times.baseline_step_us(args.step_time, phase),
        ),
        items,
    )
    if lacking := sorted(set(items) - set(said["items"])):
        raise Stopped(f"{phase}: no time could be read for {', '.join(lacking)}")
    (evidence / "time.json").write_text(json.dumps(said, indent=1))
    route_record.write(Path(args.capture), evidence, phase)

    image = ((sample.results or {}).get("run") or {}).get("image")
    index["load_info"] = {
        "phase": phase,
        "workload": sample.workload,
        "model": recipe["model"],
        "framework": framework,
        "image": image,
        "requests_in_flight": sample.requests_in_flight,
        "aklr_commit": report.facts.get("aklr_commit"),
        "aiter_stack": report.aiter_stack,
        "aiter_switch": switch,
        "arg_coverage": report.facts["arg_coverage"][phase],
        "graph_captures": report.facts["graphs"][phase],
        "accepted_findings": report.waived,
        "say_first": [w["said"] for w in report.waived],
    }
    if eager:
        index["load_info"] |= {
            "capture_method": "eager, two windows on one server: times from the window without Python "
            "stacks, stacks and shapes from the window with them",
            "alignment": report.facts["alignment"][phase],
        }
    (evidence / "index.json").write_text(json.dumps(index, indent=1))

    shutil.copy(HERE / "FORMAT.md", evidence / "FORMAT.md")
    if framework == "vllm":
        with (evidence / "FORMAT.md").open("a") as f:
            f.write((HERE / "FORMAT_VLLM.md").read_text())
    grouped = groups.make(items)
    if args.evidence_only:
        groups.record(grouped, out)
    else:
        (out / "check").mkdir()
        for path in sorted((campaign / "check").glob("*.py")):
            if not path.name.startswith("test_"):
                shutil.copy(path, out / "check" / path.name)
        shutil.copy(campaign / "agent" / "answers.schema.json", out / "answers.schema.json")
        groups.write(grouped, campaign / "agent" / "TASK.md", out, framework)
    return {"phase": phase, "items": len(items), "groups": len(grouped["groups"])}


def sums(out):
    rows = []
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            rows.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(out)}")
    (out / "SHA256SUMS").write_text("\n".join(rows) + "\n")


def publish(building, out):
    """``building`` becomes ``out`` in one step, which fails where ``out`` holds anything."""
    try:
        os.rename(building, out)
    except OSError as error:
        print(
            f"nothing written: {out} is there and not empty, or cannot be replaced ({error})", file=sys.stderr
        )
        return False
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("capture", "tree", "framework_source", "aiter", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--phase", action="append", choices=capture.PHASES)
    ap.add_argument("--aiter-stack", choices=check.AITER_STACKS, default="stack")
    ap.add_argument("--regression", action="store_true")
    ap.add_argument("--campaign", type=Path, help="holds agent/TASK.md, agent/answers.schema.json and check/")
    ap.add_argument(
        "--evidence-only", action="store_true", help="write the evidence without prompts and checker"
    )
    args = ap.parse_args(argv)
    args.tree = args.tree.resolve()
    # the source directories keep their links until the check has seen where they lead
    args.aiter, args.framework_source = args.aiter.absolute(), args.framework_source.absolute()
    out = args.out.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        ap.error(f"{out} is there and not empty: a pack is written once")
    if not args.campaign and not args.evidence_only:
        ap.error(
            "--campaign <dir> is needed for the prompts and the answer checker (it holds agent/TASK.md, "
            "agent/answers.schema.json and check/); --evidence-only writes the evidence without them"
        )
    if args.campaign:
        args.campaign = args.campaign.resolve()
        needed = ["check/check.py", "check/contracts_index.py"]
        if not args.evidence_only:
            needed += ["agent/TASK.md", "agent/answers.schema.json"]
        if missing := [name for name in needed if not (args.campaign / name).is_file()]:
            ap.error(f"--campaign {args.campaign} has no {', '.join(missing)}")
    framework = "vllm" if (args.framework_source / "vllm").is_dir() else "sglang"
    roots = {framework: args.framework_source, "aiter": args.aiter}

    report, sample = check.run(args.capture, args.tree, roots, args.phase, args.aiter_stack, args.regression)
    try:
        args.step_time = times.baseline_of(args.capture)
    except ValueError as error:
        report.add("sample-unusable", str(error), "sample again, beside a baseline it does not disturb")
    document = report.document()
    print(check.said(document), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    building = out.with_name(f"{out.name}.{secrets.token_hex(8)}.building")
    building.mkdir()
    try:
        (building / "check.json").write_text(json.dumps(document, indent=1))
        if report.problems:
            return check.EXIT_REFUSED if publish(building, out) else 2
        args.aiter, args.framework_source = args.aiter.resolve(), args.framework_source.resolve()
        roots = {framework: args.framework_source, "aiter": args.aiter}
        return write_pack(building, out, args, framework, roots, sample, report)
    finally:
        shutil.rmtree(building, ignore_errors=True)  # this run's own, where it was not published


def write_pack(building, out, args, framework, roots, sample, report):
    recipe = check.recipe_of(args.tree, sample.workload)
    recipe["model"] = check.served_model(args.tree, recipe)
    done = []
    try:
        with tempfile.TemporaryDirectory(prefix="pack_tree_") as temp, contextlib.redirect_stdout(sys.stderr):
            served, scratch = Path(temp) / "tree", Path(temp) / "scratch"
            served.mkdir()
            scratch.mkdir()
            evidence_module().overlay(args.tree, served)
            shared = {"served": served, "scratch": scratch}
            for phase, traces in report.facts["traces"].items():
                (building / phase).mkdir()
                done.append(
                    pack_phase(
                        phase,
                        building / phase,
                        traces,
                        args,
                        roots,
                        sample,
                        report,
                        recipe,
                        args.campaign,
                        shared,
                    )
                )
    except Exception as error:  # whatever stopped it: the refusal is written down, and no half pack stays
        shutil.rmtree(building)
        building.mkdir()
        report.add(
            "pack", f"{type(error).__name__}: {error}"[:1500], "see the message; nothing of the pack was kept"
        )
        (building / "check.json").write_text(json.dumps(report.document(), indent=1))
        print(check.said(report.document()))
        return check.EXIT_REFUSED if publish(building, out) else 2
    (building / "phases.json").write_text(
        json.dumps({"schema": "aklr-pack-phases/1", "phases": done}, indent=1)
    )
    sums(building)
    if not publish(building, out):
        return 2
    for row in done:
        print(f"{row['phase']}: {row['items']} hot spots in {row['groups']} groups -> {out / row['phase']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
