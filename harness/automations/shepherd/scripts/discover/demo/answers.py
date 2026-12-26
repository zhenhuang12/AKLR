"""Stand-in answers for the demo, written in the place of a model's from the evidence pack of the synthetic sample.

Every answer is built from what the pack holds (sampled frames, arguments, the tree's contracts) and from the lines of
the sources it cites, so the checker verifies it against the tree it runs on, as it does a model's. There are no stored
answers to go stale: where the tree no longer bears one out, this stops and says which.

One conclusion is wrong on purpose (the matmul is said to need a new contract): the review refuses it with a place to
check, and the second round answers it.

The directory written is one that ``--replay`` reads:
    <phase>/logs/analysis/g1.answer     what an analysis agent concluded of its group
    <phase>/logs/review/r1.answer       what a reviewer said of the questions
    <phase>/logs/second/g1_second.answer, <phase>/logs/second_review/r1_second.answer
"""

import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from discover import review, run

DTYPES = {"c10::BFloat16": "bfloat16", "long int": "int64"}
SHARE_OF = "kernel time of one rank over the sampled steps"
# How a sampled kernel is answered: by a part of its name. Any other is left undecided, which is an answer too.
COPY, MATMUL, NORM = "index_elementwise", "Cijk_", "rms_norm"


class Unfit(SystemExit):
    """The tree or the sample is no longer what the answers are written for."""


def rows_of(directory, name):
    return json.loads((directory / name).read_text())


class Phase:
    """One phase of a pack, and the places its answers cite."""

    def __init__(self, directory, tree):
        self.evidence = directory / "evidence"
        self.tree = tree
        index = rows_of(self.evidence, "index.json")
        self.shares = {entry["id"]: entry["share"] for entry in index["items"]}
        self.items = {i: rows_of(self.evidence, f"items/{i}.json") for i in self.shares}
        self.sources = {name: Path(source["root"]) for name, source in index["inputs"]["sources"].items()}
        groups = rows_of(self.evidence, "groups.json")["groups"]
        self.groups = {f"g{n}": ids for n, ids in enumerate(groups, 1)}
        self.framework = next(name for name in ("sglang", "vllm") if name in self.sources)

    # the places in the sources

    def lines(self, rel):
        root = self.tree if rel.startswith("aklr/") else self.sources[rel.split("/")[0]]
        return (root / rel).read_text().splitlines()

    def at(self, rel, holding, after=""):
        """``(number, text)`` of the first line of ``rel`` with ``holding``, past the first with ``after``."""
        passed = not after
        for number, text in enumerate(self.lines(rel), 1):
            passed = passed or after in text
            if passed and holding in text:
                return number, text.strip()
        raise Unfit(f"the demo's answers cite a line with {holding!r} in {rel}, and there is none")

    def site(self, item):
        """The framework's function the launch came from, as the sampled stack has it."""
        for frame in item["stacks"][0]["frames"]:
            if frame["package"] == self.framework:
                name = self.qualified(frame["rel"], frame["function"], frame["line"])
                return {"file": frame["rel"], "line": frame["line"], "function": name}
        raise Unfit(f"{item['id']} has no {self.framework} frame on its sampled stack")

    def defined_at(self, rel, name, line):
        """``(dotted name, node)`` of the function ``name`` of ``rel`` that holds ``line``."""
        waiting = [(ast.parse("\n".join(self.lines(rel))), "")]
        while waiting:
            node, prefix = waiting.pop()
            for child in ast.iter_child_nodes(node):
                named = isinstance(child, (ast.FunctionDef, ast.ClassDef))
                waiting.append((child, f"{prefix}{child.name}." if named else prefix))
                if isinstance(child, ast.FunctionDef) and child.name == name.split(".")[-1]:
                    if child.lineno <= line <= child.end_lineno:
                        return prefix + child.name, child
        raise Unfit(f"{rel} has no function {name} at line {line}")

    def qualified(self, rel, name, line):
        return self.defined_at(rel, name, line)[0]

    def body(self, site, holding=""):
        """``(number, text)`` of a line in the body of the function at ``site``: the one with ``holding``, else its
        last."""
        lines = self.lines(site["file"])
        node = self.defined_at(site["file"], site["function"], site["line"])[1]
        inside = range(node.body[0].lineno, node.end_lineno + 1)
        number = next((n for n in inside if holding and holding in lines[n - 1]), node.end_lineno)
        return number, lines[number - 1].strip()

    def taken(self, item):
        """The contracts of the tree the pack found to take the sampled arguments."""
        return sorted({t["contract_id"] for row in item.get("contracts", []) for t in row.get("taken", [])})

    def contract(self, item, name):
        """``(contract id, its file in the tree, line of its id)`` of the contract ``name`` that takes the item."""
        found = [c for c in self.taken(item) if c.split("@")[0] == name]
        if not found:
            raise Unfit(f"no contract {name} of this tree takes the arguments of {item['id']} any more")
        return (found[0], *self.defined(found[0]))

    def defined(self, contract):
        note = self.evidence / "contracts" / f"{contract.replace('@', '_')}.md"
        written = [x.strip("`") for x in note.read_text().splitlines() if x.startswith("`aklr/")]
        if not written:
            raise Unfit(f"{note.name} of the pack does not say where {contract} is written")
        return written[0], self.at(written[0], f'contract_id="{contract}"')[0]

    # the answers

    def args(self, item, names):
        sampled = item["native_args"][0]["args"]
        if len(sampled) < len(names):
            raise Unfit(f"{item['id']} was sampled with {len(sampled)} arguments, the answer names {names}")
        return [
            {"name": name, "shape": arg["shape"], "dtype": DTYPES.get(arg["dtype"], arg["dtype"])}
            for name, arg in zip(names, sampled, strict=False)
        ]

    def entry(self, number, item_id, verdict, why, **said):
        common = {"id": f"A{number}", "covers": [item_id], "verdict": verdict, "why": why}
        common |= {"share": self.shares[item_id], "share_of": SHARE_OF}
        common["evidence"] = [{"file": f"items/{item_id}.json", "says": "the sampled launches and arguments"}]
        return common | said

    def answer(self, number, item_id, second):
        item = self.items[item_id]
        kernel = item["kernels"][0]["name"]
        if COPY in kernel:
            site = self.site(item)
            line, text = self.body(site, "[")
            moves = {"file": site["file"], "line": line, "source": text, "says": "indexing copies whole rows"}
            return self.entry(
                number,
                item_id,
                "copy_only",
                "Rows are picked by index and copied; no value changes.",
                call_site=site,
                moves=moves,
                args=self.args(item, ["hidden", "experts.order"]),
            )
        if MATMUL in kernel:
            return self.matmul(number, item_id, item, second)
        if NORM in kernel:
            return self.norm(number, item_id, item)
        return self.entry(
            number,
            item_id,
            "undecided",
            "The stand-in analysis does not settle this hot spot.",
            missing="what a takeover of this call would need",
        )

    def matmul(self, number, item_id, item, second):
        site = self.site(item)
        args = self.args(item, ["hidden", "self.lm_head"])
        contract, written, line = self.contract(item, "gemm")
        if not second:  # the planted mistake
            refused = {
                c: {"why": "its weight is transposed", "file": self.defined(c)[0], "line": self.defined(c)[1]}
                for c in self.taken(item)
            }
            return self.entry(
                number,
                item_id,
                "new_contract",
                "Taken to need trans_b=True, so no contract of the tree would take the call.",
                call_site=site,
                args=args,
                missing="a contract for a matmul with the weight as (k, n)",
                rejected_contracts=refused,
            )
        launch, _ = self.body(site)
        native = {"says": "a torch matmul; the sampled source does not say how it accumulates"}
        aklr = {"says": "the contract's reference states what a kernel has to compute"}
        return self.entry(
            number,
            item_id,
            "route_missing",
            f"{contract} takes the call with b as (k, n) (trans_b false); nothing on the stack asks AKLR.",
            call_site=site,
            args=args,
            takeover={
                "contract": contract,
                "params": {"a": "hidden", "b": "self.lm_head", "trans_b": False},
                "change": f"Add a route on {site['function']} that calls gemm(hidden, self.lm_head, trans_b=False).",
            },
            after_wiring="needs_points",
            not_served_because={
                "says": "the matmul is launched straight from this line",
                "file": site["file"],
                "line": launch,
            },
            numerics={
                "native": native | {"file": site["file"], "line": launch},
                "aklr": aklr | {"file": written, "line": line},
                "same": True,
            },
            cost="One route, and a measured point at the sampled size.",
            risk="Last bits may differ through summation order.",
            dispatch={"to": "suggest", "why": "a plain matmul of the framework's own"},
        )

    def norm(self, number, item_id, item):
        site = self.site(item)
        contract, written, line = self.contract(item, "rmsnorm")
        launch, _ = self.body(site)
        native = {"says": "aiter's rms_norm kernel; the sampled source only launches it by name"}
        rel = next(f["rel"] for f in item["stacks"][0]["frames"] if f["package"] == "aiter")
        kernel_at, _ = self.at(rel, "_kernel(")
        return self.entry(
            number,
            item_id,
            "route_missing",
            f"{contract} takes the call; neither aiter's function nor the layer asks AKLR.",
            call_site=site,
            args=self.args(item, ["x", "self.weight"]),
            takeover={
                "contract": contract,
                "params": {"input": "x", "weight": "self.weight", "use_model_sensitive_rmsnorm": 0},
                "change": "Have aiter offer rms_norm to plugins; AKLR's kernel can then answer it.",
            },
            after_wiring="needs_points",
            not_served_because={
                "says": "the kernel is launched with no route to ask",
                "file": rel,
                "line": kernel_at,
            },
            numerics={
                "native": native | {"file": rel, "line": kernel_at},
                "aklr": {"says": "what the contract states", "file": written, "line": line},
                "same": True,
            },
            cost="Aiter has to open the function to plugins first.",
            risk="Last bits may differ through summation order.",
            dispatch={"to": "hold", "why": "the function only wraps one aiter call"},
        )

    def answers(self, group, second=False):
        listed = [self.answer(n, i, second) for n, i in enumerate(self.groups[group], 1)]
        return {"schema": "aklr-discovery/1", "items": listed}

    # the reviews

    def review(self, question):
        item = self.items[question["covers"][0]]
        planted = question["verdict"] == "new_contract"
        if planted:
            contract, written, line = self.contract(item, "gemm")
            return {
                "id": question["id"],
                "stands": False,
                "reason": f"{contract} takes this call: with trans_b false its b is (k, n), so none is missing.",
                "evidence": [{"file": written, "line": line, "says": f"{contract} is written here"}],
                "suggests": f"route_missing with {contract}",
            }
        site = self.site(item)
        return {
            "id": question["id"],
            "stands": True,
            "reason": "The cited line is on the sampled stack and says what the conclusion says.",
            "evidence": [{"file": site["file"], "line": site["line"], "says": "the sampled call"}],
        }


def merged(phase, answers, scratch):
    """The questions the repository's checker makes of ``{group: answers}``; stops where it takes one back."""
    files = []
    for group, said in answers.items():
        files.append(scratch / group / run.ANSWERS)
        files[-1].parent.mkdir(parents=True)
        files[-1].write_text(json.dumps(said))
    command = [sys.executable, "-B", str(run.CHECKER / "merge.py"), "--pack", str(phase.evidence)]
    command += ["--tree", str(phase.tree), "--out", str(scratch / "merged"), *map(str, files)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=3600, env=run.quiet_environment())
    if done.returncode:
        raise Unfit(f"the checker does not merge the demo's answers: {(done.stdout + done.stderr)[-600:]}")
    checked = json.loads((scratch / "merged/checked.json").read_text())
    if back := {i["id"]: i["rejected_because"] for i in checked["items"] if i.get("rejected_because")}:
        raise Unfit(
            f"the checker takes back answers of the demo, so this tree no longer bears them out: {back}"
        )
    return json.loads((scratch / "merged/merged.json").read_text())["questions"]


def keep(out, logs, name, said):
    (out / "logs" / logs).mkdir(parents=True, exist_ok=True)
    (out / "logs" / logs / f"{name}.answer").write_text(json.dumps(said, indent=1))


def write_phase(phase, out):
    skip = {"undecided", "waiting"}
    with tempfile.TemporaryDirectory() as scratch:
        first = {group: phase.answers(group) for group in phase.groups}
        questions = merged(phase, first, Path(scratch, "first"))
        for group, said in first.items():
            keep(out, "analysis", group, said)
        said = [phase.review(q) for q in questions if q["verdict"] not in skip]
        for reviewer in review.assignments(questions, skip):
            keep(out, "review", reviewer, review.review_file(reviewer, said))
        refused = {q["covers"][0] for q in questions if q["verdict"] == "new_contract"}
        if not refused:
            return
        second = {group: phase.answers(group, second=True) for group in phase.groups}
        questions = merged(phase, second, Path(scratch, "second"))
        for group, ids in phase.groups.items():
            if refused & set(ids):
                keep(out, "second", f"{group}_second", second[group])
        said = [phase.review(q) for q in questions if q["verdict"] not in skip]
        for reviewer in review.assignments(questions, skip):
            keep(out, "second_review", f"{reviewer}_second", review.review_file(reviewer, said))


def write(pack, tree, out):
    """Write the stand-in answers over every phase of ``pack`` into ``out``."""
    for name, directory in run.phases_of(pack):
        write_phase(Phase(directory, Path(tree).resolve()), Path(out) / name)
