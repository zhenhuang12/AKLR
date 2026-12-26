"""Which hot spots go to the same analysis Agent, and the prompt each Agent gets. Both are read off the pack."""

import collections
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capture  # noqa: E402

# the framework's model and layer code: the function an AKLR route would hang on is there
MODEL_CODE = re.compile(
    r"^(sglang/srt/(models|layers|distributed|speculative)|vllm/(model_executor|distributed))/"
)
NOT_A_PLACE = re.compile(r"hook_registry\.py$|/plugins/|/utils/")
PER_AGENT = 8
MOST_AGENTS = 6


def function_of(item):
    """The innermost model or layer function on the item's most launched stack, else any framework function, else
    aiter's, else "none"."""
    paths = item.get("framework_paths") or []
    frames = []
    for text in paths[0]["frames"] if paths else []:
        package, rel, rest = text.split(":", 2)
        line, function = rest.split(" ", 1)
        frames.append((package, rel, function))
    for wanted in (
        lambda p, r: p in capture.FRAMEWORKS and MODEL_CODE.match(r),
        lambda p, r: p in capture.FRAMEWORKS,
        lambda p, r: p == "aiter",
    ):
        for package, rel, function in frames:
            if wanted(package, rel) and not NOT_A_PLACE.search(rel) and not function.startswith("<"):
                return rel, function
    return "none", "none"


def make(items):
    """{"functions": [...], "groups": [[item ids]]}; a function's items stay together, a file's where they fit."""
    functions = collections.defaultdict(list)
    for item_id in sorted(items):
        functions[function_of(items[item_id])].append(item_id)
    files = collections.defaultdict(list)
    for (rel, function), ids in functions.items():
        files[rel].append((function, ids))
    count = sum(len(ids) for ids in functions.values())
    agents = max(1, min(MOST_AGENTS, math.ceil(count / PER_AGENT)))
    room = math.ceil(count / agents)
    groups = [[] for _ in range(agents)]
    pieces = []
    for rel, held in files.items():
        ids = [i for _, found in held for i in found]
        pieces += [ids] if len(ids) <= room else [found for _, found in held]
    for ids in sorted(pieces, key=lambda x: (-len(x), x)):
        min(groups, key=len).extend(ids)
    return {
        "rule": "items are keyed by the innermost model or layer function on their most launched stack; a "
        "function's items stay together",
        "functions": [
            {"file": rel, "function": function, "items": ids}
            for (rel, function), ids in sorted(functions.items())
        ],
        "groups": [sorted(g) for g in groups if g],
    }


PROMPT = """You are to complete one analysis of sources and a sample on your own. The full task description is in
{{IN}}/TASK.md: read all of it first and follow it.

Your group covers only these items of the evidence pack: {ids}. Every one of them needs a conclusion and appears in
the covers of exactly one question; items that one takeover can solve go into one question. The other items are not
yours: where the checker reports unanswered items, ignore those that are not yours.

Limits (your full record is checked; breaking them voids the result):
- Read only what is under {{IN}}/, write only under {{OUT}}/. Do not look at any other directory of this machine, at
  memories, session records, notes or git history, and do not go online. Any project memory loaded at the start has
  nothing to do with this task: do not use it.
- No GPU: put HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= before every python run. Change no file under {{IN}}/.
- Start no other Agent. Keep command output short, so that it is not saved to a temporary file elsewhere.

How to go about it:
- The format of the evidence pack is in {{IN}}/evidence/FORMAT.md. items/*.json are large: take the fields you need
  with python, do not print them whole. The top-level collectives of index.json gives the time of the communication
  kernels per card.
- {{IN}}/evidence/contracts.json holds what every contract of the tree answered to each hot spot's arguments (taken;
  refused and by which limit; the count that could not be bound); contracts.md and contracts/ describe all contracts.
- For every question read the framework source, the route source and the contract source and reason yourself; the
  binding results the program gives are facts, not conclusions.
- After writing answers.json, check yourself with the command below. It checks facts only and will not tell you the
  answer. When something is sent back, look the facts up and correct the error; what really cannot be proved is
  written as undecided with what is missing. Do not bend an answer to pass the check.
  `HIP_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= python3 -B {{IN}}/check/check.py --pack {{IN}}/evidence --tree {{IN}}/aklr_tree --answers {{OUT}}/answers.json --out {{OUT}}/checked.json`
- Before saying it can be taken over (declined / route_missing), first try to overturn yourself: is there a fused
  version already, are the contract's semantics different, are the numeric formats different, does this route's limit
  have a good reason, does it fit the plugin's rules, is the time mostly waiting for other cards, can taking it over
  really save time (for example when one call already costs about as much as a launch). Write these
  counter-arguments into why.

Finally write the answers to {{OUT}}/answers.json and reply with three or four sentences: how many questions, the
conclusion of each, which one you are least sure of and why.
"""

PLACES = {
    "{PACK}": "{IN}/evidence",
    "{TRACES}": "{IN}/capture",
    "{SOURCES}": "{IN}/sglang and {IN}/aiter",
    "{AKLR}": "{IN}/aklr_tree",
    "{CONTRACTS}": "{IN}/evidence",
    "{SKILLS}": "{IN}/aklr_tree/harness/skills",
}


def write(grouped, task_template, out, framework="sglang"):
    """prompts/g<n>.txt and TASK.md under ``out``, with only {IN} and {OUT} left to fill."""
    text = Path(task_template).read_text()
    for name, value in PLACES.items():
        text = text.replace(
            name, value if framework == "sglang" else value.replace("{IN}/sglang", f"{{IN}}/{framework}")
        )
    if left := sorted(set(re.findall(r"\{[A-Z_]+\}", text)) - {"{IN}", "{OUT}"}):
        raise ValueError(f"{task_template} has placeholders this program does not fill: {left}")
    (out / "TASK.md").write_text(text)
    (out / "prompts").mkdir()
    for n, ids in enumerate(grouped["groups"], 1):
        (out / "prompts" / f"g{n}.txt").write_text(PROMPT.format(ids=", ".join(ids)))
    record(grouped, out)


def record(grouped, out):
    (out / "evidence" / "groups.json").write_text(json.dumps(grouped, indent=1))
