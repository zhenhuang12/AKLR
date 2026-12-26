"""The checked questions of one sample as a list a person can act on, the most valuable first.

    rank.py --pack <evidence dir> --merged merged.json --out <new dir> [--about about.json]
            [--compared compared.json] [--tree <AKLR tree> | --contracts contracts.json]

It changes no verdict. It puts each question that AKLR could take over into one of five lists. The first two are work to
hand out, the third is a comparison to make first, and the others are never handed out:

    reuse   wiring alone serves it: a measured, passing point exists for these sizes, and ``--compared`` shows that the
            kernel's error is not above the native kernel's
    kernel  the interface fits, a kernel or a measurement is missing; the new kernel has to show the same
    check   as reuse, and nobody compared the two kernels yet
    hold    disputed, not confirmed by the independent review, or less exact than native: listed with why
    low     the most it could gain is under LOW of the step

AKLR holds a kernel to its contract's reference and never to the native kernel. So neither the contract's bounds, not
even bounds of zero, nor what an answer says of the numerics shows that a kernel may take the native one's place: only the
errors of both do, on the same inputs, against one reference, of every output and of every input written in place.

Which these are is read from the AKLR tree that ``--tree`` names, whose Python is run for it, or from what
contract_facts.py wrote of one. The tree that a pack names is never run: a pack may come from anywhere.

The gain is what the step would save if every launch of the question took no longer than the shortest launches of the
sample take: its time in the step x (1 - launch floor / its median launch). It is an upper bound, not a forecast.
``about`` (JSON) says what the report is of: load, versions, commit, run, how it was made.
"""

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# the source trees whose frames a report shows of a stack
PACKAGES = ("aklr", "aiter", "sglang", "vllm")
LOW = 0.001
COMMENT_LIMIT = 60000  # GitHub takes 65536 characters in one comment
LISTED = ("declined", "route_missing", "points_missing")
LISTS = ("reuse", "kernel", "check", "hold", "low")
KINDS = {"reuse": "interface reuse", "kernel": "kernel needed", "check": "compare first"}
# What two kernels' errors against one reference are compared in: each is 0 for no error and grows with it. A ratio in dB
# or a similarity runs the other way. The largest error and an average are both asked for: one kernel can be better in
# one of them and worse in the other.
AVERAGES = ("mean_abs", "rmse", "relative_l2")
COUNTS = ("max_ulp", "mismatches")
TITLES = {
    "reuse": "Interface reuse: wiring alone reaches a kernel that is measured",
    "kernel": "Kernel needed: the contract takes the call, a kernel or its measurement is missing",
    "check": "Compare first: a measured kernel exists, whether it is as exact as the native one is not known",
    "hold": "On hold, not handed out",
    "low": "Low gain, not handed out",
}
NAMES = {
    "declined": "a route declined the call",
    "route_missing": "no route asks for the call",
    "points_missing": "wired, a kernel or its measurement is missing",
}
# What a reservation that goes along with a question can be about.
SETTLE = ("accuracy", "gain", "plugin_rule", "speed")
SHARED = ("overlaps", "may overlap")
WHOLE = 0.9995  # of an item or a stack: the parts are rounded
OTHERS = {
    "taken_over": "already served by AKLR",
    "new_contract": "needs a new contract and a new kernel",
    "fused_elsewhere": "already inside a fused AKLR kernel",
    "waiting": "time spent waiting for another GPU",
    "copy_only": "moves data, computes nothing",
    "undecided": "not decided: the evidence is not enough",
}
NAMES |= OTHERS
HOLDS = {
    "replaces_aiter": "it would replace an AITER function, or a function that only wraps one AITER call",
    "numeric_difference": "it differs from native at extreme values, such as a precision floor: a person has to accept that",
    "less_exact": "the kernel that exists is less exact than the native one",
    "rule_unread": "whether it keeps the plugin rule could not be decided",
    "does_not_bind": "the arguments do not bind as they are written",
    "params_incomplete": "the answer does not say what every argument of the contract is",
    "incomplete": "the cost, the risk, why it is not served or the two sides' number formats are missing",
    "doubted": "the analysis itself has doubts",
    "not_confirmed": "the independent review did not confirm it",
    "changed": "the second answer changed the verdict: the two rounds disagree",
}


def plain(text):
    """Text an agent or a trace wrote, safe inside a comment: one line, no HTML, no mention, no image."""
    text = " ".join(str(text if text is not None else "").split())
    text = text.replace("<", "&lt;").replace("![", "! [")
    return re.sub(r"(^|[^\w`])@(?=\w)", "\\1@\u200b", text)


def code(text):
    return "`" + " ".join(str(text).split()).replace("`", "'") + "`"


class Times:
    """time.json: the step shares are of, the launch floor and each item's time in a step, all of one rank."""

    def __init__(self, said):
        # the baseline server's step where the pack has one: a profiled step is longer and would understate a share
        self.step_from = said.get("step_from") or "window"
        key = "step_us_baseline" if self.step_from == "baseline" else "step_us_median"
        step = said.get(key)
        self.step_us, self.floor_us = step, said.get("launch_floor_us")
        self.items = said.get("items") or {}
        self.request = said.get("request") or {}
        for name, value in ((key, self.step_us), ("launch_floor_us", self.floor_us)):
            if not (isinstance(value, (int, float)) and value > 0):
                raise SystemExit(f"time.json has no positive {name}")

    def bounds(self, covers, reached=None):
        """{item: (its share of the step, upper bound of what the step saves of it)}. Of an item only the part a change
        at the call site reaches can be saved."""
        out = {}
        for i in covers:
            one = self.items.get(i)
            if not one or not all(
                isinstance(one.get(k), (int, float)) for k in ("us_per_step", "one_launch_us_median")
            ):
                raise SystemExit(f"time.json has no us_per_step and one_launch_us_median of {i}")
            part = one["us_per_step"] / self.step_us
            launch = one["one_launch_us_median"]
            above = 1 - self.floor_us / launch if launch > self.floor_us else 0.0
            out[i] = (part, part * (reached or {}).get(i, 1.0) * above)
        return out

    def bound(self, covers, reached=None):
        """The two of all the items together."""
        each = self.bounds(covers, reached).values()
        return sum(share for share, _ in each), sum(gain for _, gain in each)


def read_in(pack, name):
    """A JSON file of the pack; one that lies elsewhere, by its name or as a link, is not read."""
    path = (pack / name).resolve()
    if not path.is_relative_to(pack.resolve()):
        raise SystemExit(f"{name} is not inside the pack")
    return json.loads(path.read_text())


def stack_of(pack, question):
    """One sampled stack of the question that passes the call site: the framework's and AKLR's frames, outer first."""
    site = question["originals"][0].get("call_site") or {}
    for i in question["covers"]:
        if not re.fullmatch(r"\w[\w.-]*", i):
            raise SystemExit(f"{i!r} is no item of a pack")
        item = read_in(pack, f"items/{i}.json")
        for stack in item.get("stacks", []):
            frames = [f for f in stack["frames"] if f.get("package") in PACKAGES]
            where = [(f.get("rel") or f.get("file"), f["line"], f["function"]) for f in frames]
            if any(site and w[0].endswith(site["file"]) and w[1] == site["line"] for w in where):
                return list(reversed(where))
    return []


def why_native(one):
    """Why the native kernel ran: the condition that declined, or the line that shows no route hangs there."""
    if one["verdict"] == "declined":
        said = one["declines"]
        values = ", ".join(f"{k} = {v}" for k, v in (said.get("values") or {}).items())
        return f"{code(said['file'] + ':' + str(said['line']))}: the condition {code(said['source'])} does not let it through ({plain(values)})"
    said = one.get("not_served_because")
    if isinstance(said, dict):
        return f"{plain(said.get('says'))} ({code(str(said.get('file')) + ':' + str(said.get('line')))})"
    return "not given"


def facts_of(tree):
    """{contract: its outputs, the inputs its kernel writes in place, its bounds} of a tree the caller trusts."""
    command = [sys.executable, "-B", str(HERE / "contract_facts.py"), "--tree", str(tree)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if done.returncode:
        raise SystemExit(f"the contracts of {tree} cannot be read: {done.stderr[-400:]}")
    return json.loads(done.stdout.splitlines()[-1])


def passed(one):
    """What of the call two measurements have to share: each tensor's name, shape and dtype."""
    return sorted((str(a.get("name")), list(a.get("shape") or []), str(a.get("dtype"))) for a in one)


def compared_with_native(one, facts, compared):
    """(whether the errors of both kernels are known for this call, why not or what is less exact)."""
    takeover = one.get("takeover") or {}
    contract = takeover.get("contract")
    said, held = compared.get(one.get("id")), facts.get(contract)
    if not isinstance(said, dict):
        return False, "nobody measured both kernels' errors on the same inputs"
    if not held:
        return False, f"which tensors {contract} writes is not known: give --tree or --contracts"
    if said.get("contract") != contract or passed(said.get("args") or []) != passed(one.get("args") or []):
        return False, "the comparison is of another contract or of other arguments"
    if said.get("params") != (takeover.get("params") or {}):
        return False, "the comparison passed other params than the question does"
    if missing := [k for k in ("inputs", "reference", "source") if not is_text(said.get(k))]:
        return False, f"the comparison does not give its {', '.join(missing)}"
    absent = set(said.get("absent") or [])
    if extra := sorted(absent - set(held.get("optional") or [])):
        return False, f"the comparison leaves out {', '.join(extra)}, which every call writes"
    names = sorted({*held["outputs"], *held["written_in_place"]} - absent)
    errors = said.get("errors") if isinstance(said.get("errors"), dict) else {}
    if "max_abs" not in errors or not set(errors) & set(AVERAGES):
        return False, f"the comparison needs max_abs and one of {', '.join(AVERAGES)}"
    if unknown := sorted(set(errors) - {"max_abs", *AVERAGES, *COUNTS}):
        return False, f"{', '.join(unknown)} is no metric that is smaller for the better kernel"
    worse = []
    for metric, sides in errors.items():
        native, aklr = (sides.get(side) if isinstance(sides, dict) else None for side in ("native", "aklr"))
        if not names or not all(is_error_of(side, names) for side in (native, aklr)):
            return False, f"the comparison needs both kernels' {metric} of each of {', '.join(names)}"
        worse += [f"{metric} of {n} {aklr[n]:g} over {native[n]:g}" for n in names if aklr[n] > native[n]]
    return True, ", ".join(worse) or None


def is_text(said):
    return isinstance(said, str) and bool(said.strip())


def is_error_of(side, names):
    """A number that can be an error for each of ``names`` and for nothing else."""
    return (
        isinstance(side, dict)
        and sorted(side) == names
        and all(type(size) in (int, float) and math.isfinite(size) and size >= 0 for size in side.values())
    )


def condition_of(question, facts):
    """What the errors of a kernel have to show before it may take the native one's place, by contract."""
    asked = []
    for contract in sorted(
        {str((one.get("takeover") or {}).get("contract")) for one in question["originals"]}
    ):
        held = facts.get(contract)
        names = sorted({*held["outputs"], *held["written_in_place"]}) if held else []
        which = ", ".join(names) or "every output and every input written in place"
        bounds = (
            f"; its own bounds, {', '.join(held['bounds'])}, are not enough"
            if held and held["bounds"]
            else ""
        )
        asked.append(f"{contract}: {which}{bounds}")
    return (
        "On the same inputs and against one reference, the kernel's measured error is not above the native kernel's, "
        f"for each of these ({'; '.join(asked)})"
    )


def holds_of(question):
    unasked = {"holds": ["rule_unread"] if question["verdict"] in LISTED else []}
    dispatch = question.get("dispatch") or unasked
    out = [(h, None) for h in dispatch.get("holds", [])]
    out += [("doubted", s) for s in dispatch.get("said") or [] if "doubted" in dispatch.get("holds", [])]
    review = question.get("review")
    if not (isinstance(review, dict) and review.get("stands") is True):
        out.append(
            (
                "not_confirmed",
                (review or {}).get("reason")
                if isinstance(review, dict)
                else "there is no independent review",
            )
        )
    if question.get("earlier"):
        out.append(("changed", None))
    kept = {}
    for name, why in out:
        kept[name] = why or kept.get(name)
    return kept


def priority(which, gain):
    """P1 first. Cheap and worth half a percent, then cheap or worth one percent, then the rest."""
    if which in ("reuse", "check"):
        return "P1" if gain >= 0.005 else "P2"
    return "P2" if gain >= 0.01 else "P3"


def list_of(question, holds, gain, facts, compared):
    """(the list a question belongs to, what is not compared yet). A question of several parts is handed out as one: a
    part whose kernel exists is compared first, also where another part still needs its kernel."""
    is_whole = question.get("after_wiring") == "ready"
    exist = [one for one in question["originals"] if is_whole or one.get("after_wiring") == "ready"]
    if not exist:
        # what the new kernel has to show settles what an answer said of the numerics
        holds.pop("numeric_difference", None)
    known = [compared_with_native(one, facts, compared) for one in exist]
    if worse := [why for is_known, why in known if is_known and why]:
        holds["less_exact"] = "; ".join(worse)
    open_ = "; ".join(dict.fromkeys(why for is_known, why in known if not is_known)) or None
    work = "check" if open_ else "reuse" if is_whole else "kernel"
    return "hold" if holds else "low" if gain < LOW else work, open_


def ranked(pack, merged, times, facts, compared):
    lists = {name: [] for name in LISTS}
    for question in merged["questions"]:
        if question["verdict"] not in LISTED and not question.get("earlier"):
            continue
        share, gain = times.bound(question["covers"], question.get("reached"))
        # one call of the kernel also stands for these launches, which other questions cover
        removes = question.get("removes") or {}
        gone = times.bound(removes, removes)[1]
        unsure = question.get("removes_open") or {}
        gain += gone
        holds = holds_of(question)
        which, not_compared = list_of(question, holds, gain, facts, compared)
        one = question["originals"][0]
        lists[which].append(
            {
                "id": question["id"],
                "verdict": question["verdict"],
                "after_wiring": question.get("after_wiring"),
                "covers": question["covers"],
                "share_of_kernel_time": question["share"],
                "share_of_step": round(share, 6),
                "gain_bound_of_step": round(gain, 6),
                "reached": question.get("reached") or {},
                "removes": removes,
                "launches": question.get("launches") or {},
                "gain_bound_of_removed": round(gone, 6),
                "removes_open": unsure,
                "gain_bound_of_open": round(times.bound(unsure, unsure)[1], 6),
                "gain_bound_of_request": end_to_end(times, gain),
                "priority": priority(which, gain) if which in KINDS else None,
                "holds": holds,
                "settle_first": (question.get("dispatch") or {}).get("settle_first") or [],
                "accuracy_condition": condition_of(question, facts) if which in KINDS else None,
                "not_compared": not_compared,
                "contract": (one.get("takeover") or {}).get("contract"),
                "call_site": one.get("call_site") or {"file": "?", "line": 0, "function": "?"},
                "args": one.get("args") or [],
                "why_native": why_native(one),
                "stack": stack_of(pack, question),
                "originals": question["originals"],
                "review": question.get("review"),
                "earlier": question.get("earlier") or [],
            }
        )
    order = {"P1": 0, "P2": 1, "P3": 2, None: 3}
    for held in lists.values():
        held.sort(key=lambda q: (order[q["priority"]], -q["gain_bound_of_step"], q["id"]))
    listed = [q for which in KINDS for q in lists[which]]
    for question in listed:
        question["marks"] = marks_of(question, listed)
    return lists


def marks_of(question, listed):
    """What a table says beside a question in a word or two, of the program's own words: what has to be settled before the
    work starts, by its author's word or by the reviewer's, and which questions count launches that this one counts."""
    said = {kind for one in question["settle_first"] for kind in (one["kind"], one["review_kind"])}
    kinds = sorted(said, key=SETTLE.index)
    out = [f"settle first: {', '.join(kinds).replace('_', ' ')}"] if kinds else []
    beside = {}
    for other in listed:
        if other is not question and (shared := share_launches(question, other)):
            beside.setdefault(shared, []).append(other["id"])
    return out + [f"{how} {', '.join(beside[how])}: do not add up" for how in SHARED if how in beside]


def counted_of(question):
    """{item: (how much of it the question counts, {n: part} of its stacks where the question names them)}."""
    parts = {i: question["reached"].get(i, 1.0) for i in question["covers"]} | question["removes"]
    return {i: (part, question["launches"].get(i) or None) for i, part in parts.items()}


def share_launches(one, other):
    """ "overlaps", "may overlap" or None: whether two questions count the same launches."""
    here, there = counted_of(one), counted_of(other)
    out = None
    for i in here.keys() & there.keys():
        (part, stacks), (part_there, stacks_there) = here[i], there[i]
        if WHOLE <= max(part, part_there) or (
            stacks and stacks_there and stacks.keys() & stacks_there.keys()
        ):
            return SHARED[0]
        if not (stacks and stacks_there):
            out = SHARED[1]
    return out


def end_to_end(times, gain):
    """The bound as a share of a request's time, when the sample says how much of it this phase is."""
    fraction = times.request.get("phase_fraction")
    return round(gain * fraction, 6) if isinstance(fraction, (int, float)) and 0 < fraction <= 1 else None


VERIFY = {
    "reuse": "Switch only this route in one and the same stack: first see in the log that the kernel serves, then compare the "
    "outputs, then the step time",
    "check": "Measure both kernels' errors as the accuracy condition says, and only then wire the route",
    "kernel": "Measure the kernel for these sizes on one GPU first: its error not above the native kernel's and no slower than "
    "it; then wire the route and compare the outputs and the step time",
}


def details(question, which, times):
    out = [
        f"#### {question['priority'] or '—'} · {question['id']} · {plain(question['call_site']['function'])}"
    ]
    gain = f"at most {question['gain_bound_of_step']:.2%} of the step"
    if question["gain_bound_of_request"] is not None:
        gain += f", at most {question['gain_bound_of_request']:.2%} of the whole request"
    items = [times.items[i] for i in question["covers"]]
    basis = ", ".join(
        f"{o['us_per_step']:.0f} us a step, {o['one_launch_us_median']:.1f} us a launch" for o in items[:4]
    )
    more = f" and {len(items) - 4} more" if len(items) > 4 else ""
    out.append(
        f"- **Upper bound of the gain**: {gain}. It takes {question['share_of_step']:.2%} of the step ({basis}{more}); "
        f"step {times.step_us / 1000:.2f} ms ({'baseline' if times.step_from == 'baseline' else 'profiled window'}), "
        f"launch floor {times.floor_us:.1f} us. A bound, not a forecast"
    )
    beside = sum(o.get("off_critical_path") or 0 for o in items) / max(
        sum(o["us_per_step"] for o in items), 1e-9
    )
    partly = {i: r for i, r in question["reached"].items() if r < 0.995}
    if partly:
        said = ", ".join(f"{r:.0%} of {i}" for i, r in partly.items())
        out.append(
            f"- **Out of reach**: a change here reaches {said}, and the bound counts only that; the other launches come from "
            "other functions, or are calls the contract does not take"
        )
    if question["removes"]:
        gone = ", ".join(f"{r:.0%} of {i}" for i, r in question["removes"].items())
        out.append(
            f"- **Launches it makes unnecessary**: {gone}, {question['gain_bound_of_removed']:.2%} of the bound above. Where "
            "the table's note names another question that counts them too, do not add the bounds up"
        )
    if question["removes_open"]:
        may = ", ".join(f"{r:.0%} of {i}" for i, r in question["removes_open"].items())
        out.append(
            f"- **To check, not counted**: it may make {may} unnecessary as well, at most {question['gain_bound_of_open']:.2%} "
            "of the step more. Its arguments take a tensor of these launches, which can also be their result"
        )
    for said in dict.fromkeys(
        m["calls_not_asked"] for m in question["originals"] if m.get("calls_not_asked")
    ):
        out.append(
            f"- **Calls that were not asked one by one**: {plain(said)}; the bound is not lowered for them"
        )
    if beside >= 0.1:
        out.append(
            f"- **Note**: {beside:.0%} of this time runs beside the main stream; saving it may not shorten the step"
        )
    for one in question["settle_first"]:
        kind, seen = (one[k].replace("_", " ") for k in ("kind", "review_kind"))
        also = f"; to the review, about the {seen}" if seen != kind else ""
        out.append(
            f"- **Settle first** (a reservation of the analysis, about the {kind}{also}): {plain(one['said'])} "
            f"The review: {plain(one['review'])}"
        )
    if question["holds"]:
        said = "; ".join(
            HOLDS.get(h, plain(h)) + (f" ({plain(why)})" if why else "")
            for h, why in question["holds"].items()
        )
        out.append(f"- **Why it is on hold**: {said}")
    if suggests := plain((question["review"] or {}).get("suggests")):
        out.append(f"- **The review adds**: {suggests}")
    if question["earlier"]:
        last = question["originals"][0]
        for one in question["earlier"]:
            seen = one.get("review") or {}
            out.append(
                f"- **First round**: {NAMES.get(one.get('verdict'), one.get('verdict'))}. {plain(one.get('why'))}"
                f" Review: {plain(seen.get('reason')) or 'none'}"
            )
        out.append(
            f"- **Second answer**: {NAMES.get(last['verdict'], last['verdict'])}. {plain(last.get('why'))}"
        )
    for n, one in enumerate(question["originals"]):
        if one["verdict"] not in LISTED:
            continue  # what it became takes no interface: the two rounds above say it
        site, takeover = one["call_site"], one["takeover"]
        head = "" if len(question["originals"]) == 1 else f" ({n + 1}/{len(question['originals'])})"
        out.append(
            f"- **Call site**{head}: {code(site['file'] + ':' + str(site['line']))} {code(site['function'])}"
        )
        args = "; ".join(
            f"{code(a['name'])} {plain(a['shape'])} {plain(a.get('dtype'))}" for a in one["args"]
        )
        out.append(f"- **Arguments**: {args}")
        out.append(
            f"- **How AKLR takes it**: contract {code(takeover.get('contract'))}. {plain(takeover.get('change'))}"
        )
        if one.get("interface"):
            way = one["interface"]
            todo = "; ".join(way["needs"]) or "it was on when the sample was taken"
            out.append(
                f"  - Through AITER's plugin interface (op={plain(way['op'])}, "
                f"selector {code(way['selector'] or 'none yet')}): {plain(todo)}"
            )
        if takeover.get("params"):
            out.append(f"  - Argument mapping: {code(json.dumps(takeover['params'], ensure_ascii=False))}")
        out.append(f"- **Why it is not served now**: {why_native(one)}")
        note = one.get("after_wiring_note")
        out.append(
            "- **Once wired**: "
            + (
                "a measured point that passes exists and can serve"
                if one.get("after_wiring") == "ready"
                else "a kernel, a point or a measurement is missing" + (f" ({plain(note)})" if note else "")
            )
        )
        out.append(f"- **Cost**: {plain(one.get('cost')) or 'not given'}")
        out.append(f"- **Risk**: {plain(one.get('risk')) or 'not given'}")
        if isinstance(one.get("numerics"), dict):
            held = one["numerics"]
            sides = "; ".join(
                f"{label}: {plain(held[k].get('says'))} ({code(str(held[k].get('file')) + ':' + str(held[k].get('line')))})"
                for k, label in (("native", "native"), ("aklr", "AKLR"))
            )
            out.append(f"- **Number formats**: {'the same' if held.get('same') else 'different'}. {sides}")
        if one.get("numeric_difference"):
            out.append(f"- **Numeric difference**: {plain(one['numeric_difference'])}")
        if one.get("plugin_rule"):
            out.append(
                f"- **Plugin rule**: {plain(one['plugin_rule'])}. {plain(one.get('plugin_rule_basis'))}"
            )
        out.append(f"- **Analysis**: {plain(one.get('why'))}")
    if which in KINDS:
        out.append(f"- **Accuracy condition**: {plain(question['accuracy_condition'])}")
    if question["not_compared"]:
        out.append(f"- **Not compared yet**: {plain(question['not_compared'])}")
    if which in VERIFY:
        out.append(f"- **How to verify**: {VERIFY[which]}")
    if question["stack"]:
        frames = "\n".join(f"{file}:{line} {function}" for file, line, function in question["stack"])
        out += [
            "",
            "<details><summary>Sampled call stack, outer first</summary>",
            "",
            "```",
            frames.replace("```", "'''"),
            "```",
            "",
            "</details>",
        ]
    return out


def union_of(counted):
    """(the least, the most) of an item that several questions count together, each given as (part, {n: part} or None). A
    stack that two of them name is counted once. The two differ where a question does not name its stacks, or counts only
    some calls of a stack that another one counts too: which of them are the same is not known then."""
    named = [(part / sum(stacks.values()), stacks) for part, stacks in counted if stacks]
    unnamed = [part for part, stacks in counted if not stacks]
    least = most = 0.0
    for n, weight in {n: w for _, stacks in named for n, w in stacks.items()}.items():
        parts = [1.0 if part >= WHOLE else part for part, stacks in named if n in stacks]
        least += weight * max(parts)
        most += weight * min(1.0, sum(parts))
    return max(least, *unnamed, 0.0), min(1.0, most + sum(unnamed))


def together(questions, times):
    """{item: (the least, the most)}: between which the bound lies of what the step saves of it by all the questions."""
    counted = {}
    for question in questions:
        for item, one in counted_of(question).items():
            counted.setdefault(item, []).append(one)
    whole = {item: gain for item, (_, gain) in times.bounds(counted).items()}
    return {item: tuple(whole[item] * part for part in union_of(held)) for item, held in counted.items()}


def at_most(questions, times):
    """{item: what the step saves of it at most by all the questions}."""
    return {item: most for item, (_, most) in together(questions, times).items()}


def report(lists, merged, times, about):
    given = lists["reuse"] + lists["kernel"]
    out = ["## What AKLR could take over in this sample", ""]
    out += [f"- {plain(k)}: {plain(v)}" for k, v in about.items()]
    both = together(given, times).values()
    least, total = (sum(one[k] for one in both) for k in (0, 1))
    unsure = (
        f" (from {least:.2%}, if all that may be the same launches are: the sample does not tell)"
        if f"{least:.2%}" != f"{total:.2%}"
        else ""
    )
    out += [
        "",
        f"**{len(given)} to hand out** (interface reuse {len(lists['reuse'])}, kernel needed {len(lists['kernel'])}), "
        f"together at most {total:.2%} of the step{unsure}; {len(lists['check'])} to compare first, on hold {len(lists['hold'])}, "
        f"low gain {len(lists['low'])}.",
    ]
    if not given:
        out.append(
            "**This sample has nothing to hand out.** That is reported as it is and does not count as a finding."
        )
    out += [
        "",
        "Every gain is an upper bound and was not measured on a GPU; a profiled step is longer than one without the profiler.",
        "",
    ]
    if given or lists["check"]:
        out += [
            "| Priority | Question | Kind | Call site | Contract | At most of the step | Note |",
            "|---|---|---|---|---|---|---|",
        ]
        for which in KINDS:
            out += [
                f"| {q['priority']} | {q['id']} | {KINDS[which]} | "
                f"{code(q['call_site']['function'])} | {code(q['contract'])} | {q['gain_bound_of_step']:.2%} | "
                f"{plain('; '.join(q['marks'])) or '—'} |"
                for q in lists[which]
            ]
        out.append("")
    for which in LISTS:
        if lists[which]:
            out += [f"### {TITLES[which]} ({len(lists[which])})", ""]
            for question in lists[which]:
                out += [*details(question, which, times), ""]
    out += ["### The other hotspots", "", "| Verdict | Questions | Kernel time |", "|---|---|---|"]
    for verdict, title in OTHERS.items():
        held = [q for q in merged["questions"] if q["verdict"] == verdict and not q.get("earlier")]
        if held:
            out.append(f"| {title} | {len(held)} | {sum(q['share'] for q in held):.1%} |")
    unread = [q for q in merged["questions"] if q["verdict"] == "undecided" and not q.get("earlier")]
    if unread:
        out += ["", "Not decided:"]
        for q in unread:
            one = q["originals"][0]
            why = "; ".join(one.get("rejected_because") or []) or one.get("missing")
            out.append(f"- {q['id']} ({' '.join(q['covers'])}, {q['share']:.1%}): {plain(why)}")
    clashes = merged.get("conflicts") or []
    if clashes:
        out += [
            "",
            f"Different verdicts for one place, not merged ({len(clashes)}): "
            f"{'; '.join(', '.join(c['ids']) for c in clashes)}",
        ]
    return "\n".join(out) + "\n"


def said_of(merged):
    """[{"id", "verdict", "file", "function"}]: what was concluded at each call site, for a reader of several phases."""
    out = []
    for question in merged["questions"]:
        sites = {
            (str(site.get("file")), str(site.get("function")))
            for one in question.get("originals") or []
            if isinstance(site := one.get("call_site"), dict)
        }
        told = {"id": question["id"], "verdict": question["verdict"]}
        out += [told | {"file": file, "function": function} for file, function in sorted(sites)]
    return out


def cut(text):
    """The report as one comment: whole details blocks dropped from the end, never half of one."""
    if len(text) <= COMMENT_LIMIT:
        return text
    parts = text.split("\n<details>")
    head, blocks = parts[0], parts[1:]
    slim = head + "".join(b.partition("</details>")[2] for b in blocks)
    note = "\n\n(Shortened to fit one comment: the call stacks are in report_full.md.)\n"
    if len(slim) + len(note) > COMMENT_LIMIT:
        slim = slim[: COMMENT_LIMIT - len(note)].rsplit("\n#### ", 1)[0]
    return slim + note


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pack", required=True, type=Path)
    parser.add_argument("--merged", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--about", type=Path)
    parser.add_argument("--compared", type=Path, help="{question part: the errors of both kernels}")
    known = parser.add_mutually_exclusive_group()
    known.add_argument(
        "--tree", type=Path, help="an AKLR tree you trust: its Python is run to read its contracts"
    )
    known.add_argument("--contracts", type=Path, help="what contract_facts.py wrote of such a tree")
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: a ranked list is written once")
    merged = json.loads(args.merged.read_text())
    times = Times(read_in(args.pack, "time.json"))
    about = json.loads(args.about.read_text()) if args.about else {}
    facts = (
        json.loads(args.contracts.read_text()) if args.contracts else facts_of(args.tree) if args.tree else {}
    )
    compared = json.loads(args.compared.read_text()) if args.compared else {}
    lists = ranked(args.pack, merged, times, facts, compared)
    full = report(lists, merged, times, about)
    args.out.mkdir(parents=True, exist_ok=True)
    said = {
        "schema": "aklr-ranked/2",
        "about": about,
        "low_under": LOW,
        "step_us_median": times.step_us,
        "step_from": times.step_from,
        "launch_floor_us": times.floor_us,
        "merged_sha256": hashlib.sha256(args.merged.read_bytes()).hexdigest(),
        "suggested": len(lists["reuse"]) + len(lists["kernel"]),
        "to_compare": len(lists["check"]),
        "said_of": said_of(merged),
        **lists,
    }
    (args.out / "ranked.json").write_text(json.dumps(said, ensure_ascii=False, indent=1) + "\n")
    (args.out / "report_full.md").write_text(full)
    (args.out / "report.md").write_text(cut(full))
    print(", ".join(f"{n} {len(lists[n])}" for n in LISTS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
