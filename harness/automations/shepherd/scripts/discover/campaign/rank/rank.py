"""The checked questions of one sample as a list a person can act on, the most valuable first.

    rank.py --pack <evidence dir> --merged merged.json --out <new dir> [--about about.json] [--bounds bounds.json]

``--accuracy`` is what is asked of a contract whose error bounds would let a kernel be less exact than the native one,
which AKLR's validation does not compare. The program reads the bounds, from the pack's AKLR tree or from ``--bounds``:
what the answers say of it decides nothing.

    condition  (default) a new kernel may be written, and is only taken when its error is not above the native one's; a
               kernel that exists is held until the two were compared
    hold       such a question is held
    contract   the contract's own bounds are enough

It changes no verdict. It puts each question that AKLR could take over into one of four lists:

    reuse   wiring alone serves it: a measured, passing point exists for these sizes
    kernel  the interface fits, a kernel or a measurement is missing
    hold    disputed, or not confirmed by the independent review: listed with why, never handed out
    low     the most it could gain is under LOW of the step

The bound is what the step would save if every launch of the question took no longer than the shortest launches of the
sample take: its time in the step x (1 - launch floor / its median launch). It is an upper bound, not a forecast.
``about`` (JSON) says what the report is of: load, versions, commit, run, how it was made.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# the source trees whose frames a report shows of a stack
PACKAGES = ("aklr", "aiter", "sglang", "vllm")
ACCURACY = ("condition", "hold", "contract")
LOW = 0.001
COMMENT_LIMIT = 60000  # GitHub takes 65536 characters in one comment
LISTED = ("declined", "route_missing", "points_missing")
LISTS = ("reuse", "kernel", "hold", "low")
TITLES = {
    "reuse": "Interface reuse: wiring alone reaches a kernel that is measured",
    "kernel": "Kernel needed: the contract takes the call, a kernel or its measurement is missing",
    "hold": "On hold, not handed out",
    "low": "Low gain, not handed out",
}
NAMES = {
    "declined": "a route declined the call",
    "route_missing": "no route asks for the call",
    "points_missing": "wired, a kernel or its measurement is missing",
}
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
    "accuracy_line": "the contract's bounds are against a reference and allow more error than native: a person has to settle it",
    "accuracy_not_compared": "the error of the kernel that exists was never compared with the native one's",
    "rule_unread": "whether it keeps the plugin rule could not be decided",
    "does_not_bind": "the arguments do not bind as they are written",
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

    def bound(self, covers, reached=None):
        """(share of the step, upper bound of what the step saves) of the items together. Of an item only the part a
        change at the call site reaches can be saved."""
        share = gain = 0.0
        for i in covers:
            one = self.items.get(i)
            if not one or not all(
                isinstance(one.get(k), (int, float)) for k in ("us_per_step", "one_launch_us_median")
            ):
                raise SystemExit(f"time.json has no us_per_step and one_launch_us_median of {i}")
            part = one["us_per_step"] / self.step_us
            share += part
            if one["one_launch_us_median"] > self.floor_us:
                gain += part * (reached or {}).get(i, 1.0) * (1 - self.floor_us / one["one_launch_us_median"])
        return share, gain


def stack_of(pack, question):
    """One sampled stack of the question that passes the call site: the framework's and AKLR's frames, outer first."""
    site = question["originals"][0].get("call_site") or {}
    for i in question["covers"]:
        item = json.loads((pack / "items" / f"{i}.json").read_text())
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


def bounds_of(pack):
    """{contract: its error bounds that allow any error} of the pack's AKLR tree."""
    tree = json.loads((pack / "index.json").read_text())["inputs"]["tree"]["path"]
    command = [sys.executable, "-B", str(HERE / "error_bounds.py"), "--tree", tree]
    done = subprocess.run(command, capture_output=True, text=True, timeout=600)
    if done.returncode:
        raise SystemExit(f"the error bounds of AKLR's contracts cannot be read: {done.stderr[-400:]}")
    return json.loads(done.stdout.splitlines()[-1])


def accuracy_of(question, bounds, accuracy):
    """(holds by name, the condition a kernel has to meet or None). One contract that is not known counts as one that
    allows an error."""
    named = {(one.get("takeover") or {}).get("contract") for one in question["originals"]}
    loose = {str(c): bounds.get(c, ["its bounds could not be read"]) for c in named if bounds.get(c, True)}
    if question["verdict"] not in LISTED or not loose or accuracy == "contract":
        return {}, None
    said = "; ".join(f"{contract}: {', '.join(held)}" for contract, held in sorted(loose.items()))
    if accuracy == "hold":
        return {"accuracy_line": said}, None
    if question.get("after_wiring") == "ready":
        return {"accuracy_not_compared": said}, None
    return {}, (
        "On the same inputs the new kernel's measured error must not be above the native kernel's, or it is not taken; "
        f"passing the contract's bounds alone does not count ({said}). Compare every output against one reference with "
        "one metric. Margin: 5% of the native error, and 1 ulp more for a metric that takes a maximum. No tool measures "
        "the native kernel's error yet: that comes first"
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
    if which == "reuse":
        return "P1" if gain >= 0.005 else "P2"
    return "P2" if gain >= 0.01 else "P3"


def ranked(pack, merged, times, bounds, accuracy):
    lists = {name: [] for name in LISTS}
    for question in merged["questions"]:
        if question["verdict"] not in LISTED and not question.get("earlier"):
            continue
        share, gain = times.bound(question["covers"], question.get("reached"))
        holds = holds_of(question)
        by_bound, condition = accuracy_of(question, bounds, accuracy)
        if (
            accuracy == "contract" or condition
        ):  # settled by the bounds, or by what the new kernel has to show
            holds.pop("numeric_difference", None)
        holds |= by_bound
        ready = question.get("after_wiring") == "ready"
        which = "hold" if holds else "low" if gain < LOW else "reuse" if ready else "kernel"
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
                "gain_bound_of_request": end_to_end(times, gain),
                "priority": priority(which, gain) if which in ("reuse", "kernel") else None,
                "holds": holds,
                "accuracy_condition": condition,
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
    return lists


def end_to_end(times, gain):
    """The bound as a share of a request's time, when the sample says how much of it this phase is."""
    fraction = times.request.get("phase_fraction")
    return round(gain * fraction, 6) if isinstance(fraction, (int, float)) and 0 < fraction <= 1 else None


VERIFY = {
    "reuse": "Switch only this route in one and the same stack: first see in the log that the kernel serves, then compare the "
    "outputs, then the step time",
    "kernel": "Measure the kernel for these sizes on one GPU first, exact enough and no slower than the kernel that runs now; then "
    "wire the route and compare the outputs and the step time",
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
    if question["holds"]:
        said = "; ".join(
            HOLDS[h] + (f" ({plain(why)})" if why else "") for h, why in question["holds"].items()
        )
        out.append(f"- **Why it is on hold**: {said}")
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
        args = "; ".join(f"{code(a['name'])} {a['shape']} {a.get('dtype')}" for a in one["args"])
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
        if question.get("accuracy_condition"):
            out.append(f"- **Accuracy condition**: {plain(question['accuracy_condition'])}")
        if one.get("plugin_rule"):
            out.append(
                f"- **Plugin rule**: {plain(one['plugin_rule'])}. {plain(one.get('plugin_rule_basis'))}"
            )
        out.append(f"- **Analysis**: {plain(one.get('why'))}")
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


def report(lists, merged, times, about):
    given = lists["reuse"] + lists["kernel"]
    out = ["## What AKLR could take over in this sample", ""]
    out += [f"- {plain(k)}: {plain(v)}" for k, v in about.items()]
    total = sum(q["gain_bound_of_step"] for q in given)
    out += [
        "",
        f"**{len(given)} to hand out** (interface reuse {len(lists['reuse'])}, kernel needed {len(lists['kernel'])}), "
        f"together at most {total:.2%} of the step; on hold {len(lists['hold'])}, low gain {len(lists['low'])}.",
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
    if given:
        out += [
            "| Priority | Question | Kind | Call site | Contract | At most of the step |",
            "|---|---|---|---|---|---|",
        ]
        for which in ("reuse", "kernel"):
            out += [
                f"| {q['priority']} | {q['id']} | {'interface reuse' if which == 'reuse' else 'kernel needed'} | "
                f"{code(q['call_site']['function'])} | {code(q['contract'])} | {q['gain_bound_of_step']:.2%} |"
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
    parser.add_argument(
        "--bounds", type=Path, help="{contract: [bounds that allow an error]}, instead of the tree's own"
    )
    parser.add_argument("--accuracy", choices=ACCURACY, default="condition")
    args = parser.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: a ranked list is written once")
    merged = json.loads(args.merged.read_text())
    times = Times(json.loads((args.pack / "time.json").read_text()))
    about = json.loads(args.about.read_text()) if args.about else {}
    bounds = json.loads(args.bounds.read_text()) if args.bounds else bounds_of(args.pack)
    lists = ranked(args.pack, merged, times, bounds, args.accuracy)
    full = report(lists, merged, times, about)
    args.out.mkdir(parents=True, exist_ok=True)
    said = {
        "schema": "aklr-ranked/1",
        "about": about,
        "low_under": LOW,
        "accuracy": args.accuracy,
        "step_us_median": times.step_us,
        "step_from": times.step_from,
        "launch_floor_us": times.floor_us,
        "merged_sha256": hashlib.sha256(args.merged.read_bytes()).hexdigest(),
        "suggested": len(lists["reuse"]) + len(lists["kernel"]),
        **lists,
    }
    (args.out / "ranked.json").write_text(json.dumps(said, ensure_ascii=False, indent=1) + "\n")
    (args.out / "report_full.md").write_text(full)
    (args.out / "report.md").write_text(cut(full))
    print(", ".join(f"{n} {len(lists[n])}" for n in LISTS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
