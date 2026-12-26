"""Put the independent review beside the questions it is about, and let it settle only what it shows.

    confirm.py --pack <evidence dir> --tree <AKLR tree> --merged merged.json --out reviewed.json reviews.json ...

A review file: {"schema": "aklr-review/1", "by": "<who>", "reviews": [{"id": "Q2", "stands": true, "reason": "...",
"evidence": [{"file": "...", "line": 0, "says": "..."}], "suggests": null, "plugin_rule": {...}}]}.

A question stands only when its review says so, gives a reason and cites at least one line that the sources have;
what else it cites and no source has is kept in "evidence_unread". Beyond that a
review can do two things. It can say of a function whose plugin rule no program could read that a route may hang on it,
with the lines that show it. And it can say what a reservation of the answer's author is about: one that only doubts the
gain, the speed, the accuracy or the plugin rule does not hold a question, since those are settled by the ranking, by the
measurements a kernel has to pass and by the checker's own reading; it goes along as something to settle first. The author and the reviewer have to say so both, each
for itself. No verdict changes here, and no other hold is lifted.
"""

import argparse
import ast
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check  # noqa: E402

KINDS = ("no_aiter_call", "more_than_one")


def cited(pack, said, what):
    """At least one line, every one of them in a source the sample was matched to."""
    check.need(isinstance(said, list) and said, f"{what} cites no source line")
    for one in said:
        pack.line(one, what)
    return said


def seen_in_source(pack, said):
    """What of the evidence is no line of a matched source; there must be one that is."""
    check.need(isinstance(said, list) and said, "the review's evidence cites no source line")
    unread = []
    for one in said:
        try:
            pack.line(one, "the review's evidence")
        except (check.Unverified, KeyError, TypeError) as error:
            unread.append(str(error))
    check.need(
        len(unread) < len(said),
        f"none of the review's evidence lines can be checked: {unread[0] if unread else ''}",
    )
    return unread


def frames_under(pack, question, site):
    """The frames inside the function of the call site, on every sampled stack of the question that passes it."""
    for i in question["covers"]:
        for stack in check.stacks_of(pack, i):
            at = check.through(pack, site, stack)
            if at is not None:
                yield from stack["frames"][:at]


def callees_at(path, wanted):
    """{line: what is called in the statement on it} of a source file, for the wanted lines."""
    tree, out = ast.parse(path.read_text(errors="replace")), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for line in range(node.lineno, node.func.end_lineno + 1):
                if line in wanted:
                    out.setdefault(line, set()).add(ast.unparse(node.func))
    return out


def rule_shown(pack, question, said):
    """The function is no wrapper of one aiter call: it calls none, or two cited lines of it call different things.
    What the sampled calls were counted to do outweighs either."""
    check.need(
        isinstance(said, dict) and said.get("rule") == "ok",
        "the reviewer does not say it keeps the plugin rule either",
    )
    check.need(said.get("kind") in KINDS and said.get("why"), "plugin_rule needs a kind and a why")
    lines = cited(pack, said.get("lines"), "plugin_rule.lines")
    for one in question["originals"]:
        site = one["call_site"]
        package, path, *_ = pack.line(site, "call_site")
        held = pack.holder(site)
        check.need(
            package not in ("aiter", "aklr") and held, "call_site is not a function of the framework itself"
        )
        inside = {
            w["line"] for w in lines if pack.resolve(w["file"])[1] == path and held[0] <= w["line"] <= held[1]
        }
        ran = check.as_it_ran(pack, one, check.hooked_targets(pack, one)[0][0])
        check.need(ran is None or ran[0] == "ok", f"the sampled launches say the opposite: {ran and ran[1]}")
        if said["kind"] == "more_than_one":
            called = callees_at(path, inside)
            different = {name for names in called.values() for name in names}
            check.need(
                len(called) >= 2 and len(different) >= 2,
                "to say that it wraps more than one call, cite at least two lines of this function that call different things",
            )
            continue
        check.need(inside, "no line of plugin_rule.lines is inside this function")
        aiter = [f for f in frames_under(pack, question, site) if f.get("package") == "aiter"]
        check.need(not aiter, "it is said to call no AITER, yet a sampled stack has an AITER frame under it")
        ops = {str(o.get("op")) for i in question["covers"] for o in pack.items[i].get("native_args", [])}
        ops = sorted(op for op in ops if op.startswith("aiter::"))
        check.need(
            not ops, f"it is said to call no AITER, yet these operators were sampled: {', '.join(ops)}"
        )


def settled(question, review):
    """[{"kind", "said", "review_kind", "review"}] of the reservations, when every one of them is settled elsewhere by the
    word of its author and by that of the reviewer, who was shown the text alone."""
    dispatch = question["dispatch"]
    said, kinds, judged = dispatch.get("said") or [], dispatch.get("kinds") or [], review.get("reservations")
    check.need(review.get("stands") is True, "the review does not confirm the question")
    check.need(said and len(kinds) == len(said), "a reservation does not say what it is about")
    check.need(
        isinstance(judged, list) and len(judged) == len(said), "the reviewer did not judge every reservation"
    )
    out = []
    for text, kind, one in zip(said, kinds, judged):
        check.need(kind in check.SETTLED_ELSEWHERE, f"its author says it is about: {kind}")
        check.need(
            isinstance(one, dict) and str(one.get("why") or "").strip(), "the reviewer gives no reason"
        )
        check.need(
            one.get("kind") in check.SETTLED_ELSEWHERE, f"the reviewer says it is about: {one.get('kind')}"
        )
        if "plugin_rule" in (kind, one["kind"]):
            rules = {original.get("plugin_rule") for original in question["originals"]}
            check.need(
                rules == {"ok"}, f"by its own reading the plugin rule is: {', '.join(map(str, rules))}"
            )
        out.append({"kind": kind, "said": text, "review_kind": one["kind"], "review": one["why"]})
    return out


def confirmed(pack, question, review):
    """The question with its review, which counts only as far as it is shown."""
    if review is None:
        return question | {"review": {"stands": None, "reason": "no independent review", "by": None}}
    review = dict(review)
    if review.get("stands") is True:
        try:
            check.need(str(review.get("reason") or "").strip(), "no reason given")
            review |= {"evidence_unread": seen_in_source(pack, review.get("evidence"))}
        except (check.Unverified, KeyError, TypeError, AttributeError) as error:
            review |= {
                "stands": None,
                "claimed": True,
                "reason": f"the reviewer says it stands, but the evidence cannot be checked: {error}",
            }
    elif review.get("stands") is not False:
        review["stands"] = None
    out = question | {"review": review}
    holds = list((question.get("dispatch") or {}).get("holds") or [])
    if "rule_unread" in holds and review.get("plugin_rule"):
        try:
            rule_shown(pack, question, review["plugin_rule"])
            holds.remove("rule_unread")
            review["rule_accepted"] = True
        except (check.Unverified, KeyError, TypeError, AttributeError) as error:
            review["rule_accepted"], review["rule_refused"] = False, str(error)
            if isinstance(review["plugin_rule"], dict) and review["plugin_rule"].get("rule") == "wraps_one":
                holds[holds.index("rule_unread")] = "replaces_aiter"
        out["dispatch"] = question["dispatch"] | {"holds": holds, "to": "hold" if holds else "suggest"}
    if "doubted" in holds:
        try:
            first = settled(question, review)
            holds = [h for h in holds if h != "doubted"]
            out["dispatch"] = out["dispatch"] | {
                "holds": holds,
                "to": "hold" if holds else "suggest",
                "settle_first": first,
            }
        except (check.Unverified, KeyError, TypeError) as error:
            review["reservation_kept"] = str(error)
    return out


def outcome_of(question):
    """What a review made of a question, without its words."""
    dispatch = question.get("dispatch") or {}
    kinds = [[one["kind"], one["review_kind"]] for one in dispatch.get("settle_first") or []]
    return [question["review"]["stands"], dispatch.get("holds"), kinds]


def agreed(pack, question, reviews):
    """The question with its reviews. Several count only where each of them alone makes the same of it, so that their
    order decides nothing."""
    each = [confirmed(pack, question, review) for review in reviews or [None]]
    if all(outcome_of(one) == outcome_of(each[0]) for one in each):
        return each[0]
    split = {"stands": None, "reason": f"the {len(reviews)} reviews of it disagree"}
    return confirmed(pack, question, split | {"by": [r["by"] for r in reviews], "each": reviews})


def join(pack, merged, files):
    """The merged questions, each with what was written of it in review."""
    of = {}
    for said in files:
        for review in said.get("reviews", []):
            of.setdefault(review.get("id"), []).append(review | {"by": said.get("by")})
    known = {q["id"] for q in merged["questions"]}
    strangers = sorted(str(i) for i in of if i not in known)
    if strangers:
        raise SystemExit(
            f"the reviews name questions the question list does not have: {', '.join(strangers)}"
        )
    out = []
    for question in merged["questions"]:
        reviews = of.get(question["id"], [])
        if question["verdict"] in check.LISTED or reviews:
            question = agreed(pack, question, reviews)
        out.append(question)
    return merged | {"questions": out}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pack", required=True)
    parser.add_argument("--merged", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("reviews", nargs="*", type=Path)
    check.add_tree_argument(parser)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists already: it is written once")
    reviews = [json.loads(p.read_text()) for p in args.reviews]
    result = join(check.open_pack(parser, args.pack, args.tree), json.loads(args.merged.read_text()), reviews)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    listed = [q for q in result["questions"] if q["verdict"] in check.LISTED]
    stands = sum(q["review"]["stands"] is True for q in listed)
    print(f"{len(listed)} takeable or lacking-kernel questions, {stands} confirmed by the independent review")
    return 0


if __name__ == "__main__":
    sys.exit(main())
