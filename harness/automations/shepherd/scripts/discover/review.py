"""The independent review of a discovery run: fresh agents try to refute each question's conclusion.

A reviewer is given what was concluded and the places it cites, not why: the reasons, notes and remarks of the agents
that concluded it are left out. What a reviewer wrote is passed on to the checker's confirm.py, which decides how far
it counts; an entry that does not say what it must is left out, and nothing is filled in for it.
"""

import json
from pathlib import Path

REASONING = {"why", "note", "says", "reason", "missing"}
# What an agent or the checker said about its own conclusion: not part of the conclusion. A declared numeric
# difference is part of it: a reviewer refuses a takeover that differs and does not say so.
ASIDE = {"id", "dispatch", "cost", "risk", "plugin_rule", "plugin_rule_basis"}
ASIDE |= {
    "rejected_because",
    "claimed_verdict",
    "claimed_after_wiring",
    "params_do_not_bind",
    "after_wiring_note",
}
ASIDE |= {"derived_unchecked", "view_notes", "numerics_refused"}
PER_REVIEWER = 6
INSTRUCTIONS = Path(__file__).with_name("review_task.md")


def nothing_to_refute(schema):
    """The verdicts that conclude nothing: by the checker's list, those that ask only for what is missing."""
    return {name for name, needs in (schema or {}).get("verdicts", {}).items() if list(needs) == ["missing"]}


def without_reasoning(value):
    if isinstance(value, dict):
        return {k: without_reasoning(v) for k, v in value.items() if k not in REASONING}
    if isinstance(value, list):
        return [without_reasoning(v) for v in value]
    return value


def number_formats(said):
    """``numerics`` as a reviewer is told it. What an answer says each side computes in is the conclusion the
    reviewer is asked to check against the sources, so here ``says`` stays."""
    sides = {
        side: {k: v for k, v in said[side].items() if k in ("says", "file", "line")}
        for side in ("native", "aklr")
        if isinstance(said.get(side), dict)
    }
    return sides | {"same": said.get("same")}


def told(original):
    """One agent's conclusion without why it was reached."""
    out = without_reasoning({k: v for k, v in original.items() if k not in ASIDE})
    if isinstance(original.get("numerics"), dict):
        out["numerics"] = number_formats(original["numerics"])
    return out


def claim(question):
    """What a reviewer is told of one question."""
    kept = ("id", "verdict", "after_wiring", "covers", "share")
    said = {k: question[k] for k in kept if k in question}
    if "rule_unread" in (question.get("dispatch") or {}).get("holds", []):
        said["judge_plugin_rule"] = True
    if "doubted" in (question.get("dispatch") or {}).get("holds", []):
        # the words alone: what their author says they are about, the reviewer is to say for itself
        said["judge_reservations"] = list(question["dispatch"].get("said") or [])
    said["claims"] = [told(original) for original in question.get("originals", [])]
    return said


def assignments(questions, skip=(), per_reviewer=PER_REVIEWER):
    """``{reviewer: [question, ...]}`` in the questions' order, without the verdicts in ``skip``."""
    asked = [q for q in questions if q.get("verdict") not in skip]
    return {
        f"r{n + 1}": asked[at : at + per_reviewer] for n, at in enumerate(range(0, len(asked), per_reviewer))
    }


def prompts(questions, skip=(), per_reviewer=PER_REVIEWER):
    """``{reviewer: prompt}``; the placeholders are filled in where the agents are started."""
    task = INSTRUCTIONS.read_text()
    return {
        name: task
        + "\n## The questions you review\n\n```json\n"
        + json.dumps([claim(q) for q in assigned], ensure_ascii=False, indent=1)
        + "\n```\n"
        for name, assigned in assignments(questions, skip, per_reviewer).items()
    }


def cited(evidence):
    """The source lines an entry cites, as the checker reads them: relative to a source root, or absolute."""
    out = []
    for one in evidence if isinstance(evidence, list) else []:
        if isinstance(one, dict) and isinstance(one.get("file"), str):
            out.append(one | {"file": one["file"].removeprefix("aklr_tree/")})
    return out


def read_reviews(answer, assigned):
    """``{question id: entry}`` of one reviewer's review.json, for the questions in ``assigned`` only. A question that has
    several entries which are not the same is not decided, whatever each says and whichever comes last."""
    entries = {}
    try:
        for entry in json.loads(answer)["reviews"]:
            if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                entries.setdefault(entry["id"], []).append(entry)
    except (ValueError, KeyError, TypeError):
        return {}
    out = {}
    for key, told in entries.items():
        entry = told[0]
        if len({json.dumps(one, sort_keys=True) for one in told}) > 1:
            reason = f"the reviewer wrote {len(told)} different entries for this question"
            entry = {"stands": None, "reason": reason, "evidence": []}
        stands, reason = entry.get("stands"), entry.get("reason")
        if key not in assigned or "stands" not in entry or not isinstance(stands, (bool, type(None))):
            continue
        if not (isinstance(reason, str) and reason.strip()):
            continue
        kept = {
            "id": key,
            "stands": stands,
            "reason": reason.strip(),
            "evidence": cited(entry.get("evidence")),
        }
        if isinstance(entry.get("suggests"), str) and entry["suggests"].strip():
            kept["suggests"] = entry["suggests"].strip()
        if isinstance(entry.get("plugin_rule"), dict):
            rule = entry["plugin_rule"]
            kept["plugin_rule"] = rule | ({"lines": cited(rule["lines"])} if "lines" in rule else {})
        if isinstance(entry.get("reservations"), list):
            # one for each text, in order: what says nothing keeps its place, so that no other entry moves into it
            kept["reservations"] = [
                {k: one[k] for k in ("kind", "why") if isinstance(one.get(k), str)}
                if isinstance(one, dict)
                else {}
                for one in entry["reservations"]
            ]
        out[key] = kept
    return out


def review_file(by, entries):
    """What confirm.py reads; ``by`` is named by the program, not by the reviewer."""
    return {"schema": "aklr-review/1", "by": by, "reviews": list(entries)}


def same_claim(question):
    """A name for what a reviewer is told of a question: equal where the conclusion and the places are the same."""
    said = claim(question)
    said.pop("id", None)
    return json.dumps(said, ensure_ascii=False, sort_keys=True)


def challenged(reviewed):
    """``{group: [objection, ...]}``: the entries of the questions a reviewer refused and showed where to check."""
    out = {}
    for question in reviewed["questions"]:
        said = question.get("review") or {}
        if said.get("stands") is not False or not said.get("evidence"):
            continue
        for original in question.get("originals", []):
            group, _, item = str(original.get("id")).partition(":")
            objection = {"id": item, "reason": said["reason"], "evidence": said["evidence"]}
            if said.get("suggests"):
                objection["suggests"] = said["suggests"]
            out.setdefault(group, []).append(objection)
    return out


def settle(first, new):
    """A change that the second review turns down does not count. ``first`` and ``new`` are the reviewed lists of the
    two rounds; ``new`` is changed in place. A question the review turns down may hold parts that the first round had
    verified: each goes back as it was verified, as a question of its own. What is left of the question is
    ``undecided`` where its verdict changed after the first round (``earlier`` keeps what the first round said, the
    question itself keeps the second answer), and keeps its verdict, still turned down, where it did not.
    Returns ``{question id: [ids of the parts put back]}``."""
    questions, settled = [], {}
    for question in new["questions"]:
        covers = set(question["covers"])
        turned_down = (question.get("review") or {}).get("stands") is False
        verified = [
            q
            for q in first["questions"]
            if turned_down and (q.get("review") or {}).get("stands") is True and set(q["covers"]) <= covers
        ]
        if not (verified or (turned_down and "earlier" in question)):
            questions.append(question)
            continue
        back = {item for q in verified for item in q["covers"]}
        left = [item for item in question["covers"] if item not in back]
        if left:
            part = question | {"covers": left}
            if "earlier" in question:
                part["verdict"] = "undecided"
                about_it = [q for q in question["earlier"] if set(q["covers"]) & set(left)]
                part["earlier"] = about_it or question["earlier"]
            if back:
                said = [o for o in question["originals"] if set(o.get("covers") or ()) & set(left)]
                part["originals"] = said or question["originals"]
                if "share" in question:
                    taken = sum(q.get("share") or 0 for q in verified)
                    part["share"] = round(max(question["share"] - taken, 0), 4)
                if "reached" in question:
                    part["reached"] = {i: v for i, v in question["reached"].items() if i in left}
                if "launches" in question:
                    part["launches"] = {i: v for i, v in question["launches"].items() if i not in back}
            questions.append(part)
        put_back = [q | {"id": f"{question['id']}-kept{n}"} for n, q in enumerate(verified, 1)]
        questions += put_back
        settled[question["id"]] = [q["id"] for q in put_back]
    new["questions"] = questions
    return settled


def rejected(checked, groups):
    """``{group: [entry, ...]}``: what the checker did not take of the answers of ``groups``, and why."""
    out = {}
    for item in checked["items"]:
        group, _, name = str(item.get("id")).partition(":")
        if group in groups and item.get("rejected_because"):
            said = {"id": name, "claimed_verdict": item.get("claimed_verdict")}
            out.setdefault(group, []).append(said | {"rejected_because": item["rejected_because"]})
    return out


def answer_rejected(prompt, entries):
    """The prompt of a group whose second answers the checker rejected; {OUT}/previous.json now holds those."""
    return (
        prompt
        + "\n## Returned by the checker (still the same second answer, correct it once)\n\n"
        + "The checker returned the questions below of the answer you just gave, for these reasons. "
        + "{OUT}/previous.json now holds that answer. Correct what the reasons say; where you cannot, say "
        + "what is missing. Copy the questions not listed as they are. Still write the whole "
        + "{OUT}/answers.json.\n\n```json\n"
        + json.dumps(entries, ensure_ascii=False, indent=1)
        + "\n```\n"
    )


def answer_again(prompt, objections):
    """The prompt of a group asked once more; its earlier answers are in {OUT}/previous.json."""
    return (
        prompt
        + "\n## The review (you answer it this one time)\n\n"
        + "You gave one answer on this evidence, it is in {OUT}/previous.json. An independent review does "
        + "not take the questions below, for these reasons. Check each in the sources: where the review is "
        + "right, change the verdict or the way of taking over; where it is not, keep your verdict and say "
        + "in `why` what it rests on. Copy the questions not mentioned as they are. Still write the whole "
        + "{OUT}/answers.json.\n\n```json\n"
        + json.dumps(objections, ensure_ascii=False, indent=1)
        + "\n```\n"
    )
