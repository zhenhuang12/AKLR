"""Join the groups' answers into one, check it, make one question of each takeover place and freeze the lot.

    merge.py --pack <evidence dir> --tree <AKLR tree> --out <new dir> g1/answers.json g2/answers.json ...

A group is named after the folder its file is in. An item covered twice or not at all stops the merge; nothing is
filled in. Only checked entries of one verdict are joined, when they name the same route, or the same contract at the
same call site; what every entry said is kept beside the question made of it.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check  # noqa: E402

PLACED = ("declined", "route_missing", "points_missing")
SAYS_OF_A_PLACE = (
    *PLACED,
    "taken_over",
    "fused_elsewhere",
    "new_contract",
)  # verdicts that can contradict there
NAMES = {
    "declined": "takeover declined",
    "route_missing": "route missing",
    "taken_over": "already taken over",
    "aklr_direct": "AKLR kernel, no contract",
    "fused_elsewhere": "already fused",
    "points_missing": "rows / measurements missing",
    "new_contract": "needs a new contract",
    "waiting": "waiting",
    "copy_only": "copy only",
    "undecided": "undecided",
}


def coverage_faults(pack, groups):
    """What stops a merge: entries without covers, items the pack does not have, covered twice or not at all."""
    faults, seen = [], {}
    for group, entries in groups.items():
        for entry in entries:
            covers = entry.get("covers") if isinstance(entry, dict) else None
            if not (isinstance(covers, list) and covers and all(isinstance(i, str) for i in covers)):
                faults.append(f"{group} has an entry without covers: {str(entry)[:80]}")
                continue
            for i in covers:
                seen.setdefault(i, []).append(f"{group}:{entry.get('id')}")
    faults += [f"covered twice: {i} ({', '.join(at)})" for i, at in sorted(seen.items()) if len(at) > 1]
    faults += [f"left out: {i}" for i in sorted(set(pack.items) - set(seen))]
    faults += [f"not in the evidence pack: {i}" for i in sorted(set(seen) - set(pack.items))]
    return faults


def place_of(pack, at):
    """The function that holds a cited line: (file, first line, last line)."""
    return (str(pack.resolve(at["file"])[1]), *pack.holder(at))


def keys_of(pack, entry):
    """The names a takeover place goes by. Two entries with one key in common are about one place."""
    takeover, site = entry.get("takeover") or {}, entry["call_site"]
    keys = {("site", *place_of(pack, site), site["line"], takeover.get("contract"))}
    if takeover.get("route"):
        try:
            keys.add(("route", *place_of(pack, takeover["route"])))
        except (check.Unverified, KeyError, TypeError):
            pass  # only a declined route is checked; one that names no function in the sources names no place
    return keys


def grouped(pack, entries):
    """Entries of one verdict that share a key, in the order given."""
    groups = []
    for entry in entries:
        keys = keys_of(pack, entry)
        same = [g for g in groups if g["verdict"] == entry["verdict"] and g["keys"] & keys]
        if not same:
            groups.append({"verdict": entry["verdict"], "keys": keys, "members": [entry]})
            continue
        for other in same[1:]:  # this entry ties two groups together
            same[0]["keys"] |= other["keys"]
            same[0]["members"] += other["members"]
            groups.remove(other)
        same[0]["keys"] |= keys
        same[0]["members"].append(entry)
    return groups


def together(said):
    """The question is handed out only when every entry of it is."""
    holds = [h for h in check.HOLDS if any(h in one["holds"] for one in said)]
    reserved = [s for s in said if s["said"]]
    out = {"to": "hold" if holds else "suggest", "holds": holds, "said": [s["said"] for s in reserved]}
    # of what kind each reservation is, None where its author did not say
    return out | (
        {"kinds": [s.get("kind") for s in reserved]} if any(s.get("kind") for s in reserved) else {}
    )


def reached(pack, members):
    """How much of each item the change reaches: what passes its call site, and of that what the contract takes."""
    return {
        i: round(part * (m.get("taken") or {}).get(i, 1.0), 4)
        for m in members
        for i, part in check.reached(pack, m).items()
    }


def launches(pack, members, covers):
    """{item: {n: its part of the item}}: which launches the question counts, of what it covers and of what its takeover
    makes unnecessary beside that, by the stacks they came from (see check.passing). A stack of two members is one."""
    out = {}
    for member in members:
        gone = [i for i in member.get("removes") or {} if i not in covers]
        for i in [*member["covers"], *gone]:
            if here := check.passing(pack, member["call_site"], i):
                out.setdefault(i, {}).update(here)
    return out


def removed(members, covers, counted):
    """{item: how much of it}: what the takeover makes unnecessary beside what the question covers."""
    gone = dict.fromkeys(i for m in members for i in m.get("removes") or {} if i not in covers)
    return {i: round(sum(counted[i].values()), 4) for i in gone}


def left_open(members, covers, gone):
    """{item: how much of it}: what the takeover may make unnecessary as well, and nothing shows it."""
    held = [m.get("removes_open") or {} for m in members]
    items = dict.fromkeys(i for one in held for i in one if i not in covers and i not in gone)
    return {i: max(one.get(i, 0.0) for one in held) for i in items}


# Holds of two kinds. These say that an entry's own answer is not well written, and keep back only the entry that has
# them. Every other hold is said of the work at the place (a reservation, a numeric difference, a plugin rule), and
# holds every part of the place, whichever entry raised it.
OWN = ("does_not_bind", "params_incomplete", "incomplete")


def holds_of(member):
    return check.dispatched_as(member)["dispatch"]["holds"]


def parts(members):
    """The entries of one place, apart by what keeps each back by itself, so that an argument list that does not bind
    or is not all written, or a missing field, keeps back only the entries that have it."""
    if members[0]["verdict"] not in check.LISTED:
        return [members]
    split = {}
    for member in members:
        split.setdefault(tuple(h for h in OWN if h in holds_of(member)), []).append(member)
    return list(split.values())


def of_the_place(member):
    """What an entry of another part of the place says of the work there, with the author's words for a reservation."""
    settled = check.dispatched_as(member)["dispatch"]
    holds = [h for h in settled["holds"] if h not in OWN]
    return {
        "holds": holds,
        "said": settled["said"] if "doubted" in holds else None,
        "kind": settled.get("kind"),
    }


def question_of(pack, members, place=None):
    """One question of ``members``; ``place`` is every entry of their takeover place, when they are only a part."""
    place = place or members
    elsewhere = [m for m in place if all(m is not mine for mine in members)]
    covers = [i for m in members for i in m["covers"]]
    known = [i for i in covers if i in pack.shares]
    takeable, listed = (members[0]["verdict"] in kinds for kinds in (check.TAKEABLE, check.LISTED))
    binding = [m for m in members if not (m.get("params_do_not_bind") or m.get("params_incomplete"))]
    ready = bool(binding) and all(m.get("after_wiring") == "ready" for m in binding)
    rule = min((m.get("plugin_rule", "unclear") for m in place), key=check.RULES.index) if takeable else None
    counted = launches(pack, members, covers) if listed else {}
    gone = removed(members, covers, counted) if listed else {}
    unsure = left_open(members, covers, gone) if listed else {}
    return {
        "verdict": members[0]["verdict"],
        **({"after_wiring": "ready" if ready else "needs_points"} if takeable else {}),
        **({"params_bind": bool(binding), "plugin_rule": rule} if takeable else {}),
        **(
            {
                "dispatch": together(
                    [check.dispatched_as(m)["dispatch"] for m in members]
                    + [of_the_place(m) for m in elsewhere]
                )
            }
            if listed
            else {}
        ),
        "from": [m.get("id") for m in members],
        "covers": covers,
        "share": round(sum(pack.shares[i] for i in known), 4),
        **({"reached": reached(pack, members)} if listed else {}),
        **({"removes": gone} if gone else {}),
        **({"removes_open": unsure} if unsure else {}),
        **({"launches": counted} if listed else {}),
        "originals": members,
    }


def disagreements(pack, questions):
    """(conflicts: one place with different verdicts; near: places that look alike and were left apart)."""
    conflicts, near = [], []
    sited = [q for q in questions if q["verdict"] in SAYS_OF_A_PLACE]
    for n, a in enumerate(sited):
        for b in sited[n + 1 :]:
            if "place" in a and a.get("place") == b.get("place"):
                continue  # two parts of one place, split above
            x, y = a["originals"][0], b["originals"][0]
            ids = [*a["from"], *b["from"]]
            keys_a = {k for m in a["originals"] for k in keys_of(pack, m)}
            keys_b = {k for m in b["originals"] for k in keys_of(pack, m)}
            function_a, function_b = place_of(pack, x["call_site"]), place_of(pack, y["call_site"])
            line_a, line_b = x["call_site"]["line"], y["call_site"]["line"]
            contract_a, contract_b = (
                (x.get("takeover") or {}).get("contract"),
                (y.get("takeover") or {}).get("contract"),
            )
            same_line = function_a == function_b and line_a == line_b
            if a["verdict"] != b["verdict"]:
                if keys_a & keys_b or same_line:
                    conflicts.append({"ids": ids, "verdicts": [a["verdict"], b["verdict"]]})
            elif a["verdict"] not in PLACED:
                continue
            elif same_line:
                near.append(
                    {"ids": ids, "why": f"same call site, different contracts: {contract_a} / {contract_b}"}
                )
            elif function_a == function_b and contract_a == contract_b:
                near.append(
                    {
                        "ids": ids,
                        "why": f"same function and contract, different call lines: {line_a} / {line_b}",
                    }
                )
    return conflicts, near


def arrange(pack, items):
    """The questions out of checked entries."""
    placed = [e for e in items if e["verdict"] in PLACED]
    others = [e for e in items if e["verdict"] not in PLACED]
    questions = []
    for n, group in enumerate(grouped(pack, placed)):
        split = parts(group["members"])
        for members in split:
            question = question_of(pack, members, group["members"])
            questions.append(question | ({"place": n} if len(split) > 1 else {}))
    questions += [question_of(pack, [e]) for e in others]
    conflicts, near = disagreements(pack, questions)
    questions.sort(key=lambda q: (q["verdict"] not in check.TAKEABLE, -q["share"]))
    for n, question in enumerate(questions, 1):
        question["id"] = f"Q{n}"
    places = {}
    for question in questions:
        if "place" in question:
            places.setdefault(question.pop("place"), []).append(question)
    for split in places.values():
        for question in split:
            question["same_place"] = [other["id"] for other in split if other is not question]
    return {"questions": questions, "conflicts": conflicts, "near": near}


def join(pack, entries):
    """Check the entries of all groups together and make the questions."""
    checked = check.check(pack, {"items": entries})
    return {"checked": checked, "aklr_direct": direct_items(pack)} | arrange(pack, checked["items"])


def direct_items(pack):
    """What AKLR emits with no contract, read off the pack and listed whatever the answers say of it."""
    return [
        {
            "id": i,
            "kernel": item["kernels"][0]["name"],
            "share": pack.shares.get(i, 0),
            "launched_at": item["origin"].get("launched_at", []),
        }
        for i, item in sorted(pack.items.items())
        if check.launched_directly(pack, i)
    ]


def lines_of(question):
    """A takeable question for a person."""
    out = [f"#### {question['id']} · {question['share']:.1%} · {NAMES[question['verdict']]}"]
    out.append(f"Covers {' '.join(question['covers'])}; from {', '.join(question['from'])}")
    if question.get("same_place"):
        out.append(
            f"Same takeover place as {', '.join(question['same_place'])}; apart by what keeps an entry back by itself"
        )
    for one in question["originals"]:
        site, takeover = one["call_site"], one["takeover"]
        out.append(f"\n**{one['id']}**: {one['why']}")
        out.append(f"- Framework site: `{site['file']}:{site['line']}` `{site['function']}`")
        args = "; ".join(f"{a['name']} {a['shape']} {a.get('dtype')}" for a in one["args"])
        out.append(f"- Arguments: {args}")
        way = [f"contract `{takeover.get('contract')}`"]
        if takeover.get("params"):
            way.append(f"parameters {json.dumps(takeover['params'], ensure_ascii=False)}")
        if takeover.get("route"):
            route = takeover["route"]
            way.append(f"route `{route['file']}:{route['line']}` `{route['function']}`")
        out.append(f"- AKLR takeover: {'; '.join(way)}; to change: {takeover.get('change')}")
        if one.get("declines"):
            said = one["declines"]
            out.append(f"- Declining condition: `{said['file']}:{said['line']}` `{said['source']}`")
        if one.get("after_wiring_note"):
            out.append(f"- Served as soon as it is wired: {one['after_wiring']} ({one['after_wiring_note']})")
        if one.get("params_do_not_bind"):
            out.append(f"- ⚠ The arguments do not bind, correct them: {one['params_do_not_bind']}")
        if one.get("params_incomplete"):
            missing = ", ".join(one["params_incomplete"]["missing"])
            out.append(f"- ⚠ params does not name every tensor the contract needs, missing: {missing}")
        if one.get("plugin_rule"):
            out.append(f"- Plugin rule: {one['plugin_rule']} ({one.get('plugin_rule_basis')})")
        if one.get("numeric_difference"):
            out.append(
                f"- ⚠ Numeric difference from native (needs a person's approval): {one['numeric_difference']}"
            )
        for why in [one.get("note"), *one.get("derived_unchecked", []), *one.get("view_notes", [])]:
            if why:
                out.append(f"- Checker's note: {why}")
        for e in one["evidence"]:
            out.append(f"- Evidence: `{e.get('file')}` {e.get('at')}: {e.get('says')}")
    return out


def brief(question):
    """One line per entry for what is not takeable."""
    out = []
    for one in question["originals"]:
        reason = one.get("why")
        if one["verdict"] == "undecided":
            if one.get("rejected_because"):
                reason = f"was {one.get('claimed_verdict')}, sent back: {'; '.join(one['rejected_because'])}"
            else:
                reason = f"missing: {one.get('missing')}"
        site = one.get("call_site") if isinstance(one.get("call_site"), dict) else {}
        where = f"`{site.get('file')}:{site.get('line')}` " if site else ""
        ids = " ".join(map(str, one["covers"]))
        out.append(f"- {question['id']} {question['share']:.1%} {one.get('id')} ({ids}) {where}{reason}")
    return out


def for_people(joined, denominator):
    questions = joined["questions"]
    of = {v: [q for q in questions if q["verdict"] == v] for v in NAMES}
    can = [q for q in questions if q["verdict"] in check.LISTED]
    out = ["# Checked questions (before the independent review)", ""]
    out.append(
        "The program checked facts only (stacks, arguments, binding, declining conditions); nothing ran on a card "
        "and a share is not a gain. What to dispatch is read from the ranked report."
    )
    out.append(f"Denominator of the shares: {denominator}")
    out += ["", "| verdict | questions | total share |", "|---|---|---|"]
    out += [f"| {NAMES[v]} | {len(q)} | {sum(x['share'] for x in q):.1%} |" for v, q in of.items()]
    out += ["", f"## Takeable questions and questions lacking kernels ({len(can)})"]
    free = [q for q in can if q["dispatch"]["to"] == "suggest"]
    sections = [
        (
            "no hold: served once the interface is changed",
            [q for q in free if q.get("after_wiring") == "ready"],
        ),
        (
            "no hold: kernels, rows or measurements to add",
            [q for q in free if q.get("after_wiring") != "ready"],
        ),
        ("on hold", [q for q in can if q["dispatch"]["to"] != "suggest"]),
    ]
    counts = [f"{len(held)} questions, {sum(q['share'] for q in held):.1%}" for _, held in sections]
    out += [f"- {title}: {count}" for (title, _), count in zip(sections, counts)]
    for (title, held), count in zip(sections, counts):
        out += ["", f"### {title} ({count})"]
        for question in held:
            out += ["", *lines_of(question)]
            if question["dispatch"]["holds"]:
                out.append(
                    f"- Held because: {'; '.join(check.HOLDS[h] for h in question['dispatch']['holds'])}"
                )
    sections = (
        ("Already taken over", ("taken_over",)),
        ("Already fused", ("fused_elsewhere",)),
        ("Needs a new contract", ("new_contract",)),
        ("Waiting", ("waiting",)),
        ("Copy only, not taken up", ("copy_only",)),
        ("Undecided", ("undecided",)),
    )
    for title, verdicts in sections:
        held = [q for v in verdicts for q in of[v]]
        out += ["", f"## {title} ({len(held)} questions, {sum(q['share'] for q in held):.1%})"]
        out += [line for q in held for line in brief(q)]
    direct = joined.get("aklr_direct", [])
    out += [
        "",
        f"## AKLR kernels with no contract ({len(direct)} items, {sum(d['share'] for d in direct):.1%})",
    ]
    out += [
        f"- {d['id']} {d['share']:.1%} `{d['kernel']}`, launched at {', '.join(d['launched_at'][:3]) or 'not recorded'}"
        for d in direct
    ] or ["none"]
    out += ["", "## Conflicting verdicts (not merged)"]
    out += [
        f"- {' / '.join(c['verdicts'])}: {', '.join(map(str, c['ids']))}" for c in joined["conflicts"]
    ] or ["none"]
    out += ["", "## Alike but not merged"]
    out += [f"- {n['why']}: {', '.join(map(str, n['ids']))}" for n in joined["near"]] or ["none"]
    return "\n".join(out) + "\n"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_groups(paths):
    raw, groups = {}, {}
    for path in map(Path, paths):
        name = path.resolve().parent.name
        if name in raw:
            raise SystemExit(f"two groups are named {name}")
        raw[name] = path.read_bytes()
        said = json.loads(raw[name])
        if not (isinstance(said, dict) and isinstance(said.get("items"), list)):
            raise SystemExit(f"{path} has no items list")
        groups[name] = said["items"]
    return raw, groups


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pack", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("answers", nargs="+")
    check.add_tree_argument(parser)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty: a frozen package is written once")
    pack = check.open_pack(parser, args.pack, args.tree)
    raw, groups = read_groups(args.answers)
    faults = coverage_faults(pack, groups)
    if faults:
        print("not merged:")
        print("\n".join(faults))
        return 2
    entries = [
        e | {"id": f"{group}:{e['id']}" if e.get("id") else None} for group, es in groups.items() for e in es
    ]
    joined = join(pack, entries)
    denominators = {i.get("time", {}).get("denominator") for i in pack.items.values()} - {None}
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    for name, data in raw.items():
        (out / "inputs" / f"{name}.json").write_bytes(data)
    written = {
        "combined.json": {"schema": "aklr-discovery/1", "items": entries},
        "checked.json": joined["checked"] | {"source_usable": pack.usable, "frame_tiers": pack.frame_tiers},
        "merged.json": {
            "questions": joined["questions"],
            "conflicts": joined["conflicts"],
            "near": joined["near"],
            "aklr_direct": joined["aklr_direct"],
        },
        "made_from.json": {
            "pack_index": digest(pack.directory / "index.json"),
            "pack": str(pack.directory),
            "aklr_commits": pack.commits,
        }
        | {name: digest(HERE / name) for name in ("check.py", "merge.py", "aklr_bind.py")},
    }
    for name, value in written.items():
        (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=1))
    (out / "questions.md").write_text(
        for_people(joined, "; ".join(sorted(denominators)) or "see the evidence pack")
    )
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p.relative_to(out)}\n" for p in files))
    counts = {}
    for question in joined["questions"]:
        counts[question["verdict"]] = counts.get(question["verdict"], 0) + 1
    print(
        "questions after merging:",
        counts,
        "| conflicts",
        len(joined["conflicts"]),
        "| alike, not merged",
        len(joined["near"]),
    )
    print("frozen package:", out, "SHA256SUMS", digest(out / "SHA256SUMS")[:16])
    return 0


if __name__ == "__main__":
    sys.exit(main())
