"""Merging the groups' answers: what must stop it, what may become one question and what must not."""

import copy
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/discover/campaign/check")
)

import merge  # noqa: E402
from discover_check_world import (  # noqa: E402
    ARGS,
    CALLER,
    DECLINED,
    MISSING,
    MODEL_FRAME,
    NAMESAKE,
    ROUTE_AT,
    ROUTE_FRAME,
    SITE,
    TAKEN,
    TOLD,
    World,
    base,
    binding,
    changed,
    restack,
    tensor,
)


def place(at):
    return {"file": at["rel"], "line": at["line"], "function": at["function"]}


def undecided(covers, share, name="U"):
    return base("undecided", covers, share, id=name, missing="the route's log")


def flat(groups):
    """The entries as the merge hands them to the checker; taken here as already checked."""
    return [e | {"id": f"{g}:{e['id']}"} for g in groups for e in groups[g]]


def give(tmp_path, **groups):
    files = []
    for name, answers in groups.items():
        (tmp_path / "in" / name).mkdir(parents=True, exist_ok=True)
        path = tmp_path / "in" / name / "answers.json"
        path.write_text(json.dumps({"schema": "aklr-discovery/1", "items": answers}, ensure_ascii=False))
        files.append(str(path))
    return files


def run(tmp_path, world, **groups):
    out = tmp_path / "frozen"
    code = merge.main(
        ["--pack", str(world.pack), "--tree", str(world.tree), "--out", str(out), *give(tmp_path, **groups)]
    )
    return code, out


def merged_of(out):
    return json.loads((out / "merged.json").read_text())


def takeable(out):
    return [q for q in merged_of(out)["questions"] if q["verdict"] in ("declined", "route_missing")]


def two_declined(tmp_path, second_route=ROUTE_AT):
    """h04 and h02 both on the synthetic tree's route, answered by different groups."""
    w = World(tmp_path)
    restack(w, "h02", [ROUTE_FRAME, MODEL_FRAME])
    first = changed(DECLINED, id="A1")
    second = changed(DECLINED, id="A1", covers=["h02"], share=0.1, takeover__route=second_route)
    return w, {"g1": [first, undecided(["h01"], 0.2)], "g2": [second, undecided(["h03"], 0.05)]}


# coverage


@pytest.mark.parametrize(
    "groups, said",
    [
        (
            {"g1": [TAKEN, undecided(["h02", "h03"], 0.15)], "g2": [undecided(["h04", "h02"], 0.4)]},
            "covered twice: h02",
        ),
        ({"g1": [TAKEN, undecided(["h02", "h03"], 0.15)]}, "left out: h04"),
        ({"g1": [TAKEN, undecided(["h02", "h03", "h04", "h09"], 0.45)]}, "not in the evidence pack: h09"),
        ({"g1": [TAKEN, {"id": "B", "verdict": "undecided"}]}, "without covers"),
        (
            {"g1": [TAKEN, undecided(["h02", "h03", "h04"], 0.45), {"id": "B", "covers": []}]},
            "without covers",
        ),
    ],
    ids=["covered twice", "left out", "no such item", "no covers", "empty covers"],
)
def test_wrong_coverage_stops_the_merge_and_writes_nothing(tmp_path, capsys, groups, said):
    code, out = run(tmp_path, World(tmp_path), **groups)
    assert code != 0 and not out.exists() and said in capsys.readouterr().out


def test_two_files_of_one_group_name_are_refused(tmp_path):
    files = give(tmp_path, g1=[TAKEN])
    world = World(tmp_path)
    with pytest.raises(SystemExit, match="two groups are named"):
        merge.main(
            [
                "--pack",
                str(world.pack),
                "--tree",
                str(world.tree),
                "--out",
                str(tmp_path / "o"),
                *files,
                *files,
            ]
        )


def test_a_frozen_folder_is_never_written_again(tmp_path):
    w, groups = two_declined(tmp_path)
    assert run(tmp_path, w, **groups)[0] == 0
    with pytest.raises(SystemExit, match="is not empty"):
        run(tmp_path, w, **groups)


# what becomes one question


def test_one_route_in_two_groups_is_one_question(tmp_path):
    w, groups = two_declined(tmp_path)
    code, out = run(tmp_path, w, **groups)
    [question] = takeable(out)
    assert code == 0 and question["from"] == ["g1:A1", "g2:A1"] and question["covers"] == ["h04", "h02"]
    assert question["share"] == 0.4 and [o["why"] for o in question["originals"]] == ["because", "because"]


def test_a_route_cited_at_another_line_of_it_is_the_same_route(tmp_path):
    w, groups = two_declined(tmp_path, second_route=ROUTE_AT | {"line": 5})
    assert len(takeable(run(tmp_path, w, **groups)[1])) == 1


def declined_at(name, covers, line, function="Model.forward", route=ROUTE_AT):
    """A checked declined entry; its call site and route as given."""
    site = {"file": "sgl/model.py", "line": line, "function": function}
    return changed(DECLINED, id=name, covers=covers, call_site=site, takeover__route=route)


AT_FORWARD, AT_REDUCE, AT_OUTER = (3, "Model.forward"), (6, "Model.reduce"), (11, "Outer.forward")


OTHER_ROUTE = {"file": "aklr/plugins/sglang/route.py", "line": 13, "function": "other"}


def verdicts(got):
    return [q["from"] for q in got["questions"]]


def test_one_route_reached_from_two_places_is_one_question(tmp_path):
    pack = World(tmp_path).opened()
    second = declined_at("B", ["h02"], *AT_REDUCE, route=ROUTE_AT | {"line": 5})
    assert verdicts(merge.arrange(pack, [declined_at("A", ["h04"], *AT_FORWARD), second])) == [["A", "B"]]


def test_two_routes_from_two_places_are_two_questions(tmp_path):
    pack = World(tmp_path).opened()
    second = declined_at("B", ["h02"], *AT_REDUCE, route=OTHER_ROUTE)
    assert len(merge.arrange(pack, [declined_at("A", ["h04"], *AT_FORWARD), second])["questions"]) == 2


@pytest.mark.parametrize(
    "third",
    [(AT_REDUCE, OTHER_ROUTE), (AT_FORWARD, OTHER_ROUTE)],
    ids=["through the second's place", "tying both together"],
)
def test_places_that_share_a_name_through_another_are_one(tmp_path, third):
    pack = World(tmp_path).opened()
    first = declined_at("A", ["h04"], *AT_FORWARD)
    place, route = third
    if place == AT_REDUCE:  # A-B by the route, then C reaches them by B's call site alone
        entries = [
            first,
            declined_at("B", ["h02"], *AT_REDUCE),
            declined_at("C", ["h03"], *place, route=route),
        ]
    else:  # A and B share nothing until C shares one name with each
        second = declined_at("B", ["h02"], *AT_REDUCE, route=OTHER_ROUTE)
        entries = [first, second, declined_at("C", ["h03"], *AT_FORWARD, route=OTHER_ROUTE)]
    [question] = merge.arrange(pack, entries)["questions"]
    assert sorted(question["from"]) == ["A", "B", "C"] and question["covers"] and question["share"] == 0.45


def test_one_route_with_two_verdicts_is_a_conflict_wherever_it_is_called(tmp_path):
    pack = World(tmp_path).opened()
    second = changed(declined_at("B", ["h02"], *AT_REDUCE), verdict="points_missing")
    got = merge.arrange(pack, [declined_at("A", ["h04"], *AT_FORWARD), second])
    assert [sorted(c["ids"]) for c in got["conflicts"]] == [["A", "B"]]


@pytest.mark.parametrize("other", ["taken_over", "new_contract", "fused_elsewhere"])
def test_another_verdict_at_the_same_call_site_is_a_conflict(tmp_path, other):
    pack = World(tmp_path).opened()
    said = changed(TAKEN, id="B", covers=["h02"], verdict=other)
    got = merge.arrange(pack, [changed(MISSING, id="A"), said])
    assert [sorted(c["ids"]) for c in got["conflicts"]] == [["A", "B"]] and got["near"] == []


def test_two_taken_over_at_one_call_site_are_nothing_to_report(tmp_path):
    pack = World(tmp_path).opened()
    got = merge.arrange(pack, [changed(TAKEN, id="A"), changed(TAKEN, id="B", covers=["h02"])])
    assert got["conflicts"] == [] and got["near"] == []


def test_a_route_that_names_no_function_does_not_stop_the_merge(tmp_path):
    pack = World(tmp_path).opened()
    bogus = changed(MISSING, id="A", takeover__route={"file": "nowhere.py", "line": 1, "function": "x"})
    assert verdicts(merge.arrange(pack, [bogus])) == [["A"]]


def test_takeable_questions_come_first_however_small(tmp_path):
    pack = World(tmp_path).opened()
    points = changed(MISSING, id="P", verdict="points_missing", covers=["h03"], share=0.05)
    given = [points, changed(TAKEN, id="C"), undecided(["h04"], 0.3, "B"), changed(MISSING, id="A")]
    assert verdicts(merge.arrange(pack, given)) == [["A"], ["B"], ["C"], ["P"]]


def missing_twice(tmp_path, **second):
    """h02 and h03 both launched by the same line, answered "route missing" by different groups."""
    w = binding(tmp_path)
    said = json.loads((w.pack / "items/h02.json").read_text())
    path = w.pack / "items/h03.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"stacks": said["stacks"]}))
    path.write_text(json.dumps(json.loads(path.read_text()) | {"native_args": said["native_args"]}))
    other = changed(MISSING, id="A1", covers=["h03"], share=0.05, **second)
    return w, {
        "g1": [changed(MISSING, id="A1"), undecided(["h01"], 0.2)],
        "g2": [other, undecided(["h04"], 0.3)],
    }


def test_one_call_site_under_two_contracts_stays_two_questions(tmp_path):
    w, groups = missing_twice(tmp_path, takeover__contract="other@1.0")
    got = merge.arrange(w.opened(), flat(groups))
    assert len([q for q in got["questions"] if q["verdict"] == "route_missing"]) == 2
    assert [n["ids"] for n in got["near"]] == [["g2:A1", "g1:A1"]] or [n["ids"] for n in got["near"]] == [
        ["g1:A1", "g2:A1"]
    ]
    assert "same call site" in got["near"][0]["why"]


def test_one_contract_at_two_lines_stays_two_questions_and_is_listed(tmp_path):
    w, groups = missing_twice(tmp_path)
    entries = flat(groups)
    entries[2] = changed(entries[2], call_site__line=2)
    got = merge.arrange(w.opened(), entries)
    assert len([q for q in got["questions"] if q["verdict"] == "route_missing"]) == 2
    assert [sorted(n["ids"]) for n in got["near"]] == [["g1:A1", "g2:A1"]] and "different call lines" in got[
        "near"
    ][0]["why"]


def test_different_verdicts_at_one_place_are_not_merged_and_are_listed(tmp_path):
    w, groups = two_declined(tmp_path)
    entries = flat(groups)
    entries[2] = changed(entries[2], verdict="points_missing")
    got = merge.arrange(w.opened(), entries)
    assert sorted(q["verdict"] for q in got["questions"] if q["verdict"] != "undecided") == [
        "declined",
        "points_missing",
    ]
    assert [sorted(c["verdicts"]) for c in got["conflicts"]] == [["declined", "points_missing"]]


def test_what_was_turned_back_joins_nothing_and_offers_nothing(tmp_path):
    w, groups = two_declined(tmp_path)
    groups["g2"][0] = changed(groups["g2"][0], share=0.5)
    code, out = run(tmp_path, w, **groups)
    [question] = takeable(out)
    assert code == 0 and question["from"] == ["g1:A1"] and question["share"] == 0.3
    shown = (out / "questions.md").read_text()
    assert "differs from the sum in the evidence pack" in shown.split("## Undecided")[1]


def test_takeable_questions_are_listed_ready_first_with_their_own_totals(tmp_path):
    w = World(tmp_path)
    restack(w, "h02", [ROUTE_FRAME, MODEL_FRAME])
    pack = w.opened()
    told = {"numerics": TOLD["numerics"], "cost": "c", "risk": "r", "plugin_rule": "ok"}
    now = declined_at("R", ["h02"], 3) | {"after_wiring": "ready"} | told
    later = (
        declined_at("P", ["h04"], 6, "Model.reduce", OTHER_ROUTE) | {"after_wiring": "needs_points"} | told
    )
    later["share"] = 0.3
    shown = merge.for_people(merge.arrange(pack, [later, now]), "kernel time")
    first, rest = shown.split("### no hold: kernels", 1)
    assert (
        "### no hold: served once the interface is changed (1 questions, 10.0%)" in first and "**R**" in first
    )
    assert (
        rest.startswith(", rows or measurements to add (1 questions, 30.0%)")
        and "**P**" in rest.split("### on hold (0 questions")[0]
    )


def test_a_question_is_ready_only_if_every_entry_of_it_is(tmp_path):
    w, groups = two_declined(tmp_path)
    entries = flat(groups)
    entries[0] = entries[0] | {"after_wiring": "ready"}
    entries[2] = entries[2] | {"after_wiring": "needs_points"}
    [question] = [q for q in merge.arrange(w.opened(), entries)["questions"] if q["verdict"] == "declined"]
    assert question["after_wiring"] == "needs_points"


# the frozen package


def test_the_package_holds_every_stage_and_its_digests(tmp_path):
    w, groups = two_declined(tmp_path)
    out = run(tmp_path, w, **groups)[1]
    for name in (
        "inputs/g1.json",
        "inputs/g2.json",
        "combined.json",
        "checked.json",
        "merged.json",
        "questions.md",
    ):
        assert (out / name).is_file(), name
    assert (out / "inputs/g2.json").read_bytes() == (tmp_path / "in/g2/answers.json").read_bytes()
    listed = dict(line.split("  ", 1)[::-1] for line in (out / "SHA256SUMS").read_text().splitlines())
    files = {str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()} - {"SHA256SUMS"}
    assert set(listed) == files
    assert all(hashlib.sha256((out / f).read_bytes()).hexdigest() == listed[f] for f in files)
    made = json.loads((out / "made_from.json").read_text())
    assert set(made) >= {"pack_index", "check.py", "merge.py", "aklr_bind.py"}


def test_the_list_for_people_puts_takeable_questions_first_with_what_they_need(tmp_path):
    w, groups = two_declined(tmp_path)
    groups["g1"][1] = changed(TAKEN, id="T")
    shown = (run(tmp_path, w, **groups)[1] / "questions.md").read_text()
    first, rest = shown.split("## Already taken over", 1)
    for wanted in (
        "40.0%",
        "sgl/model.py:3",
        "Model.forward",
        "[48, 7168] bfloat16",
        "kimi_k3_moe_front_gemm@1.0",
        "aklr/plugins/sglang/route.py:4",
        "if x.shape[0] % LIMIT != 0:",
        "take it",
        "index.json",
        "g1:A1",
        "g2:A1",
    ):
        assert wanted in first, wanted
    assert "g1:T" in rest and "the route's log" in rest and ARGS[0]["name"] in first


def test_the_list_for_people_shows_what_the_checker_noted():
    one = {"id": "g1:A1", "why": "w", "call_site": {"file": "a.py", "line": 1, "function": "f"}, "args": ARGS}
    one |= {"takeover": {"contract": "c@1.0", "change": "x"}, "evidence": [], "note": "hooks outside"}
    one |= {"derived_unchecked": ["derived.n not followed"], "after_wiring": "needs_points"}
    one |= {"view_notes": ["dtype read from the line"]}
    one |= {"after_wiring_note": "no usable point"}
    question = {"id": "Q1", "share": 0.1, "verdict": "declined", "covers": ["h01"], "from": ["g1"]}
    shown = "\n".join(merge.lines_of(question | {"originals": [one]}))
    notes = ("hooks outside", "derived.n not followed", "dtype read from the line")
    for wanted in (*[f"Checker's note: {n}" for n in notes], "no usable point"):
        assert wanted in shown, wanted


def shown_for_people(tmp_path, one, two):
    """The list for people of two takeable entries at two places, with what each says beside."""
    w = World(tmp_path)
    restack(w, "h02", [ROUTE_FRAME, MODEL_FRAME])
    told = {
        "after_wiring": "ready",
        "plugin_rule": "ok",
        "numerics": TOLD["numerics"],
        "cost": "c",
        "risk": "r",
    }
    now = declined_at("R", ["h02"], 3) | told | one
    other = declined_at("P", ["h04"], 6, "Model.reduce", OTHER_ROUTE) | told
    other |= {"share": 0.3} | two
    joined = merge.arrange(w.opened(), [now, other])
    shown = merge.for_people(joined, "kernel time")
    heads = dict(re.findall(r"^### (.+?) \((\d+ questions, [\d.]+%)\)$", shown, re.M))
    return joined, shown, heads


READY = "no hold: served once the interface is changed"


@pytest.mark.parametrize(
    "two, reason",
    [
        ({"plugin_rule": "replaces_aiter"}, "replaces_aiter"),
        ({"params_do_not_bind": "give the matrix before the transpose"}, "does_not_bind"),
        ({"numeric_difference": "the floor differs"}, "numeric_difference"),
        ({"cost": ""}, "incomplete"),
        ({"dispatch": {"to": "hold", "why": "unsure"}}, "doubted"),
    ],
)
def test_a_held_question_is_listed_apart_with_why(tmp_path, two, reason):
    joined, shown, heads = shown_for_people(tmp_path, {}, two)
    assert heads[READY] == "1 questions, 10.0%" and heads["on hold"] == "1 questions, 30.0%"
    assert f"- Held because: {merge.check.HOLDS[reason]}" in shown.split("### on hold")[1]
    assert sorted(q["dispatch"]["to"] for q in joined["questions"]) == ["hold", "suggest"]


def test_a_kernel_that_is_only_missing_is_work_like_the_rest(tmp_path):
    w = World(tmp_path)
    told = {
        "numerics": TOLD["numerics"],
        "cost": "c",
        "risk": "r",
        "not_served_because": {"says": "no kernel", "file": "a.py", "line": 1},
    }
    one = changed(DECLINED, id="M", verdict="points_missing") | told
    [question] = merge.arrange(w.opened(), [one])["questions"]
    assert question["dispatch"]["to"] == "suggest" and "after_wiring" not in question
    bare = changed(DECLINED, id="M", verdict="points_missing")
    [question] = merge.arrange(w.opened(), [bare])["questions"]
    assert question["dispatch"]["holds"] == ["incomplete"]


def test_every_part_takes_the_worst_rule_of_the_place_and_its_own_binding(tmp_path):
    w, groups = two_declined(tmp_path)
    entries = flat(groups)
    entries[0] = entries[0] | {"after_wiring": "ready", "plugin_rule": "ok"}
    wrong = {"after_wiring": "needs_points", "params_do_not_bind": "x", "plugin_rule": "unclear"}
    entries[2] = entries[2] | wrong
    pack = w.opened()
    declined = [q for q in merge.arrange(pack, entries)["questions"] if q["verdict"] == "declined"]
    bound, unbound = sorted(declined, key=lambda q: not q["params_bind"])
    assert bound["plugin_rule"] == unbound["plugin_rule"] == "unclear"
    assert bound["params_bind"] and bound["after_wiring"] == "ready" and not unbound["params_bind"]
    assert (
        "does_not_bind" not in bound["dispatch"]["holds"]
    )  # a hooked route is not asked whether it only wraps


def test_a_question_is_held_when_any_entry_of_it_is():
    one, two = (
        {"to": "suggest", "holds": [], "said": None},
        {"to": "hold", "holds": ["doubted"], "said": "unsure"},
    )
    assert merge.together([one, two]) == {"to": "hold", "holds": ["doubted"], "said": ["unsure"]}
    assert merge.together([one, one])["to"] == "suggest"


def test_what_the_checker_held_the_merge_holds(tmp_path):
    """The merge gets entries the checker has settled; an author's own reservation must come through both."""
    w, groups = two_declined(tmp_path)
    told = {
        "numerics": TOLD["numerics"],
        "cost": "c",
        "risk": "r",
        "dispatch": {"to": "hold", "why": "no gain"},
    }
    groups["g1"][0] |= told
    got = {q["from"][0][:2]: q["dispatch"] for q in takeable(run(tmp_path, w, **groups)[1])}
    assert "doubted" in got["g1"]["holds"] and "doubted" in got["g2"]["holds"]
    assert got["g1"]["said"] == got["g2"]["said"] == ["no gain"]
    # the other group wrote no comparison of the formats and no cost: that stays with its own entry
    assert "incomplete" in got["g2"]["holds"] and "incomplete" not in got["g1"]["holds"]


# What keeps one entry back by itself keeps back only that entry.

KEPT = {"after_wiring": "ready", "plugin_rule": "ok"} | TOLD


UNBOUND = {"params_do_not_bind": "the key is empty"}


INCOMPLETE = {"params_incomplete": {"missing": ["weight"], "said": "the key is empty"}}


def one_place(tmp_path, one, two):
    """Two entries on one route of one call site, from two groups, with what each says beside."""
    w, _ = two_declined(tmp_path)
    first = changed(DECLINED, id="g1:A1") | KEPT | one
    second = changed(DECLINED, id="g2:A1", covers=["h02"], share=0.1) | KEPT | two
    joined = merge.arrange(w.opened(), [first, second])
    by_group = {q["from"][0][:2]: q for q in joined["questions"]}
    return joined, by_group


@pytest.mark.parametrize("two, held", [(UNBOUND, "does_not_bind"), (INCOMPLETE, "params_incomplete")])
def test_the_part_that_binds_goes_on_without_the_part_that_does_not(tmp_path, two, held):
    joined, got = one_place(tmp_path, {}, two)
    assert len(joined["questions"]) == 2 and joined["near"] == [] and joined["conflicts"] == []
    assert got["g1"]["dispatch"]["holds"] == [] and got["g1"]["params_bind"] is True
    assert got["g2"]["dispatch"]["holds"] == [held] and got["g2"]["params_bind"] is False
    assert (got["g1"]["share"], got["g1"]["covers"]) == (0.3, ["h04"])
    assert (got["g2"]["share"], got["g2"]["covers"]) == (0.1, ["h02"])
    assert got["g1"]["same_place"] == [got["g2"]["id"]] and got["g2"]["same_place"] == [got["g1"]["id"]]
    shown = merge.for_people(joined, "kernel time")
    assert f"Same takeover place as {got['g2']['id']}" in shown


@pytest.mark.parametrize("both, holds", [({}, []), (UNBOUND, ["does_not_bind"])])
def test_two_parts_that_fare_alike_stay_one_question(tmp_path, both, holds):
    joined, got = one_place(tmp_path, both, both)
    [question] = joined["questions"]
    assert (
        question["dispatch"]["holds"] == holds and question["share"] == 0.4 and "same_place" not in question
    )


def test_an_entry_with_no_params_goes_on_beside_one_that_left_a_tensor_out(tmp_path):
    """Two groups wrote one takeover: one gave no params, the other only the tensors the sample has."""
    bare = {"takeover": {k: v for k, v in DECLINED["takeover"].items() if k != "params"}}
    joined, got = one_place(tmp_path, bare, INCOMPLETE)
    assert got["g1"]["dispatch"]["holds"] == [] and got["g2"]["dispatch"]["holds"] == ["params_incomplete"]
    assert "missing: weight" in merge.for_people(joined, "kernel time")


RESERVED = {"dispatch": {"to": "hold", "why": "no gain at this site"}}


@pytest.mark.parametrize(
    "said, hold",
    [
        (RESERVED, "doubted"),
        ({"numeric_difference": "the floor differs"}, "numeric_difference"),
        ({"plugin_rule": "replaces_aiter"}, "replaces_aiter"),
    ],
)
def test_what_is_said_of_the_work_holds_every_part(tmp_path, said, hold):
    joined, got = one_place(tmp_path, said, UNBOUND)
    assert got["g1"]["dispatch"]["holds"] == [hold]
    assert got["g2"]["dispatch"]["holds"] == [h for h in merge.check.HOLDS if h in (hold, "does_not_bind")]
    whole, _ = one_place(tmp_path / "again", said, {})
    assert [q["dispatch"]["holds"] for q in whole["questions"]] == [[hold]]


def test_a_reservation_written_on_the_part_that_does_not_bind_holds_the_part_that_does(tmp_path):
    _, got = one_place(tmp_path, {}, UNBOUND | RESERVED)
    assert got["g1"]["dispatch"] == {"to": "hold", "holds": ["doubted"], "said": ["no gain at this site"]}
    assert got["g2"]["dispatch"]["holds"] == ["does_not_bind", "doubted"]
    assert got["g2"]["dispatch"]["said"] == ["no gain at this site"]


@pytest.mark.parametrize("same, elsewhere", [("false", True), (False, True), (True, False)])
def test_a_refused_comparison_holds_the_other_part_unless_it_says_the_same(tmp_path, same, elsewhere):
    w, groups = two_declined(tmp_path)
    cited_wrong = copy.deepcopy(TOLD)
    cited_wrong["numerics"]["native"]["line"] = 900
    cited_wrong["numerics"]["same"] = same
    groups["g1"][0] |= cited_wrong
    groups["g2"][0] |= copy.deepcopy(TOLD)
    got = {q["from"][0][:2]: q["dispatch"] for q in takeable(run(tmp_path, w, **groups)[1])}
    assert "incomplete" in got["g1"]["holds"] and "incomplete" not in got["g2"]["holds"]
    assert ("numeric_difference" in got["g1"]["holds"]) is elsewhere
    assert ("numeric_difference" in got["g2"]["holds"]) is elsewhere


# launches a takeover makes unnecessary

LOGITS = {"name": "logits", "shape": [48, 64], "dtype": "bfloat16"}
# what h02's launch took, in the tests where a call takes that as well
NEAR = [LOGITS | {"name": "a", "item": "h02"}, LOGITS | {"name": "b", "shape": [32, 64], "item": "h02"}]


def with_launch(tmp_path, took, **more):
    """The pack where h02's launch took tensors of these shapes."""
    w = World(tmp_path)
    path = w.pack / "items/h02.json"
    said = json.loads(path.read_text()) | more
    said["native_args"][0]["args"] = [tensor(shape) for shape in took]
    path.write_text(json.dumps(said))
    return w


def removing(tmp_path, named, other="undecided", near=NEAR):
    """h04's takeover is said to make ``named`` unnecessary; h02, launched in the same function, is another entry's. It
    also takes ``near``, of h02's launch."""
    w = with_launch(tmp_path, [a["shape"] for a in NEAR])
    first = changed(DECLINED, id="A1", args=[*ARGS, *near], takeover__removes=named)
    second = (
        undecided(["h02"], 0.1) if other == "undecided" else base(other, ["h02"], 0.1, id="U", call_site=SITE)
    )
    groups = {"g1": [first, TAKEN | {"id": "T"}], "g2": [second, undecided(["h03"], 0.05, "V")]}
    joined = run(tmp_path, w, **groups)[1]
    (question,) = takeable(joined)
    return question, question["originals"][0]


def test_a_launch_beside_the_call_counts_as_removed_and_stays_the_other_entry_s(tmp_path):
    question, _ = removing(tmp_path, ["h02"])
    assert question["removes"] == {"h02": 1.0} and question["covers"] == ["h04"] and question["share"] == 0.3


@pytest.mark.parametrize(
    "named, says",
    [
        (["h03"], "h03 does not pass Model.forward"),  # another function launches it
        (["h01"], "h01 is taken_over"),  # AKLR's own kernel stands for it already
        (["h04"], "covered by the entry itself"),
        (["h09"], "no item of the evidence pack"),
        ([{"item": "h02"}], "no item of the evidence pack"),
        ("h02", "must be a list"),
    ],
)
def test_what_the_takeover_does_not_make_unnecessary_is_not_counted(tmp_path, named, says):
    question, entry = removing(tmp_path, named, near=[])
    assert (
        "removes" not in question
        and says in entry["removes_refused"][0]
        and question["verdict"] == "declined"
    )


@pytest.mark.parametrize(
    "took, args, counted",
    [
        (([48, 7168], [4096, 7168]), ARGS, True),
        (
            ([48, 7168], [4096, 7168], [48, 4096]),
            ARGS,
            True,
        ),  # the launch's own list names its result as well
        (([48, 2048], [64, 2048], [48, 64]), [LOGITS], False),  # the takeover only reads what it made
        (([48, 2048], [64, 2048]), [LOGITS], False),
        (([48, 64], [64]), [LOGITS], False),  # a result of the shape of one of its inputs
    ],
)
def test_a_launch_is_removed_only_by_a_call_that_takes_what_it_took(tmp_path, took, args, counted):
    pack = with_launch(tmp_path, took).opened()
    pack.items["h04"]["native_args"][0]["args"] = [tensor([48, 4096]), tensor([64, 4096])]
    answer = changed(DECLINED, id="A1", args=args, takeover__removes=["h02"])
    got = merge.check.with_removed(pack, answer, {"h02": "undecided"})
    assert got["removes"] == ({"h02": 1.0} if counted else {})
    assert counted or "may only read its result" in got["removes_refused"][0]


def test_a_neighbour_whose_tensors_the_arguments_take_counts_without_being_named(tmp_path):
    pack = with_launch(tmp_path, [a["shape"] for a in NEAR]).opened()
    answer = changed(DECLINED, id="A1", args=[*ARGS, *NEAR])
    assert merge.check.with_removed(pack, answer, {"h02": "undecided"})["removes"] == {"h02": 1.0}
    one = changed(DECLINED, id="A1", args=[*ARGS, ARGS[0] | {"item": "h02"}])  # no tensor of the launch
    for left_out, verdicts in ((one, {}), (answer, {"h02": "taken_over"})):
        got = merge.check.with_removed(pack, left_out, verdicts)
        assert got["removes"] == {} and "removes_refused" not in got


@pytest.mark.parametrize(
    "took, counted",
    [
        (([48, 64], [48], [48, 7168]), False),  # two results and an input: both results are handed to h04
        (([48, 64], [48]), False),
        (([48, 64], [48], [4096, 64]), False),  # it hands two on and takes the third from elsewhere
        (([48, 64], [4096, 64]), True),  # an input that happens to have the shape of one of h04's
    ],
)
def test_the_results_of_a_launch_are_not_what_it_took(tmp_path, took, counted):
    """h04 reads what h02 made: these tensors are in the lists of both launches."""
    pack = with_launch(tmp_path, took).opened()
    pack.items["h04"]["native_args"][0]["args"] = [tensor([48, 64]), tensor([48]), tensor([64, 64])]
    args = [LOGITS, LOGITS | {"name": "scale", "shape": [48]}]
    args += [LOGITS | {"name": "weight", "shape": [4096, 64]}] if counted else []
    answer = changed(DECLINED, id="A1", args=args, takeover__removes=["h02"])
    got = merge.check.with_removed(pack, answer, {"h02": "undecided"})
    assert got["removes"] == ({"h02": 1.0} if counted else {})
    assert counted or (got["removes_open"] == {"h02": 1.0} and got["removes_refused"])


@pytest.mark.parametrize(
    "took, cites, counted",
    [
        (([48, 64],), 1, False),  # one tensor: its input or its result
        (([48, 64], [48, 64]), 1, False),  # one argument is one tensor, however many look like it
        (([48, 64], [48, 64], [48, 64], [48, 64]), 1, False),
        (([48, 64], [48, 64], [48, 64]), 2, False),
        (([48, 64], [48, 64]), 2, True),
        (([48, 64], [48, 64], [48, 64]), 3, True),
    ],
)
def test_without_being_named_a_launch_counts_only_when_every_tensor_of_it_is_taken(
    tmp_path, took, cites, counted
):
    pack = with_launch(tmp_path, took).opened()
    args = [LOGITS | {"name": f"x{n}", "item": "h02"} for n in range(cites)]
    got = merge.check.with_removed(pack, changed(DECLINED, id="A1", args=args), {"h02": "undecided"})
    assert got["removes"] == ({"h02": 1.0} if counted else {})
    assert got.get("removes_open") == (None if counted else {"h02": 1.0}) and "removes_refused" not in got
    other = [a | {"dtype": "float32"} for a in args]  # of another dtype: no tensor of the launch at all
    got = merge.check.with_removed(pack, changed(DECLINED, id="A1", args=other), {"h02": "undecided"})
    assert got["removes"] == {} and "removes_open" not in got


def test_an_argument_of_the_entry_s_own_does_not_stand_for_one_of_the_neighbour_s(tmp_path):
    pack = with_launch(tmp_path, ([48, 64], [48, 64])).opened()
    args = [LOGITS | {"item": "h02"}, LOGITS | {"name": "own"}]
    got = merge.check.with_removed(pack, changed(DECLINED, id="A1", args=args), {"h02": "undecided"})
    assert got["removes"] == {} and got["removes_open"] == {"h02": 1.0}


@pytest.mark.parametrize("weights, counted", [(1, False), (2, True)])
def test_a_launch_like_the_entry_s_own_counts_when_a_tensor_is_left_for_it(tmp_path, weights, counted):
    """One input, a weight for each of two launches of the same sizes. With one weight, there is nothing for h02's."""
    pack = with_launch(tmp_path, [a["shape"] for a in ARGS]).opened()
    args = [*ARGS, *(ARGS[1] | {"name": f"w{n}"} for n in range(1, weights))]
    answer = changed(DECLINED, id="A1", args=args, takeover__removes=["h02"])
    got = merge.check.with_removed(pack, answer, {"h02": "undecided"})
    assert got["removes"] == ({"h02": 1.0} if counted else {})
    assert counted or got["removes_open"] == {"h02": 1.0}


def test_what_is_open_is_said_beside_the_question(tmp_path):
    w = with_launch(tmp_path, ([48, 64], [48, 64]))
    groups = {
        "g1": [changed(DECLINED, id="A1", args=[*ARGS, LOGITS | {"item": "h02"}]), TAKEN | {"id": "T"}],
        "g2": [undecided(["h02"], 0.1), undecided(["h03"], 0.05, "V")],
    }
    (question,) = takeable(run(tmp_path, w, **groups)[1])
    assert question["removes_open"] == {"h02": 1.0} and "removes" not in question


@pytest.mark.parametrize(
    "stacks, parts",
    [
        ([(MODEL_FRAME, NAMESAKE)] * 2 + [(CALLER,)] * 2, ({"0", "1"}, {"0", "1"})),
        ([(MODEL_FRAME, NAMESAKE), (MODEL_FRAME,), (NAMESAKE,), (CALLER,)], ({"0", "1"}, {"0", "2"})),
        ([(MODEL_FRAME,)] * 2 + [(NAMESAKE,)] * 2, ({"0", "1"}, {"2", "3"})),
    ],
    ids=["the same", "one of them", "none"],
)
def test_the_question_names_the_stacks_it_counts(tmp_path, stacks, parts):
    """h02 is launched from two functions: one question covers what comes from the first, the other removes what comes
    from the second. Which launches both count is told by the stacks, not by how many they are."""
    pack = World(tmp_path).opened()
    pack.items["h02"]["stacks"] = [{"frames": list(frames), "launches": 1} for frames in stacks]
    pack.items["h04"]["stacks"] = [{"frames": [NAMESAKE], "launches": 1}]
    first = changed(DECLINED, id="A1", covers=["h02"], call_site=place(MODEL_FRAME))
    second = changed(DECLINED, id="A2", covers=["h04"], call_site=place(NAMESAKE)) | {"removes": {"h02": 0.5}}
    one, two = (merge.question_of(pack, [entry]) for entry in (first, second))
    assert one["reached"] == two["removes"] == {"h02": 0.5}
    assert (one["launches"]["h02"].keys(), two["launches"]["h02"].keys()) == parts
    assert set(one["launches"]["h02"].values()) == {0.25}


def test_two_parts_that_remove_different_launches_of_an_item_remove_both(tmp_path):
    pack = World(tmp_path).opened()
    pack.items["h02"]["stacks"] = [{"frames": [f], "launches": 1} for f in (MODEL_FRAME, NAMESAKE, CALLER)]
    members = [
        changed(DECLINED, id=f"A{n}", covers=[item], call_site=place(at)) | {"removes": {"h02": 1 / 3}}
        for n, (item, at) in enumerate([("h04", MODEL_FRAME), ("h03", NAMESAKE)])
    ]
    assert merge.question_of(pack, members)["removes"] == {"h02": 0.6667}


def test_what_is_right_is_kept_beside_what_is_not(tmp_path):
    question, entry = removing(tmp_path, ["h02", "h03"])
    assert question["removes"] == {"h02": 1.0} and len(entry["removes_refused"]) == 1


def test_an_item_that_another_part_of_the_question_covers_is_not_counted_again(tmp_path):
    w, groups = two_declined(tmp_path)  # h04 and h02 become one question
    said = json.loads((w.pack / "items/h02.json").read_text())
    said["native_args"][0]["args"] += [tensor(a["shape"]) for a in NEAR]
    (w.pack / "items/h02.json").write_text(json.dumps(said))
    groups["g1"][0] = changed(groups["g1"][0], args=[*ARGS, *NEAR], takeover__removes=["h02"])
    (question,) = takeable(run(tmp_path, w, **groups)[1])
    assert sorted(question["covers"]) == ["h02", "h04"] and "removes" not in question
    assert question["originals"][0]["removes"] == {"h02": 1.0}


# what a reservation is about


@pytest.mark.parametrize(
    "kind, kept",
    [
        ("gain", ["gain"]),
        ("plugin_rule", ["plugin_rule"]),
        ("unneeded", ["unneeded"]),
        ("surely", None),
        (None, None),
    ],
)
def test_the_kind_of_a_reservation_comes_through_the_checker_and_the_merge(tmp_path, kind, kept):
    w, groups = two_declined(tmp_path)
    hold = {"to": "hold", "why": "little to gain"} | ({"kind": kind} if kind else {})
    groups["g1"][0] |= TOLD | {"dispatch": hold}
    for question in takeable(run(tmp_path, w, **groups)[1]):  # the other part of the place as well
        assert "doubted" in question["dispatch"]["holds"] and question["dispatch"]["said"] == [
            "little to gain"
        ]
        assert question["dispatch"].get("kinds") == kept
