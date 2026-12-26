"""An independent review settles only what it shows."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/discover/campaign/check")
)

import confirm  # noqa: E402
from discover_check_world import (  # noqa: E402
    AROUND,
    DECLINED,
    MODEL_FRAME,
    SERVE,
    SITE,
    World,
    changed,
    frame,
    ran,
    restack,
)

CITED = {"file": "sgl/model.py", "line": 3, "says": "the call"}


AITER = frame("aiter/ops.py", 1, "mm", "aiter")


def question(*holds, **more):
    out = {"id": "Q1", "verdict": "declined", "covers": ["h04"], "share": 0.3, "originals": [DECLINED]}
    return out | {"dispatch": {"to": "hold" if holds else "suggest", "holds": list(holds), "said": []}} | more


def said(**more):
    return {"id": "Q1", "stands": True, "reason": "read it", "evidence": [CITED]} | more


def of(tmp_path, asked, *reviews, world=None):
    pack = (world or World(tmp_path)).opened()
    files = [{"by": f"r{n}", "reviews": [r]} for n, r in enumerate(reviews)]
    return confirm.join(pack, {"questions": [asked]}, files)["questions"][0]


def test_a_shown_review_confirms(tmp_path):
    got = of(tmp_path, question(), said())
    assert (
        got["review"]["stands"] is True and got["review"]["by"] == "r0" and got["dispatch"]["to"] == "suggest"
    )


@pytest.mark.parametrize(
    "review",
    [
        said(reason=" "),
        said(evidence=[]),
        said(evidence=[CITED | {"line": 400}]),
        said(evidence=[CITED | {"file": "sgl/no.py"}]),
        said(evidence="model.py"),
        said(stands=None),
        said(stands="yes"),
    ],
)
def test_a_review_that_shows_nothing_confirms_nothing(tmp_path, review):
    assert of(tmp_path, question(), review)["review"]["stands"] is None


def test_one_line_that_is_there_carries_a_review_and_the_rest_is_noted(tmp_path):
    more = [CITED, {"file": "index.json", "says": "its share"}, CITED | {"line": 400}]
    review = of(tmp_path, question(), said(evidence=more))["review"]
    assert review["stands"] is True and len(review["evidence_unread"]) == 2


def test_no_review_and_two_that_differ_confirm_nothing(tmp_path):
    assert of(tmp_path / "none", question())["review"]["stands"] is None
    assert of(tmp_path / "two", question(), said(), said(stands=False))["review"]["stands"] is None
    assert of(tmp_path / "same", question(), said(), said())["review"]["stands"] is True


def test_a_review_against_the_question_stays_against_it(tmp_path):
    got = of(tmp_path, question(), said(stands=False, suggests="points_missing"))
    assert got["review"]["stands"] is False and got["verdict"] == "declined"


NONE = {"rule": "ok", "kind": "no_aiter_call", "why": "it multiplies by torch", "lines": [CITED]}


MORE = {"rule": "ok", "kind": "more_than_one", "why": "two steps", "lines": [CITED, CITED | {"line": 2}]}


@pytest.mark.parametrize(
    "rule, left",
    [
        (NONE, []),
        (MORE | {"lines": [CITED]}, ["rule_unread"]),
        (MORE, ["rule_unread"]),  # line 2 is the def: naming two lines does not make two calls
        (MORE | {"lines": [CITED, CITED | {"line": 6}]}, ["rule_unread"]),  # line 6 is another function
        (NONE | {"lines": [CITED | {"line": 6}]}, ["rule_unread"]),
        (NONE | {"lines": []}, ["rule_unread"]),
        (NONE | {"kind": "surely"}, ["rule_unread"]),
        (NONE | {"why": ""}, ["rule_unread"]),
        ({"rule": "wraps_one", "why": "one call"}, ["replaces_aiter"]),
        ("ok", ["rule_unread"]),
    ],
)
def test_a_rule_no_program_could_read_is_settled_by_lines_of_that_function(tmp_path, rule, left):
    got = of(tmp_path, question("rule_unread"), said(plugin_rule=rule))
    assert got["dispatch"]["holds"] == left and got["dispatch"]["to"] == ("hold" if left else "suggest")


def test_a_function_with_aiter_under_it_on_the_stack_does_call_aiter(tmp_path):
    w = World(tmp_path)
    restack(w, "h04", [AITER, MODEL_FRAME, SERVE, AROUND])
    got = of(tmp_path, question("rule_unread"), said(plugin_rule=NONE), world=w)
    assert got["dispatch"]["holds"] == ["rule_unread"] and "an AITER frame" in got["review"]["rule_refused"]


@pytest.mark.parametrize(
    "hold", ["replaces_aiter", "numeric_difference", "does_not_bind", "incomplete", "doubted"]
)
def test_no_other_hold_is_lifted(tmp_path, hold):
    got = of(tmp_path, question(hold, "rule_unread"), said(plugin_rule=NONE))
    assert got["dispatch"] == {"to": "hold", "holds": [hold], "said": []}


def test_a_review_of_no_question_stops_it(tmp_path):
    with pytest.raises(SystemExit, match="Q9"):
        of(tmp_path, question(), said(id="Q9"))


def test_other_verdicts_need_no_review_and_keep_one(tmp_path):
    new = question(verdict="new_contract") | {"originals": [changed(DECLINED, call_site=SITE)]}
    assert "review" not in of(tmp_path / "a", new)
    assert of(tmp_path / "b", new, said(stands=False))["review"]["stands"] is False


def test_the_result_is_written_once(tmp_path):
    w = World(tmp_path)
    (tmp_path / "m.json").write_text(json.dumps({"questions": [question()]}))
    (tmp_path / "r.json").write_text(json.dumps({"by": "r", "reviews": [said()]}))
    args = [
        "--pack",
        str(w.pack),
        "--tree",
        str(w.tree),
        "--merged",
        str(tmp_path / "m.json"),
        "--out",
        str(tmp_path / "o.json"),
    ]
    assert confirm.main([*args, str(tmp_path / "r.json")]) == 0
    with pytest.raises(SystemExit, match="written once"):
        confirm.main(args)


STEPS = """class Model:
    def forward(self, x, weight):
        return self.last(self.first(x,
                                    weight))

    def reduce(self, x):
        return all_reduce(x)


class Outer:
    def forward(self, x):
        return Model().forward(x, x)
"""


def stepped(tmp_path, body, under=None):
    w = World(
        tmp_path,
        model=STEPS.replace(
            "return self.last(self.first(x,\n                                    weight))", body
        ),
    )
    if under:
        path = w.pack / "items/h04.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"under": [under]}))
    return w


@pytest.mark.parametrize(
    "body, under, left",
    [
        ("y = self.first(x)\n        return self.last(y)", None, []),
        (
            "y = self.last(x)\n        return self.last(y)",
            None,
            ["rule_unread"],
        ),  # the same call twice shows no other
        ("y = self.first(x)\n        return y", None, ["rule_unread"]),
        (
            "y = self.first(x)\n        return self.last(y)",
            ran((1, 1), (0, 0)),
            ["rule_unread"],
        ),  # counted: one call
        ("y = self.first(x)\n        return self.last(y)", ran((2, 2), (0, 0)), []),
    ],
)
def test_two_steps_are_two_calls_and_the_count_outweighs_them(tmp_path, body, under, left):
    two = MORE | {"lines": [CITED, CITED | {"line": 4}]}
    got = of(tmp_path, question("rule_unread"), said(plugin_rule=two), world=stepped(tmp_path, body, under))
    assert got["dispatch"]["holds"] == left, got["review"].get("rule_refused")


def test_an_operator_of_aiter_without_a_frame_is_a_call_of_aiter(tmp_path):
    w = World(tmp_path)
    path = w.pack / "items/h04.json"
    held = json.loads(path.read_text())
    path.write_text(json.dumps(held | {"native_args": [held["native_args"][0] | {"op": "aiter::mhc_post"}]}))
    got = of(tmp_path, question("rule_unread"), said(plugin_rule=NONE), world=w)
    assert got["dispatch"]["holds"] == ["rule_unread"] and "aiter::mhc_post" in got["review"]["rule_refused"]
