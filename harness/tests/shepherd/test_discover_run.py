"""A discovery run over a pack: what the reviewers are told, what their answers count for, and the whole chain
from the agents' answers to the reviewed list, with stand-ins for the client, the checker and the ranking."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from discover import endpoint, review, run, sandbox

SCHEMA = {"verdicts": {"declined": ["call_site", "declines"], "undecided": ["missing"]}}

QUESTION = {
    "id": "Q1",
    "verdict": "declined",
    "after_wiring": "ready",
    "covers": ["h01"],
    "share": 0.2,
    "plugin_rule": "ok",
    "dispatch": {"to": "hold"},
    "originals": [
        {
            "id": "g1:A1",
            "why": "because of the first agent",
            "cost": "one route",
            "risk": "none",
            "dispatch": {"to": "hold", "why": "doubted"},
            "rejected_because": ["x"],
            "declines": {"file": "route.py", "line": 3, "source": "x.ndim != 2", "declines_when": True},
            "evidence": [{"file": "a.py", "at": "3", "says": "what the first agent made of it"}],
        }
    ],
}


def test_a_reviewer_is_told_the_conclusion_and_the_places_not_the_reasons():
    said = review.claim(QUESTION)
    text = json.dumps(said, ensure_ascii=False)
    for reason in ("because of", "one route", "none", "doubted", "made of it", "plugin_rule", "dispatch"):
        assert reason not in text
    assert said["claims"][0]["evidence"] == [{"file": "a.py", "at": "3"}]
    assert said["claims"][0]["declines"]["source"] == "x.ndim != 2"


def test_a_reviewer_sees_whether_a_numeric_difference_was_declared():
    declared = dict(QUESTION, originals=[dict(QUESTION["originals"][0], numeric_difference="floor 1e-12")])
    assert review.claim(declared)["claims"][0]["numeric_difference"] == "floor 1e-12"


def test_a_reviewer_is_told_what_each_side_is_said_to_compute_in():
    sides = {
        "native": {"says": "sums in fp32", "file": "native.py", "line": 3, "why": "remembered"},
        "aklr": {"says": "sums in bf16", "file": "aklr/kernel.py", "line": 9},
        "same": False,
    }
    original = dict(QUESTION["originals"][0], numerics=sides, numerics_refused=["no such line"])
    asked = dict(QUESTION, originals=[original])
    told = review.claim(asked)["claims"][0]
    assert told["numerics"] == {
        "native": {"says": "sums in fp32", "file": "native.py", "line": 3},
        "aklr": {"says": "sums in bf16", "file": "aklr/kernel.py", "line": 9},
        "same": False,
    }
    assert "numerics_refused" not in told
    # A second answer that says something else of one side is a claim nobody has checked yet.
    other = json.loads(json.dumps(asked))
    other["originals"][0]["numerics"]["aklr"]["says"] = "sums in fp32"
    assert review.same_claim(other) != review.same_claim(asked)


def test_the_checkers_list_says_which_verdicts_conclude_nothing():
    assert review.nothing_to_refute(SCHEMA) == {"undecided"}
    assert review.nothing_to_refute({}) == set()


def test_only_a_complete_entry_of_an_assigned_question_is_passed_on():
    entries = [
        {
            "id": "Q1",
            "stands": True,
            "reason": " checked ",
            "evidence": [{"file": "aklr_tree/aklr/a.py", "line": 1}],
        },
        {"id": "Q2", "stands": False, "reason": "wrong", "evidence": "a.py:1", "suggests": "new_contract"},
        {
            "id": "Q3",
            "stands": None,
            "reason": "cannot tell",
            "plugin_rule": {"rule": "ok", "lines": [{"line": 2}]},
        },
        {"id": "Q4", "stands": "true", "reason": "a string is not a yes"},
        {"id": "Q5", "stands": True, "reason": " "},
        {"id": "Q6", "stands": 1, "reason": "nor is a number"},
        {"id": "Q7", "reason": "no answer"},
        {"id": "Q9", "stands": True, "reason": "not asked"},
    ]
    said = review.read_reviews(json.dumps({"reviews": entries}).encode(), {f"Q{n}" for n in range(1, 8)})
    assert set(said) == {"Q1", "Q2", "Q3"}
    assert said["Q1"] == {
        "id": "Q1",
        "stands": True,
        "reason": "checked",
        "evidence": [{"file": "aklr/a.py", "line": 1}],
    }
    assert said["Q2"]["evidence"] == [] and said["Q2"]["suggests"] == "new_contract"
    assert said["Q3"]["plugin_rule"] == {"rule": "ok", "lines": []}
    assert review.read_reviews(b"not json", {"Q1"}) == {} and review.read_reviews(None, {"Q1"}) == {}


@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize(
    "other",
    [
        {"stands": False, "reason": "the cited line does not show it"},
        {"stands": None, "reason": "cannot tell"},
        {"stands": True, "reason": ""},
        {"stands": 1, "reason": "checked"},
        {"stands": True, "reason": "checked", "plugin_rule": {"rule": "wraps_one"}},
    ],
)
def test_two_entries_for_one_question_that_differ_decide_nothing(other, swapped):
    """In either order: the last one must not win, nor the only one that is written as it should be."""
    first = {"id": "Q1", "stands": True, "reason": "checked", "evidence": [{"file": "a.py", "line": 1}]}
    entries = [first, {"id": "Q1", "evidence": first["evidence"]} | other]
    entries = entries[::-1] if swapped else entries
    untouched = {"id": "Q2", "stands": True, "reason": "checked", "evidence": []}
    said = review.read_reviews(json.dumps({"reviews": [*entries, untouched]}), {"Q1", "Q2"})
    assert said["Q1"]["stands"] is None and "2 different entries" in said["Q1"]["reason"]
    assert set(said["Q1"]) == {"id", "stands", "reason", "evidence"} and said["Q2"] == untouched


def test_an_entry_written_twice_the_same_counts_once():
    entry = {"id": "Q1", "stands": True, "reason": "checked", "evidence": []}
    said = review.read_reviews(json.dumps({"reviews": [entry, dict(reversed(entry.items()))]}), {"Q1"})
    assert said == {"Q1": entry}


def test_a_reviewer_is_asked_to_judge_a_plugin_rule_no_program_could_read():
    assert "judge_plugin_rule" not in review.claim(QUESTION)
    assert review.claim(dict(QUESTION, dispatch={"holds": ["rule_unread"]}))["judge_plugin_rule"] is True


def test_a_reviewer_is_shown_a_reservation_and_not_what_its_author_calls_it():
    held = {"holds": ["doubted"], "said": ["little to gain, and the input is always zero"], "kinds": ["gain"]}
    told = review.claim(dict(QUESTION, dispatch=held))
    assert told["judge_reservations"] == held["said"] and "kinds" not in json.dumps(told)
    assert "judge_reservations" not in review.claim(dict(QUESTION, dispatch=held | {"holds": []}))
    entry = {"id": "Q1", "stands": True, "reason": "read", "evidence": []}
    judged = ["gain", {"kind": "unneeded", "why": "always zero", "more": 1}, None]
    read = review.read_reviews(json.dumps({"reviews": [entry | {"reservations": judged}]}).encode(), {"Q1"})
    # each keeps its place: the answer is held against the texts one by one
    assert read["Q1"]["reservations"] == [{}, {"kind": "unneeded", "why": "always zero"}, {}]


def test_only_a_refusal_with_a_place_to_check_goes_back():
    def asked(n, stands, evidence):
        said = {"stands": stands, "reason": "r", "evidence": evidence}
        return {"id": f"Q{n}", "originals": [{"id": f"g{n}:A1"}], "review": said}

    line = [{"file": "a.py", "line": 1}]
    merged = {"questions": [asked(1, False, line), asked(2, False, []), asked(3, True, line), {"id": "Q4"}]}
    assert review.challenged(merged) == {"g1": [{"id": "A1", "reason": "r", "evidence": line}]}


CLIENT = """
import json, pathlib, sys, time
prompt = sys.stdin.read()
here = pathlib.Path.cwd()
if sys.argv[1:] == ["hang"] and here.name == "g2":
    time.sleep(600)
words = prompt.split()
inputs = pathlib.Path(words[0])
if "## The questions you review" in prompt:
    asked = json.loads(prompt.split("```json\\n")[-1].split("\\n```")[0])
    said = []
    for q in asked:
        refused = q["claims"][0]["evidence"] == [{"file": "weak.py"}]
        entry = {"id": q["id"], "stands": not refused, "reason": "checked"}
        entry["evidence"] = [{"file": "weak.py", "line": 1}]
        said.append(entry)
    (here / "review.json").write_text(json.dumps({"reviews": said}))
elif "silent" not in words:
    again = (here / "previous.json").is_file()
    index = (inputs / "evidence/index.json").read_text()
    saw = {"index": index, "task": (inputs / "TASK.md").read_text(), "tree": sorted(p.name for p in inputs.iterdir())}
    file = "weak.py" if "weak" in words and not (again and "stubborn" not in words) else "strong.py"
    item = {"id": "A1", "covers": [here.name.split("_")[0]], "evidence": [{"file": file}], "saw": saw}
    if "sloppy" in words and again and "## Returned by the checker" not in prompt:
        item["bad"] = True
    (here / "answers.json").write_text(json.dumps({"items": [item]}))
print(json.dumps({"type": "result", "subtype": "success", "is_error": False}))
"""

MERGE = """
import argparse, json, pathlib
parser = argparse.ArgumentParser()
parser.add_argument("--pack")
parser.add_argument("--out")
parser.add_argument("--tree", required=True)
parser.add_argument("answers", nargs="+")
args = parser.parse_args()
# the staged copy of the tree the operator named, never one the pack names
assert pathlib.Path(args.tree).name == "aklr_tree" and (pathlib.Path(args.tree) / "aklr").is_dir()
items = []
for path in map(pathlib.Path, args.answers):
    items += [item | {"id": f"{path.parent.name}:{item['id']}"} for item in json.loads(path.read_text())["items"]]
shape = {"verdict": "declined"}
questions = [{"id": f"Q{n}", "covers": [i["id"]], "originals": [i]} | shape for n, i in enumerate(items, 1)]
pathlib.Path(args.out).mkdir(parents=True)
(pathlib.Path(args.out) / "merged.json").write_text(json.dumps({"questions": questions}))
said = {"claimed_verdict": "declined", "rejected_because": ["no such line"]}
checked = [{"id": i["id"]} | (said if i.get("bad") else {}) for i in items]
(pathlib.Path(args.out) / "checked.json").write_text(json.dumps({"items": checked}))
"""

CONFIRM = """
import argparse, json, pathlib
parser = argparse.ArgumentParser()
parser.add_argument("--pack")
parser.add_argument("--merged")
parser.add_argument("--out")
parser.add_argument("--tree", required=True)
parser.add_argument("reviews", nargs="*")
args = parser.parse_args()
merged = json.loads(pathlib.Path(args.merged).read_text())
files = [json.loads(pathlib.Path(p).read_text()) for p in args.reviews]
said = {e["id"]: e | {"by": f["by"]} for f in files for e in f["reviews"]}
for q in merged["questions"]:
    q["review"] = said.get(q["id"], {"stands": None, "reason": "none", "by": None})
pathlib.Path(args.out).write_text(json.dumps(merged))
"""

RANK = """
import argparse, pathlib
parser = argparse.ArgumentParser()
parser.add_argument("--pack")
parser.add_argument("--merged")
parser.add_argument("--out")
parser.add_argument("--about")
parser.add_argument("--tree")
args = parser.parse_args()
pathlib.Path(args.out).mkdir(parents=True)
(pathlib.Path(args.out) / "report.md").write_text(pathlib.Path(args.merged).read_text())
"""


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def make_pack(tmp_path, prompts):
    """A pack of the phases named in ``prompts``: ``{phase: {group: more words of its prompt}}``."""
    write(tmp_path / "tree/aklr/plugins/route.py", "x = 1\n")
    write(tmp_path / "sglang/sglang/srt/model.py", "y = 2\n")
    trace = write(tmp_path / "capture/decode-TP-0.trace.json", "{}")
    index = {
        "inputs": {
            "traces": [{"path": str(trace)}],
            "tree": {"path": str(tmp_path / "tree")},
            "sources": {"sglang": {"root": str(tmp_path / "sglang")}},
        }
    }
    for phase, groups in prompts.items():
        at = tmp_path / "pack" / phase
        write(at / "evidence/index.json", json.dumps(index))
        write(at / "TASK.md", "evidence in {PACK}, traces in {TRACES}")
        write(at / "check/check.py", "")
        write(at / "check/merge.py", MERGE)
        write(at / "check/confirm.py", CONFIRM)
        write(at / "check/answers.schema.json", json.dumps(SCHEMA))
        for group, words in groups.items():
            write(at / f"prompts/{group}.txt", "{IN} {OUT} " + words)
    for name, text in (("check", ""), ("merge", MERGE), ("confirm", CONFIRM)):
        write(tmp_path / f"checker/{name}.py", text)
    write(tmp_path / "checker/answers.schema.json", json.dumps(SCHEMA))
    return tmp_path / "pack"


def within(tmp_path):
    """The sample's directory and the source directories of a stand-in pack."""
    return [tmp_path / "capture"], [tmp_path / "sglang"]


def given(pack):
    """What every run is given: the pack, the AKLR tree to trust, the checker and where the pack's inputs may be."""
    tree, checker = pack.parent / "tree", pack.parent / "checker"
    capture, source = pack.parent / "capture", pack.parent / "sglang"
    held = ["--capture", str(capture), "--framework-source", str(source)]
    return ["--pack", f"{pack}", "--tree", str(tree), "--check", str(checker), *held]


@pytest.fixture
def client(monkeypatch):
    stage = sandbox.Stage()
    try:
        probe = stage.add_agent("probe")
        log = stage.root / "probe.log"
        env = sandbox.environment(stage, probe)
        if sandbox.run(stage, probe, stage.root / "none.sock", ["true"], env, "", log, 60):
            pytest.skip(f"no sandbox on this machine: {log.read_text()[-300:]}")
    finally:
        stage.remove()
    monkeypatch.setenv("MODEL_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("MODEL_API_KEY", "a-key")
    return (sys.executable, "-c", CLIENT)


def test_every_phase_goes_from_answers_to_a_reviewed_and_ranked_list(tmp_path, client):
    pack = make_pack(tmp_path, {"decode": {"g1": "", "g2": ""}, "prefill": {"g1": ""}})
    rank = write(tmp_path / "rank.py", RANK)
    out = tmp_path / "out"
    args = [*given(pack), "--out", str(out), "--rank", str(rank), "--manual", "started by hand"]
    assert run.main(args, client=client) == 0

    record = json.loads((out / "run_record.json").read_text())
    assert record["outcome"] == "done" and record["manual_actions"] == ["started by hand"]
    assert record["model_use"]["used"]["requests"] == 0
    stages = [
        f"{phase}/{name}" for phase in ("decode", "prefill") for name in ("inputs", "analysis", "check")
    ]
    assert set(stages) < set(record["stages"]) and record["stages"]["decode/review"]["stands"]["true"] == 2
    assert record["stages"]["prefill/analysis"]["agents"]["g1"]["outside"] == []
    assert set(record["inputs"]["phases"]) == {"decode", "prefill"}
    assert "a-key" not in (out / "run_record.json").read_text()

    for phase, questions in (("decode", 2), ("prefill", 1)):
        final = json.loads((out / phase / "rank/report.md").read_text())
        assert [q["review"]["stands"] for q in final["questions"]] == [True] * questions
        saw = final["questions"][0]["originals"][0]["saw"]
        # what the agents read names their own copies, never a place of this machine
        assert str(tmp_path) not in saw["index"] + saw["task"]
        assert saw["tree"] == ["TASK.md", "aklr_tree", "capture", "check", "evidence", "sglang"]


def test_an_agent_without_an_answer_is_asked_once_more_and_then_the_run_stops(tmp_path, client):
    pack = make_pack(tmp_path, {"decode": {"g1": "", "g2": "silent"}})
    out = tmp_path / "out"
    assert run.main([*given(pack), "--out", str(out)], client=client) == 1
    record = json.loads((out / "run_record.json").read_text())
    assert record["outcome"] == "stopped: no answer of g2"
    assert record["stages"]["decode/analysis"]["agents"]["g2"]["retried"]
    assert not (out / "decode/merged").exists()
    with pytest.raises(SystemExit, match="not empty"):
        run.main([*given(pack), "--out", str(out)], client=client)


@pytest.mark.parametrize(
    "words, stands, unchanged, reviewers",
    [
        ("weak", [True, True], 1, ["r1"]),  # answered again with another place: reviewed again
        ("weak stubborn", [False, True], 2, []),  # the same answer again: the refusal stays
    ],
)
def test_a_refusal_with_a_place_to_check_goes_back_to_its_group_once(
    tmp_path, client, words, stands, unchanged, reviewers
):
    pack = make_pack(tmp_path, {"decode": {"g1": words, "g2": ""}})
    out = tmp_path / "out"
    assert run.main([*given(pack), "--out", str(out)], client=client) == 0
    record = json.loads((out / "run_record.json").read_text())
    second = record["stages"]["decode/second"]
    assert second["refused"] == ["Q1"] and list(second["agents"]) == ["g1_second"]
    assert second["unchanged"] == unchanged
    assert [name.removesuffix("_second") for name in second["reviewers"]] == reviewers
    first = json.loads((out / "decode/reviewed_first.json").read_text())
    assert [q["review"]["stands"] for q in first["questions"]] == [False, True]
    final = json.loads((out / "decode/reviewed.json").read_text())
    assert [q["review"]["stands"] for q in final["questions"]] == stands
    about = json.loads((out / "decode/about.json").read_text())
    assert (
        about["nature"] == "assisted"
        and about["manual actions"] == "unrecorded"
        and about["phase"] == "decode"
    )


@pytest.mark.parametrize(
    "said, count, people",
    [
        ([], "unrecorded", "unrecorded"),
        (["--nature", "automatic"], 0, None),
        (
            ["--manual", "first: started it", "--manual", "second: took the sample"],
            2,
            "first: started it; second: took the sample",
        ),
    ],
    ids=["nobody wrote it down", "fully automatic", "written down"],
)
def test_the_record_never_says_nobody_did_anything_unless_the_run_was_automatic(
    tmp_path, client, said, count, people
):
    pack = make_pack(tmp_path, {"decode": {"g1": "", "g2": ""}})
    out = tmp_path / "out"
    assert run.main([*given(pack), "--out", str(out), *said], client=client) == 0
    about = json.loads((out / "decode/about.json").read_text())
    assert about["manual actions"] == count and about.get("what people did") == people


def test_a_second_answer_the_checker_rejects_goes_back_once_with_the_reasons(tmp_path, client):
    pack = make_pack(tmp_path, {"decode": {"g1": "weak sloppy", "g2": ""}})
    out = tmp_path / "out"
    assert run.main([*given(pack), "--out", str(out)], client=client) == 0
    second = json.loads((out / "run_record.json").read_text())["stages"]["decode/second"]
    assert second["once_more"]["rejected"] == {"g1": ["A1"]} and second["once_more"]["exit"] == 0
    assert list(second["once_more"]["agents"]) == ["g1_fix"]
    asked = (out / "decode/logs/second_fix/g1_fix.prompt.txt").read_text()
    assert (
        "no such line" in asked and "## The review" in asked
    )  # what it was asked before, and why not this answer
    final = json.loads((out / "decode/reviewed.json").read_text())
    assert [q["originals"][0].get("bad") for q in final["questions"]] == [None, None]


def concluded(name, verdict, covers, stands=None, reviewed=True, why="w"):
    out = {"id": name, "verdict": verdict, "covers": [covers], "originals": [{"why": why}]}
    return out | ({"review": {"stands": stands, "reason": "r"}} if reviewed else {})


def test_a_changed_conclusion_the_review_does_not_take_keeps_the_first_beside_it():
    first = {"questions": [concluded("Q1", "route_missing", "h1", False, why="first")]}
    first["questions"] += [concluded(f"Q{n}", "declined", f"h{n}", True) for n in (2, 3, 4)]
    new = {
        "questions": [
            concluded("Q1", "new_contract", "h1", False),  # changed and refused again
            concluded("Q2", "declined", "h2", False),  # refused, but the same conclusion
            concluded("Q3", "taken_over", "h3", True),  # changed and taken
            concluded("Q4", "undecided", "h4", reviewed=False),  # changed to one no review looks at
        ]
    }
    assert run.keep_both(first, new) == ["Q1", "Q4"]
    assert new["questions"][0]["earlier"] == [
        {"id": "Q1", "verdict": "route_missing", "covers": ["h1"], "why": "first"}
        | {"review": {"stands": False, "reason": "r"}}
    ]
    assert ["earlier" in q for q in new["questions"]] == [True, False, False, True]


def test_the_checkers_tests_are_not_among_what_the_agents_read(tmp_path):
    pack = make_pack(tmp_path, {"decode": {"g1": ""}})
    write(pack / "decode/check/test_cases.py", "ANSWER = 1\n")
    write(tmp_path / "tree" / run.PIPELINE / "campaign/check/test_cases.py", "ANSWER = 1\n")
    write(tmp_path / "tree/tests/test_route.py", "")  # a source's own tests are source
    stage = sandbox.Stage()
    try:
        run.stage_inputs(stage, run.Pack(pack / "decode"), tmp_path / "tree", *within(tmp_path))
        assert (stage.inputs / "check/check.py").is_file() and not list(stage.inputs.glob("check/test_*"))
        assert not (stage.inputs / "aklr_tree" / run.PIPELINE).exists()
        assert (stage.inputs / "aklr_tree/tests/test_route.py").is_file()
    finally:
        stage.remove()


def test_a_test_file_that_still_reaches_the_inputs_stops_the_run(tmp_path):
    pack = make_pack(tmp_path, {"decode": {"g1": ""}})
    write(pack / "decode/evidence/items/test_cases.py", "ANSWER = 1\n")
    stage = sandbox.Stage()
    try:
        with pytest.raises(run.Stopped, match="evidence/items/test_cases.py"):
            run.stage_inputs(stage, run.Pack(pack / "decode"), tmp_path / "tree", *within(tmp_path))
    finally:
        stage.remove()


def limits(requests=100, input_tokens=10**6, output_tokens=10**6, weighted_input_tokens=10**6):
    said = {"requests": requests, "input_tokens": input_tokens, "output_tokens": output_tokens}
    return said | {"weighted_input_tokens": weighted_input_tokens}


def test_the_run_stops_once_the_budget_refuses_a_request():
    budget = endpoint.Budget(limits(requests=1), {"input_tokens": 1})
    run.spent(budget, "decode/logs/review")
    assert budget.take() is None and budget.take() == "requests"
    with pytest.raises(run.Stopped, match="requests 1 / 1.*stopped at decode/logs/review, which can"):
        run.spent(budget, "decode/logs/review")


def interrupted(monkeypatch, tmp_path, pack, client, nth):
    """A run that is cut off at its ``nth`` use of confirm.py: 1 after the first review, 2 after the second."""
    real, calls = run.confirm, []

    def confirm(*arguments):
        calls.append(arguments)
        if len(calls) == nth:
            raise run.Stopped("cut off here")
        return real(*arguments)

    out = tmp_path / f"stopped{nth}"
    with monkeypatch.context() as patch:
        patch.setattr(run, "confirm", confirm)
        args = [*given(pack), "--out", str(out), "--manual", "started by hand"]
        assert run.main(args, client=client) == 1
    return out


def read(path):
    return json.loads(path.read_text())


def test_a_resumed_run_asks_only_what_had_not_finished_and_leaves_the_earlier_one(
    tmp_path, client, monkeypatch
):
    pack = make_pack(tmp_path, {"decode": {"g1": "weak", "g2": ""}})
    stopped = interrupted(monkeypatch, tmp_path, pack, client, 2)  # in the second review
    before = run.tree_digest(stopped)
    (stopped / "decode/logs/second_review/r1_second.done.json").unlink()  # that reviewer was cut off
    before = run.tree_digest(stopped)

    out = tmp_path / "resumed"
    args = [*given(pack), "--out", str(out), "--resume", str(stopped), "--manual", "resumed by hand"]
    assert run.main(args, client=client) == 0

    record = read(out / "run_record.json")
    assert record["outcome"] == "done"
    assert record["manual_actions"] == ["started by hand", "resumed by hand"]
    said = record["resumed"]
    assert said["ran"] == ["decode/logs/second_review/r1_second"]
    assert sorted(said["reused"]) == [
        "decode/logs/analysis/g1",
        "decode/logs/analysis/g2",
        "decode/logs/review/r1",
        "decode/logs/second/g1_second",
    ]
    assert said["stopped_why"] == "stopped: cut off here" and said["stopped_after"] == "decode/review"
    earlier = read(stopped / "run_record.json")
    assert record["stages"]["decode/inputs"] == earlier["stages"]["decode/inputs"] | {
        "at": record["stages"]["decode/inputs"]["at"]
    }
    assert [q["review"]["stands"] for q in read(out / "decode/reviewed.json")["questions"]] == [True, True]
    assert read(out / "decode/about.json")["manual actions"] == 2
    assert "resumed" in read(out / "decode/about.json")
    assert run.tree_digest(stopped) == before

    # what a resumed run left can be resumed in turn, and a finished one cannot
    with pytest.raises(SystemExit, match="is done"):
        run.main([*given(pack), "--out", str(tmp_path / "third"), "--resume", str(out)], client=client)


def test_a_resume_nobody_wrote_down_is_unrecorded(tmp_path, client, monkeypatch):
    pack = make_pack(tmp_path, {"decode": {"g1": "weak", "g2": ""}})
    stopped = interrupted(monkeypatch, tmp_path, pack, client, 2)
    out = tmp_path / "resumed"
    assert run.main([*given(pack), "--out", str(out), "--resume", str(stopped)], client=client) == 0
    assert read(out / "run_record.json")["manual_actions"] == ["started by hand", "unrecorded"]
    assert read(out / "decode/about.json")["manual actions"] == "unrecorded"


def test_what_the_earlier_run_spent_counts_and_a_limit_reached_stops_the_resumed_one(
    tmp_path, client, monkeypatch
):
    pack = make_pack(tmp_path, {"decode": {"g1": ""}})
    stopped = interrupted(monkeypatch, tmp_path, pack, client, 1)
    record = read(stopped / "run_record.json")
    record["model_use"]["used"] = {"requests": 7, "input_tokens": 500, "output_tokens": 9}
    record["model_use"]["used"]["weighted_input_tokens"] = 40
    (stopped / "run_record.json").write_text(json.dumps(record))
    out = tmp_path / "resumed"
    assert run.main([*given(pack), "--out", str(out), "--resume", str(stopped)], client=client) == 0
    used = read(out / "run_record.json")["model_use"]["used"]
    assert used == {"requests": 7, "input_tokens": 500, "output_tokens": 9, "weighted_input_tokens": 40}

    del record["model_use"]["used"]["weighted_input_tokens"]
    (stopped / "run_record.json").write_text(json.dumps(record))
    args = [*given(pack), "--out", str(tmp_path / "again"), "--resume", str(stopped)]
    with pytest.raises(SystemExit, match="does not say what it spent of weighted_input_tokens"):
        run.main(args, client=client)


def test_the_ledger_of_a_run_counts_where_its_record_says_less(tmp_path, client, monkeypatch):
    pack = make_pack(tmp_path, {"decode": {"g1": ""}})
    stopped = interrupted(monkeypatch, tmp_path, pack, client, 1)
    record = read(stopped / "run_record.json")
    record["model_use"]["used"] = limits(7, 500, 9, 40)
    (stopped / "run_record.json").write_text(json.dumps(record))
    # the last line was being written when that run was killed
    (stopped / run.LEDGER).write_text(json.dumps(limits(9, 400, 20, 60)) + '\n{"requests": 100')
    out = tmp_path / "resumed"
    assert run.main([*given(pack), "--out", str(out), "--resume", str(stopped)], client=client) == 0
    assert read(out / "run_record.json")["model_use"]["used"] == limits(9, 500, 20, 60)
    assert json.loads((out / run.LEDGER).read_text().splitlines()[0]) == limits(9, 500, 20, 60)


def test_a_run_killed_outright_is_resumed_from_what_it_had_finished(tmp_path, client):
    pack = make_pack(tmp_path, {"decode": {"g1": "", "g2": ""}})
    out, scripts = tmp_path / "killed", str(Path(run.__file__).resolve().parents[1])
    stand_in = (sys.executable, "-c", CLIENT, "hang")
    script = f"import sys; sys.path.insert(0, {scripts!r}); from discover import run; "
    script += f"run.main([*{given(pack)!r}, '--out', {str(out)!r}], client={stand_in!r})"
    with subprocess.Popen([sys.executable, "-B", "-c", script], stdout=subprocess.DEVNULL) as process:
        try:
            deadline = time.monotonic() + 60
            while not (out / "decode/logs/analysis/g1.done.json").is_file():
                assert time.monotonic() < deadline and process.poll() is None
                time.sleep(0.05)
        finally:
            process.kill()
    stage = Path(read(out / "run_record.json")["stages"]["decode/inputs"]["stage"])
    deadline = time.monotonic() + 60
    while stage.exists():  # the watcher ends the agent that hung and removes the stage
        assert time.monotonic() < deadline
        time.sleep(0.05)
    resumed = tmp_path / "resumed"
    args = [*given(pack), "--out", str(resumed), "--resume", str(out)]
    assert run.main(args, client=client) == 0
    said = read(resumed / "run_record.json")["resumed"]
    assert "decode/logs/analysis/g1" in said["reused"] and "decode/logs/analysis/g2" in said["ran"]


@pytest.mark.parametrize("changed", ["pack", "prompt"])
def test_a_run_is_not_resumed_on_other_inputs(tmp_path, client, monkeypatch, changed):
    pack = make_pack(tmp_path, {"decode": {"g1": ""}})
    stopped = interrupted(monkeypatch, tmp_path, pack, client, 1)
    out = tmp_path / "resumed"
    args = [*given(pack), "--out", str(out), "--resume", str(stopped)]
    if changed == "pack":
        write(pack / "decode/TASK.md", "another task")
        with pytest.raises(SystemExit, match="had other inputs"):
            run.main(args, client=client)
    else:
        prompt = stopped / "decode/logs/analysis/g1.prompt.txt"
        prompt.write_text(prompt.read_text() + "one more word")
        assert run.main(args, client=client) == 1
        outcome = read(out / "run_record.json")["outcome"]
        assert outcome == "stopped: the inputs of agent g1 differ from the run it is taken from"


def asked(name, verdict, covers, stands, **more):
    originals = [{"id": f"g1:{c}", "covers": [c], "why": f"about {c}"} for c in covers]
    said = {"stands": stands, "reason": f"said of {name}"}
    return {"id": name, "verdict": verdict, "covers": covers, "originals": originals, "review": said} | more


def test_a_change_the_second_review_turns_down_is_not_decided_and_the_verified_part_goes_on():
    first = {
        "questions": [
            asked("Q1", "route_missing", ["u01"], True, share=0.1, reached={"u01": 1.0}),
            asked("Q2", "new_contract", ["u02", "u03"], False, share=0.3),
        ]
    }
    new = {
        "questions": [
            asked(
                "Q1",
                "route_missing",
                ["u01", "u02"],
                False,
                share=0.3,
                reached={"u01": 1.0, "u02": 0.9},
                launches={"u01": {"0": 1.0}, "u02": {"0": 0.9}},
            ),
            asked("Q3", "new_contract", ["u03"], True, share=0.1),
        ]
    }
    assert run.keep_both(first, new) == ["Q1"]
    assert review.settle(first, new) == {"Q1": ["Q1-kept1"]}
    left, back, other = new["questions"]
    assert (left["id"], left["verdict"], left["covers"], left["share"]) == ("Q1", "undecided", ["u02"], 0.2)
    assert left["reached"] == {"u02": 0.9} and left["review"]["stands"] is False
    assert left["launches"] == {"u02": {"0": 0.9}}
    assert left["originals"] == [{"id": "g1:u02", "covers": ["u02"], "why": "about u02"}]
    assert [q["verdict"] for q in left["earlier"]] == ["new_contract"]
    assert back == first["questions"][0] | {"id": "Q1-kept1"} and other["id"] == "Q3"


def test_a_part_turned_down_twice_stays_held_and_the_verified_part_beside_it_goes_on():
    first = {"questions": [asked("Q1", "route_missing", ["u01"], True)]}
    first["questions"].append(asked("Q2", "route_missing", ["u02"], False))
    new = {"questions": [asked("Q1", "route_missing", ["u01", "u02"], False)]}
    assert run.keep_both(first, new) == []
    assert review.settle(first, new) == {"Q1": ["Q1-kept1"]}
    left, back = new["questions"]
    assert (left["verdict"], left["covers"], left["review"]["stands"]) == ("route_missing", ["u02"], False)
    assert (back["covers"], back["review"]["stands"]) == (["u01"], True)


def test_what_holds_no_verified_part_is_settled_only_where_its_verdict_changed():
    first = {"questions": [asked("Q4", "declined", ["u04"], False), asked("Q5", "declined", ["u05"], False)]}
    new = {
        "questions": [asked("Q4", "new_contract", ["u04"], False), asked("Q5", "declined", ["u05"], False)]
    }
    assert run.keep_both(first, new) == ["Q4"]
    assert review.settle(first, new) == {"Q4": []}
    assert [q["verdict"] for q in new["questions"]] == ["undecided", "declined"]


def test_the_agents_read_the_tree_that_is_given_not_the_one_the_pack_names(tmp_path):
    pack = make_pack(tmp_path, {"decode": {"g1": ""}})
    write(tmp_path / "trusted/aklr/plugins/route.py", "x = 'trusted'\n")
    stage = sandbox.Stage()
    try:
        run.stage_inputs(stage, run.Pack(pack / "decode"), tmp_path / "trusted", *within(tmp_path))
        assert (stage.inputs / "aklr_tree/aklr/plugins/route.py").read_text() == "x = 'trusted'\n"
    finally:
        stage.remove()


def test_the_checker_a_pack_carries_is_never_run(tmp_path, client, monkeypatch):
    pack = make_pack(tmp_path, {"decode": {"g1": ""}})
    for name in ("check", "merge", "confirm"):
        write(pack / f"decode/check/{name}.py", "raise SystemExit('the pack was run')\n")
    monkeypatch.setattr(run, "CHECKER", tmp_path / "checker")
    args = ["--pack", str(pack), "--tree", str(tmp_path / "tree"), "--out", str(tmp_path / "out")]
    args += ["--capture", str(tmp_path / "capture"), "--framework-source", str(tmp_path / "sglang")]
    assert run.main(args, client=client) == 0


def test_a_link_that_leads_out_of_the_pack_stops_the_run(tmp_path):
    pack = make_pack(tmp_path, {"decode": {"g1": ""}})
    write(tmp_path / "elsewhere/secret.txt", "not of the pack")
    (pack / "decode/evidence/items").mkdir(parents=True, exist_ok=True)
    (pack / "decode/evidence/items/h01.json").symlink_to(tmp_path / "elsewhere/secret.txt")
    with pytest.raises(SystemExit, match="leads outside it"):
        run.main([*given(pack), "--out", str(tmp_path / "out")])


def test_a_run_is_replayed_from_its_own_answers_with_no_model(tmp_path, client, monkeypatch):
    pack = make_pack(tmp_path, {"decode": {"g1": "", "g2": "weak"}})
    first, again = tmp_path / "first", tmp_path / "again"
    assert run.main([*given(pack), "--out", str(first)], client=client) == 0
    monkeypatch.delenv("MODEL_BASE_URL")
    monkeypatch.delenv("MODEL_API_KEY")
    args = [*given(pack), "--out", str(again), "--replay", str(first)]
    assert run.main(args, client=("no-such-client",)) == 0
    assert (again / "decode/reviewed.json").read_text() == (first / "decode/reviewed.json").read_text()
    record = json.loads((again / "run_record.json").read_text())
    assert record["model"] == "none: recorded answers" and record["model_use"]["used"]["requests"] == 0


@pytest.mark.parametrize("what", ["source", "trace", "link"])
def test_a_pack_cannot_have_other_files_of_the_machine_copied_to_the_agents(tmp_path, what):
    pack = make_pack(tmp_path, {"decode": {"g1": ""}})
    secret = write(tmp_path / "private/secret.txt", "not of the sample")
    index = json.loads((pack / "decode/evidence/index.json").read_text())
    if what == "source":
        index["inputs"]["sources"]["sglang"]["root"] = str(secret.parent)
    elif what == "trace":
        index["inputs"]["traces"][0]["path"] = str(secret)
    else:
        (tmp_path / "sglang/sglang/more").symlink_to(secret.parent)
    write(pack / "decode/evidence/index.json", json.dumps(index))
    stage = sandbox.Stage()
    try:
        with pytest.raises(run.Stopped, match="not below|leads outside"):
            run.stage_inputs(stage, run.Pack(pack / "decode"), tmp_path / "tree", *within(tmp_path))
        assert not [p for p in stage.inputs.rglob("secret.txt")]
    finally:
        stage.remove()


def test_a_missing_recorded_answer_stops_the_run_and_is_named(tmp_path, monkeypatch):
    pack = make_pack(tmp_path, {"decode": {"g1": ""}})
    (tmp_path / "recorded").mkdir()
    out = tmp_path / "out"
    assert run.main([*given(pack), "--out", str(out), "--replay", str(tmp_path / "recorded")]) == 1
    outcome = json.loads((out / "run_record.json").read_text())["outcome"]
    assert "no recorded answer for g1: decode/logs/analysis/g1.answer" in outcome


def test_of_the_runs_that_want_one_directory_one_gets_it(tmp_path):
    out = tmp_path / "out"
    script = "import sys; from pathlib import Path; from discover import run; run.claim(Path(sys.argv[1]))"
    env = {**os.environ, "PYTHONPATH": str(SCRIPTS)}
    command = [sys.executable, "-B", "-c", script, str(out)]
    started = [subprocess.Popen(command, env=env, stderr=subprocess.PIPE) for _ in range(8)]
    codes = [p.wait(timeout=120) for p in started]
    said = [p.stderr.read().decode() for p in started]
    assert sorted(codes) == [0] + [1] * 7, said
    assert all("is not empty" in text for code, text in zip(codes, said) if code)
    (out / "kept").write_text("of the first run")
    with pytest.raises(SystemExit, match="is not empty"):
        run.claim(out)
    assert (out / "kept").read_text() == "of the first run"
