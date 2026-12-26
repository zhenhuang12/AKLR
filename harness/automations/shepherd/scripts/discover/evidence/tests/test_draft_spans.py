"""SGLang's EAGLE draft replays its graph outside any step: its spans say the sample drafted."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capture  # noqa: E402
import check  # noqa: E402

VERIFY = ("user_annotation", "step[VERIFY bs=48]")


def facts(tmp_path, *spans):
    events = [
        {"ph": "X", "cat": cat, "name": name, "ts": 100.0 * i, "dur": 10.0, "pid": 1, "tid": 1, "args": {}}
        for i, (cat, name) in enumerate(spans)
    ]
    path = tmp_path / "decode-TP-0.trace.json"
    path.write_text(json.dumps({"distributedInfo": {"rank": 0, "world_size": 1}, "traceEvents": events}))
    return capture.facts_of(path)


def refused(tmp_path, command, *spans):
    recipe = {"framework": "sglang", "command": command, "isl": 8192, "concurrency": [48]}
    found = []
    report = SimpleNamespace(facts={}, add=lambda kind, what, _: found.append(what))
    f = facts(tmp_path, VERIFY, *spans)
    check.check_recipe(report, "decode", {0: ("p", f)}, SimpleNamespace(requests_in_flight=48), recipe)
    return [what for what in found if "speculative" in what]


SPECULATIVE = ["sglang", "--speculative-algorithm", "EAGLE", "--disable-cuda-graph"]
PLAIN = ["sglang", "--disable-cuda-graph"]


@pytest.mark.parametrize("name", ["draft", "draft_extend"])
def test_a_draft_span_outside_any_step_is_drafting(tmp_path, name):
    assert refused(tmp_path, SPECULATIVE, ("user_annotation", name)) == []
    (said,) = refused(tmp_path, PLAIN, ("user_annotation", name))
    assert "no speculative decoding and the steps draft" in said


@pytest.mark.parametrize(
    "span",
    [
        ("user_annotation", "verify"),
        ("user_annotation", "draft_sampling"),
        ("python_function", "draft"),
        ("gpu_user_annotation", "draft"),
    ],
    ids=["another stage", "another name", "a function so named", "the device's copy"],
)
def test_nothing_else_is_drafting(tmp_path, span):
    (said,) = refused(tmp_path, SPECULATIVE, span)
    assert "the recipe has speculative decoding and the steps have none" in said
    assert refused(tmp_path, PLAIN, span) == []


def test_a_draft_step_is_still_drafting(tmp_path):
    assert refused(tmp_path, SPECULATIVE, ("user_annotation", "step[DRAFT bs=48]")) == []
