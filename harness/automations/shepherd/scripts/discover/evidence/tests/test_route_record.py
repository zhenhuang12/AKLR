"""The route attribute records of a capture's processes, put together for one phase."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import route_record  # noqa: E402

START = route_record.epoch("2026-12-26T10:00:00Z")
MANIFEST = {
    "windows": [
        {"phase": "decode", "started_at": "2026-12-26T10:00:00Z", "exported_at": "2026-12-26T10:00:05Z"},
        {"phase": "prefill", "started_at": "2026-12-26T10:00:10Z", "exported_at": "2026-12-26T10:00:15Z"},
    ]
}


def group(value, seconds, warm=2, kind="served"):
    inside = sum(seconds.values())
    calls = {"window": inside, "capture": 0, "all": inside + warm}
    return {
        "caller": "sglang/srt/model.py:3 forward",
        "args": [{"name": "x", "shape": [4, 8], "dtype": "bfloat16"}],
        "calls": calls,
        "reads": [
            {
                "at": "aklr/plugins/sglang/route.py:8",
                "source": "self.fast",
                "expr": "self.fast",
                "kind": "attribute",
                "values": [{"value": value, "calls": calls}],
                "missing": None,
            }
        ],
        "returned": [
            {
                "kind": kind,
                "reason": None,
                "calls": calls,
                "window_seconds": {str(k): v for k, v in seconds.items()},
            }
        ],
    }


def capture(tmp_path, *processes):
    (tmp_path / "route_attrs").mkdir()
    (tmp_path / "manifest.json").write_text(json.dumps(MANIFEST))
    for rank, groups in enumerate(processes):
        route = {
            "kind": "route",
            "file": "aklr/plugins/sglang/route.py",
            "function": "route",
            "line": 4,
            "target": ["sglang.srt.model.forward"],
            "groups": groups,
            "truncated": {"window": 0, "capture": 0, "all": 0},
        }
        record = {"schema": route_record.SCHEMA, "rank": rank, "errors": [], "routes": [route]}
        (tmp_path / "route_attrs" / f"route_attrs.{100 + rank}.json").write_text(json.dumps(record))
    return tmp_path


def said(directory, phase):
    out = route_record.write(directory, directory, phase)
    assert json.loads((directory / "route_attributes.json").read_text()) == out
    return out


def test_ranks_that_read_the_same_share_a_group_and_ones_that_differ_do_not(tmp_path):
    directory = capture(
        tmp_path,
        [group(True, {START + 1: 3}), group(False, {START + 2: 1})],
        [group(True, {START + 1: 4})],
    )
    groups = said(directory, "decode")["routes"][0]["groups"]
    by = {g["reads"][0]["values"][0]["value"]: g for g in groups}
    assert by[True]["ranks"] == [0, 1] and by[False]["ranks"] == [0]
    assert by[True]["calls"] == {"window": 7, "capture": 0, "all": 11}
    assert by[True]["reads"][0]["values"][0]["calls"] == by[True]["calls"]
    assert by[True]["returned"] == [{"kind": "served", "reason": None, "calls": by[True]["calls"]}]


def test_window_calls_are_those_of_this_phase(tmp_path):
    directory = capture(tmp_path, [group(True, {START + 1: 3, START + 12: 5})])
    for phase, expected in (("decode", 3), ("prefill", 5)):
        (held,) = said(directory, phase)["routes"][0]["groups"]
        assert held["calls"] == {"window": expected, "capture": 0, "all": 10}


def test_a_capture_without_the_record_says_so(tmp_path):
    out = said(tmp_path, "decode")
    assert out["recorded"] is False and out["routes"] == [] and "did not run" in out["missing"]


def test_groups_past_the_limit_are_counted(tmp_path):
    directory = capture(tmp_path, [group(n, {START + 1: 1}, warm=0) for n in range(route_record.GROUPS + 3)])
    route = said(directory, "decode")["routes"][0]
    assert len(route["groups"]) == route_record.GROUPS
    assert route["truncated"] == {"window": 3, "capture": 0, "all": 3}


def test_answers_from_different_lines_are_told_apart_and_keep_what_the_helpers_gave(tmp_path):
    inner = [{"at": "aklr/plugins/sglang/blocks.py:3", "function": "falls_back", "gave": "True"}]
    one, two = group(True, {START + 1: 3}), group(True, {START + 2: 1})
    one["returned"][0] |= {"at": "aklr/plugins/sglang/route.py:9", "inner": inner}
    two["returned"][0] |= {"at": "aklr/plugins/sglang/route.py:12", "inner": []}
    (held,) = said(capture(tmp_path, [one], [two]), "decode")["routes"][0]["groups"]
    by = {answer["at"].rsplit(":", 1)[1]: answer for answer in held["returned"]}
    assert by["9"]["inner"] == inner and by["9"]["calls"]["window"] == 3
    assert by["12"]["inner"] == [] and by["12"]["calls"]["window"] == 1
