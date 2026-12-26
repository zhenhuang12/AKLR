"""A kernel launched from several framework functions: one hot spot per function, its time told by the paired launches."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import align  # noqa: E402
import by_function  # noqa: E402

ATTN, MLP, NORM = (
    ("sglang/srt/models/a.py", "Attention.forward"),
    ("sglang/srt/models/a.py", "MLP.forward"),
    (
        "sglang/srt/layers/n.py",
        "Norm.forward",
    ),
)


def stack(function, launches=1):
    return {"function": function, "launches": launches}


def of(stack_):
    return stack_["function"]


def paired(*rows):
    """measured() of rows (function or None, us)."""
    places = {by_function.place("t.json", n): f for n, (f, _) in enumerate(rows)}
    held = [["k", us, "t.json", n] if f else ["k", us, None, None] for n, (f, us) in enumerate(rows)]
    return by_function.measured({"0": held}, places)["k"]


def test_each_function_gets_its_paired_time_and_a_share_of_the_rest():
    split, untimed = by_function.parts(
        [stack(ATTN), stack(MLP)], paired((ATTN, 30.0), (MLP, 10.0), (None, 10.0)), of
    )
    assert untimed == [] and [p["suffix"] for p in split] == ["a", "b"]
    assert [p["function"] for p in split] == [ATTN, MLP]
    assert [p["fraction"][0]["us"] for p in split] == [0.75, 0.25]
    assert sum(p["fraction"][0]["us"] for p in split) == 1.0
    assert by_function.basis(split[0], 0) == {"matched": 0.8, "apportioned": 0.2}
    assert [p["fraction"][0]["launches"] for p in split] == [0.5, 0.5]


def test_one_function_is_one_hot_spot():
    assert by_function.parts([stack(ATTN), stack(ATTN)], paired((ATTN, 1.0)), of) == (None, [])


def test_a_function_no_timed_launch_was_paired_with_has_no_part_and_is_named():
    split, untimed = by_function.parts(
        [stack(ATTN), stack(MLP), stack(NORM)], paired((ATTN, 3.0), (MLP, 1.0)), of
    )
    assert [p["function"] for p in split] == [ATTN, MLP] and untimed == [NORM]
    assert by_function.parts([stack(ATTN), stack(NORM)], paired((ATTN, 3.0)), of) == (None, [NORM])


def test_with_nothing_paired_the_stacks_launches_divide_it_and_all_of_it_is_apportioned():
    for of_kernel in (None, paired((None, 4.0))):
        split, _ = by_function.parts([stack(ATTN, 1), stack(MLP, 3)], of_kernel, of)
        assert [p["function"] for p in split] == [MLP, ATTN]
        assert [p["fraction"][0]["us"] for p in split] == [0.75, 0.25]
        assert by_function.basis(split[0], 0) == {"matched": 0.0, "apportioned": 1.0}


def test_the_parts_of_a_kernel_add_up_to_it_in_time_json():
    split, _ = by_function.parts([stack(ATTN), stack(MLP)], paired((ATTN, 2.0), (MLP, 6.0)), of)
    items = {f"h01{p['suffix']}": {"split": {"fraction": {"0": p["fraction"][0]}}} for p in split}
    items["h02"] = {}
    whole = {
        "us_per_step": 80.0,
        "step_share": 0.4,
        "launches_per_step": 4.0,
        "off_critical_path": None,
        "waiting_us_per_step": 16.0,
        "one_launch_us_median": 20.0,
    }
    said = {"rank": 0, "items": {i: dict(whole) for i in items}}
    by_function.scale_times(said, items)
    parts_ = [said["items"][i] for i in ("h01a", "h01b")]
    for field in ("us_per_step", "step_share", "launches_per_step", "waiting_us_per_step"):
        assert sum(p[field] for p in parts_) == pytest.approx(whole[field])
    assert [p["one_launch_us_median"] for p in parts_] == [20.0, 20.0] and parts_[0][
        "off_critical_path"
    ] is None
    assert said["items"]["h02"] == whole


def event(cat, name, ts, dur=1.0, **args):
    return {"ph": "X", "cat": cat, "name": name, "ts": ts, "dur": dur, "pid": 1, "tid": 1, "args": args}


def test_a_replayed_kernel_is_the_captured_launch_at_its_position(tmp_path):
    capture = [
        event("cuda_runtime", "hipModuleLaunchKernel", n, correlation=10 + n, kernel=k)
        for n, k in enumerate(("gemm", "norm", "gemm"))
    ]
    timed = [event("cuda_runtime", "hipGraphLaunch", 0, correlation=7)]
    timed += [
        event("kernel", k, n, dur=n + 1.0, correlation=7, stream=3)
        for n, k in enumerate(("gemm", "norm", "gemm"))
    ]
    # a launch of its own carries its stack in the timed trace
    timed += [
        event("cuda_runtime", "hipModuleLaunchKernel", 20, correlation=8),
        event("kernel", "copy", 21, dur=5.0, correlation=8, stream=3),
    ]
    for name, events in (("capture.json", capture), ("timed.json", timed)):
        (tmp_path / name).write_text(json.dumps({"traceEvents": events}))
    rows = by_function.graph_pairs({0: tmp_path / "timed.json"}, [tmp_path / "capture.json"])[0]
    source, own = str(tmp_path / "capture.json"), str(tmp_path / "timed.json")
    assert rows == [
        ["gemm", 1.0, source, 10],
        ["norm", 2.0, source, 11],
        ["gemm", 3.0, source, 12],
        ["copy", 5.0, own, 8],
    ]
    # a capture of another sequence pairs none of the replay
    (tmp_path / "capture.json").write_text(json.dumps({"traceEvents": capture[:2]}))
    rows = by_function.graph_pairs({0: tmp_path / "timed.json"}, [tmp_path / "capture.json"])[0]
    assert [row[2] for row in rows] == [None, None, None, own]


def test_a_copy_is_paired_by_what_it_moves():
    def window(first, *sizes):
        events = [event("kernel", "copy", n, correlation=first + n, bytes=b) for n, b in enumerate(sizes)]
        found = [("DECODE", [(("copy", (), ()), 1.0, first + n) for n in range(len(sizes))])]
        return events, found

    timing, evidence = window(0, 8, 64), window(20, 512, 8, 64)
    assert align.match(timing[1], evidence[1])["pairs"] == {}  # as the gate reads them: no grid, no pair
    slow, stacked = by_function.with_sizes(*timing), by_function.with_sizes(*evidence)
    assert align.match(slow, stacked)["pairs"] == {0: 21, 1: 22}
