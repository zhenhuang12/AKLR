"""The shape profiler's trampoline between a hook and what it hooks."""

import gzip
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import route_decisions  # noqa: E402
import untool  # noqa: E402

ROUTE = "/w/aklr/plugins/sglang/api.py(40): route"
SERVE = "/w/aklr/plugins/sglang/hook.py(133): serve"
ORIGINAL = "/s/sglang/srt/layers/x.py(622): _partials"
INSIDE = "/s/sglang/srt/layers/x.py(10): helper"


def frame(name, ts, dur, n):
    return {
        "ph": "X",
        "cat": "python_function",
        "name": name,
        "pid": 1,
        "tid": 1,
        "ts": ts,
        "dur": dur,
        "args": {"Python id": n},
    }


def sandwich(real=ORIGINAL, run=True):
    """hook.serve calls the route (which hands back), then the original through a trampoline."""
    events = [
        frame(SERVE, 0, 1000, 1),
        frame(ROUTE, 10, 20, 2),
        frame("<generic_shape_profiler>(1): _partials", 40, 900, 3),
        frame("generic_shape_profiler.py(894): _call_launcher", 41, 890, 4),
        frame("<built-in function getattr>", 42, 1, 5),
        frame("generic_shape_profiler.py(236): _launcher_impl", 50, 800, 6),
        frame(
            "generic_shape_profiler.py(915): run" if run else "generic_shape_profiler.py(915): go", 60, 700, 7
        ),
        frame(real, 70, 600, 8),
        frame(INSIDE, 80, 100, 9),
        {
            "ph": "X",
            "cat": "cuda_runtime",
            "name": "hipModuleLaunchKernel",
            "pid": 1,
            "tid": 1,
            "ts": 90,
            "dur": 2,
            "args": {"correlation": 7},
        },
    ]
    return events


def names(events):
    return [e["name"] for e in events if e["cat"] == "python_function"]


def test_the_wrapped_function_sits_right_under_the_hook(tmp_path):
    path = tmp_path / "t.json.gz"
    path.write_bytes(gzip.compress(json.dumps({"traceEvents": sandwich()}).encode()))
    trace = route_decisions.Trace(path)
    serve = next(e for e in trace.events.values() if e.function == "serve")
    assert [c.function for c in serve.children] == ["route", "_partials"]
    assert [c.file for c in serve.children] == ["aklr/plugins/sglang/api.py", "sglang/srt/layers/x.py"]
    # a launch inside keeps its callers, without the profiler's
    assert [f.function for f in trace.chain(7)] == ["serve", "_partials", "helper"]


def test_only_the_profilers_own_frames_go():
    events = sandwich()
    assert names(untool.strip(events)) == [SERVE, ROUTE, ORIGINAL, INSIDE]
    assert [e for e in untool.strip(events) if e["cat"] == "cuda_runtime"]


def test_a_trampoline_inside_a_wrapped_function_goes_too():
    events = sandwich()
    events += [
        frame("<generic_shape_profiler>(1): inner", 200, 300, 20),
        frame("generic_shape_profiler.py(236): _launcher_impl", 210, 280, 21),
        frame("generic_shape_profiler.py(915): run", 220, 260, 22),
        frame("/s/sglang/srt/layers/x.py(30): inner", 230, 200, 23),
    ]
    assert names(untool.strip(events)) == [
        SERVE,
        ROUTE,
        ORIGINAL,
        INSIDE,
        "/s/sglang/srt/layers/x.py(30): inner",
    ]


def test_the_function_the_profiler_called_itself_stays():
    """No record of the launch: _call_launcher calls the function with none of the profiler's frames between."""
    events = [
        frame(SERVE, 0, 1000, 1),
        frame("<generic_shape_profiler>(1): _partials", 40, 900, 3),
        frame("generic_shape_profiler.py(894): _call_launcher", 41, 890, 4),
        frame("generic_shape_profiler.py(616): _bind_record", 42, 5, 5),
        frame("<built-in function len>", 43, 1, 6),
        frame(ORIGINAL, 70, 600, 8),
        frame(INSIDE, 80, 100, 9),
    ]
    assert names(untool.strip(events)) == [SERVE, ORIGINAL, INSIDE]


def test_another_function_under_the_profiler_is_not_taken_for_the_wrapped_one():
    events = [
        frame("<generic_shape_profiler>(1): _partials", 40, 900, 3),
        frame("generic_shape_profiler.py(894): _call_launcher", 41, 890, 4),
        frame(INSIDE, 80, 100, 9),
    ]
    with pytest.raises(untool.UnknownLayout, match="_partials"):
        untool.strip(events)


def test_a_trampoline_of_another_layout_stops():
    with pytest.raises(untool.UnknownLayout, match="_partials"):
        untool.strip(sandwich(run=False))


def test_a_trace_without_trampolines_is_untouched():
    events = [frame(SERVE, 0, 100, 1), frame(ROUTE, 10, 20, 2)]
    assert untool.strip(events) is events
