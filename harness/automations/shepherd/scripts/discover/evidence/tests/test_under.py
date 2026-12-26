"""under.py on a made-up trace: two functions of one name, nested, each counted call by call."""

import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import evidence_pack  # noqa: E402
import under  # noqa: E402

MODEL = """class Outer:
    def forward(self):
        self.inner.forward()

class Inner:
    def forward(self):
        op_a()
"""


def frame(path, line, function, start, end, tid=1):
    return {
        "ph": "X",
        "cat": "python_function",
        "name": f"/site/{path}({line}): {function}",
        "ts": start,
        "dur": end - start,
        "pid": 1,
        "tid": tid,
        "args": {},
    }


def launch(corr, kernel, ts, tid=1):
    return {
        "ph": "X",
        "cat": "cuda_runtime",
        "name": "hipModuleLaunchKernel",
        "ts": ts,
        "dur": 1,
        "pid": 1,
        "tid": tid,
        "args": {"correlation": corr, "kernel": kernel},
    }


MODELS = "sglang/srt/models/m.py"
# a frame at the trace's start, so that the ones under test count as entered later
START = frame("threading.py", 1, "run", 0, 100000)


def of(tmp_path, events, kernel="k1"):
    path = tmp_path / "sglang" / "srt" / "models"
    path.mkdir(parents=True, exist_ok=True)
    (path / "m.py").write_text(MODEL)
    trace = tmp_path / "t.json.gz"
    with gzip.open(trace, "wt") as f:
        json.dump({"traceEvents": events}, f)
    source = {"sglang": evidence_pack.Source("sglang", tmp_path)}
    return under.of_items([str(trace)], {"h01": kernel}, source)["h01"]


def test_nested_calls_of_one_name_are_apart(tmp_path):
    rows = of(
        tmp_path,
        [
            START,
            frame(MODELS, 2, "forward", 2000, 3000),
            frame(MODELS, 6, "forward", 2010, 2400),
            frame("aiter/ops/x.py", 1, "op_a", 2020, 2100),
            frame("aiter/ops/x.py", 5, "op_b", 2030, 2090),  # nested: not an entry of its own
            launch(1, "k1", 2050),
            launch(2, "k2", 2200),
            frame(MODELS, 6, "forward", 2500, 2900),
            frame("aiter/ops/x.py", 1, "op_a", 2520, 2700),
            launch(3, "k1", 2600),
        ],
    )
    by = {r["function"]: r for r in rows}
    assert set(by) == {"Outer.forward", "Inner.forward"}
    inner, outer = by["Inner.forward"], by["Outer.forward"]
    assert (inner["calls"], inner["def_line"], outer["calls"], outer["def_line"]) == (2, 6, 1, 2)
    assert (inner["launches"]["min"], inner["launches"]["max"]) == (1, 2)
    assert (inner["aiter_entries"]["min"], inner["aiter_entries"]["max"]) == (1, 1)
    assert inner["aiter_entries"]["functions"] == ["aiter.ops.x.op_a"]
    assert (inner["outside_aiter"]["min"], inner["outside_aiter"]["max"]) == (0, 1)
    assert inner["outside_aiter"]["kernels"] == ["k2"]
    assert (outer["launches"]["min"], outer["aiter_entries"]["min"], outer["outside_aiter"]["min"]) == (
        3,
        2,
        1,
    )
    assert "incomplete" not in inner and "incomplete" not in outer


def test_an_aiter_frame_that_launched_nothing_is_still_an_entry(tmp_path):
    rows = of(
        tmp_path,
        [
            START,
            frame(MODELS, 6, "forward", 2000, 2400),
            frame("aiter/ops/x.py", 9, "shape_of", 2010, 2020),
            frame("aiter/ops/x.py", 1, "op_a", 2030, 2100),
            launch(1, "k1", 2050),
        ],
    )
    assert rows[0]["aiter_entries"]["min"] == 2


def test_a_launch_of_another_thread_makes_the_count_incomplete(tmp_path):
    rows = of(
        tmp_path,
        [
            START,
            frame(MODELS, 6, "forward", 2000, 2400),
            launch(1, "k1", 2050),
            launch(2, "k2", 2060, tid=7),  # no Python around it
        ],
    )
    assert "another thread" in rows[0]["incomplete"]


def test_a_call_running_when_the_trace_began_is_incomplete(tmp_path):
    rows = of(
        tmp_path,
        [
            frame(MODELS, 7, "forward", 0, 2400),
            launch(1, "k1", 2050),
        ],
    )
    assert "already running" in rows[0]["incomplete"]
