"""A graph replay takes its stack and shapes from the captured launch at its position, or from nowhere."""

import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "aklr_arg_coverage", Path(__file__).resolve().parents[1] / "coverage.py"
)
cov = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cov)


def span(cat, name, ts, dur, **args):
    return {"ph": "X", "cat": cat, "name": name, "pid": 1, "tid": 1, "ts": ts, "dur": dur, "args": args}


def capture(tmp_path, launches, file="DecodeCudaGraphRunner_bs_8_rank0.json"):
    """``launches``: [(kernel, shape or None, under AKLR)]."""
    events = []
    for i, (kernel, shape, aklr) in enumerate(launches):
        ts = 100 * i + 10
        if aklr:
            events.append(
                span(
                    "python_function", "/w/aklr/core/runtime/dispatch/_dispatcher.py(1): dispatch", ts - 5, 20
                )
            )
        else:
            events.append(span("python_function", "/s/sglang/srt/x.py(1): forward", ts - 5, 20))
        if shape:
            events.append(
                span(
                    "cpu_op",
                    "aten::mm",
                    ts - 2,
                    10,
                    **{"Input Dims": shape, "Input type": ["float"] * 2, "External id": i},
                )
            )
        events.append(
            span(
                "cuda_runtime",
                "hipModuleLaunchKernel",
                ts,
                1,
                correlation=i,
                kernel=kernel,
                grid=[1],
                block=[1],
            )
        )
    path = tmp_path / file
    path.write_text(json.dumps({"traceEvents": events}))
    return path


def timed(tmp_path, *replays):
    """Each replay: [(kernel, stream, duration)], inside one decode step each."""
    events = []
    for n, kernels in enumerate(replays):
        start = 1000 * n
        events.append(span("user_annotation", f"step[DECODE bs=8 forward_id={n}]", start, 900))
        events.append(span("cuda_runtime", "hipGraphLaunch", start + 1, 1, correlation=500 + n))
        events += [
            {
                "ph": "X",
                "cat": "kernel",
                "name": k,
                "ts": start + 10 + i,
                "dur": d,
                "args": {"correlation": 500 + n, "stream": s},
            }
            for i, (k, s, d) in enumerate(kernels)
        ]
    path = tmp_path / "decode-TP-0.trace.json"
    path.write_text(json.dumps({"traceEvents": events}))
    return path


GRAPH = [
    ("a", [[2, 3], [3, 4]], False),
    ("b", None, False),
    ("fuse", [[1], [1]], True),
    ("a", [[5, 3], [3, 4]], False),
]


def one(tmp_path, kernels, launches=GRAPH):
    graphs = [cov.captured(capture(tmp_path, launches))]
    return cov.of_trace(timed(tmp_path, kernels), graphs, all_steps=True), graphs


def test_a_replay_of_the_captured_sequence_takes_each_position(tmp_path):
    row, graphs = one(tmp_path, [("a", 0, 50.0), ("b", 0, 1.0), ("fuse", 0, 40.0), ("a", 0, 9.0)])
    assert row["graphs"]["matched"] == {"DecodeCudaGraphRunner_bs_8_rank0.json": 1}
    assert (row["through_aklr_us"], row["native_us"], row["native_readable_us"]) == (40.0, 60.0, 59.0)
    assert row["lacking_share_of_native"] == {"b": round(1 / 60, 4)} and row["has_stacks"]
    assert cov.varying_shapes(graphs[0]) == {"a": [0, 3]}


def test_the_runtimes_own_copies_are_not_launches_and_are_not_readable(tmp_path):
    row, _ = one(
        tmp_path,
        [
            ("a", 0, 50.0),
            ("__amd_rocclr_copyBuffer", 0, 2.0),
            ("b", 0, 1.0),
            ("fuse", 0, 40.0),
            ("a", 0, 7.0),
        ],
    )
    assert row["graphs"]["matched"] and row["graphs"]["runtime_copies"] == 1
    assert "__amd_rocclr_copyBuffer" in row["lacking_share_of_native"] and row["native_us"] == 60.0


@pytest.mark.parametrize(
    "kernels, why",
    [
        ([("a", 0, 1.0), ("b", 0, 1.0), ("fuse", 0, 1.0)], "no capture holds 3 launches"),
        ([("a", 0, 1.0), ("fuse", 0, 1.0), ("b", 0, 1.0), ("a", 0, 1.0)], "position 1 is fuse"),
        ([("a", 0, 1.0), ("b", 1, 1.0), ("fuse", 0, 1.0), ("a", 0, 1.0)], "2 streams"),
    ],
    ids=["another length", "another order", "two streams"],
)
def test_a_replay_that_is_not_the_captured_sequence_gets_nothing(tmp_path, kernels, why):
    row, _ = one(tmp_path, kernels)
    assert not row["graphs"]["matched"] and why in row["graphs"]["unmatched"][0]["why"]
    assert row["share"] == 0.0 and row["graphs"]["unmatched_share_of_native"] == 1.0


def test_captures_are_chosen_by_batch_size_and_lowest_rank(tmp_path):
    names = [Path(f"DecodeCudaGraphRunner_bs_{n}_rank{r}.json.gz") for n in (4, 8, 16) for r in (1, 0)]
    assert [p.name for p in cov.choose(names, {6, 8})] == ["DecodeCudaGraphRunner_bs_8_rank0.json.gz"]
