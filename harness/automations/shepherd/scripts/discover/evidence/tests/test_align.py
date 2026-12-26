"""align.py on made-up windows: what counts as matched, and when the pair is refused."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import align  # noqa: E402


def window(steps, pid=7):
    """Trace events of a window: one step annotation a step, its kernels as (name, grid, dur) launched inside it."""
    events, ts, corr = [], 0, 0
    for kernels in steps:
        events.append(
            {
                "ph": "X",
                "cat": "user_annotation",
                "name": "execute_context_0(0)_generation_4(4)",
                "ts": ts,
                "dur": 900,
                "pid": pid,
                "tid": 1,
            }
        )
        for at, (name, grid, dur) in enumerate(kernels):
            corr += 1
            events.append(
                {
                    "ph": "X",
                    "cat": "cuda_runtime",
                    "name": "hipModuleLaunchKernel",
                    "ts": ts + 10 + at,
                    "dur": 1,
                    "pid": pid,
                    "tid": 1,
                    "args": {"correlation": corr},
                }
            )
            events.append(
                {
                    "ph": "X",
                    "cat": "kernel",
                    "name": name,
                    "ts": ts + 500 + at,
                    "dur": dur,
                    "pid": 0,
                    "tid": 1,
                    "args": {"correlation": corr, "grid": grid, "block": [64, 1, 1], "stream": 1},
                }
            )
        ts += 1000
    return events


STEP = [("a", [64, 1, 1], 60.0), ("b", [128, 1, 1], 30.0), ("c", [64, 1, 1], 10.0)]


def test_the_same_program_matches_whole():
    problems, facts = align.judge({0: window([STEP] * 3)}, {0: window([STEP] * 3)})
    assert not problems and facts["ranks"][0]["matched_share"] == 1.0


def test_another_grid_is_not_the_same_launch():
    other = [("a", [32, 1, 1], 60.0), *STEP[1:]]
    problems, facts = align.judge({0: window([STEP] * 3)}, {0: window([other] * 3)})
    assert facts["ranks"][0]["matched_share"] == 0.4 and facts["ranks"][0]["unmatched_share"] == {"a": 0.6}
    assert "40.0%" in problems[0][0] and "a 60.0%" in problems[0][0]


def test_order_counts():
    turned = [STEP[1], STEP[0], STEP[2]]
    _, facts = align.judge({0: window([STEP] * 3)}, {0: window([turned] * 3)})
    assert facts["ranks"][0]["matched_share"] == 0.7  # a and c in order; b is where a was


def test_a_small_kernel_missing_passes_and_a_restarted_server_does_not():
    short = [STEP[0], STEP[1]]
    steps = [[("a", [64, 1, 1], 960.0), ("c", [64, 1, 1], 40.0)]] * 3
    problems, facts = align.judge({0: window(steps)}, {0: window([[steps[0][0]]] * 3)})
    assert not problems and facts["ranks"][0]["matched_share"] == 0.96
    problems, _ = align.judge({0: window([short] * 3)}, {0: window([short] * 3, pid=9)})
    assert "not one unrestarted server" in problems[0][0]


def test_ranks_must_be_in_both():
    problems, _ = align.judge({0: window([STEP] * 3), 1: window([STEP] * 3)}, {0: window([STEP] * 3)})
    assert "different ranks" in problems[0][0]
