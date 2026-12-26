"""Which graph captures a phase reads."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capture  # noqa: E402


def sample(*names):
    return SimpleNamespace(captures=[{"path": Path("/s/graph") / n, "bytes": 1} for n in names])


def test_the_smallest_size_that_holds_each_batch_of_the_lowest_rank():
    names = [
        f"{runner}_bs_{n}_rank{r}.json.gz"
        for runner in ("DecodeCudaGraphRunner", "DraftDecodeCudaGraphRunner")
        for n in (40, 48, 56)
        for r in (1, 0)
    ]
    chosen = capture.captures_for(
        sample(*names, "PiecewisePrefill_num_tokens_8192_rank0.json.gz"), "decode", {45, 56}
    )
    assert [p.name for p in chosen] == [
        "DecodeCudaGraphRunner_bs_48_rank0.json.gz",
        "DecodeCudaGraphRunner_bs_56_rank0.json.gz",
        "DraftDecodeCudaGraphRunner_bs_48_rank0.json.gz",
        "DraftDecodeCudaGraphRunner_bs_56_rank0.json.gz",
    ]


def test_a_capture_that_names_no_size_is_read():
    assert [p.name for p in capture.captures_for(sample("decode_graph.json.gz"), "decode", {1})] == [
        "decode_graph.json.gz"
    ]


def test_the_open_stack_counts_as_running_however_long_it_takes_to_write():
    def frame(name, ts, dur):
        return {"name": name, "ts": ts, "dur": dur, "pid": 1, "tid": 1}

    stack = [frame("outer", 0, 9000), frame("middle", 1500, 7500), frame("inner", 4000, 5000)]
    later = [frame("called", 4100, 10), frame("next", 4200, 10)]
    running = capture.already_on_the_stack(stack + later)
    # the first call made inside the stack is on the same path, at its definition line: taking it in changes nothing
    assert [e["name"] for e in stack + later if id(e) in running] == ["outer", "middle", "inner", "called"]


def test_captures_sized_in_tokens_are_all_read():
    names = [f"PiecewisePrefill_num_tokens_{n}_rank0.json.gz" for n in (2048, 4096, 8192)]
    assert [p.name for p in capture.captures_for(sample(*names), "prefill", {48})] == names
