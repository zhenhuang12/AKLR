"""Shares are of the baseline server's step where the sample holds one, told apart by phase."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import times  # noqa: E402


def beside(tmp_path, said):
    (tmp_path / "sample" / "profile").mkdir(parents=True)
    if said is not None:
        (tmp_path / "sample" / "step_time.json").write_text(json.dumps(said))
    return tmp_path / "sample" / "profile"


def trace(tmp_path):
    """Three steps 150 us apart, each with one 30 us launch."""
    events = []
    for n in range(4):
        start = 1000.0 + 150.0 * n
        common = {"ph": "X", "pid": 1, "tid": 1}
        events += [
            common
            | {
                "cat": "user_annotation",
                "name": "execute_context_0(0)_generation_8(8)",
                "ts": start,
                "dur": 100.0,
            },
            common
            | {
                "cat": "cuda_runtime",
                "name": "launch",
                "ts": start + 1,
                "dur": 1.0,
                "args": {"correlation": n},
            },
            common
            | {"cat": "kernel", "name": "gemm", "ts": start + 2, "dur": 30.0, "args": {"correlation": n}},
        ]
    path = tmp_path / "timed.json"
    path.write_text(json.dumps({"traceEvents": events}))
    return path


def test_the_record_is_looked_for_beside_the_sample_and_may_be_absent(tmp_path):
    assert times.baseline_of(beside(tmp_path, None)) is None
    assert times.baseline_step_us(None, "decode") is None


def test_an_unusable_sample_is_refused(tmp_path):
    with pytest.raises(ValueError, match="usable is false"):
        times.baseline_of(beside(tmp_path, {"usable": False, "share_denominator_ms": 100.0}))


def test_decode_is_of_the_baseline_and_prefill_of_the_window(tmp_path):
    said = times.baseline_of(beside(tmp_path, {"usable": True, "share_denominator_ms": 0.1}))
    assert times.baseline_step_us(said, "decode") == pytest.approx(100.0)
    # the decode figure is never a prefill step
    assert times.baseline_step_us(said, "prefill") is None
    assert times.baseline_step_us(said | {"prefill_denominator_ms": 0.2}, "prefill") == pytest.approx(200.0)


def test_shares_and_what_they_are_of_are_recorded(tmp_path):
    path = trace(tmp_path)
    for baseline, share, source in ((None, 0.2, "window"), (100.0, 0.3, "baseline")):
        out = times.build({0: path}, "decode", {"h01": "gemm"}, {}, None, 16, baseline=baseline)
        assert out["step_from"] == source and out["step_us_median"] == 150.0
        assert out["items"]["h01"]["step_share"] == pytest.approx(share)
        assert out.get("step_us_baseline") == (100.0 if baseline else None)
