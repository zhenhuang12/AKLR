"""Exercise the public profile check on small synthetic traces with no serving installation."""

import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

PROGRAM = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/discover/evidence/coverage.py"


def trace(path, *, readable, missing, stacks=True):
    events = []
    for pos, duration in enumerate((readable, missing)):
        start = pos * 200000
        event = {"pid": 1, "tid": 7, "ph": "X", "ts": start, "dur": 100000}
        events.append(event | {"name": "step[DECODE bs=1]", "cat": "user_annotation"})
        if stacks:
            # This wrapper runs on fallback as well. It cannot establish an AKLR launch.
            events.append(
                event
                | {
                    "name": "aklr/core/runtime/_vllm_hook_registry.py(1): wrapper",
                    "cat": "python_function",
                    "ts": start + 1,
                    "dur": 90,
                }
            )
        if pos == 0:
            events.append(
                event
                | {
                    "name": "aten::mm",
                    "cat": "cpu_op",
                    "ts": start + 2,
                    "dur": 80,
                    "args": {"Input Dims": [[8, 32], [32, 64]], "Input type": ["float", "float"]},
                }
            )
        for cat, name, offset, length in (
            ("cuda_runtime", "hipLaunchKernel", 5, 1),
            ("kernel", "example_kernel", 15, duration),
        ):
            events.append(
                event
                | {
                    "cat": cat,
                    "name": name,
                    "ts": start + offset,
                    "dur": length,
                    "args": {"correlation": pos},
                }
            )
    with gzip.open(path, "wt") as out:
        json.dump({"traceEvents": events}, out)
    return path


@pytest.mark.parametrize(("readable", "missing", "code"), [(95000, 5000, 0), (94999, 5001, 3)])
def test_threshold_applies_before_rounding(tmp_path, readable, missing, code):
    profile = trace(tmp_path / "decode.json.gz", readable=readable, missing=missing)
    report = tmp_path / "coverage.json"
    process = subprocess.run(
        [sys.executable, "-I", str(PROGRAM), str(profile), "--json", str(report), "--ratios"],
        capture_output=True,
        text=True,
    )
    assert process.returncode == code, process.stderr
    assert "example_kernel" not in process.stdout and profile.name not in process.stdout
    (row,) = json.loads(report.read_text())["traces"]
    assert row["native_us"] == 100000
    assert row["share"] == pytest.approx(readable / 100000)


def test_coverage_needs_python_stacks(tmp_path):
    profile = trace(tmp_path / "decode.json.gz", readable=99999, missing=1, stacks=False)
    process = subprocess.run(
        [sys.executable, "-I", str(PROGRAM), str(profile)], capture_output=True, text=True
    )
    assert process.returncode == 2
    assert "no Python stacks" in process.stdout
