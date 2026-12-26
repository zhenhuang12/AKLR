"""A pack's lists must come out in the same order in every process, so that the same sample has one fingerprint."""

import json
import os
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]

PROGRAM = """
import json, sys
sys.path.insert(0, sys.argv[1])
import evidence_pack

frame = lambda rel, line, name: {"package": "aklr", "rel": rel, "line": line, "function": name}
frames = [frame(f"aklr/plugins/sglang/route{i}.py", i, f"hook{i}") for i in range(12)]
frames += [frame(f"aklr/core/runtime/part{i}.py", i, f"step{i}") for i in range(12)]
print(json.dumps(evidence_pack.aklr_on([{"launches": 3, "frames": frames + frames}], [])))
"""


def built(seed):
    env = os.environ | {"PYTHONHASHSEED": str(seed), "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run(
        [sys.executable, "-c", PROGRAM, str(SOURCE)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    return json.loads(done.stdout)


def test_equal_counts_keep_stack_order_under_any_hash_seed():
    first = built(1)
    assert [r["function"] for r in first["hook_frames"]] == [f"hook{i}" for i in range(12)]
    assert [r["function"] for r in first["through_dispatcher"]["frames"]] == [f"step{i}" for i in range(12)]
    assert first["through_dispatcher"]["launches_through"] == 3
    for seed in (2, 3, 4):
        assert built(seed) == first
    # a frame on a stack twice counts its launches once
    assert {r["launches"] for r in first["hook_frames"]} == {3}
