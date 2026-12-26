"""Stands in for sampling on a machine: writes the evidence builder's synthetic sample to <out>/capture and stand-in
step times of a server without the profiler to <out>/baseline.

    python3 -m discover.standins.capture <plan.json> <out> --tree <AKLR checkout>
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

SYNTHETIC = Path(__file__).resolve().parents[1] / "evidence/tests/synthetic.py"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tree", required=True, type=Path)
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_text())
    made = args.out / "synthetic"
    command = [sys.executable, "-B", str(SYNTHETIC), str(made), "--tree", str(args.tree), "--prefill"]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    manifest = json.loads((made / "capture/manifest.json").read_text())
    taken = (manifest["workload"], manifest["requests_in_flight"])
    if taken != (plan["workload"], plan["concurrency"]):
        raise SystemExit(f"the synthetic sample stands in for {taken[0]} at concurrency {taken[1]} only")
    (made / "capture").rename(args.out / "capture")
    (args.out / "baseline").mkdir()
    shutil.move(made / "step_time.json", args.out / "baseline/step_time.json")
    shutil.rmtree(made)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
