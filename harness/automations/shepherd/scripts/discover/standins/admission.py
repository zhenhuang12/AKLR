"""Stands in for admission: checks that the sample and the step times without the profiler are there, says the other
checks passed without measuring anything, and writes admission.json and step_time.json. With --fail <id> that check
does not pass.

    python3 -m discover.standins.admission <plan.json> <out> <admission.json> [--fail <id>]
"""

import argparse
import json
import shutil
from pathlib import Path

from discover import registry, verdicts

LOOKED_FOR = {"sample_present": "capture/manifest.json", "baseline_present": "baseline/step_time.json"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("admission", type=Path)
    parser.add_argument("--fail", choices=verdicts.ADMISSION)
    args = parser.parse_args(argv)
    ok = {
        name: (args.out / LOOKED_FOR[name]).is_file() if name in LOOKED_FOR else True
        for name in verdicts.ADMISSION
    }
    if args.fail:
        ok[args.fail] = False
    passed = all(ok.values())
    said = {
        "stand_in": True,
        "verdict": "pass" if passed else "fail",
        "capture_sums_sha256": registry.digest_of(args.out / "capture"),
        "checks": [{"id": name, "ok": value} for name, value in ok.items()],
    }
    args.admission.write_text(json.dumps(said, indent=1))
    if passed:
        shutil.copyfile(args.out / LOOKED_FOR["baseline_present"], args.out / "step_time.json")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
