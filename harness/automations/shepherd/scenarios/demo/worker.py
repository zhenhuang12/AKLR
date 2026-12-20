# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The demo scenario's worker: fake targets that take a while and sometimes fail, to exercise the framework."""

from __future__ import annotations

import argparse
import random
import time

from shepherd.progress import ProgressReporter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", type=int, default=4)
    parser.add_argument("--seconds", type=float, default=20, help="per target")
    parser.add_argument("--fail", type=float, default=0.25, help="chance that a target fails")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prefix", default="demo", help="names this job's targets apart from other jobs'")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    reporter = ProgressReporter()
    names = [f"{args.prefix}-{i}" for i in range(args.targets)]
    reporter.stage("measure")
    for name in names:
        reporter.report(name, execution="running", stage="measure")
    for name in names:
        time.sleep(args.seconds)
        if rng.random() < args.fail:
            reporter.report(name, execution="failed", failure_reason="the demo drew a failure")
            continue
        speedup = round(rng.uniform(0.9, 1.5), 3)
        evidence = [{"kind": "url", "ref": f"demo://{name}", "note": "no real measurement"}]
        reporter.report(
            name,
            execution="succeeded",
            business="met" if speedup >= 1.1 else "not_met",
            metrics={"speedup": speedup},
            evidence=evidence,
        )
    reporter.finish()


if __name__ == "__main__":
    main()
