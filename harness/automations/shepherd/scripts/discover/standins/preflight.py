"""Stands in for the dependency preflight (benchmarks/workload/preflight.py): the same request, the fields of its
document that are read, and its exit codes. It says every dependency is verified, or that the one given with --block is
not; it looks at no image and no source.

    python3 -m discover.standins.preflight <preflight_request.json> <preflight.json> [--block <name>]
"""

import argparse
import json
import subprocess
from pathlib import Path

from discover import verdicts

# one of the real check ids behind each of the four
CHECK_OF = dict(zip(verdicts.VERIFIED, ("image_digest", "recipe_stack", "capture_on", "server_params")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--block", choices=verdicts.VERIFIED)
    parser.add_argument(
        "--weights", choices=verdicts.WEIGHTS_SEEN + verdicts.WEIGHTS_UNSEEN, default="present"
    )
    args = parser.parse_args(argv)
    data = args.request.read_bytes()
    asked = json.loads(data)
    tree = Path(asked["aklr"])
    commit = subprocess.run(
        ["git", "-C", tree, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    recipe = json.loads((tree / asked["recipe"]).read_text())
    verified = {name: {"ok": name != args.block, "why": "stand-in"} for name in verdicts.VERIFIED}
    said = {
        "schema": verdicts.PREFLIGHT,
        "stand_in": True,
        "verdict": "blocked" if args.block else "pass",
        "request_file_sha256": verdicts.digest(data),
        "weights": {
            "status": args.weights,
            "repos": [{"repo": "stand-in", "role": "model", "status": args.weights, "license": "stand-in"}],
        },
        "verified": verified,
        "checks": [
            {"id": CHECK_OF[name], "ok": item["ok"], "why": "stand-in"} for name, item in verified.items()
        ],
        "inputs": {
            "image": asked["image"],
            "aklr_commit": commit.stdout.strip(),
            "recipe_json_sha256": verdicts.digest(verdicts.canonical(recipe)),
        },
    }
    args.out.write_text(json.dumps(said, indent=1))
    return 3 if args.block else 0


if __name__ == "__main__":
    raise SystemExit(main())
