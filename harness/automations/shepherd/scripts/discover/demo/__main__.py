"""The path from a request on an issue to the reply, without a GPU and without a model: a synthetic sample with a decode and
a prefill window, written by the evidence builder's generator, and stand-in answers. Nothing is sent anywhere.

    python3 -m discover.demo --out <new directory>

out/sample is the sample, out/answers the stand-in answers written from the sample's evidence pack (demo/answers.py),
out/simulation what the run did: issue/ holds the replies, steps.md says of each step whether it ran for real or what
stood in for it (discover/simulate.py). --replay uses the answers of a directory as they are: with one removed from a
copy of out/answers, the run stops, names it, and the reply says it is not completed. With --models the agents are real
ones (ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY) and their answers are their own.
"""

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from discover import job, run, simulate
from discover.demo import answers

HERE = Path(__file__).resolve().parent
SYNTHETIC = HERE.parent / "evidence/tests/synthetic.py"
REPOSITORY = HERE.parents[5]
# What the whole path takes: the other parts of discover, and what AKLR's contracts import when a sample is packed and
# checked.
PARTS = (
    "evidence/pack.py",
    "evidence/tests/synthetic.py",
    "campaign/check/check.py",
    "campaign/rank/rank.py",
)
MODULES = ("torch", "pydantic", "yaml")


def missing():
    """What the whole path needs and is not here."""
    lacking = [f"{name} of discover" for name in PARTS if not (HERE.parent / name).is_file()]
    return lacking + [f"the Python module {name}" for name in MODULES if not importlib.util.find_spec(name)]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tree", type=Path, default=REPOSITORY, help="an AKLR checkout (default: this one)")
    given = parser.add_mutually_exclusive_group()
    given.add_argument("--models", action="store_true", help="ask real models instead of stand-in answers")
    given.add_argument("--replay", type=Path, help="answers to read, in place of writing them from the pack")
    args = parser.parse_args(argv)
    if lacking := missing():
        raise SystemExit(f"the demo cannot run here, missing: {', '.join(lacking)}. See discover/README.md.")
    out, tree = args.out.resolve(), args.tree.resolve()
    run.claim(out)
    command = [sys.executable, "-B", str(SYNTHETIC), str(out / "sample"), "--tree", str(tree), "--prefill"]
    subprocess.run(command, check=True, env=run.quiet_environment(), stdout=subprocess.DEVNULL)
    capture = out / "sample/capture"
    argv = ["--issue", str(HERE / "issue.md"), "--capture", str(capture), "--tree", str(tree)]
    argv += ["--framework-source", str(capture / "sources/sglang"), "--out", str(out / "simulation")]
    if not args.models:
        argv += ["--replay", str(args.replay.resolve() if args.replay else stand_ins(capture, tree, out))]
    return simulate.main(argv)


def stand_ins(capture, tree, out):
    """Build the sample's pack once ahead of the run and write the stand-in answers from it. The run builds its own."""
    windows = json.loads((capture / "manifest.json").read_text())["windows"]
    entry = {
        "capture": str(capture),
        "tree": {"path": str(tree)},
        "phases": sorted({w["phase"] for w in windows}),
    }
    entry |= {name: {"path": str(capture / "sources" / name)} for name in ("sglang", "aiter")}
    job.pack_sample(entry, out / "answers-from")
    answers.write(out / "answers-from", tree, out / "answers")
    return out / "answers"


if __name__ == "__main__":
    sys.exit(main())
