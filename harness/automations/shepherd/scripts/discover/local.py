"""One command from a sample to the list of what AKLR could take over in it:

    python3 -m discover.local --capture <sample directory> --framework-source <directory that holds sglang/ or vllm/> \
        --tree <AKLR tree> --out <new directory>

The model service is taken from ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY, or from MODEL_BASE_URL and MODEL_API_KEY.
With --replay <directory> recorded answers are read instead and no model is asked.

out/pack is the evidence that passed the completeness gate, out/run holds the answers, the checks and the ranked lists.
The tree is read and its Python is imported: give one you trust.
"""

import argparse
import sys
from pathlib import Path

from discover import job, run


def arguments(argv):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--capture", required=True, type=Path, help="the directory of the sample")
    parser.add_argument("--framework-source", required=True, type=Path, help="holds sglang/ or vllm/")
    parser.add_argument("--tree", required=True, type=Path, help="the AKLR tree you trust")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--aiter-source", type=Path, help="holds aiter/ (default: <capture>/sources/aiter)")
    parser.add_argument(
        "--phase", action="append", choices=("prefill", "decode"), help="only this one (default: both)"
    )
    parser.add_argument("--aiter-stack", default="stack", choices=("stack", "image"))
    parser.add_argument(
        "--regression", action="store_true", help="do not hold the sample to the admission line"
    )
    parser.add_argument("--compared", type=Path, help="the errors of both kernels, for the ranking")
    parser.add_argument("--replay", type=Path, help="recorded answers to read instead of asking a model")
    parser.add_argument("--nature", default="assisted", choices=run.NATURES)
    parser.add_argument(
        "--manual", action="append", default=[], help="one thing a person did to this run, as who: what"
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    capture, out = args.capture.resolve(), args.out.resolve()

    def steps():
        job.check_parts()
        job.check_model(args.replay)
        aiter = (args.aiter_source or capture / "sources/aiter").resolve()
        for what, path, holds in (
            ("--capture", capture, capture),
            ("--tree", args.tree, args.tree / "aklr"),
            ("--framework-source", args.framework_source, args.framework_source),
            ("--aiter-source", aiter, aiter / "aiter"),
        ):
            if not holds.is_dir():
                raise job.Failed("setup", f"{what} {path}: there is no directory {holds}")
        run.confined(capture)
        entry = {
            "id": capture.name,
            "capture": str(capture),
            "tree": {"path": str(args.tree.resolve())},
            "sglang": {"path": str(args.framework_source.resolve())},
            "aiter": {"path": str(aiter)},
            "phases": args.phase,
            "aiter_stack": args.aiter_stack,
            "kind": "regression" if args.regression else "",
            "compared": str(args.compared.resolve()) if args.compared else None,
        }
        job.pack_sample(entry, out / "pack")
        job.analyse({"sample": capture.name}, entry, out, args)
        print(f"the lists: {out / 'run'}/overview.md and {out / 'run'}/<phase>/rank/report.md", flush=True)
        return {"sample": capture.name}

    return job.concluded(out, steps)


if __name__ == "__main__":
    sys.exit(main())
