USAGE = """The ranking of folded CPU stack samples, the text form of a flame graph.

Usage: reduce_stacks.py STACKS [--under REGEX] [--top 25] [--output stacks.json]

STACKS holds one sampled stack per line as `frame;frame;...;leaf COUNT`, root first: what `py-spy record
--format raw`, async-profiler's collapsed output and the stackcollapse-* scripts for perf write. Prints the
frames ranked by self samples (the leaf) and by inclusive samples (anywhere in the stack, frames on every
stack left out), as shares of the samples kept. --under keeps only stacks with a frame matching REGEX and
ranks the frames below it, to read one subtree (a scheduler loop, a request handler). Line numbers are
dropped so one function is one row.
"""

import argparse
import collections
import json
import re
import sys
from pathlib import Path


class Stacks:
    def __init__(self, path, under):
        self.samples, self.total = collections.Counter(), 0
        for number, line in enumerate(path.read_text().splitlines(), 1):
            stack, _, count = line.rpartition(" ")
            if not line.strip():
                continue
            if not stack or not count.isdigit():
                sys.exit(f"{path}:{number}: expected `frame;frame;... COUNT`, got {line[:80]!r}")
            frames = [re.sub(r":\d+\)$", ")", frame.strip()) for frame in stack.split(";")]
            self.total += int(count)
            if under:
                roots = [index for index, frame in enumerate(frames) if re.search(under, frame)]
                if not roots:
                    continue
                frames = frames[roots[0] :]
            self.samples[tuple(frames)] += int(count)
        if not self.samples:
            sys.exit(f"{path}: no stack" + (f" has a frame matching {under!r}" if under else " samples"))

    def ranking(self, top):
        kept = sum(self.samples.values())
        leaf, inclusive = collections.Counter(), collections.Counter()
        for frames, count in self.samples.items():
            leaf[frames[-1]] += count
            for frame in set(frames):
                inclusive[frame] += count
        return {
            "samples": self.total,
            "kept": kept,
            "self": [
                {"frame": frame, "share": round(count / kept, 4)} for frame, count in leaf.most_common(top)
            ],
            "inclusive": [
                {"frame": frame, "share": round(count / kept, 4)}
                for frame, count in inclusive.most_common()
                if count < kept
            ][:top],
        }


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stacks", type=Path)
    parser.add_argument("--under", help="keep stacks with a frame matching this regex, cut above that frame")
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--output", type=Path, help="write the ranking here as JSON")
    args = parser.parse_args()
    if not args.stacks.is_file():
        parser.error(f"stack file not found: {args.stacks}")
    ranking = Stacks(args.stacks, args.under).ranking(args.top)
    if args.output:
        args.output.write_text(json.dumps(ranking, indent=1) + "\n")
    print(
        f"{ranking['kept']} of {ranking['samples']} samples"
        + (f" under {args.under!r}" if args.under else "")
    )
    for title in ("self", "inclusive"):
        print(f"-- {title} share, frame")
        for row in ranking[title]:
            print(f"{row['share']:7.1%}  {row['frame'][:150]}")


if __name__ == "__main__":
    main()
