USAGE = """The files of a serving environment that define named GPU kernels.

Usage: locate_kernel.py --root DIR [--root DIR ...] (--reduction reduction.json [--top 10] | --kernel NAME ...)
           [--suffix .so ...] [--output located.json]

Run it where the server's files are (inside its container). A kernel's name in a trace is the symbol of its
device code, so the files that contain that symbol are its implementation: a shared library or code object that
embeds the compiled kernel, the source that defines it, a JIT cache entry. Each kernel is searched by its
identifier (the last name of a C++ symbol, before template arguments) under every --root, in files with the
given suffixes; sources are listed before binaries. Useful roots: the Python site-packages, the framework and
kernel-library checkouts, the vendor SDK (ROCm, CUDA) and the JIT cache directories.
"""

import argparse
import json
import mmap
import re
import sys
from pathlib import Path

SOURCES = (".py", ".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp", ".hip", ".mlir", ".s", ".S")
BINARIES = (".so", ".co", ".hsaco", ".cubin", ".o", ".a", ".dat")


class Kernel:
    def __init__(self, name):
        self.name = name
        name = re.sub(r"\s*\[clone [^\]]*\]$|\.kd$", "", name)
        parts, rest = [], name[3:] if name.startswith("_ZN") else name[2:] if name.startswith("_Z") else ""
        while match := re.match(r"\d+", rest):
            parts.append(rest[match.end() : match.end() + int(match[0])])
            rest = rest[match.end() + int(match[0]) :]
        plain = parts[-1] if parts else re.split(r"[<(]", name)[0].split()[-1].split("::")[-1]
        self.identifier = plain if len(plain) >= 6 else None

    def row(self, found):
        ranked = sorted(
            found.get(self.identifier, ()), key=lambda path: (path.suffix not in SOURCES, len(str(path)))
        )
        return {"kernel": self.name, "identifier": self.identifier, "files": [str(path) for path in ranked]}


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--root", action="append", type=Path, required=True, help="a directory to search; repeat"
    )
    parser.add_argument("--reduction", type=Path, help="reduce_trace.py output; its top kernels are located")
    parser.add_argument("--top", type=int, default=10, help="kernels taken from --reduction")
    parser.add_argument("--kernel", action="append", default=[], help="a kernel name; repeat")
    parser.add_argument(
        "--suffix", action="append", help=f"file suffixes searched; default {SOURCES + BINARIES}"
    )
    parser.add_argument("--output", type=Path, help="write the result here as JSON")
    args = parser.parse_args()
    for root in args.root:
        if not root.is_dir():
            parser.error(f"root is not a directory: {root}")
    names = list(args.kernel)
    if args.reduction:
        names += [
            row["symbol"]
            for row in json.loads(args.reduction.read_text())["traces"][0]["kernels"][: args.top]
        ]
    if not names:
        parser.error("give --reduction or --kernel")
    kernels = [Kernel(name) for name in dict.fromkeys(names)]
    found = {kernel.identifier: [] for kernel in kernels if kernel.identifier}
    suffixes = tuple(args.suffix or SOURCES + BINARIES)
    scanned = 0
    for root in args.root:
        for path in root.rglob("*"):
            if (
                path.suffix not in suffixes
                or path.is_symlink()
                or not path.is_file()
                or not path.stat().st_size
            ):
                continue
            scanned += 1
            try:
                with (
                    path.open("rb") as stream,
                    mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data,
                ):
                    for identifier, files in found.items():
                        if data.find(identifier.encode()) >= 0:
                            files.append(path)
            except OSError as error:
                print(f"locate_kernel: skipped {path}: {error}", file=sys.stderr)
    rows = [kernel.row(found) for kernel in kernels]
    if args.output:
        args.output.write_text(json.dumps({"scanned_files": scanned, "kernels": rows}, indent=1) + "\n")
    print(f"scanned {scanned} files under {', '.join(map(str, args.root))}")
    for row in rows:
        note = "" if row["identifier"] else "  (name too short to search)"
        print(f"-- {row['kernel'][:100]}  [{row['identifier']}] in {len(row['files'])} file(s){note}")
        for path in row["files"][:6]:
            print(f"   {path}")
        if len(row["files"]) > 6:
            print(
                f"   ... {len(row['files']) - 6} more; for a generic identifier pass a more specific name of the "
                "symbol with --kernel"
            )


if __name__ == "__main__":
    main()
