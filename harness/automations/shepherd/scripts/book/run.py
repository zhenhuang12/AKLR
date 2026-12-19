"""Verify the weekly book claims on the GPUs of the job's container.

    python3 -I harness/automations/shepherd/scripts/book/run.py --claims DIR --out DIR [--gpus 0-7]

Run from the trusted checkout: stack.json there pins AITER. The environment gives BOOK_HEAD, BOOK_PR, BOOK_ROUND and
GitHub's GITHUB_REPOSITORY, GITHUB_RUN_ID and GITHUB_SERVER_URL. book.sh fetches the book head and runs its claims as
UID 65534 with the GPUs' groups, no privileges and an empty environment; the claims go to it as a tar on its standard
input and its results.json and logs come back as a tar on its standard output. --out is created only when the worker
returned results.json, and then holds those files and the claims' manifest.json and corrections.tsv. The exit code is
the worker's, so a run stopped at its time limit still leaves the results it wrote.
"""

import argparse
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from github.run_on_safe import build_run_url

WORKER_MINUTES = 150


def collect(data, output):
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if not member.isfile() or not re.fullmatch(r"results\.json|[\w.-]+\.log", name):
                continue
            with archive.extractfile(member) as source:
                (output / name).write_bytes(source.read())


def isolate(arguments):
    """book.sh as UID 65534 with the GPUs' groups, no privileges, an empty environment and a time limit."""
    script = Path(__file__).with_name("book.sh").read_text()
    command = (
        "groups=$(stat -c %g /dev/kfd /dev/dri/renderD* | sort -u | grep -vx 0 | paste -sd,); "
        'cd /tmp && exec setpriv --reuid=65534 --regid=65534 --groups="65534${groups:+,$groups}" '
        '--bounding-set=-all --no-new-privs env -i PATH="$PATH" LD_LIBRARY_PATH="$LD_LIBRARY_PATH" '
        f"timeout -k 1m {WORKER_MINUTES}m bash -c " + shlex.join([script, "book", *arguments])
    )
    return ["bash", "-c", command]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--claims", required=True, type=Path, help="the artifact book-verify, downloaded")
    parser.add_argument("--out", required=True, type=Path, help="the folder to upload as book-verify-results")
    parser.add_argument(
        "--gpus", default="0-7", help="the devices book_verify.py pairs, as its --gpus takes them"
    )
    args = parser.parse_args(argv)
    env = os.environ
    head = env["BOOK_HEAD"]
    aiter = json.loads(Path("stack.json").read_text())["aiter"]
    if not all(re.fullmatch("[0-9a-f]{40}", sha) for sha in (head, aiter)):
        raise ValueError("Book and AITER revisions must be full SHAs")
    claims = args.claims
    if claims.is_symlink():
        raise ValueError("Links in book claims are not supported")
    bundle = io.BytesIO()
    with tarfile.open(fileobj=bundle, mode="w:gz", dereference=False) as archive:
        for path in claims.rglob("*"):
            if path.is_symlink():
                raise ValueError("Links in book claims are not supported")
            if path.is_file():
                archive.add(path, arcname=path.relative_to(claims), recursive=False)
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder) / "report.tgz"
        with report.open("wb") as stdout:
            worker = subprocess.run(
                isolate([env["GITHUB_REPOSITORY"], head, aiter, args.gpus]),
                input=bundle.getvalue(),
                stdout=stdout,
                check=False,
            )
        if not report.stat().st_size:
            print(f"::error::The book worker exited {worker.returncode} without results", file=sys.stderr)
            return worker.returncode or 1
        args.out.mkdir(parents=True)
        collect(report.read_bytes(), args.out)
    result = args.out / "results.json"
    data = json.loads(result.read_text())
    data.update(
        pr=int(env["BOOK_PR"]),
        round=int(env["BOOK_ROUND"]),
        run_url=build_run_url(env, env["GITHUB_RUN_ID"]),
    )
    result.write_text(json.dumps(data))
    for name in ("manifest.json", "corrections.tsv"):
        if (claims / name).is_file():
            (args.out / name).write_bytes((claims / name).read_bytes())
    return worker.returncode


if __name__ == "__main__":
    sys.exit(main())
