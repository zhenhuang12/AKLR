"""Run the weekly book claims on this GPU node as UID 65534, and write book-verify-results.

book-gpu-verify's GPU job runs this in its job container on the runner aklr-gpu-mi355x. The claims are code an agent
wrote: book_gpu.sh runs them without the job's privileges or environment, and only results.json and the logs are
taken from what it hands back.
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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from github.api import build_run_url

SHA = re.compile("[0-9a-f]{40}")


def pack(claims):
    if claims.is_symlink():
        raise ValueError("Links in book claims are not supported")
    bundle = io.BytesIO()
    with tarfile.open(fileobj=bundle, mode="w:gz", dereference=False) as archive:
        for path in sorted(claims.rglob("*")):
            if path.is_symlink():
                raise ValueError("Links in book claims are not supported")
            if path.is_file():
                archive.add(path, arcname=path.relative_to(claims), recursive=False)
    return bundle.getvalue()


def collect(data, output):
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if not member.isfile() or not re.fullmatch(r"results\.json|[\w.-]+\.log", name):
                continue
            with archive.extractfile(member) as source:
                (output / name).write_bytes(source.read())


def worker_command(repository, head, aiter):
    script = Path(__file__).with_name("book_gpu.sh").read_text()
    return [
        "bash",
        "-c",
        "groups=$(stat -c %g /dev/kfd /dev/dri/renderD* | sort -u | grep -vx 0 | paste -sd,); "
        'cd /tmp && exec setpriv --reuid=65534 --regid=65534 --groups="65534${groups:+,$groups}" '
        '--bounding-set=-all --no-new-privs env -i PATH="$PATH" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" '
        "timeout -k 1m 150m bash -c " + shlex.join([script, "book_gpu.sh", repository, head, aiter]),
    ]


def run_book(claims, out, env):
    head = env["BOOK_HEAD"]
    aiter = json.loads(Path("stack.json").read_text())["aiter"]
    if not all(isinstance(sha, str) and SHA.fullmatch(sha) for sha in (head, aiter)):
        raise ValueError("Book and AITER revisions must be full SHAs")
    bundle = pack(claims)
    done = subprocess.run(
        worker_command(env["GITHUB_REPOSITORY"], head, aiter), input=bundle, capture_output=True, check=False
    )
    if not done.stdout:
        tail = " ".join(done.stderr[-2000:].decode(errors="replace").split())
        raise RuntimeError(f"book worker exited {done.returncode} without results: {tail}")
    staging = out.with_name(out.name + ".partial")
    staging.mkdir()
    collect(done.stdout, staging)
    result = staging / "results.json"
    data = json.loads(result.read_text())
    data.update(
        pr=int(env["BOOK_PR"]), round=int(env["BOOK_ROUND"]), run_url=build_run_url(env, env["GITHUB_RUN_ID"])
    )
    result.write_text(json.dumps(data))
    for name in ("manifest.json", "corrections.tsv"):
        if (claims / name).is_file():
            (staging / name).write_bytes((claims / name).read_bytes())
    staging.rename(out)
    return done.returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claims", type=Path, required=True, help="the artifact book-verify, downloaded")
    parser.add_argument("--out", type=Path, required=True, help="where book-verify-results is written")
    args = parser.parse_args(argv)
    return run_book(args.claims, args.out, os.environ)


if __name__ == "__main__":
    sys.exit(main())
