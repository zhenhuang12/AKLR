import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from result import CAMPAIGN_ARTIFACT_FILES, OUTPUT_MAX_BYTES

READ_SECONDS = 60
READ_OUTPUT_SCRIPT = Path(__file__).resolve().with_name("read_output.py")


def copy_as_user(uid, source, target, max_bytes):
    setpriv_args = ["setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups"]
    setpriv_args += ["--bounding-set=-all", "--inh-caps=-all", "--no-new-privs"]
    partial = target.with_name(target.name + ".part")
    with READ_OUTPUT_SCRIPT.open("rb") as script, partial.open("wb") as copy:
        try:
            process_result = subprocess.run(
                [*setpriv_args, sys.executable, "-I", "-", str(source), str(max_bytes)],
                stdin=script,
                stdout=copy,
                stderr=subprocess.DEVNULL,
                env={"PATH": os.environ.get("PATH", os.defpath)},
                timeout=READ_SECONDS,
            )
        except subprocess.TimeoutExpired:
            process_result = None
    if process_result is None or process_result.returncode != 0 or partial.stat().st_size > max_bytes:
        partial.unlink()
        return False
    partial.replace(target)
    return True


def collect_campaign_outputs(uid, source, artifact_dir):
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return [
        name
        for name in CAMPAIGN_ARTIFACT_FILES
        if copy_as_user(uid, f"{source}/{name}", artifact_dir / name, OUTPUT_MAX_BYTES)
    ]


def main(argv):
    parser = argparse.ArgumentParser(description="Take what a campaign returned, as root.")
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("collect", help="read a campaign's returned files as its user")
    collect.add_argument("--uid", type=int, required=True)
    collect.add_argument("--from", dest="source", required=True)
    collect.add_argument("--to", required=True)
    args = parser.parse_args(argv)
    if args.uid <= 0:
        parser.error(f"{args.command} reads as the campaign's user, not root")
    returned = collect_campaign_outputs(args.uid, args.source, Path(args.to))
    print(json.dumps({"returned": returned}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"collect_outputs.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
