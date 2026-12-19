import argparse
import fcntl
import json
import os
import stat
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from result import (
    CAMPAIGN_ARTIFACT_FILES,
    CHECKPOINT_FILE,
    CHECKPOINT_MAX_BYTES,
    LIVE_PHASES,
    OUTPUT_MAX_BYTES,
    build_base_result,
)

UNSTARTED_LOG_CHARS = 20000
PHASE_MAX_BYTES = 32


def read_bounded(source, max_bytes):
    """A regular file's bytes, reached without following a link, or None when it is larger than max_bytes."""
    parts = str(source).split("/")[1:]
    if not str(source).startswith("/") or not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"{source} is not an absolute path")
    directory = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in parts[:-1]:
            parent = directory
            try:
                directory = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            finally:
                os.close(parent)
        descriptor = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    finally:
        os.close(directory)
    with os.fdopen(descriptor, "rb") as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise ValueError(f"{source} is not a regular file")
        content = file.read(max_bytes + 1)
    return content if len(content) <= max_bytes else None


def copy_output(source, target, max_bytes):
    try:
        content = read_bounded(source, max_bytes)
    except (OSError, ValueError):
        return False
    if content is None:
        return False
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(content)
    partial.replace(target)
    return True


def snapshot_checkpoint(source, checkpoint_dir):
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    target = checkpoint_dir / CHECKPOINT_FILE
    with (checkpoint_dir / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return target.is_file() or copy_output(f"{source}/{CHECKPOINT_FILE}", target, CHECKPOINT_MAX_BYTES)


def snapshot_campaigns(dirs_file, checkpoint_root, skipped=()):
    """Keep each running target's first paused checkpoint and read its phase: (indices kept, {index: phase})."""
    kept, phases = [], {}
    if not Path(dirs_file).is_file():
        return kept, phases
    for line in Path(dirs_file).read_text().splitlines():
        index, campaign_dir = line.split(" ", 1)
        if int(index) not in skipped and snapshot_checkpoint(f"{campaign_dir}/out", checkpoint_root / index):
            kept.append(int(index))
        try:
            phase = (read_bounded(f"{campaign_dir}/out/phase", PHASE_MAX_BYTES) or b"").decode(errors="replace")
        except (OSError, ValueError):
            continue
        if phase.strip() in LIVE_PHASES:
            phases[int(index)] = phase.strip()
    return kept, phases


def collect_campaign_outputs(source, artifact_dir, checkpoint_dir, names):
    artifact_dir.mkdir(parents=True, exist_ok=True)
    returned = [name for name in names if copy_output(f"{source}/{name}", artifact_dir / name, OUTPUT_MAX_BYTES)]
    if snapshot_checkpoint(source, checkpoint_dir):
        returned.append(CHECKPOINT_FILE)
    return returned


def write_unstarted_outputs(spec_path, main_sha, reason, log, artifact_dir):
    spec = json.loads(Path(spec_path).read_text())
    text = Path(log).read_text(errors="replace") if log else ""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "result.json").write_text(json.dumps(build_base_result(spec, main_sha)) + "\n")
    (artifact_dir / "changes.patch").write_text("")
    (artifact_dir / "log_tail.txt").write_text(f"{reason}\n{text[-UNSTARTED_LOG_CHARS:]}")


def main(argv):
    parser = argparse.ArgumentParser(description="Take in what a target of the node returned.")
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("collect", help="copy a target's returned files")
    collect.add_argument("--from", dest="source", required=True)
    collect.add_argument("--to", required=True)
    collect.add_argument("--checkpoint-to", required=True)
    collect.add_argument("--files", nargs="+", default=list(CAMPAIGN_ARTIFACT_FILES))
    unstarted = commands.add_parser("unstarted", help="write the outputs of a target that did not start")
    unstarted.add_argument("--spec", required=True)
    unstarted.add_argument("--main-sha", required=True)
    unstarted.add_argument("--reason", required=True)
    unstarted.add_argument("--log", default="")
    unstarted.add_argument("--to", required=True)
    args = parser.parse_args(argv)
    if args.command == "collect":
        returned = collect_campaign_outputs(args.source, Path(args.to), Path(args.checkpoint_to), args.files)
        print(json.dumps({"returned": returned}))
        return 0
    write_unstarted_outputs(args.spec, args.main_sha, args.reason, args.log, Path(args.to))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"collect_outputs.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(2)
