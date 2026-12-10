#!/usr/bin/env python3
"""The shepherd's gate on Spur's login node, the forced command of the shepherd's SSH key. Its one command,
`node`, holds a node for the campaigns: it answers with the node job that is pending or running, and submits
one when there is none. The job runs ~/.shepherd/node.sh with the values of the JSON object on stdin.
"""

import fcntl
import getpass
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path.home() / ".shepherd"
JOB = "shepherd-node"
HELD = {"PENDING", "CONFIGURING", "RUNNING"}
WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,80}")
REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}/[A-Za-z0-9][A-Za-z0-9._-]{0,80}")
NODES = re.compile(r"[A-Za-z0-9][A-Za-z0-9,\[\]-]{0,400}")
NUMBERS = ("cpus", "cards", "minutes", "accept_minutes", "idle_minutes")


class Refused(Exception):
    pass


def run(*command):
    return subprocess.run(command, capture_output=True, text=True, timeout=120)


def held():
    """The id of the shepherd's node job that is pending or running and still takes campaigns, or None."""
    queued = run("squeue", "-h", "-u", getpass.getuser(), "-n", JOB, "-o", "%i|%T")
    if queued.returncode:
        raise RuntimeError(f"squeue failed: {queued.stderr.strip()[-400:]}")
    for line in queued.stdout.splitlines():
        number, _, status = line.strip().partition("|")
        if status in HELD and not (ROOT / f"draining-{number}").exists():
            return number
    return None


def asked(payload):
    """The payload's values, each checked to be what a spur command line and node.sh take."""
    if not isinstance(payload, dict):
        raise Refused("the node is not a JSON object")
    words = {name: payload.get(name) for name in ("account", "qos", "partition", "memory", "gpus")}
    for name, value in words.items():
        if not isinstance(value, str) or not WORD.fullmatch(value):
            raise Refused(f"{name} is not a word spur takes")
    numbers = {name: payload.get(name) for name in NUMBERS}
    for name, value in numbers.items():
        if not isinstance(value, int) or isinstance(value, bool) or not 0 < value < 100000:
            raise Refused(f"{name} is not a number")
    repository = payload.get("repository")
    if not isinstance(repository, str) or not REPOSITORY.fullmatch(repository):
        raise Refused("repository is not <owner>/<name>")
    return {**words, **numbers, "repository": repository}


def submit(node):
    if not (ROOT / "node.sh").is_file():
        raise RuntimeError("~/.shepherd/node.sh is not installed")
    try:
        excluded = (ROOT / "exclude").read_text().strip()
    except OSError:
        excluded = ""
    if excluded and not NODES.fullmatch(excluded):
        raise Refused("the cluster's exclude file is not a list of nodes")
    home = str(Path.home())
    env = {
        "PATH": f"{home}/.local/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME": home,
        "REPOSITORY": node["repository"],
        "CARDS": node["cards"],
        "IDLE_MINUTES": node["idle_minutes"],
        "ACCEPT_MINUTES": node["accept_minutes"],
        "MINUTES": node["minutes"],
    }
    wrap = "exec env -i " + " ".join(f"{name}={shlex.quote(str(value))}" for name, value in env.items())
    wrap += f' SLURM_JOB_ID="$SLURM_JOB_ID" /usr/bin/bash {shlex.quote(str(ROOT / "node.sh"))}'
    (ROOT / "logs").mkdir(mode=0o700, exist_ok=True)
    submitted = run(
        "spur", "submit", "--parsable", "-A", node["account"], "-q", node["qos"], "-p", node["partition"],
        "-N", "1", "-c", str(node["cpus"]), "--mem", node["memory"], f"--gpus-per-node={node['gpus']}",
        "-t", f"{node['minutes'] // 60}:{node['minutes'] % 60:02d}:00", *(("-x", excluded) if excluded else ()),
        "-J", JOB, "--export=NONE", "--chdir", str(ROOT), "--output", str(ROOT / "logs/node-%j.log"),
        "--wrap", wrap,
    )  # fmt: skip
    number = submitted.stdout.strip()
    if submitted.returncode or not number.isdigit():
        raise RuntimeError(
            f"spur did not take the job: {(submitted.stderr or submitted.stdout).strip()[-400:]}"
        )
    return number


def node(payload):
    wanted = asked(payload)
    ROOT.mkdir(mode=0o700, exist_ok=True)
    with open(ROOT / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        number = held()
        if number is not None:
            return {"job": number, "new": False}
        return {"job": submit(wanted), "new": True}


def main():
    command = sys.argv[1:] or os.environ.get("SSH_ORIGINAL_COMMAND", "").split()
    try:
        if command != ["node"]:
            raise Refused("the gate takes `node`, with the node's values as JSON on stdin")
        try:
            payload = json.loads(sys.stdin.read())
        except ValueError:
            raise Refused("what was sent is not JSON") from None
        answer = node(payload)
    except Refused as refusal:
        print(refusal, file=sys.stderr)
        return 2
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        print(error, file=sys.stderr)
        return 1
    print(json.dumps(answer))
    return 0


if __name__ == "__main__":
    sys.exit(main())
