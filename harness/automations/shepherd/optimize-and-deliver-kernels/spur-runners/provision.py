#!/usr/bin/env python3
"""The shepherd's side of Spur's login node, the forced command of the shepherd's SSH key. Its one command,
`provision`, takes a JSON object on stdin: the node's values and the one-time runner registrations GitHub
gave for the campaigns that wait. It keeps the registrations for a node to claim, and submits a node job
when none takes them. It holds no GitHub credential, and builds every command line itself.
"""

import fcntl
import getpass
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path.home() / ".shepherd"
WAITING = ROOT / "registrations/waiting"
CLAIMED = ROOT / "registrations/claimed"
JOB = "shepherd-runners"
SCRIPTS = ("run-node.sh", "run-card.sh")
WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,80}")
NODES = re.compile(r"[A-Za-z0-9][A-Za-z0-9,\[\]-]{0,400}")
NAME = re.compile(r"campaign-[0-9]{1,20}")
JIT = re.compile(r"[A-Za-z0-9+/=]{1,40000}")
NUMBERS = ("cpus", "cards", "minutes", "accept_minutes", "idle_minutes")
MOST = 64
KEPT_HOURS = 20


class Refused(Exception):
    pass


def run(*command):
    return subprocess.run(command, capture_output=True, text=True, timeout=120)


def asked(payload):
    """The node's values and the registrations, each checked to be what a spur command line and a file take."""
    if not isinstance(payload, dict) or not isinstance(payload.get("node"), dict):
        raise Refused("what was sent has no node")
    node = payload["node"]
    words = {name: node.get(name) for name in ("account", "qos", "partition", "memory", "gpus")}
    for name, value in words.items():
        if not isinstance(value, str) or not WORD.fullmatch(value):
            raise Refused(f"{name} is not a word spur takes")
    numbers = {name: node.get(name) for name in NUMBERS}
    for name, value in numbers.items():
        if not isinstance(value, int) or isinstance(value, bool) or not 0 < value < 100000:
            raise Refused(f"{name} is not a number")
    registrations = payload.get("registrations")
    if not isinstance(registrations, list) or len(registrations) > MOST:
        raise Refused(f"registrations is not a list of at most {MOST}")
    for item in registrations:
        name, jit = (item.get("name"), item.get("jit")) if isinstance(item, dict) else (None, None)
        if not isinstance(name, str) or not NAME.fullmatch(name):
            raise Refused("a registration's name is not campaign-<run>")
        if not isinstance(jit, str) or not JIT.fullmatch(jit):
            raise Refused(f"the registration of {name} is not base64")
    return {**words, **numbers}, registrations


def minutes(elapsed):
    """Minutes of squeue's elapsed time: M:SS, H:MM:SS or D-HH:MM:SS."""
    days, _, clock = elapsed.rpartition("-")
    parts = [int(part) for part in clock.split(":")]
    hours, mins = (parts[0], parts[1]) if len(parts) == 3 else (0, parts[0])
    return int(days or 0) * 1440 + hours * 60 + mins


def node_jobs():
    """The shepherd's node jobs in the queue: {job id: (state, minutes it has run)}."""
    queued = run("squeue", "-h", "-u", getpass.getuser(), "-n", JOB, "-o", "%i|%T|%M")
    if queued.returncode:
        raise RuntimeError(f"squeue failed: {queued.stderr.strip()[-400:]}")
    jobs = {}
    for line in queued.stdout.splitlines():
        number, state, elapsed = (line.strip().split("|") + ["", ""])[:3]
        if number.isdigit():
            timed = re.fullmatch(r"(?:[0-9]+-)?[0-9]+(?::[0-9]+){1,2}", elapsed)
            jobs[number] = (state, minutes(elapsed) if timed else 0)
    return jobs


def taking(jobs, accept_minutes):
    """The node job that claims registrations now or will: a pending one, or a running one that still accepts."""
    for number, (state, ran) in jobs.items():
        if state in ("PENDING", "CONFIGURING") or (state == "RUNNING" and ran < accept_minutes):
            return number
    return None


def keep(registrations, jobs):
    """Store the new registrations, drop what no node can use any more, and name every one still held."""
    for folder in (WAITING, CLAIMED):
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for item in registrations:
        fresh = WAITING / f".{item['name']}"
        fresh.touch(mode=0o600)
        fresh.write_text(item["jit"])
        fresh.rename(WAITING / item["name"])
    for file in WAITING.iterdir():
        if file.name.startswith(".") or time.time() - file.stat().st_mtime > KEPT_HOURS * 3600:
            file.unlink(missing_ok=True)
    for folder in CLAIMED.iterdir():
        if jobs.get(folder.name, ("",))[0] != "RUNNING":
            shutil.rmtree(folder, ignore_errors=True)
    waiting = sorted(file.name for file in WAITING.iterdir())
    claimed = sorted(file.name for folder in CLAIMED.iterdir() for file in folder.iterdir())
    return waiting, claimed


def submit(node):
    for script in SCRIPTS:
        if not (ROOT / script).is_file():
            raise RuntimeError(f"~/.shepherd/{script} is not installed")
    try:
        excluded = (ROOT / "exclude").read_text().strip()
    except OSError:
        excluded = ""
    if excluded and not NODES.fullmatch(excluded):
        raise Refused("the cluster's exclude file is not a list of nodes")
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "SHEPHERD": str(ROOT),
        "CARDS": node["cards"],
        "IDLE_MINUTES": node["idle_minutes"],
        "ACCEPT_MINUTES": node["accept_minutes"],
        "MINUTES": node["minutes"],
    }
    wrap = "exec env -i " + " ".join(f"{name}={shlex.quote(str(value))}" for name, value in env.items())
    wrap += f' SLURM_JOB_ID="$SLURM_JOB_ID" /usr/bin/bash {shlex.quote(str(ROOT / "run-node.sh"))}'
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


def provision(payload):
    node, registrations = asked(payload)
    ROOT.mkdir(mode=0o700, exist_ok=True)
    with open(ROOT / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        jobs = node_jobs()
        waiting, claimed = keep(registrations, jobs)
        number, new = taking(jobs, node["accept_minutes"]), False
        if waiting and number is None:
            number, new = submit(node), True
        return {"job": number, "new": new, "registrations": waiting + claimed}


def main():
    command = sys.argv[1:] or os.environ.get("SSH_ORIGINAL_COMMAND", "").split()
    try:
        if command != ["provision"]:
            raise Refused("this takes `provision`, with the node and the registrations as JSON on stdin")
        try:
            payload = json.loads(sys.stdin.read())
        except ValueError:
            raise Refused("what was sent is not JSON") from None
        answer = provision(payload)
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
