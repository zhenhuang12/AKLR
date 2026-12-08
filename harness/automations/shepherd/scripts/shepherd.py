"""The shepherd's command line: one command per call, as the workflows run it."""

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import dispatch  # noqa: E402
import policy  # noqa: E402
import report  # noqa: E402
import request  # noqa: E402

COMMANDS = ("enter", "observe", "handover", "record", "verdict", "leftovers", "start", "logs", "progress")


class Shepherd(request.Requests, dispatch.Dispatch, report.Report, policy.Policy):
    """The shared side. Each playbook's code is an object of its own (Dispatch.parts)."""


def shepherd():
    """The playbooks' code, loaded: {name: module}."""
    return {name: module for name in dispatch.playbooks() if (module := dispatch.code(name))}


def parser(codes):
    parsed = argparse.ArgumentParser()
    sub = parsed.add_subparsers(dest="command", required=True)
    commands = {None: sub}
    for name in COMMANDS:
        command = commands[name] = sub.add_parser(name)
        command.add_argument("--config", required=True)
        if name == "enter":
            command.add_argument("--event", help="the event's payload ($GITHUB_EVENT_PATH)")
            command.add_argument("--event-name", required=True)
            command.add_argument("--actor", required=True, help="who started the run")
            command.add_argument("--members", required=True, help="the members' logins, a JSON list")
        if name in ("enter", "observe"):
            command.add_argument("--main-sha", required=True, help="the base branch's commit of this pass")
            command.add_argument(
                "--issue", help="enter: the issue a dispatch takes; observe: a playbook's request"
            )
        if name == "verdict":
            command.add_argument("--issue", required=True, help="the request of this run")
            command.add_argument(
                "--verdict", required=True, choices=["retry", "needs-owner", "done", "reroute", "default"]
            )
            command.add_argument("--message", default="", help="the doctor's words for the owner")
        if name == "start":
            command.add_argument(
                "--doctor", action="append", default=[], help="a request the doctor is started for"
            )
            command.add_argument(
                "--playbook", action="append", default=[], help="a request whose playbook is started"
            )
            command.add_argument("--doctor-run", help="the failed run the doctor is started for")
            command.add_argument("--foreman", action="store_true", help="start a pass of the foreman")
            command.add_argument(
                "--from",
                dest="given",
                help="what leftovers or verdict printed: start what it names",
            )
        if name == "logs":
            command.add_argument("--issue", default="", help="the request the doctor is started for, if any")
            command.add_argument(
                "--run", default="", help="the run that failed, if the doctor is started for one"
            )
            command.add_argument("--to", required=True, help="the folder the doctor reads the logs from")
        if name == "handover":
            command.add_argument("--to", required=True, help="the folder the agent reads its inbox from")
            command.add_argument("--playbook", help="the workflow whose agent takes the request")
        if name == "record":
            command.add_argument(
                "--answers", required=True, help="gh-aw's agent output ($GH_AW_AGENT_OUTPUT)"
            )
    owner = {}
    for name, module in codes.items():
        before = set(commands)
        if hasattr(module.Playbook, "extend"):
            module.Playbook.extend(commands)
        owner |= {command: name for command in set(commands) - before}
    return parsed, owner


def main(argv=None):
    try:
        codes = shepherd()
    except Exception as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), file=sys.stderr)
        return 2
    parsed, owner = parser(codes)
    args = parsed.parse_args(argv)
    try:
        shepherd_ = Shepherd(policy.read(args.config))
        if args.command in ("enter", "observe") and not re.fullmatch(r"[0-9a-f]{40}", args.main_sha):
            raise ValueError("the base branch's commit is not a SHA")
        if getattr(args, "issue", None) and not re.fullmatch(r"[0-9]+", args.issue):
            raise ValueError("--issue is an issue's number")
        if args.command == "start":
            for number in (*args.doctor, *args.playbook, args.doctor_run):
                if number and not re.fullmatch(r"[0-9]+", number):
                    raise ValueError("start takes issue and run numbers")
        if getattr(args, "run", None) and not re.fullmatch(r"[0-9]+", args.run):
            raise ValueError("--run is a run's number")
        if args.command == "enter":
            try:
                members = json.loads(args.members)
            except ValueError:
                members = None
            if (
                not isinstance(members, list)
                or not members
                or not all(isinstance(m, str) and m for m in members)
            ):
                raise ValueError("the variable SHEPHERD_ALLOWED_USERS is not a JSON list of logins")
            event = json.loads(Path(args.event).read_text()) if args.event else {}
        if args.command == "start":
            result = shepherd_.start(args)
        elif args.command in owner:
            result = shepherd_.parts()[owner[args.command]].command(args)
        else:
            with shepherd_.locked():
                if args.command == "enter":
                    result = shepherd_.enter(
                        args.event_name, event, args.actor, members, args.issue, args.main_sha
                    )
                elif args.command == "observe":
                    result = shepherd_.observe(args.main_sha, args.issue)
                elif args.command == "handover":
                    result = shepherd_.handover(args.to, args.playbook)
                elif args.command == "record":
                    result = shepherd_.record(args.answers)
                elif args.command == "verdict":
                    result = shepherd_.verdict(args.issue, args.verdict, args.message)
                elif args.command == "logs":
                    result = shepherd_.logs(args.issue, args.run, args.to)
                elif args.command == "leftovers":
                    result = shepherd_.leftovers()
                else:
                    result = shepherd_.progress()
        print(json.dumps(result))
    except Exception as exc:
        detail = getattr(exc, "stderr", "") or ""
        print(json.dumps({"error": f"{type(exc).__name__}: {exc} {detail}".strip()}), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
