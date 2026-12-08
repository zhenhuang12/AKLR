"""Starting a playbook: the playbooks, the inbox a pass is handed, the answers it gives, the workflows started
next.

A playbook is a workflow source lying flat in workflows/ other than the entry, foreman.md. Its code, if it has
any, is the module scripts/<its name>.py. Its class Playbook is made once per run as Playbook(shepherd): its
own object, with its own names, that reaches the shared side through the shepherd it is given. The shared
side calls it only through these hooks, each of them optional:

  Per request, on the request's playbook's object (a request with no playbook yet, new or handed back, on
  every playbook's object, the results combined as below):
    fresh(record, how)          a member labeled the issue: how is new, replaced or resumed. new and replaced
                                go to every playbook's object, as the request starts over.
    lifted(record)              the request goes on after a stop.
    request_fields(record)      a dict added to the request in the inbox.
    handed(record, entry, to, playbook)   a pass was handed the request (entry: it in the inbox, to: the
                                agent's folder).
    answered(record, given, item, main_sha)   the playbook's answer; returns what was refused. Only the
                                request's playbook's.
    next_of(record)             a dict added to verdict's answer: what starts next.
    report_lines(record)        lines of the progress comment, between the message and the frozen text.

  On every playbook's object in turn:
    extend(commands)            (static) add commands, or arguments to shared ones; commands maps a
                                command's name to its parser, None to the subparsers. A command it adds
                                is run by its command(args).
    starts(args, printed)       (workflow, input, issue, mark) for start to start besides its own; printed
                                is the JSON given with start --from. Concatenated.
    leftover()                  a dict added to leftovers' answer. Merged.
    observing(records)          observe looks at the open requests; returns the issues it changed. United.
    remains()                   a dict added to observe's answer. Merged.
    kept()                      folders under the work directory whose old entries observe removes.
    inbox_fields()              a dict added to the inbox. Merged.
    busy(record)                how much of the request it still has queued or running. Summed: a busy
                                request is running.
    wakes()                     whether something of it waits for a pass of the foreman. Any.
"""

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENTRY = "foreman"
ANSWER = "answer_request"
KEPT = timedelta(days=3)
UNANSWERED = 3
STARTS = 3
LOG_LINES = 400


def gh(*command):
    return subprocess.run(["gh", *command], capture_output=True, text=True, check=True).stdout


def pause(seconds):
    time.sleep(seconds)


def playbooks():
    import yaml

    found = {}
    for path in sorted((ROOT / "workflows").glob("*.md")):
        if path.stem != ENTRY:
            found[path.stem] = (
                yaml.safe_load(path.read_text().removeprefix("---\n").split("\n---\n", 1)[0]) or {}
            )
    return found


def code(name):
    """The module of a playbook's code, or None when it has none."""
    path = HERE / f"{name}.py"
    if not path.is_file():
        return None
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


class Dispatch:
    # The playbooks' objects, and the hooks called on them (see the module's docstring).

    def parts(self):
        if not hasattr(self, "_parts"):
            self._parts = {}
            for name in playbooks():
                module = code(name)
                if module is not None:
                    self._parts[name] = module.Playbook(self)
        return self._parts

    def owners(self, record):
        name = record.get("playbook")
        if name is None:
            return list(self.parts().values())
        return [self.parts()[name]] if name in self.parts() else []

    @staticmethod
    def hooked(parts, hook):
        return [getattr(part, hook) for part in parts if hasattr(type(part), hook)]

    def merged(self, parts, hook, *args):
        found = {}
        for call in self.hooked(parts, hook):
            found.update(call(*args))
        return found

    def fresh(self, record, how):
        parts = self.owners(record) if how == "resumed" else list(self.parts().values())
        for call in self.hooked(parts, "fresh"):
            call(record, how)

    def lifted(self, record):
        for call in self.hooked(self.owners(record), "lifted"):
            call(record)

    def busy(self, record):
        return sum(call(record) for call in self.hooked(self.parts().values(), "busy"))

    def wakes(self):
        return any(call() for call in self.hooked(self.parts().values(), "wakes"))

    # Entering and observing.

    def enter(self, name, event, actor, members, issue, main_sha):
        if name == "issues":
            if event["repository"]["full_name"] != self.repository:
                raise ValueError(f"the event is of {event['repository']['full_name']}, not {self.repository}")
            labels = [label["name"] for label in event["issue"].get("labels") or []]
            if event.get("action") == "labeled" and (event.get("label") or {}).get("name") == "shepherd":
                change = self.freeze
            elif event.get("action") == "closed" and "shepherd" in labels:
                change = self.stop
            else:
                return {"due": False, "why": "not a request's event"}
            who = (
                ("caused the event", event["sender"]["login"]),
                ("wrote the issue", event["issue"]["user"]["login"]),
            )
        elif name in ("workflow_dispatch", "push", "pull_request"):
            change, who = None, ()
            if issue:
                fetched = json.loads(gh("api", f"repos/{self.repository}/issues/{int(issue)}"))
                if "pull_request" in fetched:
                    raise ValueError(f"#{issue} is not an issue")
                event, change = {"issue": fetched, "sender": {"login": actor}}, self.freeze
                who = (("started this run", actor), ("wrote the issue", fetched["user"]["login"]))
        else:
            raise ValueError(f"the foreman has no entry for a {name} event")
        for role, login in who:
            if login not in members:
                refused = f"{login}, who {role}, is not a member"
                if name == "issues" and event.get("action") == "labeled":
                    try:
                        gh(
                            "api",
                            f"repos/{self.repository}/issues/{int(event['issue']['number'])}/comments",
                            "-f",
                            f"body=shepherd: the label was not taken: {refused} (`SHEPHERD_ALLOWED_USERS`).",
                        )
                    except subprocess.CalledProcessError as error:
                        print(f"the refusal was not written: {(error.stderr or '')[:300]}", file=sys.stderr)
                return {"due": False, "refused": refused}
        if change and change(event).get("why") == "the issue is empty":
            gh(
                "api",
                f"repos/{self.repository}/issues/{int(event['issue']['number'])}/comments",
                "-f",
                "body=shepherd: this issue is empty; nothing was requested.",
            )
        return self.observe(main_sha)

    def observe(self, main_sha, issue=None):
        records = [record for record in self.records() if not record.get("closed_at")]
        changed = set()
        for call in self.hooked(self.parts().values(), "observing"):
            changed |= set(call(records) or ())
        for record in records:
            changed_ = record["issue"] in changed
            if record.get("stopped_at") and not self.busy(record) and "stopping" not in record["todo"]:
                self.due(record, "stopping")
                changed_ = True
            self.refresh(record)
            self.save(record, bump=changed_ and not self.flying(record))
        if issue is None:
            due = [record for record in records if self.tasks(record) and not record.get("playbook")]
        else:
            due = [
                record
                for record in records
                if record["issue"] == int(issue) and set(record["todo"]) - {"stopped"}
            ]
        self.write_inbox(main_sha, due)
        passes = self.state / "passes"
        passes.mkdir(exist_ok=True)
        (passes / f"{self.run}.json").write_text(
            json.dumps({"main_sha": main_sha, "issues": [record["issue"] for record in due]})
        )
        oldest = (datetime.now(timezone.utc) - KEPT).timestamp()
        folders = [folder for call in self.hooked(self.parts().values(), "kept") for folder in call()]
        for kept in (passes, self.work / "inbox", *folders):
            for old in kept.iterdir() if kept.is_dir() else ():
                if old.stat().st_mtime < oldest:
                    shutil.rmtree(old) if old.is_dir() else old.unlink()
        return {
            "due": bool(due),
            "requests": {record["issue"]: record["todo"] for record in due},
            **self.merged(self.parts().values(), "remains"),
        }

    # The inbox.

    def request(self, record):
        return {
            "issue": record["issue"],
            "rev": record["rev"],
            "why": record["todo"],
            "status": record["status"],
            "alert": record.get("alert"),
            "doctor": record.get("doctor"),
            "playbook": record.get("playbook"),
            "returned_by": record.get("returned_by") or [],
            "stopped": bool(record.get("stopped_at")),
            "text": record["frozen"]["text"],
            **self.merged(self.owners(record), "request_fields", record),
            "refused": record.get("refused") or [],
        }

    def write_inbox(self, main_sha, due):
        inbox = {
            "main_sha": main_sha,
            "commit": os.environ["GITHUB_SHA"],
            **self.merged(self.parts().values(), "inbox_fields"),
            "requests": [self.request(record) for record in due],
        }
        box = self.work / "inbox" / self.run
        shutil.rmtree(box, ignore_errors=True)
        box.mkdir(parents=True)
        (box / "inbox.json").write_text(json.dumps(inbox, indent=1))

    def handover(self, to, playbook=None):
        to = Path(to)
        to.mkdir(parents=True, exist_ok=True)
        inbox = json.loads((self.work / "inbox" / self.run / "inbox.json").read_text())
        handed = []
        for entry in inbox["requests"]:
            record = self.load(entry["issue"])
            if record is None or record.get("closed_at"):
                continue
            if not self.tasks(record) or record.get("playbook") not in (None, playbook):
                continue
            held = self.flying(record)
            if held and held["run"] != self.run and (playbook is None or held["by"] == "playbook"):
                continue
            if playbook and record.get("unanswered", 0) >= UNANSWERED:
                record.update(todo=[], unanswered=0)
                record.pop("pass", None)
                self.ask_doctor(
                    record,
                    f"The agent left this request unanswered {UNANSWERED} times; see the workflow's runs.",
                )
                self.save(record)
                continue
            handed.append(self.request(record))
            handed[-1]["why"] = self.tasks(record)
            by = "playbook" if playbook else "foreman"
            record["pass"] = {"run": self.run, "at": request.stamp(), "by": by, "todo": self.tasks(record)}
            if playbook:
                record["unanswered"] = record.get("unanswered", 0) + 1
                record["playbook"] = playbook
                record.pop("dispatched_at", None)
            for call in self.hooked(self.owners(record), "handed"):
                call(record, handed[-1], to, playbook)
            self.save(record, bump=False)
        inbox["requests"] = handed
        (to / "inbox.json").write_text(json.dumps(inbox, indent=1))
        return {"requests": [entry["issue"] for entry in handed]}

    # The answers.

    @staticmethod
    def reroute(record, why):
        returned = {"playbook": record.get("playbook"), "why": request.clipped(why, 1000)}
        record["returned_by"] = [*(record.get("returned_by") or []), returned][-5:]
        record.update(playbook=None, todo=["rerouted"], status="queued")

    def route(self, record, given):
        if given.get("rev") != record["rev"]:
            raise ValueError(
                f"the answer is to rev {given.get('rev')}; the request is at rev {record['rev']}"
            )
        comment, name, status = (
            request.clipped(given.get("comment"), 4000),
            given.get("playbook"),
            given.get("status"),
        )
        if not comment.strip():
            raise ValueError("the foreman's answer is its comment to the owner, and it has none")
        if name:
            known = playbooks()
            if name not in known:
                raise ValueError(f"{name!r} is not a playbook; the playbooks are {', '.join(known)}")
            record["playbook"] = name
        elif status not in ("done", "idle", "needs-owner"):
            raise ValueError("an answer that names no playbook has the status done, idle or needs-owner")
        else:
            record.update(status=status, todo=[])
            if status == "done":
                record["closed_at"] = request.stamp()
        record.pop("pass", None)
        record.update(refused=[], unanswered=0, message="")
        record["say"] = [*(record.get("say") or []), comment]
        self.refresh(record)
        self.save(record)

    def record(self, answers):
        made = json.loads((self.state / "passes" / f"{self.run}.json").read_text())
        answered = []
        for item in json.loads(Path(answers).read_text()).get("items") or []:
            if not isinstance(item, dict) or item.get("type") != ANSWER:
                continue
            record = None
            try:
                issue = int(item["issue"])
                if issue not in made["issues"]:
                    raise ValueError("not a request of this pass")
                record = self.load(issue)
                if record is None or record.get("closed_at"):
                    raise ValueError("no open request")
                held = record.get("pass") or {}
                if held.get("run") != self.run:
                    raise ValueError("another run has the request, or this run's agent was not handed it")
                if held["by"] == "foreman" and record.get("playbook"):
                    raise ValueError(f"the request is {record['playbook']}'s to answer, not the foreman's")
                given = {"issue": issue, "rev": int(item["rev"])}
                kept = ("message", "status", "comment", "playbook")
                given.update(
                    {name: item[name] for name in kept if isinstance(item.get(name), str) and item[name]}
                )
                if held["by"] == "foreman":
                    self.route(record, given)
                    answered.append({"issue": issue, "routed": record.get("playbook")})
                    continue
                part = self.parts().get(record.get("playbook"))
                if part is None or not hasattr(type(part), "answered"):
                    raise ValueError(f"the playbook {record.get('playbook')} takes no answer")
                refused = part.answered(record, given, item, made["main_sha"])
                answered.append({"issue": issue, "refused": refused})
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
                why = f"{type(error).__name__}: {error}"
                answered.append({"issue": item.get("issue"), "error": why})
                record = record and self.load(record["issue"])
                if record and not record.get("closed_at") and record["todo"]:
                    said = request.clipped(f"an answer was not read: {why}", 600)
                    record["refused"] = [*(record.get("refused") or []), said][-5:]
                    self.save(record, bump=False)
        return answered

    # What starts next.

    @staticmethod
    def sent(record):
        at = record.get("dispatched_at")
        return bool(at and request.now() < datetime.fromisoformat(at) + request.PASS)

    def unheard(self):
        made = self.state / "passes" / f"{self.run}.json"
        if not made.is_file():
            return False
        again = False
        for issue in json.loads(made.read_text())["issues"]:
            record = self.load(issue)
            held = (record or {}).get("pass") or {}
            if record is None or record.get("closed_at"):
                continue
            if held.get("run") != self.run or not self.tasks(record):
                continue
            del record["pass"]
            record["unanswered"] = record.get("unanswered", 0) + 1
            if record["unanswered"] >= UNANSWERED:
                record.update(todo=[], unanswered=0)
                self.ask_doctor(
                    record,
                    f"The agent left this request unanswered {UNANSWERED} times; see the workflow's runs.",
                )
            self.save(record)
            again = again or bool(self.tasks(record) or self.doctor_due(record))
        return again

    def leftovers(self):
        found = self.merged(self.parts().values(), "leftover")
        foreman, doctors, routed = self.unheard(), [], []
        for record in self.records():
            if record.get("closed_at"):
                continue
            if self.doctor_due(record):
                record["doctor_at"] = request.stamp()
                doctors.append(record["issue"])
            if (
                record.get("playbook")
                and self.tasks(record)
                and not (self.flying(record) or self.sent(record))
            ):
                record["dispatched_at"] = request.stamp()
                routed.append(record["issue"])
            self.save(record, bump=False)
        return {**found, "foreman": foreman, "doctors": doctors, "playbooks": routed}

    def start(self, args):
        printed = {}
        if args.given:
            try:
                printed = json.loads(Path(args.given).read_text())
            except (OSError, ValueError):
                printed = {}
            printed = printed if isinstance(printed, dict) else {}
        given = [*(printed.get("doctors") or []), *(printed.get("playbooks") or [])]
        if not all(isinstance(issue, int) or re.fullmatch(r"[0-9]+", str(issue)) for issue in given):
            raise ValueError("start takes issue and run numbers")
        wanted = [
            entry for call in self.hooked(self.parts().values(), "starts") for entry in call(args, printed)
        ]
        doctor = f"{self.doctor}.lock.yml"
        doctors = [*args.doctor, *(printed.get("doctors") or [])]
        wanted += [(doctor, f"issue={int(issue)}", issue, "doctor_at") for issue in doctors]
        wanted += [(doctor, f"run={int(args.doctor_run)}", None, None)] if args.doctor_run else []
        foreman = args.foreman or bool(printed.get("foreman"))
        wanted += [(f"{ENTRY}.lock.yml", None, None, None)] if foreman else []
        failed, known = [], playbooks()
        for issue in [*args.playbook, *(printed.get("playbooks") or [])]:
            name = (self.load(issue) or {}).get("playbook")
            if name in known:
                wanted.append((f"{name}.lock.yml", f"issue={int(issue)}", issue, "dispatched_at"))
            else:
                failed.append(f"#{int(issue)}: {name!r} is not a playbook")
        for workflow, given, issue, mark in wanted:
            command = ["workflow", "run", workflow, "--repo", self.repository, "--ref", "main"]
            command += ["-f", given] if given else []
            for attempt in range(STARTS):
                try:
                    gh(*command)
                    break
                except subprocess.CalledProcessError as error:
                    said = f"{workflow} {given or ''}: {(error.stderr or '').strip()[:200]}"
                    print(f"not started, attempt {attempt + 1}: {said}", file=sys.stderr)
                    if attempt + 1 < STARTS:
                        pause(5 * 2**attempt)
            else:
                failed.append(f"{workflow} {given or ''}".strip())
                if mark:
                    with self.locked():
                        record = self.load(issue)
                        if record and record.pop(mark, None):
                            self.save(record, bump=False)
        if failed:
            raise RuntimeError(f"not started: {'; '.join(failed)}")
        return {"started": len(wanted)}

    # The doctor of a stopped request.

    def logs(self, issue, run, to):
        record = self.load(issue) if issue else None
        runs = {run} if run else set()
        runs.update(re.findall(r"workflow run ([0-9]+)", (record or {}).get("alert") or ""))
        folder, written = Path(to), []
        folder.mkdir(parents=True, exist_ok=True)
        for failed in sorted(runs):
            jobs = json.loads(gh("api", f"repos/{self.repository}/actions/runs/{failed}/jobs?per_page=100"))
            for job in jobs["jobs"]:
                if job.get("conclusion") != "failure":
                    continue
                path = f"repos/{self.repository}/actions/jobs/{job['id']}/logs"
                try:
                    log = gh("api", path)
                except subprocess.CalledProcessError as exc:
                    if "--allow-escape-sequences" not in (exc.stderr or ""):
                        raise
                    log = gh("api", "--allow-escape-sequences", path)
                log = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", log)
                name = f"{failed}-{re.sub(r'[^A-Za-z0-9]+', '-', job['name']).strip('-')}.log"
                (folder / name).write_text("\n".join(log.splitlines()[-LOG_LINES:]), encoding="utf-8")
                written.append(name)
        return {"logs": written}

    def verdict(self, issue, verdict, message):
        record = self.load(issue)
        routed = bool(record) and record.get("playbook") == self.doctor and record["status"] != "needs-doctor"
        if record is None or record.get("closed_at") or not (routed or record["status"] == "needs-doctor"):
            return {"issue": int(issue), "verdict": None}
        if not routed and verdict not in ("retry", "needs-owner", "default"):
            return {"issue": int(issue), "verdict": None}
        said = request.clipped(message, 1000)
        if routed:
            record.pop("dispatched_at", None)
            if verdict == "done":
                record.update(status="done", closed_at=request.stamp(), todo=[])
            elif verdict == "reroute":
                self.reroute(record, said)
            else:
                if verdict == "default":
                    said = "The doctor's run ended without a verdict; see its run."
                elif verdict == "retry":
                    said = f"retry, which is for a stopped request, and this one was not: {said}"
                record.update(status="needs-owner", alert=f"The doctor: {said}", todo=[])
        elif verdict == "retry":
            record["doctored"] = record.get("doctored", 0) + 1
            record.update(status="queued", alert=None, doctor=said)
            self.lift(record)
            if not self.busy(record):
                self.due(record, "resumed")
        else:
            if verdict == "default":
                said = "The doctor's run ended without a verdict; see its run."
            record["status"] = "needs-owner"
            record["alert"] = f"{record.get('alert') or 'The request was stopped.'}\nThe doctor: {said}"
        self.refresh(record)
        self.save(record, bump=not self.flying(record))
        self.publish()
        return {
            "issue": int(issue),
            "verdict": verdict,
            "status": record["status"],
            **self.merged(self.owners(record), "next_of", record),
            "foreman": bool(record["todo"]) or self.wakes(),
        }
