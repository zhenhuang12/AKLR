"""The kernel playbook, optimize-and-deliver-kernels: its part of the shepherd. The shared side finds this
module by the playbook's name and makes one Playbook of it (see dispatch.py for the hooks); it reads its own keys of RESOURCES.md
(job, runtime, request, publication, mode and the limits other than doctor_retries)."""

import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "campaign-runner")]
import dispatch  # noqa: E402
import request  # noqa: E402
from batches import RAN, Batches  # noqa: E402
from gate import DELIVERED, Gate, Spent  # noqa: E402
from node import UNWATCHED, WORKFLOW, Node  # noqa: E402

ANSWERED, SHAPES = (
    ("plan", "gate", "outcomes", "batch"),
    {"plan": dict, "gate": dict, "outcomes": list, "batch": (dict, list)},
)
UNANSWERED = dispatch.UNANSWERED


class Playbook(Node, Batches, Gate):
    """The kernel playbook's own object. The shepherd (the shared side) is self.shepherd; what this class does
    not define is read from it, so the kernel's code calls self.load, self.save, self.publish and the like
    as the shared side's. The shared side calls only the hooks dispatch.py lists."""

    def __init__(self, shepherd):
        self.shepherd = shepherd
        config = shepherd.config
        self.limits = config["limits"]
        self.ranges = config["request"]
        self.job = config["job"]
        self.queue_minutes = int(self.job["queue_minutes"])

    def __getattr__(self, name):
        if name == "shepherd":
            raise AttributeError(name)
        return getattr(self.shepherd, name)

    # The command line: the node's job, what comes after it, and starting it.

    @staticmethod
    def extend(commands):
        for name in ("node", "after"):
            command = commands[name] = commands[None].add_parser(name)
            command.add_argument("--config", required=True)
            command.add_argument("--issue", required=True, help="the request of this run")
        commands["after"].add_argument(
            "--failed", action="store_true", help="the node's job of this run failed"
        )
        commands["after"].add_argument("--node", action="store_true", help="the run is the node's job's")
        commands["start"].add_argument(
            "--node", action="append", default=[], help="a request whose node job starts"
        )

    def command(self, args):
        if args.command == "node":
            return self.node(args.issue)
        with self.locked():
            return self.after(args.issue, args.failed, args.node)

    def starts(self, args, printed):
        for number in args.node:
            if number and not re.fullmatch(r"[0-9]+", number):
                raise ValueError("start takes issue and run numbers")
        issues = [*args.node, *(printed.get("nodes") or [])]
        if printed.get("node") is True and printed.get("issue") is not None:
            issues.append(printed["issue"])
        return [(WORKFLOW, f"issue={int(issue)}", None, None) for issue in issues]

    # The request's record.

    def fresh(self, record, how):
        if how == "new":
            record.update(limits={}, plan=None, gate=None, gate_refusals=0, batches=[], batches_base=0)
        elif how == "replaced":
            record.update(
                limits={}, plan=None, gate=None, gate_refusals=0, batches_base=len(record["batches"])
            )
        else:
            record["batches_base"] = len(record["batches"])
        if how != "new" and record.get("node"):
            record["node"].update(used_minutes=0, seen=None)

    def lifted(self, record):
        node = record.get("node")
        if node and node.get("lost"):
            node.update(lost=None, retry=True)
        record["watched_at"] = request.stamp()

    def busy(self, record):
        return self.queued(record)

    # What starts next.

    def leftover(self):
        nodes = []
        free = self.limits["max_nodes"] - self.running()
        for record in self.records():
            waited = self.waits(record) and not self.looked(record) and free > 0
            if waited:
                free -= 1
            if waited or self.left(record):
                record["looking_at"] = request.stamp()
                self.save(record, bump=False)
                nodes.append(record["issue"])
        return {"nodes": nodes}

    def next_of(self, record):
        return {"node": bool(self.queued(record)) and record["status"] not in request.STOPPED}

    # Observing the requests.

    def observing(self, records):
        awaited = [
            record
            for record in self.records()
            if record.get("closed_at")
            and any(
                campaign.get("proposed") and not campaign.get("outcome")
                for batch in record["batches"]
                for campaign in batch["campaigns"]
            )
        ]
        pulls = self.pull_requests() if any(record["batches"] for record in records + awaited) else {}
        for record in awaited:
            todo = record["todo"]
            if self.observe_pulls(record, pulls):
                record["todo"] = todo
                self.save(record, bump=False)
        changed = set()
        for record in records:
            asked = record.get("asked")
            seen = max(filter(None, [record.get("watched_at"), (asked or {}).get("at")]), default=None)
            if (
                self.queued(record)
                and record["status"] not in request.STOPPED
                and not record.get("stopped_at")
                and not (record.get("node") or {}).get("waits")
                and seen
                and request.now() > datetime.fromisoformat(seen) + UNWATCHED
            ):
                self.ask_doctor(
                    record,
                    f"Nothing has looked at the request's batches since {seen}: the job that waits for them "
                    "was lost. They stay queued on their node.",
                )
                changed.add(record["issue"])
            if self.observe_pulls(record, pulls):
                changed.add(record["issue"])
        return changed

    def remains(self):
        return {"left": any(self.left(record) for record in self.records())}

    def kept(self):
        return [self.work / "batches"]

    # The inbox.

    def inbox_fields(self):
        return {
            "mode": self.config["mode"],
            "limits": {**self.limits, "request": self.ranges},
            "requests_with_a_node": self.running(),
            "attempts": self.attempts(),
        }

    def request_fields(self, record):
        batches = []
        for batch in record["batches"]:
            returned = bool(batch.get("ended_at")) and not batch.get("harvested_at")
            state = "returned" if returned else "ended" if batch.get("ended_at") else "live"
            held = any(campaign.get("outcome") == "below-gate" for campaign in batch["campaigns"])
            batches.append(
                {
                    "name": batch["name"],
                    "batch": batch["batch"],
                    "state": state,
                    "phase": batch.get("phase"),
                    "ended": batch.get("ended"),
                    "stage": batch.get("stage"),
                    "main_sha": batch["main_sha"],
                    "files": batch["batch"]
                    if (returned or held) and (self.work / "batches" / batch["batch"]).is_dir()
                    else None,
                    "campaigns": [
                        {
                            key: campaign.get(key)
                            for key in (
                                "id",
                                "stage",
                                "ended_by",
                                "outcome",
                                "proposed",
                                "pr",
                                "pr_state",
                                "pr_checks",
                            )
                        }
                        | {"target": campaign["spec"]["target"]}
                        for campaign in batch["campaigns"]
                    ],
                }
            )
        node, run = record.get("node") or {}, []
        for batch in record["batches"][record["batches_base"] :]:
            for campaign in batch["campaigns"]:
                if campaign["spec"]["target"] not in run:
                    run.append(campaign["spec"]["target"])
        return {
            "node": {"jobs": node.get("jobs", 0), "host": node.get("host"), "lost": node.get("lost")},
            "limits": record["limits"],
            "plan": record["plan"],
            "gate": record.get("gate"),
            "missed": [
                {"target": target, "missed": self.rounds(record, target, judging=True)} for target in run
            ],
            "unposted": record.get("unposted"),
            "batches": batches,
            "batches_left": self.can_queue(record),
            "next_batch": f"{record['issue']}-b{len(record['batches']) + self.queued(record) - len(self.live(record)) + 1}",
        }

    def handed(self, record, entry, to, playbook):
        record["pass"]["returned"] = [b["batch"] for b in entry["batches"] if b["state"] == "returned"]
        if playbook:
            for batch in entry["batches"]:
                if batch["files"]:
                    shutil.copytree(
                        self.work / "batches" / batch["files"], to / batch["files"], dirs_exist_ok=True
                    )

    # The answer.

    def answered(self, record, given, item, main_sha):
        for name in ANSWERED:
            if item.get(name):
                try:
                    given[name] = json.loads(item[name])
                except ValueError as error:
                    raise ValueError(f"`{name}` is not JSON as it arrived ({error})") from None
                kind = SHAPES[name]
                if not isinstance(given[name], kind) or (
                    isinstance(given[name], list)
                    and not all(isinstance(entry, dict) for entry in given[name])
                ):
                    what = {list: "a JSON list of objects", dict: "a JSON object"}.get(
                        kind, "a JSON object or a list of them"
                    )
                    raise ValueError(f"`{name}` is {what}")
        return self.answer(record, given, main_sha)

    @staticmethod
    def reworking(record, campaign):
        """The batches with a run of the campaign's target still queued or running, other than its own."""
        if campaign is None:
            return None
        target = campaign["spec"]["target"]
        waiting = (record.get("asked") or {}).get("batches") or []
        return ", ".join(
            batch["batch"]
            for batch in [*(b for b in record["batches"] if not b.get("ended_at")), *waiting]
            if campaign not in batch["campaigns"]
            and any(c["spec"]["target"] == target for c in batch["campaigns"])
        )

    def answer(self, record, given, main_sha):
        if given.get("rev") != record["rev"]:
            raise ValueError(
                f"the answer is to rev {given.get('rev')}; the request is at rev {record['rev']}"
            )
        if given.get("status") == "reroute" and given.get("batch") is not None:
            raise ValueError("reroute: an answer that hands the request back asks for no batch")
        refused = []
        record["message"] = request.clipped(given.get("message"), 4000)
        plan = given.get("plan")
        if plan is not None:
            items = plan.get("items") if isinstance(plan, dict) else None
            if (
                not isinstance(items, list)
                or len(items) > 200
                or not all(isinstance(item, dict) for item in items)
            ):
                raise ValueError("a plan is an object whose items is a list of at most 200 objects")
            record["plan"] = plan
        gate, returned = given.get("gate"), False
        if gate is not None and record.get("gate"):
            refused.append("gate: the request has its gate; a new text of the issue sets another")
        elif gate is not None:
            problems = self.gate(record, gate, main_sha)
            if not problems and not request.clipped(given.get("comment"), 4000).strip():
                problems = ["an accepted gate comes with its comment to the owner (`comment`)"]
            refused += [f"gate: {problem}" for problem in problems]
            if problems:
                record["gate_refusals"] = record.get("gate_refusals", 0) + 1
                returned = True
            else:
                record.update(gate=gate, gate_refusals=0, limits=dict(gate.get("budget") or {}))
        campaigns = {c["id"]: c for batch in record["batches"] for c in batch["campaigns"]}
        for outcome in given.get("outcomes") or []:
            campaign = campaigns.get(outcome.get("campaign"))
            verdict = outcome.get("outcome")
            held = campaign is not None and campaign.get("outcome") == "below-gate"
            waits = self.reworking(record, campaign) if verdict == "delivered-below-gate" else None
            if waits and (held or campaign.get("stage") == "validated" and not campaign.get("outcome")):
                if not held:
                    campaign.update(
                        outcome="below-gate", summary=request.clipped(outcome.get("summary"), 300)
                    )
                refused.append(
                    f"outcome for {campaign['id']}: held as below-gate, as another run of its target ({waits}) is "
                    "queued or running; the target is not ending: deliver its best round when that rework is judged"
                )
            elif held and verdict == "delivered-below-gate":
                campaign.pop("outcome")
                campaign.update(
                    proposed=verdict,
                    proposed_at=request.stamp(),
                    summary=request.clipped(outcome.get("summary"), 300),
                )
            elif campaign is None or campaign.get("outcome") or campaign.get("stage") not in RAN:
                refused.append(f"outcome for {outcome.get('campaign')}: not a campaign awaiting one")
            elif verdict == "no-gain":
                campaign.update(outcome="no-gain", summary=request.clipped(outcome.get("summary"), 300))
            elif verdict == "below-gate" and campaign["stage"] == "validated":
                campaign.update(outcome=verdict, summary=request.clipped(outcome.get("summary"), 300))
            elif verdict in DELIVERED and campaign["stage"] == "validated":
                campaign.update(
                    proposed=verdict,
                    proposed_at=request.stamp(),
                    summary=request.clipped(outcome.get("summary"), 300),
                )
            else:
                refused.append(
                    f"outcome for {campaign['id']}: {verdict!r} does not fit stage {campaign['stage']}"
                )
        handed = (record.get("pass") or {}).get("returned")
        for batch in record["batches"]:
            if not batch.get("ended_at") or batch.get("harvested_at"):
                continue
            if handed is not None and batch["batch"] not in handed:
                continue
            batch["harvested_at"] = request.stamp()
            for campaign in batch["campaigns"]:
                if (
                    campaign.get("stage") in RAN
                    and not campaign.get("outcome")
                    and not campaign.get("proposed")
                ):
                    campaign.update(outcome="infra-failed", summary="harvested and left without a verdict")
        status = given.get("status")
        if status == "done" or record.get("stopped_at"):
            if self.queued(record):
                refused.append("done: a batch is still running")
            else:
                record.update(status="done", closed_at=request.stamp())
        elif status == "queued" and record["status"] in request.STOPPED:
            refused.append("status 'queued': the request is stopped")
        elif status in ("idle", "needs-owner", "queued"):
            record["status"] = status
        elif status == "reroute" and (self.queued(record) or record.get("stopped_at")):
            refused.append("reroute: a batch of the request is queued, or the request is stopped")
        elif status is not None and status != "reroute":
            refused.append(f"status {status!r} is not the agent's to set")
        asked, spent = given.get("batch"), False
        for wanted in [] if asked is None else asked if isinstance(asked, list) else [asked]:
            try:
                if record.get("alert") and record["status"] in request.STOPPED:
                    raise ValueError(record["alert"])
                self.ask(record, wanted, main_sha)
            except Spent as error:
                refused.append(f"batch: {error}")
                spent = True
            except ValueError as error:
                refused.append(f"batch: {error}")
        record["refused"] = refused
        seen = (record.pop("pass", None) or {}).get("todo")
        record["todo"] = [] if seen is None else [why for why in record["todo"] if why not in seen]
        if any(
            batch.get("ended_at")
            and not batch.get("harvested_at")
            and any(campaign.get("stage") in RAN for campaign in batch["campaigns"])
            for batch in record["batches"]
        ) and not record.get("stopped_at"):
            self.due(record, "harvest")
        if returned and record["gate_refusals"] < UNANSWERED:
            self.due(record, "gate")
        if status == "reroute" and not any(entry.startswith("reroute: ") for entry in refused):
            self.reroute(record, record["message"])
        limit = spent and record.get("limit_at") != record["batches_base"] and not record.get("stopped_at")
        if limit:
            record["limit_at"] = record["batches_base"]
            self.due(record, "limit")
            record["unposted"] = request.clipped(given.get("comment"), 4000) or None
        elif seen is not None and "limit" in seen:
            record.pop("unposted", None)
        if given.get("comment") and not returned and not limit:
            record["say"] = [*(record.get("say") or []), request.clipped(given["comment"], 4000)]
        record["unanswered"] = 0
        self.refresh(record)
        if record["status"] == "queued" and not record["todo"] and spent:
            record["status"] = "idle"
        elif record["status"] == "queued" and not record["todo"]:
            taken = next((entry for entry in refused if entry.startswith("batch: ")), None)
            gated = next((entry for entry in refused if entry.startswith("gate: ")), "")
            if returned:
                alert = f"The agent's gate was refused {record['gate_refusals']} times; the last time: {gated[6:]}."
            elif taken:
                alert = f"The next batch was not taken ({taken[7:]})."
            else:
                alert = "The agent's answer left nothing running."
            self.ask_doctor(record, alert)
        self.save(record)
        return refused

    # The progress comment.

    def report_lines(self, record):
        lines = []
        rows, seen = [], set()
        for batch in record["batches"]:
            for campaign in batch["campaigns"]:
                target = campaign["spec"]["target"]
                points = target.get("points")
                name = target["schema"].split("/")[-2] + (f" ({len(points)} Points)" if points else "")
                seen.add(target["schema"].split("/")[-2])
                if campaign.get("outcome"):
                    state = campaign["outcome"]
                elif campaign.get("proposed"):
                    state = "pull request requested"
                elif campaign.get("stage"):
                    state = f"returned ({campaign['stage']})"
                else:
                    state = "running" if batch.get("started_at") else "waiting for a node"
                pull = ""
                if campaign.get("pr"):
                    draft = ", draft" if campaign.get("pr_draft") else ""
                    pull = f"#{campaign['pr']} ({str(campaign.get('pr_state', '')).lower()}{draft}, CI {campaign.get('pr_checks', '?')})"
                if campaign.get("knowledge_pr"):
                    learned = f"#{campaign['knowledge_pr']} (knowledge, {str(campaign['knowledge_pr_state']).lower()})"
                    pull = f"{pull}, {learned}" if pull else learned
                summary = request.clipped(campaign.get("summary"), 300).replace("|", "\\|").replace("\n", " ")
                rows.append(f"| `{name}` | {campaign['id']} | {state} | {pull} | {summary} |")
        for item in (record["plan"] or {}).get("items", []):
            target = request.clipped(str(item.get("target", "")), 200)
            if target and not any(name in target for name in seen):
                note = request.clipped(str(item.get("note", "")), 300).replace("|", "\\|").replace("\n", " ")
                rows.append(
                    f"| `{target.split('/')[-2] if '/' in target else target}` | | {request.clipped(str(item.get('state', '')), 40)} | | {note} |"
                )
        if rows:
            lines += ["", "| Target | Campaign | State | PR | Result |", "|---|---|---|---|---|", *rows]
        minutes = 0
        for batch in record["batches"]:
            if not batch.get("started_at") and not batch.get("ended_at") and batch.get("phase"):
                lines += ["", f"`{batch['name']}` waits. spur says: {batch['phase']}"]
            if batch.get("started_at"):
                end = datetime.fromisoformat(batch["ended_at"]) if batch.get("ended_at") else request.now()
                minutes += (end - datetime.fromisoformat(batch["started_at"])).total_seconds() / 60
        for wanted in (record.get("asked") or {}).get("batches") or []:
            lines += ["", f"Batch `{wanted['batch']}` is about to be queued."]
        node = record.get("node")
        if node and self.live(record):
            where = f"`{node['host']}`" if node.get("host") else "not started yet"
            lines += ["", f"Node: {where}, number {node['jobs']} of the request, held since {node['since']}."]
            if node.get("lost"):
                lines[-1] += f" Lost: {node['lost']}."
        if record["batches"]:
            lines += [
                "",
                f"Batches: {len(record['batches'])} submitted, {self.batches_left(record)} left; node time used: {minutes / 60:.1f} h.",
            ]
        return lines
