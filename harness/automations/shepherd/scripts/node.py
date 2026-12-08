"""The kernel playbook's node: the spur node a request's batches run on, one after another, the job that
watches it (shepherd-spur.yml), and what starts it."""

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import campaign_io
import dispatch
import request
from spur import Spur, Unreached

HERE = Path(__file__).resolve().parent
WORKER = HERE / "campaign-runner"
WORKFLOW = "shepherd-spur.yml"
DONE, ERROR = re.compile(r"SHEPHERD_DONE (\d+) (\d+) ([0-9a-f]{64})"), re.compile(r"SHEPHERD_ERROR (.*)")
OVER = ("Failed", "Stopped", "Succeeded")
EXPECTED = ("TIMEOUT", "COMPLETED", "no node")
UNWATCHED = timedelta(minutes=90)
UNREACHED = timedelta(minutes=15)
LOOKING = timedelta(minutes=5)
OVERTIME = timedelta(minutes=30)
WAITS = "the request waits for a node"
ENTRY = (
    'd=$(mktemp -d) && git -C "$d" init -q && git -C "$d" fetch -q --depth 1 '
    'https://github.com/{repository}.git {commit} && git -C "$d" checkout -q FETCH_HEAD && '
    'exec bash "$d/harness/automations/shepherd/scripts/campaign-runner/entrypoint.sh"'
)


class Node:
    def holds(self, record):
        node = record.get("node") or {}
        if node.get("retry") or node.get("waits"):
            return False
        life = timedelta(minutes=int(self.job["node_minutes"]) + self.queue_minutes + 15)
        gone = (
            not node
            or node.get("lost")
            or (node.get("at") and request.now() - request.instant(node["at"]) > life)
        )
        return bool(self.queued(record)) and not (record["status"] in request.STOPPED and gone)

    def waits(self, record):
        return bool(
            (record.get("node") or {}).get("waits")
            and self.queued(record)
            and record["status"] not in request.STOPPED
            and not record.get("stopped_at")
        )

    def wakes(self):
        waits = self.limits["max_nodes"] > self.running() and any(
            self.waits(record) and not self.looked(record) for record in self.records()
        )
        return waits

    def running(self, but=None):
        return sum(self.holds(record) for record in self.records() if record["issue"] != but)

    @staticmethod
    def key(record):
        return f"shp-r{int(record['issue'])}"

    def payload(self, record, batch):
        job, runtime = self.job, self.config["runtime"]
        stack = dispatch.gh(
            "api", "-H", "Accept: application/vnd.github.raw",
            f"repos/{self.repository}/contents/stack.json?ref={batch['main_sha']}",
        )  # fmt: skip
        image = json.loads(stack).get(job["image_key"])
        if not isinstance(image, str) or "@sha256:" not in image:
            raise ValueError(f"stack.json's {job['image_key']} is not an image pinned by digest")
        specs = [
            {name: value for name, value in campaign["spec"].items() if name not in ("id", "card")}
            for campaign in batch["campaigns"]
        ]
        return {
            "name": batch["name"],
            "request": self.key(record),
            "image": image,
            "entry": ENTRY.format(repository=self.repository, commit=os.environ["GITHUB_SHA"]),
            "model_secret": job["model_secret"],
            "env": {
                "MAIN_SHA": batch["main_sha"],
                "REPOSITORY": self.repository,
                "SHEPHERD_BATCH": batch["batch"],
                "SHEPHERD_SPECS": base64.b64encode(json.dumps(specs).encode()).decode(),
                "SHEPHERD_MODEL_SECRET": job["model_secret"],
                "SHEPHERD_IMAGE": image,
                "TIMEOUT_MINUTES": str(batch["timeout_minutes"]),
                "HYPERLOOM_SHA": str(runtime["hyperloom_sha"]),
                "CLAUDE_VERSION": str(runtime["claude_version"]),
                "EFFORT": str(runtime["effort"]),
            },
        }

    def node_payload(self):
        job = self.job
        return {
            "account": job["account"],
            "qos": job["qos"],
            "partition": job["partition"],
            "resources": dict(job["resources"]),
            "minutes": int(job["node_minutes"]),
            "pending_minutes": self.queue_minutes + 15,
            "idle_minutes": int(job["idle_minutes"]),
        }

    def spur(self):
        return Spur()

    def node(self, issue):
        spur, until = self.spur(), request.now() + timedelta(minutes=int(self.job["watch_minutes"]))
        before = {
            batch["name"]
            for batch in (self.load(issue) or {"batches": []})["batches"]
            if batch.get("ended_at")
        }

        def result(over):
            record = self.load(issue) or {"batches": []}
            return {
                "over": over,
                "batches": [
                    {"batch": batch["batch"], "ended": batch["ended"], "stage": batch.get("stage")}
                    for batch in record["batches"]
                    if batch.get("ended_at") and batch["name"] not in before
                ],
            }

        unreached = None
        while True:
            with self.locked():
                record = self.load(issue)
                if record is None:
                    return result("no request")
                try:
                    over = self.look(record, spur)
                except Unreached as error:
                    unreached = unreached or request.now()
                    if request.now() > unreached + UNREACHED:
                        raise
                    print(f"the login node was not reached: {error}", file=sys.stderr)
                    kept = self.load(issue) or {"batches": []}
                    ended = [b for b in kept["batches"] if b.get("ended_at") and b["name"] not in before]
                    over = "a batch is over" if ended else None
                else:
                    unreached = None
                    record["watched_at"] = record["looking_at"] = request.stamp()
                    self.refresh(record)
                    self.save(record, bump=bool(over) and not self.flying(record))
                    self.publish()
            if over:
                return result(over)
            if request.now() > until:
                return result(None)
            dispatch.pause(int(self.job["poll_seconds"]))

    def look(self, record, spur):
        key, over = self.key(record), None
        if record.get("stopped_at"):
            record.pop("asked", None)
        for batch in self.live(record):
            if batch.get("unsent") and record.get("stopped_at"):
                del batch["unsent"]
            elif batch.get("unsent"):
                over = self.submit(record, batch, spur) or over
        while record.get("asked"):
            wanted = record["asked"]["batches"].pop(0)
            if not record["asked"]["batches"]:
                del record["asked"]
            attempt = os.environ["GITHUB_RUN_ATTEMPT"]
            if not re.fullmatch(r"[0-9]+", attempt):
                raise ValueError("GITHUB_RUN_ATTEMPT is not a number")
            digest = hashlib.sha256()
            for path in sorted(path for path in WORKER.iterdir() if path.is_file()):
                digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
            batch = {
                "name": f"shp-{wanted['batch']}-{self.run}-{attempt}",
                "batch": wanted["batch"],
                "run": self.run,
                "worker_sha256": digest.hexdigest(),
                "main_sha": wanted["main_sha"],
                "submitted_at": request.stamp(),
                "timeout_minutes": wanted["timeout_minutes"],
                "rework": wanted.get("rework", False),
                "campaigns": wanted["campaigns"],
                "unsent": True,
            }
            record["batches"].append(batch)
            self.save(record, bump=not self.flying(record))
            over = self.submit(record, batch, spur) or over
        live = self.live(record)
        if record.get("stopped_at") or (
            record["status"] in request.STOPPED and not (record.get("node") or {}).get("lost")
        ):
            for batch in live:
                if record.get("stopped_at") or not batch.get("started_at"):
                    why = (
                        "the request was stopped"
                        if record.get("stopped_at")
                        else "not run: the request stopped"
                    )
                    try:
                        spur.delete(batch["name"])
                    except RuntimeError as error:
                        why = f"{why}; {error}"
                    self.ended(record, batch, why, None, quiet=True)
                    over = why
            live = self.live(record)
        node, lost, up = record.get("node"), None, False
        for batch in live:
            name = batch["name"]
            state = spur.state(name)
            phase = " ".join(filter(None, [state.get("phase"), state.get("message")])) if state else "absent"
            if state and state.get("phase") == "Running" and not batch.get("started_at"):
                batch["started_at"] = request.stamp()
            if state and state.get("phase") == "Running" and state.get("host") and node:
                node["host"] = state["host"]
            if state and state.get("phase") in ("Running", "Pending") and node:
                node.pop("retry", None)
                node.pop("waits", None)
            if state and state.get("phase") == "Running":
                up = True
                batch.setdefault("running_since", request.stamp())
            else:
                batch.pop("running_since", None)
            batch["phase"] = request.clipped(phase, 200)
            if state is None:
                self.ended(record, batch, "spur has no such batch", None)
                self.save(record, bump=not self.flying(record))
                over = "a batch is over"
                continue
            if state["phase"] == "Lost":
                lost = state.get("message") or "no node"
                continue
            if state["phase"] == "Pending":
                continue
            tail = spur.log(name, state, 50)
            done = [found for line in tail if (found := DONE.fullmatch(line.rstrip()))]
            error = [found for line in tail if (found := ERROR.fullmatch(line.rstrip()))]
            why, returned = None, None
            if done:
                why = "the worker ended"
                try:
                    returned = self.collect(spur, name, batch["batch"], int(done[-1].group(2)) + 4000)
                except (ValueError, OSError) as failure:
                    why = f"its output could not be read: {failure}"
            elif error:
                why = error[-1].group(1)
            elif state["phase"] in OVER:
                why = f"its container ended without its output: {phase}"
            elif request.now() > datetime.fromisoformat(batch["running_since"]) + OVERTIME + timedelta(
                minutes=int(batch["timeout_minutes"])
            ):
                why = f"it ran past its time limit of {batch['timeout_minutes']} minutes"
            if why:
                self.ended(record, batch, why, returned)
                self.save(record, bump=not self.flying(record))
                try:
                    spur.delete(name)
                except RuntimeError as failure:
                    batch["ended"] = request.clipped(f"{why}; {failure}", 300)
                over = "a batch is over"
        if node:
            seen, node["seen"] = node.get("seen"), request.stamp() if up else None
            if up and seen:
                held = (request.now() - datetime.fromisoformat(seen)).total_seconds() / 60
                node["used_minutes"] = round(node.get("used_minutes", 0) + held, 2)
        live = self.live(record)
        if lost and live and not (record.get("node") or {}).get("lost"):
            node = record.setdefault(
                "node", {"jobs": 0, "since": request.stamp(), "host": None, "lost": None, "used_minutes": 0}
            )
            again = node.pop("retry", None)
            node.pop("waits", None)
            if (lost in EXPECTED or again) and self.running(record["issue"]) >= self.limits["max_nodes"]:
                node.update(retry=True, waits=True)
                over = WAITS
            elif lost in EXPECTED or again:
                if node.get("used_minutes", 0) > self.limits["node_hours"] * 60:
                    for batch in live:
                        try:
                            spur.delete(batch["name"])
                        except RuntimeError:
                            pass
                        self.ended(record, batch, "the request's node time is used up", None, quiet=True)
                    self.ask_owner(
                        record,
                        f"The request held a node for {self.limits['node_hours']} hours (`limits.node_hours`), "
                        "and its batches were ended. Label the issue `shepherd` again to go on.",
                    )
                    over = "the request's node time is used up"
                else:
                    try:
                        taken = spur.node(key, self.node_payload())
                    except Unreached:
                        raise
                    except (ValueError, RuntimeError, OSError) as error:
                        node["lost"] = request.clipped(f"spur did not take its node: {error}", 300)
                        self.ask_doctor(
                            record,
                            f"The request's node was not submitted ({node['lost']}). Its batches stay queued.",
                        )
                        over = "the node was not submitted"
                    else:
                        if taken.get("new"):
                            node.update(
                                jobs=node["jobs"] + 1, at=request.stamp(), job=taken.get("job"), host=None
                            )
                            for batch in live:
                                state = spur.state(batch["name"]) or {}
                                batch["phase"] = request.clipped(
                                    " ".join(filter(None, [state.get("phase"), state.get("message")])), 200
                                )
                            self.save(record, bump=not self.flying(record))
            else:
                node["lost"] = lost
                self.ask_doctor(
                    record,
                    f"The request's node was lost (spur: {lost}) with {len(live)} of its batches unfinished. "
                    "They stay queued, and go on from what they wrote once the doctor or a member lets "
                    "the request go on.",
                )
                over = "the node was lost"
        if not live and not record.get("asked"):
            over = over or "nothing is queued"
            over_for_good = record.get("closed_at") or record.get("stopped_at")
            if record.get("node") and (
                over_for_good or record["status"] in (*request.STOPPED, "idle", "done")
            ):
                try:
                    spur.drop(key) if over_for_good else spur.release(key)
                except (ValueError, RuntimeError, OSError) as error:
                    print(f"the node was not given up: {error}", file=sys.stderr)
                else:
                    if over_for_good:
                        del record["node"]
            if record.get("stopped_at") and not record.get("closed_at") and "stopping" not in record["todo"]:
                self.due(record, "stopping")
        elif not over and record["batches"]:
            due = "pulls" in record["todo"]
            try:
                self.observe_pulls(record, self.pull_requests())
            except subprocess.CalledProcessError as error:
                print(f"the pull requests were not listed: {(error.stderr or '')[:300]}", file=sys.stderr)
            if not due and "pulls" in record["todo"]:
                over = "a pull request changed"
        return over

    def submit(self, record, batch, spur):
        over = None
        try:
            spur.create(self.payload(record, batch))
        except Unreached:
            raise
        except (ValueError, RuntimeError, OSError, KeyError, subprocess.CalledProcessError) as error:
            if not ("exists" in str(error) and spur.state(batch["name"])):
                self.ended(record, batch, f"its job was not submitted: {error}", None)
                over = "a batch was not submitted"
        del batch["unsent"]
        self.save(record, bump=not self.flying(record))
        return over

    @staticmethod
    def looked(record):
        seen = record.get("looking_at")
        return bool(seen and request.now() < datetime.fromisoformat(seen) + LOOKING)

    def after(self, issue, failed, node=True):
        record = self.load(issue)
        if record is None:
            return {"node": False, "doctor": False, "foreman": False}
        if failed and record["status"] not in request.STOPPED and self.queued(record):
            self.ask_doctor(
                record,
                f"The job that waits for the request's batches failed (workflow run {self.run}). The batches "
                "stay queued on their node.",
            )
        if record.get("stopped_at") and not record.get("closed_at") and not self.queued(record):
            self.due(record, "stopping")
        doctor = self.doctor_due(record)
        if doctor:
            record["doctor_at"] = request.stamp()
        self.save(record, bump=False)
        self.publish()
        record = self.load(issue)
        held = record.get("node") or {}
        lost = bool(held.get("lost") or held.get("waits"))
        looked = not node and self.looked(record)
        left = self.left(record, since=record.get("looking_at")) if node else self.left(record)
        goes = left or (
            bool(self.queued(record))
            and not (lost or failed or looked)
            and record["status"] not in request.STOPPED
        )
        if node or left:
            record["looking_at"] = request.stamp() if goes else None
            self.save(record, bump=False)
        return {
            "node": goes,
            "doctor": doctor,
            "foreman": bool(self.tasks(record)) or self.shepherd.wakes(),
        }

    def left(self, record, since=None):
        ended = max(filter(None, [record.get("closed_at"), record.get("stopped_at")]), default=None)
        if not ended or not (record.get("node") or self.queued(record)):
            return False
        if since:
            return datetime.fromisoformat(ended) >= datetime.fromisoformat(since)
        return not self.looked(record)

    def collect(self, spur, name, batch, lines):
        target = self.work / "batches" / batch
        shutil.rmtree(target, ignore_errors=True)
        with tempfile.NamedTemporaryFile("w", suffix=".log") as log:
            log.write("\n".join(spur.log(name, spur.state(name) or {}, lines)))
            log.flush()
            campaign_io.unpack(log.name, target)
        return target
