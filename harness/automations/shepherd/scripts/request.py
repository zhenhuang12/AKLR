"""A request: its record on disk and its status. A playbook keeps its own fields in the same record."""

import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

VERSION = 3
STATUSES = ("queued", "running", "needs-doctor", "needs-owner", "idle", "done")
STOPPED = ("needs-doctor", "needs-owner")
PASS = timedelta(minutes=120)
DOCTOR = timedelta(hours=1)


def now():
    return datetime.now(timezone.utc)


def stamp(time=None):
    return (time or now()).isoformat(timespec="seconds")


def instant(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def clipped(value, limit):
    return value[:limit] if isinstance(value, str) else ""


def number(value):
    return isinstance(value, int | float) and not isinstance(value, bool)


class Requests:
    """Records and status. fresh, lifted and busy are the playbooks' hooks (dispatch.py)."""

    # Records.

    @contextmanager
    def locked(self):
        self.state.mkdir(parents=True, exist_ok=True)
        with open(self.state / ".lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def load(self, issue):
        path = self.state / "requests" / f"{int(issue)}.json"
        record = json.loads(path.read_text()) if path.is_file() else {}
        return record if record.get("version") == VERSION else None

    def records(self):
        paths = sorted((self.state / "requests").glob("*.json"), key=lambda path: int(path.stem))
        return [record for path in paths if (record := self.load(path.stem))]

    def save(self, record, bump=True):
        if bump:
            record["rev"] += 1
        directory = self.state / "requests"
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / f".{record['issue']}.tmp"
        temporary.write_text(json.dumps(record, indent=1))
        os.replace(temporary, directory / f"{record['issue']}.json")

    def flying(self, record):
        held = record.get("pass")
        if held and now() < datetime.fromisoformat(held["at"]) + PASS:
            return held
        return None

    # Status.

    @staticmethod
    def due(record, why):
        record["todo"] = sorted({*record["todo"], why})

    @staticmethod
    def doctor_due(record):
        if record["status"] != "needs-doctor" or "stopped" not in record["todo"]:
            return False
        started = record.get("doctor_at")
        return not started or now() > datetime.fromisoformat(started) + DOCTOR

    @staticmethod
    def tasks(record):
        return [why for why in record["todo"] if why != "stopped"]

    def ask_owner(self, record, alert):
        record.update(status="needs-owner", alert=alert)

    def ask_doctor(self, record, alert):
        if record.get("doctored", 0) >= self.doctor_retries:
            return self.ask_owner(
                record, alert + f" The doctor already retried this request {record['doctored']} times."
            )
        record.update(status="needs-doctor", alert=alert)
        self.due(record, "stopped")

    def refresh(self, record):
        busy = self.busy(record)
        if record["status"] != "needs-doctor":
            record["todo"] = self.tasks(record)
            record.pop("doctor_at", None)
        if record.get("closed_at"):
            record["status"] = "done"
        elif busy and record["status"] in ("queued", "idle"):
            record["status"] = "running"
        elif not busy and record["status"] == "running":
            record["status"] = "queued"

    # Entering a request.

    def freeze(self, event):
        issue = event["issue"]
        number, body = int(issue["number"]), issue.get("body") or ""
        if issue.get("state") == "closed":
            return {"issue": number, "frozen": False, "why": "the issue is closed"}
        if not body.strip():
            return {"issue": number, "frozen": False, "why": "the issue is empty"}
        sha = hashlib.sha256(body.encode()).hexdigest()
        fresh = {
            "frozen": {"text": body, "by": event["sender"]["login"], "at": stamp(), "sha256": sha},
            "status": "queued",
            "message": "",
            "alert": None,
            "stopped_at": None,
            "closed_at": None,
            "unanswered": 0,
            "doctored": 0,
        }
        record = self.load(number)
        if record is None:
            record = {"version": VERSION, "issue": number, "rev": 0, **fresh}
            record.update(todo=["new"], playbook=None, comment=None, returned_by=[])
            self.fresh(record, "new")
        elif record.get("closed_at") or sha != record["frozen"]["sha256"]:
            record.update(fresh)
            record["todo"] = ["replaced"]
            self.fresh(record, "replaced")
            record.pop("doctor_at", None)
        elif record["status"] in (*STOPPED, "idle"):
            record.update(status="queued", alert=None, unanswered=0, doctored=0)
            record["todo"] = sorted({*record["todo"], "resumed"} - {"stopped"})
            self.fresh(record, "resumed")
            record.pop("doctor_at", None)
            self.lift(record)
        else:
            return {"issue": number, "frozen": False, "why": "the request is already frozen from this text"}
        self.save(record)
        return {"issue": number, "frozen": True, "why": record["todo"]}

    def lift(self, record):
        self.lifted(record)
        self.refresh(record)

    def stop(self, event):
        record = self.load(event["issue"]["number"])
        if record is None or record.get("stopped_at") or record.get("closed_at"):
            return {"stopped": False}
        record["stopped_at"] = stamp()
        self.save(record)
        return {"stopped": True}
