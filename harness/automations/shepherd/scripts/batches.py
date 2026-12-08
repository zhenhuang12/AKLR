"""The kernel playbook's batches and their campaigns: how many a request may queue, what a returned batch
says of each campaign, the pull requests the campaigns were delivered in."""

import fnmatch
import json
import re
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import campaign_io
import dispatch
import request
from gate import DELIVERED, MISSED, SUFFICIENT, Spent  # noqa: F401

HERE = Path(__file__).resolve().parent
WORKFLOW = HERE.parent / "workflows/optimize-and-deliver-kernels.md"
STAGES = ("started", "prepare", "no-time", "loop", "finalize", "validated")
RAN = ("loop", "finalize", "validated")
MARKER = re.compile(r"shepherd-(campaign|knowledge):\s*(\d+-b\d+-c\d+)")
AUTHOR = "app/aklr-shepherd"


class Batches:
    @staticmethod
    def live(record):
        return [batch for batch in record["batches"] if not batch.get("ended_at")]

    def queued(self, record):
        return len(self.live(record)) + len((record.get("asked") or {}).get("batches") or [])

    def remaining(self, record):
        asked = record["limits"].get("max_batches", self.ranges["max_batches"]["default"])
        used = [
            batch
            for batch in record["batches"][record["batches_base"] :]
            if (not batch.get("ended_at") or any(c.get("stage") in RAN for c in batch["campaigns"]))
            and not (
                batch.get("rework")
                and (
                    not batch.get("ended_at")
                    or any(c.get("ended_by") in SUFFICIENT for c in batch["campaigns"])
                )
            )
        ]
        waiting = [
            batch for batch in (record.get("asked") or {}).get("batches") or [] if not batch.get("rework")
        ]
        return int(asked) - len(used) - len(waiting)

    def batches_left(self, record):
        return max(0, self.remaining(record))

    def held(self, record, rework=False):
        if self.config["mode"] != "run":
            return f"the mode is {self.config['mode']}: no batch is created"
        if record.get("stopped_at"):
            return "the request is stopped"
        if record["status"] in (*request.STOPPED, "done"):
            return f"the request is {record['status']}"
        if self.queued(record) >= self.limits["queued_batches"]:
            return f"the request has {self.queued(record)} batches queued already"
        if self.remaining(record) < (0 if rework else 1):
            if rework and self.remaining(record) < 0:
                return "a rework batch crashed (no loop of it ended by its own rule) and the request has no batch left to run it again"
            return "the request has used its batches"
        if not self.queued(record) and self.running(record["issue"]) >= self.limits["max_nodes"]:
            return f"{self.limits['max_nodes']} requests hold a node already"
        if not self.job.get("model_secret"):
            return "job.model_secret is empty: a batch has no model access"
        return None

    def can_queue(self, record):
        if self.held(record):
            return 0
        return min(self.batches_left(record), self.limits["queued_batches"] - self.queued(record))

    def ended(self, record, batch, why, returned, quiet=False):
        batch["ended"], batch["ended_at"] = request.clipped(why, 300) or "the batch ended", request.stamp()

        def read(path):
            try:
                return json.loads((returned / path).read_text()) if returned else None
            except (OSError, ValueError):
                return None

        stage = (read("batch.json") or {}).get("stage")
        batch["stage"] = stage if stage in ("bootstrap", "campaigns") else None
        import yaml

        front = yaml.safe_load(WORKFLOW.read_text().split("---")[1])
        allowed = front["safe-outputs"]["create-pull-request"]["allowed-files"]
        for campaign in batch["campaigns"] if batch["stage"] == "campaigns" else []:
            result = read(f"{campaign['id']}/result.json")
            if not isinstance(result, dict) or result.get("stage") not in STAGES:
                continue
            campaign["stage"], files = result["stage"], result.get("changed_files")
            campaign["ended_by"] = result.get("ended") if result.get("ended") in campaign_io.ENDINGS else None
            files = [file for file in files if isinstance(file, str)] if isinstance(files, list) else []
            outside = [file for file in files if not any(fnmatch.fnmatch(file, glob) for glob in allowed)]
            if campaign["stage"] == "started":
                campaign.update(outcome="prepare-failed", summary="forge_task prepare failed")
            elif campaign["stage"] in ("prepare", "no-time"):
                campaign.update(outcome="infra-failed", summary="the loop did not start")
            elif outside:
                campaign.update(
                    outcome="rejected", summary=f"changes {outside[0]}, outside the workflow's allowed-files"
                )
            elif campaign["stage"] == "finalize":
                campaign.update(outcome="rejected", summary="the batch's own checks failed")
        for campaign in batch["campaigns"]:
            if not campaign.get("stage") and not campaign.get("outcome"):
                campaign.update(outcome="infra-failed", summary=batch["ended"])
        if record.get("stopped_at") or quiet:
            return
        if not any(campaign.get("stage") in RAN for campaign in batch["campaigns"]):
            where = " in its bootstrap" if batch["stage"] == "bootstrap" else ""
            self.ask_doctor(
                record,
                f"Batch `{batch['name']}` started no optimization loop ({batch['ended']}{where}). Nothing "
                "more is created until the doctor or a member lets the request go on.",
            )
        else:
            self.due(record, "harvest")

    def pull_requests(self):
        search = ("pr", "list", "--repo", self.repository, "--state", "all", "--limit", "200")
        search += (
            "--author",
            AUTHOR,
            "--search",
            '"shepherd-campaign:" OR "shepherd-knowledge:" in:body',
            "--json",
        )
        fields = "number,state,isDraft,body,url,author,isCrossRepository"
        try:
            listed = json.loads(dispatch.gh(*search, f"{fields},statusCheckRollup"))
        except subprocess.CalledProcessError:
            listed = [{**pull, "checks": "?"} for pull in json.loads(dispatch.gh(*search, fields))]
        found = {}
        for pull in listed:
            marker = MARKER.search(pull.get("body") or "")
            ours = (pull.get("author") or {}).get("login") == AUTHOR and pull.get(
                "isCrossRepository"
            ) is False
            if marker and ours:
                rollup = pull.get("statusCheckRollup") or []
                concluded = [check.get("conclusion") or check.get("state") or "" for check in rollup]
                if any(c in ("FAILURE", "ERROR", "TIMED_OUT", "CANCELLED") for c in concluded):
                    checks = "failing"
                elif any(c in ("", "PENDING", "EXPECTED") for c in concluded):
                    checks = "pending"
                else:
                    checks = "passing" if concluded else "none"
                found.setdefault(marker.groups(), {**pull, "checks": pull.get("checks") or checks})
        return found

    def observe_pulls(self, record, pulls):
        changed = False
        label = self.config["publication"].get("ci_gpu_label")
        for batch in record["batches"]:
            for campaign in batch["campaigns"]:
                learned = pulls.get(("knowledge", campaign["id"]))
                if learned and (campaign.get("knowledge_pr"), campaign.get("knowledge_pr_state")) != (
                    learned["number"],
                    learned["state"],
                ):
                    campaign.update(knowledge_pr=learned["number"], knowledge_pr_state=learned["state"])
                    changed = True
                pull = pulls.get(("campaign", campaign["id"]))
                if pull is None:
                    asked = campaign.get("proposed_at")
                    if asked and not campaign.get("outcome"):
                        if request.now() > datetime.fromisoformat(asked) + timedelta(hours=1):
                            campaign.update(outcome="infra-failed", summary="its pull request never appeared")
                            changed = True
                    continue
                if campaign.get("pr") != pull["number"]:
                    campaign.update(pr=pull["number"], pr_url=pull["url"])
                    below = campaign.get("outcome") == "below-gate" and "delivered-below-gate"
                    campaign["outcome"] = campaign.get("proposed") or below or "delivered"
                    if label:
                        dispatch.gh(
                            "api",
                            f"repos/{self.repository}/issues/{pull['number']}/labels",
                            "-f",
                            f"labels[]={label}",
                        )
                    changed = True
                if campaign.get("pr_state") != pull["state"]:
                    if campaign.get("pr_state") == "OPEN":
                        self.due(record, "pulls")
                    campaign["pr_state"] = pull["state"]
                    changed = True
                if (
                    pull["checks"] == "failing"
                    and campaign.get("pr_checks") != "failing"
                    and pull["state"] == "OPEN"
                ):
                    self.due(record, "pulls")
                    changed = True
                campaign.update(pr_draft=pull["isDraft"], pr_checks=pull["checks"])
        return changed

    def attempts(self):
        return [
            {
                "issue": record["issue"],
                "schema": campaign["spec"]["target"]["schema"],
                "points": campaign["spec"]["target"].get("points"),
                "outcome": campaign.get("outcome"),
                "worker": batch.get("worker_sha256"),
                "pr_state": campaign.get("pr_state"),
            }
            for record in self.records()
            for batch in record["batches"]
            for campaign in batch["campaigns"]
        ]

    @staticmethod
    def opened(record):
        return sum(
            (campaign.get("pr_state") == "OPEN") + (campaign.get("knowledge_pr_state") == "OPEN")
            for batch in record["batches"]
            for campaign in batch["campaigns"]
        )

    def ask(self, record, asked, main_sha):
        if asked.keys() - {"campaigns"}:
            raise ValueError("a batch holds only its campaigns' specs: its machine is the script's")
        if not record.get("gate"):
            raise ValueError("the request has no gate yet: a batch runs against one")
        campaigns = asked.get("campaigns")
        if not isinstance(campaigns, list) or not 0 < len(campaigns) <= self.limits["campaigns_per_batch"]:
            raise ValueError(f"a batch holds 1 to {self.limits['campaigns_per_batch']} campaigns")
        rework = all(
            isinstance(given, dict) and self.rounds(record, given.get("target")) for given in campaigns
        )
        why = self.held(record, rework)
        if why:
            raise ValueError(why)
        waiting = (record.get("asked") or {}).get("batches") or []
        opened = sum(self.opened(other) for other in self.records())
        if (
            opened + len(campaigns) + sum(len(batch["campaigns"]) for batch in waiting)
            > self.limits["max_open_prs"]
        ):
            raise ValueError(
                f"{opened} shepherd pull requests are open; the limit is {self.limits['max_open_prs']}"
            )
        specs = [self.spec(given, record, main_sha) for given in campaigns]
        if len({json.dumps(spec["target"], sort_keys=True) for spec in specs}) != len(specs):
            raise ValueError("a batch runs a target once")
        name = f"{record['issue']}-b{len(record['batches']) + len(waiting) + 1}"
        minutes = max(spec["loop_hours"] for spec in specs) * 60 + self.job["overhead_minutes"]
        record.setdefault("asked", {"run": self.run, "at": request.stamp(), "batches": []})["batches"].append(
            {
                "batch": name,
                "main_sha": main_sha,
                "timeout_minutes": int(min(minutes, self.limits["batch_hours"] * 60)),
                "rework": rework,
                "campaigns": [
                    {
                        "id": f"{name}-c{card}",
                        "rework": bool(self.rounds(record, spec["target"])),
                        "spec": {"id": f"{name}-c{card}", "card": card, **spec},
                    }
                    for card, spec in enumerate(specs)
                ],
            }
        )
