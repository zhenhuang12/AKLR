"""The kernel playbook's gate: the rows it allows, the targets it is held to on main, the specs of a target's
campaigns, and how often a target missed its gate (its reworks)."""

import json
import re
import subprocess

import dispatch
import request

NAME = "optimize-and-deliver-kernels"
# The rows the gate allows and its default row, checked by Gate.gate below; the prompt describes them.
KERNEL_GATE = {
    "playbook": NAME,
    "rows": {"performance": {"speedup": ["at_least"], "geomean_speedup": ["at_least"]}},
    "default": {"kind": "performance", "metric": "speedup", "op": "at_least", "value": 1.05},
}
SCHEMA_PATH = re.compile(r"aklr(?:/[A-Za-z0-9_-]+)+/impls(?:/[A-Za-z0-9_-]+){2}/[A-Za-z0-9_-]+\.json")
SPEC_FIELDS = {"target", "mode", "backend", "loop_hours", "max_rounds", "model"}
DELIVERED = ("delivered", "delivered-below-gate")
MISSED = ("below-gate", "delivered-below-gate", "no-gain", "rejected")
SUFFICIENT = ("gate", "plateau", "rounds", "hours")


class Spent(ValueError):
    pass


class Gate:
    def target(self, target, main_sha):
        if not isinstance(target, dict) or target.keys() - {"schema", "points"}:
            raise ValueError("a target is {schema, points}")
        schema, points = target.get("schema"), target.get("points")
        if not isinstance(schema, str) or not SCHEMA_PATH.fullmatch(schema):
            raise ValueError(f"not a schema path: {schema!r}")
        if points is not None and not (
            isinstance(points, list) and points and all(isinstance(p, dict) for p in points)
        ):
            raise ValueError("target.points is null or a list of workload axes")
        try:
            dispatch.gh("api", f"repos/{self.repository}/contents/{schema}?ref={main_sha}", "--jq", ".sha")
        except subprocess.CalledProcessError:
            raise ValueError(f"{schema} is not on main at {main_sha[:12]}") from None
        return self.normal(target)

    @staticmethod
    def normal(target):
        points = target.get("points")
        if isinstance(points, list):
            points = sorted(points, key=lambda point: json.dumps(point, sort_keys=True))
        return {"schema": target.get("schema"), "points": points}

    @staticmethod
    def misses(record, target):
        if not isinstance(target, dict):
            return 0
        target = Gate.normal(target)
        return sum(
            campaign["spec"]["target"] == target
            and (campaign.get("outcome") or campaign.get("proposed")) in MISSED
            and campaign.get("ended_by") in SUFFICIENT
            for batch in record["batches"][record["batches_base"] :]
            for campaign in batch["campaigns"]
        )

    def gate(self, record, gate, main_sha):
        if gate.keys() - {"targets", "rows", "budget"}:
            return ["a gate holds only targets, rows and budget"]
        problems, name = [], record.get("playbook")
        if name != KERNEL_GATE["playbook"]:
            return [f"the playbook {name} has no gate"]
        declared = KERNEL_GATE["rows"]
        rows = gate.get("rows")
        if not isinstance(rows, list) or not rows:
            problems.append(
                f"rows is a list of one row or more (no goal stated: {json.dumps(KERNEL_GATE['default'])})"
            )
        for row in rows if isinstance(rows, list) else []:
            if not isinstance(row, dict) or set(row) != {"kind", "metric", "op", "value"}:
                problems.append("a row is {kind, metric, op, value} and nothing else")
                continue
            kind, metric, op = (str(row[key]) for key in ("kind", "metric", "op"))
            ops = (declared.get(kind) or {}).get(metric)
            if ops is None:
                offered = [f"{k} {m}" for k, metrics in declared.items() for m in metrics]
                problems.append(f"{kind} {metric} is not a metric {name} declares: {', '.join(offered)}")
            elif op not in ops:
                problems.append(f"{op!r} is not an op of {kind} {metric}: {', '.join(ops)}")
            if not request.number(row["value"]) or row["value"] <= 0:
                problems.append(f"the value of {kind} {metric} is a positive number")
        targets = gate.get("targets")
        if not isinstance(targets, list) or not 0 < len(targets) <= 200:
            problems.append("targets is a list of 1 to 200 targets")
        for target in targets if isinstance(targets, list) else []:
            try:
                self.target(target, main_sha)
            except ValueError as error:
                problems.append(str(error))
        budget = gate.get("budget", {})
        if not isinstance(budget, dict) or budget.keys() - {"max_batches", "loop_hours"}:
            return [*problems, "a budget holds only max_batches and loop_hours"]
        for key, value in budget.items():
            low, high = self.ranges[key].get("min", 1), self.ranges[key]["max"]
            whole = key == "max_batches"
            if (
                not request.number(value)
                or (whole and not isinstance(value, int))
                or not low <= value <= high
            ):
                kind = "a whole number" if whole else "a number"
                problems.append(f"budget {key} is {kind} from {low} to {high} (RESOURCES.md request.{key})")
        return problems

    def spec(self, given, record, main_sha):
        if not isinstance(given, dict) or given.keys() - SPEC_FIELDS:
            raise ValueError(f"a spec holds only {sorted(SPEC_FIELDS)}")
        target = self.target(given.get("target"), main_sha)
        schema, points = target["schema"], target["points"]
        if not any(kept["schema"] == schema for kept in record["gate"]["targets"]):
            raise ValueError(f"{schema} is not a target of the gate")
        missed, reworks = self.misses(record, target), self.limits["reworks"]
        if missed > reworks:
            where = f" (Points {json.dumps(points)})" if points else ""
            raise Spent(
                f"{schema}{where} missed its gate {missed} times, and a target is reworked at most {reworks} "
                "times (RESOURCES.md limits.reworks)"
            )
        mode = given.get("mode")
        if mode not in ("new", "reoptimize"):
            raise ValueError("a spec's mode is new or reoptimize")
        backend = given.get("backend", schema.split("/")[-3])
        if backend not in self.ranges["backends"]:
            raise ValueError(f"backend {backend!r} is not one of {self.ranges['backends']}")
        model = given.get("model", self.ranges["models"][0])
        if model not in self.ranges["models"]:
            raise ValueError(f"model {model!r} is not one of {self.ranges['models']}")
        default = record["limits"].get("loop_hours", self.ranges["loop_hours"]["default"])
        hours = given.get("loop_hours", default)
        if (
            isinstance(hours, bool)
            or not isinstance(hours, int | float)
            or not self.ranges["loop_hours"]["min"] <= hours <= self.ranges["loop_hours"]["max"]
        ):
            raise ValueError(
                f"loop_hours is at least {self.ranges['loop_hours']['min']} and at most {self.ranges['loop_hours']['max']}"
            )
        rounds = given.get("max_rounds")
        if rounds is not None and (isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1):
            raise ValueError("max_rounds is a whole number of rounds, 1 or more")
        return {
            "target": {"schema": schema, "points": points},
            "mode": mode,
            "backend": backend,
            "loop_hours": hours,
            **({"max_rounds": rounds} if rounds is not None else {}),
            "model": model,
            "gate": record["gate"]["rows"],
            "plateau_rounds": self.limits["plateau_rounds"],
            "start_from": self.start_from(record, target),
        }

    @staticmethod
    def start_from(record, target):
        start = None
        for batch in record["batches"][record["batches_base"] :]:
            for campaign in batch["campaigns"]:
                kept = (campaign.get("outcome") or campaign.get("proposed")) in (
                    "below-gate",
                    "delivered-below-gate",
                )
                if campaign["spec"]["target"] == target and campaign.get("stage") == "validated" and kept:
                    start = {"id": campaign["id"], "main_sha": batch["main_sha"]}
        return start
