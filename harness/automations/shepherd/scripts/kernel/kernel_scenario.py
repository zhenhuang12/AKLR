"""The kernel scenario: its targets, how they share GPU nodes, and its report."""

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.github import as_code
from common.scenario import Outcome, Scenario, Target
from kernel.schema_file import CODE, SchemaFile

NODE_DEVICES = 8
MAX_HOURS = 12
BACKENDS = ("flydsl", "triton", "gluon", "tlx")
FILE = re.compile(r"aklr/plugins/[\w/-]+\.json", re.ASCII)
NAME = re.compile(r"\w+", re.ASCII)
SIMULATED_OUTCOMES = (*(outcome.value for outcome in Outcome), "unmet")


def check_files(target):
    """Raise ValueError when the target's files in the code under work cannot start a campaign or a measurement."""
    for path in target.measure or ():
        file = SchemaFile(path)
        if not file.has_kernel:
            raise ValueError(f"target {target.id}: {path} has no kernel to measure")
        check_ranks(target, file)
    if target.schema:
        file = SchemaFile.find(target.schema)
        check_ranks(target, file)
        check_schema(target, file)


def check_ranks(target, file):
    if target.ranks < file.ranks:
        raise ValueError(
            f"target {target.id}: {file.path} runs on {file.ranks} GPUs, ranks is {target.ranks}"
        )


def check_schema(target, file):
    task = file.task(target.points, target.backend)
    if target.points and len(task["workloads"]) != len(target.points):
        raise ValueError(f"target {target.id}: {target.schema} has no Point for some of {target.points}")
    start = SchemaFile.find_start(target)
    if start is None:
        path = (CODE / target.starting_kernel).resolve()
        kernel = path / "kernel.py" if path.is_dir() else path
        if not path.is_relative_to(CODE) or not kernel.is_file():
            raise ValueError(f"target {target.id} starting_kernel is not in AKLR: {target.starting_kernel}")
    elif start.has_kernel:
        if not start.can_start(target.backend):
            raise ValueError(
                f"target {target.id}: {target.backend} cannot start from the kernel of {start.path},"
                f" {start.kernel['language']} with the entry point {start.kernel['entry_point']}:"
                " name its backend, or a starting_kernel"
            )
    elif target.starting_kernel:
        raise ValueError(f"target {target.id} starting_kernel has no kernel: {target.starting_kernel}")
    elif task["op_type"] != "gemm" or not set(task["inputs"]) <= {"a", "b", "bias"}:
        # forge_task has a starting kernel of its own only for these.
        raise ValueError(f"target {target.id} needs a starting_kernel: {target.schema} is not a plain GEMM")


def is_schema(value):
    return isinstance(value, str) and bool(NAME.fullmatch(value) or FILE.fullmatch(value))


def is_list_of_files(value):
    if not isinstance(value, list) or not all(
        isinstance(path, str) and FILE.fullmatch(path) for path in value
    ):
        return False
    return 0 < len(set(value)) == len(value)


def is_list_of_points(value):
    if not isinstance(value, list) or not all(isinstance(point, dict) for point in value):
        return False
    distinct = {json.dumps(point, sort_keys=True) for point in value}
    return 0 < len(distinct) == len(value)


@dataclass(frozen=True, kw_only=True)
class KernelTarget(Target):
    # The AKLR schema to write a kernel for: its file, or its name for the one without a kernel.
    schema: str = ""
    # Instead of a schema: committed kernel files to measure only, without an agent.
    measure: list | None = None
    # The Points of the schema to write the kernel for, by their axes. None: all of them.
    points: list | None = None
    backend: str = "flydsl"
    # The kernel to start from, in the repository: a schema file that holds one, a kernel.py or its directory. None: the
    # schema's own, or torch for a plain GEMM.
    starting_kernel: str | None = None
    # The GPUs the target uses on one node.
    ranks: int = 1
    # The time limit of the optimization loop, or of the measurement.
    hours: float = MAX_HOURS
    # The speedup over the baseline that every Point must reach. None: optimize until no direction is left.
    speedup: float | None = None
    # Ends the target this way on a test worker, without a schema, an agent or a kernel.
    simulate: str | None = None

    def validate(self):
        super().validate()
        if self.simulate is not None:
            self._check(self.simulate in SIMULATED_OUTCOMES, "simulate", f"one of {SIMULATED_OUTCOMES}")
        elif self.measure is not None:
            self._check(
                is_list_of_files(self.measure) and not self.schema,
                "measure",
                "distinct kernel files, without a schema",
            )
        else:
            self._check(is_schema(self.schema), "schema", "a name or a file")
        self._check(
            self.starting_kernel is None or isinstance(self.starting_kernel, str),
            "starting_kernel",
            "a path in the repository, or null",
        )
        self._check(self.points is None or is_list_of_points(self.points), "points", "distinct axes, or null")
        self._check(self.backend in BACKENDS, "backend", f"one of {BACKENDS}")
        self._check(
            type(self.ranks) is int and 1 <= self.ranks <= NODE_DEVICES,
            "ranks",
            f"an integer from 1 to {NODE_DEVICES}",
        )
        self._check(
            type(self.hours) in (int, float) and 1 <= self.hours <= MAX_HOURS,
            "hours",
            f"from 1 to {MAX_HOURS}",
        )
        self._check(
            self.speedup is None or (type(self.speedup) in (int, float) and 1 <= self.speedup < 100),
            "speedup",
            "a factor from 1, or null",
        )

    def _check(self, is_valid, name, expected):
        if not is_valid:
            raise ValueError(f"target {self.id} {name} must be {expected}: {getattr(self, name)!r}")


class KernelScenario(Scenario):
    title = "Kernel campaign report"
    worker_workflow = "kernel-campaign"
    target_type = KernelTarget

    @property
    def notice(self):
        branch = os.environ.get("CODE_BRANCH")
        if not branch:
            return ""
        return f"The code under work is {as_code(branch)} at {as_code(os.environ['CODE_COMMIT'])}."

    def group_targets(self, targets):
        """Fill one node after the other, in the order of the targets.

        Where a runner with a single GPU exists, a target that needs no more has a job of its own on it.
        """
        for target in targets:
            if target.simulate is None:
                check_files(target)
        has_single_gpu_runner = bool(os.environ.get("SINGLE_GPU_RUNNER"))
        alone = [target for target in targets if has_single_gpu_runner and target.ranks == 1]
        nodes = []
        for target in targets:
            if target in alone:
                continue
            if not nodes or sum(other.ranks for other in nodes[-1]) + target.ranks > NODE_DEVICES:
                nodes.append([])
            nodes[-1].append(target)
        return nodes + [[target] for target in alone]

    def report_columns(self, target, result):
        details = result.details if result else {}
        speedups = [point["speedup"] for point in details.get("points", []) if point["speedup"]]
        return {
            "Schema": describe_schema(target),
            "Points": len(target.points) if target.points else "all",
            "Goal": describe_goal(target),
            "Slowest / fastest Point": f"{min(speedups):.3f}x / {max(speedups):.3f}x" if speedups else "-",
            "Why it ended": as_code(details.get("reason") or "-"),
        }

    def report_details(self, target, result):
        """Every Point's accuracy and speedups from the independent validation, and why it rejected a measured kernel."""
        details = result.details if result else {}
        points = [
            {
                "Target": target.id,
                "Kernel": as_code(point["kernel"]),
                "Point": as_code(json.dumps(point["axes"])),
                "Verdict": point["accuracy"],
                "Over the baseline": format_speedup(point["speedup"]),
                "Over the served kernel": format_speedup(point["over_served"]),
            }
            for point in details.get("points", [])
        ]
        rejections = [
            {
                "Target": target.id,
                "Kernel": as_code(path),
                "Point": "all",
                "Verdict": as_code(reason),
                "Over the baseline": "-",
                "Over the served kernel": "-",
            }
            for path, reason in details.get("rejections", {}).items()
        ]
        return points + rejections


def describe_schema(target):
    if target.simulate:
        return "simulated, no kernel"
    if target.measure:
        return f"{len(target.measure)} kernel files"
    return as_code(target.schema)


def describe_goal(target):
    if target.measure:
        return "measured"
    return f"every Point {target.speedup}x" if target.speedup else "as fast as possible"


def format_speedup(speedup):
    return f"{speedup:.3f}x" if speedup else "-"


if __name__ == "__main__":
    KernelScenario().main()
