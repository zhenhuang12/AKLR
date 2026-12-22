"""The kernel scenario: its targets, how they share GPU nodes, and its report. A test worker stands in for each job."""

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.scenario import Outcome, Scenario, Target

NODE_DEVICES = 8
TEST_OUTCOMES = (*(outcome.value for outcome in Outcome), "unmet")


@dataclass(frozen=True, kw_only=True)
class KernelTarget(Target):
    # The GPUs the target uses on one node.
    ranks: int = 1
    # How the test worker ends the target.
    outcome: str = "success"

    def validate(self):
        super().validate()
        if type(self.ranks) is not int or not 1 <= self.ranks <= NODE_DEVICES:
            raise ValueError(
                f"target {self.id} ranks must be an integer from 1 to {NODE_DEVICES}: {self.ranks!r}"
            )
        if self.outcome not in TEST_OUTCOMES:
            raise ValueError(f"target {self.id} outcome must be one of {TEST_OUTCOMES}: {self.outcome!r}")


class KernelScenario(Scenario):
    title = "Kernel campaign report (simulation)"
    worker_workflow = "kernel-campaign"
    notice = (
        "Simulation only: a test worker stood in for each kernel job on a real GPU runner. "
        "No kernel was validated."
    )
    target_type = KernelTarget

    def group_targets(self, targets):
        """Fill one node after the other, in the order of the targets."""
        groups = [[]]
        for target in targets:
            used_devices = sum(other.ranks for other in groups[-1])
            if used_devices + target.ranks > NODE_DEVICES:
                groups.append([])
            groups[-1].append(target)
        return groups

    def report_columns(self, target, result):
        devices = result.details.get("devices", []) if result else []
        return {"Ranks": target.ranks, "Devices": ",".join(map(str, devices)) or "-"}


if __name__ == "__main__":
    KernelScenario().main()
