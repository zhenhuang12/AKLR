"""The plugin campaign: give one hotspot of a workload an AKLR interface."""

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.github import as_code
from common.scenario import Scenario, Target
from inference.inference_scenario import TARGET_ID, check_workload

LANGUAGES = ("flydsl", "triton", "hip")
SIMULATED_ENDINGS = ("success", "unmet")


@dataclass(frozen=True, kw_only=True)
class PluginTarget(Target):
    workload: str
    concurrency: int
    # The hotspot as the diagnosis wrote it.
    hotspot: dict
    # What earlier tries at the hotspot showed, for the agent.
    findings: str = ""
    # Of the kernel that is to be written for the interface.
    language: str = "flydsl"
    # Ends the target this way, without an agent or a GPU.
    simulate: str | None = None

    def validate(self):
        super().validate()
        if self.id == TARGET_ID:
            raise ValueError(f"the id {TARGET_ID} belongs to the end-to-end step")
        if not isinstance(self.hotspot, dict) or not self.hotspot.get("call_site"):
            raise ValueError("hotspot must be one of the diagnosis, with its call_site")
        if self.language not in LANGUAGES:
            raise ValueError(f"language must be one of {LANGUAGES}: {self.language!r}")
        if self.simulate not in (None, *SIMULATED_ENDINGS):
            raise ValueError(f"simulate must be one of {SIMULATED_ENDINGS}: {self.simulate!r}")


class PluginScenario(Scenario):
    title = "Plugin campaign report"
    worker_workflow = "plugin-campaign"
    target_type = PluginTarget

    def group_targets(self, targets):
        if len(targets) != 1:
            raise ValueError("a run has one target")
        if targets[0].simulate is None:
            check_workload(targets[0])
        return [targets]

    def report_columns(self, target, result):
        details = result.details if result else {}
        return {
            "Hotspot": as_code(target.hotspot["call_site"]),
            "Schemas without a kernel": as_code(", ".join(details.get("schemas", []))),
            "Why it ended": as_code(details.get("reason")),
        }


if __name__ == "__main__":
    PluginScenario().main()
