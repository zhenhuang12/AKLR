"""The inference scenario: one end-to-end step of a request, how it is checked, and its report."""

import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.github import as_code
from common.scenario import Scenario, Target
from inference.decision import METRICS
from inference.workload_cli import show_workload

# One id for every end-to-end step, so that a request never has two at once.
TARGET_ID = "e2e"
MODES = ("round", "acceptance")
DECISIONS = {True: "kept", False: "dropped", None: "-"}
ACCURACY_CONFIG = Path(__file__).resolve().parents[5] / "benchmarks/accuracy/accuracy.yaml"


@dataclass(frozen=True, kw_only=True)
class InferenceTarget(Target):
    # <model>/<target>/<framework>/<workload>, as benchmarks/e2e_perf/e2e.yaml defines it.
    workload: str
    concurrency: int
    mode: str = "round"
    # What to improve. The other metrics must not get worse.
    metric: str = METRICS[0]
    # The gain to reach over the original baseline, 0.1 for 10%. None: as much as possible.
    goal: float | None = None
    # The end-to-end gain that `hotspots.py estimate` expects of this round's kernels.
    estimate: float | None = None
    # What the requester allows to change: {"arguments" | "env": {name: [values]}}.
    granted: dict = field(default_factory=dict)
    # The allowed settings to test in this round, each as {"arguments" | "env": {name: value}}.
    settings: list = field(default_factory=list)
    # Runs without a GPU, on kernels made up here: each one's gain by name, null for one that is not served.
    simulate: dict | None = None

    def validate(self):
        super().validate()
        self._check(self.id == TARGET_ID, "id", TARGET_ID)
        is_workload = isinstance(self.workload, str) and self.workload.count("/") == 3
        self._check(is_workload, "workload", "<model>/<target>/<framework>/<workload>")
        self._check(
            type(self.concurrency) is int and self.concurrency > 0, "concurrency", "a positive integer"
        )
        self._check(self.mode in MODES, "mode", f"one of {MODES}")
        self._check(self.metric in METRICS, "metric", f"one of {METRICS}")
        self._check(self.goal is None or is_fraction(self.goal), "goal", "a fraction such as 0.1, or null")
        self._check(self.estimate is None or is_fraction(self.estimate), "estimate", "a fraction, or null")
        self._check(
            all(map(self._is_granted, self.settings)), "settings", "single settings that `granted` allows"
        )
        self._check(self.mode == "round" or not self.settings, "settings", "empty for acceptance")
        gains = self.simulate.values() if isinstance(self.simulate, dict) else [self.simulate]
        self._check(
            all(gain is None or is_fraction(gain) for gain in gains), "simulate", "gains by name, or null"
        )

    def _is_granted(self, setting):
        changes = [
            value in self.granted.get(section, {}).get(name, [])
            for section, values in setting.items()
            for name, value in values.items()
        ]
        return changes == [True]

    def _check(self, is_valid, name, expected):
        if not is_valid:
            raise ValueError(f"{name} must be {expected}: {getattr(self, name)!r}")


def is_fraction(value):
    return type(value) in (int, float) and -1 < value < 10


class InferenceScenario(Scenario):
    title = "Inference end-to-end report"
    worker_workflow = "inference-campaign"
    target_type = InferenceTarget

    def group_targets(self, targets):
        if len(targets) != 1:
            raise ValueError("a run has one target")
        (target,) = targets
        if target.simulate is None:
            check_workload(target)
            if target.mode == "acceptance":
                check_accuracy(target)
        return [targets]

    def report_columns(self, target, result):
        details = result.details if result else {}
        return {
            "Round": details.get("round", "-"),
            "Gain": percent(details.get("gain")),
            "Estimated": percent(details.get("estimate")),
            "Total gain": percent(details.get("total_gain")),
            "Goal": percent(target.goal) if target.goal is not None else "as much as possible",
            "Next": as_code(details.get("next") or details.get("reason")),
        }

    def report_details(self, target, result):
        """What was measured: each decision of a round, or each concurrency of the acceptance."""
        return [
            {
                "Measured": as_code(", ".join(trial["tested"])),
                "Decision": DECISIONS[trial["kept"]],
                "Why": as_code(trial["reason"]),
                **{metric: percent(trial["gains"].get(metric)) for metric in METRICS},
            }
            for trial in (result.details.get("trials", []) if result else [])
        ]


def check_workload(target):
    """Raise ValueError when the benchmarks cannot run the target."""
    shown = show_workload(target)
    if shown.returncode:
        raise ValueError(shown.stderr.strip()[-500:])


def check_accuracy(target):
    """Raise ValueError when the accuracy benchmark does not have the target's model."""
    import yaml  # not on every machine that reports

    model, hardware, framework, _ = target.workload.split("/")
    models = yaml.safe_load(ACCURACY_CONFIG.read_text())["models"]
    if framework not in models.get(model, {}).get("targets", {}).get(hardware, {}).get("frameworks", []):
        raise ValueError(f"benchmarks/accuracy/accuracy.yaml has no {model} on {hardware} with {framework}")


def percent(gain):
    """A gain as text. Positive is better, also for a latency."""
    return "-" if gain is None else f"{gain:+.1%}"


if __name__ == "__main__":
    InferenceScenario().main()
