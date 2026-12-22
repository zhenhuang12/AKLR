"""Stands in for workload_cli.py: the gains are given by the target, so that a request can run without a GPU."""

import json
from pathlib import Path

from inference.decision import METRICS, compound
from inference.version import Candidate
from inference.workload_cli import NotServed

NOISE = 0.01
DIAGNOSIS = Path("results/diagnosis/hotspots.json")
HOTSPOT = {
    "id": "simulated",
    "metric": METRICS[0],
    "where": "nowhere",
    "why": "simulated",
    "call_site": "simulated",
    "shapes": [],
    "dtypes": [],
    "calls_per_step": 1,
    "share": 0.2,
    "max_gain": 0.25,
    "confidence": "confirmed",
    "evidence": "simulated",
}


def create_candidates(target, run_id):
    """One kernel for each simulated gain, with files that AKLR would ignore."""
    candidates = [
        Candidate(run_id, f"aklr/plugins/simulated/impls/{name}.json") for name in target["simulate"]
    ]
    for candidate in candidates:
        for kind in ("kernels", "measured"):
            file = candidate.file(kind)
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(json.dumps({"simulated": candidate.name}) + "\n")
    return candidates


class SimulatedWorkload:
    def __init__(self, target, state):
        self.gains = target.simulate
        self.is_acceptance = target.mode == "acceptance"
        self.total_gain = state["total_gain"]

    def measure(self, previous, new=None, *, confirm=(), repeats=1):
        not_served = [kernel.path for kernel in confirm if self.gains[kernel.name] is None]
        if not_served:
            raise NotServed(not_served)
        if new is None:
            gain = None
        elif self.is_acceptance:
            gain = self.total_gain
        else:
            gain = (1 + self._gain(new)) / (1 + self._gain(previous)) - 1
        gains = {**dict.fromkeys(METRICS, None if new is None else 0.0), METRICS[0]: gain}
        return {metric: {"gain": gain, "noise": NOISE, "value": 1.0} for metric, gain in gains.items()}

    def measure_everywhere(self, previous, new):
        return {"1": self.measure(previous, new)}

    def profile(self, version):
        DIAGNOSIS.parent.mkdir(parents=True, exist_ok=True)
        DIAGNOSIS.write_text(json.dumps({"complete": True, "missing": "", "hotspots": [HOTSPOT]}))

    def export_schemas(self, version, language):
        return {}

    def accuracy(self):
        return "pass"

    def _gain(self, version):
        return compound(self.gains[kernel.name] for kernel in version.kernels)
