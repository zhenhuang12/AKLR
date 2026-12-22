"""The fixed rules of an end-to-end round: what is kept, and when the request goes to final acceptance."""

import math
from dataclasses import dataclass

METRICS = ("total_token_throughput", "p90_ttft_ms", "p90_tpot_ms")
# A gain within this many times the noise is measured again before it decides.
CLOSE_TO_NOISE = 2
MAX_ROUNDS_WITHOUT_IMPROVEMENT = 2


@dataclass(frozen=True)
class Comparison:
    """How much better a version is than another in each metric, as a fraction. Negative is worse."""

    metric: str  # the one the goal is about; the others must not get worse
    gains: dict
    noise: dict

    @property
    def gain(self):
        return self.gains[self.metric]

    @property
    def worse_metrics(self):
        return [metric for metric in METRICS if self.gains[metric] < -self.noise[metric]]

    @property
    def is_improved(self):
        return self.gain > self.noise[self.metric]

    @property
    def is_close_to_noise(self):
        return any(
            abs(self.gains[metric]) < CLOSE_TO_NOISE * self.noise[metric]
            for metric in METRICS
            if metric == self.metric or self.gains[metric] < 0
        )


def compound(gains):
    """The gain of improvements made one after the other."""
    return math.prod(1 + gain for gain in gains) - 1


def next_step(total_gain, goal, rounds_without_improvement):
    if goal is not None and total_gain >= goal:
        return "final acceptance: the goal is reached"
    if rounds_without_improvement >= MAX_ROUNDS_WITHOUT_IMPROVEMENT:
        return "final acceptance of the best version: two rounds in a row without improvement"
    return "the next hotspots"
