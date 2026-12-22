"""Measure committed kernels, without an agent. AKLR serves no kernel that has no measurement."""

from common.scenario import Outcome, Result
from kernel.kernel_validator import KernelValidator, save_schema
from kernel.schema_file import SchemaFile


def measure_kernels(target, devices):
    verdicts = KernelValidator(target, devices).measure(target.measure, target.hours)
    rejections = {verdict.path: verdict.rejection for verdict in verdicts if verdict.rejection}
    for verdict in verdicts:
        if not verdict.rejection:
            save_schema("measured", verdict.path, verdict.measured or SchemaFile(verdict.path).text)
    details = {
        "devices": devices,
        "reason": f"AKLR accepted {len(verdicts) - len(rejections)} of {len(verdicts)} kernels",
        "rejections": rejections,
        "points": [point for verdict in verdicts for point in verdict.points],
    }
    if all(verdict.is_judged for verdict in verdicts):
        # The goal is to know the measurements, also of a kernel that is slow or wrong.
        return Result(target=target, outcome=Outcome.SUCCESS, goal_met=True, details=details)
    return Result(target=target, outcome=Outcome.FAILURE, details=details)
