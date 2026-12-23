"""One end-to-end step of a request, without an agent: a round, or final acceptance."""

import json
import socket
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.progress.reporter import ProgressReporter
from common.scenario import Outcome, Result
from inference.decision import METRICS, Comparison, compound, next_step
from inference.inference_scenario import InferenceScenario, percent
from inference.simulation import SimulatedWorkload
from inference.version import PREPARED, Candidate, Version, save_patch
from inference.workload_cli import TRACES, NotMeasured, NotServed, VersionFailed, WorkloadCli, WorkloadError

# How often the baseline is measured to learn the noise, and both versions for final acceptance.
NOISE_REPEATS = 3
# How often both versions are measured again after a first pair that was too close to the noise.
CLOSE_REPEATS = 2
INTERFACES = ["new interfaces"]
# A schema without a kernel needs one, but a campaign may write its kernel in any other.
EXPORT_LANGUAGE = "flydsl"


class Round:
    """Test the new kernels and settings on the accumulated version, keep what passes and profile the result."""

    def __init__(self, target, state, workload):
        self.target = target
        self.state = state
        self.workload = workload
        rounds = state["rounds"]
        self.head = Version(state["version"])
        # What the last round measured. A plugin run may have moved the branch since.
        self.start = self.current = Version(rounds[-1]["commit"]) if rounds else self.head
        self.noise = rounds[0]["noise"] if rounds else None
        self.has_tests = bool(rounds and (state["candidates"] or state["skipped"] or target.settings))
        self.trials = []
        self.gain = 0.0

    def run(self):
        candidates = [Candidate(**candidate) for candidate in self.state["candidates"]]
        baseline = {}
        is_first = self.noise is None
        for skipped in self.state["skipped"]:
            reason = (
                "differs from the measured kernel" if is_first else "another kernel is as fast at every Point"
            )
            self._drop([Candidate(**skipped).name], reason)
        if is_first:
            baseline = self._measure_baseline(candidates)
        else:
            candidates = self.test_interfaces(candidates)
            self._report(f"measuring {len(candidates)} kernels")
            self.test_kernels(candidates)
            self.test_settings()
        details = {**self._summarize(), **baseline}
        is_reached = self.target.goal is not None and details["total_gain"] >= self.target.goal
        is_dropped = self.has_tests and self.current == self.start
        # A version that did not change keeps its trace, and one that reached the goal needs none. The version that
        # missed the final acceptance has none yet.
        if self.state["acceptance"] or not (is_dropped or is_reached):
            self._report("profiling")
            try:
                self.workload.profile(self.current)
                self._save_context(details)
            except WorkloadError as error:
                details["next"] = f"no complete trace: {describe(error)}"
        with tempfile.TemporaryDirectory() as directory:
            self.current.create(Path(directory))
            save_patch(Path(directory, "checkout"), base=self.head.commit)
        is_valid = details["improved"] is not None or not self.has_tests
        return Result(
            target=self.target,
            outcome=Outcome.SUCCESS,
            goal_met=is_valid and not details["next"].startswith("no complete trace"),
            details=details,
        )

    def _measure_baseline(self, candidates):
        """The first round completes the measurements of the committed kernels and the schemas, and changes no kernel.

        The baseline has every committed kernel that qualifies, so none may lack its measurements.
        """
        self.current = self.current.with_kernels(candidates)
        exported = self._export_schemas()
        self._report("measuring the baseline and its noise")
        measured = self.workload.measure(self.current, repeats=NOISE_REPEATS)
        self.noise = {metric: measured[metric]["noise"] for metric in METRICS}
        baseline = {metric: measured[metric]["value"] for metric in METRICS}
        return {"baseline": baseline, **exported}

    def _export_schemas(self):
        """Add the schemas that a kernel for the workload can be written for, where no file has the Points."""
        self._report("checking what AKLR serves and exporting the Points without a schema")
        try:
            schemas = self.workload.export_schemas(self.current, EXPORT_LANGUAGE)
        except NotMeasured:
            raise
        except Exception as error:
            # Whatever else failed, the baseline can be measured.
            print(f"No schemas were added: {describe(error)}", flush=True)
            return {"schemas": {}, "export_failure": describe(error)}
        self.current = self.current.with_schemas(schemas)
        return {"schemas": schemas}

    def test_interfaces(self, kernels):
        """Keep the interfaces that plugin runs committed since the last round unless they cost time by themselves.

        Returns the kernels that are left to test.
        """
        if self.head == self.start:
            return kernels
        self._report("measuring the new interfaces")
        if self._test(self.head, INTERFACES):
            return kernels
        lost = [kernel for kernel in kernels if self.head.has(kernel.op) and not self.start.has(kernel.op)]
        for kernel in lost:
            self._drop([kernel.name], "its interface was dropped")
        return [kernel for kernel in kernels if kernel not in lost]

    def test_kernels(self, kernels, must_gain=False):
        """Keep the kernels together when they are better, else each one that gains by itself. A lone one may be neutral."""
        if not kernels:
            return
        names = [kernel.name for kernel in kernels]
        is_single = len(kernels) == 1
        try:
            new = self.current.with_kernels(kernels)
            is_kept = self._test(
                new, names, confirm=kernels, attempts=2 if is_single else 1, must_gain=must_gain
            )
        except NotServed as error:
            unused = [kernel for kernel in kernels if kernel.path in error.paths]
            self._drop([kernel.name for kernel in unused], "AKLR did not serve it")
            self.test_kernels([kernel for kernel in kernels if kernel not in unused], must_gain)
            return
        if not is_kept and not is_single:
            for kernel in kernels:
                # Small losses, each within the noise, would add up again to what was just refused.
                self.test_kernels([kernel], must_gain=True)

    def _test(self, new, names, confirm=(), attempts=2, must_gain=False):
        """Keep the new version unless it is worse, or fails to run in every attempt. Returns whether it was kept."""
        try:
            comparison = self._compare(new, confirm)
        except VersionFailed as error:
            if attempts > 1:
                return self._test(new, names, confirm, attempts - 1, must_gain)
            self._drop(names, describe(error))
            return False
        if comparison.worse_metrics:
            self._drop(names, f"worse beyond the noise: {', '.join(comparison.worse_metrics)}", comparison)
            return False
        if len(confirm) > 1 and not comparison.is_improved:
            # One that is worse could hide behind the others.
            self._drop(names, "no gain together: measured one by one", comparison)
            return False
        if must_gain and comparison.gain <= 0:
            self._drop(names, "no gain by itself", comparison)
            return False
        self._keep(new, names, comparison)
        return True

    def test_settings(self):
        for setting in self.target.settings:
            self._report(f"measuring {name_of(setting)}")
            self._test_setting(setting)

    def _test_setting(self, setting):
        """A setting is kept only when it is better twice, because it changes what the user deploys."""
        new = self.current.with_setting(setting)
        try:
            comparisons = [self._compare_once(new)]
            if is_better(comparisons[0]):
                comparisons.append(self._compare_once(new))
        except VersionFailed as error:
            self._drop([name_of(setting)], describe(error))
            return
        smallest = min(comparisons, key=lambda comparison: comparison.gain)
        if all(map(is_better, comparisons)):
            self._keep(new, [name_of(setting)], smallest)
        else:
            self._drop([name_of(setting)], "not better beyond the noise in two measurements", comparisons[-1])

    def _compare(self, new, confirm):
        """One pair decides when it is clear of the noise."""
        comparison = self._compare_once(new, confirm=confirm)
        return self._compare_once(new, repeats=CLOSE_REPEATS) if comparison.is_close_to_noise else comparison

    def _compare_once(self, new, **options):
        return compare(self.target.metric, self.workload.measure(self.current, new, **options), self.noise)

    def _keep(self, version, names, comparison):
        self.current = version
        self.gain = compound([self.gain, comparison.gain])
        reason = "better" if comparison.is_improved else "not worse, the gain is within the noise"
        self._record(names, True, reason, comparison)

    def _drop(self, names, reason, comparison=None):
        self._record(names, False, reason, comparison)

    def _record(self, names, kept, reason, comparison):
        gains = comparison.gains if comparison else {}
        self.trials.append({"tested": names, "kept": kept, "reason": reason, "gains": gains})

    def _summarize(self):
        rounds = self.state["rounds"]
        is_measured = any(trial["gains"] for trial in self.trials if trial["tested"] != INTERFACES)
        improved = self.gain > self.noise[self.target.metric] if is_measured else None
        without_improvement = rounds[-1]["rounds_without_improvement"] if rounds else 0
        if improved is not None:
            without_improvement = 0 if improved else without_improvement + 1
        total_gain = compound([self.state["total_gain"], self.gain])
        kept = [name for trial in self.trials if trial["kept"] for name in trial["tested"]]
        return {
            "round": self.state["round"],
            "metric": self.target.metric,
            "goal": self.target.goal,
            "version": self.state["version"],
            "candidates": [*self.state["candidates"], *self.state["skipped"]],
            "trials": self.trials,
            "noise": self.noise,
            "estimate": self.target.estimate,
            "gain": self.gain,
            "total_gain": total_gain,
            "improved": improved,
            "rounds_without_improvement": without_improvement,
            "next": next_step(total_gain, self.target.goal, without_improvement),
            "summary": f"round {self.state['round']}: {', '.join(kept) or 'baseline'} ({percent(self.gain)})",
        }

    def _save_context(self, details):
        """What the diagnosis reads beside the traces."""
        if TRACES.is_dir():
            names = ("metric", "goal", "noise", "gain", "total_gain", "baseline")
            measured = {name: details[name] for name in names if name in details}
            (TRACES / "measured.json").write_text(json.dumps(measured, indent=2))
            if self.state["diagnosis"]:
                (TRACES / "previous_hotspots.json").write_text(json.dumps(self.state["diagnosis"], indent=2))

    def _report(self, activity):
        total = compound([self.state["total_gain"], self.gain])
        ProgressReporter().stage(
            self.target.id, describe_progress(self.state["round"], total, self.target, activity)
        )


class Acceptance:
    """Measure the original baseline against the accumulated version, everywhere, and its accuracy.

    The goal's concurrency decides. The others are only reported.
    """

    def __init__(self, target, state, workload):
        self.target = target
        self.state = state
        self.workload = workload

    def run(self):
        rounds = self.state["rounds"]
        if not rounds:
            raise WorkloadError("the request has no baseline yet")
        baseline, version = Version(rounds[0]["commit"]), Version(self.state["version"])
        progress = ProgressReporter()
        progress.stage(self.target.id, "final acceptance: every concurrency")
        everywhere = self.workload.measure_everywhere(baseline, version)
        progress.stage(self.target.id, "final acceptance: the goal")
        measured = self.workload.measure(baseline, version, repeats=NOISE_REPEATS)
        at_goal = compare(self.target.metric, measured, rounds[0]["noise"])
        progress.stage(self.target.id, "final acceptance: accuracy")
        accuracy = self.workload.accuracy()
        failures = [f"{metric} is worse" for metric in at_goal.worse_metrics]
        if not at_goal.is_improved:
            failures.append("no gain beyond the noise")
        if self.target.goal is not None and at_goal.gain < self.target.goal:
            failures.append(f"{percent(at_goal.gain)} misses the goal of {percent(self.target.goal)}")
        if accuracy != "pass":
            failures.append(f"the accuracy is {accuracy}")
        verdict = [f"not accepted: {'; '.join(failures)}" if failures else "accepted"]
        points = {f"concurrency {self.target.concurrency}, repeated": at_goal}
        for concurrency, metrics in everywhere.items():
            point = compare(self.target.metric, metrics, rounds[0]["noise"])
            points[f"concurrency {concurrency}"] = point
            if point.worse_metrics and concurrency != str(self.target.concurrency):
                verdict.append(f"worse at concurrency {concurrency}: {', '.join(point.worse_metrics)}")
        details = {
            "round": self.state["round"] - 1,
            "metric": self.target.metric,
            "goal": self.target.goal,
            "total_gain": at_goal.gain,
            "accuracy": accuracy,
            "trials": [
                {
                    "tested": [name],
                    "kept": None,
                    "reason": ", ".join(f"{metric} is worse" for metric in point.worse_metrics)
                    or "not worse",
                    "gains": point.gains,
                }
                for name, point in points.items()
            ],
            "next": "; ".join(verdict),
        }
        return Result(target=self.target, outcome=Outcome.SUCCESS, goal_met=not failures, details=details)


def compare(metric, measured, noise):
    """The comparison of a measurement, with the larger of its own noise and the baseline's."""
    return Comparison(
        metric=metric,
        gains={name: measured[name]["gain"] for name in METRICS},
        noise={name: max(noise[name], measured[name]["noise"] or 0) for name in METRICS},
    )


def is_better(comparison):
    return comparison.is_improved and not comparison.worse_metrics


def name_of(setting):
    return ", ".join(f"{name}={value}" for values in setting.values() for name, value in values.items())


def describe(error):
    """The error without the machine's name: the repository may be public."""
    return str(error).replace(socket.gethostname(), "the machine")[-500:]


def describe_progress(round, total_gain, target, activity):
    text = f"round {round}, {percent(total_gain)}"
    if target.goal is not None:
        text += f", {max(target.goal - total_gain, 0):.1%} to the goal"
    return f"{text}: {activity}"


def main():
    targets = InferenceScenario().unfinished_targets()
    if not targets:
        return 0
    (target,) = targets
    state = json.loads((PREPARED / "state.json").read_text())
    with tempfile.TemporaryDirectory(prefix="aklr-inference-") as directory:
        is_simulated = target.simulate is not None
        workload = SimulatedWorkload(target, state) if is_simulated else WorkloadCli(target, Path(directory))
        step = Round if target.mode == "round" else Acceptance
        try:
            result = step(target, state, workload).run()
        except Exception as error:
            print(f"{target.id}: {describe(error)}", flush=True)
            result = Result(target=target, outcome=Outcome.FAILURE, details={"reason": describe(error)})
    result.save()
    if result.outcome.is_final:
        details = result.details
        summary = describe_progress(
            details["round"], details["total_gain"], target, f"next, {details['next']}"
        )
        # The dashboard shows the last stage.
        ProgressReporter().stage(target.id, summary)
    return 0 if result.outcome.is_final else 1


if __name__ == "__main__":
    raise SystemExit(main())
