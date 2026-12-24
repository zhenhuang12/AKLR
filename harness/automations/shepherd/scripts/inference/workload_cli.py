"""The only place that runs AKLR's benchmarks: `python3 -m workload`, and `python3 -m accuracy` for final acceptance."""

import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

from inference.version import MEASURED, PREPARED, SETTINGS, VERSION, StepFailed, run_in_version

# run_on_version.sh puts it there.
TRACELENS = Path("/tmp/tracelens")
TRACES = Path("traces")
NOT_SERVED = 3
SERVER_LOG_LINES = 200


class WorkloadError(RuntimeError):
    """The benchmark has no result, which says nothing about the versions."""


class VersionFailed(WorkloadError):
    """The new version does not run the workload."""


class NotServed(WorkloadError):
    """AKLR serves some of the new kernels to no call, so the versions do not differ in them."""

    def __init__(self, paths):
        super().__init__(f"not served: {', '.join(paths)}")
        self.paths = paths


class NotMeasured(WorkloadError):
    """The workload calls kernels that AKLR does not serve for want of measurements."""

    def __init__(self, contracts):
        super().__init__(f"kernels without measurements: {', '.join(contracts)}")


class WorkloadCli:
    def __init__(self, target, directory):
        self.target = target
        self.directory = directory
        self.runs = 0
        # What export_calls saw last: the calls of AKLR's routes and ops, and how each ended.
        self.calls = {}

    def measure(self, previous, new=None, *, confirm=(), repeats=1):
        """Each metric's `gain`, `noise` and `value` at the request's concurrency, `new` over `previous`.

        `noise` is None with one repetition. Without `new` the gains are None.
        """
        concurrency = ["--concurrency", self.target.concurrency]
        options = [*concurrency, "--repeats", repeats]
        return self._measure(options, previous, new, confirm)[str(self.target.concurrency)]

    def measure_everywhere(self, previous, new):
        """The same, once at every concurrency the workload defines, by concurrency."""
        return self._measure([], previous, new)

    def profile(self, version):
        """Save the traces of the version. An incomplete capture is repeated once."""
        options = ["--concurrency", self.target.concurrency, "--tracelens", TRACELENS]
        try:
            _, out = self._run("profile", options, version)
        except WorkloadError as error:
            print(f"The capture is repeated: {error}", flush=True)
            _, out = self._run("profile", options, version)
        TRACES.mkdir(exist_ok=True)
        shutil.move(out / "traces", TRACES / "traces")
        shutil.copy(out / "manifest.json", TRACES)

    def export_calls(self, version, directory):
        """Record in the directory every call that AKLR sees while the version runs the workload.

        A kernel that is not served because it has no measurements is an error.
        """
        export = {"env": {"AKLR_EXPORT": "1", "AKLR_EXPORT_DIR": str(directory)}}
        _, out = self._run("served", ["--concurrency", self.target.concurrency], version.with_setting(export))
        self.calls = json.loads((out / "served.json").read_text())["A"]
        unmeasured = {
            call["contract"] for call in self.calls["fallbacks"] if call["reason"] == "not_measured"
        }
        if unmeasured:
            raise NotMeasured(sorted(unmeasured))

    def export_schemas(self, version, language, changed=None):
        """Add to VERSION schemas without a kernel for the called Points that no file has. Returns the Points by path.

        `changed` limits them to the ops with one of these files.
        """
        calls, schemas = self.directory / "calls", self.directory / "schemas"
        self.export_calls(version, calls)
        run_in_version("export", "aklr", "export", "--from", calls, "--to", schemas, "--language", language)
        added = {}
        for file in sorted(schemas.rglob("*.json")):
            path = file.relative_to(schemas)
            op = find_op(path.parts[0])
            if changed is None or any(Path(name).is_relative_to(op) for name in changed):
                target = op.parent / path
                (VERSION / target).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, VERSION / target)
                workloads = json.loads(file.read_text())["workloads"]
                added[str(target)] = [workload["axes"] for workload in workloads]
        if added:
            run_in_version("export check", "aklr", "export", "check")
        return added

    def accuracy(self):
        """The verdict of the accuracy benchmark on the accumulated version, `pass` when it holds."""
        # The benchmark serves its reference and the version with one recipe, so it cannot judge a setting.
        if (VERSION / SETTINGS).is_file():
            return "unknown with the kept settings"
        # Its server does not get AKLR_MEASURED_DIR. The measured schemas take the place of the committed ones.
        if (VERSION / MEASURED).is_dir():
            shutil.copytree(VERSION / MEASURED, VERSION, dirs_exist_ok=True)
        plan = (PREPARED / "accuracy").resolve()
        group = group_directory(self.target.workload)
        results, site = (self.directory / f"accuracy-{name}" for name in ("results", "site"))
        env = {**os.environ, "AKLR_EXECUTION_FILE": str(plan / group / "execution.json")}
        options = [
            "--plan",
            plan / group / "plan.json",
            "--out",
            results / group,
            "--work",
            self.directory / "lm-eval",
        ]
        # A failed sweep is an error in the report.
        self._call("accuracy", "sweep", ["--in-container", *options], env=env)
        self._call(
            "accuracy", "report", ["--plan", plan / "manifest.json", "--results", results, "--out", site]
        )
        (verdict,) = json.loads((site / "manifest.json").read_text())["groups"]
        return verdict["status"]

    def _measure(self, options, previous, new, confirm=()):
        versions = [previous] if new is None else [previous, new]
        results, _ = self._run("measure", options, *versions, confirm=confirm)
        return {
            concurrency: {metric: read_metric(result) for metric, result in metrics.items()}
            for concurrency, metrics in results["comparison"].items()
        }

    def _run(self, command, options, *versions, confirm=()):
        """The results of a command on new checkouts of the versions, and its output directory."""
        self.runs += 1
        directory = self.directory / str(self.runs)
        out = directory / "out"
        options = [*options, "--workload", self.target.workload, "--out", out]
        granted = {"arguments": {}, "env": {}}
        for index, version in enumerate(versions):
            is_new = index == 1
            checkout = directory / f"version-{index}"
            checkout.mkdir(parents=True)
            options += ["--version", version.create(checkout, confirm if is_new else ())]
            for section, settings in json.loads((checkout / "grant.json").read_text()).items():
                for name, value in settings.items():
                    granted[section].setdefault(name, []).append(value)
        grant = directory / "grant.json"
        grant.write_text(json.dumps(granted))
        options += ["--grant", grant]
        done = self._call("workload", command, options)
        file = out / "results.json"
        results = json.loads(file.read_text()) if file.is_file() else {}
        if done.returncode:
            print_last_server_log(out)
            raise describe_failure(done, results)
        return results, out

    def _call(self, package, command, options, env=None):
        command = [sys.executable, "-m", package, command, *map(str, options)]
        done = subprocess.run(command, cwd=VERSION / "benchmarks", env=env, stderr=subprocess.PIPE, text=True)
        print(done.stderr or "", file=sys.stderr, flush=True)
        return done


def find_op(name):
    """The directory of the op in VERSION, relative to it."""
    found = [contract.parent for contract in (VERSION / "aklr/plugins").rglob(f"{name}/contract.py")]
    if len(found) != 1:
        raise StepFailed(f"{len(found)} directories under aklr/plugins hold the op {name}")
    return found[0].relative_to(VERSION)


def print_last_server_log(out):
    """The end of the newest server's log, without the machine's name: the repository may be public."""
    logs = sorted(out.rglob("server.log"), key=lambda log: log.stat().st_mtime)
    if logs:
        lines = logs[-1].read_text(errors="replace").splitlines()[-SERVER_LOG_LINES:]
        print("\n".join(lines).replace(socket.gethostname(), "the machine"), flush=True)


def describe_failure(done, results):
    error = results.get("error") or (done.stderr or "").strip() or f"it ended with {done.returncode}"
    not_served = [kernel["path"] for kernel in results.get("served", {}).get("B", []) if not kernel["served"]]
    if done.returncode == NOT_SERVED and not_served:
        return NotServed(not_served)
    repetitions = results.get("repetitions") or [{"version": None}]
    # The version B is named when it fails before its first repetition.
    if repetitions[-1]["version"] == "B" or "version B" in error:
        return VersionFailed(error)
    return WorkloadError(error)


def read_metric(result):
    change = result["change"]
    is_reversed = change is not None and not result["higher_is_better"]
    value = result.get("B", result["A"])
    return {"gain": -change if is_reversed else change, "noise": result["noise"], "value": value}


def show_workload(target):
    """Whether the main checkout defines the target's workload, as the ended `python3 -m workload show`."""
    command = [sys.executable, "-m", "workload", "show", "--workload", target.workload]
    command += ["--concurrency", str(target.concurrency)]
    return subprocess.run(command, cwd="benchmarks", capture_output=True, text=True)


def group_directory(workload):
    """Where the benchmarks' plans keep the workload's model."""
    model, target, framework, _ = workload.split("/")
    return Path("models", model, "targets", target, "frameworks", framework)
