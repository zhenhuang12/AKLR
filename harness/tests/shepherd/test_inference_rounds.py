"""An inference request from its first round to final acceptance, with the scripts the workflows call: a real git
repository, a GitHub kept in memory and simulated measurements."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "harness/automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from inference import inference_worker, prepare
from inference.inference_scenario import InferenceScenario
from inference.inference_worker import Round
from inference.version import Candidate, Version
from inference.workload_cli import NotMeasured, NotServed, VersionFailed, WorkloadError

REQUEST = "comment-7"
BRANCH = "shepherd/inference-comment-7"
KERNEL = "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a/{}.json"
TARGET = {
    "id": "e2e",
    "workload": "model/mi355x/sglang/8k1k",
    "concurrency": 48,
    "goal": 0.10,
}


def git(directory, *arguments):
    done = subprocess.run(["git", "-C", directory, *arguments], check=True, capture_output=True, text=True)
    return done.stdout.strip()


def schema(speedup=None, m=1, contract="gemm@1.0"):
    measured = {} if speedup is None else {"accuracy": "passed", "speedup": speedup}
    return json.dumps(
        {"contract_id": contract, "kernel": {"sources": [m]}, "workloads": [{"axes": {"m": m}, **measured}]}
    )


class Run:
    is_finished = True

    def __init__(self, id, artifacts, target="kernel"):
        self.id, self.artifacts, self.repository = id, artifacts, self
        self.target_ids = {target}

    def find_artifact(self, name):
        return self.artifacts.get(name)

    def download_artifact(self, artifact, directory):
        for path, text in artifact.items():
            file = Path(directory, path)
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text)


class Request:
    """The request's repository, its runs, and what the jobs of the next run do."""

    def __init__(self, directory, monkeypatch):
        self.directory, self.monkeypatch, self.runs = directory, monkeypatch, []
        self.origin = directory / "origin"
        self.origin.mkdir()
        git(self.origin, "init", "-q", "-b", "main")
        for name, value in (("user.name", "t"), ("user.email", "t@example.com")):
            git(self.origin, "config", name, value)
            monkeypatch.setenv(f"GIT_COMMITTER_{name[5:].upper()}", value)
            monkeypatch.setenv(f"GIT_AUTHOR_{name[5:].upper()}", value)
        kernel_less = self.origin / KERNEL.format("0")
        kernel_less.parent.mkdir(parents=True)
        kernel_less.write_text(schema())
        git(self.origin, "add", ".")
        git(self.origin, "commit", "-qm", "main")
        monkeypatch.setenv("SHEPHERD_REQUEST", REQUEST)
        monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
        monkeypatch.setattr(prepare, "request_runs", lambda request: self.runs)
        monkeypatch.setattr(prepare, "download_results", self.download_results)

    def download_results(self, _, run_id, directory):
        run = next(run for run in self.runs if run.id == run_id)
        run.download_artifact(run.artifacts.get("results", {}), directory)

    def finish_kernels(self, id, kernels, measured_only=False):
        """A finished kernel run with a measured kernel for each path and speedup."""
        measured = {path: schema(speedup) for path, speedup in kernels.items()}
        kernels = {path: schema() for path in kernels}
        self.runs.append(
            Run(id, {"measured-schemas": measured, **({} if measured_only else {"kernels": kernels})})
        )

    def prepare(self, **fields):
        """The plan job. Returns the prepared state."""
        run_id = 100 + len(self.runs)
        self.job = self.directory / str(run_id)
        subprocess.run(["git", "clone", "-q", self.origin, self.job], check=True)
        self.monkeypatch.chdir(self.job)
        self.monkeypatch.setenv("GITHUB_RUN_ID", str(run_id))
        self.monkeypatch.setenv("GITHUB_SHA", git(self.origin, "rev-parse", "main"))
        self.monkeypatch.setenv("GITHUB_OUTPUT", str(self.job / "output"))
        self.monkeypatch.setenv("SHEPHERD_RESULTS", str(self.job / "results"))
        targets = json.dumps([{**TARGET, **fields}])
        self.monkeypatch.setenv("INPUTS", json.dumps({"targets": targets, "issue": "1"}))
        InferenceScenario().main(["plan"])
        prepare.main()
        self.monkeypatch.setenv(
            "GROUP_TARGETS", json.dumps(json.loads(Path("plan.json").read_text())["targets"])
        )
        return json.loads(Path("prepared/state.json").read_text())

    def run(self, **fields):
        """All jobs of one run. Returns the details of its result."""
        self.prepare(**fields)
        assert inference_worker.main() == 0
        result = json.loads(Path("results/e2e.json").read_text())
        artifacts = {"results": {}}
        for file in Path("results").rglob("*.json"):
            artifacts["results"][str(file.relative_to("results"))] = file.read_text()
        if fields.get("mode") != "acceptance":
            assert self.commit().returncode == 0
            artifacts["round"] = {"round.json": Path("round.json").read_text()}
        self.runs.append(Run(int(os.environ["GITHUB_RUN_ID"]), artifacts, "e2e"))
        self.goal_met = result["goal_met"]
        return result["details"]

    def add_interface(self, path):
        """What a plugin run does meanwhile: a commit of its own on the request's branch."""
        checkout = self.directory / "plugin"
        subprocess.run(["git", "clone", "-qb", BRANCH, self.origin, checkout], check=True)
        (checkout / path).parent.mkdir(parents=True)
        (checkout / path).write_text("op\n")
        git(checkout, "add", ".")
        git(checkout, "commit", "-qm", "op")
        git(checkout, "push", "-q")

    def commit(self):
        script = SCRIPTS / "inference/commit_version.sh"
        done = subprocess.run(["bash", script, BRANCH, "e2e"], capture_output=True, text=True)
        Path("round.json").write_text(done.stdout)
        return done

    def report(self):
        InferenceScenario().main(["report"])
        return Path("report.md").read_text()

    def files(self):
        return git(self.origin, "ls-tree", "-r", "--name-only", BRANCH).splitlines()


@pytest.fixture
def request_(tmp_path, monkeypatch):
    return Request(tmp_path, monkeypatch)


def test_a_simulated_request_runs_from_the_baseline_to_final_acceptance(request_):
    first = request_.run(simulate={})
    assert (first["round"], first["total_gain"], first["trials"]) == (1, 0, [])
    base = git(request_.origin, "rev-parse", "main")
    assert git(request_.origin, "rev-parse", BRANCH) == base
    assert Path("results/diagnosis/hotspots.json").is_file()

    # The batch is worse, so each is tested on its own.
    second = request_.run(simulate={"fast": 0.06, "slow": -0.09}, estimate=0.05)
    assert [(trial["tested"], trial["kept"]) for trial in second["trials"]] == [
        (["fast", "slow"], False),
        (["fast"], True),
        (["slow"], False),
    ]
    assert second["total_gain"] == pytest.approx(0.06) and second["improved"]
    assert "fast" in " ".join(request_.files()) and "slow" not in " ".join(request_.files())
    report = request_.report()
    for text in ("+6.0%", "+5.0%", "slow"):
        assert text in report

    third = request_.run(simulate={"small": 0.004})
    assert not third["improved"] and third["rounds_without_improvement"] == 1
    assert "small" in " ".join(request_.files())

    fourth = request_.run(simulate={"faster": 0.05, "unused": None})
    assert [trial["reason"] for trial in fourth["trials"] if trial["tested"] == ["unused"]] == [
        "AKLR did not serve it"
    ]
    assert fourth["total_gain"] == pytest.approx(1.06 * 1.004 * 1.05 - 1)
    assert fourth["rounds_without_improvement"] == 0
    assert "goal is reached" in fourth["next"]
    # The goal is reached, so nothing more has to be diagnosed.
    assert not Path("results/diagnosis").exists()

    accepted = request_.run(mode="acceptance", simulate={})
    assert request_.goal_met and accepted["accuracy"] == "pass"
    assert accepted["total_gain"] == pytest.approx(fourth["total_gain"])
    assert git(request_.origin, "rev-list", "--count", f"main..{BRANCH}") == "3"
    assert git(request_.origin, "rev-parse", "main") == base


def test_a_round_after_a_missed_acceptance_starts_from_the_gain_that_was_accepted(request_):
    request_.run(simulate={})
    assert "goal is reached" in request_.run(simulate={"a": 0.11})["next"]
    request_.run(mode="acceptance", simulate={})
    results = request_.runs[-1].artifacts["results"]
    missed = json.loads(results["e2e.json"])
    missed["details"]["total_gain"] = 0.08
    results["e2e.json"] = json.dumps(missed)

    again = request_.run(simulate={})
    assert again["total_gain"] == pytest.approx(0.08) and again["next"] == "the next hotspots"
    assert Path("results/diagnosis/hotspots.json").is_file() and request_.goal_met
    after = request_.run(simulate={"b": 0.03})
    assert after["total_gain"] == pytest.approx(1.08 * 1.03 - 1) and "goal is reached" in after["next"]


def test_a_round_after_a_missed_acceptance_profiles_also_when_it_keeps_nothing(request_):
    request_.run(simulate={})
    request_.run(simulate={"a": 0.11})
    request_.run(mode="acceptance", simulate={})
    request_.run(simulate={"b": -0.05})
    assert Path("results/diagnosis/hotspots.json").is_file()


def test_the_acceptance_names_the_other_concurrencies_that_are_worse():
    def measured(gain, latency):
        gains = {"total_token_throughput": gain, "p90_ttft_ms": latency, "p90_tpot_ms": 0.0}
        return {metric: {"gain": value, "noise": 0.01} for metric, value in gains.items()}

    class Workload:
        measure = staticmethod(lambda *_, **__: measured(0.12, 0.0))
        measure_everywhere = staticmethod(
            lambda *_: {"1": measured(0.05, 0.0), "48": measured(0.12, -0.05), "64": measured(0.1, -0.2)}
        )
        accuracy = staticmethod(lambda: "pass")

    noise = dict.fromkeys(("total_token_throughput", "p90_ttft_ms", "p90_tpot_ms"), 0.01)
    state = {"round": 3, "version": "1", "rounds": [{"commit": "0", "noise": noise}]}
    target = InferenceScenario.target_type.from_dict({**TARGET, "mode": "acceptance"})
    result = inference_worker.Acceptance(target, state, Workload).run()
    # Only the goal's concurrency decides, by its repeated measurement.
    assert result.goal_met
    assert result.details["next"] == "accepted; worse at concurrency 64: p90_ttft_ms"
    assert "worse at concurrency 64" in InferenceScenario().report_columns(target, result)["Next"]


def test_two_rounds_in_a_row_without_improvement_end_the_search(request_):
    request_.run(simulate={})
    assert "next hotspots" in request_.run(simulate={"a": 0.0})["next"]
    last = request_.run(simulate={"b": -0.08})
    assert last["rounds_without_improvement"] == 2 and "two rounds in a row" in last["next"]
    # The version did not change, so the last diagnosis still holds.
    assert not Path("results/diagnosis").exists()
    request_.run(mode="acceptance", simulate={})
    assert not request_.goal_met


def test_a_round_without_a_valid_measurement_is_no_round_without_improvement(request_):
    request_.run(simulate={})
    details = request_.run(simulate={"unused": None})
    assert details["improved"] is None and details["rounds_without_improvement"] == 0
    assert not request_.goal_met


def test_a_run_takes_every_kernel_that_was_never_tested(request_):
    fast, slow, new = (KERNEL.format(name) for name in ("a1", "a2", "a3"))
    request_.finish_kernels(1, {KERNEL.format("0"): 1.2}, measured_only=True)
    request_.run(simulate={})
    request_.finish_kernels(20, {fast: 1.4, slow: 1.3})
    request_.finish_kernels(21, {new: 1.5})
    every = [(1, KERNEL.format("0")), (20, fast), (20, slow), (21, new)]

    def untested(rounds):
        found = prepare.collect_candidates(request_.runs, rounds)
        return [(candidate.run, candidate.path) for candidate in found]

    assert untested([]) == every
    assert Candidate(21, new).file("measured").is_file()
    assert untested([{"candidates": [{"run": 20, "path": fast}]}]) == [every[0], *every[2:]]


def test_the_first_round_only_completes_the_measurements_of_the_baseline(request_):
    committed, new = KERNEL.format("0"), KERNEL.format("a1")
    request_.finish_kernels(1, {committed: 1.2}, measured_only=True)
    request_.finish_kernels(2, {new: 1.4})
    request_.prepare(simulate={})
    assert prepare.prepare_round({}, request_.runs, []) == ([Candidate(1, committed)], [])
    checkout = request_.directory / "first"
    checkout.mkdir()
    file = Version("HEAD").with_kernels([Candidate(1, committed)]).create(checkout)
    version = json.loads(file.read_text())
    assert (
        json.loads((checkout / version["measured"] / committed).read_text())["workloads"][0]["speedup"] == 1.2
    )
    assert "speedup" not in (checkout / version["checkout"] / committed).read_text()
    # A later round takes kernels only: measuring another committed one would move the baseline.
    shutil.rmtree("prepared/candidates")
    assert prepare.prepare_round({}, request_.runs, [{"candidates": []}]) == ([Candidate(2, new)], [])


def test_the_baseline_takes_no_measurement_of_another_kernel_than_its_own(request_):
    committed = KERNEL.format("0")
    measured = {"measured-schemas": {committed: schema(1.2, m=2)}}
    request_.runs.append(Run(1, measured))
    request_.prepare(simulate={})
    assert prepare.prepare_round({}, request_.runs, []) == ([], [Candidate(1, committed)])

    state = {"round": 1, "version": "0" * 40, "rounds": [], "total_gain": 0.0, "acceptance": None}
    state |= {"candidates": [], "skipped": [{"run": 1, "path": committed}], "diagnosis": None}
    profiled = []

    class Workload:
        measure = staticmethod(
            lambda *_, **__: dict.fromkeys(
                inference_worker.METRICS, {"gain": None, "noise": 0.01, "value": 1}
            )
        )
        export_schemas = staticmethod(lambda *_: {})
        profile = staticmethod(profiled.append)

    # Nothing is checked out here.
    request_.monkeypatch.setattr(Version, "create", lambda *_: None)
    request_.monkeypatch.setattr(inference_worker, "save_patch", lambda *_, **__: None)
    result = Round(InferenceScenario.target_type.from_dict(TARGET), state, Workload).run()
    assert "differs" in result.details["trials"][0]["reason"]
    assert result.details["candidates"] == state["skipped"]
    assert result.goal_met and profiled


def test_the_first_round_adds_the_schemas_that_the_workload_lacks(request_):
    path = "aklr/plugins/moe/impls/flydsl/moe_m768/0a.json"
    exports = []

    def export_schemas(self, version, language):
        exports.append(version)
        file = Path("version", path)
        file.parent.mkdir(parents=True)
        file.write_text("{}")
        return {path: [{"m": 768}]}

    request_.monkeypatch.setattr(inference_worker.SimulatedWorkload, "export_schemas", export_schemas)
    first = request_.run(simulate={})
    assert first["schemas"] == {path: [{"m": 768}]} and path in request_.files()
    assert request_.goal_met and Path("results/diagnosis/hotspots.json").is_file()
    # They are part of the baseline, so the next round has nothing else to measure than its kernel.
    second = request_.run(simulate={"a": 0.05})
    assert decided(second) == [(["a"], True)] and len(exports) == 1
    assert path in request_.files()


def test_no_baseline_is_measured_while_a_kernel_lacks_measurements(request_):
    def export_schemas(self, version, language):
        raise NotMeasured(["moe@1.0"])

    def measure(*_, **__):
        raise AssertionError("measured")

    request_.monkeypatch.setattr(inference_worker.SimulatedWorkload, "export_schemas", export_schemas)
    request_.monkeypatch.setattr(inference_worker.SimulatedWorkload, "measure", measure)
    request_.prepare(simulate={})
    assert inference_worker.main() == 1
    result = json.loads(Path("results/e2e.json").read_text())
    assert result["details"]["reason"] == "kernels without measurements: moe@1.0"


def test_a_failed_export_keeps_the_baseline(request_):
    def export_schemas(self, version, language):
        raise WorkloadError("the server died")

    request_.monkeypatch.setattr(inference_worker.SimulatedWorkload, "export_schemas", export_schemas)
    details = request_.run(simulate={})
    assert details["schemas"] == {} and details["export_failure"] == "the server died"
    assert details["baseline"] and request_.goal_met


def interface_costs(request_, cost):
    """Every version with another commit than the one before it is slower by the cost."""
    measure = inference_worker.SimulatedWorkload.measure

    def measure_interface(self, previous, new=None, **options):
        measured = measure(self, previous, new, **options)
        if new and new.commit != previous.commit:
            measured["total_token_throughput"]["gain"] -= cost
        return measured

    request_.monkeypatch.setattr(inference_worker.SimulatedWorkload, "measure", measure_interface)


def decided(details):
    return [(trial["tested"], trial["kept"]) for trial in details["trials"]]


def test_an_interface_that_costs_nothing_stays_and_is_no_round_without_improvement(request_):
    request_.run(simulate={})
    request_.add_interface("aklr/plugins/new/contract.py")
    details = request_.run(simulate={})
    assert decided(details) == [(["new interfaces"], True)]
    assert details["improved"] is None and details["rounds_without_improvement"] == 0
    assert request_.goal_met and Path("results/diagnosis/hotspots.json").is_file()
    assert "aklr/plugins/new/contract.py" in request_.files()
    # It was measured once.
    assert decided(request_.run(simulate={"a": 0.05})) == [(["a"], True)]


def test_an_interface_that_costs_time_leaves_the_version_with_its_kernels(request_):
    request_.run(simulate={})
    kernel = "aklr/plugins/new/impls/flydsl/k/1.json"
    request_.add_interface("aklr/plugins/new/contract.py")
    interface_costs(request_, 0.05)
    create = prepare.create_candidates

    def create_with_its_kernel(target, run_id):
        return [*create(target, run_id), Candidate(run_id, kernel)]

    request_.monkeypatch.setattr(prepare, "create_candidates", create_with_its_kernel)
    details = request_.run(simulate={"a": 0.06})
    assert decided(details) == [
        (["new interfaces"], False),
        (["flydsl/k/1"], False),
        (["a"], True),
    ]
    assert "worse beyond the noise" in details["trials"][0]["reason"]
    assert details["total_gain"] == pytest.approx(0.06)
    files = request_.files()
    assert "aklr/plugins/new/contract.py" not in files and any("a.json" in file for file in files)


def test_a_kernel_that_another_one_beats_at_every_point_is_not_tested():
    candidates = [Candidate(1, "a.json"), Candidate(2, "b.json"), Candidate(3, "c.json")]
    schemas = {
        candidates[0]: json.loads(schema(1.2)),
        candidates[1]: json.loads(schema(1.5)),
        candidates[2]: json.loads(schema(1.1, m=8)),
    }
    assert prepare.find_beaten(schemas, []) == [candidates[0]]
    assert prepare.find_beaten(schemas, [json.loads(schema(2.0))]) == candidates[:2]
    # Of two equal ones the later is kept.
    schemas[candidates[0]] = schemas[candidates[1]]
    assert prepare.find_beaten(schemas, []) == [candidates[0]]


class Measurements:
    """Answers each comparison with the next of the given gains, or raises it."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def measure(self, previous, new=None, *, confirm=(), repeats=1):
        self.calls.append(([candidate.path for candidate in confirm], repeats))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        gains = {"total_token_throughput": answer, "p90_ttft_ms": 0.0, "p90_tpot_ms": 0.0}
        if isinstance(answer, dict):
            gains = {**gains, "total_token_throughput": 0.05, **answer}
        return {metric: {"gain": gain, "noise": None} for metric, gain in gains.items()}


def run_round(answers, *candidates):
    noise = dict.fromkeys(("total_token_throughput", "p90_ttft_ms", "p90_tpot_ms"), 0.01)
    state = {
        "round": 2,
        "version": "0" * 40,
        "rounds": [{"noise": noise, "gain": 0.0, "improved": None, "commit": "0" * 40}],
        "total_gain": 0.0,
        "acceptance": None,
        "candidates": [],
        "skipped": [],
    }
    target = InferenceScenario.target_type.from_dict(TARGET)
    round = Round(target, state, Measurements(*answers))
    round.test_kernels([Candidate(1, path) for path in candidates])
    return round


@pytest.mark.parametrize(
    "answers, kept, gain",
    [
        ([0.05, 0.04], True, 0.04),
        ([0.05, 0.0], False, 0),
        ([0.005], False, 0),
        ([VersionFailed("no")], False, 0),
    ],
)
def test_a_setting_is_kept_only_when_it_is_better_twice(answers, kept, gain):
    setting = {"env": {"A": "1"}}
    round = run_round(answers)
    round.target = InferenceScenario.target_type.from_dict(
        {**TARGET, "settings": [setting], "granted": {"env": {"A": ["1"]}}}
    )
    round.test_settings()
    assert decisions(round) == [(["A=1"], kept)] and round.gain == pytest.approx(gain)
    assert round.current.settings == (setting if kept else {}) and len(round.workload.calls) == len(answers)


def decisions(round):
    return [(trial["tested"], trial["kept"]) for trial in round.trials]


def test_one_pair_decides_unless_it_is_close_to_the_noise():
    clear = run_round([0.05], "a", "b")
    assert clear.workload.calls == [(["a", "b"], 1)] and decisions(clear) == [(["a", "b"], True)]
    close = run_round([0.015, 0.03], "a")
    # The kernel was already seen to be served.
    assert close.workload.calls == [(["a"], 1), ([], 2)] and close.gain == pytest.approx(0.03)


def test_a_faster_version_with_a_worse_constraint_is_dropped():
    round = run_round([{"p90_ttft_ms": -0.05}], "a")
    assert decisions(round) == [(["a"], False)] and "p90_ttft_ms" in round.trials[0]["reason"]


def test_kernels_that_are_only_worse_together_keep_the_ones_that_fit():
    # b is measured on top of a.
    round = run_round([-0.05, 0.05, -0.04], "a", "b")
    assert decisions(round) == [(["a", "b"], False), (["a"], True), (["b"], False)]


def test_small_losses_do_not_add_up_to_a_refused_one():
    round = run_round([-0.05, -0.004, -0.004, 0.004, 0.004], "a", "b")
    assert decisions(round) == [(["a", "b"], False), (["a"], False), (["b"], True)]


def test_a_worse_kernel_does_not_hide_behind_a_better_one():
    # 0.007 is within the noise, so the pair is measured again before each kernel is measured alone.
    round = run_round([0.007, 0.007, 0.06, -0.05], "a", "b")
    assert decisions(round) == [(["a", "b"], False), (["a"], True), (["b"], False)]
    assert round.gain == pytest.approx(0.06)


def test_a_kernel_that_is_not_served_or_breaks_the_server_leaves_the_others():
    failed = VersionFailed("no")
    round = run_round([NotServed(["a"]), failed, 0.05, failed, failed], "a", "b", "c")
    assert decisions(round) == [(["a"], False), (["b", "c"], False), (["b"], True), (["c"], False)]


def test_a_single_kernel_that_does_not_run_is_measured_once_more():
    round = run_round([VersionFailed("no"), 0.05], "a")
    assert decisions(round) == [(["a"], True)] and len(round.workload.calls) == 2


def test_a_failure_of_the_machine_is_no_verdict_on_the_kernels():
    with pytest.raises(WorkloadError):
        run_round([WorkloadError("the client failed")], "a")


def test_the_commit_changes_nothing_when_it_is_repeated_and_never_forces(request_):
    request_.run(simulate={})
    request_.run(simulate={"a": 0.05})
    tip = git(request_.origin, "rev-parse", BRANCH)
    assert request_.commit().returncode == 0
    assert git(request_.origin, "rev-parse", BRANCH) == tip
    assert json.loads(Path("round.json").read_text())["commit"] == tip


def test_the_commit_keeps_what_another_worker_added_meanwhile(request_):
    request_.run(simulate={})
    request_.prepare(simulate={"a": 0.05})
    assert inference_worker.main() == 0
    request_.add_interface("aklr/plugins/new/contract.py")
    assert request_.commit().returncode == 0
    files = request_.files()
    assert "aklr/plugins/new/contract.py" in files and any("a.json" in file for file in files)
    # The record names what was measured, so that the next round measures the rest.
    measured = json.loads(Path("round.json").read_text())["commit"]
    assert "contract.py" not in git(request_.origin, "ls-tree", "-r", "--name-only", measured)
    tip = git(request_.origin, "rev-parse", BRANCH)
    assert request_.commit().returncode == 0
    assert json.loads(Path("round.json").read_text())["commit"] == measured
    assert git(request_.origin, "rev-parse", BRANCH) == tip


def test_a_change_that_conflicts_with_another_worker_is_not_committed(request_):
    request_.run(simulate={})
    request_.prepare(simulate={"a": 0.05})
    assert inference_worker.main() == 0
    kernel = next(Path("prepared/candidates").rglob("kernels/**/a.json"))
    request_.add_interface(str(kernel).split("/kernels/")[1])
    tip = git(request_.origin, "rev-parse", BRANCH)
    assert request_.commit().returncode != 0
    assert git(request_.origin, "rev-parse", BRANCH) == tip


def test_a_version_is_checked_out_again_after_its_directory_was_removed(request_):
    request_.prepare(simulate={})
    Path("noop.py").touch()
    request_.monkeypatch.setenv("HOME", str(request_.directory))
    script = SCRIPTS / "inference/run_on_version.sh"
    shutil.rmtree("version")
    done = subprocess.run(["bash", script, "noop.py", "HEAD"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert Path("version/.git").exists()


@pytest.mark.parametrize(
    "path", ["aklr/core/runtime/x.py", ".github/workflows/x.yml", "tests/plugins/../../x"]
)
def test_the_commit_refuses_changes_outside_the_plugins(request_, path):
    request_.run(simulate={})
    request_.prepare(simulate={"a": 0.05})
    assert inference_worker.main() == 0
    Path("results/commit.patch").write_text(
        f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n@@ -0,0 +1 @@\n+x\n"
    )
    tip = git(request_.origin, "rev-parse", BRANCH)
    assert request_.commit().returncode != 0
    assert git(request_.origin, "rev-parse", BRANCH) == tip
