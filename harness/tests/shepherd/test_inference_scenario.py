import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "harness/automations/shepherd/scripts"))

from common.scenario import Outcome, Result
from inference import hotspots, inference_scenario, workload_cli
from inference.inference_scenario import InferenceScenario, InferenceTarget
from inference.version import SETTINGS, VERSION, StepFailed, Version
from inference.workload_cli import NotMeasured, NotServed, VersionFailed, WorkloadCli, WorkloadError

FIELDS = {"id": "e2e", "workload": "m/mi355x/sglang/8k1k", "concurrency": 48}


@pytest.mark.parametrize(
    "changes",
    [
        {"id": "round-2"},
        {"workload": "m"},
        {"concurrency": 0},
        {"mode": "other"},
        {"metric": "other"},
        {"goal": 10},
        {"goal": "0.1"},
        {"settings": [{"env": {"a": "1", "b": "2"}}], "granted": {"env": {"a": ["1"], "b": ["2"]}}},
        {"settings": [{"arguments": {"a": "2"}}], "granted": {"arguments": {"a": ["1"]}}},
        {"settings": [{"arguments": {"a": "1"}}], "granted": {"env": {"a": ["1"]}}},
        {"settings": [{"env": {"a": "1"}}]},
        {"mode": "acceptance", "settings": [{"env": {"a": "1"}}], "granted": {"env": {"a": ["1"]}}},
        {"simulate": {"a": "fast"}},
    ],
)
def test_a_request_with_an_invalid_field_or_an_unauthorized_setting_is_refused(changes):
    with pytest.raises(ValueError):
        InferenceTarget.from_dict({**FIELDS, **changes})


def test_an_authorized_setting_is_accepted():
    granted = {"arguments": {"mem-fraction-static": ["0.88", "0.9"]}}
    InferenceTarget.from_dict(
        {**FIELDS, "settings": [{"arguments": {"mem-fraction-static": "0.9"}}], "granted": granted}
    )


def plan(monkeypatch, returncode, *targets):
    done = types.SimpleNamespace(returncode=returncode, stderr="REFUSED: unknown workload")
    monkeypatch.setattr(inference_scenario, "show_workload", lambda target: done)
    return InferenceScenario().group_targets(
        [InferenceTarget.from_dict({**FIELDS, **each}) for each in targets]
    )


def test_a_run_has_one_target_whose_workload_exists(monkeypatch):
    assert len(plan(monkeypatch, 0, {})) == 1
    with pytest.raises(ValueError, match="unknown workload"):
        plan(monkeypatch, 2, {})
    with pytest.raises(ValueError, match="one target"):
        plan(monkeypatch, 0, {}, {})


def test_final_acceptance_needs_an_accuracy_benchmark_of_the_model(monkeypatch):
    with pytest.raises(ValueError, match="accuracy.yaml has no m"):
        plan(monkeypatch, 0, {"mode": "acceptance"})
    plan(monkeypatch, 0, {"mode": "acceptance", "workload": "glm52-fp4/mi355x/sglang/8k1k"})


HOTSPOT = {
    "id": "moe",
    "metric": "total_token_throughput",
    "where": "decode, the experts",
    "why": "two launches for each expert",
    "call_site": "sglang/srt/layers/moe.py:120 forward",
    "shapes": ["[48, 4096]"],
    "dtypes": ["bfloat16"],
    "calls_per_step": 61,
    "share": 0.10,
    "max_gain": 0.11,
    "confidence": "confirmed",
    "evidence": "perf_report.csv, row 3",
}


def write_diagnosis(directory, *found, **fields):
    path = directory / "hotspots.json"
    path.write_text(json.dumps({"complete": True, "missing": "", "hotspots": list(found), **fields}))
    return path


def test_a_diagnosis_is_checked_by_program(tmp_path):
    assert hotspots.read(write_diagnosis(tmp_path, HOTSPOT))[0]["id"] == "moe"
    for changes, reason in (
        ({"share": 1.2}, "share"),
        ({"confidence": "sure"}, "confidence"),
        # Removing a tenth of the time cannot make anything 50% faster.
        ({"max_gain": 0.5}, "max_gain"),
        ({"evidence": ""}, "evidence"),
    ):
        with pytest.raises(ValueError, match=reason):
            hotspots.read(write_diagnosis(tmp_path, {**HOTSPOT, **changes}))
    with pytest.raises(ValueError, match="unique"):
        hotspots.read(write_diagnosis(tmp_path, HOTSPOT, HOTSPOT))
    with pytest.raises(ValueError, match="missing"):
        hotspots.read(write_diagnosis(tmp_path, HOTSPOT, complete=False))


def test_the_estimate_is_of_the_total_time():
    # The example of the specification: a tenth of the time made 1.3 times faster.
    assert hotspots.estimate_gain([(0.10, 1.3)]) == pytest.approx(0.0236, abs=1e-4)
    assert hotspots.estimate_gain([(0.10, 1.3), (0.20, 2.0)]) == pytest.approx(
        1 / (1 - 0.0231 - 0.1) - 1, abs=1e-3
    )


def save_round(directory, run, number, **details):
    results = directory / str(run) / "results"
    (results / "diagnosis").mkdir(parents=True)
    noise = {"total_token_throughput": 0.01}
    defaults = {"goal": 0.10, "metric": "total_token_throughput", "noise": noise, "improved": True}
    result = {"details": {"round": number, **defaults, **details}}
    (results / "e2e.json").write_text(json.dumps(result))
    return results / "diagnosis"


@pytest.mark.parametrize(
    "total, kernels, last, worth",
    [
        (0.0, ["moe=1.3"], False, True),
        (0.0, ["norm=1.3"], False, False),
        (0.0, ["norm=1.3"], True, True),
        # Below the noise, but it could reach the goal.
        (0.095, ["norm=1.3"], False, True),
        (0.0, [], True, False),
    ],
)
def test_the_estimate_decides_whether_an_end_to_end_run_is_worth_it(
    tmp_path, capsys, total, kernels, last, worth
):
    diagnosis = save_round(tmp_path, 5, 1, total_gain=0.0, gain=0.0, estimate=None)
    write_diagnosis(diagnosis, HOTSPOT, {**HOTSPOT, "id": "norm", "share": 0.02, "max_gain": 0.02})
    # The newest round, which changed nothing and has no diagnosis of its own.
    save_round(tmp_path, 12, 2, total_gain=total, gain=0.0, estimate=None).rmdir()
    arguments = ["estimate", "--evidence", str(tmp_path), *(["--last"] if last else []), *kernels]
    hotspots.main(arguments)
    assert json.loads(capsys.readouterr().out)["worth_an_e2e_run"] is worth


def test_the_estimate_is_corrected_by_what_earlier_rounds_measured(tmp_path, capsys):
    write_diagnosis(save_round(tmp_path, 5, 2, total_gain=0.02, gain=0.02, estimate=0.04), HOTSPOT)
    hotspots.main(["estimate", "--evidence", str(tmp_path), "moe=1.3"])
    assert json.loads(capsys.readouterr().out)["estimate"] == pytest.approx(0.0118, abs=1e-4)


def test_a_round_that_measured_nothing_does_not_correct_the_estimate(tmp_path, capsys):
    write_diagnosis(save_round(tmp_path, 5, 1, total_gain=0.0, gain=0.0, estimate=None), HOTSPOT)
    save_round(tmp_path, 6, 2, total_gain=0.0, gain=0.0, estimate=0.04, improved=None)
    hotspots.main(["estimate", "--evidence", str(tmp_path), "moe=1.3"])
    assert json.loads(capsys.readouterr().out)["estimate"] == pytest.approx(0.0236, abs=1e-4)


def test_the_estimate_takes_the_best_kernel_and_the_newest_share_of_each_hotspot(tmp_path, capsys):
    first = save_round(tmp_path, 5, 1, total_gain=0.0, gain=0.0, estimate=None)
    write_diagnosis(first, {**HOTSPOT, "share": 0.5}, {**HOTSPOT, "id": "norm", "share": 0.2})
    write_diagnosis(save_round(tmp_path, 6, 2, total_gain=0.0, gain=0.0, estimate=None), HOTSPOT)
    hotspots.main(["estimate", "--evidence", str(tmp_path), "moe=1.3", "moe=1.1", "norm=2"])
    expected = hotspots.estimate_gain([(0.10, 1.3), (0.2, 2)])
    assert json.loads(capsys.readouterr().out)["estimate"] == pytest.approx(expected, abs=1e-4)


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """The wrapper with a fake `python3 -m workload` that leaves `answer` and records its commands."""
    fake = types.SimpleNamespace(answer={}, served={"A": {"fallbacks": []}}, code=0, commands=[])

    def run(command, **_):
        fake.commands.append(command)
        out = Path(command[command.index("--out") + 1])
        out.mkdir(parents=True)
        (out / "results.json").write_text(json.dumps(fake.answer))
        (out / "served.json").write_text(json.dumps(fake.served))
        return subprocess.CompletedProcess(command, fake.code)

    monkeypatch.setattr(workload_cli.subprocess, "run", run)

    def create(self, directory, confirm=()):
        (directory / "grant.json").write_text(json.dumps(self.settings))
        return directory / "version.json"

    monkeypatch.setattr(Version, "create", create)
    target = InferenceTarget.from_dict(FIELDS)
    fake.cli = WorkloadCli(target, tmp_path)
    return fake


def compared(change, higher_is_better, noise=None):
    return {"A": 1.0, "B": 1 + change, "change": change, "noise": noise, "higher_is_better": higher_is_better}


def test_a_gain_is_positive_when_the_version_is_better(cli):
    comparison = {"total_token_throughput": compared(0.05, True), "p90_ttft_ms": compared(0.2, False, 0.01)}
    cli.answer = {"outcome": "measured", "comparison": {"48": comparison}}
    measured = cli.cli.measure(Version("0"), Version("0", settings={"env": {"A": "1"}}))
    assert measured["total_token_throughput"]["gain"] == 0.05
    assert measured["p90_ttft_ms"]["gain"] == -0.2 and measured["p90_ttft_ms"]["noise"] == 0.01
    command = " ".join(map(str, cli.commands[0]))
    assert "workload measure" in command
    assert "--workload m/mi355x/sglang/8k1k" in command and "--concurrency 48" in command
    assert command.count("--version") == 2
    grant = Path(command.split("--grant ")[1].split()[0])
    assert json.loads(grant.read_text()) == {"arguments": {}, "env": {"A": ["1"]}}


@pytest.mark.parametrize(
    "code, answer, error",
    [
        (3, {"error": "e", "served": {"B": [{"path": "a", "served": False}]}}, NotServed),
        (1, {"error": "e", "repetitions": [{"version": "A"}, {"version": "B"}]}, VersionFailed),
        (1, {"error": "e", "repetitions": [{"version": "A"}]}, WorkloadError),
        (2, {}, WorkloadError),
    ],
)
def test_a_failed_measurement_says_whose_fault_it_was(cli, code, answer, error):
    cli.code, cli.answer = code, {"outcome": "failed", **answer}
    with pytest.raises(WorkloadError) as raised:
        cli.cli.measure(Version("0"), Version("0"))
    assert type(raised.value) is error


def test_an_incomplete_trace_is_captured_once_more(cli):
    cli.code, cli.answer = 1, {"outcome": "failed", "error": "rank 0 has no step"}
    with pytest.raises(WorkloadError, match="no step"):
        cli.cli.profile(Version("0"))
    assert len(cli.commands) == 2


@pytest.fixture
def exported(cli, tmp_path, monkeypatch):
    """What `aklr export` writes for the calls of the workload, below the op's name."""
    monkeypatch.chdir(tmp_path)
    steps = []

    def run_in_version(name, *command):
        steps.append(name)
        if name == "export":
            file = Path(command[command.index("--to") + 1], "moe/impls/flydsl/moe_m8/0a.json")
            file.parent.mkdir(parents=True)
            file.write_text(json.dumps({"workloads": [{"axes": {"m": 8}}, {"axes": {"m": 768}}]}))

    monkeypatch.setattr(workload_cli, "run_in_version", run_in_version)
    return steps


def test_a_kernel_without_measurements_makes_the_calls_invalid(cli):
    def answer_with(*reasons):
        calls = [{"contract": f"op{index}@1.0", "reason": reason} for index, reason in enumerate(reasons)]
        cli.served = {"A": {"fallbacks": calls}}

    answer_with("no_workload", "not_qualified")
    cli.cli.export_calls(Version("0"), "calls")
    answer_with("no_workload", "not_measured", "not_measured")
    with pytest.raises(NotMeasured, match="op1@1.0, op2@1.0"):
        cli.cli.export_calls(Version("0"), "calls")


def add_op(directory):
    (VERSION / directory).mkdir(parents=True)
    (VERSION / directory / "contract.py").touch()


def test_an_exported_schema_goes_to_the_op_it_belongs_to(cli, exported):
    add_op("aklr/plugins/aiter/provider/moe")
    # Named like the op, but without its contract.
    (VERSION / "aklr/plugins/sglang/moe").mkdir(parents=True)
    path = "aklr/plugins/aiter/provider/moe/impls/flydsl/moe_m8/0a.json"
    assert cli.cli.export_schemas(Version("0"), "flydsl") == {path: [{"m": 8}, {"m": 768}]}
    assert (VERSION / path).is_file() and exported == ["export", "export check"]
    assert "workload served" in " ".join(map(str, cli.commands[0]))


@pytest.mark.parametrize("ops", [[], ["aklr/plugins/aiter/moe", "aklr/plugins/sglang/moe"]])
def test_an_exported_schema_without_one_place_is_an_error(cli, exported, ops):
    for op in ops:
        add_op(op)
    with pytest.raises(StepFailed, match=f"{len(ops)} directories .* moe"):
        cli.cli.export_schemas(Version("0"), "flydsl")


def test_the_accuracy_of_kept_settings_is_not_passed_by_a_benchmark_that_ignores_them(
    cli, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    settings = VERSION / SETTINGS
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"env": {"A": "1"}}))
    assert cli.cli.accuracy() == "unknown with the kept settings"
    assert cli.commands == []


def test_the_report_of_a_run_that_failed_has_its_reason():
    target = InferenceTarget.from_dict(FIELDS)
    result = Result(target=target, outcome=Outcome.FAILURE, details={"reason": "the server | died"})
    columns = InferenceScenario().report_columns(target, result)
    assert columns["Next"] == "`the server / died`"
    assert InferenceScenario().report_columns(target, None).keys() == columns.keys()
    assert InferenceScenario().report_details(target, result) == []
