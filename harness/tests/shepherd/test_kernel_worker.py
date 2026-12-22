import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/kernel_worker.py"

spec = importlib.util.spec_from_file_location("kernel_worker", SCRIPT)
kernel_worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kernel_worker)

HEAD = "0123456789abcdef0123456789abcdef01234567"

FAKE_WORKER = """
import json, os, sys, time
from pathlib import Path

target = json.loads(sys.argv[1])
started = Path(sys.argv[0]).parent / "started"
started.mkdir(exist_ok=True)
(started / target["id"]).write_text(os.environ["HIP_VISIBLE_DEVICES"] + "|" + os.environ.get("ROCR_VISIBLE_DEVICES", ""))
deadline = time.monotonic() + 10
while len(list(started.iterdir())) < {expected_concurrent} and time.monotonic() < deadline:
    time.sleep(0.01)
if len(list(started.iterdir())) < {expected_concurrent}:
    sys.exit(1)
sys.exit({{"success": 0, "failure": 1, "interrupted": 75, "stopped": 76}}[target["outcome"]])
"""


def plan_env(monkeypatch, tmp_path, targets, issue="12", deliver="false", request="comment-77", context=""):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ISSUE", issue)
    monkeypatch.setenv("TARGETS", targets if isinstance(targets, str) else json.dumps(targets))
    monkeypatch.setenv("DELIVER", deliver)
    monkeypatch.setenv("REQUEST", request)
    monkeypatch.setenv("AW_CONTEXT", context)
    monkeypatch.setenv("GITHUB_SHA", HEAD)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))


def run_env(monkeypatch, tmp_path, group_targets, attempt, expected_concurrent):
    worker_dir = tmp_path / "worker"
    worker_dir.mkdir()
    fake_worker = worker_dir / "fake_worker.py"
    fake_worker.write_text(FAKE_WORKER.format(expected_concurrent=expected_concurrent))
    monkeypatch.setattr(kernel_worker, "TARGET_COMMAND", [sys.executable, str(fake_worker)])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROUP_TARGETS", json.dumps(group_targets))
    monkeypatch.setenv("REQUEST", "comment-77")
    monkeypatch.setenv("GITHUB_RUN_ID", "456")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", str(attempt))
    for name in ("ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        monkeypatch.delenv(name, raising=False)
    return worker_dir / "started"


def read_results(tmp_path):
    return {path.name: json.loads(path.read_text()) for path in (tmp_path / "results").iterdir()}


def write_artifact_result(tmp_path, artifact, result, text=None):
    directory = tmp_path / "artifacts" / artifact
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{result['id']}.json").write_text(text or json.dumps(result))


def test_plan_splits_targets_in_order_into_eight_device_groups(monkeypatch, tmp_path):
    targets = [
        {"id": "gemm-a", "ranks": 4},
        {"id": "gemm-b", "ranks": 2, "outcome": "failure"},
        {"id": "moe", "ranks": 4, "outcome": "stopped"},
        {"id": "norm"},
    ]
    plan_env(monkeypatch, tmp_path, targets, deliver="true", context='{"run_id": "455", "repo": "o/r"}')

    assert kernel_worker.main(["plan"]) == 0

    group_0 = [
        {"id": "gemm-a", "ranks": 4, "outcome": "success", "devices": [0, 1, 2, 3]},
        {"id": "gemm-b", "ranks": 2, "outcome": "failure", "devices": [4, 5]},
    ]
    group_1 = [
        {"id": "moe", "ranks": 4, "outcome": "stopped", "devices": [0, 1, 2, 3]},
        {"id": "norm", "ranks": 1, "outcome": "success", "devices": [4]},
    ]
    output = (tmp_path / "output").read_text()
    assert output.startswith("request=comment-77\nmatrix=") and output.endswith("\n")
    assert json.loads(output.removeprefix("request=comment-77\nmatrix=")) == {
        "include": [{"group": 0, "targets": group_0}, {"group": 1, "targets": group_1}]
    }
    assert json.loads((tmp_path / "plan.json").read_text()) == {
        "request": "comment-77",
        "planned_by": "455",
        "issue": "12",
        "targets": [dict(target, group=0) for target in group_0]
        + [dict(target, group=1) for target in group_1],
        "deliver": True,
        "head": HEAD,
    }


@pytest.mark.parametrize(
    "targets, issue, deliver, error",
    [
        ("[]", "", "false", "1 to 64 targets"),
        ([{"id": f"t{index}"} for index in range(65)], "", "false", "1 to 64 targets"),
        ("not json", "", "false", "TARGETS"),
        ({"id": "gemm"}, "", "false", "1 to 64 targets"),
        (["gemm"], "", "false", "object"),
        ([{"id": "../gemm"}], "", "false", "id"),
        ([{"id": "Gemm"}], "", "false", "id"),
        ([{"id": ""}], "", "false", "id"),
        ([{"ranks": 1}], "", "false", "id"),
        ([{"id": "gemm"}, {"id": "gemm"}], "", "false", "duplicate"),
        ([{"id": "gemm", "ranks": 0}], "", "false", "ranks"),
        ([{"id": "gemm", "ranks": 9}], "", "false", "ranks"),
        ([{"id": "gemm", "ranks": "2"}], "", "false", "ranks"),
        ([{"id": "gemm", "ranks": True}], "", "false", "ranks"),
        ([{"id": "gemm", "outcome": "skip"}], "", "false", "outcome"),
        ([{"id": "gemm", "devices": [0]}], "", "false", "devices"),
        ([{"id": "gemm"}], "0", "false", "ISSUE"),
        ([{"id": "gemm"}], "#12", "false", "ISSUE"),
        ([{"id": "gemm"}], "", "yes", "DELIVER"),
        ([{"id": "gemm"}], "", "", "DELIVER"),
    ],
)
def test_plan_rejects_inputs_outside_the_interface(monkeypatch, tmp_path, targets, issue, deliver, error):
    plan_env(monkeypatch, tmp_path, targets, issue=issue, deliver=deliver)

    with pytest.raises(ValueError, match=error):
        kernel_worker.main(["plan"])

    assert not (tmp_path / "plan.json").exists()
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    "changes, error",
    [
        ({"request": ""}, "REQUEST"),
        ({"request": "77"}, "REQUEST"),
        ({"request": "comment-77\nmatrix={}"}, "REQUEST"),
        ({"context": "not json"}, "AW_CONTEXT"),
        ({"context": "[]"}, "AW_CONTEXT"),
        ({"context": '{"repo": "o/r"}'}, "AW_CONTEXT"),
    ],
)
def test_plan_rejects_a_request_or_caller_it_cannot_identify(monkeypatch, tmp_path, changes, error):
    plan_env(monkeypatch, tmp_path, [{"id": "gemm"}], **changes)

    with pytest.raises(ValueError, match=error):
        kernel_worker.main(["plan"])

    assert not (tmp_path / "output").exists()


def test_plan_rejects_a_head_that_is_not_a_commit_sha(monkeypatch, tmp_path):
    plan_env(monkeypatch, tmp_path, [{"id": "gemm"}])
    monkeypatch.setenv("GITHUB_SHA", "main")

    with pytest.raises(ValueError, match="GITHUB_SHA"):
        kernel_worker.main(["plan"])


def test_plan_without_an_issue_keeps_it_empty(monkeypatch, tmp_path):
    plan_env(monkeypatch, tmp_path, [{"id": "gemm"}], issue="")

    assert kernel_worker.main(["plan"]) == 0

    assert json.loads((tmp_path / "plan.json").read_text())["issue"] == ""


def test_run_starts_every_target_at_once_on_its_devices_and_fails_after_all_finish(monkeypatch, tmp_path):
    group_targets = [
        {"id": "gemm-a", "ranks": 2, "outcome": "success", "devices": [0, 1]},
        {"id": "gemm-b", "ranks": 1, "outcome": "failure", "devices": [2]},
        {"id": "moe", "ranks": 1, "outcome": "interrupted", "devices": [3]},
        {"id": "norm", "ranks": 1, "outcome": "stopped", "devices": [4]},
    ]
    started = run_env(monkeypatch, tmp_path, group_targets, attempt=1, expected_concurrent=4)

    assert kernel_worker.main(["run"]) == 1

    assert {path.name: path.read_text() for path in started.iterdir()} == {
        "gemm-a": "0,1|",
        "gemm-b": "2|",
        "moe": "3|",
        "norm": "4|",
    }
    assert read_results(tmp_path) == {
        "gemm-a.json": {
            "id": "gemm-a",
            "ranks": 2,
            "outcome": "success",
            "request": "comment-77",
            "run_id": "456",
            "attempt": 1,
            "devices": [0, 1],
        },
        "gemm-b.json": {
            "id": "gemm-b",
            "ranks": 1,
            "outcome": "failure",
            "request": "comment-77",
            "run_id": "456",
            "attempt": 1,
            "devices": [2],
        },
        "moe.json": {
            "id": "moe",
            "ranks": 1,
            "outcome": "interrupted",
            "request": "comment-77",
            "run_id": "456",
            "attempt": 1,
            "devices": [3],
        },
        "norm.json": {
            "id": "norm",
            "ranks": 1,
            "outcome": "stopped",
            "request": "comment-77",
            "run_id": "456",
            "attempt": 1,
            "devices": [4],
        },
    }


def test_run_succeeds_when_every_target_succeeds_or_stops(monkeypatch, tmp_path):
    group_targets = [
        {"id": "gemm", "ranks": 1, "outcome": "success", "devices": [0]},
        {"id": "moe", "ranks": 1, "outcome": "stopped", "devices": [1]},
    ]
    run_env(monkeypatch, tmp_path, group_targets, attempt=1, expected_concurrent=2)

    assert kernel_worker.main(["run"]) == 0

    assert {result["outcome"] for result in read_results(tmp_path).values()} == {"success", "stopped"}


def test_run_selects_target_devices_among_the_eight_the_runner_exposes_through_rocr(monkeypatch, tmp_path):
    group_targets = [{"id": "gemm", "ranks": 2, "outcome": "success", "devices": [6, 7]}]
    started = run_env(monkeypatch, tmp_path, group_targets, attempt=1, expected_concurrent=1)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "8,9,10,11,12,13,14,15")

    assert kernel_worker.main(["run"]) == 0

    assert (started / "gemm").read_text() == "6,7|8,9,10,11,12,13,14,15"


@pytest.mark.parametrize(
    "name, value",
    [("ROCR_VISIBLE_DEVICES", "0,1,2,3"), ("CUDA_VISIBLE_DEVICES", "0"), ("GPU_DEVICE_ORDINAL", "0")],
)
def test_run_refuses_device_selection_that_conflicts_with_its_own(monkeypatch, tmp_path, name, value):
    group_targets = [{"id": "gemm", "ranks": 1, "outcome": "success", "devices": [0]}]
    started = run_env(monkeypatch, tmp_path, group_targets, attempt=1, expected_concurrent=1)
    monkeypatch.setenv(name, value)

    with pytest.raises(ValueError, match=name):
        kernel_worker.main(["run"])

    assert not started.exists()


class FakeTensor:
    def __init__(self, value):
        self.value = value

    def sum(self):
        return self

    def item(self):
        return self.value


def fake_torch(monkeypatch, architectures, ones_sum=None):
    cuda = types.SimpleNamespace(
        is_available=lambda: bool(architectures),
        device_count=lambda: len(architectures),
        get_device_properties=lambda index: types.SimpleNamespace(gcnArchName=architectures[index]),
        synchronize=lambda device: None,
    )
    torch = types.SimpleNamespace(cuda=cuda, ones=lambda size, device: FakeTensor(ones_sum or size))
    monkeypatch.setitem(sys.modules, "torch", torch)


def run_target(monkeypatch, outcome, attempt, ranks=1):
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", str(attempt))
    target = {"id": "gemm", "ranks": ranks, "outcome": outcome, "devices": list(range(ranks))}
    return kernel_worker.main(["target", json.dumps(target)])


@pytest.mark.parametrize(
    "outcome, attempt, exit_code",
    [
        ("success", 1, 0),
        ("failure", 1, 1),
        ("failure", 2, 1),
        ("interrupted", 1, 75),
        ("interrupted", 2, 0),
        ("stopped", 1, 76),
        ("stopped", 2, 76),
    ],
)
def test_the_test_worker_reports_the_outcome_of_its_attempt(monkeypatch, outcome, attempt, exit_code):
    fake_torch(monkeypatch, ["gfx950:sramecc+:xnack-", "gfx950:sramecc+:xnack-"])

    assert run_target(monkeypatch, outcome, attempt, ranks=2) == exit_code


@pytest.mark.parametrize(
    "architectures, ones_sum",
    [
        (["gfx950:sramecc+:xnack-"], None),
        ([], None),
        (["gfx942:sramecc+:xnack-", "gfx950:sramecc+:xnack-"], None),
        (["gfx950:sramecc+:xnack-", "gfx950:sramecc+:xnack-"], 3),
    ],
)
def test_a_target_whose_devices_fail_the_probe_fails_whatever_its_outcome(
    monkeypatch, architectures, ones_sum
):
    fake_torch(monkeypatch, architectures, ones_sum)

    assert run_target(monkeypatch, "stopped", 1, ranks=2) == 1


def test_a_rerun_skips_targets_an_earlier_attempt_finished_and_leaves_their_results_in_its_artifact(
    monkeypatch, tmp_path
):
    group_targets = [
        {"id": "gemm-a", "ranks": 2, "outcome": "success", "devices": [0, 1]},
        {"id": "gemm-b", "ranks": 1, "outcome": "failure", "devices": [2]},
        {"id": "moe", "ranks": 1, "outcome": "interrupted", "devices": [3]},
        {"id": "norm", "ranks": 1, "outcome": "stopped", "devices": [4]},
    ]
    started = run_env(monkeypatch, tmp_path, group_targets, attempt=3, expected_concurrent=2)
    for target in group_targets:
        outcome = target["outcome"]
        write_artifact_result(
            tmp_path,
            "kernel-456-1-0",
            dict(target, request="comment-77", run_id="456", attempt=1, outcome=outcome),
        )

    assert kernel_worker.main(["run"]) == 1

    assert sorted(path.name for path in started.iterdir()) == ["gemm-b", "moe"]
    assert read_results(tmp_path) == {
        "gemm-b.json": {
            "id": "gemm-b",
            "ranks": 1,
            "outcome": "failure",
            "request": "comment-77",
            "run_id": "456",
            "attempt": 3,
            "devices": [2],
        },
        "moe.json": {
            "id": "moe",
            "ranks": 1,
            "outcome": "interrupted",
            "request": "comment-77",
            "run_id": "456",
            "attempt": 3,
            "devices": [3],
        },
    }


def test_a_rerun_runs_again_targets_whose_earlier_results_do_not_match_this_run(monkeypatch, tmp_path):
    group_targets = [
        {"id": "gemm", "ranks": 1, "outcome": "success", "devices": [0]},
        {"id": "moe", "ranks": 2, "outcome": "success", "devices": [1, 2]},
        {"id": "norm", "ranks": 1, "outcome": "success", "devices": [3]},
        {"id": "rope", "ranks": 1, "outcome": "success", "devices": [4]},
        {"id": "topk", "ranks": 1, "outcome": "success", "devices": [5]},
    ]
    started = run_env(monkeypatch, tmp_path, group_targets, attempt=2, expected_concurrent=5)
    finished = {"outcome": "success", "request": "comment-77", "run_id": "456", "attempt": 1}
    write_artifact_result(tmp_path, "kernel-999-1-0", {**group_targets[0], **finished, "run_id": "999"})
    write_artifact_result(tmp_path, "kernel-456-1-0", {**group_targets[1], **finished, "devices": [1, 3]})
    write_artifact_result(tmp_path, "kernel-456-1-0", {**group_targets[2], **finished}, text="not json")
    write_artifact_result(tmp_path, "kernel-456-2-0", {**group_targets[3], **finished})
    write_artifact_result(tmp_path, "kernel-456-1-0", {**group_targets[4], **finished, "attempt": "1"})

    assert kernel_worker.main(["run"]) == 0

    assert sorted(path.name for path in started.iterdir()) == ["gemm", "moe", "norm", "rope", "topk"]
