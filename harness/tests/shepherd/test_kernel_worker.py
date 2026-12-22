import importlib
import json
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))
kernel_scenario = importlib.import_module("kernel.kernel_scenario")
kernel_worker = importlib.import_module("kernel.kernel_worker")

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
sys.exit({{"success": 0, "failure": 1, "interrupted": 75, "stopped": 76, "unmet": 77}}[target["outcome"]])
"""


def plan(monkeypatch, tmp_path, targets):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("INPUTS", json.dumps({"issue": "12", "targets": json.dumps(targets)}))
    monkeypatch.setenv("GITHUB_SHA", HEAD)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    kernel_scenario.KernelScenario().main(["plan"])


def target(target_id, ranks=1, outcome="success"):
    return {"id": target_id, "ranks": ranks, "outcome": outcome}


def result(planned, outcome, devices, goal_met=None):
    return {"target": planned, "outcome": outcome, "goal_met": goal_met, "details": {"devices": devices}}


def run_env(monkeypatch, tmp_path, group_targets, expected_concurrent):
    worker_dir = tmp_path / "worker"
    worker_dir.mkdir()
    fake_worker = worker_dir / "fake_worker.py"
    fake_worker.write_text(FAKE_WORKER.format(expected_concurrent=expected_concurrent))
    monkeypatch.setattr(kernel_worker, "TARGET_COMMAND", [sys.executable, str(fake_worker)])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROUP_TARGETS", json.dumps(group_targets))
    for name in ("ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        monkeypatch.delenv(name, raising=False)
    return worker_dir / "started"


def read_results(tmp_path):
    return {path.name: json.loads(path.read_text()) for path in (tmp_path / "results").iterdir()}


def test_plan_splits_targets_in_order_into_eight_device_groups(monkeypatch, tmp_path):
    targets = [
        {"id": "gemm-a", "ranks": 4},
        {"id": "gemm-b", "ranks": 2, "outcome": "failure"},
        {"id": "moe", "ranks": 4, "outcome": "stopped"},
        {"id": "norm"},
    ]
    plan(monkeypatch, tmp_path, targets)

    group_0 = [target("gemm-a", 4), target("gemm-b", 2, "failure")]
    group_1 = [target("moe", 4, "stopped"), target("norm", 1)]
    assert json.loads((tmp_path / "output").read_text().removeprefix("matrix=")) == {
        "include": [{"group": 0, "targets": group_0}, {"group": 1, "targets": group_1}]
    }
    assert json.loads((tmp_path / "plan.json").read_text()) == {
        "issue": "12",
        "workflow": "kernel-campaign",
        "head": HEAD,
        "targets": [*group_0, *group_1],
    }


@pytest.mark.parametrize(
    "fields, error",
    [
        ({"ranks": 0}, "ranks"),
        ({"ranks": 9}, "ranks"),
        ({"ranks": "2"}, "ranks"),
        ({"ranks": True}, "ranks"),
        ({"outcome": "skip"}, "outcome"),
        ({"devices": [0]}, "devices"),
    ],
)
def test_plan_rejects_targets_outside_the_interface(monkeypatch, tmp_path, fields, error):
    with pytest.raises(SystemExit, match=error):
        plan(monkeypatch, tmp_path, [{"id": "gemm", **fields}])
    refused = json.loads((tmp_path / "plan.json").read_text())
    assert error in refused["refused"] and "targets" in refused


def test_run_starts_every_target_at_once_on_its_devices_and_fails_after_all_finish(monkeypatch, tmp_path):
    group_targets = [
        target("gemm-a", 2),
        target("gemm-b", 1, "failure"),
        target("moe", 1, "interrupted"),
        target("norm", 1, "stopped"),
    ]
    started = run_env(monkeypatch, tmp_path, group_targets, expected_concurrent=4)

    assert kernel_worker.main(["run"]) == 1

    assert {path.name: path.read_text() for path in started.iterdir()} == {
        "gemm-a": "0,1|",
        "gemm-b": "2|",
        "moe": "3|",
        "norm": "4|",
    }
    gemm_a, gemm_b, moe, norm = group_targets
    assert read_results(tmp_path) == {
        "gemm-a.json": result(gemm_a, "success", [0, 1], goal_met=True),
        "gemm-b.json": result(gemm_b, "failure", [2]),
        "moe.json": result(moe, "interrupted", [3]),
        "norm.json": result(norm, "stopped", [4]),
    }


def test_run_succeeds_when_every_target_succeeds_or_stops(monkeypatch, tmp_path):
    group_targets = [
        target("gemm", 1),
        target("moe", 1, "stopped"),
    ]
    run_env(monkeypatch, tmp_path, group_targets, expected_concurrent=2)

    assert kernel_worker.main(["run"]) == 0

    assert {result["outcome"] for result in read_results(tmp_path).values()} == {"success", "stopped"}


def test_run_records_a_finished_target_that_missed_its_goal(monkeypatch, tmp_path):
    group_targets = [target("gemm", 1, "unmet")]
    run_env(monkeypatch, tmp_path, group_targets, expected_concurrent=1)

    assert kernel_worker.main(["run"]) == 0

    assert read_results(tmp_path)["gemm.json"] == result(group_targets[0], "success", [0], goal_met=False)


def test_run_selects_target_devices_among_the_eight_the_runner_exposes_through_rocr(monkeypatch, tmp_path):
    group_targets = [target("gemm", 2)]
    started = run_env(monkeypatch, tmp_path, group_targets, expected_concurrent=1)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "8,9,10,11,12,13,14,15")

    assert kernel_worker.main(["run"]) == 0

    assert (started / "gemm").read_text() == "0,1|8,9,10,11,12,13,14,15"


@pytest.mark.parametrize(
    "name, value",
    [("ROCR_VISIBLE_DEVICES", "0,1,2,3"), ("CUDA_VISIBLE_DEVICES", "0"), ("GPU_DEVICE_ORDINAL", "0")],
)
def test_run_refuses_device_selection_that_conflicts_with_its_own(monkeypatch, tmp_path, name, value):
    group_targets = [target("gemm", 1)]
    started = run_env(monkeypatch, tmp_path, group_targets, expected_concurrent=1)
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
    kernel_target = target("gemm", ranks, outcome)
    return kernel_worker.main(["target", json.dumps(kernel_target)])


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
        ("unmet", 1, 77),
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


def test_a_rerun_skips_finished_targets_and_keeps_their_results(monkeypatch, tmp_path):
    group_targets = [
        target("gemm-a", 2),
        target("gemm-b", 1, "failure"),
        target("moe", 1, "interrupted"),
        target("norm", 1, "stopped"),
        target("rope", 1),
    ]
    started = run_env(monkeypatch, tmp_path, group_targets, expected_concurrent=3)
    gemm_a, gemm_b, moe, norm, rope = group_targets
    restored = {
        "gemm-a.json": result(gemm_a, "success", [0, 1], goal_met=True),
        "gemm-b.json": result(gemm_b, "failure", [2]),
        "norm.json": result(norm, "stopped", [4]),
        "rope.json": result({**rope, "ranks": 2}, "success", [5, 6], goal_met=True),
    }
    (tmp_path / "results").mkdir()
    for name, saved in restored.items():
        (tmp_path / "results" / name).write_text(json.dumps(saved))

    assert kernel_worker.main(["run"]) == 1

    assert sorted(path.name for path in started.iterdir()) == ["gemm-b", "moe", "rope"]
    assert read_results(tmp_path) == {
        **restored,
        "gemm-b.json": result(gemm_b, "failure", [0]),
        "moe.json": result(moe, "interrupted", [1]),
        "rope.json": result(rope, "success", [2], goal_met=True),
    }
