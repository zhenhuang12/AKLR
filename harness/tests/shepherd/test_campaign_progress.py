import copy
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import pytest

PROGRESS = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/campaign/progress.py"
SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/a/a.json"
OTHER = "aklr/plugins/aiter/provider/gemm/impls/flydsl/b/b.json"
NOW = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)
BASELINE = "a" * 40
REQUEST = {
    "issue": 5,
    "started": "2026-12-16T00:00:00Z",
    "goal": "Make a 20% faster than aiter on every Point; keep b as is.",
    "targets": [
        {"slug": "a", "schema": SCHEMA, "points": [{"m": 8}], "mode": "optimize", "backend": "flydsl"},
        {"slug": "b", "schema": OTHER, "points": None, "mode": "reoptimize", "backend": "triton", "gpus": 8},
    ],
    "retired": ["b"],
    "deadline": "2027-01-15T00:00:00Z",
}

module_spec = importlib.util.spec_from_file_location("campaign_progress", PROGRESS)
progress = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(progress)


def request(**changes):
    return {name: value for name, value in (copy.deepcopy(REQUEST) | changes).items() if value is not None}


def run_record(slug="a", status="completed", **fields):
    record = {"issue": "5", "slug": slug, "title": f"campaign #5 {slug}", "status": status}
    return record | {"created": "2026-12-16T01:00:00Z", "returned": [], "failed": None} | fields


def ended(reason, **fields):
    return run_record(returned=["result.json"], results={"a": {"ended": reason} | fields})


def calculate(campaigns, request_fields=None, complete=True):
    status = progress.read_status(request(**({"retired": None} | (request_fields or {}))), NOW)
    index = {"campaigns": campaigns, "complete": complete}
    return progress.calculate(status, index, "5", NOW)


def test_read_status_returns_the_trusted_request_unchanged():
    trusted = request(baseline_sha=BASELINE, source_sha256="s" * 64, loop_hours=10, max_rounds=0)
    trusted["targets"][0] |= {"name": "MLA front, blocks 1", "repeat_benchmark": True}

    assert progress.read_status(trusted, NOW) == trusted


def change_target(**fields):
    return [REQUEST["targets"][0] | fields]


@pytest.mark.parametrize(
    "changes",
    [
        {"issue": "5"},
        {"issue": True},
        {"started": "2026-12-16 00:00:00"},
        {"started": "2026-12-17T00:00:00Z"},
        {"goal": " "},
        {"baseline_sha": "main"},
        {"targets": []},
        {"targets": [REQUEST["targets"][0], REQUEST["targets"][0] | {"slug": "c"}]},
        {"targets": [REQUEST["targets"][0], REQUEST["targets"][0]]},
        {"targets": change_target(slug="A")},
        {"targets": change_target(schema="a.json")},
        {"targets": change_target(points={})},
        {"targets": change_target(points=[{"m": float("nan")}])},
        {"targets": change_target(mode="")},
        {"targets": change_target(backend="hip")},
        {"targets": change_target(gpus=0)},
        {"targets": change_target(gpus=True)},
        {"targets": change_target(name=" ")},
        {"targets": change_target(name=1)},
        {"targets": change_target(repeat_benchmark=1)},
        {"targets": change_target(resume={"run_id": 7})},
        {"targets": [{"slug": "a", "schema": SCHEMA}]},
        {"retired": ["c"]},
        {"retired": ["b", "b"]},
        {"deadline": "2026-12-15T00:00:00Z"},
        {"loop_hours": float("nan")},
        {"loop_hours": 0.5},
        {"max_rounds": -1},
        {"gpu_minutes": 720},
        {"experiments": 3},
        {"campaigns_per_gpu": 12},
        {"roofline_target": 0.85},
        {"unknown": 1},
    ],
)
def test_read_status_refuses_a_malformed_request(changes):
    with pytest.raises(ValueError):
        progress.read_status(request(**changes), NOW)


def test_the_same_schema_may_be_two_targets_with_different_points():
    targets = [REQUEST["targets"][0], REQUEST["targets"][0] | {"slug": "a-large", "points": [{"m": 64}]}]

    assert progress.read_status(request(targets=targets, retired=None), NOW)["targets"] == targets


def test_all_points_of_a_schema_overlap_any_subset_of_them():
    targets = [REQUEST["targets"][0], REQUEST["targets"][0] | {"slug": "a-all", "points": None}]

    with pytest.raises(ValueError, match="overlap"):
        progress.read_status(request(targets=targets, retired=None), NOW)


def test_queued_and_running_campaigns_of_the_request_are_active():
    campaigns = {
        "100": run_record(status="queued"),
        "101": run_record("b", status="in_progress"),
        "102": run_record("b", status="in_progress", issue="6"),
        "103": run_record("b", status="queued", created="2026-12-15T23:59:59Z"),
        "104": run_record("c", status="queued"),
    }

    snapshot = calculate(campaigns)

    assert snapshot == {
        "request": request(retired=None),
        "status": "active",
        "active_slugs": ["a", "b"],
        "insufficient_slugs": [],
    }
    assert progress.launchable(snapshot) == []


def test_an_unconfigured_request_launches_nothing():
    index = {"campaigns": {"100": run_record()}, "complete": True}

    assert progress.calculate(None, index, "5", NOW) == {
        "request": None,
        "status": "unconfigured",
        "active_slugs": [],
        "insufficient_slugs": [],
    }


@pytest.mark.parametrize("reason", sorted(progress.COMPLETED_ENDINGS))
def test_a_loop_that_ended_as_kernelforge_ends_it_finishes_its_target(reason):
    snapshot = calculate({"100": ended(reason, loop_started=True)})

    assert snapshot["finished_slugs"] == ["a"] and "blocked_slugs" not in snapshot
    assert progress.launchable(snapshot) == ["b"]


@pytest.mark.parametrize(
    "record",
    [
        ended("crashed", loop_started=True),
        ended(None, loop_started=True, failure={"stage": "loop", "code": None}),
    ],
)
def test_a_loop_that_started_and_crashed_blocks_its_target(record):
    snapshot = calculate({"100": record})

    assert (snapshot["status"], snapshot["blocked_slugs"]) == ("active", ["a"])
    assert progress.launchable(snapshot) == ["b"]


@pytest.mark.parametrize(
    "record",
    [
        run_record(conclusion="failure", failed="the run returned no campaign artifact"),
        run_record(conclusion="cancelled"),
        ended(None, loop_started=False, failure={"stage": "prepare", "code": 1}),
    ],
)
def test_a_run_that_ended_before_its_loop_started_may_be_launched_again(record):
    snapshot = calculate({"100": record})

    assert "blocked_slugs" not in snapshot and "finished_slugs" not in snapshot
    assert progress.launchable(snapshot) == ["a", "b"]


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        ((ended("crashed", loop_started=True), ended("gate_met")), (None, ["a"], [])),
        ((ended("gate_met"), ended("crashed", loop_started=True)), (None, ["a"], [])),
        ((ended("crashed", loop_started=True), run_record(status="queued")), (None, None, ["a"])),
        ((ended("crashed", loop_started=True), run_record(conclusion="failure")), (["a"], None, [])),
    ],
)
def test_a_later_campaign_settles_what_an_earlier_one_left(runs, expected):
    snapshot = calculate({str(100 + number): record for number, record in enumerate(runs)})

    assert (
        snapshot.get("blocked_slugs"),
        snapshot.get("finished_slugs"),
        snapshot["active_slugs"],
    ) == expected


def validated_result(**changes):
    result = {
        "stage": "validated",
        "ended": "gate_met",
        "failure": None,
        "loop_started": True,
        "candidate": "c" * 40,
        "start": BASELINE,
        "head": "d" * 40,
        "validation": {
            "base": BASELINE,
            "head": "d" * 40,
            "problems": [],
            "scored": {"provider": {"min": 1.1, "mean": 1.2, "geomean": 1.2}},
        },
    }
    return result | changes


@pytest.mark.parametrize(
    ("result", "returned", "validated"),
    [
        (validated_result(), ["result.json", "changes.patch"], {"a": "c" * 40}),
        (validated_result(), ["result.json"], None),
        (validated_result(stage="loop"), ["result.json", "changes.patch"], None),
        (validated_result(failure={"stage": "validate"}), ["result.json", "changes.patch"], None),
        (validated_result(start="e" * 40), ["result.json", "changes.patch"], None),
        (validated_result(head="e" * 40), ["result.json", "changes.patch"], None),
        (validated_result(candidate="main"), ["result.json", "changes.patch"], None),
    ],
)
def test_only_a_complete_measurement_of_the_exact_candidate_is_validated(result, returned, validated):
    record = run_record(returned=returned, results={"a": result})

    snapshot = calculate({"100": record}, {"baseline_sha": BASELINE})

    assert snapshot.get("validated") == validated
    assert snapshot["finished_slugs"] == ["a"]


@pytest.mark.parametrize(
    ("stats", "validated"),
    [
        ({"min": 1.1, "mean": 1.2, "geomean": 1.2}, True),
        ({"min": 1.1, "mean": 1.2}, False),
        ({"min": 0, "mean": 1.2, "geomean": 1.2}, False),
        ({"min": float("inf"), "mean": 1.2, "geomean": 1.2}, False),
    ],
)
def test_a_reoptimized_target_is_scored_against_the_original(stats, validated):
    targets = [REQUEST["targets"][0] | {"mode": "reoptimize"}]
    result = validated_result()
    result["validation"]["scored"] = {"original": stats, "provider": {"min": 1, "mean": 1, "geomean": 1}}
    record = run_record(returned=["result.json", "changes.patch"], results={"a": result})

    snapshot = calculate({"100": record}, {"baseline_sha": BASELINE, "targets": targets})

    assert ("validated" in snapshot) == validated


@pytest.mark.parametrize(
    ("deadline", "campaigns", "expected"),
    [
        ("2026-12-16T13:59:59Z", {}, ("deadline", ["a", "b"])),
        ("2026-12-16T14:00:00Z", {}, ("active", [])),
        ("2026-12-16T13:59:59Z", {"100": ended("gate_met")}, ("deadline", ["b"])),
        ("2026-12-16T13:59:59Z", {"100": run_record(status="in_progress")}, ("deadline", ["b"])),
        ("2026-12-16T13:59:59Z", {"100": ended("crashed", loop_started=True)}, ("deadline", ["a", "b"])),
    ],
)
def test_a_target_that_cannot_finish_before_the_deadline_is_insufficient(deadline, campaigns, expected):
    snapshot = calculate(campaigns, {"deadline": deadline})

    assert (snapshot["status"], snapshot["insufficient_slugs"]) == expected
    assert (progress.launchable(snapshot) == []) == (expected[0] == "deadline")


def test_a_retired_target_is_never_insufficient_or_launched():
    snapshot = calculate({}, {"retired": ["b"], "deadline": "2026-12-16T13:00:00Z"})

    assert snapshot["insufficient_slugs"] == ["a"]
    assert progress.launchable(calculate({}, {"retired": ["b"]})) == ["a"]


def test_an_incomplete_listing_launches_nothing():
    snapshot = calculate({"100": run_record(conclusion="failure")}, complete=False)

    assert snapshot["status"] == "incomplete" and progress.launchable(snapshot) == []
