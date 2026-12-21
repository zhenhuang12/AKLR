import importlib.util
import io
import json
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
MANAGER = ROOT / "scripts/campaign/manager.py"
PLAYBOOK = ROOT / "playbooks/optimize-and-deliver-kernels.md"
STARTED = "2026-12-14T00:00:00Z"
IMAGE = "lmsysorg/sglang:v1.0.0-rocm10-mi35x@sha256:" + "d" * 64
TARGET = {"schema": "aklr/a/impls/flydsl/a/a.json", "mode": "new", "backend": "flydsl"}
REQUEST = {
    "issue": 5,
    "started": STARTED,
    "goal": "faster",
    "targets": [TARGET | {"slug": "a", "points": None}],
}


spec = importlib.util.spec_from_file_location("campaign_manager", MANAGER)
manager = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manager)
CONFIG = manager.read_json_block(PLAYBOOK, "Task configuration")


class FrozenTime(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 12, 16, tzinfo=tz)


def write_request(runner, request):
    (runner / "request").mkdir(parents=True, exist_ok=True)
    (runner / "request/request.json").write_text(json.dumps(request))


def write_stack(root, image=IMAGE):
    root.mkdir(parents=True, exist_ok=True)
    (root / "stack.json").write_text(json.dumps({"aiter_image": image}))


class FakeClient:
    def __init__(self, compare_status="ahead"):
        self.compare_status, self.paths = compare_status, []

    def request(self, method, path, accept=None, decode=True):
        self.paths.append(path)
        return {"status": self.compare_status}


def accepted_request(**fields):
    rows = [
        TARGET | {"slug": "t0", "points": None},
        TARGET | {"slug": "t1", "points": [{"m": 64}], "schema": "aklr/b/impls/flydsl/b/b.json"},
    ]
    return REQUEST | {"targets": rows} | fields


def check_inputs(monkeypatch, tmp_path, payload=None, ranks=2, issue=None, client=None, **request_fields):
    monkeypatch.setenv("GITHUB_RUN_ID", "77")
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path / "runner"))
    issue = issue or {"state": "open", "labels": [{"name": "shepherd:running"}]}
    monkeypatch.setattr(manager, "datetime", FrozenTime)
    monkeypatch.setattr(manager, "get_github_json", lambda path: issue)
    monkeypatch.setattr(manager, "run_git", lambda root, *args: "a" * 40)
    monkeypatch.setattr(manager, "campaign_validation_errors", lambda *args: ([], ranks))
    monkeypatch.setattr(manager, "GitHubClient", lambda: client or FakeClient())
    write_request(tmp_path / "runner", accepted_request(**request_fields))
    write_stack(tmp_path / "repo")
    return {
        "issue": "5",
        "task": manager.TASK_ID,
        "request_run_id": "123",
        "payload": json.dumps(payload or {"targets": ["t0"]}),
    }


def validate(inputs, tmp_path):
    return manager.validate_and_write_spec(CONFIG, inputs, tmp_path / "repo", tmp_path / "out")


def test_a_one_target_dispatch_writes_its_spec_and_container_env(tmp_path, monkeypatch):
    limits = {"goal": "1.2x", "deadline": "2026-12-16T03:00:00Z", "max_rounds": 6}
    inputs = check_inputs(monkeypatch, tmp_path, {"targets": ["t1"], "model": "m"}, **limits)

    summary = validate(inputs, tmp_path)

    assert (summary["main_sha"], summary["image"], summary["gpus"], summary["timeout_minutes"]) == (
        "a" * 40,
        IMAGE,
        2,
        180,
    )
    campaign = json.loads((tmp_path / "out/spec.json").read_text())
    assert campaign == summary["campaign"]
    assert campaign["target"] == {"schema": "aklr/b/impls/flydsl/b/b.json", "points": [{"m": 64}]}
    assert (campaign["id"], campaign["issue"], campaign["slug"], campaign["model"]) == ("c77", "5", "t1", "m")
    assert {name: campaign[name] for name in limits} == limits
    assert campaign["loop_hours"] == 3
    env = dict(line.split("=", 1) for line in (tmp_path / "out/container.env").read_text().splitlines())
    assert env == {
        "MAIN_SHA": "a" * 40,
        "REPOSITORY": "org/repo",
        "TIMEOUT_MINUTES": "180",
        "CLAUDE_VERSION": CONFIG["runtime"]["claude_version"],
        "EFFORT": CONFIG["runtime"]["effort"],
        "POD_GPUS": "2",
    }


def test_without_a_deadline_a_campaign_gets_the_longest_run_and_the_defaults(tmp_path, monkeypatch):
    inputs = check_inputs(monkeypatch, tmp_path, loop_hours=2)

    summary = validate(inputs, tmp_path)

    assert summary["timeout_minutes"] == manager.progress.MAX_CAMPAIGN_MINUTES
    defaults = {"model": manager.DEFAULT_MODEL, "deadline": None, "max_rounds": 0, "loop_hours": 2}
    assert {name: summary["campaign"][name] for name in defaults} == defaults


def test_a_target_on_its_declared_gpus_is_checked(tmp_path, monkeypatch):
    inputs = check_inputs(monkeypatch, tmp_path, ranks=8)
    request = accepted_request()
    request["targets"][0]["gpus"] = 8
    write_request(tmp_path / "runner", request)

    assert validate(inputs, tmp_path)["gpus"] == 8


@pytest.mark.parametrize(
    ("payload", "request_fields", "match"),
    [
        ({"targets": ["t0", "t1"]}, {}, "exactly one target"),
        ({"targets": []}, {}, "exactly one target"),
        ({"targets": ["t9"]}, {}, "'t9', which is not an unretired target"),
        ({"targets": ["t0"]}, {"retired": ["t0"]}, "'t0', which is not an unretired target"),
        ({"targets": ["t0"], "goal": "2x"}, {}, "'goal', which is not one of targets"),
        ({"targets": ["t0"], "max_rounds": 5}, {}, "'max_rounds', which is not one of targets"),
        ({"targets": ["t0"], "model": "a b"}, {}, "is not a name"),
    ],
)
def test_a_dispatch_names_one_unretired_target_and_nothing_else(
    tmp_path, monkeypatch, payload, request_fields, match
):
    inputs = check_inputs(monkeypatch, tmp_path, payload, **request_fields)
    with pytest.raises(manager.CampaignValidationError, match=match):
        validate(inputs, tmp_path)
    assert not (tmp_path / "out/spec.json").exists()


@pytest.mark.parametrize(
    ("issue", "match"),
    [
        ({"state": "closed", "labels": [{"name": "shepherd:running"}]}, "is closed, not open"),
        ({"state": "open", "labels": [{"name": "shepherd:waiting"}]}, "does not have the label"),
    ],
)
def test_a_dispatch_needs_an_open_running_issue(tmp_path, monkeypatch, issue, match):
    inputs = check_inputs(monkeypatch, tmp_path, issue=issue)
    with pytest.raises(manager.CampaignValidationError, match=match):
        validate(inputs, tmp_path)


@pytest.mark.parametrize("request_file", [None, REQUEST | {"issue": 6}, REQUEST | {"gpu_minutes": 600}])
def test_a_dispatch_needs_its_issues_request(tmp_path, monkeypatch, request_file):
    inputs = check_inputs(monkeypatch, tmp_path)
    (tmp_path / "runner/request/request.json").unlink()
    if request_file is not None:
        write_request(tmp_path / "runner", request_file)
    with pytest.raises(manager.CampaignValidationError, match="no request"):
        validate(inputs, tmp_path)


@pytest.mark.parametrize(
    ("changes", "refused"),
    [
        ({}, False),
        ({"request_run_id": None}, True),
        ({"request_run_id": "x1"}, True),
        ({"request_run_id": 1}, True),
        ({"workspace": "w"}, True),
        ({"task": "other"}, True),
        ({"payload": "not json"}, True),
    ],
)
def test_the_inputs_are_a_runs_inputs(changes, refused):
    inputs = {"issue": "5", "task": manager.TASK_ID, "request_run_id": "123", "payload": '{"targets":["a"]}'}
    inputs = {name: value for name, value in (inputs | changes).items() if value is not None}

    _, reasons = manager.parse_campaign_inputs(inputs, REQUEST)

    assert bool(reasons) == refused


@pytest.mark.parametrize(
    ("declared", "ranks", "match"),
    [(8, 2, "runs on 2 GPUs, not the declared 8"), (None, None, "schema")],
)
def test_a_target_must_run_on_its_declared_gpus(tmp_path, monkeypatch, declared, ranks, match):
    inputs = check_inputs(monkeypatch, tmp_path, ranks=ranks)
    request = accepted_request()
    if declared is not None:
        request["targets"][0]["gpus"] = declared
    write_request(tmp_path / "runner", request)
    if ranks is None:
        monkeypatch.setattr(manager, "campaign_validation_errors", lambda *args: (["schema is wrong"], None))
    with pytest.raises(manager.CampaignValidationError, match=match):
        validate(inputs, tmp_path)


class FakeSchema:
    op_type = "gemm"


@pytest.mark.parametrize(("ranks", "accepted"), [(1, True), (8, True), (9, False), (0, False), (True, False)])
def test_a_schema_runs_on_one_to_eight_gpus_of_a_node(monkeypatch, ranks, accepted):
    registry = type("Registry", (), {"parse_schema": lambda self, data, path: FakeSchema()})()
    bench = type("Bench", (), {"ranks": lambda self, schema: ranks})()
    op_bench = type("OpBench", (), {"for_op": staticmethod(lambda op: bench)})
    monkeypatch.setattr(manager, "main_contracts", lambda root: (registry, op_bench))

    reasons, found = manager.schema_validation_errors(ROOT, TARGET["schema"], "{}", None)

    assert (reasons == [], found) == ((True, ranks) if accepted else (False, None))


@pytest.mark.parametrize(
    "image",
    [
        None,
        "lmsysorg/sglang:v1.0.0-rocm10-mi35x",
        "rocm/aiter:latest@sha256:" + "d" * 64,
        IMAGE.replace("d" * 64, "D" * 64),
    ],
)
def test_the_image_must_be_pinned_and_one_the_gpu_runner_takes(tmp_path, monkeypatch, image):
    inputs = check_inputs(monkeypatch, tmp_path)
    write_stack(tmp_path / "repo", image)
    with pytest.raises(manager.CampaignValidationError, match="aiter_image"):
        validate(inputs, tmp_path)
    assert not (tmp_path / "out/spec.json").exists()


def test_a_vllm_image_is_taken(tmp_path, monkeypatch):
    inputs = check_inputs(monkeypatch, tmp_path)
    image = "vllm/vllm-openai-rocm:v0.35.0-rocm101@sha256:" + "e" * 64
    write_stack(tmp_path / "repo", image)

    assert validate(inputs, tmp_path)["image"] == image


@pytest.mark.parametrize(
    ("deadline", "minutes"),
    [("2026-12-16T02:00:00Z", 120), ("2026-12-16T01:59:59Z", None), ("2026-12-16T05:00:00Z", 200)],
)
def test_a_campaign_runs_until_the_deadline_only_if_it_fits(tmp_path, monkeypatch, deadline, minutes):
    inputs = check_inputs(monkeypatch, tmp_path, deadline=deadline)
    if minutes is None:
        with pytest.raises(manager.CampaignValidationError, match="119 minutes are left, under the 120"):
            validate(inputs, tmp_path)
        return
    assert validate(inputs, tmp_path)["timeout_minutes"] == minutes
    assert f"TIMEOUT_MINUTES={minutes}\n" in (tmp_path / "out/container.env").read_text()


def test_every_campaign_runs_from_the_accepted_baseline(tmp_path, monkeypatch):
    client = FakeClient()
    inputs = check_inputs(monkeypatch, tmp_path, client=client, baseline_sha="b" * 40)
    monkeypatch.setattr(
        manager, "run_git", lambda root, *args: "b" * 40 if root.name == "shepherd-baseline" else "a" * 40
    )
    write_stack(tmp_path / "repo/shepherd-baseline")
    checked = []
    monkeypatch.setattr(
        manager, "campaign_validation_errors", lambda campaign, root: checked.append(root.name) or ([], 1)
    )

    summary = validate(inputs, tmp_path)

    assert summary["main_sha"] == "b" * 40 and checked == ["shepherd-baseline"]
    assert client.paths == [f"/compare/{'b' * 40}...{'a' * 40}"]
    assert f"MAIN_SHA={'b' * 40}\n" in (tmp_path / "out/container.env").read_text()


@pytest.mark.parametrize(
    ("status", "checkout", "match"),
    [
        ("diverged", "b" * 40, "not in the history of main"),
        ("ahead", "c" * 40, "baseline checkout does not match"),
    ],
)
def test_a_baseline_outside_main_is_refused(tmp_path, monkeypatch, status, checkout, match):
    inputs = check_inputs(monkeypatch, tmp_path, client=FakeClient(status), baseline_sha="b" * 40)
    monkeypatch.setattr(
        manager, "run_git", lambda root, *args: checkout if root.name == "shepherd-baseline" else "a" * 40
    )
    with pytest.raises(manager.CampaignValidationError, match=match):
        validate(inputs, tmp_path)


def zipped_files(files):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as packed:
        for name, data in files.items():
            packed.writestr(name, data)
    return archive.getvalue()


RESULT = {
    "stage": "validated",
    "ended": "gate_met",
    "failure": None,
    "loop_started": True,
    "loop_exit_code": 0,
    "loop": {"iteration": 4, "log": "long"},
    "candidate": "c" * 40,
    "start": "a" * 40,
    "head": "d" * 40,
    "validation": {"base": "a" * 40, "head": "d" * 40, "problems": [], "scored": {}, "points": ["many"]},
}


def run(status="completed", attempt=1, title="campaign #5 a"):
    return {
        "id": 9,
        "run_attempt": attempt,
        "display_title": title,
        "status": status,
        "conclusion": "success" if status == "completed" else None,
        "created_at": STARTED,
        "updated_at": STARTED,
        "html_url": "https://github.com/org/repo/actions/runs/9",
    }


def serve_artifacts(monkeypatch, artifacts, archive):
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")
    monkeypatch.setattr(manager, "fetch_paginated_items", lambda path, key: (artifacts, len(artifacts), True))
    monkeypatch.setattr(manager, "download_artifact", lambda artifact, size: archive)


def test_a_completed_run_returns_its_campaigns_files_and_evidence(tmp_path, monkeypatch):
    files = {"result.json": json.dumps(RESULT), "changes.patch": "diff", "log_tail.txt": "tail", "x.txt": "x"}
    serve_artifacts(monkeypatch, [{"id": 1, "name": "campaign-2", "size_in_bytes": 100}], zipped_files(files))

    record = manager.collect_run_record(run(attempt=2), tmp_path, 1 << 20)

    assert (record["issue"], record["slug"], record["attempt"], record["failed"]) == ("5", "a", 2, None)
    assert record["returned"] == ["result.json", "changes.patch", "log_tail.txt"]
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "changes.patch",
        "log_tail.txt",
        "result.json",
    ]
    validation = {key: RESULT["validation"][key] for key in ("base", "head", "problems", "scored")}
    evidence = {key: RESULT[key] for key in (*manager.LOOP_FIELDS, *manager.CANDIDATE_FIELDS)}
    assert record["results"] == {"a": evidence | {"iteration": 4, "validation": validation}}


def test_a_result_without_a_patch_carries_no_candidate(tmp_path, monkeypatch):
    archive = zipped_files({"result.json": json.dumps(RESULT)})
    serve_artifacts(monkeypatch, [{"id": 1, "name": "campaign-1", "size_in_bytes": 100}], archive)

    record = manager.collect_run_record(run(), tmp_path, 1 << 20)

    assert set(record["results"]["a"]) == {*manager.LOOP_FIELDS, "iteration"}


@pytest.mark.parametrize(
    "artifacts",
    [
        [],
        [{"id": 1, "name": "campaign-1", "size_in_bytes": 100, "expired": True}],
        [{"id": 1, "name": "campaign-2", "size_in_bytes": 100}],
    ],
)
def test_a_completed_run_without_its_attempts_artifact_returned_nothing(tmp_path, monkeypatch, artifacts):
    serve_artifacts(monkeypatch, artifacts, None)

    record = manager.collect_run_record(run(), tmp_path, 1 << 20)

    assert (record["failed"], record["returned"]) == ("the run returned no campaign artifact", [])
    assert "results" not in record


@pytest.mark.parametrize(
    ("artifact", "archive", "failed"),
    [
        ({"id": 1, "name": "campaign-1", "size_in_bytes": 2 << 20}, b"", "ValueError"),
        ({"id": 1, "name": "campaign-1", "size_in_bytes": 100}, b"not a zip", "BadZipFile"),
        (
            {"id": 1, "name": "campaign-1", "size_in_bytes": 100},
            zipped_files({"result.json": "{"}),
            "JSONDecode",
        ),
    ],
)
def test_an_unreadable_artifact_is_reported(tmp_path, monkeypatch, artifact, archive, failed):
    serve_artifacts(monkeypatch, [artifact], archive)

    record = manager.collect_run_record(run(), tmp_path, 1 << 20)

    assert record["failed"].startswith(failed)


@pytest.mark.parametrize("status", ["queued", "in_progress"])
def test_an_open_run_is_recorded_without_reading_artifacts(tmp_path, monkeypatch, status):
    monkeypatch.setattr(manager, "fetch_paginated_items", lambda *args: pytest.fail("read artifacts"))

    record = manager.collect_run_record(run(status, title="campaign #5 a-large"), tmp_path, 1 << 20)

    assert (record["slug"], record["status"], record["returned"], record["failed"]) == (
        "a-large",
        status,
        [],
        None,
    )


def test_a_run_of_another_title_has_no_slug(tmp_path, monkeypatch):
    record = manager.collect_run_record(run("queued", title="campaign #5 a x2"), tmp_path, 1 << 20)

    assert (record["issue"], record["slug"]) == (None, None)


def dispatched_run(run_id, title="campaign #5 a", **fields):
    head = {"full_name": "org/repo"}
    common = {"event": "workflow_dispatch", "head_branch": "main", "head_repository": head}
    return run("queued", title=title) | common | {"id": run_id} | fields


@pytest.mark.parametrize(
    ("request_file", "since"),
    [
        (REQUEST, STARTED),
        (REQUEST | {"issue": 6}, "2026-12-13T00:00:00Z"),
        (REQUEST | {"campaigns_per_gpu": 4}, "2026-12-13T00:00:00Z"),
        ("not json", "2026-12-13T00:00:00Z"),
        (None, "2026-12-13T00:00:00Z"),
    ],
)
def test_collect_reads_the_requests_runs_since_it_started(tmp_path, monkeypatch, request_file, since):
    (tmp_path / "shepherd-wake.json").write_text('{"running":5,"resume":null}')
    if isinstance(request_file, dict):
        write_request(tmp_path, request_file)
    elif request_file is not None:
        (tmp_path / "request").mkdir()
        (tmp_path / "request/request.json").write_text(request_file)
    runs = [
        dispatched_run(10),
        dispatched_run(11, title="campaign #6 a"),
        dispatched_run(12, event="push"),
        dispatched_run(13, head_branch="feature"),
    ]
    queries = []

    def list_runs(path, key, start):
        queries.append(start.strftime(manager.progress.TIME_FORMAT))
        return runs

    monkeypatch.setattr(manager, "datetime", FrozenTime)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")
    monkeypatch.setattr(manager, "fetch_items_created", list_runs)
    out = tmp_path / "results"

    assert manager.main(["collect-results", "--playbook", str(PLAYBOOK), "--out", str(out)]) == 0

    assert queries == [since]
    index = json.loads((out / "index.json").read_text())
    assert list(index["campaigns"]) == ["10"] and index["complete"]
    snapshot = json.loads((out / "progress.json").read_text())
    if since == STARTED:
        assert snapshot["request"] == request_file
        assert (snapshot["active_slugs"], snapshot["launchable"]) == (["a"], [])
        assert index["targets"] == request_file["targets"]
    else:
        assert (snapshot["request"], snapshot["status"]) == (None, "unconfigured")
        assert "launchable" not in snapshot


def test_a_failed_listing_leaves_the_index_incomplete(tmp_path, monkeypatch):
    (tmp_path / "shepherd-wake.json").write_text('{"running":5,"resume":null}')
    write_request(tmp_path, REQUEST)

    def fail(*args):
        raise RuntimeError("GitHub counts too many")

    monkeypatch.setattr(manager, "datetime", FrozenTime)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setattr(manager, "fetch_items_created", fail)
    out = tmp_path / "results"

    assert manager.main(["collect-results", "--playbook", str(PLAYBOOK), "--out", str(out)]) == 0

    assert not json.loads((out / "index.json").read_text())["complete"]
    snapshot = json.loads((out / "progress.json").read_text())
    assert (snapshot["status"], snapshot["launchable"]) == ("incomplete", [])


def test_collect_harvests_the_resumed_and_open_runs_it_did_not_list(tmp_path, monkeypatch):
    (tmp_path / "shepherd-wake.json").write_text(
        '{"running":null,"resume":{"issue":5,"run_id":"20","attempt":2}}'
    )
    write_request(tmp_path, REQUEST)
    fetched = []

    def fetch_request_run(client, run_id, issue, minimum_attempt=1):
        fetched.append((run_id, issue, minimum_attempt))
        return dispatched_run(int(run_id))

    monkeypatch.setattr(manager, "datetime", FrozenTime)
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")
    monkeypatch.setattr(manager, "fetch_items_created", lambda *args: [dispatched_run(10)])
    monkeypatch.setattr(manager, "GitHubClient", FakeClient)
    monkeypatch.setattr(manager.kernel_campaign, "fetch_request_run", fetch_request_run)
    out = tmp_path / "results"
    argv = ["collect-results", "--playbook", str(PLAYBOOK), "--out", str(out), "--open-runs", "[10, 30]"]

    assert manager.main(argv) == 0

    assert fetched == [("20", "5", 2), ("30", "5", 1)]
    assert sorted(json.loads((out / "index.json").read_text())["campaigns"]) == ["10", "20", "30"]


def test_unscoped_collect_writes_no_progress(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "org/repo")
    monkeypatch.setattr(manager, "fetch_items_created", lambda *args: [])
    out = tmp_path / "results"
    assert manager.main(["collect-results", "--playbook", str(PLAYBOOK), "--out", str(out)]) == 0
    assert json.loads((out / "index.json").read_text()) == {"campaigns": {}, "complete": True}
    assert not (out / "progress.json").exists()


@pytest.mark.parametrize(
    "handoff",
    [
        '{"running":5}',
        '{"running":0,"resume":null}',
        '{"running":5,"resume":{"issue":5,"run_id":"20","attempt":1}}',
        '{"running":null,"resume":{"issue":5,"run_id":"20","attempt":1,"index":0}}',
    ],
)
def test_a_malformed_wake_handoff_is_refused(tmp_path, handoff):
    (tmp_path / "shepherd-wake.json").write_text(handoff)
    with pytest.raises(ValueError, match="not a wake handoff"):
        manager.read_wake_handoff(tmp_path / "shepherd-wake.json")


def dispatch(slug, **fields):
    inputs = {"task": manager.TASK_ID, "issue": "5", "request_run_id": "123"}
    return inputs | {"payload": json.dumps({"targets": [slug]} | fields)}


ACCEPTED = REQUEST | {
    "targets": [TARGET | {"slug": slug, "points": [{"m": n}]} for n, slug in enumerate("abc")]
}
SNAPSHOT = {"status": "active", "active_slugs": ["c"], "insufficient_slugs": []}


@pytest.mark.parametrize(
    ("batch", "error"),
    [
        ([dispatch("a"), dispatch("b")], None),
        ([dispatch("a"), dispatch("a")], "dispatched twice"),
        ([dispatch("c")], "unavailable"),
        ([dispatch("d")], "not an unretired target"),
        ([dispatch("a", resume={"run_id": 7})], "'resume', which is not one of"),
        ([dispatch("a") | {"workspace": "test"}], "'workspace', which is not a run's"),
    ],
)
def test_each_dispatch_is_one_launchable_target_once(batch, error):
    if error:
        with pytest.raises(ValueError, match=error):
            manager.validate_dispatches(batch, ACCEPTED, SNAPSHOT)
    else:
        manager.validate_dispatches(batch, ACCEPTED, SNAPSHOT)


def plan(monkeypatch, tmp_path, proposed, items, accepted=ACCEPTED, slots=1):
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setenv("ISSUE", "5")
    monkeypatch.setenv("CAMPAIGN", "1")
    monkeypatch.setenv("AGENT_OUTPUT", str(tmp_path / "output.json"))
    monkeypatch.setenv("DELIVERY_SLOTS", str(slots))
    (tmp_path / "proposed").mkdir()
    (tmp_path / "proposed/request.json").write_text(json.dumps(proposed))
    (tmp_path / "campaign-progress").mkdir()
    snapshot = SNAPSHOT | {"request": accepted}
    (tmp_path / "campaign-progress/progress.json").write_text(json.dumps(snapshot))
    (tmp_path / "output.json").write_text(json.dumps({"items": items}))


@pytest.mark.parametrize(
    ("accepted", "proposed", "refused"),
    [
        (ACCEPTED, ACCEPTED, False),
        (ACCEPTED, ACCEPTED | {"retired": ["b"]}, False),
        (ACCEPTED | {"retired": ["b"]}, ACCEPTED | {"retired": ["b", "c"]}, False),
        (ACCEPTED | {"retired": ["b"]}, ACCEPTED, True),
        (ACCEPTED, ACCEPTED | {"goal": "2x"}, True),
        (ACCEPTED, ACCEPTED | {"deadline": "2026-12-30T00:00:00Z"}, True),
        (ACCEPTED, ACCEPTED | {"targets": ACCEPTED["targets"][:2]}, True),
    ],
)
def test_a_running_requests_parameters_and_retired_targets_are_immutable(
    tmp_path, monkeypatch, accepted, proposed, refused
):
    plan(monkeypatch, tmp_path, proposed, [dispatch_item("a")], accepted)
    if refused:
        with pytest.raises(ValueError, match="immutable"):
            manager.check_plan()
    else:
        manager.check_plan()


def dispatch_item(slug):
    return {"type": "dispatch_workflow", "inputs": dispatch(slug)}


def test_a_plan_cannot_dispatch_a_target_it_retires(tmp_path, monkeypatch):
    plan(monkeypatch, tmp_path, ACCEPTED | {"retired": ["a"]}, [dispatch_item("a")])
    with pytest.raises(ValueError, match="not an unretired target"):
        manager.check_plan()


def test_a_dispatching_request_must_stay_running(tmp_path, monkeypatch):
    label = {"type": "replace_label", "label_to_add": "shepherd:done"}
    plan(monkeypatch, tmp_path, ACCEPTED, [dispatch_item("a"), label])
    with pytest.raises(ValueError, match="must stay running"):
        manager.check_plan()


def test_excess_deliveries_and_what_depends_on_them_are_withheld(tmp_path, monkeypatch):
    items = [
        {"type": "create_pull_request", "output_id": "pr1"},
        {"type": "create_pull_request", "output_id": "pr2"},
        {"type": "add_comment", "depends-on": "pr2"},
        {"type": "add_comment", "depends-on": ["pr1"]},
        {"type": "replace_label", "label_to_add": "shepherd:running"},
        dispatch_item("a"),
    ]
    plan(monkeypatch, tmp_path, ACCEPTED, items)

    manager.check_plan()

    kept = json.loads((tmp_path / "output.json").read_text())["items"]
    assert kept == [items[0], items[3], items[5]]


@pytest.mark.parametrize(
    ("proposed", "match"),
    [
        (ACCEPTED, "Record baseline and ranks"),
        (ACCEPTED | {"baseline_sha": "a" * 40}, "Record baseline and ranks"),
        (
            ACCEPTED
            | {"baseline_sha": "a" * 40, "targets": [row | {"gpus": 1} for row in ACCEPTED["targets"]]},
            None,
        ),
        (
            ACCEPTED
            | {
                "baseline_sha": "a" * 40,
                "targets": [row | {"gpus": 1, "mode": "optimize"} for row in ACCEPTED["targets"]],
            },
            "new or reoptimize",
        ),
    ],
)
def test_a_new_request_records_its_baseline_ranks_and_source(tmp_path, monkeypatch, proposed, match):
    plan(monkeypatch, tmp_path, proposed, [])
    monkeypatch.delenv("CAMPAIGN")
    monkeypatch.setenv("SOURCE_SHA256", "s" * 64)
    if match:
        with pytest.raises(ValueError, match=match):
            manager.check_plan()
        return
    manager.check_plan()
    assert json.loads((tmp_path / "proposed/request.json").read_text()) == proposed | {
        "source_sha256": "s" * 64
    }


@pytest.mark.parametrize(
    ("relabeled", "source", "kept"), [("false", "n", True), ("true", "s", True), ("true", "n", False)]
)
def test_a_request_is_replaced_only_when_its_source_changed_on_relabel(
    tmp_path, monkeypatch, relabeled, source, kept
):
    rows = [row | {"gpus": 1} for row in ACCEPTED["targets"]]
    previous = ACCEPTED | {"baseline_sha": "a" * 40, "targets": rows, "source_sha256": "s" * 64}
    proposed = previous | {"goal": "2x", "source_sha256": None}
    proposed = {name: value for name, value in proposed.items() if value is not None}
    plan(monkeypatch, tmp_path, proposed, [])
    monkeypatch.delenv("CAMPAIGN")
    monkeypatch.setenv("SOURCE_SHA256", source * 64)
    monkeypatch.setenv("REQUEST_RUN", "123")
    monkeypatch.setenv("RELABELED", relabeled)
    (tmp_path / "campaign-progress/request.json").write_text(json.dumps(previous))

    manager.check_plan()

    written = json.loads((tmp_path / "proposed/request.json").read_text())
    assert written == (previous if kept else proposed | {"source_sha256": source * 64})
