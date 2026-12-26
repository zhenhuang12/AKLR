"""``sample: new``: what is turned away, what becomes of the machine however a step ends, what is kept and used again.
The preflight, the machine, the sampling and admission are the stand-ins: no GPU, no model and no torch. The path on
to a reply with lists is in test_discover_chain.py."""

import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("yaml")  # the recipes of a tree are read for the plan

REPOSITORY = Path(__file__).resolve().parents[3]
SCRIPTS = REPOSITORY / "harness/automations/shepherd/scripts"
sys.path.insert(0, str(SCRIPTS))

from discover import (  # noqa: E402
    fake_machine,
    intake,
    job,
    new_sample,
    provider,
    publish,
    registry,
    simulate,
    verdicts,
)
from discover.demo import new as rehearsal  # noqa: E402

NEEDED = (
    "evidence/pack.py",
    "evidence/tests/synthetic.py",
    "campaign/check/check.py",
    "campaign/rank/rank.py",
)
MISSING = [name for name in NEEDED if not (SCRIPTS / "discover" / name).is_file()]
needs_parts = pytest.mark.skipif(bool(MISSING), reason=f"not in this repository: {', '.join(MISSING)}")


@pytest.fixture(autouse=True)
def programs_find_the_scripts(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(SCRIPTS))


def target(**more):
    said = {"id": "discover", "workload": rehearsal.WORKLOAD, "concurrency": rehearsal.CONCURRENCY}
    return said | {"sample": "new", "request": "comment-1"} | more


def runner(at, fail=None, **limits):
    """The configuration and list of samples of a stand-in runner below ``at``."""
    config = rehearsal.settings(at, REPOSITORY, fail)
    config["limits_s"] |= limits
    (at / "config.json").write_text(json.dumps(config))
    if not (at / "samples.json").exists():
        (at / "samples.json").write_text(json.dumps({"samples": []}))
    return at / "config.json", at / "samples.json"


def take(at, name="run", fail=None, limits=None, **more):
    config, listed = runner(at, fail, **(limits or {}))
    (at / name).mkdir()
    return new_sample.take(target(**more), config, at / name, listed)


def machine_of(at, name="run"):
    path = at / name / "new/machine.json"
    return json.loads(path.read_text()) if path.is_file() else None


def kept(at):
    return registry.samples_of(at / "samples.json"), sorted((at / "kept").glob("*"))


@needs_parts
def test_a_sample_is_taken_kept_read_only_and_used_again(tmp_path):
    entry, source = take(tmp_path)
    assert source.startswith("taken by this run") and "checked to be gone" in source
    assert machine_of(tmp_path)["gone_verified"] and kept(tmp_path)[0] == [entry]
    job.check_sample(entry)  # what the analysis holds every sample to
    for path in (p for p in Path(entry["capture"]).rglob("*")):
        assert not path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
    assert entry["commit"] and "@sha256:" in entry["image"] and entry["phases"] == ["decode", "prefill"]

    # the same measurement: no machine is asked for, though none could be had
    again, source = take(tmp_path, "second", fail="no-start")
    assert (
        again == entry
        and source.startswith("kept from an earlier run")
        and machine_of(tmp_path, "second") is None
    )

    # asked for again: a machine is used; the stand-in's files are the very same, so they are the same sample
    third, source = take(tmp_path, "third", again=True)
    assert third == entry and machine_of(tmp_path, "third")["gone_verified"] and len(kept(tmp_path)[0]) == 1


@needs_parts
@pytest.mark.parametrize(
    "fail, stage, said, machine",
    [
        ("preflight", "preflight", "not verified: plugin", None),
        ("no-start", "machine", "No machine was made", "none"),
        ("never-ready", "machine", "did not come up in time. The machine was stopped and checked", "gone"),
        ("timeout", "machine", "passed its time limit. The machine was stopped and checked", "gone"),
        ("job", "machine", "failed on the machine", "gone"),
        (
            "admission",
            "admission",
            "not passed: disturbance_gate. The machine was stopped and checked",
            "gone",
        ),
    ],
)
def test_a_step_that_does_not_pass_ends_the_run_and_keeps_nothing(tmp_path, fail, stage, said, machine):
    limits = {"start": 1} if fail == "never-ready" else {"capture": 2} if fail == "timeout" else {}
    with pytest.raises(new_sample.Stop) as stop:
        take(tmp_path, fail=fail, limits=limits)
    assert stop.value.stage == f"new sample: {stage}" and said in stop.value.public
    assert str(tmp_path) not in stop.value.public
    assert kept(tmp_path) == ([], [])
    record = machine_of(tmp_path)
    if machine is None:
        assert record is None
    elif machine == "gone":
        assert record["gone_verified"] and record["stopped"]
    else:
        assert record["handle"] is None
    if fail == "preflight":
        assert not (tmp_path / "run/new/capture").exists()


@needs_parts
def test_a_machine_that_cannot_be_stopped_is_not_said_to_be_gone(tmp_path, monkeypatch):
    monkeypatch.setattr(fake_machine, "LINGERS", 30)
    with pytest.raises(new_sample.Stop) as stop:
        take(tmp_path, fail="stop", limits={"capture": 2})
    record = machine_of(tmp_path)
    try:
        assert "was not verified" in stop.value.public and "checked to be gone" not in stop.value.public
        assert record["gone_verified"] is None and "stop_error" in record
    finally:
        fake_machine.Provider(tmp_path / "machine").stop(record["handle"])


@needs_parts
def test_a_sample_whose_machine_was_not_seen_to_be_gone_says_so(tmp_path):
    entry, source = take(tmp_path, fail="unverified")
    assert "was not verified" in source and kept(tmp_path)[0] == [entry]
    assert machine_of(tmp_path)["gone_verified"] is None


def wait_for(said, seconds=60):
    end = time.time() + seconds
    while not said():
        assert time.time() < end
        time.sleep(0.1)


def running(at):
    try:
        return (machine_of(at) or {}).get("state") == "running"
    except ValueError:  # being written
        return False


@needs_parts
@pytest.mark.parametrize("ended_by", [signal.SIGTERM, signal.SIGKILL])
def test_the_machine_of_a_run_that_is_ended_is_given_back(tmp_path, ended_by):
    config, listed = runner(tmp_path, "timeout", capture=60)
    (tmp_path / "run").mkdir()
    program = (
        "import json, sys; from discover import new_sample; "
        "new_sample.take(json.loads(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4])"
    )
    command = [sys.executable, "-B", "-c", program, json.dumps(target()), config, tmp_path / "run", listed]
    held = subprocess.Popen(
        [str(word) for word in command], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    wait_for(lambda: running(tmp_path))
    held.send_signal(ended_by)  # the process this test started
    assert held.wait(timeout=60) != 0
    record = machine_of(tmp_path)
    if ended_by == signal.SIGKILL:  # it could do nothing: reap does, from what it had written
        assert record["gone_verified"] is None
        argv = ["reap", "--config", str(config), "--machine", str(tmp_path / "run/new/machine.json")]
        config.write_text(
            json.dumps(json.loads(config.read_text()) | {"provider_settings": {"state": str(tmp_path)}})
        )
        assert new_sample.main(argv) == 0
        record = machine_of(tmp_path)
    assert record["gone_verified"]
    assert fake_machine.born(record["handle"]["pid"]) != record["handle"]["born"]
    assert kept(tmp_path) == ([], [])


@needs_parts
def test_a_runner_has_to_name_its_programs_and_a_tree_its_commit_names(tmp_path):
    config, listed = runner(tmp_path)
    said = json.loads(config.read_text())
    config.write_text(json.dumps(said | {"programs": {"preflight": ["true"]}}))
    (tmp_path / "one").mkdir()
    with pytest.raises(new_sample.Stop, match="capture, admission"):
        new_sample.take(target(), config, tmp_path / "one", listed)

    tree = tmp_path / "tree"
    tree.mkdir()
    subprocess.run(["git", "init", "-q", str(tree)], check=True, env=os.environ | {"HOME": str(tmp_path)})
    identity = ["-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(
        ["git", "-C", str(tree), *identity, "commit", "-q", "--allow-empty", "-m", "a"], check=True
    )
    (tree / "changed").write_text("x")
    config.write_text(json.dumps(said | {"tree": str(tree), "uncommitted_tree": False}))
    (tmp_path / "two").mkdir()
    with pytest.raises(new_sample.Stop, match="uncommitted changes"):
        new_sample.take(target(), config, tmp_path / "two", listed)


# A program that runs the stand-in, then changes what it wrote and ends with a code of its own.
TAMPER = """
import json, subprocess, sys
from pathlib import Path
document, code, edit, module, *argv = sys.argv[1:]
subprocess.run([sys.executable, "-B", "-m", module, *argv], check=False)
said = json.loads(Path(document).read_text())
space = {"said": said}
exec(edit, space)
Path(document).write_text(json.dumps(space["said"]))
raise SystemExit(int(code))
"""


def tampered(at, stage, edit="pass", code=0):
    """``take`` on a runner whose program of ``stage`` writes what ``edit`` makes of the stand-in's document."""
    config, listed = runner(at)
    (at / "tamper.py").write_text(TAMPER)
    said = json.loads(config.read_text())
    program = said["programs"][stage]
    at_module = program.index("-m") + 1
    document = "{preflight}" if stage == "preflight" else "{admission}"
    said["programs"][stage] = ["{python}", "-B", str(at / "tamper.py"), document, str(code), edit]
    said["programs"][stage] += program[at_module:]
    config.write_text(json.dumps(said))
    (at / "run").mkdir()
    with pytest.raises(new_sample.Stop) as stop:
        new_sample.take(target(), config, at / "run", listed)
    assert stop.value.stage == f"new sample: {stage}"
    assert str(at) not in stop.value.public and str(REPOSITORY) not in stop.value.public
    assert f"stopped at the {stage}; exit code {code}" in stop.value.why
    assert kept(at) == ([], [])
    if stage == "preflight":
        assert machine_of(at) is None and not (at / "machine").exists()
        assert "so no machine was asked for" in stop.value.public
    else:
        assert machine_of(at)["gone_verified"] and "not kept" in stop.value.public
    return stop.value


@needs_parts
def test_a_preflight_that_says_pass_and_ends_with_1_asks_for_no_machine(tmp_path):
    stop = tampered(tmp_path, "preflight", code=1)
    assert stop.public == "The dependency preflight did not pass, so no machine was asked for."


@needs_parts
def test_an_admission_that_says_pass_and_ends_with_1_keeps_nothing(tmp_path):
    stop = tampered(tmp_path, "admission", code=1)
    assert stop.public.startswith("The sample did not pass admission, so it is not kept.")


@needs_parts
@pytest.mark.parametrize(
    "edit, named",
    [
        ('said["checks"] = [c for c in said["checks"] if c["id"] == "sample_present"]', "baseline_present"),
        ('said["checks"] = [{"ok": True}]', "sample_present, baseline_present"),
        ('said["checks"] = [None]', "sample_present, baseline_present"),
    ],
    ids=["only sample_present", "one check without an id", "a check that is null"],
)
def test_an_admission_that_does_not_hold_every_check_keeps_nothing(tmp_path, edit, named):
    assert f"not passed: {named}" in tampered(tmp_path, "admission", edit).public


@needs_parts
@pytest.mark.parametrize(
    "stage, edit",
    [
        ("preflight", 'said["checks"] = [None]'),
        ("preflight", 'said["checks"] = {"image": True}'),
        ("preflight", 'said["verdict"] = ["pass"]'),
        ("preflight", 'said["verified"] = "all"'),
        ("preflight", "said = [1]"),
        ("preflight", 'said["request_file_sha256"] = "0" * 64'),
        ("preflight", 'said["inputs"]["image"] = "another"'),
        ("admission", 'said["checks"] = 7'),
        ("admission", "said = None"),
        ("admission", 'said["capture_sums_sha256"] = "0" * 64'),
    ],
    ids=[
        "a null check",
        "checks no list",
        "a verdict no string",
        "verified no object",
        "no object",
        "of another request",
        "of another image",
        "admission checks no list",
        "admission null",
        "of another sample",
    ],  # fmt: skip
)
def test_a_document_of_another_shape_or_run_is_a_stop_that_can_be_read(tmp_path, stage, edit):
    assert tampered(tmp_path, stage, edit).why


@needs_parts
def test_a_program_that_cannot_be_started_is_a_stop_that_can_be_read(tmp_path):
    config, listed = runner(tmp_path)
    said = json.loads(config.read_text())
    said["programs"]["preflight"] = [str(tmp_path / "absent")]
    config.write_text(json.dumps(said))
    (tmp_path / "run").mkdir()
    with pytest.raises(new_sample.Stop) as stop:
        new_sample.take(target(), config, tmp_path / "run", listed)
    assert stop.value.public == "The dependency preflight could not be started, so no machine was asked for."
    assert str(tmp_path) in stop.value.why and str(tmp_path) not in stop.value.public


def admission(**more):
    checks = [{"id": name, "ok": True} for name in verdicts.ADMISSION]
    return {"verdict": "pass", "capture_sums_sha256": "s", "checks": checks} | more


@pytest.mark.parametrize(
    "said, admits",
    [
        (admission(), True),
        (admission(checks=admission()["checks"] + [{"id": "more", "ok": True}]), True),
        (admission(checks=admission()["checks"] + [{"id": "more", "ok": False}]), False),
        (admission(checks=admission()["checks"] + admission()["checks"][:1]), False),
        (admission(checks=admission()["checks"][1:] + [{"id": verdicts.ADMISSION[0], "ok": 1}]), False),
        (admission(checks=admission()["checks"][1:] + [{"id": verdicts.ADMISSION[0], "ok": "true"}]), False),
        (admission(checks=[]), False),
        (admission(verdict="fail"), False),
        (admission(capture_sums_sha256="t"), False),
    ],
)
def test_admission_needs_each_check_once_and_true(said, admits):
    assert (verdicts.admission_fault(said, "s") is None) is admits


def taken(at):
    """A sample taken and kept below ``at``: (its entry, its plan, a copy of the files it was made of)."""
    entry, _ = take(at)
    plan = json.loads((at / "run/new/plan.json").read_text())
    shutil.copytree(at / "run/new", at / "made")
    return entry, plan, at / "made"


def keep(at, made, plan):
    return registry.add(at / "samples.json", at / "kept", made, plan, REPOSITORY)


@needs_parts
def test_the_same_capture_with_other_step_times_is_another_sample(tmp_path):
    first, plan, made = taken(tmp_path)
    assert keep(tmp_path, made, plan) == first
    step = json.loads((made / "step_time.json").read_text())
    (made / "step_time.json").write_text(json.dumps(step | {"share_denominator_ms": 25.0}))
    second = keep(tmp_path, made, plan)
    assert second["id"] != first["id"] and second["capture_sums_sha256"] == first["capture_sums_sha256"]
    assert (
        json.loads((Path(second["capture"]).parent / "step_time.json").read_text())["share_denominator_ms"]
        == 25
    )
    assert (
        json.loads((Path(first["capture"]).parent / "step_time.json").read_text())["share_denominator_ms"]
        == 12.5
    )
    assert registry.find(tmp_path / "samples.json", plan) == second


@needs_parts
@pytest.mark.parametrize(
    "field, value",
    [
        ("image", "vendor/engine:v1.0.0@sha256:" + "0" * 64),
        ("aiter_stack", "stack"),
        ("recipe_sha256", "0" * 64),
    ],
)
def test_the_same_capture_under_another_image_stack_or_recipe_is_another_sample(tmp_path, field, value):
    first, plan, made = taken(tmp_path)
    other = plan | {field: value}
    assert plan[field] != value and registry.find(tmp_path / "samples.json", other) is None
    second = keep(tmp_path, made, other)
    assert second["id"] != first["id"] and second[field] == value and first[field] == plan[field]
    assert registry.find(tmp_path / "samples.json", other) == second
    assert registry.find(tmp_path / "samples.json", plan) == first


@needs_parts
@pytest.mark.parametrize(
    "name, content",
    [
        ("step_time.json", None),
        ("admission.json", None),
        ("step_time.json", '{"usable": false, "share_denominator_ms": 12.5}'),
        ("step_time.json", '{"usable": true}'),
        ("step_time.json", "[1]"),
        ("admission.json", '{"verdict": "pass"}'),
        ("admission.json", "not json"),
    ],
)
def test_a_sample_without_good_step_times_and_admission_is_not_kept(tmp_path, name, content):
    first, plan, made = taken(tmp_path)
    if content is None:
        (made / name).unlink()
    else:
        (made / name).write_text(content)
    with pytest.raises(registry.Refused):
        keep(tmp_path, made, plan | {"recipe_sha256": "0" * 64})
    assert kept(tmp_path)[0] == [first] and len(kept(tmp_path)[1]) == 1


@needs_parts
@pytest.mark.parametrize("name", ["capture/manifest.json", "step_time.json", "admission.json", "SHA256SUMS"])
def test_a_sealed_file_changed_after_the_sample_was_kept_is_found(tmp_path, name):
    entry, plan, _ = taken(tmp_path)
    changed = Path(entry["capture"]).parent / name
    changed.chmod(0o644)
    changed.write_text(changed.read_text() + " ")
    with pytest.raises(registry.Refused, match="changed after it was sealed"):
        registry.find(tmp_path / "samples.json", plan)
    with pytest.raises(job.Failed, match="changed after it was sealed"):
        job.check_sample(entry)
    with pytest.raises(new_sample.Stop, match="changed after it was sealed"):
        take(tmp_path, "second")
    assert machine_of(tmp_path, "second") is None


def test_a_sample_that_holds_a_link_is_not_kept(tmp_path):
    made, plan = tmp_path / "made", {"workload": "m/t/sglang/w", "concurrency": 1}
    (made / "capture/sources/sglang").mkdir(parents=True)
    (made / "capture/sources/aiter").mkdir()
    manifest = {"workload": "m/t/sglang/w", "requests_in_flight": 1, "windows": []}
    (made / "capture/manifest.json").write_text(json.dumps(manifest))
    (made / "admission.json").write_text("{}")
    (made / "step_time.json").write_text("{}")
    (made / "capture/out").symlink_to("/etc/hostname")
    with pytest.raises(registry.Refused, match="neither a file nor a directory"):
        registry.add(tmp_path / "samples.json", tmp_path / "kept", made, plan, tmp_path)
    assert not (tmp_path / "samples.json").exists()


def ask(body, new_samples, tmp_path):
    repository = simulate.LocalRepository(tmp_path / "issue")
    event = {"issue": {"number": simulate.ISSUE, "body": body}, "sender": {"login": "who"}}
    targets = intake.intake(repository, event, None, "7", new_samples)
    return targets, "\n".join(c["body"] for c in repository.comments), repository


def test_a_new_sample_is_turned_away_unless_it_is_turned_on(tmp_path):
    targets, said, _ = ask(rehearsal.REQUEST, False, tmp_path / "off")
    assert targets is None and "not enabled in this repository" in said and "not supported yet" not in said
    other = rehearsal.REQUEST.replace("/sglang/", "/vllm/")
    targets, said, _ = ask(other, True, tmp_path / "vllm")
    assert targets is None and "not supported yet for this framework" in said and "not enabled" not in said
    targets, _, repository = ask(rehearsal.REQUEST + "again: yes\n", True, tmp_path / "on")
    assert targets == json.loads(repository.dispatched[0]["targets"])
    assert targets[0]["sample"] == "new" and targets[0]["again"] is True
    assert targets[0]["requested_by"] == "who" and targets[0]["request"] == "run-7"


def run_job(at, monkeypatch, *argv, lacking=()):
    """discover.job over the request for a new sample, to the comments."""
    monkeypatch.setattr(job, "missing_modules", lambda: list(lacking))
    (at / "plan.json").write_text(json.dumps({"targets": [target()]}))
    argv = ["--plan", at / "plan.json", "--samples", at / "samples.json", "--out", at / "results", *argv]
    failed = job.main([str(word) for word in [*argv, "--replay", at / "answers"]])
    repository = simulate.LocalRepository(at / "issue")
    results = at / "results"
    assert not publish.publish(repository, simulate.ISSUE, results, "failure" if failed else "success", "URL")
    said = json.loads((results / "reply.json").read_text())
    assert failed and said["ok"] is False and said["phases"] == {}
    assert len(repository.comments) == 1
    return repository.comments[0]["body"]


@needs_parts
def test_the_reply_says_where_taking_a_sample_stopped_and_what_became_of_the_machine(tmp_path, monkeypatch):
    config, _ = runner(tmp_path, "no-start")
    body = run_job(tmp_path, monkeypatch, "--new-samples", config)
    assert "**Not completed.**" in body and "No machine could be started. No machine was made." in body
    assert str(tmp_path) not in body and str(REPOSITORY) not in body


@needs_parts
@pytest.mark.parametrize(
    "enabled, lacking, said",
    [
        (False, (), "not enabled in this repository"),
        (True, ("torch",), "no sample was taken: it lacks torch"),
    ],
)
def test_no_machine_is_asked_for_where_the_runner_does_not_take_samples(
    tmp_path, monkeypatch, enabled, lacking, said
):
    config, _ = runner(tmp_path)
    argv = ["--new-samples", config] if enabled else []
    assert said in run_job(tmp_path, monkeypatch, *argv, lacking=lacking)
    assert not (tmp_path / "results/new").exists() and not (tmp_path / "machine").exists()


def test_a_run_ended_while_the_machine_was_being_made_does_not_say_there_is_none(tmp_path):
    class Interrupted:
        def start(self, job):
            raise KeyboardInterrupt

    record = {}
    with pytest.raises(KeyboardInterrupt):
        provider.run_on(Interrupted(), {"deadline": time.time() + 60}, record, tmp_path / "machine.json", 1)
    assert "not known" in provider.said_of(record) and "No machine was made" not in provider.said_of(record)


def test_a_provider_that_cannot_be_loaded_is_said(tmp_path):
    with pytest.raises(provider.MachineError):
        provider.load(str(tmp_path / "nothing.py"), {})


# The dependency preflight's own documents, not hand-written ones: its program is run on a made-up AITER source and a
# made-up AKLR tree. Nothing is fetched, imported from those trees or run on a GPU.
PREFLIGHT = REPOSITORY / "benchmarks/workload/preflight.py"
needs_preflight = pytest.mark.skipif(
    not PREFLIGHT.is_file(),
    reason="benchmarks/workload/preflight.py (the dependency check) is not in this repository",
)
IMAGE = "vendor/engine:v1.0.0@sha256:" + "b" * 64
ROUTE = "sglang.layers.norm.apply"
SWITCHES = {"AKLR_DISABLE": "0", "AKLR_SGLANG_PLUGIN": "1", "AKLR_AITER_PLUGIN": "1"}


def files(root, said):
    for name, text in said.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def aiter_source(at):
    return files(
        at / "aiter",
        {
            "aiter/__init__.py": "",
            "aiter/plugin/__init__.py": "import os\n"
            'ENTRY_POINT_GROUP = "aiter.plugins"\n'
            "def route(*, op, version=1, supersedes=None):\n    return lambda function: function\n"
            'def configure(providers=None):\n    return os.getenv("AITER_PLUGINS", "1")\n',
            "aiter/ops/__init__.py": "",
            "aiter/ops/gemm.py": "from aiter.plugin import route\n"
            '@route(op="gemm", version=1)\ndef gemm(a, b):\n    return a\n',
        },
    )


def made_up_request(at, serves):
    """A preflight request over a made-up tree whose AKLR serves AITER's op and the framework's route, or nothing."""
    selector = '@selector("gemm", version=1)\ndef select(args, kwargs):\n    return offer(args, run)\n'
    tree = files(
        at / "aklr",
        {
            "pyproject.toml": '[project.entry-points."aiter.plugins"]\naklr = "aklr.plugins.aiter.provider"\n',
            "aklr/plugins/aiter/provider/__init__.py": "",
            "aklr/plugins/aiter/provider/gemm/selector.py": selector if serves else "",
            "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm/0.json": json.dumps(
                {"contract_id": "gemm@1.0", "kernel": {"requires": {"flydsl": ">=0.5"}}}
            ),
            "aklr/plugins/sglang/__init__.py": f'sglang_route("{ROUTE}", versions="1.0.0")\n'
            if serves
            else "",
            "aklr/core/platform/env.py": 'AKLR_AITER_PLUGIN: str = "0"\nAKLR_SGLANG_PLUGIN: str = "0"\n',
        },
    )
    identity = ["-c", "user.name=t", "-c", "user.email=t@t"]
    for argv in (["init", "-q"], ["add", "-A"], [*identity, "commit", "-q", "-m", "a"]):
        subprocess.run(["git", "-C", tree, *argv], check=True, env=os.environ | {"HOME": str(at)})
    held = {
        "framework": {"name": "sglang", "version": "1.0.0"},
        "packages": {
            "amd-aiter": "0.1.30",
            "flydsl": "0.5.3",
            "triton": "3.8.0",
            "torch": "2.11.0",
            "sglang": "1.0.0",
        },
        "aiter_commit": "a" * 40,
        "prebuilt_modules": ["module_aiter_core"],
    }
    recipe = {
        "gpus": 1,
        "launch": {"command": ["sglang", "serve", "--tp-size", "1"], "env": {}},
        "aiter": "image",
    }
    files(
        at,
        {
            "recipe.json": json.dumps(recipe),
            "stack.json": json.dumps({"aiter": "a" * 40, "sglang_image": IMAGE}),
            "images.json": json.dumps(
                {"schema": "dependency-inventory/1", "images": {IMAGE.split("@")[1]: held}, "aiter": {}}
            ),
        },
    )
    source = str(aiter_source(at))
    asked = {
        "schema": "dependency-preflight-request/1",
        "purpose": "capture",
        "framework": {"name": "sglang", "version": "1.0.0"},
        "image": IMAGE,
        "recipe": str(at / "recipe.json"),
        "stack": str(at / "stack.json"),
        "inventory": str(at / "images.json"),
        "aklr": str(tree),
        "aiter": "image",
        "aiter_stack": None,
        "used": [],
        "env": SWITCHES,
        "gpus": 1,
        "sources": {"aiter": source, "aiter_image": source},
    }
    head = subprocess.run(
        ["git", "-C", tree, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    plan = {
        "image": IMAGE,
        "commit": head.stdout.strip(),
        "recipe_sha256": verdicts.digest(verdicts.canonical(recipe)),
    }
    return asked, plan


def preflight_of(at, asked):
    """``(exit code, document, sum of the request)`` of the real program on ``asked``."""
    (at / "request.json").write_text(json.dumps(asked))
    command = [
        sys.executable,
        "-B",
        str(PREFLIGHT),
        "check",
        "--request",
        at / "request.json",
        "--out",
        at / "out.json",
    ]
    done = subprocess.run(
        command, capture_output=True, text=True, timeout=600, env=os.environ | {"HOME": str(at)}
    )
    said = verdicts.read(at / "out.json")
    assert said is not None, done.stdout + done.stderr
    return done.returncode, said, verdicts.digest((at / "request.json").read_bytes())


@needs_preflight
@pytest.mark.parametrize(
    "verdict, serves, env, code, named",
    [
        ("pass", True, SWITCHES, 0, None),
        ("partial", False, SWITCHES, 0, None),
        ("blocked", True, {"AKLR_AITER_PLUGIN": "1"}, 3, ["plugin"]),
    ],
)
def test_the_preflights_own_document_is_read_as_it_means(tmp_path, verdict, serves, env, code, named):
    asked, plan = made_up_request(tmp_path, serves)
    rc, said, of_request = preflight_of(tmp_path, asked | {"env": env})
    assert (rc, said["verdict"]) == (code, verdict), said.get("why")
    fault = verdicts.preflight_fault(said, of_request, plan)
    if named is None:
        assert fault is None, fault
        new_sample.hold_to("preflight", (rc, "", ""), fault)
        assert verdicts.preflight_fault(said, "0" * 64, plan) is not None  # the answer to another request
    else:
        assert fault[0] == named
        with pytest.raises(new_sample.Stop) as stop:
            new_sample.hold_to("preflight", (rc, "", ""), fault)
        assert stop.value.public.endswith("not verified: plugin.") and "exit code 3" in stop.value.why


@needs_parts
@needs_preflight
def test_the_request_of_a_run_is_one_the_preflight_reads(tmp_path):
    config, listed = runner(tmp_path)
    said = json.loads(config.read_text())
    program = [
        "{python}",
        "-B",
        str(PREFLIGHT),
        "check",
        "--request",
        "{preflight_request}",
        "--out",
        "{preflight}",
    ]
    source = str(aiter_source(tmp_path))
    said["programs"]["preflight"] = program
    said["preflight_request"] = {"sources": {"aiter": source, "aiter_image": source}}
    config.write_text(json.dumps(said))
    (tmp_path / "run").mkdir()
    stopped = None
    try:
        new_sample.take(target(), config, tmp_path / "run", listed)
    except new_sample.Stop as stop:
        stopped = stop
    assert stopped is None or stopped.stage == "new sample: preflight", stopped
    work = tmp_path / "run/new"
    answer, plan = (
        json.loads((work / "preflight.json").read_text()),
        json.loads((work / "plan.json").read_text()),
    )
    fault = verdicts.preflight_fault(
        answer, verdicts.digest((work / "preflight_request.json").read_bytes()), plan
    )
    assert (stopped is None) is (fault is None), (stopped, fault)
    # what the program's record of images does not settle: the request itself was understood
    assert answer["request_file_sha256"] == verdicts.digest((work / "preflight_request.json").read_bytes())
    assert answer["verified"]["plugin"]["ok"] and answer["verified"]["server_params"]["ok"], answer["why"]
