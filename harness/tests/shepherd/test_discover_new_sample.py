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
    weights_first,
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
    assert source.startswith("made by stand-ins in a rehearsal") and "stand-in machine was stopped" in source
    assert machine_of(tmp_path)["gone_verified"] and kept(tmp_path)[0] == [entry]
    job.check_sample(entry)  # what the analysis holds every sample to
    for path in (p for p in Path(entry["capture"]).rglob("*")):
        assert not path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
    assert entry["commit"] and "@sha256:" in entry["image"] and entry["phases"] == ["decode", "prefill"]

    # the same measurement: no machine is asked for, though none could be had
    again, source = take(tmp_path, "second", fail="no-start")
    assert (
        again == entry
        and source.startswith("a rehearsal's, made by stand-ins and kept from")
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
        ("no-start", "machine", "No stand-in machine was made", "none"),
        (
            "never-ready",
            "machine",
            "did not come up in time. The stand-in machine was stopped and checked",
            "gone",
        ),
        ("timeout", "machine", "passed its time limit. The stand-in machine was stopped and checked", "gone"),
        ("job", "machine", "failed on the machine", "gone"),
        (
            "admission",
            "admission",
            "not passed: disturbance_gate. The stand-in machine was stopped and checked",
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
    repository(tmp_path, tree)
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
        pytest.param("preflight", 'said["checks"] = [None]', id="a null check"),
        pytest.param("preflight", 'said["checks"] = {"image": True}', id="checks no list"),
        pytest.param("preflight", 'said["verdict"] = ["pass"]', id="a verdict no string"),
        pytest.param("preflight", 'said["verified"] = "all"', id="verified no object"),
        pytest.param("preflight", "said = [1]", id="no object"),
        pytest.param("preflight", 'said["request_file_sha256"] = "0" * 64', id="of another request"),
        pytest.param("preflight", 'said["inputs"]["image"] = "another"', id="of another image"),
        pytest.param("preflight", 'said["weights"] = {"status": "missing"}', id="weights missing"),
        pytest.param("preflight", 'del said["weights"]', id="nothing on weights"),
        pytest.param("admission", 'said["checks"] = 7', id="admission checks no list"),
        pytest.param("admission", "said = None", id="admission null"),
        pytest.param("admission", 'said["capture_sums_sha256"] = "0" * 64', id="of another sample"),
        pytest.param("admission", 'said["step_time_sha256"] = "0" * 64', id="of other step times"),
        pytest.param("admission", 'said["schema"] = "sample-admission/0"', id="another schema"),
    ],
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
    said = {
        "schema": "sample-admission/1",
        "verdict": "pass",
        "capture_sums_sha256": "s",
        "step_time_sha256": "t",
    }
    return said | {"checks": checks} | more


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
        (admission(capture_sums_sha256="u"), False),
        (admission(step_time_sha256="u"), False),
        (admission(schema="sample-admission/0"), False),
    ],
)
def test_admission_needs_each_check_once_and_true(said, admits):
    assert (verdicts.admission_fault(said, "s", "t") is None) is admits


@pytest.mark.parametrize(
    "repos, accepted, goes",
    [
        ([{"repo": "a/b", "license": "mit"}], (), True),
        ([{"repo": "a/b", "license": None}], (), False),
        ([{"repo": "a/b", "license": ""}], (), False),
        ([{"repo": "a/b", "license": "Other"}], (), False),
        ([{"repo": "a/b", "license": "unknown"}], (), False),
        ([{"repo": "a/b"}], (), False),
        ([{"repo": "a/b", "license": "mit"}, {"repo": "c/d", "license": None}], (), False),
        ([{"repo": "a/b", "license": None}], ["a/b"], True),
        ([], (), False),
        (None, (), False),
    ],
)
def test_weights_that_are_there_need_a_licence_that_was_read_or_accepted(repos, accepted, goes):
    plan = {"image": "i", "commit": "c", "recipe_sha256": "r"}
    said = {
        "schema": verdicts.PREFLIGHT,
        "verdict": "pass",
        "request_file_sha256": "q",
        "weights": {"status": "present", "repos": repos},
        "verified": {name: {"ok": True} for name in verdicts.VERIFIED},
        "checks": [],
        "inputs": {"image": "i", "aklr_commit": "c", "recipe_json_sha256": "r"},
    }
    fault = verdicts.preflight_fault(said, "q", plan, accepted)
    assert (fault is None) is goes, fault
    if not goes:
        assert fault[0] == ["licence"]


@pytest.mark.parametrize(
    "said", ["mit", "apache-2.0", "llama3.1", "openrail++", "mit, apache-2.0", "stand-in"]
)
def test_what_names_a_licence(said):
    assert verdicts.names_a_licence(said)


@pytest.mark.parametrize(
    "said",
    ["", "  ", "# pending", "mit # as of now", "unknown # not known", "[other, unknown]", "[mit]", "Other", "UNKNOWN",
     "null", "~", "none", '"  "', "mit,", "other, mit", "Apache 2.0", "2.0", None, 1, ["mit"]],
)  # fmt: skip
def test_what_does_not_name_a_licence(said):
    assert not verdicts.names_a_licence(said)


@pytest.mark.parametrize(
    "change, named",
    [
        ({"weights": {"status": "restricted"}}, ["licence"]),
        ({"weights": {"status": "missing"}}, ["weights"]),
        ({"checks": [{"id": "license", "ok": False}]}, ["licence"]),
        ({"schema": "another"}, ["what its document says as a whole"]),
        ({"verdict": "blocked"}, ["what its document says as a whole"]),
    ],
)
def test_a_refusal_of_the_preflights_document_always_says_why(change, named):
    plan = {"image": "i", "commit": "c", "recipe_sha256": "r"}
    said = {
        "schema": verdicts.PREFLIGHT,
        "verdict": "pass",
        "request_file_sha256": "q",
        "weights": {"status": "deferred"},
        "verified": {name: {"ok": True} for name in verdicts.VERIFIED},
        "checks": [],
        "inputs": {"image": "i", "aklr_commit": "c", "recipe_json_sha256": "r"},
    }
    assert verdicts.preflight_fault(said, "q", plan) is None
    fault = verdicts.preflight_fault(said | change, "q", plan)
    assert fault[0] == named
    with pytest.raises(new_sample.Stop) as stop:
        new_sample.hold_to("preflight", (3, "", ""), fault)
    assert stop.value.public.endswith(f"not verified: {named[0]}.")


def test_a_refusal_of_admissions_record_always_says_why():
    fault = verdicts.admission_fault(admission(schema="another"), "s", "t")
    assert fault[0] == ["what its record says as a whole"]


def test_the_checks_admission_has_to_hold():
    seven = (
        "sample_present baseline_present capture_check lost_kernels disturbance_gate step_time route_record"
    )
    assert verdicts.ADMISSION == tuple(seven.split())
    for name in verdicts.ADMISSION:  # none of them can be left out
        without = [row for row in admission()["checks"] if row["id"] != name]
        assert verdicts.admission_fault(admission(checks=without), "s", "t")[0] == [name]
    assert (
        verdicts.admission_fault(admission(step_time_sha256=None), "s", None) is not None
    )  # there are no step times


# What a runner that is no rehearsal is made of here: a provider in a file of its own, and programs that run the
# stand-ins without their documents saying so, but for the steps named in {honest}.
MACHINES = """
from discover.fake_machine import Provider

def provider(settings):
    return Provider(**settings)
"""
WRAPPED = """
import json, sys
from pathlib import Path
from discover.standins import admission, capture, preflight
step, honest, *argv = sys.argv[1:]
code = {"preflight": preflight, "capture": capture, "admission": admission}[step].main(argv)
document = {"preflight": 1, "admission": 2}.get(step)
if document and step not in honest.split(","):
    said = json.loads(Path(argv[document]).read_text())
    said.pop("stand_in")
    Path(argv[document]).write_text(json.dumps(said))
sys.exit(code)
"""


def real_runner(at, machines="machines.py", honest="", programs=None):
    """The configuration below ``at`` of a runner that is not marked as a rehearsal; ``programs``: what to run in place
    of its three."""
    config, listed = runner(at)
    (at / machines).write_text(MACHINES)
    (at / "wrapped.py").write_text(WRAPPED)
    said = json.loads(config.read_text()) | {"rehearsal": False, "provider": str(at / machines)}
    step = lambda name: ["{python}", "-B", str(at / "wrapped.py"), name, honest]  # noqa: E731
    said["programs"] = programs or {
        "preflight": [*step("preflight"), "{preflight_request}", "{preflight}"],
        "capture": [*step("capture"), "{plan}", "{out}", "--tree", "{tree}"],
        "admission": [*step("admission"), "{plan}", "{out}", "{admission}"],
    }
    config = at / "real.json"
    config.write_text(json.dumps(said))
    return config, listed


def take_real(at, name, **more):
    config, listed = real_runner(at, **more)
    (at / name).mkdir()
    return new_sample.take(target(), config, at / name, listed)


NOTHING = {name: ["/bin/false"] for name in new_sample.PROGRAMS}


@needs_parts
def test_a_runner_that_is_no_rehearsal_keeps_a_sample_and_uses_it_again(tmp_path):
    entry, source = take_real(tmp_path, "one")
    assert source == "taken by this run. The machine was stopped and checked to be gone."
    assert entry["stand_in"] is False and entry["provider"] == str(tmp_path / "machines.py")
    again, source = take_real(tmp_path, "two", programs=NOTHING)
    assert again == entry and source.startswith("kept from an earlier run") and "rehearsal" not in source


@needs_parts
def test_neither_kind_of_runner_is_answered_with_a_sample_of_the_other(tmp_path):
    rehearsed, _ = take(tmp_path)
    assert rehearsed["stand_in"] is True and rehearsed["provider"] == "fake"
    # a runner that is no rehearsal, over the same list: it goes to its own preflight
    with pytest.raises(new_sample.Stop) as stop:
        take_real(tmp_path, "two", programs=NOTHING)
    assert stop.value.stage == "new sample: preflight" and machine_of(tmp_path, "two") is None

    real, source = take_real(tmp_path, "three")
    assert real["id"] != rehearsed["id"] and source.startswith("taken by this run")
    # another provider of machines is another runner's sample too
    with pytest.raises(new_sample.Stop) as stop:
        take_real(tmp_path, "four", programs=NOTHING, machines="other.py")
    assert stop.value.stage == "new sample: preflight"
    # and the rehearsal gets its own again, though the real one is newer
    assert take(tmp_path, "five")[0] == rehearsed


@needs_parts
def test_a_rehearsal_is_not_answered_with_a_real_sample(tmp_path):
    real, _ = take_real(tmp_path, "one")
    rehearsed, source = take(tmp_path, "two")
    assert rehearsed["id"] != real["id"] and source.startswith("made by stand-ins in a rehearsal")
    assert machine_of(tmp_path, "two")["gone_verified"]


@needs_parts
@pytest.mark.parametrize(
    "change, public",
    [
        ({"provider": "fake"}, "names a stand-in and is not marked"),
        ({"programs": "stand-ins"}, "names a stand-in and is not marked"),
        ({"rehearsal": "yes"}, "configuration for new samples is wrong"),
        ({"preflight_request": {"accepted_licenses": "a/bc"}}, "configuration for new samples is wrong"),
        ({"preflight_request": {"accepted_licenses": ["a/b", 1]}}, "configuration for new samples is wrong"),
        (
            {"preflight_request": {"accepted_licenses": {"a/b": True}}},
            "configuration for new samples is wrong",
        ),
        ({"preflight_request": {"accepted_licenses": None}}, "configuration for new samples is wrong"),
    ],
)
def test_a_runner_that_names_a_stand_in_has_to_be_marked_as_a_rehearsal(tmp_path, change, public):
    config, listed = real_runner(tmp_path)
    said = json.loads(config.read_text())
    if change.get("programs"):
        change = {"programs": rehearsal.settings(tmp_path, REPOSITORY, None)["programs"]}
    config.write_text(json.dumps(said | change))
    (tmp_path / "run").mkdir()
    with pytest.raises(new_sample.Stop) as stop:
        new_sample.take(target(), config, tmp_path / "run", listed)
    assert stop.value.stage == "new sample: setup" and public in stop.value.public
    assert machine_of(tmp_path) is None


@needs_parts
@pytest.mark.parametrize("step", ["preflight", "admission"])
def test_a_document_of_a_stand_in_does_not_pass_on_a_runner_that_is_no_rehearsal(tmp_path, step):
    with pytest.raises(new_sample.Stop, match="stand-in") as stop:
        take_real(tmp_path, "one", honest=step)
    assert stop.value.stage == f"new sample: {step}" and kept(tmp_path) == ([], [])


@needs_parts
def test_a_kept_sample_is_judged_again_by_what_admission_has_to_hold_now(tmp_path, monkeypatch):
    (tmp_path / "first").mkdir()
    _, plan, made = taken(tmp_path / "first")
    # a sample kept while admission had one check fewer
    admitted = json.loads((made / "admission.json").read_text())
    admitted["checks"] = [row for row in admitted["checks"] if row["id"] != "route_record"]
    (made / "admission.json").write_text(json.dumps(admitted))
    config, listed = runner(tmp_path)
    with monkeypatch.context() as earlier:
        earlier.setattr(verdicts, "ADMISSION", tuple(n for n in verdicts.ADMISSION if n != "route_record"))
        old = registry.add(listed, tmp_path / "kept", made, plan, REPOSITORY)
        assert registry.find(listed, plan) == (old, [])

    assert registry.find(listed, plan) == (None, ["route_record"])
    with pytest.raises(job.Failed, match="has to hold now: route_record"):
        job.check_sample(old)
    entry, source = take(tmp_path)
    assert entry["id"] != old["id"] and machine_of(tmp_path)["gone_verified"]
    assert source.endswith("A kept sample was not used again, as it does not meet: route_record.")


def taken(at):
    """A sample taken and kept below ``at``: (its entry, its plan, a copy of the files it was made of)."""
    entry, _ = take(at)
    plan = json.loads((at / "run/new/plan.json").read_text())
    shutil.copytree(at / "run/new", at / "made")
    return entry, plan, at / "made"


def keep(at, made, plan):
    return registry.add(at / "samples.json", at / "kept", made, plan, REPOSITORY)


def admitted_again(made):
    """Admission's record says it is of the step times that are there now."""
    said = json.loads((made / "admission.json").read_text())
    said["step_time_sha256"] = verdicts.digest((made / "step_time.json").read_bytes())
    (made / "admission.json").write_text(json.dumps(said))


@needs_parts
def test_the_same_capture_with_other_step_times_is_another_sample(tmp_path):
    first, plan, made = taken(tmp_path)
    assert keep(tmp_path, made, plan) == first
    step = json.loads((made / "step_time.json").read_text())
    (made / "step_time.json").write_text(json.dumps(step | {"share_denominator_ms": 25.0}))
    with pytest.raises(registry.Refused, match="did not pass admission"):  # it admitted other step times
        keep(tmp_path, made, plan)
    admitted_again(made)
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
    assert registry.find(tmp_path / "samples.json", plan) == (second, [])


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
    assert plan[field] != value and registry.find(tmp_path / "samples.json", other) == (None, [])
    second = keep(tmp_path, made, other)
    assert second["id"] != first["id"] and second[field] == value and first[field] == plan[field]
    assert registry.find(tmp_path / "samples.json", other) == (second, [])
    assert registry.find(tmp_path / "samples.json", plan) == (first, [])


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
        if name == "step_time.json":
            admitted_again(made)  # so that it is the step times that are refused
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
    assert publish.REHEARSAL in body
    assert (
        "**Not completed.**" in body and "No machine could be started. No stand-in machine was made." in body
    )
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


@needs_parts
def test_the_reply_of_a_runner_that_is_no_rehearsal_does_not_call_itself_one(tmp_path, monkeypatch):
    config, _ = real_runner(tmp_path, programs=NOTHING)
    body = run_job(tmp_path, monkeypatch, "--new-samples", config)
    assert "**Not completed.**" in body and publish.REHEARSAL not in body


@needs_parts
def test_a_rehearsals_sample_asked_for_by_its_id_is_refused_where_there_are_no_rehearsals(
    tmp_path, monkeypatch
):
    entry, _ = take(tmp_path)
    monkeypatch.setattr(job, "missing_modules", lambda: [])
    plan = {"targets": [target(sample=entry["id"])]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    argv = [
        "--plan",
        tmp_path / "plan.json",
        "--samples",
        tmp_path / "samples.json",
        "--out",
        tmp_path / "results",
    ]
    assert job.main([str(word) for word in [*argv, "--replay", tmp_path]]) == 1
    said = json.loads((tmp_path / "results/reply.json").read_text())
    assert said["rehearsal"] is True and said["stage"] == "sample" and "not marked as one" in said["why"]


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


def printed(*lines, status="present"):
    """What ``preflight.py weights`` prints: the status, then one line for each ``(repository, what was found)``."""
    return "\n".join([f"weights: {status}"] + [f"  {status:10} {repo}: {why}" for repo, why in lines])


HAS_A_LICENCE = printed(("made-up/model", "snapshot 0123456789ab, license mit"))


def unseen(at, look=None, says=HAS_A_LICENCE):
    """A runner whose preflight does not see the weight cache; ``look``: what its look on the machine ends with, and
    ``says``: what it prints."""
    config, listed = runner(at)
    said = json.loads(config.read_text())
    said["programs"]["preflight"] += ["--weights", "deferred"]
    if look is not None:
        program = f"print({says!r})\nraise SystemExit({look})"
        said["programs"]["weights"] = ["{python}", "-c", program, "{preflight_request}"]
    config.write_text(json.dumps(said))
    (at / "run").mkdir()
    return new_sample.take(target(), config, at / "run", listed)


@needs_parts
def test_weights_the_preflight_did_not_see_need_a_look_on_the_machine(tmp_path):
    with pytest.raises(new_sample.Stop, match="names no program") as stop:
        unseen(tmp_path)
    assert stop.value.stage == "new sample: preflight" and machine_of(tmp_path) is None
    assert kept(tmp_path) == ([], [])


@needs_parts
def test_a_machine_that_has_the_weights_samples(tmp_path):
    entry, _ = unseen(tmp_path, look=0)
    assert kept(tmp_path)[0] == [entry]
    assert json.loads((tmp_path / "run/new/weights.json").read_text()) == {"exit": 0, "status": "present"}


@needs_parts
@pytest.mark.parametrize("look", [1, 2, 3])
def test_nothing_is_sampled_where_the_look_for_the_weights_does_not_end_with_0(tmp_path, look):
    with pytest.raises(new_sample.Stop) as stop:
        unseen(tmp_path, look=look)
    assert stop.value.stage == "new sample: machine"
    assert stop.value.public.startswith(
        "The model's weights did not pass the look on the machine, so nothing was sampled."
    )
    assert machine_of(tmp_path)["gone_verified"] and kept(tmp_path) == ([], [])
    assert not (tmp_path / "run/new/capture").exists()


@needs_parts
@pytest.mark.parametrize(
    "says",
    [
        "",
        "weights: present",
        printed(("made-up/model", "snapshot 0123456789ab, the cache names no license")),
        printed(("made-up/model", "snapshot 0123456789ab, license # pending")),
        printed(("made-up/model", "snapshot 0123456789ab, license [other, unknown]")),
    ],
    ids=["nothing", "no repository", "no licence", "a comment", "a list of placeholders"],
)
def test_a_look_that_ends_with_0_and_shows_no_licence_samples_nothing(tmp_path, says):
    with pytest.raises(new_sample.Stop) as stop:
        unseen(tmp_path, look=0, says=says)
    assert stop.value.stage == "new sample: licence" and "licence" in stop.value.public
    assert machine_of(tmp_path)["gone_verified"] and kept(tmp_path) == ([], [])
    assert not (tmp_path / "run/new/capture").exists()


def test_the_repositories_of_a_look_that_may_not_be_sampled():
    said = printed(
        ("a/named", "snapshot 0, license apache-2.0, mit"),
        ("a/none", "snapshot 1, the cache names no license"),
        (
            "a/placeholder",
            "snapshot 2, no pinned revision: this is what the server takes now, license unknown",
        ),
        ("/models/a directory", "directory model, license mit"),
    )
    assert weights_first.unlicensed(said, []) == ["a/none", "a/placeholder"]
    assert weights_first.unlicensed(said, ["a/none"]) == ["a/placeholder"]
    assert weights_first.unlicensed("weights: present", ["a/none"]) == ["the weights"]
    # a line that does not say present is not taken for it, whatever licence it names
    gone = printed(("a/named", "snapshot 0, license mit"), status="restricted")
    assert weights_first.unlicensed(gone, []) == ["a/named"]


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


def repository(at, root):
    """Make ``root`` a Git checkout of what it holds, with an author written here and none of the user's or the system's
    configuration. Returns its HEAD."""
    env = {
        "PATH": os.environ["PATH"],
        "HOME": str(at),
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    for who in ("AUTHOR", "COMMITTER"):
        env |= {f"GIT_{who}_NAME": "test", f"GIT_{who}_EMAIL": "test@example.invalid"}
    for argv in (["init", "-q"], ["add", "-A"], ["commit", "-q", "--allow-empty", "-m", "made up"]):
        subprocess.run(["git", "-C", root, *argv], check=True, env=env)
    head = subprocess.run(
        ["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, check=True, env=env
    )
    return head.stdout.strip()


def aiter_source(at):
    """``(directory, HEAD)`` of a made-up AITER checkout."""
    root = files(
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
    return root, repository(at, root)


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
    tree_head = repository(at, tree)
    source, aiter_head = aiter_source(at)
    made_up_cache(at, "made-up/model")
    held = {
        "framework": {"name": "sglang", "version": "1.0.0"},
        "packages": {
            "amd-aiter": "0.1.30",
            "flydsl": "0.5.3",
            "triton": "3.8.0",
            "torch": "2.11.0",
            "sglang": "1.0.0",
        },
        "aiter_commit": aiter_head,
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
            "stack.json": json.dumps({"aiter": aiter_head, "sglang_image": IMAGE}),
            "images.json": json.dumps(
                {"schema": "dependency-inventory/1", "images": {IMAGE.split("@")[1]: held}, "aiter": {}}
            ),
        },
    )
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
        "sources": {"aiter": str(source), "aiter_image": str(source)},
        # the model is named and its licence is there to be read: nothing passes for want of a name
        "weights": {"repo": "made-up/model"},
        "hub": str(at / "hub"),
    }
    plan = {
        "image": IMAGE,
        "commit": tree_head,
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
        assert said["weights"]["status"] == "present"
        assert [repo["license"] for repo in said["weights"]["repos"]] == ["mit"]
        new_sample.hold_to("preflight", (rc, "", ""), fault)
        assert verdicts.preflight_fault(said, "0" * 64, plan) is not None  # the answer to another request
    else:
        assert fault[0] == named
        with pytest.raises(new_sample.Stop) as stop:
            new_sample.hold_to("preflight", (rc, "", ""), fault)
        assert stop.value.public.endswith("not verified: plugin.") and "exit code 3" in stop.value.why


@needs_preflight
@pytest.mark.skipif(
    not PREFLIGHT.with_name("preflight_checkout.py").is_file(),
    reason="the dependency check of this repository does not hold a checkout to its commit",
)
@pytest.mark.parametrize("changed", ["aiter/ops/gemm.py", "aklr/plugins/aiter/provider/gemm/selector.py"])
def test_a_checkout_that_was_changed_after_its_commit_asks_for_no_machine(tmp_path, changed):
    asked, plan = made_up_request(tmp_path, True)
    source = tmp_path / "aiter" if changed.startswith("aiter/") else Path(asked["aklr"])
    with (source / changed).open("a") as held:
        held.write("# changed after the commit\n")
    rc, said, of_request = preflight_of(tmp_path, asked)
    fault = verdicts.preflight_fault(said, of_request, plan)
    assert (rc, said["verdict"]) == (3, "blocked") and fault, said.get("why")
    assert changed in json.dumps(said)
    with pytest.raises(new_sample.Stop) as stop:
        new_sample.hold_to("preflight", (rc, "", ""), fault)
    assert "so no machine was asked for" in stop.value.public


# The front matter of a model card; None: the snapshot has no README. Only "licence" names one.
CARDS = {
    "licence": "license: mit",
    "no card": None,
    "empty licence": "license: ",
    "only a comment": "license: # absent",
    "unknown and a comment": "license: unknown # not known",
    "null": "license: null",
    "other": "license: other",
    "a list of placeholders": "license: [other, unknown]",
    "lines of placeholders": "license:\n  - unknown\n  - other",
    "gated": "license: mit\nextra_gated_prompt: agree first",
}
REPO = "zai-org/GLM-5.2-FP8"


def made_up_cache(at, repo, card=True):
    """A HF hub cache that holds ``repo``: one safetensors file of four bytes. ``card``: True for a README that names a
    licence, False or None for none, else the front matter to write."""
    held = at / "hub" / f"models--{repo.replace('/', '--')}"
    snapshot = held / "snapshots" / ("1" * 40)
    header = json.dumps({"w": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]}}).encode()
    files(held, {"refs/main": "1" * 40})
    front = {True: CARDS["licence"], False: None}.get(card, card)
    files(snapshot, {"config.json": "{}"} | ({} if front is None else {"README.md": f"---\n{front}\n---\n"}))
    (snapshot / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))


def runner_tree(at, aiter_head):
    """A checkout of this repository whose stack.json and record of images name the made-up AITER's commit, so that the
    dependency check can hold that checkout to it: ``(the checkout, the record)``."""
    tree = at / "tree"
    subprocess.run(["git", "clone", "-q", str(REPOSITORY), str(tree)], check=True)
    stack = json.loads((tree / "stack.json").read_text())
    record = json.loads(PREFLIGHT.with_name("preflight_images.json").read_text())
    for image in record["images"].values():
        image["aiter_commit"] = aiter_head
    record["aiter"][aiter_head] = record["aiter"].get(stack["aiter"], {})
    (tree / "stack.json").write_text(json.dumps(stack | {"aiter": aiter_head}, indent=2))
    repository(at, tree)
    (at / "images.json").write_text(json.dumps(record))
    return tree, at / "images.json"


def checked_runner(at, card, seen, accepted=None):
    """A runner whose dependency check is the real program, over a checkout, an AITER and a weight cache made up here;
    ``card``: the model card of the weights, of CARDS (None: the cache holds no weights); ``seen``: the check itself is
    given the cache, else only the look on the machine is."""
    config, listed = runner(at)
    said = json.loads(config.read_text())
    check = ["{python}", "-B", str(PREFLIGHT)]
    asked = ["--request", "{preflight_request}"]
    source, head = aiter_source(at)
    tree, record = runner_tree(at, head)
    (at / "hub").mkdir()
    if card is not None:
        made_up_cache(at, REPO, CARDS.get(card, card))
    said["programs"]["preflight"] = [*check, "check", *asked, "--out", "{preflight}"]
    said["programs"]["weights"] = [*check, "weights", *asked, "--hub", str(at / "hub")]
    said["preflight_request"] = {
        "sources": {"aiter": str(source), "aiter_image": str(source)},
        "inventory": str(record),
    }
    said["preflight_request"] |= {"hub": str(at / "hub")} if seen else {}
    said["preflight_request"] |= {"accepted_licenses": accepted} if accepted else {}
    said |= {"tree": str(tree), "uncommitted_tree": False}
    config.write_text(json.dumps(said))
    (at / "run").mkdir()
    return config, listed


def documents_of(at):
    work = at / "run/new"
    answer, plan = (json.loads((work / name).read_text()) for name in ("preflight.json", "plan.json"))
    return answer, plan, verdicts.digest((work / "preflight_request.json").read_bytes())


# Weights are sampled where their card names a licence and gates nothing, or the runner's owner accepted them.
@needs_parts
@needs_preflight
@pytest.mark.parametrize("accepted", [False, True], ids=["not accepted", "accepted"])
@pytest.mark.parametrize("card", CARDS)
def test_the_licence_decides_before_a_machine_is_asked_for_where_the_check_sees_the_weights(
    tmp_path, card, accepted
):
    config, listed = checked_runner(tmp_path, card, seen=True, accepted=[REPO] if accepted else None)
    if card == "licence" or accepted:
        entry, _ = new_sample.take(target(), config, tmp_path / "run", listed)
        assert kept(tmp_path)[0] == [entry] and machine_of(tmp_path)["gone_verified"]
        assert not (tmp_path / "run/new/weights.json").exists()
        return
    with pytest.raises(new_sample.Stop) as stop:
        new_sample.take(target(), config, tmp_path / "run", listed)
    assert stop.value.stage == "new sample: preflight"
    assert "so no machine was asked for" in stop.value.public and "licence" in stop.value.public
    assert machine_of(tmp_path) is None and not (tmp_path / "machine").exists()
    assert kept(tmp_path) == ([], [])


@needs_parts
@needs_preflight
@pytest.mark.parametrize("accepted", [False, True], ids=["not accepted", "accepted"])
@pytest.mark.parametrize("card", CARDS)
def test_the_licence_decides_on_the_machine_where_the_check_did_not_see_the_weights(tmp_path, card, accepted):
    config, listed = checked_runner(tmp_path, card, seen=False, accepted=[REPO] if accepted else None)
    stopped = None
    try:
        new_sample.take(target(), config, tmp_path / "run", listed)
    except new_sample.Stop as stop:
        stopped = stop
    answer, plan, of_request = documents_of(tmp_path)
    # the check passed, left the weights to the machine, and a machine was had: only then is the look what decides
    accepted_by = [REPO] if accepted else []
    assert verdicts.preflight_fault(answer, of_request, plan, accepted_by) is None, answer["why"]
    assert answer["weights"]["status"] == "deferred" and machine_of(tmp_path)["gone_verified"]
    look = json.loads((tmp_path / "run/new/weights.json").read_text())
    if card == "licence" or accepted:
        assert stopped is None, stopped
        assert look == {"exit": 0, "status": "present"} and len(kept(tmp_path)[0]) == 1
        return
    assert stopped is not None and stopped.stage == "new sample: licence", (stopped, look)
    assert stopped.public.startswith(
        "The licence of the model's weights was not verified or accepted, so nothing was sampled."
    )
    assert "stand-in machine was stopped and checked to be gone" in stopped.public
    assert look == {"exit": 3, "status": "restricted"}
    assert not (tmp_path / "run/new/capture").exists() and not (tmp_path / "run/new/admission.json").exists()
    assert kept(tmp_path) == ([], [])


@needs_parts
@needs_preflight
@pytest.mark.parametrize("on_the_machine", ["the weights", "an empty cache", "weights with no README"])
def test_the_request_of_a_run_is_one_the_preflight_reads(tmp_path, on_the_machine):
    card = {"the weights": "licence", "an empty cache": None, "weights with no README": "no card"}[
        on_the_machine
    ]
    # the preflight is given no cache, so it defers; the look on the machine is given one
    config, listed = checked_runner(tmp_path, card=card, seen=False)
    stopped = None
    try:
        new_sample.take(target(), config, tmp_path / "run", listed)
    except new_sample.Stop as stop:
        stopped = stop
    work = tmp_path / "run/new"
    answer, plan, of_request = documents_of(tmp_path)
    # what the program's record of images does not settle: the request itself was understood
    assert answer["request_file_sha256"] == of_request
    assert answer["verified"]["plugin"]["ok"] and answer["verified"]["server_params"]["ok"], answer["why"]
    # the check passes on these, so the look on the machine is what decides: nothing is let by for stopping earlier
    assert verdicts.preflight_fault(answer, of_request, plan) is None, answer["why"]
    assert answer["weights"]["status"] == "deferred" and machine_of(tmp_path)["gone_verified"]
    if on_the_machine == "the weights":
        assert stopped is None, stopped
        assert json.loads((work / "weights.json").read_text())["exit"] == 0 and len(kept(tmp_path)[0]) == 1
    else:
        said = {
            "an empty cache": "weights were not found",
            "weights with no README": "licence of the model's weights",
        }
        assert said[on_the_machine] in stopped.public and kept(tmp_path) == ([], [])
