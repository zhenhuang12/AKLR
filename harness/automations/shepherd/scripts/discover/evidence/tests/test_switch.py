"""check.py's reading of the plugin switch: the sampled processes' records have to say it, and agree."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check  # noqa: E402

ROUTE = (
    "Route for rmsnorm changed at config generation 1: ('aiter', None, None) -> ('provider', 'aklr', 'k')\n"
)


def process(env, enabled=("aklr",), interface=True):
    return {"model_process": True, "env": env, "aiter": {"interface": interface, "enabled": list(enabled)}}


def said(tmp_path, processes=(), log=None, switches=None, plugin=True):
    root = tmp_path / "sample"
    root.mkdir()
    if switches is not None:
        (root / "manifest.json").write_text(json.dumps({"switches": switches}))
    if log is not None:
        (root / "server.log").write_text(log)
    aiter = tmp_path / "aiter_src"
    (aiter / "aiter" / ("plugin" if plugin else "ops")).mkdir(parents=True)
    report = check.Report()
    check.check_switch(report, SimpleNamespace(root=root, results=None), list(processes), aiter)
    return report


ON = {"AKLR_AITER_PLUGIN": "1"}


def test_on_in_the_processes_and_their_record(tmp_path):
    report = said(tmp_path, [process(ON)])
    assert not report.problems and report.facts["aiter_switch"]["on_eager"]


def test_off_is_a_readable_answer(tmp_path):
    report = said(tmp_path, [process({}, enabled=())])
    assert not report.problems and report.facts["aiter_switch"]["mode"] == "0"


def test_capture_mode_is_on_in_decode_captures_alone(tmp_path):
    report = said(tmp_path, [process({"AKLR_AITER_PLUGIN": "capture"}, enabled=())])
    switch = report.facts["aiter_switch"]
    assert not report.problems and switch["on_in_decode_capture"] and not switch["on_eager"]


@pytest.mark.parametrize(
    "processes, log, switches, why",
    [
        ([], None, None, "no record says"),
        ([], "nothing about routes\n", ON, "neither a model process"),
        ([], None, ON, "nothing of the served process"),
        ([process(ON, enabled=())], None, None, "not an enabled provider"),
        ([process({}, enabled=("aklr",))], None, None, "is an enabled provider"),
        ([process(ON)], None, {"AKLR_AITER_PLUGIN": None}, "disagree"),
        ([], ROUTE, {"AKLR_AITER_PLUGIN": "0"}, "route changes to AKLR"),
    ],
    ids=[
        "no value",
        "log cannot confirm",
        "no process side",
        "not enabled",
        "enabled while off",
        "records differ",
        "log shows AKLR",
    ],
)
def test_what_cannot_be_told_or_disagrees_is_refused(tmp_path, processes, log, switches, why):
    report = said(tmp_path, processes, log, switches)
    assert [p["id"] for p in report.problems] == ["plugin-switch"] and why in report.problems[0]["what"]


def test_a_route_line_confirms_on(tmp_path):
    assert not said(tmp_path, log=ROUTE, switches=ON).problems


@pytest.mark.parametrize("env", [{}, ON], ids=["off", "on"])
@pytest.mark.parametrize("interface", [True, False])
@pytest.mark.parametrize("plugin", [True, False])
def test_the_source_and_the_process_say_the_same_of_the_interface(tmp_path, env, interface, plugin):
    """Whether AITER asks AKLR at all is read from the source: another version's must not answer for the served one."""
    enabled = ("aklr",) if interface and env else ()
    report = said(tmp_path, [process(env, enabled, interface)], plugin=plugin)
    if interface == plugin:
        assert not report.problems and report.facts["aiter_switch"]["interface"] is plugin
    else:
        (problem,) = report.problems
        assert "aiter-source" in str(problem) and "aiter_switch" not in report.facts


def test_a_helper_that_says_nothing_of_the_interface_contradicts_nothing(tmp_path):
    silent = {"model_process": False, "env": {}, "aiter": {"interface": None, "enabled": []}}
    assert not said(tmp_path, [process({}, enabled=()), silent]).problems


@pytest.mark.parametrize("model", [True, False, None])
@pytest.mark.parametrize(
    "entry", [{}, {"amd-aiter": None}, {"amd-aiter": {"version": "1", "commit": "c", "file": None}}]
)
def test_a_process_that_did_not_import_aiter_says_nothing_of_its_interface(tmp_path, entry, model):
    """The dependency check's probe writes ``interface: false`` for it too."""
    bare = {"env": {}, "imports": {"sglang": {"version": "1"}} | entry}
    bare |= {"aiter": {"interface": False, "enabled": []}}
    bare |= {} if model is None else {"model_process": model}
    served = process({}, enabled=()) | {"imports": {"amd-aiter": {"version": "1", "file": "/a.py"}}}
    if model is None:
        served.pop("model_process")
    assert not said(tmp_path, [bare, served]).problems
    without = served | {"aiter": {"interface": False, "enabled": []}}
    (tmp_path / "b").mkdir()
    assert "aiter-source" in str(said(tmp_path / "b", [bare, without]).problems)
