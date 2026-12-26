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


def said(tmp_path, processes=(), log=None, switches=None):
    root = tmp_path / "sample"
    root.mkdir()
    if switches is not None:
        (root / "manifest.json").write_text(json.dumps({"switches": switches}))
    if log is not None:
        (root / "server.log").write_text(log)
    aiter = tmp_path / "aiter_src"
    (aiter / "aiter" / "plugin").mkdir(parents=True)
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
