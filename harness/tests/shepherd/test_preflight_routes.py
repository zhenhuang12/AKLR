"""A version that only changes a route has no new kernel to require: its new or changed routes must each be seen
serving, in the measured second version and in the accuracy benchmark's daily server, and what cannot be told does not
count."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "benchmarks")]

from workload import changes, measure, served

MODULE = "aklr/plugins/sglang/layers/x/api.py"
NAME = "aklr.plugins.sglang.layers.x.api"
BASE = '''from aklr.plugins.sglang.hook import sglang_route

_LAYERS = "sglang.layers"
EPS = 1


@sglang_route(f"{_LAYERS}.old", versions=("1.0.0",))
def _old(x):
    """An old route."""
    return op(x, EPS)
'''
ADDED = (
    BASE
    + """

@sglang_route(_LAYERS + ".new", versions=("1.0.0",))
def _new(x):
    return op(x, 0)
"""
)


def line(route, target, result="served"):
    return {"route": f"{NAME}.{route}", "target": target, "result": result, "reason": "-"}


def judged(new, lines=(), kernels=False, old=BASE, framework="sglang", path=MODULE):
    return changes.judge(({path: old} if old else {}, {path: new}), list(lines), framework, kernels)


def test_a_new_route_that_was_not_called_blocks():
    rows, why = judged(ADDED, [line("_old", "sglang.layers.old")])
    assert [row["route"] for row in rows] == [f"{NAME}._new"] and not rows[0]["served"]
    assert "_new: no served call of sglang.layers.new" in why


@pytest.mark.parametrize(
    "lines, passes",
    [
        ([line("_new", "sglang.layers.new")], True),
        ([line("_new", "sglang.layers.new", "fallback")], False),
        ([line("_old", "sglang.layers.new")], False),
    ],
    ids=["served", "only fell back", "another route's line"],
)
def test_only_a_served_line_of_the_route_itself_counts(lines, passes):
    assert (judged(ADDED, lines)[1] is None) == passes


def test_a_changed_route_counts_and_a_new_docstring_does_not():
    assert judged(BASE.replace("op(x, EPS)", "op(x, 2)"))[0][0]["route"] == f"{NAME}._old"
    rows, why = judged(BASE.replace("An old route.", "The same route."), kernels=True)
    assert rows == [] and why is None


def test_altering_what_a_module_defines_counts_every_route_of_it():
    assert [row["route"] for row in judged(BASE.replace("EPS = 1", "EPS = 2"))[0]] == [f"{NAME}._old"]
    # a definition or an import that is only added leaves the old routes alone
    rows = judged(ADDED.replace("EPS = 1", "EPS = 1\nOTHER = 2\nimport os"))[0]
    assert [row["route"] for row in rows] == [f"{NAME}._new"]


@pytest.mark.parametrize(
    "source, said",
    [
        (ADDED.replace('_LAYERS + ".new", versions', "make_name(), versions"), "target cannot be told"),
        (
            ADDED.replace('".new", versions=("1.0.0",)', '".new", versions=("1.0.0",), around=True'),
            "around route",
        ),
        (
            BASE + '\nif True:\n    sglang_route("a.b", versions=("1.0.0",))(print)\n',
            "cannot be told from the source",
        ),
    ],
    ids=["unreadable target", "around", "declared by a call"],
)
def test_what_cannot_be_told_does_not_pass_however_the_log_reads(source, said):
    lines = [line("_new", "sglang.layers.new"), line("_old", "sglang.layers.old")]
    assert said in judged(source, lines)[1]


def test_a_route_of_another_framework_and_a_vllm_route():
    source = 'from h import vllm_route\n\n\n@vllm_route("vllm.c", "vllm.a", "vllm.b", versions=("1",))\ndef _r(x):\n    return x\n'
    path = "aklr/plugins/vllm/layers/x.py"
    served_line = {"route": "aklr.plugins.vllm.layers.x._r", "target": "vllm.a,vllm.b", "result": "served"}
    assert judged(source, [served_line], old=None, framework="vllm", path=path)[1] is None
    assert "no served call" in judged(source, old=None, framework="vllm", path=path)[1]
    assert "not a route of this sglang server" in judged(source, [served_line], old=None, path=path)[1]


def test_a_change_of_the_plugins_that_shows_no_route_or_kernel_cannot_be_told():
    altered = "def helper():\n    return 2\n"
    rows, why = judged(altered, old="def helper():\n    return 1\n")
    assert rows == [] and "no new route or kernel can be told" in why
    assert judged(altered, old="def helper():\n    return 1\n", kernels=True)[1] is None
    assert judged("x = 2\n", old="x = 1\n", path="aklr/core/x.py")[1] is None
    assert changes.judge(({}, {}), [], "sglang", False) == ([], None)


def checkout(root, source):
    at = root / MODULE
    at.parent.mkdir(parents=True)
    at.write_text(source)
    return root


@pytest.mark.parametrize(
    "lines, outcome",
    [([], "invalid"), ([line("_new", "sglang.layers.new")], "measured")],
    ids=["not called", "called"],
)
def test_a_second_version_whose_new_route_serves_nothing_is_not_measured(
    tmp_path, monkeypatch, lines, outcome
):
    reports = {
        "A": {"served": [], "fallbacks": [], "routes": []},
        "B": {"served": [], "fallbacks": [], "routes": lines},
    }

    def check_versions(session, versions):
        session.served_reports = reports

    monkeypatch.setattr(served, "check_versions", check_versions)
    monkeypatch.setattr(measure, "_print_comparison", lambda comparison: None)  # nothing is timed here
    versions = [
        SimpleNamespace(label=label, kernels=[], checkout=checkout(tmp_path / label, source))
        for label, source in (("A", BASE), ("B", ADDED))
    ]
    session = SimpleNamespace(
        versions=versions, results={}, plan={"framework": {"id": "sglang"}}, out=tmp_path
    )
    assert measure.run(session, repeats=0) == outcome
    assert json.dumps(session.results["new_routes"]).count("_new") == 1
    if outcome == "invalid":
        assert session.results["error"].startswith("version B: new or changed routes were not seen serving")


def call(point, result="served", reason="-", contract="gemm@1.0"):
    return {"contract": contract, "scenario": "s", "point": point, "result": result, "reason": reason}


def test_lost_names_only_what_fell_back_after_being_served():
    first = {"served": [call("a"), call("b"), call("c"), call("d")], "fallbacks": []}
    second = {
        "served": [call("a"), call("b")],
        "fallbacks": [
            call("b", "fallback", "out_of_contract"),  # also served: the point is not lost
            call("c", "fallback", "not_qualified"),
            call("d", "fallback", "disabled"),
            call("e", "fallback", "no_schema"),  # never served
        ],
    }
    assert served.lost(first, second) == ["gemm@1.0 at c (not_qualified)"]


@pytest.mark.parametrize(
    "fallbacks, outcome", [([call("a", "fallback", "no_schema")], "invalid"), ([], "measured")]
)
def test_a_second_version_that_loses_a_served_call_is_not_measured(tmp_path, monkeypatch, fallbacks, outcome):
    reports = {"A": {"served": [call("a")], "fallbacks": []}, "B": {"served": [], "fallbacks": fallbacks}}
    checked = []

    def check_versions(session, versions):
        checked.extend(version.label for version in versions)
        session.served_reports = reports

    monkeypatch.setattr(served, "check_versions", check_versions)
    monkeypatch.setattr(measure, "_print_comparison", lambda comparison: None)  # nothing is timed here
    versions = [SimpleNamespace(label=label, kernels=[], checkout=tmp_path) for label in ("A", "B")]
    for report in reports.values():
        report["routes"] = []
    held = SimpleNamespace(versions=versions, results={}, plan={"framework": {"id": "sglang"}}, out=tmp_path)
    assert measure.run(held, repeats=0) == outcome
    assert checked == ["A", "B"]
