"""The plugin switch held against the served processes' own records (processes/process.<pid>.json, as
benchmarks/workload/process_record writes them): the sample has no record of a dependency check."""

import json
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(EVIDENCE))
import check  # noqa: E402
import synthetic  # noqa: E402

TREE = synthetic.TREE


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    if synthetic.commit_of(TREE) is None:
        pytest.skip("the sample's frames and measured values are held against a git checkout of AKLR")
    return synthetic.write(tmp_path_factory.mktemp("made"), TREE).parent


@pytest.fixture
def sample(made, tmp_path):
    shutil.copytree(made, tmp_path / "sample")
    capture = tmp_path / "sample" / "capture"
    shutil.rmtree(capture / "server" / "preflight")
    return capture


def state(sample, pid, model=True, enabled=("aklr",), interface=True, switches=None):
    """One process's record."""
    env = switches or json.loads((sample / "manifest.json").read_text())["switches"]
    said = {
        "schema": "aklr-server-process/1",
        "pid": pid,
        "model_process": model,
        "env": env,
        "imports": {
            "sglang": {"file": "/site-packages/sglang/__init__.py", "version": "1.0.0", "commit": None},
            "amd-aiter": {"file": "/site-packages/aiter/__init__.py", "version": "0.0.0", "commit": None},
            "aklr": {
                "file": "/opt/aklr/aklr/__init__.py",
                "version": "0",
                "commit": synthetic.commit_of(TREE),
            },
        },
        "plugin": {"registered": model},
        "aiter": {"interface": interface, "enabled": list(enabled)},
    }
    (sample / "processes").mkdir(exist_ok=True)
    (sample / "processes" / f"process.{pid}.json").write_text(json.dumps(said))


def gate(sample):
    sources = sample / "sources"
    report, _ = check.run(sample, TREE, {"sglang": sources / "sglang", "aiter": sources / "aiter"})
    document = report.document()
    return {p["id"]: p["what"] for p in document["problems"]}, document


def test_with_no_record_of_the_processes_the_switch_is_not_confirmed(sample):
    problems, _ = gate(sample)
    assert list(problems) == ["plugin-switch"] and "nor a route line" in problems["plugin-switch"]


def test_the_processes_own_records_confirm_the_switch(sample):
    for rank in range(synthetic.RANKS):
        state(sample, 100 + rank)
    # a front process that imported AITER and runs no model is not asked whether AKLR is a provider
    state(sample, 7, model=False, enabled=())
    problems, document = gate(sample)
    assert problems == {}, problems
    said = document["facts"]["aiter_switch"]
    assert said["on_eager"] and "processes/process.*.json" in said["records"]
    assert document["facts"]["imported_by_the_server"]["aklr"] == [["0", synthetic.commit_of(TREE)]]


@pytest.mark.parametrize(
    "told, problem, words",
    [
        ({"enabled": ()}, "plugin-switch", "not an enabled provider"),
        ({"interface": False, "enabled": ()}, "aiter-no-plugin", "no plugin interface"),
        (
            {"switches": {"AKLR_AITER_PLUGIN": "0", "AKLR_SGLANG_PLUGIN": "1", "AKLR_DISABLE": "0"}},
            "plugin-switch",
            "disagree",
        ),
    ],
)
def test_what_one_model_process_says_against_the_switch_refuses(sample, told, problem, words):
    for rank in range(synthetic.RANKS):
        state(sample, 100 + rank, **(told if rank == 3 else {}))
    problems, _ = gate(sample)
    assert words in problems[problem], problems


def test_a_record_linked_from_outside_the_sample_is_not_read(sample, tmp_path):
    state(sample, 100)
    record = sample / "processes" / "process.100.json"
    record.rename(tmp_path / "elsewhere.json")
    record.symlink_to(tmp_path / "elsewhere.json")
    problems, _ = gate(sample)
    assert "outside the sample" in problems["layout"]
