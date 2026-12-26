"""What the first real vLLM sample showed: the readings that differ from SGLang's."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import capture  # noqa: E402
import check  # noqa: E402
import evidence_pack  # noqa: E402
import route_decisions  # noqa: E402


def test_a_functions_annotations_are_code_no_source_line_names():
    assert capture.synthesized("__annotate__") and capture.synthesized("Attention.__annotate__")
    assert capture.synthesized("<lambda>") and not capture.synthesized("annotate")


@pytest.mark.parametrize(
    "installed, versions, matches",
    [
        ("0.35.0+rocm101", ("0.35.0",), True),
        ("0.35.0+rocm101", ("0.34.0",), False),
        ("0.0.0+kk31.020490a", ("0.0.0+kk31.020490a",), True),
        ("0.0.0+kk31.020490a", ("0.0.0",), False),
    ],
)
def test_a_vllm_release_is_named_without_its_local_label(installed, versions, matches):
    assert route_decisions.vllm_route_matches(installed, versions) is matches


@pytest.mark.parametrize(
    "process, said",
    [
        ({"aiter": {"interface": True, "enabled": ["aklr"]}}, (True, True)),
        ({"plugin": {"aiter_interface": True, "provider_registered": True}}, (True, True)),
        ({"plugin": {"aiter_interface": True, "provider_registered": False}}, (True, False)),
        ({"plugin": {"registered": True}}, (None, False)),
        ({}, (None, False)),
    ],
    ids=["the probe's own", "the check's summary", "not enabled", "nothing of aiter", "nothing"],
)
def test_the_provider_is_read_from_either_form_of_the_record(process, said):
    assert check.aiter_said(process) == said


def git(at, *args):
    subprocess.run(["git", "-C", str(at), *args], check=True, capture_output=True)


@pytest.mark.parametrize("held", [False, True], ids=["no measured", "measured left out"])
def test_only_a_commit_without_measured_values_may_be_read_without_them(tmp_path, held):
    git(tmp_path, "init", "-q")
    (tmp_path / "aklr").mkdir()
    (tmp_path / "aklr/a.json").write_text("{}")
    if held:
        (tmp_path / "measured").mkdir()
        (tmp_path / "measured/m.json").write_text("{}")
    git(tmp_path, "add", ".")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "t")
    if held:
        (tmp_path / "measured/m.json").unlink()
        (tmp_path / "measured").rmdir()
    assert check.commit_holds_no_measured(tmp_path) is not held
    assert check.commit_holds_no_measured(tmp_path / "aklr") is False  # no checkout: it cannot be told


def origin(tmp_path, name, launched, ops, framework="vllm"):
    """A kernel ``name`` launched from vllm/<launched> under ``ops``, in sources where a.py and b.py of vLLM and one
    file of AITER define _fwd."""
    for rel in ("vllm/a.py", "vllm/b.py", "aiter/c.py"):
        path = tmp_path / rel
        path.parent.mkdir(exist_ok=True)
        path.write_text("def _fwd(x):\n    pass\n")
    (tmp_path / "vllm/other.py").write_text("x = 1\n")
    sources = {k: SimpleNamespace(root=tmp_path, usable=True) for k in (framework, "aiter")}
    frame = {
        "package": framework,
        "rel": f"vllm/{launched}",
        "file": f"vllm/{launched}",
        "line": 1,
        "function": "f",
    }
    stacks = [{"frames": [frame], "ops": ops, "launches": 1}]
    evidence_pack.HELD.clear()
    inputs, evidence_pack.inputs = evidence_pack.inputs, SimpleNamespace(aklr_of=lambda *_: (None, None))
    try:
        return evidence_pack.origin_of(name, name, None, sources, tmp_path, stacks)
    finally:
        evidence_pack.inputs = inputs


def test_the_file_that_launched_a_name_two_sources_define_settles_it(tmp_path):
    said = origin(tmp_path, "_fwd", "a.py", [])
    assert said["kind"] == "framework" and "vllm/a.py" in said["basis"]


def test_a_launch_from_a_file_that_defines_none_stays_open_and_says_how_to_read_it(tmp_path):
    said = origin(tmp_path, "_fwd", "other.py", [])
    assert said["kind"] == "unknown" and "Read the function at launched_from" in said["basis"]


def test_a_name_no_source_writes_under_a_torch_operator_is_torchs(tmp_path):
    said = origin(tmp_path, "batched_transpose_4x4", "other.py", ["aten::conv1d", "aten::miopen_convolution"])
    assert said["kind"] == "torch" and "aten::miopen_convolution" in said["basis"]


def test_a_name_no_source_writes_and_no_torch_operator_stays_open(tmp_path):
    said = origin(tmp_path, "some_built_kernel", "other.py", [])
    assert said["kind"] == "unknown" and "never writes it" in said["basis"]


def test_the_rules_are_held_to_vllm_samples(tmp_path):
    said = origin(tmp_path, "batched_transpose_4x4", "other.py", ["aten::conv1d"], framework="sglang")
    assert said == {
        **said,
        "kind": "unknown",
        "basis": "no single source settles it: see defined_in and launched_from",
    }
