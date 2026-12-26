"""A sample is data from somewhere else: nothing in it is run, and what leads outside its folder is not read."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(EVIDENCE))
import capture as reading  # noqa: E402
import synthetic  # noqa: E402

TREE = synthetic.TREE


def writes(marker):
    return f"import pathlib\npathlib.Path({str(marker)!r}).write_text('run')\n"


def pack_sh(capture, out, *options):
    return subprocess.run(
        ["bash", str(EVIDENCE / "pack.sh"), str(capture), str(out), *map(str, options)],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )


def said(out):
    return json.loads((out / "check.json").read_text())


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    if synthetic.commit_of(TREE) is None:
        pytest.skip("the sample's frames and measured values are held against a git checkout of AKLR")
    return synthetic.write(tmp_path_factory.mktemp("made"), TREE).parent


@pytest.fixture
def sample(made, tmp_path):
    shutil.copytree(made, tmp_path / "sample", symlinks=True)
    return tmp_path / "sample" / "capture"


@pytest.fixture
def stranger(tmp_path):
    """A tree that writes a marker when anything of it is imported, as AKLR's own name would be."""
    tree, marker = tmp_path / "stranger", tmp_path / "ran"
    for package in ("aklr", "aklr/core", "aklr/plugins"):
        (tree / package).mkdir(parents=True)
        (tree / package / "__init__.py").write_text(writes(marker))
    return tree, marker


def rewrite(path, change):
    said = json.loads(path.read_text())
    change(said)
    path.write_text(json.dumps(said))


def test_the_tree_is_never_taken_from_the_sample(sample, stranger, tmp_path):
    tree, marker = stranger
    rewrite(sample / "sources.json", lambda s: s.update(tree=str(tree)))
    done = pack_sh(sample, tmp_path / "out", "--evidence-only")
    assert done.returncode == 2 and "--tree" in done.stderr and not marker.exists()
    assert not (tmp_path / "out").exists()


def test_nothing_the_sample_names_is_run_and_another_recorded_commit_is_said(sample, stranger, tmp_path):
    tree, marker = stranger
    rewrite(sample / "sources.json", lambda s: s.update(tree={"path": str(tree), "commit": "0" * 40}))
    for package in ("sglang", "aiter"):
        with (sample / "sources" / package / package / "__init__.py").open("a") as f:
            f.write(writes(marker))
    done = pack_sh(sample, tmp_path / "out", "--evidence-only", "--tree", TREE)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert not marker.exists()
    assert any("0" * 40 in note for note in said(tmp_path / "out")["notes"])


@pytest.mark.parametrize(
    "listed",
    [
        "traces/decode_rank0.pt.trace.json.gz",
        "traces/graph",
        "measured.json",
        "server/server.log",
        "server/preflight/runtime_check.json",
        "route_attrs",
        "route_attrs/route_attrs.0.json",
    ],
)
def test_a_link_out_of_the_sample_is_not_read(sample, tmp_path, listed):
    if listed == "traces/graph":
        listed = json.loads((sample / "manifest.json").read_text())["graph_captures"][0]["file"]
    outside = tmp_path / "outside"
    path = sample / listed
    if listed == "route_attrs":
        outside.mkdir()
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.rename(outside)
        else:
            outside.write_text("{}")
    path.symlink_to(outside)
    done = pack_sh(sample, tmp_path / "out", "--evidence-only", "--tree", TREE)
    assert done.returncode == 3, done.stdout[-3000:] + done.stderr[-3000:]
    assert "outside the sample" in said(tmp_path / "out")["problems"][0]["what"]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["check.json"]


@pytest.mark.parametrize("name", ["/etc/hostname", "../step_time.json"])
def test_a_name_that_leads_out_of_the_sample_is_not_read(sample, name):
    rewrite(sample / "manifest.json", lambda s: s["traces"][0].update(file=name))
    with pytest.raises(reading.Unreadable, match="outside the sample"):
        reading.load(sample)


def test_links_that_stay_in_the_sample_or_are_not_read_are_left_alone(sample):
    (sample / "work").mkdir()
    (sample / "work" / "cache").symlink_to("/nowhere/to/be/found")
    (sample / "work" / "same").symlink_to(sample / "traces")
    assert reading.load(sample).traces["decode"]


@pytest.mark.parametrize("linked", ["sources/sglang", "sources/aiter/aiter/__init__.py"])
def test_sources_that_lead_out_of_the_sample_are_not_read(sample, tmp_path, linked):
    path, outside = sample / linked, tmp_path / "outside"
    path.rename(outside)
    path.symlink_to(outside)
    done = pack_sh(sample, tmp_path / "out", "--evidence-only", "--tree", TREE)
    assert done.returncode in (2, 3), done.stdout[-3000:] + done.stderr[-3000:]
    assert "outside" in done.stderr + done.stdout
    assert not (tmp_path / "out" / "decode").exists()
    # the same directories, named to the gate by the caller through the sample
    gate = [sys.executable, "-B", str(EVIDENCE / "check.py"), str(sample), "--tree", str(TREE)]
    gate += ["--sglang", str(sample / "sources" / "sglang"), "--aiter", str(sample / "sources" / "aiter")]
    done = subprocess.run(gate, capture_output=True, text=True, check=False, timeout=900)
    assert done.returncode == 3 and "leads outside it" in done.stdout


@pytest.mark.parametrize("path", ["/usr", "..", "sources/sglang\n/usr"])
def test_the_sample_cannot_place_its_sources_elsewhere(sample, tmp_path, path):
    rewrite(sample / "sources.json", lambda s: s.update(aiter=path))
    done = pack_sh(sample, tmp_path / "out", "--evidence-only", "--tree", TREE)
    assert done.returncode in (2, 3), done.stdout[-3000:] + done.stderr[-3000:]
    assert not (tmp_path / "out" / "decode").exists()


def test_sources_outside_the_capture_are_the_callers_to_name(sample, tmp_path):
    own = tmp_path / "own"
    shutil.copytree(sample / "sources", own)
    shutil.rmtree(sample / "sources")
    argv = [sys.executable, "-B", str(EVIDENCE / "pack.py"), sample, TREE, own / "sglang", own / "aiter"]
    argv += [tmp_path / "out", "--evidence-only"]
    env = os.environ | {"PYTHONHASHSEED": "0"}
    done = subprocess.run(
        list(map(str, argv)), capture_output=True, text=True, check=False, env=env, timeout=900
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
