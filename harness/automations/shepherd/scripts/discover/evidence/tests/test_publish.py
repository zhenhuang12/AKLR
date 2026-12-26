"""A pack takes its place whole and writes over nothing: another run's pack, or a directory beside it, is left as it
is."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent
sys.path.insert(0, str(HERE))
import synthetic  # noqa: E402
from test_synthetic import stand_in_campaign  # noqa: E402

TREE = synthetic.TREE


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    if synthetic.commit_of(TREE) is None:
        pytest.skip("the sample's frames and measured values are held against a git checkout of AKLR")
    return synthetic.write(tmp_path_factory.mktemp("sample"), TREE)


def command(sample, out, *options):
    sources = sample / "sources"
    argv = [
        sys.executable,
        "-B",
        EVIDENCE / "pack.py",
        sample,
        TREE,
        sources / "sglang",
        sources / "aiter",
        out,
    ]
    return list(map(str, [*argv, *options]))


def run(argv):
    return subprocess.run(argv, capture_output=True, text=True, check=False, timeout=900)


def beside(out):
    """A directory another tool keeps under the name a pack was once built in."""
    theirs = out.with_name(out.name + ".building")
    theirs.mkdir(parents=True)
    (theirs / "mine").write_text("keep")
    return theirs


def whole(out):
    """Every file of the pack is as SHA256SUMS lists it, and none says where it was built."""
    listed = dict(line.split("  ", 1)[::-1] for line in (out / "SHA256SUMS").read_text().splitlines())
    held = {str(p.relative_to(out)): p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS"}
    assert set(listed) == set(held)
    for name, path in held.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == listed[name]
        assert b".building" not in path.read_bytes(), name


def test_a_directory_beside_the_output_is_left_as_it_is(sample, tmp_path):
    out = tmp_path / "out"
    theirs = beside(out)
    done = run(command(sample, out, "--campaign", stand_in_campaign(tmp_path / "campaign")))
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert (theirs / "mine").read_text() == "keep"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["campaign", "out", "out.building"]
    whole(out)


def test_a_run_that_fails_half_way_removes_only_what_it_made(sample, tmp_path):
    out = tmp_path / "out"
    theirs = beside(out)
    campaign = stand_in_campaign(tmp_path / "campaign")
    (campaign / "check" / "contracts_index.py").write_text("raise SystemExit('broken on purpose')\n")
    done = run(command(sample, out, "--campaign", campaign))
    assert done.returncode == 3, done.stdout[-3000:] + done.stderr[-3000:]
    assert sorted(p.name for p in out.iterdir()) == ["check.json"]
    assert "broken on purpose" in json.loads((out / "check.json").read_text())["problems"][0]["what"]
    assert (theirs / "mine").read_text() == "keep"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["campaign", "out", "out.building"]


def test_of_two_runs_into_one_output_one_writes_it(sample, tmp_path):
    out = tmp_path / "out"
    argv = command(sample, out, "--evidence-only")
    both = [
        subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)
    ]
    said = [process.communicate(timeout=900) for process in both]
    codes = sorted(process.returncode for process in both)
    assert codes == [0, 2], said
    assert "nothing written" in "".join(err for _, err in said)
    whole(out)
    assert [p.name for p in tmp_path.iterdir()] == ["out"]
    # and a later run leaves it too
    before = (out / "SHA256SUMS").read_bytes()
    assert run(argv).returncode == 2 and (out / "SHA256SUMS").read_bytes() == before


def test_the_gate_writes_its_report_over_nothing(sample, tmp_path):
    report = tmp_path / "report.json"
    report.write_text("mine")
    sources = sample / "sources"
    argv = [sys.executable, "-B", EVIDENCE / "check.py", sample, "--tree", TREE, "--json", report]
    argv += ["--sglang", sources / "sglang", "--aiter", sources / "aiter"]
    done = run(list(map(str, argv)))
    assert done.returncode == 2 and "not written over" in done.stderr and report.read_text() == "mine"
