"""The whole path of discover on a synthetic sample with stand-in answers: packing, analysis, checking, review, ranking
and the reply on an issue. No model and no GPU.

Packing and checking import the AKLR tree's contracts, so unlike the other shepherd tests these need PyYAML,
pydantic, torch (the CPU build does) and the other parts of discover. Where one is missing they are skipped, and say
which. Python 3.12 on Linux, from the repository's root:

    python -m pip install pytest pyyaml pydantic==2.13.4
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python -m pytest -v -rs harness/tests/shepherd/test_discover_chain.py
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
SCRIPTS = REPOSITORY / "harness/automations/shepherd/scripts"
DISCOVER = SCRIPTS / "discover"
PHASES = ("decode", "prefill")

sys.path.insert(0, str(SCRIPTS))

from discover.demo.__main__ import missing  # noqa: E402

LACKING = missing()
pytestmark = pytest.mark.skipif(bool(LACKING), reason=f"missing: {', '.join(LACKING)}")

# The path from an issue once more, on a pack that is already built: packing is by far the slowest step, and one sample
# gives the same pack each time. A run that stops for a missing answer reads no contracts index, so none is built.
AGAIN = """
import shutil, sys
from discover import job, run, simulate
pack, index = sys.argv[1], sys.argv[2] == "index"
job.pack_sample = lambda entry, out: shutil.copytree(pack, out)
if not index:
    run.index_contracts = lambda stage: False
sys.exit(simulate.main(sys.argv[3:]))
"""


def python(home, *argv):
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(SCRIPTS), "HOME": str(home), "HIP_VISIBLE_DEVICES": ""}
    command = [sys.executable, "-B", *map(str, argv)]
    return subprocess.run(command, capture_output=True, text=True, timeout=900, env=env)


def said(done):
    return done.stdout[-3000:] + done.stderr[-3000:]


def again(home, pack, index, capture, out, answers, issue=DISCOVER / "demo/issue.md"):
    argv = ["-c", AGAIN, pack, "index" if index else "", "--issue", issue, "--capture", capture]
    argv += ["--tree", REPOSITORY, "--framework-source", capture / "sources/sglang", "--out", out]
    return python(home, *argv, "--replay", answers)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """One run of the demo command, read by every test here and changed by none."""
    at = tmp_path_factory.mktemp("discover")
    done = python(at, "-m", "discover.demo", "--out", at / "demo")
    assert done.returncode == 0, said(done)
    return at / "demo"


def test_an_issue_becomes_a_reply_without_a_model(demo):
    out = demo / "simulation"
    assert json.loads((out / "results/job.json").read_text())["ok"]
    record = json.loads((out / "results/run/run_record.json").read_text())
    assert record["model"] == "none: recorded answers"
    reply = (out / "issue/comment-1.md").read_text()
    assert "### To hand out (2)" in reply and "### To compare first" in reply and "On hold: 2." in reply
    # and each phase has a report of its own
    for number, phase in enumerate(PHASES, 2):
        assert f"<!-- aklr-discover phase {phase} -->" in (out / f"issue/comment-{number}.md").read_text()
    assert set(json.loads((out / "results/reply.json").read_text())["phases"]) == set(PHASES)
    assert "stand-in" in (out / "steps.md").read_text()
    # what would be uploaded and posted names no place of this machine
    said = [out / "results/reply.json", *(out / "issue").glob("*.md")]
    for text in (path.read_text() for path in said):
        assert str(demo.parent) not in text and str(REPOSITORY) not in text
    # A stand-in answer the checker no longer takes would leave its questions undecided.
    checked = list((out / "results/run").glob("*/merged/checked.json"))
    assert len(checked) == len(PHASES)
    for held in checked:
        assert not json.loads(held.read_text()).get("not_answered")


def test_the_review_turns_one_conclusion_down_and_the_second_round_answers_it(demo):
    record = json.loads((demo / "simulation/results/run/run_record.json").read_text())
    stages = record["stages"]
    for phase in PHASES:
        assert stages[f"{phase}/review"]["stands"]["false"] == 1
        assert stages[f"{phase}/second"]["refused"]
        assert stages[f"{phase}/reviewed"]["stands"]["false"] == 0


def recommended(demo):
    """Every question, call site, contract and report heading of the run that finished."""
    phases = json.loads((demo / "simulation/results/reply.json").read_text())["phases"].values()
    rows = [row for part in phases for rows in part["lists"].values() for row in rows]
    found = {row["id"] for row in rows} | {row["contract"] for row in rows}
    found |= {row["call_site"]["function"] for row in rows}
    found |= {line for part in phases for line in part["report"].splitlines() if line.startswith("## ")}
    assert rows and len(found) > 3
    return found - {None, ""}


@pytest.mark.parametrize("missed", [("decode",), ("prefill",), PHASES], ids="+".join)
def test_a_missing_answer_is_named_and_nothing_of_the_run_is_posted_or_uploaded(demo, tmp_path, missed):
    answers = shutil.copytree(demo / "answers", tmp_path / "answers")
    for phase in missed:
        (answers / phase / "logs/analysis/g1.answer").unlink()
    pack, capture = demo / "simulation/results/pack", demo / "sample/capture"
    done = again(tmp_path, pack, False, capture, tmp_path / "simulation", answers)
    assert done.returncode == 1, said(done)
    comments = sorted((tmp_path / "simulation/issue").glob("*.md"))
    assert len(comments) == 1
    reply = comments[0].read_text()
    # the run stops at the first phase that lacks an answer, and names it
    assert "**Not completed.**" in reply and f"{missed[0]}/logs/analysis/g1.answer" in reply
    uploaded = (tmp_path / "simulation/results/reply.json").read_text()
    assert json.loads(uploaded)["phases"] == {}
    for text in recommended(demo):
        assert text not in reply and text not in uploaded, text


def test_no_tree_or_code_that_a_sample_or_a_request_names_is_run(tmp_path):
    ran = tmp_path / "ran"
    trace = f"open({str(ran)!r}, 'w').close()\n"
    other = tmp_path / "other_tree"
    (other / "aklr").mkdir(parents=True)
    (other / "aklr/__init__.py").write_text(trace)
    written = DISCOVER / "evidence/tests/synthetic.py"
    done = python(tmp_path, written, tmp_path / "sample", "--tree", REPOSITORY)
    assert done.returncode == 0, said(done)
    capture = tmp_path / "sample/capture"
    # the sample names another tree as its own, and its copies of the sources would leave a trace if imported
    named = json.loads((capture / "sources.json").read_text())
    (capture / "sources.json").write_text(json.dumps(named | {"tree": {"path": str(other)}}))
    for package in (capture / "sources/sglang/sglang", capture / "sources/aiter/aiter"):
        with (package / "__init__.py").open("a") as held:
            held.write(trace)
    write = (
        "import sys; from pathlib import Path; from discover.demo.__main__ import stand_ins; "
        "out = Path(sys.argv[3]); out.mkdir(); stand_ins(Path(sys.argv[1]), Path(sys.argv[2]), out)"
    )
    done = python(tmp_path, "-c", write, capture, REPOSITORY, tmp_path / "written")
    assert done.returncode == 0, said(done)
    issue = tmp_path / "issue.md"
    issue.write_text((DISCOVER / "demo/issue.md").read_text() + f"tree: {other}\n")
    pack, out = tmp_path / "written/answers-from", tmp_path / "simulation"
    done = again(tmp_path, pack, True, capture, out, tmp_path / "written/answers", issue)
    assert done.returncode == 0, said(done)
    assert not ran.exists()
