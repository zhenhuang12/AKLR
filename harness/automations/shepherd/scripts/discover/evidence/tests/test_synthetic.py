"""The synthetic sample from sampling to evidence pack: what passes, what is written and what is refused."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent
sys.path.insert(0, str(HERE))
import synthetic  # noqa: E402

TREE = synthetic.TREE


def pack(capture, out, *options):
    sources = capture / "sources"
    argv = [capture, TREE, sources / "sglang", sources / "aiter", out, *options]
    return subprocess.run(
        [sys.executable, "-B", str(EVIDENCE / "pack.py"), *map(str, argv)],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )


def read(path):
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    if synthetic.commit_of(TREE) is None:
        pytest.skip("the sample's frames and measured values are held against a git checkout of AKLR")
    return synthetic.write(tmp_path_factory.mktemp("sample"), TREE)


@pytest.fixture(scope="module")
def packed(sample, tmp_path_factory):
    out = tmp_path_factory.mktemp("pack") / "out"
    done = pack(sample, out, "--evidence-only")
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return out


def test_the_sample_passes_and_only_evidence_is_written(packed):
    assert read(packed / "check.json")["problems"] == []
    assert sorted(p.name for p in (packed / "decode").iterdir()) == ["evidence"]
    assert read(packed / "phases.json")["phases"] == [{"phase": "decode", "items": 6, "groups": 1}]


def test_every_hot_spot_has_time_arguments_and_contract_answers(packed):
    evidence = packed / "decode" / "evidence"
    index = read(evidence / "index.json")
    items = {e["kernel"]: read(evidence / e["file"]) for e in index["items"]}
    assert {
        "aiter::fused_experts_kernel",
        "aiter::rms_norm_kernel",
        "aiter::softmax_topk_kernel",
        "ncclDevKernel_Generic_0",
    } <= set(items)
    assert all(item["native_args"] for item in items.values())
    assert [c["kernel"] for c in index["collectives"]] == ["ncclDevKernel_Generic_0"]
    assert set(read(evidence / "time.json")["items"]) == set(read(evidence / "contracts.json")["items"])
    assert read(evidence / "time.json")["step_from"] == "baseline"


def test_the_route_that_handed_the_router_back_is_told(packed):
    said = read(packed / "decode" / "evidence" / "route_decisions.json")
    (route,) = [r for r in said["routes"] if r["function"] == "_select_experts"]
    assert route["installed"] is True
    assert [o["outcome"] for o in route["observed"]] == ["handed_back"]


def test_a_pack_without_a_route_record_says_what_that_leaves_open(packed):
    said = read(packed / "decode" / "evidence" / "route_attributes.json")
    assert said["recorded"] is False and "cannot be judged" in said["missing"]


def test_with_prefill_both_phases_are_packed(tmp_path):
    if synthetic.commit_of(TREE) is None:
        pytest.skip("the sample's frames and measured values are held against a git checkout of AKLR")
    capture = synthetic.write(tmp_path / "sample", TREE, prefill=True)
    done = pack(capture, tmp_path / "out", "--evidence-only")
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert read(tmp_path / "out" / "check.json")["problems"] == []
    phases = {row["phase"]: row for row in read(tmp_path / "out" / "phases.json")["phases"]}
    assert set(phases) == {"prefill", "decode"} and phases["decode"]["items"] == 6
    evidence = tmp_path / "out" / "prefill" / "evidence"
    assert phases["prefill"]["items"] == len(read(evidence / "index.json")["items"]) >= 4
    assert set(read(evidence / "time.json")["items"]) == set(read(evidence / "contracts.json")["items"])
    assert read(evidence / "time.json")["step_from"] == "baseline"


def stand_in_campaign(at):
    """The files a campaign directory must hold, as small as they can be."""
    (at / "agent").mkdir(parents=True)
    (at / "check").mkdir()
    (at / "agent" / "TASK.md").write_text("Evidence {PACK}, sources {SOURCES}, tree {AKLR}; write {OUT}.\n")
    (at / "agent" / "answers.schema.json").write_text("{}")
    (at / "check" / "check.py").write_text("")
    (at / "check" / "contracts_index.py").write_text(
        "import sys\nfrom pathlib import Path\n\n"
        "out = Path(sys.argv[sys.argv.index('--out') + 1])\n"
        "(out / 'contracts').mkdir()\n"
        "(out / 'contracts.md').write_text('none')\n"
    )
    return at


def test_with_a_campaign_the_task_and_prompts_are_written(sample, tmp_path):
    done = pack(sample, tmp_path / "out", "--campaign", stand_in_campaign(tmp_path / "campaign"))
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    phase = tmp_path / "out" / "decode"
    assert sorted(p.name for p in phase.iterdir()) == [
        "TASK.md",
        "answers.schema.json",
        "check",
        "evidence",
        "prompts",
    ]
    task = (phase / "TASK.md").read_text()
    assert (
        task
        == "Evidence {IN}/evidence, sources {IN}/sglang and {IN}/aiter, tree {IN}/aklr_tree; write {OUT}.\n"
    )
    (prompt,) = sorted((phase / "prompts").iterdir())
    said = prompt.read_text()
    # only the two directories are left to fill, and the checker is told which tree to read
    assert set(re.findall(r"\{[A-Z_]+\}", said)) == {"{IN}", "{OUT}"}
    assert "--tree {IN}/aklr_tree" in said


def test_without_a_campaign_the_pack_is_not_started(sample, tmp_path):
    done = pack(sample, tmp_path / "out")
    assert done.returncode == 2
    assert "--campaign <dir> is needed" in done.stderr
    assert not (tmp_path / "out").exists()


def test_a_missing_rank_is_refused(sample, tmp_path):
    manifest = sample / "manifest.json"
    held = manifest.read_text()
    said = json.loads(held)
    said["traces"] = [t for t in said["traces"] if t["rank"] != 3]
    manifest.write_text(json.dumps(said))
    try:
        done = pack(sample, tmp_path / "out", "--evidence-only")
    finally:
        manifest.write_text(held)
    assert done.returncode == 3, done.stdout[-2000:] + done.stderr[-2000:]
    assert [p["id"] for p in read(tmp_path / "out" / "check.json")["problems"]] == ["ranks"]
    assert not (tmp_path / "out" / "decode").exists()
