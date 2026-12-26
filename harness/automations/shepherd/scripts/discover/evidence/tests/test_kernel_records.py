"""The gate and the GPU records: a launch that lost its kernel refuses the sample, a graph with nothing in it does
not."""

import gzip
import json
import shutil
import subprocess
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
    return tmp_path / "sample" / "capture"


def rewrite(sample, ranks, change):
    """``change(events) -> events`` on the timed trace of each of the ranks, the manifest kept to what they hold."""
    manifest = json.loads((sample / "manifest.json").read_text())
    for entry in manifest["traces"]:
        if entry["rank"] not in ranks:
            continue
        path = sample / entry["file"]
        document = json.loads(gzip.decompress(path.read_bytes()))
        document["traceEvents"] = change(document["traceEvents"])
        entry["bytes"] = synthetic.dump(path, document)
        entry["kernels"] = sum(e["cat"] == "kernel" for e in document["traceEvents"])
    (sample / "manifest.json").write_text(json.dumps(manifest, indent=1))


def steps_of(events):
    return sorted((e for e in events if e["name"].startswith("step[")), key=lambda e: e["ts"])


def graph_launches(events):
    return sorted((e for e in events if e["name"] == "hipGraphLaunch"), key=lambda e: e["ts"])


def without_kernels(since=0, keep=()):
    """Drops the GPU record of the graph kernels launched from the step ``since`` on, those named in ``keep`` aside."""

    def change(events):
        lost = {e["args"]["correlation"] for e in graph_launches(events)[since:]}
        return [
            e
            for e in events
            if not (e["cat"] == "kernel" and e["args"]["correlation"] in lost and e["name"] not in keep)
        ]

    return change


def launched(name, record=None):
    """One more launch in every step, after the step's graph, with a GPU record of the given category or none."""

    def change(events):
        top = max(e["args"]["correlation"] for e in events if "correlation" in e.get("args", {}))
        added = []
        for i, (step, graph) in enumerate(zip(steps_of(events), graph_launches(events)), 1):
            call = dict(graph, name=name, ts=step["ts"] + step["dur"] - 50.0, dur=2.0)
            call["args"] = dict(graph["args"], correlation=top + i)
            added.append(call)
            if record:
                held = next(e for e in events if e["cat"] == "kernel")
                added.append(dict(held, cat=record, ts=call["ts"] + 5.0, dur=1.0))
                added[-1]["args"] = dict(held["args"], correlation=top + i)
        return events + added

    return change


def gate(sample):
    sources = sample / "sources"
    report, _ = check.run(sample, TREE, {"sglang": sources / "sglang", "aiter": sources / "aiter"})
    document = report.document()
    return [p["what"] for p in document["problems"] if p["id"] == "kernel-records"], document


def test_the_whole_sample_passes(sample):
    lost, document = gate(sample)
    assert document["problems"] == [] and not any("empty segment" in n for n in document["notes"])


def test_every_card_losing_the_last_steps_is_refused(sample):
    rewrite(sample, range(synthetic.RANKS), without_kernels(since=8))
    lost, _ = gate(sample)
    assert len(lost) == synthetic.RANKS and all("8 graph replays" in what for what in lost)


@pytest.mark.parametrize("ranks", [(3,), range(1, 8)])
def test_a_card_with_no_kernel_at_all_is_refused(sample, ranks):
    rewrite(sample, ranks, lambda events: [e for e in events if e["cat"] != "kernel"])
    lost, _ = gate(sample)
    assert len(lost) == len(ranks) and all("no GPU kernel at all" in what for what in lost)


def test_a_card_with_only_its_first_step_is_refused_and_nothing_crashes(sample, tmp_path):
    rewrite(sample, (3,), without_kernels(since=1))
    lost, _ = gate(sample)
    assert len(lost) == 1 and "rank 3: 15 graph replays" in lost[0]
    sources = sample / "sources"
    argv = [sys.executable, "-B", EVIDENCE / "pack.py", sample, TREE, sources / "sglang", sources / "aiter"]
    argv += [tmp_path / "out", "--evidence-only"]
    done = subprocess.run(list(map(str, argv)), capture_output=True, text=True, check=False, timeout=900)
    assert done.returncode == 3 and sorted(p.name for p in (tmp_path / "out").iterdir()) == ["check.json"]


def test_a_graph_with_nothing_in_it_on_every_card_passes_and_is_said(sample):
    rewrite(sample, range(synthetic.RANKS), launched("hipGraphLaunch"))
    lost, document = gate(sample)
    assert document["problems"] == []
    assert [n for n in document["notes"] if "empty segment" in n] == [
        "decode: graph launch 2 of 2 in DECODE steps has no kernel in any step of any rank: taken as an empty segment"
    ]


def test_a_graph_some_card_has_kernels_of_is_not_empty_on_another(sample):
    rewrite(sample, range(1, 8), launched("hipGraphLaunch"))
    rewrite(sample, (0,), launched("hipGraphLaunch", "kernel"))
    lost, _ = gate(sample)
    assert len(lost) == 7 and all("16 graph replays" in what for what in lost)


def test_a_graph_that_only_copies_passes(sample):
    rewrite(sample, range(synthetic.RANKS), launched("hipGraphLaunch", "gpu_memcpy"))
    _, document = gate(sample)
    assert document["problems"] == [] and not any("empty segment" in n for n in document["notes"])


def test_a_replay_left_with_copies_where_others_have_kernels_is_refused(sample):
    rewrite(sample, range(1, 8), launched("hipGraphLaunch", "gpu_memcpy"))
    rewrite(sample, (0,), launched("hipGraphLaunch", "kernel"))
    lost, _ = gate(sample)
    assert len(lost) == 7 and all("16 graph replays" in what for what in lost)


def test_steps_whose_graphs_have_no_kernel_anywhere_are_not_called_empty(sample):
    rewrite(sample, range(synthetic.RANKS), without_kernels())
    lost, _ = gate(sample)
    assert len(lost) == synthetic.RANKS and all("16 graph replays" in what for what in lost)


def test_a_kernel_launch_without_its_record_is_refused(sample):
    rewrite(sample, (5,), launched("hipExtModuleLaunchKernel"))
    lost, _ = gate(sample)
    assert len(lost) == 1 and "rank 5: 0 graph replays and 16 kernel launches" in lost[0]
