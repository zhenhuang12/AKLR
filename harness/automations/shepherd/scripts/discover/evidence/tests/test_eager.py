"""The eager two-window reading, on the synthetic vLLM sample of synthetic_vllm.py: the good one passes and packs,
and each thing that is wrong with it stops it."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import check  # noqa: E402
import synthetic_vllm as synthetic  # noqa: E402

TREE = synthetic.TREE

pytestmark = pytest.mark.skipif(
    synthetic.commit_of(TREE) is None,
    reason="the sample's frames and measured values are held against a git checkout of AKLR",
)


def checked(tmp_path, change=None):
    root = synthetic.write(tmp_path / "sample", TREE, change)
    report, _ = check.run(
        root, TREE, {"vllm": root / "sources" / "vllm", "aiter": root / "sources" / "aiter"}
    )
    return report, {p["id"] for p in report.document()["problems"]}


def windows(traces, kind, phase="decode"):
    return [document for (name, _), document in traces.items() if name == f"{phase}-{kind}"]


def test_the_two_windows_pass_and_a_call_handed_back_counts_as_native(tmp_path):
    report, kinds = checked(tmp_path)
    assert not kinds, report.document()["problems"]
    for phase in ("prefill", "decode"):
        ranks = report.facts["alignment"][phase]["ranks"]
        assert len(ranks) == 4 and all(
            0.99 < r["matched_share"] < 1 for r in ranks.values()
        )  # the copy has no grid
        for row in report.facts["arg_coverage"][phase].values():
            # one of the three launches runs under the hook wrapper in aklr/core/runtime/: it is vLLM's kernel
            assert row["through_aklr_us"] == 0 and row["native_us"] > 0 and row["share"] == 1.0


def test_the_wrapper_is_not_the_dispatcher(tmp_path):
    """The same launch under a dispatcher frame is AKLR's."""

    def dispatched(manifest, traces):
        for document in windows(traces, "stacks"):
            for event in document["traceEvents"]:
                if event["cat"] == "python_function" and event["name"].endswith(": wrapped"):
                    event["name"] = event["name"].replace("_vllm_hook_registry.py", "dispatch/_dispatcher.py")

    report, _ = checked(tmp_path, dispatched)
    assert all(row["through_aklr_us"] > 0 for row in report.facts["arg_coverage"]["decode"].values())


def stacked_timing(manifest, traces):
    traces["decode-timed", 0] = traces["decode-stacks", 0]


def restarted(manifest, traces):
    next(w for w in manifest["windows"] if w["window"] == "decode-stacks")["server_processes"][0][
        "started_epoch"
    ] += 1


def other_load(manifest, traces):
    next(w for w in manifest["windows"] if w["window"] == "decode-stacks")["load"] = {"concurrency": 16}


def other_grid(manifest, traces):
    for document in windows(traces, "stacks"):
        for event in document["traceEvents"]:
            if event["cat"] == "kernel" and event["name"] == "attention_kernel":
                event["args"]["grid"] = [640, 48, 1]


def no_grid(manifest, traces):
    for kind in ("timed", "stacks"):
        for document in windows(traces, kind):
            for event in document["traceEvents"]:
                if event["cat"] == "kernel" and event["name"] == "attention_kernel":
                    del event["args"]["grid"], event["args"]["block"]


def rank_missing(manifest, traces):
    del traces["decode-timed", 3], traces["decode-stacks", 3]


def no_window_with_stacks(manifest, traces):
    manifest["windows"] = [w for w in manifest["windows"] if w["window"] != "decode-stacks"]


def shapes_missing(manifest, traces):
    for document in windows(traces, "stacks"):
        for event in document["traceEvents"]:
            dims = event["args"].get("Input Dims")
            if event["cat"] == "cpu_op" and dims == [[48, 12, 128], [48, 12, 128]]:
                del event["args"]["Input Dims"]


def another_length(manifest, traces):
    manifest["prefill"]["prompt_tokens"] = 1024


def graph_replays(manifest, traces):
    for document in windows(traces, "timed"):
        event = next(e for e in document["traceEvents"] if e["cat"] == "cuda_runtime")
        event["name"] = "hipGraphLaunch"


@pytest.mark.parametrize("change, kind", [
    (stacked_timing, "windows"),
    (restarted, "windows"),
    (other_load, "windows"),
    (other_grid, "alignment"),
    (no_grid, "alignment"),
    (rank_missing, "ranks"),
    (no_window_with_stacks, "windows"),
    (shapes_missing, "arg-coverage"),
    (another_length, "recipe"),
    (graph_replays, "windows"),
])  # fmt: skip
def test_what_is_wrong_with_a_capture_stops_it(tmp_path, change, kind):
    report, kinds = checked(tmp_path, change)
    assert kind in kinds, (kinds, report.document()["problems"])


def test_a_vllm_sample_of_one_window_in_graph_mode_is_refused(tmp_path):
    def graphed(manifest, traces):
        manifest["graph_mode"] = "piecewise"

    _, kinds = checked(tmp_path, graphed)
    assert kinds == {"layout"}


def test_the_sample_packs_and_the_route_that_handed_the_call_back_is_told(tmp_path):
    root = synthetic.write(tmp_path / "sample", TREE)
    out = tmp_path / "pack"
    argv = [root, TREE, root / "sources" / "vllm", root / "sources" / "aiter", out, "--evidence-only"]
    done = subprocess.run(
        [sys.executable, "-B", str(HERE.parent / "pack.py"), *map(str, argv)],
        capture_output=True,
        text=True,
        check=False,
        timeout=900,
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    for phase in ("prefill", "decode"):
        evidence = out / phase / "evidence"
        said = json.loads((evidence / "route_decisions.json").read_text())
        (route,) = [r for r in said["routes"] if r["function"] == "_wv_split_krc"]
        assert [o["outcome"] for o in route["observed"]] == ["handed_back"]
        assert "## vLLM samples" in (evidence / "FORMAT.md").read_text()
