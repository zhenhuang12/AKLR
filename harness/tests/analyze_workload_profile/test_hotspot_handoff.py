#!/usr/bin/env python3
import contextlib
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path
from unittest import mock
from xml.dom import minidom

TESTS = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.dirname(os.path.dirname(TESTS))
SCRIPTS = os.path.join(HARNESS, "skills/analyze-workload-profile/scripts")
sys.path.insert(0, SCRIPTS)


def load(name):
    spec = importlib.util.spec_from_loader(name, SourceFileLoader(name, os.path.join(SCRIPTS, f"{name}.py")))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


combine, attribute, summary = load("combine_windows"), load("attribute_code"), load("hotspot_summary")
LOOP = ["step[VERIFY]", "scheduler.run_batch"]
FMOE = "aiter::fmoe_bf16<int>(float*)"
ADD = "void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctorOnSelf_add<float> >(int)"


def kernel(symbol, share, verdict="work", phase="step[VERIFY]"):
    return {
        "kernel": symbol,
        "symbol": symbol,
        "calls": 100,
        "gpu_ms": 900.0 * share,
        "verdict": verdict,
        "phases": [
            {
                "phase": phase,
                "gpu_ms": 900.0 * share,
                "work_ms": 900.0 * share,
                **({"ms_per_step": 90.0 * share, "share_step": share} if phase in LOOP else {}),
            }
        ],
    }


def profile(name, at, kernels, checks=None, findings=(), stacks=False):
    phases = [
        {"phase": "step[VERIFY]", "steps": 10, "host_ms": 40.0, "gpu_ms": 800.0, "detail": {"bs": [8, 8, 8]}},
        {
            "phase": "step[EXTEND]",
            "steps": 2,
            "host_ms": 1500.0,
            "gpu_ms": 1200.0,
            "detail": {"toks": [9, 9, 9]},
        },
    ]
    return {
        "window": name,
        "ranks": [f"{name}.trace.json"],
        "seconds": 10.0,
        "taken": {
            "started_at": "2026-12-03T08:36:23Z",
            "started_at_unix": 1796286983.0 + at,
            "ended_at_unix": 1796287019.0 + at,
            "wall_s": 10.0,
            "profiled": True,
            "reason": f"window {name}",
            "profile": {"request": {"with_stack": stacks, "record_shapes": stacks}},
        },
        "trace": {
            "trace": f"{name}.trace.json",
            "phases": phases,
            "kernels": [
                {
                    "symbol": row["symbol"],
                    "kernel": row["kernel"],
                    "phases": [
                        {
                            "phase": part["phase"],
                            "calls": 100,
                            "gpu_ms": part["gpu_ms"],
                            "cases": [
                                {
                                    "op": "aten::add",
                                    "input_dims": [[8, 4]],
                                    "input_types": ["float"],
                                    "calls": 100,
                                }
                            ]
                            * ("_add" in row["symbol"]),
                        }
                        for part in row["phases"]
                    ],
                }
                for row in kernels
            ],
        },
        "findings": {
            "trace": f"{name}.trace.json",
            "wall_ms": 10000.0,
            "kernels": kernels,
            "findings": list(findings),
            "checks": checks or {"closure": "ok", "timestamps": "ok"},
            "strata": [
                {
                    "phases": LOOP,
                    "steps": 10,
                    "histogram": "sglang:inter_token_latency_seconds",
                    "unprofiled_step_ms": 90.0,
                    "work_ms_per_step": 60.0,
                }
            ],
        },
    }


def handoff(profiles, code=None, plain=(), prediction=None, floor=0.01):
    return combine.Handoff(profiles, code or {}, list(plain), prediction, floor).document()


def entry(document, text, stratum=None):
    return next(
        row for row in document["hotspots"] if text in row["title"] and stratum in (None, row["stratum"])
    )


class Handoff(unittest.TestCase):
    def test_a_kernel_in_two_clean_windows_is_confirmed_with_its_share_of_the_unprofiled_step(self):
        document = handoff(
            [
                profile("p1", 0, [kernel(FMOE, 0.15), kernel(ADD, 0.10)]),
                profile("p2", 600, [kernel(FMOE, 0.13)]),
            ]
        )
        fmoe, add = entry(document, "fmoe"), entry(document, "add")
        self.assertEqual(
            (fmoe["kind"], fmoe["status"], fmoe["verdict"], fmoe["rank"]), ("kernel", "confirmed", "work", 1)
        )
        self.assertEqual(
            fmoe["share_of_step"],
            {"min": 0.13, "median": 0.14, "max": 0.15, "of": "unprofiled step", "windows": ["p1", "p2"]},
        )
        self.assertEqual(fmoe["ms_per_step"]["median"], 12.6)
        self.assertEqual((fmoe["stratum"], fmoe["windows"]), ("step[VERIFY]", ["p1", "p2"]))
        self.assertIn("throughput.output.tokens_per_second", fmoe["feeds"])
        self.assertEqual(
            fmoe["where"],
            {"package": "aiter", "file": None, "line": None, "function": None, "frames": [], "symbol": FMOE},
        )
        self.assertEqual((add["status"], add["where"]["package"]), ("seen once", "torch"))
        self.assertEqual(add["ops"][0]["input_dims"], [[8, 4]])
        self.assertEqual(
            add["title"], "aten::add (native::vectorized_elementwise_kernel<4> CUDAFunctorOnSelf_add)"
        )

    def test_a_window_whose_closure_failed_confirms_nothing(self):
        document = handoff(
            [
                profile("p1", 0, [kernel(FMOE, 0.15)]),
                profile("p2", 600, [kernel(FMOE, 0.13)], {"closure": "fail", "timestamps": "ok"}),
            ]
        )
        self.assertEqual(entry(document, "fmoe")["status"], "seen once")

    def test_a_later_wait_or_two_later_windows_without_it_overturn_a_hotspot(self):
        waited = handoff(
            [profile("p1", 0, [kernel(FMOE, 0.15)]), profile("p2", 600, [kernel(FMOE, 0.13, "wait")])]
        )
        self.assertEqual(
            (entry(waited, "fmoe")["status"], entry(waited, "fmoe")["verdict"]), ("overturned", "wait")
        )
        gone = handoff(
            [
                profile("p1", 0, [kernel(FMOE, 0.15), kernel(ADD, 0.1)]),
                profile("p2", 600, [kernel(ADD, 0.1)]),
                profile("p3", 900, [kernel(ADD, 0.1)]),
            ]
        )
        self.assertEqual(entry(gone, "fmoe")["status"], "overturned")
        self.assertIn("p2, p3", entry(gone, "fmoe")["overturned_by"])
        self.assertEqual(entry(gone, "add")["status"], "confirmed")

    def test_a_prefill_kernel_no_anchor_times_is_a_share_of_the_profiled_step_and_ranks_after(self):
        document = handoff([profile("p1", 0, [kernel(ADD, 0.02), kernel(FMOE, 0.5, phase="step[EXTEND]")])])
        prefill = entry(document, "fmoe")
        self.assertEqual(
            (prefill["share_of_step"]["of"], prefill["share_of_step"]["median"]), ("profiled step", 0.375)
        )
        self.assertEqual((prefill["feeds"][0], prefill["rank"]), ("latency.ttft.*", 2))

    def test_host_time_a_stall_and_short_calls_are_entries_and_short_calls_overlap_the_kernels(self):
        findings = [
            {
                "id": "host-bound-1",
                "class": "host-bound",
                "phase": None,
                "share_wall": 0.05,
                "share_unprofiled": None,
                "gaps": ["no stack sample"],
                "location": {
                    "host": "sglang.prefill",
                    "stall": {"stretches": 1, "longest_ms": 505.0, "phases": ["step[EXTEND]"]},
                },
            },
            {
                "id": "transfer-sync-1",
                "class": "transfer-sync",
                "phase": None,
                "share_wall": 0.03,
                "share_unprofiled": 0.02,
                "location": {"waits": []},
            },
            {
                "id": "kernel-fragmented-1",
                "class": "kernel-fragmented",
                "phase": None,
                "share_wall": 0.4,
                "share_unprofiled": 0.43,
                "location": {"under_us": 10.0, "calls": 9, "kernels": 170},
            },
        ]
        document = handoff([profile("p1", 0, [kernel(FMOE, 0.15)], findings=findings)])
        stall, sync, short = (entry(document, text) for text in ("stall under", "synchronize", "under 10 us"))
        self.assertEqual(
            (stall["kind"], stall["stratum"], stall["where"]["host"]),
            ("stall", "step[EXTEND]", "sglang.prefill"),
        )
        self.assertEqual(stall["share_of_step"]["of"], "profiled window")
        self.assertEqual((sync["kind"], sync["share_of_step"]["of"]), ("host", "unprofiled step"))
        self.assertIn("overlaps", short)
        self.assertEqual(document["hotspots"][-1], short)

    def test_no_window_with_stacks_is_said_with_the_command_that_takes_one(self):
        document = handoff([profile("p1", 0, [kernel(FMOE, 0.15)])])
        self.assertEqual([row["kind"] for row in document["hotspots"]], ["kernel"])
        self.assertTrue(document["stacks"]["note"].startswith("no window had Python stacks"))
        self.assertIn("with_stack=true", document["stacks"]["command"])
        self.assertEqual(document["stacks"]["strata_without"], ["step[VERIFY]"])

    def test_a_function_of_a_window_with_stacks_is_a_code_hotspot_confirmed_by_its_kernels(self):
        found = attribute.Attribution(attribute.PACKAGES)
        found.add(
            attribute.Stacks(Path(TESTS) / "fixtures/stack-window.trace.json", found.packages, found.seen)
        )
        kernels = [kernel("K_sum", 0.1), kernel("K_div", 0.1), kernel("K_add", 0.1)]
        document = handoff(
            [
                profile("p1", 0, kernels),
                profile("p2", 600, kernels),
                profile("s1", 900, kernels, stacks=True),
            ],
            {"s1": found.document(30)},
            floor=0.001,
        )
        code = entry(document, "_mhc_pre_torch", "step[VERIFY]")
        self.assertEqual(
            (code["kind"], code["stratum"], code["status"]), ("code", "step[VERIFY]", "confirmed")
        )
        self.assertEqual(code["confirmed_by"], "its kernels, confirmed in windows p1, p2, s1")
        self.assertEqual(code["where"]["file"], "sglang/kernels/mhc.py")
        self.assertEqual([frame["function"] for frame in code["where"]["frames"]], ["run_batch", "forward"])
        self.assertEqual(
            (code["share_of_step"]["of"], code["share_of_step"]["median"]), ("unprofiled step", 0.0031)
        )
        self.assertEqual((code["verdict"], code["windows"], code["time"]), ("work", ["s1"], "device"))
        self.assertTrue(any("replayed from a graph" in gap for gap in code["gaps"]))
        verify = next(row for row in document["strata"] if row["stratum"] == "step[VERIFY]")
        self.assertEqual((verify["view"], verify["stack_windows"]), ("code", ["s1"]))
        self.assertEqual(document["stacks"]["windows"], ["s1"])
        self.assertTrue(next(row for row in document["timeline"] if row["window"] == "s1")["stacks"])

    def test_a_prediction_is_attached_for_the_metrics_the_stratum_feeds(self):
        prediction = {
            "baseline": {"metrics": {"latency.itl.mean": 0.044, "latency.ttft.p90": 4.4}},
            "findings": [
                {
                    "id": "kernel-heavy-1",
                    "class": "kernel-heavy",
                    "where": FMOE,
                    "reach": "never",
                    "bound": {"latency.itl.mean": [0.042, 0.04, 0.039], "latency.ttft.p90": [4.3, 4.3, 4.3]},
                }
            ],
        }
        gain = entry(handoff([profile("p1", 0, [kernel(FMOE, 0.15)])], prediction=prediction), "fmoe")[
            "predicted_gain"
        ]
        self.assertEqual(gain["finding"], "kernel-heavy-1")
        self.assertEqual(
            gain["metrics"], {"latency.itl.mean": {"baseline": 0.044, "removed": [0.042, 0.04, 0.039]}}
        )

    def test_a_prediction_without_a_bound_attaches_none_and_does_not_fail(self):
        findings = [
            {
                "id": "off-server-1",
                "class": "off-server",
                "phase": "step[VERIFY]",
                "share_wall": 0.2,
                "share_unprofiled": None,
                "location": {},
            }
        ]
        prediction = {
            "baseline": {"metrics": {"latency.itl.mean": 0.044}},
            "findings": [
                {"id": "kernel-heavy-1", "class": "kernel-heavy", "where": FMOE, "bound": None},
                {"id": "off-server-1", "class": "off-server", "where": None, "bound": None},
            ],
        }
        document = handoff([profile("p1", 0, [kernel(FMOE, 0.15)], findings=findings)], prediction=prediction)
        self.assertIsNone(entry(document, "fmoe")["predicted_gain"])
        self.assertIsNone(entry(document, "nothing to run")["predicted_gain"])

    def test_thin_strata_and_an_unweighted_handoff_are_warned_about(self):
        profiles = [profile("p1", 0, [kernel(FMOE, 0.15)]), profile("p2", 600, [kernel(FMOE, 0.13)])]
        warned = combine.Handoff(profiles, {}, [], None, 0.01).document(False)["coverage_warnings"]
        self.assertTrue(warned[0].startswith("the windows are unweighted across the run"))
        self.assertIn("step[EXTEND]: 4 profiled steps (under 20 is thin), 0 window(s) with stacks", warned[2])
        self.assertIn("step[VERIFY]: 20 profiled steps", warned[1])
        quiet = handoff(profiles)["coverage_warnings"]
        self.assertFalse(any("unweighted" in line for line in quiet))
        self.assertEqual(
            combine.coverage_warnings(
                [{"stratum": "step[DECODE]", "profiled_steps": 40, "stack_windows": ["s1", "s2"]}], True
            ),
            [],
        )

    def test_the_handoff_says_whether_the_windows_are_weighed_by_the_run(self):
        windows = combine.Windows.__new__(combine.Windows)
        windows.profiles = [profile("p1", 0, [kernel(FMOE, 0.15)])]
        windows.since, windows.tried, windows.size_error = "--run-start", {}, None
        windows.missing, windows.histogram, windows.positions = ["p1/metrics-first.prom"], None, None
        self.assertIs(windows.hotspot(20)["weighted"], False)
        windows.missing, windows.histogram = [], "sglang:num_tokens"
        self.assertIs(windows.hotspot(20)["weighted"], False)

    def test_windows_a_server_histogram_counts_are_weighted_and_not_warned_about(self):
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directory)
        made = profile("p1", 0, [kernel(FMOE, 0.15)])
        for phase, sizes in zip(made["trace"]["phases"], ([80], [18])):
            phase["sizes"] = sizes
        window = directory / "p1" / "window.json"
        window.parent.mkdir()
        window.write_text(json.dumps(made["taken"]))
        (window.parent / "metrics-first.prom").write_text("")
        (window.parent / "metrics-last.prom").write_text(
            "\n".join(
                f'sglang:step_tokens_bucket{{le="{bound}"}} {count}'
                for bound, count in (("1.0", 0), ("8.0", 10), ("16.0", 12), ("+Inf", 12))
            )
            + "\nsglang:step_tokens_sum 98\n"
        )
        reduction, findings, output = (
            directory / "reduction.json",
            directory / "findings.json",
            directory / "hotspot.json",
        )
        reduction.write_text(json.dumps({"traces": [made["trace"]]}))
        findings.write_text(json.dumps(made["findings"]))
        argv = [
            "combine_windows.py",
            "--profile",
            str(window),
            str(reduction),
            str(findings),
            "--output",
            str(output),
        ]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            combine.main()
        document = json.loads(output.read_text())
        self.assertEqual(
            (document["weighted"], document["step_histogram"], document["size_positions"]),
            (True, "sglang:step_tokens", [0]),
        )
        self.assertFalse(any("unweighted" in line for line in document["coverage_warnings"]))
        self.assertTrue(
            any(line.startswith("step[EXTEND]: 2 profiled steps") for line in document["coverage_warnings"])
        )

    def test_the_timeline_holds_the_plain_windows_and_what_each_profiled_one_confirmed(self):
        document = handoff(
            [profile("p1", 0, [kernel(FMOE, 0.15)]), profile("p2", 600, [kernel(FMOE, 0.13)])],
            plain=[
                (
                    "u1",
                    {
                        "started_at_unix": 1796286950.0,
                        "wall_s": 30.0,
                        "profiled": False,
                        "reason": "before p1",
                    },
                )
            ],
        )
        self.assertEqual([row["window"] for row in document["timeline"]], ["u1", "p1", "p2"])
        self.assertEqual(document["timeline"][1]["confirmed"], [entry(document, "fmoe")["id"]])
        self.assertEqual(
            (document["timeline"][0]["profiled"], document["timeline"][0]["reason"]), (False, "before p1")
        )


class Summary(unittest.TestCase):
    def setUp(self):
        hostile = 'void a::b<c[1]>::run("x", {y}) | `z` #1; d:e'
        self.document = handoff(
            [
                profile(
                    "p1",
                    0,
                    [
                        kernel(FMOE, 0.15),
                        kernel(ADD, 0.10),
                        kernel(hostile, 0.05),
                        kernel(FMOE, 0.5, phase="step[EXTEND]"),
                    ],
                ),
                profile("p2", 600, [kernel(FMOE, 0.13), kernel(ADD, 0.10)]),
            ],
            plain=[
                ("u1", {"started_at_unix": 1796286950.0, "wall_s": 30.0, "profiled": False, "reason": "r"})
            ],
        )
        self.made = summary.Summary(self.document, "throughput.output.tokens_per_second", 5)
        self.text = self.made.text(
            "**[performance-analyst]** Analysis progress",
            "181.44 in baseline.json",
            "https://example.test/run/1",
            "https://example.test/figure.svg",
        )
        self.figure = self.made.figure(("181.4 tok/s", "40 requests outside profiling"))

    def test_the_comment_is_the_figure_a_short_table_and_the_report(self):
        self.assertNotIn("```", self.text)
        self.assertIn(
            "![Where one step of step[VERIFY] goes, by hotspot](https://example.test/figure.svg)", self.text
        )
        rows = [line for line in self.text.splitlines() if line.startswith("| **H")]
        self.assertEqual(len(rows), 3)
        self.assertIn("| 14.0<br><sub>13.0 to 15.0</sub> | 12.60 | ✅ confirmed, 2 windows |", rows[0])
        self.assertIn("`report.html` in the artifact of [this run](https://example.test/run/1)", self.text)
        self.assertIn(
            "`step[VERIFY]` feeds `throughput.output.tokens_per_second`, baseline 181.44 in baseline.json. "
            "Windows: 2 profiled, 0 of them with stacks, and 1 plain.",
            self.text,
        )
        lines = [line for line in self.text.splitlines() if line and not line.startswith("|")]
        self.assertEqual(len(lines), 4)

    def test_without_a_place_for_the_figure_the_comment_is_the_table(self):
        text = self.made.text("T", None, None)
        self.assertNotIn("![", text)
        self.assertIn("| **H1** |", text)

    def test_the_figure_is_one_bar_for_each_hotspot_of_the_stratum_that_feeds_the_metric(self):
        minidom.parseString(self.figure)
        self.assertIn("Where one VERIFY step goes", self.figure)
        self.assertEqual(self.figure.count(f'fill="{summary.HUE}"'), 3)
        self.assertEqual(self.figure.count(f'fill="{summary.MUTED}"/>'), 0)
        self.assertEqual(self.made.figure().count(">20%<"), 1)
        for text in (
            "181.4 tok/s",
            "40 requests outside profiling",
            ">14.0%<",
            ">71.0%<",
            "Rest of the step, no hotspot",
            "2 profiled, 0 with stacks, 1 plain",
            "90.0 ms",
        ):
            self.assertIn(text, self.figure)
        self.assertNotIn("EXTEND", self.figure)
        other = summary.Summary(self.document, "latency.ttft.p90", 5)
        self.assertEqual(other.stratum["stratum"], "step[EXTEND]")

    def test_a_name_the_figure_cannot_hold_as_markup_is_escaped(self):
        self.assertIn(">a&lt;b&amp;&quot;c<", summary.glyphs(0, 0, 'a<b&"c'))

    def test_a_function_is_shown_with_its_file_and_the_kernel_that_carries_most_of_its_time(self):
        found = attribute.Attribution(attribute.PACKAGES)
        found.add(
            attribute.Stacks(Path(TESTS) / "fixtures/stack-window.trace.json", found.packages, found.seen)
        )
        kernels = [kernel("K_sum", 0.1), kernel("K_div", 0.1)]
        document = handoff(
            [profile("p1", 0, kernels), profile("s1", 900, kernels, stacks=True)],
            {"s1": found.document(30)},
            floor=0.001,
        )
        made = summary.Summary(document, "latency.itl.mean", 5)
        drawn = made.figure()
        self.assertIn(">_mhc_pre_torch<", drawn)
        self.assertIn("sglang · mhc.py:1923", drawn)
        self.assertIn(">K_sum<", drawn)
        self.assertIn("29% of its device time", drawn)
        self.assertNotIn("not known", drawn)
        self.assertIn("`_mhc_pre_torch`<br><sub>`sglang/kernels/mhc.py:1923`</sub>", "\n".join(made.table()))
        row = entry(document, "_mhc_pre_torch")
        self.assertEqual(row["confirmed_in"], ["p1", "s1"])
        self.assertIn(
            "✅ confirmed, 2 windows", next(line for line in made.table() if "_mhc_pre_torch" in line)
        )

    def test_before_any_hotspot_the_comment_says_so(self):
        empty = summary.Summary({"hotspots": [], "strata": [], "timeline": []}, None, 5)
        self.assertIn("No hotspot yet", empty.text("T", None, None))
        self.assertIsNone(empty.figure())


if __name__ == "__main__":
    unittest.main()
