#!/usr/bin/env python3
import importlib.util
import json
import os
import tempfile
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path

TESTS = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.dirname(os.path.dirname(TESTS))
_PATH = os.path.join(HARNESS, "skills/analyze-workload-profile/scripts", "render_report.py")
_spec = importlib.util.spec_from_loader("render_report", SourceFileLoader("render_report", _PATH))
render = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(render)


class RenderReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_a_run_record_counting_its_traces_is_not_read_as_a_reduction(self):
        (self.root / "run.json").write_text(
            json.dumps({"launch": {}, "validate": {}, "traces": 8, "started": 1.0})
        )
        report = render.Report([self.root])
        self.assertEqual(report.docs["reduction"], [])
        self.assertEqual(report.windows, [])

    def test_a_capture_whose_stretch_was_not_measured_renders(self):
        rows = [
            {
                "check": "anchor",
                "subject": "step[VERIFY]",
                "phase": "step[VERIFY]",
                "value": "upper bound",
                "verdict": "info",
                "profiled_ms": 122.3,
                "capture": ["a3.trace.json.gz"],
                "capture_steps": 30,
                "capture_stretch": None,
            },
            {
                "check": "anchor",
                "subject": "capture a3.trace.json.gz",
                "value": "not measured",
                "verdict": "warn",
                "capture": "a3.trace.json.gz",
                "capture_stretch": None,
            },
            {
                "check": "anchor",
                "subject": "capture a4.trace.json.gz",
                "value": "measured",
                "verdict": "ok",
                "capture": "a4.trace.json.gz",
                "capture_stretch": 1.07,
            },
        ]
        (self.root / "checks.json").write_text(json.dumps(rows))
        page = render.Report([self.root]).checks()
        self.assertIn("step x1.07 of unprofiled", page)
        self.assertNotIn("a3.trace.json.gz: the capture read", page)

    def test_a_stall_merged_with_a_row_of_the_same_call_that_has_none_renders(self):
        stalled = {
            "host": "sglang.prefill",
            "stall": {"stretches": 1, "longest_ms": 505.1, "longer_than_ms": 90.0},
        }
        report = render.Report([self.root])
        report.causes = [
            {
                "class": "host-bound",
                "place": "sglang.prefill",
                "profiled_ms": 752.3,
                "top": {"location": stalled},
                "rows": [
                    ({"label": "p1"}, {"location": stalled}),
                    ({"label": "p1"}, {"location": {"host": "sglang.prefill"}}),
                ],
            }
        ]
        page = str(report.stalls())
        self.assertIn("505 ms", page)

    def test_the_hotspots_handed_on_are_a_section_with_the_code_behind_them(self):
        function = {
            "id": "code-1",
            "rank": 1,
            "kind": "code",
            "title": "_mhc_pre_torch (sglang/kernels/mhc.py)",
            "where": {
                "package": "sglang",
                "file": "sglang/kernels/mhc.py",
                "line": 1923,
                "function": "_mhc_pre_torch",
                "frames": [{"function": "forward"}],
            },
            "stratum": "step[VERIFY]",
            "feeds": ["latency.itl.*"],
            "windows": ["s1"],
            "status": "confirmed",
            "share_of_step": {"min": 0.3, "median": 0.34, "max": 0.4, "of": "unprofiled step"},
            "ms_per_step": {"median": 30.6},
            "verdict": "work",
            "gaps": ["placed by order"],
            "kernels": [{"kernel": "K_sum", "symbol": "K_sum", "calls": 14, "gpu_ms": 2.8}],
            "ops": [
                {
                    "op": "aten::sum",
                    "input_dims": [[8, 4, 4]],
                    "input_types": ["float"],
                    "calls": 2,
                    "gpu_ms": 0.2,
                }
            ],
        }
        kernel = {
            **function,
            "id": "kernel-1",
            "rank": 2,
            "kind": "kernel",
            "title": "aten::add (kernel)",
            "where": {
                "package": "torch",
                "file": None,
                "line": None,
                "function": None,
                "frames": [],
                "symbol": "void at::native::k<4>(int)",
            },
            "status": "seen once",
            "ms_per_step": None,
        }
        (self.root / "hotspot.json").write_text(
            json.dumps(
                {
                    "classes": [],
                    "capture_next": [],
                    "hotspots": [function, kernel],
                    "stacks": {
                        "windows": [],
                        "strata_without": ["step[EXTEND]"],
                        "command": "observe_window.py --profile",
                        "note": "no window with stacks holds these strata",
                    },
                }
            )
        )
        report = render.Report([self.root])
        page = report.code()
        self.assertIn("<code>sglang/kernels/mhc.py:1923</code>", page)
        self.assertIn("under forward", page)
        self.assertIn("34.0% (30.0% to 40.0%)", page)
        self.assertIn("[[8, 4, 4]]", page)
        self.assertIn("void at::native::k&lt;4&gt;(int)", page)
        self.assertIn("no window with stacks holds these strata", page)
        self.assertEqual(report.absent[0][1], "observe_window.py --profile, then analyze_capture.py again")
        self.assertIn("Code and hotspots handed on", report.page(None))

    def test_a_hotspot_document_without_the_list_has_no_such_section(self):
        (self.root / "hotspots.json").write_text(json.dumps({"classes": [], "capture_next": []}))
        self.assertEqual(render.Report([self.root]).code(), "")


if __name__ == "__main__":
    unittest.main()
