#!/usr/bin/env python3
import importlib.util
import json
import os
import shutil
import tempfile
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path

TESTS = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.dirname(os.path.dirname(TESTS))
_PATH = os.path.join(HARNESS, "skills/analyze-workload-profile/scripts", "verify_hotspot.py")
_spec = importlib.util.spec_from_loader("verify_hotspot", SourceFileLoader("verify_hotspot", _PATH))
verify = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(verify)

PREFILL = "sglang:per_stage_req_latency_seconds{stage=chunked_prefill,tp_rank=0}"
TOKEN = "sglang:inter_token_latency_seconds"
ACCEPT = "sglang:spec_accept_length"


def window(histograms, accept=None):
    return {
        "url": "http://node:8000",
        "histograms": histograms,
        "gauges": {ACCEPT: {"min": accept, "mean": accept, "max": accept}} if accept else {},
    }


def prefill(count, mean):
    return {PREFILL: {"count": count, "mean": mean}}


def tokens(count, mean, p50=None):
    return {TOKEN: {"count": count, "mean": mean, **({"p50": p50} if p50 else {})}}


class Anchor(unittest.TestCase):
    def rows(self, phases, profiled, *unprofiled):
        directory = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, directory)
        paths = []
        for number, document in enumerate(
            [{"traces": [{"trace": "t", "wall_ms": 10000.0, "phases": phases}]}, profiled, *unprofiled]
        ):
            paths.append(Path(directory) / f"{number}" / "window.json")
            paths[-1].parent.mkdir()
            paths[-1].write_text(json.dumps(document))
        evidence = verify.Evidence(paths[:1], paths[2:], paths[1:2], [])
        return {row[1]: row for row in evidence.anchor()}

    def slow(self, *unprofiled, took=1.15):
        phases = [{"phase": "step[EXTEND]", "steps": 9, "period_ms": 1151.0, "gpu_ms": 9 * 1120.0}]
        return self.rows(phases, window(prefill(8, took)), *unprofiled)["step[EXTEND]"]

    def test_a_slow_step_is_read_from_a_few_observations_of_the_unprofiled_window(self):
        row = self.slow(window(prefill(6, 1.13)), window(prefill(40, 2.0)))
        self.assertEqual(row[3], "info")
        self.assertIn(
            "Unprofiled it reads 1130.000 ms over 6 observation(s) in the window beside this one", row[2]
        )
        self.assertIn(
            "unprofiled it takes 1130.000 ms, that reading: the profiler stretched the step x1.02", row[2]
        )
        self.assertEqual(
            {
                key: row[4][key]
                for key in (
                    "histogram",
                    "period_ms",
                    "profiled_ms",
                    "unprofiled_ms",
                    "stretch",
                    "unprofiled_observations",
                    "matched_by",
                )
            },
            {
                "histogram": PREFILL,
                "period_ms": 1151.0,
                "profiled_ms": 1150.0,
                "unprofiled_ms": 1130.0,
                "stretch": 1.018,
                "unprofiled_observations": 6,
                "matched_by": "count",
            },
        )
        self.assertEqual(row[4]["kernel_ms_per_step"], 1120.0)

    def test_the_reading_is_held_between_the_steps_kernels_and_its_time_under_the_profiler(self):
        shorter = self.slow(window(prefill(14, 1.06)))
        self.assertIn(
            "unprofiled it takes 1120.000 ms, its kernels' time, the windows without the profiler holding "
            "shorter steps: the profiler stretched the step x1.03 at most",
            shorter[2],
        )
        self.assertEqual((shorter[4]["unprofiled_ms"], shorter[4]["unmatched_ms"]), (1120.0, 1060.0))
        longer = self.slow(window(prefill(10, 1.2)))
        self.assertIn(
            "what it took under the profiler, the windows without it holding longer steps: the profiler "
            "is not seen to stretch the step",
            longer[2],
        )
        self.assertEqual((longer[4]["unprofiled_ms"], longer[4]["stretch"]), (1150.0, 1.0))

    def test_windows_are_pooled_when_the_one_beside_holds_too_few_and_none_is_read_under_five(self):
        pooled = self.slow(window(prefill(2, 1.14)), window(prefill(4, 1.14)))
        self.assertIn("over 6 observation(s) in 2 unprofiled window(s)", pooled[2])
        self.assertEqual(pooled[4]["unprofiled_ms"], 1140.0)
        few = self.slow(window(prefill(2, 1.14)), window({}))
        self.assertIn(
            "The unprofiled windows hold 2 observation(s) of it, under the 5 a reading takes", few[2]
        )
        self.assertEqual((few[4]["kernel_ms_per_step"], "unprofiled_ms" in few[4]), (1120.0, False))

    def test_a_token_histogram_times_a_speculative_step_by_its_median_times_the_tokens_accepted(self):
        phases = [{"phase": "step[VERIFY]", "steps": 77, "period_ms": 106.8, "gpu_ms": 77 * 60.0}]
        row = self.rows(
            phases, window(tokens(3058, 0.0372, 0.0293), 3.6), window(tokens(10230, 0.0304, 0.024), 3.625)
        )["step[VERIFY]"]
        self.assertEqual(row[3], "info")
        self.assertIn(
            f"{TOKEN} reads 105.480 ms in the same window (3058 samples; a step accepts 3.60 tokens "
            "(spec_accept_length), so the median token's 29.300 ms is taken that many times)",
            row[2],
        )
        self.assertIn(
            "unprofiled it reads 87.000 ms (10230 samples at 3.62 tokens a step, not load-matched", row[2]
        )
        self.assertEqual(
            {
                key: row[4][key]
                for key in ("profiled_ms", "unprofiled_ms", "stretch", "load", "tokens_per_step")
            },
            {
                "profiled_ms": 105.48,
                "unprofiled_ms": 87.0,
                "stretch": 1.212,
                "load": None,
                "tokens_per_step": [3.6, 3.625],
            },
        )

    def test_without_an_accept_length_a_token_histogram_is_read_as_before(self):
        phases = [{"phase": "step[DECODE]", "steps": 300, "period_ms": 30.0, "gpu_ms": 300 * 20.0}]
        row = self.rows(phases, window(tokens(3000, 0.031, 0.02)), window(tokens(9000, 0.029, 0.02)))[
            "step[DECODE]"
        ]
        self.assertIn(
            f"{TOKEN} reads 31.000 ms in the same window (3000 samples), so it times this step", row[2]
        )
        self.assertEqual((row[4]["unprofiled_ms"], "tokens_per_step" in row[4]), (29.0, False))
        apart = [{"phase": "step[VERIFY]", "steps": 77, "period_ms": 106.8, "gpu_ms": 77 * 60.0}]
        row = self.rows(apart, window(tokens(3058, 0.0372, 0.0293)), window(tokens(10230, 0.0304, 0.024)))
        self.assertEqual(row["step[VERIFY]"][3], "not run")
        self.assertIn(
            "no timing histogram of the profiled window is within 35% of that", row["step[VERIFY]"][2]
        )


if __name__ == "__main__":
    unittest.main()
