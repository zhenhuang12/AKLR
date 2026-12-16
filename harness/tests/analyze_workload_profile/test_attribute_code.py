#!/usr/bin/env python3
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path

TESTS = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.dirname(os.path.dirname(TESTS))
SCRIPTS = os.path.join(HARNESS, "skills/analyze-workload-profile/scripts")
sys.path.insert(0, SCRIPTS)
_spec = importlib.util.spec_from_loader(
    "attribute_code", SourceFileLoader("attribute_code", os.path.join(SCRIPTS, "attribute_code.py"))
)
attribute = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(attribute)

FIXTURE = Path(TESTS) / "fixtures/stack-window.trace.json"


def attributed(path, packages=attribute.PACKAGES):
    found = attribute.Attribution(packages)
    found.add(attribute.Stacks(path, found.packages, found.seen))
    return found.document(30)


def stratum(document, name):
    return next(row for row in document["strata"] if row["stratum"] == name)


def function(row, name):
    return next(entry for entry in row["functions"] if entry["function"] == name)


class AttributeCode(unittest.TestCase):
    def test_a_direct_launch_belongs_to_the_innermost_engine_frame_open_when_it_was_made(self):
        extend = stratum(attributed(FIXTURE), "step[EXTEND]")
        pre, mlp = function(extend, "_mhc_pre_torch"), function(extend, "mlp")
        self.assertEqual(
            (pre["package"], pre["file"], pre["line"]), ("sglang", "sglang/kernels/mhc.py", 1923)
        )
        self.assertEqual(pre["path"], "/w/sglang/python/sglang/kernels/mhc.py")
        self.assertEqual([frame["function"] for frame in pre["frames"]], ["run_batch", "forward"])
        self.assertEqual((pre["calls"], pre["gpu_ms"]), (1, 0.7))
        self.assertEqual(mlp["gpu_ms"], 0.2)
        self.assertEqual(
            {kernel["symbol"]: kernel["calls"] for kernel in pre["kernels"]},
            {"K_sum": 2, "K_div": 2, "K_add": 2, "K_sig": 1},
        )
        self.assertEqual(extend["steps"], 1)

    def test_an_op_is_the_one_the_function_called_with_its_shapes_and_the_kernels_under_it(self):
        extend = stratum(attributed(FIXTURE), "step[EXTEND]")
        ops = {op["op"]: op for op in function(extend, "mlp")["ops"]}
        self.assertEqual(set(ops), {"aten::linear", "aten::silu"})
        self.assertEqual(ops["aten::linear"]["input_dims"], [[8, 256], [256, 256], [256]])
        self.assertEqual((ops["aten::linear"]["calls"], ops["aten::linear"]["gpu_ms"]), (1, 0.1))
        summed = next(op for op in function(extend, "_mhc_pre_torch")["ops"] if op["op"] == "aten::sum")
        self.assertEqual((summed["calls"], summed["input_types"]), (2, ["float"] * 4))

    def test_a_replayed_kernel_goes_to_the_function_that_launched_it_eagerly_not_to_the_replay(self):
        verify = stratum(attributed(FIXTURE), "step[VERIFY]")
        pre, mlp, replay = (function(verify, name) for name in ("_mhc_pre_torch", "mlp", "replay"))
        self.assertEqual((pre["gpu_ms"], mlp["gpu_ms"], replay["gpu_ms"]), (2.8, 0.8, 0.0))
        self.assertEqual(replay["calls"], 2)
        self.assertEqual(verify["replay_unplaced_ms"], 0.0)
        self.assertEqual(
            round(verify["replay_by_order_ms"] + verify["replay_by_name_ms"], 3), verify["gpu_ms"]
        )
        self.assertTrue(all("cases_from" in op for op in pre["ops"]))
        self.assertEqual([frame["function"] for frame in pre["frames"]], ["run_batch", "forward"])

    def test_host_time_with_the_device_idle_is_the_functions_and_a_stratums_shares_add_up(self):
        document = attributed(FIXTURE)
        outside = stratum(document, "(no span)")
        self.assertEqual(function(outside, "get_next_batch")["idle_ms"], 5.0)
        self.assertEqual(outside["no_engine_frame"]["kernels"][0]["symbol"], "K_other")
        for row in document["strata"]:
            parts = [entry["share"] for entry in row["functions"]] + [
                (row["no_engine_frame"] or {"share": 0})["share"]
            ]
            self.assertAlmostEqual(sum(parts), 1.0, places=2)

    def test_a_trace_without_stacks_says_so_and_drops_no_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = json.loads(FIXTURE.read_text())
            trace["traceEvents"] = [
                event for event in trace["traceEvents"] if event["cat"] != "python_function"
            ]
            plain = Path(tmp) / "plain.trace.json"
            plain.write_text(json.dumps(trace))
            document = attributed(plain)
        self.assertFalse(document["stacks"])
        self.assertIn("with_stack=true", document["retake"])
        verify = stratum(document, "step[VERIFY]")
        self.assertEqual(verify["functions"], [])
        self.assertEqual(verify["no_engine_frame"]["gpu_ms"], 3.6)

    def test_another_package_is_engine_code_only_when_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            moved = Path(tmp) / "moved.trace.json"
            moved.write_text(FIXTURE.read_text().replace("/sglang/python/sglang/", "/lib/enginex/"))
            self.assertFalse(stratum(attributed(moved), "step[EXTEND]")["functions"])
            named = function(
                stratum(attributed(moved, (*attribute.PACKAGES, "enginex")), "step[EXTEND]"), "mlp"
            )
        self.assertEqual((named["package"], named["file"]), ("enginex", "enginex/srt/models/m.py"))


if __name__ == "__main__":
    unittest.main()
