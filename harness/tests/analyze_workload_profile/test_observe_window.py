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
from unittest import mock

TESTS = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.dirname(os.path.dirname(TESTS))
_PATH = os.path.join(HARNESS, "skills/analyze-workload-profile/scripts", "observe_window.py")
_spec = importlib.util.spec_from_loader("observe_window", SourceFileLoader("observe_window", _PATH))
observe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(observe)


class Window:
    posted = []

    def __init__(self, url, *_):
        self.url, self.began, self.raw = url, 1796083200.0, ["first", "last"]

    def post(self, route, body=None):
        Window.posted.append(route)
        return "ok"

    def run(self, seconds):
        pass

    def summary(self, suffix):
        return {
            "wall_s": 10.0,
            "histograms": {},
            "gpus": {},
            "series": {"processes": {}},
            "threads": [],
            "counters_per_s": {},
            "gauges": {},
        }


class ObserveWindow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        Window.posted = []

    def up(self, **document):
        path = os.path.join(self.tmp, "up.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(document, fh)
        return path

    def main(self, *argv):
        out, said = os.path.join(self.tmp, "window"), io.StringIO()
        with (
            mock.patch.object(observe, "Window", Window),
            contextlib.redirect_stdout(io.StringIO()),
            mock.patch.object(sys, "argv", ["observe_window.py", "--seconds", "10", "--output", out, *argv]),
            contextlib.redirect_stderr(said),
        ):
            try:
                observe.main()
            except SystemExit as stopped:
                return stopped.code, said.getvalue()
        with open(os.path.join(out, "window.json"), encoding="utf-8") as fh:
            return 0, json.load(fh)

    def test_a_window_keeps_when_it_was_taken_and_why(self):
        code, window = self.main("--url", "http://node:8000", "--reason", "decode at 16 running requests")
        self.assertEqual(
            (code, window["reason"], window["started_at"], window["profiled"]),
            (0, "decode at 16 running requests", "2026-12-01T00:00:00Z", False),
        )

    def test_a_window_without_a_reason_is_not_taken(self):
        code, said = self.main("--url", "http://node:8000")
        self.assertEqual((code, "--reason" in said), (2, True))
        code, said = self.main("--url", "http://node:8000", "--reason", " ")
        self.assertEqual((code, "--reason is empty" in said), (2, True))

    def test_the_run_file_gives_the_server_and_a_diagnostic_run_is_profiled(self):
        code, window = self.main(
            "--up",
            self.up(role="diagnostic", url="http://node:8000"),
            "--profile",
            "--reason",
            "the prefill stratum the first window missed",
        )
        self.assertEqual(
            (code, window["url"], window["profiled"], Window.posted),
            (0, "http://node:8000", True, ["/start_profile", "/stop_profile"]),
        )

    def test_the_baseline_run_is_never_profiled_and_is_still_observed(self):
        up = self.up(role="baseline", url="http://node:8000")
        code, said = self.main("--up", up, "--profile", "--reason", "the same load, profiled")
        self.assertEqual((code, "a profiler is never attached to it" in said, Window.posted), (2, True, []))
        code, window = self.main("--up", up, "--reason", "the unprofiled server at the same load")
        self.assertEqual((code, window["profiled"], Window.posted), (0, False, []))

    def test_a_run_that_does_not_serve_yet_has_no_window(self):
        code, said = self.main("--up", self.up(role="diagnostic", name="r1"), "--reason", "the first window")
        self.assertEqual((code, "not serving yet" in said), (2, True))

    def test_an_acceptance_or_unknown_role_is_never_profiled(self):
        for role in ("acceptance", "measured"):
            code, said = self.main(
                "--up",
                self.up(role=role, url="http://node:8000"),
                "--profile",
                "--reason",
                "the same load, profiled",
            )
            self.assertEqual(
                (code, "a profiler is never attached to it" in said, Window.posted), (2, True, [])
            )

    def test_a_file_without_a_role_is_a_plain_url(self):
        code, window = self.main("--up", self.up(url="http://node:8000"), "--profile", "--reason", "decode")
        self.assertEqual((code, window["url"], window["profiled"]), (0, "http://node:8000", True))

    def test_the_profile_dir_of_the_run_is_where_the_server_writes(self):
        up = self.up(
            role="diagnostic",
            url="http://node:8000",
            framework="sglang",
            logs="/runs/r1/logs",
            profile_dir="/runs/r1/profiles",
        )
        code, window = self.main("--up", up, "--profile", "--reason", "decode at 16 running requests")
        self.assertEqual((code, window["profile"]["request"]["output_dir"]), (0, "/runs/r1/profiles"))
        shutil.rmtree(os.path.join(self.tmp, "window"))
        code, window = self.main(
            "--up",
            up,
            "--profile",
            "--profile-arg",
            "output_dir=/elsewhere",
            "--reason",
            "decode at 16 running requests, again",
        )
        self.assertEqual((code, window["profile"]["request"]["output_dir"]), (0, "/elsewhere"))

    def test_the_run_file_is_only_read_and_nothing_is_run(self):
        up = self.up(role="diagnostic", url="http://node:8000", remote=True, lease=42)
        with mock.patch.object(observe.subprocess, "run", side_effect=AssertionError("ran a command")):
            code, window = self.main("--up", up, "--profile", "--reason", "local")
        self.assertEqual(
            (code, window["url"], Window.posted), (0, "http://node:8000", ["/start_profile", "/stop_profile"])
        )

    def test_describe_server_takes_the_server_from_the_run_file(self):
        path = os.path.join(HARNESS, "skills/analyze-workload-profile/scripts", "describe_server.py")
        spec = importlib.util.spec_from_loader("describe_server", SourceFileLoader("describe_server", path))
        describe_server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(describe_server)
        seen = []

        class Server:
            root, found_by, tree, rows, container, prefix = 7, "port", [7], [], None, []

            def __init__(self, url, *_):
                seen.append(url)

            def manifest(self, routes, env):
                return {
                    "url": seen[0],
                    "taken_at_unix": 1.0,
                    "gpus": [],
                    "model": None,
                    "compiled": None,
                    "missing": [],
                    "server": {"processes": []},
                    "stack": {},
                    "host": {
                        "cpu": {"model": "cpu", "sockets": 1, "cores": 1, "threads": 1},
                        "numa": [],
                        "memory": {"total_gib": 1},
                        "kernel": "k",
                        "os": "os",
                    },
                }

        up = self.up(role="baseline", url="http://node:8000", remote=True, lease=109)
        out = os.path.join(self.tmp, "manifest.json")
        with (
            mock.patch.object(describe_server, "Server", Server),
            mock.patch.object(describe_server.subprocess, "run", side_effect=AssertionError("ran a command")),
            mock.patch.object(sys, "argv", ["describe_server.py", "--up", up, "--output", out]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            describe_server.main()
        with open(out, encoding="utf-8") as fh:
            self.assertEqual((seen, json.load(fh)["url"]), (["http://node:8000"], "http://node:8000"))
        missing = self.up(role="diagnostic")
        with (
            mock.patch.object(sys, "argv", ["describe_server.py", "--up", missing, "--output", out]),
            contextlib.redirect_stderr(io.StringIO()) as said,
            self.assertRaises(SystemExit),
        ):
            describe_server.main()
        self.assertIn("not serving yet", said.getvalue())


if __name__ == "__main__":
    unittest.main()
