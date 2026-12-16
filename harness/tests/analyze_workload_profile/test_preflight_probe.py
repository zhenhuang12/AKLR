import http.server
import importlib.util
import json
import tempfile
import threading
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "skills/analyze-workload-profile/scripts"
spec = importlib.util.spec_from_file_location("preflight", SCRIPTS / "preflight.py")
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)


class Server(http.server.BaseHTTPRequestHandler):
    asked = []

    def answer(self):
        Server.asked.append((self.command, self.path))
        known = self.path in ("/start_profile", "/metrics")
        allowed = self.command in ("GET", "POST", "HEAD")
        self.send_response(200 if known and allowed else 405 if known else 404)
        self.end_headers()

    do_GET = do_POST = do_HEAD = do_OPTIONS = answer

    def log_message(self, *args):
        pass


class ProbeTest(unittest.TestCase):
    def setUp(self):
        Server.asked.clear()
        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), Server)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.shutdown)
        self.addCleanup(self.httpd.server_close)

    def running(self, url):
        manifest = {
            "url": url,
            "server": {
                "processes": [
                    {"argv": ["python3", "-m", "sglang.launch_server"], "gpu_vram_mib": {}, "nspid": None}
                ]
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(manifest))
            return preflight.Launch.running(path)

    def test_asking_about_the_profiler_route_starts_nothing(self):
        launch = self.running(f"http://127.0.0.1:{self.httpd.server_port}")
        self.assertEqual(Server.asked, [("GET", "/metrics"), ("OPTIONS", "/start_profile")])
        route = next(row for row in launch.rows() if row["need"].startswith("the profiler route"))
        self.assertEqual(route["state"], "ok")


if __name__ == "__main__":
    unittest.main()
