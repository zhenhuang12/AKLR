import http.server
import json
import sys
import threading
import types
import urllib.request
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from common.scenario import Outcome, Result
from kernel import kernel_worker, simulation
from kernel.kernel_scenario import KernelTarget
from kernel.model_proxy import start_model_proxy


def run_worker(monkeypatch, tmp_path, targets):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROUP_TARGETS", json.dumps(targets))
    for name in ("ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        monkeypatch.delenv(name, raising=False)
    code = kernel_worker.main()
    return code, {path.stem: json.loads(path.read_text()) for path in Path("results").glob("*.json")}


def test_targets_get_disjoint_devices_and_one_failure_leaves_the_others(monkeypatch, tmp_path):
    def simulate(target, devices):
        if target.simulate == "failure":
            raise RuntimeError("the GPU is gone")
        return Result(target=target, outcome=Outcome.SUCCESS, goal_met=True, details={"devices": devices})

    monkeypatch.setattr(kernel_worker, "simulate", simulate)
    targets = [
        {"id": "a", "ranks": 2, "simulate": "success"},
        {"id": "b", "simulate": "failure"},
        {"id": "c", "ranks": 4, "simulate": "success"},
    ]
    code, results = run_worker(monkeypatch, tmp_path, targets)
    assert code == 1
    assert {name: result["details"]["devices"] for name, result in results.items()} == {
        "a": [0, 1],
        "b": [2],
        "c": [3, 4, 5, 6],
    }
    assert results["b"]["outcome"] == "failure" and results["b"]["details"]["reason"] == "the GPU is gone"


def test_a_kernel_campaign_gets_the_proxy_and_the_key_leaves_the_environment(monkeypatch, tmp_path):
    seen = {}

    class Campaign:
        def __init__(self, target, devices, model_url):
            seen.update(url=model_url, key=kernel_worker.os.environ.get("MODEL_API_KEY"))
            self.target = target

        def run(self):
            return Result(target=self.target, outcome=Outcome.STOPPED)

    monkeypatch.setattr(kernel_worker, "KernelCampaign", Campaign)
    monkeypatch.setenv("MODEL_API_KEY", "secret")
    monkeypatch.setenv("MODEL_BASE_URL", "https://example.com/Anthropic")
    code, results = run_worker(monkeypatch, tmp_path, [{"id": "a", "schema": "gemm"}])
    assert code == 0 and results["a"]["outcome"] == "stopped"
    assert seen["url"].startswith("http://127.0.0.1:") and seen["key"] is None


def test_an_interrupted_campaign_is_no_failed_job(monkeypatch, tmp_path):
    class Campaign:
        def __init__(self, target, devices, model_url):
            self.target = target

        def run(self):
            return Result(target=self.target, outcome=Outcome.INTERRUPTED)

    monkeypatch.setattr(kernel_worker, "KernelCampaign", Campaign)
    monkeypatch.setenv("MODEL_API_KEY", "secret")
    monkeypatch.setenv("MODEL_BASE_URL", "https://example.com/Anthropic")
    code, results = run_worker(monkeypatch, tmp_path, [{"id": "a", "schema": "gemm"}])
    assert code == 0 and results["a"]["outcome"] == "interrupted"


def test_a_measurement_needs_no_model(monkeypatch, tmp_path):
    measured = []

    def measure(target, devices):
        measured.append((target.measure, devices))
        return Result(target=target, outcome=Outcome.SUCCESS, goal_met=True)

    monkeypatch.setattr(kernel_worker, "measure_kernels", measure)
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    # A runner with one GPU.
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GROUP_TARGETS", json.dumps([{"id": "a", "measure": ["aklr/plugins/a.json"]}]))
    assert kernel_worker.main() == 0
    assert measured == [(["aklr/plugins/a.json"], [0])]


@pytest.mark.parametrize(
    "name, value",
    [("ROCR_VISIBLE_DEVICES", "0"), ("CUDA_VISIBLE_DEVICES", "0"), ("GPU_DEVICE_ORDINAL", "0")],
)
def test_a_device_selection_that_conflicts_is_refused(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        kernel_worker.check_device_variables([KernelTarget(id="a", simulate="success", ranks=2)])


@pytest.mark.parametrize(
    "ending, attempt, status",
    [
        ("success", 1, "success"),
        ("unmet", 1, "unmet"),
        ("failure", 2, "failure"),
        ("stopped", 1, "stopped"),
        ("interrupted", 1, "interrupted"),
        ("interrupted", 2, "success"),
    ],
)
def test_a_simulated_target_ends_as_it_asks(monkeypatch, ending, attempt, status):
    monkeypatch.setattr(simulation, "subprocess", types.SimpleNamespace(run=lambda *_, **__: None))
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", str(attempt))
    assert simulation.simulate(KernelTarget(id="a", simulate=ending), [0]).status == status


BODY = b'{"model": "opus"}'


def test_the_proxy_replaces_the_callers_key_and_passes_the_answer_through():
    received = {}

    class Upstream(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.update(path=self.path, body=body, headers=dict(self.headers))
            self.send_response(429)
            self.send_header("retry-after", "7")
            self.end_headers()
            self.wfile.write(b"data: one\n\n")

        def log_message(self, *arguments):
            pass

    upstream = http.server.HTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    url = start_model_proxy(f"http://127.0.0.1:{upstream.server_port}/Anthropic", "secret", "opus")
    request = urllib.request.Request(
        f"{url}/v1/messages?beta=true", BODY, {"X-Api-Key": "none", "anthropic-version": "1"}
    )
    with pytest.raises(urllib.error.HTTPError) as answer:
        urllib.request.urlopen(request)
    assert (answer.value.code, answer.value.headers["retry-after"]) == (429, "7")
    assert answer.value.read() == b"data: one\n\n"
    headers = {name.lower(): value for name, value in received["headers"].items()}
    assert received["path"] == "/Anthropic/v1/messages?beta=true" and received["body"] == BODY
    assert headers["x-api-key"] == headers["ocp-apim-subscription-key"] == "secret"
    assert headers["anthropic-version"] == "1"
    received.clear()
    for path, body in (("/v1/files", BODY), ("/v1/messages", b'{"model": "other"}'), ("/v1/messages", b"[")):
        with pytest.raises(urllib.error.HTTPError, match="403"):
            urllib.request.urlopen(f"{url}{path}", body)
    assert not received
    upstream.shutdown()
