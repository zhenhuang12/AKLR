"""The model socket of a discovery run: one model, a budget for the whole run, and no header or body in a log."""

import http.client
import json
import os
import socket
import stat
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover import endpoint, sandbox

MODEL = "claude-opus-5-6"
WEIGHTS = {"input_tokens": 1, "cache_creation_input_tokens": 1.25, "cache_read_input_tokens": 0.05}
EVENTS = (
    b'event: message_start\ndata: {"type": "message_start", "message": {"usage": {"input_tokens": 10, '
    b'"cache_creation_input_tokens": 20, "cache_read_input_tokens": 300, "output_tokens": 1}}}\n\n'
    b'event: content_block_delta\ndata: {"type": "content_block_delta", "delta": {"text": "usage"}}\n\n'
    b'event: message_delta\ndata: {"type": "message_delta", "usage": {"output_tokens": 40}}\n\n'
)


class Upstream(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).seen.append((dict(self.headers), body))
        streamed = json.loads(body).get("stream")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if streamed else "application/json")
        self.end_headers()
        if not streamed:
            self.wfile.write(json.dumps({"usage": {"input_tokens": 5, "output_tokens": 2}}).encode())
            return
        for start in range(0, len(EVENTS), 37):  # a line arrives in pieces
            self.wfile.write(EVENTS[start : start + 37])
            self.wfile.flush()

    def log_message(self, *arguments):
        pass


@pytest.fixture
def model():
    Upstream.seen = []
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory(dir="/var/tmp") as directory:  # a socket's path is short
        servers = [upstream]

        def make(requests=10, input_tokens=10**6, output_tokens=10**6, weighted=10**6):
            limits = {"requests": requests, "input_tokens": input_tokens, "output_tokens": output_tokens}
            limits["weighted_input_tokens"] = weighted
            budget = endpoint.Budget(limits, WEIGHTS)
            path = Path(directory) / f"model{len(servers)}.sock"
            url = f"http://127.0.0.1:{upstream.server_port}"
            servers.append(endpoint.start_endpoint(path, url, "api-secret", MODEL, budget))

            def ask(named=MODEL, raw=None, **more):
                connection = http.client.HTTPConnection("sandbox", timeout=20)
                connection.sock = socket.socket(socket.AF_UNIX)
                connection.sock.connect(str(path))
                body = raw or json.dumps({"model": named, **more})
                connection.request("POST", "/v1/messages", body, {"a": "b"})
                response = connection.getresponse()
                return response.status, response.read()

            ask.budget, ask.path = budget, path
            return ask

        yield make
        for server in servers:
            server.shutdown()


def test_the_key_is_added_and_the_tokens_of_a_stream_are_counted(model, capfd):
    ask = model()
    status, body = ask(stream=True)
    assert status == 200 and body == EVENTS
    [(headers, _)] = Upstream.seen
    assert headers["x-api-key"] == headers["Ocp-Apim-Subscription-Key"] == "api-secret"
    assert ask()[0] == 200
    used = {"requests": 2, "input_tokens": 335, "output_tokens": 42}
    # weighed: 10 uncached, 20 written to the cache and 300 read from it, then 5 uncached
    assert ask.budget.report()["used"] == used | {"weighted_input_tokens": 55}
    assert "secret" not in "".join(capfd.readouterr())


def test_another_model_is_not_served(model):
    ask = model()
    status, _ = ask("claude-haiku-5-5")
    assert status == 403 and not Upstream.seen


@pytest.mark.parametrize(
    "limits, name",
    [
        ({"requests": 1}, "requests"),
        ({"input_tokens": 5}, "input_tokens"),
        ({"weighted": 4}, "weighted_input_tokens"),
        ({"output_tokens": 2}, "output_tokens"),
    ],
)
def test_a_spent_budget_refuses_and_nothing_goes_upstream(model, limits, name):
    ask = model(**limits)
    assert ask()[0] == 200
    status, body = ask()
    assert status == 400 and name in json.loads(body)["error"]["message"]
    assert len(Upstream.seen) == 1 and ask.budget.report()["refused"] == 1


FETCH = {"type": "url", "url": "https://example.invalid/?sent=this"}


@pytest.mark.parametrize(
    "more",
    [
        {"tools": [{"type": "web_fetch_20250910", "name": "web_fetch"}]},
        {"tools": [{"name": "Bash"}, {"type": "web_search_20250305", "name": "web_search"}]},
        {"mcp_servers": [{"type": "url", "url": "https://example.invalid", "name": "x"}]},
        {"container": {"skills": []}},
        {"messages": [{"role": "user", "content": [{"type": "image", "source": FETCH}]}]},
        {
            "messages": [
                {"role": "user", "content": [{"type": "tool_result", "content": [{"source": FETCH}]}]}
            ]
        },
        {"messages": [{"role": "user", "content": [{"source": {"content": [{"source": FETCH}]}}]}]},
        {"system": [{"type": "document", "source": FETCH}]},
        {"messages": "not a list"},
    ],
)
def test_the_service_is_not_made_to_reach_out(model, more):
    ask = model()
    status, body = ask(**more)
    assert status == 400 and b"not served" in body and Upstream.seen == []


def test_the_agents_own_tools_and_what_they_hold_are_served(model):
    ask = model()
    content = [{"type": "tool_use", "input": {"source": "a.py", "url": "u"}}]
    content += [{"type": "image", "source": {"type": "base64", "data": ""}}]
    tools = [{"name": "Bash", "input_schema": {}}, {"type": "custom", "name": "Read", "input_schema": {}}]
    status, _ = ask(tools=tools, system="s", messages=[{"role": "user", "content": content}])
    assert status == 200 and len(Upstream.seen) == 1


def test_every_limit_of_a_run_is_in_its_file(tmp_path):
    budget = endpoint.Budget.of(used={"requests": 7, "of_an_older_run": 1})
    said = budget.report()
    assert said["limits"] == {
        "requests": 1200,
        "input_tokens": 90_000_000,
        "output_tokens": 1_000_000,
        "weighted_input_tokens": 12_000_000,
    }
    assert said["used"] == dict.fromkeys(said["limits"], 0) | {"requests": 7}
    assert budget.weights == WEIGHTS


def listening_of_this_process():
    """The TCP ports this process listens on."""
    held = set()
    for link in Path("/proc/self/fd").iterdir():
        try:
            held.add(os.readlink(link))
        except OSError:
            pass
    out = set()
    for table in ("/proc/net/tcp", "/proc/net/tcp6"):
        for row in Path(table).read_text().splitlines()[1:]:
            said = row.split()
            if said[3] == "0A" and f"socket:[{said[9]}]" in held:
                out.add(said[1])
    return out


def test_the_socket_is_the_only_entrance_and_its_owners_alone(model, tmp_path):
    before = listening_of_this_process()
    ask = model()
    assert listening_of_this_process() == before and len(before) == 1  # the stand-in upstream's own
    said = os.stat(ask.path)
    assert stat.S_IMODE(said.st_mode) == 0o600
    assert said.st_uid == (sandbox.NOBODY if os.getuid() == 0 else os.getuid())


def test_what_is_forwarded_is_what_was_checked(model):
    ask = model()
    server_tool = '{"type": "web_search_20250305", "name": "web_search"}'
    twice = f'{{"model": "{MODEL}", "tools": [{server_tool}], "tools": [], "messages": []}}'
    status, _ = ask(raw=twice.encode())
    assert status == 200
    [(_, body)] = Upstream.seen
    assert b"web_search" not in body and json.loads(body)["tools"] == []


def test_what_is_used_is_on_disk_after_every_change(tmp_path):
    limits = {"requests": 4, "input_tokens": 1000, "output_tokens": 1000, "weighted_input_tokens": 1000}
    budget = endpoint.Budget(limits, WEIGHTS, {"requests": 2})
    ledger = tmp_path / "use.jsonl"
    assert endpoint.spent_by(ledger) == {}
    budget.keep(ledger)
    assert endpoint.spent_by(ledger)["requests"] == 2
    assert budget.take() is None
    assert endpoint.spent_by(ledger)["requests"] == 3
    budget.add({"input_tokens": 10, "cache_read_input_tokens": 100, "output_tokens": 4})
    used = {"requests": 3, "input_tokens": 110, "output_tokens": 4, "weighted_input_tokens": 15.0}
    assert endpoint.spent_by(ledger) == used
    assert budget.take() is None and budget.take() == "requests"  # a refused request spends nothing
    assert len(ledger.read_text().splitlines()) == 4
    with open(ledger, "a") as cut:
        cut.write('{"requests": 9')  # a process ended while writing
    assert endpoint.spent_by(ledger) == used | {"requests": 4}
