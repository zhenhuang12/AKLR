"""The model of a discovery run, served on a unix socket only: this adds the keys, serves the one model, counts
requests and tokens and refuses more once the run's budget is spent. What is forwarded is what was checked, written
again from what was read.

The agents' sandboxes have no network: this socket is their only way out, and it has no second entrance: no port of
the machine's loopback is opened. Its owner alone may connect. Nothing here logs a header or a body. Where the
runner's starter serves it, the key stays in that process: the job asks the socket what is spent.
"""

import http.client
import json
import os
import socket
import socketserver
import threading
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlsplit

from discover import sandbox
from kernel.model_proxy import NOT_FORWARDED, SERVED_PATHS

TIMEOUT_SECONDS = 1800
# What one whole run may spend and how its input is weighed into a cost: every limit of a run is here.
LIMITS = Path(__file__).with_name("budget.json")
NOT_RELAYED = {"connection", "transfer-encoding", "content-length", "host", "accept-encoding"}


class Budget:
    """What one run may spend. Tokens are known after a response, so requests under way may pass a limit.

    ``limits`` names the requests, the output tokens, the input tokens as sent (cached ones included) and the input
    weighed by ``weights``, a cache read costing a fraction of what an uncached token does. Whichever is reached
    first stops the run. ``used``: what the run that this one resumes had spent, which counts here too.
    """

    def __init__(self, limits, weights, used=None):
        self.limits, self.weights = dict(limits), dict(weights)
        self.used = dict.fromkeys(self.limits, 0) | {
            k: v for k, v in (used or {}).items() if k in self.limits
        }
        self.refused = []  # the limit each refused request had reached
        self.ledger = None
        self._lock = threading.Lock()

    @classmethod
    def of(cls, path=LIMITS, used=None):
        said = json.loads(Path(path).read_text())
        weights = said.pop("weights")
        return cls(said, weights, used)

    def keep(self, ledger):
        """From now on, append what has been used to ``ledger`` after every change: it is then known of a run that was
        killed, too."""
        with self._lock:
            self.ledger = Path(ledger)
            self._note()

    def _note(self):
        """One line of the ledger; the lock is held."""
        if self.ledger is None:
            return
        with open(self.ledger, "a") as out:
            out.write(json.dumps(self.used) + "\n")
            out.flush()
            os.fsync(out.fileno())

    def take(self):
        """Count one request. The name of a limit already reached, else None."""
        with self._lock:
            for name, limit in self.limits.items():
                if self.used[name] >= limit:
                    self.refused.append(name)
                    return name
            self.used["requests"] += 1
            self._note()
        return None

    def add(self, usage):
        with self._lock:
            self.used["input_tokens"] += sum(usage.get(field) or 0 for field in self.weights)
            self.used["weighted_input_tokens"] += weighed(usage, self.weights)
            self.used["output_tokens"] += usage.get("output_tokens") or 0
            self._note()

    def report(self):
        with self._lock:
            used = {name: round(value) for name, value in self.used.items()}
            return {"limits": dict(self.limits), "used": used, "refused": len(self.refused)}


def weighed(usage, weights):
    """The input of one response as a cost, in uncached tokens."""
    return sum((usage.get(field) or 0) * weight for field, weight in weights.items())


def spent_by(ledger):
    """The last whole line of a ledger, or nothing: the line a process was writing when it ended is passed over."""
    try:
        lines = Path(ledger).read_text().split("\n")
    except FileNotFoundError:
        return {}
    for line in reversed(lines):
        try:
            said = json.loads(line)
        except ValueError:
            continue
        if isinstance(said, dict):
            return said
    return {}


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=60)
        self.path = str(path)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


class RemoteBudget:
    """The budget of an endpoint another process serves: asked for, not kept here."""

    def __init__(self, socket_path):
        self.path = str(socket_path)

    def report(self):
        connection = _UnixConnection(self.path)
        try:
            connection.request("GET", "/budget")
            return json.loads(connection.getresponse().read())
        finally:
            connection.close()


def credentials(environ):
    """``(upstream url, key, subscription key or None)`` from the variables of whoever serves the model."""
    lines = environ.get("ANTHROPIC_CUSTOM_HEADERS", "").splitlines()
    headers = {n.strip().lower(): v.strip() for n, _, v in (x.partition(":") for x in lines if ":" in x)}
    url = environ.get("MODEL_BASE_URL") or environ.get("ANTHROPIC_BASE_URL")
    key = environ.get("MODEL_API_KEY") or environ.get("ANTHROPIC_API_KEY")
    return url, key, environ.get("MODEL_SUBSCRIPTION_KEY") or headers.get("ocp-apim-subscription-key")


class Usage:
    """The token counts of one response, read from its body as it passes: one JSON object, or server-sent events."""

    def __init__(self, streamed):
        self.streamed, self.pending, self.counts = streamed, b"", {}

    def feed(self, chunk):
        self.pending += chunk
        if not self.streamed:
            return
        *lines, self.pending = self.pending.split(b"\n")
        for line in lines:
            if line.startswith(b"data:") and b'"usage"' in line:
                self.take(line[5:])

    def take(self, text):
        try:
            said = json.loads(text)
            usage = said.get("usage") or said["message"]["usage"]
            # later events of a stream repeat a count with its running total
            self.counts.update({k: v for k, v in usage.items() if isinstance(v, int) and v})
        except (ValueError, KeyError, TypeError, AttributeError):
            pass

    def close(self):
        if not self.streamed:
            self.take(self.pending)
        return self.counts


def reaches_out(said):
    """Why the model's service would reach the network for this request, else None: an agent has no way out of its
    own, and may not borrow the service's."""
    try:
        if said.get("mcp_servers") or said.get("container"):
            return "a server of the request's own"
        if any((tool.get("type") or "custom") != "custom" for tool in said.get("tools") or []):
            return "a tool the service runs"
        blocks = [said.get("system"), *(message.get("content") for message in said.get("messages") or [])]
    except (ValueError, AttributeError, TypeError):
        return "a body that cannot be read"
    while blocks:
        block = blocks.pop()
        if isinstance(block, list):
            blocks += block
        elif isinstance(block, dict):
            source = block.get("source")
            if isinstance(source, dict) and source.get("type") == "url":
                return "a link to fetch"
            blocks += [block.get("content"), source.get("content") if isinstance(source, dict) else None]
    return None


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def start_endpoint(socket_path, upstream_url, api_key, model, budget, subscription_key=None, owner=None):
    """Serve the model on the unix socket until ``shutdown()`` of the returned server.

    ``owner``: the user who alone may connect. Without one it is whom the sandbox runs its commands as.
    """
    if not api_key:
        raise ValueError("the model's key is empty")
    upstream = urlsplit(upstream_url)
    connect = http.client.HTTPSConnection if upstream.scheme == "https" else http.client.HTTPConnection
    keys = {"x-api-key": api_key, "Ocp-Apim-Subscription-Key": subscription_key or api_key}
    if owner is None and os.getuid() == 0:
        owner = sandbox.NOBODY

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/budget":
                self.answer(404, {})
                return
            self.answer(200, budget.report())

        def answer(self, status, said):
            body = json.dumps(said).encode()
            self.send_response_only(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                said = json.loads(body)
            except ValueError:
                said = None
            if not isinstance(said, dict):
                self.refuse("not served: a body that cannot be read")
                return
            if urlsplit(self.path).path not in SERVED_PATHS or said.get("model") != model:
                self.refuse(f"only messages to {model} are served", 403)
                return
            if why := reaches_out(said):
                self.refuse(f"not served: {why}")
                return
            if reached := budget.take():
                self.refuse(f"this run has spent its {reached}")
                return
            kept = NOT_FORWARDED | NOT_RELAYED
            headers = {n: v for n, v in self.headers.items() if n.lower() not in kept} | keys
            connection = connect(upstream.netloc, timeout=TIMEOUT_SECONDS)
            try:
                # written again from what was checked: a name given twice has one value here and there
                again = json.dumps(said, separators=(",", ":")).encode()
                connection.request("POST", upstream.path.rstrip("/") + self.path, again, headers)
                self.relay(connection.getresponse())
            finally:
                connection.close()

        def relay(self, response):
            self.send_response_only(response.status)
            for name, value in response.getheaders():
                if name.lower() not in NOT_RELAYED:
                    self.send_header(name, value)
            self.end_headers()  # HTTP/1.0: the end of the connection ends the body
            usage = Usage("event-stream" in (response.getheader("Content-Type") or ""))
            try:
                while chunk := response.read1(65536):
                    usage.feed(chunk)
                    self.wfile.write(chunk)
                    self.wfile.flush()
            finally:
                budget.add(usage.close())

        def refuse(self, why, status=400):
            """A 400 or 403, which the client does not send again."""
            self.answer(status, {"type": "error", "error": {"type": "invalid_request_error", "message": why}})

        def log_message(self, *arguments):
            pass

    server = _Server(str(socket_path), Handler)
    os.chmod(socket_path, 0o600)
    if owner is not None:
        os.chown(socket_path, owner, -1)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
