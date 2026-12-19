"""Forward a node's model requests to one fixed upstream, holding the model key out of the targets' reach.

The key, the upstream URL and the placeholder the targets hold arrive as three lines on standard input. The
process makes itself non-dumpable before it reads them, so a process of the same user cannot read its memory or
environment. It listens on 127.0.0.1, writes its port to READY_FILE, and ends when its standard input closes.
"""

import ctypes
import http.client
import os
import sys
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PR_SET_DUMPABLE = 4
READ_SECONDS = 900
CHUNK_BYTES = 1 << 16
KEY_HEADERS = ("x-api-key", "ocp-apim-subscription-key", "authorization")
HOP_HEADERS = (
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
)


def build_handler(key, upstream, token):
    connection_class = http.client.HTTPSConnection if upstream.scheme == "https" else http.client.HTTPConnection
    base_path = upstream.path.rstrip("/")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def refuse(self, code, reason):
            body = f"{reason}\n".encode()
            self.send_response(code)
            self.send_header("X-Shepherd-Forwarder", "refused")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def forward(self):
            if not self.path.startswith("/") or self.path.startswith("//"):
                return self.refuse(400, "only a path on the node's model upstream is forwarded")
            given = [(name, value) for name, value in self.headers.items() if name.lower() in KEY_HEADERS]
            if not given or any(value not in (token, f"Bearer {token}") for _, value in given):
                return self.refuse(403, "the request does not carry the node's placeholder")
            if self.headers.get("Transfer-Encoding"):
                return self.refuse(411, "send the request with a Content-Length")
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            headers = {
                name: value
                for name, value in self.headers.items()
                if name.lower() not in HOP_HEADERS and name.lower() not in KEY_HEADERS
            }
            headers.update((name, value.replace(token, key)) for name, value in given)
            connection = connection_class(upstream.hostname, upstream.port, timeout=READ_SECONDS)
            try:
                connection.request(self.command, base_path + self.path, body, headers)
                response = connection.getresponse()
                self.send_response(response.status, response.reason)
                for name, value in response.getheaders():
                    if name.lower() not in HOP_HEADERS:
                        self.send_header(name, value)
                self.end_headers()
                while chunk := response.read1(CHUNK_BYTES):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except OSError as error:
                print(f"model_proxy.py: {self.command} failed: {type(error).__name__}", file=sys.stderr)
            finally:
                connection.close()

        do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = forward

        def log_message(self, *args):
            pass

    return Handler


def main(argv):
    if len(argv) != 1:
        print("usage: model_proxy.py READY_FILE < key, upstream URL and placeholder lines", file=sys.stderr)
        return 2
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0:
        print("model_proxy.py: cannot hide its memory from the node's targets", file=sys.stderr)
        return 1
    key, base_url, token = (sys.stdin.readline().rstrip("\n") for _ in range(3))
    upstream = urllib.parse.urlsplit(base_url)
    if not key or not token or upstream.scheme not in ("http", "https") or not upstream.hostname:
        print("model_proxy.py: no key, placeholder or http(s) upstream", file=sys.stderr)
        return 2
    server = ThreadingHTTPServer(("127.0.0.1", 0), build_handler(key, upstream, token))
    server.daemon_threads = True

    def end_with_the_caller():
        sys.stdin.read()
        os._exit(0)

    threading.Thread(target=end_with_the_caller, daemon=True).start()
    partial = f"{argv[0]}.part"
    with open(partial, "w") as ready:
        ready.write(f"{server.server_port}\n")
    os.replace(partial, argv[0])
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
