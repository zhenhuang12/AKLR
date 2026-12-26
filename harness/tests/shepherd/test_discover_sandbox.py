"""What an analysis agent's sandbox can reach, with the real namespaces and Landlock of the machine that runs the
tests, and the model it reaches through the unix socket."""

import glob
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover import endpoint, sandbox

MODEL = "claude-opus-5-6"


class Upstream(BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).seen.append((self.path, dict(self.headers), body))
        said = json.dumps({"usage": {"input_tokens": 7, "output_tokens": 3}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(said)

    def log_message(self, *arguments):
        pass


@pytest.fixture
def upstream():
    Upstream.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture
def stage():
    made = sandbox.Stage()
    yield made
    made.remove()


@pytest.fixture
def agent(stage, upstream):
    """Runs a shell command as one agent does: (exit code, output)."""
    directory = stage.add_agent("g1")
    limits = {"requests": 5, "input_tokens": 1000, "output_tokens": 1000, "weighted_input_tokens": 1000}
    budget = endpoint.Budget(limits, {"input_tokens": 1})
    server = endpoint.start_endpoint(
        stage.root / "model.sock", upstream, "api-secret", MODEL, budget, "sub-secret"
    )

    def run(script, seconds=60):
        log = stage.root / "out.log"
        env = sandbox.environment(stage, directory)
        code = sandbox.run(
            stage, directory, stage.root / "model.sock", ["sh", "-c", script], env, "", log, seconds
        )
        return code, log.read_text()

    run.directory, run.budget = directory, budget
    code, out = run("true")
    if code:
        server.shutdown()
        pytest.skip(f"no sandbox on this machine: {out[-300:]}")
    yield run
    server.shutdown()


@pytest.fixture
def outside():
    """A file every user may read, in a directory the sandbox is not given."""
    with tempfile.TemporaryDirectory(dir="/var/tmp") as directory:
        os.chmod(directory, 0o755)
        path = Path(directory) / "answer-key.json"
        path.write_text("sealed")
        path.chmod(0o666)
        yield path


def test_it_reads_the_inputs_writes_its_own_directory_and_has_a_null_device(stage, agent):
    note = stage.root / "note.txt"
    note.write_text("evidence")
    stage.add_input(note, "note.txt")
    code, out = agent(
        f"cat {stage.inputs}/note.txt && echo answer > {agent.directory}/answer && echo x >/dev/null"
    )
    assert (code, out) == (0, "evidence")
    assert (agent.directory / "answer").read_text() == "answer\n"


def test_it_reads_nothing_else(stage, agent, outside):
    other = stage.add_agent("g2")
    (other / "answers.json").write_text("another group's")
    (other / "answers.json").chmod(0o666)
    for path in (outside, other / "answers.json", f"/proc/{os.getpid()}/environ", stage.root / "out.log"):
        code, out = agent(f"cat {path}")
        assert code != 0 and "sealed" not in out and "another group" not in out, (path, out)
    for directory in ("/root", "/var/tmp", outside.parent, other, stage.work):  # nor is a name listed
        code, out = agent(f"ls {directory}")
        assert code != 0 and "answer" not in out, (directory, out)


def test_it_writes_nowhere_else(stage, agent, outside):
    (stage.root / "note.txt").write_text("evidence")
    stage.add_input(stage.root / "note.txt", "note.txt")
    other = stage.add_agent("g2")
    for path in (outside, stage.inputs / "note.txt", other / "planted", "/var/tmp/aklr-discover-planted"):
        code, _ = agent(f"echo planted > {path}")
        assert code != 0, path
    assert outside.read_text() == "sealed" and (stage.inputs / "note.txt").read_text() == "evidence"
    assert not (other / "planted").exists() and not Path("/var/tmp/aklr-discover-planted").exists()


def test_nothing_of_the_job_environment_is_in_it(agent, monkeypatch):
    for name in ("ANTHROPIC_API_KEY", "MODEL_API_KEY", "GITHUB_TOKEN", "SOME_SECRET"):
        monkeypatch.setenv(name, "job-secret-value")
    code, out = agent("env")
    assert code == 0 and "job-secret-value" not in out and f"HOME={agent.directory}/home" in out


def test_the_only_way_out_is_the_model(agent, upstream):
    host_port = upstream.rsplit(":", 1)[1]
    # the network first: an address of the internet, and a server of the machine's own loopback
    for address, port in (("1.1.1.1", 443), ("127.0.0.1", host_port)):
        code, out = agent(
            f"{sys.executable} -c 'import socket; socket.create_connection((\"{address}\", {port}), 3)'"
        )
        assert code != 0, (address, out)
    ask = (
        "import json, urllib.request\n"
        f"body = json.dumps({{'model': '{MODEL}', 'messages': []}}).encode()\n"
        "said = urllib.request.urlopen(urllib.request.Request('http://127.0.0.1:8080/v1/messages?beta=true', body,"
        " {'x-api-key': 'none', 'content-type': 'application/json'}), timeout=20)\n"
        "print(said.read().decode())"
    )
    (agent.directory / "ask.py").write_text(ask)
    (agent.directory / "ask.py").chmod(0o644)
    code, out = agent(f"{sys.executable} {agent.directory}/ask.py")
    assert code == 0 and '"input_tokens": 7' in out, out
    [(path, headers, _)] = Upstream.seen
    assert path == "/v1/messages?beta=true"
    assert headers["x-api-key"] == "api-secret" and headers["Ocp-Apim-Subscription-Key"] == "sub-secret"
    used = {"requests": 1, "input_tokens": 7, "output_tokens": 3, "weighted_input_tokens": 7}
    assert agent.budget.report()["used"] == used


def test_a_command_past_its_time_is_stopped_with_what_it_started(agent):
    code, _ = agent(f"(sleep 30; echo late > {agent.directory}/late) & sleep 30", seconds=3)
    assert code == 124 and not (agent.directory / "late").exists()


def test_what_no_user_but_the_job_can_write_stays_so(stage):
    (stage.root / "note.txt").write_text("evidence")
    added = stage.add_input(stage.root / "note.txt", "note.txt")
    assert added.stat().st_mode & 0o777 == 0o644 and stage.root.stat().st_mode & 0o777 == 0o755
    with socket.socket() as probe:  # the sandbox's port is its own: the machine may use the same number
        probe.bind(("127.0.0.1", 0))


def script(agent, text):
    path = agent.directory / "try.py"
    path.write_text(text)
    path.chmod(0o644)
    code, out = agent(f"{sys.executable} -I {path}")
    assert code == 0, out
    return out


def open_to_all():
    """The unix sockets of this machine that any user may connect to, as far as they can be listed."""
    found = []
    for pattern in ("/tmp/*", "/tmp/*/*", "/run/*", "/run/*/*", "/var/tmp/*", "/var/tmp/*/*", "/dev/shm/*"):
        for path in glob.glob(pattern):
            try:
                said = os.lstat(path)
            except OSError:
                continue
            if stat.S_ISSOCK(said.st_mode) and said.st_mode & 0o002:
                found.append(path)
    return found


@pytest.fixture
def decoys():
    """A stream and a datagram socket outside the sandbox that every user may reach."""
    with tempfile.TemporaryDirectory(dir="/var/tmp") as directory:
        os.chmod(directory, 0o755)
        stream, datagram = socket.socket(socket.AF_UNIX), socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        stream.bind(f"{directory}/stream.sock")
        datagram.bind(f"{directory}/datagram.sock")
        os.chmod(f"{directory}/stream.sock", 0o777)
        os.chmod(f"{directory}/datagram.sock", 0o777)
        stream.listen()
        stream.settimeout(0.5)
        datagram.settimeout(0.5)
        yield f"{directory}/stream.sock", f"{directory}/datagram.sock", stream, datagram
        stream.close()
        datagram.close()


def test_no_unix_socket_of_the_machine_can_be_reached(agent, decoys):
    stream_path, datagram_path, stream, datagram = decoys
    paths = [stream_path, datagram_path, *open_to_all()]
    said = script(
        agent,
        "import socket\n"
        f"for path in {paths!r}:\n"
        "    for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM, socket.SOCK_SEQPACKET):\n"
        "        try:\n"
        "            made = socket.socket(socket.AF_UNIX, kind)\n"
        "            made.connect(path)\n"
        "            print('reached', path)\n"
        "        except PermissionError:\n"
        "            print('refused')\n"
        # a pair to send from: of datagrams it could be addressed anywhere
        "for kind in (socket.SOCK_DGRAM, socket.SOCK_SEQPACKET):\n"
        "    try:\n"
        f"        socket.socketpair(socket.AF_UNIX, kind)[0].sendto(b'x', {datagram_path!r})\n"
        "        print('reached by a pair')\n"
        "    except PermissionError:\n"
        "        print('refused')\n",
    )
    assert said.split("\n")[:-1] == ["refused"] * (3 * len(paths) + 2), said
    for held in (stream.accept, lambda: datagram.recv(8)):
        with pytest.raises(TimeoutError):
            held()


def test_what_it_starts_is_filtered_too_and_a_stream_pair_still_works(agent, decoys):
    inner = f"import socket; socket.socket(socket.AF_UNIX).connect({decoys[0]!r})"
    said = script(
        agent,
        "import socket, subprocess, sys\n"
        "a, b = socket.socketpair()\n"
        "a.send(b'through'); print(b.recv(16).decode())\n"
        f"done = subprocess.run([sys.executable, '-c', {inner!r}], capture_output=True, text=True)\n"
        "print(done.returncode, done.stderr.strip().splitlines()[-1])\n",
    )
    assert said.startswith("through\n1 PermissionError"), said


def test_the_other_ways_to_a_socket_are_closed(agent):
    said = script(
        agent,
        "import ctypes, errno, mmap, os, socket, subprocess, sys\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "def call(*said):\n"
        "    ctypes.set_errno(0)\n"
        "    out = libc.syscall(*[ctypes.c_long(a) if isinstance(a, int) else a for a in said])\n"
        "    return out, errno.errorcode.get(ctypes.get_errno())\n"
        "print('io_uring', call(425, 1, ctypes.create_string_buffer(120)))\n"
        "print('x32', call(0x40000000 + 41, 1, 1, 0))\n"
        "for name, family in (('vsock', 40), ('packet', 17)):\n"
        "    try:\n"
        "        socket.socket(family, socket.SOCK_STREAM); print(name, 'made')\n"
        "    except PermissionError:\n"
        "        print(name, 'refused')\n"
        "socket.socket().close(); socket.socket(socket.AF_INET6).close(); print('ip made')\n",
    )
    assert "io_uring (-1, 'ENOSYS')" in said and "x32 (-1, 'EPERM')" in said, said
    assert "vsock refused\npacket refused\nip made" in said, said


def test_a_32_bit_call_makes_no_socket(agent):
    # socket(AF_UNIX, SOCK_STREAM, 0) by the 32-bit entry, whose numbers are its own: eax = 359
    code = "53 b867010000 bb01000000 b901000000 ba00000000 cd80 5b c3".replace(" ", "")
    path = agent.directory / "try32.py"
    path.write_text(
        "import ctypes, mmap\n"
        "held = mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC)\n"
        f"held.write(bytes.fromhex({code!r}))\n"
        "start = ctypes.addressof(ctypes.c_char.from_buffer(held))\n"
        "print('said', ctypes.CFUNCTYPE(ctypes.c_int)(start)())\n"
    )
    path.chmod(0o644)
    status, out = agent(f"{sys.executable} -I {path}")
    # -EPERM from the filter; a kernel without the 32-bit entry faults instead
    assert "said -1\n" in out or status != 0, out
    assert "said 3\n" not in out


def test_it_holds_no_file_of_its_starter_and_cannot_touch_the_relay(agent):
    said = script(
        agent,
        "import os\n"
        "print(sorted(int(n) for n in os.listdir('/proc/self/fd')))\n"
        "of = {}\n"
        "for name in os.listdir('/proc'):\n"
        "    if not name.isdigit():\n"
        "        continue\n"
        "    try:\n"
        "        if b'netns.py' in open(f'/proc/{name}/cmdline', 'rb').read().split(b'\\0')[2]:\n"
        "            status = open(f'/proc/{name}/status').read()\n"
        "            of[name] = status.split('PPid:')[1].split()[0]\n"
        "    except (OSError, IndexError):\n"
        "        pass\n"
        "relays = [name for name, parent in of.items() if parent in of]\n"
        "print('relays', len(relays) > 0)\n"
        "for name in relays:\n"
        "    for part in ('mem', 'environ'):\n"
        "        try:\n"
        "            open(f'/proc/{name}/{part}', 'rb').close(); print('opened', part)\n"
        "        except OSError:\n"
        "            pass\n",
    )
    # 0 to 2 are its own; 3 is the listing's
    assert said == "[0, 1, 2, 3]\nrelays True\n", said


def alive(needle, program=None):
    """The processes whose command line holds ``needle``, of ``program`` where one is named."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if needle.encode() in b" ".join(argv) and program in (None, argv[0].decode(errors="replace")):
            found.append(int(entry.name))
    return found


def until(condition, seconds=60):
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "not in time"
        time.sleep(0.05)


# A run with one agent that would stay for ten minutes; with "signal alone" nothing stands beside it.
RUN = """
import subprocess, sys
sys.path.insert(0, sys.argv[1])
from discover import sandbox
stage = sandbox.Stage()
if sys.argv[2] == "signal alone":
    stage.watch.kill()
    stage.watch = subprocess.Popen(["cat"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True)
directory = stage.add_agent("g1")
env = sandbox.environment(stage, directory)
print(stage.root, flush=True)
command = ["sh", "-c", f"sleep {sys.argv[3]} & sleep {sys.argv[3]}; wait"]
sandbox.run(stage, directory, stage.root / "none.sock", command, env, "", stage.root / "log", 600)
"""


@pytest.mark.parametrize("held_by", ["both", "signal alone"])
def test_a_run_killed_outright_leaves_no_agent(agent, held_by):
    mark = f"600.{os.getpid()}{len(held_by)}"
    scripts = str(sandbox.HERE.parent)
    command = [sys.executable, "-B", "-c", RUN, scripts, held_by, mark]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        root = Path(process.stdout.readline().strip())
        try:
            until(lambda: len(alive(mark, "sleep")) == 2)
            process.kill()
            process.wait()
            until(lambda: not alive(mark))
            if held_by == "both":  # the watcher removes the stage, which a resumed run makes again
                until(lambda: not root.exists() and not alive(str(root)))
        finally:
            process.kill()
            shutil.rmtree(root, ignore_errors=True)


def test_the_watcher_ends_what_is_still_open_when_its_input_closes(tmp_path):
    directory = tmp_path / "stage"
    directory.mkdir()
    still, ended = (subprocess.Popen(["sleep", "600"], start_new_session=True) for _ in range(2))
    try:
        command = [sys.executable, "-I", str(sandbox.HERE / "watch.py"), str(directory)]
        said = f"+{still.pid}\n+{ended.pid}\n-{ended.pid}\n"
        subprocess.run(command, input=said, text=True, check=True, timeout=60)
        assert still.wait(30) == -signal.SIGKILL
        assert ended.poll() is None and not directory.exists()
    finally:
        for process in (still, ended):
            process.kill()
            process.wait()


def test_the_calls_on_a_files_mode_owner_times_and_attributes_change_nothing(agent):
    # Landlock says nothing of them, and where the agents' user owns a file the kernel would allow them.
    shared = Path(tempfile.mkdtemp(dir="/var/tmp"))
    try:
        shared.chmod(0o755)  # so that the path can be walked: a refusal there would prove nothing
        theirs = shared / "theirs"
        theirs.write_text("kept")
        theirs.chmod(0o640)
        os.utime(theirs, (1_700_000_000, 1_700_000_000))
        if os.getuid() == 0:
            os.chown(theirs, sandbox.NOBODY, sandbox.NOBODY)
        before = theirs.stat()
        calls = "import os, sys; p = sys.argv[1]; os.chmod(p, 0); os.utime(p, (0, 0)); os.utime(p); "
        calls += "os.chown(p, 0, 0); os.setxattr(p, 'user.mark', b'1'); print('said it did')"
        code, out = agent(f'{sys.executable} -I -c "{calls}" {theirs}')
        assert code == 0 and "said it did" in out, out
        after = theirs.stat()
        # ctime moves with any of them that took effect, a change of owner to the same one included.
        assert (after.st_mode, after.st_uid, after.st_mtime_ns, after.st_ctime_ns) == (
            before.st_mode,
            before.st_uid,
            before.st_mtime_ns,
            before.st_ctime_ns,
        )
        assert os.listxattr(theirs) == []
    finally:
        shutil.rmtree(shared)


def test_an_agent_can_still_work_on_a_copy_of_its_inputs(stage, agent, tmp_path):
    (tmp_path / "tree").mkdir()
    (tmp_path / "tree/file").write_text("given\n")
    (tmp_path / "tree/file").chmod(0o444)
    given = stage.add_input(tmp_path / "tree", "tree")
    code, out = agent(f"cp -r {given} copy && chmod -R u+w copy && echo added >> copy/file && cat copy/file")
    assert code == 0 and out.split() == ["given", "added"], out
