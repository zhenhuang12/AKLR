import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

RUNNERS = (
    Path(__file__).resolve().parents[2] / "automations/shepherd/optimize-and-deliver-kernels/spur-runners"
)
NODE = {
    "account": "an-account",
    "qos": "a-qos",
    "partition": "a-partition",
    "gpus": "mi355x:8",
    "cards": 8,
    "cpus": 64,
    "memory": "512G",
    "minutes": 720,
    "accept_minutes": 230,
    "idle_minutes": 20,
}
ONE = [{"name": "campaign-7", "jit": "abc+/="}]


@pytest.fixture
def spur(tmp_path):
    """A login node: a home with the node's scripts installed, and squeue and spur that answer from files."""
    home, bin = tmp_path / "home", tmp_path / "bin"
    (home / ".shepherd").mkdir(parents=True)
    for script in ("run-node.sh", "run-card.sh"):
        (home / ".shepherd" / script).write_text("#!/bin/bash\n")
    bin.mkdir()
    (bin / "squeue").write_text(f'#!/bin/bash\necho "$@" >> {tmp_path}/squeue.args\ncat {tmp_path}/queue\n')
    (bin / "spur").write_text(
        f'#!/bin/bash\nprintf "%s\\n" "$@" > {tmp_path}/spur.args\ncat {tmp_path}/submitted; exit $(cat {tmp_path}/code)\n'
    )
    for name in ("squeue", "spur"):
        (bin / name).chmod(0o755)
    (tmp_path / "queue").write_text("")
    (tmp_path / "submitted").write_text("4242\n")
    (tmp_path / "code").write_text("0")
    return tmp_path


def provision(spur, registrations=ONE, node=NODE, command="provision", payload=None):
    env = {
        "PATH": f"{spur / 'bin'}:{os.environ['PATH']}",
        "HOME": str(spur / "home"),
        "SSH_ORIGINAL_COMMAND": command,
    }
    text = payload if payload is not None else json.dumps({"node": node, "registrations": registrations})
    return subprocess.run(
        [sys.executable, str(RUNNERS / "provision.py")],
        input=text, capture_output=True, text=True, env=env, timeout=60,
    )  # fmt: skip


def waiting(spur):
    return spur / "home/.shepherd/registrations/waiting"


def test_a_registration_is_kept_for_a_node_to_claim_and_one_node_job_is_submitted(spur):
    done = provision(spur)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {"job": "4242", "new": True, "registrations": ["campaign-7"]}
    kept = waiting(spur) / "campaign-7"
    assert kept.read_text() == "abc+/=" and kept.stat().st_mode & 0o777 == 0o600
    assert waiting(spur).stat().st_mode & 0o777 == 0o700
    args = (spur / "spur.args").read_text().splitlines()
    assert args[:2] == ["submit", "--parsable"] and "--export=NONE" in args
    for flag, value in (("-A", "an-account"), ("-q", "a-qos"), ("-p", "a-partition"), ("-t", "12:00:00")):
        assert args[args.index(flag) + 1] == value
    assert "--gpus-per-node=mi355x:8" in args and args[args.index("-J") + 1] == "shepherd-runners"
    wrap = args[args.index("--wrap") + 1]
    assert wrap.startswith("exec env -i PATH=/usr/local/bin:/usr/bin:/bin ") and wrap.endswith(
        f' SLURM_JOB_ID="$SLURM_JOB_ID" /usr/bin/bash {spur}/home/.shepherd/run-node.sh'
    )
    for value in (f"SHEPHERD={spur}/home/.shepherd", "CARDS=8", "IDLE_MINUTES=20", "ACCEPT_MINUTES=230"):
        assert f" {value} " in wrap
    assert "abc+/=" not in "\n".join(args) and "HOME=" not in wrap


@pytest.mark.parametrize("queue", ["901|PENDING|0:00", "901|CONFIGURING|0:00", "901|RUNNING|3:49:59"])
def test_a_node_that_takes_registrations_is_not_doubled(spur, queue):
    (spur / "queue").write_text(f"900|COMPLETING|5:00\n{queue}\n")
    done = provision(spur)
    assert json.loads(done.stdout) == {"job": "901", "new": False, "registrations": ["campaign-7"]}
    assert not (spur / "spur.args").exists()
    assert "-n shepherd-runners" in (spur / "squeue.args").read_text()


@pytest.mark.parametrize("queue", ["900|COMPLETING|5:00", "901|RUNNING|3:50:00", "901|RUNNING|1-00:00:00"])
def test_a_node_that_leaves_or_is_past_its_accept_time_does_not_count(spur, queue):
    (spur / "queue").write_text(queue + "\n")
    assert json.loads(provision(spur).stdout)["new"] is True


def test_no_node_is_asked_for_while_no_registration_waits(spur):
    done = provision(spur, registrations=[])
    assert json.loads(done.stdout) == {"job": None, "new": False, "registrations": []}
    assert not (spur / "spur.args").exists()


def test_the_answer_names_what_waits_and_what_a_running_node_claimed_and_forgets_a_gone_nodes(spur):
    claimed = spur / "home/.shepherd/registrations/claimed"
    for job, name in (("901", "campaign-3"), ("800", "campaign-2")):
        (claimed / job).mkdir(parents=True)
        (claimed / job / name).write_text("x")
    (spur / "queue").write_text("901|RUNNING|10:00\n")
    done = provision(spur)
    assert json.loads(done.stdout)["registrations"] == ["campaign-7", "campaign-3"]
    assert not (claimed / "800").exists()


def test_a_registration_that_waited_too_long_is_dropped(spur):
    waiting(spur).mkdir(parents=True)
    old = waiting(spur) / "campaign-1"
    old.write_text("x")
    os.utime(old, (0, 0))
    assert json.loads(provision(spur, registrations=[]).stdout)["registrations"] == []
    assert not old.exists()


@pytest.mark.parametrize(
    "change",
    [
        {"account": "a; id"},
        {"partition": "$(id)"},
        {"gpus": "--wrap"},
        {"cpus": "64"},
        {"minutes": True},
        {"cards": 0},
        {"memory": None},
    ],
)
def test_a_value_that_is_not_a_word_or_a_number_is_refused_and_nothing_is_submitted(spur, change):
    done = provision(spur, node={**NODE, **change})
    assert done.returncode == 2 and done.stderr.strip() and not done.stdout
    assert not (spur / "spur.args").exists() and not waiting(spur).exists()


@pytest.mark.parametrize(
    "registrations",
    [
        [{"name": "../x", "jit": "abc"}],
        [{"name": "campaign-7/../x", "jit": "abc"}],
        [{"name": "runner-7", "jit": "abc"}],
        [{"name": "campaign-7", "jit": "abc; id"}],
        [{"name": "campaign-7"}],
        ["campaign-7"],
        {"campaign-7": "abc"},
        [{"name": f"campaign-{n}", "jit": "abc"} for n in range(65)],
    ],
)
def test_a_registration_that_is_not_a_name_and_base64_is_refused_and_nothing_is_written(spur, registrations):
    done = provision(spur, registrations=registrations)
    assert done.returncode == 2 and not done.stdout
    assert not waiting(spur).exists() and not (spur / "spur.args").exists()


@pytest.mark.parametrize("command", ["", "bash", "provision x", "node", "provision; id"])
def test_it_takes_its_one_command_and_json_only(spur, command):
    assert provision(spur, command=command).returncode == 2
    assert provision(spur, payload="not json").returncode == 2
    assert not (spur / "spur.args").exists()


def test_a_job_spur_does_not_take_is_an_error_with_what_spur_said(spur):
    (spur / "submitted").write_text("the QOS has no nodes left\n")
    (spur / "code").write_text("1")
    done = provision(spur)
    assert done.returncode == 1 and "the QOS has no nodes left" in done.stderr


def test_no_node_is_submitted_without_the_nodes_scripts(spur):
    (spur / "home/.shepherd/run-card.sh").unlink()
    done = provision(spur)
    assert done.returncode == 1 and "run-card.sh is not installed" in done.stderr


def test_the_node_side_asks_github_for_nothing_and_a_runner_has_a_home_and_an_environment_of_its_own():
    node, card = (RUNNERS / "run-node.sh").read_text(), (RUNNERS / "run-card.sh").read_text()
    for script in ("run-node.sh", "run-card.sh"):
        assert subprocess.run(["bash", "-n", RUNNERS / script]).returncode == 0
    for text in (node, card):
        assert "gh " not in text and "api.github.com" not in text and "generate-jitconfig" not in text
        assert "docker run" not in text and "--privileged" not in text
    assert 'mv -n "$file" "$claimed/"' in node and 'rm -rf "$root" "$claimed"' in node
    assert 'home=$(mktemp -d "$root/runner.XXXXXX")' in card and "trap 'rm -rf \"$home\"' EXIT" in card
    assert 'env -i PATH=/usr/local/bin:/usr/bin:/bin HOME="$home" SHEPHERD_CARD="$card"' in card
    assert 'ACTIONS_RUNNER_INPUT_JITCONFIG="$jit" ./run.sh' in card and "--jitconfig" not in card
    assert 'rm -f "$registration"' in card


def test_one_runner_runs_with_the_registration_in_a_home_that_is_gone_after_it(tmp_path):
    runner = tmp_path / "pack"
    runner.mkdir()
    (runner / "run.sh").write_text(
        f'#!/bin/bash\n{{ echo "$HOME"; echo "$SHEPHERD_CARD"; echo "$ACTIONS_RUNNER_INPUT_JITCONFIG"; env | wc -l; }} > {tmp_path}/seen\n'
    )
    (runner / "run.sh").chmod(0o755)
    root = tmp_path / "root"
    root.mkdir()
    subprocess.run(["tar", "-czf", root / "runner.tgz", "-C", runner, "."], check=True)
    registration = tmp_path / "campaign-7"
    registration.write_text("abc+/=")
    env = {**os.environ, "GH_TOKEN": "a-login", "SSH_AUTH_SOCK": "/an/agent"}
    done = subprocess.run(
        ["bash", RUNNERS / "run-card.sh", "3", registration, root], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    home, card, jit, count = (tmp_path / "seen").read_text().split()
    assert home.startswith(f"{root}/runner.") and not Path(home).exists()
    assert (card, jit) == ("3", "abc+/=") and int(count) <= 8
    assert not registration.exists()


TOKENS = {"reader": "Bearer reads", "registrar": "Bearer registers"}


class GitHub(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def answer(self, code, body):
        data = json.dumps(body).encode() if body is not None else b""
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def handle_one(self, method):
        state, path = self.server.state, urlsplit(self.path).path
        token = self.headers.get("Authorization")
        size = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(size)) if size else None
        state["calls"].append((method, path, body))
        if path == "/repos/o/r/actions/workflows/shepherd-campaign.yml/runs":
            return self.answer(200, {"workflow_runs": state["runs"]})
        if token != TOKENS["registrar"]:
            return self.answer(403, {"message": "this token registers nothing"})
        if path.endswith("/actions/runner-groups"):
            return self.answer(200, {"runner_groups": [{"id": 1, "name": "Default"}, {"id": 9, "name": "g"}]})
        if method == "GET" and path.endswith("/actions/runners"):
            return self.answer(200, {"runners": state["runners"]})
        if method == "POST" and path.endswith("/actions/runners/generate-jitconfig"):
            return self.answer(201, {"encoded_jit_config": "jit" + body["name"].split("-")[1]})
        if method == "DELETE":
            return self.answer(204, None)
        return self.answer(404, {"message": path})

    def do_GET(self):
        self.handle_one("GET")

    def do_POST(self):
        self.handle_one("POST")

    def do_DELETE(self):
        self.handle_one("DELETE")


@pytest.fixture
def github():
    server = ThreadingHTTPServer(("127.0.0.1", 0), GitHub)
    server.state = {"calls": [], "runs": [], "runners": []}
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


def register(github, tmp_path, held=(), group=""):
    """Run register.py with an ssh that records what it is sent and answers as provision.py would."""
    bin = tmp_path / "bin"
    bin.mkdir(exist_ok=True)
    answer = json.dumps({"job": "4242", "new": True, "registrations": list(held)})
    (bin / "ssh").write_text(
        f"#!/bin/bash\nprintf '%s\\n' \"$@\" > {tmp_path}/ssh.args\ncat > {tmp_path}/ssh.stdin\necho '{answer}'\n"
    )
    (bin / "ssh").chmod(0o755)
    config = tmp_path / "RESOURCES.md"
    config.write_text("---\n" + json.dumps({"node": NODE}) + "\n---\n")
    env = {
        "PATH": f"{bin}:{os.environ['PATH']}",
        "GITHUB_API_URL": f"http://127.0.0.1:{github.server_port}",
        "GITHUB_REPOSITORY": "o/r",
        "GH_TOKEN": "reads",
        "SHEPHERD_RUNNER_TOKEN": "registers",
        "SHEPHERD_RUNNER_GROUP": group,
        "SHEPHERD_SPUR_HOST": "someone@login",
        "SHEPHERD_SPUR_KEY_FILE": str(tmp_path / "key"),
        "SHEPHERD_SPUR_KNOWN_HOSTS_FILE": str(tmp_path / "hosts"),
    }
    return subprocess.run(
        [sys.executable, str(RUNNERS / "register.py"), str(config)],
        capture_output=True, text=True, env=env, timeout=60,
    )  # fmt: skip


def posts(github):
    return [(path, body) for method, path, body in github.state["calls"] if method == "POST"]


def test_each_waiting_campaign_gets_a_one_time_runner_in_the_repositorys_default_group(github, tmp_path):
    github.state["runs"] = [
        {"id": 7, "status": "queued"},
        {"id": 8, "status": "in_progress"},
        {"id": 9, "status": "completed"},
        {"id": 10, "status": "pending"},
    ]
    done = register(github, tmp_path, held=["campaign-7", "campaign-10"])
    assert done.returncode == 0, done.stderr
    assert posts(github) == [
        ("/repos/o/r/actions/runners/generate-jitconfig",
         {"name": f"campaign-{run}", "runner_group_id": 1, "labels": ["shepherd-campaign"], "work_folder": "_work"})
        for run in (7, 10)
    ]  # fmt: skip
    sent = json.loads((tmp_path / "ssh.stdin").read_text())
    assert sent == {
        "node": NODE,
        "registrations": [{"name": "campaign-7", "jit": "jit7"}, {"name": "campaign-10", "jit": "jit10"}],
    }
    args = (tmp_path / "ssh.args").read_text().splitlines()
    assert args[-2:] == ["someone@login", "provision"] and "StrictHostKeyChecking=yes" in args
    assert "jit7" not in "\n".join(args) and "jit7" not in done.stdout and "registers" not in done.stdout
    assert json.loads(done.stdout) == {
        "waiting": 2, "registered": ["campaign-7", "campaign-10"], "removed": [], "job": "4242", "new": True,
    }  # fmt: skip


def test_with_a_runner_group_the_runners_are_the_organizations_in_that_group(github, tmp_path):
    github.state["runs"] = [{"id": 7, "status": "queued"}]
    assert register(github, tmp_path, held=["campaign-7"], group="g").returncode == 0
    ((path, body),) = posts(github)
    assert path == "/orgs/o/actions/runners/generate-jitconfig" and body["runner_group_id"] == 9
    done = register(github, tmp_path, group="none")
    assert done.returncode == 1 and "no runner group 'none'" in done.stderr


def test_a_campaign_that_has_a_runner_gets_no_second_one(github, tmp_path):
    github.state["runs"] = [{"id": 7, "status": "queued"}]
    github.state["runners"] = [{"id": 1, "name": "campaign-7", "status": "offline", "busy": False}]
    assert register(github, tmp_path, held=["campaign-7"]).returncode == 0
    assert posts(github) == []
    assert not [call for call in github.state["calls"] if call[0] == "DELETE"]


def test_a_registration_no_node_holds_is_removed_and_other_runners_are_left_alone(github, tmp_path):
    github.state["runners"] = [
        {"id": 1, "name": "campaign-1", "status": "offline", "busy": False},
        {"id": 2, "name": "campaign-2", "status": "online", "busy": True},
        {"id": 3, "name": "campaign-3", "status": "offline", "busy": False},
        {"id": 4, "name": "aklr-shepherd", "status": "offline", "busy": False},
    ]
    done = register(github, tmp_path, held=["campaign-3"])
    assert json.loads(done.stdout)["removed"] == ["campaign-1"]
    assert [call[1] for call in github.state["calls"] if call[0] == "DELETE"] == [
        "/repos/o/r/actions/runners/1"
    ]


def test_nothing_is_sent_to_spur_while_no_campaign_waits_and_no_registration_is_left(github, tmp_path):
    github.state["runs"] = [{"id": 8, "status": "in_progress"}]
    done = register(github, tmp_path)
    assert json.loads(done.stdout) == {"waiting": 0} and not (tmp_path / "ssh.stdin").exists()
