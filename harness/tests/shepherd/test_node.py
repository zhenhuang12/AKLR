import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

NODE = Path(__file__).resolve().parents[2] / "automations/shepherd/optimize-and-deliver-kernels/node"
GATE = NODE / "spur_gate.py"
ASKED = {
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
    "repository": "someone/AKLR",
}


@pytest.fixture
def spur(tmp_path):
    """A login node: a home with node.sh installed, and squeue and spur that answer from files."""
    home, bin = tmp_path / "home", tmp_path / "bin"
    (home / ".shepherd").mkdir(parents=True)
    (home / ".shepherd/node.sh").write_text("#!/bin/bash\n")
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


def gate(spur, payload=ASKED, command="node", argv=()):
    env = {
        "PATH": f"{spur / 'bin'}:{os.environ['PATH']}",
        "HOME": str(spur / "home"),
        "SSH_ORIGINAL_COMMAND": command,
    }
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return subprocess.run(
        [sys.executable, str(GATE), *argv], input=text, capture_output=True, text=True, env=env, timeout=60
    )


def test_the_gate_submits_one_node_job_that_runs_the_installed_node_script(spur):
    done = gate(spur)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {"job": "4242", "new": True}
    args = (spur / "spur.args").read_text().splitlines()
    assert args[:2] == ["submit", "--parsable"] and "--export=NONE" in args
    for flag, value in (("-A", "an-account"), ("-q", "a-qos"), ("-p", "a-partition"), ("-t", "12:00:00")):
        assert args[args.index(flag) + 1] == value
    assert "--gpus-per-node=mi355x:8" in args and args[args.index("-J") + 1] == "shepherd-node"
    wrap = args[args.index("--wrap") + 1]
    assert wrap.startswith("exec env -i PATH=") and wrap.endswith(
        f' SLURM_JOB_ID="$SLURM_JOB_ID" /usr/bin/bash {spur}/home/.shepherd/node.sh'
    )
    for value in (
        "REPOSITORY=someone/AKLR",
        "CARDS=8",
        "IDLE_MINUTES=20",
        "ACCEPT_MINUTES=230",
        "MINUTES=720",
    ):
        assert f" {value} " in wrap


@pytest.mark.parametrize("status", ["PENDING", "CONFIGURING", "RUNNING"])
def test_a_node_that_is_pending_or_running_is_held_and_no_second_one_is_asked_for(spur, status):
    (spur / "queue").write_text(f"900|COMPLETING\n901|{status}\n")
    done = gate(spur)
    assert json.loads(done.stdout) == {"job": "901", "new": False}
    assert not (spur / "spur.args").exists()
    assert "-n shepherd-node" in (spur / "squeue.args").read_text()


def test_a_node_that_is_leaving_does_not_count(spur):
    (spur / "queue").write_text("900|COMPLETING\n")
    assert json.loads(gate(spur).stdout) == {"job": "4242", "new": True}


def test_a_node_that_takes_no_new_campaign_does_not_count(spur):
    (spur / "queue").write_text("901|RUNNING\n")
    (spur / "home/.shepherd/draining-901").write_text("")
    assert json.loads(gate(spur).stdout) == {"job": "4242", "new": True}


@pytest.mark.parametrize(
    "change",
    [
        {"account": "a; id"},
        {"partition": "$(id)"},
        {"gpus": "--wrap"},
        {"cpus": "64"},
        {"minutes": True},
        {"cards": 0},
        {"repository": "someone/AKLR x"},
        {"repository": "AKLR"},
        {"memory": None},
    ],
)
def test_a_value_that_is_not_a_word_or_a_number_is_refused_and_nothing_is_submitted(spur, change):
    done = gate(spur, {**ASKED, **change})
    assert done.returncode == 2 and done.stderr.strip() and not done.stdout
    assert not (spur / "spur.args").exists()


@pytest.mark.parametrize("command", ["", "bash", "node x", "state", "node; id"])
def test_the_gate_takes_its_one_command_and_json_only(spur, command):
    assert gate(spur, command=command).returncode == 2
    assert gate(spur, payload="not json").returncode == 2
    assert not (spur / "spur.args").exists()


def test_a_job_spur_does_not_take_is_an_error_with_what_spur_said(spur):
    (spur / "submitted").write_text("the QOS has no nodes left\n")
    (spur / "code").write_text("1")
    done = gate(spur)
    assert done.returncode == 1 and "the QOS has no nodes left" in done.stderr


def test_the_gate_refuses_to_submit_without_the_node_script(spur):
    (spur / "home/.shepherd/node.sh").unlink()
    done = gate(spur)
    assert done.returncode == 1 and "node.sh is not installed" in done.stderr


def test_the_node_registers_one_time_runners_and_keeps_its_credential_out_of_a_command_line():
    text = (NODE / "node.sh").read_text()
    assert subprocess.run(["bash", "-n", NODE / "node.sh"]).returncode == 0
    assert "actions/runners/generate-jitconfig" in text and "registration-token" not in text
    assert "ACTIONS_RUNNER_INPUT_JITCONFIG=$config" in text and "--jitconfig" not in text
    assert re.search(r"RUNNER_SHA256=[0-9a-f]{64}\n", text) and "sha256sum -c" in text
    assert "docker run" not in text and "--privileged" not in text
    assert "trap leave EXIT" in text and "actions/runners/$id" in text
    assert 'touch "$draining"; remove_runners' in text and 'rm -rf "$root" "$draining"' in text
