"""Parse Issue events locally without authorizing a real dispatch, reply or credential."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = ROOT / "harness/automations/shepherd/workflows"
DEFAULT = "dsv41flash-fp4-tp4/mi355x/sglang/8k1k"


def jobs(name):
    return yaml.safe_load((WORKFLOWS / f"shepherd-{name}.yml").read_text())["jobs"]


@pytest.mark.parametrize(
    ("name", "first", "last"),
    [
        ("selftest", "test", "reply"),
        ("simulate", "check", "simulate"),
    ],
)
def test_only_configured_users_can_ask_and_only_a_separate_job_can_write(name, first, last):
    steps = jobs(name)
    gate = steps[first]["if"]
    assert "vars.SHEPHERD_REHEARSAL_USER_ID != ''" in gate
    assert "vars.SHEPHERD_REHEARSAL_USER_ID == format('{0}', github.event.sender.id)" in gate
    assert "github.event.sender.type == 'User'" in gate
    assert "!github.event.issue.pull_request" in gate
    assert "github.ref == 'refs/heads/main'" in gate
    assert steps[first]["permissions"] == {"contents": "read"}
    assert steps[last]["needs"] == first
    assert all("github.run_attempt == 1" in steps[job]["if"] for job in (first, last))
    assert all("uses" not in step for step in steps[last]["steps"])


def read_event(tmp_path, command, text, comment=False):
    event = {"issue": {"body": text}}
    if comment:
        event = {"issue": {"body": "/shepherd-simulate"}, "comment": {"body": text}}
    path = tmp_path / "event.json"
    path.write_text(json.dumps(event))
    output = tmp_path / "result"
    env = {
        "GITHUB_EVENT_PATH": str(path),
        "GITHUB_OUTPUT": str(output),
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
    }
    step = next(s for s in next(iter(jobs(command).values()))["steps"] if s.get("id") == "command")
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"]],
        check=True,
        cwd=ROOT / step.get("working-directory", "."),
        env=env,
    )
    return dict(line.split("=", 1) for line in output.read_text().splitlines())


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("/shepherd-selftest\r\nExtra lines", "true"),
        ("/shepherd-selftest-extra", "false"),
        ("/shepherd-selftest unexpected", "false"),
    ],
)
def test_selftest_accepts_the_exact_first_line(tmp_path, text, expected):
    assert read_event(tmp_path, "selftest", text) == {"accepted": expected}


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("/shepherd-simulate", "accepted"),
        (f"/shepherd-simulate {DEFAULT} 48 0.123\r\nextra lines", "accepted"),
        ("/shepherd-simulate unknown/mi355x/sglang/8k1k 48", "workload"),
        (f"/shepherd-simulate {DEFAULT} 9999", "concurrency"),
        (f"/shepherd-simulate {DEFAULT} 48 0.0", "usage"),
        (f"/shepherd-simulate {DEFAULT} 48 0.1 extra", "usage"),
        ("/shepherd-simulate-later", "ignored"),
        ("other comment", "ignored"),
    ],
)
def test_simulation_is_one_registered_round_or_nothing(tmp_path, text, answer):
    said = read_event(tmp_path, "simulate", text, comment=True)
    assert said["answer"] == answer
    if answer != "accepted":
        assert said["targets"] == said["shown"] == ""
        return
    assert json.loads(said["targets"]) == [
        {
            "id": "e2e",
            "mode": "round",
            "simulate": {},
            "workload": DEFAULT,
            "concurrency": 48,
            "goal": 0.123 if "0.123" in text else 0.1,
        }
    ]
