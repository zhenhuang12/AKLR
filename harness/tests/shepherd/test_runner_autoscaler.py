import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SHEPHERD = Path(__file__).resolve().parents[2] / "automations/shepherd"
AUTOSCALER = SHEPHERD / "optimize-and-deliver-kernels/runner-autoscaler"


def test_the_node_side_asks_github_for_nothing_and_a_runner_has_a_home_and_an_environment_of_its_own():
    node, card = (AUTOSCALER / "run-node.sh").read_text(), (AUTOSCALER / "run-card.sh").read_text()
    for script in ("run-node.sh", "run-card.sh"):
        assert subprocess.run(["bash", "-n", AUTOSCALER / script]).returncode == 0
    for text in (node, card):
        assert "gh " not in text and "api.github.com" not in text and "generate-jitconfig" not in text
        assert "docker run" not in text and "--privileged" not in text
    assert (
        'mv -n "$file" "$claimed/"' in node and 'rm -rf "$root"\n' in node and 'rm -rf "$claimed"' not in node
    )
    assert 'if busy || [[ -e $root/claim ]]; then rm -f "$root/claim"; idle=0;' in node
    assert 'home=$(mktemp -d "$root/runner.XXXXXX")' in card and "trap 'rm -rf \"$home\"' EXIT" in card
    assert 'env -i PATH=/usr/local/bin:/usr/bin:/bin HOME="$home" SHEPHERD_CARD="$card"' in card
    assert 'ACTIONS_RUNNER_INPUT_JITCONFIG="$jit" ./run.sh' in card and "--jitconfig" not in card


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
    registration = tmp_path / "shepherd-campaign-0a1b2c3d"
    registration.write_text("abc+/=")
    env = {**os.environ, "GH_TOKEN": "a-login", "SSH_AUTH_SOCK": "/an/agent"}
    done = subprocess.run(
        ["bash", AUTOSCALER / "run-card.sh", "3", registration, root], env=env, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    home, card, jit, count = (tmp_path / "seen").read_text().split()
    assert home.startswith(f"{root}/runner.") and not Path(home).exists()
    assert (card, jit) == ("3", "abc+/=") and int(count) <= 8
    assert registration.exists() and registration.read_text() == ""


def test_the_node_the_autoscaler_reads_is_whole_and_its_service_passes_no_credential_on_a_command_line():
    node = json.loads((SHEPHERD / "RESOURCES.md").read_text().split("---\n")[1])["node"]
    for name in ("cards", "count", "cpus", "minutes", "accept_minutes", "idle_minutes"):
        assert isinstance(node[name], int) and node[name] >= 1, name
    unit = (AUTOSCALER / "shepherd-runner-autoscaler.service").read_text()
    assert "EnvironmentFile=%h/.shepherd/runner-autoscaler.env" in unit
    assert "TOKEN" not in unit and "PRIVATE_KEY" not in unit
    assert not (AUTOSCALER / "runner-autoscaler").exists()


@pytest.mark.skipif(shutil.which("go") is None, reason="needs Go")
def test_the_autoscalers_own_tests_pass():
    done = subprocess.run(["go", "test", "./..."], cwd=AUTOSCALER, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
