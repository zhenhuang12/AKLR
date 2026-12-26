"""How a discovery run's agents are started, what is taken from them and what their transcripts are audited for."""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "automations/shepherd/scripts"))

from discover import agents, sandbox

ALLOWED = ["/stage/in", "/stage/work/g1"]


@pytest.mark.parametrize(
    "tool, given, found",
    [
        (
            "Bash",
            {"command": "cd /stage/in/evidence && python3 -c 'open(\"/stage/work/g1/a\")' >/dev/null"},
            [],
        ),
        (
            "Bash",
            {"command": "cat /root/.claude/CLAUDE.md; ls /stage/work/g2"},
            ["/root/.claude/CLAUDE.md", "/stage/work/g2"],
        ),
        ("Bash", {"command": "grep -r x '/mnt/memory' 2>/stage/work/g1/err"}, ["/mnt/memory"]),
        ("Bash", {"command": "curl -s https://example.com"}, ["curl", "https://"]),
        ("Bash", {"command": "awk '{print $1/$2}' f; echo a // b"}, []),
        ("Bash", {"command": 'python3 -c \'sys.path.append(IN + "/check"); open(IN+"/aklr_tree")\''}, []),
        ("Bash", {"command": 'python3 -c \'open("/root" + "/x")\''}, ["/root"]),
        ("Read", {"file_path": "/stage/in/TASK.md"}, []),
        ("Read", {"file_path": "/stage/in2/TASK.md"}, ["/stage/in2/TASK.md"]),
        ("Grep", {"pattern": "/root/", "path": "/stage/in/sglang"}, []),
        ("Write", {"file_path": "/var/tmp/x", "content": "/etc/passwd"}, ["/var/tmp/x"]),
        ("WebFetch", {"url": "https://example.com"}, ["tool WebFetch"]),
    ],
)
def test_what_a_tool_call_asked_for_outside_the_sandbox(tool, given, found):
    assert agents.asked_for(tool, given, ALLOWED, exists=lambda path: True) == found


def test_a_mention_of_nothing_there_is_not_an_access(tmp_path):
    held = tmp_path / "held"
    held.write_text("")
    command = f"grep -v '/__' f | sed -n '/Rules/p;/impls/,$p'; cat {held} /nowhere/x /root/none /mnt/none"
    assert agents.asked_for("Bash", {"command": command}, ALLOWED) == sorted(
        [str(held), "/root/none", "/mnt/none"]
    )


def test_a_file_is_taken_from_an_agent_only_as_itself(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("key")
    (tmp_path / "out").mkdir()
    out = tmp_path / "out"
    (out / "answers.json").symlink_to(secret)
    assert agents.left_by(out, "answers.json") is None
    (out / "answers.json").unlink()
    os.link(secret, out / "answers.json")
    assert agents.left_by(out, "answers.json") is None
    (out / "answers.json").unlink()
    os.mkfifo(out / "answers.json")
    assert agents.left_by(out, "answers.json") is None
    (out / "answers.json").unlink()
    assert agents.left_by(out, "answers.json") is None
    (out / "answers.json").write_text("{}")
    assert agents.left_by(out, "answers.json") == b"{}"


CLIENT = """
import json, os, pathlib, sys
prompt = sys.stdin.read()
here = pathlib.Path.cwd()
say = lambda event: print(json.dumps(event), flush=True)
say({"type": "system", "subtype": "init", "model": os.environ["ANTHROPIC_MODEL"], "tools": ["Bash"],
     "mcp_servers": [], "permissionMode": "bypassPermissions"})
say({"type": "assistant", "message": {"model": os.environ["ANTHROPIC_MODEL"], "content": [
    {"type": "tool_use", "name": "Bash", "input": {"command": "ls /root " + str(here)}}]}})
(here / "answers.json").write_text(json.dumps({"prompt": prompt, "key": os.environ["ANTHROPIC_API_KEY"]}))
say({"type": "result", "subtype": "success", "is_error": False, "num_turns": 1, "usage": {"output_tokens": 1}})
"""


def test_each_agent_has_its_own_directory_and_prompt(tmp_path):
    stage = sandbox.Stage()
    try:
        probe = stage.add_agent("probe")
        log = stage.root / "probe.log"
        env = sandbox.environment(stage, probe)
        if sandbox.run(stage, probe, stage.root / "none.sock", ["true"], env, "", log, 60):
            pytest.skip(f"no sandbox on this machine: {log.read_text()[-300:]}")
        command = [sys.executable, "-c", CLIENT]
        prompts = {"g1": "read {IN}/TASK.md, write {OUT}/answers.json", "g2": "{OUT}"}
        out = agents.run_agents(
            stage, prompts, stage.root / "none.sock", tmp_path / "logs", "answers.json", 120, client=command
        )
        said = json.loads(out["g1"]["answer"])
        first, rest = said["prompt"].split("\n", 1)
        assert first == f"read {stage.inputs}/TASK.md, write {stage.work}/g1/answers.json"
        assert f"{{OUT}} in the task is {stage.work}/g1" in rest
        assert said["key"] == "the-sandbox-has-no-key"
        assert json.loads(out["g2"]["answer"])["prompt"].startswith(f"{stage.work}/g2\n")
        assert out["g1"]["exit"] == 0 and out["g1"]["models"] == [agents.MODEL]
        assert out["g1"]["outside"] == [{"tool": "Bash", "asked": ["/root"]}]
        assert out["g1"]["result"]["subtype"] == "success" and out["g1"]["tools"] == {"Bash": 1}
        assert (tmp_path / "logs/g1.jsonl").is_file() and (tmp_path / "logs/g1.prompt.txt").is_file()
    finally:
        stage.remove()
