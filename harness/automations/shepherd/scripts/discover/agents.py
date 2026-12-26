"""The agents of a discovery run: one fresh headless client per prompt, each in a sandbox of its own, in parallel.

A prompt names its inputs as {IN} and its own directory as {OUT}, and may name more places the caller gives
({CONTRACTS}, ...). What an agent leaves is read without following
links, and its transcript, written by the job where the agent cannot reach, is audited for what it asked for.
"""

import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import stat
import time

from discover import sandbox

MODEL = os.environ.get("DISCOVER_MODEL") or "claude-opus-5-6"
CLIENT = (
    "claude",
    "-p",
    "--model",
    MODEL,
    "--output-format",
    "stream-json",
    "--verbose",
    "--permission-mode",
    "bypassPermissions",
    "--strict-mcp-config",
    "--setting-sources",
    "",
    "--tools",
    "Bash,Read,Glob,Grep,Write,Edit",
    "--no-session-persistence",
)
ANSWER_LIMIT = 20 * 1024 * 1024
# An absolute path in a command: it begins where a word, a quote, "=" or a redirection begins.
PATH = re.compile(r"""(?:^|[\s'"=<>(:,])(/(?:[\w.+@-]+/)*[\w.+@-]*)""")
# A path joined onto a name ('IN + "/capture"') is a part of one, not a place of its own.
JOINED = re.compile(r"""\+\s*(['"])/[^'"\n]*\1""")
NETWORK = re.compile(
    r"\b(curl|wget|ssh|scp|nc|ncat|telnet|pip3? +install|git +(clone|fetch|pull|push))\b|https?://"
)
HARMLESS = (
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/opt",
    "/dev/null",
    "/dev/stdin",
    "/dev/stdout",
    "/proc/self",
)


def settings(directory, model):
    """The client's own variables: the model behind the sandbox's port, nothing remembered and nothing extra sent."""
    named = ("ANTHROPIC_MODEL", "ANTHROPIC_SMALL_FAST_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL")
    named += (
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "ANTHROPIC_DEFAULT_FABLE_MODEL",
    )
    return {
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{sandbox.PORT}",
        "ANTHROPIC_API_KEY": "the-sandbox-has-no-key",
        **dict.fromkeys(named, model),
        "CLAUDE_CONFIG_DIR": str(directory / "home/.claude"),
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_AUTOUPDATER": "1",
        "DISABLE_TELEMETRY": "1",
        # the client refuses to run unasked as the namespace's root unless it is told it is confined
        "IS_SANDBOX": "1",
    }


def left_by(directory, name):
    """The bytes of a file the agent left, or None. A link, a pipe or a device is not followed: the job can read what
    the agent cannot."""
    try:
        held = os.open(directory / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    with os.fdopen(held, "rb") as file:
        found = os.fstat(file.fileno())
        if not stat.S_ISREG(found.st_mode) or found.st_nlink != 1 or found.st_size > ANSWER_LIMIT:
            return None
        return file.read()


def events(transcript):
    for line in transcript.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            yield event


def there(path):
    """Whether a path a command mentions can be a place: ``grep -v /__``, a sed pattern and the end of a joined name
    are not. Below the homes and the mounted disks even a path that is not there is one that was looked for."""
    return path.startswith(("/root", "/home", "/mnt")) or os.path.lexists(path)


def asked_for(name, given, allowed, exists=there):
    """What a tool call named that the sandbox does not give: absolute paths outside ``allowed``, and the network."""
    text = json.dumps(given, ensure_ascii=False) if name != "Bash" else str(given.get("command", ""))
    if name == "Bash":
        paths = [p for p in PATH.findall(JOINED.sub("", text)) if exists(p)]
    elif name in ("Read", "Write", "Edit", "Glob", "Grep"):
        paths = [v for k, v in given.items() if k in ("file_path", "path") and str(v).startswith("/")]
    else:
        return [f"tool {name}"]
    inside = tuple(str(a) for a in allowed) + HARMLESS
    found = [p for p in paths if p != "/" and not any(p == a or p.startswith(a + "/") for a in inside)]
    if name == "Bash":
        found += [match.group(0) for match in NETWORK.finditer(text)]
    return sorted(set(found))


def summary(transcript, allowed):
    """What the job's own record of one agent says."""
    out = {"models": set(), "tools": {}, "outside": [], "result": None, "started_with": None}
    for event in events(transcript):
        if event.get("type") == "system" and event.get("subtype") == "init":
            out["started_with"] = {
                k: event.get(k) for k in ("model", "tools", "mcp_servers", "permissionMode")
            }
        elif event.get("type") == "assistant":
            message = event.get("message") or {}
            if message.get("model") not in (None, "<synthetic>"):
                out["models"].add(message["model"])
            for part in message.get("content") or []:
                if isinstance(part, dict) and part.get("type") == "tool_use":
                    name = part.get("name", "")
                    out["tools"][name] = out["tools"].get(name, 0) + 1
                    if found := asked_for(name, part.get("input") or {}, allowed):
                        out["outside"].append({"tool": name, "asked": found})
        elif event.get("type") == "result":
            kept = ("subtype", "is_error", "num_turns", "duration_ms", "usage", "total_cost_usd")
            out["result"] = {k: event.get(k) for k in kept}
    out["models"] = sorted(out["models"])
    return out


def filled(text, places):
    for name, value in places.items():
        text = text.replace("{" + name + "}", str(value))
    return text


class Changed(Exception):
    """An agent of the run being resumed was given other words or files than this run would give it."""


def digests(files):
    return {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


def finished(record):
    """Whether an agent ended by itself and left its answer: one cut off by the budget or the clock did not."""
    result = record.get("result") or {}
    return record["exit"] == 0 and result.get("is_error") is False and record["answer"] is not None


def mark_finished(logs, name, record, given):
    """What a later run needs to take this agent's answer instead of asking again, beside its transcript."""
    (logs / f"{name}.answer").write_bytes(record["answer"])
    kept = {k: v for k, v in record.items() if k not in ("answer", "reused")}
    said = {"given": digests(given), "record": kept}
    (logs / f"{name}.done.json").write_text(json.dumps(said, ensure_ascii=False, indent=1))


def taken_from(earlier, logs, name, text, given):
    """The record of an agent that finished in the run being resumed, or None where it has to run. It must have been
    given just what it would be given now."""
    marker = earlier / f"{name}.done.json"
    if not marker.is_file():
        return None
    said = json.loads(marker.read_text())
    if (earlier / f"{name}.prompt.txt").read_text() != text or said["given"] != digests(given):
        raise Changed(f"the inputs of agent {name} differ from the run it is taken from")
    shutil.copyfile(earlier / f"{name}.jsonl", logs / f"{name}.jsonl")
    record = said["record"] | {"answer": (earlier / f"{name}.answer").read_bytes(), "reused": True}
    mark_finished(logs, name, record, given)
    return record


def run_agents(
    stage,
    prompts,
    socket_path,
    logs,
    answer,
    seconds,
    parallel=5,
    client=CLIENT,
    model=MODEL,
    places=(),
    given=(),
    earlier=None,
):
    """Run one agent per ``{name: prompt}``. Returns ``{name: record}``; a record's "answer" is the bytes left in
    ``answer`` of the agent's directory, or None. ``given``: ``{name: {file name: bytes}}`` put in that agent's
    directory before it starts. ``earlier``: the logs of the run being resumed; an agent that finished there is not
    asked again."""
    logs.mkdir(parents=True, exist_ok=True)

    def one(name):
        directory = stage.add_agent(name)
        files = dict(given).get(name, {})
        for file, data in files.items():
            (directory / file).write_bytes(data)
            (directory / file).chmod(0o644)
        text = filled(prompts[name], {**dict(places), "IN": stage.inputs, "OUT": directory})
        text += f"\n{{OUT}} in the task is {directory}.\n"
        (logs / f"{name}.prompt.txt").write_text(text)
        if earlier is not None and (record := taken_from(earlier, logs, name, text, files)):
            return record
        env = sandbox.environment(stage, directory, settings(directory, model))
        transcript = logs / f"{name}.jsonl"
        started = time.time()
        code = sandbox.run(stage, directory, socket_path, list(client), env, text, transcript, seconds)
        record = summary(transcript, [stage.inputs, directory, stage.tools])
        record |= {
            "exit": code,
            "seconds": round(time.time() - started),
            "answer": left_by(directory, answer),
        }
        if finished(record):
            mark_finished(logs, name, record, files)
        return record

    with concurrent.futures.ThreadPoolExecutor(parallel) as pool:
        return dict(zip(prompts, pool.map(one, prompts), strict=True))
