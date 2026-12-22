"""What the kernel campaign's sandbox allows on this machine. Usage: check_sandbox.py [basic|gpu|claude ...]"""
import json, os, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, "harness/automations/shepherd/scripts")
from kernel import landlock, sandbox
from kernel.sandbox import Sandbox

WORK = Path("/tmp/aklr-kernel-probe")
sandbox.READABLE += [p for p in os.environ.get("EXTRA_READABLE", "").split(":") if p]
failures = []

def check(name, passed, shown=""):
    print(f"{'PASS' if passed else 'FAIL'}  {name}: {str(shown).strip()[-1500:]}", flush=True)
    if not passed:
        failures.append(name)

def sh(box, script, hours=0.2):
    process = box.start(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out, _ = process.communicate(timeout=hours * 3600)
    return process.returncode, out

def basic(box):
    check("Landlock ABI", True, landlock.syscall(landlock.CREATE_RULESET, 0, 0, 1))
    check("identity inside", *(lambda r: (r[0] == 0, r[1]))(sh(box, "id; grep -E 'CapEff|NoNewPrivs' /proc/self/status; echo pid $$")))
    validator = Sandbox(WORK / "validator", {})
    validator.prepare()
    (validator.clone / "result").write_text("private")
    os.makedirs("results", exist_ok=True)
    Path("results/r.json").write_text("private")
    for path in (validator.clone / "result", Path("results/r.json").resolve(), Path(os.environ.get("GITHUB_ENV", "results/r.json"))):
        name = path.name if "result" in str(path) else "the runner's file"
        code, out = sh(box, f"cat {path} > /dev/null; test $? != 0 && ! (echo x >> {path}) 2>/dev/null")
        check(f"{name} can be neither read nor written", code == 0, "refused" if code == 0 else out)
    for path in ("/run/secrets", "/var/run/secrets", "/github/home", "/github/workflow", "/__w/_temp", "/home", "/root"):
        if os.path.isdir(path):
            code, _ = sh(box, f"ls {path}")
            check(f"{path} cannot be listed", code != 0, f"ls ended with {code}")
    code, out = sh(box, "for d in /usr/local/bin /opt /etc /tmp %s; do touch $d/x-probe 2>/dev/null && echo wrote $d; done; true" % sandbox.TOOLS)
    check("no write to system, /tmp and tools", not out, out)

def canary(box):
    """With CANARY in this process, which stands for the worker, in the step's shell and in a sibling."""
    sibling = subprocess.Popen(["sleep", "300"])
    search = "for p in /proc/[0-9]*; do grep -qz ^CANARY=not-a-secret $p/environ 2>/dev/null && echo found; done | wc -l"
    outside = subprocess.run(["bash", "-c", search], capture_output=True, text=True).stdout.strip()
    env = {k: v for k, v in box.env.items() if k != "CANARY"}
    box.env = env
    inside = sh(box, search)[1].strip()
    check("processes whose environment shows the canary", int(outside) >= 3 and inside == "0", f"{outside} outside, {inside} inside")
    for what in ("environ", "mem", "maps", "root/etc/hostname", "cwd/stack.json", "fd/0"):
        targets = {"worker": os.getpid(), "step shell": os.getppid(), "sibling": sibling.pid}
        opened = [n for n, pid in targets.items() if sh(box, f"exec 3< /proc/{pid}/{what}")[0] == 0]
        check(f"/proc/<pid>/{what} of worker, shell, sibling", not opened, f"opened: {opened}")
    code, _ = sh(box, f"kill -9 {sibling.pid}")
    check("signal to a process outside", code != 0 and sibling.poll() is None, f"kill ended with {code}")
    sibling.kill()

def detached(box):
    loop = "setsid nohup bash -c 'while echo >> beats; do sleep 0.1; done' >/dev/null 2>&1 &"
    count = lambda: len(box.read(box.clone / "beats"))
    code, _ = sh(box, loop + " sleep 1")
    time.sleep(0.5); a = count(); time.sleep(1); b = count()
    check("a detached process ends with its command", a > 0 and a == b, f"{a} beats, {b} a second later")
    code, _ = box.run(["bash", "-c", loop + " sleep 100"], hours=2 / 3600)
    time.sleep(0.5); c = count(); time.sleep(1); d = count()
    check("a detached process ends at the time limit", code == 124 and c > b and c == d, f"{c} beats, {d} a second later")

def gpu(box):
    code, out = sh(box, "python3 -c 'import torch; x = torch.randn(4096, 4096, device=\"cuda\"); y = x @ x; print(torch.cuda.device_count(), torch.cuda.get_device_name(0), torch.allclose(y.cpu(), x.cpu() @ x.cpu(), atol=1e-1))'")
    check("torch on the GPU", code == 0 and "True" in out, out)

def claude(box):
    """Claude Code with a stand-in for the model that asks for one Bash command and one Write."""
    target = box.clone / "by_claude"
    url, seen = start_model(target)
    box.env |= {"ANTHROPIC_BASE_URL": url, "ANTHROPIC_API_KEY": "none"}
    code, out = sh(box, "claude --version; timeout 120 claude -p 'go' --model claude-opus-5-5 --dangerously-skip-permissions < /dev/null", 0.05)
    check("claude ends", code == 0, out)
    for result in seen:
        check("a tool of claude", not result.get("is_error"), json.dumps(result["content"]))
    check("claude's files", box.read(box.clone / "from_bash") == "42\n" and box.read(target) == "hello")

def baselines(box):
    code, out = sh(box, "python -c 'import sglang, aiter, kernelforge, aklr; print(sglang.__file__, aiter.__file__, kernelforge.__file__, aklr.__file__)'")
    check("imports", code == 0, out)

def campaign(_):
    """prepare, the stress test, a short loop whose model only says "done", and saving and restoring the state."""
    from kernel import kernel_campaign
    from kernel.kernel_scenario import KernelTarget
    kernel_campaign.LOOP_GRACE_HOURS = 0.02
    url, _ = start_model(None)
    schema = "aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n7168_k768/f4fe9270bb510ecd.json"
    c = kernel_campaign.KernelCampaign(KernelTarget(id="loop", schema=schema, hours=1), [2], url)
    c.logs.mkdir(parents=True, exist_ok=True)
    c.agent.prepare()
    def attempt(name, action):
        try:
            action(); check(name, True)
        except Exception as error:
            check(name, False, error)
    attempt("prepare", c._prepare)
    attempt("driver.py --stress", lambda: c._step("stress testing", ["python", c.workspace / "driver.py", "--stress"], hours=0.3))
    attempt("forge-loop", lambda: c._run_loop(0.12, 0))
    check("the loop started", bool(c.agent.read(c.experiments / "run.json")), f"{len(c._rounds())} rounds, {c._loop_ending()}")
    attempt("save the state", lambda: c._save_state(0.1))
    c.agent.prepare()
    attempt("restore the state", lambda: c._restore(c._find_saved_state()[0]))
    check("the restored task", bool(c.agent.read(c.experiments / "run.json")))
    for log in sorted(c.logs.iterdir()):
        print(f"== {log.name}\n{log.read_text()[-5000:]}", flush=True)

def start_model(target):
    """target: the file to ask for, or None for a model that calls no tool."""
    seen = []
    calls = [("Bash", {"command": "echo $((6*7)) > from_bash; cat from_bash; echo TMPDIR=$TMPDIR", "description": "x"}),
             ("Write", {"file_path": str(target), "content": "hello"})] if target else []
    class Model(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            results = [c for m in body["messages"] if isinstance(m["content"], list) for c in m["content"] if c.get("type") == "tool_result"]
            seen[:] = results
            blocks = [{"type": "text", "text": "done"}]
            if body.get("tools") and len(results) < len(calls):
                name, arguments = calls[len(results)]
                blocks = [{"type": "tool_use", "id": f"toolu_{len(results)}", "name": name, "input": arguments}]
            stop = "tool_use" if blocks[0]["type"] == "tool_use" else "end_turn"
            message = {"id": "msg_1", "type": "message", "role": "assistant", "model": body["model"], "content": [], "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 1}}
            block = blocks[0]
            if stop == "tool_use":
                start, delta = {**block, "input": {}}, {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
            else:
                start, delta = {"type": "text", "text": ""}, {"type": "text_delta", "text": block["text"]}
            events = [{"type": "message_start", "message": message}, {"type": "content_block_start", "index": 0, "content_block": start},
                      {"type": "content_block_delta", "index": 0, "delta": delta}, {"type": "content_block_stop", "index": 0},
                      {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None}, "usage": {"output_tokens": 1}}, {"type": "message_stop"}]
            self.send_response(200)
            if body.get("stream"):
                self.send_header("content-type", "text/event-stream"); self.end_headers()
                for e in events:
                    self.wfile.write(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode())
            else:
                self.send_header("content-type", "application/json"); self.end_headers()
                self.wfile.write(json.dumps({**message, "content": blocks, "stop_reason": stop}).encode())
        def log_message(self, *a): pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}", seen

box = Sandbox(WORK / "agent", json.loads(os.environ.get("BOX_ENV", "{}")))
box.prepare()
for name in sys.argv[1:]:
    print(f"== {name}", flush=True)
    globals()[name](box)
print("failures:", failures)
sys.exit(bool(failures))
