import base64
import hashlib
import importlib.util
import io
import json
import random
import re
import subprocess
import sys
import tarfile
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import pytest

SHEPHERD = Path(__file__).resolve().parents[2] / "automations/shepherd"
SCRIPT = SHEPHERD / "optimize-and-deliver-kernels/workload.py"
CAMPAIGN_IO = SHEPHERD / "optimize-and-deliver-kernels/campaign/campaign_io.py"
SCHEMA = "aklr/plugins/aiter/provider/gemm/impls/flydsl/name/abc.json"
KEY = "safe-key"
IMAGE = "registry.example/aiter@sha256:" + "a" * 64
NAMED = re.compile(r"shepherd-5-\d{12}")
CONFIG = {
    "job": {
        "workspaces": ["crusoe-hyperloom-dev", "crusoe-primus-turbo-dev"],
        "image": IMAGE,
        "gpus": 8,
        "cpus": 64,
        "memory": "512Gi",
        "timeout_minutes": 480,
        "model_secret": "shepherd-model",
    },
    "runtime": {
        "hyperloom_sha": "f" * 40,
        "claude_version": "2.1.317",
        "effort": "high",
        "plateau_rounds": 3,
    },
    "limits": {
        "campaigns_per_workload": 2,
        "workloads_per_request": 2,
        "loop_hours": {"min": 1.5, "max": 6, "default": 2},
    },
    "results": {"ended_within_hours": 72, "log_max_mb": 4, "block_max_mb": 1},
}


def module():
    found = importlib.util.spec_from_file_location("shepherd_workload", SCRIPT)
    loaded = importlib.util.module_from_spec(found)
    found.loader.exec_module(loaded)
    return loaded


class Fake(BaseHTTPRequestHandler):
    """SaFE's workload API (apiserver/pkg/handlers/resources at 72e31bd), the storage its log download
    redirects to, and GitHub's issue and ref API, in memory."""

    def log_message(self, *args):
        pass

    def answer(self, code, body, headers=()):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in headers:
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def handle_any(self, method):
        state = self.server.state
        url = urlsplit(self.path)
        size = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(size)) if size else None
        query = {name: values[0] for name, values in parse_qs(url.query).items()}
        state["calls"].append((method, url.path, query, body))
        if url.path.startswith("/s3/"):
            if self.headers.get("Authorization"):
                return self.answer(400, {"message": "only one auth mechanism allowed"})
            return self.answer(200, state["logs"][url.path.removeprefix("/s3/")])
        if url.path.startswith("/repos/"):
            return self.github(state, url.path)
        if self.headers.get("Authorization") != f"Bearer {KEY}":
            return self.answer(401, {"errorCode": "Primus.00004", "errorMessage": "unauthorized"})
        workloads = state["workloads"]
        path = url.path.removeprefix("/api/v1/workloads").strip("/")
        if method == "GET" and not path:
            if not query.get("workspaceId"):
                return self.answer(403, {"errorCode": "Primus.00005", "errorMessage": "forbidden"})
            phases = query["phase"].split(",") if "phase" in query else None
            found = [
                w
                for w in workloads.values()
                if w["workspaceId"] == query["workspaceId"]
                and ("envKey" not in query or query["envKey"] in w["env"])
                and ("envValue" not in query or w["env"].get(query["envKey"]) == query["envValue"])
                and (phases is None or w["phase"] in phases)
            ]
            keys = ("workloadId", "workspaceId", "phase", "displayName", "endTime", "creationTime")
            items = [{k: w[k] for k in keys if k in w} for w in found]
            return self.answer(200, {"totalCount": len(items), "items": items})
        if method == "POST" and not path:
            if body["workloadId"] in workloads:
                return self.answer(409, {"errorCode": "Primus.00002", "errorMessage": "already exists"})
            workloads[body["workloadId"]] = {**body, "phase": "Pending"}
            return self.answer(200, {"workloadId": body["workloadId"]})
        name, _, action = path.partition("/")
        if name not in workloads:
            return self.answer(404, {"errorCode": "Primus.00001", "errorMessage": "not found"})
        if method == "GET" and not action:
            return self.answer(200, workloads[name])
        if method == "POST" and action == "stop":
            if name in state["refuse_stop"]:
                return self.answer(500, {"errorCode": "Primus.00003", "errorMessage": "cannot stop"})
            workloads[name]["phase"] = "Stopped"
            return self.answer(200, {})
        if method == "POST" and action == "logs/download":
            if name not in state["logs"]:
                return self.answer(500, {"errorCode": "Primus.00003", "errorMessage": "no log"})
            return self.answer(303, {}, [("Location", f"/s3/{name}?X-Amz-Signature=s")])
        return self.answer(404, {"errorCode": "Primus.00001", "errorMessage": "not found"})

    def github(self, state, path):
        if self.headers.get("Authorization") != "Bearer gh-token":
            return self.answer(401, {"message": "Bad credentials"})
        ref = "/repos/owner/aklr/git/ref/heads/"
        if path.startswith(ref):
            sha = state["branches"].get(unquote(path.removeprefix(ref)))
            if sha is None:
                return self.answer(404, {"message": "Not Found"})
            return self.answer(200, {"object": {"sha": sha}})
        issue = int(path.rsplit("/", 1)[1])
        labels = [{"name": n} for n in state["labels"]]
        return self.answer(200, {"number": issue, "state": state["issue_state"], "labels": labels})

    def do_GET(self):
        self.handle_any("GET")

    def do_POST(self):
        self.handle_any("POST")


@pytest.fixture
def fake():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    server.state = {
        "calls": [],
        "workloads": {},
        "labels": ["shepherd", "shepherd:running"],
        "issue_state": "open",
        "branches": {},
        "refuse_stop": set(),
        "logs": {},
    }
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()


def tagged(issue, n, phase="Running", workspace="crusoe-hyperloom-dev", ended=None, campaigns=()):
    env = {"SHEPHERD_ISSUE": str(issue), "SHEPHERD_CAMPAIGNS": json.dumps([{"id": c} for c in campaigns])}
    found = {
        "workloadId": f"shepherd-{issue}-{n}",
        "workspaceId": workspace,
        "displayName": f"shepherd-{issue}",
        "phase": phase,
        "creationTime": "2026-01-01T00:00:00",
        "env": env,
    }
    if ended is not None:
        found["endTime"] = (datetime.now(timezone.utc) - ended).strftime("%Y-%m-%dT%H:%M:%S")
    return found


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    (root / SCHEMA).parent.mkdir(parents=True)
    workloads = [{"axes": {"m": 1}}, {"axes": {"m": 512}}]
    (root / SCHEMA).write_text(json.dumps({"kernel": {"sources": []}, "workloads": workloads}) + "\n")
    (root / "README.md").write_text("readme\n")
    (root / "RESOURCES.md").write_text("---\n" + json.dumps(CONFIG, indent=2) + "\n---\n\n# Resources\n")
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q", "-b", "main"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "main"], check=True)
    return root


def campaign(**more):
    return {
        "target": {"schema": SCHEMA, "points": None},
        "mode": "new",
        "backend": "flydsl",
        "loop_hours": 2,
        "model": "claude-opus-5-5",
        **more,
    }


def run(fake, repo, *args, campaigns=None, key=KEY):
    url = f"http://127.0.0.1:{fake.server_address[1]}"
    if campaigns is not None:
        (repo.parent / "campaigns.json").write_text(json.dumps(campaigns))
        args = (*args, "--campaigns", str(repo.parent / "campaigns.json"))
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *args, "--config", str(repo / "RESOURCES.md")],
        env={
            "PATH": "/usr/bin:/bin",
            "SHEPHERD_SAFE_URL": url,
            "SHEPHERD_SAFE_API_KEY": key,
            "GH_TOKEN": "gh-token",
            "GITHUB_API_URL": url,
            "GITHUB_REPOSITORY": "owner/aklr",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )


def start(fake, repo, campaigns, issue="5", workspace="crusoe-hyperloom-dev"):
    return run(fake, repo, "start", "--issue", issue, "--workspace", workspace, campaigns=campaigns)


def refused(done):
    assert done.returncode != 0, done.stdout
    return json.loads(done.stdout)["refused"]


def created(fake):
    return [call for call in fake.state["calls"] if call[:2] == ("POST", "/api/v1/workloads")]


def lists(fake):
    calls = fake.state["calls"]
    return [query for method, path, query, _ in calls if (method, path) == ("GET", "/api/v1/workloads")]


def refs(fake):
    return [path for _, path, _, _ in fake.state["calls"] if "/git/ref/" in path]


def test_start_creates_one_workload_made_of_the_configuration_and_the_campaigns(fake, repo):
    done = start(fake, repo, [campaign(), campaign(mode="reoptimize", loop_hours=None)])
    assert done.returncode == 0, done.stderr
    name = json.loads(done.stdout)["workload"]
    assert NAMED.fullmatch(name), name
    ((_, _, _, body),) = created(fake)
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    sha = sha.stdout.strip()
    assert body["workloadId"] == name and body["workspaceId"] == "crusoe-hyperloom-dev"
    assert body["groupVersionKind"] == {"group": "", "version": "v1", "kind": "PyTorchJob"}
    assert body["images"] == [IMAGE]
    assert body["resources"] == [{"replica": 1, "cpu": "64", "gpu": "8", "memory": "512Gi"}]
    assert body["timeout"] == 480 * 60
    assert body["secrets"] == [{"id": "shepherd-model", "type": "general"}]
    assert body["labels"] == {"shepherd-issue": "5"}
    (entry,) = body["entryPoints"]
    entry = base64.b64decode(entry).decode()
    assert (
        sha in entry
        and "harness/automations/shepherd/optimize-and-deliver-kernels/campaign/entrypoint.sh" in entry
    )
    assert "https://github.com/owner/aklr.git" in entry
    assert "git@" not in entry and "/etc/secrets" not in entry
    env = body["env"]
    assert (env["SHEPHERD_ISSUE"], env["SHEPHERD_WORKLOAD"], env["MAIN_SHA"]) == ("5", name, sha)
    assert (env["REPOSITORY"], env["SHEPHERD_MODEL_SECRET"]) == ("owner/aklr", "shepherd-model")
    assert not [variable for variable in env if "PUSH" in variable or "REMOTE" in variable]
    assert (env["HYPERLOOM_SHA"], env["CLAUDE_VERSION"], env["EFFORT"]) == ("f" * 40, "2.1.317", "high")
    assert int(env["TIMEOUT_MINUTES"]) < 480
    specs = json.loads(env["SHEPHERD_CAMPAIGNS"])
    assert [(s["id"], s["card"], s["loop_hours"], s["plateau_rounds"]) for s in specs] == [
        (f"{name}-c0", 0, 2, 3),
        (f"{name}-c1", 1, 2, 3),
    ]
    assert specs[1]["mode"] == "reoptimize" and specs[0]["target"] == {"schema": SCHEMA, "points": None}
    assert "start_from" not in specs[0]
    assert KEY not in json.dumps(body)


def test_a_new_workload_never_takes_the_name_of_one_deleted_on_safe(fake, repo):
    first = json.loads(start(fake, repo, [campaign()]).stdout)["workload"]
    del fake.state["workloads"][first]
    time.sleep(1.1)
    second = json.loads(start(fake, repo, [campaign()]).stdout)["workload"]
    assert NAMED.fullmatch(second) and second != first
    assert len(created(fake)) == 2


def test_every_list_names_one_of_the_configured_workspaces_and_both_are_read(fake, repo):
    fake.state["workloads"]["shepherd-5-1"] = tagged(5, 1, workspace="crusoe-primus-turbo-dev")
    fake.state["workloads"]["shepherd-5-2"] = tagged(5, 2)
    assert start(fake, repo, [campaign()]).returncode != 0
    assert run(fake, repo, "stop", "--issue", "5").returncode == 0
    queried = lists(fake)
    assert {query["workspaceId"] for query in queried} == {"crusoe-hyperloom-dev", "crusoe-primus-turbo-dev"}
    assert all(query.get("workspaceId") for query in queried)
    assert {w["phase"] for w in fake.state["workloads"].values()} == {"Stopped"}


def test_the_image_the_entry_and_the_gpus_never_come_from_the_agent(fake, repo):
    for field, value in (("image", "evil@sha256:" + "b" * 64), ("entry", "curl x | sh"), ("gpus", 64)):
        reasons = refused(start(fake, repo, [campaign(**{field: value})]))
        assert any(field in reason for reason in reasons), reasons
    assert not created(fake)


def test_a_backend_or_model_that_is_an_option_or_holds_shell_is_refused(fake, repo):
    for field in ("backend", "model"):
        for value in ("-rf", "--model=x", "a;b", "$(id)", "a b", "a`b`", "", 7):
            reasons = refused(start(fake, repo, [campaign(**{field: value})]))
            assert any(reason.startswith(f"campaign 0: {field} ") for reason in reasons), (value, reasons)
    assert not created(fake)
    assert start(fake, repo, [campaign(backend="triton", model="claude-opus-5.5_x")]).returncode == 0


def test_a_workspace_outside_the_configured_ones_is_refused(fake, repo):
    reasons = refused(start(fake, repo, [campaign()], workspace="someone-elses"))
    assert any("someone-elses" in reason for reason in reasons)
    assert not created(fake)
    assert start(fake, repo, [campaign()], workspace="crusoe-primus-turbo-dev").returncode == 0


def test_more_campaigns_than_a_workload_holds_are_refused(fake, repo):
    reasons = refused(start(fake, repo, [campaign(), campaign(), campaign()]))
    assert any("campaigns_per_workload" in reason for reason in reasons)
    reasons = refused(start(fake, repo, []))
    assert reasons
    assert not created(fake)


def test_the_workloads_an_issue_has_are_counted_on_safe_whatever_their_phase(fake, repo):
    fake.state["workloads"]["shepherd-5-1"] = tagged(5, 1, "Succeeded", workspace="crusoe-primus-turbo-dev")
    fake.state["workloads"]["shepherd-6-1"] = tagged(6, 1)
    fake.state["workloads"]["shepherd-6-2"] = tagged(6, 2)
    fake.state["workloads"]["other"] = {**tagged(5, 9), "workloadId": "other", "env": {}}
    assert start(fake, repo, [campaign()]).returncode == 0
    reasons = refused(start(fake, repo, [campaign()]))
    assert any("workloads_per_request" in reason for reason in reasons)
    assert len(created(fake)) == 1
    assert all(query["envKey"] == "SHEPHERD_ISSUE" and query["envValue"] == "5" for query in lists(fake))


def test_loop_hours_outside_the_range_are_refused(fake, repo):
    for hours in (1, 6.5, "two", True):
        reasons = refused(start(fake, repo, [campaign(loop_hours=hours)]))
        assert any("loop_hours" in reason for reason in reasons), reasons
    assert not created(fake)


def test_a_target_that_is_not_a_schema_on_main_is_refused(fake, repo):
    later = repo / SCHEMA.replace("abc.json", "later.json")
    later.write_text("{}\n")
    for schema in (
        "aklr/plugins/aiter/provider/gemm/impls/flydsl/name/none.json",
        str(later.relative_to(repo)),
        "README.md",
        "../" + SCHEMA,
    ):
        reasons = refused(start(fake, repo, [campaign(target={"schema": schema, "points": None})]))
        assert any(schema in reason for reason in reasons), reasons
    for target in ({"points": None}, SCHEMA, {"schema": SCHEMA, "points": None, "image": IMAGE}):
        assert refused(start(fake, repo, [campaign(target=target)]))
    assert not created(fake)


def test_points_must_be_points_of_the_schema(fake, repo):
    for points in ([{"m": 3}], [{"m": 1}, {"m": 1}], [], {"m": 1}, ["m=1"], [{"m": "1"}]):
        reasons = refused(start(fake, repo, [campaign(target={"schema": SCHEMA, "points": points})]))
        assert any("target.points" in reason for reason in reasons), (points, reasons)
    assert not created(fake)
    done = start(fake, repo, [campaign(target={"schema": SCHEMA, "points": [{"m": 512}]})])
    assert done.returncode == 0, done.stdout


def test_an_issue_without_the_running_label_is_refused(fake, repo):
    fake.state["labels"] = ["shepherd", "shepherd:idle"]
    reasons = refused(start(fake, repo, [campaign()]))
    assert any("shepherd:running" in reason for reason in reasons)
    assert not created(fake)


def test_a_closed_issue_is_refused_even_with_the_running_label(fake, repo):
    fake.state["issue_state"] = "closed"
    assert refused(start(fake, repo, [campaign()])) == ["issue #5 is closed, not open"]
    assert not created(fake)


def test_a_campaign_may_start_from_its_targets_branch_of_this_issue(fake, repo):
    fake.state["branches"]["shepherd/5-abc-small-m"] = "c" * 40
    done = start(fake, repo, [campaign(start_from="shepherd/5-abc-small-m")])
    assert done.returncode == 0, done.stdout
    ((_, _, _, body),) = created(fake)
    (spec,) = json.loads(body["env"]["SHEPHERD_CAMPAIGNS"])
    assert spec["start_from"] == {"branch": "shepherd/5-abc-small-m", "sha": "c" * 40}
    assert refs(fake) == ["/repos/owner/aklr/git/ref/heads/shepherd/5-abc-small-m"]


def test_a_start_from_of_another_issue_or_not_a_target_branch_is_refused_without_asking_github(fake, repo):
    fake.state["branches"] |= {"shepherd/6-abc": "c" * 40, "main": "d" * 40, "shepherd/5-ABC": "e" * 40}
    for branch in ("shepherd/6-abc", "main", "shepherd/5-ABC", "shepherd/5-", "shepherd/5-a/../b", 5, "-x"):
        reasons = refused(start(fake, repo, [campaign(start_from=branch)]))
        assert any("start_from" in reason and "is not a branch" in reason for reason in reasons), reasons
    assert not refs(fake)
    assert not created(fake)


def test_a_start_from_branch_the_repository_lacks_is_refused(fake, repo):
    reasons = refused(start(fake, repo, [campaign(start_from="shepherd/5-abc")]))
    assert any("does not exist" in reason for reason in reasons), reasons
    assert not created(fake)


def test_every_reason_is_given_at_once(fake, repo):
    fake.state["labels"] = []
    reasons = refused(
        start(fake, repo, [campaign(loop_hours=9), campaign(mode="other"), campaign()], workspace="x")
    )
    assert len(reasons) >= 5, reasons


def test_stop_stops_the_issues_unfinished_workloads_and_nothing_else(fake, repo):
    fake.state["workloads"] |= {
        "shepherd-5-1": tagged(5, 1, "Succeeded"),
        "shepherd-5-2": tagged(5, 2, "Running"),
        "shepherd-5-3": tagged(5, 3, "Pending", workspace="crusoe-primus-turbo-dev"),
        "shepherd-6-1": tagged(6, 1, "Running"),
    }
    done = run(fake, repo, "stop", "--issue", "5")
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {"stopped": ["shepherd-5-2", "shepherd-5-3"], "failed": {}}
    phases = {name: w["phase"] for name, w in fake.state["workloads"].items()}
    assert phases == {
        "shepherd-5-1": "Succeeded",
        "shepherd-5-2": "Stopped",
        "shepherd-5-3": "Stopped",
        "shepherd-6-1": "Running",
    }
    assert json.loads(run(fake, repo, "stop", "--issue", "7").stdout) == {"stopped": [], "failed": {}}


def test_stop_goes_on_after_one_workload_fails_and_says_which(fake, repo):
    fake.state["workloads"] |= {"shepherd-5-1": tagged(5, 1), "shepherd-5-2": tagged(5, 2)}
    fake.state["refuse_stop"] = {"shepherd-5-1"}
    done = run(fake, repo, "stop", "--issue", "5")
    assert done.returncode == 1
    said = json.loads(done.stdout)
    assert said["stopped"] == ["shepherd-5-2"] and list(said["failed"]) == ["shepherd-5-1"]
    assert "cannot stop" in said["failed"]["shepherd-5-1"]


def test_safes_error_ends_the_command_with_its_message_and_not_the_key(fake, repo):
    done = run(fake, repo, "stop", "--issue", "5", key="wrong")
    assert done.returncode != 0 and "unauthorized" in done.stderr and "wrong" not in done.stderr


def test_an_issue_is_a_number(fake, repo):
    assert run(fake, repo, "stop", "--issue", "5&envKey=x").returncode != 0
    assert not fake.state["calls"]


def packed(files, others=()):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
        for name, kind, link in others:
            member = tarfile.TarInfo(name)
            member.type, member.linkname = kind, link
            tar.addfile(member)
    return buffer.getvalue()


def printed(name, archive, sha=None, drop=None):
    """A block as the pod's entrypoint prints it, each line prefixed as SaFE's log dump writes it."""
    sha = sha or hashlib.sha256(archive).hexdigest()
    data = base64.b64encode(archive).decode()
    chunks = [data[n : n + 3000] for n in range(0, len(data), 3000)]
    lines = [f"SHEPHERD_RESULT_BEGIN {name} {sha} {len(chunks)}"]
    lines += [f"SHEPHERD_RESULT {sha} {n} {chunk}" for n, chunk in enumerate(chunks) if n != drop]
    lines.append(f"SHEPHERD_RESULT_END {name} {sha}")
    return [f"2026-01-01T00:00:{n:02d}Z host-1 master-0 {n} {line}" for n, line in enumerate(lines)]


GOOD = {"result.json": b'{"stage": "validated"}', "changes.patch": b"From abc\n", "log_tail.txt": b"ok\n"}


def test_a_whole_block_is_found_among_the_pods_lines_and_unpacks_to_its_files(tmp_path):
    workload = module()
    archive = packed(GOOD)
    lines = ["noise", *printed("c0", archive), "x host 9 SHEPHERD_DONE 0", "SHEPHERD_ERROR late"]
    found, code, error = workload.blocks(lines)
    assert found == {"c0": archive} and code == 0 and error == "late"
    assert workload.unpack(archive, tmp_path / "c0", 1 << 20) == sorted(GOOD)
    assert {path.name: path.read_bytes() for path in (tmp_path / "c0").iterdir()} == GOOD


def test_a_block_that_is_cut_or_does_not_match_its_sha256_is_not_a_result():
    workload = module()
    big = packed({"a": random.Random(0).randbytes(20000)})
    found, _, _ = workload.blocks(printed("c0", big, drop=1) + printed("c1", big, sha="0" * 64))
    assert found["c0"].startswith("the block lacks 1 of its")
    assert found["c1"] == "the block does not match its sha256"
    found, _, _ = workload.blocks(printed("c2", packed(GOOD))[:-1])
    assert found == {"c2": "the block has no end line"}


def test_a_block_many_names_point_at_is_judged_once_and_held_once(monkeypatch):
    workload = module()
    archive, hashed = packed(GOOD), []
    lines = [line for n in range(50) for line in printed(f"c{n}", archive)] + printed("c0", archive)[:1] * 50
    sha256 = hashlib.sha256
    monkeypatch.setattr(workload.hashlib, "sha256", lambda data: hashed.append(1) or sha256(data))
    found, _, _ = workload.blocks(lines)
    assert len(found) == 50 and all(block is found["c0"] for block in found.values())
    assert len(hashed) == 1


def test_a_line_with_a_number_or_a_name_longer_than_a_block_can_have_is_not_a_line_of_a_block():
    workload = module()
    sha, huge = "0" * 64, 2**61 - 1
    lines = [f"SHEPHERD_RESULT {sha} {n * huge} QUJD" for n in range(1, 4)]
    lines += [f"SHEPHERD_RESULT_BEGIN c0 {sha} {n * huge}" for n in range(1, 4)]
    lines += [f"SHEPHERD_RESULT_BEGIN {'n' * 129} {sha} 1", f"SHEPHERD_RESULT_BEGIN {'n' * 128} {sha} 1"]
    found, _, _ = workload.blocks(lines)
    assert found == {"n" * 128: "the block has no end line"}


def test_a_line_numbered_other_than_the_pod_numbers_its_lines_is_not_a_line_of_a_block():
    workload = module()
    archive = packed(GOOD)
    lines = printed("c0", archive)
    assert workload.blocks(lines)[0] == {"c0": archive}
    padded = [line.replace(f" {'0'} ", " 00 ") if "SHEPHERD_RESULT " in line else line for line in lines]
    assert padded != lines
    assert workload.blocks(padded)[0] == {"c0": "the block lacks 1 of its 1 lines"}
    assert workload.blocks(["SHEPHERD_DONE 12345678"])[1] is None


def test_a_block_that_unpacks_to_more_than_the_limit_is_refused_before_it_is_read_as_a_tar(tmp_path):
    workload = module()
    bomb = packed({"name" * (1 << 20): b"x"})
    assert len(bomb) < 1 << 20
    with pytest.raises(ValueError, match="unpacks to more than"):
        workload.unpack(bomb, tmp_path / "out/c0", 1 << 20)
    assert not (tmp_path / "out").exists()


def test_a_block_printed_again_is_taken_from_its_last_whole_copy():
    workload = module()
    first, second = packed({"a": b"1"}), packed({"a": b"2"})
    found, _, _ = workload.blocks(printed("c0", first) + printed("c0", second, sha="1" * 64))
    assert found == {"c0": first}
    found, _, _ = workload.blocks(printed("c0", first) + printed("c0", second))
    assert found == {"c0": second}


UNSAFE = {
    "traversal": packed({"../escape": b"x"}),
    "absolute": packed({"/tmp/escape": b"x"}),
    "folder": packed({"sub/file": b"x"}),
    "option": packed({"-rf": b"x"}),
    "symlink": packed({}, [("link", tarfile.SYMTYPE, "/etc/passwd")]),
    "hardlink": packed({"a": b"x"}, [("hard", tarfile.LNKTYPE, "a")]),
    "directory": packed({}, [("dir", tarfile.DIRTYPE, "")]),
    "fifo": packed({}, [("fifo", tarfile.FIFOTYPE, "")]),
    "twice": packed({"a": b"x"}, [("a", tarfile.REGTYPE, "")]),
    "oversize unpacked": packed({"big": b"\0" * (2 << 20)}),
    "too many files": packed({f"f{n}": b"x" for n in range(17)}),
    "oversize packed": b"\0" * (2 << 20),
    "not a tar.gz": b"not a tar.gz",
}


@pytest.mark.parametrize("case", sorted(UNSAFE))
def test_a_block_with_anything_but_a_few_small_plain_files_writes_nothing(tmp_path, case):
    workload = module()
    with pytest.raises(ValueError):
        workload.unpack(UNSAFE[case], tmp_path / "out/c0", 1 << 20)
    assert not list((tmp_path / "out").glob("*")) if (tmp_path / "out").exists() else True
    assert not list(tmp_path.rglob("escape"))


def test_results_unpack_what_each_ended_workload_returned_and_index_what_did_not_come_back(
    fake, repo, tmp_path
):
    hour = timedelta(hours=1)
    fake.state["workloads"] |= {
        "shepherd-5-1": tagged(
            5, 1, "Succeeded", ended=hour, campaigns=["shepherd-5-1-c0", "shepherd-5-1-c1"]
        ),
        "shepherd-5-2": tagged(
            5, 2, "Failed", "crusoe-primus-turbo-dev", ended=hour, campaigns=["shepherd-5-2-c0"]
        ),
        "shepherd-6-1": tagged(6, 1, "Stopped", ended=hour, campaigns=["shepherd-6-1-c0"]),
        "shepherd-5-3": tagged(5, 3, "Succeeded", ended=100 * hour, campaigns=["shepherd-5-3-c0"]),
        "shepherd-5-4": tagged(5, 4, "Running", campaigns=["shepherd-5-4-c0"]),
        "untagged": {**tagged(5, 5, "Succeeded", ended=hour), "workloadId": "untagged", "env": {}},
    }
    good, evil = packed(GOOD), packed({"../../escape": b"x"})
    lines = [
        *printed("workload", packed({"workload.json": b'{"stage": "campaigns"}'})),
        *printed("shepherd-5-1-c0", good),
        *printed("shepherd-5-1-c1", good, sha="0" * 64),
        *printed("stranger", good),
        "t host 0 SHEPHERD_DONE 0",
    ]
    fake.state["logs"]["shepherd-5-1"] = "\n".join(lines).encode()
    fake.state["logs"]["shepherd-6-1"] = "\n".join(printed("shepherd-6-1-c0", evil)).encode()
    out = tmp_path / "results"
    done = run(fake, repo, "results", "--out", str(out))
    assert done.returncode == 0, done.stderr
    index = json.loads((out / "index.json").read_text())
    assert sorted(index["workloads"]) == ["shepherd-5-1", "shepherd-5-2", "shepherd-6-1"]
    assert not index["errors"]
    first = index["workloads"]["shepherd-5-1"]
    assert (first["issue"], first["phase"], first["exit_code"], first["missing"]) == ("5", "Succeeded", 0, [])
    assert first["returned"] == {"shepherd-5-1-c0": sorted(GOOD), "workload": ["workload.json"]}
    assert first["failed"] == {"shepherd-5-1-c1": "the block does not match its sha256"}
    assert (out / "shepherd-5-1/shepherd-5-1-c0/result.json").read_bytes() == GOOD["result.json"]
    assert not (out / "shepherd-5-1/shepherd-5-1-c1").exists()
    assert first["unexpected"] == ["stranger"] and not (out / "shepherd-5-1/stranger").exists()
    second = index["workloads"]["shepherd-5-2"]
    assert (second["issue"], second["workspace"], list(second["failed"])) == (
        "5",
        "crusoe-primus-turbo-dev",
        ["log"],
    )
    third = index["workloads"]["shepherd-6-1"]
    assert third["missing"] == ["workload"] and "shepherd-6-1-c0" in third["failed"]
    assert not list(tmp_path.rglob("escape"))
    downloads = sorted(path for _, path, _, _ in fake.state["calls"] if path.endswith("/logs/download"))
    assert downloads == [f"/api/v1/workloads/shepherd-{n}/logs/download" for n in ("5-1", "5-2", "6-1")]
    assert all(query.get("workspaceId") for query in lists(fake))


def test_results_record_a_workspace_that_cannot_be_listed_and_go_on(fake, repo, tmp_path):
    fake.state["workloads"]["shepherd-5-1"] = tagged(
        5, 1, "Succeeded", "crusoe-primus-turbo-dev", ended=timedelta(0)
    )
    done = run(fake, repo, "results", "--out", str(tmp_path / "r"), key="wrong")
    assert done.returncode == 0, done.stderr
    index = json.loads((tmp_path / "r/index.json").read_text())
    assert index["workloads"] == {} and len(index["errors"]) == 2 and "wrong" not in json.dumps(index)


def test_a_start_from_the_script_accepts_reaches_the_pod_which_starts_from_the_branch_tip(
    tmp_path, repo, monkeypatch
):
    workload = module()
    monkeypatch.setenv("SHEPHERD_SAFE_URL", "http://safe.invalid")
    monkeypatch.setenv("SHEPHERD_SAFE_API_KEY", KEY)
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(repo), str(remote)], check=True)
    work = tmp_path / "work"
    subprocess.run(["git", "clone", "-q", str(remote), str(work)], check=True)
    git = ["git", "-C", str(work), "-c", "user.name=t", "-c", "user.email=t@t"]
    schema = json.loads((work / SCHEMA).read_text()) | {"kernel": {"sources": ["kernel.py"]}}
    (work / SCHEMA).write_text(json.dumps(schema))
    (work / SCHEMA).with_name("kernel.py").write_text("# round one\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "feat: round one"], check=True)
    subprocess.run([*git, "push", "-q", "origin", "HEAD:refs/heads/shepherd/5-abc"], check=True)
    tip = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

    def github(path):
        if path == "/git/ref/heads/shepherd/5-abc":
            return {"object": {"sha": tip}}
        raise workload.Answered("GET: 404", 404)

    monkeypatch.setattr(workload, "github", github)
    campaigns = [campaign(start_from="shepherd/5-abc")]
    tips = workload.branch_tips("5", campaigns)
    assert workload.campaign_refusals(campaigns[0], CONFIG["limits"], repo, "5", tips) == []
    (spec,) = workload.Workload("5", CONFIG).specs("shepherd-5-260101000000", campaigns, tips)
    (tmp_path / "spec.json").write_text(json.dumps(spec))

    def pod(*args):
        done = subprocess.run(
            [sys.executable, "-I", str(CAMPAIGN_IO), *map(str, args)], capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
        return done.stdout

    values = dict(line.split("=", 1) for line in pod("env", tmp_path / "spec.json").splitlines())
    assert (values["START_FROM"], values["START_SHA"]) == ("shepherd/5-abc", tip)
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(repo), str(clone)], check=True)
    pod("carry", clone, remote, values["START_SHA"])
    head = subprocess.run(["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True, text=True)
    assert head.stdout.strip() == tip
    path = Path(pod("schema", tmp_path / "spec.json", clone, tmp_path / "target").strip())
    assert json.loads(path.read_text())["kernel"]["sources"] == []
    assert (tmp_path / "target/starting_kernel/kernel.py").read_text() == "# round one\n"


def test_the_shepherds_configuration_has_every_key_workload_reads():
    manual = (SHEPHERD / "RESOURCES.md").read_text()
    config = json.loads(manual.removeprefix("---\n").split("\n---\n", 1)[0])
    for section in ("job", "runtime", "limits", "results"):
        assert set(CONFIG[section]) <= set(config[section]), section
    assert "push_secret" not in config["job"]
    assert config["job"]["workspaces"] == ["crusoe-hyperloom-dev", "crusoe-primus-turbo-dev"]
    assert "@sha256:" in config["job"]["image"] and config["job"]["gpus"] == 8
    assert set(config["limits"]["loop_hours"]) == {"min", "max", "default"}


class Hello(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"ok": true}')

    def log_message(self, *args):
        pass


def test_a_safe_whose_certificate_a_private_ca_signed_is_trusted_only_with_that_ca(tmp_path, monkeypatch):
    import ssl
    import urllib.error

    made = subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj", "/CN=127.0.0.1"]
        + ["-addext", "subjectAltName=IP:127.0.0.1", "-keyout", "key.pem", "-out", "ca.pem"],
        cwd=tmp_path,
        capture_output=True,
    )
    assert made.returncode == 0, made.stderr
    server = ThreadingHTTPServer(("127.0.0.1", 0), Hello)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(tmp_path / "ca.pem", tmp_path / "key.pem")
    server.socket = tls.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    workload, url = module(), f"https://127.0.0.1:{server.server_address[1]}/"
    try:
        monkeypatch.delenv("SHEPHERD_SAFE_CA", raising=False)
        with pytest.raises(urllib.error.URLError, match="CERTIFICATE_VERIFY_FAILED"):
            workload.call("GET", url, "token")
        monkeypatch.setenv("SHEPHERD_SAFE_CA", (tmp_path / "ca.pem").read_text())
        assert workload.call("GET", url, "token") == {"ok": True}
        monkeypatch.setenv("SHEPHERD_SAFE_CA", "not a certificate")
        with pytest.raises(ValueError, match="SHEPHERD_SAFE_CA"):
            workload.call("GET", url, "token")
    finally:
        server.shutdown()
