import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2] / "automations/shepherd"
sys.path.insert(0, str(ROOT / "scripts"))
import book_gpu

HEAD = "a" * 40


def report(**files):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return data.getvalue()


@pytest.fixture
def job(tmp_path, monkeypatch):
    claims = tmp_path / "book-verify"
    claims.mkdir()
    (claims / "manifest.json").write_text('{"claims":[]}')
    (claims / "corrections.tsv").write_text("page\tline\n")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "stack.json").write_text(json.dumps({"aiter": "b" * 40}))
    env = dict(
        GITHUB_REPOSITORY="org/repo",
        GITHUB_SERVER_URL="https://github.com",
        GITHUB_RUN_ID="77",
        BOOK_HEAD=HEAD,
        BOOK_PR="13",
        BOOK_ROUND="2",
    )
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return claims, tmp_path / "book-verify-results"


def worker(monkeypatch, returncode, stdout, stderr=b""):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, returncode, stdout, stderr)

    monkeypatch.setattr(book_gpu.subprocess, "run", run)
    return calls


@pytest.mark.parametrize("exit_code", [0, 17])
def test_the_results_a_worker_wrote_are_kept_whatever_its_exit(job, monkeypatch, exit_code):
    claims, out = job
    stdout = report(
        **{"results.json": b'{"complete":false,"claims":{"done":{"status":"PASS"}}}', "c1.log": b"ok"}
    )
    worker(monkeypatch, exit_code, stdout)

    assert book_gpu.main(["--claims", str(claims), "--out", str(out)]) == exit_code

    result = json.loads((out / "results.json").read_text())
    assert result["claims"]["done"]["status"] == "PASS" and not result["complete"]
    assert (result["pr"], result["round"]) == (13, 2)
    assert result["run_url"] == "https://github.com/org/repo/actions/runs/77"
    assert (out / "c1.log").read_text() == "ok"
    assert (out / "manifest.json").is_file() and (out / "corrections.tsv").is_file()


def test_a_worker_without_results_fails_with_its_log_tail(job, monkeypatch):
    claims, out = job
    worker(monkeypatch, 17, b"", b"clone-failed")

    with pytest.raises(RuntimeError, match="exited 17 without results: clone-failed"):
        book_gpu.main(["--claims", str(claims), "--out", str(out)])
    assert not out.exists()


def test_only_results_and_logs_are_taken_from_the_report(job, monkeypatch):
    claims, out = job
    worker(
        monkeypatch, 0, report(**{"results.json": b'{"claims":{}}', "../escape.log": b"x", "evil.sh": b"x"})
    )

    book_gpu.main(["--claims", str(claims), "--out", str(out)])

    assert sorted(path.name for path in out.iterdir()) == ["corrections.tsv", "manifest.json", "results.json"]


def test_the_claims_run_as_nobody_with_no_privileges_under_a_time_limit(job, monkeypatch):
    claims, out = job
    calls = worker(monkeypatch, 0, report(**{"results.json": b'{"claims":{}}'}))

    book_gpu.main(["--claims", str(claims), "--out", str(out)])

    ((command, kwargs),) = calls
    shell = command[-1]
    assert "setpriv --reuid=65534 --regid=65534" in shell and "--no-new-privs" in shell
    assert "--bounding-set=-all" in shell and "env -i" in shell
    assert "timeout -k 1m 150m bash" in shell and "book_gpu.sh" in shell
    assert f"org/repo {HEAD} {'b' * 40}" in shell
    with tarfile.open(fileobj=io.BytesIO(kwargs["input"])) as archive:
        assert sorted(archive.getnames()) == ["corrections.tsv", "manifest.json"]


@pytest.mark.parametrize("name", ["BOOK_HEAD", "stack"])
def test_a_revision_that_is_not_a_full_sha_is_refused(job, monkeypatch, name):
    claims, out = job
    if name == "BOOK_HEAD":
        monkeypatch.setenv("BOOK_HEAD", "main")
    else:
        Path("stack.json").write_text(json.dumps({"aiter": "main; rm -rf /"}))
    calls = worker(monkeypatch, 0, b"")

    with pytest.raises(ValueError, match="full SHAs"):
        book_gpu.main(["--claims", str(claims), "--out", str(out)])
    assert not calls


def test_a_link_in_the_claims_is_refused(job, monkeypatch):
    claims, out = job
    (claims / "link").symlink_to("/etc/passwd")
    calls = worker(monkeypatch, 0, b"")

    with pytest.raises(ValueError, match="Links"):
        book_gpu.main(["--claims", str(claims), "--out", str(out)])
    assert not calls


def test_the_worker_returns_setup_failure_and_a_bounded_log_tail(tmp_path):
    fake = tmp_path / "git"
    fake.write_text("#!/bin/sh\nprintf '%3000s\\n' x\necho clone-failed >&2\nexit 17\n")
    fake.chmod(0o755)
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz"):
        pass
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/book_gpu.sh")],
        input=data.getvalue(),
        capture_output=True,
        env={"PATH": f"{tmp_path}:/usr/bin", "TMPDIR": str(tmp_path)},
    )
    assert result.returncode == 17 and b"clone-failed" in result.stderr
    assert len(result.stderr) <= 2000
