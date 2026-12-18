import hashlib
import io
import os
import stat
import subprocess
import tarfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "automations/shepherd/scripts/safe/start_jit_runner.sh"
RELEASE_URL = (
    "https://github.com/actions/runner/releases/download/v2.339.1/actions-runner-linux-x64-2.339.1.tar.gz"
)
OFFICIAL_SHA256 = "54f810059f43463d2caf9d57fec2fc04fab8f57fd207c6d77be57ff7f07ba11f"
REGISTRATION = "jit-registration-that-must-stay-secret"


def executable(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def fake_release(tmp_path):
    runner = (
        "#!/bin/sh\n"
        f'echo "$$" > "{tmp_path}/runner.pid"\n'
        f'pwd > "{tmp_path}/runner.cwd"\n'
        f'env > "{tmp_path}/runner.env"\n'
    ).encode()
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        member = tarfile.TarInfo("run.sh")
        member.size = len(runner)
        member.mode = 0o755
        tar.addfile(member, io.BytesIO(runner))
    release = tmp_path / "release.tgz"
    release.write_bytes(archive.getvalue())
    return release


def fake_tools(tmp_path, release):
    tools = tmp_path / "bin"
    tools.mkdir()
    executable(
        tools / "curl",
        "#!/bin/sh\n"
        "output=\n"
        "for argument; do\n"
        '  if [ "$previous" = -o ]; then output=$argument; fi\n'
        "  previous=$argument\n"
        "done\n"
        f'echo "$previous" > "{tmp_path}/curl.url"\n'
        f'cp "{release}" "$output"\n',
    )
    release_sha256 = hashlib.sha256(release.read_bytes()).hexdigest()
    executable(
        tools / "sha256sum",
        "#!/bin/sh\n"
        "read -r expected file\n"
        f'[ "$expected" = {OFFICIAL_SHA256} ] || exit 1\n'
        f'echo "{release_sha256}  $file" | /usr/bin/sha256sum -c --quiet -\n',
    )
    return tools


def start_runner(tmp_path, registration=REGISTRATION, tamper_download=False):
    secret = tmp_path / "etc/secrets/runner-secret"
    secret.mkdir(parents=True)
    (secret / "jitconfig").write_text(registration)
    release = fake_release(tmp_path)
    tools = fake_tools(tmp_path, release)
    if tamper_download:
        release.write_bytes(release.read_bytes() + b"tampered")
    work = tmp_path / "work"
    work.mkdir()
    entry_point = f"JIT_FILE='{secret / 'jitconfig'}'\n{SCRIPT.read_text()}"
    environment = {
        "PATH": f"{tools}:{os.environ['PATH']}",
        "TMPDIR": str(tmp_path),
        "ROCM_PATH": "/opt/rocm-test",
        "LD_LIBRARY_PATH": "/opt/rocm-test/lib",
    }
    process = subprocess.Popen(
        ["sh", "-c", entry_point],
        cwd=work,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stdout, stderr = process.communicate(timeout=30)
    return process, stdout + stderr


def runner_environment(tmp_path):
    return dict(
        line.split("=", 1) for line in (tmp_path / "runner.env").read_text().splitlines() if "=" in line
    )


def test_execs_verified_official_runner_with_registration_and_rocm_environment(tmp_path):
    process, output = start_runner(tmp_path)

    assert process.returncode == 0, output
    assert REGISTRATION not in output
    assert (tmp_path / "curl.url").read_text().strip() == RELEASE_URL
    assert int((tmp_path / "runner.pid").read_text()) == process.pid
    assert stat.S_IMODE((tmp_path / "etc/secrets").stat().st_mode) == 0o700
    runner_home = Path((tmp_path / "runner.cwd").read_text().strip())
    assert runner_home.parent == tmp_path and runner_home.name.startswith("shepherd-runner.")
    assert not (runner_home / "runner.tgz").exists()
    environment = runner_environment(tmp_path)
    assert environment["ACTIONS_RUNNER_INPUT_JITCONFIG"] == REGISTRATION
    assert environment["RUNNER_ALLOW_RUNASROOT"] == "1"
    assert environment["HOME"] == str(runner_home)
    assert environment["ROCM_PATH"] == "/opt/rocm-test"
    assert environment["LD_LIBRARY_PATH"] == "/opt/rocm-test/lib"


def test_rejects_release_that_does_not_match_official_sha256(tmp_path):
    process, output = start_runner(tmp_path, tamper_download=True)

    assert process.returncode == 1
    assert "the runner could not be downloaded" in output
    assert REGISTRATION not in output
    assert not (tmp_path / "runner.pid").exists()


def test_refuses_empty_registration(tmp_path):
    process, output = start_runner(tmp_path, registration="")

    assert process.returncode == 1
    assert "the runner's secret holds no registration" in output
    assert not (tmp_path / "curl.url").exists()
