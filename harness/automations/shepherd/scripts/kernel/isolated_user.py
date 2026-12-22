"""Runs commands as an unprivileged user, who sees neither the job's credentials nor another target's files."""

import os
import re
import shutil
import subprocess

from kernel.schema_file import CODE

HOUR = 3600
# Variables of the job that the agent and the kernels must not see.
PRIVATE_VARIABLES = re.compile(r"(GITHUB|RUNNER|ACTIONS|INPUT|SHEPHERD|MODEL)_.*|GROUP_TARGETS")


class IsolatedUser:
    """One of the unprivileged users that install_tools.sh created, and its directory."""

    def __init__(self, name, directory, env):
        self.name = name
        self.directory = directory
        home = directory / "home"
        inherited = {key: value for key, value in os.environ.items() if not PRIVATE_VARIABLES.fullmatch(key)}
        self.env = {
            **inherited,
            "HOME": str(home),
            "USER": name,
            "LOGNAME": name,
            "TMPDIR": str(home / "tmp"),
            "XDG_CACHE_HOME": str(home / "cache"),
            "FLYDSL_RUNTIME_CACHE_DIR": str(home / "cache/flydsl"),
            "TRITON_CACHE_DIR": str(home / "cache/triton"),
            "AKLR_KERNEL_CACHE_DIR": str(home / "cache/aklr"),
            "AITER_JIT_DIR": str(home / "cache/aiter"),
            "PYTHONPATH": str(self.clone),
            **env,
        }

    @property
    def clone(self):
        return self.directory / "aklr"

    def prepare(self):
        """Give the user an empty directory with a clone of its own of the code under work."""
        shutil.rmtree(self.directory, ignore_errors=True)
        (self.directory / "home/tmp").mkdir(parents=True)
        self.clone.mkdir()
        subprocess.run(["chown", "-R", f"{self.name}:", str(self.directory)], check=True)
        self.directory.chmod(0o700)
        for command in (
            ["git", "clone", "-q", "--no-hardlinks", CODE, "."],
            ["git", "config", "user.name", "AKLR shepherd"],
            ["git", "config", "user.email", "shepherd@users.noreply.github.com"],
        ):
            code, _ = self.run(command)
            if code:
                raise OSError(f"{self.name} could not clone the code: git ended with {code}")

    def start(self, command, **options):
        """Start the command in the clone as this user."""
        as_user = [
            "setpriv",
            f"--reuid={self.name}",
            f"--regid={self.name}",
            "--init-groups",
            "--no-new-privs",
        ]
        command = [*as_user, *map(str, command)]
        return subprocess.Popen(command, cwd=self.clone, env=self.env, **options)

    def run(self, command, hours=1.0, log=None):
        """Run the command to its end. Returns its exit code, and its output when no log is given."""
        with open(log or os.devnull, "a") as log_file:
            output = (
                {"stdout": log_file, "stderr": log_file} if log else {"stdout": subprocess.PIPE, "text": True}
            )
            process = self.start(command, **output)
            try:
                stdout, _ = process.communicate(timeout=hours * HOUR)
            except subprocess.TimeoutExpired:
                self.stop_everything()
                process.wait()
                return 124, ""
        return process.returncode, stdout or ""

    def read(self, path):
        """The text of a file of this user, or "". Read as the user, so that a link cannot lead to other files."""
        process = self.start(["cat", path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        text, _ = process.communicate()
        return text if process.returncode == 0 else ""

    def write(self, path, text):
        """Write a file of this user, and the directories above it."""
        script = 'mkdir -p "$(dirname "$1")" && cat > "$1"'
        process = self.start(["sh", "-c", script, "sh", path], stdin=subprocess.PIPE, text=True)
        process.communicate(text)
        if process.returncode:
            raise OSError(f"{path} could not be written by {self.name}")

    def stop_everything(self):
        """End every process of the user: the drivers start sessions of their own."""
        subprocess.run(["pkill", "-KILL", "-u", self.name], check=False)
