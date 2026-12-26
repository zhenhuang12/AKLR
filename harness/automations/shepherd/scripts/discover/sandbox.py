"""Runs an analysis agent where it reads its inputs, writes its own directory and reaches nothing but the model.

kernel/sandbox.py confines a coding agent and the kernels it wrote; this differs where a discovery run needs it:

- the command is another user (nobody) when the job is root, so it has none of root's rights to the machine's files,
  and /dev/null can be opened where it belongs to nobody and a user namespace would not reach it;
- it has a network namespace of its own with loopback only, and can make no unix socket (netns.py): the model, a
  unix socket (endpoint.py), is reached through a relay on that loopback;
- it starts from an environment built here, not from the job's with names taken out;
- it does not outlive the run: it takes the run's death as its own, and watch.py stands by for what that misses;
- the inputs are given read-only and no clone of the code is made.

Landlock (kernel/landlock.py) and the PID namespace are the same. Landlock does not restrict stat(): a path that is
already known can be asked whether it exists, but no file outside can be read and no directory listed.
"""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

NOBODY = 65534
PORT = 8080  # of the sandbox's own loopback
# Not /opt: an interpreter kept there is added by its own prefix.
SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/proc", "/sys")
HERE = Path(__file__).resolve().parent
LANDLOCK = HERE.parent / "kernel" / "landlock.py"


class Stage:
    """A directory that both the job and the sandbox's user can reach.

    ``tools`` holds what the sandbox runs from, ``inputs`` what it reads, ``work`` one directory per agent.
    """

    PREFIX = "aklr-discover-"

    def __init__(self, parent=None, root=None):
        """``root``: the directory of an earlier stage to make again, for a run that resumes it: what was concluded
        there names its files."""
        # The system's temporary directory, unless the runner says where its job may write.
        parent = parent or os.environ.get("DISCOVER_STAGE_PARENT") or tempfile.gettempdir()
        if root is None:
            self.root = Path(tempfile.mkdtemp(prefix=self.PREFIX, dir=parent))
        else:
            self.root = Path(root)
            if self.root.parent != Path(parent) or not self.root.name.startswith(self.PREFIX):
                raise ValueError(f"{root} is no stage below {parent}")
            self.root.mkdir()  # not one that is still there
        self.tools, self.inputs, self.work = self.root / "tools", self.root / "in", self.root / "work"
        for directory in (self.root, self.tools, self.inputs, self.work):
            directory.mkdir(exist_ok=True)
            directory.chmod(0o755)
        for script in (HERE / "netns.py", LANDLOCK):
            shutil.copyfile(script, self.tools / script.name)
            (self.tools / script.name).chmod(0o644)
        self._telling = threading.Lock()
        # In a session of its own and holding none of this process's pipes: what ends the run does not end it.
        self.watch = subprocess.Popen(
            [sys.executable, "-I", str(HERE / "watch.py"), str(self.root)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )

    def tell(self, sign, group):
        """Tell the watcher that the process group ``group`` started ("+") or ended ("-")."""
        with self._telling:
            self.watch.stdin.write(f"{sign}{group}\n")
            self.watch.stdin.flush()

    def add_tool(self, path, name):
        """A program the sandbox runs that is not below a system directory."""
        target = self.tools / name
        source = Path(path).resolve()
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
        target.chmod(0o755)
        return target

    def add_input(self, source, name):
        """Copy a file or a tree into the inputs, readable by every user and writable by none but the job."""
        target = self.inputs / name
        if Path(source).is_dir():
            ignore = shutil.ignore_patterns("__pycache__", ".git", ".ruff_cache", ".pytest_cache")
            shutil.copytree(source, target, ignore=ignore, symlinks=True)
        else:
            shutil.copyfile(source, target)
        for found in (target, *(target.rglob("*") if target.is_dir() else ())):
            if not found.is_symlink():
                found.chmod(0o755 if found.is_dir() or os.access(found, os.X_OK) else 0o644)
        return target

    def add_agent(self, name):
        """The directory one agent may write, with its HOME."""
        directory = self.work / name
        for made in (directory, directory / "home", directory / "home/tmp"):
            made.mkdir()
            if os.getuid() == 0:
                os.chown(made, NOBODY, NOBODY)
        return directory

    def remove(self):
        shutil.rmtree(self.root, ignore_errors=True)
        self.watch.communicate()


def environment(stage, directory, extra=()):
    """The whole environment of an agent's process: nothing of the job's."""
    home = directory / "home"
    return {
        "PATH": f"{stage.tools}:{Path(sys.executable).parent}:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(home),
        "TMPDIR": str(home / "tmp"),
        "LANG": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HIP_VISIBLE_DEVICES": "",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "2",
        **dict(extra),
    }


def argv(stage, directory, socket_path, command):
    """The command line that runs ``command`` confined to ``directory`` and the stage's inputs."""
    readable = [*SYSTEM, str(stage.tools), str(stage.inputs)]
    readable += [p for p in (sys.prefix, sys.base_prefix) if not p.startswith(SYSTEM)]
    other_user = [f"--reuid={NOBODY}", f"--regid={NOBODY}", "--clear-groups"]
    # The run's death is the agent's: unshare takes the signal, and --kill-child ends the namespace with it. setpriv sets
    # it after the change of user, which would clear it.
    user = ["setpriv", "--pdeathsig", "KILL", *(other_user if os.getuid() == 0 else [])]
    namespaces = ["unshare", "--user", "--map-root-user", "--net", "--pid", "--fork", "--kill-child"]
    # -I: nothing the agent wrote is on the launcher's path while it is not confined yet.
    launcher = [
        sys.executable,
        "-I",
        stage.tools / "netns.py",
        stage.tools / "landlock.py",
        socket_path,
        PORT,
    ]
    confined = [":".join(readable), directory, *command]
    return [str(a) for a in (*user, *namespaces, "--", *launcher, *confined)]


def run(stage, directory, socket_path, command, env, stdin_text, stdout_path, seconds):
    """Run ``command`` in the sandbox to its end; its output goes to ``stdout_path``, outside what it may write.

    Returns its exit code, 124 when the time ran out.
    """
    with open(stdout_path, "w") as out:
        process = subprocess.Popen(
            argv(stage, directory, socket_path, command),
            cwd=directory,
            env=env,
            stdin=subprocess.PIPE,
            stdout=out,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        stage.tell("+", process.pid)
        try:
            process.communicate(stdin_text, timeout=seconds)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            return 124
        finally:
            if process.poll() is not None:  # one still running is the watcher's to end
                stage.tell("-", process.pid)
    return process.returncode
