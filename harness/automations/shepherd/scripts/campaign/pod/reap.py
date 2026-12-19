import ctypes
import os
import signal
import subprocess
import sys
import time

PR_SET_CHILD_SUBREAPER = 36
UNVERIFIED_EXIT = 125
TEARDOWN_SECONDS = 30
CHILDREN = "/proc/thread-self/children"
STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)


class Stopped(Exception):
    def __init__(self, signum):
        super().__init__(signum)
        self.signum = signum


def stop(signum, frame):
    raise Stopped(signum)


def read_children():
    with open(CHILDREN) as file:
        return [int(pid) for pid in file.read().split()]


def tear_down():
    give_up_at = time.monotonic() + TEARDOWN_SECONDS
    while time.monotonic() < give_up_at:
        for pid in read_children():
            os.kill(pid, signal.SIGKILL)
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return True
            if pid == 0:
                break
        time.sleep(0.05)
    return False


def main(argv):
    if len(argv) < 2:
        print("usage: reap.py PROOF COMMAND...", file=sys.stderr)
        return 2
    proof, argv = argv[0], argv[1:]
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0 or not os.path.exists(CHILDREN):
        print("reap.py: cannot adopt the command's processes; it is not run", file=sys.stderr)
        return UNVERIFIED_EXIT
    for signum in STOP_SIGNALS:
        signal.signal(signum, stop)
    try:
        code = subprocess.run(argv).returncode
    except Stopped as stopped:
        code = -stopped.signum
    except OSError as error:
        print(f"reap.py: cannot run {argv[0]}: {error.strerror}", file=sys.stderr)
        code = 127
    for signum in STOP_SIGNALS:
        signal.signal(signum, signal.SIG_IGN)
    if not tear_down():
        print("reap.py: the command's processes outlived the teardown", file=sys.stderr)
        return UNVERIFIED_EXIT
    with open(proof, "x"):
        pass
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
