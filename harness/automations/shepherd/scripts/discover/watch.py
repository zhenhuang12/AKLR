"""Stands beside a run and ends what the run can no longer end itself.

    python3 -I watch.py STAGE

It reads "+GROUP" when an agent's process group starts and "-GROUP" when it has ended. Its input closes when the run
does, however that happens: what is still open then is killed, and the stage is removed, which a resumed run has to
make again. The agents also take their parent's death as their own (sandbox.argv); this is the second hold on them.
"""

import os
import shutil
import signal
import sys


def started(pid):
    """When the process ``pid`` started, or None where there is none."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as stat:
            return stat.read().rsplit(b")", 1)[1].split()[19]
    except OSError:
        return None


def main(stage):
    groups = {}
    for line in sys.stdin:
        group = int(line[1:])
        if line[0] == "+":
            groups[group] = started(group)
        else:
            groups.pop(group, None)
    for group, since in groups.items():
        # A leader that started at another time is another process: the number was given out again.
        if started(group) not in (None, since):
            continue
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
    shutil.rmtree(stage, ignore_errors=True)


if __name__ == "__main__":
    main(sys.argv[1])
