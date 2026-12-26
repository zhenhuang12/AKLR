"""The sampled tree's own AKLR, asked in a process of its own (aklr_bind.py): with no card and no secret of this one's
environment. Nothing of the tree is imported here."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
SECRET = ("ANTHROPIC", "KEY", "TOKEN", "SECRET", "PASSWORD")


class Binder:
    """``ask(sampled arguments, formats carried)`` -> what AKLR of ``tree_root`` says, or {"unread": why}."""

    def __init__(self, tree_root, timeout=600):
        self.tree_root, self.timeout = Path(tree_root), timeout
        self.proc, self.broken, self.head, self.said = None, None, None, {}

    def _start(self):
        env = {k: v for k, v in os.environ.items() if not any(w in k.upper() for w in SECRET)}
        env |= {"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""}
        if not (self.tree_root / "aklr").is_dir():
            self.broken = f"no aklr under {self.tree_root}"
            return
        self.proc = subprocess.Popen(
            [sys.executable, "-I", "-B", str(HERE / "aklr_bind.py"), str(self.tree_root), str(HERE)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=env,
        )
        self.head = self._read()
        if "failed" in self.head:
            self.broken = f"the tree's AKLR did not load: {self.head['failed']}"

    def _read(self):
        timer = threading.Timer(self.timeout, self.proc.kill)
        timer.start()
        try:
            line = self.proc.stdout.readline()
        finally:
            timer.cancel()
        try:
            return json.loads(line)
        except ValueError:
            return {"failed": "the process that reads the tree ended without an answer"}

    def declared(self):
        """{contract name: (its contract.py under the tree, line)}; {} where the tree's AKLR did not load."""
        if self.proc is None and not self.broken:
            self._start()
        return {} if self.broken else self.head["declared"]

    def ask(self, sample, carried, every_value=False):
        asked = {"args": sample, "carried": sorted(carried)} | ({"every_value": True} if every_value else {})
        request = json.dumps(asked, sort_keys=True, default=str)
        if request not in self.said:
            if self.proc is None and not self.broken:
                self._start()
            if self.broken:
                return {"unread": self.broken}
            self.proc.stdin.write(request + "\n")
            self.proc.stdin.flush()
            answer = self._read()
            if "failed" in answer:
                self.broken = answer["failed"]
                return {"unread": self.broken}
            self.said[request] = answer
        return self.said[request]

    def close(self):
        if self.proc is None:
            return
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()
        self.proc = None
