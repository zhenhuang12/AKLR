"""A machine for one sampling job, and how it is given back.

This repository holds the interface and a stand-in (fake_machine.py). A provider of real machines is a Python file the
runner's owner names in the runner's configuration, never anything a request names. Its ``provider(settings)`` returns an
object with:

    start(job) -> handle    run job["command"] on a machine of its own, writing below job["out"]. The provider ends that
                            machine by itself at job["deadline"] (seconds since the epoch), whether or not anyone asks.
                            It returns as soon as a machine may exist, and raises only where none was made. The handle is
                            JSON and holds enough for the three calls below, from any process.
    status(handle) -> {"state": "starting" | "running" | "succeeded" | "failed", "why": str}
    stop(handle)            end the job and give the machine back; doing it twice is not an error
    gone(handle) -> bool    True only after looking and finding no such machine

Credentials reach a provider through the environment alone: the handle is written to machine.json.
"""

import importlib.util
import json
import signal
import time
from pathlib import Path

# How often a machine that was told to stop is looked for, and how long between the looks.
LOOKS, BETWEEN = 5, 2.0


class MachineError(Exception):
    """A machine that could not be had, or whose job did not finish. The message may be said outside the runner: it
    holds nothing of the machine."""


class Interrupted(BaseException):
    """The process was told to end while it held a machine."""


def load(name, settings):
    """The provider ``name``: "fake", or the path of a file with ``provider(settings)``."""
    if name == "fake":
        from discover import fake_machine

        return fake_machine.Provider(**settings)
    path = Path(name).resolve()
    spec = importlib.util.spec_from_file_location("discover_provider", path)
    if not spec or not path.is_file():
        raise MachineError("the runner's configuration names no provider of machines that can be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.provider(settings)


def keep(path, record):
    Path(path).write_text(json.dumps(record, indent=1))


def release(provider, record, path, between=BETWEEN):
    """Stop the machine of ``record`` and look for it. Nothing that goes wrong here is raised: it is written down, and
    record["gone_verified"] stays None where the machine was not seen to be gone."""
    handle = record.get("handle")
    if handle is None:
        return
    held = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        for look in range(LOOKS):
            try:
                provider.stop(handle)
                record["stopped"] = record.get("stopped") or time.time()
            except Exception as error:
                record["stop_error"] = f"{type(error).__name__}: {error}"[:300]
            try:
                if provider.gone(handle) is True:
                    record["gone_verified"] = time.time()
                    return
            except Exception as error:
                record["look_error"] = f"{type(error).__name__}: {error}"[:300]
            if look < LOOKS - 1:
                time.sleep(between)
    finally:
        keep(path, record)
        for number, handler in held.items():
            signal.signal(number, handler)


def said_of(record):
    """The sentence on what became of the machine, for whoever reads the reply."""
    machine = "stand-in machine" if record.get("stand_in") else "machine"
    if record.get("handle") is None:
        if record.get("state") == "not made":
            return f"No {machine} was made."
        return f"Whether a {machine} was made is not known: the owner of the runner has to look."
    if record.get("gone_verified"):
        return f"The {machine} was stopped and checked to be gone."
    return f"The deletion of the {machine} was not verified: the owner of the runner has to look."


def run_on(provider, job, record, path, start_s, poll=1.0, between=BETWEEN):
    """Run ``job`` on one machine and give the machine back, however this ends. ``record``, written to ``path`` as it
    changes, says what became of both. Raises MachineError where the job did not succeed."""

    def interrupt(number, frame):
        raise Interrupted(number)

    before = {s: signal.signal(s, interrupt) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        record |= {"deadline": job["deadline"], "handle": None, "state": "asked", "gone_verified": None}
        keep(path, record)
        began = time.time()
        try:
            record["handle"] = provider.start(job)
        except (
            Exception
        ):  # by the interface start() raises only where no machine was made; an interrupt says nothing
            record["state"] = "not made"
            keep(path, record)
            raise
        record |= {"state": "started", "started": began}
        keep(path, record)
        while True:
            said = provider.status(record["handle"])
            if said.get("state") != record["state"]:
                record["state"] = said.get("state")
                keep(path, record)  # a run that is killed leaves what was last seen
            if record["state"] == "succeeded":
                return
            if record["state"] == "failed":
                record["why"] = str(said.get("why"))[:300]
                raise MachineError("Sampling failed on the machine; its log is on the runner.")
            if record["state"] == "starting" and time.time() > began + start_s:
                raise MachineError("The machine did not come up in time.")
            if time.time() > job["deadline"]:
                raise MachineError("Sampling passed its time limit.")
            time.sleep(poll)
    finally:
        release(provider, record, path, between)
        for number, handler in before.items():
            signal.signal(number, handler)
