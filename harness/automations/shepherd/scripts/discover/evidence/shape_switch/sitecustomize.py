"""Turn TraceLens's kernel-shape tracer on for the windows that record shapes and off for the others, in one server.

    PYTHONPATH=<this folder>:<TraceLens>/TraceLens/TraceUtils/generic_shape_profiler:...
    TRACELENS_SHAPE_DISCOVERY=1  TRACELENS_SHAPE_FORCE_RECORD_SHAPES=0

TraceLens reads TRACELENS_SHAPE_DISCOVERY when a torch profiler starts and forces record_shapes on while it is set; with
the forcing off, what the engine asked the window to record stays, and this sets the flag from it as the profiler is
made. A timing window (record_shapes off) then runs without the tracer. Chains to the next sitecustomize.
"""

import importlib.abc
import importlib.util
import os
import sys
from pathlib import Path

FLAG = "TRACELENS_SHAPE_DISCOVERY"


def install(module) -> None:
    original = module.profile.__init__

    def __init__(self, *args, **kwargs):
        os.environ[FLAG] = "1" if kwargs.get("record_shapes") else "0"
        print(
            f"[shape switch] pid={os.getpid()} profiler made with record_shapes={bool(kwargs.get('record_shapes'))}: "
            f"tracer {'on' if kwargs.get('record_shapes') else 'off'}",
            file=sys.stderr,
            flush=True,
        )
        original(self, *args, **kwargs)

    module.profile.__init__ = __init__


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != "torch.profiler":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(fullname)
        if spec is None or spec.loader is None:
            return spec
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            install(module)

        spec.loader.exec_module = exec_module
        return spec


def chain() -> None:
    here = Path(__file__).resolve().parent
    entries = [Path(entry or ".").resolve() for entry in sys.path]
    for entry in entries[entries.index(here) + 1 :] if here in entries else []:
        found = entry / "sitecustomize.py"
        if entry != here and found.is_file():
            spec = importlib.util.spec_from_file_location("sitecustomize", found)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
            return


if os.environ.get(FLAG) is not None:
    if "torch.profiler" in sys.modules:
        install(sys.modules["torch.profiler"])
    else:
        sys.meta_path.insert(0, Finder())
chain()
