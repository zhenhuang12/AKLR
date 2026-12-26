# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Loads the route record probe (ps_route_attrs.py) into a server that has this directory on PYTHONPATH and
PS_ROUTE_ATTRS_DIR set. The sitecustomize this one hides, if any, runs after it."""

import importlib.util
import os
import sys
from pathlib import Path


def chain() -> None:
    """Run the next sitecustomize after this one on sys.path (only after: one before this has run already)."""
    here = Path(__file__).resolve().parent
    entries = [Path(entry or ".").resolve() for entry in sys.path]
    for entry in entries[entries.index(here) + 1 :] if here in entries else []:
        found = entry / "sitecustomize.py"
        if entry != here and found.is_file():
            spec = importlib.util.spec_from_file_location("_after_route_probe_sitecustomize", found)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
            return


def route_attrs(out: str) -> None:
    """Take down what AKLR's routes read (ps_route_attrs.py beside this file); a probe that fails says so and stays out."""
    try:
        spec = importlib.util.spec_from_file_location(
            "ps_route_attrs", Path(__file__).resolve().parent / "ps_route_attrs.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.start(out)
    except Exception as error:  # noqa: BLE001
        print(
            f"route attribute probe not started: {type(error).__name__}: {error}", file=sys.stderr, flush=True
        )


if os.environ.get("PS_ROUTE_ATTRS_DIR"):
    route_attrs(os.environ["PS_ROUTE_ATTRS_DIR"])
chain()
