# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The packer's modules go by top-level names, and discover/campaign/check has its own ``check`` and ``aklr_bind``.
So that the tests of both can run in one pytest process, those two names are the packer's only while a test module of
this directory is imported or one of its tests runs: before and after, they, and these directories' places on
sys.path, are as they were."""

import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
OWN = [str(HERE), str(HERE.parent)]
SHARED = ("check", "aklr_bind")  # the names the other directory uses too
held = {}  # the packer's modules of those names, kept between uses


def swap(modules: dict) -> dict:
    """Put ``modules`` in place of whatever goes by the SHARED names, and give that back."""
    before = {name: sys.modules.pop(name) for name in SHARED if name in sys.modules}
    sys.modules.update(modules)
    return before


@contextmanager
def own_modules():
    theirs, path = swap(held), list(sys.path)
    sys.path[:0] = OWN
    try:
        yield
    finally:
        held.update(swap(theirs))
        sys.path[:] = path + [entry for entry in sys.path if entry not in path and entry not in OWN]


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    if isinstance(collector, pytest.Module):
        with own_modules():
            yield
    else:
        yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item):
    with own_modules():
        yield
