# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""What a served process says of itself when the process record is mounted, run as a server would run it: a Python
started with the record's directory on PYTHONPATH, over stand-ins for the libraries."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
from workload import profile

STAND_INS = {
    "aklr/__init__.py": "",
    "aklr/plugins/__init__.py": "",
    "aklr/plugins/sglang/__init__.py": "",
    "sglang/__init__.py": "__version__ = '1.0.0'\n",
    "aiter/__init__.py": "",
    "aiter/plugin.py": "def status():\n    return {'enabled': ['aklr'], 'config_source': 'environment'}\n",
    "torch/__init__.py": """\
class distributed:
    is_available = is_initialized = staticmethod(lambda: True)


class cuda:
    is_initialized = staticmethod(lambda: True)
    device_count = staticmethod(lambda: 2)
    memory_allocated = staticmethod(lambda card: 1024 * card)
""",
    "sitecustomize.py": "import os, pathlib\nif os.environ.get('NEXT_RAN'):\n    pathlib.Path(os.environ['NEXT_RAN']).touch()\n",
}
SECRET = "do-not-write-this-down"


@pytest.fixture
def serve(tmp_path):
    """Run a program the way a server process of a profile with --keep-sources runs."""
    site = tmp_path / "site"
    for name, text in STAND_INS.items():
        (site / name).parent.mkdir(parents=True, exist_ok=True)
        (site / name).write_text(text)

    def run(program, **env):
        env = {
            "PATH": os.environ["PATH"],
            "PYTHONPATH": f"{profile.PROCESS_RECORD}{os.pathsep}{site}",
            "PS_PROCESS_RECORD_DIR": str(tmp_path / "processes"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "AKLR_AITER_PLUGIN": "1",
            "AKLR_SGLANG_PLUGIN": "1",
            "AKLR_OTHER_SETTING": SECRET,
            "SERVICE_API_KEY": SECRET,
            "NEXT_RAN": str(tmp_path / "next_ran"),
        } | env
        subprocess.run([sys.executable, "-c", program], env=env, cwd=tmp_path, check=True, timeout=120)
        written = sorted((tmp_path / "processes").glob("process.*.json"))
        return [(path, json.loads(path.read_text())) for path in written]

    return run


def test_a_model_process_states_its_switches_libraries_and_provider(serve, tmp_path):
    ((path, said),) = serve("import torch, sglang, aiter.plugin, aklr.plugins.sglang")
    assert path.name == f"process.{said['pid']}.json"
    assert said["schema"] == "aklr-server-process/1" and said["model_process"] is True
    assert said["env"] == {"AKLR_AITER_PLUGIN": "1", "AKLR_SGLANG_PLUGIN": "1"}
    assert said["plugin"] == {"registered": True}
    assert said["aiter"] == {"interface": True, "enabled": ["aklr"]}
    assert set(said["imports"]) == {"sglang", "amd-aiter", "aklr"}
    assert said["imports"]["sglang"]["file"] == str(tmp_path / "site/sglang/__init__.py")
    assert SECRET not in path.read_text()
    assert (tmp_path / "next_ran").exists()  # the sitecustomize the record's hides still runs


def test_a_process_without_a_card_or_a_provider_says_so(serve):
    ((_, said),) = serve("import aiter")
    assert said["model_process"] is False and said["plugin"] == {"registered": False}
    assert said["aiter"] == {"interface": True, "enabled": []}


def test_a_process_that_loads_neither_library_writes_nothing(serve):
    assert serve("import json") == []


def test_nothing_is_written_where_no_directory_is_named(serve):
    assert serve("import aiter, aklr", PS_PROCESS_RECORD_DIR="") == []
