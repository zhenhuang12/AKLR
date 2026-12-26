# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""A job that holds a part of a host's GPUs watches no GPU but its own, and passes the hardware check with the cards of
its recipe. No card is opened: amd-smi and the device files are stand-ins."""

import json
import os
import shutil

import pytest
from accuracy import runtime as accuracy
from e2e_perf import runtime as e2e
from utils import server
from utils.image import validate_hardware

EXPECTED = {"gpu_name_pattern": "MI355X", "gpu_arch": "gfx950", "gpu_count": 8}


class Host:
    """amd-smi, /sys/bus/pci/devices and /dev/dri as a job sees them that holds the GPUs ``mine`` of a host's eight."""

    def __init__(self, tmp_path, monkeypatch, mine=(3,), busy=()):
        self.dri, self.pci, self.answers = tmp_path / "dri", tmp_path / "pci", tmp_path / "amd-smi"
        for directory in (self.dri, self.answers, tmp_path / "bin"):
            directory.mkdir()
        self.gpus = [{"gpu": index, "bdf": f"0000:{index:02x}:00.0"} for index in range(8)]
        for gpu in self.gpus:
            (self.pci / gpu["bdf"] / "drm" / f"renderD{128 + gpu['gpu']}").mkdir(parents=True)
        for index in mine:
            (self.dri / f"renderD{128 + index}").touch()
        self.memory = [
            {
                "gpu": index,
                "mem_usage": {
                    "used_vram": {"value": 900 if index in busy else 1},
                    "total_vram": {"value": 1000},
                },
            }
            for index in range(8)
        ]
        self.write()
        smi = tmp_path / "bin/amd-smi"
        smi.write_text(f'#!/bin/sh\necho "WARNING: a line before the answer"\ncat "{self.answers}/$1.json"\n')
        smi.chmod(0o755)
        monkeypatch.setenv("PATH", f"{smi.parent}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setattr(server, "DEV_DRI", self.dri)
        monkeypatch.setattr(server, "PCI_DEVICES", self.pci)

    def write(self):
        (self.answers / "list.json").write_text(json.dumps(self.gpus))
        (self.answers / "metric.json").write_text(json.dumps({"gpu_data": self.memory}))


def test_only_the_gpus_of_the_job_are_watched(tmp_path, monkeypatch):
    Host(tmp_path, monkeypatch, mine=(3,), busy=(0, 5))
    assert server.job_gpus() == {3}
    assert server.vram_used_percent() == {3: 0}
    assert server.wait_gpus_idle(timeout_s=0) >= 0


def test_a_busy_gpu_of_the_job_is_waited_for(tmp_path, monkeypatch):
    Host(tmp_path, monkeypatch, mine=(3,), busy=(3,))
    with pytest.raises(server.CleanupError, match="GPU3 90%"):
        server.wait_gpus_idle(timeout_s=0, poll_s=0)


def test_a_whole_host_is_watched_whole(tmp_path, monkeypatch):
    Host(tmp_path, monkeypatch, mine=range(8), busy=(7,))
    assert server.vram_used_percent() == {index: 90 if index == 7 else 0 for index in range(8)}


def test_a_gpu_whose_render_node_cannot_be_told_counts_as_the_job_s(tmp_path, monkeypatch):
    host = Host(tmp_path, monkeypatch, mine=(3,), busy=(5,))
    shutil.rmtree(host.pci / host.gpus[5]["bdf"] / "drm")
    assert server.vram_used_percent() == {3: 0, 5: 90}


@pytest.mark.parametrize(
    "broken, says",
    [
        ("no render node", "none of the GPUs"),
        ("no bus address", "GPU list is unreadable"),
        ("no memory of the job's GPU", "not of the job's"),
    ],
)
def test_what_cannot_be_told_is_not_idle(tmp_path, monkeypatch, broken, says):
    host = Host(tmp_path, monkeypatch, mine=() if broken == "no render node" else (3,))
    if broken == "no bus address":
        del host.gpus[3]["bdf"]
    elif broken == "no memory of the job's GPU":
        del host.memory[3]
    host.write()
    with pytest.raises(server.CleanupError, match=says):
        server.wait_gpus_idle(timeout_s=0)


def hardware(cards):
    device = {"name": "AMD Instinct MI355X", "arch": "gfx950", "total_memory": 1}
    return {"devices": [device] * cards, "peer_access": [[True] * cards] * cards}


@pytest.mark.parametrize(
    "cards, recipe, passes",
    [
        (8, None, True),
        (1, None, False),
        (1, 1, True),
        (4, 4, True),
        (8, 4, True),
        (2, 4, False),
        (9, 4, False),
        (0, 0, False),
    ],
)
def test_a_part_of_a_host_passes_when_it_holds_the_cards_of_the_recipe(cards, recipe, passes):
    expected = EXPECTED if recipe is None else EXPECTED | {"recipe_gpus": recipe}
    if passes:
        validate_hardware(hardware(cards), expected)
    else:
        with pytest.raises(ValueError, match="visible GPU count"):
            validate_hardware(hardware(cards), expected)


class PastTheCheck(BaseException):
    """Raised by what a sweep does after its hardware check."""


def past(*arguments):
    raise PastTheCheck


def test_the_e2e_sweep_takes_a_job_with_the_cards_of_its_recipe(tmp_path, monkeypatch):
    monkeypatch.setattr(e2e, "execution_identity", lambda plan: ({}, {}))
    monkeypatch.setattr(e2e, "observed_hardware", lambda: hardware(1))
    monkeypatch.setattr(e2e, "snapshot", past)
    plan = {"hardware": EXPECTED, "recipe": {"gpus": 1}, "weights": {}}
    with pytest.raises(PastTheCheck):
        e2e.prepare_host(plan, tmp_path, tmp_path, {})


def test_the_accuracy_sweep_takes_a_job_with_the_cards_of_its_recipe(tmp_path, monkeypatch):
    plan = {"aklr_sha": "0" * 40, "hardware": EXPECTED, "recipe": {"gpus": 1}, "weights": {}}
    monkeypatch.setattr(accuracy, "read_json", lambda path: plan)
    monkeypatch.setattr(accuracy, "pending_results", lambda plan, run: {"run": {"aklr_sha": "0" * 40}})
    monkeypatch.setattr(accuracy, "checkout_sha", lambda: "0" * 40)
    monkeypatch.setattr(accuracy, "source_dirty", lambda: False)
    monkeypatch.setattr(accuracy, "execution_identity", lambda plan: ({}, {}))
    monkeypatch.setattr(accuracy, "observed_hardware", lambda: hardware(1))
    monkeypatch.setattr(accuracy, "snapshot", past)
    paths = ["--plan", tmp_path / "plan.json", "--out", tmp_path / "out", "--work", tmp_path / "work"]
    with pytest.raises(PastTheCheck):
        accuracy.main([str(argument) for argument in [*paths, "--hub", tmp_path]])
