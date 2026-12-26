# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A kept directory of built AITER modules is used by the build its label names, and changes are
checked. Stand-in files for the modules; no AITER, no card."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "benchmarks")]

from workload import jit_cache  # noqa: E402

MINE = {
    "aiter_commit": "abc1234" + "0" * 33,
    "aiter_record_sha256": "record",
    "aiter_version": "0.1.29",
    "hipcc": "HIP version: 7.14; clang version 22",
    "rocm": "7.14.0",
    "python": "3.12",
    "torch": "2.10.0",
    "image": None,
}


def built(directory: Path, *names: str, text: str = "built") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for name in names or ("module_aiter_core.so",):
        (directory / name).write_text(f"{text} {name}")
    return directory


def test_a_labelled_directory_is_used_by_the_build_that_labelled_it(tmp_path):
    kept = built(tmp_path, "module_aiter_core.so", "module_moe.so")
    label = jit_cache.write_label(kept, MINE)
    assert sorted(label["modules"]) == ["module_aiter_core.so", "module_moe.so"]
    assert jit_cache.judge(kept, MINE) == ([], [])


@pytest.mark.parametrize(
    "other, why",
    [
        ({"aiter_commit": "0" * 40}, "AITER "),
        ({"hipcc": "HIP version: 7.2"}, "hipcc "),
        ({"rocm": "7.2.0"}, "rocm "),
        ({"torch": "2.9.0"}, "torch "),
        ({"python": "3.14"}, "python "),
        ({"aiter_commit": None, "aiter_record_sha256": "other"}, "nothing shows"),
    ],
)
def test_another_build_is_refused(tmp_path, other, why):
    jit_cache.write_label(built(tmp_path), MINE)
    wrong, _ = jit_cache.judge(tmp_path, MINE | other)
    assert len(wrong) == 1 and wrong[0].startswith(why), wrong


def test_a_short_commit_names_the_same_aiter(tmp_path):
    jit_cache.write_label(built(tmp_path), MINE | {"aiter_commit": MINE["aiter_commit"][:9]})
    assert jit_cache.judge(tmp_path, MINE)[0] == []


def test_no_label_or_a_changed_module_is_refused_and_a_new_one_is_said(tmp_path):
    wrong, _ = jit_cache.judge(built(tmp_path), MINE)
    assert "no aiter_jit_label.json" in wrong[0]
    jit_cache.write_label(tmp_path, MINE)
    built(tmp_path, "module_new.so")
    wrong, notes = jit_cache.judge(tmp_path, MINE)
    assert wrong == [] and notes == ["built since the label was written: module_new.so"]
    built(tmp_path, "module_aiter_core.so", text="rebuilt")
    assert jit_cache.judge(tmp_path, MINE)[0] == [
        "module_aiter_core.so is not the file the label was written for"
    ]


def test_a_directory_with_nothing_built_needs_no_label(tmp_path):
    assert jit_cache.judge(tmp_path / "absent", MINE) == ([], ["no built module there"])
    (tmp_path / "build.log").write_text("")
    assert jit_cache.judge(tmp_path, MINE)[0] == []


def test_a_directory_is_not_relabelled_over_another_build(tmp_path):
    jit_cache.write_label(built(tmp_path), MINE)
    before = (tmp_path / jit_cache.LABEL).read_text()
    with pytest.raises(ValueError, match="another label"):
        jit_cache.write_label(tmp_path, MINE | {"hipcc": "HIP version: 7.2"})
    built(tmp_path, "module_aiter_core.so", text="rebuilt")
    with pytest.raises(ValueError, match="changed under its label"):
        jit_cache.write_label(tmp_path, MINE)
    assert (tmp_path / jit_cache.LABEL).read_text() == before


@pytest.mark.parametrize("missing", ["hipcc", "torch"])
def test_no_label_is_written_where_the_build_cannot_be_named(tmp_path, missing):
    with pytest.raises(ValueError, match=missing):
        jit_cache.write_label(built(tmp_path), MINE | {missing: None})
    assert not (tmp_path / jit_cache.LABEL).exists()


def test_the_commands_exit_by_what_they_found(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(jit_cache, "here", lambda commit, image: MINE)
    kept = str(built(tmp_path))
    assert jit_cache.main(["check", kept]) == 1 and "do not use" in capsys.readouterr().err
    assert jit_cache.main(["label", kept]) == 0
    assert jit_cache.main(["check", kept]) == 0
    assert jit_cache.main(["label", str(tmp_path / "absent")]) == 1


@pytest.mark.parametrize("unknown", ["hipcc", "python", "torch"])
def test_check_needs_the_running_build_too(tmp_path, monkeypatch, unknown):
    jit_cache.write_label(built(tmp_path), MINE)
    monkeypatch.setattr(jit_cache, "here", lambda commit, image: MINE | {unknown: None})
    assert jit_cache.main(["check", str(tmp_path)]) == 1


def test_an_unlisted_extension_cannot_seed_a_new_run(tmp_path, monkeypatch):
    jit_cache.write_label(built(tmp_path), MINE)
    built(tmp_path, "extra.so")
    monkeypatch.setattr(jit_cache, "here", lambda commit, image: MINE)
    assert jit_cache.main(["check", str(tmp_path)]) == 1
    jit_cache.write_label(tmp_path, MINE)
    assert jit_cache.main(["check", str(tmp_path)]) == 0


def test_invalid_module_map_cannot_be_relabelled(tmp_path):
    label = jit_cache.write_label(built(tmp_path), MINE)
    path = tmp_path / jit_cache.LABEL
    path.write_text(json.dumps(label | {"modules": ["bad"]}))
    assert jit_cache.judge(tmp_path, MINE)[0]
    with pytest.raises(ValueError):
        jit_cache.write_label(tmp_path, MINE)
