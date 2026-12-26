# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Is a source directory the commit it says it is: part of the dependency check (preflight.py).

A source file that differs from HEAD makes what is read another thing than the commit named, so nothing is concluded
from such a directory. The files are hashed and held against git's index, and the index against HEAD: what git is told
to overlook (assume-unchanged, skip-worktree) is not overlooked here.

A change is a source file (by its suffix, or any symlink) that is modified, deleted, staged or untracked, a submodule
that is not at its commit or has such a change itself, and a .py file git ignores inside an imported package. Build
leftovers there are not: __pycache__, build/ directories, _version.py, compiled modules and objects. A top-level
directory git holds nothing of (a packaging copy) is not part of the source: it is not listed here and not read.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

# a repository's own configuration may name programs for git to run: not while it is only being read
QUIET = ("-c", "safe.directory=*", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null")
# what a source directory is read or built from
SOURCE = {".py", ".pyi", ".json", ".toml", ".txt", ".yaml", ".yml", ".cfg", ".ini", ".csv", ".c", ".cc", ".cpp",
          ".cu", ".cuh", ".h", ".hpp", ".hip", ".s", ".mlir", ".sh"}  # fmt: skip
# what a build leaves where a package is imported from
BUILT_DIRS = {"__pycache__", "build"}
BUILT_FILES = {"_version.py"}
SUBMODULE, SYMLINK = "160000", "120000"


class Unknown(Exception):
    """git does not say what a directory holds."""


def _run(at: Path, *args: str) -> bytes:
    try:
        done = subprocess.run(["git", *QUIET, "-C", str(at), *args], capture_output=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as error:
        raise Unknown(f"git {args[0]} did not run in {at}: {type(error).__name__}") from None
    if done.returncode != 0:
        raise Unknown(f"git {args[0]} failed in {at}")
    return done.stdout


def _records(raw: bytes) -> list[str]:
    return [os.fsdecode(item) for item in raw.split(b"\0") if item]


def _is_source(path: str) -> bool:
    return Path(path).suffix.lower() in SOURCE


def _oid(path: Path, algorithm: str) -> str:
    """git's object id of what is at `path`: a link's target, or a file's bytes."""
    data = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
    return hashlib.new(algorithm, b"blob %d\0" % len(data) + data).hexdigest()


def _compare(at: Path, packages: list[str], ignore: frozenset) -> tuple[str, list, dict, list]:
    """(HEAD, [(path, how)], {path: id of what is there}, the packages git holds) of the checkout at `at`."""
    top = os.fsdecode(_run(at, "rev-parse", "--show-toplevel")).rstrip("\n")
    if Path(top).resolve() != at:
        raise Unknown(f"{at} is not a git checkout of its own")
    head = os.fsdecode(_run(at, "rev-parse", "--verify", "HEAD")).strip()
    algorithm = "sha256" if len(head) == 64 else "sha1"
    committed, index, changes, held = {}, {}, [], {}
    for record in _records(_run(at, "ls-tree", "-r", "-z", "--full-tree", "HEAD")):
        said, path = record.split("\t", 1)
        mode, _, oid = said.split()
        committed[path] = (mode, oid)
    for record in _records(_run(at, "ls-files", "-s", "-z")):
        said, path = record.split("\t", 1)
        mode, oid, stage = said.split()
        if stage != "0":
            changes.append((path, "unmerged"))
        index[path] = (mode, oid)
    # a directory git holds nothing of is what a build put there, not part of the source
    held_by_git = [p for p in packages if p == "." or any(f"{q}/".startswith(f"{p}/") for q in index)]

    def counts(path: str, mode: str) -> bool:
        return mode in (SYMLINK, SUBMODULE) or _is_source(path)

    for path in sorted(committed.keys() | index.keys()):
        if committed.get(path) != index.get(path) and counts(path, (index.get(path) or committed[path])[0]):
            changes.append((path, "staged"))

    for path, (mode, oid) in sorted(index.items()):
        there = at / path
        if mode == SUBMODULE:
            if (there / ".git").exists():
                inside = [p[len(path) + 1 :] for p in held_by_git if p.startswith(f"{path}/")]
                if any(f"{path}/".startswith(f"{p}/") for p in held_by_git):
                    inside.append(".")
                sub_head, sub_changes, sub_held, _ = _compare(there.resolve(), inside, ignore)
                if sub_head != oid:
                    changes.append((path, "submodule at another commit"))
                changes += [(f"{path}/{p}", how) for p, how in sub_changes]
                held |= {f"{path}/{p}": value for p, value in sub_held.items()}
            elif there.is_dir() and any(there.iterdir()):
                raise Unknown(f"{there} is a submodule with files and no repository")
            continue
        if not there.is_symlink() and not there.is_file():
            if counts(path, mode):
                changes.append((path, "deleted"))
            continue
        if not counts(path, mode):
            continue
        held[path] = now = _oid(there, algorithm)
        if now != oid and mode != SYMLINK:
            # line endings and filters the repository declares are not changes
            now = os.fsdecode(_run(at, "hash-object", f"--path={path}", "--", str(there))).strip()
        if now != oid:
            changes.append((path, "unstaged"))

    def extra(path: str, how: str) -> None:
        there = at / path
        if there.resolve() not in ignore:
            changes.append((path, how))
            if there.is_symlink() or there.is_file():
                held[path] = _oid(there, algorithm)

    for path in _records(_run(at, "ls-files", "-z", "-o", "--exclude-standard")):
        if path.endswith("/"):
            changes.append((path, "untracked repository"))
        elif (at / path).is_symlink() or _is_source(path):
            extra(path, "untracked")
    if held_by_git:
        for path in _records(
            _run(at, "ls-files", "-z", "-o", "-i", "--exclude-standard", "--", *held_by_git)
        ):
            parts = Path(path).parts
            imported = path.endswith(".py") or (at / path).is_symlink()
            if imported and not BUILT_DIRS.intersection(parts) and parts[-1] not in BUILT_FILES:
                extra(path, "ignored by git and importable")
    return head, changes, held, held_by_git


def checkout_state(at: Path, packages: list[str], ignore: frozenset = frozenset()) -> dict:
    """{"head", "state", "changes", "why", "sha256", "packages"} of the source directory `at`. state is `clean`,
    `changed`, or `unverified` when git does not say; only `clean` is the commit. `packages`: the directories below `at`
    that are imported from; returned are those git holds files of, the ones to read. `ignore`: resolved paths that are
    the check's own files. sha256 covers the source files as they are."""
    at = Path(at).resolve()
    try:
        head, changes, held, packages = _compare(at, packages, ignore)
    except (Unknown, OSError, ValueError) as error:
        return {
            "head": None,
            "state": "unverified",
            "changes": [],
            "sha256": None,
            "packages": [],
            "why": str(error),
        }
    digest = hashlib.sha256()
    for path in sorted(held):
        digest.update(os.fsencode(path) + b"\0" + held[path].encode() + b"\0")
    said = ", ".join(f"{path} ({how})" for path, how in changes[:8])
    if len(changes) > 8:
        said += f" and {len(changes) - 8} more"
    return {
        "head": head,
        "state": "changed" if changes else "clean",
        "changes": [{"path": path, "how": how} for path, how in changes[:50]],
        "sha256": digest.hexdigest(),
        "packages": packages,
        "why": f"{at} differs from {head[:12]}: {said}" if changes else f"clean at {head[:12]}",
    }
