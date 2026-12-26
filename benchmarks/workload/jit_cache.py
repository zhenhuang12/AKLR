# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Whose build a directory of compiled AITER modules is.

AITER compiles a module on first use and imports whatever file of that name its JIT directory holds, so a directory
kept from another AITER or another compiler is loaded without a word. A kept directory carries aiter_jit_label.json,
which says what built it:

    python jit_cache.py label DIR   after saving modules into DIR, by the script that saves them
    python jit_cache.py check DIR   before DIR's modules are copied or used, by the script that seeds from it

Both run in the environment that serves: the compiler, torch and AITER are read from it. `check` exits 0 only where
every module in DIR may be used here; `label` refuses to relabel a directory that another build labelled.
--aiter-commit names AITER's commit where the install records none; --image names the serving image by digest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

LABEL = "aiter_jit_label.json"
SCHEMA = "aiter-jit-label/1"
SAME = ("hipcc", "rocm", "python", "torch", "image")  # each compared where both sides know it
NEEDED = ("hipcc", "python", "torch")  # a label without one of these vouches for nothing


def digest(file: Path) -> str:
    total = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            total.update(block)
    return total.hexdigest()


def modules(directory: Path) -> dict[str, str]:
    """The built modules AITER would import from the directory, the extensions straight in it, by sha256."""
    return {file.name: digest(file) for file in sorted(directory.glob("*.so")) if file.is_file()}


def aiter(commit: str | None = None) -> dict:
    """The installed AITER: its commit, where one is recorded, and its RECORD's sha256."""
    said = {"aiter_commit": commit, "aiter_record_sha256": None, "aiter_version": None}
    try:
        dist = metadata.distribution("amd-aiter")
    except metadata.PackageNotFoundError:
        return said
    said["aiter_version"] = dist.version
    for file in dist.files or []:
        if file.name == "RECORD" and file.parts[0].endswith(".dist-info"):
            said["aiter_record_sha256"] = digest(Path(str(file.locate())))
    if not commit:
        if found := re.search(r"\+g([0-9a-f]{7,40})", dist.version):
            said["aiter_commit"] = found[1]
        else:
            try:
                url = json.loads(dist.read_text("direct_url.json") or "{}")
            except ValueError:
                url = {}
            said["aiter_commit"] = (url.get("vcs_info") or {}).get("commit_id")
    return said


def compiler() -> dict:
    """What AITER compiles with: hipcc's HIP and clang versions, and ROCm's where its tree states one."""
    root = Path(os.environ.get("ROCM_PATH") or "/opt/rocm")
    said = ""
    for command in ("hipcc", str(root / "bin/hipcc")):
        try:
            out = subprocess.run([command, "--version"], capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            continue
        if out.returncode == 0:
            said = out.stdout
            break
    lines = [ln.strip() for ln in said.splitlines() if ln.startswith("HIP version") or "clang version" in ln]
    version = root / ".info/version"
    return {
        "hipcc": "; ".join(lines) or None,
        "rocm": version.read_text().strip() if version.is_file() else None,
    }


def here(aiter_commit: str | None = None, image: str | None = None) -> dict:
    """This environment, in a label's words."""
    try:
        torch = metadata.version("torch")
    except metadata.PackageNotFoundError:
        torch = None
    return {
        **aiter(aiter_commit),
        **compiler(),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
        "torch": torch,
        "image": image,
    }


def read(directory: Path) -> dict | None:
    try:
        label = json.loads((directory / LABEL).read_text())
    except (OSError, ValueError):
        return None
    return label if isinstance(label, dict) and label.get("schema") == SCHEMA else None


def other_build(label: dict, identity: dict) -> list[str]:
    """Where the label names another build than ``identity``, or leaves out what is needed to tell."""
    wrong = []
    theirs, ours = str(label.get("aiter_commit") or ""), str(identity.get("aiter_commit") or "")
    record = label.get("aiter_record_sha256")
    if len(theirs) >= 7 and len(ours) >= 7:
        if not (theirs.startswith(ours) or ours.startswith(theirs)):
            wrong.append(f"AITER {theirs[:12]}, not {ours[:12]}")
    elif not record or record != identity.get("aiter_record_sha256"):
        wrong.append("nothing shows it was built for this AITER")
    for key in SAME:
        if label.get(key) and identity.get(key) and label[key] != identity[key]:
            wrong.append(f"{key} {label[key]}, not {identity[key]}")
    wrong += [f"the label names no {key}" for key in NEEDED if not label.get(key)]
    return wrong


def judge(directory: Path, identity: dict) -> tuple[list[str], list[str]]:
    """Why the directory's modules may not be used by ``identity`` (empty: they may), and what else to say."""
    found = modules(directory) if directory.is_dir() else {}
    if not found:
        return [], ["no built module there"]
    label = read(directory)
    if label is None:
        return [
            f"{len(found)} built modules and no {LABEL}: nothing says which AITER and compiler built them"
        ], []
    listed = label.get("modules")
    if not isinstance(listed, dict) or not listed:
        return [f"invalid module list in {LABEL}"], []
    wrong = other_build(label, identity)
    wrong += [
        f"{n} is not the file the label was written for"
        for n, got in found.items()
        if listed.get(n, got) != got
    ]
    notes = []
    if unlisted := sorted(set(found) - set(listed)):
        notes.append(f"built since the label was written: {', '.join(unlisted)}")
    if not identity.get("hipcc"):
        notes.append("the compiler was not compared here")
    return wrong, notes


def write_label(directory: Path, identity: dict) -> dict:
    """Label the directory's modules as built by ``identity``; ValueError where that cannot be said."""
    found = modules(directory)
    if not found:
        raise ValueError(f"{directory} holds no built module")
    if (directory / LABEL).exists():
        old = read(directory)
        if not old or not isinstance(old.get("modules"), dict) or not old["modules"]:
            raise ValueError(f"invalid {LABEL} in {directory}")
        listed = old["modules"]
        wrong = other_build(old, identity)
        wrong += [f"{n} changed under its label" for n, got in found.items() if listed.get(n, got) != got]
        if wrong:
            raise ValueError(
                f"{directory} carries another label ({'; '.join(wrong)}): save into an empty directory"
            )
    if missing := [key for key in NEEDED if not identity.get(key)]:
        raise ValueError(f"this environment gives no {', '.join(missing)}: run this where the server runs")
    if not (identity.get("aiter_commit") or identity.get("aiter_record_sha256")):
        raise ValueError("no AITER is installed here: --aiter-commit names it")
    label = {
        "schema": SCHEMA,
        **identity,
        "gpu_archs": os.environ.get("GPU_ARCHS"),
        "modules": found,
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    part = directory / f"{LABEL}.{os.getpid()}.part"
    part.write_text(json.dumps(label, indent=1))
    part.replace(directory / LABEL)
    return label


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("label", "check"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--aiter-commit", help="AITER's commit, where the install records none")
    parser.add_argument("--image", help="the serving image's digest, sha256:...")
    args = parser.parse_args(argv)
    identity = here(args.aiter_commit, args.image)
    if args.command == "label":
        try:
            label = write_label(args.directory, identity)
        except (OSError, ValueError) as error:
            print(f"jit_cache: {error}", file=sys.stderr)
            return 1
        print(f"jit_cache: labelled {len(label['modules'])} modules in {args.directory}")
        return 0
    wrong, notes = judge(args.directory, identity)
    # A live worker can add modules while it runs. Before seeding another worker, every file needs a label.
    if not wrong and (listed := read(args.directory)):
        extra = sorted(set(modules(args.directory)) - set(listed.get("modules") or {}))
        if extra:
            wrong.append(f"unlabelled modules: {', '.join(extra)}")
        wrong += [f"this environment gives no {k}" for k in NEEDED if not identity.get(k)]
    for note in notes:
        print(f"jit_cache: {note}")
    if wrong:
        print(f"jit_cache: do not use {args.directory}: {'; '.join(wrong)}", file=sys.stderr)
        return 1
    print(f"jit_cache: {args.directory} may be used here")
    return 0


if __name__ == "__main__":
    sys.exit(main())
