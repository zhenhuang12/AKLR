# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Are the weights a server will load in the hub cache, at the revision it will take, and may they be used: part of
the dependency check (preflight.py). Nothing is downloaded and no weight is read: files are looked for by name."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

NAME = re.compile(r"[A-Za-z0-9][\w.-]*(/[A-Za-z0-9][\w.-]*)?")
REVISION = re.compile(r"\w[\w.-]*")
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".gguf", ".pt")
SHARD = re.compile(r"(.*)-(\d{5})-of-(\d{5})(\.safetensors|\.bin|\.gguf|\.pt)$")
CARD_BYTES = 1 << 16
HEADER_BYTES = 100 << 20  # a safetensors header is at most this
# what reading a file that is not what it should be can raise: whatever it is, the file is not verified
UNREADABLE = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, RecursionError)
# said with every result, so that "present" is not read as "the weights are right"
CHECKED = "file names, sizes and safetensors headers; no tensor data is read or hashed"


def server_files():
    """benchmarks/utils/files.py: the servers' own way to the snapshot a hub cache holds."""
    source = Path(__file__).resolve().parents[1] / "utils" / "files.py"
    spec = importlib.util.spec_from_file_location("preflight_server_files", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def option(command: list[str], name: str) -> str | None:
    """The value a launch command gives `name`, as `name value` or `name=value`; None without it."""
    for index, arg in enumerate(command):
        if arg == name and index + 1 < len(command):
            return command[index + 1]
        if arg.startswith(f"{name}="):
            return arg[len(name) + 1 :]
    return None


def drafts(command: list[str]) -> list[dict]:
    """The draft models a launch command names. ValueError when its speculative config is not JSON."""
    out = []
    if path := option(command, "--speculative-draft-model-path"):
        out.append({"repo": path, "revision": option(command, "--speculative-draft-model-revision")})
    if config := option(command, "--speculative-config"):
        held = json.loads(config)
        if isinstance(held, dict) and held.get("model"):
            out.append({"repo": str(held["model"]), "revision": held.get("revision")})
    return out


def named(asked, from_recipe: list[dict]) -> list[dict]:
    """What to look for: the request's weights and the recipe's draft models, each repository and revision once.
    ValueError when the request's are not {"repo", "revision"} entries."""
    listed = [asked] if isinstance(asked, dict) else list(asked or [])
    if not all(isinstance(item, dict) and isinstance(item.get("repo"), str) for item in listed):
        raise ValueError('weights must be {"repo": name, "revision": commit or absent}, or a list of them')
    out: dict = {}
    for role, items in (("model", listed), ("draft", from_recipe)):
        for item in items:
            repo, revision = item["repo"], item.get("revision")
            if "${" not in repo:  # the run's own placeholder: the request names what it stands for
                out.setdefault((repo, revision), {"repo": repo, "revision": revision, "role": role})
    # a repository named both with and without a revision is the pinned one
    return [
        entry
        for (repo, revision), entry in out.items()
        if revision or not any(other == repo and pinned for other, pinned in out)
    ]


def data_bytes(path: Path) -> int:
    """The bytes of tensors a safetensors file holds. ValueError when its size is not what its header promises; only
    the header is read."""
    size = path.stat().st_size
    with path.open("rb") as file:
        length = int.from_bytes(file.read(8), "little")
        if not 0 < length <= min(HEADER_BYTES, size - 8):
            raise ValueError("its header does not fit the file")
        header = json.loads(file.read(length))
    ends = [tensor["data_offsets"][1] for name, tensor in header.items() if name != "__metadata__"]
    if not ends:
        raise ValueError("it holds no tensor")
    if 8 + length + max(ends) != size:
        raise ValueError(f"{size} bytes, its header promises {8 + length + max(ends)}")
    return max(ends)


def file_problem(path: Path) -> tuple[str | None, int]:
    """(why a weight file cannot be taken as there, the bytes of tensors its header promises)."""
    if not path.is_file():
        return f"{path.name} is not there", 0
    try:
        if path.stat().st_size == 0:
            return f"{path.name} is empty", 0
        return None, data_bytes(path) if path.suffix == ".safetensors" else 0
    except UNREADABLE as error:
        return f"{path.name} cannot be taken as whole ({error})", 0


def index_problems(path: Path, index: Path) -> list[str]:
    """What the shards an index names lack."""
    try:
        held = json.loads(index.read_text())
        shards = sorted({str(shard) for shard in held["weight_map"].values()})
        total = (held.get("metadata") or {}).get("total_size")
        total = None if total is None else int(total)
    except UNREADABLE:
        return [f"{index.name} cannot be read"]
    if not shards:
        return [f"{index.name} names no shard"]
    lacking, data = [], 0
    for shard in shards:
        if Path(shard).is_absolute() or ".." in Path(shard).parts:
            lacking.append(f"{shard} is outside the snapshot")
            continue
        problem, size = file_problem(path / shard)
        lacking += [problem] if problem else []
        data += size
    if (
        not lacking
        and total is not None
        and all(s.endswith(".safetensors") for s in shards)
        and total != data
    ):
        lacking.append(f"{index.name} says {total} bytes of tensors, the shards hold {data}")
    return lacking


def missing_files(path: Path) -> list[str]:
    """What a snapshot lacks to be loaded, as far as names, sizes and headers show."""
    config = next((path / n for n in ("config.json", "params.json") if (path / n).is_file()), None)
    try:
        lacking = [] if config and isinstance(json.loads(config.read_text()), dict) else ["config.json"]
    except UNREADABLE:
        lacking = [f"{config.name} cannot be read"]
    lacking += [f"{f.name} is an unfinished download" for f in sorted(path.glob("*.incomplete"))]
    indexes = sorted(path.glob("*.index.json"))
    if indexes:
        gaps = [index_problems(path, index) for index in indexes]
        return lacking + (gaps[0] if all(gaps) else [])  # one complete set of shards is enough
    files = sorted(f for suffix in WEIGHT_SUFFIXES for f in path.glob(f"*{suffix}"))
    if not files:
        return [*lacking, "there is no weight file"]
    lacking += [problem for f in files if (problem := file_problem(f)[0])]
    numbered: dict = {}
    for f in files:  # name-00001-of-00002 says how many there have to be
        if found := SHARD.match(f.name):
            numbered.setdefault((found[1], int(found[3]), found[4]), set()).add(int(found[2]))
    for (stem, count, suffix), there in sorted(numbered.items()):
        if gone := sorted(set(range(1, count + 1)) - there):
            lacking.append(f"{stem}-{gone[0]:05d}-of-{count:05d}{suffix} is not there")
    return lacking


def model_card(path: Path) -> dict | None:
    """{"license", "gated": [keys]} from the front matter of a snapshot's README.md; None without one."""
    card = path / "README.md"
    if not card.is_file():
        return None
    with card.open(errors="replace") as file:
        text = file.read(CARD_BYTES)
    if not text.startswith("---"):
        return None
    head = text[3:].split("\n---", 1)[0]
    keys = dict(re.findall(r"(?m)^([A-Za-z_][\w-]*):[ \t]*(.*?)[ \t]*$", head))
    license_name = (keys.get("license_name") or keys.get("license") or "").strip("\"'")
    return {"license": license_name or None, "gated": sorted(k for k in keys if k.startswith("extra_gated_"))}


def look(weight: dict, hub: Path | None, accepted: set) -> dict:
    """One repository (or local directory) in the cache: present, missing, restricted or deferred."""
    repo, revision = weight["repo"], weight["revision"]
    entry = weight | {"resolved": None, "license": None}
    local = repo.startswith("/")
    if not local and (not NAME.fullmatch(repo) or (revision and not REVISION.fullmatch(str(revision)))):
        return entry | {"status": "missing", "why": "not a repository name and revision"}
    if local and not Path(repo).is_dir():
        return entry | {"status": "deferred", "why": "the directory is not visible here"}
    if not local and (hub is None or not hub.is_dir()):
        return entry | {"status": "deferred", "why": "the weight cache is not visible here"}
    if local:
        path = Path(repo)
    else:
        try:
            path = server_files().snapshot({"repo": repo, "revision": revision}, hub)
        except (RuntimeError, OSError) as error:
            return entry | {"status": "missing", "why": str(error)}
        entry["resolved"] = path.name
    lacking = missing_files(path)
    if not local:  # huggingface_hub leaves this beside a blob it has not finished
        blobs = sorted(path.parent.parent.glob("blobs/*.incomplete"))
        lacking += [f"blobs/{f.name} is an unfinished download" for f in blobs]
    if lacking:
        more = f"; and {len(lacking) - 3} more" if len(lacking) > 3 else ""
        return entry | {"status": "missing", "why": f"{path.name[:12]}: {'; '.join(lacking[:3])}{more}"}
    try:
        card = model_card(path) or {"license": None, "gated": []}
    except UNREADABLE as error:
        return entry | {"status": "missing", "why": f"the model card cannot be read ({error})"}
    entry["license"] = card["license"]
    said = f"{'directory' if local else 'snapshot'} {path.name[:12]}"
    if not local and not revision:
        said += ", no pinned revision: this is what the server takes now"
    said += f", license {card['license']}" if card["license"] else ", the cache names no license"
    if card["gated"] and repo not in accepted:
        gated = f"its model card gates access ({', '.join(card['gated'])})"
        return entry | {"status": "restricted", "why": f"{said}; {gated} and the request does not accept it"}
    return entry | {"status": "present", "why": said}


def judge(wanted: list[dict], hub: Path | None, accepted=()) -> dict:
    """{"status", "repos", "checked"}. The status: "missing" or "restricted" (stop), "deferred" (look again where the cache
    is), "not_named" (the request names no model, whatever else was found) or "present"."""
    repos = [look(weight, hub, set(accepted)) for weight in wanted]
    status = next(
        (s for s in ("missing", "restricted", "deferred") if any(r["status"] == s for r in repos)), None
    )
    if status is None:
        status = "present" if any(r["role"] == "model" for r in repos) else "not_named"
    return {"status": status, "repos": repos, "checked": CHECKED}
