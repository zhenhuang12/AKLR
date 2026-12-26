# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The first dependency check, before a job takes cards: is the stack the server will run the one that can do what
the sampling is for?

    preflight.py check --request request.json --out preflight.json
    preflight.py verify --preflight preflight.json --request request.json
    preflight.py weights --request request.json [--hub dir]     (on the machine, when the cache is not seen before)

Exit 0: go (pass or partial). Exit 3: blocked. Any other exit, or no document: blocked too. `verify` computes the
whole check again, so a changed input or an edited document does not pass. The document's request_file_sha256 is the
hash of the request file it answers.

The request (schema dependency-preflight-request/1): purpose (takeover, control, replay, capture), framework {name, version},
image (pinned by digest), recipe and stack (stack.json) files, aklr (the checkout; relative paths are under it),
aiter (image or stack, as the recipe), run (the workflow run the check is for, if any), env (the server process's environment), mode (enabled or disabled, default
from AKLR_DISABLE), and optionally inventory (what each image digest holds; default preflight_images.json), sources
({"aiter": dir, "aiter_image": dir}; default: the public repository at the commit), jit ({"dir": a warm
AITER_JIT_DIR}), paths ([{"op": name} or {"function": dotted}]; default: every AITER op AKLR serves and the
framework plugin's routes), weights ({"repo", "revision"} or a list: the model the server loads; the recipe's draft
models are added), hub (the HF hub cache, when it is visible here) and accepted_licenses (repositories whose terms have
been accepted: gated ones, and ones whose cache names no license), gpus.

The document's `verified` says which of the image, AITER, plugin and server parameters were verified. Any one that
was not blocks, as do weights that are not there or not accepted; "partial" is only about paths AKLR cannot take.

A path the sampling is for is `ready`, or `blocked` with its fix, or `unverified` (never a pass). The fix "upstream" (the
dependency has to route the function first) is said only when every AITER that could have the route was read in full and
none has it; what could not be read or told is `read_source` or `confirm_versions`. The whole check is
blocked when nothing is ready, or when a path waits only for something this run can set (stack.json's AITER, a
switch, prebuilt modules): sampling on the wrong stack is a wasted job.

The AKLR checkout and the AITER sources have to be their commits (preflight_checkout.py says what counts as a change):
otherwise the check is blocked, and what would have been `upstream` is `clean_checkout`.

Nothing of the sources is imported or run. git is run in the AKLR tree and in the source directories the request names,
so those have to be trusted. A kept JIT directory is judged by jit_cache.py beside this file; without it a request
that names one is blocked.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import stat
import subprocess
import sys
import tempfile
from functools import cached_property
from pathlib import Path

try:
    from . import preflight_checkout as checkout
    from . import preflight_deps as deps
    from . import preflight_weights as weights
except ImportError:  # run as a file
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import preflight_checkout as checkout
    import preflight_deps as deps
    import preflight_weights as weights

try:
    if __package__:
        from . import jit_cache
    else:
        import jit_cache
except (
    ImportError
):  # nothing here to judge a kept JIT directory with: evaluate() blocks a request that names one
    jit_cache = None

SCHEMA = "dependency-preflight/1"
REQUEST_SCHEMA = "dependency-preflight-request/1"
INVENTORY_SCHEMA = "dependency-inventory/1"
EXIT_BLOCKED = 3
EXIT_BROKEN = 2
HERE = Path(__file__).resolve().parent
AITER_REPO = "https://github.com/ROCm/aiter.git"
GROUP = "aiter.plugins"
KILL_SWITCH = "AITER_PLUGINS"
PLUGIN_SWITCH = {"sglang": "AKLR_SGLANG_PLUGIN", "vllm": "AKLR_VLLM_PLUGIN"}
SWITCHES = ("AKLR_DISABLE", "AKLR_SGLANG_PLUGIN", "AKLR_VLLM_PLUGIN", "AKLR_AITER_PLUGIN")
# capture: sample a model with AKLR on, whatever AKLR takes of it. Held to the image, commits, switches and the plugin as
# a takeover is; no path has to be ready, and the server check calls a probe kernel instead of requiring a served path.
PURPOSES = ("takeover", "control", "replay", "capture")
# fixes this run itself can apply: a path waiting on one of them blocks the whole run
HEX40 = re.compile(r"[0-9a-f]{40}")
IMAGE_RE = re.compile(r"(\S+)@(sha256:[0-9a-f]{64})")
CONTRACT = re.compile(r"\w+@\d+(\.\d+)*")
# a frame of a hotspot's stack: ".../aiter/ops/gemm.py:88 gemm"
FRAME = re.compile(
    r"(?:^|/)((?:aiter|sglang|vllm)(?:/\w+)*)\.py:\d+\s+([\w.]+)$"
)  # anything else in AKLR_DISABLE stops the server at its start
PATH_KEYS = ("aklr", "recipe", "stack", "inventory", "sources", "jit", "hub")
# the launch flags that give the tensor-parallel size, which is the number of GPUs a recipe asks for
TP_FLAGS = ("--tp", "--tp-size", "--tensor-parallel-size", "-tp")


class PreflightError(Exception):
    """The check cannot be trusted: nothing may take a card on it."""


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load(path) -> dict:
    """A preflight.json as written by `check`: its schema, verdict and input digest hold, or PreflightError."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise PreflightError(f"{path}: cannot be read: {error}") from error
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise PreflightError(f"{path}: not a {SCHEMA} document")
    if doc.get("verdict") not in ("pass", "partial", "blocked"):
        raise PreflightError(f"{path}: unknown verdict {doc.get('verdict')!r}")
    if not isinstance(doc.get("inputs"), dict) or doc.get("digest") != sha256(canonical(doc["inputs"])):
        raise PreflightError(f"{path}: its digest is not its inputs'")
    return doc


def verify(doc: dict, request: dict, require_built: bool = False, ignore: frozenset = frozenset()) -> dict:
    """The check computed again from `request`; PreflightError when anything the document says no longer holds.
    `require_built`: also refuse when a module would still be compiled while the job holds cards."""
    fresh = evaluate(request, ignore)
    for key in ("digest", "verdict", "verified", "mode", "purpose", "stack", "expected", "paths"):
        if fresh[key] != doc.get(key):
            raise PreflightError(f"the document's {key} is not what the inputs give now: run the check again")

    def resolved(of: dict) -> dict:
        return {
            r["repo"]: r["resolved"] for r in (of.get("weights") or {}).get("repos", []) if r.get("resolved")
        }

    then, now = resolved(doc), resolved(fresh)
    if moved := sorted(repo for repo in then.keys() & now.keys() if then[repo] != now[repo]):
        raise PreflightError(
            f"{moved[0]} is now at revision {now[moved[0]][:12]}, the document says {then[moved[0]][:12]}: "
            "run the check again"
        )
    if require_built and (cold := [w["why"] for w in fresh["warnings"] if w["id"] == "jit"]):
        raise PreflightError(cold[0])
    return doc


# ------------------------------------------------------------------------------------------------- reading the inputs


def git(directory: Path, *args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", *checkout.QUIET, "-C", str(directory), *args],
            capture_output=True,
            text=True,
            timeout=600,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def own_directory(path: Path) -> Path:
    """`path`, made if it is not there; PreflightError when another user owns it or could write into it."""
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    held = path.lstat()
    if not stat.S_ISDIR(held.st_mode) or held.st_uid != os.getuid() or held.st_mode & 0o022:
        raise PreflightError(f"{path} is not a directory that only this user can write: remove it")
    return path


def fetched(commit: str) -> Path:
    """AITER's public source at `commit`, kept for the next call."""
    base = Path(os.environ.get("XDG_CACHE_HOME") or tempfile.gettempdir()) / f"preflight-aiter-{os.getuid()}"
    at = own_directory(base) / commit
    if git(at, "rev-parse", "HEAD") == commit and git(at, "status", "--porcelain") == "":
        return at
    at.mkdir(parents=True, exist_ok=True)
    git(at, "init", "-q")
    if git(at, "fetch", "-q", "--depth", "1", AITER_REPO, commit) is None:
        raise PreflightError(f"AITER {commit[:12]} could not be fetched")
    if git(at, "checkout", "-q", "-f", "FETCH_HEAD") is None or git(at, "rev-parse", "HEAD") != commit:
        raise PreflightError(f"AITER {commit[:12]} could not be checked out")
    return at


class Side:
    """One AITER a server could run: the image's own or stack.json's."""

    def __init__(
        self,
        name: str,
        commit: str | None,
        given: str | None,
        versions: dict,
        ignore: frozenset = frozenset(),
    ):
        self.name, self.commit, self.versions = name, commit, dict(versions)
        self.library, self.error, self.digest = None, None, None
        # the state of the source directory, and why it is not taken for the commit it stands for
        self.checkout, self.mistrusted = None, None
        try:
            if given:
                at = Path(given).resolve()
                if not at.is_dir():
                    raise PreflightError(f"{given} is not a directory")
                head = git(at, "rev-parse", "HEAD") if (at / ".git").exists() else None
                if head and commit and head != commit:
                    self.mistrusted = f"{given} is at {head[:12]}, not {commit[:12]}"
                    raise PreflightError(self.mistrusted)
            elif commit and HEX40.fullmatch(commit):
                at = fetched(commit)
            else:
                raise PreflightError(f"no full commit of the {name} AITER is known")
            library = deps.Library(at)
            if library.name is None:
                raise PreflightError(f"{at} holds no python package")
            if not any(package.name == "aiter" for package in library.packages):
                raise PreflightError(f"{at} holds no aiter package")
            imported = [package.relative_to(library.root).as_posix() for package in library.packages]
            self.checkout = checkout.checkout_state(at, imported, ignore)
            if given:
                self.digest = self.checkout["sha256"]
            if self.checkout["state"] != "clean":
                self.mistrusted = self.checkout["why"]
                raise PreflightError(self.mistrusted)
            # leave out what a build put beside the source
            if self.checkout["packages"] != imported:
                library = deps.Library(at, only=self.checkout["packages"])
            self.library = library
            for package, version in library.pins().items():
                self.versions.setdefault(package, version)
        except (PreflightError, OSError) as error:
            self.error = str(error)

    @property
    def short(self) -> str:
        return (self.commit or "?")[:12]

    @cached_property
    def unread(self) -> list[str]:
        """What of this source was not read. While there is any, that it has no route for something is not shown."""
        if self.library is None:
            return [self.error or "no source"]
        return [
            str(path.relative_to(self.library.root))
            for package in self.library.packages
            for path in sorted(package.rglob("*.py"))
            if deps.parsed(path) is None
        ]


# ------------------------------------------------------------------------------------------------- the paths


def switch_problem(kind: str, framework: str, env: dict) -> str | None:
    """Why the server's environment would not let this kind of path serve, as `set X` / `unset X`, or None."""
    disable = env.get("AKLR_DISABLE") or "0"
    if disable == "1" or (
        disable != "0" and not all(CONTRACT.fullmatch(c.strip()) for c in disable.split(","))
    ):
        return "set AKLR_DISABLE=0"
    if kind == "provider":
        value = env.get("AKLR_AITER_PLUGIN") or "0"
        if value not in ("1", "capture") or (value == "capture" and framework != "sglang"):
            return "set AKLR_AITER_PLUGIN=1"
        if deps.falsy(env.get(KILL_SWITCH)):
            return f"unset {KILL_SWITCH}"
        return None
    name = PLUGIN_SWITCH[framework]
    return None if env.get(name) == "1" else f"set {name}=1"


def contracts_off(op: str, aklr, env: dict) -> tuple[bool, str]:
    """(does AKLR_DISABLE take this op's kernels away, which of its contracts are off), for a list of contract ids
    (the values 0 and 1 are switch_problem's)."""
    value = env.get("AKLR_DISABLE") or "0"
    provider = aklr.providers(GROUP).get(op)
    if value in ("0", "1") or provider is None:
        return False, ""
    off = {item.strip() for item in value.split(",")}
    family = aklr.contracts(provider["family"])
    own = {c for c in family if c.split("@")[0] == op} or family
    said = ", ".join(sorted(family & off))
    return bool(own) and own <= off, said


def provider_on(side: Side, op: str, aklr) -> tuple[str, str, str | None]:
    """(status, why, what is lacking) of one AITER op on one side, the switches aside."""
    if side.library is None:
        return "unverified", f"the {side.name} AITER could not be read: {side.error}", "unreadable"
    library = side.library
    if not library.plugin:
        why = f"AITER {side.short} has no plugin interface (aiter.plugin): AKLR's provider is never asked"
        return "blocked", why, "interface"
    if op not in library.routed_sites():
        return "blocked", f"AITER {side.short} does not route {op}", "interface"
    module, node = library.routed_sites()[op]
    iface = library.interface(module, node)
    provider = aklr.providers(GROUP).get(op)
    if provider is None:
        return "blocked", f"AKLR registers no selector for {op}", "adapter"
    if misfit := deps.fits(provider, iface):
        return "blocked", f"on AITER {side.short}: " + "; ".join(misfit), "adapter"
    ok, undecided, total, unmet = deps.loadable(aklr.requirements(provider["family"]), side.versions)
    if total and not ok:
        if undecided:
            return "unverified", "no schema's dependency requirements can be told", "unreadable"
        return (
            "blocked",
            f"none of the family's {total} schemas loads: unmet {', '.join(sorted(unmet))}",
            "deps",
        )
    return "ready", f"routed by AITER {side.short}, AKLR's selector fits, {ok} of {total} schemas load", None


# what is not known about a side, and the fix that finds it out
FIND_OUT = {"unread": "read_source", "versions": "confirm_versions"}


def shown(side: Side, said: str, lacking: str | None) -> tuple[str, str]:
    """(what a side is shown to be for an op, in words), from provider_on's answer: "ready"; "unread", its source was
    not read in full; "versions", what its kernels require cannot be told; or what it lacks: "interface", "adapter",
    "deps"."""
    if lacking == "unreadable":
        return ("unread" if side.library is None else "versions"), said
    if lacking == "interface" and side.unread:
        more = f"{len(side.unread)} of its files could not be parsed, {side.unread[0]} first"
        return "unread", f"{said}, but {more}"
    return lacking or "ready", said


def remedy(target: str, control: str | None) -> str | None:
    """The fix code of a path, from what the serving AITER (target) and stack.json's (control; None when the server runs
    that one) are shown to be. "upstream" only when each was read and has no interface for the path."""
    if target == "ready":
        return None
    if target in FIND_OUT:
        return FIND_OUT[target]
    if control == "ready":
        return "use_stack_aiter"
    if target != "interface":  # the serving AITER has the route
        return "aklr_adapter"
    if control in FIND_OUT:
        return FIND_OUT[control]
    return "aklr_adapter" if control in ("adapter", "deps") else "upstream"


def route_on(framework: dict, aklr) -> tuple[str, str, str | None]:
    routes = aklr.framework_routes(framework["name"])
    admitted = [t for t, (_, _, versions) in routes.items() if deps.admits(versions, framework["version"])]
    if not admitted:
        why = f"no AKLR route admits {framework['name']} {framework['version']}"
        return "blocked", why, "adapter"
    return "ready", f"{len(admitted)} of {len(routes)} AKLR routes admit {framework['version']}", None


def function_on(
    function: str, sides: list, framework: dict, aklr, env: dict
) -> tuple[str, str, str | None, str]:
    """(status, why, fix code, kind) of a function of a dependency (preflight_deps.judge)."""
    stacks = [
        {
            "name": s.name,
            "sources": [s.library] if s.library else [],
            # a flydsl not recorded for the other AITER is unknown: it is not the serving one's
            "versions": ({"flydsl": None} if index else {}) | s.versions,
        }
        for index, s in enumerate(sides)
    ]
    said = deps.judge(function, aklr, stacks, framework, env | {"AKLR_AITER_PLUGIN": "1"})
    row = said["stacks"][0]
    kind = "route" if row["status"] == "framework_route" else "provider"
    status = {"native": "ready", "unknown": "unverified"}.get(said["verdict"], "blocked")
    code = said["code"]
    if said["verdict"] == "not_enabled" and row["status"] == "bypass":
        code = "upstream"
    why = f"{said['said']}: {said['why']}"
    if status == "ready":
        return status, why, code, kind
    for side, other in zip(sides[1:], said["stacks"][1:]):
        why += f"; on {other['name']}'s AITER {side.short}: {other['why']}"
    # an AITER function lacks an interface only when every AITER was read and none has one
    if code in (None, "upstream") and function.split(".")[0] == "aiter":
        states = []
        for side, other in zip(sides, said["stacks"]):
            if side.unread or other["status"] == "no_source":
                states.append("unread")
            elif other["status"] == "unknown":
                states.append("versions" if "schemas_of_family" in other else "unread")
        if states:
            code = FIND_OUT["unread" if "unread" in states else "versions"]
    return status, why, code, kind


def fix(code: str, framework: str, stack: dict, setting: str | None = None) -> dict:
    commit = str(stack.get("aiter") or "")[:12]
    text = {
        "use_stack_aiter": f'serve on stack.json\'s AITER {commit}: "aiter": "stack" in the recipe, then check again; '
        f"in an isolated environment: bash scripts/install_aklr.sh <cache dir> {framework} stack",
        "set_env": f"{setting} in the server's environment, then check again",
        "pin_image": "name the image by digest (name:tag@sha256:...), not latest",
        "add_inventory": "record what this image digest holds in preflight_images.json",
        "prebuild": "build AITER's modules before the job takes cards, or give it a warm AITER_JIT_DIR (jit.dir)",
        "drop_jit_cache": "leave that JIT directory out, or give an empty one; a kept one is labelled where its modules "
        "were built: python benchmarks/workload/jit_cache.py label <dir>",
        "aklr_adapter": "AKLR needs an adapter for this op at this version and shape",
        "upstream": "the dependency has to route the function first",
        "clean_checkout": "a checkout is not the commit it stands for: commit or remove what is listed, or give a "
        "clean checkout of that commit, then check again",
        "read_source": "what an AITER offers was not read: give the source of that exact commit (sources in the "
        "request), then check again; nothing is concluded about the dependency until it is read",
        "confirm_versions": "a version the kernels require is not recorded for that AITER: record it in "
        "preflight_images.json (the image's packages, or that AITER commit's entry), then check again",
        "pin_versions": "name exact versions and full commits",
        "match_recipe": "make the request's aiter and image the recipe's and stack.json's",
        "enable_contract": "take the op's contract out of AKLR_DISABLE if this path is meant to serve",
        "name_used": "give each candidate as its path under aklr/plugins and each hotspot with its stack",
        "match_requires": "start from a kernel whose requirements this stack meets, or serve on a stack that meets them",
        "match_launch": "the recipe has to start this framework on its GPU count, and the request must not contradict "
        "the recipe's launch command and environment",
        "fetch_weights": "put the weights at that revision in the hub cache (this check downloads nothing), then "
        "check again",
        "accept_license": "the license is not verified, or the model card gates access: give the snapshot the model "
        "card that names the license, or have the owner of the machine accept the terms and name the repository in "
        "accepted_licenses",
    }[code]
    return {"code": code, "text": text}


def path_id(item: dict) -> str:
    if item.get("op"):
        return f"provider:aiter:{item['op']}"
    if item.get("contract"):
        return f"contract:{item['contract']}"
    if item.get("function"):
        return f"function:{item['function']}"
    return f"routes:{item.get('routes')}"


def kernel_paths(item: dict, framework: str, aklr, root: Path) -> list[dict] | None:
    """The paths a kernel can be served through (one of them is enough), or None when that cannot be told."""
    path = str(item.get("kernel"))
    parts = path.split("/")
    if parts[:2] != ["aklr", "plugins"] or "impls" not in parts:
        return None
    if parts[2] == framework:
        return [{"routes": framework}]
    if parts[2:4] != ["aiter", "provider"] or parts.index("impls") != 5:
        return None
    family = root / "/".join(parts[:5])
    contract = item.get("contract")
    if not contract and (root / path).is_file():
        contract = json.loads((root / path).read_text()).get("contract_id")
    if contract:
        name = str(contract).split("@")[0]
    else:  # impls/<language>/<name, which starts with the contract's>/<hash>.json
        directory = path.split("/impls/")[1].split("/")[1:2]
        known = {c.split("@")[0] for c in aklr.contracts(family)}
        name = max((c for c in known if directory and directory[0].startswith(c)), key=len, default=None)
    if not name:
        return None
    providers = aklr.providers(GROUP)
    ops = sorted(op for op, p in providers.items() if p["family"] == family and name in p["serves"])
    return [{"op": op} for op in ops] or [{"contract": name}]


def frame_paths(frames: list, framework: str, sides: list, aklr) -> list[tuple[str, dict]]:
    """(frame, path) for each frame of a hotspot's stack that is a function AKLR could take over."""
    out = []
    for frame in frames:
        found = FRAME.search(str(frame).strip())
        if not found:
            continue
        module = found[1].replace("/", ".").removesuffix(".__init__")
        function = found[2]
        if not module.startswith("aiter."):
            if f"{module}.{function}" in aklr.framework_routes(framework):
                out.append((str(frame), {"routes": framework}))
            continue
        ops = set()
        for side in sides:
            if side.library and side.library.plugin:
                for op, (at, node) in side.library.routed_sites().items():
                    called = side.library.interface(at, node)["function"]
                    if at == module and called == function.rsplit(".", 1)[-1]:
                        ops.add(op)
        out += [(str(frame), {"op": op}) for op in sorted(ops)]
    return out


def round_needs(used, framework: str, sides: list, aklr, root: Path) -> tuple[list, list[str]]:
    """What the round needs, each as (what asks for it, the paths of which one must be ready, whether it is only a
    hint: a hotspot the round may or may not take up), and the entries of `used` that cannot be placed. A new
    interface's attach points ({"attach": frames}) are judged apart (attach_rows)."""
    if used is None:
        return [], []
    if not isinstance(used, list) or not all(isinstance(item, dict) for item in used):
        raise PreflightError("used must be a list of the round's candidates and hotspots, or null")
    needs, unplaced = [], []
    for item in used:
        if isinstance(item.get("attach"), list):
            continue
        if item.get("op") or item.get("function") or item.get("routes") == framework:
            needs.append((path_id(item), [item], False))
        elif item.get("kernel"):
            paths = kernel_paths(item, framework, aklr, root)
            if paths:
                needs.append((str(item["kernel"]), paths, False))
            else:
                unplaced.append(str(item["kernel"]))
        elif isinstance(item.get("frames"), list):
            found = frame_paths(item["frames"], framework, sides, aklr)
            needs += [(frame, [path], True) for frame, path in found]
        else:
            unplaced.append(json.dumps(item))
    return needs, unplaced


def attach_rows(frames: list, framework: str, sides: list, aklr, env: dict) -> list[dict]:
    """Where a new AKLR interface for a hotspot could attach on the stack that serves: a function of the framework
    (its plugin routes it), or an AITER op the server's AITER already routes. AKLR's selector is what is to be
    written, so it is not asked for."""
    target, pinned = sides[0], sides[-1]

    def point(side, op):
        if side.library and side.library.plugin and op in side.library.routed_sites():
            return "ready"
        return "unread" if side.unread else "interface"

    def still_open(side, op, after):
        """What a route alone does not settle about an attach point, said so that it is not read as ready to serve."""
        _, said, lacking = provider_on(side, op, aklr)
        if lacking in ("adapter", "deps"):
            return f"; {after}AKLR's selector still has to be checked against it ({said})"
        if lacking == "unreadable":
            return f"; {after}the dependency versions still have to be confirmed ({said})"
        return ""

    def row(point, kind, why, code=None):
        setting = switch_problem(kind, framework, env)
        if code is None and setting:
            code, why = "set_env", f"{why}; off in the server: {setting}"
        status = "blocked" if code else "ready"
        return {"point": point, "status": status, "why": why, "code": code, "setting": setting}

    out = []
    for frame in frames:
        found = FRAME.search(str(frame).strip())
        if not found:
            continue
        module = found[1].replace("/", ".").removesuffix(".__init__")
        dotted = f"{module}.{found[2]}"
        if module.startswith(f"{framework}."):
            out.append(row(dotted, "route", f"a {framework} function, which its plugin can route"))
            continue
        if not module.startswith("aiter."):
            continue
        ops = sorted({path["op"] for _, path in frame_paths([frame], framework, sides, aklr)})
        for op in ops:
            have = point(target, op)
            if have == "ready":
                why = f"AITER {target.short} routes {op}{still_open(target, op, '')}"
                out.append(row(f"aiter:{op}", "provider", why))
                continue
            other = None if target is pinned else point(pinned, op)
            why = (
                f"the {target.name} AITER was not read in full: whether it routes {op} is not known"
                if have == "unread"
                else f"AITER {target.short} does not route {op}: an external kernel is never asked there"
            )
            if other:
                said = {
                    "ready": "routes it",
                    "unread": "was not read in full",
                    "interface": "does not route it",
                }
                why += f"; {pinned.name}'s AITER {pinned.short} {said[other]}"
            if other == "ready":
                why += still_open(pinned, op, "after switching, ")
            out.append(row(f"aiter:{op}", "provider", why, remedy(have, other)))
        if not ops:
            unread = [side for side in sides if side.unread]
            if unread:
                why = f"the {unread[0].name} AITER was not read in full, so no route for it is not shown"
                out.append(row(dotted, "provider", f"{why}: {unread[0].unread[0]}", "read_source"))
            else:
                out.append(row(dotted, "provider", "no AITER read here routes this function", "upstream"))
    return out


def judged_paths(
    request: dict, framework: dict, stack: dict, sides: list, aklr, env: dict, needs: list
) -> list[dict]:
    target, pinned = sides[0], sides[-1]
    wanted = request.get("paths")
    if wanted is None:
        wanted = [{"op": op} for op in sorted(aklr.providers(GROUP))] + [{"routes": framework["name"]}]
    if not isinstance(wanted, list) or not wanted:
        raise PreflightError("paths must be a list of at least one path, or null")
    listed = {item.get("id") or path_id(item) for item in wanted}
    for _, paths, _ in needs:
        for item in paths:
            if path_id(item) not in listed:
                listed.add(path_id(item))
                wanted = [*wanted, item]
    keeps = request.get("aiter_stack") == request.get("aiter")  # then a hotspot is a hint, not something used
    needed = {path_id(item) for _, paths, hint in needs if not (hint and keeps) for item in paths}
    out = []
    for item in wanted:
        op, function = item.get("op"), item.get("function")
        code, target_name, params, setting = None, None, [], None
        if op:
            kind, default_id = "provider", f"provider:aiter:{op}"
            status, why, lacking = provider_on(target, op, aklr)
            if status != "ready":
                have, why = shown(target, why, lacking)
                other = None
                if target is not pinned:
                    _, said, missing = provider_on(pinned, op, aklr)
                    other, said = shown(pinned, said, missing)
                    why = f"{why}; on stack.json's AITER {pinned.short}: {said}"
                code = remedy(have, other)
            for side in (pinned, target):  # the fixed version's parameters, when it has the op
                if side.library and side.library.plugin and op in side.library.routed_sites():
                    module, node = side.library.routed_sites()[op]
                    iface = side.library.interface(module, node)
                    target_name, params = f"{module}.{iface['function']}", iface["positional"]
                    break
        elif function:
            default_id = f"function:{function}"
            status, why, code, kind = function_on(function, sides, framework, aklr, env)
            target_name = function
        elif item.get("contract"):
            kind, default_id = "provider", f"contract:{item['contract']}"
            status, code = "blocked", "aklr_adapter"
            why = f"no AKLR selector offers aiter a kernel of {item['contract']}"
        elif item.get("routes") == framework["name"]:
            kind, default_id = "route", f"routes:{framework['name']}"
            status, why, lacking = route_on(framework, aklr)
            code = "aklr_adapter" if lacking else None
        else:
            raise PreflightError(f"a path names an op, a function or routes: {item}")
        setting = switch_problem(kind, framework["name"], env)
        if setting and (status == "ready" or code == "set_env"):
            status, code, why = "blocked", "set_env", f"{why}; off in the server: {setting}"
        if op:  # contracts turned off on purpose: that path alone is out
            off, said = contracts_off(op, aklr, env)
            if off and status == "ready":  # left out on purpose, not by the stack
                status, code, why = "blocked", "enable_contract", f"{why}; AKLR_DISABLE turns off {said}"
            elif said:
                why = f"{why}; AKLR_DISABLE turns off {said}"
        out.append(
            {
                "id": item.get("id") or default_id,
                "used": default_id in needed,
                "kind": kind,
                "target": target_name,
                "params": params,
                "status": status,
                "why": why,
                "fix": fix(code, framework["name"], stack, setting) if code and status != "ready" else None,
                "also": fix("set_env", framework["name"], stack, setting)
                if setting and status != "ready" and code != "set_env"
                else None,
            }
        )
    return out


# ------------------------------------------------------------------------------------------------- the server


def server_params(recipe: dict, request: dict, asked: dict, framework: str) -> list[str]:
    """Why the server would not start with the recipe's parameters, as far as that shows without starting it. `asked`
    is the request's environment."""
    launch = recipe.get("launch") if isinstance(recipe.get("launch"), dict) else {}
    command, env, gpus = launch.get("command"), launch.get("env"), recipe.get("gpus")
    if not (isinstance(command, list) and command and all(isinstance(arg, str) for arg in command)):
        return ["the recipe has no launch command"]
    wrong = []
    if not any(arg == framework or arg.startswith(f"{framework}.") for arg in command):
        wrong.append(f"the recipe's command does not start {framework}")
    if type(gpus) is not int or gpus < 1:
        wrong.append("the recipe names no GPU count")
    else:
        sizes = {size for flag in TP_FLAGS if (size := weights.option(command, flag)) is not None}
        if sizes - {str(gpus)}:
            wrong.append(f"the recipe asks for {gpus} GPUs, its command for {', '.join(sorted(sizes))}")
        if request.get("gpus") not in (None, gpus):
            wrong.append(f"the request asks for {request['gpus']} GPUs, the recipe for {gpus}")
    if not isinstance(env, dict):
        return [*wrong, "the recipe has no launch environment"]
    for key, value in env.items():
        if key not in SWITCHES and "${" not in str(value) and asked.get(key, str(value)) != str(value):
            wrong.append(f"the request sets {key} to another value than the recipe")
    return wrong


# ------------------------------------------------------------------------------------------------- the check


def evaluate(request: dict, ignore: frozenset = frozenset()) -> dict:
    """preflight.json's content for a request. `ignore`: resolved paths of the check's own files, which a checkout
    may hold without being changed by them."""
    if not isinstance(request, dict) or request.get("schema") != REQUEST_SCHEMA:
        raise PreflightError(f"the request is not a {REQUEST_SCHEMA}")
    if importlib.util.find_spec("packaging") is None:
        raise PreflightError("the packaging module is not installed: no version requirement can be judged")
    purpose = request.get("purpose")
    if purpose not in PURPOSES:
        raise PreflightError(f"purpose must be one of {', '.join(PURPOSES)}")
    framework = dict(request.get("framework") or {})
    name, version = framework.get("name"), str(framework.get("version") or "")
    if name not in PLUGIN_SWITCH:
        raise PreflightError(f"framework must be one of {', '.join(PLUGIN_SWITCH)}")
    around = next((p for p in HERE.parents if (p / "pyproject.toml").is_file()), HERE)
    aklr_dir = Path(request.get("aklr") or around).resolve()
    if not (aklr_dir / "pyproject.toml").is_file():
        raise PreflightError(f"{aklr_dir} is not an AKLR checkout")

    def at(value) -> Path:
        path = Path(value)
        return path if path.is_absolute() else aklr_dir / path

    def read(key: str, default: Path | None = None) -> tuple[dict, str]:
        if not request.get(key) and default is None:
            raise PreflightError(f"the request names no {key}")
        data = (at(request[key]) if request.get(key) else default).read_bytes()
        return json.loads(data), sha256(data)

    recipe, recipe_sha = read("recipe")
    stack, stack_sha = read("stack")
    inventory, inventory_sha = read("inventory", HERE / "preflight_images.json")
    if inventory.get("schema") != INVENTORY_SCHEMA:
        raise PreflightError(f"the inventory is not a {INVENTORY_SCHEMA}")
    asked = {str(k): str(v) for k, v in (request.get("env") or {}).items()}
    launch = recipe.get("launch") if isinstance(recipe.get("launch"), dict) else {}
    of_recipe = launch.get("env") if isinstance(launch.get("env"), dict) else {}
    # the server starts with the recipe's environment and the run's own on top of it; the switches are the run's
    env = {str(k): str(v) for k, v in of_recipe.items() if k not in SWITCHES and "${" not in str(v)} | asked
    mode = request.get("mode") or ("disabled" if env.get("AKLR_DISABLE") == "1" else "enabled")
    if mode not in ("enabled", "disabled"):
        raise PreflightError("mode must be enabled or disabled")
    source = request.get("aiter")
    stated = request.get("aiter_stack")
    if stated not in (None, "image", "stack"):
        raise PreflightError("aiter_stack is image, stack, or null when the request does not say")
    image = str(request.get("image") or "")
    pinned_commit = str(stack.get("aiter") or "")

    checks, blockers = [], []

    def check(identifier: str, problems: list[str], said: str, code: str | None = None) -> None:
        checks.append({"id": identifier, "ok": not problems, "why": "; ".join(problems) or said})
        if problems and code:
            blockers.append(fix(code, name, stack))

    # the image is one image, by digest
    matched = IMAGE_RE.fullmatch(image)
    digest = matched[2] if matched else None
    wrong = [] if matched else [f"{image or 'no image'} is not pinned by digest"]
    wrong += [f"{image} is a latest tag"] if image.split("@")[0].endswith(":latest") else []
    check("image_digest", wrong, f"pinned at {str(digest)[:19]}", "pin_image")

    # every version is one exact version
    wrong = (
        [] if re.fullmatch(r"\d+(\.\d+)+[\w.+-]*", version) else [f"{name} version {version!r} is not exact"]
    )
    wrong += [] if source in ("image", "stack") else [f"aiter must be image or stack, not {source!r}"]
    wrong += (
        [] if HEX40.fullmatch(pinned_commit) else [f"stack.json's aiter {pinned_commit!r} is not a commit"]
    )
    if source == "stack" and not IMAGE_RE.fullmatch(str(stack.get(f"{name}_image") or "")):
        wrong.append(f"stack.json's {name}_image is not pinned by digest")
    tree = checkout.checkout_state(aklr_dir, ["aklr"], ignore)
    stated_commit = request.get("aklr_commit")
    commit = tree["head"] or stated_commit
    wrong += [] if commit else ["the AKLR tree is no git checkout and the request declares no aklr_commit"]
    check("versions_pinned", wrong, "exact versions and commits", "pin_versions")

    # what is read and served is the commit named, and nothing else
    wrong = [] if tree["state"] == "clean" else [f"AKLR: {tree['why']}"]
    if tree["head"] and stated_commit not in (None, tree["head"]):
        wrong.append(
            f"the AKLR checkout is at {tree['head'][:12]}, the request says {str(stated_commit)[:12]}"
        )
    check("aklr_checkout", wrong, f"AKLR is {tree['why']}", "clean_checkout")

    # what the image holds is what is declared
    held = (inventory.get("images") or {}).get(digest) if digest else None
    packages = dict((held or {}).get("packages") or {})
    wrong = [] if held else [f"nothing is recorded about {digest or image}"]
    if held:
        if held.get("framework") != {"name": name, "version": version}:
            wrong.append(f"the image holds {held.get('framework')}, the request says {name} {version}")
        wrong += [f"the image's {p} is not recorded" for p in ("amd-aiter", "flydsl", "triton", "torch", name)
                  if p not in packages]  # fmt: skip
    check("inventory", wrong, "the image's recorded versions are the declared ones", "add_inventory")

    # the recipe's AITER and stack.json's image: the combination that was verified
    wrong = []
    if recipe.get("aiter", "image") != source:
        wrong.append(
            f"the recipe serves on the {recipe.get('aiter', 'image')} AITER, the request says {source}"
        )
    if source == "stack":
        pinned_image = IMAGE_RE.fullmatch(str(stack.get(f"{name}_image") or ""))
        if not pinned_image or pinned_image[2] != digest:
            wrong.append(f"stack.json's AITER is verified on {stack.get(f'{name}_image')}, not {image}")
    check("recipe_stack", wrong, "the recipe's AITER on the image it is verified on", "match_recipe")
    wrong = (
        [] if stated in (None, source) else [f"the request keeps the {stated} AITER, the run takes {source}"]
    )
    check("stated_stack", wrong, f"the request says: {stated or 'nothing'}", "match_recipe")

    # the server's parameters, and the weights it loads
    wrong = server_params(recipe, request, asked, name)
    command = [arg for arg in launch.get("command") or [] if isinstance(arg, str)]
    try:
        from_recipe = weights.drafts(command)
    except ValueError:
        from_recipe, wrong = [], [*wrong, "the recipe's speculative config is not JSON"]
    check("server_params", wrong[:8], "the recipe's command starts the server; nothing here contradicts it",
          "match_launch")  # fmt: skip
    try:
        wanted_weights = weights.named(request.get("weights"), from_recipe)
    except ValueError as error:
        raise PreflightError(str(error)) from None
    hub = at(request["hub"]) if request.get("hub") else None
    found = weights.judge(wanted_weights, hub, request.get("accepted_licenses") or [])
    said = {
        "deferred": "not looked at here, where the cache is not visible: run `preflight.py weights` on the machine "
        "before the server starts",
        "not_named": "the request names no model weights: nothing is known about them",
    }.get(found["status"]) or "; ".join(f"{r['repo']}: {r['why']}" for r in found["repos"])
    for identifier, status, code in (("weights", "missing", "fetch_weights"), ("license", "restricted", "accept_license")):  # fmt: skip
        check(
            identifier,
            [f"{r['repo']}: {r['why']}" for r in found["repos"] if r["status"] == status][:8],
            said,
            code,
        )

    # the AITER the server runs, and stack.json's (the one a fix would move to)
    sources = request.get("sources") or {}
    recorded = (inventory.get("aiter") or {}).get(pinned_commit) or {}
    stack_versions = {k: packages[k] for k in (name, "triton", "torch", "mori") if k in packages}
    stack_versions |= {k: recorded[k] for k in ("flydsl",) if k in recorded}
    if "amd-aiter" in recorded:
        stack_versions |= {"amd-aiter": recorded["amd-aiter"], "aiter": recorded["amd-aiter"]}
    stacked = Side(
        "stack.json",
        pinned_commit,
        at(sources["aiter"]) if sources.get("aiter") else None,
        stack_versions,
        ignore,
    )
    if source == "stack":
        sides = [stacked]
    else:
        own = (held or {}).get("aiter_commit")
        given = at(sources["aiter_image"]) if sources.get("aiter_image") else None
        image_versions = packages | ({"aiter": packages["amd-aiter"]} if "amd-aiter" in packages else {})
        sides = [Side("image", own, given, image_versions, ignore), stacked]
    target = sides[0]
    wrong = []
    if target.library is None:
        wrong = [f"the {target.name} AITER the server runs could not be read: {target.error}"]
    check("aiter_source", wrong, f"the {target.name} AITER was read", "read_source")
    wrong = [f"the {side.name} AITER: {side.mistrusted}" for side in sides if side.mistrusted]
    check("aiter_checkout", wrong, "no AITER source differs from its commit", "clean_checkout")

    aklr = deps.Aklr(aklr_dir)
    needs, unplaced = round_needs(request.get("used"), name, sides, aklr, aklr_dir)
    wrong = [f"cannot tell which interface {item} goes through" for item in unplaced[:8]]
    said = f"{len(needs)} things the round needs" if needs else "nothing named: no candidate and no hotspot"
    check("used", wrong, said, "name_used")
    judged = judged_paths(request, framework, stack, sides, aklr, env, needs)
    takeover = purpose == "takeover"
    served = env
    if (
        takeover and mode == "disabled"
    ):  # AKLR is off in this sampling: judge what taking over would then find
        on = served = env | {"AKLR_DISABLE": "0", PLUGIN_SWITCH[name]: "1", "AKLR_AITER_PLUGIN": "1"}
        judged = judged_paths(request, framework, stack, sides, aklr, on, needs)
    also = [p.pop("also") for p in judged]

    # a hotspot no interface is found for holds nothing back, and is still listed
    unmapped = [
        [str(f) for f in item["frames"]]
        for item in request.get("used") or []
        if isinstance(item.get("frames"), list) and not frame_paths(item["frames"], name, sides, aklr)
    ]

    # a new interface: at least one point of each hotspot has to be attachable on this stack
    attached, wrong = [], []
    for item in request.get("used") or []:
        if not (takeover and isinstance(item.get("attach"), list)):
            continue
        rows = attach_rows(item["attach"], name, sides, aklr, served)
        attached.append({"asked": [str(f) for f in item["attach"]], "points": rows})
        if any(row["status"] == "ready" for row in rows):
            continue
        said = "; ".join(f"{row['point']}: {row['why']}" for row in rows[:3])
        wrong.append(
            f"nothing of the hotspot can be attached to ({said or 'no function of it is one AKLR hooks'})"
        )
        # "upstream" only when every point says it; no point at all shows nothing about a dependency
        order = {"use_stack_aiter": 0, "set_env": 1, "read_source": 2, "upstream": 3}
        best = min(rows, key=lambda row: order[row["code"]], default=None)
        code = best["code"] if best else "name_used"
        blockers.append(fix(code, name, stack, best["setting"] if best else None))
    check("attach", wrong, f"{len(attached)} hotspots have a point to attach to")

    # what each named kernel requires is what this stack holds
    wrong, codes = [], []
    for row in request.get("requires") or []:
        for library, spec in (row.get("requires") or {}).items():
            if library == "hip":  # the toolchain's: no dependency changes it
                continue
            have = target.versions.get(library)
            met = deps.meets(spec, have) if have else None
            if met is True:
                continue
            wrong.append(f"{row.get('of')} requires {library}{spec}, the {source} AITER's stack has "
                         f"{have or 'no recorded version of it'}")  # fmt: skip
            other = stacked.versions.get(library)
            better = source == "image" and other and deps.meets(spec, other)
            codes.append("use_stack_aiter" if better else "match_requires")
    check("requires", wrong[:8], "every kernel named here loads on this stack")
    blockers += [fix(code, name, stack) for code in dict.fromkeys(codes)]

    if takeover:  # a switch a path of the run goes through, left off; an AITER that cannot ask needs none
        can_ask = target.library is None or bool(target.library.plugin)
        kinds = {p["kind"] for p in judged}
        wrong = [
            problem
            for kind in ("route", "provider")
            if kind in kinds
            and (kind == "route" or can_ask)
            and (problem := switch_problem(kind, name, served))
        ]
        check("plugin_on", list(dict.fromkeys(wrong)), "the plugins the paths go through are switched on")
    elif purpose == "replay":
        check("plugin_on", [], "a replay: AKLR is not taking over")

    lacking = [p for p in judged if p["status"] != "ready" and (p["fix"] or {}).get("code") != "set_env"]
    check("interface", [f"{p['id']}: {p['why']}" for p in lacking][:8], "every path's interface fits")
    off = [p for p in judged if "set_env" in {(p["fix"] or {}).get("code")}] + [a for a in also if a]
    check(
        "enabled", [f"{p.get('id', 'a path')}: {p.get('why', p.get('text'))}" for p in off][:8], "switches on"
    )

    # AITER imports a built module by its file name: a kept directory is used by the build its label names, or not
    named = ((request.get("jit") or {}).get("dir"), env.get("AITER_JIT_DIR"))
    jit_dirs = dict.fromkeys(at(directory) for directory in named if directory)
    if jit_dirs and jit_cache is None:
        said = "no jit_cache.py beside the check to judge the JIT directory with: leave the directory out"
        check("jit_cache", [said], said, "drop_jit_cache")
    elif jit_dirs:
        identity = {
            "aiter_commit": target.commit,
            "aiter_record_sha256": (held or {}).get("aiter_record_sha256") if source == "image" else None,
            "torch": target.versions.get("torch"),
            "image": digest,
        }
        wrong, said = [], []
        for directory in jit_dirs:
            bad, notes = jit_cache.judge(directory, identity)
            wrong += [f"{directory}: {why}" for why in bad]
            said += [f"{directory}: {note}" for note in notes]
        check(
            "jit_cache", wrong, "; ".join(said) or "every module there is as its label says", "drop_jit_cache"
        )

    # nothing is compiled while the job holds cards: required when the request asks for it, else a warning
    wrong, warnings = [], []
    if source == "stack":
        builds = recorded.get("import_builds") or ["module_aiter_core"]
        warm = (request.get("jit") or {}).get("dir")
        missing = [m for m in builds if not (warm and (at(warm) / f"{m}.so").is_file())]
        if missing:
            wrong.append(
                f"AITER {pinned_commit[:12]} ships no built {', '.join(missing)} and no warm AITER_JIT_DIR holds "
                "them: the server would compile them on the cards"
            )
        said = f"built modules found in {warm}"
        seconds = recorded.get("import_build_seconds") or {}
        minutes = math.ceil(sum(seconds.get(m, 0) for m in missing) / 60) or None
    else:
        wrong += (
            []
            if (held or {}).get("prebuilt_modules")
            else ["the image is not recorded to ship built modules"]
        )
        said, minutes = "the image ships its AITER's built modules", None
    if request.get("require_built"):
        check("jit", wrong, said, "prebuild")
    elif wrong:
        warnings.append({"id": "jit", "why": wrong[0], "minutes": minutes})

    # a capture is excused from one thing only: that the load itself has to be taken over. Every other switch and
    # interface is held to, listed or not: what AKLR could have taken and was not let would read as a gap of AKLR's
    asks = purpose == "capture" and (target.library is None or bool(target.library.plugin))
    if purpose == "capture":
        wrong = [] if mode == "enabled" else ["a capture runs with AKLR on"]
        wrong += [] if env.get(PLUGIN_SWITCH[name]) == "1" else [f"{PLUGIN_SWITCH[name]}=1 is not set"]
        # a contract turned off, on a listed path or in a route's kernels, reads as a gap of AKLR's too
        if (disable := env.get("AKLR_DISABLE") or "0") not in ("0", "1"):
            off = sorted(item.strip() for item in disable.split(",") if CONTRACT.fullmatch(item.strip()))
            wrong += [f"AKLR_DISABLE turns off {', '.join(off[:8])}"] if off else []
        if asks and (setting := switch_problem("provider", name, env)):
            wrong.append(f"AITER {target.short} can ask AKLR and the server does not let it: {setting}")
        wrong += [f"{p['id']}: {p['why']}" for p in judged if (p["fix"] or {}).get("code") == "set_env"][:3]
        check("capture_on", wrong, "AKLR's plugin is switched on", None)

    if tree["state"] != "clean":  # nor is it known then what AKLR would ask of a dependency

        def held_back(item: dict | None) -> dict | None:
            return fix("clean_checkout", name, stack) if item and item["code"] == "upstream" else item

        judged = [p | {"fix": held_back(p["fix"])} for p in judged]
        blockers = [held_back(item) for item in blockers]
        also = [held_back(item) for item in also]

    controls = {}
    if purpose not in ("takeover", "capture"):
        if purpose == "control":
            wrong = [] if mode == "disabled" else ["a control runs with AKLR off"]
            check("control_off", wrong, "AKLR is off")
            if wrong:
                blockers.append(fix("set_env", name, stack, "set AKLR_DISABLE=1"))
        controls = {"target": {"aiter": target.commit, "paths": judged}}
        judged = [p | {"status": "not_requested", "why": f"{purpose}: AKLR is not taking over", "fix": None}
                  for p in judged]  # fmt: skip

    ready = [p for p in judged if p["status"] == "ready"]
    unreadable = takeover and source == "image" and stacked.library is None
    reasons = [
        f"{c['id']}: {c['why']}" for c in checks if not c["ok"] and c["id"] not in ("interface", "enabled")
    ]
    by_id = {p["id"]: p for p in judged}
    if takeover:
        # A stack the request says it keeps excuses what that stack cannot do, never a switch the run forgot.
        def excused(path: dict) -> bool:
            return stated == source and (path.get("fix") or {}).get("code") != "set_env"

        unmet = []
        for asked, paths, hint in needs:
            rows = [by_id[path_id(item)] for item in paths]
            if any(row["status"] == "ready" for row in rows) or (hint and all(map(excused, rows))):
                continue
            unmet.append((asked, rows))
        if unmet:  # what this round uses holds it back
            asked, rows = unmet[0]
            said = "; ".join(f"{p['id']}: {p['why']}" for p in rows[:3])
            reasons.append(f"{len(unmet)} of what this round uses cannot be taken over ({asked}: {said})")
        named = attached or any(not hint for _, _, hint in needs)
        left = [p for p in judged if p["status"] != "ready" and not excused(p)]
        if not named and left:  # sampling or diagnosis: the request has to say which stack it keeps
            said = sorted({f"{(p['fix'] or {}).get('code')}: {p['why']}" for p in left})
            reasons.append(
                f"no candidate or interface is named and {len(left)} paths cannot be taken over ({said[0]}); "
                "name what the round uses, or say which AITER stack it keeps (aiter_stack: image, or aiter_stack: stack)"
            )
    if unreadable and any(p["status"] != "ready" for p in judged):
        reasons.append(
            f"stack.json's AITER could not be read, so what would fix a path is unknown: {stacked.error}"
        )
    if takeover and not ready:
        reasons.append("no path is ready: " + (judged[0]["why"] if judged else "none was asked for"))
    if reasons:
        verdict, why = "blocked", "; ".join(reasons)
    elif all(p["status"] in ("ready", "not_requested") for p in judged):
        verdict, why = (
            "pass",
            "every path asked for can be taken over" if takeover else f"{purpose}: AKLR off",
        )
        if purpose == "capture":
            why = "capture: AKLR on; no path has to be ready"
    else:
        rest = [p["id"] for p in judged if p["status"] != "ready"]
        verdict = "partial"
        why = f"{len(ready)} paths ready; left out, with their fixes below: {', '.join(rest)}"
    left_out = [
        {k: p[k] for k in ("id", "status", "why", "fix", "used")}
        for p in judged
        if p["status"] not in ("ready", "not_requested")
    ]

    fixes = []
    for item in blockers + [p["fix"] for p in judged if p["fix"]] + [a for a in also if a and takeover]:
        if item not in fixes:
            fixes.append(item)

    inputs = {
        "image": image,
        "recipe_sha256": recipe_sha,
        # of the recipe as read, the way a benchmark's plan hashes it: the workload compares the two
        "recipe_json_sha256": sha256(canonical(recipe)),
        "stack_sha256": stack_sha,
        "aklr_commit": commit,
        "aklr_dirty": tree["state"] != "clean",
        # the receipt holds only as long as every source directory is what it was
        "checkouts": {
            label: {key: state[key] for key in ("head", "state", "sha256")}
            for label, state in [
                ("aklr", tree),
                *((f"aiter {s.name}", s.checkout) for s in sides if s.checkout),
            ]
        },
        "inventory_sha256": inventory_sha,
        "request_sha256": sha256(canonical({k: v for k, v in request.items() if k not in PATH_KEYS})),
        "checker_sha256": sha256(
            b"".join(
                part.read_bytes()
                for name in (
                    "preflight",
                    "preflight_checkout",
                    "preflight_deps",
                    "preflight_weights",
                    "jit_cache",
                )
                if (part := HERE / f"{name}.py").is_file()
            )
        ),
        "sources_sha256": {s.name: s.digest for s in sides if s.digest},
    }
    if request.get("run"):
        inputs["run"] = str(request["run"])

    run_versions = target.versions
    expected_packages = {
        k: run_versions[k] for k in ("amd-aiter", "flydsl", "triton", "torch", name) if k in run_versions
    }
    enabled = (
        purpose in ("takeover", "capture")
        and mode == "enabled"
        and any(p["kind"] == "provider" for p in ready)
    )
    doc = {
        "schema": SCHEMA,
        "verdict": verdict,
        "why": why[:4000],
        "purpose": purpose,
        "mode": mode,
        "inputs": inputs,
        "digest": sha256(canonical(inputs)),
        "stack": {
            "framework": {"name": name, "version": version},
            "aiter": {"from": source, "commit": target.commit, "version": run_versions.get("amd-aiter")},
            "flydsl": run_versions.get("flydsl"),
            "triton": run_versions.get("triton"),
            "torch": run_versions.get("torch"),
        },
        "expected": {
            "packages": expected_packages,
            "aiter_commit": target.commit,
            # for an image's AITER that names no commit where it is imported
            "aiter_record_sha256": (held or {}).get("aiter_record_sha256") if source == "image" else None,
            "aklr_commit": commit,
            "env": {k: env[k] for k in SWITCHES if k in env}
            | (
                {"AKLR_AITER_PLUGIN": env.get("AKLR_AITER_PLUGIN") or "1", PLUGIN_SWITCH[name]: "1"}
                if asks
                else {}
            ),
            "enabled": ["aklr"] if enabled else [],
            "kill_switch": KILL_SWITCH,
        },
        "checks": checks,
        "warnings": warnings,
        "stated": {"aiter_stack": stated},
        "checkouts": {"aklr": tree}
        | {f"aiter {side.name}": side.checkout for side in sides if side.checkout},
        # "needs" binds the second check too; the hotspots a stated stack turns into hints do not
        "needs": [
            {"asked": asked, "any_of": [path_id(item) for item in paths]}
            for asked, paths, hint in needs
            if not (hint and stated == source)
        ],
        "hints": [
            {"asked": asked, "any_of": [path_id(item) for item in paths]}
            for asked, paths, hint in needs
            if hint and stated == source
        ],
        "unmapped": unmapped,
        "attach": [
            {
                "asked": a["asked"],
                "points": [{k: r[k] for k in ("point", "status", "why")} for r in a["points"]],
            }
            for a in attached
        ],  # fmt: skip
        "paths": judged,
        "left_out": left_out,
        "fixes": fixes,
        "not_checked": [
            "the image's own environment variables: the second check reads them in the server",
            "whether AKLR's kernels are selected at the served call sizes",
            "numerics and speed",
        ],
        **controls,
    }

    def verified(*identifiers) -> dict:
        held_to = [c for c in checks if c["id"] in identifiers]
        bad = [c for c in held_to if not c["ok"]]
        return {"ok": bool(held_to) and not bad, "why": "; ".join(c["why"] for c in bad or held_to)}

    # each of the four has to be verified, or the verdict is blocked; "partial" is only about paths AKLR cannot take
    doc["verified"] = {
        "image": verified("image_digest", "versions_pinned", "inventory"),
        "aiter": verified("recipe_stack", "stated_stack", "aiter_source", "aiter_checkout"),
        "plugin": verified("plugin_on", "capture_on", "control_off"),
        "server_params": verified("server_params"),
    }
    doc["weights"] = found
    if found["status"] in ("deferred", "not_named"):
        why_not = next(c["why"] for c in checks if c["id"] == "weights")
        doc["warnings"] = [*doc["warnings"], {"id": "weights", "why": why_not, "minutes": None}]
    return json.loads(json.dumps(doc))


# ------------------------------------------------------------------------------------------------- the command


def write(path: Path, doc: dict) -> None:
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(part, path)


def summary(doc: dict) -> str:
    lines = [f"dependency check: {doc['verdict']} -- {doc['why']}"]
    lines += [f"  {p['status']:13} {p['id']}: {p['why']}" for p in doc["paths"] if p["status"] == "blocked"][
        :30
    ]
    lines += [f"  not verified ({item}): {v['why']}" for item, v in doc["verified"].items() if not v["ok"]]
    lines += [f"  weights {r['status']:10} {r['repo']}: {r['why']}" for r in doc["weights"]["repos"]]
    lines += [f"  fix ({f['code']}): {f['text']}" for f in doc["fixes"]]
    for warning in doc.get("warnings") or []:
        about = f", about {warning['minutes']} min of compiling" if warning.get("minutes") else ""
        lines.append(f"  warning ({warning['id']}){about}: {warning['why']}")
    return "\n".join(lines)


def weights_on_machine(request: dict, hub: str | None) -> dict:
    """The weights of a request, looked for where the server is about to start."""
    around = next((p for p in HERE.parents if (p / "pyproject.toml").is_file()), HERE)
    aklr_dir = Path(request.get("aklr") or around).resolve()
    recipe = json.loads((aklr_dir / str(request["recipe"])).read_text())
    command = [arg for arg in (recipe.get("launch") or {}).get("command") or [] if isinstance(arg, str)]
    hub = hub or request.get("hub") or os.environ.get("HF_HUB_CACHE")
    wanted = weights.named(request.get("weights"), weights.drafts(command))
    return weights.judge(wanted, aklr_dir / str(hub) if hub else None, request.get("accepted_licenses") or [])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="preflight", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--request", required=True, type=Path)
    c.add_argument("--out", required=True, type=Path)
    v = sub.add_parser("verify")
    v.add_argument("--preflight", required=True, type=Path)
    v.add_argument("--request", required=True, type=Path)
    v.add_argument("--require-built", action="store_true", help="for a script about to take cards")
    w = sub.add_parser("weights", help="the weights alone, on the machine, before the server starts")
    w.add_argument("--request", required=True, type=Path)
    w.add_argument("--hub", help="the HF hub cache (default: the request's hub, else HF_HUB_CACHE)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "weights":
            found = weights_on_machine(json.loads(a.request.read_text()), a.hub)
            print(f"weights: {found['status']}")
            for r in found["repos"]:
                print(f"  {r['status']:10} {r['repo']}: {r['why']}")
            return 0 if found["status"] == "present" else EXIT_BLOCKED
        if a.cmd == "check":
            a.out.unlink(missing_ok=True)  # an earlier pass must not outlive a check that fails to run
            asked = a.request.read_bytes()
            # which request file this answers: the inputs' own hash leaves the paths out
            own = frozenset({a.request.resolve(), a.out.resolve()})
            doc = evaluate(json.loads(asked), own) | {"request_file_sha256": sha256(asked)}
            write(a.out, doc)
        else:
            own = frozenset({a.request.resolve(), a.preflight.resolve()})
            doc = verify(load(a.preflight), json.loads(a.request.read_text()), a.require_built, own)
    except PreflightError as error:
        print(f"dependency check: blocked -- {error}", file=sys.stderr)
        return EXIT_BLOCKED
    except Exception as error:  # noqa: BLE001 -- a check that cannot run has not passed
        print(f"dependency check: did not run -- {type(error).__name__}: {error}", file=sys.stderr)
        return EXIT_BROKEN
    print(summary(doc))
    return 0 if doc["verdict"] in ("pass", "partial") else EXIT_BLOCKED


if __name__ == "__main__":
    sys.exit(main())
