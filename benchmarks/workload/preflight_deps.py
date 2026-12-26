# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a dependency's source and AKLR's tree say about taking a function over (preflight.py decides with it).

Everything is read from the sources given (nothing is imported or run), so a verdict is as good as the reading:
  * a library exposes an external-kernel interface when a module of it defines `route(op=..)` and `configure(..)`;
    a function is taken over when it is routed itself or calls a routed one, and is below the interface (a call of
    it goes past it) when a routed one calls it;
  * AKLR answers it with the provider its pyproject registers for the library's entry-point group (a selector per
    op), or with a framework route of its own on the function;
  * a provider's kernels are the schemas of the op's family; a stack that meets none of their `requires` has none.

`judge` compares one function over several stacks, the first being the one installed now. Its verdicts, best first:
  native            the installed stack takes it over with nothing but configuration already given
  other_version     only with another dependency version (`needs` says which)
  not_enabled       the interface and a kernel are there, and the process does not turn it on, or calls go past it
  aklr_missing      the interface is there and AKLR has no adapter for it (no selector, a version or a shape that
                    does not fit, or no schema it can load on any stack given); sizes are not judged without the call
  upstream_missing  no stack given routes it
  unknown           it could not be read (not found, or bound at run time)
"""

from __future__ import annotations

import ast
import collections
import json
import re
from functools import lru_cache
from pathlib import Path

VERDICTS = ("native", "other_version", "not_enabled", "aklr_missing", "upstream_missing", "unknown")
SAID = {
    "native": "taken over on the installed stack",
    "other_version": "taken over with another dependency version",
    "not_enabled": "the interface is there, not enabled or bypassed",
    "aklr_missing": "AKLR lacks an adapter or size for it",
    "upstream_missing": "the dependency has no interface for it",
    "unknown": "cannot be told",
}
CODE = {
    "native": None,
    "other_version": "use_stack_aiter",
    "not_enabled": "set_env",
    "aklr_missing": "aklr_adapter",
    "upstream_missing": "upstream",
    "unknown": None,
}


@lru_cache(maxsize=None)
def parsed(path):
    try:
        return ast.parse(Path(path).read_text(errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return None


def name_of(node):
    return getattr(node, "id", getattr(node, "attr", ""))


# ---------------------------------------------------------------------------------------------------- the library's side


class Library:
    """One library's source: <root>/<package>/..."""

    def __init__(self, root, only=None):
        root = Path(root).resolve()
        if (root / "__init__.py").is_file():  # the package itself was given
            root = root.parent
            self.packages = [Path(str(root))]
        self.root = root
        self.packages = sorted(
            p.parent
            for p in root.glob("*/__init__.py")
            if p.parent.name not in ("tests", "test", "docs", "scripts", "examples", "op_tests")
            and (only is None or p.parent.name in only)
        )
        self.name = None
        self.group = self.kill_env = self.plugin = None
        for package in self.packages:
            for path in sorted(package.rglob("__init__.py")):
                tree = parsed(path)
                if tree is None:
                    continue
                defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
                if (
                    "route" in defs
                    and "configure" in defs
                    and any(a.arg == "op" for a in defs["route"].args.kwonlyargs)
                ):
                    text = path.read_text(errors="replace")
                    self.name, self.plugin = package.name, str(path.relative_to(root))
                    m = re.search(r"""ENTRY_POINT_GROUP\s*=\s*["']([^"']+)["']""", text)
                    self.group = m[1] if m else None
                    m = re.search(r"""getenv\(\s*["']([A-Z_]*PLUGINS?)["']\s*,\s*["']1["']""", text)
                    self.kill_env = m[1] if m else None
        if self.name is None and self.packages:
            self.name = max(self.packages, key=lambda p: sum(1 for _ in p.rglob("*.py"))).name

    def file_of(self, module):
        rel = module.replace(".", "/")
        for file in (self.root / f"{rel}.py", self.root / rel / "__init__.py"):
            if file.is_file():
                return file
        return None

    def absolute(self, module, node):
        """The module an `from .. import` of `module`'s file names."""
        if not node.level:
            return node.module or ""
        parts = module.split(".")
        file = self.file_of(module)
        if file is not None and file.name != "__init__.py":
            parts = parts[:-1]
        parts = parts[: len(parts) - (node.level - 1)]
        return ".".join(parts + ([node.module] if node.module else []))

    def resolve(self, module, name, seen=()):
        """(module, FunctionDef or None) where `module.name` is defined, following imports, star imports and aliases."""
        if (module, name) in seen or len(seen) > 12:
            return None
        seen = (*seen, (module, name))
        file = self.file_of(module)
        if file is None or (tree := parsed(file)) is None:
            return None
        nodes, todo = [], list(tree.body)
        while todo:
            node = todo.pop(0)
            if isinstance(node, (ast.If, ast.Try)):
                todo = [
                    *node.body,
                    *getattr(node, "orelse", []),
                    *[s for h in getattr(node, "handlers", []) for s in h.body],
                    *todo,
                ]
            else:
                nodes.append(node)
        found = None
        for node in nodes:  # the last binding of the name wins, as at import
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                found = (module, node)
            elif isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets
            ):
                if isinstance(node.value, ast.Name):
                    found = self.resolve(module, node.value.id, seen) or found
                elif (
                    isinstance(node.value, ast.Call) and self.route_args(node.value.func) and node.value.args
                ):
                    found = (module, ("wrapped", node.value))
                elif isinstance(node.value, ast.Call):
                    found = (module, None)  # bound at run time
            elif isinstance(node, ast.ImportFrom):
                source = self.absolute(module, node)
                for alias in node.names:
                    if alias.name == "*":
                        found = self.resolve(source, name, seen) or found
                    elif (alias.asname or alias.name) == name:
                        found = self.resolve(source, alias.name, seen) or (
                            (source + "." + alias.name, None)
                            if self.file_of(source + "." + alias.name)
                            else found
                        )
        return found

    def locate(self, dotted):
        """(module, name, definition) of a dotted function name, None when the library has no such thing."""
        parts = dotted.split(".")
        for cut in range(len(parts) - 1, 0, -1):
            module, rest = ".".join(parts[:cut]), parts[cut:]
            if self.file_of(module) is None:
                continue
            got = self.resolve(module, rest[0])
            if got is None:
                return None
            where, node = got
            if len(rest) == 2 and isinstance(node, ast.ClassDef):
                node = next(
                    (n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == rest[1]), None
                )
                return (where, rest[1], node) if node is not None else None
            if len(rest) != 1:
                return None
            return (where, getattr(node, "name", rest[0]), node)
        return None

    @staticmethod
    def route_args(call):
        """(op, version, superseded) of a `route(op=..)` call, else None."""
        if isinstance(call, ast.Call) and name_of(call.func) in ("route", "_route"):
            kw = {k.arg: k.value for k in call.keywords}
            if isinstance(kw.get("op"), ast.Constant):
                version = kw["version"].value if isinstance(kw.get("version"), ast.Constant) else 1
                old = (
                    [k.value for k in kw["supersedes"].keys if isinstance(k, ast.Constant)]
                    if isinstance(kw.get("supersedes"), ast.Dict)
                    else []
                )
                return kw["op"].value, version, old
        return None

    def interface(self, module, node):
        """The interface a definition is routed by, or None."""
        deco = None
        if isinstance(node, tuple):  # name = route(op=..)(impl)
            deco = self.route_args(node[1].func)
            target = node[1].args[0]
            got = self.resolve(module, target.id) if isinstance(target, ast.Name) else None
            node = got[1] if got else None
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            deco = next(filter(None, map(self.route_args, node.decorator_list)), None)
        if deco is None or not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return None
        a = node.args
        return {
            "op": deco[0],
            "version": deco[1],
            "superseded": deco[2],
            "file": str(self.file_of(module).relative_to(self.root)),
            "line": node.lineno,
            "function": node.name,
            "positional": [x.arg for x in a.posonlyargs + a.args],
            "keyword_only": [x.arg for x in a.kwonlyargs],
        }

    def calls(self, module, node):
        """[(module, definition, under a condition)] of the library's functions a function's body calls."""
        out = []

        def walk(n, conditional):
            if isinstance(n, ast.Call):
                got = None
                if isinstance(n.func, ast.Name):
                    got = self.resolve(module, n.func.id)
                    if got is None:  # imported inside the function
                        for i in ast.walk(node):
                            if isinstance(i, ast.ImportFrom):
                                for alias in i.names:
                                    if (alias.asname or alias.name) == n.func.id:
                                        got = self.resolve(self.absolute(module, i), alias.name)
                if got and isinstance(got[1], (ast.FunctionDef, tuple)):
                    out.append((got[0], got[1], conditional))
            for child in ast.iter_child_nodes(n):
                walk(child, conditional or isinstance(n, (ast.If, ast.IfExp, ast.Try)))

        for statement in node.body:
            walk(statement, False)
        return out

    def routed_sites(self):
        """{op: (module, definition)} of everything the library routes."""
        if not hasattr(self, "_sites"):
            self._sites = {}
            for package in self.packages:
                for path in sorted(package.rglob("*.py")):
                    if (tree := parsed(path)) is None or "route(" not in path.read_text(errors="replace"):
                        continue
                    module = ".".join(path.relative_to(self.root).with_suffix("").parts).removesuffix(
                        ".__init__"
                    )
                    for n in ast.walk(tree):
                        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                            got := self.interface(module, n)
                        ):
                            self._sites[got["op"]] = (module, n)
        return self._sites

    def takeover(self, dotted):
        """How a call of `dotted` meets the interface: {found, how: routed|through|below|none, interface}."""
        got = self.locate(dotted)
        if got is None:
            return {"found": None}
        module, name, node = got
        if node is None:
            return {"found": f"{module}.{name}", "how": "unreadable"}
        file = str(self.file_of(module).relative_to(self.root))
        real = node[1] if isinstance(node, tuple) else node
        found = f"{file}:{real.lineno} {name}"
        if self.name is None or not self.plugin:
            return {"found": found, "how": "none", "why": "the library has no external-kernel interface"}
        if direct := self.interface(module, node):
            return {"found": found, "how": "routed", "interface": direct}
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            frontier = [(module, node, False)]
            for _ in range(3):  # through: it calls a routed one
                following = []
                for m, n, conditional in frontier:
                    for cm, cn, cond in self.calls(m, n):
                        if iface := self.interface(cm, cn):
                            return {
                                "found": found,
                                "how": "through",
                                "interface": iface,
                                "conditional": conditional or cond,
                            }
                        if isinstance(cn, ast.FunctionDef):
                            following.append((cm, cn, conditional or cond))
                frontier = following[:40]
            for op, (rm, rn) in self.routed_sites().items():  # below: a routed one calls it
                frontier = [(rm, rn)]
                for _ in range(3):
                    following = []
                    for m, n in frontier:
                        for cm, cn, _c in self.calls(m, n):
                            if cn is node:
                                return {"found": found, "how": "below", "interface": self.interface(rm, rn)}
                            if isinstance(cn, ast.FunctionDef):
                                following.append((cm, cn))
                    frontier = following[:40]
        return {"found": found, "how": "none"}

    def pins(self):
        """The exact versions the source says it needs ({"flydsl": "0.5.3"}), from its build and requirement files."""
        out = {}
        for file in ("pyproject.toml", "requirements.txt", "setup.py"):
            path = self.root / file
            if path.is_file():
                for name, version in re.findall(
                    r"""(?m)["'\s^]?\b(flydsl|triton|amd-triton)\s*==\s*([0-9][0-9A-Za-z.+]*)""",
                    path.read_text(errors="replace"),
                ):
                    out.setdefault(name, version)
        return out

    def version(self):
        for file in (self.root / self.name / "_version.py",) if self.name else ():
            if file.is_file() and (
                m := re.search(
                    r"""(?m)^__version__\s*=\s*(?:version\s*=\s*)?["']([0-9][^"']*)""",
                    file.read_text(errors="replace"),
                )
            ):
                return m[1]
        return None


# ------------------------------------------------------------------------------------------------------- AKLR's side


class Aklr:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.read = {}

    def file_of(self, module):
        rel = module.replace(".", "/")
        for file in (self.root / f"{rel}.py", self.root / rel / "__init__.py"):
            if file.is_file():
                return file
        return None

    def providers(self, group):
        key = ("providers", str(group))
        if key not in self.read:
            self.read[key] = self._providers(group)
        return self.read[key]

    def _providers(self, group):
        """{op: {version, file, line, unpacks, starred, run, family, serves}} of the group's registered provider."""
        pyproject = (self.root / "pyproject.toml").read_text()
        section = re.search(
            rf"""\[project\.entry-points\.["']{re.escape(group or "")}["']\](.*?)(?:\n\[|\Z)""",
            pyproject,
            re.S,
        )
        if not group or not section:
            return {}
        out = {}
        for target in re.findall(r"""=\s*["']([\w.]+)""", section[1]):
            package = self.file_of(target).parent
            for path in sorted(package.rglob("*.py")):
                tree = parsed(path)
                functions = (
                    {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)} if tree else {}
                )
                for fn in functions.values():
                    for deco in fn.decorator_list:
                        if not (
                            isinstance(deco, ast.Call) and name_of(deco.func) == "selector" and deco.args
                        ):
                            continue
                        version = next(
                            (k.value.value for k in deco.keywords if k.arg == "version"),
                            deco.args[1].value if len(deco.args) > 1 else 1,
                        )
                        unpacks = next(
                            (
                                n.targets[0].elts
                                for n in ast.walk(fn)
                                if isinstance(n, ast.Assign)
                                and isinstance(n.value, ast.Name)
                                and n.value.id == "args"
                                and isinstance(n.targets[0], ast.Tuple)
                            ),
                            None,
                        )
                        run = next(
                            (
                                c.args[1].id
                                for c in ast.walk(fn)
                                if isinstance(c, ast.Call)
                                and name_of(c.func) == "offer"
                                and len(c.args) > 1
                                and isinstance(c.args[1], ast.Name)
                            ),
                            None,
                        )
                        serves = {  # the contracts this selector offers aiter a kernel of
                            c.func.value.id
                            for c in ast.walk(fn)
                            if isinstance(c, ast.Call)
                            and isinstance(c.func, ast.Attribute)
                            and c.func.attr == "serving"
                            and isinstance(c.func.value, ast.Name)
                        }
                        out[deco.args[0].value] = {
                            "serves": serves,
                            "version": version,
                            "file": str(path.relative_to(self.root)),
                            "line": fn.lineno,
                            "unpacks": None if unpacks is None else len(unpacks),
                            "names": None if unpacks is None else [name_of(e) or "*" for e in unpacks],
                            "starred": bool(unpacks) and any(isinstance(e, ast.Starred) for e in unpacks),
                            "run": functions.get(run),
                            "family": path.parent,
                        }
        return out

    def framework_routes(self, framework):
        key = ("framework_routes", str(framework))
        if key not in self.read:
            self.read[key] = self._framework_routes(framework)
        return self.read[key]

    def _framework_routes(self, framework):
        """{dotted target: (file, line, versions)} of the routes AKLR's framework plugin declares."""
        out = {}
        for path in sorted((self.root / "aklr" / "plugins" / framework).rglob("*.py")):
            text = path.read_text(errors="replace")
            if "_route(" not in text and "register" not in text:
                continue
            for n in ast.walk(parsed(path) or ast.Module(body=[], type_ignores=[])):
                if (
                    isinstance(n, ast.Call)
                    and name_of(n.func) in (f"{framework}_route", "sglang_route", "vllm_route")
                    and n.args
                    and isinstance(n.args[0], ast.Constant)
                ):
                    versions = next(
                        (
                            ast.literal_eval(k.value)
                            for k in n.keywords
                            if k.arg == "versions"
                            and isinstance(k.value, (ast.Tuple, ast.List, ast.Constant))
                        ),
                        None,
                    )
                    out[n.args[0].value] = (str(path.relative_to(self.root)), n.lineno, versions)
        return out

    def requirements(self, family):
        key = ("requirements", str(family))
        if key not in self.read:
            self.read[key] = self._requirements(family)
        return self.read[key]

    def contracts(self, family):
        """The contract ids of every schema under a provider family."""
        out = set()
        for path in sorted(Path(family).rglob("*.json")):
            try:
                d = json.loads(path.read_text())
            except ValueError:
                continue
            if isinstance(d, dict) and isinstance(d.get("contract_id"), str):
                out.add(d["contract_id"])
        return out

    def _requirements(self, family):
        """[kernel.requires] of every schema under a provider family."""
        out = []
        for path in sorted(Path(family).rglob("*.json")):
            try:
                d = json.loads(path.read_text())
            except ValueError:
                continue
            if isinstance(d, dict) and isinstance(d.get("kernel"), dict):
                out.append(d["kernel"].get("requires") or d.get("requires") or {})
        return out

    def switch(self, library):
        """(environment variable that has the framework plugin turn the provider on, its default)."""
        name = f"AKLR_{library.upper()}_PLUGIN"
        env = self.root / "aklr" / "core" / "platform" / "env.py"
        m = env.is_file() and re.search(rf"""{name}\s*:\s*\w+\s*=\s*["']?([\w]+)""", env.read_text())
        return (name, m[1]) if m else (None, None)


# --------------------------------------------------------------------------------------------------------- the verdict


def meets(spec, version):
    """Whether `version` meets a PEP 440 spec ('>=0.5.3'); None when it cannot be told."""
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version

        # as AKLR's dispatch compares (aklr.core.platform.toolchain): a dev or rc build counts as its release
        return SpecifierSet(spec).contains(Version(version).base_version)
    except Exception:  # noqa: BLE001 -- a spec or a version that cannot be read is not judged
        return None


def loadable(requirements, versions):
    """(schemas whose requires are met, undecided, total, the unmet specs with how often)."""
    ok = undecided = 0
    unmet = collections.Counter()
    for requires in requirements:
        said = {
            f"{k}{spec}": meets(spec, versions[k]) if versions.get(k) else None
            for k, spec in requires.items()
            if k not in ("hip",)
        }  # the toolchain's: no dependency changes it
        if any(v is False for v in said.values()):
            unmet.update(k for k, v in said.items() if v is False)
        elif any(v is None for v in said.values()):
            undecided += 1
        else:
            ok += 1
    return ok, undecided, len(requirements), dict(unmet)


def changed(names, params):
    """How an op's parameters differ from the names AKLR's selector unpacks them into, in words."""
    if not names:
        return ""
    lacks = [n for n in names if n != "*" and n not in params]
    adds = [p for p in params if p not in names]
    said = [f"the op no longer has {', '.join(lacks)}"] if lacks else []
    said += [f"the op now has {', '.join(adds)}"] if adds and "*" not in names else []
    return f" ({'; '.join(said)})" if said else ""


def fits(provider, iface):
    """[] when AKLR's selector takes this contract, else what does not fit."""
    out = []
    if provider["version"] != iface["version"] and provider["version"] not in iface["superseded"]:
        out.append(f"version: AKLR declares {provider['version']}, the op is {iface['version']}")
    n = len(iface["positional"])
    if provider["unpacks"] is not None:
        if (provider["unpacks"] - 1 > n) if provider["starred"] else provider["unpacks"] != n:
            out.append(
                f"arguments: AKLR's selector unpacks {provider['unpacks']}, the op hands {n}"
                + changed(provider.get("names"), iface["positional"])
            )
    if (run := provider["run"]) is not None:
        a = run.args
        positional = len(a.posonlyargs + a.args)
        required = positional - len(a.defaults)
        unknown = set(iface["keyword_only"]) - {x.arg for x in a.args + a.kwonlyargs}
        if not a.vararg and not required <= n <= positional:
            out.append(
                f"run: AKLR's run takes {required} to {positional} arguments, the op hands {n}"
                + changed([x.arg for x in a.posonlyargs + a.args], iface["positional"])
            )
        if not a.kwarg and unknown:
            out.append(f"run: AKLR's run does not take {', '.join(sorted(unknown))}")
    return out


def admits(versions, version):
    """A route's version policy (hook.sglang_version_matches): exact releases or PEP 440 ranges; none is any."""
    if not versions:
        return True
    every = [versions] if isinstance(versions, str) else versions
    return any(
        meets(v if v.startswith(("<", ">", "=", "!", "~")) else f"=={v}", version or "") for v in every
    )


def falsy(value):
    """aiter's reading of its kill switch (aiter/plugin)."""
    return value is not None and value.strip().lower() in ("0", "false", "no", "off")


def in_stack(function, aklr, stack, framework, env):
    """One function on one stack."""
    out = {"name": stack["name"], "versions": stack["versions"]}
    head = function.split(".")[0]
    library = stack["libraries"].get(head)
    fw_routes = aklr.framework_routes(framework["name"]) if framework else {}
    if route := fw_routes.get(function):
        file, line, versions = route
        admitted = admits(versions, framework.get("version"))
        out["framework_route"] = {"file": f"{file}:{line}", "versions": versions, "admits": admitted}
    if library is None:
        return out | {
            "status": "framework_route" if out.get("framework_route", {}).get("admits") else "no_source",
            "why": f"no source of {head} was given for this stack",
        }
    taken = library.takeover(function)
    out["found"] = taken.get("found")
    out["how"] = taken.get("how")
    if out.get("framework_route", {}).get("admits"):
        return out | {
            "status": "framework_route",
            "why": "AKLR has a framework route of its own on the function",
        }
    if taken.get("found") is None:
        return out | {"status": "not_found", "why": f"{head} has no {function}"}
    if taken["how"] == "unreadable":
        return out | {"status": "unknown", "why": "the name is bound at run time"}
    iface = taken.get("interface")
    if iface is None:
        return out | {
            "status": "no_interface",
            "why": taken.get("why") or "not routed, and neither calls nor is called by a routed one",
        }
    out["interface"] = {k: iface[k] for k in ("op", "version", "superseded", "file", "line", "function")}
    out["interface"]["arguments"] = len(iface["positional"])
    if taken["how"] == "below":
        return out | {
            "status": "bypass",
            "why": f"below the interface: op {iface['op']} calls it, a direct call goes past",
        }
    if taken.get("conditional"):
        out["conditional"] = "the routed call is under a condition: some calls may not reach the interface"
    switch, default = aklr.switch(library.name)
    value = env.get(switch, default) if switch else None
    out["enabled_by"] = {
        "switch": switch,
        "default": default,
        "value": value,
        "kill_switch": library.kill_env,
        "default_of_library": "off until configure()",
    }
    provider = aklr.providers(library.group).get(iface["op"])
    if provider is None:
        return out | {"status": "no_provider", "why": f"AKLR has no selector for op {iface['op']}"}
    out["provider"] = {
        "file": f"{provider['file']}:{provider['line']}",
        "version": provider["version"],
        "unpacks": provider["unpacks"],
    }
    if misfit := fits(provider, iface):
        return out | {"status": "misfit", "why": "; ".join(misfit)}
    ok, undecided, total, unmet = loadable(aklr.requirements(provider["family"]), stack["versions"])
    out["schemas_of_family"] = {"loadable": ok, "undecided": undecided, "total": total, "unmet": unmet}
    if total and not ok:
        return out | (
            {"status": "unknown", "why": "no schema's requirements can be told"}
            if undecided
            else {"status": "deps_unmet", "why": f"the family loads no schema: {unmet}"}
        )
    off = (switch is not None and value not in ("1", "capture")) or falsy(env.get(library.kill_env or ""))
    if off:
        return out | {
            "status": "not_enabled",
            "why": f"{switch}={value}" if switch else "nothing enables the provider",
        }
    return out | {"status": "served", "why": "routed, adapted, loadable and enabled"}


SERVES = ("served", "framework_route")


def judge(function, aklr, stacks, framework=None, env=None):
    """See the module's docstring. `stacks`: [{"name", "sources": [library source dirs], "versions": {name: version}}],
    the first one installed now; `framework`: {"name", "version"}; `env`: the server process's environment."""
    aklr = aklr if isinstance(aklr, Aklr) else Aklr(aklr)
    env = env or {}
    base_versions = dict(stacks[0].get("versions") or {})
    if framework and framework.get("version"):
        base_versions.setdefault(framework["name"], framework["version"])
    built = []
    for i, stack in enumerate(stacks):
        sources = stack.get("sources") or []
        libraries = {}
        for source in sources.values() if isinstance(sources, dict) else sources:
            library = source if isinstance(source, Library) else Library(source)
            libraries[library.name] = library
        versions = dict(base_versions)
        for library in libraries.values():
            if i:  # another version of the library brings the versions it pins
                versions.pop(library.name, None)
                versions |= library.pins()
            if got := library.version():
                versions[library.name] = got
        versions |= stack.get("versions") or {}
        built.append({"name": stack["name"], "libraries": libraries, "versions": versions})
    rows = [in_stack(function, aklr, stack, framework, env) for stack in built]

    base, others = rows[0], rows[1:]
    needs = []

    def differs(row):
        return [
            f"{k} {base['versions'].get(k, '?')} -> {v}"
            for k, v in row["versions"].items()
            if base["versions"].get(k) != v
        ]

    if base["status"] in SERVES:
        verdict, why = "native", base["why"]
    elif base["status"] == "not_enabled":
        verdict, why = "not_enabled", base["why"]
    elif better := next((r for r in others if r["status"] in (*SERVES, "not_enabled")), None):
        verdict = "other_version"
        why = f"on stack {better['name']}: {better['why']}" + (
            " (and it must be enabled)" if better["status"] == "not_enabled" else ""
        )
        needs = [f"the library of stack {better['name']}", *differs(better)]
        if better["status"] == "not_enabled":
            needs.append(f"{better['enabled_by']['switch']}=1")
    elif any(r["status"] == "bypass" for r in rows):
        verdict, why = "not_enabled", next(r["why"] for r in rows if r["status"] == "bypass")
    elif lacking := next((r for r in rows if r["status"] in ("no_provider", "misfit", "deps_unmet")), None):
        verdict, why = "aklr_missing", f"on stack {lacking['name']}: {lacking['why']}"
    elif all(r["status"] in ("no_interface", "not_found", "no_source") for r in rows) and any(
        r["status"] == "no_interface" for r in rows
    ):
        verdict = "upstream_missing"  # said by the stack that has the interface and still does not route it
        why = next(
            r
            for r in sorted(rows, key=lambda r: "no external-kernel" in r["why"])
            if r["status"] == "no_interface"
        )["why"]
    else:
        verdict, why = "unknown", "; ".join(sorted({f"{r['name']}: {r['why']}" for r in rows}))
    return {
        "function": function,
        "verdict": verdict,
        "code": CODE[verdict],
        "said": SAID[verdict],
        "why": why,
        "needs": needs,
        "stacks": rows,
    }
