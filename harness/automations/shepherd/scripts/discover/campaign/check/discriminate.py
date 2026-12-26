#!/usr/bin/env python3
"""Can a called function of a dependency be taken over, and on which of the versions at hand (see judge()).

    python3 -B discriminate.py --aklr <AKLR tree> --stack image=<lib dir>[,<lib dir>] --stack pinned=<lib dir> \
        [--version image:flydsl=0.4.2] [--framework vllm=0.35.0 --framework-source <dir holding vllm/>] \
        [--env AKLR_AITER_PLUGIN=1] [--json] [--out answers.json] --function a.b.c ...

A framework function is also read for the plugin rule (docs/vllm_plugin_tutorial.md): no route on a function that only
wraps one aiter call. The fields of an answer are listed in judge().

Everything is read from the sources given (nothing is imported or run), so a verdict is as good as the reading:
  * a library exposes an external-kernel interface when a module of it defines `route(op=..)` and `configure(..)`;
    a function is taken over when it is routed itself or calls a routed one, and is below the interface (a call of it
    goes past it) when a routed one calls it;
  * AKLR answers it with the provider its pyproject registers for the library's entry-point group (a selector per op),
    or with a framework route of its own on the function;
  * a provider's kernels are the schemas of the op's family; a stack that meets none of their `requires` has none.

The first --stack is what is installed now. The verdicts, best first:
  native            the installed stack takes it over, nothing but configuration already given
  other_version     only with another dependency version (`needs` says which)
  not_enabled       the interface and a kernel are there, and the process does not turn it on, or calls go past it
  aklr_missing      the interface is there and AKLR has no adapter for it (no selector, a version or a shape that does
                    not fit, or no schema it can load on any stack given); sizes are not judged without the call
  upstream_missing  no stack given routes it
  unknown           it could not be read (not found, or bound at run time)
"""

from __future__ import annotations

import argparse
import ast
import collections
import copy
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

VERDICTS = ("native", "other_version", "not_enabled", "aklr_missing", "upstream_missing", "unknown")
SAID = {
    "native": "can be taken over on the current stack",
    "other_version": "can be taken over with another dependency version",
    "not_enabled": "the interface exists but is not enabled or is bypassed",
    "aklr_missing": "AKLR lacks an adapter or a size",
    "upstream_missing": "the upstream library lacks an interface",
    "unknown": "cannot tell",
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

    def __init__(self, root):
        root = Path(root).resolve()
        if (root / "__init__.py").is_file():  # the package itself was given
            root = root.parent
            self.packages = [Path(str(root))]
        self.root = root
        self.packages = sorted(
            p.parent
            for p in root.glob("*/__init__.py")
            if p.parent.name not in ("tests", "test", "docs", "scripts", "examples", "op_tests")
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
            if len(rest) == 2 and node is None and (made := self.instance_of(where, rest[0])):
                where, node = made
            if len(rest) == 2 and isinstance(node, ast.ClassDef):
                node = next(
                    (n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == rest[1]), None
                )
                return (where, rest[1], node) if node is not None else None
            if len(rest) != 1:
                return None
            return (where, getattr(node, "name", rest[0]), node)
        return None

    def instance_of(self, module, name):
        """(module, ClassDef) of a module-level `name = Class(..)`, else None."""
        tree = parsed(self.file_of(module))
        for node in tree.body if tree else []:
            if (
                isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
            ):
                got = self.resolve(module, node.value.func.id)
                if got and isinstance(got[1], ast.ClassDef):
                    return got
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

    def file_of(self, module):
        rel = module.replace(".", "/")
        for file in (self.root / f"{rel}.py", self.root / rel / "__init__.py"):
            if file.is_file():
                return file
        return None

    @lru_cache(maxsize=None)  # noqa: B019 (a library is read once and kept as long as the program runs)
    def providers(self, group):
        """{op: {version, file, line, unpacks, starred, run, family}} of the provider registered for the group."""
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
                        out[deco.args[0].value] = {
                            "version": version,
                            "file": str(path.relative_to(self.root)),
                            "line": fn.lineno,
                            "unpacks": None if unpacks is None else len(unpacks),
                            "starred": bool(unpacks) and any(isinstance(e, ast.Starred) for e in unpacks),
                            "run": functions.get(run),
                            "family": path.parent,
                        }
        return out

    def imported(self, path, statement, name=None):
        """The file of the module an import statement of `path` names; with `name`, of that submodule or name of it."""
        module = statement.module or "" if isinstance(statement, ast.ImportFrom) else ""
        parts = [p for p in (module, name) if p]
        dotted = ".".join(parts)
        if isinstance(statement, ast.ImportFrom) and statement.level:
            source = path.parents[statement.level - 1].joinpath(*[x for x in dotted.split(".") if x])
            return next((f for f in (source.with_suffix(".py"), source / "__init__.py") if f.is_file()), None)
        return self.file_of(dotted) if dotted else None

    def constant(self, path, node, depth=0):
        """The value of a route declaration's argument: strings, tuples of them, the module's (or an imported
        module's) constants. None when the source does not say it."""
        if depth > 8:
            return None
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, str) else None
        if isinstance(node, ast.JoinedStr):
            parts = [
                p.value if isinstance(p, ast.Constant) else self.constant(path, p.value, depth + 1)
                for p in node.values
            ]
            return "".join(parts) if all(isinstance(p, str) for p in parts) else None
        if isinstance(node, (ast.Tuple, ast.List)):
            out = []
            for element in node.elts:
                starred = isinstance(element, ast.Starred)
                got = self.constant(path, element.value if starred else element, depth + 1)
                if got is None or (starred and isinstance(got, str)):
                    return None
                out += got if starred else [got]
            return out
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left, right = (
                self.constant(path, node.left, depth + 1),
                self.constant(path, node.right, depth + 1),
            )
            return None if left is None or right is None or type(left) is not type(right) else left + right
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            base = self.constant(path, node.value, depth + 1)
            bounds = [
                b.value if isinstance(b, ast.Constant) else None for b in (node.slice.lower, node.slice.upper)
            ]
            return None if base is None else base[slice(*bounds)]
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and (tree := parsed(path)) is not None
        ):
            for statement in tree.body:
                if isinstance(statement, (ast.Import, ast.ImportFrom)):
                    for alias in statement.names:
                        if (alias.asname or alias.name) == node.value.id:
                            file = self.imported(path, statement, alias.name)
                            if file is not None:
                                return self.constant(file, ast.Name(id=node.attr), depth + 1)
        if isinstance(node, ast.Name) and (tree := parsed(path)) is not None:
            for statement in tree.body:
                if isinstance(statement, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == node.id for t in statement.targets
                ):
                    return self.constant(path, statement.value, depth + 1)
                if isinstance(statement, ast.ImportFrom):
                    for alias in statement.names:
                        if (alias.asname or alias.name) != node.id:
                            continue
                        file = self.imported(path, statement)
                        if file is not None:
                            return self.constant(file, ast.Name(id=alias.name), depth + 1)
        return None

    @lru_cache(maxsize=None)  # noqa: B019 (a library is read once and kept as long as the program runs)
    def framework_routes(self, framework):
        """({dotted name: {at, versions, role, caller, callees}}, [file:line of the declarations that cannot be read]).

        A vLLM route is declared as (caller, *callees): each callee is replaced where the caller looks it up; an
        SGLang route replaces its one target."""
        out, unread = {}, []
        decorator = f"{framework}_route"

        def declared(path, at, arguments, versions):
            names = [self.constant(path, a) for a in arguments]
            if any(not isinstance(x, str) for x in names):
                unread.append(at)
                return
            versions = None if versions is None else self.constant(path, versions)
            versions = [versions] if isinstance(versions, str) else versions
            caller, callees = (names[0], names[1:]) if framework == "vllm" else (None, names)
            for callee in callees:
                out[callee] = {
                    "at": at,
                    "versions": versions,
                    "role": "replaced",
                    "caller": caller,
                    "callees": None,
                }
            if caller and out.get(caller, {}).get("role") != "replaced":
                hooked = out.get(caller, {}).get("callees") or []
                out[caller] = {
                    "at": at,
                    "versions": versions,
                    "role": "calls_hooked",
                    "caller": None,
                    "callees": sorted({*hooked, *callees}),
                }

        def versions_of(call):
            return next((k.value for k in call.keywords if k.arg == "versions"), None)

        for path in sorted((self.root / "aklr" / "plugins" / framework).rglob("*.py")):
            if "_route(" not in path.read_text(errors="replace"):
                continue
            tree = parsed(path) or ast.Module(body=[], type_ignores=[])
            factories, inside = {}, set()  # a factory hands its own parameters on to the decorator
            for f in (n for n in tree.body if isinstance(n, ast.FunctionDef)):
                params = [a.arg for a in f.args.posonlyargs + f.args.args]
                for n in ast.walk(f):
                    if (
                        isinstance(n, ast.Call)
                        and name_of(n.func) == decorator
                        and n.args
                        and all(isinstance(a, ast.Name) and a.id in params for a in n.args)
                    ):
                        factories[f.name] = ([params.index(a.id) for a in n.args], versions_of(n))
                        inside.add(n)
            for n in ast.walk(tree):
                if not isinstance(n, ast.Call) or n in inside:
                    continue
                at = f"{path.relative_to(self.root)}:{n.lineno}"
                if name_of(n.func) == decorator and n.args:
                    declared(path, at, n.args, versions_of(n))
                elif isinstance(n.func, ast.Name) and n.func.id in factories:
                    positions, versions = factories[n.func.id]
                    if max(positions) < len(n.args):
                        declared(path, at, [n.args[i] for i in positions], versions)
                    else:
                        unread.append(at)
        return out, unread

    @lru_cache(maxsize=None)  # noqa: B019 (a library is read once and kept as long as the program runs)
    def requirements(self, family):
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


# ------------------------------------------------------------------------------------------------ the framework's side

# docs/vllm_plugin_tutorial.md: a route never replaces an aiter function, nor a framework function that only wraps one
# aiter call. A function that does more than that call (fuses a stretch, or computes itself) may be replaced.
PLUGIN_RULE = "docs/vllm_plugin_tutorial.md: no route on an aiter function, nor on a function that only wraps one aiter call"
# what a tensor goes through without being computed on, and what a container does
MOVES = {
    "view",
    "view_as",
    "reshape",
    "reshape_as",
    "to",
    "contiguous",
    "flatten",
    "unsqueeze",
    "squeeze",
    "permute",
    "transpose",
    "expand",
    "narrow",
    "new_empty",
    "new_zeros",
    "new_full",
    "size",
    "numel",
    "dim",
    "element_size",
    "type",
    "type_as",
    "t",
    "copy_",
    "detach",
    "data_ptr",
    "is_contiguous",
    "stride",
    "item",
    "tolist",
    "update",
    "get",
    "pop",
    "setdefault",
    "items",
    "keys",
    "values",
    "append",
    "extend",
    "format",
    "join",
    "startswith",
}
MATH = {
    "add",
    "add_",
    "sub",
    "sub_",
    "mul",
    "mul_",
    "div",
    "div_",
    "matmul",
    "mm",
    "bmm",
    "einsum",
    "sum",
    "mean",
    "max",
    "min",
    "amax",
    "amin",
    "softmax",
    "log_softmax",
    "topk",
    "sort",
    "argsort",
    "argmax",
    "argmin",
    "cumsum",
    "pow",
    "exp",
    "log",
    "sqrt",
    "rsqrt",
    "norm",
    "clamp",
    "clamp_",
    "sigmoid",
    "gelu",
    "silu",
    "relu",
    "tanh",
    "cat",
    "stack",
    "index_select",
    "gather",
    "scatter",
    "scatter_",
    "masked_fill",
    "masked_fill_",
    "where",
    "round",
    "floor",
    "ceil",
    "abs",
    "neg",
    "float",
    "half",
    "bfloat16",
    "int",
    "long",
    "all_reduce",
    "all_gather",
}
CREATORS = {
    "empty",
    "empty_like",
    "zeros",
    "zeros_like",
    "full",
    "full_like",
    "arange",
    "tensor",
    "as_tensor",
}
# calls that ask or check something; a name is all that is read, so a checker that computes would be missed
ASKS = re.compile(
    r"(^_*(get|is|has|use|supports?|on|should|validate|check|assert|resolve|infer|log|warn|debug|info|"
    r"ensure|init|initialize|register|current)(_|$))"
    r"|(_supports?_)|(^(getattr|hasattr|isinstance|issubclass|len|bool|str|repr|dict|list|tuple|set|range"
    r"|print|enumerate|zip|id|hash|callable|super|cast)$)|((Error|Exception|Warning)$)"
)
# aiter's own calls that only configure or prepare: they are not the one call a wrapper wraps
AITER_SETUP = re.compile(r"(^_*(get|is|has|supports?|check|validate|init)_)|(create_extension$)")
SHAPE_ONLY = {"shape", "dtype", "device", "ndim", "is_cuda", "itemsize", "layout"}
MAX_PATHS = 256


def is_tensor_name(arg):
    """Whether a parameter may hold a tensor: annotated as one, or not annotated at all."""
    if arg.annotation is None:
        return arg.arg not in ("self", "cls")
    return "Tensor" in ast.unparse(arg.annotation)


def none_test(test):
    """(name, which arm of an `if` has the name None or false), (None, None) for any other test."""
    if isinstance(test, ast.Name):
        return test.id, 1
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and isinstance(test.operand, ast.Name):
        return test.operand.id, 0
    if (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and len(test.ops) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value is None
        and isinstance(test.ops[0], (ast.Is, ast.IsNot))
    ):
        return test.left.id, 0 if isinstance(test.ops[0], ast.Is) else 1
    return None, None


def bound_to_aiter(tree, node):
    """{local name: dotted aiter name} of the imports of the file and of the function."""
    out = {}
    for statement in [*tree.body, *ast.walk(node)]:
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                if alias.name.split(".")[0] == "aiter":
                    out[alias.asname or "aiter"] = alias.name if alias.asname else "aiter"
        elif (
            isinstance(statement, ast.ImportFrom)
            and (statement.module or "").split(".")[0] == "aiter"
            and not statement.level
        ):
            for alias in statement.names:
                out[alias.asname or alias.name] = f"{statement.module}.{alias.name}"
    return out


class Reading:
    """What a framework function does beside calling aiter, over each path through it."""

    def __init__(self, library, module, node, depth=0):
        self.library, self.module, self.node, self.depth = library, module, node, depth
        self.file = str(library.file_of(module).relative_to(library.root))
        self.aiter = bound_to_aiter(parsed(library.file_of(module)), node)
        arguments = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        self.tensors = {a.arg for a in arguments if is_tensor_name(a)}
        self.too_many = False
        self.declining = set()  # ids of calls to a helper that may return without having computed

    def touches(self, e):
        """Whether an expression's value may be a tensor's data rather than its shape or a plain number."""
        if isinstance(e, ast.Name):
            return e.id in self.tensors
        if isinstance(e, ast.Attribute):
            return e.attr not in SHAPE_ONLY and self.touches(e.value)
        if isinstance(e, ast.Call):
            if isinstance(e.func, ast.Attribute):
                if e.func.attr in ("size", "numel", "dim", "element_size", "item"):
                    return False
                if self.touches(e.func.value):
                    return True
            return any(self.touches(a) for a in e.args)
        return any(self.touches(c) for c in ast.iter_child_nodes(e) if isinstance(c, ast.expr))

    def facts(self, e):
        """[(kind, line, what)] of one expression or simple statement, kind one of aiter / math / unresolved."""
        out = []
        if isinstance(e, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return out
        for c in ast.iter_child_nodes(e):
            out += self.facts(c)
        if isinstance(e, ast.BinOp) and (
            isinstance(e.op, ast.MatMult) or self.touches(e.left) or self.touches(e.right)
        ):
            out.append(("math", e.lineno, ast.unparse(e)[:80]))
        elif isinstance(e, ast.AugAssign) and (self.touches(e.target) or self.touches(e.value)):
            out.append(("math", e.lineno, ast.unparse(e)[:80]))
        elif isinstance(e, ast.Call):
            out += self.call(e)
        return out

    def call(self, c):
        text = ast.unparse(c.func)
        last = text.rsplit(".", 1)[-1]
        root = text.split(".")[0].split("(")[0]
        if root in self.aiter:
            if last[:1].isupper():
                return []  # an enum or a config class of aiter
            target = self.aiter[root] + text[len(root) :]
            return [] if AITER_SETUP.search(last) else [("aiter", c.lineno, target)]
        if root in ("torch", "F", "functional"):
            if text.startswith("torch.ops."):
                return [("unresolved", c.lineno, text)]
            if text.startswith(("F.", "functional.", "torch.nn.functional.")):
                return [("math", c.lineno, text)]
            if last in CREATORS or text.startswith(("torch.cuda.", "torch.compiler.")) or ASKS.search(last):
                return []
            return [("math" if last in MATH else "unresolved", c.lineno, text)]
        if isinstance(c.func, ast.Attribute):
            if (
                last in MOVES
                or ASKS.search(last)
                or "log" in root.lower()
                or (root.isupper() and root.strip("_"))
            ):
                return []
            if last in MATH and self.touches(c.func.value):
                return [("math", c.lineno, text[:80])]
            return [("unresolved", c.lineno, text[:80])]
        if last in ("max", "min", "sum", "abs", "round", "int", "float"):
            return [("math", c.lineno, text)] if any(self.touches(a) for a in c.args) else []
        if ASKS.search(last):
            return []
        got = self.library.resolve(self.module, last) if isinstance(c.func, ast.Name) else None
        if got is None and isinstance(c.func, ast.Name):  # imported inside the function
            for i in ast.walk(self.node):
                if isinstance(i, ast.ImportFrom):
                    for alias in i.names:
                        if (alias.asname or alias.name) == last:
                            got = self.library.resolve(self.library.absolute(self.module, i), alias.name)
        if got and isinstance(got[1], ast.ClassDef):
            return []
        if got and isinstance(got[1], ast.FunctionDef) and got[1] is not self.node and self.depth < 2:
            inner = Reading(self.library, got[0], got[1], self.depth + 1)
            paths = inner.paths()
            if inner.too_many:
                return [("unresolved", c.lineno, text)]
            if any(not p for p in paths):
                self.declining.add(id(c))
            # the inner function's busiest path stands for the call, with the math and unknowns of the paths that call
            # aiter: what a path without it computes is the native way taken instead (all paths where none calls it)
            busiest = max(paths, key=lambda p: sum(1 for f in p if f[0] == "aiter"))
            calling = [p for p in paths if any(f[0] == "aiter" for f in p)]
            others = [f for p in calling or paths for f in p if f[0] != "aiter"]
            return [f for f in busiest if f[0] == "aiter"] + sorted(set(others))
        return [("unresolved", c.lineno, text[:80])]

    def paths(self):
        """The facts of every path through the body; a path ends at its return or raise."""
        done = []

        def walk(statements, seen, maybe):
            """`maybe`: {name: the aiter facts of the call that made it, void where the name is None}."""
            if len(done) >= MAX_PATHS:
                self.too_many = True
                return
            if not statements:
                done.append(seen)
                return
            s, rest = statements[0], statements[1:]
            if isinstance(s, (ast.Return, ast.Assign, ast.AnnAssign)) and isinstance(s.value, ast.IfExp):
                arms = []  # `a if c else b` takes one arm, as an if statement does
                for value in (s.value.body, s.value.orelse):
                    arm = copy.copy(s)
                    arm.value = value
                    arms.append([arm])
                walk([ast.If(test=s.value.test, body=arms[0], orelse=arms[1]), *rest], seen, maybe)
            elif isinstance(s, (ast.Return, ast.Raise)):
                done.append(seen + self.facts(s))
            elif isinstance(s, ast.If):
                test = self.facts(s.test)
                name, none_arm = none_test(s.test)
                for i, arm in enumerate((s.body, s.orelse)):
                    void = maybe.get(name, []) if i == none_arm else []
                    walk(arm + rest, [f for f in seen if f not in void] + test, dict(maybe))
            elif isinstance(s, (ast.For, ast.AsyncFor, ast.While)):
                body = [f for x in s.body for f in self.facts(x)]
                head = self.facts(s.iter if hasattr(s, "iter") else s.test)
                walk(
                    rest, seen + head + body + [f for f in body if f[0] == "aiter"], maybe
                )  # a loop may call twice
            elif isinstance(s, (ast.With, ast.AsyncWith)):
                walk(s.body + rest, seen + [f for i in s.items for f in self.facts(i.context_expr)], maybe)
            elif isinstance(s, ast.Try):
                walk(s.body + s.orelse + s.finalbody + rest, seen, maybe)
                for handler in s.handlers:
                    walk(handler.body + s.finalbody + rest, seen, maybe)
            else:
                found = self.facts(s)
                if isinstance(s, (ast.Assign, ast.AnnAssign)) and s.value is not None:
                    made = (
                        any(f[0] == "aiter" for f in found)
                        or self.touches(s.value)
                        or (
                            isinstance(s.value, ast.Call)
                            and ast.unparse(s.value.func).rsplit(".", 1)[-1] in CREATORS
                        )
                    )
                    for t in ast.walk(ast.Module(body=[s], type_ignores=[])):
                        if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store):
                            (self.tensors.add if made else self.tensors.discard)(t.id)
                            maybe = {k: v for k, v in maybe.items() if k != t.id}
                            if id(s.value) in self.declining:
                                maybe[t.id] = [f for f in found if f[0] == "aiter"]
                walk(rest, seen + found, maybe)

        walk(list(self.node.body), [], {})
        return done


def wrapper_of(library, function):
    """Whether a framework function only wraps one aiter call: {verdict, at, aiter_calls, computes, unresolved}.
    verdict: wraps_one, computes_more, no_aiter_call or unknown. None when the source has no such function."""
    got = library.locate(function)
    if got is None or not isinstance(got[2], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    module, _, node = got
    reading = Reading(library, module, node)
    paths = reading.paths()
    every = sorted({f for p in paths for f in p}, key=lambda f: (f[0], f[1]))

    def listed(kind):
        return [{"at": f"{reading.file}:{line}", "what": what} for k, line, what in every if k == kind]

    out = {
        "at": f"{reading.file}:{node.lineno}",
        "paths": len(paths),
        "aiter_calls": listed("aiter"),
        "computes": listed("math"),
        "unresolved": listed("unresolved"),
    }
    shape = [
        (
            sum(f[0] == "aiter" for f in p),
            any(f[0] == "math" for f in p),
            any(f[0] == "unresolved" for f in p),
        )
        for p in paths
    ]
    if reading.too_many:
        return out | {"verdict": "unknown", "why": "too many paths to read"}
    if any(n >= 2 or (n == 1 and math) for n, math, _ in shape):
        return out | {
            "verdict": "computes_more",
            "why": "a path calls aiter twice or computes beside its aiter call",
        }
    if any(n == 1 for n, _, _ in shape):
        if any(n == 1 and unread for n, _, unread in shape):
            return out | {"verdict": "unknown", "why": "a call beside the aiter call cannot be read"}
        # a path without aiter beside one that only calls it chooses, or hands back to native code: that it computes the
        # same as the aiter call is not read
        why = "no path does anything but one aiter call"
        if any(n == 0 and (math or unread) for n, math, unread in shape):
            why = "every path that calls aiter does nothing but that call; the others are the native way taken instead"
        return out | {"verdict": "wraps_one", "why": why}
    if any(unread for _, _, unread in shape):
        return out | {"verdict": "unknown", "why": "no aiter call read, and some calls cannot be read"}
    return out | {"verdict": "no_aiter_call", "why": "it calls no aiter function"}


def takeover_entry(rows):
    """The aiter op that the stacks route the function by, from the first stack that has one."""
    for row in rows:
        if iface := row.get("interface"):
            return {
                "kind": "aiter_op",
                "target": None,
                "op": iface["op"],
                "at": f"{iface['file']}:{iface['line']}",
            }
    return None


# --------------------------------------------------------------------------------------------------------- the verdict


def judge(function, aklr, stacks, framework=None, env=None):
    """See the module's docstring. `stacks`: [{"name", "sources": [library source dirs], "versions": {name: version}}],
    the first one installed now; `framework`: {"name", "version", "source": the dir that holds its package, or None};
    `env`: the server process's environment.

    The answer, schema takeover/1 (a field that cannot be told is null, and `undecided` says why):
      verdict / said / why / needs  native: the current stack, other_version: another dependency version,
                                    not_enabled: a path exists but is off, aklr_missing: AKLR lacks an adapter or size,
                                    upstream_missing: the library lacks an interface, unknown: cannot tell
      route_allowed                 false: the target is an aiter function or only wraps one aiter call
      entry {kind, target, op, at}  where a takeover goes: aiter_op (aiter's own interface), aklr_route (AKLR has
                                    a route already), framework_route (one may be written), none, unknown
      wrapper                       what the framework's source says of the function: wraps_one, computes_more,
                                    no_aiter_call or unknown, with the calls it rests on; null when not read
      switches / evidence / undecided / stacks"""
    aklr = aklr if isinstance(aklr, Aklr) else Aklr(aklr)
    built = []  # read each library once, for the function and for a callee of it
    for stack in stacks:
        sources = stack.get("sources") or []
        built.append(
            stack
            | {
                "sources": [
                    s if isinstance(s, Library) else Library(s)
                    for s in (sources.values() if isinstance(sources, dict) else sources)
                ]
            }
        )
    head = function.split(".")[0]
    evidence, undecided, wrapper, target = [], [], None, function
    if head != "aiter" and framework and head == framework.get("name"):
        if not framework.get("source"):
            undecided.append(
                f"no source of {head} given: whether {function} only wraps one aiter call is not read"
            )
        else:
            wrapper = wrapper_of(Library(framework["source"]), function)
            if wrapper is None:
                undecided.append(f"the given source of {head} has no function {function}")
    if wrapper:
        evidence.append({"at": wrapper["at"], "what": f"{wrapper['verdict']}: {wrapper['why']}"})
        evidence += [{"at": x["at"], "what": f"calls {x['what']}"} for x in wrapper["aiter_calls"]]
        if wrapper["verdict"] == "wraps_one":
            callees = sorted({x["what"] for x in wrapper["aiter_calls"]})
            if len(callees) == 1:
                target = callees[0]
            else:
                undecided.append(f"different paths call different aiter functions: {callees}")
        elif wrapper["verdict"] == "unknown":
            undecided.append(wrapper["why"])
            evidence += [
                {"at": x["at"], "what": f"cannot read {x['what']}"} for x in wrapper["unresolved"][:5]
            ]

    out = rows_verdict(target, aklr, built, framework, env)
    out["function"] = function
    if framework and (unread := aklr.framework_routes(framework["name"])[1]):
        undecided.append(
            f"{len(unread)} of AKLR's route declarations cannot be read: {', '.join(unread[:5])}"
        )
    for row in out["stacks"]:
        if iface := row.get("interface"):
            evidence.append(
                {
                    "at": f"{iface['file']}:{iface['line']}",
                    "what": f"stack {row['name']} routes op {iface['op']}",
                }
            )
        if provider := row.get("provider"):
            evidence.append(
                {
                    "at": provider["file"],
                    "what": f"AKLR's selector for the op, contract version {provider['version']}",
                }
            )
        if route := row.get("framework_route"):
            evidence.append(
                {
                    "at": route["file"],
                    "what": f"AKLR's route on the function, admits this version: {route['admits']}",
                }
            )

    routed = next(
        (row["framework_route"] for row in out["stacks"] if row.get("framework_route", {}).get("admits")),
        None,
    )
    entry = takeover_entry(out["stacks"])
    if target.split(".")[0] == "aiter":
        route_allowed = False
        if entry:
            entry["target"] = target
        else:
            entry = {"kind": "none", "target": target, "op": None, "at": None}
        if target != function:
            out["why"] = (
                f"{function} only wraps one aiter call ({target}), which is taken over or not: {out['why']}"
            )
    elif wrapper and wrapper["verdict"] == "wraps_one":  # one call a path, of different aiter functions
        route_allowed = False
        entry = {"kind": "none", "target": None, "op": None, "at": wrapper["at"]}
    elif wrapper and wrapper["verdict"] in ("computes_more", "no_aiter_call"):
        route_allowed = True
        entry = {"kind": "framework_route", "target": function, "op": None, "at": wrapper["at"]}
        if not routed:
            out["verdict"], out["why"] = (
                "aklr_missing",
                f"AKLR has no route on it, and one may replace it: {wrapper['why']}",
            )
    elif routed:
        # AKLR's own route is on it already; whether the rule would admit a new one is still read from the source
        route_allowed = True if wrapper and wrapper["verdict"] != "unknown" else None
        entry = {"kind": "aklr_route", "target": function, "op": None, "at": routed["file"]}
    else:
        route_allowed = None
        entry = {"kind": "unknown", "target": None, "op": None, "at": None}
        if wrapper is None or wrapper["verdict"] != "wraps_one":
            out["verdict"] = "unknown"
            out["why"] = "; ".join(undecided) or out["why"]
    if routed and target == function:
        entry = {"kind": "aklr_route", "target": function, "op": None, "at": routed["file"]}
    evidence = [e for i, e in enumerate(evidence) if e not in evidence[:i]]
    out["said"] = SAID[out["verdict"]]
    switches = {}
    for row in out["stacks"]:
        enabled = row.get("enabled_by") or {}
        if enabled.get("switch"):
            switches[enabled["switch"]] = {"now": enabled["value"], "needs": "1"}
    return {
        "schema": "takeover/1",
        **out,
        "route_allowed": route_allowed,
        "rule": PLUGIN_RULE,
        "entry": entry,
        "wrapper": wrapper,
        "switches": switches,
        "evidence": evidence,
        "undecided": undecided,
    }


def admits(versions, installed):
    """Whether a route's versions take the installed framework: exact releases (a release's local label is
    dropped) or PEP 440 ranges. None when it cannot be told."""
    if versions is None or not installed:
        return None
    public = installed.split("+")[0]
    if not public.split("rc")[0].split(".dev")[0].strip("0."):
        public = installed  # a build of no release keeps its label
    told = [meets(v, public) if v[:1] in "<>=!~" else v == public for v in versions]
    return True if any(told) else None if None in told else False


def meets(spec, version):
    """Whether `version` meets a PEP 440 spec ('>=0.5.3'); None when it cannot be told."""
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version

        return SpecifierSet(spec).contains(Version(version), prereleases=True)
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


def fits(provider, iface):
    """[] when AKLR's selector takes this contract, else what does not fit."""
    out = []
    if provider["version"] != iface["version"] and provider["version"] not in iface["superseded"]:
        out.append(f"version: AKLR declares {provider['version']}, the op is {iface['version']}")
    n = len(iface["positional"])
    if provider["unpacks"] is not None:
        if (provider["unpacks"] - 1 > n) if provider["starred"] else provider["unpacks"] != n:
            out.append(f"arguments: AKLR's selector unpacks {provider['unpacks']}, the op hands {n}")
    if (run := provider["run"]) is not None:
        a = run.args
        positional, required = len(a.posonlyargs + a.args), len(a.posonlyargs + a.args) - len(a.defaults)
        named = {x.arg for x in a.args + a.kwonlyargs}
        if (
            (not a.vararg and n > positional)
            or (n < required and not a.vararg)
            or (not a.kwarg and set(iface["keyword_only"]) - named)
        ):
            out.append("run: AKLR's run does not take the op's arguments")
    return out


def in_stack(function, aklr, stack, framework, env):
    """One function on one stack."""
    out = {"name": stack["name"], "versions": stack["versions"]}
    head = function.split(".")[0]
    library = stack["libraries"].get(head)
    fw_routes = aklr.framework_routes(framework["name"])[0] if framework else {}
    if route := fw_routes.get(function):
        out["framework_route"] = {
            "file": route["at"],
            "versions": route["versions"],
            "role": route["role"],
            "caller": route["caller"],
            "callees": route["callees"],
            "admits": admits(route["versions"], framework.get("version")),
        }
    taken = library.takeover(function) if library else {}
    if library:
        out["found"] = taken.get("found")
        out["how"] = taken.get("how")
    if route := out.get("framework_route"):
        if route["admits"]:
            why = (
                "AKLR has a framework route of its own on the function"
                if route["role"] == "replaced"
                else f"AKLR's routes take over calls inside it: {', '.join(route['callees'])}"
            )
            return out | {"status": "framework_route", "why": why}
        if route["admits"] is None:
            return out | {
                "status": "unknown",
                "why": "AKLR has a route on it, but which versions it admits cannot be told",
            }
    if library is None:
        return out | {"status": "no_source", "why": f"no source of {head} was given for this stack"}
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
    off = (switch is not None and value not in ("1", "capture")) or env.get(
        library.kill_env or "", "1"
    ) == "0"
    if off:
        return out | {
            "status": "not_enabled",
            "why": f"{switch}={value}" if switch else "nothing enables the provider",
        }
    return out | {"status": "served", "why": "routed, adapted, loadable and enabled"}


SERVES = ("served", "framework_route")


def rows_verdict(function, aklr, stacks, framework=None, env=None):
    """The function on every stack, and the verdict those rows give."""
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
        "said": SAID[verdict],
        "why": why,
        "needs": needs,
        "stacks": rows,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--aklr", required=True)
    ap.add_argument(
        "--stack", action="append", required=True, help="NAME=source dir[,source dir]; the first is installed"
    )
    ap.add_argument("--version", action="append", default=[], help="STACK:name=version")
    ap.add_argument("--framework", help="name=version")
    ap.add_argument("--framework-source", help="the directory that holds the framework's package")
    ap.add_argument("--json", action="store_true", help="print the answers as JSON")
    ap.add_argument("--env", action="append", default=[], help="NAME=value of the server process")
    ap.add_argument("--function", action="append", required=True)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    stacks = [
        {"name": n, "sources": s.split(","), "versions": {}} for n, s in (x.split("=", 1) for x in a.stack)
    ]
    for x in a.version:
        stack, rest = x.split(":", 1)
        name, version = rest.split("=", 1)
        next(s for s in stacks if s["name"] == stack)["versions"][name] = version
    for s in stacks:
        s["sources"] = [Library(d) for d in s["sources"]]
    framework = dict(zip(("name", "version"), a.framework.split("=", 1))) if a.framework else None
    if a.framework_source:
        if not framework:
            ap.error("--framework-source needs --framework")
        framework["source"] = a.framework_source
    env = dict(x.split("=", 1) for x in a.env)
    aklr = Aklr(a.aklr)
    out = [judge(f, aklr, stacks, framework, env) for f in a.function]
    text = json.dumps(out, indent=1, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(text + "\n")
    if a.json:
        print(text)
        return 0
    for row in out:
        allowed = {True: "route allowed", False: "no route on it", None: "route: cannot tell"}[
            row["route_allowed"]
        ]
        print(
            f"{row['function']}: {row['said']} ({row['verdict']}) — {row['why']}"
            + (f" | needs {row['needs']}" if row["needs"] else "")
            + f" | {allowed}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
