# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the conditions of AKLR's routes and selectors read each time they are asked, for the profiled server only.

sitecustomize.py calls start() where PS_ROUTE_ATTRS_DIR is set; each process that asks a route writes
route_attrs.<pid>.json there. The probes are sys.monitoring events (Python 3.12+): nothing is wrapped or replaced, a
property or a method is never run to read a value, and a helper's answer is taken from the call the route itself made.

Which attributes to read comes from the source of each function under aklr/plugins that a ``*_route`` decorator
declares, and of each ``_select_*`` in a selector.py: what its conditions read from its parameters, from module
constants and from a zero-argument engine getter, and the AKLR helpers those conditions call (their own conditions
too). Calls are grouped by the nearest engine frame, the tensors passed and every value read, so what a route gave
back stands next to the values it was asked with.

Recording is off unless a profiler with Python stacks or a CUDA graph capture is open. Only the events needed
to detect window boundaries remain enabled outside those intervals. The one exception is the first
WARM route calls of a process before any window. A window that is only timed (no Python stacks) records nothing.

What the conditions read from a local is taken as the function returns, so a value computed inside it is there too.

What a route gave back: ``fallback`` (a FallbackReason and its member), ``served`` (an AKLR runnable was called inside
the route's call, outside the engine's own callable), ``native`` (that callable was asked for or ran: not a claim
that the route did no work of its own), ``answered`` (something else, with no AKLR kernel launched in the call),
``raised``, or ``value`` with the type where none of these can be told. ``at`` is the line the function returned from;
``inner`` is each None, bool or FallbackReason an AKLR helper gave during the call, with the line it returned from.
"""

from __future__ import annotations

import ast
import atexit
import enum
import importlib.util
import inspect
import json
import math
import os
import sys
import threading
import time
import types
from pathlib import Path

SCHEMA = "aklr-route-attributes/1"
TOOLS = (3, 5)  # sys.monitoring ids free of the debugger, coverage, the profiler and the dependency probe
GROUPS = 2000  # per route and process; past it, warm-up groups make way and other calls are only counted
WARM = 2000  # route calls recorded before the first window, then nothing until a window or a graph capture
GRAPHS = ("torch/cuda/graphs.py", ("CUDAGraph.capture_begin", "CUDAGraph.capture_end"))
DEPTH = 3  # helpers of helpers
DECORATORS = ("sglang_route", "vllm_route", "graph_route")
ENGINES = ("sglang", "vllm")
ORIGINAL = ("aklr/plugins/vllm/hook.py", "original")  # how a vLLM route asks for the engine's own callable
RUNNABLE = (
    "aklr/core/runtime/builder/runnable.py",
    "Runnable.__call__",
)  # every AKLR kernel is launched through it
INNER = 8  # helpers' answers kept for one call
ADDRESS = 1 << 40  # an int this large is an address or a handle, not a setting
TENSOR_ATTRS = ("shape", "dtype", "ndim", "is_cuda", "device", "requires_grad", "is_meta", "layout")
MISSING = object()
SCALARS = (bool, int, str, type(None))  # their text is kept, so a value seen before costs a lookup
TEXTS: dict = {}
FLUSH_SHARE = 50  # a write is followed by at least this many times its own length of quiet
# torch's own "profiler enabled" flag is the calling thread's: a route asked on another thread would look unsampled.
PROFILER = ("torch/profiler/profiler.py", ("_KinetoProfile.start_trace", "_KinetoProfile.stop_trace"))


# ----------------------------------------------------------------------------- what to read, from the sources


class Source:
    """One AKLR module's source: its functions, what its names are imported from, and its module-level names."""

    def __init__(self, root: Path, rel: str) -> None:
        self.rel = rel
        self.text = (root / rel).read_text(errors="replace")
        self.tree = ast.parse(self.text)
        self.module = rel[:-3].replace("/", ".").removesuffix(".__init__")
        self.functions = {n.name: n for n in self.tree.body if isinstance(n, ast.FunctionDef)}
        self.constants = {
            t.id
            for n in self.tree.body
            if isinstance(n, (ast.Assign, ast.AnnAssign))
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target])
            if isinstance(t, ast.Name)
        }

    def imports(self, function: ast.FunctionDef) -> dict[str, tuple[str, str | None]]:
        """name -> (module, attribute or None for a module), the function's own imports over the module's."""
        out: dict[str, tuple[str, str | None]] = {}
        for node in [*self.tree.body, *ast.walk(function)]:
            if isinstance(node, ast.ImportFrom) and node.module:
                base = node.module
                if node.level:
                    base = ".".join(self.module.split(".")[: -node.level] + [node.module])
                out.update({a.asname or a.name: (base, a.name) for a in node.names})
            elif isinstance(node, ast.Import):
                out.update({a.asname or a.name.split(".")[0]: (a.name, None) for a in node.names})
        return out


class Entry:
    """A route or selector: the reads and the calls whose answers its conditions use."""

    def __init__(self, kind: str, source: Source, node: ast.FunctionDef) -> None:
        self.kind, self.file, self.function, self.line = kind, source.rel, node.name, node.lineno
        self.params = [a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)]
        rest = [a.arg for a in (node.args.vararg, node.args.kwarg) if a is not None]
        # parameters that hold the call's arguments rather than being one: their tensors are told one by one
        self.spread = tuple(self.params if kind == "selector" else rest)
        self.params += rest
        self.unpacked = unpacked_of(node)
        self.target, self.around = targets_of(source, node)
        self.reads: list[dict] = []  # {at, source, expr, root, attrs}
        self.sites: list[dict] = []  # {at, source, expr, file, first, last, name}


def unpacked_of(node: ast.FunctionDef) -> dict[str, list[str]]:
    """parameter -> the names its items are unpacked into (``lhs, rhs = args``)."""
    out: dict[str, list[str]] = {}
    for held in ast.walk(node):
        if (
            isinstance(held, ast.Assign)
            and len(held.targets) == 1
            and isinstance(held.targets[0], (ast.Tuple, ast.List))
            and isinstance(held.value, ast.Name)
        ):
            names = [name_of(t.value if isinstance(t, ast.Starred) else t) for t in held.targets[0].elts]
            out.setdefault(held.value.id, names)
    return out


def stores_of(function: ast.FunctionDef) -> dict[str, list[int]]:
    """name -> the lines that assign it; a comprehension's own names are gone by the time the function returns."""
    own = {
        id(n)
        for node in ast.walk(function)
        if isinstance(node, ast.comprehension)
        for n in ast.walk(node.target)
    }
    out: dict[str, list[int]] = {}
    for node in ast.walk(function):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) and id(node) not in own:
            out.setdefault(node.id, []).append(node.lineno)
    return out


def addresses_of(function: ast.FunctionDef) -> set[str]:
    """The names assigned an address (``x.data_ptr()``, ``id(x)``): it says nothing and differs at every call."""
    return {
        target.id
        for node in ast.walk(function)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and name_of(node.value.func) in ("data_ptr", "id")
        for target in node.targets
        if isinstance(target, ast.Name)
    }


def decides(function: ast.FunctionDef) -> bool:
    """Whether the function ever returns something other than None: what it gives back is an answer."""
    return any(
        isinstance(n, ast.Return)
        and n.value is not None
        and not (isinstance(n.value, ast.Constant) and n.value.value is None)
        for n in ast.walk(function)
    )


def targets_of(source: Source, node: ast.FunctionDef) -> tuple[list[str], bool]:
    """The callees a route's decorators name, and whether it runs around the original."""
    targets, around = [], False
    for decorator in node.decorator_list:
        if not isinstance(decorator, ast.Call) or name_of(decorator.func) not in DECORATORS:
            continue
        for arg in decorator.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                targets.append(arg.value)
            else:
                targets.append(ast.get_source_segment(source.text, arg) or "")
        around |= any(
            k.arg == "around" and getattr(k.value, "value", False) is True for k in decorator.keywords
        )
    return targets, around


def name_of(node: ast.AST) -> str:
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""


class Index:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.sources: dict[str, Source | None] = {}
        self.entries: dict[tuple[str, str], Entry] = {}
        self.helpers: set[tuple[str, str]] = set()  # (file, function) of AKLR whose answer a condition uses
        self.getters: set[str] = set()  # names of engine getters a condition reads from
        self.answering: set[tuple[str, str]] = set()  # AKLR helpers, called anywhere, whose answers are kept
        self.errors: list[str] = []
        for path in sorted((root / "aklr" / "plugins").rglob("*.py")):
            rel = path.relative_to(root).as_posix()
            text = path.read_text(errors="replace")
            selector = path.name == "selector.py"
            if not selector and not any(f"{d}(" in text for d in DECORATORS):
                continue
            source = self.source(rel)
            if source is None:
                continue
            for node in source.tree.body:
                if not isinstance(node, ast.FunctionDef):
                    continue
                declared = [name_of(d.func) for d in node.decorator_list if isinstance(d, ast.Call)]
                routed = [d for d in declared if d in DECORATORS]
                if routed or (selector and node.name.startswith("_select_")):
                    kind = "selector" if not routed else "graph" if "graph_route" in routed else "route"
                    entry = Entry(kind, source, node)
                    try:
                        self.analyse(entry, source, node, {p: (p, ()) for p in entry.params}, 0)
                    except (RecursionError, ValueError, TypeError, AttributeError) as error:
                        self.errors.append(f"{rel}:{node.name}: {type(error).__name__}: {error}")
                    self.entries[rel, node.name] = entry

    def source(self, rel: str) -> Source | None:
        if rel not in self.sources:
            try:
                self.sources[rel] = Source(self.root, rel)
            except (OSError, SyntaxError, ValueError) as error:
                self.sources[rel] = None
                if (self.root / rel).exists():
                    self.errors.append(f"{rel}: {type(error).__name__}: {error}")
        return self.sources[rel]

    def module_source(self, module: str) -> Source | None:
        if not module.startswith("aklr."):
            return None
        stem = module.replace(".", "/")
        rel = f"{stem}.py" if (self.root / f"{stem}.py").is_file() else f"{stem}/__init__.py"
        return self.source(rel) if (self.root / rel).is_file() else None

    def analyse(
        self, entry: Entry, source: Source, function: ast.FunctionDef, bound: dict, depth: int
    ) -> None:
        """Add to ``entry`` what the conditions of ``function`` read; ``bound``: parameter -> (root, attributes)."""
        imports = source.imports(function)
        owner, stores = (source.rel, function.name), stores_of(function)
        addresses = addresses_of(function)
        loops = [
            (n.lineno, n.end_lineno or n.lineno)
            for n in ast.walk(function)
            if isinstance(n, (ast.For, ast.While))
        ]
        assigned: dict[str, list[ast.expr]] = {}
        for node in ast.walk(function):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                assigned.setdefault(node.targets[0].id, []).append(node.value)
        aliases = {k: v[0] for k, v in assigned.items() if len(v) == 1 and k not in bound}

        def at(node) -> str:
            return f"{source.rel}:{node.lineno}"

        def text(node) -> str:
            return " ".join((ast.get_source_segment(source.text, node) or "").split())

        def site(call: ast.Call, name: str) -> int:
            for n, held in enumerate(entry.sites):
                same = (held["file"], held["first"], held["source"], held["name"])
                if same == (source.rel, call.lineno, text(call), name):
                    return n
            entry.sites.append(
                {
                    "at": at(call),
                    "source": text(call),
                    "expr": text(call),
                    "file": source.rel,
                    "first": call.lineno,
                    "last": call.end_lineno or call.lineno,
                    "name": name,
                }
            )
            return len(entry.sites) - 1

        def getter(call: ast.expr) -> int | None:
            """The site of a zero-argument engine getter called here, or None."""
            if (
                not isinstance(call, ast.Call)
                or call.args
                or call.keywords
                or not isinstance(call.func, ast.Name)
            ):
                return None
            module, attr = imports.get(call.func.id, ("", None))
            if attr is None or module.split(".")[0] not in ENGINES:
                return None
            self.getters.add(attr)
            return site(call, attr)

        def chain(node: ast.expr, hops: int = 0) -> tuple | None:
            """(root, attributes) where the node is read by plain attribute access from something known."""
            if isinstance(node, ast.Name):
                if node.id in bound:
                    return bound[node.id]
                if node.id in aliases and hops < 4:
                    value = aliases[node.id]
                    number = getter(value)
                    return (("getter", number), ()) if number is not None else chain(value, hops + 1)
                if node.id in source.constants:
                    return (("global", source.module, node.id), ())
                module, attr = imports.get(node.id, ("", None))
                if attr and attr.isupper() and module.startswith("aklr."):
                    return (("global", module, attr), ())
                return None
            if isinstance(node, ast.Attribute):
                number = getter(node.value)
                if number is not None:
                    return (("getter", number), (node.attr,))
                base = chain(node.value, hops)
                return None if base is None else (base[0], (*base[1], node.attr))
            if isinstance(node, ast.Subscript):
                return chain(node.value, hops)
            return None

        def local(node: ast.expr) -> tuple[str, tuple] | None:
            """(name, attributes) where the node is read off a name the function has assigned by that line."""
            attrs, line = [], node.lineno
            while isinstance(node, (ast.Attribute, ast.Subscript)):
                if isinstance(node, ast.Attribute):
                    attrs.append(node.attr)
                node = node.value
            if isinstance(node, ast.Name) and any(n <= line for n in stores.get(node.id, ())):
                return node.id, tuple(reversed(attrs))
            return None

        def moves(name: str, line: int) -> bool:
            """Whether the name may hold something else by the time the function returns than it did on the line."""
            lines = stores[name]
            return any(n > line for n in lines) or any(
                a <= line <= b and any(a <= n <= b for n in lines) for a, b in loops
            )

        def read(node: ast.expr, found: tuple, held: tuple | None = None) -> None:
            root, attrs = found
            if root is None:
                return
            if isinstance(root, str):
                expr = ".".join((root, *attrs))
            elif root[0] == "global":
                expr = ".".join((f"{root[1]}.{root[2]}", *attrs))
            elif root[0] == "local":
                expr = ".".join((root[1], *attrs))
            else:
                expr = ".".join((f"{entry.sites[root[1]]['name']}()", *attrs))
            spec = {"at": at(node), "source": text(node), "expr": expr, "root": root, "attrs": attrs}
            spec["local"] = None if held is None else (owner, *held)
            spec["address"] = held is not None and held[0] in addresses
            spec["moved"] = held is not None and moves(held[0], node.lineno)
            if spec not in entry.reads:
                entry.reads.append(spec)

        def helper(call: ast.Call) -> tuple[Source, ast.FunctionDef] | None:
            func = call.func
            if isinstance(func, ast.Name):
                if func.id in source.functions:
                    return source, source.functions[func.id]
                module, attr = imports.get(func.id, ("", None))
                other = self.module_source(module) if attr else None
                return (other, other.functions[attr]) if other and attr in other.functions else None
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                module, attr = imports.get(func.value.id, ("", None))
                other = self.module_source(f"{module}.{attr}" if attr else module) if module else None
                if other and func.attr in other.functions:
                    return other, other.functions[func.attr]
            return None

        def visit(node: ast.AST) -> None:
            if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
                found, held = chain(node), local(node)
                if found is None and held is not None:
                    found = (("local", held[0]), held[1])
                if found is not None:
                    read(node, found, held)
                    if isinstance(node, ast.Subscript):
                        visit(node.slice)
                    return
            if isinstance(node, ast.Call):
                found = helper(node)
                if found is not None:
                    other, callee = found
                    site(node, callee.name)
                    self.helpers.add((other.rel, callee.name))
                    for child in (*node.args, *(k.value for k in node.keywords)):
                        visit(child)
                    if depth < DEPTH:
                        names = [a.arg for a in (*callee.args.posonlyargs, *callee.args.args)]
                        passed = dict(zip(names, node.args))
                        passed.update({k.arg: k.value for k in node.keywords if k.arg})
                        inner = {p: chain(v) or (None, ()) for p, v in passed.items()}
                        self.analyse(entry, other, callee, inner, depth + 1)
                    return
                if getter(node) is not None:
                    return
                if (
                    name_of(node.func) == "getattr"
                    and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                ):
                    base = chain(node.args[0])
                    if base is not None:
                        read(node, (base[0], (*base[1], str(node.args[1].value))))
                        return
                if isinstance(node.func, ast.Attribute):
                    visit(node.func.value)  # the object a method is asked of; the method itself is not read
                for child in (*node.args, *(k.value for k in node.keywords)):
                    visit(child)
                return
            for child in ast.iter_child_nodes(node):
                visit(child)

        for node in ast.walk(function):
            if isinstance(node, ast.Call):
                found = helper(node)
                if found is not None:
                    self.follow(*found, depth + 1)

        for node in ast.walk(function):
            if isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert)):
                visit(node.test)
            elif isinstance(node, (ast.BoolOp, ast.Compare)):
                visit(node)
            elif isinstance(node, ast.comprehension):
                for test in node.ifs:
                    visit(test)
            elif isinstance(node, ast.Match):
                visit(node.subject)
            elif isinstance(node, ast.Return) and node.value is not None and depth:
                visit(node.value)

    def follow(self, source: Source, function: ast.FunctionDef, depth: int) -> None:
        """A helper called anywhere in a route, and its helpers: what each gives back says where a call turned."""
        key = (source.rel, function.name)
        if depth > DEPTH or key in self.answering or not decides(function):
            return
        self.answering.add(key)
        imports = source.imports(function)
        for node in ast.walk(function):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            name = node.func.id
            module, attr = imports.get(name, ("", None))
            other = source if name in source.functions else self.module_source(module) if attr else None
            target = name if name in source.functions else attr
            if other is not None and target in other.functions:
                self.follow(other, other.functions[target], depth + 1)


# ----------------------------------------------------------------------------- reading a value without running code


def read_step(obj, name: str):
    """(value, None), or (MISSING, why): one attribute, run neither a property nor anything else to get it."""
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(obj, torch.Tensor):
        if name in TENSOR_ATTRS:
            return getattr(obj, name), None
    elif torch is not None and isinstance(obj, torch.nn.Module):
        held = object.__getattribute__(obj, "__dict__")
        if name in held:
            return held[name], None
        for table in ("_parameters", "_buffers", "_modules"):
            if name in held.get(table, ()):
                return held[table][name], None
    elif not isinstance(obj, type):
        try:
            held = object.__getattribute__(obj, "__dict__")
        except AttributeError:
            held = ()
        if name in held and not descriptor_wins(type(obj), name):
            return held[name], None  # the common case, without getattr_static's search
    static = inspect.getattr_static(obj, name, MISSING)
    if static is MISSING:
        return MISSING, f"no attribute {name} found without running code"
    if isinstance(static, (types.MemberDescriptorType, types.GetSetDescriptorType)):
        return getattr(obj, name), None  # a slot or a C field
    if isinstance(static, property):
        return MISSING, "property, not read by the probe"
    if isinstance(static, (types.FunctionType, classmethod, staticmethod, types.BuiltinFunctionType)):
        if name in getattr(obj, "__dict__", ()):
            return static, None  # a function held as a value
        return MISSING, "a method, not read"
    if hasattr(type(static), "__get__") and not isinstance(static, type):
        return MISSING, "a descriptor, not read by the probe"
    return static, None


def descriptor_wins(cls: type, name: str) -> bool:
    """A data descriptor of the class is what an attribute read gives, whatever the instance holds."""
    for klass in cls.__mro__:
        found = klass.__dict__.get(name, MISSING)
        if found is not MISSING:
            return hasattr(type(found), "__set__") or hasattr(type(found), "__delete__")
    return False


def encode(value):
    """A scalar as it is, a tensor by shape and type, anything else by its class: no contents, ids, paths or reprs."""
    torch = sys.modules.get("torch")
    if isinstance(value, enum.Enum):
        return {"enum": f"{type(value).__qualname__}.{value.name}"}
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value if -ADDRESS < value < ADDRESS else {"redacted": "address"}
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        if len(value) > 200:
            return {"redacted": "long"}
        if value.startswith(("/", "~", "file:")) or value.count("/") >= 2 or "\\" in value:
            return {"redacted": "path"}
        return value
    if torch is not None:
        if isinstance(value, torch.dtype):
            return {"dtype": str(value).removeprefix("torch.")}
        if isinstance(value, torch.device):
            return {"device": value.type}
        if isinstance(value, torch.Tensor):
            return {"tensor": tensor_of(value)}
    if isinstance(value, (tuple, list)) and len(value) <= 16:
        if all(v is None or isinstance(v, (bool, int, float, str)) for v in value):
            return [encode(v) for v in value]
    return {"type": f"{type(value).__module__}.{type(value).__qualname__}"}


def tensor_of(value) -> dict:
    out = {
        "shape": list(value.shape),
        "dtype": str(value.dtype).removeprefix("torch."),
        "device": value.device.type,
    }
    try:
        out |= {"stride": list(value.stride()), "contiguous": bool(value.is_contiguous())}
    except (RuntimeError, NotImplementedError):
        pass
    return out


def walk(value, attrs: tuple, label: str = "the value") -> tuple[str | None, str | None]:
    """(the encoded value as JSON, None) or (None, why) of ``attrs`` read off ``value``, which ``label`` names."""
    if value is MISSING:
        return None, "no such name in this call"
    try:
        for done, name in enumerate(attrs):
            if value is None:
                return None, f"{'.'.join((label, *attrs[:done]))} is None"
            value, why = read_step(value, name)
            if value is MISSING:
                return None, why
        if type(value) not in SCALARS:
            return json.dumps(encode(value), sort_keys=True), None
        key = (type(value), value)
        text = TEXTS.get(key)
        if text is None:
            text = json.dumps(encode(value), sort_keys=True)
            if len(TEXTS) < 4096:
                TEXTS[key] = text
        return text, None
    except Exception as error:  # noqa: BLE001 -- reading never changes the route's call
        return None, f"raised {type(error).__name__}"


# ----------------------------------------------------------------------------- watching


def rel_of(filename: str) -> str | None:
    """The file from its package on, for AKLR's and the engines' own files."""
    at = filename.rfind("/aklr/")
    if at >= 0 and "/site-packages/" not in filename[at:]:
        return filename[at + 1 :]
    at = max(filename.rfind(f"/{engine}/") for engine in ENGINES)
    return filename[at + 1 :] if at >= 0 else None


def engine_frame(frame) -> str | None:
    """The nearest frame of the engine's own code: "file:line function"."""
    while frame is not None:
        path = frame.f_code.co_filename
        rel = rel_of(path)
        if rel is not None and rel.startswith(ENGINES) and not path.endswith("hook_registry.py"):
            return f"{rel}:{frame.f_lineno} {frame.f_code.co_qualname}"
        frame = frame.f_back
    return None


def passed_to(entry, values):
    """(name, value) of each argument of the call, the items of a parameter that holds several one by one."""
    for name in entry.params:
        value = values.get(name)
        if name in entry.spread and isinstance(value, (tuple, list)):
            names = entry.unpacked.get(name) or []
            for i, item in enumerate(value):
                yield (names[i] if i < len(names) else f"{name}[{i}]"), item
        elif name in entry.spread and isinstance(value, dict):
            yield from ((str(key), item) for key, item in value.items())
        else:
            yield name, value


def moment(profiling: bool) -> str:
    """window: a profiler is on; capture: a CUDA graph is being captured (not counted as a window); else other."""
    torch = sys.modules.get("torch")
    if torch is None:
        return "other"
    try:
        if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
            return "capture"
        return "window" if profiling or torch.autograd._profiler_enabled() else "other"
    except (AttributeError, RuntimeError):
        return "other"


COUNTED = {"window": 0, "capture": 1}


def bump(counts: list, when: str) -> None:
    if when in COUNTED:
        counts[COUNTED[when]] += 1
    counts[2] += 1


def counted(counts: list) -> dict:
    return {"window": counts[0], "capture": counts[1], "all": counts[2]}


class Probe:
    def __init__(self, out: Path) -> None:
        self.out = out
        self.index: Index | None = None
        self.keys: dict = {}  # code object -> (file, function) of an AKLR or engine file, else None
        self.originals: set = set()  # code objects that around routes take as the call to hand back to
        self.inside = threading.local()
        self.lock = threading.Lock()
        self.routes: dict[tuple[str, str], dict] = {}  # entry -> {groups, truncated}
        self.errors: list[str] = []
        self.dirty = False
        self.tool = None
        self.profiling = False  # between a torch profiler's start and stop, in this process
        self.window = None  # "stacked" or "timed" while a profiler is open
        self.capturing = 0  # open CUDA graph captures
        self.warm = WARM
        self.off = None  # while the events are off: the code objects whose start turns them on again
        self.graph_codes: tuple = ()  # CUDAGraph.capture_begin and capture_end, once torch is there
        self.generation = 0  # of the calls being followed: those open across a pause are dropped

    def stack(self) -> list:
        if getattr(self.inside, "generation", None) != self.generation:
            self.inside.calls, self.inside.generation = [], self.generation
        return self.inside.calls

    # -- when anything is recorded at all

    def recording(self) -> bool:
        if self.capturing or self.window == "stacked":
            return True
        return self.window is None and self.warm > 0

    def switches(self) -> tuple | None:
        """The profiler's start and stop and the graph capture's begin and end, where torch has them as Python."""
        profiler = sys.modules.get("torch.profiler.profiler")
        graphs = sys.modules.get("torch.cuda.graphs")
        try:
            return (
                profiler._KinetoProfile.start_trace.__code__,
                profiler._KinetoProfile.stop_trace.__code__,
                graphs.CUDAGraph.capture_begin.__code__,
                graphs.CUDAGraph.capture_end.__code__,
            )
        except AttributeError:
            return None

    def apply(self) -> None:
        """Turn the events on where something is to be recorded and off where nothing is."""
        if self.tool is None:
            return
        mon = sys.monitoring
        if self.recording():
            if self.off is not None:
                for code in self.off:
                    mon.set_local_events(self.tool, code, 0)
                self.off = None
                self.generation += 1
                mon.set_events(self.tool, self.events)
        elif self.off is None:
            codes = self.switches()
            if codes is None:  # nothing would turn them on again: left on, and calls are not recorded
                return
            for code in codes:
                mon.set_local_events(self.tool, code, mon.events.PY_START)
            self.off, self.graph_codes = codes, codes[2:]
            mon.set_events(self.tool, 0)

    def switched(self, code, frame) -> None:
        """A profiler or a graph capture opens or closes."""
        name = code.co_qualname
        if name == PROFILER[1][0]:
            held = frame.f_locals.get("self")
            self.profiling = True
            self.window = "stacked" if getattr(held, "with_stack", True) else "timed"
        elif name == PROFILER[1][1]:
            self.profiling, self.window = False, None
        else:
            self.capturing = max(0, self.capturing + (1 if name == GRAPHS[1][0] else -1))
        self.apply()

    def key(self, code) -> tuple[str, str] | None:
        found = self.keys.get(code, MISSING)
        if found is MISSING:
            rel = rel_of(code.co_filename)
            found = self.keys[code] = None if rel is None else (rel, code.co_qualname)
            if self.index is None and rel is not None and rel.startswith("aklr/plugins/"):
                self.read_sources(Path(code.co_filename[: -len(rel)]))
        return found

    def read_sources(self, root: Path) -> None:
        try:
            index = Index(root)
            self.errors += index.errors[:20]
        except Exception as error:  # noqa: BLE001 -- a probe never breaks the server
            self.note(f"sources not read: {type(error).__name__}: {error}")
            index = Index.__new__(Index)
            index.entries, index.helpers, index.getters, index.answering = {}, set(), set(), set()
        self.index = index
        codes = self.switches()
        self.graph_codes = () if codes is None else codes[2:]

    # -- events

    # An exception out of a callback is raised in the watched function, so each one is kept in here.

    def on_start(self, code, offset):
        try:
            return self.started(code, offset)
        except Exception as error:  # noqa: BLE001
            self.note(f"start: {type(error).__name__}: {error}")
            return None

    def on_return(self, code, offset, value):
        try:
            return self.returned(code, offset, value)
        except Exception as error:  # noqa: BLE001
            self.note(f"return: {type(error).__name__}: {error}")
            return None

    def started(self, code, offset):
        key = self.key(code)
        if code in self.originals:
            for call in reversed(self.stack()):
                if code in call["originals"]:
                    call["native"] = True
                    call["inside"] += 1
                    break
            return None
        if code.co_qualname in GRAPHS[1] and (
            code in self.graph_codes or code.co_filename.endswith(GRAPHS[0])
        ):
            self.switched(code, None)
            return None
        if key == RUNNABLE:
            calls = self.stack()
            if calls and not calls[-1]["inside"]:  # not one the engine's own callable led to
                calls[-1]["launched"] = True
            return None
        if key is None:
            if code.co_filename.endswith(PROFILER[0]) and code.co_qualname in PROFILER[1]:
                self.switched(code, sys._getframe(2))
                return None
            return sys.monitoring.DISABLE
        if self.index is None:
            return None  # which of the engines' functions matter is not known yet
        entry = self.index.entries.get(key)
        if entry is None:
            return sys.monitoring.DISABLE
        if not self.recording() and moment(self.profiling) != "capture":
            return None
        if self.window is None and not self.capturing:
            self.warm -= 1
        try:
            self.begin(entry, sys._getframe(2))
        except Exception as error:  # noqa: BLE001
            self.note(f"{entry.file}:{entry.function}: {type(error).__name__}: {error}")

    def left(self, code) -> None:
        for call in reversed(self.stack()):
            if code in call["originals"] and call["inside"]:
                call["inside"] -= 1
                return

    def returned(self, code, offset, value):
        if code in self.originals:
            self.left(code)
            return None
        key = self.key(code)
        if key is None:
            return sys.monitoring.DISABLE
        if self.index is None:
            return None
        rel, name = key
        answers = key in self.index.helpers or (name in self.index.getters and rel.startswith(ENGINES))
        inner = key in self.index.answering
        if not answers and not inner and key not in self.index.entries and key != ORIGINAL:
            return sys.monitoring.DISABLE
        calls = self.stack()
        if not calls:
            return None
        try:
            if calls[-1]["code"] is code:
                self.finish(calls.pop(), value, frame=sys._getframe(2))
                if not calls and not self.recording():
                    self.apply()
            elif key == ORIGINAL:
                calls[-1]["native"] = True
                held = self.watch_original(value)
                if held is not None:
                    calls[-1]["originals"].add(held)
            else:
                frame = sys._getframe(2)
                gave = type(value).__name__ == "FallbackReason"
                if inner and (gave or value is None or isinstance(value, bool)):
                    if len(calls[-1]["gave"]) < INNER:
                        said = f"FallbackReason.{getattr(value, 'name', value)}" if gave else str(value)
                        calls[-1]["gave"].append((f"{rel}:{frame.f_lineno}", name, said))
                if answers:
                    self.answered(calls[-1], frame, name, value)
        except Exception as error:  # noqa: BLE001
            self.note(f"{rel}:{name}: {type(error).__name__}: {error}")
        return None

    def on_unwind(self, code, offset, error):
        try:
            if code in self.originals:
                self.left(code)
                return
            calls = self.stack()
            if calls and calls[-1]["code"] is code:
                self.finish(calls.pop(), None, raised=type(error).__name__, frame=sys._getframe(1))
        except Exception as failed:  # noqa: BLE001
            self.note(f"unwind: {type(failed).__name__}: {failed}")

    def note(self, error: str) -> None:
        if len(self.errors) < 20 and error not in self.errors:
            self.errors.append(error)

    # -- one call

    def begin(self, entry: Entry, frame) -> None:
        values = frame.f_locals
        torch = sys.modules.get("torch")
        args = []
        if torch is not None:
            for name, value in passed_to(entry, values):
                if isinstance(value, torch.Tensor):
                    args.append((name, tuple(value.shape), str(value.dtype).removeprefix("torch.")))
        original = None
        if entry.around and entry.params:
            original = self.watch_original(values.get(entry.params[0]))
        call = {
            "entry": entry,
            "code": frame.f_code,
            "caller": engine_frame(frame.f_back),
            "args": tuple(args),
            "reads": {},
            "results": {},
            "native": False,
            "originals": set() if original is None else {original},
            "inside": 0,  # how deep in the engine's own callable the call is
            "launched": False,
            "gave": [],  # (line, helper, answer)
        }
        for n, spec in enumerate(entry.reads):
            root = spec["root"]
            if isinstance(root, str):
                call["reads"][n] = walk(values.get(root, MISSING), spec["attrs"], root)
            elif root[0] == "global":
                module = sys.modules.get(root[1])
                held = MISSING if module is None else module.__dict__.get(root[2], MISSING)
                call["reads"][n] = walk(held, spec["attrs"], root[2])
        self.stack().append(call)

    def read_locals(self, call: dict, owner: tuple[str, str], frame) -> None:
        """What ``owner``'s conditions read off its own names, as they stand while it returns."""
        values = None
        for n, spec in enumerate(call["entry"].reads):
            if spec["local"] is None or spec["local"][0] != owner:
                continue
            values = frame.f_locals if values is None else values
            _, name, attrs = spec["local"]
            if spec["moved"]:
                call["reads"][n] = None, "assigned again after this line: what the condition saw is not known"
            elif spec["address"] and name in values:
                call["reads"][n] = json.dumps({"redacted": "address"}), None
            elif name in values:
                call["reads"][n] = walk(values[name], attrs, name)

    def watch_original(self, original):
        """The code of the callable an around route is handed, where it is Python, so that running it is seen."""
        try:
            function = inspect.unwrap(getattr(original, "__func__", original))
        except ValueError:
            return None
        code = getattr(getattr(function, "__func__", function), "__code__", None)
        if code is not None and code not in self.originals:
            self.originals.add(code)
            sys.monitoring.restart_events()  # it may have run, and been turned off, before it was known
        return code

    def answered(self, call: dict, frame, name: str, value) -> None:
        """A helper or getter returning inside a route: keep it for the site that called it."""
        self.read_locals(call, (rel_of(frame.f_code.co_filename), name), frame)
        caller = frame.f_back
        rel = rel_of(caller.f_code.co_filename)
        entry = call["entry"]
        for n, site in enumerate(entry.sites):
            if (
                site["name"] == name
                and site["file"] == rel
                and site["first"] <= caller.f_lineno <= site["last"]
            ):
                call["results"][n] = walk(value, ())
                for k, spec in enumerate(entry.reads):
                    if not isinstance(spec["root"], str) and spec["root"] == ("getter", n):
                        call["reads"][k] = walk(value, spec["attrs"], f"{name}()")

    def said(self, call: dict, value, raised: str | None) -> tuple[str, str | None]:
        if raised is not None:
            return "raised", raised
        entry = call["entry"]
        if type(value).__name__ == "FallbackReason":
            return "fallback", str(getattr(value, "name", None) or getattr(value, "value", None))
        if entry.kind != "route":
            return "value", json.dumps(encode(value), sort_keys=True)
        if call["launched"]:
            return "served", None
        if call["native"]:
            return "native", None
        if entry.around and not call["originals"]:
            return "value", type(value).__qualname__
        return "answered", None

    def finish(self, call: dict, value, raised: str | None = None, frame=None) -> None:
        entry = call["entry"]
        at = None
        if frame is not None:
            at = f"{entry.file}:{frame.f_lineno}"
            self.read_locals(call, (entry.file, entry.function), frame)
        never = (None, "the getter it is read from was not seen returning to this line")
        unseen = (None, "no answer seen in this call: not reached, or given without running Python code")
        unset = (None, "not assigned on the path this call took")
        read = (
            *(call["reads"].get(n, unset if spec["local"] else never) for n, spec in enumerate(entry.reads)),
            *(call["results"].get(n, unseen) for n in range(len(entry.sites))),
        )
        outcome = (*self.said(call, value, raised), at, tuple(call["gave"]))
        when = moment(self.profiling)
        with self.lock:
            route = self.routes.setdefault(
                (entry.file, entry.function), {"groups": {}, "truncated": [0, 0, 0]}
            )
            key = (call["caller"], call["args"], read)
            group = route["groups"].get(key)
            self.dirty = True
            if group is None:
                if len(route["groups"]) >= GROUPS and not self.make_way(route, when):
                    bump(route["truncated"], when)
                    return
                group = route["groups"][key] = {"calls": [0, 0, 0], "returned": {}}
            bump(group["calls"], when)
            answered, seconds = group["returned"].setdefault(outcome, ([0, 0, 0], {}))
            bump(answered, when)
            if (
                when == "window"
            ):  # by the second, so that the pack can tell one phase's windows from another's
                second = int(time.time())
                seconds[second] = seconds.get(second, 0) + 1

    def make_way(self, route: dict, when: str) -> bool:
        """For a sampled call, drop a group no window or capture saw; its calls are counted as unrecorded."""
        if when not in COUNTED:
            return False
        for key, group in route["groups"].items():
            if not group["calls"][0] and not group["calls"][1]:
                route["truncated"][2] += route["groups"].pop(key)["calls"][2]
                return True
        return False

    # -- what is written

    def snapshot(self) -> list:
        """The counts as they stand, copied under the lock: the document is made outside it."""
        with self.lock:
            return [
                (
                    entry_key,
                    list(route["truncated"]),
                    [
                        (
                            key,
                            list(group["calls"]),
                            [(o, list(c), dict(s)) for o, (c, s) in group["returned"].items()],
                        )
                        for key, group in route["groups"].items()
                    ],
                )
                for entry_key, route in sorted(self.routes.items())
            ]

    def document(self) -> dict:
        torch = sys.modules.get("torch")
        rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or ""
        rank = int(rank) if rank.isdigit() else None
        if torch is not None and torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
        routes, decoded = [], {}
        for (file, function), truncated, held in self.snapshot():
            entry = self.index.entries[file, function]
            specs = [*((s, "attribute") for s in entry.reads), *((s, "call_result") for s in entry.sites)]
            groups = []
            for (caller, args, read), counts, answers in held:
                calls = counted(counts)
                for value, _ in read:
                    if value is not None and value not in decoded:
                        decoded[value] = json.loads(value)
                groups.append(
                    {
                        "caller": caller,
                        "args": [{"name": n, "shape": list(s), "dtype": d} for n, s, d in args],
                        "calls": calls,
                        "reads": [
                            {
                                "at": spec["at"],
                                "source": spec["source"],
                                "expr": spec["expr"],
                                "kind": kind,
                                "values": []
                                if value is None
                                else [{"value": decoded[value], "calls": calls}],
                                "missing": why,
                            }
                            for (spec, kind), (value, why) in zip(specs, read)
                        ],
                        "returned": [
                            {
                                "kind": k,
                                "reason": r,
                                "at": at,
                                "inner": [{"at": a, "function": f, "gave": g} for a, f, g in gave],
                                "calls": counted(c),
                                "window_seconds": seconds,
                            }
                            for (k, r, at, gave), c, seconds in answers
                        ],
                    }
                )
            routes.append(
                {
                    "kind": entry.kind,
                    "file": file,
                    "function": function,
                    "line": entry.line,
                    "target": entry.target,
                    "groups": groups,
                    "truncated": counted(truncated),
                }
            )
        return {
            "schema": SCHEMA,
            "pid": os.getpid(),
            "rank": rank,
            "errors": list(self.errors),
            "routes": routes,
        }

    def flush(self) -> None:
        if not self.dirty:
            return
        self.dirty = False
        try:
            self.out.mkdir(parents=True, exist_ok=True)
            path = self.out / f"route_attrs.{os.getpid()}.json"
            scratch = path.with_suffix(".tmp")
            scratch.write_text(json.dumps(self.document()))
            scratch.replace(path)
        except Exception as error:  # noqa: BLE001
            self.note(f"not written: {type(error).__name__}: {error}")

    def keep_flushing(self, every: float) -> None:
        wait = every
        while True:
            time.sleep(wait)
            started = time.monotonic()
            self.flush()
            wait = max(every, FLUSH_SHARE * (time.monotonic() - started))

    def flusher(self, every: float) -> None:
        threading.Thread(target=self.keep_flushing, args=(every,), daemon=True, name="ps-route-attrs").start()

    def forked(self, every: float) -> None:
        """A forked worker keeps the events but none of the threads: its calls are its own."""
        self.lock, self.routes, self.dirty, self.warm = threading.Lock(), {}, False, WARM
        self.flusher(every)

    def watch(self) -> bool:
        mon = getattr(sys, "monitoring", None)
        if mon is None:
            return False
        self.tool = next((t for t in TOOLS if mon.get_tool(t) is None), None)
        if self.tool is None:
            return False
        mon.use_tool_id(self.tool, "problem_setting.route_attrs")
        events = mon.events
        mon.register_callback(self.tool, events.PY_START, self.on_start)
        mon.register_callback(self.tool, events.PY_RETURN, self.on_return)
        mon.register_callback(self.tool, events.PY_UNWIND, self.on_unwind)
        self.events = events.PY_START | events.PY_RETURN | events.PY_UNWIND
        mon.set_events(self.tool, self.events)
        return True

    def stop(self) -> None:
        """At exit: write what is left and take the events out before the interpreter takes the modules down."""
        self.flush()
        self.unwatch()

    def unwatch(self) -> None:
        mon = sys.monitoring
        if self.tool is not None:
            for code in self.off or ():
                mon.set_local_events(self.tool, code, 0)
            self.off = None
            mon.set_events(self.tool, 0)
            mon.free_tool_id(self.tool)
            self.tool = None


def start(out: str, every: float = 5.0) -> Probe | None:
    """Watch from here on; write every ``every`` seconds what changed, and at exit. Nothing where AKLR is absent."""
    if importlib.util.find_spec("aklr") is None:
        return None
    probe = Probe(Path(out))
    if not probe.watch():
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / f"route_attrs.{os.getpid()}.json").write_text(
            json.dumps(
                {"schema": SCHEMA, "pid": os.getpid(), "errors": ["no sys.monitoring tool"], "routes": []}
            )
        )
        return None
    probe.flusher(every)
    os.register_at_fork(after_in_child=lambda: probe.forked(every))
    atexit.register(probe.stop)
    return probe
