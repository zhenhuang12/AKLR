"""For every AKLR route the sampled stacks show: was the call served or handed back, and which of the route's conditions
were true, were false, or cannot be told.

Facts only. What the profiler saw run inside the route (every Python and built-in function it called, in order) is
matched against the paths through the route's own source; a condition has a value only when every path that fits
agrees on it. A route's arguments are not in a trace, so nothing is computed from them. Whether AKLR can take a call is
not this program's to say.

usage: PYTHONPATH=<AKLR tree> python3 route_decisions.py --tree <AKLR tree> --sglang <dir holding the framework package>
       (--framework vllm --framework-version <release> for a vLLM sample)
       --items <evidence/decode/items> --out route_decisions.json <trace.json.gz>...
"""

import argparse
import ast
import bisect
import collections
import gzip
import hashlib
import importlib
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import untool  # noqa: E402

FRAME = re.compile(r"^(.*)\((\d+)\): (.*)$")
BUILTIN = re.compile(r"^<built-in (?:function|method) ([\w.]+?)(?: of [\w. ]+ object(?: at 0x[0-9a-f]+)?)?>$")
HOOKS = {"sglang": "aklr/plugins/sglang/hook.py", "vllm": "aklr/plugins/vllm/hook.py"}
# the files that wrap a framework's function so that a hook can run around it: plumbing, not the function they stand for
WRAPPERS = ("sglang/srt/plugins/hook_registry.py", "aklr/core/runtime/_vllm_hook_registry.py")
# the kernel cache's directory of a launch names the kernel by the hash of its sources
CACHED = re.compile(r"/aklr-kernels/\w+/_aklr_\w+?_([0-9a-f]{16})/")
PACKAGES = ("aklr/", "sglang/", "aiter/", "vllm/")
# microseconds: ``ts + dur`` of two frames that end in the same nanosecond may differ by a rounding
ROUNDING = 0.002
# A function with this many paths is left as "cannot be told" rather than matched against some of them.
MAX_PATHS = 4000
# C functions and tensor methods, which the profiler records wherever Python calls them
RECORDED = {
    "isinstance",
    "len",
    "getattr",
    "hasattr",
    "is_contiguous",
    "data_ptr",
    "dim",
    "numel",
    "element_size",
    "stride",
}


def relative(path):
    """The path from the package's root, for the files of the three packages; else None."""
    for package in PACKAGES:
        if path.startswith(package):
            return path
    for package in PACKAGES:
        # the last one: a checkout may itself be in a directory of that name
        if (at := path.rfind("/" + package)) >= 0:
            return path[at + 1 :]
    return None


# A frame under aklr/core/runtime/ marks a launch as AKLR's, but the file that wraps vLLM's functions with AKLR's
# hooks lives there too: it is on the stack of every hooked call, those handed back to vLLM as well.
def dispatcher_frame(file):
    return (
        bool(file) and file.startswith("aklr/core/runtime/") and not file.endswith("/_vllm_hook_registry.py")
    )


class Event:
    """One python_function event of a trace: a Python frame or a built-in call."""

    __slots__ = (
        "id",
        "parent",
        "ts",
        "end",
        "tid",
        "file",
        "line",
        "function",
        "builtin",
        "generated",
        "children",
        "kernel",
    )

    def __init__(self, raw):
        args = raw["args"]
        self.id, self.parent = args["Python id"], None  # the trace's nesting sets it
        self.ts, self.end, self.tid = raw["ts"], raw["ts"] + raw.get("dur", 0), raw.get("tid")
        self.children = []
        self.file, self.line, self.builtin = None, None, False
        name = raw["name"]
        self.generated = name.startswith("<api:")  # the functions of AKLR's ops
        cached = CACHED.search(name)
        self.kernel = cached[1] if cached else None
        if found := FRAME.match(name):
            self.file, self.line, self.function = relative(found[1]), int(found[2]), found[3]
        elif found := BUILTIN.match(name):
            self.function, self.builtin = found[1].rpartition(".")[2], True
        else:
            self.function = name


def nest(events):
    """Set each frame's caller and callees from the times of one thread's frames, given in order of their starts, the
    longer first. The trace's "Python parent id" is not read: the profiler now and then gives a frame the wrong one,
    which takes what it launched out of the frames it ran in."""
    running = []
    for event in events:
        # leave those that had ended before this one began, or end before it does
        while running and (running[-1].end <= event.ts or running[-1].end < event.end - ROUNDING):
            running.pop()
        if running:
            event.parent = running[-1].id
            running[-1].children.append(event)
        running.append(event)


class Trace:
    def __init__(self, path):
        self.path = Path(path)
        data = self.path.read_bytes()
        self.sha256 = hashlib.sha256(data).hexdigest()
        raw = untool.strip(
            json.loads(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data)["traceEvents"]
        )
        self.events = {}
        for one in raw:
            if one.get("cat") == "python_function":
                event = Event(one)
                self.events[event.id] = event
        self.launches = {
            one["args"]["correlation"]: (one.get("tid"), one["ts"])
            for one in raw
            if one.get("cat") == "cuda_runtime" and "correlation" in one.get("args", {})
        }
        by_thread = collections.defaultdict(list)
        for event in self.events.values():
            by_thread[event.tid].append(event)
        self.threads = {
            tid: sorted(events, key=lambda e: (e.ts, -e.end, e.id)) for tid, events in by_thread.items()
        }
        for events in self.threads.values():
            nest(events)
        self.starts = {tid: [e.ts for e in events] for tid, events in self.threads.items()}

    def chain(self, correlation):
        """The Python frames a launch was made in, outermost first; [] when the trace has no such launch."""
        if correlation not in self.launches:
            return []
        tid, ts = self.launches[correlation]
        index = bisect.bisect_right(self.starts.get(tid, []), ts) - 1
        event = self.threads[tid][index] if index >= 0 else None
        # the last frame that began before the launch, or the nearest of its callers that had not ended
        while event is not None and event.end < ts:
            event = self.events.get(event.parent)
        frames = []
        while event is not None:
            frames.append(event)
            event = self.events.get(event.parent)
        return frames[::-1]


class Source:
    """The function definitions of the files a trace names, from the tree and the framework that were sampled."""

    def __init__(self, tree, framework_root, framework="sglang"):
        self.roots = {"aklr/": Path(tree), f"{framework}/": Path(framework_root)}
        self.files = {}
        # vLLM's routes name the callee where the caller looks it up, often a name the module imported
        self.follow_imports = framework == "vllm"

    def path(self, file):
        for prefix, root in self.roots.items():
            if file.startswith(prefix):
                return root / file

    def file(self, file):
        """-> (text, {first line: FunctionDef}, {qualified name: FunctionDef}), or None."""
        if file not in self.files:
            path = self.path(file)
            if path is None or not path.is_file():
                self.files[file] = None
            else:
                text = path.read_text()
                by_line, by_name = {}, {}

                def visit(node, prefix):
                    for child in ast.iter_child_nodes(node):
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            # a frame's line is that of the first decorator
                            first = min([child.lineno, *(d.lineno for d in child.decorator_list)])
                            by_line[first] = by_line[child.lineno] = child
                            by_name[prefix + child.name] = child
                            visit(child, prefix + child.name + ".")
                        elif isinstance(child, ast.ClassDef):
                            visit(child, prefix + child.name + ".")
                        else:
                            visit(child, prefix)

                visit(ast.parse(text), "")
                self.files[file] = (text, by_line, by_name)
        return self.files[file]

    def function(self, file, line, name):
        found = self.file(file) if file else None
        node = found[1].get(line) if found else None
        return node if node is not None and node.name == name else None

    def resolve_target(self, target, seen=()):
        """'sglang.a.b.Class.method' -> (file, FunctionDef) in the sampled framework, or None."""
        parts = target.split(".")
        for split in range(len(parts) - 1, 0, -1):
            for file in ("/".join(parts[:split]) + ".py", "/".join(parts[:split]) + "/__init__.py"):
                if (found := self.file(file)) and (node := found[2].get(".".join(parts[split:]))):
                    return file, node
                if found and self.follow_imports and len(seen) < 8:
                    for other in imported_as(
                        found[0], parts[:split], file.endswith("__init__.py"), parts[split]
                    ):
                        other = ".".join([other, *parts[split + 1 :]])
                        if other not in seen and (there := self.resolve_target(other, (*seen, other))):
                            return there
        return None


def imported_as(text, module, package, name):
    """What the ``from ... import`` statements of a module's source may bind ``name`` to, as dotted names: the statement
    that names it, else every ``import *``."""
    named, starred = [], []
    for node in ast.walk(ast.parse(text)):
        if not isinstance(node, ast.ImportFrom):
            continue
        base = module[: len(module) - node.level + package] if node.level else []
        base = [*base, *((node.module or "").split(".") if node.module else [])]
        for alias in node.names:
            if alias.name == "*":
                starred.append(".".join([*base, name]))
            elif (alias.asname or alias.name) == name:
                named.append(".".join([*base, alias.name]))
    return named or starred


def tree_kernels(tree, sorted_key_json):
    """{the hash a kernel package is named by: its file in the tree}, as AKLR's KernelSpec.content_hash computes it."""
    kernels = {}
    for path in Path(tree).glob("aklr/**/impls/**/*.json"):
        kernel = json.loads(path.read_text()).get("kernel")
        if kernel and "sources" in kernel:
            sources = [[s["path"], s["content"]] for s in kernel["sources"]]
            parts = sorted_key_json({"entry_point": kernel["entry_point"], "sources": sources})
            kernels[hashlib.sha256(parts.encode()).hexdigest()[:16]] = str(path.relative_to(tree))
    return kernels


class Atom:
    """One operand of a condition, with the value it has on one path."""

    def __init__(self, file, node, source_text, value):
        self.file, self.line, self.column, self.value = file, node.lineno, node.col_offset, value
        self.expr = " ".join((ast.get_source_segment(source_text, node) or ast.dump(node)).split())
        self.node = node
        self.via_helper = False  # its value is what a helper's own operands decided

    @property
    def key(self):
        return self.file, self.line, self.column, self.expr


def calls_in(node, required=True):
    """(name, required, node) of the calls and attribute loads an expression makes, in the order it makes them. An
    attribute load is listed because it may be a property, which the profiler records as a call."""
    if node is None:
        return []
    if isinstance(node, ast.BoolOp):
        first, *rest = node.values
        return calls_in(first, required) + [c for value in rest for c in calls_in(value, False)]
    if isinstance(node, ast.IfExp):
        return calls_in(node.test, required) + calls_in(node.body, False) + calls_in(node.orelse, False)
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
        first = node.generators[0].iter
        rest = [c for child in ast.iter_child_nodes(node) for c in calls_in(child, False)]
        return calls_in(first, required) + rest
    if isinstance(node, ast.Lambda):
        return []
    found = [c for child in ast.iter_child_nodes(node) for c in calls_in(child, required)]
    if isinstance(node, ast.Call):
        func = node.func
        name = (
            func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
        )
        if name:
            found.append((name, required, node))
    elif isinstance(node, ast.Attribute):
        found.append((node.attr, False, node))
    return found


class Path_:
    """One way through a function up to where it is now."""

    def __init__(self, atoms=(), calls=(), assigned=None, repeated=(), known=None, aliases=None):
        self.atoms, self.calls, self.assigned = list(atoms), list(calls), dict(assigned or {})
        self.known = dict(known or {})  # names whose truth this path has fixed
        self.aliases = dict(aliases or {})  # names that stand for another name on this path
        self.repeated = set(repeated)  # calls of loops and comprehensions: any number of them, in any order
        self.exit_file, self.exit_line, self.exit_kind, self.exit_value, self.exit_node = (
            None,
            None,
            None,
            None,
            None,
        )

    def then(self, atoms=(), calls=(), assigned=None, repeated=(), known=None, aliases=None):
        return Path_(
            self.atoms + list(atoms),
            self.calls + list(calls),
            self.assigned | (assigned or {}),
            self.repeated | set(repeated),
            self.known | (known or {}),
            self.aliases | (aliases or {}),
        )

    def allows(self, atoms):
        return all(
            self.known.get(a.node.id, a.value) == a.value for a in atoms if isinstance(a.node, ast.Name)
        )


def test_paths(node, file, text):
    """The ways a condition can be evaluated: (its value, the operands evaluated, the calls made). `and`, `or` and
    `not` are taken apart, so each operand has its own value."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return [(not value, atoms, calls) for value, atoms, calls in test_paths(node.operand, file, text)]
    if isinstance(node, ast.BoolOp):
        stops_at = isinstance(node.op, ast.Or)
        done, going = [], [([], [])]
        for operand in node.values:
            ways = test_paths(operand, file, text)
            after = []
            for atoms, calls in going:
                for value, more_atoms, more_calls in ways:
                    so_far = (atoms + more_atoms, calls + more_calls)
                    done.append((stops_at, *so_far)) if value == stops_at else after.append(so_far)
            going = after
            if len(done) + len(going) > MAX_PATHS:
                raise TooMany
        return done + [(not stops_at, atoms, calls) for atoms, calls in going]
    calls = calls_in(node)
    return [(value, [Atom(file, node, text, value)], calls) for value in (True, False)]


def comprehended(node):
    """The names called inside a comprehension of ``node``."""
    loops = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
    return {
        name for found in ast.walk(node) if isinstance(found, loops) for name, _, _ in calls_in(found, False)
    }


class TooMany(Exception):
    pass


def exit_of(value):
    """What kind of thing a `return` gives back."""
    if value is None:
        return "constant", None
    if isinstance(value, ast.Constant):
        return "constant", value.value
    if (
        isinstance(value, ast.Attribute)
        and isinstance(value.value, ast.Name)
        and value.value.id == "FallbackReason"
    ):
        return "reason", value.attr
    if isinstance(value, ast.Name):
        return "name", value.id
    if isinstance(value, (ast.Tuple, ast.List, ast.Dict)):
        return "value", None
    if isinstance(value, ast.Call):
        func = value.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        return ("value", None) if name[:1].isupper() else ("call", name)
    return "value", None


def said_of(path, name):
    """What the path's conditions have said a returned name is: a fallback reason, something else, or nothing."""
    for atom in reversed(path.atoms):
        node = atom.node
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", "") == "isinstance"
            and len(node.args) == 2
        ):
            if (
                getattr(node.args[0], "id", "") == name
                and getattr(node.args[1], "id", "") == "FallbackReason"
            ):
                return "reason" if atom.value else "value"
        elif isinstance(node, ast.Compare) and getattr(node.left, "id", "") == name:
            asked = getattr(path.assigned.get(name), "func", None)
            if getattr(asked, "attr", "") == "fallback_reason" and isinstance(node.ops[0], ast.IsNot):
                if atom.value:
                    return "reason"
    return None


def guards_of(function):
    """{line of a return: the test of the innermost `if` it is under}."""
    guards = {}

    def visit(node, test):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Return) and test is not None:
                guards[child.lineno] = test
            if isinstance(child, ast.If):
                for statement in (*child.body, *child.orelse):
                    visit(ast.Module(body=[statement], type_ignores=[]), child.test)
            elif not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                visit(child, test)

    visit(function, None)
    return guards


def decider(atoms, guard):
    """The operand a way out depended on, of the guard of its return; and when that operand asked a helper, the
    operand the helper ended on."""
    if not atoms:
        return None, None
    under = {id(node) for node in ast.walk(guard)} if guard is not None else set()
    at = next((i for i in range(len(atoms) - 1, -1, -1) if id(atoms[i].node) in under), len(atoms) - 1)
    if not atoms[at].via_helper:
        return atoms[at], None
    return atoms[at], next((atoms[i] for i in range(at - 1, -1, -1) if not atoms[i].via_helper), None)


def paths_of(function, file, text):
    """Every path through ``function`` to a return (or its end), and the atoms, calls and exit of each."""
    done = []

    def finish(path, line, value):
        if isinstance(value, ast.IfExp):
            for truth, atoms, calls in test_paths(value.test, file, text):
                if path.allows(atoms):
                    finish(path.then(atoms, calls), line, value.body if truth else value.orelse)
        elif isinstance(value, ast.BoolOp) or (
            isinstance(value, ast.UnaryOp) and isinstance(value.op, ast.Not)
        ):
            for truth, atoms, calls in test_paths(value, file, text):
                end = path.then(atoms, calls)
                end.exit_file, end.exit_line, end.exit_kind, end.exit_value = file, line, "constant", truth
                done.append(end)
        else:
            end = path.then(calls=calls_in(value))
            end.exit_file, end.exit_line, end.exit_node = file, line, value
            end.exit_kind, end.exit_value = exit_of(value)
            if end.exit_kind == "name" and (kind := said_of(end, value.id)):
                end.exit_kind = kind
            done.append(end)
        if len(done) > MAX_PATHS:
            raise TooMany

    def block(statements, paths):
        for statement in statements:
            if not paths:
                break
            paths = one(statement, paths)
            if len(paths) > MAX_PATHS:
                raise TooMany
        return paths

    def maybe(statements, paths):
        """A loop body or a handler: its calls may run any number of times, its returns may be taken."""
        calls = [
            (n, False, c)
            for s in statements
            for e in ast.walk(s)
            if isinstance(e, ast.expr)
            for n, _, c in calls_in(e, False)
        ]
        repeated = {n for n, _, _ in calls}
        for statement in statements:
            for found in ast.walk(statement):
                if isinstance(found, ast.Return):
                    for path in paths:
                        finish(path.then(calls=calls, repeated=repeated), found.lineno, found.value)
        return [path.then(calls=calls, repeated=repeated) for path in paths]

    def one(statement, paths):
        if isinstance(statement, ast.Return):
            for path in paths:
                finish(path, statement.lineno, statement.value)
            return []
        if isinstance(statement, ast.Raise):
            return []
        if isinstance(statement, ast.If):
            ways = test_paths(statement.test, file, text)
            after = []
            for truth, atoms, calls in ways:
                branch = [path.then(atoms, calls) for path in paths if path.allows(atoms)]
                after += block(statement.body if truth else statement.orelse, branch)
                if len(after) > MAX_PATHS:
                    raise TooMany
            return after
        if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr)):
            value = statement.value
            calls = calls_in(value)
            names = {}
            targets = getattr(statement, "targets", None) or [getattr(statement, "target", None)]
            chain = isinstance(value, ast.BoolOp) or isinstance(getattr(value, "op", None), ast.Not)
            single = (
                isinstance(statement, ast.Assign) and len(targets) == 1 and isinstance(targets[0], ast.Name)
            )
            if single and isinstance(value, ast.IfExp):
                chosen = []
                for truth, atoms, more in test_paths(value.test, file, text):
                    branch = value.body if truth else value.orelse
                    for path in paths:
                        if path.allows(atoms):
                            alias = {targets[0].id: branch.id} if isinstance(branch, ast.Name) else {}
                            call = {targets[0].id: branch} if isinstance(branch, ast.Call) else {}
                            after = path.then(atoms, more + calls_in(branch), assigned=call, aliases=alias)
                            chosen.append(after)
                return chosen
            if single and chain:
                ways = test_paths(value, file, text)
                return [
                    path.then(atoms, more, known={targets[0].id: truth})
                    for truth, atoms, more in ways
                    for path in paths
                ]
            if isinstance(value, ast.Call) and calls:
                names = {t.id: value for t in targets if isinstance(t, ast.Name)}
            return [path.then(calls=calls, assigned=names) for path in paths]
        if isinstance(statement, (ast.With, ast.AsyncWith)):
            calls = [c for item in statement.items for c in calls_in(item.context_expr)]
            return block(statement.body, [path.then(calls=calls) for path in paths])
        if isinstance(statement, (ast.For, ast.AsyncFor)):
            return maybe(statement.body, [path.then(calls=calls_in(statement.iter)) for path in paths])
        if isinstance(statement, ast.While):
            return maybe(statement.body, [path.then(calls=calls_in(statement.test)) for path in paths])
        if isinstance(statement, ast.Try):
            after = block(statement.body, paths)
            for handler in statement.handlers:
                after += maybe(handler.body, paths)
            return block(statement.finalbody, block(statement.orelse, after))
        return paths

    for path in block(function.body, [Path_(repeated=comprehended(function))]):
        finish(path, function.body[-1].end_lineno, None)
    return done


def in_order(items, slots, fits):
    """Whether each item fits a slot, in order, each slot used once."""
    rest = iter(slots)
    return all(any(fits(item, slot) for slot in rest) for item in items)


def names_of(call, original, aliases):
    """The names a profiler may give a call: its own; for a method of an AKLR op, the op's; for the original an
    around route calls, the target's."""
    name, _, node = call
    func = getattr(node, "func", None) if isinstance(node, ast.Call) else None
    if original and isinstance(func, ast.Name) and func.id == original[0]:
        return {original[1]}
    base = getattr(func, "value", None)
    if isinstance(base, ast.Name):
        return {name, aliases.get(base.id, base.id)}
    return {aliases.get(name, name) if isinstance(func, ast.Name) else name}


class Matcher:
    def __init__(self, source, requirable, imported, modules_of):
        # names the profiler is sure to record when they are called; {(file, name): (file, FunctionDef)} of helpers
        self.source, self.requirable, self.imported = source, requirable, imported
        self.modules_of = modules_of  # {(file, name): the AKLR module file the name stands for}
        self.cache, self.guards = {}, {}

    def helper(self, file, name):
        """The AKLR function that ``name`` means in ``file``."""
        if (file, name) in self.imported:
            return self.imported[file, name]
        found = self.source.file(file)
        node = found[2].get(name) if found else None
        return (file, node) if node is not None else None

    def called(self, file, call):
        """-> (name, (file, FunctionDef)) of the AKLR function a call node means, or None."""
        func = call.func if isinstance(call, ast.Call) else None
        if isinstance(func, ast.Name):
            found = self.helper(file, func.id)
            return (found[1].name, found) if found else None
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            if module := self.modules_of.get((file, func.value.id)):
                found = self.helper(module, func.attr)
                return (func.attr, found) if found else None
        return None

    def guard(self, file, line):
        """The guard of the return at ``line`` of a file, from the functions matched so far."""
        for (matched, _), guards in self.guards.items():
            if matched == file and line in guards:
                return guards[line]
        return None

    def paths(self, file, function):
        key = file, function.lineno
        if key not in self.cache:
            self.cache[key] = paths_of(function, file, self.source.file(file)[0])
            self.guards[key] = guards_of(function)
        return self.cache[key]

    def fitting(self, event, file, function, outcome=None, depth=0, original=None, wrapped=None):
        """The paths of ``function`` that what ``event`` did fits, each with the atoms of the helpers it used.
        ``original``: (the parameter an around route calls the original by, the target's name, was it seen)."""
        named = wrapped or (lambda child: child.function)
        python = [
            named(c)
            for c in event.children
            if not c.builtin and c.file and not c.function.startswith(("<", "__"))
        ]
        every = [named(c) for c in event.children]
        paths = self.paths(file, function)
        written = set()
        for path in paths:
            for call in path.calls:
                written |= names_of(call, original, path.aliases)
        builtins = [c.function for c in event.children if c.builtin and c.function in written]
        fits = []
        for path in paths:
            if outcome == "handed_back" and path.exit_kind in ("value", "constant"):
                continue
            if outcome == "served" and path.exit_kind == "reason":
                continue
            if original:
                calls_it = any(
                    getattr(getattr(c, "func", None), "id", None) == original[0] for _, _, c in path.calls
                )
                if calls_it != original[2]:
                    continue
            if not in_order(
                [n for n in python if n not in path.repeated],
                path.calls,
                lambda n, call, aliases=path.aliases: n in names_of(call, original, aliases),
            ):
                continue
            if not in_order(
                [n for n in builtins if n not in path.repeated],
                path.calls,
                lambda n, call, aliases=path.aliases: n in names_of(call, original, aliases),
            ):
                continue
            needed = [c for c in path.calls if c[1] and names_of(c, original, path.aliases) & self.requirable]
            if not in_order(
                needed, every, lambda call, n, aliases=path.aliases: n in names_of(call, original, aliases)
            ):
                continue
            fits.extend(self.with_helpers(event, file, path, depth, outcome))
            if len(fits) > MAX_PATHS:
                raise TooMany
        return fits

    def with_helpers(self, event, file, path, depth, outcome):
        """``path`` as it is, or narrowed by what the AKLR functions it called did."""
        used, taken = {}, set()
        for _, _, call in path.calls:
            meant = self.called(file, call)
            if not meant or depth > 3:
                continue
            name, found = meant
            frame = next(
                (
                    c
                    for c in event.children
                    if c.id not in taken and c.function == name and c.file == found[0]
                ),
                None,
            )
            if frame is None:
                continue
            taken.add(frame.id)
            inner = self.fitting(frame, *found, depth=depth + 1)
            if inner:
                used[id(call)] = inner
        results = [([], path)]
        for atom in path.atoms:
            call, wants = helper_use(atom.node, path.assigned, used)
            if call is None:
                for chosen, _ in results:
                    chosen.append(atom)
                continue
            atom.via_helper = any(inner for inner, _ in used[id(call)])
            after = []
            for chosen, kept in results:
                for inner_atoms, inner_path in used[id(call)]:
                    given = wants(inner_path)
                    if given is None or given == atom.value:
                        after.append((chosen + inner_atoms + [atom], kept))
            results = after
            if len(results) > MAX_PATHS:
                raise TooMany
        if path.exit_kind == "call" and id(path.exit_node) in used:
            deeper = []
            for chosen, kept in results:
                for inner_atoms, inner in used[id(path.exit_node)]:
                    if outcome == "handed_back" and inner.exit_kind in ("value", "constant"):
                        continue
                    if outcome == "served" and inner.exit_kind == "reason":
                        continue
                    deeper.append((chosen + inner_atoms, inner))
            results = deeper
        return results


def truth_of(path):
    """The truth of what a path returns, or None when its source does not fix it."""
    if path.exit_kind == "constant":
        return bool(path.exit_value)
    if path.exit_kind == "reason":
        return True
    return None


def none_of(path):
    """Whether a path returns None, or None when its source does not fix it."""
    if path.exit_kind == "constant":
        return path.exit_value is None
    if path.exit_kind == "reason":
        return False
    return None


def helper_use(node, assigned, used):
    """When a condition's operand is decided by what a helper returned: (the call, path -> the operand's value)."""

    def call_of(part):
        if id(part) in used:
            return part
        if isinstance(part, ast.NamedExpr):
            return call_of(part.value)
        if isinstance(part, ast.Name) and id(assigned.get(part.id)) in used:
            return assigned[part.id]
        return None

    if call := call_of(node):
        return call, truth_of
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Is, ast.IsNot)):
        right = node.comparators[0]
        if isinstance(right, ast.Constant) and right.value is None and (call := call_of(node.left)):
            negate = isinstance(node.ops[0], ast.IsNot)
            return call, lambda path: None if none_of(path) is None else none_of(path) != negate
    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "isinstance" and len(node.args) == 2:
        if getattr(node.args[1], "id", "") == "FallbackReason" and (call := call_of(node.args[0])):
            return call, lambda path: True if path.exit_kind == "reason" else None
    return None, None


def lifecycle_hooks(tree):
    """The hooks AKLR's vLLM plugin registers on the worker's own methods, read from its source. They start and watch
    AKLR; none of them hands a call to another kernel, so none is a route."""
    found = []
    path = Path(tree) / "aklr" / "plugins" / "vllm" / "__init__.py"

    def kind_of(node):
        if isinstance(node, ast.Attribute) and getattr(node.value, "attr", "") == "HookType":
            return node.attr.lower()

    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Tuple) and len(node.elts) == 5 and (kind := kind_of(node.elts[3])):
            method = node.elts[1]
            if isinstance(method, ast.Constant):
                found.append(
                    {
                        "target": f"vllm.v1.worker.gpu_worker.Worker.{method.value}",
                        "type": kind,
                        "line": node.lineno,
                    }
                )
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "HookSpec":
            given = {k.arg: k.value for k in node.keywords}
            if isinstance(given.get("target"), ast.Constant) and (kind := kind_of(given.get("hook_type"))):
                found.append({"target": given["target"].value, "type": kind, "line": node.lineno})
    return sorted(found, key=lambda h: h["line"])


def vllm_route_matches(installed, versions):
    """AKLR's rule (aklr/plugins/vllm/hook.py, vllm_version): a release is named without its local label
    (0.35.0+rocm101 is 0.35.0); a build of no release (0.0.0+...) by its whole version."""
    from packaging.version import Version

    release = Version(installed)
    return (release.public if any(release.release) else str(release)) in versions


def declared_routes(tree, aiter_plugin, framework="sglang"):
    """The routes the sampled tree declares with these switches, from its own registry."""
    sys.path.insert(0, str(tree))
    from aklr.core.contract.locate import op_packages

    modules = [f"{p}.api" for p in op_packages() if p.startswith(f"aklr.plugins.{framework}.")]
    if framework == "vllm":
        from aklr.plugins.vllm import hook

        modules = ["aklr.plugins.vllm.layers", "aklr.plugins.vllm.models", *modules]
    else:
        from aklr.plugins.sglang import hook

        capture = ("aiter_capture",) if aiter_plugin == "capture" else ()
        for extra in ("aiter_gemm", *capture, "speculative.dsa_replay_width"):
            modules.append(f"aklr.plugins.sglang.{extra}")
    for module in modules:
        importlib.import_module(module)
    routes = []
    for declared in hook.routes():
        code = declared.route.__code__
        # vLLM's registry installs every route around its callee: the route runs, and a fallback answer sends the
        # hook on to the original, so it reads like an SGLang route that is not itself "around"
        own = (
            {
                "target": declared.callee,
                "around": False,
                "caller": declared.caller,
                "group": declared.group,
                "type": "around",
            }
            if framework == "vllm"
            else {"target": declared.target, "around": declared.around}
        )
        routes.append(
            own
            | {
                "versions": list(declared.versions),
                "file": str(Path(code.co_filename).resolve().relative_to(Path(tree).resolve())),
                "line": code.co_firstlineno,
                "function": declared.route.__name__,
                "module": declared.route.__module__,
            }
        )
    # names a route module imports from another AKLR module, so that a helper is followed where it is
    imported, modules_of, ops = {}, {}, set()
    for name, module in list(sys.modules.items()):
        if not name.startswith("aklr.plugins.") or not getattr(module, "__file__", None):
            continue
        here = str(Path(module.__file__).resolve().relative_to(Path(tree).resolve()))
        for symbol, value in vars(module).items():
            if (
                type(value) is type(sys)
                and value.__name__.startswith("aklr.")
                and getattr(value, "__file__", None)
            ):
                modules_of[here, symbol] = str(
                    Path(value.__file__).resolve().relative_to(Path(tree).resolve())
                )
            if callable(value) and not isinstance(value, type) and hasattr(value, "fallback_reason"):
                ops.add(symbol)
            code = getattr(value, "__code__", None)
            if (
                code
                and getattr(value, "__module__", name) != name
                and str(code.co_filename).startswith(str(tree))
            ):
                there = str(Path(code.co_filename).resolve().relative_to(Path(tree).resolve()))
                imported[here, symbol] = (there, code.co_firstlineno, value.__name__)
    return routes, (imported, modules_of, ops), hook


class Analysis:
    def __init__(
        self, traces, source, routes, imported, installed_version, matches, kernels=None, framework="sglang"
    ):
        self.framework, self.hook = framework, HOOKS[framework]
        self.traces, self.source = traces, source
        self.kernels = kernels or {}
        self.routes = {(r["file"], r["line"]): r for r in routes}
        imported, modules_of, ops = imported
        requirable = set(RECORDED) | set(ops)
        for trace in traces:
            for event in trace.events.values():
                ours = event.file and event.file.startswith(("aklr/", f"{framework}/"))
                if event.builtin or event.generated or ours:
                    requirable.add(event.function)
        # constructing a type is not recorded, though a method of the same name is
        requirable -= set(
            "int float bool str tuple list dict set frozenset range slice type enumerate zip super".split()
        )
        helpers = {}
        for key, (file, line, name) in imported.items():
            if node := source.function(file, line, name):
                helpers[key] = (file, node)
        self.matcher = Matcher(source, requirable, helpers, modules_of)
        self.targets = {}
        for route in routes:
            route["installed"] = matches(installed_version, tuple(route["versions"]))
            route["installed_why"] = (
                f"{framework} {installed_version} {'is' if route['installed'] else 'is not'} in {route['versions']}"
            )
            found = source.resolve_target(route["target"])
            route["target_at"] = {"file": found[0], "line": found[1].lineno} if found else None
            if found:
                self.targets.setdefault((found[0], found[1].name), []).append((found[1], route))
        held = {r["group"] for r in routes if r.get("group") and not r["installed"]}
        for route in routes:
            if route.get("group") in held and route["installed"]:
                route["installed"] = False
                route["installed_why"] = (
                    f"group {route['group']}: another of its routes is untested on {installed_version}"
                )
        self.decisions = {}
        self.ran = collections.Counter((r["file"], r["line"]) for _, _, r in self.invocations())

    def route_of(self, event):
        return self.routes.get((event.file, event.line)) if not event.builtin else None

    def wrapped(self, event):
        """The name of the function a frame stands for: SGLang's hook wrapper stands for the function a route of
        which runs under it."""
        if event.file not in WRAPPERS:
            return event.function
        level = [event]
        for _ in range(3):
            level = [child for parent in level for child in parent.children]
            for child in level:
                if route := self.route_of(child):
                    return route["target"].rpartition(".")[2]
        return event.function

    def is_target(self, event, route):
        at = route["target_at"]
        name = route["target"].rpartition(".")[2]
        return event.function == name and (at is None or event.file == at["file"] or event.builtin)

    def decide(self, trace, frame, route):
        """One invocation of a route: served or handed back, and the values its path fixes."""
        key = trace.path.name, frame.id
        if key in self.decisions:
            return self.decisions[key]
        hook_frame = trace.events.get(frame.parent)
        if route["around"]:
            called = any(self.is_target(e, route) for e in descendants(frame))
            outcome = None
            orig = "called" if called else "not_seen"
        else:
            later = [c for c in (hook_frame.children if hook_frame else []) if c.ts >= frame.end]
            # the original may be wrapped, for instance by torch.no_grad
            handed = any(self.is_target(e, route) for c in later for e in (c, *descendants(c)))
            outcome = "handed_back" if handed else "served"
            orig = None
        decision = {
            "outcome": outcome or "around",
            "original": orig,
            "conditions": {},
            "exits": [],
            "note": None,
        }
        decision["decided_by"], decision["inside_helper"] = [], []
        function = self.source.function(route["file"], route["line"], route["function"])
        if function is None:
            decision["note"] = "the route's definition is not at the line the trace and the registry give"
        else:
            original = None
            if route["around"] and function.args.args:
                name = route["target"].rpartition(".")[2]
                # a target outside the sampled SGLang may be built in, and then is not sure to be recorded
                if route["target_at"] or called:
                    original = (function.args.args[0].arg, name, called)
            try:
                fits = self.matcher.fitting(
                    frame, route["file"], function, outcome, original=original, wrapped=self.wrapped
                )
            except TooMany:
                fits, decision["note"] = [], "too many paths through the route to match"
            if not fits and not decision["note"]:
                seen = [c.function for c in frame.children if not c.builtin and c.file]
                decision["note"] = f"no path of the source fits what the route called: {seen[:12]}"
            values = collections.defaultdict(set)
            count = collections.Counter()
            atoms_by_key = {}
            order = {}
            for atoms, path in fits:
                here = {}
                for atom in atoms:
                    here[atom.key] = atom.value
                    atoms_by_key[atom.key] = atom
                    order.setdefault(atom.key, len(order))
                for atom_key, value in here.items():
                    values[atom_key].add(value)
                    count[atom_key] += 1
            for atom_key in sorted(order, key=order.get):
                agreed = count[atom_key] == len(fits) and len(values[atom_key]) == 1
                decision["conditions"][atom_key] = next(iter(values[atom_key])) if agreed else None
            lasts = [
                decider(atoms, self.matcher.guard(path.exit_file, path.exit_line)) for atoms, path in fits
            ]
            decision["decided_by"] = sorted({(a.key, a.value) for a, _ in lasts if a is not None})
            decision["inside_helper"] = sorted({(a.key, a.value) for _, a in lasts if a is not None})
            exits = {(path.exit_file, path.exit_line): (path.exit_kind, path.exit_value) for _, path in fits}
            decision["exits"] = sorted(exits.items())
        self.decisions[key] = decision
        return decision

    def invocations(self):
        """Every time a route ran in any of the traces."""
        for trace in self.traces:
            for event in trace.events.values():
                if route := self.route_of(event):
                    yield trace, event, route

    def exit_entry(self, file, line, kind, value):
        text = self.source.file(file)[0].splitlines()
        return {"file": file, "line": line, "source": text[line - 1].strip(), "kind": kind}

    def condition_entry(self, atom_key, values):
        file, line, _, expr = atom_key
        known = {v for v in values if v is not None}
        entry = {"file": file, "line": line, "expr": expr}
        if len(known) == 1 and None not in values:
            return entry | {"value": str(known.pop()).lower(), "basis": "observed"}
        if len(known) > 1:
            return entry | {
                "value": "unknown",
                "basis": "none",
                "missing": "true in some calls and false in others",
            }
        missing = "not fixed by the functions the route called: the trace records no arguments or attributes"
        if known:
            missing = f"{str(known.pop()).lower()} in some calls, not fixed in others"
        return entry | {"value": "unknown", "basis": "none", "missing": missing}

    def decided_entry(self, decided):
        """The operand the way out depended on; several when the trace does not tell them apart."""
        return [
            {"file": key[0], "line": key[1], "expr": key[3], "value": str(value).lower()}
            for key, value in decided
        ]

    def route_entries(self):
        groups = collections.defaultdict(list)
        for trace, frame, route in self.invocations():
            groups[route["file"], route["line"]].append((trace, frame, self.decide(trace, frame, route)))
        entries = []
        for key, calls in sorted(groups.items()):
            route = self.routes[key]
            by_outcome = collections.defaultdict(list)
            for call in calls:
                by_outcome[call[2]["outcome"]].append(call)
            outcomes = []
            for outcome, members in sorted(by_outcome.items()):
                values = collections.defaultdict(list)
                exits, notes = collections.Counter(), collections.Counter()
                for _, _, decision in members:
                    for atom_key, value in decision["conditions"].items():
                        values[atom_key].append(value)
                    exits[tuple(decision["exits"])] += 1
                    if decision["note"]:
                        notes[decision["note"]] += 1
                conditions = []
                for atom_key, seen in values.items():
                    entry = self.condition_entry(atom_key, set(seen))
                    entry["calls"] = len(seen)
                    conditions.append(entry)
                ways = [
                    {"calls": n, "candidates": [self.exit_entry(*at, *kv) for at, kv in found]}
                    for found, n in exits.most_common()
                ]
                outcomes.append(
                    {
                        "outcome": outcome,
                        "calls": len(members),
                        "examples": [{"trace": t.path.name, "python_id": f.id} for t, f, _ in members[:3]],
                        "original_called": sorted({d["original"] for _, _, d in members if d["original"]}),
                        "conditions": conditions,
                        "decided_by": self.decided_entry(
                            sorted({d for _, _, m in members for d in m["decided_by"]})
                        ),
                        "inside_helper": self.decided_entry(
                            sorted({d for _, _, m in members for d in m["inside_helper"]})
                        ),
                        "exits": ways,
                        "notes": [{"calls": n, "note": note} for note, n in notes.most_common(3)],
                    }
                )
            entries.append(
                {
                    k: route[k]
                    for k in (
                        "target",
                        "file",
                        "line",
                        "function",
                        "versions",
                        "around",
                        "installed",
                        "installed_why",
                        "target_at",
                    )
                }
                | {"observed": outcomes}
            )
        return entries

    def kernels_run(self):
        """The kernel packages the traces' frames ran from."""
        return {e.kernel for t in self.traces for e in t.events.values() if e.kernel}

    def under(self, chain):
        """The routes a launch was made under, from its frames."""
        found = []
        for index, frame in enumerate(chain):
            if frame.file != self.hook or frame.function not in ("serve", "around"):
                continue
            for child in frame.children:
                if route := self.route_of(child):
                    found.append((index, child, route))
        return found

    def item_entry(self, item, by_name):
        routes, missed, unresolved, launched = {}, {}, [], collections.Counter()
        ran_from = {}
        kernel = item["kernels"][0]["name"]
        for stack in item.get("stacks", []):
            trace = by_name.get(Path(stack["trace"]).name)
            chain = trace.chain(stack["correlation"]) if trace else []
            if not chain:
                unresolved.append({"trace": stack["trace"], "correlation": stack["correlation"]})
                continue
            used = self.under(chain)
            for f in chain:
                if f.kernel:
                    ran_from[f.kernel] = self.kernels.get(f.kernel)
            targets_hooked = set()
            hooked = any(f.file == self.hook and f.function in ("serve", "around") for f in chain)
            if any(dispatcher_frame(f.file) for f in chain):
                launched["aklr_kernel"] += stack.get("launches", 0)
            elif (item.get("origin") or {}).get("kind") == "aklr_direct":
                # the pack's attribution: AKLR's own code launches AKLR's kernel here, with no contract
                launched["aklr_direct"] += stack.get("launches", 0)
            else:
                kind = "native_under_a_hook" if hooked else "native_no_route_on_stack"
                launched[kind] += stack.get("launches", 0)
            for index, frame, route in used:
                decision = self.decide(trace, frame, route)
                inside = frame in chain
                if not inside and not any(self.is_target(f, route) for f in chain[index + 1 :]):
                    continue  # a route that ran earlier under the same hook, not this launch's
                targets_hooked.add(route["target"])
                outcome = "in_route" if inside else "handed_back"
                entry = routes.setdefault(
                    (route["file"], route["line"], outcome),
                    {
                        "file": route["file"],
                        "line": route["line"],
                        "function": route["function"],
                        "target": route["target"],
                        "outcome": outcome,
                        "stacks": 0,
                        "launches": 0,
                        "correlations": [],
                        "exits": [],
                        "conditions": [],
                    },
                )
                entry["stacks"] += 1
                entry["launches"] += stack.get("launches", 0)
                entry["correlations"].append({"trace": trace.path.name, "correlation": stack["correlation"]})
                entry["exits"] = [self.exit_entry(*at, *kv) for at, kv in decision["exits"]]
                entry["conditions"] = [
                    self.condition_entry(k, {v}) for k, v in decision["conditions"].items()
                ]
                entry["decided_by"] = self.decided_entry(decision["decided_by"])
                entry["inside_helper"] = self.decided_entry(decision["inside_helper"])
                if inside:
                    below = chain[chain.index(frame) + 1 :]
                    if any(self.is_target(f, route) for f in below):
                        entry["launched_by"] = "original_called_by_the_route"
                    elif any(dispatcher_frame(f.file) for f in below):
                        entry["launched_by"] = "inside_aklr_runtime"
                    else:
                        entry["launched_by"] = "framework_call_inside_the_route"
                if decision["note"]:
                    entry["note"] = decision["note"]
            for frame in chain:
                for node, route in self.targets.get((frame.file, frame.function), []):
                    # a frame that was running when the trace began is recorded at the line it was on
                    first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                    if frame.builtin or not first <= frame.line <= node.end_lineno:
                        continue
                    if route["target"] in targets_hooked:
                        continue
                    ran = self.ran[route["file"], route["line"]]
                    why = (
                        route["installed_why"]
                        if not route["installed"]
                        else f"installed by version; no hook frame above this frame; the route ran {ran} times elsewhere "
                        "in these traces"
                    )
                    missed[route["target"], route["line"]] = {
                        "frame": {"file": frame.file, "line": frame.line, "function": frame.function},
                        "route": {"file": route["file"], "line": route["line"], "target": route["target"]},
                        "installed": route["installed"],
                        "why": why,
                    }
        return {
            "id": item["id"],
            "kernel": kernel,
            "launch": [{"by": kind, "launches": n} for kind, n in launched.most_common()],
            "kernel_origin": (item.get("origin") or {}).get("kind"),
            # the file of the tree each cached kernel on these stacks was built from; null: not in the tree
            "kernel_sources": ran_from,
            "routes": list(routes.values()),
            "hooked_not_run": list(missed.values()),
            "no_route_on_stack": not routes,
            "unresolved_stacks": unresolved,
        }


def descendants(event):
    stack = list(event.children)
    while stack:
        one = stack.pop()
        yield one
        stack.extend(one.children)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tree", required=True)
    parser.add_argument("--framework", choices=sorted(HOOKS), default="sglang")
    parser.add_argument(
        "--sglang",
        "--framework-root",
        dest="sglang",
        required=True,
        help="the directory that holds the sampled framework package",
    )
    parser.add_argument(
        "--sglang-version",
        "--framework-version",
        dest="sglang_version",
        help="the release the sampled server ran; 1.0.0 for SGLang when not given",
    )
    parser.add_argument("--aiter-plugin", default="1", help="AKLR_AITER_PLUGIN of the sampled server")
    parser.add_argument("--aiter", help="the directory that holds the sampled aiter package")
    parser.add_argument("--items", help="evidence/decode/items of the evidence package")
    parser.add_argument("--out", required=True)
    parser.add_argument("traces", nargs="+")
    args = parser.parse_args()
    tree = Path(args.tree).resolve()
    framework = args.framework
    if args.sglang_version is None:
        if framework == "vllm":
            parser.error(
                "--framework-version: which vLLM release the server ran decides which routes were installed"
            )
        args.sglang_version = "1.0.0"
    routes, imported, hook = declared_routes(tree, args.aiter_plugin, framework)
    traces = [Trace(path) for path in args.traces]
    from aklr.core.contract.semantics._workloads import sorted_key_json

    analysis = Analysis(
        traces,
        Source(tree, args.sglang, framework),
        routes,
        imported,
        args.sglang_version,
        hook.sglang_version_matches if framework == "sglang" else vllm_route_matches,
        tree_kernels(tree, sorted_key_json),
        framework,
    )
    commit = subprocess.run(
        ["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    result = {
        "schema": "route_decisions/v1",
        "inputs": {
            "tree": {"path": str(tree), "commit": commit},
            f"{framework}_root": args.sglang,
            f"{framework}_version": args.sglang_version,
            "traces": [{"path": str(t.path), "sha256": t.sha256} for t in traces],
            "declared_routes": len(routes),
            # hooked_not_run cannot match these: their targets are not in the sampled framework source
            f"targets_not_in_the_{framework}_source": sorted(
                r["target"] for r in routes if not r["target_at"]
            ),
            "not_declared_with_these_switches": []
            if args.aiter_plugin == "capture" or framework == "vllm"
            else [
                {
                    "module": "aklr/plugins/sglang/aiter_capture.py",
                    "why": "the plugin imports it only when AKLR_AITER_PLUGIN=capture",
                }
            ],
            "env_facts": [
                {
                    "name": "AKLR_AITER_PLUGIN",
                    "value": args.aiter_plugin,
                    "source": "--aiter-plugin: the sampled recipe",
                },
                {
                    "name": framework,
                    "value": args.sglang_version,
                    "source": "--sglang-version: the sampled image"
                    if framework == "sglang"
                    else "--framework-version: what the sampled server ran",
                },
            ],
        },
        "how": "outcome: handed_back = the original ran after the route under the same hook frame. A condition has a value "
        "only when every path of the route's source that fits the calls it made agrees. Arguments are not in a trace. "
        "A launch goes through a contract when its stack goes through aklr/core/runtime (aklr_kernel). One that does not is "
        "aklr_direct where the pack found AKLR's own code launching a kernel AKLR's tree defines (no contract), else "
        "native, under a hook too (the route declined or handed back). A route is on a call only when its frame is on "
        "that stack.",
        "routes": analysis.route_entries(),
        "items": [],
    }
    if framework == "vllm":  # the whole takeover surface, run in these traces or not, and what else is hooked
        result["declared"] = [
            {
                k: r[k]
                for k in (
                    "target",
                    "caller",
                    "group",
                    "type",
                    "installed",
                    "installed_why",
                    "file",
                    "line",
                    "function",
                    "target_at",
                )
            }
            for r in routes
        ]
        result["lifecycle_hooks"] = {"takeover": False, "hooks": lifecycle_hooks(tree)}
    if args.items:
        by_name = {t.path.name: t for t in traces}
        for path in sorted(Path(args.items).glob("h*.json")):
            result["items"].append(analysis.item_entry(json.loads(path.read_text()), by_name))
    ran = analysis.kernels_run()
    missing = sorted(ran - set(analysis.kernels))
    result["inputs"]["kernels_run_from_the_cache"] = len(ran)
    result["inputs"]["kernels_run_but_not_in_the_tree"] = missing
    if missing:
        print(
            f"WARNING: {len(missing)} of {len(ran)} kernels that ran are not in the tree: it may not be the sampled one"
        )
    if args.aiter:
        interface = any((Path(args.aiter) / "aiter" / name).exists() for name in ("plugin.py", "plugin"))
        result["inputs"]["env_facts"].append(
            {
                "name": "aiter_plugin_interface",
                "value": "present" if interface else "absent",
                "source": f"{args.aiter}/aiter/plugin"
                + (
                    "" if interface else ": not there, so no AITER provider of AKLR's is asked about any call"
                ),
            }
        )
    with open(args.out, "x") as f:  # what is there is not written over
        f.write(json.dumps(result, indent=1, ensure_ascii=False))
    print(f"{len(result['routes'])} routes ran, {len(result['items'])} items")


if __name__ == "__main__":
    main()
