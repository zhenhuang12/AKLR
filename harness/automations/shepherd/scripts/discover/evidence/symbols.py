"""Kernel symbols a schema's kernel shows up with in a trace, read from the schema's own sources without running them.

``kernel_symbols(schema, rows=None)`` returns the symbols one call of the kernel is certain to launch, ``[]`` when that
cannot be told (never a guess). ``explain`` also returns what it could not settle and why.

The host code of the schema is walked with what the schema fixes (constant axes, attributes, operand shapes and dtypes,
module constants) and, when given, ``rows`` for the row axis; everything else is unknown. A launch behind a condition
that cannot be decided is not certain. First-call caches are taken as empty, environment variables as unset.

Naming rules:
  FlyDSL  ``@flyc.kernel(name=...)`` gives the name; otherwise ``<function>_<n>``, n counting the kernels one
          ``flyc.jit`` launcher builds, from 0.
  Triton  the launched ``@triton.jit`` / ``@gluon.jit`` function's name.
  HIP, HSACO  not inferred: the trace shows a demangled signature or a code object's own symbol.
"""

import ast
import math
import re

ROWS_AXES = ("n_tokens", "num_tokens", "n_rows", "m", "tokens", "batch", "n")
MAX_DEPTH = 40
MAX_STEPS = 200_000


class _Unknown:
    def __repr__(self):
        return "?"


UNK = _Unknown()


class _Positive(_Unknown):
    """Not known, but greater than zero: enough to say a test on it is true and a range stepping by it runs."""


POS = _Positive()


class Pattern(str):
    """A name with parts that are not known, each written ``*``."""


class Func:
    def __init__(self, node, env):
        self.node, self.env = node, env


class Jit(Func):
    pass


class Kernel(Func):
    def __init__(self, node, env, name):
        super().__init__(node, env)
        self.name, self.rename = name, None


class TritonKernel(Func):
    pass


class Launchable:
    def __init__(self, name, sure):
        self.name, self.sure = name, sure


class Tensor:
    def __init__(self, shape, dtype):
        self.shape, self.dtype = tuple(shape), dtype


class Module:
    def __init__(self, env):
        self.env = env


class External:
    def __init__(self, path):
        self.path = path


class Choice:
    """A value that is one of several, depending on something unknown."""

    def __init__(self, values):
        flat = []
        for v in values:
            flat += v.values if isinstance(v, Choice) else [v]
        self.values = flat


class Env:
    def __init__(self, parent=None, module=None):
        self.vars, self.parent = {}, parent
        self.module = module or (parent.module if parent else None)

    def get(self, name):
        env = self
        while env:
            if name in env.vars:
                return env.vars[name]
            env = env.parent
        return UNK

    def has(self, name):
        env = self
        while env:
            if name in env.vars:
                return True
            env = env.parent
        return False


class Frame:
    """One function body being walked."""

    def __init__(self, sure, jit):
        self.sure, self.jit, self.returns, self.done = sure, jit, [], False


class JitTrace:
    """The kernels one flyc.jit launcher builds: they are numbered in the order built."""

    def __init__(self):
        self.count, self.names, self.numbering_known = 0, set(), True


def known(value):
    if isinstance(value, (tuple, list)):
        return all(known(v) for v in value)
    return not isinstance(value, (_Unknown, Pattern, Choice))


def same(a, b):
    if a is b:
        return True
    plain = (int, float, str, bool, type(None), tuple)
    return isinstance(a, plain) and isinstance(b, plain) and type(a) is type(b) and a == b


BUILTINS = {
    "len": len,
    "min": min,
    "max": max,
    "int": int,
    "bool": bool,
    "float": float,
    "str": str,
    "abs": abs,
    "sum": sum,
    "range": range,
    "tuple": tuple,
    "list": list,
    "round": round,
    "any": any,
    "all": all,
    "divmod": divmod,
    "pow": pow,
    "sorted": sorted,
    "set": set,
}
PURE = {
    "math.ceil": math.ceil,
    "math.floor": math.floor,
    "math.gcd": math.gcd,
    "math.log2": math.log2,
    "triton.cdiv": lambda a, b: (a + b - 1) // b,
    "triton.next_power_of_2": lambda n: 1 << max(int(n) - 1, 0).bit_length(),
}
BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a**b if abs(b) < 64 else UNK,
    ast.LShift: lambda a, b: a << b if b < 64 else UNK,
    ast.RShift: lambda a, b: a >> b,
    ast.BitOr: lambda a, b: a | b,
    ast.BitAnd: lambda a, b: a & b,
    ast.BitXor: lambda a, b: a ^ b,
}
CMPOPS = {
    ast.Eq: lambda a, b: a == b,
    ast.NotEq: lambda a, b: a != b,
    ast.Lt: lambda a, b: a < b,
    ast.LtE: lambda a, b: a <= b,
    ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b,
    ast.Is: lambda a, b: a is b,
    ast.IsNot: lambda a, b: a is not b,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


class Walker:
    def __init__(self, sources):
        self.sources = {s["path"]: s["content"] for s in sources}
        self.modules = {}
        self.launches = []  # (name, sure)
        self.notes = []
        self.depth = self.steps = 0

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    # modules

    def module(self, path):
        if path not in self.modules:
            env = Env()
            env.module = path
            env.vars["__name__"] = path.removesuffix(".py").replace("/", ".")
            self.modules[path] = env
            tree = ast.parse(self.sources[path])
            self.block(tree.body, env, Frame(True, None))
        return self.modules[path]

    def local_module(self, name, level, here):
        """The source file an import names, or None."""
        base = here.rsplit("/", 1)[0] + "/" if "/" in here else ""
        for _ in range(max(level - 1, 0)):
            base = base.rstrip("/").rsplit("/", 1)[0] + "/" if "/" in base.rstrip("/") else ""
        dotted = name.replace(".", "/")
        for path in (f"{base}{dotted}.py", f"{base}{dotted}/__init__.py"):
            if dotted and path in self.sources:
                return path
        return None

    # statements

    def block(self, statements, env, frame):
        for statement in statements:
            if frame.done:
                return
            self.steps += 1
            if self.steps > MAX_STEPS:
                raise RecursionError("walk too long")
            self.statement(statement, env, frame)

    def statement(self, node, env, frame):
        kind = type(node)
        if kind in (ast.FunctionDef, ast.AsyncFunctionDef):
            env.vars[node.name] = self.define(node, env)
        elif kind is ast.ClassDef:
            env.vars[node.name] = UNK
        elif kind is ast.Import:
            for alias in node.names:
                local = self.local_module(alias.name, 0, env.module)
                bound = alias.asname or alias.name.split(".")[0]
                if local:
                    env.vars[bound] = Module(self.module(local))
                else:
                    env.vars[bound] = External(alias.name if alias.asname else alias.name.split(".")[0])
        elif kind is ast.ImportFrom:
            self.import_from(node, env)
        elif kind is ast.Assign:
            value = self.value(node.value, env, frame)
            for target in node.targets:
                self.assign(target, value, env, frame)
        elif kind is ast.AnnAssign:
            if node.value is not None:
                self.assign(node.target, self.value(node.value, env, frame), env, frame)
        elif kind is ast.AugAssign:
            left = self.value(node.target, env, frame)
            right = self.value(node.value, env, frame)
            self.assign(node.target, self.binop(node.op, left, right), env, frame)
        elif kind is ast.Expr:
            self.value(node.value, env, frame)
        elif kind is ast.Return:
            frame.returns.append(self.value(node.value, env, frame) if node.value else None)
            frame.done = True
        elif kind is ast.Raise:
            frame.done = True
        elif kind is ast.If:
            self.branch(self.truth(self.value(node.test, env, frame)), node.body, node.orelse, env, frame)
        elif kind is ast.For:
            self.loop(node, env, frame)
        elif kind is ast.While:
            if self.truth(self.value(node.test, env, frame)) is not False:
                self.branch(UNK, node.body, [], env, frame)
        elif kind is ast.Try:
            self.block(node.body, env, frame)
            self.block(node.orelse, env, frame)
            self.block(node.finalbody, env, frame)
        elif kind in (ast.With, ast.AsyncWith):
            for item in node.items:
                value = self.value(item.context_expr, env, frame)
                if item.optional_vars is not None:
                    self.assign(item.optional_vars, value, env, frame)
            self.block(node.body, env, frame)

    def import_from(self, node, env):
        name = node.module or ""
        local = self.local_module(name, node.level, env.module) if name else None
        for alias in node.names:
            bound = alias.asname or alias.name
            if local:
                env.vars[bound] = self.module(local).get(alias.name)
                continue
            full = f"{name}.{alias.name}" if name else alias.name
            sub = self.local_module(full, node.level, env.module)
            env.vars[bound] = Module(self.module(sub)) if sub else External(full)

    def define(self, node, env):
        for decorator in reversed(node.decorator_list):
            call = decorator if isinstance(decorator, ast.Call) else None
            path = self.dotted(call.func if call else decorator, env)
            if not path:
                continue
            root, leaf = path.split(".")[0], path.rsplit(".", 1)[-1]
            if root == "flydsl" and leaf == "kernel":
                name = None
                for keyword in call.keywords if call else ():
                    if keyword.arg == "name":
                        name = self.value(keyword.value, env, Frame(True, None))
                return Kernel(node, env, name)
            if root == "flydsl" and leaf == "jit":
                return Jit(node, env)
            if root == "triton" and leaf == "jit":
                return TritonKernel(node, env)
        return Func(node, env)

    def dotted(self, node, env):
        """The import path an expression like ``flyc.kernel`` names, or None."""
        if isinstance(node, ast.Name):
            value = env.get(node.id)
            return value.path if isinstance(value, External) else None
        if isinstance(node, ast.Attribute):
            base = self.dotted(node.value, env)
            return f"{base}.{node.attr}" if base else None
        return None

    def assign(self, target, value, env, frame):
        if isinstance(target, ast.Name):
            env.vars[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            items = list(value) if isinstance(value, (tuple, list)) else None
            if items is not None and len(items) == len(target.elts):
                for element, item in zip(target.elts, items):
                    self.assign(element, item, env, frame)
            else:
                for element in target.elts:
                    self.assign(
                        element.value if isinstance(element, ast.Starred) else element, UNK, env, frame
                    )
        elif isinstance(target, ast.Attribute):
            # kernel._func.__name__ = NAME renames a FlyDSL kernel
            if target.attr in ("__name__", "__qualname__") and isinstance(target.value, ast.Attribute):
                owner = self.value(target.value.value, env, frame)
                if isinstance(owner, Kernel):
                    owner.rename = value
        elif isinstance(target, ast.Subscript):
            owner = self.value(target.value, env, frame)
            key = self.value(target.slice, env, frame)
            if isinstance(owner, dict) and known(key):
                try:
                    owner[key] = value
                except TypeError:
                    pass

    def branch(self, test, body, orelse, env, frame):
        if test is True:
            return self.block(body, env, frame)
        if test is False:
            return self.block(orelse, env, frame)
        sure, outcomes = frame.sure, []
        before = dict(env.vars)
        kernels_before = frame.jit.count if frame.jit else 0
        early_after_launch = False
        for statements in (body, orelse):
            env.vars = dict(before)
            frame.sure, frame.done = False, False
            launched = len(self.launches)
            self.block(statements, env, frame)
            # a branch that leaves after launching makes the rest of the function one of two ways
            early_after_launch |= frame.done and len(self.launches) > launched
            outcomes.append((frame.done, env.vars))
        frame.sure = sure and not early_after_launch
        frame.done = all(done for done, _ in outcomes)
        if frame.jit and frame.jit.count != kernels_before:
            frame.jit.numbering_known = False
        live = [v for done, v in outcomes if not done] or [before]
        merged = dict(live[0])
        for other in live[1:]:
            for name in set(merged) | set(other):
                a, b = merged.get(name, UNK), other.get(name, UNK)
                if not same(a, b):
                    callables = [v for v in (a, b) if isinstance(v, (Func, Launchable, Choice))]
                    merged[name] = Choice(callables) if callables else UNK
        env.vars = merged

    def steps_forward(self, node, env, frame):
        """(items, start) of a loop's iterable: start is set for a range with known ends, the first below the second,
        and a step that is unknown but positive, which runs at least once whatever the step is."""
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "range"
            and not env.has("range")
            and len(node.args) == 3
            and not node.keywords
            and not any(isinstance(a, ast.Starred) for a in node.args)
        ):
            return self.value(node, env, frame), None
        start, stop, step = (self.value(a, env, frame) for a in node.args)
        if all(isinstance(v, int) for v in (start, stop, step)):
            return (range(start, stop, step) if step else UNK), None
        sure = step is POS and isinstance(start, int) and isinstance(stop, int) and start < stop
        return UNK, start if sure else None

    def loop(self, node, env, frame):
        items, start = self.steps_forward(node.iter, env, frame)
        if start is not None and frame.jit is None:
            self.assign(node.target, start, env, frame)
            self.block(node.body, env, frame)
            if not frame.done:
                self.assign(node.target, UNK, env, frame)
                self.branch(UNK, node.body, [], env, frame)
        elif isinstance(items, (range, tuple, list, dict)):
            if len(items) == 0:
                return self.block(node.orelse, env, frame)
            # the first iteration certainly runs; what only a later one launches is not certain
            self.assign(node.target, next(iter(items)), env, frame)
            self.block(node.body, env, frame)
            if len(items) > 1 and frame.jit is None and not frame.done:
                self.assign(node.target, UNK, env, frame)
                self.branch(UNK, node.body, [], env, frame)
        elif frame.jit is not None:
            self.assign(node.target, UNK, env, frame)
            self.block(node.body, env, frame)
        else:
            self.assign(node.target, UNK, env, frame)
            self.branch(UNK, node.body, [], env, frame)

    # expressions

    def truth(self, value):
        if value is POS:
            return True
        if isinstance(value, (bool, int, float, str, tuple, list, dict, type(None))) and not isinstance(
            value, Pattern
        ):
            return bool(value)
        if isinstance(value, (Func, Module)):
            return True
        return UNK

    def binop(self, op, a, b):
        if not (known(a) and known(b)) or type(op) not in BINOPS:
            return UNK
        try:
            return BINOPS[type(op)](a, b)
        except Exception:
            return UNK

    def value(self, node, env, frame):
        kind = type(node)
        if kind is ast.Constant:
            return node.value
        if kind is ast.Name:
            if env.has(node.id):
                return env.get(node.id)
            return External(f"builtins.{node.id}")
        if kind is ast.Attribute:
            return self.attribute(self.value(node.value, env, frame), node.attr)
        if kind is ast.Call:
            return self.call(node, env, frame)
        if kind is ast.BinOp:
            return self.binop(node.op, self.value(node.left, env, frame), self.value(node.right, env, frame))
        if kind is ast.UnaryOp:
            value = self.value(node.operand, env, frame)
            if isinstance(node.op, ast.Not):
                truth = self.truth(value)
                return UNK if truth is UNK else not truth
            if not known(value):
                return UNK
            try:
                return (
                    -value
                    if isinstance(node.op, ast.USub)
                    else ~value
                    if isinstance(node.op, ast.Invert)
                    else value
                )
            except Exception:
                return UNK
        if kind is ast.BoolOp:
            is_and, unknown, value = isinstance(node.op, ast.And), False, True
            for part in node.values:
                value = self.value(part, env, frame)
                truth = self.truth(value)
                if truth is UNK:
                    unknown = True
                elif truth is not is_and:
                    return value  # False decides an and, True an or, whatever the unknown parts are
            return UNK if unknown else value
        if kind is ast.Compare:
            left, result = self.value(node.left, env, frame), True
            for op, comparator in zip(node.ops, node.comparators):
                right = self.value(comparator, env, frame)
                identity = isinstance(op, (ast.Is, ast.IsNot))
                if identity and (left is None or right is None):
                    other = right if left is None else left
                    if other is UNK:
                        return UNK
                    hit = (other is None) == isinstance(op, ast.Is)
                elif known(left) and known(right):
                    try:
                        hit = CMPOPS[type(op)](left, right)
                    except Exception:
                        return UNK
                else:
                    return UNK
                result = result and hit
                left = right
            return bool(result)
        if kind is ast.IfExp:
            truth = self.truth(self.value(node.test, env, frame))
            if truth is not UNK:
                return self.value(node.body if truth else node.orelse, env, frame)
            a, b = self.value(node.body, env, frame), self.value(node.orelse, env, frame)
            if same(a, b):
                return a
            return Choice([a, b]) if isinstance(a, (Func, Choice)) or isinstance(b, (Func, Choice)) else UNK
        if kind in (ast.Tuple, ast.List):
            items = []
            for element in node.elts:
                if isinstance(element, ast.Starred):
                    inner = self.value(element.value, env, frame)
                    if not isinstance(inner, (tuple, list)):
                        return UNK
                    items += inner
                else:
                    items.append(self.value(element, env, frame))
            return tuple(items) if kind is ast.Tuple else items
        if kind is ast.Dict:
            out = {}
            for key, item in zip(node.keys, node.values):
                k = self.value(key, env, frame) if key is not None else UNK
                v = self.value(item, env, frame)
                if not known(k):
                    return UNK
                try:
                    out[k] = v
                except TypeError:
                    return UNK
            return out
        if kind is ast.Subscript:
            owner = self.value(node.value, env, frame)
            if isinstance(node.slice, ast.Slice):
                bounds = [
                    self.value(x, env, frame) if x else None
                    for x in (node.slice.lower, node.slice.upper, node.slice.step)
                ]
                if isinstance(owner, (tuple, list, str)) and all(known(b) for b in bounds):
                    return owner[slice(*bounds)]
                return UNK
            key = self.value(node.slice, env, frame)
            if isinstance(owner, TritonKernel):
                return Launchable(owner.node.name, frame.sure)
            if isinstance(owner, Choice) and all(isinstance(v, TritonKernel) for v in owner.values):
                return Choice([Launchable(v.node.name, False) for v in owner.values])
            if isinstance(owner, (tuple, list, dict, str)) and known(key):
                try:
                    return owner[key]
                except Exception:
                    return UNK
            return UNK
        if kind is ast.JoinedStr:
            parts, exact = [], True
            for piece in node.values:
                if isinstance(piece, ast.Constant):
                    parts.append(str(piece.value))
                    continue
                value = self.value(piece.value, env, frame)
                spec = self.value(piece.format_spec, env, frame) if piece.format_spec else ""
                if known(value) and known(spec) and isinstance(value, (int, float, str, bool, type(None))):
                    if piece.conversion == ord("r"):
                        value = repr(value)
                    parts.append(format(value, spec))
                else:
                    parts.append(str(value) if isinstance(value, Pattern) else "*")
                    exact = False
            text = "".join(parts)
            return text if exact else Pattern(text)
        if kind in (ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp):
            return self.comprehension(node, env, frame)
        if kind is ast.Lambda:
            return UNK
        if kind is ast.NamedExpr:
            value = self.value(node.value, env, frame)
            self.assign(node.target, value, env, frame)
            return value
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self.value(child, env, frame)
        return UNK

    def comprehension(self, node, env, frame):
        """A comprehension over iterables whose elements are all known; unknown otherwise."""
        out = []

        def over(index, scope):
            if index == len(node.generators):
                if isinstance(node, ast.DictComp):
                    out.append((self.value(node.key, scope, frame), self.value(node.value, scope, frame)))
                else:
                    out.append(self.value(node.elt, scope, frame))
                return True
            generator = node.generators[index]
            items = self.value(generator.iter, scope, frame)
            if not isinstance(items, (range, tuple, list, dict, set)) or len(items) > 4096:
                return False
            for item in items:
                inner = Env(scope)
                self.assign(generator.target, item, inner, frame)
                tests = [self.truth(self.value(test, inner, frame)) for test in generator.ifs]
                if UNK in tests:
                    return False
                if all(tests) and not over(index + 1, inner):
                    return False
            return True

        if not over(0, env):
            return UNK
        try:
            if isinstance(node, ast.DictComp):
                return dict(out) if known([k for k, _ in out]) else UNK
            return set(out) if isinstance(node, ast.SetComp) else out
        except TypeError:
            return UNK

    def attribute(self, owner, name):
        if isinstance(owner, Module):
            return owner.env.get(name)
        if isinstance(owner, External):
            if owner.path == "torch" and re.fullmatch(r"(float|bfloat|int|uint|half|bool)\w*", name):
                return {"half": "float16"}.get(name, name)
            return External(f"{owner.path}.{name}")
        if isinstance(owner, Tensor):
            if name == "shape":
                return owner.shape
            if name == "dtype":
                return owner.dtype
            if name == "ndim":
                return len(owner.shape)
            return ("tensor", owner, name)
        if isinstance(owner, dict) and name in ("get", "items", "keys", "values", "setdefault"):
            return ("dict", owner, name)
        if isinstance(owner, str) and name in ("format", "join", "replace", "lower", "upper", "split"):
            return ("str", owner, name)
        if isinstance(owner, list) and name in ("append", "extend"):
            return ("list", owner, name)
        if isinstance(owner, Jit):
            return owner  # exe._cf, exe.compiled ...: still this launcher
        if isinstance(owner, Launchable) and name == "launch":
            return ("launch", owner, name)
        if isinstance(owner, Choice) and name == "launch":
            return ("launch", owner, name)
        if name == "launch":
            return ("launch", None, name)
        return UNK

    def call(self, node, env, frame):
        func = self.value(node.func, env, frame)
        args, spread = [], False
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                inner = self.value(arg.value, env, frame)
                if isinstance(inner, (tuple, list)):
                    args += inner
                else:
                    spread = True
            else:
                args.append(self.value(arg, env, frame))
        kwargs = {}
        for keyword in node.keywords:
            value = self.value(keyword.value, env, frame)
            if keyword.arg:
                kwargs[keyword.arg] = value
            elif isinstance(value, dict):
                kwargs.update(value)
            else:
                spread = True
        return self.apply(func, args, kwargs, spread, frame)

    def apply(self, func, args, kwargs, spread, frame):
        if isinstance(func, Choice):
            sure, frame.sure = frame.sure, False
            results = [self.apply(v, args, kwargs, spread, frame) for v in func.values]
            frame.sure = sure
            return results[0] if all(same(results[0], r) for r in results) else Choice(results)
        if isinstance(func, Kernel):
            return self.build(func, frame)
        if isinstance(func, Jit):
            return self.launcher(func, args, kwargs, frame)
        if isinstance(func, TritonKernel):
            return UNK  # a kernel body calling another: not a launch
        if isinstance(func, Launchable):  # kernel[grid](...)
            self.launches.append((func.name, func.sure and frame.sure))
            return UNK
        if isinstance(func, Func):
            return self.invoke(func, args, kwargs, spread, frame, frame.jit, frame.sure)
        if isinstance(func, tuple) and func and func[0] == "launch":
            target = func[1]
            targets = target.values if isinstance(target, Choice) else [target]
            for one in targets:
                if isinstance(one, Launchable):
                    self.launches.append((one.name, one.sure and frame.sure and len(targets) == 1))
                else:
                    self.note("a .launch() on a kernel that could not be followed")
            return UNK
        if isinstance(func, tuple) and func:
            return self.method(func, args, kwargs)
        if isinstance(func, External):
            return self.external(func.path, args, kwargs, frame)
        for arg in args:  # an unknown callee may run a launcher it is handed
            if isinstance(arg, Jit):
                self.launcher(arg, [], {}, frame)
        return UNK

    def method(self, func, args, kwargs):
        kind, owner, name = func
        if not all(known(a) for a in args) and kind != "list" and name != "setdefault":
            return UNK
        try:
            if kind == "tensor":
                if name == "size":
                    return owner.shape[args[0]] if args else owner.shape
                if name == "dim":
                    return len(owner.shape)
                if name == "numel":
                    return math.prod(owner.shape) if known(owner.shape) else UNK
                if name == "stride":
                    rest = owner.shape[args[0] % len(owner.shape) + 1 :]
                    return math.prod(rest) if known(rest) else UNK
                if name == "storage_offset":
                    return 0
                if name == "is_contiguous":
                    return True
                return UNK
            if kind == "dict" and name in ("get", "setdefault"):
                if not known(args[0]):
                    return UNK
                if args[0] in owner:
                    return owner[args[0]]
                default = args[1] if len(args) > 1 else kwargs.get("default")
                if name == "setdefault":
                    owner[args[0]] = default
                return default
            if kind == "dict":
                return tuple(getattr(owner, name)())
            if kind == "str":
                return getattr(owner, name)(*args)
            if kind == "list":
                getattr(owner, name)(*args)
                return None
        except Exception:
            return UNK
        return UNK

    def external(self, path, args, kwargs, frame):
        root, leaf = path.split(".")[0], path.rsplit(".", 1)[-1]
        if root == "flydsl" and leaf == "const_expr" and len(args) == 1:
            return args[0]
        if root == "builtins":
            if leaf == "next" and args and isinstance(args[0], list):
                return args[0][0] if args[0] else (args[1] if len(args) > 1 else UNK)
            if leaf == "getattr" and len(args) >= 2 and isinstance(args[1], str):
                if isinstance(args[0], Jit):
                    return args[2] if len(args) > 2 else args[0]  # first call: nothing cached on it yet
                value = self.attribute(args[0], args[1])
                return args[2] if value is UNK and len(args) > 2 else value
            if leaf in BUILTINS and all(known(a) for a in args) and known(list(kwargs.values())):
                try:
                    return BUILTINS[leaf](*args, **kwargs)
                except Exception:
                    return UNK
            if leaf == "enumerate" or leaf == "zip":
                return UNK
            # max of anything and a positive number is positive; min of positive numbers only is
            if leaf in ("max", "min") and len(args) > 1 and not kwargs:
                above = [a is POS or (isinstance(a, int) and a > 0) for a in args]
                if (any if leaf == "max" else all)(above):
                    return POS
        if path in PURE and all(known(a) for a in args):
            try:
                return PURE[path](*args)
            except Exception:
                return UNK
        if path in ("os.getenv", "os.environ.get"):
            return args[1] if len(args) > 1 else kwargs.get("default")
        if root == "flydsl" and leaf == "compile" and args and isinstance(args[0], Jit):
            return args[0]
        if leaf == "partial" and root == "functools":
            return UNK
        for arg in args:
            if isinstance(arg, Jit):
                self.launcher(arg, [], {}, frame)
        return UNK

    def invoke(self, func, args, kwargs, spread, frame, jit, sure):
        """Walk a function's body with the arguments bound; its return value."""
        if self.depth >= MAX_DEPTH:
            self.note("call depth exceeded")
            return UNK
        spec = func.node.args
        env = Env(func.env)
        positional = [a.arg for a in (*spec.posonlyargs, *spec.args)]
        defaults = dict(zip(positional[len(positional) - len(spec.defaults) :], spec.defaults))
        defaults.update({a.arg: d for a, d in zip(spec.kwonlyargs, spec.kw_defaults) if d is not None})
        names = positional + [a.arg for a in spec.kwonlyargs]
        bound = dict(zip(positional, args))
        bound.update({k: v for k, v in kwargs.items() if k in names})
        for name in names:
            if name not in bound:
                default = defaults.get(name)
                bound[name] = (
                    UNK if spread or default is None else self.value(default, func.env, Frame(True, None))
                )
        if spec.vararg:
            bound[spec.vararg.arg] = UNK if spread else tuple(args[len(positional) :])
        if spec.kwarg:
            bound[spec.kwarg.arg] = UNK
        env.vars.update(bound)
        inner = Frame(sure, jit)
        self.depth += 1
        try:
            self.block(func.node.body, env, inner)
        finally:
            self.depth -= 1
        returns = inner.returns
        if not returns:
            return None
        if all(same(returns[0], r) for r in returns):
            return returns[0]
        if all(isinstance(r, tuple) and len(r) == len(returns[0]) for r in returns):
            return tuple(
                r0 if all(same(r0, r[i]) for r in returns) else Choice([r[i] for r in returns])
                for i, r0 in enumerate(returns[0])
            )
        useful = [r for r in returns if isinstance(r, (Func, Launchable, Choice))]
        return Choice(useful) if useful else UNK

    def launcher(self, jit_fn, args, kwargs, frame):
        """A call of a flyc.jit function: a new kernel trace from the host, inlined inside one."""
        trace = frame.jit or JitTrace()
        return self.invoke(jit_fn, args, kwargs, False, frame, trace, frame.sure)

    def build(self, kernel, frame):
        """``kernel(args)`` inside a launcher: a new GPU function, numbered."""
        trace = frame.jit or JitTrace()
        index = trace.count
        trace.count += 1
        if kernel.name is not None:
            name = kernel.name
        else:
            base = kernel.rename if kernel.rename is not None else kernel.node.name
            if not known(base):
                base = Pattern(str(base) if isinstance(base, Pattern) else "*")
            number = index if trace.numbering_known else "*"
            name = f"{base}_{number}"
            if isinstance(base, Pattern) or number == "*":
                name = Pattern(name)
        if not isinstance(name, str):
            name = Pattern("*")
        if not isinstance(name, Pattern):
            suffix = index
            unique = name
            while unique in trace.names:
                unique, suffix = f"{name}_{suffix}", suffix + 1
            trace.names.add(unique)
            name = unique
        return Launchable(name, frame.sure)


def rows_axis(schema):
    for name in ROWS_AXES:
        if schema.get("axes", {}).get(name, {}).get("type") == "var":
            return name
    return None


def operands(schema, rows):
    """What the entry function's parameters are, from the schema: attributes, then operand tensors by shape."""
    axes = {k: v.get("value", UNK) for k, v in schema.get("axes", {}).items()}
    if rows is not None and rows_axis(schema):
        axes[rows_axis(schema)] = int(rows)

    def dim(d):
        if isinstance(d, int):
            return d
        return axes.get(d, UNK)

    bound = dict(schema.get("attrs") or {})
    for group in ("inputs", "outputs"):
        for name, spec in (schema.get(group) or {}).items():
            shape = spec.get("shape")
            if shape is None:
                bound[name] = UNK  # a scalar, a comm object: not a tensor
                continue
            bound[name] = Tensor([dim(d) for d in shape], spec.get("dtype", UNK))
    return bound


def explain(schema, rows=None):
    """{language, symbols (certain), maybe (launched only under an unknown condition), patterns, notes}."""
    kernel = schema.get("kernel") or {}
    language = kernel.get("language")
    out = {"language": language, "symbols": [], "maybe": [], "patterns": [], "notes": []}
    if language in ("hip", "hsaco"):
        out["notes"].append(f"{language} symbols are not inferred")
        if language == "hip":
            for source in kernel.get("sources", []):
                found = re.findall(
                    r"__global__[^;{]*?\bvoid\b\s*(?:__launch_bounds__\([^)]*\)\s*)?(\w+)\s*\(",
                    source["content"],
                    re.S,
                )
                out["patterns"] += [f"*{name}*" for name in found if f"*{name}*" not in out["patterns"]]
        return out
    if language not in ("flydsl", "triton"):
        out["notes"].append(f"unknown language {language!r}")
        return out
    path, _, symbol = kernel["entry_point"].partition("::")
    walker = Walker(kernel["sources"])
    try:
        entry = walker.module(path).get(symbol)
        if not isinstance(entry, Func):
            raise LookupError(f"entry {kernel['entry_point']} is not a function of the sources")
        bound = operands(schema, rows)
        frame = Frame(True, None)
        if isinstance(entry, Jit):
            walker.launcher(entry, [], bound, frame)
        else:
            walker.invoke(entry, [], bound, False, frame, None, True)
    except (RecursionError, LookupError, SyntaxError, KeyError, ValueError, TypeError, IndexError) as error:
        out["notes"].append(f"walk failed: {type(error).__name__}: {error}"[:200])
        return out
    exact = [(n, sure) for n, sure in walker.launches if not isinstance(n, Pattern)]
    out["symbols"] = sorted({n for n, sure in exact if sure})
    out["maybe"] = sorted({n for n, sure in exact if not sure} - set(out["symbols"]))
    out["patterns"] = sorted({str(n) for n, _ in walker.launches if isinstance(n, Pattern)})
    out["notes"] = walker.notes
    if not walker.launches:
        out["notes"].append(
            "no launch reached (the kernel refuses these rows, imports its kernel, or has a form this does not follow)"
        )
    return out
