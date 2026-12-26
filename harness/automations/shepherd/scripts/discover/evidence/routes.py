"""What the tree already hangs on the framework: every declared route and aiter selector, the contracts it calls, how its
arguments become the operator's parameters, and the conditions under which it hands the call back. Read off the plugin
source; nothing here knows a model or an operator."""

import ast
import re

HANDS_BACK = re.compile(r"^(?:orig|original\w*|sglangs|vllms|native\w*|upstream\w*|fallback\w*)$", re.I)


class Module:
    def __init__(self, tree_root, path):
        self.rel = str(path.relative_to(tree_root))
        self.name = re.sub(r"(/__init__)?\.py$", "", self.rel).replace("/", ".")
        self.tree = ast.parse(path.read_text(errors="replace"))
        self.functions = {n.name: n for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef)}
        self.constants, self.imports, self.tables = {}, {}, {}
        for node in self.tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
            ):
                if (value := self.text(node.value)) is not None:
                    self.constants[node.targets[0].id] = value
                elif isinstance(node.value, (ast.Tuple, ast.List, ast.Set, ast.Dict)):
                    self.tables[node.targets[0].id] = node.value  # functions a body may reach through it
        package = self.name.split(".") if path.name == "__init__.py" else self.name.split(".")[:-1]
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom) and (node.module or node.level):
                base = package[: len(package) - node.level + 1] if node.level else []
                source = ".".join([*base, *([node.module] if node.module else [])])
                for a in node.names:
                    self.imports[a.asname or a.name] = (source, a.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.asname:
                        self.imports[a.asname] = tuple(a.name.rpartition(".")[::2])

    def text(self, node):
        """A string the source writes out, constants of this module put in; None if it is not one."""
        if isinstance(node, ast.Constant):
            return node.value if isinstance(node.value, str) else None
        if isinstance(node, ast.Name):
            return self.constants.get(node.id)
        if isinstance(node, ast.JoinedStr):
            parts = [self.text(x.value if isinstance(x, ast.FormattedValue) else x) for x in node.values]
            return None if None in parts else "".join(parts)
        return None


def decorated(function):
    for d in function.decorator_list:
        if isinstance(d, ast.Call):
            yield getattr(d.func, "id", getattr(d.func, "attr", "")), d


def pairs_of(node, function, module, seen=()):
    """{parameter: expression} a ``**name`` expansion stands for, where the source spells it out."""
    out = {}
    if isinstance(node, ast.Dict):
        for k, v in zip(node.keys, node.values):
            if k is None:
                out.update(pairs_of(v, function, module, seen))
            elif isinstance(k, ast.Constant):
                out[k.value] = ast.unparse(v)[:80]
    elif isinstance(node, ast.Call):
        name = getattr(node.func, "id", None)
        if name == "dict":
            for a in node.args:
                out.update(pairs_of(a, function, module, seen))
            for k in node.keywords:
                if k.arg:
                    out[k.arg] = ast.unparse(k.value)[:80]
                else:
                    out.update(pairs_of(k.value, function, module, seen))
        elif (
            name in module.functions and name not in seen
        ):  # a helper of the module that returns the operands
            helper = module.functions[name]
            for r in ast.walk(helper):
                if isinstance(r, ast.Return) and r.value is not None:
                    out.update(pairs_of(r.value, helper, module, (*seen, name)))
    elif isinstance(node, ast.Name) and node.id not in seen:
        for a in ast.walk(function):
            if isinstance(a, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == node.id for t in a.targets
            ):
                out.update(pairs_of(a.value, function, module, (*seen, node.id)))
    return out


class Tree:
    def __init__(self, tree_root, contracts):
        self.contracts = set(contracts)
        self.modules = {}
        for path in sorted((tree_root / "aklr").rglob("*.py")):
            try:
                module = Module(tree_root, path)
            except (OSError, SyntaxError, ValueError):
                continue
            self.modules[module.name] = module
        self.routes = []
        for module in self.modules.values():
            if ".plugins." not in module.name + ".":
                continue
            for function in module.functions.values():
                for kind, d in decorated(function):
                    if not (kind.endswith("route") or kind == "selector"):
                        continue
                    targets = [t for t in (module.text(a) for a in d.args) if t]
                    if not targets:
                        continue
                    calls, gates = self.walk(module, function, 0, set())
                    if kind == "selector":
                        targets = [f"aiter.{t}" for t in targets]
                    self.routes.append(
                        {
                            "kind": "aiter_selector" if kind == "selector" else "route",
                            "targets": targets,
                            "at": f"{module.rel}:{function.lineno}",
                            "function": function.name,
                            "contracts": sorted(calls),
                            "operands": calls,
                            "gates": gates[:12],
                        }
                    )

    def walk(self, module, function, depth, seen):
        """({contract: {parameter: expression}}, conditions under which the call is handed back) of a route body."""
        calls, gates = {}, []
        if (module.name, function.name) in seen or depth > 3:
            return calls, gates
        seen.add((module.name, function.name))

        def follow(found):
            more, their = self.walk(*found, depth + 1, seen)
            for k, v in more.items():
                calls.setdefault(k, {}).update({a: b for a, b in v.items() if a not in calls.get(k, {})})
            gates.extend(their)

        for node in ast.walk(function):
            if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
                for found in self.referred(
                    module, node
                ):  # called here or handed on: a table of layers, a callback
                    if found[1].name in self.contracts:  # an op handed to what runs it
                        calls.setdefault(found[1].name, {})
                    follow(found)
            if isinstance(node, ast.If):
                back = any(
                    isinstance(x, ast.Return)
                    and (
                        x.value is None
                        or (isinstance(x.value, ast.Constant) and x.value.value is None)
                        or (
                            isinstance(x.value, ast.Call)
                            and HANDS_BACK.match(getattr(x.value.func, "id", "") or "")
                        )
                    )
                    for x in node.body
                )
                if back:
                    gates.append(
                        {"condition": ast.unparse(node.test)[:160], "at": f"{module.rel}:{node.lineno}"}
                    )
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = getattr(func, "id", None)
            if (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id in self.contracts
            ):
                name = func.value.id  # <contract>.fallback_reason(...) and the like
            elif isinstance(func, ast.Attribute):
                name = func.attr
            if name in self.contracts:
                operands = calls.setdefault(name, {})
                for k in node.keywords:
                    if k.arg:
                        operands.setdefault(k.arg, ast.unparse(k.value)[:80])
                    else:
                        for key, value in pairs_of(k.value, function, module).items():
                            operands.setdefault(key, value)
                continue
            inner = self.resolve(module, name)
            if inner:
                follow(inner)
        return calls, gates

    def module_named(self, module, alias):
        """The module of the tree that ``alias`` stands for in ``module``."""
        source, original = module.imports.get(alias, (None, None))
        return self.modules.get(f"{source}.{original}" if source else original) if original else None

    def referred(self, module, node, seen=()):
        """[(module, function)] of the tree that a name or a ``module.name`` stands for, through module-level tables."""
        if isinstance(node, ast.Name):
            if found := self.resolve(module, node.id):
                return [found]
            owner, name = module, node.id
            if name not in owner.tables:
                source, name = module.imports.get(node.id, (None, None))
                owner = self.modules.get(source)
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            owner, name = self.module_named(module, node.value.id), node.attr
            if owner and name in owner.functions:
                return [(owner, owner.functions[name])]
        else:
            return []
        if not owner or name not in owner.tables or (owner.name, name) in seen:
            return []
        out = []
        for child in ast.walk(owner.tables[name]):
            if isinstance(child, (ast.Name, ast.Attribute)) and isinstance(child.ctx, ast.Load):
                out += self.referred(owner, child, (*seen, (owner.name, name)))
        return out

    def resolve(self, module, name):
        """(module, function) a name called in ``module`` stands for, within the tree."""
        if name in module.functions:
            return module, module.functions[name]
        if name in module.imports:
            source, original = module.imports[name]
            other = self.modules.get(source)
            if other and original in other.functions:
                return other, other.functions[original]
        return None

    def on(self, dotted_names):
        """Routes whose target is one of these functions: (route, the name it matched)."""
        out = []
        for route in self.routes:
            for target in route["targets"]:
                hit = next(
                    (
                        n
                        for n in dotted_names
                        if n == target
                        or n.endswith("." + target)
                        or (
                            target.startswith("aiter.")
                            and n.startswith("aiter.")
                            and n.split(".")[-1] == target.split(".")[-1]
                        )
                    ),
                    None,
                )
                if hit:
                    out.append((route, hit))
                    break
        return out
