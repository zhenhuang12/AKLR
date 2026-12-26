"""The AITER provider's selectors as routes: items[].routes with "kind": "provider".

An AITER with aiter.plugin asks AKLR about each call of a function it opened with ``@route(op=...)``; AKLR's provider
answers through the selector registered for that op. After a handback only aiter's wrapper is left on the stack, so the
selector itself is read from the two sources. Only ops that have a selector in the tree and are opened by the sampled
AITER are listed; an op AITER opens and AKLR has no selector for is not a route.
"""

import ast
from pathlib import Path


def dotted(rel):
    return rel.removesuffix(".py").replace("/", ".").removesuffix(".__init__")


def functions_of(tree):
    """(node, qualified name) of every function of a module."""
    todo = [(tree, "")]
    while todo:
        node, prefix = todo.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield child, prefix + child.name
            todo.append(
                (
                    child,
                    prefix + child.name + "."
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    else prefix,
                )
            )


def decorated(node, names):
    """The call of a decorator of one of these names, or None."""
    for d in node.decorator_list:
        if isinstance(d, ast.Call) and getattr(d.func, "id", getattr(d.func, "attr", None)) in names:
            return d
    return None


def constant(call, position, keyword, default=None):
    for k in call.keywords:
        if k.arg == keyword and isinstance(k.value, ast.Constant):
            return k.value.value
    if len(call.args) > position and isinstance(call.args[position], ast.Constant):
        return call.args[position].value
    return default


def opened(aiter):
    """{op: {"target": module.function, "file", "function", "version"}} of the functions AITER routes."""
    out = {}
    root = Path(aiter)
    for path in sorted((root / "aiter").rglob("*.py")):
        text = path.read_text(errors="replace")
        if "plugin" not in text or "route" not in text:
            continue
        rel = str(path.relative_to(root))
        if rel.startswith("aiter/plugin/"):
            continue
        tree = ast.parse(
            text
        )  # a file that cannot be read stops the pack: its opened functions would go unlisted
        for node, name in functions_of(tree):
            call = decorated(node, ("route", "_route"))
            op = call and constant(call, 0, "op")
            if op:
                out[op] = {
                    "target": f"{dotted(rel)}.{name}",
                    "file": rel,
                    "function": node.name,
                    "version": constant(call, 1, "version", 1),
                }
    return out


def selectors(tree):
    """[{"op", "version", "file", "line", "function", "ops_called", "hands_back", "source"}] registered in the tree."""
    root = Path(tree)
    out = []
    for path in sorted((root / "aklr" / "plugins" / "aiter" / "provider").glob("*/selector.py")):
        rel = str(path.relative_to(root))
        text = path.read_text()
        module = ast.parse(text)
        apis = {
            a.asname or a.name: a.name
            for node in module.body
            if isinstance(node, ast.ImportFrom)
            and str(node.module).startswith("aklr.plugins.aiter.provider.")
            and node.module.endswith(".api")
            for a in node.names
        }
        lines = text.split("\n")
        for node, name in functions_of(module):
            call = decorated(node, ("selector",))
            op = call and constant(call, 0, "op")
            if not op:
                continue
            asked = sorted({apis[x.id] for x in ast.walk(node) if isinstance(x, ast.Name) and x.id in apis})
            gates = []
            for x in ast.walk(node):
                if isinstance(x, ast.If) and any(
                    isinstance(s, ast.Return)
                    and (s.value is None or (isinstance(s.value, ast.Constant) and s.value.value is None))
                    for s in x.body
                ):
                    gates.append(
                        {"condition": " ".join(ast.unparse(x.test).split()), "at": f"{rel}:{x.lineno}"}
                    )
            first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            body = [f"{n}: {lines[n - 1]}" for n in range(first, min(node.end_lineno, first + 89) + 1)]
            out.append(
                {
                    "op": op,
                    "version": constant(call, 1, "version", 1),
                    "file": rel,
                    "line": node.lineno,
                    "function": name,
                    "ops_called": asked,
                    "hands_back": gates,
                    "source": body,
                }
            )
    return out


def add(items, tree, aiter, switch, phase):
    """Put a provider route into every item whose stacks hold the opened function or the selector. ``switch``: what
    check.py read about the sampled processes' plugin interface; "enabled" says whether it was on for these launches."""
    root = Path(aiter) / "aiter"
    if not ((root / "plugin").is_dir() or (root / "plugin.py").is_file()):
        return 0
    routed = opened(aiter)
    added = 0
    for item in items.values():
        for found in selectors(tree):
            target = routed.get(found["op"])
            if not target:
                continue
            under, own, hit = 0, 0, None
            for stack in item.get("stacks", []):
                frames = stack["frames"]
                on = next(
                    (
                        f
                        for f in frames
                        if f["package"] == "aiter"
                        and f["rel"] == target["file"]
                        and f["function"].split(".")[-1] == target["function"]
                    ),
                    None,
                )
                if on:
                    under += stack["launches"]
                    hit = on
                if any(
                    f["package"] == "aklr"
                    and f["rel"] == found["file"]
                    and f["function"] == found["function"].split(".")[-1]
                    for f in frames
                ):
                    own += stack["launches"]
            if not under and not own:
                continue
            captured = phase == "decode" and any(
                f["function"].split(".")[-1] == "capture_one_shape"
                for stack in item.get("stacks", [])
                for f in stack["frames"]
            )
            item.setdefault("routes", []).append(
                {
                    "enabled": switch["on_in_decode_capture"] if captured else switch["on_eager"],
                    "file": found["file"],
                    "line": found["line"],
                    "function": found["function"],
                    "kind": "provider",
                    "op": found["op"],
                    "target": [target["target"]],
                    "ops_called": found["ops_called"],
                    "targets_on_stack": (
                        {
                            target["target"]: {
                                "frame": f"{hit['rel']}:{hit['line']}",
                                "matched_by": "file and function of the opened function",
                            }
                        }
                        if hit
                        else {}
                    ),
                    "launches_with_target_on_stack": under,
                    "launches_with_route_function_on_stack": own,
                    "versions": {"aiter_opens": target["version"], "selector_serves": found["version"]},
                    "hands_back": found["hands_back"],
                    "source": found["source"],
                    "module_imported_under": [],
                }
            )
            added += 1
    return added
