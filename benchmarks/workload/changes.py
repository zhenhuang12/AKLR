# SPDX-License-Identifier: MIT
"""The routes a version adds or changes against a baseline, and whether a server's log shows each of them served.

A version that only changes a route has no new kernel to require, so its routes are required instead: each new or
changed one needs a ``[aklr plugin] ... result=served`` line. What cannot be told does not count as served: a route
whose declaration cannot be read, an ``around`` route (it writes no such line), and a version that changes AKLR's
plugins with neither a new route nor a new kernel to be found in it. A change outside the module that declares a route,
to something the route calls, is not seen here.
"""

from __future__ import annotations

import ast
from pathlib import Path

DECLARERS = {"sglang_route": "sglang", "vllm_route": "vllm"}
PLUGINS = "aklr/plugins/"

Sources = dict[str, str]  # by path in the checkout


def between_checkouts(baseline: Path, version: Path) -> tuple[Sources, Sources]:
    """The Python sources of the version's checkout that the baseline's does not have as they are."""
    old, new = {}, {}
    for file in sorted((version / "aklr").rglob("*.py")):
        path = file.relative_to(version).as_posix()
        source = file.read_text()
        before = (baseline / path).read_text() if (baseline / path).is_file() else None
        if before != source:
            new[path] = source
            if before is not None:
                old[path] = before
    return old, new


def _declarer(node: ast.AST) -> str | None:
    """The framework of a call that declares a route, else None."""
    if not isinstance(node, ast.Call):
        return None
    return DECLARERS.get(getattr(node.func, "id", getattr(node.func, "attr", None)))


def _said(node: ast.AST, names: dict[str, str]) -> str | None:
    """The string an expression of module-level names and literals stands for, None where that cannot be told."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.FormattedValue):
        return _said(node.value, names) if node.format_spec is None and node.conversion == -1 else None
    if isinstance(node, ast.JoinedStr):
        parts = [_said(value, names) for value in node.values]
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        parts = [_said(node.left, names), _said(node.right, names)]
    else:
        return None
    return None if None in parts else "".join(parts)


def _without_docstring(function: ast.FunctionDef) -> str:
    body = function.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    return ast.dump(function.args) + ast.dump(
        ast.Module(body=function.decorator_list + body, type_ignores=[])
    )


def parse(source: str) -> tuple[dict[str, dict], dict[str, str], list[str]]:
    """A module's routes by function name; its other top-level definitions and imports by the name they bind; and the
    statements that declare a route by a call rather than a decorator."""
    names: dict[str, str] = {}
    routes, items, calls = {}, {}, []
    for node in ast.parse(source).body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # a docstring
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            declared = [d for d in node.decorator_list if _declarer(d)]
            if declared:
                targets, around = [], False
                for call in declared:
                    said = [_said(argument, names) for argument in call.args]
                    taken = said[1:] if _declarer(call) == "vllm" else said[:1]
                    targets += [[_declarer(call), target] for target in taken or [None]]
                    around |= any(
                        k.arg == "around"
                        and not (isinstance(k.value, ast.Constant) and k.value.value is False)
                        for k in call.keywords
                    )
                routes[node.name] = {"dump": _without_docstring(node), "targets": targets, "around": around}
                continue
        if any(_declarer(inner) for inner in ast.walk(node)):
            calls.append(ast.dump(node))
        if isinstance(node, ast.Import | ast.ImportFrom):
            origin = f"{'.' * getattr(node, 'level', 0)}{getattr(node, 'module', '') or ''}"
            for alias in node.names:
                items[alias.asname or alias.name] = f"{origin}:{alias.name}"
            continue
        if isinstance(node, ast.Assign | ast.AnnAssign):
            bound = [
                t.id
                for t in getattr(node, "targets", [getattr(node, "target", None)])
                if isinstance(t, ast.Name)
            ]
            if bound == ["__all__"]:
                continue
            if node.value is not None and (value := _said(node.value, names)) is not None:
                names.update(dict.fromkeys(bound, value))
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            bound = [node.name]
        else:
            bound = []
        items.update(dict.fromkeys(bound or [ast.dump(node)], ast.dump(node)))
    return routes, items, calls


def routes_changed(old: Sources, new: Sources) -> list[dict]:
    """The routes of ``new`` that are not the same in ``old``. Where a module's other definitions were altered or
    removed, every route of the module counts, as it may run differently."""
    found = []
    for path, source in sorted(new.items()):
        module = path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
        routes, items, calls = parse(source)
        before, known, called = parse(old[path]) if path in old else ({}, {}, [])
        moved = any(items.get(name) != value for name, value in known.items())
        for name, route in routes.items():
            if moved or before.get(name, {}).get("dump") != route["dump"]:
                declared = {"targets": route["targets"], "around": route["around"]}
                found.append({"route": f"{module}.{name}", **declared, "told": True})
        if calls and (moved or calls != called):
            found.append(
                {"route": f"{module} (declared by a call)", "targets": [], "around": False, "told": False}
            )
    return found


def not_served(route: dict, lines: list[dict], framework: str) -> str | None:
    """Why the log does not show the route served, or None."""
    if not route["told"]:
        return "which route it declares cannot be told from the source"
    if route["around"]:
        return "an around route writes no trace line, so its calls cannot be told"
    if any(declared != framework for declared, _ in route["targets"]):
        return f"it is not a route of this {framework} server"
    if any(target is None for _, target in route["targets"]):
        return "its target cannot be told from the source"
    served = [line for line in lines if line["route"] == route["route"] and line["result"] == "served"]
    # sglang's line names the one target the route replaced; vLLM's names all of the route's at once
    if framework == "sglang":
        missing = [t for _, t in route["targets"] if not any(line["target"] == t for line in served)]
        return f"no served call of {', '.join(missing)}" if missing else None
    return None if served else "no served call"


def judge(
    sources: tuple[Sources, Sources], lines: list[dict], framework: str, kernels: bool
) -> tuple[list, str | None]:
    """Each new or changed route with whether it was served, and why the version's change was not seen to run (None
    where it was, or where there is nothing to see). ``kernels``: the version has new kernels, required elsewhere."""
    old, new = sources
    rows = []
    for route in routes_changed(old, new):
        why = not_served(route, lines, framework)
        rows.append(
            {
                "route": route["route"],
                "targets": [t for _, t in route["targets"]],
                "served": why is None,
                "why": why,
            }
        )
    if missing := [f"{row['route']}: {row['why']}" for row in rows if not row["served"]]:
        return rows, "new or changed routes were not seen serving: " + "; ".join(missing)
    if not rows and not kernels and any(path.startswith(PLUGINS) for path in new):
        changed = ", ".join(path for path in sorted(new) if path.startswith(PLUGINS))
        return (
            rows,
            f"no new route or kernel can be told in the change of {changed}, so nothing shows that it ran",
        )
    return rows, None
