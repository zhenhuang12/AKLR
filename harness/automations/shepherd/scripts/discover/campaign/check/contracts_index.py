"""Every contract of an AKLR tree, for an agent to read before it says that none takes a call.

    contracts_index.py --tree <AKLR tree> --out <dir>

contracts.md has one line for each: what it computes, in its own words. contracts/<name>.md has its tensors, its
attributes and what its Domain allows, and which points are measured with the schemas as served. Nothing here says
which contract fits a sample.
"""

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check  # noqa: E402


def one_line(text, limit=200):
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def limits_of(contract):
    """What the Domain allows of each axis, as the contract writes it."""
    out = []
    for name, axis in contract.axes.items():
        allowed = (contract.domain.allowed_values or {}).get(name)
        if allowed is not None:
            values = [str(v) for v in allowed]
            said = "one of " + ", ".join(values[:24]) + (f" … ({len(values)})" if len(values) > 24 else "")
        elif axis.expr:
            said = f"= {axis.expr}"
        elif getattr(axis, "values", None):
            said = "one of " + ", ".join(str(v) for v in axis.values)
        else:
            step = f", multiple of {axis.multiple_of}" if (axis.multiple_of or 1) != 1 else ""
            said = f"{axis.lo}..{axis.hi}{step}"
        out.append(f"- `{name}`: {said}. {one_line(axis.description)}")
    return out + [f"- must hold: `{relation}`" for relation in contract.domain.relations or ()]


def tensors_of(contract):
    out = []
    for name, spec in contract.tensors().items():
        shapes = " or ".join(dict.fromkeys(str(list(case)).replace("'", "") for case in spec.shape_cases()))
        dtypes = ", ".join(d.value for d in contract.dtypes_of(name))
        role = "output" if name in contract.outputs else "input"
        optional = " (optional)" if spec.present_when else ""
        out.append(
            f"- {role} `{name}`{optional}: {shapes}; {dtypes}. {one_line(getattr(spec, 'description', ''))}"
        )
    return out


def points_of(registry, contract):
    """[(schema name, its axes and rows)] of the schemas with a measured, passing point."""
    from aklr.core.platform.env import DEFAULT_MIN_SPEEDUP

    schemas, _ = registry.read_schemas(contract.op_package)
    out = []
    for path, schema in schemas:
        if schema.contract_id != contract.contract_id:
            continue
        rows = [w for w in schema.workloads if (getattr(w, "speedup", None) or 0) >= DEFAULT_MIN_SPEEDUP]
        sizes = [dict(getattr(w, "axes", None) or {}) for w in rows]
        out.append((Path(str(path)).parent.name, len(schema.workloads), sizes))
    return out


def written(registry, contract, tree):
    from aklr.core.contract import locate

    source = Path(locate.op_module(contract.op_package, "contract").__file__).resolve().relative_to(tree)
    lines = [
        f"# {contract.contract_id}",
        "",
        " ".join(str(contract.description or "").split()),
        "",
        f"`{source}`",
        "",
    ]
    lines += ["## Tensors", "", *tensors_of(contract), ""]
    attrs = [
        f"- `{a.param_name or n}`: {list(a.values)}, default {a.default}" for n, a in contract.attrs.items()
    ]
    lines += ["## Attributes", "", *(attrs or ["none"]), "", "## Domain", "", *limits_of(contract), ""]
    lines += [
        "## Schemas",
        "",
        "Points with a measured speedup at or over the bar, of all the points listed.",
        "",
    ]
    for name, listed, sizes in points_of(registry, contract):
        shown = "; ".join(", ".join(f"{k}={v}" for k, v in s.items()) for s in sizes[:12])
        more = f" … ({len(sizes)})" if len(sizes) > 12 else ""
        lines.append(f"- {name}: {len(sizes)} of {listed}{': ' + shown + more if sizes else ''}")
    return source, "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tree", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    served = check.as_served(Path(args.tree))
    sys.path.insert(0, str(served))
    from aklr.core.contract.registry import ContractRegistry

    registry, out = ContractRegistry.default(), Path(args.out)
    (out / "contracts").mkdir(parents=True, exist_ok=False)
    rows, unread = [], []
    for contract in sorted(registry.contracts(), key=lambda c: c.contract_id):
        name = contract.contract_id.replace("@", "_")
        try:
            source, text = written(registry, contract, served.resolve())
        except Exception as error:  # one contract that cannot be described is still listed
            unread.append(contract.contract_id)
            rows.append(
                f"- `{contract.contract_id}`: not readable here ({type(error).__name__}); see its contract.py"
            )
            continue
        (out / "contracts" / f"{name}.md").write_text(text)
        rows.append(f"- `{contract.contract_id}` ({source.parent}): {one_line(contract.description)}")
    head = f"# The {len(rows)} contracts of this tree\n\nOne line each; contracts/<name>_<version>.md has the rest.\n\n"
    (out / "contracts.md").write_text(head + "\n".join(rows) + "\n")
    print(f"{len(rows)} contracts, {len(unread)} not readable: {', '.join(unread) or 'none'}")
    return 1 if len(unread) > len(rows) // 10 else 0


if __name__ == "__main__":
    sys.exit(main())
