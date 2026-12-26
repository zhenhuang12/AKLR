"""What each contract of an AKLR tree writes, and how far from its float32 reference it lets a kernel be.

    contract_facts.py --tree <AKLR tree> [--out contracts.json]

It imports the tree's Python: name only a tree you trust. Writes {contract: {"outputs", "optional", "written_in_place",
"bounds"}}. ``optional`` are the outputs that some of its calls do not have.
``written_in_place`` are the inputs its kernel may write, such as a cache: their errors count like an output's.
``bounds`` are the error bounds that allow any error at all. A contract without one is held to its reference, which
still shows nothing of the native kernel.
"""

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True


def said(bound):
    if bound.kind == "sqnr":
        return f"SQNR >= {bound.min_sqnr_db:g} dB"
    if bound.kind == "tolerance":
        absolute, relative = bound.absolute_tolerance, bound.relative_tolerance
        return f"error <= {absolute:g} + {relative:g} * |reference|" if absolute or relative else None
    return f"{bound.kind}"  # a kind this does not know allows whatever it allows


def facts_of(contract):
    written = [name for name, spec in contract.inputs.items() if getattr(spec, "mutable", False)]
    specs = [*contract.outputs.items(), *((name, contract.inputs[name]) for name in written)]
    bounds = [(name, said(bound)) for name, spec in specs for _, bound in getattr(spec, "error_bounds", ())]
    return {
        "outputs": list(contract.outputs),
        "optional": [n for n, spec in contract.outputs.items() if getattr(spec, "present_when", None)],
        "written_in_place": written,
        "bounds": list(dict.fromkeys(f"{name}: {text}" for name, text in bounds if text)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tree", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="write here instead of to the output")
    args = parser.parse_args(argv)
    if not (args.tree / "aklr/core/contract/registry.py").is_file():
        parser.error(f"{args.tree} is no AKLR tree")
    sys.path.insert(0, str(args.tree.resolve()))
    from aklr.core.contract.registry import ContractRegistry

    found = {c.contract_id: facts_of(c) for c in ContractRegistry.default().contracts()}
    text = json.dumps(found, ensure_ascii=False, sort_keys=True)
    args.out.write_text(text + "\n") if args.out else print(text)


if __name__ == "__main__":
    main()
