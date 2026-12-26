"""How far from its float32 reference each contract of an AKLR tree lets a kernel be.

    error_bounds.py --tree <AKLR tree>

Prints {contract: ["<output>: <bound>", ...]} with the bounds that allow any error at all; a contract without one is
exact. AKLR holds a kernel to these and never to the native kernel's own error, so a kernel that passes may still be
less exact than what it replaces.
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


def bounds_of(contract):
    """Of its outputs, and of the inputs that a kernel writes in place, such as a cache: these have bounds as well."""
    written = [*contract.outputs.items(), *getattr(contract, "inputs", {}).items()]
    found = [(name, said(b)) for name, spec in written for _, b in getattr(spec, "error_bounds", ())]
    return list(dict.fromkeys(f"{name}: {text}" for name, text in found if text))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tree", required=True, type=Path)
    args = parser.parse_args(argv)
    if not (args.tree / "aklr/core/contract/registry.py").is_file():
        parser.error(f"{args.tree} is no AKLR tree")
    sys.path.insert(0, str(args.tree.resolve()))
    from aklr.core.contract.registry import ContractRegistry

    found = {c.contract_id: bounds_of(c) for c in ContractRegistry.default().contracts()}
    print(json.dumps(found, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
