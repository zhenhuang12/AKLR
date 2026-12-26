"""The reduced number formats a name or a dtype speaks of, and the tree's schema files by contract: each tensor's shape
and type, the constant axes and the points. Nothing here names a model, an operator or a kernel."""

import json
import re

# number formats below 16 bits, as dtypes, contract names and kernel names write them; a scale's e8m0 is not one
REDUCED = (
    ("fp4", re.compile(r"fp4|float4|e2m1|a4w4|a8w4|a16w4|wfp4|afp4|(?<![a-z])w4a\d")),
    ("fp8", re.compile(r"fp8|float8_e4m3|e4m3|e5m2|a8w4|a8w8")),
    ("int4", re.compile(r"int4|(?<![a-z0-9])q4(?![0-9])")),
    ("int8", re.compile(r"(?<![a-z])int8|int8_t|(?<![a-z0-9])q8(?![0-9])")),
)


def formats(texts):
    """The reduced number formats these names and dtypes speak of."""
    low = " ".join(str(t) for t in texts).lower().replace("uint8", "bytes").replace("e8m0", "")
    return {name for name, pattern in REDUCED if pattern.search(low)}


def contracts_of(tree_root):
    """{contract: [schema]} with each tensor's shape and type, the constant axes and the measured points."""
    out = {}
    for path in sorted((tree_root / "aklr").rglob("*.json")):
        try:
            d = json.loads(path.read_text())
            contract = d["contract_id"].split("@")[0]
            axes = d["axes"]
            tensors = [
                (n, t["shape"], str(t["dtype"]), side)
                for side in ("inputs", "outputs")
                for n, t in (d.get(side) or {}).items()
                if t.get("shape")
            ]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        out.setdefault(contract, []).append(
            {
                "path": str(path.relative_to(tree_root)),
                "name": d.get("name"),
                "tensors": tensors,
                "contract_id": d["contract_id"],
                "axes": list(axes),
                "formats": formats([contract, d.get("name"), *(t[2] for t in tensors)]),
                "consts": {k: v.get("value") for k, v in axes.items() if "value" in v},
                "points": [w.get("axes") or {} for w in d.get("workloads") or []],
            }
        )
    return out
