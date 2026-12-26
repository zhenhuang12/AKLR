"""What a trace records of an operator's arguments, and the plain symbol of a kernel name."""

import re


def sample_of(op):
    """What a cpu_op event says of its arguments, one entry a position."""
    args = op.get("args", {})
    fields = [
        ("dims", args.get("Input Dims")),
        ("dtype", args.get("Input type")),
        ("strides", args.get("Input Strides")),
        ("value", args.get("Concrete Inputs")),
    ]
    n = max((len(v) for _, v in fields if v), default=0)
    return [{k: v[i] for k, v in fields if v and i < len(v) and v[i] not in ("", [], None)} for i in range(n)]


def symbol_of(full):
    """The last identifier of a demangled kernel name, template and argument lists aside."""
    text = full.replace("(anonymous namespace)::", "").removeprefix("void ")
    head = re.split(r"[<(]", text)[0].strip()
    return head.split("::")[-1].split(" ")[-1]
