"""contracts.json: each hot spot's sampled arguments asked of every contract of the tree.

Three results, and they add up to the number of contracts (a contract that cannot be asked stops the pack): "accepted" (AKLR's key function gives a key and the Domain
contains its Point), "refused" (the tensors' ranks and dtypes fit the contract's parameters and it does not take the
call; the broken limits where they can be read), "not_bindable" (some tensor, or some required input, fits no
parameter by rank and dtype; a count only).

Run as a program it answers requests with the tree imported: contracts_table.py <tree> <program dir>, one request a line.
"""

import concurrent.futures
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
FIND = HERE
TRIED = 400  # ways of giving the tensors that are read for a broken limit
SECRET = ("ANTHROPIC", "KEY", "TOKEN", "SECRET", "PASSWORD")


# --------------------------------------------------------------------------------------------- in the tree's process


def shape_breaks(held, name, dims, symbols):
    """(broken limits, the symbols with this tensor's) for the closest shape pattern of one parameter."""
    spec = held.inputs.get(name) or held.outputs.get(name)
    packed = name in held.codec.packed_tensors
    best = None
    for case in spec.shape_cases():
        forms = [case, case[:-1]] if spec.can_squeeze and case and case[-1] == 1 else [case]
        for form in forms:
            if len(form) != len(dims):
                continue
            broken, found = [], dict(symbols)
            for place, (axis, size) in enumerate(zip(form, dims)):
                if packed and place == len(form) - 1:
                    size *= 2
                if isinstance(axis, int):
                    if axis != size:
                        broken.append(f"{name}.shape[{place}] is {size}, the contract has {axis}")
                elif axis.isidentifier():
                    if found.setdefault(axis, size) != size:
                        broken.append(
                            f"{axis} is {found[axis]} on one tensor and {size} on {name}.shape[{place}]"
                        )
            if best is None or len(broken) < len(best[0]):
                best = broken, found
    if best is None:
        return [f"{name}: no shape pattern of {len(dims)} dims"], symbols
    return best


def axis_breaks(contract, symbols):
    out = []
    for name, value in symbols.items():
        axis = contract.domain.axes.get(name)
        if axis is None:
            continue
        if not axis.lo <= value <= axis.hi:
            out.append(f"{name}={value} is outside {axis.lo}..{axis.hi}")
        elif value % axis.multiple_of:
            out.append(f"{name}={value} is no multiple of {axis.multiple_of}")
        allowed = (contract.domain.allowed_values or {}).get(name)
        if allowed is not None and value not in allowed:
            out.append(f"{name}={value} is not one of {sorted(allowed, key=str)[:12]}")
    return out


def domain_breaks(contract, point):
    """What the Domain says against a Point its key function produced."""
    from aklr.core.contract import expr

    out = axis_breaks(contract, {k: v for k, v in point.axes.items() if v is not None})
    dtypes = {f"{t}.dtype": d for t, d in point.dtypes.items()}
    named = {**point.attrs, **dtypes, "layout_variant": point.layout_variant_name}
    for name, value in named.items():
        allowed = contract.domain.allowed_values.get(name)
        if allowed is not None and str(value) not in {str(a) for a in allowed}:
            out.append(f"{name}={value} is not one of {sorted(str(a) for a in allowed)[:12]}")
    try:
        symbols = {**contract.domain.symbols(point), **dtypes}
        out += [
            f"relation not true: {r}" for r in contract.domain.relations if not expr.compile(r)[0](symbols)
        ]
    except Exception as error:  # a relation that cannot be read is named, not guessed
        out.append(f"the relations could not be read: {type(error).__name__}")
    return out


def why_refused(held, given, stand):
    """The limits broken by the way of giving the tensors that breaks the fewest."""
    contract, best = held.contract, None
    for where, _ in itertools.islice(held.assignments(given), TRIED):
        for forms in itertools.islice(itertools.product(*[given[i]["forms"] for i in where.values()]), 4):
            broken, symbols = [], {}
            for (name, i), (dims, _, _) in zip(where.items(), forms):
                more, symbols = shape_breaks(held, name, list(dims), symbols)
                broken += more
            broken += axis_breaks(contract, symbols)
            if not broken:
                call = {p.name: p.default for p in contract.api_params}
                for (name, i), (dims, strides, _) in zip(where.items(), forms):
                    call[name] = stand.make(dims, given[i]["dtype"], strides)
                attrs = {
                    n: (
                        a.default
                        if a.param_name is not None
                        else any(s.present_when == n and t in where for t, s in held.inputs.items())
                    )
                    for n, a in contract.attrs.items()
                }
                for made in itertools.islice(held.made_outputs(call, attrs), 8):
                    full = dict(call)
                    for name, (dims, dtype) in made.items():
                        full[name] = stand.make(dims, dtype)
                    try:
                        key = held.made_key(full)
                    except (LookupError, TypeError, ValueError, ArithmeticError, RuntimeError):
                        continue
                    if key is not None:
                        broken = domain_breaks(contract, held.codec.to_point(key))
                        break
            if best is None or len(broken) < len(best):
                best = broken
    if best is None:
        return ["no way to give every required input a sampled tensor of its own"]
    return best[:8] or [
        "no limit of the shapes or the Domain is broken here: AKLR's key function declines on a "
        "constraint it runs itself, a layout, or an argument the sample does not hold"
    ]


def answer(tree, sample, carried, formats, aklr_bind):
    given = []
    for at, a in enumerate(sample):
        dims = a.get("dims")
        if not dims or not all(isinstance(x, int) for x in dims) or 0 in dims:
            continue
        said = a.get("dtype")
        dtype = aklr_bind.torch_dtype("short" if said == "short int" else said)  # the trace's name for int16
        if dtype is None:
            return {"unread": f"argument {at} has a dtype torch has no name for: {a.get('dtype')}"}
        strides = a.get("strides")
        strides = strides if strides and all(isinstance(x, int) for x in strides) else None
        given.append(
            {
                "at": at,
                "dims": dims,
                "dtype": dtype,
                "forms": aklr_bind.forms_of(dims, strides),
                "spare": all(x == 1 for x in dims),
            }
        )
    if not any(not t["spare"] for t in given):
        return {"unread": "no tensor with a shape was sampled"}
    stand, carried = aklr_bind.Stand(), frozenset(carried)
    accepted, refused, not_bindable = [], [], 0
    for held in tree.contracts:
        name = held.contract.contract_id
        if not all(any(held.takes(n, t) for t in given) for n in held.needed) or not all(
            t["spare"] or any(held.takes(n, t) for n in (*held.inputs, *held.outputs)) for t in given
        ):
            not_bindable += 1
            continue
        # an exception here stops the pack (serve): whether the contract takes the call would not be known
        found, truncated = held.bindings(given, stand, True)
        if found or truncated:
            statuses = {}
            for key, *_ in found:
                point = held.codec.to_point(key)
                status = tree.point(held, key, carried, formats)["status"]
                axes = ", ".join(f"{k}={v}" for k, v in point.axes.items() if v is not None)
                statuses.setdefault(axes, set()).add(status)
            accepted.append(
                {
                    "contract": name,
                    "truncated": truncated,
                    "points": [{"axes": a, "status": sorted(s)} for a, s in sorted(statuses.items())],
                }
            )
        else:
            refused.append({"contract": name, "limits": why_refused(held, given, stand)})
    return {
        "accepted": accepted,
        "refused": refused,
        "not_bindable": not_bindable,
        "contracts": len(tree.contracts),
    }


def serve(tree_root, find_dir):
    sys.path.insert(0, tree_root)
    sys.path.append(find_dir)
    out, sys.stdout = sys.stdout, sys.stderr  # whatever the tree prints is not an answer
    import aklr_bind
    from fit import formats

    tree = aklr_bind.Tree()
    for line in sys.stdin:
        if tree.unreadable:
            out.write(json.dumps({"failed": f"contracts that cannot be asked: {tree.unreadable[:5]}"}) + "\n")
            out.flush()
            continue
        try:
            sample, carried = json.loads(line)  # evidence_pack.requests_of writes a pair
            said = answer(tree, sample, carried, formats, aklr_bind)
        except Exception as error:  # not an answer: the caller stops, so no table is written half empty
            said = {"failed": f"{type(error).__name__}: {error}"[:400]}
        out.write(json.dumps(said) + "\n")
        out.flush()


# ----------------------------------------------------------------------------------------------------- the caller


def ask(tree_root, requests, workers=8):
    """{request text: answer} for a list of request texts, asked of several processes holding the tree."""
    env = {k: v for k, v in os.environ.items() if not any(w in k.upper() for w in SECRET)}
    env |= {
        "HIP_VISIBLE_DEVICES": "",
        "CUDA_VISIBLE_DEVICES": "",
        "ROCR_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
    }

    def run(part):
        done = subprocess.run(
            [sys.executable, "-I", "-B", __file__, str(tree_root), str(FIND)],
            input="".join(r + "\n" for r in part),
            capture_output=True,
            text=True,
            env=env,
            timeout=3600,
            check=False,
        )
        lines = done.stdout.splitlines()
        if done.returncode or len(lines) != len(part):
            raise RuntimeError(
                f"the process asking the contracts ended early (rc {done.returncode}): {done.stderr[-600:]}"
            )
        said = [json.loads(line) for line in lines]
        if failed := next((a["failed"] for a in said if "failed" in a), None):
            raise RuntimeError(f"asking the contracts failed: {failed}")
        return list(zip(part, said))

    parts = [requests[i::workers] for i in range(min(workers, len(requests)))]
    with concurrent.futures.ThreadPoolExecutor(max(len(parts), 1)) as pool:
        return dict(pair for part in pool.map(run, parts) for pair in part)


def table(tree_root, items, evidence_pack):
    """contracts.json of a pack's items (their native_args), and its counts."""
    requests = {}
    for item_id, item in items.items():
        natives = [
            {
                "op": h["op"],
                "events": h["events"],
                "args": [
                    {"dims": a.get("shape"), "dtype": a.get("dtype"), "strides": a.get("stride")}
                    for a in h["args"]
                ],
            }
            for h in item["native_args"]
        ]
        name = item["kernels"][0]["name"]
        requests[item_id] = evidence_pack.requests_of(natives, name)
    asked = sorted({r for found in requests.values() for r in found})
    answers = ask(tree_root, asked) if asked else {}
    out = {}
    for item_id, found in requests.items():
        rows = []
        for request, held in found.items():
            sample, carried = json.loads(request)
            said = answers[request]
            rows.append(
                {
                    "op": held[0]["op"],
                    "events": sum(h["events"] for h in held),
                    "args": [{"shape": a.get("dims"), "dtype": a.get("dtype")} for a in sample],
                    "formats_seen": carried,
                }
                | said
            )
        out[item_id] = rows or [{"unread": "no argument shapes were recorded for this hot spot"}]
        agree_with(item_id, items[item_id], out[item_id])
    return out


def agree_with(item_id, item, rows):
    """What the item itself says a contract takes, this table must take too; else one of the two askings is wrong."""
    for said in item.get("contracts") or []:
        taken = {t["contract_id"] for t in said.get("taken") or []}
        if not taken:
            continue
        here = [
            r
            for r in rows
            if [a["shape"] for a in r.get("args", [])] == said["shapes"]
            and r["formats_seen"] == said["formats_seen"]
        ]
        found = {a["contract"] for r in here for a in r.get("accepted", [])}
        if not here or taken - found:
            raise RuntimeError(
                f"{item_id}: the item says {sorted(taken)} take shapes {said['shapes']}; the table of "
                f"all contracts has {sorted(found) if here else 'no row for them'}"
            )


if __name__ == "__main__":
    serve(sys.argv[1], sys.argv[2])
