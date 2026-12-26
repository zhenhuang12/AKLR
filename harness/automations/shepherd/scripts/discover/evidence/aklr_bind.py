"""What the sampled tree's own AKLR says of a sampled call: which contracts take it, and for one that does, whether a
schema of the tree has a Point for it and what that Point's measurement says. Run in a process of its own with that
tree's aklr imported and no card: one request a line on stdin, one answer a line on stdout.

The binding and the refusal are AKLR's (FastKeyFnGenerator, DispatchTable). A sampled call holds the native operator's
arguments, not the api's, so which argument is which parameter is tried here: each way of giving the sampled tensors to
the contract's tensor inputs, an output taking only one that is left over, with each value its attrs and scalars may
have. Nothing here names a model, an operator or a kernel."""

import itertools
import json
import sys
from pathlib import Path

LIMIT = 4000  # fast_key calls for one contract and one sampled call; past it nothing is said of that contract
NAMES = {
    "float": "float32",
    "double": "float64",
    "half": "float16",
    "int": "int32",
    "longint": "int64",
    "long": "int64",
    "short": "int16",
    "unsignedchar": "uint8",
    "signedchar": "int8",
    "complex<float>": "complex64",
}


def torch_dtype(text):
    import torch

    low = str(text).replace("c10::", "").replace("torch.", "").replace(" ", "").lower()
    found = getattr(torch, NAMES.get(low, low), None)
    return found if isinstance(found, torch.dtype) else None


class Stand:
    """Tensors that have a shape, a dtype and strides and no data, each at an address of its own."""

    def __init__(self):
        import torch

        class Shaped(torch.Tensor):
            def data_ptr(self):
                return self.address

        self.cls, self.count = Shaped, 0

    def make(self, shape, dtype, strides=None):
        import torch

        if strides is not None and len(strides) == len(shape):
            bare = torch.empty_strided(shape, strides, device="meta", dtype=dtype)
        else:
            bare = torch.empty(shape, device="meta", dtype=dtype)
        out = bare.as_subclass(self.cls)
        self.count += 1
        out.address = self.count << 44
        return out


def forms_of(dims, strides):
    """The ways a sampled tensor's memory may be handed over: as sampled, and, for a two-dim view whose strides say it
    is a matrix seen transposed, as the matrix in memory (a call then says so by an attr of the contract)."""
    out = [(dims, strides, False)]
    if (
        len(dims) == 2
        and strides
        and strides[0] == 1
        and strides[1] == dims[0]
        and dims[0] > 1
        and dims[1] > 1
    ):
        out.append(([dims[1], dims[0]], [strides[1], strides[0]], True))
    return out


def ranks_of(contract, name, spec):
    """The numbers of dims this tensor may arrive with, under any of the contract's layouts."""
    out = set()
    for case in spec.shape_cases():
        forms = [case, case[:-1]] if spec.can_squeeze and case and case[-1] == 1 else [case]
        for form in forms:
            for variant in contract.layout_variants.by_name.values():
                out.add(len(variant.layout_of(name).storage_shape(tuple(f"d{i}" for i in range(len(form))))))
    return out


def scalar_values(spec):
    """What a scalar parameter is tried with: what the contract lists and its default, else one value of its kind."""
    out = list(spec.values or ())
    if spec.default is not None:
        out.append(spec.default)
    kind = spec.dtype.value
    if not out and kind == "bool":
        out = [False, True]
    if not out and spec.interval is not None:
        lo, hi = spec.interval
        out = [int(lo) if kind.startswith(("int", "uint")) else (lo + hi) / 2]
    if not out:
        out = [1 if kind.startswith(("int", "uint")) else 1e-6]
    if spec.present_when is not None:
        out = [None, *out]
    return list(dict.fromkeys(out))


class Contract:
    """One contract of the tree with AKLR's own key function for it."""

    def __init__(self, contract):
        from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator

        self.contract = contract
        self.codec = FastKeyCodec.from_contract(contract)
        self.made_key = FastKeyFnGenerator(self.codec, None).generate()
        specs = contract.tensors()
        self.inputs = {n: specs[n] for n in contract.inputs if n in specs}
        self.outputs = {n: specs[n] for n in contract.outputs}
        self.needed = [n for n, s in self.inputs.items() if s.present_when is None]
        self.ranks = {n: ranks_of(contract, n, s) for n, s in specs.items()}
        self.table = {}  # {formats carried: (DispatchTable or None, schema count, {schema path: name})}
        # a parameter a layout variant is told by ({name: [its default, the other values]}): no tensor shows which
        defaults = {p.name: p.default for p in contract.api_params}
        self.named_layouts = {}
        for variant in contract.layout_variants.by_name.values():
            for fact in variant.detect_facts:
                if fact.location == "arg" and fact.name in defaults:
                    values = self.named_layouts.setdefault(fact.name, [defaults[fact.name]])
                    if fact.expected_value not in values:
                        values.append(fact.expected_value)
        # what a layout variant reads off the tensor object itself (a weight marked as shuffled): a sample records no
        # such mark, so the call is asked unmarked and with the marks of each variant
        self.marks = [{}]
        for variant in contract.layout_variants.by_name.values():
            marks = {f.name: f.expected_value for f in variant.detect_facts if f.location == "tensor_attr"}
            if marks and marks not in self.marks:
                self.marks.append(marks)

    def key_of(self, call):
        """AKLR's key of the call, None where its key function declines; ValueError where the key is outside the
        contract's Domain. The key function runs only the constraints that read an any_size axis: the rest are in the
        Domain, and no kernel serves a Point outside it (FastKeyCodec.to_fast_key refuses one)."""
        key = self.made_key(call)
        if key is not None:
            point = self.codec.to_point(key)
            if not self.contract.domain.contains(point):
                axes = ", ".join(f"{name}={value}" for name, value in point.axes.items())
                raise ValueError(f"outside the contract's Domain: {axes}")
        return key

    def takes(self, name, tensor):
        return (
            tensor["dtype"] in self.codec.primary_storage_dtypes[name]
            and len(tensor["dims"]) in self.ranks[name]
        )

    def assignments(self, given):
        """({parameter: index into ``given``}, how many on outputs) for every way to give the tensors: inputs first,
        what is left over to outputs."""
        fits = {
            n: [i for i, t in enumerate(given) if self.takes(n, t)] for n in (*self.inputs, *self.outputs)
        }
        names = list(self.inputs)

        def outputs(left, bound, count):
            if not left:
                yield bound, count
                return
            first, rest = left[0], left[1:]
            for n in self.outputs:
                if n not in bound and first in fits[n]:
                    yield from outputs(rest, bound | {n: first}, count + 1)
            if given[first]["spare"]:
                yield from outputs(rest, bound, count)

        def inputs(k, used, bound):
            if k == len(names):
                yield from outputs([i for i in range(len(given)) if i not in used], bound, 0)
                return
            for i in fits[names[k]]:
                if i not in used:
                    yield from inputs(k + 1, used | {i}, bound | {names[k]: i})
            if names[k] not in self.needed:
                yield from inputs(k + 1, used, bound)

        return inputs(0, frozenset(), {})

    def made_outputs(self, call, attrs):
        """Every way to give the outputs a caller must pass and the sample did not: shapes by the axes the inputs hold."""
        from aklr.core.contract import expr
        from aklr.core.contract.fastkey import FastKeyCodec  # noqa: F401  (imports torch first)
        from aklr.core.contract.semantics import torch_dtypes

        c = self.contract
        symbols = dict(attrs)
        for name, spec in self.inputs.items():
            tensor = call.get(name)
            if tensor is None:
                continue
            for case in spec.shape_cases(attrs):
                if len(case) != tensor.dim():
                    continue
                for place, (axis, size) in enumerate(zip(case, tensor.shape)):
                    if isinstance(axis, str) and axis in c.axes:
                        packed = name in self.codec.packed_tensors and place == len(case) - 1
                        symbols.setdefault(axis, size * 2 if packed else size)
        for name, axis in c.axes.items():
            if axis.kind == "derived":
                try:
                    symbols[name] = expr.compile(axis.expr)[0](symbols)
                except (KeyError, TypeError, ArithmeticError, expr.ExprError):
                    pass
        missing = [o for o in c.required_outputs if o in self.outputs and call.get(o) is None]
        choices = []
        for name in missing:
            found = []
            for case in self.outputs[name].shape_cases(attrs):
                try:
                    dims = [
                        d
                        if isinstance(d, int)
                        else symbols[d]
                        if d in symbols
                        else expr.compile(d)[0](symbols)
                        for d in case
                    ]
                except (KeyError, TypeError, ArithmeticError, expr.ExprError):
                    continue
                if name in self.codec.packed_tensors:
                    dims[-1] //= 2
                found += [(dims, torch_dtypes(d)[0]) for d in c.dtypes_of(name)]
            if not found:
                return
            choices.append(found)
        for picked in itertools.product(*choices):
            yield dict(zip(missing, picked))

    def bindings(self, given, stand, every_value=False):
        """(the bindings AKLR's key function takes, whether the ways ran past LIMIT). Of those, only the ones that leave
        the fewest sampled tensors on outputs and then set the fewest parameters away from their defaults: what the
        sample does not show is left as a call that does not pass it would have it.

        ``every_value``: an attr or a scalar the caller passes is not in a sample of tensors, so none of its values is
        ruled out for being away from the default; the ones nearest the defaults come first."""
        from aklr.core.contract.semantics import torch_dtypes

        c = self.contract
        tensors = self.inputs | self.outputs
        # a parameter the sample does not show has the value a call that leaves it out gives it
        api = {p.name: p.default for p in c.api_params}
        params = {name: [default] for name, default in api.items() if name not in tensors}
        for name, a in c.attrs.items():
            if a.param_name is not None:
                params[a.param_name] = list(
                    dict.fromkeys([*a.values, *([None] if a.default is not None else [])])
                )
        for name, spec in c.inputs.items():
            if name not in tensors:
                params[name] = scalar_values(spec)
        for name, spec in self.outputs.items():
            if spec.dtype.param_name is not None:
                params[spec.dtype.param_name] = [None, *[torch_dtypes(d)[0] for d in c.dtypes_of(name)]]
        defaults = {a.param_name: a.default for a in c.attrs.values() if a.param_name is not None}
        defaults |= {n: s.default for n, s in c.inputs.items() if n not in tensors}
        defaults |= {
            s.dtype.param_name: None for s in self.outputs.values() if s.dtype.param_name is not None
        }

        unseen = {a.param_name: (name, a.default) for name, a in c.attrs.items() if a.param_name is not None}
        unseen |= {n: (n, s.default) for n, s in c.inputs.items() if n not in tensors}
        layouts = {n: v for n, v in self.named_layouts.items() if n not in tensors and n not in unseen}
        params |= {n: list(v) for n, v in layouts.items()}
        defaults |= {n: api[n] for n in layouts}
        unseen |= {n: (n, api[n]) for n in layouts}
        free = set(unseen) if every_value else set()

        def cost(chosen):
            away = [n for n, v in chosen.items() if n in defaults and v is not None and v != defaults[n]]
            return sum(n not in free for n in away), sum(n in free for n in away)

        found, tried, fewest = [], 0, None
        ways = list(itertools.islice(self.assignments(given), LIMIT + 1))
        cut = len(ways) > LIMIT
        for where, on_outputs in sorted(ways[:LIMIT], key=lambda x: x[1]):
            if fewest is not None and on_outputs > fewest:
                break  # a binding that leaves the tensors on the inputs outranks one that puts more on outputs
            forms = itertools.product(*[given[i]["forms"] for i in where.values()])
            for held, combo in itertools.product(forms, itertools.product(*params.values())):
                chosen = dict(zip(params, combo))
                call = {p.name: chosen.get(p.name) for p in c.api_params}
                for (name, i), (dims, strides, _) in zip(where.items(), held):
                    call[name] = stand.make(dims, given[i]["dtype"], strides)
                attrs = {
                    n: (
                        a.default
                        if a.param_name is not None and chosen[a.param_name] is None
                        else chosen[a.param_name]
                        if a.param_name is not None
                        else any(s.present_when == n and t in where for t, s in self.inputs.items())
                    )
                    for n, a in c.attrs.items()
                }
                for made in self.made_outputs(call, attrs):
                    tried += 1
                    if tried > LIMIT:
                        return cheapest(found), True
                    full = dict(call)
                    for name, (dims, dtype) in made.items():
                        full[name] = stand.make(dims, dtype)
                    for marks in self.marks:
                        key = self.marked_key(full, marks)
                        if key is not None:
                            fewest = on_outputs
                            rank = cost(chosen)
                            turned = [given[i]["at"] for i, (_, _, t) in zip(where.values(), held) if t]
                            not_seen = {
                                name: {
                                    "value": str(attrs[name] if name in c.attrs else chosen[param]),
                                    "default": str(default),
                                }
                                for param, (name, default) in unseen.items()
                                # a layout named by an argument is said even where only one value is taken
                                if len(params[param]) > 1
                                and (param in free or (param in layouts and chosen[param] != default))
                            }
                            found.append(
                                (
                                    rank,
                                    (
                                        key,
                                        {given[i]["at"]: n for n, i in where.items()},
                                        turned,
                                        attrs,
                                        marks,
                                        not_seen,
                                    ),
                                )
                            )
        return cheapest(found), cut

    def marked_key(self, call, marks):
        """The key of a call whose tensors carry ``marks`` ({"tensor.attribute": value}); None where AKLR takes no key,
        or the call has not the tensor a mark names."""
        put = []
        try:
            for at, value in marks.items():
                name, _, attr = at.partition(".")
                tensor = call.get(name)
                if tensor is None:
                    return None
                try:
                    setattr(tensor, attr, value)
                except AttributeError:  # the tensor's own property (ndim): it has the value or it has not
                    if getattr(tensor, attr) != value:
                        return None
                else:
                    put.append((tensor, attr))
            return self.key_of(call)
        except (LookupError, TypeError, ValueError, ArithmeticError, RuntimeError):
            return None
        finally:
            for tensor, attr in put:
                delattr(tensor, attr)


def cheapest(found):
    """Of [((cost, order), binding)], the bindings of the lowest cost, in order."""
    low = min((rank[0] for rank, _ in found), default=0)
    return [binding for rank, binding in sorted(found, key=lambda x: x[0][1]) if rank[0] == low]


class Tree:
    """The contracts of the imported tree, and the Points its schemas have."""

    def __init__(self):
        from aklr.core.contract.registry import ContractRegistry

        self.registry = ContractRegistry.default()
        self.contracts, self.unreadable = [], []
        for c in self.registry.contracts():
            try:
                self.contracts.append(Contract(c))
            except (
                Exception
            ) as error:  # one contract AKLR cannot build a key function for does not stop the rest
                self.unreadable.append(f"{c.contract_id}: {type(error).__name__}")
        self.schemas = {}

    def schemas_of(self, held):
        package = held.contract.op_package
        if package not in self.schemas:
            self.schemas[package] = self.registry.read_schemas(package)
        passed, errors = self.schemas[package]
        return [(p, s) for p, s in passed if s.contract_id == held.contract.contract_id], len(errors)

    def point(self, held, key, carried, formats):
        """What the dispatch table of the tree's schemas has at this key, the schemas that work in a reduced number
        format the call does not carry left out."""
        from aklr.core.platform.env import DEFAULT_MIN_SPEEDUP
        from aklr.core.runtime.dispatch._dispatcher import DispatchTable

        if carried not in held.table:
            every, broken = self.schemas_of(held)
            kept = [
                (p, s)
                for p, s in every
                if not formats(
                    [
                        held.contract.contract_id.split("@")[0],
                        s.name,
                        *[d.value for n in s.tensors() for d in s.dtypes_of(n)],
                    ]
                )
                - set(carried)
            ]
            table = DispatchTable.from_schemas(
                held.contract,
                None,
                [(s, str(p), s.workloads) for p, s in kept],
                min_speedup=DEFAULT_MIN_SPEEDUP,
            )
            held.table[carried] = table, len(every) - len(kept), {str(p): s.name for p, s in kept}, broken
        table, dropped, names, broken = held.table[carried]
        match = table.match_key(key)
        if match in table.runnables:
            path = table.runnables[match]
            return {"status": "usable", "schema": path, "name": names[path]}
        if match in table.fallback_reasons:
            return {"status": table.fallback_reasons[match].value}
        if table.runnables or table.fallback_reasons:
            return {"status": "no_workload"}
        return {
            "status": "no_point_same_precision" if dropped else "schema_unreadable" if broken else "no_schema"
        }

    def ask(self, request, formats):
        given = []
        for at, a in enumerate(request["args"]):
            dims = a.get("dims")
            if not dims or not all(isinstance(x, int) for x in dims) or 0 in dims:
                continue
            dtype = torch_dtype(a.get("dtype"))
            if dtype is None:
                return {"unread": f"argument {at} has a dtype torch has no name for: {a.get('dtype')}"}
            strides = a.get("strides")
            strides = strides if strides and all(isinstance(x, int) for x in strides) else None
            given.append(
                {
                    "at": at,
                    "dims": dims,
                    "dtype": dtype,
                    "forms": forms_of(dims, strides),
                    "spare": all(x == 1 for x in dims),
                }
            )
        if not any(not t["spare"] for t in given):
            return {"unread": "no tensor with a shape was sampled"}
        stand, carried = Stand(), frozenset(request.get("carried", ()))
        taken, skipped = [], []
        for held in self.contracts:
            # what AKLR's key function would refuse for certain: an input it must have that no sampled tensor can be,
            # or a sampled tensor no parameter of it can be
            if not all(any(held.takes(n, t) for t in given) for n in held.needed):
                continue
            if not all(
                t["spare"] or any(held.takes(n, t) for n in (*held.inputs, *held.outputs)) for t in given
            ):
                continue
            try:
                found, truncated = held.bindings(given, stand, request.get("every_value", False))
            except Exception as error:  # whether it takes the call is then not known, and the answer says so
                skipped.append(f"{held.contract.contract_id}: {type(error).__name__}: {error}"[:200])
                continue
            if not found and not truncated:
                continue
            seen = {}
            for key, mapping, turned, attrs, marks, not_seen in found:
                point = held.codec.to_point(key)
                one = seen.setdefault(
                    str(held.codec.match_key(key)),
                    {
                        "axes": {k: v for k, v in point.axes.items() if v is not None},
                        "mappings": [],
                        "attrs": {k: str(v) for k, v in attrs.items()},
                        "tensor_attrs": marks,
                        "not_in_sample": not_seen,
                        "point": self.point(held, key, carried, formats),
                    },
                )
                if (held_as := {"params": mapping, "transposed": turned}) not in one["mappings"]:
                    one["mappings"].append(held_as)
            taken.append(
                {
                    "contract_id": held.contract.contract_id,
                    "points": list(seen.values()),
                    "truncated": truncated,
                    "axes": list(held.contract.domain.axes),
                }
            )
        return {"taken": taken, "contracts": len(self.contracts), "skipped": [*skipped, *self.unreadable]}


def declared(tree, contracts):
    """{contract name: (its contract.py under the tree, the line naming it)}."""
    from aklr.core.contract import locate

    out = {}
    for held in contracts:
        name = held.contract.contract_id.split("@")[0]
        path = Path(locate.op_module(held.contract.op_package, "contract").__file__).resolve()
        lines = path.read_text(errors="ignore").split("\n")
        line = next((n for n, text in enumerate(lines, 1) if f'"{name}@' in text or f'"{name}"' in text), 1)
        out[name] = (str(path.relative_to(tree)), line)
    return out


def main():
    tree, here = sys.argv[1], sys.argv[2]
    sys.path.insert(0, tree)
    sys.path.append(here)
    answers, sys.stdout = sys.stdout, sys.stderr  # whatever the tree prints is not an answer
    from fit import formats

    try:
        held = Tree()
    except Exception as error:
        answers.write(json.dumps({"failed": f"{type(error).__name__}: {error}"[:400]}) + "\n")
        answers.flush()
        return
    answers.write(
        json.dumps(
            {
                "ready": len(held.contracts),
                "unreadable": held.unreadable,
                "declared": declared(Path(tree).resolve(), held.contracts),
            }
        )
        + "\n"
    )
    answers.flush()
    for line in sys.stdin:
        try:
            out = held.ask(json.loads(line), formats)
        except Exception as error:
            out = {"unread": f"{type(error).__name__}: {error}"[:400]}
        answers.write(json.dumps(out) + "\n")
        answers.flush()


if __name__ == "__main__":
    main()
