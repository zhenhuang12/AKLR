"""A made-up evidence pack and sources for the tests of discover/campaign/check, and the answers about them."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.dont_write_bytecode = True
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[3] / "harness/automations/shepherd/scripts/discover/campaign/check"),
)

import check  # noqa: E402

TREE = Path(os.environ.get("AKLR_TREE") or Path(__file__).resolve().parents[3])


CONTRACT = "kimi_k3_moe_front_gemm@1.0"


MODEL = """class Model:
    def forward(self, x, weight):
        return mm(x, weight)

    def reduce(self, x):
        return all_reduce(x)


class Outer:
    def forward(self, x):
        return Model().forward(x, x)
"""


ROUTE = """LIMIT = 8
from aklr.near import ops

def route(x, weight):
    if x.shape[0] % LIMIT != 0:
        return None
    if x.dtype != torch.bfloat16 or x.ndim != 2: return None
    if config.fast and x.shape[1] > 0:
        return None
    return ops.kimi_k3_moe_front_gemm(x, weight)


def other(x):
    return x
"""


HOOK = """def serve(orig, args):
    route(orig, args)
    return orig(*args)


def around(wrapper):
    return serve(wrapper, ())
"""


def frame(file, line, function, package):
    return {"file": "/srv/" + file, "rel": file, "line": line, "function": function, "package": package}


MODEL_FRAME = frame("sgl/model.py", 3, "Model.forward", "sglang")


ROUTE_FRAME = frame("aklr/plugins/sglang/route.py", 4, "route", "aklr")


DISPATCH_FRAME = frame("aklr/core/runtime/dispatch.py", 2, "dispatch", "aklr")


SERVE = frame("aklr/plugins/sglang/hook.py", 2, "serve", "aklr")


AROUND = frame("aklr/plugins/sglang/hook.py", 7, "around", "aklr")


CALLER = frame("sgl/model.py", 6, "reduce", "sglang")


NAMESAKE = frame(
    "sgl/model.py", 11, "Outer.forward", "sglang"
)  # another function called forward in the same file


def tensor(shape, dtype="c10::BFloat16"):
    return {"position": 0, "shape": shape, "dtype": dtype, "stride": None, "value": None}


def item(name, kernel, share, origin, frames, args, ranks=1):
    return {
        "id": name,
        "kernels": [{"name": kernel, "launches": 4}],
        "time": {"ranks": [{"rank": r, "us_per_step": 10.0 * (r + 1), "share": share} for r in range(ranks)]},
        "stacks": [{"frames": frames}],
        "native_args": [{"op": "aten::mm", "args": args}],
        "origin": {"kind": origin},
    }


class World:
    def __init__(self, tmp_path, tree=None, source_check=None, model=MODEL, sampled=None):
        self.tmp = tmp_path
        sg = tmp_path / "sg" / "sgl"
        sg.mkdir(parents=True)
        (sg / "model.py").write_text(model)
        if tree is None:
            tree = tmp_path / "tree"
            (tree / "aklr/plugins/sglang").mkdir(parents=True)
            (tree / "aklr/plugins/sglang/route.py").write_text(ROUTE)
            (tree / "aklr/plugins/sglang/hook.py").write_text(HOOK)
            (tree / "aklr/core/runtime").mkdir(parents=True)
            (tree / "aklr/core/runtime/dispatch.py").write_text("def dispatch(x):\n    return kernel(x)\n")
        x, w = tensor([48, 7168]), tensor([4096, 7168])
        items = [
            item(
                "h01",
                "ours_a8w4(long, int)",
                0.2,
                "aklr_schema",
                [DISPATCH_FRAME, ROUTE_FRAME, MODEL_FRAME],
                [x, w],
            ),
            item("h02", "native_mm", 0.1, "torch", [MODEL_FRAME], [x, w]),
            item("h04", "handed_back_mm", 0.3, "torch", [ROUTE_FRAME, MODEL_FRAME], [x, w]),
            item(
                "h03",
                "all_reduce_kernel",
                0.05,
                "torch",
                [frame("sgl/model.py", 6, "reduce", "sglang")],
                [x],
                ranks=2,
            ),
        ]
        pack = tmp_path / "pack"
        (pack / "items").mkdir(parents=True)
        for one in items:
            (pack / "items" / f"{one['id']}.json").write_text(json.dumps(one))
        shares = {"h01": 0.2, "h02": 0.1, "h03": 0.05, "h04": 0.3}
        index = {
            "items": [{"id": i, "share": s} for i, s in shares.items()],
            "inputs": {"tree": {"path": str(tree)}, "sources": {"sglang": {"root": str(tmp_path / "sg")}}},
            "source_check": {"sglang": source_check or {"frames": 2, "mismatched": []}},
        }
        (pack / "index.json").write_text(json.dumps(index))
        if sampled:
            (pack / "source_frames.json").write_text(json.dumps(sampled))
        self.pack, self.tree = pack, tree

    def opened(self):
        return check.Pack(self.pack, self.tree)

    def run(self, *answers):
        return check.check(self.opened(), {"items": [copy.deepcopy(a) for a in answers]})

    def one(self, answer):
        return self.run(answer)["items"][0]


def base(verdict, covers, share, **more):
    return {
        "id": "A1",
        "covers": covers,
        "verdict": verdict,
        "share": share,
        "share_of": "GPU kernel time of rank 0",
        "why": "because",
        "evidence": [{"file": "index.json", "at": 1, "says": "the item"}],
    } | more


SITE = {"file": "sgl/model.py", "line": 3, "function": "Model.forward"}


ARGS = [
    {"name": "x", "shape": [48, 7168], "dtype": "bfloat16"},
    {"name": "weight", "shape": [4096, 7168], "dtype": "bfloat16"},
]


DECLINES = {
    "file": "aklr/plugins/sglang/route.py",
    "line": 5,
    "source": "if x.shape[0] % LIMIT != 0:",
    "declines_when": False,
    "values": {"x.shape[0]": 48, "LIMIT": 8},
}


ROUTE_AT = {"file": "aklr/plugins/sglang/route.py", "line": 4, "function": "route"}


TAKEN = base("taken_over", ["h01"], 0.2, call_site=SITE, kernels=["ours_a8w4"])


DECLINED = base(
    "declined",
    ["h04"],
    0.3,
    call_site=SITE,
    args=ARGS,
    takeover={"contract": CONTRACT, "route": ROUTE_AT, "change": "take it"},
    declines=DECLINES,
)


MISSING = base(
    "route_missing",
    ["h02"],
    0.1,
    call_site=SITE,
    args=ARGS,
    takeover={"contract": CONTRACT, "params": {"x": "x", "weight": "weight"}, "change": "attach"},
)


def changed(answer, **at):
    """A copy with "a__b" keys set."""
    out = copy.deepcopy(answer)
    for path, value in at.items():
        *head, tail = path.split("__")
        node = out
        for key in head:
            node = node[key]
        node[tail] = value
    return out


def refused(item_, reason):
    assert item_["verdict"] == "undecided" and any(reason in r for r in item_["rejected_because"]), item_


def kept(item_, verdict):
    assert item_["verdict"] == verdict and "rejected_because" not in item_, item_.get("rejected_because")


def listed(line, function="forward"):
    return {
        "frames": 9,
        "usable": False,
        "mismatched": [{"rel": "sgl/model.py", "line": line, "function": function}],
    }


# a route that handed back is not on the launch stack: only the generic wrapper is, over the function it hooked


def restack(world, name, *stacks, routes=None):
    path = world.pack / "items" / f"{name}.json"
    said = json.loads(path.read_text())
    said["stacks"] = [{"frames": frames} for frames in stacks]
    if routes is not None:
        said["routes"] = routes
    path.write_text(json.dumps(said))


def routed(target, function="route", file="aklr/plugins/sglang/route.py"):
    return [{"file": file, "line": 4, "function": function, "target": [target]}]


# route missing and points missing: AKLR's own binding decides


def binding(tmp_path, **kwargs):
    if not (TREE / "aklr/core").is_dir():
        pytest.fail(f"no AKLR tree at {TREE}: set AKLR_TREE (these tests must not be skipped)")
    return World(tmp_path, tree=TREE, **kwargs)


POINTS = changed(MISSING, verdict="points_missing", covers=["h04"], share=0.3)


# the rest


PASSES = {k: v for k, v in DECLINES.items() if k != "declines_when"} | {"passes_when": False}


FUSED = base(
    "fused_elsewhere",
    ["h02"],
    0.1,
    call_site=SITE,
    args=ARGS,
    fused={
        "file": "aklr/plugins/sglang/route.py",
        "line": 4,
        "route": ROUTE_AT | {"target": "sgl.model.Model.forward"},
        "conditions": [PASSES],
    },
)


def registering(tmp_path, target="sgl.model.Model.forward"):
    """The made-up world, its tree saying what the route hangs on."""
    w = World(tmp_path)
    (tmp_path / "tree/aklr/plugins/sglang/hooks.py").write_text(f'HOOKS = {{"{target}": route}}\n')
    return w


# a new contract, and what computes nothing


def taking(tmp_path, *contracts):
    w = World(tmp_path)
    path = w.pack / "items/h02.json"
    row = {"op": "aten::mm", "taken": [{"contract_id": c, "points": []} for c in contracts]}
    path.write_text(json.dumps(json.loads(path.read_text()) | {"contracts": [row]}))
    return w


WHY_NOT = {"why": "it divides by a scale", "file": "aklr/plugins/sglang/route.py", "line": 4}


def moved(tmp_path, kernel, *ops):
    w = World(tmp_path)
    path = w.pack / "items/h02.json"
    said = json.loads(path.read_text())
    native = [{"op": op, "args": said["native_args"][0]["args"]} for op in ops]
    path.write_text(json.dumps(said | {"kernels": [{"name": kernel, "launches": 4}], "native_args": native}))
    return w.one(base("copy_only", ["h02"], 0.1, call_site=SITE))


FILL = "void at::native::vectorized_elementwise_kernel<4, at::native::FillFunctor<int>, char*>(int)"


COPY = "void at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(...)>"


STORE = "the_engines_cache_write(int)"


LINE = {
    "file": "sgl/model.py",
    "line": 3,
    "source": "return mm(x, weight)",
    "says": "rows are stored as they are",
}


def carried(tmp_path, moves, *dtypes, kernel=STORE):
    w = World(tmp_path)
    path = w.pack / "items/h02.json"
    one = json.loads(path.read_text())
    one["kernels"] = [{"name": kernel}]
    args = [{"shape": [48, 512], "dtype": d, "stride": None} for d in dtypes]
    one["native_args"] = [{"op": "aten::copy_" if kernel == COPY else "engine::store", "args": args}]
    path.write_text(json.dumps(one))
    return w.one(base("copy_only", ["h02"], 0.1, call_site=SITE) | ({"moves": moves} if moves else {}))


# whether it may be handed out, apart from the verdict

TOLD = {
    "cost": "one route, no kernel",
    "risk": "the order of a sum",
    "not_served_because": {"says": "no route hangs here", "file": "sgl/model.py", "line": 3},
    "numerics": {
        "native": {"says": "sums in fp32, rounds once to bf16", "file": "sgl/model.py", "line": 3},
        "aklr": {
            "says": "sums in fp32, rounds once to bf16",
            "file": "aklr/plugins/sglang/route.py",
            "line": 4,
        },
        "same": True,
    },
}


# every verdict that names a call site and arguments is held to the sample

NEW = base("new_contract", ["h02"], 0.1, call_site=SITE, args=ARGS, missing="searched aklr/plugins for it")


# a line read for what it says

GATED = """

def gated(
    x,
    emit=False,
):
    if not (x.ndim == 2 and emit):
        return None
    n = x.shape[0]
    if not 17 <= n <= 64:
        return None
    half = n
    dense_ok=not emit,
    n = counted(x)
    m = x.shape[0]
    k = m * 1
    m = counted(x)


def shaped(q, x):
    b, s, heads, d = q.shape
    rows, width = x.shape[:2]
    wide = int(q.size(1)) * 2
    chunks = q.numel() // 64
    first, second = q.size(0), q.shape[1]
    odd = len(x)
    out = b * wide
    total = b * s
    total = total // 2
    lost = gone * 2
    u, v = counted(x)
    c, d = other.shape
    e, f = q.shape
"""


def gated(tmp_path):
    w = World(tmp_path)
    (tmp_path / "tree/aklr/plugins/sglang/route.py").write_text(ROUTE + GATED)
    return w


def line_of(text):
    [found] = [n for n, t in enumerate((ROUTE + GATED).splitlines(), 1) if t.strip() == text]
    return found


def condition(source, **more):
    said = {"file": "aklr/plugins/sglang/route.py", "line": line_of(source), "source": source} | more
    return changed(DECLINED, declines=said)


def derived(expr="x.shape[0]", at="n = x.shape[0]", when=False, **more):
    said = {"derived": {"n": {"expr": expr, "line": line_of(at)}}, "declines_when": when} | more
    return condition("if not 17 <= n <= 64:", **said)


def written(line, name, known=None):
    text = ROUTE + GATED
    args = {a["name"]: a for a in SHAPED}
    number = line_of(line)
    node = check.assigns(text, name, number, number)

    def earlier(other, line):
        return next(
            (n for n in reversed(check.assignments(text, other, number)) if n.end_lineno < line), None
        )

    return check.as_written(node, name, args, known or {}, earlier)


SHAPED = [
    {"name": "q", "shape": [240, 64, 512, 3], "dtype": "bfloat16"},
    {"name": "x", "shape": [48, 9, 2], "dtype": "bfloat16"},
]


# the shape the contract is asked with after the route reshapes

FLAT = (
    MODEL
    + """

def flat(x):
    y = x.to(torch.float8).view(torch.float8, -1)
    return x.view(-1, x.shape[-1])


def words(x, other, device):
    a = x.view(torch.int32).flatten(0, 1)
    b = x.float().view(torch.int32).flatten(0, 1)
    c = x.to(torch.int32).flatten(0, 1)
    d = x.to(device).view(dtype=torch.int32).flatten(0, 1)
    e = x.view(torch.int32)
    f = x.view(torch.uint8).view(torch.int32).flatten(0, 1)
    g = x.view(torch.int32).flatten(0, 1), other.view(torch.uint8)
    h = x.view(torch.int32).to(torch.float32).flatten(0, 1)
    i = x.view(torch.int32).flatten(0, 1) + other.float()
    j = x.view(torch.int32).to(dtype=torch.float32).flatten(0, 1)
    return a
"""
)


AS_WORDS = "a = x.view(torch.int32).flatten(0, 1)"


def viewed(tmp_path, view=(48, 7168), at="return x.view(-1, x.shape[-1])", **more):
    w = binding(tmp_path, model=FLAT)
    path = w.pack / "items/h02.json"
    said = json.loads(path.read_text())
    said["native_args"][0]["args"][0]["shape"] = [2, 24, 7168]
    path.write_text(json.dumps(said))
    [line] = [n for n, t in enumerate(FLAT.splitlines(), 1) if t.strip() == at]
    spec = {"arg": "x", "view": list(view), "file": "sgl/model.py", "at": line} | more
    args = [ARGS[0] | {"shape": [2, 24, 7168]}, ARGS[1]]
    return w.one(changed(MISSING, args=args, takeover__params={"x": spec, "weight": "weight"}))


def reshaped(tmp_path, at, view=(48, 3584), shape=(2, 24, 7168), was="bfloat16", **more):
    """What ``as_viewed`` makes of a line, asked by itself: the contract of the fixture takes no int32."""
    w = World(tmp_path, model=FLAT)
    [line] = [n for n, t in enumerate(FLAT.splitlines(), 1) if t.strip() == at]
    said = {"arg": "x", "view": list(view), "file": "sgl/model.py", "at": line} | more
    return check.as_viewed(w.opened(), {}, said, list(shape), was)


# whether wiring alone serves


def ready(**more):
    return changed(MISSING, after_wiring="ready", **more)


def points(monkeypatch, *held):
    monkeypatch.setattr(check, "statuses", lambda pack, answer, unstated=None: list(held))


def codec_contract(key_of):
    codec = SimpleNamespace(param_name="codec", values=("int6", "bf16"), default="int6")
    contract = SimpleNamespace(attrs={"codec": codec, "seen": SimpleNamespace(param_name=None)}, inputs={})
    return SimpleNamespace(contract=contract, inputs={}, outputs={}, key_of=key_of)


def asking(statuses):
    def asked(pack, answer, spread=None):
        spread["open"]["codec"] = "int6"
        spread["statuses"] = [] if "codec" in spread["fixed"] else [((("codec", v),), s) for v, s in statuses]
        return ["usable"]

    return asked


def wired(tmp_path, monkeypatch, statuses, asked=(), **params):
    monkeypatch.setattr(check, "statuses", asking(statuses))
    takeover = {"takeover__params": {"x": "x"} | params}
    w = World(tmp_path)
    taken = [{"contract_id": CONTRACT, "points": list(asked)}]
    for path in (w.pack / "items").glob("*.json"):
        path.write_text(json.dumps(json.loads(path.read_text()) | {"contracts": [{"taken": taken}]}))
    got = w.one(changed(DECLINED, after_wiring="ready", **takeover))
    kept(got, "declined")
    return got


# args the pack did not take, read off the sampled events


def traced(tmp_path, at, kernels=("native_mm",), name="t.json"):
    w = World(tmp_path)
    lane = {"pid": 1, "tid": 1}
    shapes = {"Input Dims": [[9, 9], [], [3]], "Input type": ["c10::BFloat16", "Scalar", "unsigned char"]}
    events = [
        {
            "cat": "cpu_op",
            "name": "kernel_shapes::k",
            "ts": 0,
            "dur": 100,
            "args": {"External id": "7"} | shapes,
        }
    ]
    events += [
        {"cat": "cpu_op", "name": "other", "ts": 200, "dur": 10, "args": {"External id": "8"} | shapes}
    ]
    for n, kernel in enumerate(kernels):
        events.append({"cat": "cuda_runtime", "ts": 10 + n, "args": {"correlation": 5 + n}})
        events.append({"cat": "kernel", "name": kernel, "args": {"correlation": 5 + n}})
    events.append(
        {"cat": "cuda_runtime", "ts": 205, "args": {"correlation": 90, "kernel": "ours_a8w4(long, int)"}}
    )
    for event in events:
        event |= lane
    (w.pack / "t.json").write_text(json.dumps({"traceEvents": events}))
    index = json.loads((w.pack / "index.json").read_text())
    index["inputs"]["traces"] = [{"path": str(w.pack / "t.json")}]
    (w.pack / "index.json").write_text(json.dumps(index))
    fused = base("new_contract", ["h02"], 0.1, call_site=SITE, missing="searched")
    args = [
        {"name": "x", "shape": [9, 9], "dtype": "bfloat16"},
        {"name": "s", "shape": [3], "dtype": "uint8"},
    ]
    evidence = [{"file": name, "at": at, "says": "the event"}]
    return w.one(
        fused | {"args": args, "evidence": evidence + [{"file": "index.json", "at": 1, "says": "x"}]}
    )


def nested(tmp_path, at):
    """An op around two launches: one of the item's own, one of another kernel inside an op of its own. Each
    launch has its mark before it, and every event carries a shape of its own."""
    w = World(tmp_path)
    lane = {"pid": 1, "tid": 1}
    events, launches = [], [(5, 50, "native_mm"), (6, 90, "another_kernel")]
    for number, name, ts, dur in [
        ("1", "launcher_shapes::outer", 0, 200),
        ("2", "kernel_shapes::native_mm", 10, 5),
        ("3", "launcher_shapes::other", 60, 50),
        ("4", "kernel_shapes::another_kernel", 70, 5),
        ("5", "kernel_shapes::native_mm", 120, 5),
        ("6", "launcher_shapes::above", -10, 250),
        ("7", "not_a_mark::native_mm", 20, 5),
        ("8", "kernel_shapes::another_kernel", 30, 5),
    ]:
        shapes = {"Input Dims": [[int(number), 9]], "Input type": ["c10::BFloat16"]}
        events.append(
            {"cat": "cpu_op", "name": name, "ts": ts, "dur": dur, "args": {"External id": number} | shapes}
        )
    for correlation, ts, kernel in launches:
        events.append({"cat": "cuda_runtime", "ts": ts, "args": {"correlation": correlation}})
        events.append({"cat": "kernel", "name": kernel, "args": {"correlation": correlation}})
    for event in events:
        event |= lane
    (w.pack / "t.json").write_text(json.dumps({"traceEvents": events}))
    index = json.loads((w.pack / "index.json").read_text())
    index["inputs"]["traces"] = [{"path": str(w.pack / "t.json")}]
    (w.pack / "index.json").write_text(json.dumps(index))
    number, _, size = at.partition("=")
    fused = base("new_contract", ["h02"], 0.1, call_site=SITE, missing="searched")
    args = [{"name": "x", "shape": [int(size or number.split()[-1]), 9], "dtype": "bfloat16"}]
    evidence = [
        {"file": "t.json", "at": number, "says": "the event"},
        {"file": "index.json", "at": 1, "says": "x"},
    ]
    return w.one(fused | {"args": args, "evidence": evidence})


# the parameters are asked with as written


def matrices(tmp_path, b="weight.T", **flags):
    """A call of the gemm contract. The sample saw ``weight.T``: a view of the weight, its strides turned."""
    w = binding(tmp_path)
    path = w.pack / "items/h02.json"
    said = json.loads(path.read_text())
    sampled = said["native_args"][0]["args"]
    sampled[0] |= {"shape": [48, 5120], "stride": [5120, 1]}
    sampled[1] |= {"shape": [5120, 1024], "stride": [1, 5120]}
    path.write_text(json.dumps(said))
    args = [
        {"name": "a", "shape": [48, 5120], "dtype": "bfloat16"},
        {"name": "weight.T", "shape": [5120, 1024], "dtype": "bfloat16"},
        {"name": "weight", "shape": [1024, 5120], "dtype": "bfloat16"},
    ]
    params = {"a": "a", "b": b} | flags
    answer = changed(MISSING, args=args, takeover__contract="gemm@1.0", takeover__params=params)
    return w.opened(), answer


# the plugin rule

PLUGGED = (
    MODEL
    + """
from aiter.ops import thing, other


def only(x):
    return thing(x)


def more(x):
    return thing(x) + x.sum()


def twice(x):
    return other(thing(x))


class Layer:
    def forward(self, x):
        return thing(x)
"""
)


def plugged(tmp_path, function, at="return thing(x)", **more):
    w = World(tmp_path, model=PLUGGED)
    lines = PLUGGED.splitlines()
    start = next(
        n for n, t in enumerate(lines, 1) if t.startswith(("def " + function, "class " + function[:5]))
    )
    line = next(n for n, t in enumerate(lines, 1) if n > start and t.strip() == at)
    site = {"file": "sgl/model.py", "line": line, "function": function}
    answer = changed(MISSING, call_site=site, covers=["h02"]) | more
    return check.plugin_rule(w.opened(), answer)


PAGES = ([840, 256, 584], [149760, 584, 1])  # 256 bytes between a page and the next


def strided(stated, view=(840, 256, 1, 584), records=None, new="uint8"):
    records = [PAGES[1]] if records is None else records
    return check.viewed_stride(records, PAGES[0], "uint8", list(view), new, stated)


# AKLR's generated key function runs only the constraints that read an any_size axis. The rest are in the contract's
# Domain, and no kernel is served outside it: a key alone does not say that the contract takes a call.

FLASH_MLA = "flash_mla_with_kvcache@1.0"


MOE_FINALIZE = "muse_spark_moe_finalize@1.0"


def real_contract(tmp_path, contract_id):
    """(aklr_bind's Contract, stand tensors) for one contract of the real tree, imported as the checker imports it."""
    next(check.bound(binding(tmp_path).opened(), MISSING))
    from aklr.core.contract.registry import ContractRegistry

    [contract] = [c for c in ContractRegistry.default().contracts() if c.contract_id == contract_id]
    aklr_bind = sys.modules["aklr_bind"]
    return aklr_bind.Contract(contract), aklr_bind.Stand()


def sparse_decode(held, stand, heads):
    """flash_mla_with_kvcache over sglang's padded dsv4 pool: 2 rows of ``heads`` query heads, 128 indices each."""
    import torch

    page = 256
    return {p.name: None for p in held.contract.api_params} | {
        "q": stand.make((2, 1, heads, 512), torch.bfloat16),
        "kv_cache": stand.make(
            (8, page, 1, 584), torch.uint8, ((page * 584 + 575) // 576 * 576, 584, 584, 1)
        ),
        "sparse_indices": stand.make((2, 1, 128), torch.int32),
        "kv_cache_format": "dsv4_fp8",
        "kv_cache_layout": "padded_pages",
        "return_lse": True,
        "causal": False,
        "sm_scale": 0.5,
        "kv_scale": 1.0,
    }


def finalize(held, stand, rows, experts):
    import torch

    return {p.name: None for p in held.contract.api_params} | {
        "routed": stand.make((rows, 8, 2048), torch.bfloat16),
        "topk_weights": stand.make((rows, 8), torch.float32),
        "topk_ids": stand.make((rows, 8), torch.int32),
        "expert_mask": stand.make((experts,), torch.int32),
        "norm_weight": stand.make((2048,), torch.bfloat16),
        "ep_size": 8,
        "eps": 1e-8,
        "gain_center": 1.0,
    }


def finalize_answer(experts):
    shapes = {
        "routed": ([9, 8, 2048], "bfloat16"),
        "topk_weights": ([9, 8], "float32"),
        "topk_ids": ([9, 8], "int32"),
        "expert_mask": ([experts], "int32"),
        "norm_weight": ([2048], "bfloat16"),
    }
    return changed(
        MISSING,
        args=[{"name": n, "shape": s, "dtype": d} for n, (s, d) in shapes.items()],
        takeover__contract=MOE_FINALIZE,
        takeover__params={n: n for n in shapes}
        | {"ep_size": {"value": 8}, "eps": {"value": 1e-8}, "gain_center": {"value": 1.0}},
    )


# the plugin rule from what the sampled calls ran, where the source cannot tell


def ran(low_high_entries, low_high_beside, launches=(1, 9), **more):
    (a, b), (c, d) = low_high_entries, low_high_beside
    return {
        "file": "sgl/model.py",
        "function": "Model.forward",
        "def_line": 2,
        "calls": 16,
        "launches": {"min": launches[0], "max": launches[1]},
        "aiter_entries": {"min": a, "max": b, "functions": []},
        "outside_aiter": {"min": c, "max": d, "kernels": []},
    } | more


# a wired route: the call site's own, asking for the claimed contract

NAME = CONTRACT.split("@")[0]


HANGS = routed("sgl.model.Model.forward")[0] | {"ops_called": {NAME: {}}}


WIRED = changed(POINTS, takeover__route=ROUTE_AT)


OPENING = frame("aiter/plugin/__init__.py", 5, "_dispatch", "aiter")


def attached(tmp_path, monkeypatch, *frames, route=HANGS):
    """The made-up tree has no contracts, so what the binding says is left to the tests of a real one."""
    asked = tuple(claim for claim in check.CLAIMS["points_missing"] if claim is not check.contract_takes)
    monkeypatch.setitem(check.CLAIMS, "points_missing", asked)
    w = World(tmp_path)
    restack(w, "h04", list(frames or (MODEL_FRAME, SERVE, AROUND)), routes=[route] if route else [])
    return w


AITER_SOURCE = """from aiter.plugin import route as _route


@_route(op="gemm_a16w16")
def opened(a, b):
    return a @ b


@cached(op="gemm_a16w16")
def closed(a, b):
    return a @ b
"""


def call_of(events, x, w=(4096, 7168), dtype="c10::BFloat16", op="aten::mm"):
    shapes = [None if t is None else list(t) for t in (x, w)]
    args = [{"shape": t, "dtype": None if t is None else dtype, "stride": None} for t in shapes]
    return {"op": op, "events": events, "args": args}


NORMAL = {
    "id": "Q",
    "verdict": "route_missing",
    "covers": ["h1", "h2"],
    "share": 0.3,
    "call_site": SITE,
    "why": "no route",
    "args": [
        {"name": "x", "shape": [48, 7168], "dtype": "bfloat16"},
        {"name": "w", "shape": [4096, 7168], "dtype": "bfloat16"},
    ],
    "takeover": {"contract": CONTRACT, "params": {"a": "x", "b": "w", "trans_b": True}},
}


def split(monkeypatch, items, answer=NORMAL, most=1024):
    """The answers left of one whose contract takes up to ``most`` rows and needs a weight."""

    def bound(pack, asked, spread=None, as_written=False):
        held = {a["name"]: a["shape"] for a in asked["args"]}
        named = {v.get("arg") if isinstance(v, dict) else v for v in asked["takeover"]["params"].values()}
        if "w" not in named or held["x"][0] > most:
            raise check.NotTaken("too many rows, or no weight")
        yield "contract", "key"

    monkeypatch.setattr(check, "bound", bound)
    pack = SimpleNamespace(
        items={i: {"native_args": calls} for i, calls in items.items()}, shares={"h1": 0.2, "h2": 0.1}
    )
    return check.only_what_is_taken(pack, dict(answer))


def mover(*ops, dtypes=("c10::BFloat16", "c10::BFloat16")):
    args = [{"shape": [48, 512], "dtype": dtype, "stride": None} for dtype in dtypes]
    calls = [{"op": op, "args": args} for op in ops or ("aten::copy_",)]
    return {"kernels": [{"name": "void at::native::direct_copy_kernel(int)"}], "native_args": calls}


FUSED_STEP = {
    "id": "Q",
    "verdict": "new_contract",
    "covers": ["h1", "h2"],
    "share": 0.3,
    "call_site": SITE,
    "why": "one step",
    "missing": "a contract of both",
}


def parted(first, second):
    pack = SimpleNamespace(items={"h1": first, "h2": second}, shares={"h1": 0.2, "h2": 0.1})
    return check.copies_apart(pack, dict(FUSED_STEP))


FAST = DECLINED | {
    "declines": {
        "file": "aklr/plugins/sglang/route.py",
        "line": 8,
        "source": "if config.fast and x.shape[1] > 0:",
        "values": {"config.fast": True, "x.shape[1]": 7168},
        "declines_when": True,
    }
}


CALLS = {"window": 40, "capture": 0, "all": 52}


def record(value=True, calls=CALLS, **changes):
    """What the probe took down of the route's calls: the value of `config.fast` in each, and what the route gave back."""
    group = {
        "caller": "sgl/model.py:3 Model.forward",
        "args": [{"name": "x", "shape": [48, 7168], "dtype": "bfloat16"}],
        "calls": calls,
        "reads": [
            {
                "at": "aklr/plugins/sglang/route.py:8",
                "source": "config.fast",
                "expr": "config.fast",
                "kind": "attribute",
                "values": [{"value": value, "calls": calls}],
                "missing": None,
            }
        ],
        "returned": [{"kind": "fallback", "reason": "OUT_OF_CONTRACT", "calls": calls}],
    }
    group |= changes
    return {
        "file": "aklr/plugins/sglang/route.py",
        "function": "route",
        "line": 4,
        "groups": [group],
    }


def judged(tmp_path, *routes, recorded=True, answer=FAST):
    w = World(tmp_path)
    said = {
        "schema": "aklr-route-attributes/1",
        "recorded": recorded,
        "routes": list(routes),
    }
    (w.pack / "route_attributes.json").write_text(json.dumps(said))
    return w.one(answer)


WEIGHT = {"name": "weight", "shape": [4096, 7168], "dtype": "bfloat16"}


def ended(*lines, kind="fallback", **changes):
    ends = [{"kind": kind, "reason": "OUT_OF_CONTRACT", "calls": CALLS, "at": at} for at in lines]
    return record(returned=ends, reads=[], **changes)


ROUTE_FILE = "aklr/plugins/sglang/route.py"


def neighbour(**changes):
    """Another route asked at the same place with the same tensors: it read nothing on the cited line."""
    return record(reads=[], **changes) | {"function": "other", "line": 13}


OBJECT, TENSOR = {"type": "vllm.x.Kept"}, {"tensor": {"shape": [48, 7168], "dtype": "bfloat16"}}


def judged_by(source, recorded):
    """What a condition comes to with one recorded value of the name `kept`."""
    group = record(recorded)["groups"][0]
    group["reads"][0]["source"] = "kept"
    values = {"kept": check.recorded_value(group, {f"{ROUTE_FILE}:8"}, "kept")}
    return check.value_of(check.condition_of(source, values), values)


PROVIDER = HANGS | {"kind": "provider"}


# asked and declined, or never asked


def asking_another(tmp_path, monkeypatch, *frames):
    """The made-up route asks for other_op; what the binding says is left to the tests of a real tree."""
    for verdict in ("points_missing", "route_missing"):
        asked = tuple(claim for claim in check.CLAIMS[verdict] if claim is not check.contract_takes)
        monkeypatch.setitem(check.CLAIMS, verdict, asked)
    w = World(tmp_path)
    route = tmp_path / "tree/aklr/plugins/sglang/route.py"
    route.write_text(route.read_text().replace(NAME, "other_op") + f"# not {NAME}\n")
    entry = HANGS | {"ops_called": {"other_op": {}}}
    restack(w, "h04", list(frames or (MODEL_FRAME, SERVE, AROUND)), routes=[entry])
    return w


UNASKED = changed(MISSING, covers=["h04"], share=0.3)


ASKING = """\'\'\'gemm\'\'\'
import torch
import torch.nn.functional as F
import aklr.plugins.layers.topk.api as picks
from aklr.plugins.layers.norm.api import rms as product
from . import api as mine
from .near import close


@api(contract=C)
def own(x):
    \'\'\'softmax@1.0\'\'\'
    bmm = torch.bmm(x, x)  # attn
    mine.reduce(F.rmsnorm(bmm))
    return picks.choose(x, "gather@1.0", "a mail@1.0 b")


def helper(x):
    return x
"""


# what a tracing tool or a decorator puts between a wrapper and its function hides neither

TRACER = frame("<generic_shape_profiler>", 1, "forward", "python") | {"rel": None}


NO_GRAD = frame("torch/utils/_contextlib.py", 116, "decorate_context", "torch")


BUILT_IN = {"file": "", "rel": None, "line": None, "function": "<built-in method forward>", "package": None}


# vLLM's hook shell lies in AKLR's runtime package

SHELL = frame("aklr/core/runtime/_vllm_hook_registry.py", 2, "wrapped", "aklr")


def with_shell(tmp_path):
    w = World(tmp_path)
    (tmp_path / "tree" / SHELL["rel"]).write_text("def wrapped(hook, inner, x):\n    return hook(inner, x)\n")
    return w


# an input that comes with a neighbour's launch


def neighbours(tmp_path, frames=(MODEL_FRAME,)):
    w = binding(tmp_path)
    path = w.pack / "items/h03.json"
    said = json.loads(path.read_text())
    said["native_args"] = [{"op": "aten::add", "args": [tensor([48, 4], "float")]}]
    said["stacks"] = [{"frames": list(frames)}]
    path.write_text(json.dumps(said))
    return w


NEAR = {"name": "pre", "shape": [48, 4], "dtype": "float32"}


# a condition that reads an attribute of an object set elsewhere

HOLDER = """class Rows:
    def __init__(self, x, weight):
        m = x.shape[0]
        self.kept = x
        self.rows = m
        self.twice = 1
        self.unseen = config.rows

    def grow(self):
        self.twice = 2
"""


ATTRIBUTE = """
def by_rows(c, x):
    if not c.done and c.rows < 8:
        return None
    return ops.kimi_k3_moe_front_gemm(x)
"""


def holding(tmp_path):
    w = World(tmp_path)
    (tmp_path / "sg/sgl/rows.py").write_text(HOLDER)
    model = tmp_path / "sg/sgl/model.py"
    model.write_text(model.read_text() + "\nfrom sgl.rows import Rows\n")
    path = tmp_path / "tree/aklr/plugins/sglang/route.py"
    path.write_text(path.read_text() + ATTRIBUTE)
    line = path.read_text().splitlines().index("def by_rows(c, x):") + 1
    entry = {"file": "aklr/plugins/sglang/route.py", "line": line, "function": "by_rows"}
    restack(w, "h04", [MODEL_FRAME, SERVE, AROUND], routes=[entry | {"target": ["sgl.model.Model.forward"]}])
    said = {"file": entry["file"], "line": line + 1, "source": "if not c.done and c.rows < 8:"}
    said |= {"declines_when": False, "values": {}}
    return w, lambda **derived: changed(DECLINED, takeover__route=entry, declines=said | {"derived": derived})


ROWS = {"expr": "x.shape[0]", "file": "sgl/rows.py", "line": 5}


SETS_ONCE = """class Rows:
    def __init__(self, x, weight):
        m = x.shape[0]
        self.rows = m
"""


# launched by AKLR's own code, no contract


def direct_world(tmp_path):
    world = World(tmp_path)
    path = world.pack / "items" / "h01.json"
    held = json.loads(path.read_text())
    held["origin"] = {
        "kind": "aklr_direct",
        "via": "direct",
        "launched_at": ["aklr/plugins/sglang/mono.py:3 forward"],
    }
    path.write_text(json.dumps(held))
    return world


DIRECT = base("aklr_direct", ["h01"], 0.2, call_site=SITE, kernels=["ours_a8w4"])


# An evidence pack may come from anyone: what it names is never imported, and its names never leave the pack's folder.


def main_of(tmp_path, world, *tree):
    """check.py as a program, in a process of its own: nothing this one has imported is in it."""
    (tmp_path / "answers.json").write_text(json.dumps({"items": [MISSING]}))
    out = tmp_path / "checked.json"
    command = [sys.executable, "-B", str(check.HERE / "check.py"), "--pack", str(world.pack), *tree]
    command += ["--answers", str(tmp_path / "answers.json"), "--out", str(out)]
    return subprocess.run(command, capture_output=True, text=True, check=False), out


def repacked(world, change):
    path = world.pack / "index.json"
    index = json.loads(path.read_text())
    change(index)
    path.write_text(json.dumps(index))
