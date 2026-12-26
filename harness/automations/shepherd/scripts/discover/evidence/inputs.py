"""The inputs of the evidence program, read: torch-profiler traces and an AKLR source tree.

Nothing here knows a model or an op. The step parser is the repository's op census one (trace_count.py loads it); the
kernel symbols a schema shows up with come from symbols.py. The tree is read, never imported.
"""

import ast
import collections
import concurrent.futures
import fnmatch
import importlib.util
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


symbols = _load("find_symbols", HERE / "symbols.py")
counter = _load("find_trace_count", HERE / "trace_count.py")


# -------------------------------------------------------------------------------------------------------------- traces


def step_kind(step, sizes):
    """(phase, step label, rows) of one step."""
    rows = counter.rows_of(step, sizes)
    if step.framework == "sglang":
        if step.tokens:
            return step.phase, f"{step.stage} toks={step.tokens}", step.tokens
        return step.phase, f"{step.stage} bs={step.bs}", step.bs
    return step.phase, f"{step.stage} toks={rows}", rows


def alone(activities):
    """{index: us} of the time each kernel of a step runs while no other does: beside another kernel, removing one of
    them shortens nothing."""
    points = sorted(
        [(a[2], 1, i) for i, a in enumerate(activities)]
        + [(a[2] + a[3], -1, i) for i, a in enumerate(activities)]
    )
    out, running, last = collections.defaultdict(float), set(), None
    for at, what, i in points:
        if len(running) == 1:
            out[next(iter(running))] += at - last
        running.add(i) if what > 0 else running.discard(i)
        last = at
    return out


# A card that waits for the others shows as a kernel, or a whole step, far longer than the same one usually is. A step
# is long above LONG_STEP times the median wall time of the steps like it (same phase and stage, rows within a factor of
# two); a launch is over-long above all of LONG_LAUNCH times its kernel's median there, three times that kernel's 95th
# percentile and LONG_LAUNCH_US. Fewer than ALIKE alike: not judged.
LONG_STEP, LONG_LAUNCH, LONG_LAUNCH_US, ALIKE = 3.0, 10.0, 1000.0, 5


def like(key):
    phase, label, rows = key
    return phase, label.split()[0], int(rows or 0).bit_length()


def set_aside_waits(steps):
    """One card's steps [(key, kernel activities)] -> (the steps that ran as usual, over-long launches cut to their
    kernel's median; the long steps [(key, wall us, usual us, activities)]; [(kernel, us beyond the median)])."""
    walls, times = collections.defaultdict(list), collections.defaultdict(list)
    for key, acts in steps:
        walls[like(key)].append(max(a[2] + a[3] for a in acts) - min(a[2] for a in acts))
        for a in acts:
            times[like(key), a[1]].append(a[3])
    usual = {k: statistics.median(x) for k, x in walls.items() if len(x) >= ALIKE}
    limit = {}
    for k, x in times.items():
        if len(x) >= ALIKE:
            middle, high = statistics.median(x), sorted(x)[int(0.95 * (len(x) - 1))]
            limit[k] = (max(LONG_LAUNCH * middle, 3 * high, LONG_LAUNCH_US), middle)
    normal, long, excess = [], [], []
    for key, acts in steps:
        wall = max(a[2] + a[3] for a in acts) - min(a[2] for a in acts)
        if like(key) in usual and wall > LONG_STEP * usual[like(key)]:
            long.append((key, wall, usual[like(key)], acts))
            continue
        kept = []
        for a in acts:
            over, middle = limit.get((like(key), a[1]), (float("inf"), 0))
            if a[3] > over:
                excess.append((a[1], a[3] - middle))
                a = (*a[:3], middle, *a[4:])
            kept.append(a)
        normal.append((key, kept))
    return normal, long, excess


def read_traces(paths, sizes):
    """Per step kind, a mean over the given cards: {(phase, label, rows): {n, kernels: {name: [calls, us]}}}, of the
    steps that ran as usual (set_aside_waits).

    Also the busy time of all kernels in them, what was set aside as waiting, the framework, the ranks, and what the
    trace could not place."""
    parser = counter.upstream()
    kinds, ranks, lost, framework = {}, [], 0, None
    all_us, long_us, long_steps = collections.Counter(), collections.Counter(), []
    excess_us, excess_n = collections.Counter(), collections.Counter()
    for path in paths:
        events, meta = counter.read(parser, path)
        ranks.append(counter.rank_of(path, meta))
        parsed = parser.analyse(events)
        unexplained, _ = counter.empty_launches(parser, events)
        lost += len(unexplained)
        del events
        steps = []
        for step in parsed.steps:
            acts = [(a[0], a[1].removesuffix(".kd"), *a[2:]) for a in step.activities if a[0] == "kernel"]
            if step.phase == "idle" or not acts:
                continue
            framework = step.framework
            steps.append((step_kind(step, sizes), acts))
            for a in acts:
                all_us[a[1]] += a[3]
        normal, long, excess = set_aside_waits(steps)
        for key, wall, usual, acts in long:
            long_steps.append(
                {
                    "rank": ranks[-1],
                    "phase": key[0],
                    "step": key[1],
                    "ms": round(wall / 1e3, 2),
                    "usual_ms": round(usual / 1e3, 2),
                }
            )
            for a in acts:
                long_us[a[1]] += a[3]
        for name, us in excess:
            excess_us[name] += us
            excess_n[name] += 1
        for key, acts in normal:
            kernels = [(a[1], a[3]) for a in acts]
            kind = kinds.setdefault(
                key,
                {"n": 0, "kernels": collections.defaultdict(list), "alone": collections.defaultdict(float)},
            )
            kind["n"] += 1
            for name, us in kernels:
                kind["kernels"][name].append(us)
            for i, us in alone(acts).items():
                kind["alone"][kernels[i][0]] += us
    cards = max(len(paths), 1)
    for kind in kinds.values():
        kind["n"] /= cards
        # per kernel: calls and time, a mean over the cards, and the median of one call (a collective's time beyond it
        # is the wait for the other cards)
        kind["kernels"] = {
            k: [len(x) / cards, sum(x) / cards, statistics.median(x)] for k, x in kind["kernels"].items()
        }
        kind["alone"] = {k: us / cards for k, us in kind["alone"].items()}
    busy = sum(x[1] for kind in kinds.values() for x in kind["kernels"].values())
    mean = lambda said: {k: v / cards for k, v in said.items()}
    waiting = {
        "long_steps": long_steps,
        "long_us": mean(long_us),
        "excess_us": mean(excess_us),
        "excess_launches": mean(excess_n),
        "all_us": mean(all_us),
        "busy_us_all": sum(all_us.values()) / cards,
    }
    return {
        "kinds": kinds,
        "busy_us": busy,
        "ranks": sorted(ranks),
        "framework": framework,
        "lost_launches": lost,
        "waiting": waiting,
    }


# ---------------------------------------------------------------------------------------------------------------- tree

NAMING = re.compile(r"\b(?:module_name|KERNEL_NAME|kernel_name|func_name|name)\s*=\s*[^=\s]")
BUILT = re.compile(
    r"""\b(?:module_name|KERNEL_NAME|kernel_name|func_name|name)\s*=\s*\(?\s*f"([^"\n]*)"((?:\s*f"[^"\n]*")*)"""
)


NAMED = ("module_name", "KERNEL_NAME", "kernel_name", "func_name", "name")


def alternatives(node):
    """The strings an expression can be, each as its fixed pieces with None for what is filled in: an f-string, pieces
    added together, either arm of a conditional."""
    if isinstance(node, ast.Constant):
        return [[node.value]] if isinstance(node.value, str) else [[None]]
    if isinstance(node, ast.JoinedStr):
        return [[part.value if isinstance(part, ast.Constant) else None for part in node.values]]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return [a + b for a in alternatives(node.left) for b in alternatives(node.right)][:16]
    if isinstance(node, ast.IfExp):
        return (alternatives(node.body) + alternatives(node.orelse))[:16]
    return [[None]]


def composed(text):
    """The name shapes of Python that puts a kernel's name together from several pieces."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return set()
    values = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", getattr(t, "attr", "")) in NAMED for t in node.targets
        ):
            values.append(node.value)
        elif isinstance(node, ast.keyword) and node.arg in NAMED:
            values.append(node.value)
    shapes = set()
    for pieces in (x for value in values if not isinstance(value, ast.Constant) for x in alternatives(value)):
        parts, open_end = [""], False
        for piece in pieces:
            if piece is None:
                if not open_end:
                    parts.append("")
                open_end = True
            elif piece:
                parts[-1] += piece
                open_end = False
        if len(parts) > 1:
            shapes.add(tuple(parts))
    return shapes


def built_names(text):
    """(literal names, name shapes) of the kernels a source builds. A shape is an f-string as its fixed pieces, in
    order; what goes in between is anything. Shapes with under 8 fixed leading characters would match too much and are
    left out."""
    literal = set(KERNEL_DEF.findall(text)) | set(KERNEL_NAME.findall(text))
    shapes = set()
    found = composed(text) if NAMING.search(text) else set()
    for head, more in BUILT.findall(text):
        whole = head + "".join(re.findall(r'f"([^"\n]*)"', more))
        found.add(tuple(re.split(r"(?:\{[^{}]*\})+", whole)))
    shapes = {
        parts for parts in found if len(parts) > 1 and len(parts[0]) >= 8 and re.fullmatch(r"\w+", parts[0])
    }
    return literal, shapes


def fits(shape, name):
    """Whether a name can come from a shape: its fixed pieces in order, the first at the start. Linear: no backtracking."""
    if not name.startswith(shape[0]):
        return False
    at = len(shape[0])
    for piece in shape[1:-1]:
        at = name.find(piece, at)
        if at < 0:
            return False
        at += len(piece)
    last = shape[-1]
    return (
        not last
        or name.find(last, at) >= 0
        and re.fullmatch(r"(?:_\d+)?", name[name.rfind(last) + len(last) :]) is not None
    )


def _explain(item):
    path, rows = item
    try:
        schema = json.loads(Path(path).read_text())
        found = symbols.explain(schema, rows)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return (
            path,
            None,
            {"symbols": [], "maybe": [], "patterns": [], "notes": [f"{type(error).__name__}: {error}"]},
        )
    meta = {
        "contract": str(schema.get("contract_id", "")).split("@")[0],
        "name": schema.get("name"),
        "language": (schema.get("kernel") or {}).get("language"),
        "workloads": [
            {"axes": w.get("axes") or {}, "speedup": w.get("speedup"), "accuracy": w.get("accuracy")}
            for w in schema.get("workloads") or []
        ],
        "consts": {
            k: v.get("value")
            for k, v in (schema.get("axes") or {}).items()
            if isinstance(v, dict) and "value" in v
        },
    }
    built = set(), set()
    for source in (schema.get("kernel") or {}).get("sources") or []:
        a, b = built_names(source.get("content") or "")
        built = built[0] | a, built[1] | b
    return path, meta, found | {"built": built}


KERNEL_DEF = re.compile(
    r"@(?:flyc\.kernel|_?triton\.jit|_?gluon\.jit)\b[^\n]*\n(?:\s*@[^\n]*\n)*\s*def\s+(\w+)"
)
KERNEL_NAME = re.compile(r"""kernel\(\s*name\s*=\s*["'](\w+)["']""")
HIP_DEF = re.compile(r"__global__[^;{(]*?\b(\w+)\s*\(")


def read_tree(tree, workers=8):
    """What the tree holds: its schemas (contract, scenario, measured points, kernel symbols), and every kernel name a
    source of it defines. A trace name matching neither is taken as not AKLR's."""
    tree = Path(tree).resolve()
    files = [str(p) for p in sorted((tree / "aklr").rglob("*.json")) if "impls" in p.parts]
    schemas, exact, patterns, shapes, embedded = [], collections.defaultdict(list), [], {}, {}
    writers = collections.defaultdict(list)  # function a schema's own source writes -> every such schema
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        for path, meta, found in pool.map(_explain, [(f, None) for f in files], chunksize=16):
            if meta is None:
                continue
            meta |= {
                "path": str(Path(path).relative_to(tree)),
                "symbols": found["symbols"],
                "maybe": found["maybe"],
                "patterns": found["patterns"],
            }
            schemas.append(meta)
            for name in found["symbols"] + found["maybe"]:
                exact[name].append(meta)
            patterns += [(p, meta) for p in found["patterns"]]
            for name in found.get("built", ((), ()))[0]:
                embedded.setdefault(name, meta["path"])
                writers[name].append(meta)
            for shape in found.get("built", ((), ()))[1]:
                shapes.setdefault(shape, meta["path"])
    defined = dict(embedded)
    for path in (tree / "aklr").rglob("*"):
        if path.suffix not in (".py", ".cpp", ".cu", ".hip", ".h", ".hpp") or not path.is_file():
            continue
        text = path.read_text(errors="replace")
        rel = str(path.relative_to(tree))
        literal, mine = built_names(text)
        for name in literal | set(HIP_DEF.findall(text) if path.suffix != ".py" else []):
            defined.setdefault(name, rel)
        for shape in mine:
            shapes.setdefault(shape, rel)
    sha = subprocess.run(
        ["git", "-c", "core.fsmonitor=false", "-C", str(tree), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    base = sha.stdout.strip() if sha.returncode == 0 and (tree / ".git").exists() else None
    return {
        "root": tree,
        "base": base,
        "schemas": schemas,
        "exact": dict(exact),
        "patterns": patterns,
        "defined": defined,
        "writers": dict(writers),
        "shapes": list(shapes.items()),
    }


def aklr_of(tree, kernel):
    """(schemas that can produce this trace name, how it was told) -- ([], None): no source of the tree names it."""
    if hit := tree["exact"].get(kernel):
        return hit, "schema symbol"
    stem = re.sub(r"_\d+$", "", kernel)
    written = tree.get("writers", {})
    if stem in tree["defined"] or kernel in tree["defined"]:
        name = kernel if kernel in tree["defined"] else stem
        return written.get(name, []), f"kernel defined in {tree['defined'][name]}"
    for shape, where in tree["shapes"]:
        if fits(shape, kernel):
            return [], f"kernel name built in {where}"
    if "(" not in kernel and "::" not in kernel:  # a FlyDSL or Triton name: a suffixed form of a defined one
        for name, where in tree["defined"].items():
            if len(name) >= 12 and kernel.startswith(name + "_"):
                return written.get(name, []), f"kernel defined in {where}"
    name = own_name(kernel)
    if name is not None:
        for pattern, meta in tree["patterns"]:
            if len(pattern.strip("*")) >= 8 and fnmatch.fnmatchcase(name, pattern):
                return [meta], "name pattern"
    return [], None


# the namespaces of other libraries' kernels: a function name of AKLR's says nothing of theirs
FOREIGN = ("at", "aiter", "sglang", "vllm")


def own_name(kernel):
    """The kernel's own function name, its template and argument lists aside, which carry the names of whatever it was
    instantiated with; None where it is another library's kernel. A name left mangled is kept whole."""
    head = re.split(r"[<(]", kernel.replace("(anonymous namespace)::", "").removeprefix("void "))[0].strip()
    if mangled := re.match(r"_ZN(\d+)", head):
        return None if head[mangled.end() : mangled.end() + int(mangled[1])] in FOREIGN else head
    if "::" not in head:
        return head
    return None if head.split("::")[0] in FOREIGN else head.split("::")[-1]
