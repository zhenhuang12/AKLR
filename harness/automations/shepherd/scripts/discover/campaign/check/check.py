"""Check the facts an Agent's answers rest on, against the evidence pack, the sources and AKLR's own binding.

    check.py --pack <evidence dir> --tree <AKLR tree> --answers answers.json --out checked.json

It never says what the answer should be. A claim that cannot be verified turns the item's verdict into "undecided",
keeps what was claimed in "claimed_verdict" and says why in "rejected_because"; everything else stays as written.
Binding runs AKLR of the tree given by --tree, with no card. An evidence pack may come from anyone: nothing is
imported from a path it names, and its commit is only compared with that of --tree.
"""

import argparse
import ast
import atexit
import bisect
import gzip
import hashlib
import itertools
import json
import math
import operator
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import packages  # noqa: E402

VERDICTS = {
    "taken_over": ("call_site", "kernels"),
    # AKLR's own code launches AKLR's kernel: no contract and nothing measured, so neither taken over nor takeable
    "aklr_direct": ("call_site", "kernels"),
    "declined": ("call_site", "args", "takeover", "declines"),
    "route_missing": ("call_site", "args", "takeover"),
    "points_missing": ("call_site", "args", "takeover"),
    "new_contract": ("call_site", "args", "missing"),
    "fused_elsewhere": ("call_site", "args", "fused"),
    "copy_only": ("call_site",),
    "waiting": ("waiting",),
    "undecided": ("missing",),
}
COMMON = ("id", "covers", "verdict", "share", "share_of", "why", "evidence")
TAKEABLE = ("declined", "route_missing")
LISTED = (
    *TAKEABLE,
    "points_missing",
)  # what the list of work holds: an interface to change, or a kernel to add
AFTER_WIRING = ("ready", "needs_points")
# number formats below 16 bits as dtypes and kernel names write them; a scale's e8m0 is not one
REDUCED = (
    ("fp4", r"fp4|float4|e2m1|a4w4|a8w4|a16w4|wfp4|afp4|(?<![a-z])w4a\d"),
    ("fp8", r"fp8|float8_e4m3|e4m3|e5m2|a8w4|a8w8"),
    ("int4", r"int4|(?<![a-z0-9])q4(?![0-9])"),
    ("int8", r"(?<![a-z])int8|int8_t|(?<![a-z0-9])q8(?![0-9])"),
)
DTYPES = {
    "float": "float32",
    "double": "float64",
    "half": "float16",
    "int": "int32",
    "long": "int64",
    "longint": "int64",
    "short": "int16",
    "shortint": "int16",
    "unsignedchar": "uint8",
    "signedchar": "int8",
}


class Unverified(Exception):
    """A claim that the facts do not carry."""


class NotTaken(Unverified):
    """AKLR's own key function was asked and does not take the call."""


def need(holds, reason):
    if not holds:
        raise Unverified(reason)


def event_numbers(at):
    """The event numbers an evidence entry names: {"external": {...}, "correlation": {...}}."""
    if type(at) is int:
        return {"external": {at}, "correlation": {at}}
    out = {}
    for kind, word in (("external", r"External\s*id"), ("correlation", "correlation")):
        runs = re.findall(word + r"\s*[:=\uff1a]?\s*(\d+(?:\s*[,\uff0c\u3001/]\s*\d+)*)", str(at), re.I)
        out[kind] = {int(n) for run in runs for n in re.findall(r"\d+", run)}
    return out


def formats(texts):
    low = " ".join(str(t) for t in texts).lower().replace("uint8", "bytes").replace("e8m0", "")
    return {name for name, pattern in REDUCED if re.search(pattern, low)}


def literals(text, name, number):
    """The values the source writes for a name: inside the function holding the cited line, else at the module's top."""
    module = ast.parse(text)
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef)
    holding = [f for f in ast.walk(module) if isinstance(f, kinds) and f.lineno <= number <= f.end_lineno]

    def given(nodes):
        for node in nodes:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets
            ):
                yield node.value
            elif isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == name and node.value:
                yield node.value
            elif isinstance(node, ast.keyword) and node.arg == name and isinstance(node.value, ast.Constant):
                yield node.value
            elif isinstance(node, kinds):
                a = node.args
                ordered = [*a.posonlyargs, *a.args]
                paired = [*zip(ordered[len(ordered) - len(a.defaults) :], a.defaults)]
                paired += zip(a.kwonlyargs, a.kw_defaults)
                yield from (default for p, default in paired if p.arg == name and default is not None)

    inside = list(given(ast.walk(max(holding, key=lambda f: f.lineno)))) if holding else []
    return inside or list(given(n for n in module.body if not isinstance(n, kinds)))


def condition_of(source, values):
    """The expression a cited line decides by. A continuation line, a trailing comma and a keyword argument or
    parameter line are read for what they say: of "name=value", the name when its value is claimed."""
    text = source.strip().rstrip("\\").strip().rstrip(",:").strip()
    text = re.sub(r"^(?:elif|if|return|assert|while|and|or)\b\s*", "", text)
    if keyword := re.match(r"([A-Za-z_]\w*)\s*(?::[^=]+)?=(?!=)\s*(.+)$", text, re.S):
        text = keyword[1] if keyword[1] in values else keyword[2]
    try:
        body = ast.parse(text.rstrip(",").strip(), mode="eval").body
    except SyntaxError:
        raise Unverified(f"the condition text is not one complete expression: {text}") from None
    need(not isinstance(body, ast.Tuple), f"the condition text is a list of values, not a condition: {text}")
    return body


def dtype_of(text):
    low = str(text).replace("c10::", "").replace("torch.", "").replace(" ", "").lower()
    return DTYPES.get(low, low)


def squeezed(text):
    return re.sub(r"\s+", "", str(text))


def last(name):
    return str(name).split(".")[-1].split("::")[-1]


def flat(shape):
    return isinstance(shape, list) and all(type(d) is int for d in shape)


def members(arg):
    """A sampled argument as the tensors it holds: itself, or each tensor of a list with its index. What cannot be
    read as a shape is left out; a list that records no dtypes gives its tensors none."""
    shape, strides, dtypes = arg.get("shape"), arg.get("stride"), arg.get("dtype")
    if flat(shape):
        return [arg]
    out = []
    for n, one in enumerate(shape if isinstance(shape, list) else []):
        if flat(one):
            stride = (
                strides[n] if isinstance(strides, list) and n < len(strides) and flat(strides[n]) else None
            )
            dtype = dtypes[n] if isinstance(dtypes, list) and n < len(dtypes) else None
            out.append(arg | {"shape": one, "stride": stride, "dtype": dtype, "index": n})
    return out


def path_part(name, what):
    """A name or number the pack gives that becomes part of a path: no separator and no parent step."""
    if type(name) is not str or name in ("", ".") or ".." in name or any(c in name for c in "/\\\0"):
        raise SystemExit(f"the evidence pack's {what} cannot be part of a path: {name!r}")
    return name


def commit_of(tree):
    """HEAD of the checkout whose top is the tree, None when it cannot be told."""
    if not (tree / ".git").exists():
        return None
    got = subprocess.run(
        ["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=60, check=False
    )
    return got.stdout.strip() if got.returncode == 0 else None


def commit_warning(pack):
    said, have = pack.commits["pack"], pack.commits["tree"]
    if isinstance(said, str) and len(said) >= 7 and have and have.startswith(said):
        return None
    if said and have:
        return f"warning: the evidence pack records AKLR commit {said}, --tree is at {have}"
    told = (said or "not recorded", have or "not readable")
    return f"warning: the AKLR commits cannot be compared (evidence pack: {told[0]}, --tree: {told[1]})"


def add_tree_argument(parser):
    parser.add_argument(
        "--tree",
        help="the AKLR tree to read and import; it is run, so name one you trust (a path in the pack is never used)",
    )


def open_pack(parser, directory, tree):
    if not tree:
        parser.error(
            "--tree is required: AKLR is imported only from a tree you name, never from the evidence pack"
        )
    if not Path(tree).is_dir():
        parser.error(f"--tree {tree} is not a directory")
    pack = Pack(directory, tree)
    if warning := commit_warning(pack):
        print(warning, file=sys.stderr)
    return pack


class Pack:
    """The evidence pack, the sources it points at and the AKLR tree the runner names."""

    def __init__(self, directory, tree):
        """``tree`` is the AKLR tree the runner names and trusts: it is imported, so a tree path the pack records is
        never used."""
        self.directory = Path(directory)
        self.index = json.loads((self.directory / "index.json").read_text())
        self.items = {
            entry["id"]: json.loads(
                (self.directory / "items" / f"{path_part(entry['id'], 'item id')}.json").read_text()
            )
            for entry in self.index["items"]
        }
        self.shares = {entry["id"]: entry["share"] for entry in self.index["items"]}
        inputs = self.index["inputs"]
        self.tree = Path(tree).resolve()
        self.commits = {"pack": (inputs.get("tree") or {}).get("commit"), "tree": commit_of(self.tree)}
        self.roots = {name: Path(source["root"]) for name, source in inputs["sources"].items()}
        self.roots["aklr"] = self.tree
        self.parsed = {}
        self.parsed_names = {}
        self.libraries = {}
        self.lanes, self.traced = (
            {},
            {},
        )  # a sample's launches by thread in time order; answers' events read off it
        said = self.directory / "route_attributes.json"
        self.recorded = json.loads(said.read_text()) if said.is_file() else {}
        self.frame_tiers, self.usable = {}, {}
        # every tree a call site may be in: one left out would refuse all that cites it
        for package in self.roots:
            self.usable[package] = self.sources_fit(package, self.index["source_check"].get(package, {}))
        if "aklr" not in self.usable:  # the pack does not check AKLR's frames: they are checked here
            self.usable["aklr"] = all(
                self.frame_fits(f) for f in self.frames(self.items) if f["package"] == "aklr"
            )

    def frames(self, covers):
        return [f for i in covers for stack in self.items[i].get("stacks", []) for f in stack["frames"]]

    def resolve(self, cited):
        """(package, path) of a cited source file, which may be relative to a source root or to the tree."""
        cited = str(cited)
        for package, root in self.roots.items():
            path = Path(cited) if cited.startswith("/") else root / cited
            if path.is_file() and path.resolve().is_relative_to(root.resolve()):
                return package, path
        raise Unverified(f"no such file in the sources: {cited}")

    def line(self, where, what):
        """The text of a cited line, from a source that passed the stack check. -> (package, path, lines, number)."""
        need(isinstance(where, dict) and where.get("file"), f"{what} names no file")
        package, path = self.resolve(where["file"])
        need(
            self.usable.get(package),
            f"{what}: the sources of {package} did not pass the check of sampled frame lines",
        )
        lines = path.read_text(errors="replace").splitlines()
        number = where.get("line")
        need(
            type(number) is int and 0 < number <= len(lines), f"{what}: {where['file']} has no line {number}"
        )
        return package, path, lines, number

    def functions(self, path):
        """[(name, first decorator or def line, def line, last line)] of every function of a Python file."""
        if path not in self.parsed:
            try:
                tree = ast.parse(path.read_text(errors="replace"))
            except SyntaxError:
                tree = ast.Module(body=[], type_ignores=[])
            kinds = (ast.FunctionDef, ast.AsyncFunctionDef)
            self.parsed[path] = [
                (n.name, min([n.lineno, *[d.lineno for d in n.decorator_list]]), n.lineno, n.end_lineno)
                for n in ast.walk(tree)
                if isinstance(n, kinds)
            ]
        return self.parsed[path]

    def tier(self, frame):
        """How a sampled frame fits the source: 1 at the function's start, 2 inside its body (a function already
        running when the sampling began records the line it was at), 3 outside it or no such function: another source.
        0 for a lambda, a comprehension or a module, which have no def to compare with."""
        name = last(frame["function"])
        if name.startswith("<"):
            return 0
        try:
            _, path = self.resolve(frame.get("rel") or frame["file"])
        except Unverified:
            return 3
        spans = [(first, at, end) for n, first, at, end in self.functions(path) if n == name]
        if any(first <= frame["line"] <= at for first, at, _ in spans):
            return 1
        return 2 if any(at < frame["line"] <= end for _, at, end in spans) else 3

    def sources_fit(self, package, said):
        """No sampled frame of the package lies outside its function. The frames are those of the items and those the
        pack lists as not matching, judged by the same rule; a list this cannot read leaves it to the pack's word."""
        every = self.directory / "source_frames.json"
        sampled = json.loads(every.read_text()).get(package, []) if every.is_file() else []
        frames = {
            (where_of(f), f["line"], f["function"]): f
            for f in [*(f for f in self.frames(self.items) if f["package"] == package), *sampled]
        }
        listed = said.get("mismatched", [])
        readable = [
            m
            for m in listed
            if isinstance(m, dict) and {"line", "function"} <= set(m) and ("rel" in m or "file" in m)
        ]
        tiers = [self.tier(f) for f in [*frames.values(), *readable]]
        self.frame_tiers[package] = {n: tiers.count(n) for n in (1, 2, 3)}
        if len(readable) != len(listed) and not said.get("usable"):
            return False
        looked = bool(tiers) or said.get("frames", 0) > 0 or package == "aklr"
        return looked and 3 not in tiers

    def holder(self, place):
        """(first line, last line) of the function holding the cited line, if it is the one the claim names
        ("method" or "Class.method"): a file has many functions of one name. None otherwise."""
        _, path = self.resolve(place["file"])
        kinds = (ast.FunctionDef, ast.AsyncFunctionDef)
        found, waiting = [], [(ast.parse(path.read_text(errors="replace")), "")]
        while waiting:
            node, prefix = waiting.pop()
            for child in ast.iter_child_nodes(node):
                named = isinstance(child, (*kinds, ast.ClassDef))
                qualified = prefix + child.name + "." if named else prefix
                waiting.append((child, qualified))
                if isinstance(child, kinds):
                    first = min([child.lineno, *[d.lineno for d in child.decorator_list]])
                    wanted = "." + str(place.get("function")) + "."
                    if first <= place["line"] <= child.end_lineno and ("." + qualified).endswith(wanted):
                        found.append((first, child.end_lineno))
        return max(found, default=None)

    def same_file(self, cited, frame):
        _, path = self.resolve(cited)
        for name in (frame.get("rel"), frame.get("file")):
            try:
                if name and self.resolve(name)[1].resolve() == path.resolve():
                    return True
            except Unverified:
                pass
        return str(frame.get("file", "")).endswith("/" + str(cited))

    def trace(self, path):
        """(events with shapes, {correlation: launch}, {correlation: kernel name}, {thread: its cpu_ops}) of a
        sampled trace."""
        if path not in self.parsed:
            opened = gzip.open if str(path).endswith(".gz") else open
            with opened(path, "rt") as handle:
                events = json.load(handle)["traceEvents"]
            shaped, launches, kernels, ops = [], {}, {}, {}
            for e in events:
                cat, args = e.get("cat"), e.get("args") or {}
                if cat == "cpu_op":
                    ops.setdefault((e.get("pid"), e.get("tid")), []).append(e)
                    if args.get("Input Dims") is not None:
                        shaped.append(e)
                elif cat in ("cuda_runtime", "cuda_driver") and "correlation" in args:
                    launches[args["correlation"]] = e
                elif cat == "kernel":
                    kernels[args.get("correlation")] = e.get("name", "")
            for correlation, launch in launches.items():
                if correlation not in kernels and launch["args"].get("kernel"):
                    kernels[correlation] = launch["args"]["kernel"]
            self.parsed[path] = shaped, launches, kernels, ops
            lanes = self.lanes[path] = {}
            for correlation, launch in launches.items():
                if correlation in kernels:
                    lanes.setdefault((launch.get("pid"), launch.get("tid")), []).append(
                        (launch["ts"], correlation)
                    )
            for held in lanes.values():
                held.sort()
        return self.parsed[path]

    def traced_args(self, answer):
        key = json.dumps([answer["covers"], answer.get("evidence")], sort_keys=True, default=str)
        if key not in self.traced:
            self.traced[key] = self.read_traced_args(answer)
        return self.traced[key]

    def read_traced_args(self, answer):
        """({(shape, dtype): stride} read off the sampled events the answer's evidence names, the events set aside).
        An event counts only as part of a launch of a covered item's kernel: every launch inside it is one; or it
        directly holds one and each other kernel's launch inside it sits in a nested op; or it is the kernel_shapes
        mark written just before one."""
        own = {
            k["name"].removesuffix(".kd") for i in answer["covers"] for k in self.items[i].get("kernels", [])
        }
        listed = {Path(t["path"]).name: Path(t["path"]) for t in self.index["inputs"].get("traces", [])}
        out, set_aside = {}, []
        for entry in answer["evidence"] if isinstance(answer.get("evidence"), list) else []:
            path = listed.get(Path(str(entry.get("file", ""))).name)
            named = event_numbers(entry.get("at"))
            if path is None or not path.is_file() or not any(named.values()):
                continue
            shaped, launches, kernels, ops = self.trace(path)

            def lane(event):
                return (event.get("pid"), event.get("tid"))

            lanes = self.lanes[path]

            def inside(event, lanes=lanes):
                held, end = lanes.get(lane(event), []), event["ts"] + event.get("dur", 0)
                first, last = (
                    bisect.bisect_left(held, (event["ts"],)),
                    bisect.bisect_right(held, (end, math.inf)),
                )
                return [c for _, c in held[first:last]]

            def mine(correlation, kernels=kernels):
                return kernels[correlation].removesuffix(".kd") in own

            def innermost(event, correlation, launches=launches, ops=ops):
                at, end = launches[correlation]["ts"], event["ts"] + event.get("dur", 0)
                return not any(
                    op is not event and event["ts"] <= op["ts"] <= at <= op["ts"] + op.get("dur", 0) <= end
                    for op in ops.get(lane(event), [])
                )

            def marked(event, lanes=lanes, kernels=kernels):
                """The launch the event is the mark of: the next one of its thread, with the name the mark gives."""
                head, _, name = str(event.get("name")).partition("::")
                if head != "kernel_shapes" or inside(event):
                    return None
                held, after = lanes.get(lane(event), []), event["ts"] + event.get("dur", 0)
                at = bisect.bisect_left(held, (after,))
                first = held[at][1] if at < len(held) else None
                return first if first is not None and kernels[first].removesuffix(".kd") == name else None

            chosen = [e for e in shaped if e["args"].get("External id") is not None]
            chosen = [e for e in chosen if int(e["args"]["External id"]) in named["external"]]
            for correlation in named["correlation"] & set(launches):
                here = lane(launches[correlation])
                same = [e for e in shaped if lane(e) == here]
                chosen += [e for e in same if correlation in inside(e) or marked(e) == correlation]
            for event in chosen:
                called = inside(event)
                mark = None if called else marked(event)
                direct = [c for c in called if innermost(event, c)]
                if not (
                    (called and all(mine(c) for c in called))
                    or (direct and all(mine(c) for c in direct))
                    or (mark is not None and mine(mark))
                ):
                    set_aside.append(event.get("name"))
                    continue
                args = event["args"]
                strides = args.get("Input Strides") or []
                for n, (dims, dtype) in enumerate(zip(args["Input Dims"], args.get("Input type", []))):
                    if isinstance(dims, list) and dims and all(type(d) is int for d in dims):
                        out[tuple(dims), dtype_of(dtype)] = strides[n] if n < len(strides) else None
        return out, set_aside

    def native_args(self, covers):
        out = []
        for i in covers:
            for op in self.items[i].get("native_args", []):
                out += [one for a in op.get("args", []) for one in members(a)]
        return out


# the claims


def at_place(pack, place, frame):
    """The frame runs the very function that holds the cited line."""
    if last(frame["function"]) != last(place.get("function")) or not pack.same_file(place["file"], frame):
        return False
    held = pack.holder(place)
    return bool(held) and held[0] <= frame["line"] <= held[1]


def through(pack, site, stack):
    """Where the stack passes the call site, outermost frame first counted: an index, or None."""
    found = [k for k, f in enumerate(stack["frames"]) if at_place(pack, site, f)]
    return max(found) if found else None


def passing(pack, site, item):
    """{n: its part of the item} of the item's stacks that pass the call site's function, ``n`` counting ``stacks`` in the
    item's file from 0. By time where the pack gives each stack its own, else by launches; None where no stack says."""
    stacks = pack.items[item].get("stacks", [])
    timed = all(isinstance(s.get("us_per_step"), (int, float)) for s in stacks)
    weight = [s["us_per_step"] if timed else s.get("launches", 1) for s in stacks]
    if not sum(weight):
        return None
    here = {str(n): w for n, (s, w) in enumerate(zip(stacks, weight)) if through(pack, site, s) is not None}
    return {n: w / sum(weight) for n, w in here.items()}


def reached(pack, answer):
    """{item: how much of it passes the call site's function}: a change made there reaches no other launch of the
    kernel. 1 where no stack says."""
    each = {i: passing(pack, answer["call_site"], i) for i in answer["covers"]}
    return {i: 1.0 if here is None else round(sum(here.values()), 4) for i, here in each.items()}


def on_stack(pack, answer):
    site = answer["call_site"]
    pack.line(site, "call_site")
    need(pack.holder(site), f"line {site['line']} of call_site is not inside function {site.get('function')}")
    for i in answer["covers"]:
        passes = any(through(pack, site, stack) is not None for stack in stacks_of(pack, i))
        need(
            passes,
            f"call_site is not on the sampled call stacks of what it covers: {i} does not pass {site['file']} {site.get('function')}",
        )
    lines = [f["line"] for f in pack.frames(answer["covers"]) if at_place(pack, site, f)]
    need(
        site["line"] in lines,
        f"call_site is not on the sampled call stacks of what it covers: line {site['line']} does not appear, these do: {sorted(set(lines))}",
    )


def transposed(shape, stride):
    """Whether a sampled tensor is a matrix seen through a transpose: strides (1, rows)."""
    return len(shape) == 2 and min(shape) > 1 and list(stride or ()) == [1, shape[0]]


def behind_views(sampled):
    """(shape, dtype) of the matrix behind each sampled transposed view. ``sampled``: ((shape, dtype), stride)."""
    return {(shape[::-1], dtype) for (shape, dtype), stride in sampled if transposed(shape, stride)}


def args_as_sampled(pack, answer):
    args = answer["args"]
    need(isinstance(args, list) and args, "args is empty")
    native = [
        ((tuple(a["shape"]), dtype_of(a.get("dtype"))), a.get("stride"))
        for a in pack.native_args(answer["covers"])
    ]
    seen = {key for key, _ in native} | behind_views(native)
    sampled = [
        a for i in answer["covers"] for op in pack.items[i].get("native_args", []) for a in op.get("args", [])
    ]
    odd = sum(
        isinstance(a.get("shape"), list) and not flat(a["shape"]) and len(members(a)) < len(a["shape"])
        for a in sampled
    )
    if odd:
        note = f"{odd} of the sampled arguments hold lists with members whose shape cannot be read; those members were skipped"
        if note not in answer.get("view_notes", []):
            answer["view_notes"] = [*answer.get("view_notes", []), note]
    traced, set_aside = None, []
    for arg in args:
        need(arg.get("name") and flat(arg.get("shape")), "an entry of args has no name or no shape")
        key = (tuple(arg["shape"]), dtype_of(arg.get("dtype")))
        if "index" in arg:  # a tensor of a list, by its place in it
            listed = [a for a in pack.native_args(answer["covers"]) if a.get("index") == arg["index"]]
            need(listed, f"the sampled tensor lists have no index {arg['index']} ({arg['name']})")
            need(
                any(tuple(a["shape"]) == key[0] for a in listed),
                f"tensor-list index {arg['index']} has shape {listed[0]['shape']}, not {arg['shape']} ({arg['name']})",
            )
        if key in seen:
            continue
        if "item" in arg:
            beside(pack, answer, arg, key)
            continue
        if traced is None:
            traced, set_aside = pack.traced_args(answer)
        why = (
            f" ({len(set_aside)} of the events named in evidence are not launches of the covered items)"
            if set_aside
            else ""
        )
        need(
            key in traced or key in behind_views(traced.items()),
            f"no sampled argument is a tensor of shape {arg['shape']} and dtype {arg.get('dtype')} ({arg['name']}){why}",
        )


def beside(pack, answer, arg, key):
    """An input of a kernel that takes in its neighbours comes with a neighbour's launch: it is in that item's sampled
    arguments, and that item is launched under the call site's own function too."""
    i = arg["item"]
    need(i in pack.items, f"item {i} named by {arg['name']} is not in the evidence pack")
    held = [((tuple(a["shape"]), dtype_of(a.get("dtype"))), a.get("stride")) for a in pack.native_args([i])]
    need(
        key in {k for k, _ in held} | behind_views(held),
        f"no tensor of shape {arg['shape']} and dtype {arg.get('dtype')} among the sampled arguments of {i} ({arg['name']})",
    )
    under = any(through(pack, answer["call_site"], stack) is not None for stack in stacks_of(pack, i))
    need(
        under,
        f"{i}, named by {arg['name']}, does not pass the function of call_site: not a neighbor at the same place",
    )


def strides_sampled(pack, answer):
    """{(shape, dtype): stride} of what the answer's arguments may be: of its own launches, before that of the
    neighbours its arguments name."""
    near = [a["item"] for a in answer["args"] if a.get("item") in pack.items]
    held = [*pack.native_args(near), *pack.native_args(answer["covers"])]
    own = {(tuple(a["shape"]), dtype_of(a.get("dtype"))): a.get("stride") for a in held}
    return pack.traced_args(answer)[0] | own


def share_as_packed(pack, answer):
    total = sum(pack.shares[i] for i in answer["covers"])
    said = answer["share"]
    need(
        isinstance(said, (int, float)) and abs(said - total) <= 0.002,
        f"share {said} differs from the sum in the evidence pack, {total:.4f}",
    )


# Only frames that are on a sampled stack count: a route the tree registers but no stack shows is not "on the chain".
# A launch is AKLR's only if its stack passes AKLR's dispatcher; a hook on the stack without it declined or handed back.
# A route that handed back has returned before the original runs: the stack then shows only the generic wrapper, and
# which route it was is told by the function right under the wrapper. Frames are inner first.
# An aiter with a plugin interface wraps the functions it opens in the same way, and asks AKLR's provider inside.

# vLLM has no hooks of its own: AKLR's shell for them lies in the runtime package and runs no kernel.

HOOK_SHELL = "aklr/core/runtime/_vllm_hook_registry.py"
WRAPPER = re.compile(r"aklr/plugins/\w+/hook\.py|" + re.escape(HOOK_SHELL))
OPENED = re.compile(r"aiter/plugin/\w+\.py")


def where_of(frame):
    return str(frame.get("rel") or frame.get("file") or "")


def dispatched(stack):
    return any(where_of(f).startswith("aklr/core/runtime/") and not is_wrapper(f) for f in stack["frames"])


def is_wrapper(frame):
    return bool(WRAPPER.fullmatch(where_of(frame)))


def is_route_frame(frame):
    return where_of(frame).startswith("aklr/plugins/") and not is_wrapper(frame)


def is_opening(frame):
    return bool(OPENED.fullmatch(where_of(frame)))


def is_hookable(frame):
    """A frame of the framework or of aiter. What only stands between a wrapper and its function is none: a shape
    profiler's own layer, a decorator of torch, a built-in."""
    return frame.get("package") in packages.HOOKABLE and not is_opening(frame)


def hooked(stack, targets=(), routes=()):
    """[(index, frame)] of the functions AKLR hooked on the stack: the framework's or aiter's first frame under a
    wrapper, whatever else stands between them. When a route runs between them that the pack knows (``routes``) and
    the function is none of the ``targets``, it is a helper the route calls itself; under a route the pack does not
    know it is taken to be hooked. Under aiter's own wrapper only the ``targets`` of a provider of AKLR count: aiter
    opens others that no one serves."""
    frames, out = stack["frames"], {}

    def known(frame):
        same = (r for r in routes if last(r.get("function")) == last(frame["function"]))
        return any(where_of(frame).endswith(str(r.get("file"))) for r in same)

    for i, frame in enumerate(frames):
        if is_wrapper(frame) or is_opening(frame):
            under = max((j for j in range(i) if is_hookable(frames[j])), default=None)
            if under is None:
                continue
            between = [f for f in frames[under + 1 : i] if is_route_frame(f)]
            helper = bool(between) and all(known(f) for f in between)
            if any(names(t, frames[under]) for t in targets) or (is_wrapper(frame) and not helper):
                out[under] = frames[under]
    return sorted(out.items())


def targets_in(entries):
    """The dotted functions the pack's route entries hang on."""
    listed = (r.get("target") or [] for r in entries)
    return [t for one in listed for t in ([one] if isinstance(one, str) else one)]


def asked_in_the_sample(entry):
    """Whether AKLR was asked through this entry. A provider of aiter's plugin interface is only when the sampled
    process had it on; the pack says so, and one that does not say was not shown to be."""
    return entry.get("kind") != "provider" or entry.get("enabled") is True


def targets_of(pack, item_id):
    """What the routes and providers of AKLR that were asked in the sample hang on."""
    return targets_in(r for r in pack.items[item_id].get("routes", []) if asked_in_the_sample(r))


def names(target, frame):
    """A route's dotted target ("pkg.module.Class.method") is the function of this frame."""
    module = where_of(frame).removesuffix(".py").replace("/", ".")
    return str(target).startswith(module + ".") and last(target) == last(frame["function"])


def stacks_of(pack, item_id):
    stacks = pack.items[item_id].get("stacks", [])
    need(stacks, f"{item_id} has no launch with a stack, so whether it went through AKLR cannot be checked")
    return stacks


def not_dispatched(pack, answer):
    served = [i for i in answer["covers"] if any(dispatched(stack) for stack in stacks_of(pack, i))]
    need(
        not served,
        f"the launch sites of {', '.join(served)} went through the AKLR dispatcher: that is AKLR's kernel and cannot be reported this way",
    )


def hook_on_stack(pack, answer):
    for i in answer["covers"]:
        stacks = stacks_of(pack, i)
        own = any(is_wrapper(f) or is_route_frame(f) for stack in stacks for f in stack["frames"])
        asked = any(hooked(stack, targets_of(pack, i), pack.items[i].get("routes", [])) for stack in stacks)
        need(own or asked, f"no AKLR hook frame on the sampled call stacks of {i}")


def routes_named(pack, item_id, route, path):
    """The pack's entries of the route an answer names."""
    held = pack.items[item_id].get("routes", [])
    return [
        r
        for r in held
        if r.get("function") == last(route.get("function")) and pack.resolve(r.get("file"))[1] == path
    ]


def provider_on(held, item_id):
    """A provider that was off declined nothing and lacks nothing: the call was never put to AKLR."""
    off = [r for r in held if not asked_in_the_sample(r)]
    need(
        not off,
        f"{item_id}: this one is a provider of the AITER plugin interface, which was off in the sample, so AKLR was never asked: neither declined nor lacking a kernel; report it as route missing",
    )


def asked_in_code(path):
    """What of AKLR's a file's code names: what it imports from AKLR, what it takes off such an import, the ops it
    defines itself and the contract ids it writes. Torch's function or a variable of the same name is none of these,
    nor is a comment or a docstring."""
    tree = ast.parse(path.read_text(errors="replace"))
    said = {
        id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
    }
    ours, out = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.level or str(node.module).split(".")[0] == "aklr"):
            ours |= {alias.asname or alias.name for alias in node.names}
            out |= {alias.name for alias in node.names}
        elif isinstance(node, ast.Import):
            ours |= {alias.asname or "aklr" for alias in node.names if alias.name.split(".")[0] == "aklr"}
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            made = [d.func if isinstance(d, ast.Call) else d for d in node.decorator_list]
            if any(last(ast.unparse(d)) == "api" for d in made):
                out.add(node.name)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in said:
            if re.fullmatch(r"\w+@\d[\w.]*", node.value):
                out.add(node.value.split("@")[0])
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and ast.unparse(node.value).split(".")[0] in ours:
            out.add(node.attr)
    return out


def asks_for(pack, entries, path, wanted):
    """Whether a route puts a call to the contract: the pack read it so, or the route's file names it."""
    if path not in pack.parsed_names:
        pack.parsed_names[path] = asked_in_code(path)
    return any(wanted in (r.get("ops_called") or {}) for r in entries) or wanted in pack.parsed_names[path]


def contract_name(answer):
    return str((answer.get("takeover") or {}).get("contract")).split("@")[0]


def declined_what_was_claimed(pack, answer):
    """The route that declined is one that asks for the claimed contract, wherever around the call it hangs. One that
    asks for others would not serve this one with its condition changed: for that contract the route is missing."""
    route, wanted = answer["takeover"].get("route"), contract_name(answer)
    path = pack.line(route, "takeover.route")[1]
    for i in answer["covers"]:
        asked = asks_for(pack, routes_named(pack, i, route, path), path, wanted)
        need(
            asked,
            f"{i}: this route does not ask contract {wanted}, so changing its condition cannot wire it; if no route asks this contract, report it as route missing",
        )


def route_asks(pack, answer):
    """The route an answer calls wired is: it hangs on the call site's own function and asks the claimed contract. A
    hook around the call is not that, nor is a route that asks for something else. A call AKLR's route makes in its
    own body is already its own."""
    route, site = answer["takeover"].get("route"), answer["call_site"]
    package, path, *_ = pack.line(route, "takeover.route")
    need(package == "aklr", "takeover.route is not a route of the AKLR tree")
    site_path = pack.resolve(site["file"])[1]
    if site_path == path and last(site.get("function")) == last(route.get("function")):
        return
    wanted = contract_name(answer)
    for i in answer["covers"]:
        held = routes_named(pack, i, route, path)
        provider_on(held, i)
        targets = targets_in(held)
        here = {"rel": site["file"], "function": str(site.get("function"))}
        need(
            any(names(t, here) for t in targets),
            f"{i}: this route does not hang on the function of call_site; a hook further out does not make the wiring ready",
        )
        need(asks_for(pack, held, path, wanted), f"{i}: this route does not ask contract {wanted}")


def route_on_stack(pack, answer):
    route = (answer["takeover"] or {}).get("route")
    _, path, *_ = pack.line(route, "takeover.route")
    for i in answer["covers"]:
        held = routes_named(pack, i, route, path)
        provider_on(held, i)
        targets = targets_in(held)
        stacks = stacks_of(pack, i)
        own = any(is_route_frame(f) and at_place(pack, route, f) for stack in stacks for f in stack["frames"])
        under = any(
            names(t, f)
            for stack in stacks
            for _, f in hooked(stack, targets, pack.items[i].get("routes", []))
            for t in targets
        )
        need(
            own or under,
            f"the hook of this route is not on the sampled call stacks of {i}: its own frame is absent, and under the generic hook it is not the function it hangs on",
        )


def asks_another(pack, item_id, frame, wanted):
    """The hook at this frame is a route the pack knows, and every one it knows there asks only for other contracts."""
    held = [
        r for r in pack.items[item_id].get("routes", []) if asked_in_the_sample(r) and r.get("ops_called")
    ]
    at = where_of(frame)
    here = [
        r
        for r in held
        if any(names(t, frame) for t in targets_in([r]))
        or (last(r.get("function")) == last(frame["function"]) and at.endswith(str(r.get("file"))))
    ]
    if not here or any(wanted in r["ops_called"] for r in here):
        return False
    return not any(asks_for(pack, [r], pack.resolve(r["file"])[1], wanted) for r in here)


def no_route_on_stack(pack, answer):
    """No hook at the call site or inside it asks for the claimed contract. One that asks for another does not make
    this contract's route any less missing."""
    wanted = contract_name(answer)
    for i in answer["covers"]:
        for stack in stacks_of(pack, i):
            k = through(pack, answer["call_site"], stack)
            if k is None:
                continue
            inside = [
                f for j, f in hooked(stack, targets_of(pack, i), pack.items[i].get("routes", [])) if j <= k
            ]
            inside += [f for f in stack["frames"][:k] if is_route_frame(f)]
            found = [f"{where_of(f)}:{f['function']}" for f in inside if not asks_another(pack, i, f, wanted)]
            need(
                not found,
                f"{i}: an AKLR hook already hangs on call_site or inside it ({found[:2]}): declined or handed back, not a missing route",
            )


def outer_hooks(pack, answer):
    """The functions hooked around the call site, not at it."""
    out = set()
    for i in answer["covers"]:
        for stack in pack.items[i].get("stacks", []):
            k = through(pack, answer["call_site"], stack)
            if k is not None:
                out |= {
                    f"{where_of(f)}:{f['function']}"
                    for _, f in hooked(stack, targets_of(pack, i), pack.items[i].get("routes", []))
                }
    return sorted(out)


OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
}


class Held:
    """A value the record names only by its class or shape: it is not None, and nothing else is known of it."""

    def __eq__(self, other):
        return isinstance(other, Held)

    def __repr__(self):
        return "an object or a tensor"


def as_known(value):
    """A recorded or claimed value as a condition can use it: a dtype by its name, any other object as Held."""
    if isinstance(value, dict):
        return dtype_of(value["dtype"]) if set(value) == {"dtype"} else Held()
    if isinstance(value, str) and value.startswith(("torch.", "c10::")):
        return dtype_of(value)
    return value


def value_of(node, values):
    """The value of an expression out of the given sub-expressions and literals; nothing is ever run."""
    text = squeezed(ast.unparse(node))
    if text in values:
        got = values[text]
        need(
            not isinstance(got, Held),
            f"`{text}` recorded an object or a tensor, so only is None / is not None can be told; such a value is not substituted into a condition yet",
        )
        return got
    if (
        isinstance(node, ast.Compare)
        and len(node.ops) == 1
        and isinstance(node.ops[0], (ast.Is, ast.IsNot))
        and isinstance(node.comparators[0], ast.Constant)
        and node.comparators[0].value is None
        and isinstance(values.get(squeezed(ast.unparse(node.left))), Held)
    ):
        return isinstance(node.ops[0], ast.IsNot)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return [value_of(e, values) for e in node.elts]
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "torch":
        return dtype_of(node.attr)
    if isinstance(node, ast.BoolOp):
        deciding = isinstance(
            node.op, ast.Or
        )  # a true part decides an `or`, a false one an `and`, wherever it is
        unknown = got = None
        for part in node.values:
            try:
                got = value_of(part, values)
            except Unverified as error:
                unknown = error
                continue
            if bool(got) == deciding:
                return got
        if unknown:
            raise unknown
        return got
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.USub)):
        got = value_of(node.operand, values)
        return (not got) if isinstance(node.op, ast.Not) else -got
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right = value_of(node.left, values), value_of(node.right, values)
        need(not isinstance(node.op, ast.Pow) or abs(right) <= 64, "the exponent is too large")
        return OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.Compare):
        left = value_of(node.left, values)
        for op, part in zip(node.ops, node.comparators):
            right = value_of(part, values)
            if not OPERATORS[type(op)](left, right):
                return False
            left = right
        return True
    raise Unverified(f"`{ast.unparse(node)}` in the condition has no value that can be checked")


def of_args(node, args):
    """The value of a local variable's expression: shapes, ranks and dtypes of the args, integers, * and //."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.FloorDiv)):
        left, right = of_args(node.left, args), of_args(node.right, args)
        need(
            type(left) is int and type(right) is int and (right or isinstance(node.op, ast.Mult)),
            "derived does not evaluate to an integer",
        )
        return OPERATORS[type(node.op)](left, right)

    def arg(base):
        found = [a for name, a in args.items() if squeezed(name) == squeezed(ast.unparse(base))]
        need(found, f"derived refers to a name that is not in args: {ast.unparse(base)}")
        return found[0]

    if isinstance(node, ast.Attribute) and node.attr in ("ndim", "dtype"):
        held = arg(node.value)
        return len(held["shape"]) if node.attr == "ndim" else dtype_of(held["dtype"])
    axis = None
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "shape"
    ):
        axis, held = node.slice, arg(node.value.value)
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("size", "dim")
    ):
        held = arg(node.func.value)
        if node.func.attr == "dim" and not node.args:
            return len(held["shape"])
        need(node.func.attr == "size" and len(node.args) == 1, "derived only knows size(i) and dim()")
        axis = node.args[0]
    need(
        axis is not None,
        f"derived can only come from shapes, ranks, dtypes, integer division and multiplication of the arguments: {ast.unparse(node)}",
    )
    try:
        return held["shape"][ast.literal_eval(axis)]
    except (ValueError, TypeError, IndexError):
        raise Unverified(
            f"derived reads a dimension the argument does not have: {ast.unparse(node)}"
        ) from None


def assignments(text, name, number):
    """Every assignment of the name in the function holding the cited condition, in line order."""
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef)
    module = ast.parse(text)
    holding = [f for f in ast.walk(module) if isinstance(f, kinds) and f.lineno <= number <= f.end_lineno]
    scope = max(holding, key=lambda f: f.lineno) if holding else module
    found = []
    for node in ast.walk(scope):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(n, ast.Name) and n.id == name for t in targets for n in ast.walk(t)):
                found.append(node)
    return sorted(found, key=lambda node: node.lineno)


def assigns(text, name, number, line):
    """The assignment of the name on that line, or None."""
    return next((n for n in assignments(text, name, number) if n.lineno <= line <= n.end_lineno), None)


def stores_of(scope, wanted):
    """How many times something under ``scope`` is given a value by the name, in any way of writing it."""
    return sum(
        isinstance(n, ast.Name) and n.id == wanted and isinstance(n.ctx, ast.Store) for n in ast.walk(scope)
    )


def settings_of(module, attribute):
    """(every place of a file that may give the attribute a value, the plain ``<object>.attribute = ...`` among them).
    Any way counts: ``+=``, a tuple, a loop, setattr with this name or one not written out, a class's own default."""
    places, plain = [], []
    for node in ast.walk(module):
        if isinstance(node, ast.Attribute) and node.attr == attribute and isinstance(node.ctx, ast.Store):
            places.append(node)
        elif isinstance(node, ast.Call) and last(ast.unparse(node.func)) in ("setattr", "__setattr__"):
            # setattr(obj, name, value), obj.__setattr__(name, value) and object.__setattr__(obj, name, value)
            said = node.args[-2] if len(node.args) >= 2 else None
            if not (isinstance(said, ast.Constant) and said.value != attribute):
                places.append(node)
        elif isinstance(node, ast.Attribute) and node.attr == "__dict__":
            places.append(node)  # what is written through it is not read here
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "vars"
            and node.args
        ):
            places.append(node)
        elif isinstance(node, ast.ClassDef):
            own = [n for n in node.body if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None]
            places += [n for n in own if stores_of(n, attribute)]
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if len(targets) == 1 and isinstance(targets[0], ast.Attribute) and targets[0].attr == attribute:
                plain.append(node)
    return places, plain


def is_the_objects_file(pack, answer, path, owner):
    """The file is where the call site or the route's target lives, or one of them, or the route, names the class that
    holds the line: an attribute of the same name elsewhere is another object's."""
    route = (answer.get("takeover") or {}).get("route") or {}
    near = [answer["call_site"]["file"], *([route["file"]] if route.get("file") else [])]
    entries = [r for i in answer["covers"] for r in pack.items[i].get("routes", [])]
    named = [
        t for r in entries if last(r.get("function")) == last(route.get("function")) for t in targets_in([r])
    ]
    seen = [pack.resolve(f)[1].resolve() for f in near]
    for target in named:
        parts = target.split(".")
        tries = [Path(*parts[:n]).with_suffix(".py") for n in range(len(parts) - 1, 0, -1)]
        seen += [p.resolve() for root in pack.roots.values() for t in tries if (p := root / t).is_file()][:1]
    if path.resolve() in seen[:1] + seen[len(near) :]:
        return True
    names_in = (ast.walk(ast.parse(p.read_text(errors="replace"))) for p in seen)
    used = {
        n.id if isinstance(n, ast.Name) else n.name
        for w in names_in
        for n in w
        if isinstance(n, (ast.Name, ast.alias))
    }
    return owner is not None and owner in {last(u) for u in used}


def attribute_value(pack, answer, name, how, args):
    """The value of an object's attribute a condition reads ("c.rows"), by the line of another function that sets it.
    It must be the one place of its file that could set it, in the file of the very object as far as the sources tell,
    and its right-hand side must follow from the sampled args through locals that are given a value once. There is no
    weaker reading, for the object itself is not traced from there to here."""
    where = {"file": how["file"], "line": how["line"]}
    _, path, lines, number = pack.line(where, f"derived.{name}")
    text, attribute = "\n".join(lines), last(name)
    module = ast.parse(text)
    places, plain = settings_of(module, attribute)
    set_there = next((n for n in plain if n.lineno <= number <= n.end_lineno), None)
    need(set_there, f"derived.{name}: line {number} of {how['file']} does not assign attribute {attribute}")
    need(
        len(places) == 1,
        f"derived.{name}: {how['file']} may assign attribute {attribute} in more than one place and which one cannot be told",
    )
    holding = [
        n
        for n in ast.walk(module)
        if getattr(n, "lineno", number + 1) <= number <= getattr(n, "end_lineno", 0)
    ]
    owner = max((n for n in holding if isinstance(n, ast.ClassDef)), key=lambda n: n.lineno, default=None)
    ours = is_the_objects_file(pack, answer, path, owner and owner.name)
    need(
        ours,
        f"derived.{name}: {how['file']} has nothing to do with this call; the {attribute} there belongs to another object",
    )
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef)
    function = max((n for n in holding if isinstance(n, kinds)), key=lambda n: n.lineno, default=module)
    taken = {
        a.arg
        for a in ast.walk(getattr(function, "args", ast.arguments([], [], None, [], [], None, [])))
        if isinstance(a, ast.arg)
    }

    def earlier(other, line):
        found = [n for n in assignments(text, other, number) if n.end_lineno < line]
        need(
            stores_of(function, other) == 1 and other not in taken,
            f"{other} gets a value more than once in that function",
        )
        return found[-1] if found else None

    for used in taken | {
        squeezed(a) for a in args
    }:  # a tensor of the call is known by its name there: only while
        need(
            not stores_of(function, used), f"derived.{name}: {used} is assigned again in that function"
        )  # it is not another's
    try:
        return as_written(set_there, name, args, {}, earlier)
    except Exception as error:
        raise Unverified(
            f"derived.{name}: the right side of line {number} cannot be computed from the arguments ({error})"
        ) from None


def as_written(node, name, args, known, earlier=lambda name, line: None):
    """What the source's own right-hand side gives the name, read the same way: shapes of the args, the names
    derived or assigned before, int(), numel(), and tuples unpacked from a shape."""

    def value(v):
        if isinstance(v, ast.Name):
            if v.id in known:
                return known[v.id]
            before = earlier(v.id, node.lineno)  # always a line further up, so this ends
            need(before is not None, f"{v.id} has no readable assignment before this point")
            return as_written(before, v.id, args, known, earlier)
        if (
            isinstance(v, ast.Call)
            and isinstance(v.func, ast.Name)
            and v.func.id == "int"
            and len(v.args) == 1
        ):
            return value(v.args[0])
        if (
            isinstance(v, ast.Call)
            and isinstance(v.func, ast.Attribute)
            and v.func.attr == "numel"
            and not v.args
        ):
            return math.prod(shape(ast.Attribute(v.func.value, "shape")))
        if isinstance(v, ast.BinOp) and isinstance(v.op, (ast.Mult, ast.FloorDiv)):
            left, right = value(v.left), value(v.right)
            if type(left) is int and type(right) is int and (right or isinstance(v.op, ast.Mult)):
                return OPERATORS[type(v.op)](left, right)
        return of_args(v, args)

    def shape(v):
        cut = slice(None)
        if isinstance(v, ast.Subscript) and isinstance(v.slice, ast.Slice):
            ends = (v.slice.lower, v.slice.upper, v.slice.step)
            cut, v = slice(*[None if e is None else ast.literal_eval(e) for e in ends]), v.value
        if (
            isinstance(v, ast.Call)
            and isinstance(v.func, ast.Attribute)
            and v.func.attr == "size"
            and not v.args
        ):
            v = ast.Attribute(v.func.value, "shape")
        need(isinstance(v, ast.Attribute) and v.attr == "shape", "not a shape")
        found = [a for n, a in args.items() if squeezed(n) == squeezed(ast.unparse(v.value))]
        need(found, "the shape is not that of a tensor in args")
        return found[0]["shape"][cut]

    for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
        if isinstance(target, ast.Name) and target.id == name:
            return value(node.value)
        if isinstance(target, ast.Attribute) and "." in name and target.attr == last(name):
            return value(node.value)
        if isinstance(target, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Name) for e in target.elts):
            names = [e.id for e in target.elts]
            if name in names:
                if isinstance(node.value, ast.Tuple) and len(node.value.elts) == len(names):
                    return value(node.value.elts[names.index(name)])
                sizes = shape(node.value)
                need(
                    len(sizes) == len(names),
                    "the number of names unpacked differs from the number of dimensions",
                )
                return sizes[names.index(name)]
    raise Unverified("this form of assignment cannot be read")


def derived_values(pack, answer, text, number):
    args = {a["name"]: a for a in answer["args"]}
    said = answer["declines"].get("derived") or {}
    need(isinstance(said, dict), "derived must be written as {variable: {expr, line}}")
    out = {}
    for name, how in said.items():
        need(
            isinstance(how, dict) and how.get("expr") and type(how.get("line")) is int,
            f"derived.{name} needs expr and line",
        )
        if "." in name:
            need(
                how.get("file"),
                f"derived.{name} is an attribute of an object and needs file: the file and line where it is assigned",
            )
            try:
                said_value = of_args(ast.parse(str(how["expr"]), mode="eval").body, args)
            except SyntaxError:
                raise Unverified(f"derived.{name} is not an expression") from None
            true = attribute_value(pack, answer, name, how, args)
            need(
                said_value == true,
                f"derived.{name} comes to {said_value}; by {how['file']}:{how['line']} it is {true}",
            )
            note = f"derived.{name}: value checked by {how['file']}:{how['line']}; not checked that the object in the condition is the one built there"
            answer["derived_unchecked"] = answer.get("derived_unchecked", []) + [note]
            out[squeezed(name)] = said_value
            continue
        assigned = assigns(text, name, number, how["line"])
        need(assigned, f"derived.{name}: line {how['line']} does not assign {name}")
        try:
            node = ast.parse(str(how["expr"]), mode="eval").body
        except SyntaxError:
            raise Unverified(f"derived.{name} is not an expression") from None
        said_value = of_args(node, args)

        def earlier(other, line, number=number):
            return next((n for n in reversed(assignments(text, other, number)) if n.end_lineno < line), None)

        try:
            true = as_written(assigned, name, args, out, earlier)
        except (
            Exception
        ) as error:  # the source cannot be followed from the sampled args: said, not turned back
            why = f"derived.{name}: the right side of line {how['line']} cannot be computed from the arguments ({error}); only that the line assigns it was checked"
            answer["derived_unchecked"] = answer.get("derived_unchecked", []) + [why]
        else:
            need(
                said_value == true,
                f"derived.{name} comes to {said_value}; by the source on line {how['line']} it is {true}",
            )
        out[name] = said_value
    return out


def in_sample(entry):
    """The recorded calls lie in a sampled window or in the capture of a graph that ran there."""
    return any((entry.get("calls") or {}).get(where) for where in ("window", "capture"))


def in_that_function(pack, frame, file, line, name):
    """The recorded caller's line lies in the very function of the sampled frame, not in one that shares its name."""
    if frame.get("rel", frame.get("file")) != file or last(frame["function"]) != name:
        return False
    try:
        _, path = pack.resolve(file)
    except Unverified:
        return False
    return any(
        n == name and first <= frame["line"] <= end and first <= line <= end
        for n, first, _, end in pack.functions(path)
    )


def is_the_call(pack, answer, group):
    """The recorded calls are the answer's: asked from a function on the stacks of what it covers, with its tensors."""
    at, _, function = str(group.get("caller")).partition(" ")
    file, _, line = at.rpartition(":")
    frames = pack.frames(answer["covers"])
    held = {squeezed(a["name"]): (a.get("shape"), dtype_of(a.get("dtype"))) for a in answer.get("args") or []}
    theirs = {
        squeezed(a["name"]): (a.get("shape"), dtype_of(a.get("dtype"))) for a in group.get("args") or []
    }
    # one side's tensors are all among the other's (a route is not handed every tensor of the op, nor the op
    # every tensor of the route), and a shared name means the same tensor
    mine, its = list(held.values()), list(theirs.values())
    same = bool(mine) and bool(its) and all(held[n] == theirs[n] for n in set(held) & set(theirs))
    same = same and (all(one in mine for one in its) or all(one in its for one in mine))
    from_there = line.isdigit() and any(
        in_that_function(pack, f, file, int(line), last(function)) for f in frames
    )
    return in_sample(group) and from_there and same


def recorded_calls(pack, answer):
    """[(route, group)] of what the probe saw the route asked for this very call; it may have been asked for others."""
    said = answer["declines"]
    _, path, _, number = pack.line(said, "declines")
    here = {f"{path.resolve().relative_to(pack.tree.resolve())}:{n}" for n in range(number, number + 6)}
    return here, [
        (route, group)
        for route in pack.recorded.get("routes") or []
        for group in route.get("groups") or []
        if is_the_call(pack, answer, group)
    ]


def of_the_condition(pack, answer, here, calls):
    """The calls of the routes and selectors the cited condition belongs to: the one whose own function holds the line,
    and any that read it there (a helper's). Another asked at the same place with the same tensors says nothing of it."""
    _, path, _, number = pack.line(answer["declines"], "declines")
    file = str(path.resolve().relative_to(pack.tree.resolve()))
    holds = [f for f in pack.functions(path) if f[1] <= number <= f[3]]
    holder = max(holds, key=lambda f: f[1], default=None)

    def belongs(route):
        own = holder and route.get("file") == file and last(route.get("function")) == holder[0]
        if own and holder[1] <= (route.get("line") or 0) <= holder[3]:
            return True
        return any(read.get("at") in here for g in route.get("groups") or [] for read in g.get("reads") or [])

    return [(route, group) for route, group in calls if belongs(route)]


def recorded_value(group, here, key):
    """The value a part of the condition had in the sampled calls of one group of the probe's record. Never a guess: calls
    that differ in it, or a value that was not taken down, leave the condition open."""
    reads = [
        read
        for read in group.get("reads") or []
        if read.get("at") in here and squeezed(read.get("source")) == squeezed(key)
    ]
    need(reads, f"{key}: in the record this condition never read it")
    values = [as_known(v["value"]) for read in reads for v in read.get("values") or [] if in_sample(v)]
    short = [read.get("missing") for read in reads if read.get("missing") or not read.get("values")]
    need(
        values and not short,
        f"{key}: its value was not recorded ({short[0] if short else 'absent from the sampling window'})",
    )
    need(len({repr(v) for v in values}) == 1, f"{key}: its value differs between the calls at this place")
    return values[0]


def declines_every_recorded_call(pack, answer, source, values, open_):
    """The condition holds for each group of the sampled calls, with what the route read in it. The answer's own values
    have to be those of one of them: a claim about calls that never came is none."""
    first = next(iter(open_))
    need(
        pack.recorded.get("recorded"),
        f"{first}: its value cannot be derived (only shapes, ranks, dtypes of args and literals in the source are known) and this sample has no record of the attributes the route read",
    )
    here, calls = recorded_calls(pack, answer)
    calls = of_the_condition(pack, answer, here, calls)
    need(calls, f"{first}: the record has none of the calls in which this place asked this route")
    cut = [r for r, _ in calls if in_sample({"calls": r.get("truncated")})]
    need(
        not cut,
        f"{first}: some calls of this route in the sampling window were past the group limit and not recorded, so the record is incomplete",
    )
    seen, passed = [], 0
    for _, group in calls:
        true = {squeezed(key): recorded_value(group, here, key) for key in open_}
        seen.append(true)
        if (
            bool(value_of(condition_of(source, values | true), values | true))
            != answer["declines"]["declines_when"]
        ):
            passed += sum((group.get("calls") or {}).get(where) or 0 for where in ("window", "capture"))
    said = {squeezed(key): as_known(value) for key, value in open_.items()}
    need(said in seen, f"written as {said}, recorded as {seen[0]}")
    need(
        not passed,
        f"by the record this place had {passed} calls in which this condition did not make the route give up",
    )


def not_served_by_the_record(pack, answer):
    """The probe also took down what the route gave back: a call it served was not declined, whatever the line says."""
    if not pack.recorded.get("recorded"):
        return
    here, calls = recorded_calls(pack, answer)
    claimed = (answer.get("takeover") or {}).get("route") or (answer.get("fused") or {}).get("route") or {}

    def is_claimed(route):
        return last(route.get("function")) == last(claimed.get("function")) and str(
            claimed.get("file", "")
        ).endswith(str(route.get("file")))

    # what the route the answer names gave back; where the record has no such route, the condition's own
    if any(is_claimed(r) for r in pack.recorded.get("routes") or []):
        ours = [g for r, g in calls if is_claimed(r)]
    else:
        ours = [g for _, g in of_the_condition(pack, answer, here, calls)]
    served = [
        r
        for g in ours
        for r in g.get("returned") or []
        if in_sample(r) and r.get("kind") in ("served", "answered")
    ]
    need(not served, "by the record this route took the call at this place and did not hand it back")


def branch_taken(text, number, line):
    """How the condition on a line came out when the function returned from another: True in its own branch, False in
    the other one, None where the return lies in neither and the condition alone did not decide it."""
    found = [
        n
        for n in ast.walk(ast.parse(text))
        if isinstance(n, ast.If) and n.test.lineno <= number <= n.test.end_lineno
    ]
    one = max(found, key=lambda n: n.lineno, default=None)
    if one is None:
        return None
    for came_out, branch in ((True, one.body), (False, one.orelse)):
        if branch and branch[0].lineno <= line <= branch[-1].end_lineno:
            return came_out
    return None


def returned_there(pack, answer, text, number):
    """Whether the probe saw the route hand every one of these calls back in the branch that the answer names: the line
    of the `return` that ran is a fact, and no value has to be known. False where the record does not say it; a return
    in the branch that the answer rules out, or before the condition was reached, contradicts it."""
    if not pack.recorded.get("recorded"):
        return False
    _, path, _, _ = pack.line(answer["declines"], "declines")
    lines_of_it, calls = recorded_calls(pack, answer)
    calls = of_the_condition(pack, answer, lines_of_it, calls)
    ends = [r for _, g in calls for r in g.get("returned") or [] if in_sample(r)]
    if not ends or any(not r.get("at") or r.get("kind") != "fallback" for r in ends):
        return False
    here = str(path.resolve().relative_to(pack.tree.resolve()))
    holder = [f for f in pack.functions(path) if f[1] <= number <= f[3]]
    function = max(holder, key=lambda f: f[1], default=None)
    lines = sorted({int(r["at"].rpartition(":")[2]) for r in ends if r["at"].rpartition(":")[0] == here})
    if function is None or not lines or any(r["at"].rpartition(":")[0] != here for r in ends):
        return False
    if not all(function[1] <= n <= function[3] for n in lines):  # the condition lies in a helper of the route
        return False
    early = [n for n in lines if n < number]
    need(
        not early,
        f"by the record this place actually returned at line {early[0] if early else 0} and never reached this condition",
    )
    came_out = [branch_taken(text, number, n) for n in lines]
    wrong = [
        n for n, one in zip(lines, came_out) if one is not None and one != answer["declines"]["declines_when"]
    ]
    need(
        not wrong,
        f"by the record this place actually returned at line {wrong[0] if wrong else 0}, the opposite of the branch written",
    )
    return None not in came_out


def values_as_claimed(pack, answer, text, number):
    """(the values given for parts of a condition, each tied to a sampled argument or to a literal of the file, those
    that neither settles)."""
    open_ = {}
    args = {a["name"]: a for a in answer["args"]}
    out = derived_values(pack, answer, text, number)
    for key, said in (answer["declines"].get("values") or {}).items():
        name = squeezed(key)
        if name in out:
            need(said == out[name], f"{key} is written as {said}; derived gives {out[name]}")
            continue
        found = re.fullmatch(
            r"(\w+(?:\.\w+)*?)(\.shape\[(-?\d+)\]|\.size\((-?\d+)\)|\.ndim|\.dim\(\)|\.dtype)",
            name,
        )
        if found and found[1] in args:
            arg, what = args[found[1]], found[2]
            if what == ".dtype":
                true, said = dtype_of(arg["dtype"]), dtype_of(said)
            elif what in (".ndim", ".dim()"):
                true = len(arg["shape"])
            else:
                axis = int(found[3] or found[4])
                need(
                    -len(arg["shape"]) <= axis < len(arg["shape"]),
                    f"{key}: {found[1]} has no such dimension",
                )
                true = arg["shape"][axis]
        elif re.fullmatch(r"[A-Za-z_]\w*", name):
            try:
                written = [ast.literal_eval(v) for v in literals(text, name, number)]
            except (ValueError, SyntaxError):
                raise Unverified(f"{key}: the value in the source is not a literal") from None
            need(
                len({repr(v) for v in written}) == 1,
                f"{key}: this file has no single literal value for it",
            )
            true = written[0]
        else:
            open_[key] = said  # an object's attribute: only the probe's record can say it
            continue
        need(said == true, f"{key} is written as {said}; by the arguments or the source it should be {true}")
        out[name] = true
    return out, open_


def condition_declines(pack, answer):
    said = answer["declines"]
    package, _, lines, number = pack.line(said, "declines")
    need(package == "aklr", "declines is not a condition of the AKLR tree")
    source = str(said.get("source", "")).strip()
    need(source, "declines.source is empty")
    held = squeezed(" ".join(lines[number - 1 : number + 5]))
    need(
        squeezed(source) in held and squeezed(source)[:8] in squeezed(lines[number - 1]),
        "that line is not the condition text given",
    )
    values, open_ = values_as_claimed(pack, answer, "\n".join(lines), number)
    need(values or open_, "declines.values is empty")
    need(type(said.get("declines_when")) is bool, "declines_when must be true or false")
    settled = returned_there(pack, answer, "\n".join(lines), number)
    if open_:
        if not settled:
            declines_every_recorded_call(pack, answer, source, values, open_)
    else:
        got = bool(value_of(condition_of(source, values), values))
        need(
            got == said["declines_when"],
            f"with the arguments substituted this condition is {got}, which does not make the route give up",
        )
    not_served_by_the_record(pack, answer)


RESHAPES = r"\.(view|reshape|flatten|unflatten|view_as|reshape_as|squeeze|unsqueeze)\s*\(|\brearrange\s*\("


# bytes per element, to check a view that reads the same bytes as another dtype
WIDTHS = {
    **dict.fromkeys(("float64", "int64", "uint64", "complex64"), 8),
    **dict.fromkeys(("float32", "int32", "uint32"), 4),
    **dict.fromkeys(("bfloat16", "float16", "int16", "uint16"), 2),
    **dict.fromkeys(
        ("int8", "uint8", "bool", "float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e8m0fnu"), 1
    ),
}
# methods that change the values' numeric format; ``to`` is read by its arguments
CONVERTS = {
    "float",
    "half",
    "bfloat16",
    "int",
    "long",
    "short",
    "double",
    "byte",
    "char",
    "bool",
    "type",
    "type_as",
}
DTYPE_VIEW = r"view\s*\(\s*(dtype\s*=\s*)?torch\.\w+\s*\)"


def viewed_as(call):
    """The dtype a ``.view`` call reads its tensor as, or None where it only reshapes."""
    if not (isinstance(call.func, ast.Attribute) and call.func.attr == "view"):
        return None
    for node in [*call.args[:1], *[k.value for k in call.keywords if k.arg == "dtype"]]:
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "torch":
            return dtype_of(node.attr)
    return None


def to_converts(call):
    """``.to`` of anything that is not plainly a device may change the dtype."""

    def device(node):
        named = isinstance(node, ast.Constant) and isinstance(node.value, str)
        return named or "device" in ast.unparse(node).lower()

    return not all(map(device, call.args)) or any(k.arg in ("dtype", "other") for k in call.keywords)


def dtype_views(lines, number):
    """[(dtype, whether a numeric conversion is in the same chain)] of the method chains, on the line, that view
    their tensor as another dtype. The dtype is the one of the chain's last such view."""
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        return []
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    out = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and node.lineno <= number <= node.end_lineno and viewed_as(node)):
            continue
        outer = node
        while True:
            up = parents.get(outer)
            if isinstance(up, (ast.Attribute, ast.Subscript)) and up.value is outer:
                outer = up
            elif isinstance(up, ast.Call) and up.func is outer:
                outer = up
            else:
                break
        chain, at = [], outer
        while isinstance(at, (ast.Call, ast.Attribute, ast.Subscript)):
            if isinstance(at, ast.Call):
                chain.append(at)
                at = at.func
            else:
                at = at.value
        called = [c for c in chain if isinstance(c.func, ast.Attribute)]
        converts = any(c.func.attr in CONVERTS or c.func.attr == "to" and to_converts(c) for c in called)
        out[outer] = (next(viewed_as(c) for c in chain if viewed_as(c)), converts)
    return list(out.values())


def as_viewed(pack, takeover, said, shape, dtype):
    """(shape, dtype, note) the contract is asked with: the arg reshaped on the cited line. A view that reads the
    same bytes as another dtype is checked by its bytes, and its dtype is the stated one or else the line's."""
    view, line, stated = said.get("view"), said.get("at"), said.get("dtype")
    need(
        isinstance(view, list) and view and all(type(d) is int and d > 0 for d in view),
        "view needs a positive integer for every dimension",
    )
    where = {"file": said.get("file") or (takeover.get("route") or {}).get("file")}
    where["line"] = int(line) if str(line).isdigit() else None
    _, _, lines, number = pack.line(where, "the at of view")
    text = lines[number - 1].split("#")[0]
    here = f"{where['file']}:{number}"
    if stated is None and not re.search(DTYPE_VIEW, text):
        need(math.prod(view) == math.prod(shape), f"view {view} and argument {shape} differ in element count")
        need(re.search(RESHAPES, text), f"line {here} has no view / reshape / flatten")
        need(not re.search(r"view\s*\(\s*torch\.", text), f"{here} is a view that changes the dtype")
        return view, dtype, None
    views = dtype_views(lines, number)
    reshaped = bool(re.search(RESHAPES, re.sub(DTYPE_VIEW, "", text)))
    note = None
    if stated is None:
        read = {d for d, _ in views}
        need(len(read) == 1 and reshaped, f"{here} is a view that changes the dtype")
        [new] = read
        note = f"the dtype of the view is read from line {here}: {new}"
    else:
        new = dtype_of(stated)
        views = [v for v in views if v[0] == new]
        need(views, f"line {here} has no bitwise view as {new}")
    need(
        not any(converts for _, converts in views),
        f"the calls chained on {here} include a numeric conversion, not a bitwise retype",
    )
    need(dtype in WIDTHS and new in WIDTHS, f"the width of an element of {dtype} or {new} is not known")
    need(
        math.prod(view) * WIDTHS[new] == math.prod(shape) * WIDTHS[dtype],
        f"view {view} ({new}) and argument {shape} ({dtype}) differ in total bytes",
    )
    if not reshaped:
        only = [*shape[:-1], shape[-1] * WIDTHS[dtype] // WIDTHS[new]] if shape else None
        need(
            view == only,
            f"{here} only changes the dtype without reshaping, so the shape can only be the last dimension converted by bytes, {only}",
        )
    return view, new, note


def view_strides(shape, stride, view):
    """The strides ``view`` has over a tensor of ``shape`` and ``stride`` without a copy, else None (torch's rule)."""
    out, at = [0] * len(view), len(view) - 1
    base, chunk, seen = stride[-1], 1, 1
    for d in range(len(shape) - 1, -1, -1):
        chunk *= shape[d]
        if d == 0 or (shape[d - 1] != 1 and stride[d - 1] != chunk * base):
            while at >= 0 and (seen < chunk or view[at] == 1):
                out[at] = seen * base
                seen *= view[at]
                at -= 1
            if seen != chunk:
                return None
            if d > 0:
                base, chunk, seen = stride[d - 1], 1, 1
    return out if at == -1 else None


def read_as(shape, stride, dtype, new):
    """(shape, strides) of the same memory with its elements read as ``new``, else None."""
    if new == dtype:
        return shape, stride
    a, b = WIDTHS[dtype], WIDTHS[new]
    if stride[-1] != 1 or shape[-1] * a % b or any(s * a % b for s in stride[:-1]):
        return None
    return [*shape[:-1], shape[-1] * a // b], [*(s * a // b for s in stride[:-1]), 1]


def span(shape, stride):
    """Elements from the first one of a strided tensor to its last."""
    return 1 + sum((d - 1) * s for d, s in zip(shape, stride))


def recorded_strides(pack, answer, shape, dtype):
    """The different strides the sample recorded for tensors of this shape and dtype."""
    key = (tuple(shape), dtype)
    out = [
        a.get("stride")
        for a in pack.native_args(answer["covers"])
        if (tuple(a["shape"]), dtype_of(a.get("dtype"))) == key
    ]
    out.append(pack.traced_args(answer)[0].get(key))
    return [list(s) for n, s in enumerate(out) if s and len(s) == len(shape) and s not in out[:n]]


def viewed_stride(records, shape, dtype, view, new, stated):
    """(the strides the contract is asked with, None for contiguous; a note) for ``view`` of a sampled tensor.
    A stride the answer states has to be one the sample's strides give through this view."""
    derived = []
    for stride in records:
        read = read_as(shape, stride, dtype, new)
        got = view_strides(*read, view) if read else None
        if got is not None and got not in derived:
            derived.append(got)

    def alike(one, other):  # the stride of a dim of one element reaches nothing
        return all(d == 1 or a == b for d, a, b in zip(view, one, other))

    if stated is not None:
        need(
            isinstance(stated, list)
            and len(stated) == len(view)
            and all(type(s) is int and s >= 0 for s in stated),
            f"stride needs as many non-negative integers as view {view}",
        )
        need(
            records,
            f"the sample recorded no stride for the argument of shape {shape}, so stride {stated} cannot be checked",
        )
        width, was = (1, 1) if new == dtype else (WIDTHS[new], WIDTHS[dtype])
        need(
            any(span(view, stated) * width <= span(shape, s) * was for s in records),
            f"view {view} with stride {stated} spans more than the original tensor ({shape}, stride {records[0]})",
        )
        for one in derived:
            if alike(stated, one):
                return one, None
        got = f"this reshape gives {derived[0]}" if derived else "it cannot become this view"
        raise Unverified(
            f"stride {stated} does not match the sample: the sample recorded {records[0]}, {got}"
        )
    if derived:
        if alike(derived[0], [math.prod(view[n + 1 :]) for n in range(len(view))]):
            return derived[0], None
        return (
            derived[0],
            f"binding asked with the sampled stride: {shape} stride {records[0]}, view {view} stride {derived[0]}",
        )
    if records:
        return (
            None,
            f"sampled stride {records[0]} cannot become view {view} (a copy would be needed); binding asked as contiguous memory",
        )
    return None, None


OVERLAYS = {}


def as_served(tree):
    """The tree with measured/schemas read in place of the committed files, as the service reads them."""
    tree = tree.resolve()
    if tree not in OVERLAYS:
        measured = tree / "measured" / "schemas"
        OVERLAYS[tree] = tree
        if measured.is_dir():
            made = Path(tempfile.mkdtemp(prefix="aklr_served_"))
            atexit.register(shutil.rmtree, made, ignore_errors=True)
            shutil.copytree(tree / "aklr", made / "aklr", ignore=shutil.ignore_patterns("__pycache__"))
            for path in measured.rglob("*.json"):
                if (made / path.relative_to(measured)).is_file():
                    shutil.copyfile(path, made / path.relative_to(measured))
            OVERLAYS[tree] = made
    return OVERLAYS[tree]


def contract_takes(pack, answer):
    """AKLR's own key function takes the call as the answer says the arguments are passed."""
    next(bound(pack, answer))


def bound(pack, answer, spread=None, as_written=False):
    """(contract, key) for every way AKLR takes the call as the answer passes it; Unverified when there is none.
    ``spread`` collects the other keys the call may bind to through values a sample of tensors does not show and
    no cited source line settles (see ``variants``). ``as_written``: a tensor is handed over only as the answer
    writes it, never turned into the matrix behind a transposed view."""
    takeover = answer["takeover"]
    wanted, params = takeover.get("contract"), takeover.get("params")
    need(wanted and isinstance(params, dict) and params, "takeover gives no contract or no params")
    need(
        (pack.tree / "aklr/core/contract/registry.py").is_file(),
        "the AKLR tree has no contract registry, so binding cannot be called",
    )
    served = as_served(pack.tree)
    sys.path[:0] = [p for p in (str(served), str(HERE)) if p not in sys.path]
    import aklr_bind

    from aklr.core.contract import registry

    of_tree = Path(registry.__file__).resolve().is_relative_to(served.resolve())
    need(of_tree, "the AKLR imported is not that of the trusted tree")
    ContractRegistry = registry.ContractRegistry

    found = [c for c in ContractRegistry.default().contracts() if c.contract_id == wanted]
    need(found, f"the tree has no contract {wanted}")
    contract = found[0]
    held = aklr_bind.Contract(contract)
    stand = aklr_bind.Stand()
    args = {a["name"]: a for a in answer["args"]}
    sampled = strides_sampled(pack, answer)
    tensors = held.inputs | held.outputs
    call = {p.name: p.default for p in contract.api_params}
    where, forms = {}, []
    for name, value in params.items():
        if name in tensors:
            viewed = value if isinstance(value, dict) else None
            value = viewed.get("arg") if viewed else value
            need(value in args, f"params.{name} is not a name in args: {value}")
            arg = args[value]
            dtype = aklr_bind.torch_dtype(dtype_of(arg["dtype"]))
            need(dtype is not None, f"unknown dtype: {arg['dtype']}")
            where[name] = dtype
            if viewed:
                was = dtype_of(arg["dtype"])
                if "view" in viewed or "stride" not in viewed:
                    view, new, note = as_viewed(pack, takeover, viewed, arg["shape"], was)
                else:  # the arg as it is, only its strides stated
                    view, new, note = list(arg["shape"]), was, None
                if new != was:
                    where[name] = aklr_bind.torch_dtype(new)
                    need(where[name] is not None, f"unknown dtype: {new}")
                records = recorded_strides(pack, answer, arg["shape"], was)
                strides, by = viewed_stride(records, arg["shape"], was, view, new, viewed.get("stride"))
                for said in (note, by and f"params.{name} {by}"):
                    if said and said not in answer.get("view_notes", []):
                        answer["view_notes"] = [*answer.get("view_notes", []), said]
                forms.append(aklr_bind.forms_of(view, strides)[: 1 if as_written else None])
                continue
            stride = sampled.get((tuple(arg["shape"]), dtype_of(arg["dtype"])))
            forms.append(aklr_bind.forms_of(list(arg["shape"]), stride)[: 1 if as_written else None])
        else:
            need(name in call, f"contract {wanted} has no parameter {name}")
            if isinstance(value, dict):
                need("value" in value, f"params.{name} must be written as {{value, at}}")
                value = value["value"]
            as_dtype = isinstance(value, str) and aklr_bind.torch_dtype(value)
            listed = any(a.param_name == name and value in a.values for a in contract.attrs.values())
            call[name] = value if listed else as_dtype or value
    attrs = {}
    for name, attr in contract.attrs.items():
        if attr.param_name is None:
            attrs[name] = any(s.present_when == name and t in where for t, s in held.inputs.items())
        else:
            attrs[name] = attr.default if call.get(attr.param_name) is None else call[attr.param_name]
    errors, found = [], False
    for combo in aklr_bind.itertools.product(*forms):
        trial = dict(call)
        for (name, dtype), (dims, strides, _) in zip(where.items(), combo):
            trial[name] = stand.make(dims, dtype, strides)
        for made in held.made_outputs(trial, attrs):
            full = dict(trial) | {name: stand.make(dims, dtype) for name, (dims, dtype) in made.items()}
            keys = []
            try:
                keys.append(held.key_of(full))
            except (LookupError, TypeError, ValueError, ArithmeticError, RuntimeError) as error:
                errors.append(f"{type(error).__name__}: {str(error)[:120]}")
            # a layout variant is marked on the tensor object, which a sample does not record
            keys += [held.marked_key(full, marks) for marks in held.marks[1:]]
            for key in keys:
                if key is None:
                    errors.append("the key is empty")
                    continue
                found = True
                if spread is not None:
                    open_, others = variants(held, full, key, spread["fixed"])
                    spread["open"].update(open_)
                    spread["keys"] += [(held, chosen, other) for chosen, other in others]
                    attrs_of = {
                        a.param_name: n for n, a in contract.attrs.items() if a.param_name is not None
                    }
                    spread["names"] = attrs_of
                yield held, key
    if not found:
        raise NotTaken(
            f"AKLR's binding does not take these arguments: {errors[0] if errors else 'it cannot give the output wanted'}"
        )


def variants(held, call, key, fixed):
    """({name: default}, [({name: value}, key)]): the attrs and scalars, not in ``fixed``, whose other values make
    another key, and the key of every combination of their values. A sample of tensors shows none of them, so the
    default does not stand for what the caller passes."""
    import aklr_bind

    c = held.contract
    ways = {a.param_name: (a.values, a.default) for a in c.attrs.values() if a.param_name is not None}
    ways |= {
        n: (aklr_bind.scalar_values(s), s.default)
        for n, s in c.inputs.items()
        if n not in held.inputs | held.outputs
    }

    def keyed(chosen):
        try:
            return held.key_of(dict(call) | chosen)
        except (LookupError, TypeError, ValueError, ArithmeticError, RuntimeError):
            return None

    open_ = {
        name: (values, default)
        for name, (values, default) in ways.items()
        if name not in fixed and any(keyed({name: value}) not in (None, key) for value in values)
    }
    out = []
    for combo in itertools.product(*[values for values, _ in open_.values()]):
        chosen = dict(zip(open_, combo))
        other = keyed(chosen)
        if other is not None:
            out.append((chosen, other))
    return {name: default for name, (_, default) in open_.items()}, out


def passed_values(pack, answer):
    """({parameter: value}, notes): the values of ``takeover.params`` given with the source line that passes them."""
    takeover = answer["takeover"]
    out, notes = {}, []
    for name, said in (takeover.get("params") or {}).items():
        if not (isinstance(said, dict) and "value" in said):
            continue
        value, line = said["value"], said.get("at")
        file = said.get("file") or (takeover.get("route") or {}).get("file") or answer["call_site"]["file"]
        try:
            where = {"file": file, "line": int(line) if str(line).isdigit() else None}
            _, _, lines, number = pack.line(where, "the at of value")
        except Unverified as error:
            notes.append(f"{name}: {error}")
            continue
        if isinstance(value, str):
            pattern = rf"""["']{re.escape(value)}["']|\btorch\.{re.escape(value)}\b"""
        else:
            pattern = rf"(?<![\w.]){re.escape(repr(value))}(?![\w.])"
        if re.search(pattern, lines[number - 1].split("#")[0]):
            out[name] = value
        else:
            notes.append(f"{name}: line {file}:{number} does not write {value!r}")
    return out, notes


def statuses(pack, answer, spread=None):
    """What the schemas as served have at each key the claimed call binds to: "usable" is measured and passing."""
    takes = list(bound(pack, answer, spread, as_written=True))
    import aklr_bind

    from aklr.core.contract import registry

    tree = aklr_bind.Tree.__new__(
        aklr_bind.Tree
    )  # only its lookup of one key, not its search over every contract
    tree.registry, tree.schemas = registry.ContractRegistry.default(), {}
    names = [k["name"] for i in answer["covers"] for k in pack.items[i].get("kernels", [])]
    carried = frozenset(formats([*names, *(a.get("dtype") for a in answer["args"])]))

    def status(held, key):
        return tree.point(held, key, carried, formats)["status"]

    if spread is not None:
        spread["statuses"] = [
            (tuple(sorted(chosen.items(), key=str)), status(h, k)) for h, chosen, k in spread["keys"]
        ]
    return [status(held, key) for held, key in takes]


def turned_and_flagged(pack, answer):
    """How to write ``params`` so that the contract takes them: the fewest tensors given as the matrix before a
    transpose and flags added or flipped. A sentence for the answer's author."""
    from aklr.core.contract import registry

    takeover = answer["takeover"]
    wanted, params = takeover.get("contract"), takeover["params"]
    [contract] = [c for c in registry.ContractRegistry.default().contracts() if c.contract_id == wanted]
    args = {a["name"]: a for a in answer["args"]}
    sampled = strides_sampled(pack, answer)
    flags = {a.param_name for a in contract.attrs.values() if a.param_name and set(a.values) == {True, False}}
    choices = []  # [(parameter, value or None to leave it out, the arg to add, what to say)]
    for name, value in params.items():
        said = value["value"] if isinstance(value, dict) and "value" in value else value
        if type(said) is bool:
            choices.append([None, (name, not said, None, f"set {name} to {not said}")])
        elif (
            isinstance(value, str)
            and value in args
            and transposed(
                args[value]["shape"],
                sampled.get((tuple(args[value]["shape"]), dtype_of(args[value].get("dtype")))),
            )
        ):
            turned = args[value] | {
                "name": f"{value} (before transpose)",
                "shape": args[value]["shape"][::-1],
            }
            say = f"pass {name} the matrix before transpose {turned['shape']} (drop the transpose flag)"
            choices.append([None, (name, turned["name"], turned, say)])
    choices += [[None, (name, True, None, f"add {name}=True")] for name in sorted(flags - set(params))]
    changes = [[c for c in combo if c] for combo in itertools.islice(itertools.product(*choices), 512)]
    found, fewest = [], None
    for combo in sorted(filter(None, changes), key=len)[:64]:  # each try asks the binding
        if fewest is not None and len(combo) > fewest:
            break
        other = answer | {
            "args": answer["args"] + [arg for _, _, arg, _ in combo if arg],
            "takeover": takeover | {"params": params | {name: value for name, value, _, _ in combo}},
        }
        try:
            next(bound(pack, other, as_written=True))
        except Exception:  # not a way to write it
            continue
        fewest = len(combo)
        found.append(", ".join(say for _, _, _, say in combo))
    return (
        "these bind: " + "; or ".join(found[:2])
        if found
        else "changing only transpose and boolean flags does not bind it"
    )


def unbound(pack, answer):
    """None when the contract takes ``params`` exactly as written, else why not and how to write them."""
    try:
        next(bound(pack, answer, as_written=True))
        return None
    except Exception as error:  # what cannot be asked is not shown to bind
        why = str(error) if isinstance(error, Unverified) else f"{type(error).__name__}: {str(error)[:160]}"
    try:
        return f"{why}; {turned_and_flagged(pack, answer)}"
    except Exception:  # no contract to try other ways against
        return why


def not_written(pack, answer):
    """The tensors the contract cannot do without that ``params`` does not name; none where that cannot be asked."""
    takeover = answer["takeover"]
    try:
        import aklr_bind

        from aklr.core.contract import registry

        found = registry.ContractRegistry.default().contracts()
        contract = next(c for c in found if c.contract_id == takeover.get("contract"))
        inputs = aklr_bind.Contract(contract).inputs
    except Exception:  # no contract to read: what was written is all there is to judge
        return []
    return sorted(n for n, s in inputs.items() if s.present_when is None and n not in takeover["params"])


def places_of(names, entry):
    """{argument's name: its position in a recorded call}, each a place of its own with that shape and dtype; None when
    the call does not hold them all."""
    out = {}
    for name, arg in names.items():
        fits = [
            n
            for n, a in enumerate(entry.get("args") or [])
            if n not in out.values()
            and a.get("shape") == arg["shape"]
            and dtype_of(a.get("dtype")) == dtype_of(arg["dtype"])
        ]
        if not fits:
            return None
        out[name] = fits[0]
    return out


def asked_with(answer, places, entry):
    """The answer with the tensors of another recorded call in the places of its own; None where the way it passes them
    is written for one size only."""
    was = {a["name"]: a for a in answer["args"]}
    args, params = [], dict(answer["takeover"]["params"])
    for name, n in places.items():
        now = entry["args"][n]
        used = [k for k, v in params.items() if (v.get("arg") if isinstance(v, dict) else v) == name]
        if now.get("shape") is None:  # not passed in this call
            for k in used:
                del params[k]
            continue
        if not flat(now["shape"]):
            return None
        if now["shape"] != was[name]["shape"] and any(
            "view" in params[k] for k in used if isinstance(params[k], dict)
        ):
            return None
        args.append(was[name] | {"shape": now["shape"], "dtype": dtype_of(now["dtype"])})
    written = [v.get("value") if isinstance(v, dict) else v for v in params.values()]
    written = {v for v in written if type(v) is int}
    for name, n in places.items():
        now = entry["args"][n].get("shape")
        if flat(now) and any(
            d in written and (axis >= len(now) or now[axis] != d) for axis, d in enumerate(was[name]["shape"])
        ):
            return None
    others = [a for a in answer["args"] if a["name"] not in places]
    return answer | {"args": [*args, *others], "takeover": answer["takeover"] | {"params": params}}


def is_told_apart(names, places, entry):
    """Tensors of the answer with one shape and dtype could each be in the other's place of the record: that matters as
    soon as another call has different shapes there."""
    looks = {}
    for name, n in places.items():
        kind = (tuple(names[name]["shape"]), dtype_of(names[name]["dtype"]))
        looks.setdefault(kind, set()).add(json.dumps(entry["args"][n].get("shape")))
    return all(len(shapes) == 1 for shapes in looks.values())


def taken_calls(pack, answer):
    """({item: how much of its recorded calls the contract takes}, {item: why it takes none of them}, how many calls could
    not be asked about). An answer passes the tensors of one call, and what it covers may launch the kernel with others:
    each is bound the same way. By launches or by elements, whichever leaves less."""
    params = answer["takeover"]["params"].values()
    asked = {v.get("arg") if isinstance(v, dict) else v for v in params if isinstance(v, (dict, str))}
    names = {a["name"]: a for a in answer["args"] if a["name"] in asked and flat(a.get("shape"))}
    calls = [(i, e) for i in answer["covers"] for e in pack.items[i].get("native_args", [])]
    base = next(((e, at) for _, e in calls if names and (at := places_of(names, e))), None)
    if base is None:
        return {}, {}, 0
    entry, places = base
    counts, why, unasked, known = {}, {}, 0, {}
    for i, one in calls:
        if one.get("op") != entry.get("op") or len(one.get("args") or []) != len(entry["args"]):
            continue
        held = [one["args"][n] for n in places.values()]
        if not is_told_apart(names, places, one):
            unasked += one.get("events") or 0
            continue
        key = json.dumps([(a.get("shape"), a.get("dtype"), a.get("stride")) for a in held])
        if key not in known:
            other = asked_with(answer, places, one)
            try:
                known[key] = None if other is None else (next(bound(pack, other, as_written=True)) and "")
            except NotTaken as error:
                known[key] = str(error)[:200]
            except Exception:  # not asked, which is no refusal
                known[key] = None
        if known[key] is None:
            unasked += one.get("events") or 0
            continue
        events = one.get("events") or 1
        elements = events * sum(math.prod(a["shape"]) for a in held if flat(a.get("shape")))
        counts.setdefault(i, [0, 0, 0, 0])
        counts[i] = [
            n + m
            for n, m in zip(counts[i], (events, elements, *((0, 0) if known[key] else (events, elements))))
        ]
        if known[key]:
            why.setdefault(i, known[key])
    for i in counts:  # launches the sample holds only under another operator's name
        kinds = Counter()
        for one in pack.items[i].get("native_args", []):
            kinds[one.get("op"), len(one.get("args") or [])] += one.get("events") or 0
        # the records of one launch by two operators may differ by a few: they are not calls of another kind
        unasked += max(0, int(0.99 * max(kinds.values())) - kinds[entry.get("op"), len(entry["args"])])
    part = {i: round(min(c[2] / c[0], c[3] / c[1] if c[1] else 1.0), 4) for i, c in counts.items()}
    return part, {i: why[i] for i, p in part.items() if not p}, unasked


def only_what_is_taken(pack, answer):
    """[the answer for the items the contract takes calls of, one left open for those it takes none of]."""
    part, why, unasked = taken_calls(pack, answer)
    said = (
        [
            f"{unasked} other calls cannot be rewritten this way or are recorded under another operator, and were not checked one by one"
        ]
        if unasked
        else []
    )
    if unseen := [i for i in answer["covers"] if i not in part]:
        said.append(f"no call of {', '.join(unseen)} was checked with these arguments")
    if said:
        answer["calls_not_asked"] = "; ".join(said)
    left = [i for i in answer["covers"] if i not in why]
    if low := {i: p for i, p in part.items() if i in left and p < 1}:
        answer["taken"] = low
    if not why:
        return [answer]
    rest = {
        **{k: answer.get(k) for k in ("call_site", "why")},
        "id": f"{answer.get('id')}/not-taken",
        "claimed_verdict": answer["verdict"],
        "verdict": "undecided",
        "covers": sorted(why),
        "share": round(sum(pack.shares[i] for i in why), 6),
        "rejected_because": [
            f"contract {answer['takeover']['contract']} takes none of the calls of {i}: {w}"
            for i, w in sorted(why.items())
        ],
    }
    if not left:
        return [rest]
    return [answer | {"covers": left, "share": round(sum(pack.shares[i] for i in left), 6)}, rest]


RULES = ("replaces_aiter", "wraps_one", "unclear", "ok")  # worst first


def source_of(pack, target):
    """The name of the pack's source that holds a dotted target: its first part, else the root that has it."""
    head = target.split(".")[0]
    if head not in pack.roots:
        for name, root in pack.roots.items():
            if name != "aklr" and ((root / head).is_dir() or (root / f"{head}.py").is_file()):
                return name
    return head


def hooked_targets(pack, answer):
    """[(dotted function, source package)] a route of the answer sits on, or would: the targets the pack lists for
    the claimed route, else the function holding the call site."""
    route = (answer["takeover"] or {}).get("route")
    if isinstance(route, dict) and route.get("file"):
        path = pack.resolve(route["file"])[1]
        listed = [
            r.get("target")
            for i in answer["covers"]
            for r in pack.items[i].get("routes", [])
            if r.get("function") == last(route.get("function")) and pack.resolve(r.get("file"))[1] == path
        ]
        # a pack lists a route's targets as a list
        targets = {t for one in listed for t in (one if isinstance(one, list) else [one]) if t}
        if targets:
            return [(t, source_of(pack, t)) for t in sorted(targets)]
    site = answer["call_site"]
    package, path, _, _ = pack.line(site, "call_site")
    held = pack.holder(site)
    need(held, "the line of call_site is not in the function it names")
    names, waiting = [], [(ast.parse(path.read_text(errors="replace")), "")]
    while waiting:
        node, prefix = waiting.pop()
        for child in ast.iter_child_nodes(node):
            named = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            waiting.append((child, prefix + child.name + "." if named else prefix))
            if named and not isinstance(child, ast.ClassDef) and child.end_lineno == held[1]:
                names.append(prefix + child.name)
    module = list(path.resolve().relative_to(pack.roots[package].resolve()).with_suffix("").parts)
    module = module[:-1] if module[-1] == "__init__" else module
    return [(".".join([*module, names[0]]), package)]


def as_it_ran(pack, answer, target):
    """(rule, basis) from what the sampled calls of the function ran, each call that launched a covered kernel looked
    at by itself; None when the pack does not say. It speaks of the path this workload takes, which is the one a route
    would serve."""
    rows = []
    for i in answer["covers"]:
        named = [u for u in pack.items[i].get("under", []) if names(target, u)]
        if not named or any(u.get("incomplete") for u in named):
            return None
        rows += named
    entries = [(u["aiter_entries"]["min"], u["aiter_entries"]["max"]) for u in rows]
    beside = [(u["outside_aiter"]["min"], u["outside_aiter"]["max"]) for u in rows]
    said = "; ".join(
        f"{u['calls']} calls, {u['launches']['min']}–{u['launches']['max']} launches each, "
        f"{u['aiter_entries']['min']}–{u['aiter_entries']['max']} entries into AITER, "
        f"{u['outside_aiter']['min']}–{u['outside_aiter']['max']} launches outside AITER"
        for u in rows
    )
    if all(high == 0 for _, high in entries):
        return "ok", f"{target}: in the sample it calls no AITER ({said})"
    if all(low >= 2 or (low >= 1 and least >= 1) for (low, _), (least, _) in zip(entries, beside)):
        return "ok", f"{target}: in the sample every call of it has more than one AITER call ({said})"
    if all((low, high, most) == (1, 1, 0) for (low, high), (_, most) in zip(entries, beside)):
        return (
            "wraps_one",
            f"{target}: in the sample every call of it enters AITER once and launches nothing else ({said})",
        )
    return None


def imported_from(node, module):
    """The absolute name of the module that a `from ... import` in ``module`` names: the dots of a relative one leave
    out that many of its last parts."""
    if not node.level:
        return node.module
    above = module.split(".")[: -node.level]
    return ".".join([*above, *(node.module or "").split(".")]).rstrip(".")


def opened_by_aiter(pack, target, line=None):
    """The op under which this very aiter lets a provider serve the function, None when it does not: with it AKLR
    answers aiter's own question and replaces nothing. ``line``, of a frame or a call site, has to lie in the function: a
    method of the same name in that module is another one."""
    module, _, name = target.rpartition(".")
    root = pack.roots.get("aiter")
    path = root / (module.replace(".", "/") + ".py") if root else None
    if path is None or not path.is_file() or not pack.usable.get("aiter"):
        return None
    tree = ast.parse(path.read_text(errors="replace"))
    opened = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and imported_from(node, module) == "aiter.plugin"
        for alias in node.names
        if alias.name == "route"
    }
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            first = min([node.lineno, *(made.lineno for made in node.decorator_list)])
            if line is not None and not first <= line <= node.end_lineno:
                return None
            for made in node.decorator_list:
                if isinstance(made, ast.Call) and isinstance(made.func, ast.Name) and made.func.id in opened:
                    ops = [
                        k.value.value
                        for k in made.keywords
                        if k.arg == "op" and isinstance(k.value, ast.Constant)
                    ]
                    return ops[0] if ops else None
    return None


def through_interface(pack, answer):
    """How AKLR would be asked through the plugin interface of this aiter, for an answer whose call site is a function
    it opens: the op, AKLR's selector for it if the tree has one, whether the sample had it on, and what that leaves
    to do. None for any other call site."""
    site = answer.get("call_site") or {}
    package, path = pack.resolve(site.get("file"))
    if package != "aiter":
        return None
    module = ".".join(path.resolve().relative_to(pack.roots["aiter"].resolve()).with_suffix("").parts)
    target = f"{module}.{last(site.get('function'))}"
    op = opened_by_aiter(pack, target, site.get("line"))
    if op is None:
        return None
    entries = [
        r
        for i in answer["covers"]
        for r in pack.items[i].get("routes", [])
        if r.get("kind") == "provider" and target in targets_in([r])
    ]
    needs = [] if entries else [f"first register a selector for op={op} in aklr/plugins/aiter/provider/"]
    on = any(asked_in_the_sample(r) for r in entries)
    needs += [] if on else ["the server needs AKLR_AITER_PLUGIN=1 (off in the sample)"]
    selector = next((f"{r.get('file')}:{r.get('line')} {r.get('function')}" for r in entries), None)
    return {"op": op, "target": target, "selector": selector, "on_in_sample": on, "needs": needs}


def aiter_around(pack, answer):
    """[(target, its first line)], outer last: the AITER functions that every sampled stack which passes the call site has
    around it. The lines tell a function from a method of the same name in its module."""
    if not pack.usable.get("aiter"):
        return []
    shared = None
    for i in answer.get("covers") or []:
        for stack in pack.items[i].get("stacks", []):
            at = through(pack, answer["call_site"], stack)
            if at is None:
                continue
            names = []
            for f in stack["frames"][at + 1 :]:
                held = f.get("package") == "aiter" and pack.holder(f | {"file": where_of(f)})
                if held:
                    module = where_of(f).removesuffix(".py").replace("/", ".")
                    names.append((f"{module}.{last(f['function'])}", held[0]))
            shared = names if shared is None else [one for one in shared if one in names]
    return shared or []


def closed_here(pack, answer, target):
    """Why no provider of AKLR's can answer for this AITER function, and where to look instead: what this AITER opens, or
    the framework calls, may lie further out on the same stacks; and what one version does not open another one may."""
    around = [one for one in aiter_around(pack, answer) if one[0] != target]
    opened = ((name, op) for name, line in around if (op := opened_by_aiter(pack, name, line)))
    if found := next(opened, None):
        return (
            f"an inner function of AITER's; every sampled stack through it also passes {found[0]} further out, for which "
            f"this AITER opens a plugin interface (op={found[1]}): that is the call site"
        )
    root = pack.roots.get("aiter")
    has_interface = bool(root) and any((root / "aiter" / name).exists() for name in ("plugin", "plugin.py"))
    said = (
        "this AITER opens no plugin interface for it"
        if has_interface
        else "the sampled AITER has no plugin interface at all, which says nothing of another version: a sample on one "
        "that has it settles this"
    )
    return f"{said}; the framework's call goes through {around[-1][0]}" if around else said


def plugin_rule(pack, answer):
    """(rule, what it rests on). A route may not replace an aiter function, nor sit on a function that only wraps
    one aiter call; whether it only does is read by discriminate.wrapper_of, the judge the patch side uses, and where
    the source cannot tell, by what the sampled calls ran."""
    import discriminate

    found = []
    for target, package in hooked_targets(pack, answer):
        if package == "aiter" or target.startswith("aiter."):
            op = opened_by_aiter(pack, target)
            basis = (
                f"{target}: this AITER opens a plugin interface for it (op={op}); AKLR's provider takes it over, which is not a replacement"
                if op
                else f"{target}: {closed_here(pack, answer, target)}"
            )
            found.append(("ok" if op else "replaces_aiter", basis))
            continue
        need(
            package in pack.roots and package != "aklr",
            f"{target}: the evidence pack gives no framework source for it",
        )
        root = pack.roots[package]
        if root not in pack.libraries:
            pack.libraries[root] = discriminate.Library(root)
        got = discriminate.wrapper_of(pack.libraries[root], target)
        if got is None:
            found.append(("unclear", f"{target}: this function is not in the sources"))
            continue
        rule = {"wraps_one": "wraps_one", "computes_more": "ok", "no_aiter_call": "ok"}
        calls = ", ".join(sorted({c["what"] for c in got["aiter_calls"]}))
        basis = f"{target} ({got['at']}): {got['why']}" + (f"; calls {calls}" if calls else "")
        by_source = (rule.get(got["verdict"], "unclear"), basis)
        ran = as_it_ran(pack, answer, target) if by_source[0] == "unclear" else None
        found.append(ran or by_source)
    worst = min((rule for rule, _ in found), key=RULES.index)
    return worst, "; ".join(basis for rule, basis in found if rule == worst)


def hangs_there(pack, answer):
    """A route of the tree hangs on the call site's function already, whatever it asks for."""
    site = answer["call_site"]
    here = {"rel": site["file"], "function": str(site.get("function"))}
    held = [
        r for i in answer["covers"] for r in pack.items[i].get("routes", []) if r.get("kind") != "provider"
    ]
    return any(names(t, here) for t in targets_in(held))


def ruled(pack, answer):
    try:
        rule, basis = plugin_rule(pack, answer)
    except Exception as error:  # an answer whose target cannot be read is not shown to keep the rule
        why = str(error) if isinstance(error, Unverified) else f"{type(error).__name__}: {str(error)[:160]}"
        rule, basis = "unclear", why
    return answer | {"plugin_rule": rule, "plugin_rule_basis": basis}


def every_one_usable(points, what):
    """``points`` are (values not sampled, status): each combination of values needs a usable point of its own."""
    by = {}
    for label, status in points:
        by.setdefault(label, set()).add(status)
    for label, held in by.items():
        said = ", ".join(f"{n}={v}" for n, v in label)
        need(
            "usable" in held,
            f"{what}: {'with ' + said + ' ' if said else ''}no usable point ({sorted(held)})",
        )


def serves_now(pack, answer):
    """ "ready" holds: a measured, passing point for the claimed call and for what the pack itself asked of the items,
    whatever the values the sample does not show, unless a cited source line settles them."""
    wanted = (answer["takeover"] or {}).get("contract")
    fixed, notes = passed_values(pack, answer)
    spread = {"fixed": fixed, "open": {}, "keys": [], "names": {}}
    held = statuses(pack, answer, spread)
    need(
        "usable" in held,
        f"none of the points these arguments fall on has a passing measurement ({sorted(set(held))})",
    )
    unsettled = "; ".join(f"{n} (default {d})" for n, d in sorted(spread["open"].items()))
    unsettled = (
        f"no source line shows which value {unsettled} is passed"
        if unsettled
        else "with the arguments as given"
    )
    every_one_usable(spread.get("statuses", []), "; ".join([unsettled, *notes]))
    settled = {spread["names"].get(param, param): str(value) for param, value in fixed.items()}
    for i in answer["covers"]:
        asked = []
        for row in pack.items[i].get("contracts", []):
            for taken in row.get("taken", []):
                if taken.get("contract_id") != wanted:
                    continue
                for p in taken.get("points", []):
                    unseen = {n: str(v["value"]) for n, v in (p.get("not_in_sample") or {}).items()}
                    if any(settled.get(n, v) != v for n, v in unseen.items()):
                        continue
                    label = tuple(sorted((n, v) for n, v in unseen.items() if n not in settled))
                    asked.append((label, p["point"]["status"]))
        every_one_usable(asked, f"{i}: {wanted} asked with the native arguments")


def wiring(pack, answer):
    """A takeable entry says whether wiring alone serves it. "ready" that the points do not bear out becomes
    "needs_points" with the reason; the entry itself stands."""
    said = answer.get("after_wiring")
    if said == "needs_points":
        return answer
    if said != "ready":
        return answer | {
            "after_wiring": "needs_points",
            "after_wiring_note": "the answer gave neither ready nor needs_points; treated as needing additions",
        }
    try:
        serves_now(pack, answer)
    except Exception as error:  # what cannot be checked is not ready either
        why = str(error) if isinstance(error, Unverified) else f"{type(error).__name__}: {str(error)[:160]}"
        return answer | {
            "after_wiring": "needs_points",
            "after_wiring_claimed": "ready",
            "after_wiring_note": why,
        }
    return answer


def launched_named(pack, answer):
    """(kernel, the covered items that launched it) for each kernel the answer names."""
    kernels = answer["kernels"]
    need(isinstance(kernels, list) and kernels, "kernels is empty")
    for kernel in kernels:
        holding = []
        for i in answer["covers"]:
            names = [k["name"] for k in pack.items[i].get("kernels", [])]
            if any(kernel in (n, n.split("(")[0], n.split("<")[0], n.removesuffix(".kd")) for n in names):
                holding.append(i)
        need(holding, f"no covered item launched this kernel: {kernel}")
        yield kernel, holding


def launched_directly(pack, i):
    return pack.items[i].get("origin", {}).get("kind") == "aklr_direct"


def not_aklr_direct(pack, answer):
    direct = [i for i in answer["covers"] if launched_directly(pack, i)]
    need(
        not direct,
        f"{', '.join(direct)}: launched by AKLR itself with no contract and no measurement (aklr_direct); only aklr_direct, waiting or undecided may be written",
    )


def kernels_are_aklr_direct(pack, answer):
    list(launched_named(pack, answer))
    for i in answer["covers"]:
        kind = pack.items[i].get("origin", {}).get("kind")
        need(
            launched_directly(pack, i),
            f"the kernel of {i} is recorded as {kind}, not a direct launch by AKLR (aklr_direct)",
        )


def kernels_are_aklr(pack, answer):
    for kernel, holding in launched_named(pack, answer):
        for i in holding:
            kind = pack.items[i].get("origin", {}).get("kind")
            need(
                kind not in ("torch", "framework"),
                f"the kernel of {i} is not AKLR's (the evidence pack records {kind}): {kernel}",
            )
    for i in answer["covers"]:
        stacks = stacks_of(pack, i)
        without = sum(not dispatched(stack) for stack in stacks)
        need(
            not without,
            f"{without}/{len(stacks)} launch stacks of {i} did not go through the AKLR dispatcher, so it cannot count as taken over",
        )


def contracts_answered(pack, answer):
    """A new contract is needed only when none takes the call: every contract the pack found to bind an item's sampled
    call is named in ``rejected_contracts`` with why it is not this calculation and the source line that shows it."""
    said = answer.get("rejected_contracts") or {}
    need(isinstance(said, dict), "rejected_contracts must be written as {contract: {why, file, line}}")
    takes = {}
    for i in answer["covers"]:
        for row in pack.items[i].get("contracts", []):
            for taken in row.get("taken", []):
                takes.setdefault(taken["contract_id"], set()).add(i)
    left = [f"{c} ({', '.join(sorted(at))})" for c, at in sorted(takes.items()) if c not in said]
    need(
        not left,
        f"the evidence pack says these contracts take the sampled arguments, and rejected_contracts does not say why they do not count: {', '.join(left)}",
    )
    for contract, why in said.items():
        need(isinstance(why, dict) and why.get("why"), f"rejected_contracts.{contract} has no why")
        package, *_ = pack.line(why, f"rejected_contracts.{contract}")
        need(package == "aklr", f"rejected_contracts.{contract} does not point into the AKLR tree")


def on_the_way(pack, answer, route):
    """A sampled launch of every covered item passes a function the route is hooked on, as the tree's own sources
    register it, so the call can reach what the route launches."""
    _, path, *_ = pack.line(route, "fused.route")
    need(
        pack.holder(route), f"line {route['line']} of fused.route is not in function {route.get('function')}"
    )
    targets = route.get("target")
    targets = [targets] if isinstance(targets, str) else targets
    need(isinstance(targets, list) and targets, "fused.route.target does not say which function it hangs on")
    package = path.resolve().relative_to(pack.tree.resolve()).parent
    near = [p for at in (package, package.parent) for p in sorted((pack.tree / at).glob("*.py"))]
    written = "\n".join(p.read_text(errors="replace") for p in dict.fromkeys(near))
    for target in targets:
        module, _, name = str(target).rpartition(".")
        spelled = str(target) in written or (last(target) in written and module.split(".")[-1] in written)
        need(spelled, f"fused.route.target: {target} is not where this route is registered")
    for i in answer["covers"]:
        frames = [f for stack in stacks_of(pack, i) for f in stack["frames"]]
        need(
            any(names(t, f) for t in targets for f in frames),
            f"the sampled call stacks of {i} do not pass the function the route of this fused kernel hangs on",
        )


def fused_reachable(pack, answer):
    """This very call can reach the fused kernel: its route sits on the sampled stack, and each condition the route
    lets a call through by holds for the sampled arguments."""
    fused = answer["fused"]
    package, *_ = pack.line(fused, "fused")
    need(package == "aklr", "fused does not point into the AKLR tree")
    need(
        isinstance(fused.get("route"), dict), "fused.route is missing: which route launches this fused kernel"
    )
    on_the_way(pack, answer, fused["route"])
    conditions = fused.get("conditions")
    need(
        isinstance(conditions, list) and conditions,
        "fused.conditions is missing: what the route lets through on (row counts, shapes, dtypes)",
    )
    for n, one in enumerate(conditions):
        need(
            isinstance(one, dict) and type(one.get("passes_when")) is bool,
            f"fused.conditions[{n}] has no passes_when",
        )
        asked = answer | {"declines": one | {"declines_when": one["passes_when"]}}
        try:
            condition_declines(pack, asked)
        except Unverified as error:
            raise Unverified(f"fused.conditions[{n}] does not hold or cannot be checked: {error}") from None


# What only moves or fills memory computes nothing a contract could take over.
MOVES = {
    "copy_",
    "fill_",
    "zero_",
    "zeros",
    "clone",
    "contiguous",
    "cat",
    "stack",
    "repeat",
    "expand",
    "slice",
    "to",
}
MOVES |= {"_to_copy", "empty_like", "ones", "full", "new_empty", "zeros_like", "ones_like", "full_like"}
# these copy when no view of the tensor has the shape, and a view launches nothing
MOVES |= {"reshape", "reshape_as", "flatten", "ravel"}
MOVES |= {"new_zeros", "new_ones", "new_full", "_cat", "_stack", "hstack", "vstack"}
MOVERS = r"(?i)FillFunctor|direct_copy|copy_kernel|Memcpy|Memset|cat_kernel|CatArray(?:Batched)?Copy"
RUNTIMES = r"__amd_rocclr_(?:copy|fill)\w*"  # HIP's own, for a copy or a fill no operator of torch asked for


# a copy into these keeps every value: nothing is rounded, cut or scaled
EXACT = {
    ("bfloat16", "float32"),
    ("bfloat16", "float64"),
    ("float16", "float32"),
    ("float16", "float64"),
    ("float32", "float64"),
    ("int8", "int16"),
    ("int8", "int32"),
    ("int8", "int64"),
    ("uint8", "int16"),
    ("uint8", "int32"),
    ("uint8", "int64"),
    ("int16", "int32"),
    ("int16", "int64"),
    ("int32", "int64"),
}
# kernels that take their elements as bytes: they have no format to change
BYTES = r"CatArray(?:Batched)?Copy\w*<.*OpaqueType|__amd_rocclr_copy\w*"


def conversions(item):
    """[(from, to)] of the item's recorded copies, None for one whose two sides were not both sampled."""
    out = []
    for op in item.get("native_args", []):
        if last(op.get("op")) == "copy_":  # the tensor written, then the one read
            held = [dtype_of(a["dtype"]) for a in op.get("args") or [] if flat(a.get("shape"))]
            out.append((held[1], held[0]) if len(held) == 2 else None)
    return out


def is_torchs_mover(item):
    """None when each kernel is one of torch's own for copying or filling, launched under an operator that does nothing
    else; else why not."""
    names = [kernel["name"] for kernel in item.get("kernels", [])]
    for name in names:
        if not (re.search(MOVERS, name) or re.match(RUNTIMES, name)):
            return f"has a kernel that is no copy or fill: {name[:80]}"
    ops = {str(op.get("op")) for op in item.get("native_args", []) if str(op.get("op")).startswith("aten::")}
    by_runtime = bool(names) and all(re.match(RUNTIMES, name) for name in names)
    if not (ops or by_runtime):
        return (
            "has no sampled aten operator that launched it, so it cannot be checked that it only moves data"
        )
    if others := sorted(op for op in ops if last(op) not in MOVES):
        return f"was launched under operators that do more than move data: {', '.join(others)}"
    return None


def engines_mover(pack, i, said):
    """An engine's own kernel that only carries its elements elsewhere, such as a write into a KV cache: a line of its
    source, and one format on all that it reads and writes. Whether that source does no more is the reviewer's to say."""
    need(
        isinstance(said, dict) and str(said.get("says") or "").strip(),
        f"the kernel of {i} is not one of torch's own copies: give moves, quoting the line of its source as written there, with an explanation",
    )
    package, _, lines, number = pack.line(said, "moves")
    need(package != "aklr", "moves does not quote the framework's own source")
    source = squeezed(said.get("source"))
    need(source and source in squeezed(lines[number - 1]), "moves.source is not the text of that line")
    held = [
        dtype_of(a["dtype"])
        for op in pack.items[i].get("native_args", [])
        for a in op.get("args") or []
        if flat(a.get("shape"))
        and a["shape"]
        and not dtype_of(a["dtype"]).startswith(("int", "uint", "bool"))
    ]
    need(held, f"the tensors {i} reads and writes were not sampled, so a change of format cannot be checked")
    need(
        len(set(held)) == 1,
        f"{i} reads and writes more than one format ({', '.join(sorted(set(held)))}): not only moving data",
    )


def moves_only(pack, answer):
    """What the items carry keeps its value. A copy into a format that rounds is a calculation, whatever kernel does it."""
    for i in answer["covers"]:
        item = pack.items[i]
        if why := is_torchs_mover(item):
            if not answer.get("moves"):
                raise Unverified(f"{i} {why}")
            engines_mover(pack, i, answer["moves"])
            continue
        changed = [one for one in conversions(item) if one and one[0] != one[1] and one not in EXACT]
        if changed and not answer.get("moves"):
            raise Unverified(
                f"a copy of {i} turns {changed[0][0]} into {changed[0][1]}; values may change, so it is not moving data; to say they do not, quote the source line in moves"
            )
        if changed:
            pack.line(answer["moves"], "moves")
            floats = [
                one
                for one in changed
                if not one[0].startswith(("int", "uint")) and not one[1].startswith("int")
            ]
            need(
                not floats,
                f"a copy of {i} rounds {floats[0][0] if floats else ''} to {floats[0][1] if floats else ''}: not moving data",
            )


def keeps_the_values(item):
    """Every copy of the item was sampled on both sides and keeps each value; or it moves bytes, or only fills."""
    names = [kernel["name"] for kernel in item.get("kernels", [])]
    if names and all(re.search(BYTES, name) for name in names):
        return True
    held = conversions(item)
    fills = any(last(op.get("op")) in ("fill_", "zero_") for op in item.get("native_args", []))
    return all(one and (one[0] == one[1] or one in EXACT) for one in held) if held else fills


def copies_apart(pack, answer):
    """[the answer without the items that only move memory, one for those]. A fused kernel may take the copies in, which
    is worth a note; each item keeps a verdict of its own all the same, and a copy asks for no contract."""
    moved = []
    for i in answer["covers"]:
        try:
            moves_only(pack, {"covers": [i]})
        except Unverified:
            continue
        if keeps_the_values(pack.items[i]):
            moved.append(i)
    if not moved:
        return [answer]
    apart = {
        "id": f"{answer.get('id')}/moves",
        "claimed_verdict": answer["verdict"],
        "verdict": "copy_only",
        "covers": moved,
        "share": round(sum(pack.shares[i] for i in moved), 6),
        "call_site": answer.get("call_site"),
        "why": f"the operator that launches it only moves data; if {answer.get('id')} gets a fused kernel, this can be dropped with it",
        "evidence": answer.get("evidence"),
    }
    left = [i for i in answer["covers"] if i not in moved]
    if not left:  # what was asked of a new contract does not fit what is left of the claim
        whole = {
            k: v
            for k, v in answer.items()
            if k not in ("missing", "contracts", "numerics", "numeric_difference")
        }
        return [
            whole
            | apart
            | {
                "id": answer.get("id"),
                "why": "the operator that launches it only moves data, with one format on both ends",
            }
        ]
    share = round(sum(pack.shares[i] for i in left), 6)
    return [answer | {"covers": left, "share": share, "could_absorb": moved}, apart]


def ranks_as_packed(pack, answer):
    said = (answer["waiting"] or {}).get("per_rank_us") or {}
    packed = {}
    for i in answer["covers"]:
        for rank in pack.items[i].get("time", {}).get("ranks", []):
            packed[str(rank["rank"])] = packed.get(str(rank["rank"]), 0) + rank["us_per_step"]
    need(
        len(packed) >= 2,
        "these items of the evidence pack have the duration of one card only, so the other cards cannot be checked",
    )
    need(
        set(said) == set(packed),
        f"card numbers differ from the evidence pack: {sorted(said)} against {sorted(packed)}",
    )
    for rank, value in said.items():
        near = isinstance(value, (int, float)) and abs(value - packed[rank]) <= max(0.02 * packed[rank], 0.5)
        need(near, f"rank {rank} is written as {value}; the evidence pack has {packed[rank]:.2f}")


def evidence_exists(pack, answer):
    said = answer["evidence"]
    need(isinstance(said, list) and said, "evidence is empty")
    bases = [pack.directory, *pack.roots.values()]
    bases += [Path(t["path"]).parent for t in pack.index["inputs"].get("traces", [])]
    for entry in said:
        name = str(entry.get("file", ""))
        found = any((Path(name) if name.startswith("/") else base / name).is_file() for base in bases)
        need(name and found, f"a file cited in evidence does not exist: {name}")


CLAIMS = {
    "taken_over": (not_aklr_direct, on_stack, kernels_are_aklr),
    "aklr_direct": (on_stack, kernels_are_aklr_direct),
    "declined": (
        not_aklr_direct,
        on_stack,
        args_as_sampled,
        not_dispatched,
        route_on_stack,
        declined_what_was_claimed,
        condition_declines,
    ),
    "route_missing": (
        not_aklr_direct,
        on_stack,
        args_as_sampled,
        not_dispatched,
        no_route_on_stack,
        contract_takes,
    ),
    "points_missing": (
        not_aklr_direct,
        on_stack,
        args_as_sampled,
        not_dispatched,
        hook_on_stack,
        route_on_stack,
        route_asks,
        contract_takes,
    ),
    "new_contract": (not_aklr_direct, on_stack, args_as_sampled, not_dispatched, contracts_answered),
    "fused_elsewhere": (not_aklr_direct, on_stack, args_as_sampled, fused_reachable),
    "copy_only": (not_aklr_direct, on_stack, moves_only),
    "waiting": (ranks_as_packed,),
    "undecided": (),
}


def shape_of(answer, pack):
    """What is wrong with the answer before any fact is looked at."""
    verdict = answer.get("verdict")
    need(verdict in VERDICTS, f"unknown verdict: {verdict}")
    lacking = [k for k in (*COMMON, *VERDICTS[verdict]) if answer.get(k) in (None, "", [], {})]
    if "share" in lacking and answer.get("share") == 0:
        lacking.remove("share")
    need(not lacking, f"required fields are missing: {', '.join(lacking)}")
    unknown = [i for i in answer["covers"] if i not in pack.items]
    need(not unknown, f"covers has items the evidence pack does not have: {', '.join(map(str, unknown))}")
    need(len(set(answer["covers"])) == len(answer["covers"]), "covers has duplicates")


def reasons_against(pack, answer, taken_twice):
    try:
        shape_of(answer, pack)
    except (Unverified, TypeError, AttributeError) as error:
        return [str(error)]
    reasons = [f"{i} is also in another entry" for i in answer["covers"] if i in taken_twice]
    claims = (share_as_packed, evidence_exists, *CLAIMS[answer["verdict"]])
    for claim in claims:
        try:
            claim(pack, answer)
        except Unverified as error:
            reasons.append(str(error))
        except Exception as error:  # an answer of an unforeseen form is not verified, and says so
            reasons.append(f"{claim.__name__} cannot check it: {type(error).__name__}: {str(error)[:160]}")
    return reasons


def cited_reason(pack, answer):
    """``not_served_because`` with a line the sources do not have is as good as none, and says so."""
    said = answer.get("not_served_because")
    if not isinstance(said, dict):
        return answer
    try:
        pack.line(said, "not_served_because")
    except (Unverified, KeyError, TypeError) as error:
        return answer | {"not_served_because": None, "not_served_because_refused": str(error)}
    return answer


HOLDS = {
    "replaces_aiter": "replaces an AITER function outright, or one that only wraps one AITER call",
    "numeric_difference": "differs from native at extreme values (such as the precision floor)",
    "rule_unread": "the program cannot tell whether the plugin rule is kept",
    "does_not_bind": "the arguments do not bind as written",
    "params_incomplete": "params does not name every tensor the contract needs, so the binding could not be asked",
    "incomplete": "cost, risk, why it is not served or the comparison of numeric formats is missing",
    "doubted": "the answerer wrote a reservation of their own",
}


# What a reservation of the answerer's own can be about, the lightest first. The first four are settled elsewhere: the
# ranking bounds the gain, a kernel is measured to be no slower and no less exact than the native one before it serves,
# and this program reads the plugin rule itself. The others say that the work may be wrong to do.
RESERVATIONS = {
    "gain": "there is little to gain, or other work is worth more, such as a larger kernel that takes this call in too",
    "speed": "AKLR's kernel may be no faster than the native one",
    "accuracy": "whether AKLR's kernel is as exact as the native one is not shown yet",
    "plugin_rule": "it replaces an AITER function, or its function only wraps one AITER call",
    "rule": "the way to attach it breaks another rule, such as a change of number format or a copy it would need",
    "unneeded": "the call should not be there: it goes by a change that has nothing to do with AKLR taking it over",
    "unknown": "a fact is missing that may change the verdict",
}
SETTLED_ELSEWHERE = ("gain", "speed", "accuracy", "plugin_rule")
# Whose launches a takeover cannot make unnecessary: another kernel already stands for them, or nothing is computed.
NOT_REMOVED = ("taken_over", "aklr_direct", "fused_elsewhere", "waiting")


def compared(pack, answer):
    """``numerics``: what native and AKLR each compute in, with a line of each side's own source. Said to differ, it
    is a numeric difference whether or not the answer also calls it one; a side without its line was not compared.
    A comparison that is refused is still a numeric difference unless it says ``same`` is true: a reader of the
    other entries of the place must not lose what this one found because it cited it badly."""
    said = answer.get("numerics")
    if said is None:
        return answer
    refused = []
    if not isinstance(said, dict):
        said, refused = {}, ["numerics must be an object with native, aklr and same"]
    else:
        for side in ("native", "aklr"):
            try:
                held = said.get(side)
                need(
                    isinstance(held, dict) and str(held.get("says") or "").strip(),
                    f"numerics.{side} has no says",
                )
                package, *_ = pack.line(held, f"numerics.{side}")
                need(
                    (package == "aklr") == (side == "aklr"),
                    f"numerics.{side} does not quote the {'AKLR' if side == 'aklr' else 'native'} source",
                )
            except (Unverified, KeyError, TypeError) as error:
                refused.append(str(error))
        if type(said.get("same")) is not bool:
            refused.append("numerics.same must be true or false")
    if refused:
        answer = answer | {"numerics": None, "numerics_refused": refused}
    if said.get("same") is True or answer.get("numeric_difference"):
        return answer
    claims = [
        f"{name}: {held['says']}"
        for side, name in (("native", "native"), ("aklr", "AKLR"))
        if isinstance(held := said.get(side), dict) and held.get("says")
    ]
    if refused:
        claims.insert(0, "the two were not shown to compute the same, and the comparison was refused")
    return answer | {"numeric_difference": "; ".join(claims)}


def lacks(answer):
    """What a question handed to the patch side must also say, and does not."""
    out = [k for k in ("cost", "risk") if not (isinstance(answer.get(k), str) and answer[k].strip())]
    if answer.get("verdict") in ("route_missing", "points_missing"):
        said = answer.get("not_served_because")
        if not (
            isinstance(said, dict) and said.get("says") and said.get("file") and type(said.get("line")) is int
        ):
            out.append("not_served_because")
    if not isinstance(answer.get("numerics"), dict):
        out.append("numerics")
    return out


def dispatched_as(answer):
    """Whether a takeable entry may be handed out, apart from what the verdict says: "suggest", or "hold" with why.
    The program holds what a rule holds; the answer may add a hold with a reason and never lift one."""
    said = answer.get("dispatch") if isinstance(answer.get("dispatch"), dict) else {}
    if isinstance(
        said.get("holds"), list
    ):  # settled once already: what the author held back is under "said" now
        said = said | {"to": "hold" if "doubted" in said["holds"] else None, "why": said.get("said")}
    holds = []
    # A route that hangs there already has been let in, so whether its function only wraps one call is not asked again.
    # That it takes the place of an aiter function itself is disputed all the same.
    rule = answer.get("plugin_rule")
    there = answer.get("verdict") in ("points_missing", "declined") or answer.get("route_there") is True
    if there and rule != RULES[0]:
        rule = "ok"
    if rule in RULES[:2]:
        holds.append("replaces_aiter")
    elif rule != "ok":
        holds.append("rule_unread")
    if answer.get("numeric_difference"):
        holds.append("numeric_difference")
    if answer.get("params_do_not_bind"):
        holds.append("does_not_bind")
    if answer.get("params_incomplete"):
        holds.append("params_incomplete")
    if lacking := lacks(answer):
        holds.append("incomplete")
    if said.get("to") == "hold" and said.get("why"):
        holds.append("doubted")
    out = {"to": "hold" if holds else "suggest", "holds": holds, "said": said.get("why")}
    if "doubted" in holds and said.get("kind") in RESERVATIONS:
        out["kind"] = said["kind"]
    return answer | {"dispatch": out | ({"lacking": lacking} if lacking else {})}


def with_removed(pack, answer, verdicts):
    """The answer with ``removes``: {item: how much of it passes the call site}, of the items whose launches the
    takeover makes unnecessary: those ``takeover.removes`` names, and those whose tensors its arguments all take. An item
    that another entry covers may be named, never one of its own. What does not hold is left out, and said in
    ``removes_refused`` where the answer named it; the verdict does not hang on it. ``removes_open`` has the items of
    which the arguments take something and not enough to tell: they are not counted, and a person can look."""
    named = (answer.get("takeover") or {}).get("removes")
    beside_it = [
        a["item"] for a in answer.get("args") or [] if isinstance(a, dict) and isinstance(a.get("item"), str)
    ]
    if named is None and not beside_it:
        return answer
    if named is not None and not isinstance(named, list):
        return answer | {"removes": {}, "removes_refused": ["takeover.removes must be a list of items"]}
    kept, open_, refused = {}, {}, []
    implied = [i for i in dict.fromkeys(beside_it) if i not in (named or [])]
    for i in [*(named or []), *implied]:
        if i in implied and not could_remove(pack, answer, i, verdicts):
            continue
        if not isinstance(i, str) or i not in pack.items:
            refused.append(f"{i} is no item of the evidence pack")
        elif i in answer["covers"]:
            refused.append(f"{i} is covered by the entry itself")
        elif verdicts.get(i) in NOT_REMOVED:
            refused.append(f"{i} is {verdicts[i]}: this takeover does not make its launches unnecessary")
        elif not (part := reached(pack, answer | {"covers": [i]})[i]) or not stacks_pass(pack, answer, i):
            refused.append(f"{i} does not pass {answer['call_site'].get('function')}")
        elif not takes_its_inputs(pack, answer, i, i in implied):
            if tensors_taken(pack, answer, i, i in implied)[0]:
                open_[i] = part
            if i not in implied:
                refused.append(
                    f"most tensors of {i}'s launch are not among args: the takeover may only read its result"
                )
        else:
            kept[i] = part
    out = answer | {"removes": kept} | ({"removes_open": open_} if open_ else {})
    return out | ({"removes_refused": refused} if refused else {})


def could_remove(pack, answer, item, verdicts):
    return (
        item in pack.items
        and item not in answer["covers"]
        and verdicts.get(item) not in NOT_REMOVED
        and stacks_pass(pack, answer, item)
    )


def tensors_taken(pack, answer, item, cited):
    """(how many of a launch's tensors the arguments are, how many it has, how many of those taken are left over once the
    launches that the entry covers have theirs), of the recorded launch they take most of. An argument stands for one
    tensor, however many have its shape. ``cited``: only the arguments said to be of that item."""

    def tensors(args):
        held = (one for a in args if isinstance(a, dict) for one in members(a))
        return [
            ((tuple(a["shape"]), dtype_of(a["dtype"]) if a.get("dtype") else None), a.get("stride"))
            for a in held
            if a.get("shape")
        ]

    args = [a for a in answer.get("args") or [] if isinstance(a, dict)]
    passed = [key for key, _ in tensors(a for a in args if not cited or a.get("item") == item) if key[1]]
    own = [
        [tensors(op.get("args", [])) for op in pack.items[i].get("native_args", [])] for i in answer["covers"]
    ]
    every = [key for key, _ in tensors(args)]

    def left_over(key):
        fits = [[sum(key == t[0] or key in behind_views([t]) for t in op) for op in ops] for ops in own]
        return every.count(key) > sum(max(ops, default=0) for ops in fits)

    most = (0, 0, 0)
    for op in pack.items[item].get("native_args", []):
        left = tensors(op.get("args", []))
        size, apart = len(left), 0
        for key in passed:
            same = [t for t in left if t[0] == key] or [t for t in left if key in behind_views([t])]
            if same:
                left.remove(same[0])
                apart += left_over(key)
        found = (size - len(left), size, apart)
        most = max(most, found, key=lambda n: (n[2] > 0, n[0] / n[1] if n[1] else 0, n[0]))
    return most


def takes_its_inputs(pack, answer, item, implied=False):
    """A call that does the work of another launch takes what that launch took. One that only reads its result has that
    result among its arguments, and little else of it. The launch's own list may name the result as well, so most of it
    is enough where the answer says that the launch goes. Where it does not say so, nothing may be missing, and one
    tensor alone is not enough: it may as well be the result. A launch can have several results, most of its list. What
    it hands to the launches that the entry covers is in their lists too, so one tensor at least has to be left over
    once these have theirs."""
    taken, size, apart = tensors_taken(pack, answer, item, cited=implied)
    return apart > 0 and (taken == size > 1 if implied else 2 * taken > size)


def stacks_pass(pack, answer, item):
    return any(
        through(pack, answer["call_site"], stack) is not None for stack in pack.items[item].get("stacks", [])
    )


def merged(items, pack):
    """The takeable items, one for each place a route attaches."""
    places = {}
    for item in items:
        if item["verdict"] not in TAKEABLE:
            continue
        site, takeover = item["call_site"], item["takeover"]
        key = (str(pack.resolve(site["file"])[1]), pack.holder(site), takeover.get("contract"))
        place = places.setdefault(
            key,
            {
                "key": f"{site['file']}:{site['function']} -> {takeover.get('contract')}",
                "ids": [],
                "verdicts": [],
                "covers": [],
            },
        )
        place["ids"].append(item["id"])
        place["verdicts"].append(item["verdict"])
        place["covers"] += item["covers"]
    for place in places.values():
        place["share"] = round(sum(pack.shares[i] for i in place["covers"]), 4)
    return sorted(places.values(), key=lambda p: -p["share"])


def check(pack, answers):
    listed = answers.get("items") if isinstance(answers, dict) else None
    if not isinstance(listed, list):
        raise SystemExit("answers.json has no items list")
    times = {}
    for answer in listed:
        covers = answer.get("covers") if isinstance(answer, dict) else None
        for i in set(covers if isinstance(covers, list) else []):
            times[str(i)] = times.get(str(i), 0) + 1
    twice = {i for i, n in times.items() if n > 1}
    out = []
    for answer in listed:
        answer = dict(answer)
        reasons = reasons_against(pack, answer, twice)
        if reasons:
            answer |= {
                "claimed_verdict": answer.get("verdict"),
                "verdict": "undecided",
                "rejected_because": reasons,
            }
        if answer["verdict"] == "new_contract":
            answer, *apart = copies_apart(pack, answer)
            out += apart
        if answer["verdict"] == "route_missing" and (outer := outer_hooks(pack, answer)):
            answer["note"] = (
                f"there is an AKLR hook further out (handing back, or wrapping the whole stretch); none on the function itself: {', '.join(outer[:3])}"
            )
        takeover = answer.get("takeover") if answer["verdict"] in (*TAKEABLE, "points_missing") else None
        if isinstance(takeover, dict) and isinstance(takeover.get("params"), dict) and takeover["params"]:
            if why := unbound(pack, answer):
                # a list that leaves a needed tensor out says nothing against the ones it names
                if missing := not_written(pack, answer):
                    answer["params_incomplete"] = {"missing": missing, "said": why}
                else:
                    answer["params_do_not_bind"] = why
            else:
                answer, *rest = only_what_is_taken(pack, answer)
                out += rest
        if answer["verdict"] in LISTED:
            answer = compared(pack, cited_reason(pack, answer))
            if answer["verdict"] in TAKEABLE:
                answer = wiring(pack, answer)
            answer = ruled(pack, answer) | {"route_there": hangs_there(pack, answer)}
            if way := through_interface(pack, answer):
                answer["interface"] = way
            answer = dispatched_as(answer)
        out.append(answer)
    verdicts = {i: a["verdict"] for a in out for i in a.get("covers") or [] if isinstance(i, str)}
    out = [with_removed(pack, a, verdicts) if a["verdict"] in LISTED else a for a in out]
    missing = sorted(set(pack.items) - set(times))
    return {
        "schema": "aklr-discovery-checked/1",
        "items": out,
        "not_answered": missing,
        "answered_twice": sorted(twice),
        "takeable": merged(out, pack),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--pack", required=True)
    parser.add_argument("--answers", required=True)
    parser.add_argument("--out", required=True)
    add_tree_argument(parser)
    args = parser.parse_args(argv)
    pack = open_pack(parser, args.pack, args.tree)
    raw = Path(args.answers).read_bytes()
    result = check(pack, json.loads(raw))
    result["answers_sha256"] = hashlib.sha256(raw).hexdigest()
    result["index_sha256"] = hashlib.sha256((pack.directory / "index.json").read_bytes()).hexdigest()
    result["source_usable"], result["frame_tiers"] = pack.usable, pack.frame_tiers
    result["aklr_commits"] = pack.commits
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    counts = {}
    for item in result["items"]:
        counts[item["verdict"]] = counts.get(item["verdict"], 0) + 1
    print("verdicts after checking:", counts)
    for item in result["items"]:
        if "rejected_because" in item:
            print(
                f"sent back {item.get('id')} (was {item['claimed_verdict']}): {'; '.join(item['rejected_because'])}"
            )
    print(
        "items not answered:",
        result["not_answered"] or "none",
        "| covered twice:",
        result["answered_twice"] or "none",
    )
    for place in result["takeable"]:
        print(f"takeable {place['share']:.1%} {place['key']} {place['covers']}")
    for item in result["items"]:
        held = (item.get("dispatch") or {}).get("holds") if item["verdict"] in LISTED else None
        if held:
            more = (
                f" (lacking {', '.join(item['dispatch']['lacking'])})"
                if item["dispatch"].get("lacking")
                else ""
            )
            print(f"on hold {item.get('id')}: {'; '.join(HOLDS[h] for h in held)}{more}")
    print("takeable entries:", len(result["takeable"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
