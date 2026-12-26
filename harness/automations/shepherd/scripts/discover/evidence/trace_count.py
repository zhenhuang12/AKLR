"""What the evidence program reads of one torch-profiler trace to count kernels per step: ranks, rows and the graph
launches the profiler recorded no kernel for. The step parser is harness/scripts/op_census/trace.py.
"""

import bisect
import collections
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
# the launch of a segment with nothing in it takes under this part of the quickest launch with GPU work
EMPTY_HOST_RATIO = 0.5
# and now and then one is slow on the host, so at a place with nothing in it this share of the launches has to be quick
EMPTY_QUICK_SHARE = 0.6


# harness/scripts/op_census/trace.py, loaded by path: as a module name it would hide the standard library's ``trace``
OP_CENSUS = HERE.parents[4] / "scripts" / "op_census" / "trace.py"


def upstream():
    if "op_census_trace" in sys.modules:
        return sys.modules["op_census_trace"]
    spec = importlib.util.spec_from_file_location("op_census_trace", OP_CENSUS)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up
    spec.loader.exec_module(module)
    return module


def rank_of(path, events_meta):
    info = events_meta.get("distributedInfo") or {}
    if isinstance(info.get("rank"), int):
        return info["rank"]
    m = re.search(r"(?:rank|TP-?)(\d+)", Path(path).name)
    if not m:
        raise SystemExit(f"{path}: no rank in the trace's metadata or its file name")
    return int(m[1])


def read(trace_module, path):
    """(events, metadata) of one trace file."""
    import gzip

    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        data = json.loads(f.read())
    if isinstance(data, list):
        return data, {}
    return data.pop("traceEvents"), data


def bucket(tokens, sizes):
    """The rows the graph of a step of ``tokens`` tokens sees: the smallest capture size holding them."""
    for size in sizes:
        if size >= tokens:
            return size
    return tokens


def rows_of(step, sizes):
    """The rows a step is counted under."""
    # SGLang's speculative steps (DRAFT, VERIFY) carry no token count: they are grouped by stage and batch size
    # the capture sizes are what graphs pad to: tokens for vLLM, the batch for SGLang, whose prefill
    # runs eager; a plain SGLang decode step is one token a request, so its batch is its row count
    sglang = step.framework == "sglang"
    if step.tokens:
        return step.tokens if sglang else bucket(step.tokens, sizes)
    batch = bucket(step.bs, sizes)
    return batch if step.stage == "DECODE" else f"{step.stage} bs={batch}"


def empty_launches(trace, events):
    """(lost, segments): the graph launches of one trace that have no GPU record.

    ``lost`` holds the step of each one not accounted for, None where it was launched outside every step.
    ``segments`` holds (step, graph launches in the step, places) of each step with launches of empty segments.

    The i-th graph launch of a step (its place, from 0) is an empty segment's only if, over the steps of one stage and
    phase that launch as many graphs: there are two steps or more, some launch of theirs has a GPU record, none has one
    at that place, and at least EMPTY_QUICK_SHARE of the launches at that place took under EMPTY_HOST_RATIO of the
    trace's quickest graph launch with a record (a lost record does not make a launch quicker; a host that is busy makes
    one slow: 11.6 us once among 270 empty launches on two machines, the rest at most 2.45). With two steps that is
    every one; with three, one may be slow. Only prefill steps and a draft model's steps are asked, and nothing is
    excused in a trace whose recorder filled up. Not told from the trace: a place with something in it in two steps in
    five or fewer and nothing in the others, whose records are lost in just those steps.
    """
    runtime, graphs, kernels, recorded = {}, {}, set(), set()
    spans = collections.defaultdict(list)  # (pid, tid) -> [(ts, end, name)]
    for e in events:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        if cat in trace.GPU_CATS:
            recorded.add((e.get("args") or {}).get("correlation"))
        elif cat in trace.RUNTIME_CATS:
            corr = (e.get("args") or {}).get("correlation")
            if corr is None:
                continue
            runtime[corr] = e
            if e.get("name", "").startswith(("hipGraphLaunch", "cudaGraphLaunch")):
                graphs[corr] = e
            elif trace.KERNEL_LAUNCH.search(e.get("name", "")):
                kernels.add(corr)
        elif trace.step_of(e):
            spans[e.get("pid"), e.get("tid")].append((e["ts"], e["ts"] + e.get("dur", 0), e["name"]))
    for mine in spans.values():
        mine.sort()
    starts = {key: [s[0] for s in mine] for key, mine in spans.items()}
    steps, index = [], {}  # steps and their phases as the upstream parser makes them; (thread, i) -> step
    for ts, key, i in sorted((s[0], key, i) for key, mine in spans.items() for i, s in enumerate(mine)):
        index[key, i] = len(steps)
        steps.append(trace.Step(index=len(steps), cpu_start=ts, **trace.parse_step(spans[key][i][2])))
    trace.assign_phases(steps)
    # as the upstream parser: the recorder filled up where a kernel launched after the last recorded work has none
    last = max((runtime[c]["ts"] for c in recorded if c in runtime), default=None)
    cut = last is not None and any(runtime[c]["ts"] > last for c in kernels - recorded)
    where, launched = {}, collections.defaultdict(list)  # step -> [(ts, correlation)]
    for corr, e in graphs.items():
        key = e.get("pid"), e.get("tid")
        i = bisect.bisect_right(starts.get(key, []), e["ts"]) - 1
        where[corr] = index[key, i] if i >= 0 and e["ts"] <= spans[key][i][1] else None
        if where[corr] is not None:
            launched[where[corr]].append((e["ts"], corr))
    quickest = min((graphs[c].get("dur", 0) for c in graphs.keys() & recorded), default=0)
    alike = collections.defaultdict(
        list
    )  # (stage, phase, graph launches) -> [(step, correlations in launch order)]
    for at, mine in launched.items():
        step = steps[at]
        if step.phase == "prefill" or step.stage == "DRAFT":
            alike[step.stage, step.phase, len(mine)].append((step, [c for _, c in sorted(mine)]))
    excused, segments = set(), []
    for (_, _, n), members in alike.items():
        if cut or len(members) < 2 or not any(c in recorded for _, mine in members for c in mine):
            continue
        places = tuple(
            k
            for k in range(n)
            if all(mine[k] not in recorded and "dur" in graphs[mine[k]] for _, mine in members)
            and sum(graphs[mine[k]]["dur"] < EMPTY_HOST_RATIO * quickest for _, mine in members)
            >= EMPTY_QUICK_SHARE * len(members)
        )
        if places:
            segments += [(step, n, places) for step, _ in members]
            excused.update(mine[k] for _, mine in members for k in places)
    lost = []
    for corr, e in graphs.items():
        if corr in recorded or corr in excused:
            continue
        step = None if where[corr] is None else steps[where[corr]]
        if (
            cut
        ):  # left out only with its step: the step the parser gives it to, the latest one begun before it
            key = e.get("pid"), e.get("tid")
            i = bisect.bisect_right(starts.get(key, []), e["ts"]) - 1
            if (starts[key][i] if i >= 0 else e["ts"]) > last:
                continue
        lost.append(step)
    return lost, segments
