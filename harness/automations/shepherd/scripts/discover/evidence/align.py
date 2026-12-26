"""The two windows of an eager capture: kernel times come from the one recorded without Python stacks (timing), stacks
and shapes from the one recorded with them (evidence). This says how much of the timing window the evidence window
speaks for, launch by launch, and whether one unrestarted server made both.

A launch of a steady timing step is matched where a steady evidence step of the same kind holds it in the same order:
the launches of the two steps are aligned as sequences of (kernel, grid, workgroup). Names and counts alone do not do:
another grid is another shape, so a launch whose grid or workgroup the trace does not give is never matched. A timing
step takes the evidence step that covers most of its kernel time.
"""

import collections
import difflib

import times

NEEDED = 0.95  # of the timing window's kernel time in steady steps, on every rank


def steps(events):
    """[(kind, [(key, dur, correlation)] in launch order)] of the steady steps, and the host processes that
    launched them."""
    found, pids = [], set()
    for step in times.steady(times.iterations(events))[0]:
        issued = sorted(step["issued"], key=lambda x: x[0])
        found.append(
            ("+".join(step["stages"]), [(key, dur, correlation) for _, key, dur, _, correlation in issued])
        )
        pids.update(pid for *_, pid, _ in issued)
    return found, pids


def match(timing, evidence):
    """{"us", "matched_us", "unmatched": {kernel: us}, "matched_names": {kernel: us}, "speaking": {correlation},
    "pairs": {timing correlation: evidence correlation}} of one
    rank's steady steps; "speaking": the evidence launches some timing launch was matched with."""
    kinds = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )  # each distinct sequence, and its steps
    for kind, launches in evidence:
        kinds[kind][tuple(key for key, *_ in launches)].append([correlation for *_, correlation in launches])
    total, unmatched, matched, seen, speaking = 0.0, collections.Counter(), collections.Counter(), {}, set()
    pairs = {}  # {timing launch: the evidence launch at its place}, by correlation number
    for kind, launches in timing:
        keys = tuple(key for key, *_ in launches)
        if (kind, keys) not in seen:
            best, taken = {}, None
            for candidate in kinds.get(kind, ()):
                blocks = difflib.SequenceMatcher(None, keys, candidate, autojunk=False).get_matching_blocks()
                held = {a + i: b + i for a, b, n in blocks for i in range(n) if all(keys[a + i][1:])}
                if sum(launches[i][1] for i in held) > sum(launches[i][1] for i in best):
                    best, taken = held, candidate
            seen[kind, keys] = best, taken
            for correlations in kinds[kind][taken] if taken is not None else ():
                speaking.update(correlations[j] for j in best.values())
        best, taken = seen[kind, keys]
        for i, (key, dur, correlation) in enumerate(launches):
            total += dur
            (matched if i in best else unmatched)[key[0]] += dur
            if i in best:
                pairs[correlation] = kinds[kind][taken][0][best[i]]
    return {
        "us": total,
        "matched_us": sum(matched.values()),
        "unmatched": dict(unmatched),
        "matched_names": dict(matched),
        "speaking": speaking,
        "pairs": pairs,
    }


def judge(timing, evidence, speaking=None):
    """timing, evidence: {rank: events}. Returns (problems [(what, how)], facts). ``speaking``, a dict, is filled with
    {rank: the evidence window's launches (correlation numbers) that were matched}."""
    problems, facts = [], {"needed": NEEDED, "ranks": {}, "matched_names": collections.Counter()}
    if set(timing) != set(evidence):
        return [
            (
                f"the windows hold different ranks: {sorted(timing)} and {sorted(evidence)}",
                "capture every rank in both windows",
            )
        ], facts
    for rank in sorted(timing):
        (slow, first), (stacked, second) = steps(timing[rank]), steps(evidence[rank])
        if not slow or not stacked:
            problems.append(
                (
                    f"rank {rank}: no steady step in the {'timing' if not slow else 'evidence'} window",
                    "capture longer windows under a steady load",
                )
            )
            continue
        if first != second or len(first) != 1:
            problems.append(
                (
                    f"rank {rank}: the windows were launched by different processes ({sorted(first)} and "
                    f"{sorted(second)}): not one unrestarted server",
                    "capture both windows on one server",
                )
            )
        said = match(slow, stacked)
        if speaking is not None:
            speaking[rank] = said["speaking"]
        share = said["matched_us"] / said["us"] if said["us"] else 0.0
        worst = sorted(said["unmatched"].items(), key=lambda x: -x[1])[:10]
        facts["ranks"][rank] = {
            "matched_share": round(share, 4),
            "kernel_us": round(said["us"], 1),
            "steps": {"timing": len(slow), "evidence": len(stacked)},
            "unmatched_share": {name: round(us / said["us"], 4) for name, us in worst},
        }
        facts["matched_names"].update(said["matched_names"])
        if share < NEEDED:
            listed = ", ".join(f"{name} {us / said['us']:.1%}" for name, us in worst[:5])
            problems.append(
                (
                    f"rank {rank}: the evidence window speaks for {share:.1%} of the timing window's kernel "
                    f"time, {NEEDED:.0%} is needed; unmatched: {listed}",
                    "capture both windows under one steady load, long enough to hold the same kinds of step",
                )
            )
    facts["matched_names"] = dict(facts["matched_names"])
    return problems, facts
