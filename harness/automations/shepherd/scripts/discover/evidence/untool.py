"""The trace as it would be without the shape profiler's trampolines.

TraceLens' generic_shape_profiler puts its own frames between a caller and the function it wraps:

    caller
      <generic_shape_profiler>(1): f          the trampoline, under the wrapped function's own name
        generic_shape_profiler.py: _call_launcher -> ... -> torch custom op
          generic_shape_profiler.py: _launcher_impl
            generic_shape_profiler.py: run
              f                               the function that was wrapped

Where it cannot record a launch's arguments it calls the function itself, with none of the frames between:

    caller
      <generic_shape_profiler>(1): f
        generic_shape_profiler.py: _call_launcher
          f                                     the function that was wrapped
Code that reads "the frame right under the hook" then finds the trampoline. ``strip`` takes the trampoline and all
of its own frames out, so that what ran under ``run`` sits right under the caller. Frames are told apart by the
times of one thread's frames, as every reader of these traces nests them.
"""

import collections

TRAMPOLINE = "<generic_shape_profiler>(1): "
OWN = "generic_shape_profiler.py("
ROUNDING = 0.002  # us: ends of nested frames may differ by the trace's rounding


class UnknownLayout(Exception):
    """A trampoline whose wrapped function cannot be found: the callers under it would be read wrongly."""


def trampoline(name):
    return name.startswith(TRAMPOLINE)


def _own(name, function):
    return name.startswith(OWN) and name.endswith("): " + function)


def _wrapped(name, over):
    """A frame that is the function the trampoline ``over`` stands for, and none of the profiler's own."""
    return not name.startswith(OWN) and name.endswith("): " + over[len(TRAMPOLINE) :])


def strip(events):
    """``events`` without the trampolines and their own frames; the list given when it has none."""
    threads = collections.defaultdict(list)
    found = False
    for index, e in enumerate(events):
        if e.get("cat") == "python_function" and e.get("ph", "X") == "X":
            threads[e.get("pid"), e.get("tid")].append(index)
            found = found or trampoline(e["name"])
    if not found:
        return events
    drop = set()
    lost = []
    for indexes in threads.values():
        indexes.sort(key=lambda i: (events[i]["ts"], -events[i].get("dur", 0)))
        # (end, mode, name, trampoline it belongs to); mode: keep | tool | run
        running = []
        inner = {}  # trampoline -> [has a frame under it, has its run]
        for i in indexes:
            e = events[i]
            end = e["ts"] + e.get("dur", 0)
            while running and (running[-1][0] <= e["ts"] or running[-1][0] < end - ROUNDING):
                running.pop()
            above = running[-1] if running else None
            mode, owner = "keep", None
            if above and above[1] == "tool":
                owner = above[3]
                inner[owner][0] = True
                if _own(e["name"], "run") and _own(above[2], "_launcher_impl"):
                    mode, inner[owner][1] = "run", True
                elif _own(above[2], "_call_launcher") and _wrapped(e["name"], events[owner]["name"]):
                    inner[owner][1] = True  # it stays: nothing of the profiler's is between it and the caller
                else:
                    mode = "tool"
            elif trampoline(e["name"]):
                mode, owner = "tool", i
                inner[i] = [False, False]
            if mode != "keep":
                drop.add(i)
            running.append((end, mode, e["name"], owner))
        lost += [events[i]["name"] for i, (held, run) in inner.items() if held and not run]
    if lost:
        names = ", ".join(sorted({n[len(TRAMPOLINE) :] for n in lost})[:8])
        raise UnknownLayout(
            f"{len(lost)} shape profiler trampolines have no _launcher_impl -> run under them ({names}): another "
            "TraceLens than the one read here; the frames under its hooks cannot be told apart"
        )
    return [e for i, e in enumerate(events) if i not in drop]
