"""evidence/route_attributes.json of one phase, from the records the profiled server's processes left in route_attrs/.

The processes' groups are put together where caller, tensors and every value read agree (``ranks`` says which saw
them). ``calls.window`` counts the calls inside this phase's windows only; ``capture`` and ``all`` are of the server's
whole life. A capture without the record says so: nothing is assumed about what a route read.
"""

from __future__ import annotations

import calendar
import json
import time

SCHEMA = "aklr-route-attributes/1"
GROUPS = 2000  # per route, as in the probe; further calls are only counted
WHERE = ("window", "capture", "all")


def epoch(stamp):
    return calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ"))


def spans(manifest, phase):
    """The (first, last) second of each window of the phase, from the capture's manifest."""
    if not manifest.is_file():
        return []
    return [
        (epoch(w["started_at"]), epoch(w["exported_at"]))
        for w in json.loads(manifest.read_text()).get("windows") or []
        if w.get("phase") == phase and w.get("started_at") and w.get("exported_at")
    ]


def nothing():
    return dict.fromkeys(WHERE, 0)


def add(total, more):
    for where in WHERE:
        total[where] += more.get(where) or 0


def of_phase(answer, windows):
    """One returned entry's counts, its window calls cut to the phase's windows."""
    calls = dict(answer["calls"])
    if windows:
        calls["window"] = sum(
            n
            for second, n in answer["window_seconds"].items()
            if any(a <= int(second) <= b for a, b in windows)
        )
    return calls


def document(directory, manifest, phase):
    files = sorted(directory.glob("route_attrs.*.json")) if directory.is_dir() else []
    if not files:
        missing = (
            "the capture has no route_attrs/ record: the probe did not run in the profiled server. Which line a "
            "route returned from and what it read there (engine settings, attributes, helpers' answers) are not "
            "known, so a reason that rests on them cannot be judged; only what follows from the call's tensors and "
            "the source's literals can"
        )
        return {"schema": SCHEMA, "recorded": False, "missing": missing, "processes": 0, "routes": []}
    windows, routes, errors = spans(manifest, phase), {}, []
    for path in files:
        record = json.loads(path.read_text())
        errors += [e for e in record.get("errors") or [] if e not in errors]
        for route in record.get("routes") or []:
            key = (route["kind"], route["file"], route["function"], route["line"], tuple(route["target"]))
            held = routes.setdefault(key, {"groups": {}, "truncated": nothing()})
            add(held["truncated"], route.get("truncated") or {})
            for group in route["groups"]:
                reads = [
                    (r["at"], r["source"], r["kind"], [v["value"] for v in r["values"]], r["missing"])
                    for r in group["reads"]
                ]
                same = json.dumps([group["caller"], group["args"], reads], sort_keys=True)
                merged = held["groups"].setdefault(
                    same, {"group": group, "calls": nothing(), "ranks": set(), "returned": {}}
                )
                if record.get("rank") is not None:
                    merged["ranks"].add(record["rank"])
                for answer in group["returned"]:
                    calls = of_phase(answer, windows)
                    add(merged["calls"], calls)
                    how = {k: answer[k] for k in ("kind", "reason", "at", "inner") if k in answer}
                    held_answer = merged["returned"].setdefault(json.dumps(how), (how, nothing()))
                    add(held_answer[1], calls)
    out = []
    for (kind, file, function, line, target), held in sorted(routes.items()):
        ordered = sorted(
            held["groups"].values(), key=lambda g: -(g["calls"]["window"] + g["calls"]["capture"])
        )
        for dropped in ordered[GROUPS:]:
            add(held["truncated"], dropped["calls"])
        groups = [
            {
                "caller": g["group"]["caller"],
                "args": g["group"]["args"],
                "calls": g["calls"],
                "ranks": sorted(g["ranks"]),
                "reads": [
                    read | {"values": [{"value": v["value"], "calls": g["calls"]} for v in read["values"]]}
                    for read in g["group"]["reads"]
                ],
                "returned": [how | {"calls": c} for how, c in g["returned"].values()],
            }
            for g in ordered[:GROUPS]
        ]
        out.append(
            {
                "kind": kind,
                "file": file,
                "function": function,
                "line": line,
                "target": list(target),
                "groups": groups,
                "truncated": held["truncated"],
            }
        )
    return {
        "schema": SCHEMA,
        "recorded": True,
        "missing": None,
        "processes": len(files),
        "window_calls": f"the {phase} windows"
        if windows
        else "every sampled window: the manifest times none",
        "errors": errors,
        "routes": out,
    }


def write(capture_dir, out, phase):
    said = document(capture_dir / "route_attrs", capture_dir / "manifest.json", phase)
    (out / "route_attributes.json").write_text(json.dumps(said, indent=1))
    return said
