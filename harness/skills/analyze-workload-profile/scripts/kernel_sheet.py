USAGE = """The case sheet of a profile's hot kernels.

Usage: kernel_sheet.py --reduction reduction.json [--reduction ...] [--findings findings.json ...]
           [--located located.json ...] [--standalone standalone.json ...] [--manifest manifest.json]
           [--hotspot hotspot.json] [--top 30] --output kernels.json

One row per kernel over every profiled window given, largest first: what it costs, whether that cost is work,
and the cases it ran, in a document that needs nothing else to be read. It is the brief for whoever takes a
kernel further (a roofline analysis, a standalone reproducer, the kernel's own repository) and the kernel
section of render_report.py. Give each window's reduction (reduce_trace.py) with its findings (diagnose.py);
the kernels are those of the trace the findings are about, else of the first trace.

Per kernel:
- kernel, symbol, family: a readable name (templates, arguments and code-object suffixes cut), the full symbol,
  and a family read from the name and the ops, for grouping only: no number or verdict depends on it.
- calls, gpu_ms: device time in the profiled windows. work_ms and wait_ms split it by the diagnosis' verdict
  (work, wait, not established; null without findings: then all of it counts as work). share and
  cumulative_share are of the work of every kernel, the ones outside the tables included, in rank order.
- share_of_step: its work as a share of the unprofiled step, per window [least, median, most], where a server
  histogram times the step; null where none does: its shares are then of the profiled window.
- us_per_call: in the server under the profiler (mean, the 95% interval in its largest stratum, least and
  most over the windows), and alone by the clock and under the profiler when reproduce_kernel.py ran it.
  reads_long is set under 10 us per call: under ROCm's tracer a kernel reads at least about 4.5 us.
- cases: op, input shapes and dtypes with their calls, largest first, each with its stratum and where the
  case comes from (the window itself, a graph capture by position, the capture's superset, another phase).
  strata: per stratum calls, time per call and how it is launched (graph replay or direct).
- library, source, files: where locate_kernel.py found the symbol; none when its name is in more than 20 files.
  standalone: reproduce_kernel.py's document.
- owed: what a roofline still needs and this sheet does not hold (no case, no shapes, not located, no
  standalone time, a verdict that is not work).

device, stack and model are the manifest's facts a bound needs: the device model with its clock levels and
memory, the build of torch and the runtime, the versions of the framework and kernel libraries, the model's
dimensions. families sums the kernels by family; outside is the row of kernels beyond the reductions' tables.
"""

import argparse
import collections
import json
import re
import statistics
import sys
from pathlib import Path

FAMILIES = (
    ("collective", r"all_?reduce|all_?gather|cross_device|reduce_scatter|nccl|rccl|comms|(^|:|_)ar_"),
    ("MoE", r"moe|expert|router"),
    ("attention", r"attn|attention|fmha|(^|:|_)mha|rope|kv_"),
    ("GEMM", r"gemm(?!a_)|^Cijk_|matmul|(^|:|_)mm($|_)|linear|splitk"),
    ("normalization", r"norm"),
    ("quantization", r"quant"),
    ("sampling", r"softmax|top_?k|sort|argmax|multinomial"),
    ("copy", r"copy|memcpy|memset|fill|(^|_)cat(_|$)|reshape|index|gather|scatter|embedding"),
    ("elementwise", r"elementwise|binary|unary|(^|_)(add|mul|div|sub|pow|cast)(_|$)|sigmoid|silu|gelu|relu"),
)
READS_LONG_US = 10.0
LIBRARIES = (".so", ".co", ".hsaco", ".cubin")
BINARIES = (*LIBRARIES, ".o", ".a", ".dat")
GENERIC = 20


class Sheet:
    def __init__(self, reductions, findings, located, standalone, manifest, hotspot):
        self.windows = []
        found = {document["trace"]: document for document in map(self.load, findings)}
        for path in reductions:
            traces = self.load(path)["traces"]
            trace = next((trace for trace in traces if trace["trace"] in found), traces[0])
            self.windows.append((path, trace, found.get(trace["trace"])))
        self.files = {row["kernel"]: row["files"] for path in located for row in self.load(path)["kernels"]}
        self.standalone = {row["symbol"]: row for row in map(self.load, standalone)}
        self.manifest = self.load(manifest) if manifest else None
        self.run = {row["symbol"]: row for row in (self.load(hotspot)["kernels"] if hotspot else ())}

    @staticmethod
    def load(path):
        if not path.is_file():
            sys.exit(f"kernel_sheet: not a file: {path}")
        return json.loads(path.read_text())

    @staticmethod
    def name(kernel):
        text = re.sub(r"\s*\[clone [^\]]*\]|\.kd$", "", kernel).strip()
        tile = re.search(r"^(Cijk_[A-Za-z]+_[A-Za-z]+_[A-Z]+)_.*?_(MT\d+x\d+x\d+)_", text)
        if tile:
            return f"{tile[1]} {tile[2]} (Tensile)"
        depth, plain = 0, []
        for character in re.sub(r"^(void|int|bool|float|auto)\s+", "", text):
            depth += character in "<(["
            if not depth:
                plain.append(character)
            depth -= character in ">)]"
        plain = "".join(plain).strip() or text
        return plain if len(plain) <= 64 else plain[:61] + "..."

    def kernels(self, top):
        merged = {}
        for _, trace, found in self.windows:
            judged = {row["symbol"]: row for row in (found or {}).get("kernels", ())}
            for row in trace["kernels"] + [
                {
                    "kernel": f"({trace['tail']['kernels']} kernels outside the table)",
                    "symbol": "(tail)",
                    **trace["tail"],
                }
            ] * bool(trace.get("tail")):
                verdict = judged.get(row["symbol"])
                into = merged.setdefault(
                    row["symbol"],
                    {
                        "kernel": row["kernel"],
                        "symbol": row["symbol"],
                        "calls": 0,
                        "gpu_ms": 0.0,
                        "work_ms": 0.0,
                        "wait_ms": 0.0,
                        "verdicts": collections.Counter(),
                        "per_call": [],
                        "steps": [],
                        "strata": {},
                        "cases": {},
                        "evidence": None,
                    },
                )
                into["calls"] += row["calls"]
                into["gpu_ms"] += row["gpu_ms"]
                into["work_ms"] += verdict["work_ms"] if verdict else row["gpu_ms"]
                into["wait_ms"] += verdict["wait_ms"] if verdict else 0.0
                into["per_call"].append(row["gpu_ms"] * 1e3 / row["calls"] if row["calls"] else 0.0)
                if verdict:
                    into["verdicts"][verdict["verdict"]] += 1
                    into["evidence"] = into["evidence"] or verdict.get("evidence")
                    into["steps"] += [verdict["share_unprofiled"]] * (
                        verdict.get("share_unprofiled") is not None
                    )
                for phase in row["phases"]:
                    stratum = into["strata"].setdefault(
                        phase["phase"],
                        {
                            "stratum": phase["phase"],
                            "calls": 0,
                            "gpu_ms": 0.0,
                            "ci95": phase.get("mean_us_ci95"),
                            "launch": phase.get("launch"),
                        },
                    )
                    stratum["calls"] += phase["calls"]
                    stratum["gpu_ms"] += phase["gpu_ms"]
                    for case in phase.get("cases", ()):
                        key = json.dumps([case.get("op"), case.get("input_dims"), case.get("input_types")])
                        kept = into["cases"].setdefault(
                            key,
                            {
                                "op": case.get("op"),
                                "shapes": case.get("input_dims"),
                                "dtypes": case.get("input_types"),
                                "calls": 0,
                                "stratum": case.get("phase", phase["phase"]),
                                "from": phase.get("cases_from") or "the window's own ops",
                            },
                        )
                        kept["calls"] += (
                            case.get("calls") or case.get("phase_calls") or case.get("capture_calls") or 0
                        )
        work = sum(row["work_ms"] for row in merged.values()) or 1.0
        ranked = sorted(merged.values(), key=lambda row: (row["symbol"] == "(tail)", -row["work_ms"]))
        rows, running, names = [], 0.0, collections.Counter()
        for row in ranked:
            running += row["work_ms"]
            if len(rows) >= top and row["symbol"] != "(tail)":
                continue
            outside = row["symbol"] == "(tail)"
            name = row["kernel"] if outside else self.name(row["kernel"])
            names[name] += 1
            cases = sorted(row.pop("cases").values(), key=lambda case: -case["calls"])
            strata = sorted(row.pop("strata").values(), key=lambda stratum: -stratum["gpu_ms"])
            texts = [name, (cases[0]["op"] or "") if cases else ""]
            files = self.files.get(row["symbol"]) or []
            matched, files = len(files), files if len(files) <= GENERIC else []
            alone, verdicts, steps = self.standalone.get(row["symbol"]), row.pop("verdicts"), row.pop("steps")
            per_call, mean = row.pop("per_call"), row["gpu_ms"] * 1e3 / row["calls"] if row["calls"] else 0.0
            verdict = (
                None
                if not verdicts
                else "wait"
                if verdicts["wait"]
                else "work"
                if set(verdicts) == {"work"}
                else "not established"
            )
            owed = (
                []
                if outside
                else [
                    text
                    for text, missing in (
                        (
                            "no op: the trace recorded none for this kernel (replayed from a graph with no capture trace, or "
                            "launched by a library call)",
                            not cases,
                        ),
                        ("no input shapes for its op", cases and not any(case["shapes"] for case in cases)),
                        (
                            f"its name matches {matched} files, too many to say which defines it: give locate_kernel.py a "
                            "more specific name of the symbol",
                            matched > GENERIC,
                        ),
                        ("the symbol was not located in a file (locate_kernel.py)", not matched),
                        (
                            "no standalone time (reproduce_kernel.py): its time per call is the profiled server's alone",
                            alone is None,
                        ),
                        (
                            f"its verdict is {verdict or 'not diagnosed'}: its time is not established as its own work",
                            verdict != "work",
                        ),
                    )
                    if missing
                ]
            )
            rows.append(
                {
                    "rank": len(rows) + 1,
                    "kernel": name + (f" #{names[name]}" if names[name] > 1 else ""),
                    "symbol": row["symbol"],
                    "family": "(outside)"
                    if outside
                    else next(
                        (
                            family
                            for text in texts
                            for family, pattern in FAMILIES
                            if re.search(pattern, text, re.I)
                        ),
                        "other",
                    ),
                    "calls": row["calls"],
                    "gpu_ms": round(row["gpu_ms"], 3),
                    "work_ms": round(row["work_ms"], 3),
                    "wait_ms": round(max(row["wait_ms"], 0.0), 3),
                    "share": round(row["work_ms"] / work, 4),
                    "cumulative_share": round(running / work, 4),
                    "share_of_step": [
                        round(value, 4) for value in (min(steps), statistics.median(steps), max(steps))
                    ]
                    if steps
                    else None,
                    "run_ms": self.run.get(row["symbol"], {}).get("run_ms"),
                    "share_of_run": self.run.get(row["symbol"], {}).get("share_of_run"),
                    "verdict": verdict,
                    "verdicts": dict(verdicts),
                    "evidence": row["evidence"],
                    "us_per_call": {
                        "in_server": round(mean, 3),
                        "ci95": strata[0]["ci95"] if strata else None,
                        "over_windows": [round(min(per_call), 3), round(max(per_call), 3)],
                        "alone_by_clock": alone and alone["standalone_us"],
                        "alone_under_profiler": alone and alone["profiled_us"],
                        "alone_over_in_server": alone and round(alone["standalone_us"] / mean, 3)
                        if mean
                        else None,
                    },
                    "reads_long": not outside and mean < READS_LONG_US,
                    "launch": "/".join(sorted({stratum["launch"] for stratum in strata if stratum["launch"]}))
                    or None,
                    "cases": cases,
                    "strata": [
                        {
                            **stratum,
                            "gpu_ms": round(stratum["gpu_ms"], 3),
                            "us_per_call": round(stratum["gpu_ms"] * 1e3 / stratum["calls"], 3)
                            if stratum["calls"]
                            else None,
                        }
                        for stratum in strata
                    ],
                    "library": next(
                        (Path(file).name for file in files if Path(file).suffix in LIBRARIES), None
                    ),
                    "source": next((file for file in files if Path(file).suffix not in BINARIES), None),
                    "files": files[:8],
                    "standalone": alone,
                    "owed": owed,
                }
            )
        return rows

    def document(self, top):
        rows = self.kernels(top)
        families = collections.defaultdict(lambda: collections.Counter())
        for row in rows:
            families[row["family"]].update(
                kernels=1,
                gpu_ms=row["gpu_ms"],
                work_ms=row["work_ms"],
                wait_ms=row["wait_ms"],
                share=row["share"],
            )
        manifest = self.manifest or {}
        devices = collections.Counter(
            json.dumps(
                {
                    key: gpu.get(key)
                    for key in ("model", "vram_gib", "power_cap_w", "link", "driver_version", "vbios")
                },
                sort_keys=True,
            )
            for gpu in manifest.get("gpus", ())
        )
        clocks = [
            max(gpu["sclk_levels_mhz"]) for gpu in manifest.get("gpus", ()) if gpu.get("sclk_levels_mhz")
        ]
        stack, model = manifest.get("stack") or {}, manifest.get("model") or {}
        shown = re.compile(r"^(torch|vllm|sglang|triton|aiter|flydsl|aklr|sikl|transformers|numpy)$", re.I)
        small = [trace["small_kernels"] for _, trace, _ in self.windows if trace.get("small_kernels")]
        return {
            "about": "Hot GPU kernels of a serving workload, one row each, ranked by work; see the fields in "
            "kernel_sheet.py --help. Times are milliseconds of device time in the profiled windows unless "
            "named otherwise; us_per_call is microseconds; shares are fractions.",
            "windows": [
                {
                    "reduction": str(path),
                    "trace": trace["trace"],
                    "wall_ms": trace["wall_ms"],
                    "ranks": trace.get("ranks"),
                    "diagnosed": found is not None,
                    "anchored": bool(found and any(row.get("unprofiled_step_ms") for row in found["strata"])),
                }
                for path, trace, found in self.windows
            ],
            "device": [
                {
                    **json.loads(facts),
                    "count": count,
                    "top_clock_mhz": [min(clocks), max(clocks)] if clocks else None,
                }
                for facts, count in devices.items()
            ]
            or None,
            "stack": {
                "torch": stack.get("torch"),
                "rocm": stack.get("rocm"),
                "python": stack.get("python"),
                "packages": {
                    name: version
                    for name, version in sorted((stack.get("packages") or {}).items())
                    if shown.match(name)
                },
            }
            if stack
            else None,
            "model": {
                "path": model.get("path"),
                **{
                    key: value
                    for key, value in (model.get("config") or {}).items()
                    if not isinstance(value, (dict, list))
                },
            }
            if model
            else None,
            "kernels": [row for row in rows if row["symbol"] != "(tail)"],
            "outside": next((row for row in rows if row["symbol"] == "(tail)"), None),
            "short_calls": {
                "under_us": small[0]["under_us"],
                "calls_share": [
                    min(row["calls_share"] for row in small),
                    max(row["calls_share"] for row in small),
                ],
                "gpu_ms": round(sum(row["gpu_ms"] for row in small), 3),
                "note": "the same device time as the kernels above, seen by call length: never add the two",
            }
            if small
            else None,
            "families": sorted(
                (
                    {
                        "family": family,
                        "kernels": total["kernels"],
                        "gpu_ms": round(total["gpu_ms"], 3),
                        "work_ms": round(total["work_ms"], 3),
                        "wait_ms": round(max(total["wait_ms"], 0.0), 3),
                        "share": round(total["share"], 4),
                    }
                    for family, total in families.items()
                ),
                key=lambda row: -row["work_ms"],
            ),
        }


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--reduction",
        type=Path,
        action="append",
        required=True,
        help="reduce_trace.py output; repeat per window",
    )
    parser.add_argument(
        "--findings", type=Path, action="append", default=[], help="diagnose.py output of a window; repeat"
    )
    parser.add_argument(
        "--located", type=Path, action="append", default=[], help="locate_kernel.py output; repeat"
    )
    parser.add_argument(
        "--standalone", type=Path, action="append", default=[], help="reproduce_kernel.py output; repeat"
    )
    parser.add_argument(
        "--manifest", type=Path, help="describe_server.py output: the device, stack and model facts"
    )
    parser.add_argument(
        "--hotspot", type=Path, help="combine_windows.py output with each kernel's share of the run"
    )
    parser.add_argument("--top", type=int, default=30, help="kernels kept (default %(default)s)")
    parser.add_argument("--output", type=Path, required=True, help="write the sheet here as JSON")
    args = parser.parse_args()
    document = Sheet(
        args.reduction, args.findings, args.located, args.standalone, args.manifest, args.hotspot
    ).document(args.top)
    args.output.write_text(json.dumps(document, indent=1) + "\n")
    diagnosed = sum(window["diagnosed"] for window in document["windows"])
    print(
        f"== {len(document['kernels'])} kernels of {len(document['windows'])} profiled window(s), "
        f"{diagnosed} diagnosed"
        + ("" if diagnosed else ": no verdicts, every share is of profiled device time")
    )
    print(
        " #  work%   cum%   us/call  verdict          family         kernel  [op, shapes of its largest case]"
    )
    for row in document["kernels"] + [document["outside"]] * bool(document["outside"]):
        case = row["cases"][0] if row["cases"] else {}
        print(
            f"{row['rank']:2} {row['share']:6.1%} {row['cumulative_share']:6.1%} "
            f"{row['us_per_call']['in_server']:9.2f}{'*' if row['reads_long'] else ' '} {row['verdict'] or '-':16} "
            f"{row['family'][:14]:14} {row['kernel'][:58]}"
            + (f"  [{case.get('op')} {json.dumps(case.get('shapes'))[:60]}]" if case else "")
        )
    print(
        "* under 10 us per call: reads long under the profiler. work% is of every kernel's work, waits left out."
    )
    for row in document["families"]:
        print(
            f"family {row['family']:20} {row['kernels']:3} kernels  work {row['work_ms']:10.1f} ms "
            f"{row['share']:6.1%}"
            f"  wait {row['wait_ms']:10.1f} ms"
        )


if __name__ == "__main__":
    main()
