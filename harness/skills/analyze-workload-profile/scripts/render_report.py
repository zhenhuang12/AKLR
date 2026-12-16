USAGE = """The static report of a profile's artifacts.

Usage: render_report.py DIR_OR_FILE [...] [--output report.html] [--title TEXT]

Reads every document the other scripts wrote under the directories given and renders one self-contained HTML
file: no server, no network, nothing fetched when it is opened. A document is recognised by what it holds,
not by its name, so a task's artifact directory is the only argument: window.json, reductions, checks,
findings, hotspot, run, prediction, comparison, standalone, manifest and kernels.json documents, and folded
stack samples (*.folded). A profiled window is its reduction joined with the findings of one of its traces,
the checks that open on that trace and the window.json whose seconds hold the trace's start; it is labelled
by the window's directory. A directory with a run and no profiled window is a page too.

The page, each part present when its documents are, and otherwise named at the end with the command that
writes them:
  hotspot     the run's AgentX metrics; the page's statements in short; one row per cause of lost time over
               every window, by what removing it returns to the unprofiled server: what measurement stands
               behind it, its bound summed over the windows with its range from window to window and from rank
               to rank, the windows and ranks it stands in, its bound in AgentX's metrics; stalls and
               compilations as what they are, with what the run paid for compilations; each window's wall
               split into kernel work, kernel waits and GPU idle by cause, the state of the checks
  code         hotspot.json's `hotspots`, what the optimizer is handed: one row per hotspot over every window
               with its kind, where it is (the engine function with the frames above it, when a window was
               taken with stacks; else the kernel or the host activity), its stratum and the metrics that
               feeds, its share of a step and of what, its status and verdict; per engine function its kernels
               and its ops with shapes; and, when no window had stacks, that and the command that takes one
  kernels      kernels.json: each kernel's share of the work with the cumulative share, family, time per call,
               verdict, op and shapes, library; the families; one case sheet per kernel
  framework    what the GPU idled under, ranked; runtime calls (launch, synchronize, copy), copies per direction,
               the server's threads on a CPU; an icicle of each folded stack file
  time         the run's time slices (throughput, latency, requests in flight) with the profiled windows, their
               export stalls, the compilations and the worst slices marked; inside each window, GPU-busy time
               per time block by stratum, and per second each device and the server's own series
  ranks        every rank beside its device: work, wait, idle, telemetry, the rank the others wait for; ranks by
               windows
  regimes      the run's step size classes with their weight, what was profiled of each, what to capture next
  checks       one row per check over every rank and window: the worst verdict, its number, the next action;
               per stratum, what its unprofiled step is read from (a histogram, a capture of host activity
               alone, nothing), with the capture's own proof and the unprofiled server's stalls
  findings     how a step reaches a request and how the rates and the first token are predicted, or that they
               are not; each cause with every window it is in, its predicted change of AgentX's metrics
               with the interval, the words "bound only", what-ifs and gaps
  experiments  each comparison beside the prediction it was scored against: what was predicted before the
               candidate ran, what was measured, the part of the bound's gain that arrived, the verdict in its
               own words with what it means, and every metric's runs against its prediction
  environment  devices, host, stack, launch command, the machine code the server wrote by directory, and what
               could not be read
  no name      what no cause was found for, largest first, with what would name it

One cause is one row: findings of several windows are merged by what the documents identify a cause by, its
class and its kernel or host activity (as diagnose.py does over ranks and predict_gain.py over windows). Kept
apart on the page because they are different things: a finding that is another view of the same time (short
calls against the kernels) is listed under its own heading and never added; a kernel under 10 us per call is
marked as reading long under the profiler; a share of a stratum no histogram times is marked as a share of
the profiled window; a bound (the cause removed entirely) is named a limit and never a forecast; a
prediction made for one experiment, the only kind that holds an expectation, is shown with that experiment,
not as the profile's. Classes, checks, metrics and verdicts are those the documents hold. Every chart has
its numbers in a table beside or under it. Prints the sections written and the documents it did not find.
"""

import argparse
import collections
import json
import math
import re
import statistics
import sys
from html import escape
from pathlib import Path

SERIES = ("s1", "s2", "s3", "s4", "s5", "s6", "s7")
SEVERITY = {"fail": 0, "warn": 1, "not run": 2, "info": 3, "ok": 4}
BAND = '<i style="background:var(--wash);border:1px solid var(--s1)"></i>'
READS_LONG = (
    "under 10 us per call a kernel reads long under the profiler: about 4.5 us is the tracer's floor, "
    "not its cost"
)
ICON = {
    "fail": "✕",
    "warn": "!",
    "not run": "–",
    "info": "i",
    "ok": "✓",
    "work": "■",
    "wait": "◧",
    "not established": "?",
    "missing": "✕",
    "costly": "!",
    "partial": "◐",
    "unknown": "?",
    "pass": "✓",
}
VERDICT = {
    "held": ("ok", "inside the expected interval, or nothing predicted and nothing measured"),
    "within the bound": (
        "info",
        "only a bound was predicted, and it holds for any gain up to it, none included: "
        "read what part of the bound's gain arrived",
    ),
    "fell short": ("warn", "a miss: less than the expected interval"),
    "exceeded": ("warn", "a miss: more than the expected interval, still within the bound"),
    "beyond the bound": (
        "fail",
        "a miss: more than removing the cause could return, so the change did something "
        "else too or the finding is wrong",
    ),
    "not separable": ("not run", "inside the spread of the baseline's runs: more runs, or a larger effect"),
    "regressed": ("fail", "worse than the baseline by more than its spread"),
}
STYLE = """
.viz-root{--surface:#fcfcfb;--plane:#f9f9f7;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;
--axis:#c3c2b7;--border:rgba(11,11,11,.10);--s1:#2a78d6;--s2:#eb6834;--s3:#1baf7a;--s4:#eda100;--s5:#e87ba4;
--s6:#008300;--s7:#6250d6;--other:#c3c2b7;--good:#0ca30c;--warning:#fab219;--serious:#ec835a;--critical:#d03b3b;
--lo:#cde2fb;--hi:#0d366b;--onlo:#0b0b0b;--onhi:#fff;--wash:rgba(42,120,214,.10);--stall:rgba(236,131,90,.22);
--compile:rgba(237,161,0,.55);color-scheme:light}
@media (prefers-color-scheme:dark){.viz-root{--surface:#1a1a19;--plane:#0d0d0d;--ink:#f0efec;--ink2:#c3c2b7;
--muted:#898781;--grid:#2c2c2a;--axis:#383835;--border:rgba(255,255,255,.10);--s1:#3987e5;--s2:#d95926;--s3:#199e70;
--s4:#c98500;--s5:#d55181;--s6:#008300;--s7:#9085e9;--other:#52514e;--lo:#0d366b;--hi:#cde2fb;--onlo:#fff;
--onhi:#0b0b0b;--wash:rgba(57,135,229,.16);--stall:rgba(236,131,90,.25);--compile:rgba(201,133,0,.6);
color-scheme:dark}}
.viz-root{margin:0;background:var(--plane);color:var(--ink);
font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:16px 20px 60px}h1{font-size:22px;margin:6px 0 2px}
h2{font-size:17px;margin:0 0 4px}h3{font-size:14px;margin:18px 0 6px}p{margin:4px 0 8px}
.sub,.note,figcaption{color:var(--ink2);font-size:12.5px}.note{margin:6px 0}
nav{position:sticky;top:0;background:var(--plane);padding:8px 0;border-bottom:1px solid var(--grid);z-index:5;
display:flex;gap:14px;flex-wrap:wrap}nav a{color:var(--ink2);text-decoration:none;font-size:13px}
nav a:hover{color:var(--ink);text-decoration:underline}
section{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:14px 16px;margin:14px 0}
.wide{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:12.5px}
th{font-weight:600;color:var(--ink2);text-align:left;border-bottom:1px solid var(--axis);padding:4px 8px 4px 0;
vertical-align:bottom}td{border-bottom:1px solid var(--grid);padding:4px 8px 4px 0;vertical-align:top}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
td.k{min-width:190px;max-width:330px;overflow-wrap:anywhere}
code,.mono{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;overflow-wrap:anywhere}
.tiles{display:flex;gap:10px;flex-wrap:wrap;margin:10px 0}
.tile{border:1px solid var(--border);border-radius:8px;padding:8px 12px;min-width:118px}
.tile b{display:block;font-size:20px;font-weight:600}.tile span{color:var(--ink2);font-size:12px}
.track{display:flex;gap:2px;height:12px;min-width:120px}
.track i{display:block;height:100%;border-radius:2px;min-width:1px}.track i:last-child{border-radius:2px 4px 4px 2px}
.s1{background:var(--s1)}.s2{background:var(--s2)}.s3{background:var(--s3)}.s4{background:var(--s4)}
.s5{background:var(--s5)}.s6{background:var(--s6)}.s7{background:var(--s7)}.other{background:var(--other)}
.rest{background:var(--grid)}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--ink2);margin:4px 0 8px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.chip{display:inline-block;border:1px solid var(--border);border-radius:10px;padding:0 7px;font-size:11.5px;
white-space:nowrap}.chip b{font-weight:700;margin-right:4px}.c-fail b,.c-missing b{color:var(--critical)}
.c-warn b,.c-costly b{color:var(--serious)}.c-ok b,.c-pass b{color:var(--good)}.c-wait b{color:var(--s2)}
.c-work b{color:var(--s1)}.c-fail,.c-missing{border-color:var(--critical)}
.c-warn,.c-costly{border-color:var(--serious)}details{margin:6px 0}
summary{cursor:pointer;color:var(--ink2);font-size:12.5px}details[open]>summary{margin-bottom:6px}
svg{display:block;width:100%;height:auto}svg text{font:11px system-ui,sans-serif;fill:var(--muted)}
svg .t{fill:var(--ink2)}svg .grid{stroke:var(--grid);stroke-width:1}svg .axis{stroke:var(--axis);stroke-width:1}
svg .hit{fill:transparent}svg .hit:hover{fill:var(--ink);fill-opacity:.07}
.heat td{text-align:center;padding:2px 3px;border:2px solid var(--surface);font-variant-numeric:tabular-nums;
font-size:11px;background:color-mix(in oklab,var(--hi) calc(var(--v)*1%),var(--lo));color:var(--onlo)}
.heat td.h{color:var(--onhi)}
.heat th{font-weight:400;font-size:11px;padding:2px 6px 2px 0;border:0;white-space:nowrap}.heat td.e{background:none}
.heat thead th+th{text-align:center;padding:2px 3px}.flame{font-size:10px;line-height:15px}
.fr{display:flex;flex-direction:column;min-width:0}
.fr>span{display:block;height:15px;margin:0 1px 1px 0;padding:0 3px;border-radius:2px;background:var(--lo);
color:var(--onlo);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.fr.d>span{background:color-mix(in oklab,var(--hi) 22%,var(--lo))}.kids{display:flex;min-width:0}
.iv{position:relative;height:8px;min-width:110px;margin:2px 0 5px;background:var(--grid);
border-radius:2px 4px 4px 2px}
.iv i{position:absolute;left:0;top:0;height:100%;background:var(--wash);border-right:2px solid var(--s1);
box-sizing:border-box}
.iv b{position:absolute;left:0;top:0;height:100%;background:var(--s1);border-radius:2px 4px 4px 2px}
.apart{border-left:3px solid var(--serious);padding-left:10px;margin:10px 0}
.glance{margin:6px 0 10px;padding-left:18px}.glance li{margin:4px 0}a{color:inherit}
td ul{margin:4px 0;padding-left:16px}
#tip{position:fixed;display:none;max-width:420px;background:var(--ink);color:var(--surface);padding:6px 9px;
border-radius:6px;font-size:12px;white-space:pre-wrap;pointer-events:none;z-index:9}
"""
SCRIPT = """
const tip=document.getElementById('tip');
function show(e){const t=e.target.closest('[data-tip]');if(!t){tip.style.display='none';return}
tip.textContent=t.dataset.tip;tip.style.display='block';const r=t.getBoundingClientRect();
const x=(e.clientX||r.left+r.width/2)+14,y=(e.clientY||r.bottom)+14;
tip.style.left=Math.min(x,innerWidth-tip.offsetWidth-8)+'px';
tip.style.top=Math.min(y,innerHeight-tip.offsetHeight-8)+'px'}
document.addEventListener('pointermove',show);document.addEventListener('focusin',show);
document.addEventListener('focusout',()=>{tip.style.display='none'});
"""


class Report:
    def __init__(self, roots):
        self.docs = collections.defaultdict(list)
        files = [
            path
            for root in roots
            for path in ([root] if root.is_file() else sorted(root.rglob("*")))
            if path.is_file() and path.suffix in (".json", ".folded") and path.stat().st_size < 64 << 20
        ]
        kinds = (
            ("checks", ("check", "verdict")),
            ("reduction", ("traces",)),
            ("findings", ("findings", "kernels", "trace")),
            ("sheet", ("kernels", "families")),
            ("hotspot", ("classes", "capture_next")),
            ("run", ("agentx_metrics",)),
            ("prediction", ("baseline", "link")),
            ("comparison", ("work", "metrics", "candidate")),
            ("standalone", ("standalone_us",)),
            ("manifest", ("gpus", "server")),
            ("window", ("wall_s", "samples")),
            ("preflight", ("rows", "capture")),
        )
        for path in files:
            if path.suffix == ".folded":
                self.docs["stacks"].append((path, path.read_text(errors="replace")))
                continue
            try:
                document = json.loads(path.read_text())
            except (ValueError, UnicodeDecodeError):
                continue
            first = document[0] if isinstance(document, list) and document else document
            if not isinstance(first, dict):
                continue
            kind = next(
                (
                    kind
                    for kind, keys in kinds
                    if all(key in first for key in keys)
                    and (kind != "reduction" or isinstance(first["traces"], list))
                ),
                None,
            )
            if kind and (kind == "checks") == isinstance(document, list):
                self.docs[kind].append((path, document))
        self.sheet = self.one("sheet") or {"kernels": [], "families": [], "outside": None}
        self.readable = {
            row["symbol"]: row["kernel"]
            for row in self.sheet["kernels"] + [self.sheet["outside"]] * bool(self.sheet.get("outside"))
        }
        self.windows = []
        for path, reduction in self.docs["reduction"]:
            names = [trace["trace"] for trace in reduction["traces"]]
            found = next(
                (document for _, document in self.docs["findings"] if document["trace"] in names), None
            )
            trace = next(
                trace for trace in reduction["traces"] if not found or trace["trace"] == found["trace"]
            )
            start = trace.get("start_unix") or 0.0

            window = next(
                (
                    (where, document)
                    for where, document in self.docs["window"]
                    if document.get("profiled")
                    and document["started_at_unix"] - 5 <= start <= document["ended_at_unix"]
                ),
                None,
            )
            self.windows.append(
                {
                    "label": window[0].parent.name
                    if window
                    else re.sub(r"^(reduction|red)[-_.]?", "", path.stem) or path.stem,
                    "start": start,
                    "reduction": reduction,
                    "trace": trace,
                    "findings": found,
                    "window": window and window[1],
                    "checks": next(
                        (
                            document
                            for _, document in self.docs["checks"]
                            if document[0].get("subject") == trace["trace"]
                        ),
                        None,
                    ),
                }
            )
        self.windows.sort(key=lambda window: (window["start"], window["label"]))
        self.colour, self.written, self.absent = {}, [], []
        made = [document for _, document in self.docs["prediction"] if document.get("baseline")]
        self.prediction = next(
            (document for document in made if not document.get("experiment")), made[0] if made else None
        )
        self.trials = []
        for path, document in self.docs["comparison"]:
            trial = document.get("experiment") or {}
            self.trials.append(
                (
                    path,
                    document,
                    next(
                        (
                            other
                            for other in made
                            if other.get("experiment")
                            and trial
                            and other["experiment"].get("metric") == trial["metric"]
                            and other["experiment"]["predicted"]["findings"] == trial["findings"]
                            and other["experiment"]["predicted"]["ratio"]["bound"] == trial["bound"]
                        ),
                        None,
                    ),
                )
            )
        guessed = {
            row["id"]: (row.get("class"), row.get("where"))
            for row in (self.prediction or {}).get("findings", ())
        }
        self.listed = max(
            (window for window in self.windows if window["findings"]),
            default=None,
            key=lambda window: sum(
                guessed.get(row["id"])
                == (
                    row["class"],
                    row["location"].get("kernel")
                    or (
                        row["location"].get("host") if isinstance(row["location"].get("host"), str) else None
                    ),
                )
                for row in window["findings"]["findings"]
            ),
        )
        for window in self.windows:
            for phase in sorted(window["trace"]["phases"], key=lambda phase: -(phase["gpu_ms"] or 0.0)):
                self.colour.setdefault(
                    phase["phase"], SERIES[len(self.colour)] if len(self.colour) < len(SERIES) else "other"
                )
        self.causes = self.merge()

    def one(self, kind):
        return self.docs[kind][0][1] if self.docs[kind] else None

    @staticmethod
    def number(value, digits=1, unit=""):
        if value is None:
            return "–"
        return f"{value:,.{digits}f}{unit}"

    @staticmethod
    def chip(state, text=None):
        return (
            f'<span class="chip c-{escape(str(state).replace(" ", "-"))}"><b>{ICON.get(state, "·")}</b>'
            f"{escape(text or str(state))}</span>"
        )

    @staticmethod
    def track(parts, total):
        total = total or 1.0
        return (
            '<div class="track">'
            + "".join(
                f'<i class="{colour}" style="width:{100 * max(value, 0.0) / total:.2f}%" tabindex="0" '
                f'data-tip="{escape(label)}: {value:,.1f} ({value / total:.1%})"></i>'
                for colour, value, label in parts
                if value and value > 0
            )
            + "</div>"
        )

    @staticmethod
    def table(head, rows, numeric=()):
        cells = "".join(
            f'<th class="{"n" if index in numeric else ""}">{name}</th>' for index, name in enumerate(head)
        )
        body = "".join(
            "<tr>"
            + "".join(
                f'<td class="{"n" if index in numeric else "k" if index == 0 else ""}">{cell}</td>'
                for index, cell in enumerate(row)
            )
            + "</tr>"
            for row in rows
        )
        return f'<div class="wide"><table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table></div>'

    @staticmethod
    def legend(items):
        return (
            '<div class="legend">'
            + "".join(f'<span><i class="{colour}"></i>{escape(name)}</span>' for colour, name in items)
            + "</div>"
        )

    @staticmethod
    def rank(trace, index):
        found = re.search(r"rank[-_]?(\d+)|TP-(\d+)", trace)
        return f"rank {found[1] or found[2]}" if found else f"trace {index}"

    @staticmethod
    def where(finding):
        place = finding["location"].get("symbol") or finding["location"].get("host")
        if isinstance(place, list):
            more = f" and {len(place) - 1} more" if len(place) > 1 else ""
            place = f"{place[0].get('host')}{more}" if place else None
        return place

    def subject(self, finding):
        place = self.where(finding)
        if place is None:
            return f"calls under {finding['location'].get('under_us', 0):g} us"
        name = finding["location"].get("kernel") or place
        return self.kernel(place, name if "::" in name else self.stratum(name))

    def kernel(self, symbol, fallback=None):
        name = self.readable.get(symbol) or fallback or symbol or ""
        return name if len(name) <= 70 else name[:67] + "..."

    def lines(self, title, xs, series, bands=(), marks=(), tips=(), log=False):
        width, height, left, right, top, bottom = 1000, 132, 58, 96, 18, 22
        values = [
            value for _, _, ys in series for value in ys if value is not None and (not log or value > 0)
        ]
        if not values or not xs:
            return ""
        low = min(values) if log else 0.0
        high = max(values) or 1.0
        if log:
            low, high = math.floor(math.log10(low)), math.ceil(math.log10(high) + 1e-9)
            high = high if high > low else low + 1
            ticks = list(range(low, high + 1))
        else:
            step = 10 ** math.floor(math.log10(high / 3)) if high > 0 else 1.0
            step = next(step * factor for factor in (1, 2, 5, 10) if high / (step * factor) <= 4)
            ticks, high = (
                [step * index for index in range(int(high / step) + 2)],
                step * (int(high / step) + 1),
            )
        x0, x1 = xs[0], xs[-1] if xs[-1] > xs[0] else xs[0] + 1.0
        plot = height - top - bottom

        def px(x):
            return left + (x - x0) / (x1 - x0) * (width - left - right)

        def py(y):
            y = math.log10(y) if log else y
            return top + (1 - (y - low) / (high - low)) * plot

        out = [
            f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
            f'<text class="t" x="{left}" y="11">{escape(title)}</text>',
        ]
        for x_from, x_to, colour, label in bands:
            a, b = max(px(max(x_from, x0)), left), min(px(min(x_to, x1)), width - right)
            if b > a:
                out.append(
                    f'<rect x="{a:.1f}" y="{top}" width="{max(b - a, 1.5):.1f}" height="{plot}" '
                    f'fill="var(--{colour})"/>'
                )
                if label:
                    out.append(f'<text x="{a + 2:.1f}" y="{top + 10}">{escape(label)}</text>')
        compact = (10 ** ticks[-1] if log else ticks[-1]) >= 10000
        for tick in ticks:
            y = top + (1 - (tick - low) / (high - low)) * plot
            shown = 10**tick if log else tick
            text = f"{shown / 1000:g}K" if compact and shown else f"{shown:g}"
            out.append(
                f'<line class="grid" x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}"/>'
                f'<text x="{left - 6}" y="{y + 3.5:.1f}" text-anchor="end">{text}</text>'
            )
        span = x1 - x0
        every = next(step for step in (1, 2, 5, 10, 30, 60, 120, 300, 600, 1800, 3600) if span / step <= 10)
        final = int(x1 // every)
        for index in range(int(x0 // every) + 1, final + 1):
            out.append(
                f'<text x="{px(index * every):.1f}" y="{height - 6}" text-anchor="middle">'
                f"{index * every:g}{' s' * (index == final)}</text>"
            )
        out.append(
            f'<line class="axis" x1="{left}" x2="{width - right}" y1="{height - bottom}" '
            f'y2="{height - bottom}"/>'
        )
        ends = []
        for name, colour, ys in series:
            path, pen = [], False
            for x, y in zip(xs, ys):
                if y is None or (log and y <= 0):
                    pen = False
                    continue
                path.append(f"{'L' if pen else 'M'}{px(x):.1f} {py(y):.1f}")
                pen = True
            out.append(
                f'<path d="{" ".join(path)}" fill="none" stroke="var(--{colour})" stroke-width="2" '
                'stroke-linejoin="round" stroke-linecap="round"/>'
            )
            last = next(
                ((x, y) for x, y in reversed(list(zip(xs, ys))) if y is not None and (not log or y > 0)), None
            )
            if last:
                ends.append((py(last[1]), name, colour))
        if len(series) == 1:
            for y, name, colour in ends:
                out.append(
                    f'<circle cx="{width - right + 6}" cy="{y:.1f}" r="4" fill="var(--{colour})" '
                    f'stroke="var(--surface)" stroke-width="2"/>'
                    f'<text class="t" x="{width - right + 14}" y="{y + 3.5:.1f}">{escape(name[:13])}</text>'
                )
        for x, y, label in marks:
            out.append(
                f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="5" fill="none" stroke="var(--critical)" '
                f'stroke-width="2"/>'
            )
            if label:
                out.append(
                    f'<text class="t" x="{px(x) + 8:.1f}" y="{max(py(y) - 6, top + 10):.1f}">'
                    f"{escape(label)}</text>"
                )
        half = (width - left - right) / max(len(xs) - 1, 1) / 2
        for index, tip in enumerate(tips):
            out.append(
                f'<rect class="hit" x="{px(xs[index]) - half:.1f}" y="{top}" width="{2 * half:.1f}" '
                f'height="{plot}" tabindex="0" data-tip="{escape(tip)}"/>'
            )
        legend = self.legend([(colour, name) for name, colour, _ in series]) if len(series) > 1 else ""
        return legend + "".join(out) + "</svg>"

    def heat(self, corner, columns, rows, top=None, digits=0):
        peak = (
            top
            or max(
                (value for _, values in rows for value in values if value is not None and value == value),
                default=1.0,
            )
            or 1.0
        )
        head = "".join(f"<th>{escape(str(column))}</th>" for column in columns)
        body = "".join(
            f"<tr><th>{escape(str(label))}</th>"
            + "".join(
                '<td class="e"></td>'
                if value is None or value != value
                else f'<td class="{"h" if value / peak > 0.55 else ""}" style="--v:{min(100 * value / peak, 100):.0f}">'
                f"{value:.{digits}f}</td>"
                for value in values
            )
            + "</tr>"
            for label, values in rows
        )
        return (
            f'<div class="wide"><table class="heat" style="width:auto"><thead><tr><th>{escape(corner)}</th>'
            f"{head}</tr></thead><tbody>{body}</tbody></table></div>"
        )

    @staticmethod
    def span(values, form="{:,.0f}"):
        low, high = form.format(min(values)), form.format(max(values))
        return low if low == high else f"{low} to {high}"

    def merge(self):
        held = collections.defaultdict(list)
        for window in self.windows:
            for row in (window["findings"] or {}).get("findings", ()):
                host = row["location"].get("host")
                place = row["location"].get("symbol") or (host if isinstance(host, str) else None)
                held[row["class"], place].append((window, row))
        guesses = {row["id"]: row for row in (self.prediction or {}).get("findings", ())}
        tested = {}
        for _, document, filed in self.trials:
            rows = {row["id"]: row for row in (filed or {}).get("findings", ())}
            for name in (document.get("experiment") or {}).get("findings", ()):
                if name in rows:
                    tested.setdefault((rows[name]["class"], rows[name].get("where")), []).append(
                        document["experiment"]["verdict"]
                    )
        causes = []
        for (kind, place), rows in held.items():
            top = max(rows, key=lambda pair: pair[1]["bound_ms"])[1]
            listed = next((row for window, row in rows if window is self.listed), None)
            causes.append(
                {
                    "class": kind,
                    "place": place,
                    "rows": rows,
                    "top": top,
                    "listed": listed,
                    "view": top["location"].get("symbol") is None and top["location"].get("host") is None,
                    "bound_ms": sum(row["bound_ms"] for _, row in rows),
                    "profiled_ms": sum(row["profiled_ms"] for _, row in rows),
                    "ranks": [
                        ranks
                        for window, row in rows
                        for ranks in window["findings"].get("hotspot_on_ranks", ())
                        if ranks["id"] == row["id"]
                    ],
                    "guess": guesses.get(listed["id"]) if listed else None,
                    "tested": tested.get((kind, top["location"].get("kernel") or place), []),
                }
            )
        return sorted(causes, key=lambda cause: -cause["bound_ms"])

    def established(self, cause):
        top, location = cause["top"], cause["top"]["location"]
        stall = location.get("stall")
        if "verdict" in top:
            verdicts = collections.Counter(row["verdict"] for _, row in cause["rows"])
            proof = top.get("verdict_evidence") or {}
            ranks, alone = proof.get("cross_rank"), proof.get("standalone")
            if top["verdict"] == "work":
                basis = (
                    f"the same time on {ranks['ranks']} ranks, call by call ({ranks['floor_share']:.0%})"
                    if ranks
                    else f"alone, by the clock, {alone['standalone_us']:.1f} us against "
                    f"{alone['in_situ_us']:.1f} us in the server"
                    if alone
                    else "its step fits the unprofiled one and its cost held in another window"
                )
            elif top["verdict"] == "wait":
                basis = (
                    f"the fastest of {ranks['ranks']} ranks takes {ranks['floor_share']:.0%} of it: the rest "
                    "waits for the others"
                    if ranks
                    else "its time exceeds what the unprofiled step leaves"
                )
            else:
                basis = "no rank, unprofiled step or standalone run says its time is its own"
            settled = set(verdicts) <= {"work", "wait"}
            text = " ".join(
                self.chip(verdict, f"{verdict} in {count}" if len(verdicts) > 1 else verdict)
                for verdict, count in verdicts.most_common()
            )
        elif stall:
            written = sum(
                ((row["location"].get("compiled") or {}).get("files") or 0) for _, row in cause["rows"]
            )
            seen = next(
                (
                    row["location"]["stall"]["unprofiled"]
                    for _, row in cause["rows"]
                    if (row["location"].get("stall") or {}).get("unprofiled")
                ),
                None,
            )
            settled = bool(written or seen)
            text = self.chip("info", "a compilation") if written else self.chip("warn", "a stall")
            basis = (
                f"{written} file(s) of machine code written inside it"
                if written
                else "nothing reads what it was"
            ) + (
                f"; the unprofiled server stalls there too ({seen['stretches']} in {seen['capture_s']:.0f} s)"
                if seen
                else ""
            )
        else:
            settled = any(row.get("share_unprofiled") is not None for _, row in cause["rows"])
            text = self.chip("ok", "anchored") if settled else self.chip("not established", "as traced")
            basis = (
                "held against what its unprofiled step leaves"
                if settled
                else "no unprofiled step speaks for this time"
            )
        for verdict in cause["tested"]:
            text += " " + self.chip(VERDICT.get(verdict, ("info",))[0], f"tested: {verdict}")
        return settled, f'{text}<br><span class="sub">{escape(basis)}</span>'

    def standing(self, causes, longest):
        diagnosed = [window for window in self.windows if window["findings"]]
        body = []
        for cause in causes:
            rows, listed = cause["rows"], cause["listed"]
            steps = [
                row["share_loop"] if row.get("share_loop") is not None else row.get("share_unprofiled")
                for _, row in rows
            ]
            steps = [share for share in steps if share is not None]
            share = (
                self.span(steps, "{:.1%}") + " of the unprofiled step"
                if steps
                else self.span([row["share_wall"] for _, row in rows], "{:.1%}") + " of the profiled window*"
            )
            labels = [window["label"] for window, _ in rows]
            on_ranks = cause["ranks"]
            body.append(
                [
                    f"<b>{escape(listed['id'] if listed else cause['class'])}</b><br>{escape(self.subject(cause['top']))}",
                    self.established(cause)[1],
                    self.track(
                        [
                            ("s1", cause["bound_ms"], "bound"),
                            (
                                "rest",
                                max(cause["profiled_ms"] - cause["bound_ms"], 0.0),
                                "in the trace beyond the bound",
                            ),
                        ],
                        longest,
                    ),
                    self.number(cause["bound_ms"], 0, " ms")
                    + (
                        f'<br><span class="sub">{self.span([row["bound_ms"] for _, row in rows])} a window</span>'
                        if len(rows) > 1
                        else ""
                    ),
                    self.number(cause["profiled_ms"], 0, " ms"),
                    share,
                    f"{len(rows)} of {len(diagnosed)}"
                    + (
                        f'<br><span class="sub">{escape(" ".join(labels))}</span>'
                        if len(rows) < len(diagnosed)
                        else ""
                    ),
                    (
                        self.span([ranks["ranks"] for ranks in on_ranks])
                        + f" of {on_ranks[0]['of']}"
                        + '<br><span class="sub">'
                        + self.span([bound for ranks in on_ranks for bound in ranks["bound_ms"]])
                        + " ms a rank</span>"
                    )
                    if on_ranks and on_ranks[0]["of"] > 1
                    else "–",
                    self.change(cause["guess"], self.prediction, limit=2),
                ]
            )
        return self.table(
            [
                "cause",
                "what stands behind it",
                "bound (dark) of what the traces show",
                "bound",
                "in the traces",
                "share",
                "in windows",
                "on ranks",
                "bound in AgentX's metrics [interval]",
            ],
            body,
            numeric=(3, 4),
        )

    def stalls(self):
        run, body = self.one("run"), []
        for cause in self.causes:
            if not cause["top"]["location"].get("stall"):
                continue
            places = [row["location"] for _, row in cause["rows"] if row["location"].get("stall")]
            written = collections.Counter()
            for place in places:
                written.update((place.get("compiled") or {}).get("names") or {})
            roots = sorted(
                {root for place in places for root in (place.get("compiled") or {}).get("roots") or ()}
            )
            seen = next(
                (place["stall"]["unprofiled"] for place in places if place["stall"].get("unprofiled")), None
            )
            ranks = [place["stall"]["ranks"] for place in places if place["stall"].get("ranks")]
            body.append(
                [
                    f'<span class="mono">{escape(str(cause["place"]))}</span>',
                    (
                        self.chip("info", "a compilation")
                        + f" {sum(written.values())} file(s) of machine code written "
                        f"inside it under {escape(', '.join(roots))}: "
                        + escape(", ".join(f"{name} x{count}" for name, count in written.most_common(4)))
                        if written
                        else self.chip("warn", "a stall")
                        + " no machine code is listed as written inside it: "
                        "nothing reads what the call did"
                    ),
                    escape(" ".join(window["label"] for window, _ in cause["rows"])),
                    (self.span([count for count, _ in ranks]) + f" of {ranks[0][1]} at the same moment")
                    if ranks
                    else "–",
                    f"{sum(place['stall']['stretches'] for place in places)}, the longest "
                    f"{max(place['stall']['longest_ms'] for place in places):,.0f} ms where a step of the loop takes "
                    f"{self.span([place['stall']['longer_than_ms'] for place in places], '{:,.1f}')} ms",
                    self.number(cause["profiled_ms"], 0, " ms"),
                    (
                        f"stalls there too: {seen['stretches']} stretch(es), {seen['ms']:,.0f} ms, the longest "
                        f"{seen['longest_ms']:,.0f} ms, in {seen['capture_s']:.0f} s of host activity alone"
                    )
                    if seen
                    else "no capture of host activity alone was given: not known",
                ]
            )
        out = []
        if body:
            out.append(
                self.table(
                    [
                        "the call that stalls",
                        "what it is",
                        "in windows",
                        "on ranks",
                        "stretches of GPU idle without a break",
                        "in the traces",
                        "the unprofiled server",
                    ],
                    body,
                    numeric=(5,),
                )
            )
        compiled = (run or {}).get("compilations")
        paid = next((row for row in (self.prediction or {}).get("findings", ()) if row.get("paid")), None)
        if compiled:
            met = compiled["requests"]
            out.append(
                f"<p><b>Over the run</b>, read off the files the server wrote: {compiled['files']} file(s) of "
                f"machine code in {compiled['bursts']} burst(s), {compiled['seconds']:,.1f} s of the measured phase "
                f"({compiled['share_of_phase']:.1%}), per quarter of it {escape(str(compiled['quarters']))}; "
                f"{met['met']} of {met['of']} requests met one: {met['first_token_ms'] / 1e3:,.1f} s of their time "
                f"to first token ({met['share_of_ttft']:.1%} of all of it) and {met['generation_ms'] / 1e3:,.1f} s "
                "of their generation"
                + ("" if body else "; no profiled window caught one")
                + ".</p>"
                + (
                    f'<div class="wide"><table><tbody><tr><td class="k"><b>{escape(paid["id"])}</b><br>nothing '
                    f"compiled in the measured phase: the bound of this run</td><td>"
                    f"{self.change(paid, self.prediction, limit=3)}</td></tr></tbody></table></div>"
                    if paid
                    else ""
                )
            )
        elif run:
            self.absent.append(
                (
                    "the kernels compiled during the run, and what its requests paid for them",
                    "describe_server.py --url URL --output manifest.json after the last window and when the run has "
                    "ended, then read_run.py RESULT_DIR --manifest manifest.json ... --output run.json",
                )
            )
        if not out:
            return ""
        return (
            '<h3 id="stalls">Stalls and compilations: the GPU idle without a break under one call, for longer '
            "than a step</h3>"
            + "".join(out)
            + '<p class="note">A window holds the stalls it happened to catch, so a stall has no share of a step '
            "and its bound is what the trace shows; what compilations cost is read off the run.</p>"
        )

    def unnamed(self):
        blanks = [((self.one("hotspot") or {}).get("unnamed"), None)]
        if not blanks[0][0]:
            blanks = [
                (window["findings"].get("unnamed"), window["label"])
                for window in self.windows
                if window["findings"]
            ]
        rows = []
        for blank, label in blanks:
            for row in (
                [*blank["parts"], *([blank["unanchored"]] if "unanchored" in blank else [])] if blank else ()
            ):
                share = row.get("share", row.get("share_wall"))
                if share != 0 or len(blanks) == 1:
                    rows.append(
                        (
                            row["what"],
                            share,
                            row.get("amount_share"),
                            row.get("of") or f"the wall time of window {label}",
                            row["closes"],
                        )
                    )
        return rows

    def scored(self, trial):
        metric, bound, hoped = trial["metric"], trial["bound"], trial.get("expected")
        state = VERDICT.get(trial["verdict"], ("info",))[0]
        return (
            f"<b>{escape(metric)}</b> predicted "
            + (
                f"x{hoped[1]:.3f} [{hoped[0]:.3f}, {hoped[2]:.3f}] from a measured speedup of the part, within a "
                f"bound of x{bound[1]:.3f}"
                if hoped
                else f"within a bound of x{bound[1]:.3f} [{bound[0]:.3f}, {bound[2]:.3f}], bound only"
            )
            + f"; measured x{trial['measured']:.3f}"
            + (f" (x{trial['matched']:.3f} at equal work)" if trial.get("matched") is not None else "")
            + (f", {trial['realized']:.0%} of the bound's gain" if trial.get("realized") is not None else "")
            + f": {self.chip(state, trial['verdict'])}"
        )

    def code(self):
        hot = self.one("hotspot") or {}
        rows = hot.get("hotspots")
        if rows is None:
            return ""
        stacks = hot.get("stacks") or {}
        out = [
            '<p class="sub">What the analysis hands on (<code>hotspot.json</code>, <code>hotspots</code>): one '
            "row per hotspot over every window, ranked within what its share is a share of. A function is engine "
            "code, named by a window taken with Python stacks; a kernel is a row of its own only where no "
            "function is known for it.</p>"
        ]
        if stacks.get("note"):
            out.append(f'<p class="note">{escape(stacks["note"])}.</p>')
            self.absent.append(
                (
                    "the engine code behind the kernels of " + ", ".join(stacks.get("strata_without", ())),
                    f"{stacks.get('command')}, then analyze_capture.py again",
                )
            )

        def place(row):
            where = row["where"]
            if row["kind"] == "code":
                above = " &gt; ".join(escape(frame["function"]) for frame in where["frames"][-3:])
                return f"<code>{escape(where['file'])}:{where['line']}</code>" + (
                    f'<br><span class="sub">under {above}</span>' if above else ""
                )
            return f"<code>{escape(self.kernel(where.get('symbol') or where.get('host') or ''))}</code>"

        def share(row):
            part = row["share_of_step"]
            return (
                f"{part['median']:.1%}"
                + (f" ({part['min']:.1%} to {part['max']:.1%})" if part["max"] > part["min"] else "")
                + f'<br><span class="sub">of the {escape(part["of"])}</span>'
            )

        out.append(
            self.table(
                [
                    "#",
                    "hotspot",
                    "kind",
                    "where",
                    "stratum",
                    "feeds",
                    "share of a step",
                    "ms per step",
                    "status",
                    "verdict",
                    "windows",
                ],
                [
                    [
                        row.get("rank", ""),
                        escape(row["title"][:90]),
                        escape(row["kind"]),
                        place(row),
                        escape(str(row["stratum"] or "–")),
                        escape(", ".join(row["feeds"]) or "–"),
                        share(row),
                        self.number((row["ms_per_step"] or {}).get("median"), 2),
                        self.chip(
                            {"confirmed": "ok", "overturned": "fail"}.get(row["status"], "info"),
                            row["status"],
                        ),
                        escape(row["verdict"] or "–"),
                        escape(", ".join(row["windows"])),
                    ]
                    for row in rows[:40]
                ],
                numeric=(0, 7),
            )
        )
        if len(rows) > 40:
            out.append(f'<p class="note">{len(rows) - 40} smaller hotspots are in hotspot.json.</p>')
        for row in [row for row in rows if row["kind"] == "code"][:12]:
            chain = " &gt; ".join(escape(frame["function"]) for frame in row["where"]["frames"])
            out.append(
                f"<h3>{escape(row['title'])}, {escape(str(row['stratum']))}</h3>"
                f'<p class="sub">{escape(row["where"]["file"])}:{row["where"]["line"]}'
                + (f", called as {chain} &gt; {escape(row['where']['function'])}" if chain else "")
                + "</p>"
                + self.table(
                    ["kernel it launches", "calls", "device ms"],
                    [
                        [
                            escape(self.kernel(kernel["symbol"], kernel.get("kernel"))),
                            kernel["calls"],
                            self.number(kernel["gpu_ms"], 2),
                        ]
                        for kernel in row["kernels"]
                    ],
                    numeric=(1, 2),
                )
                + self.table(
                    ["op it runs", "input shapes", "input types", "calls", "device ms"],
                    [
                        [
                            escape(str(op["op"])),
                            escape(json.dumps(op.get("input_dims"))),
                            escape(json.dumps(op.get("input_types"))),
                            op.get("calls", ""),
                            self.number(op.get("gpu_ms"), 2),
                        ]
                        for op in row["ops"]
                    ],
                    numeric=(3, 4),
                )
                + "".join(f'<p class="note">{escape(gap)}</p>' for gap in row["gaps"])
            )
        return "".join(out)

    def headline(self):
        out, prediction, run = [], self.prediction, self.one("run")
        metrics = (prediction or {}).get("baseline", {}).get("metrics")
        if metrics is None and run:
            measured = run["agentx_metrics"]
            metrics, stack = {}, [("", measured.get("outside_profiling") or measured["computed"])]
            while stack:
                prefix, node = stack.pop()
                if isinstance(node, dict):
                    stack += [
                        (f"{prefix}.{key}" if prefix else key, value) for key, value in reversed(node.items())
                    ]
                elif isinstance(node, (int, float)):
                    metrics[prefix] = node
        if metrics:
            seen, tiles = set(), []
            for name, value in metrics.items():
                shown = re.search(r"(\.mean|per_second|_tps)$", name) and not name.startswith("tokens.")
                if not shown or round(value, 6) in seen:
                    continue
                seen.add(round(value, 6))
                tiles.append(
                    f'<div class="tile"><b>{self.metric(name, value)}</b><span>{escape(name)}</span></div>'
                )
            source = prediction["baseline"]["source"] if prediction else "agentx_metrics of run.json"
            out.append(
                f'<h3>The run in AgentX\'s metrics</h3><div class="tiles">{"".join(tiles[:8])}</div>'
                f'<p class="note">Baseline: {escape(source)}; {len(metrics)} metrics in all, as InferenceX '
                f"computes them.</p>"
            )
        else:
            self.absent.append(
                (
                    "the run in AgentX's metrics",
                    "read_run.py RESULT_DIR --window DIR/window.json ... --output run.json",
                )
            )
        ranked = [cause for cause in self.causes if not cause["view"]]
        views = [cause for cause in self.causes if cause["view"]]
        diagnosed = [window for window in self.windows if window["findings"]]
        glance, stalls = [], self.stalls()
        if ranked:
            first, loose = ranked[0], [cause for cause in ranked if not self.established(cause)[0]]
            glance.append(
                f"<b>Hotspots</b>: {len(ranked)} cause(s) of lost time over {len(diagnosed)} profiled window(s); the "
                f"largest is {escape(first['class'])} {escape(self.subject(first['top']))}, "
                f"{first['bound_ms']:,.0f} ms in {len(first['rows'])} of {len(diagnosed)} window(s). "
                + (
                    f"{len(ranked) - len(loose)} rest on a measurement; {len(loose)} are only as the traces show "
                    f"them, the largest {escape(loose[0]['class'])} {escape(self.subject(loose[0]['top']))} "
                    f"({loose[0]['bound_ms']:,.0f} ms)."
                    if loose
                    else "Every one rests on a measurement."
                )
            )
        if stalls:
            held = [cause for cause in ranked if cause["top"]["location"].get("stall")]
            compiled = (run or {}).get("compilations")
            glance.append(
                '<b><a href="#stalls">Stalls and compilations</a></b>: '
                + (
                    f"{len(held)} call(s) stall in the profiled windows, "
                    f"{sum(1 for cause in held if cause['top']['location'].get('compiled'))} of them a compilation"
                    if held
                    else "no profiled window caught a stall"
                )
                + (
                    f"; over the run {compiled['files']} file(s) of machine code were compiled and "
                    f"{compiled['requests']['met']} of {compiled['requests']['of']} requests met one "
                    f"({compiled['requests']['share_of_ttft']:.1%} of all time to first token)"
                    if compiled
                    else ""
                )
                + "."
            )
        blank = [row for row in self.unnamed() if row[1] is not None]
        if blank:
            what, share, _, of, _ = max(blank, key=lambda row: row[1])
            glance.append(
                f'<b><a href="#unnamed">What still has no name</a></b>: at most {share:.1%} of '
                f"{escape(of)}: {escape(what)}."
                if share
                else '<b><a href="#unnamed">What still has no name</a></b>: nothing the windows hold.'
            )
        for path, document, _ in self.trials:
            if document.get("experiment"):
                glance.append(
                    f'<b><a href="#experiments">Experiment</a></b> {escape(path.stem)}: '
                    + self.scored(document["experiment"])
                    + "."
                )
        if glance:
            out.append(
                '<h3>At a glance</h3><ul class="glance">'
                + "".join(f"<li>{line}</li>" for line in glance)
                + "</ul>"
            )
        if self.causes:
            longest = max(cause["bound_ms"] for cause in self.causes) or 1.0
            out.append(
                f"<h3>Hotspots ranked by recoverable time across {len(diagnosed)} profiled window(s)</h3>"
                + self.standing(ranked[:12], longest)
            )
            if len(ranked) > 12:
                out.append(
                    f"<details><summary>{len(ranked) - 12} more cause(s), each under "
                    f"{ranked[11]['bound_ms']:,.0f} ms</summary>{self.standing(ranked[12:], longest)}</details>"
                )
            out.append(
                '<p class="note">A cause seen in several windows or on several ranks is one row: its bound '
                "is summed over the windows it is in, with its range from window to window and from rank to "
                "rank. A bound is the cause removed entirely, on the unprofiled server: a limit, not a "
                "forecast. * no unprofiled step is known for it, so the share is of the profiled window."
                + (
                    f" An id is that of window {escape(self.listed['label'])}, whose findings the prediction "
                    "lists; a cause that window does not hold has no predicted gain."
                    if self.listed
                    else ""
                )
                + "</p>"
            )
        else:
            self.absent.append(
                (
                    "findings",
                    "diagnose.py --reduction reduction.json --checks checks.json --manifest manifest.json "
                    "--window PROFILED/window.json --output findings.json",
                )
            )
        out.append(stalls)
        if views:
            out.append(
                '<div class="apart"><h3>Another view of the same time: shown apart, never added to the '
                f"rows above</h3>{self.standing(views, max(cause['bound_ms'] for cause in self.causes))}</div>"
            )
        if self.windows:
            classes, body = {}, []
            for window in self.windows:
                trace, found = window["trace"], window["findings"]
                if trace.get("gpu_busy_ms") is None:
                    body.append(
                        [escape(window["label"]), "host activity alone: no device time", "", "", "", ""]
                    )
                    continue
                own = next(
                    (row for row in (found or {}).get("ranks", ()) if row["trace"] == trace["trace"]), None
                )
                parts = (
                    [("s1", own["work_ms"], "kernel work"), ("s2", own["wait_ms"], "kernel wait")]
                    if own
                    else [("s1", trace["gpu_busy_ms"], "GPU busy (not diagnosed)")]
                )
                idle = trace["gpu_idle_ms"]
                for row in (found or {}).get("findings", ()):
                    if "verdict" not in row and (row["location"].get("host") is not None):
                        colour = classes.setdefault(
                            row["class"], SERIES[2 + len(classes)] if len(classes) < 5 else "other"
                        )
                        parts.append((colour, min(row["profiled_ms"], idle), f"GPU idle: {row['class']}"))
                        idle -= min(row["profiled_ms"], idle)
                parts.append(("rest", idle, "GPU idle, other"))
                state = (found or {}).get("distortion", {})
                verdicts = collections.Counter(row["verdict"] for row in window["checks"] or ())
                body.append(
                    [
                        f"<b>{escape(window['label'])}</b> {escape(self.rank(trace['trace'], 0))}",
                        self.track(parts, trace["wall_ms"]),
                        self.number(trace["wall_ms"], 0, " ms"),
                        f"{trace['busy_share']:.1%}",
                        f"x{state['stretch']:.2f}"
                        if state.get("stretch")
                        else escape(state.get("state", "not diagnosed")),
                        " ".join(
                            self.chip(verdict, f"{count} {verdict}")
                            for verdict, count in sorted(
                                verdicts.items(), key=lambda item: SEVERITY.get(item[0], 2.5)
                            )
                        )
                        or "no checks",
                    ]
                )
            out.append(
                "<h3>Where each profiled window's wall time goes</h3>"
                + self.legend(
                    [
                        ("s1", "kernel work"),
                        ("s2", "kernel wait (for another rank)"),
                        *((colour, f"GPU idle: {name}") for name, colour in classes.items()),
                        ("rest", "GPU idle, other"),
                    ]
                )
                + self.table(
                    ["window", "wall", "ms", "GPU busy", "profiler stretch of the step", "checks"],
                    body,
                    numeric=(2, 3, 4),
                )
            )
        else:
            self.absent.append(
                (
                    "a profiled window",
                    "observe_window.py --profile ..., then reduce_trace.py TRACE... --output reduction.json",
                )
            )
        return "".join(out)

    @staticmethod
    def metric(name, value):
        if "intvty" in name or "per_second" in name or name.endswith("_tps"):
            return f"{value:,.1f} tok/s" if value < 1000 else f"{value:,.0f} tok/s"
        if name.startswith("qps"):
            return f"{value:.3f} req/s"
        if name.startswith("latency"):
            return f"{value * 1e3:,.1f} ms" if value < 1 else f"{value:,.2f} s"
        return f"{value:,.2f}"

    def change(self, row, prediction, limit=None):
        if not row or not prediction:
            return "–"
        if not row.get("bound"):
            basis = (row.get("basis") or ["no anchored step"])[0][:140]
            return f'<span class="sub">no prediction: {escape(basis)}</span>'
        base, cells = prediction["baseline"]["metrics"], []
        names, scale = self.moving(prediction)
        names = [
            name
            for name in names
            if row["bound"].get(name)
            and None not in row["bound"][name]
            and any(abs(value / base[name] - 1) >= 0.0005 for value in row["bound"][name])
        ]
        if not names:
            return '<span class="sub">no metric of the run moves by 0.05% or more</span>'
        if limit:
            names = sorted(
                names, key=lambda name: -round(abs(math.log(row["bound"][name][1] / base[name])), 2)
            )[:limit]
        for name in names:
            bound = row["bound"][name]
            near, middle, far = (value / base[name] - 1 for value in bound)
            short = name.replace("latency.", "").replace(".tokens_per_second", "")
            cells.append(
                f'<div data-tip="{escape(name)}: {self.metric(name, base[name])} to {self.metric(name, bound[1])} '
                f'at the bound, {self.metric(name, bound[0])} to {self.metric(name, bound[2])} over its interval" '
                f'tabindex="0">{escape(short)} <b>{middle:+.1%}</b> '
                f'<span class="sub">[{near:+.1%}, {far:+.1%}]</span><div class="iv">'
                f'<i style="width:{min(100 * abs(far) / scale, 100):.1f}%"></i>'
                f'<b style="width:{min(100 * abs(middle) / scale, 100):.1f}%"></b></div></div>'
            )
        return "".join(cells)

    def moving(self, prediction):
        base, rows, kept, seen = prediction["baseline"]["metrics"], prediction["findings"], {}, set()
        for name in base:
            if re.search(r"\.p\d+$", name) or not base[name]:
                continue
            ratios = [
                row["bound"][name][1] / base[name]
                for row in rows
                if row.get("bound") and row["bound"].get(name) and (row["bound"][name][1] or 0) > 0
            ]
            moves = tuple(round(abs(math.log(ratio)), 3) for ratio in ratios)
            if moves and moves not in seen:
                seen.add(moves)
                kept[name] = max(moves, default=0.0)
        scale = (
            max(
                (
                    abs(value / base[name] - 1)
                    for row in [*rows, prediction.get("together") or {}]
                    if row.get("bound")
                    for name in kept
                    for value in row["bound"].get(name) or ()
                    if value is not None
                ),
                default=1.0,
            )
            or 1.0
        )
        return sorted(kept, key=lambda name: -kept[name]), scale

    def kernels(self):
        sheet = self.sheet
        if not sheet["kernels"]:
            self.absent.append(
                (
                    "the kernel sheet",
                    "kernel_sheet.py --reduction reduction.json --findings findings.json [--located located.json] "
                    "[--standalone standalone.json] --manifest manifest.json --output kernels.json",
                )
            )
            return ""
        rows = sheet["kernels"] + [sheet["outside"]] * bool(sheet["outside"])
        peak = max(row["gpu_ms"] for row in sheet["kernels"])
        anchored = any(window["anchored"] for window in sheet["windows"])
        body = []
        for row in rows:
            case, per = (row["cases"] or [{}])[0], row["us_per_call"]
            step = row.get("share_of_step")
            name = (
                f'<b>{row["rank"]}.</b> <span class="mono" data-tip="{escape(row["symbol"][:900])}" '
                f'tabindex="0">{escape(row["kernel"])}</span>'
                f'<br><span class="sub">{escape(row["family"])}</span>'
            )
            of_step = (f"{step[1]:.1%}" if step else "–*") + (
                f'<br><span class="sub">run {row["share_of_run"]:.1%}</span>'
                if row.get("share_of_run") is not None
                else ""
            )
            per_call = (
                self.number(per["in_server"], 2)
                + (f' <span data-tip="{READS_LONG}" tabindex="0">⚑</span>' if row["reads_long"] else "")
                + (
                    f'<br><span class="sub">alone {per["alone_by_clock"]:.2f}</span>'
                    if per.get("alone_by_clock")
                    else ""
                )
            )
            shapes = "no shapes" if case.get("shapes") is None else json.dumps(case["shapes"])[:90]
            called = (
                f'<span class="mono">{escape(case.get("op") or "")}</span> <span class="sub mono">'
                f"{escape(shapes)}</span>"
                if case
                else '<span class="sub">no op recorded</span>'
            ) + (
                f'<br><span class="sub">in {escape(row.get("library") or Path(row["source"]).name)}</span>'
                if row.get("library") or row.get("source")
                else ""
            )
            body.append(
                [
                    name,
                    self.track([("s1", row["work_ms"], "work"), ("s2", row["wait_ms"], "wait")], peak),
                    f"{row['share']:.1%}",
                    f"{row['cumulative_share']:.1%}",
                    of_step,
                    per_call,
                    self.number(row["calls"], 0),
                    self.chip(row["verdict"]) if row["verdict"] else "–",
                    called,
                ]
            )
        short = sheet.get("short_calls")
        out = [
            f'<p class="sub">{len(sheet["kernels"])} kernels over {len(sheet["windows"])} profiled window(s); '
            "ranked by work: device time less what a kernel spent waiting for another rank. The share is of "
            "every kernel's work, the ones outside the table included.</p>",
            self.legend([("s1", "work"), ("s2", "wait (not the kernel's own cost)")]),
            self.table(
                [
                    "kernel, family",
                    "device time: work | wait",
                    "share of work",
                    "cumulative",
                    "of the unprofiled step",
                    "us per call",
                    "calls",
                    "verdict",
                    "op and shapes of its largest case; where it was located",
                ],
                body,
                numeric=(2, 3, 4, 5, 6),
            ),
            '<p class="note">⚑ under 10 us per call: reads long under the profiler. '
            + (
                ""
                if anchored
                else "* no window of this sheet is anchored on an unprofiled step: every share "
                "is of the profiled windows. "
            )
            + "–* a kernel in strata no server histogram times: its share is of the profiled window. "
            + (
                f"Calls under {short['under_us']:g} us are {short['calls_share'][0]:.0%} to "
                f"{short['calls_share'][1]:.0%} of all calls: the same device time seen by call length, never "
                "added to these rows."
                if short
                else ""
            )
            + "</p>",
        ]
        top = max((row["work_ms"] + row["wait_ms"] for row in sheet["families"]), default=1.0)
        out.append(
            "<h3>By family (read from names and ops: a grouping, not a measurement)</h3>"
            + self.table(
                ["family", "kernels", "device time: work | wait", "work ms", "share of work", "wait ms"],
                [
                    [
                        escape(row["family"]),
                        row["kernels"],
                        self.track([("s1", row["work_ms"], "work"), ("s2", row["wait_ms"], "wait")], top),
                        self.number(row["work_ms"]),
                        f"{row['share']:.1%}",
                        self.number(row["wait_ms"]),
                    ]
                    for row in sheet["families"]
                ],
                numeric=(1, 3, 4, 5),
            )
        )
        device = "; ".join(
            f"{facts['count']} x {facts['model']}, {facts['vram_gib']} GiB, top clock level "
            f"{facts['top_clock_mhz']} MHz, power cap {facts['power_cap_w']} W, {facts['link']}"
            for facts in sheet.get("device") or ()
        )
        sheets = []
        for row in sheet["kernels"]:
            per, alone = row["us_per_call"], row.get("standalone")
            facts = [
                f"<b>symbol</b> <code>{escape(row['symbol'][:1200])}</code>",
                f"<b>time per call</b> {per['in_server']:.2f} us in the server under the profiler"
                + (f", 95% interval {per['ci95']} in its largest stratum" if per.get("ci95") else "")
                + f", {per['over_windows'][0]:.2f} to {per['over_windows'][1]:.2f} over the windows"
                + (
                    f"; alone {per['alone_by_clock']:.2f} us by the clock (x{per['alone_over_in_server']:.2f}), "
                    f"{per['alone_under_profiler']:.2f} us under the profiler"
                    if alone
                    else ""
                ),
                f"<b>verdict</b> {escape(str(row['verdict']))} {escape(json.dumps(row['verdicts']))}; work "
                f"{row['work_ms']:,.1f} ms, wait {row['wait_ms']:,.1f} ms; "
                f"launched by {escape(str(row['launch']))}",
                f"<b>files</b> {escape(', '.join(row['files']) or 'not located')}",
            ]
            if alone:
                facts.append(
                    f"<b>standalone</b> {escape(str(alone.get('op')))} "
                    f"{escape(json.dumps(alone.get('shapes')))}, {alone['calls']} calls x "
                    f"{alone['repeats']} repeats, ran {escape(json.dumps(alone.get('ran')))}; "
                    f"{escape(str(alone.get('note') or ''))}"
                )
            if row["owed"]:
                facts.append("<b>owed before a roofline</b> " + escape("; ".join(row["owed"])))
            cases = (
                self.table(
                    ["op", "input shapes", "dtypes", "calls", "stratum", "the case is from"],
                    [
                        [
                            f'<span class="mono">{escape(str(case["op"]))}</span>',
                            *(
                                f'<span class="mono">{escape(json.dumps(case[field]))}</span>'
                                if case[field] is not None
                                else "not recorded"
                                for field in ("shapes", "dtypes")
                            ),
                            self.number(case["calls"], 0),
                            escape(self.stratum(case["stratum"])),
                            escape(case["from"]),
                        ]
                        for case in row["cases"][:12]
                    ],
                    numeric=(3,),
                )
                if row["cases"]
                else ""
            )
            strata = self.table(
                ["stratum", "calls", "ms", "us per call", "95% interval", "launch"],
                [
                    [
                        escape(self.stratum(part["stratum"])),
                        self.number(part["calls"], 0),
                        self.number(part["gpu_ms"]),
                        self.number(part["us_per_call"], 2),
                        escape(str(part["ci95"] or "–")),
                        escape(str(part["launch"] or "–")),
                    ]
                    for part in row["strata"][:8]
                ],
                numeric=(1, 2, 3),
            )
            sheets.append(
                f"<details><summary><b>{row['rank']}. {escape(row['kernel'])}</b> · "
                f"{escape(row['family'])} · {row['share']:.1%} of work"
                f" · {len(row['cases'])} case(s)</summary><p>{'<br>'.join(facts)}</p>"
                f"{cases}{strata}</details>"
            )
        out.append(
            "<h3>Case sheets, one per kernel: what a roofline analysis or a standalone reproducer takes</h3>"
            f'<p class="note">The same rows are in <code>kernels.json</code>, which needs nothing else to be '
            f"read. Device: {escape(device or 'no manifest given')}.</p>" + "".join(sheets)
        )
        return "".join(out)

    @staticmethod
    def stratum(name):
        return re.sub(r"_+", " ", str(name)).strip()

    def framework(self):
        out, idle, calls, copies, wall = (
            [],
            collections.Counter(),
            collections.Counter(),
            collections.Counter(),
            0.0,
        )
        kinds, waits = {}, 0.0
        for window in self.windows:
            trace = window["trace"]
            wall += trace["wall_ms"]
            waits += (window["findings"] or {}).get("wait_under_busy_ms") or 0.0
            for row in trace.get("host_during_gpu_idle", ()):
                idle[row["host"]] += row["ms"]
                kinds[row["host"]] = row["category"]
            for row in trace.get("runtime_calls", ()):
                calls[row["name"], "calls"] += row["calls"]
                calls[row["name"], "ms"] += row["host_ms"]
            for row in trace.get("transfers", ()):
                for field in ("calls", "bytes", "gpu_ms", "host_ms"):
                    copies[(row["kind"], row.get("op") or "–"), field] += row[field] or 0
        if idle:
            top = max(idle.values())
            by_kind = collections.Counter()
            for host, ms in idle.items():
                by_kind[kinds[host]] += ms
            out.append(
                "<h3>What the GPU idled under: host activity during GPU idle, over the profiled windows</h3>"
                + '<p class="sub">'
                + "; ".join(
                    f"{escape(kind)}: {ms:,.0f} ms ({ms / wall:.1%} of the wall)"
                    for kind, ms in by_kind.most_common()
                )
                + "</p>"
                + self.table(
                    ["host activity", "kind of event", "GPU idle under it", "ms", "share of the wall"],
                    [
                        [
                            f'<span class="mono">{escape(self.stratum(host))}</span>',
                            escape(kinds[host]),
                            self.track([("s3", ms, "GPU idle")], top),
                            self.number(ms),
                            f"{ms / wall:.1%}",
                        ]
                        for host, ms in idle.most_common(12)
                    ],
                    numeric=(3, 4),
                )
                + '<p class="note">Host work costs what it leaves the GPU idle. "(no host event)" is idle the '
                "trace names nothing for: other threads, other processes, or no step running.</p>"
            )
        names = sorted({name for name, _ in calls}, key=lambda name: -calls[name, "ms"])[:10]
        if names:
            top = max(calls[name, "ms"] for name in names) or 1.0
            out.append(
                "<h3>Runtime calls on the host: launches, synchronize, copies</h3>"
                + self.table(
                    ["call", "host time", "ms", "calls", "us per call"],
                    [
                        [
                            f'<span class="mono">{escape(name)}</span>',
                            self.track([("s4", calls[name, "ms"], "host time")], top),
                            self.number(calls[name, "ms"]),
                            self.number(calls[name, "calls"], 0),
                            self.number(calls[name, "ms"] * 1e3 / calls[name, "calls"], 1),
                        ]
                        for name in names
                    ],
                    numeric=(2, 3, 4),
                )
                + '<p class="note">Host time in a synchronize or a blocking copy is a wait for the GPU, not host work'
                + (f"; {waits:,.0f} ms of host waits lay under a busy GPU and bound nothing" if waits else "")
                + ".</p>"
            )
        pairs = sorted({key for key, _ in copies}, key=lambda key: -copies[key, "host_ms"])[:8]
        if pairs:
            out.append(
                "<h3>Copies between host and device, per direction</h3>"
                + self.table(
                    ["direction", "op", "calls", "bytes", "device ms", "host ms"],
                    [
                        [
                            escape(kind),
                            f'<span class="mono">{escape(op)}</span>',
                            self.number(copies[(kind, op), "calls"], 0),
                            self.number(copies[(kind, op), "bytes"], 0),
                            self.number(copies[(kind, op), "gpu_ms"]),
                            self.number(copies[(kind, op), "host_ms"]),
                        ]
                        for kind, op in pairs
                    ],
                    numeric=(2, 3, 4, 5),
                )
            )
        seen = next(
            (window for window in self.windows if window["window"] and window["window"].get("threads")), None
        )
        if seen:
            rows = seen["window"]["threads"][:12]
            out.append(
                f"<h3>The server's threads on a CPU, window {escape(seen['label'])}</h3>"
                + self.table(
                    ["thread", "process", "on a CPU", "% of a core", "waiting for a core %"],
                    [
                        [
                            escape(str(row["comm"])),
                            f"{row['pid']}/{row['tid']}",
                            self.track([("s5", row["cpu_pct"], "on a CPU")], 100.0),
                            self.number(row["cpu_pct"]),
                            self.number(row["wait_pct"]),
                        ]
                        for row in rows
                    ],
                    numeric=(3, 4),
                )
                + f'<p class="note">{escape(seen["trace"].get("unseen") or "")}</p>'
            )
        for path, text in self.docs["stacks"][:6]:
            tree, total = {}, 0
            for line in text.splitlines():
                stack, _, count = line.rpartition(" ")
                if not stack or not count.isdigit():
                    continue
                total += int(count)
                node = tree
                for frame in stack.split(";")[:60]:
                    node = node.setdefault(re.sub(r":\d+\)$", ")", frame.strip()), [0, {}])
                    node[0] += int(count)
                    node = node[1]
            if not total:
                continue
            leaves = collections.Counter()

            def draw(children, depth, total=total, leaves=leaves):
                parts, used = [], 0
                for frame, (count, below) in sorted(children.items(), key=lambda item: -item[1][0]):
                    if count / total < 0.004:
                        continue
                    used += count
                    own = count - sum(child[0] for child in below.values())
                    leaves[frame] += own
                    label = escape(frame) if count / total > 0.03 else ""
                    parts.append(
                        f'<div class="fr{" d" * (depth % 2)}" style="flex:{count}"><span tabindex="0" '
                        f'data-tip="{escape(frame)}\n{count / total:.1%} of samples ({count}), '
                        f'{own / total:.1%} in the frame itself">'
                        f'{label}</span><div class="kids">{draw(below, depth + 1)}'
                        + (f'<div style="flex:{own}"></div>' if own and below else "")
                        + "</div></div>"
                    )
                return "".join(parts)

            drawn = draw(tree, 0)
            out.append(
                f"<h3>Stack samples: {escape(path.name)} ({total:,} samples)</h3>"
                f'<div class="flame"><div class="kids">{drawn}</div></div>'
                '<p class="note">An icicle: the root is on top, width is the share of samples; a frame says where '
                "the thread was, not whether it worked or waited (a synchronize frame is a wait for the GPU).</p>"
                + "<details><summary>the frames with the most samples of their own</summary>"
                + self.table(
                    ["frame", "share of samples"],
                    [
                        [f'<span class="mono">{escape(frame)}</span>', f"{count / total:.1%}"]
                        for frame, count in leaves.most_common(15)
                    ],
                    numeric=(1,),
                )
                + "</details>"
            )
        if not self.docs["stacks"]:
            self.absent.append(
                (
                    "stack samples for a flame graph",
                    "py-spy record --pid PID --duration 10 --format raw -o stacks.folded (preflight.py prints the "
                    "sidecar form)",
                )
            )
        return "".join(out)

    def time(self):
        out, run = [], self.one("run")
        if run and run.get("slices"):
            slices, seconds = run["slices"], run["slice_seconds"]
            xs = [row["t_s"] + seconds / 2 for row in slices]
            bands = []
            for row in run.get("windows", ()):
                name = Path(row["window"]).parent.name
                if row["profiled"]:
                    bands += [
                        (row["from_s"], row["to_s"], "wash", name),
                        (row["to_s"], row.get("stalled_to_s") or row["to_s"], "stall", ""),
                    ]
                else:
                    bands.append((row["from_s"], row["to_s"], "grid", ""))
            compiled = run.get("compilations") or {}
            bands += [(burst["from_s"], burst["to_s"], "compile", "") for burst in compiled.get("events", ())]
            gauge = next((name for name in slices[0].get("server", {}) if re.search(r"running", name)), None)
            charts = [
                ("output tokens per second", "output_tps", False),
                ("time per output token, ms", "itl_ms", False),
                ("time to first token, median of the slice, ms (log scale)", "ttft_ms_p50", True),
                ("requests in flight at the client", "in_flight", False),
            ]
            tips = [
                f"{row['t_s']:.0f} to {row['t_s'] + seconds:.0f} s\n"
                + "\n".join(
                    f"{title}: {row[key]:,.2f}" for title, key, _ in charts if row.get(key) is not None
                )
                + (
                    f"\n{gauge}: {row['server'][gauge]:.2f}"
                    if gauge and row["server"].get(gauge) is not None
                    else ""
                )
                + (f"\ncompiling: {row['compiling_s']:.2f} s" if row.get("compiling_s") else "")
                for row in slices
            ]
            worst = run.get("worst_slices") or {}
            for title, key, log in charts:
                marks = [
                    (t + seconds / 2, value, "worst" if index == 0 else "")
                    for index, t in enumerate(worst.get(key, ()))
                    for value in [next((row[key] for row in slices if row["t_s"] == t), None)]
                    if value
                ]
                out.append(
                    self.lines(
                        title, xs, [(key, "s1", [row.get(key) for row in slices])], bands, marks, tips, log
                    )
                )
            if gauge:
                out.append(
                    self.lines(
                        f"{gauge}, mean of the slice (the server's own count)",
                        xs,
                        [(gauge, "s1", [row["server"].get(gauge) for row in slices])],
                        bands,
                        (),
                        tips,
                    )
                )
            placed = {Path(row["window"]).parent.name: row["from_s"] for row in run.get("windows", ())}
            seconds_at, least, most = [0.0], [None], [None]
            for where, document in sorted(
                self.docs["window"], key=lambda item: placed.get(item[0].parent.name, 0.0)
            ):
                busy = [
                    fields["busy_pct"]
                    for fields in (document.get("series") or {}).get("gpus", {}).values()
                    if "busy_pct" in fields
                ]
                if busy and where.parent.name in placed:
                    seconds_at += [placed[where.parent.name] + t for t in document["series"]["t_s"]] + [
                        seconds_at[-1]
                    ]
                    least += [min(values) for values in zip(*busy)] + [None]
                    most += [max(values) for values in zip(*busy)] + [None]
                    seconds_at[-1] = seconds_at[-2] + 0.5
            if len(seconds_at) > 2:
                out.append(
                    self.lines(
                        "each device's busy counter, %, in the seconds a window sampled: the least and the most busy "
                        "device",
                        [xs[0], *seconds_at[1:], xs[-1]],
                        [
                            ("least busy", "s2", [None, *least[1:], None]),
                            ("most busy", "s1", [None, *most[1:], None]),
                        ],
                        bands,
                    )
                )
            flight = run["concurrency"]
            out.insert(
                0,
                f"<h3>The whole run, in slices of {seconds:g} s</h3>"
                f'<p class="sub">{run["requests"]["count"]} requests over '
                f"{run['measured_phase']['seconds']:,.0f} s of the measured phase; "
                f"concurrency configured {flight.get('configured')}, effective {flight.get('effective')}"
                + (
                    f", lanes busy {flight['lane_busy_share']:.0%} of the time"
                    if flight.get("lane_busy_share") is not None
                    else ""
                )
                + (
                    f"; {compiled['files']} file(s) of machine code compiled in {compiled['bursts']} burst(s), "
                    f"the last at {compiled['last_s']:,.0f} s"
                    if compiled.get("files")
                    else ""
                )
                + ".</p>"
                + f'<div class="legend"><span>{BAND}profiled window</span>'
                '<span><i style="background:var(--stall)"></i>the server stopped to export the trace</span>'
                '<span><i class="rest"></i>unprofiled window</span>'
                + (
                    '<span><i style="background:var(--compile)"></i>machine code being compiled</span>'
                    if compiled.get("events")
                    else ""
                )
                + "<span>○ the three worst slices of the chart</span></div>",
            )
            rows = []
            for key, starts in worst.items():
                middle = statistics.median(row[key] for row in slices if row.get(key) is not None)
                for start in starts:
                    row = next(row for row in slices if row["t_s"] == start)
                    inside = [
                        Path(window["window"]).parent.name
                        + (" (export stall)" if start >= window["to_s"] else "")
                        for window in run.get("windows", ())
                        if window["profiled"]
                        and window["from_s"] - seconds
                        < start
                        < (window.get("stalled_to_s") or window["to_s"])
                    ]
                    if row.get("compiling_s"):
                        inside.append(f"a compilation, {row['compiling_s']:.1f} s")
                    rows.append(
                        [
                            escape(key),
                            f"{start:.0f} to {start + seconds:.0f} s",
                            self.number(row[key], 2),
                            self.number(middle, 2),
                            self.number(row["in_flight"], 2),
                            self.number(row["output_tps"], 1),
                            escape(", ".join(inside)) or "no profiler: the workload's own",
                        ]
                    )
            out.append(
                "<h3>The worst periods</h3>"
                + self.table(
                    [
                        "measure",
                        "period",
                        "value",
                        "median slice",
                        "in flight",
                        "output tokens per second",
                        "what ran then",
                    ],
                    rows,
                    numeric=(2, 3, 4, 5),
                )
                + '<p class="note">A slice inside a profiled window or its export stall reports the profiler, not '
                "the workload; a slice with a compilation holds requests that waited for a kernel's first use.</p>"
            )
        else:
            self.absent.append(
                (
                    "the run's time slices",
                    "read_run.py RESULT_DIR --window DIR/window.json ... --output run.json",
                )
            )
        for index, window in enumerate(self.windows):
            trace, blocks = window["trace"], window["trace"].get("blocks") or []
            parts = []
            if blocks and trace.get("gpu_busy_ms") is not None:
                length = trace["wall_ms"] / len(blocks)
                width, height, left, top, bottom = 1000, 150, 58, 8, 22
                slot, plot = (width - left - 20) / len(blocks), height - top - bottom
                svg = [
                    f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="GPU busy per time block">'
                ]
                for share in (0, 0.5, 1.0):
                    y = top + (1 - share) * plot
                    svg.append(
                        f'<line class="grid" x1="{left}" x2="{width - 20}" y1="{y:.1f}" y2="{y:.1f}"/>'
                        f'<text x="{left - 6}" y="{y + 3.5:.1f}" text-anchor="end">{share:.0%}</text>'
                    )
                order = list(self.colour)
                for at, block in enumerate(blocks):
                    y = height - bottom
                    for phase, ms in sorted(
                        block["gpu_ms"].items(),
                        key=lambda item: order.index(item[0]) if item[0] in self.colour else 99,
                    ):
                        tall = ms / length * plot
                        if tall >= 1.5:
                            y -= tall
                            svg.append(
                                f'<rect x="{left + at * slot + 2:.1f}" y="{y + 1:.1f}" '
                                f'width="{min(slot - 4, 24):.1f}" height="{tall - 1:.1f}" rx="2" '
                                f'fill="var(--{self.colour.get(phase, "other")})"/>'
                            )
                    tip = (
                        f"{block['t_ms'] / 1e3:.1f} to {(block['t_ms'] + length) / 1e3:.1f} s: GPU busy "
                        f"{sum(block['gpu_ms'].values()) / length:.0%}\n"
                        + "\n".join(
                            f"{self.stratum(phase)}: {ms:.0f} ms, {block['steps'].get(phase, 0)} steps"
                            for phase, ms in sorted(block["gpu_ms"].items(), key=lambda item: -item[1])
                        )
                    )
                    svg.append(
                        f'<rect class="hit" x="{left + at * slot:.1f}" y="{top}" width="{slot:.1f}" '
                        f'height="{plot}" tabindex="0" data-tip="{escape(tip)}"/>'
                    )
                    if at % 4 == 0:
                        svg.append(
                            f'<text x="{left + at * slot:.1f}" y="{height - 6}">'
                            f"{block['t_ms'] / 1e3:.1f} s</text>"
                        )
                svg.append(
                    f'<line class="axis" x1="{left}" x2="{width - 20}" y1="{height - bottom}" '
                    f'y2="{height - bottom}"/></svg>'
                )
                used = [phase for phase in self.colour if any(phase in block["gpu_ms"] for block in blocks)]
                worst = min(range(len(blocks)), key=lambda at: sum(blocks[at]["gpu_ms"].values()))
                parts.append(
                    f"<h3>Share of each {length:,.0f} ms block the GPU was busy, by stratum "
                    f"({escape(self.rank(trace['trace'], 0))})</h3>"
                    + self.legend([(self.colour[phase], self.stratum(phase)) for phase in used])
                    + "".join(svg)
                    + f'<p class="note">Least busy block: {blocks[worst]["t_ms"] / 1e3:.1f} s, '
                    f"{sum(blocks[worst]['gpu_ms'].values()) / length:.0%} busy.</p>"
                    + "<details><summary>the blocks as a table</summary>"
                    + self.table(
                        [
                            "from, s",
                            "GPU busy",
                            *(escape(self.stratum(phase)) + ", ms" for phase in used),
                            "steps",
                        ],
                        [
                            [
                                f"{block['t_ms'] / 1e3:.2f}",
                                f"{sum(block['gpu_ms'].values()) / length:.0%}",
                                *(self.number(block["gpu_ms"].get(phase), 0) for phase in used),
                                sum(block["steps"].values()),
                            ]
                            for block in blocks
                        ],
                        numeric=tuple(range(len(used) + 3)),
                    )
                    + "</details>"
                )
            series = (window["window"] or {}).get("series")
            if series:
                ticks = [f"{t:.0f}" for t in series["t_s"]]
                devices = [
                    (device, fields["busy_pct"])
                    for device, fields in series.get("gpus", {}).items()
                    if "busy_pct" in fields
                ]
                if devices:
                    parts.append(
                        "<h3>Each device's busy counter, per second, %</h3>"
                        + self.heat("device \\ second", ticks, devices, 100.0)
                    )
                rows = [(name, values) for name, values in series.get("gauges", {}).items()]
                timed = {
                    row["histogram"]
                    for row in (window["findings"] or {}).get("strata", ())
                    if row.get("histogram")
                }
                rows += [
                    (
                        f"{name}, mean ms",
                        [None]
                        + [
                            None if value is None else 1e3 * value
                            for value in series["histograms"][name]["mean"]
                        ],
                    )
                    for name in sorted(timed)
                    if name in series.get("histograms", {})
                ]
                for name, values in rows:
                    peak = max(
                        (value for value in values if value is not None and value == value), default=None
                    )
                    if peak:
                        parts.append(
                            self.heat(
                                name,
                                ticks,
                                [("per second", values)],
                                digits=0 if peak >= 100 else 2 if peak >= 1 else 4,
                            )
                        )
            if parts:
                out.append(
                    f"<details{' open' * (index == 0)}><summary><b>Inside window {escape(window['label'])}</b>: "
                    f"{trace['wall_ms'] / 1e3:.1f} s, {len(window['reduction']['traces'])} rank(s)</summary>"
                    f"{''.join(parts)}</details>"
                )
        return "".join(out)

    def ranks(self):
        out, grid, late = [], collections.defaultdict(dict), set()
        for window in self.windows:
            found = window["findings"]
            for index, trace in enumerate(window["reduction"]["traces"]):
                name = self.rank(trace["trace"], index)
                grid[name][window["label"]] = (
                    None if trace.get("busy_share") is None else 100 * trace["busy_share"]
                )
            if not found or len(found.get("ranks", ())) < 2:
                continue
            top = max(row["work_ms"] + row["wait_ms"] + row["idle_ms"] for row in found["ranks"])
            body = []
            for index, row in enumerate(found["ranks"]):
                name = self.rank(row["trace"], index)
                facts, process = row.get("telemetry") or {}, row.get("process") or {}
                late |= {(name, window["label"])} if row.get("late") else set()
                body.append(
                    [
                        f"<b>{escape(name)}</b>"
                        + (" " + self.chip("warn", "the others wait for it") if row.get("late") else "")
                        + (
                            f'<br><span class="sub">{row["unnamed_ms"]:,.0f} ms with no name</span>'
                            if row.get("unnamed_ms")
                            else ""
                        ),
                        escape(str(row.get("device") or "–")),
                        self.track(
                            [
                                ("s1", row["work_ms"], "kernel work"),
                                ("s2", row["wait_ms"], "kernel wait"),
                                ("rest", row["idle_ms"], "GPU idle"),
                            ],
                            top,
                        ),
                        f"{row['busy_share']:.1%}",
                        self.number(facts.get("busy_pct")),
                        self.number(facts.get("power_w"), 0),
                        self.number(facts.get("sclk_mhz"), 0),
                        self.number(facts.get("temp_junction_c"), 0),
                        self.number(process.get("cpu_pct"), 0),
                        escape(
                            "; ".join(
                                f"{key} {values[0]:g} against {values[1]:g}"
                                for key, values in (row.get("differs") or {}).items()
                            )
                        ),
                    ]
                )
            out.append(
                f"<details{' open' * (not out)}><summary><b>Window {escape(window['label'])}</b>: every rank "
                "beside its device"
                + "".join(
                    f", the others wait for {escape(name)}"
                    for name, label in sorted(late)
                    if label == window["label"]
                )
                + "</summary>"
                + self.legend([("s1", "kernel work"), ("s2", "kernel wait"), ("rest", "GPU idle")])
                + self.table(
                    [
                        "rank",
                        "device",
                        "the trace's wall",
                        "busy, trace",
                        "busy, counter %",
                        "power W",
                        "clock MHz",
                        "junction °C",
                        "process CPU %",
                        "differs from the median rank",
                    ],
                    body,
                    numeric=(3, 4, 5, 6, 7, 8),
                )
                + "</details>"
            )
        if len(grid) > 1 or len(self.windows) > 1:
            labels = [window["label"] for window in self.windows]
            in_order = sorted(
                grid.items(),
                key=lambda item: [
                    int(part) if part.isdigit() else part for part in re.split(r"(\d+)", item[0])
                ],
            )
            out.append(
                "<h3>GPU-busy share of each rank's trace, by window, %</h3>"
                + self.heat(
                    "rank \\ window",
                    labels,
                    [
                        (
                            name + (" ⚑" if any((name, label) in late for label in labels) else ""),
                            [cells.get(label) for label in labels],
                        )
                        for name, cells in in_order
                    ],
                    100.0,
                )
                + '<p class="note">⚑ marked in some window as the rank the others wait for: its kernels wait '
                "least.</p>"
            )
        return "".join(out)

    def regimes(self):
        hot = self.one("hotspot")
        if not hot:
            self.absent.append(
                (
                    "the run's load classes with their weight",
                    "combine_windows.py --profile WINDOW_JSON REDUCTION FINDINGS ... --run-start START.prom --output "
                    "hotspot.json",
                )
            )
            return ""
        if not hot.get("step_histogram"):
            return (
                "<p>No histogram of this server counts its engine steps "
                f"({len(hot.get('histograms_tried') or ())} tried), so the windows are not weighed by the run: "
                "the hotspot ranking covers only the profiled windows.</p><ul>"
                + "".join(f"<li>{escape(text)}</li>" for text in hot.get("capture_next") or ())
                + "</ul>"
            )
        work = collections.defaultdict(collections.Counter)
        for window in self.windows:
            for row in (window["findings"] or {}).get("kernels", ()):
                for phase in row["phases"]:
                    work[phase["phase"]][row["symbol"]] += phase.get("work_ms") or 0.0
        body = []
        for row in hot["classes"]:
            if not row["run_steps"]:
                continue
            top = collections.Counter()
            for phase in row["phases"]:
                top.update(work[phase])
            total = sum(top.values()) or 1.0
            mark = "" if row["anchored"] else "*"
            body.append(
                [
                    f"<b>{escape(row['class'])}</b>"
                    + ("" if row["profiled_steps"] else " " + self.chip("warn", "no window holds it")),
                    self.track([("s1", row["run_steps_share"], "of the run's steps")], 1.0)
                    + self.track([("s3", row["run_amount_share"], "of the run's amount")], 1.0),
                    f"{row['run_steps_share']:.2%}",
                    f"{row['run_amount_share']:.1%}",
                    "–" if row["run_time_share"] is None else f"{row['run_time_share']:.1%}" + mark,
                    f"{row['profiled_steps']} in {row['windows']} window(s)",
                    self.number(row["step_ms"], 1) + ("" if row["step_ms"] is None else mark),
                    "<br>".join(
                        f"{escape(self.kernel(symbol))} {ms / total:.0%}" for symbol, ms in top.most_common(3)
                    )
                    or "–",
                ]
            )
        out = [
            f'<p class="sub">Steps the server counted with {escape(str(hot.get("step_histogram")))} since '
            f"{escape(str(hot.get('since')))}; "
            f"the windows cover classes with {hot['covered']['run_steps_share']:.1%} of the steps and "
            f"{hot['covered']['run_amount_share']:.1%} of their amount.</p>",
            self.legend([("s1", "share of the run's steps"), ("s3", "share of the run's amount (tokens)")]),
            self.table(
                [
                    "step size class",
                    "weight in the run",
                    "steps",
                    "amount",
                    "time",
                    "profiled",
                    "ms per step",
                    "its largest kernels, by work",
                ],
                body,
                numeric=(2, 3, 4, 6),
            ),
            '<p class="note">* no server histogram times this class: its step time is the span under the '
            "profiler, an upper bound, and its shares are of the profiled window.</p>",
        ]
        if hot.get("capture_next"):
            out.append(
                "<h3>What to capture next</h3><ul>"
                + "".join(f"<li>{escape(text)}</li>" for text in hot["capture_next"])
                + "</ul>"
            )
        return "".join(out)

    def checks(self):
        rows = [row for _, document in self.docs["checks"] for row in document]
        if not rows:
            self.absent.append(
                (
                    "the checks",
                    "verify_hotspot.py --reduction reduction.json ... --unprofiled window.json ... --profiled "
                    "window.json ... --manifest manifest.json --output checks.json",
                )
            )
            return ""
        grouped = collections.defaultdict(list)
        for row in rows:
            grouped[row["check"]].append(row)
        body = []
        for check, group in grouped.items():
            group.sort(key=lambda row: SEVERITY.get(row["verdict"], 2.5))
            counts = collections.Counter(row["verdict"] for row in group)
            worst = group[0]
            body.append(
                (
                    SEVERITY.get(worst["verdict"], 2.5),
                    [
                        f"<b>{escape(check)}</b>",
                        self.chip(worst["verdict"]),
                        " ".join(
                            f"{count} {escape(verdict)}"
                            for verdict, count in sorted(
                                counts.items(), key=lambda item: SEVERITY.get(item[0], 2.5)
                            )
                        ),
                        f'<span class="sub">{escape(self.kernel(str(worst.get("subject") or "")))}</span><br>'
                        f"{escape(str(worst['value'])[:420])}",
                        escape(next((row["next"] for row in group if row.get("next")), "") or "–"),
                    ],
                )
            )
        strata, proofs, stalled = collections.defaultdict(list), {}, {}
        for row in grouped.get("anchor", ()):
            if "stalls" in row:
                stalled[row["value"]] = row
            elif "capture_stretch" in row and "phase" not in row:
                if row["capture_stretch"] is not None:
                    proofs[row["subject"]] = row
            else:
                strata[row.get("phase") or row["subject"]].append(row)
        anchors = []
        for name, group in strata.items():
            timed = [row for row in group if row.get("unprofiled_ms") is not None]
            by = next((row["histogram"] for row in group if row.get("histogram")), None)
            held = next((row for row in group if row.get("capture")), None)
            anchors.append(
                (
                    not timed,
                    name,
                    [
                        f'<span class="mono">{escape(self.stratum(name))}</span>',
                        (
                            f'the histogram <span class="mono">{escape(by)}</span>'
                            if by
                            else f"a capture of host activity alone: {held['capture_steps']} step(s) of its size class"
                            if held
                            else self.chip("not run", "not anchored")
                            + " its shares are of the profiled window"
                        ),
                        self.span([row["unprofiled_ms"] for row in timed], "{:,.1f}") if timed else "–",
                        self.span(
                            [row["profiled_ms"] for row in group if row.get("profiled_ms") is not None]
                            or [0.0],
                            "{:,.1f}",
                        ),
                        "x"
                        + self.span(
                            [row["stretch"] for row in timed if row.get("stretch")] or [0.0], "{:.2f}"
                        )
                        if timed
                        else "–",
                        len(group),
                    ],
                )
            )
        out = [
            f'<p class="sub">{len(rows)} rows of {len(self.docs["checks"])} checks document(s), one line per '
            "check: its worst row over every rank and window.</p>"
            + self.table(
                ["check", "worst", "rows", "the worst row", "next action"],
                [row for _, row in sorted(body, key=lambda item: item[0])],
            )
        ]
        if anchors:
            out.append(
                "<h3>The unprofiled step of each stratum, and what anchors it</h3>"
                + self.table(
                    [
                        "stratum (a step's size class)",
                        "its unprofiled time is read from",
                        "unprofiled step, ms",
                        "under the profiler, ms",
                        "the profiler's stretch",
                        "windows",
                    ],
                    [row for _, _, row in sorted(anchors, key=lambda item: item[:2])],
                    numeric=(2, 3, 4, 5),
                )
                + "".join(
                    f'<p class="note">{self.chip(row["verdict"])} {escape(subject[:60])}: the capture read the '
                    f"step x{row['capture_stretch']:.2f} of unprofiled"
                    + (
                        ": it left the server as unprofiled."
                        if row["verdict"] == "ok"
                        else ": it did not leave the server as unprofiled, so the step times it gives are upper "
                        "bounds."
                    )
                    + "</p>"
                    for subject, row in sorted(proofs.items())
                )
                + "".join(
                    f'<p class="note"><b>Stalls of the unprofiled server</b>: {escape(value[:520])}</p>'
                    for value in stalled
                )
            )
        return "".join(out)

    def held_to(self, block):
        ratio = (block.get("predicted") or {}).get("ratio") or {}
        bound, hoped, speedup, proof = (
            ratio.get("bound"),
            ratio.get("expected"),
            block.get("speedup"),
            block.get("evidence"),
        )
        lines = [f"<b>{escape(str(block.get('metric')))}</b> for {escape(', '.join(block['findings']))}"]
        if bound:
            lines.append(
                f"<b>bound</b> x{bound[1]:.3f} [{bound[0]:.3f}, {bound[2]:.3f}]: the cause removed "
                "entirely, a limit and not a forecast"
            )
        lines.append(
            f"<b>expected</b> x{hoped[1]:.3f} [{hoped[0]:.3f}, {hoped[2]:.3f}]"
            if hoped
            else "<b>expected</b> nothing: bound only, no speedup of the part had evidence"
        )
        if speedup:
            low, middle, high = speedup if isinstance(speedup, list) else [speedup] * 3
            lines.append(
                f"<b>speedup of the part</b> x{middle:.2f}"
                + (f" [{low:.2f}, {high:.2f}]" if low != high else "")
                + ", measured before the change"
            )
        if isinstance(proof, dict):
            before, after = proof.get("us") or (None, None)
            shapes = "" if proof.get("shapes") is None else " " + json.dumps(proof["shapes"])[:120]
            lines.append(
                f'<b>measured on</b> <span class="mono">{escape(str(proof.get("op")) + shapes)}</span>: '
                f"{self.number(before, 1)} us as served, "
                f"{self.number(after, 1)} us as changed, {self.number(proof.get('in_server_us'), 1)} us in the "
                "server"
                + (
                    f"; that case is {proof['covers']:.0%} of the kernel's time in the window"
                    if proof.get("covers") is not None
                    else ""
                )
                + ("; the change launches another kernel" if proof.get("another_kernel") else "")
            )
        elif proof:
            lines.append(f"<b>measured at</b> {escape(str(proof))}")
        basis = (block.get("predicted") or {}).get("basis")
        if basis:
            lines.append(f'<span class="sub">{escape(str(basis))}</span>')
        return "<br>".join(lines)

    def findings(self):
        prediction, out = self.prediction, []
        if not self.causes and not prediction:
            return ""
        if prediction:
            link, base = prediction["link"], prediction["baseline"]["metrics"]
            load, step = link.get("load") or {}, link.get("step_ms")
            out.append(
                '<p class="sub">How a step reaches a request: '
                + (
                    f"{escape(str(link.get('histogram')))} times the step ({step[1]:.2f} ms unprofiled, "
                    f"{step[0]:.2f} to {step[2]:.2f} over {link.get('windows')} window(s)); "
                    f"{escape(str((link.get('gaps') or {}).get('state')))}; the step explains "
                    f"{link.get('generation_share') or 0:.0%} of generation time. "
                    if step
                    else "no finding given holds an anchored step, so nothing is predicted from a step. "
                )
                + f"Load: {escape(str(load.get('regime')))}, lanes busy "
                f"{load.get('lane_busy_share') or 0:.0%}: {escape(str(load.get('note')))}.</p>"
            )
            sent, lines = load.get("replayed") or {}, []
            if load.get("rates") == "replayed":
                own = sent.get("at_its_own_times") or {}
                back = own.get("requests") == sent.get("requests")
                lines.append(
                    f"<b>Rates</b> (throughput, qps) are predicted by replaying the lanes over the corpus: at this "
                    f"run's own times the replay sends {own.get('requests')} request(s) where the run recorded "
                    f"{sent.get('requests')}"
                    + (
                        ", so it gives the run back."
                        if back
                        else ": it does not give this run back, so its rates are not to be trusted. A run that was "
                        "profiled or interrupted is replayed with its stalls in its recorded times: predict rates "
                        "from an unprofiled, finished run."
                    )
                )
            elif load.get("rates") == "law":
                lines.append(
                    "<b>Rates</b> (throughput, qps) follow from the request time: the client sends the "
                    "same requests again, whatever the server's speed."
                )
            elif "rates" in load:
                lines.append(
                    "<b>Rates</b> (throughput, qps) are not predicted: the client walks a corpus, and what "
                    "a faster server would be sent is not in the run. Read the run with its corpus "
                    "(<code>read_run.py --corpus TRACES.jsonl</code>)."
                )
            behind = link.get("queueing")
            if behind:
                lines.append(
                    f"<b>First tokens</b>: {behind.get('requests')} of {behind.get('of')} request(s) waited behind "
                    f"an earlier request's first token, {behind.get('share_of_ttft') or 0:.1%} of all time to first "
                    "token; that part is kept as the run had it, and <code>latency.ttft_own</code> is the time "
                    "without it, the line to score a first token by."
                )
            loose = (link.get("not_anchored") or {}).get("classes")
            if loose:
                names = [str(entry["class"] if isinstance(entry, dict) else entry) for entry in loose]
                lines.append(
                    f"<b>Not anchored</b>: the size classes {escape(', '.join(names))}: "
                    f"{escape(str(link['not_anchored'].get('note')))}."
                )
            if lines:
                out.append('<ul class="glance">' + "".join(f"<li>{line}</li>" for line in lines) + "</ul>")
        else:
            self.absent.append(
                (
                    "predicted gains in AgentX's metrics",
                    "predict_gain.py --run run.json --findings findings.json ... --hotspot hotspot.json --output "
                    "prediction.json",
                )
            )
        diagnosed = [window for window in self.windows if window["findings"]]
        if self.causes:
            out.append(
                "<h3>Each cause, with where it stands and what it is worth; a view of the same time last</h3>"
            )
        for cause in sorted(self.causes, key=lambda cause: cause["view"]):
            top, guess, rows = cause["top"], cause["guess"], cause["rows"]
            loop = [row["share_loop"] for _, row in rows if row.get("share_loop") is not None]
            every = [row["share_unprofiled"] for _, row in rows if row.get("share_unprofiled") is not None]
            share = " and ".join(
                part
                for part in (
                    f"{self.span(loop, '{:.1%}')} of the unprofiled step a token waits for" if loop else "",
                    f"{self.span(every, '{:.1%}')} of every anchored step" if every and every != loop else "",
                )
                if part
            )
            facts = [
                f"<b>bound</b> {cause['bound_ms']:,.1f} ms of {cause['profiled_ms']:,.1f} ms in the traces, in "
                f"{len(rows)} of {len(diagnosed)} window(s): "
                + escape(
                    "; ".join(
                        f"{window['label']} {row['id']} {row['bound_ms']:,.0f} ms" for window, row in rows
                    )
                ),
                "<b>share</b> "
                + (
                    share
                    or self.span([row["share_wall"] for _, row in rows], "{:.1%}")
                    + " of the profiled window: no unprofiled step is known for it"
                ),
                "<b>what stands behind it</b> " + self.established(cause)[1].replace("<br>", " "),
            ]
            if cause["ranks"] and cause["ranks"][0]["of"] > 1:
                facts.append(
                    f"<b>on ranks</b> {self.span([ranks['ranks'] for ranks in cause['ranks']])} of "
                    f"{cause['ranks'][0]['of']}, bound "
                    f"{self.span([bound for ranks in cause['ranks'] for bound in ranks['bound_ms']])} ms a rank"
                )
            if guess:
                facts += [
                    f"<b>reach</b> {escape(str(guess.get('reach')))}",
                    "<b>overlaps</b> "
                    + escape(", ".join(guess.get("overlaps") or ()) or "nothing: it adds to the others"),
                ]
                reach = guess.get("reach_of_bound")
                if reach:
                    facts.append(
                        "<b>at the bound the replay sends</b> "
                        + self.span([sends["requests"] for sends in reach])
                        + " request(s), "
                        + self.span([sends["output"] for sends in reach])
                        + " output tokens"
                    )
            elif prediction and cause["listed"] is None and self.listed:
                facts.append(
                    f"<b>no predicted gain</b> window {escape(self.listed['label'])}, whose findings the "
                    "prediction lists, does not hold this cause"
                )
            what_if = ""
            if guess and guess.get("what_if") and prediction:
                names = self.moving(prediction)[0]
                what_if = (
                    "<details><summary>what if it ran this many times faster</summary>"
                    + self.table(
                        ["speedup", *(escape(name) for name in names)],
                        [
                            [
                                f"x{speed}",
                                *(
                                    f"{values[name] / base[name] - 1:+.1%}" if values.get(name) else "–"
                                    for name in names
                                ),
                            ]
                            for speed, values in guess["what_if"].items()
                        ],
                        numeric=tuple(range(1, len(names) + 1)),
                    )
                    + "</details>"
                )
            bound_only = (
                "<b>bound only</b>: an expectation is one experiment's, from a measured speedup of its part"
                if guess
                else "–"
            )
            owed = (
                "<p><b>still owed</b></p><ul>"
                + "".join(f"<li>{escape(gap)}</li>" for gap in top["gaps"])
                + "</ul>"
                if top.get("gaps")
                else ""
            )
            out.append(
                f"<details><summary><b>{escape(cause['listed']['id'] if cause['listed'] else cause['class'])}</b> · "
                f"{escape(self.subject(top))} · bound {cause['bound_ms']:,.0f} ms in {len(rows)} of "
                f"{len(diagnosed)} window(s)"
                + (" · another view of the same time, never added" if cause["view"] else "")
                + "</summary>"
                f"<p>{'<br>'.join(facts)}</p><table><thead><tr>"
                "<th>bound: the cause removed entirely (a limit, not a forecast)</th>"
                "<th>expected</th></tr></thead><tbody><tr>"
                f"<td>{self.change(guess, prediction)}</td><td>{bound_only}"
                f"</td></tr></tbody></table>{what_if}{owed}</details>"
            )
        listed = {row["id"] for row in self.listed["findings"]["findings"]} if self.listed else set()
        for guess in (prediction or {}).get("findings", ()):
            if guess["id"] not in listed and (self.listed or guess.get("paid")):
                out.append(
                    f"<details open><summary><b>{escape(guess['id'])}</b> · {escape(str(guess.get('where')))} · "
                    "read off the run, not off a window</summary><p>"
                    + "<br>".join(escape(line) for line in guess.get("basis") or ())
                    + f"<br><b>reach</b> {escape(str(guess.get('reach')))}</p>"
                    + self.change(guess, prediction)
                    + "</details>"
                )
        paired = [filed for _, _, filed in self.trials]
        if prediction and prediction.get("experiment") and prediction not in paired:
            out.append(
                '<p class="note"><b>The prediction an experiment is held to</b>, not measured yet:<br>'
                + self.held_to(prediction["experiment"])
                + "</p>"
            )
        if prediction and prediction.get("together"):
            together = prediction["together"]
            out.append(
                f'<p class="note"><b>Ceiling</b>: the {len(together["findings"])} findings that do not '
                "overlap, removed together, hold "
                f"{together['share_of_step'][1]:.1%} of the step ({together['share_of_step'][0]:.1%} to "
                f"{together['share_of_step'][2]:.1%}).</p>"
                + self.change({"bound": together["bound"]}, prediction)
            )
        return "".join(out)

    def experiments(self):
        out = []
        for path, document, filed in self.trials:
            work, trial = document["work"], document.get("experiment")
            declared, hoped = (trial or {}).get("metric"), (trial or {}).get("expected")
            rows = []
            for name in sorted(document["metrics"], key=lambda name: name != declared):
                row = document["metrics"][name]
                if re.search(r"\.p\d+$", name) and name != declared:
                    continue
                values = row["baseline"] + row["candidate"]
                band = [row["median"] * ratio for ratio in row["predicted"]] if row.get("predicted") else []
                low, high = min(values + band), max(values + band)
                span = (high - low) or 1.0
                strip = ['<svg viewBox="0 0 220 18" style="width:220px">']
                if band:
                    strip.append(
                        f'<rect x="{4 + 212 * (min(band) - low) / span:.1f}" y="3" '
                        f'width="{max(212 * (max(band) - min(band)) / span, 2):.1f}" height="12" '
                        'fill="var(--wash)" stroke="var(--s1)" stroke-width="0.5"/>'
                    )
                strip += [
                    f'<circle cx="{4 + 212 * (value - low) / span:.1f}" cy="9" r="4" fill="var(--{colour})" '
                    'stroke="var(--surface)" stroke-width="1.5"/>'
                    for colour, side in (("other", row["baseline"]), ("s2", row["candidate"]))
                    for value in side
                ]
                against = "–"
                if row.get("predicted"):
                    held = row["matched"] if row.get("matched") is not None else row["ratio"]
                    middle, far = row["predicted"][1], row["predicted"][2]
                    if not row.get("inside"):
                        more = (held - 1) * (far - 1) > 0 and abs(held - 1) > abs(far - 1)
                        against = self.chip(
                            "warn",
                            (
                                ("more than expected" if more else "less than expected")
                                if hoped
                                else ("beyond the bound" if more else "the other way")
                            ),
                        )
                    elif hoped or abs(middle - 1) <= (row.get("spread") or 0.0):
                        against = self.chip("ok", "inside")
                    elif abs(held - 1) <= (row.get("spread") or 0.0):
                        against = self.chip("not run", "inside the spread")
                    else:
                        part = (
                            trial["realized"]
                            if name == declared and trial.get("realized") is not None
                            else (held - 1) / (middle - 1)
                        )
                        against = self.chip("info", f"{part:.0%} of the bound's gain")
                rows.append(
                    [
                        f"<b>{escape(name)}</b> (declared)" if name == declared else escape(name),
                        "".join(strip) + "</svg>",
                        self.metric(name, row["median"]),
                        f"{row['spread']:.1%}",
                        f"x{row['ratio']:.3f}",
                        f"x{row['matched']:.3f}" if row.get("matched") is not None else "–",
                        f"x{row['predicted'][1]:.3f} [{row['predicted'][0]:.3f}, {row['predicted'][2]:.3f}]"
                        if row.get("predicted")
                        else "–",
                        against,
                    ]
                )
            block = (
                f"<h3>{escape(path.name)}: {len(document['baseline'])} baseline run(s) against "
                f"{len(document['candidate'])} candidate run(s)</h3>"
                f"<p>Equal work {self.chip(work['verdict'])} {escape('; '.join(work.get('reasons') or ()))}</p>"
            )
            if trial:
                state, meaning = VERDICT.get(trial["verdict"], ("info", ""))
                seen = ((document.get("screen") or {}).get("metrics") or {}).get(declared)
                measured = [
                    f"<b>{escape(declared)}</b> x{trial['measured']:.3f} over the whole runs"
                    + (f", x{trial['matched']:.3f} at equal work" if trial.get("matched") is not None else "")
                    + (
                        ""
                        if trial.get("spread") is None
                        else f"; the baseline's runs spread {trial['spread']:.1%}"
                    ),
                    (
                        f"<b>{trial['realized']:.0%} of the bound's gain</b> arrived"
                        if trial.get("realized") is not None
                        else "inside the spread: no part of the bound's gain can be told from none"
                    ),
                    f'<b>verdict</b> {self.chip(state, trial["verdict"])} <span class="sub">{escape(meaning)}</span>',
                ]
                if seen:
                    measured.append(
                        f'<span class="sub">the first {document["screen"]["seconds"]:.0f} s alone: '
                        f"x{seen['matched']:.3f} at equal work, where two baseline runs differ by up to "
                        f"{seen['matched_aa']:.1%}: {'seen' if seen['seen'] else 'not seen'}</span>"
                    )
                block += (
                    '<div class="wide"><table><thead><tr><th>predicted, before the candidate ran'
                    + (f" ({escape(filed['experiment']['predicted'].get('source') or '')})" if filed else "")
                    + "</th><th>measured</th></tr></thead><tbody><tr><td>"
                    + self.held_to(
                        filed["experiment"]
                        if filed
                        else {
                            "metric": declared,
                            "findings": trial["findings"],
                            "predicted": {"ratio": {"bound": trial["bound"], "expected": hoped}},
                        }
                    )
                    + f"</td><td>{'<br>'.join(measured)}</td></tr></tbody></table></div>"
                )
            else:
                block += (
                    "<p>No prediction was recorded before the candidate ran: the change is measured, not "
                    "scored.</p>"
                )
            out.append(
                block
                + self.legend([("other", "baseline runs"), ("s2", "candidate runs")])
                + f'<div class="legend"><span>{BAND}the predicted interval</span></div>'
                + self.table(
                    [
                        "metric",
                        "each run",
                        "baseline median",
                        "baseline spread",
                        "whole runs",
                        "at equal work",
                        ("expected" if hoped else "the bound") + " [near, far]",
                        "the measurement against it",
                    ],
                    rows,
                    numeric=(2, 3, 4, 5),
                )
                + '<p class="note">A latency is held against its prediction at equal work, a rate over the whole '
                "runs. Inside the spread: the change is within what the baseline's own runs differ by, so no "
                "gain can be told from none.</p>"
            )
        return "".join(out)

    def environment(self):
        manifest, out = self.one("manifest"), []
        if not manifest:
            self.absent.append(
                ("the server's manifest", "describe_server.py --url URL --output manifest.json")
            )
        else:
            host, stack, server = manifest["host"], manifest.get("stack") or {}, manifest["server"]
            shown = re.compile(r"^(torch|vllm|sglang|triton|aiter|flydsl|transformers|numpy)$", re.I)
            held = {
                device: row["nspid"]
                for row in server["processes"]
                for device, mib in row["gpu_vram_mib"].items()
                if mib >= 1024
            }
            out.append(
                self.table(
                    [
                        "device",
                        "model",
                        "VRAM GiB",
                        "driver",
                        "VBIOS",
                        "PCIe link",
                        "NUMA",
                        "power cap W",
                        "held by",
                    ],
                    [
                        [
                            escape(str(gpu.get("id"))),
                            escape(str(gpu.get("model"))),
                            gpu.get("vram_gib"),
                            escape(str(gpu.get("driver_version"))),
                            escape(str(gpu.get("vbios"))),
                            escape(str(gpu.get("link"))),
                            gpu.get("numa_node"),
                            gpu.get("power_cap_w"),
                            f"process {held[gpu.get('id')]} of the server"
                            if gpu.get("id") in held
                            else "not this server",
                        ]
                        for gpu in manifest["gpus"]
                    ],
                )
            )
            packages = ", ".join(
                f"{name} {version}"
                for name, version in sorted((stack.get("packages") or {}).items())
                if shown.match(name)
            )
            out.append(
                f"<p><b>host</b> {escape(str(host['cpu']['model']))}, {host['cpu']['sockets']} socket(s), "
                f"{host['cpu']['cores']} cores, {host['memory']['total_gib']} GiB, "
                f"kernel {escape(host['kernel'])}, {escape(str(host['os']))}"
                f"<br><b>stack</b> {escape(str(stack.get('os')))}, python {escape(str(stack.get('python')))}, "
                f"torch {escape(str((stack.get('torch') or {}).get('__version__')))}; {escape(packages)}"
                f"<br><b>launch</b> <code>{escape(' '.join(server['processes'][0]['argv'])[:1500])}</code>"
                f"<br><b>processes</b> {len(server['processes'])}, "
                f"{sum(row['threads'] for row in server['processes'])} threads</p>"
            )
            written = manifest.get("compiled")
            if written:
                roots = sorted(written["roots"], key=len, reverse=True)
                under = collections.Counter(
                    next((root for root in roots if path.startswith(root.removesuffix("*"))), "elsewhere")
                    for _, _, path in written["files"]
                )
                out.append(
                    f"<p><b>machine code written since the server started</b> {len(written['files'])} file(s): "
                    + escape("; ".join(f"{under[root]} under {root}" for root in written["roots"]))
                    + (
                        "; kept from before the launch under the caches named: "
                        + (
                            "not read (no --cache)"
                            if written.get("older") is None
                            else f"{written['older']} file(s)"
                        )
                    )
                    + ". A relaunch that writes under another directory than the one kept compiles everything "
                    "again.</p>"
                )
            if manifest.get("missing"):
                out.append(
                    "<p><b>could not be read</b></p><ul>"
                    + "".join(
                        f"<li>{escape(row['field'])}: {escape(row['reason'])}</li>"
                        for row in manifest["missing"]
                    )
                    + "</ul>"
                )
        for path, document in self.docs["preflight"]:
            out.append(
                f"<h3>Preflight ({escape(path.name)}): {'a running' if document.get('running') else 'a planned'} "
                f"{escape(str(document.get('framework')))} launch</h3>"
                + self.table(
                    ["need", "state", "found", "add", "without it"],
                    [
                        [
                            escape(row["need"]),
                            self.chip(row["state"]),
                            escape(row["found"]),
                            escape(row["add"] or "–"),
                            escape(row["without"]),
                        ]
                        for row in document["rows"]
                    ],
                )
            )
        return "".join(out)

    def page(self, title):
        parts = [
            ("hot", "Hotspots", self.headline()),
            ("code", "Code and hotspots handed on", self.code()),
            ("kernels", "Kernels", self.kernels()),
            ("framework", "Framework", self.framework()),
            ("time", "Time", self.time()),
            ("ranks", "Ranks and devices", self.ranks()),
            ("regimes", "Load regimes", self.regimes()),
            ("checks", "Checks", self.checks()),
            ("findings", "Findings and predicted gains", self.findings()),
            ("experiments", "Experiments", self.experiments()),
            ("environment", "Environment", self.environment()),
        ]
        parts = [(anchor, name, body) for anchor, name, body in parts if body]
        self.written = [name for _, name, _ in parts]
        manifest = self.one("manifest")
        if manifest and not title:
            served = ((manifest["server"].get("routes") or {}).get("/v1/models") or {}).get("data") or [{}]
            held = {
                device
                for row in manifest["server"]["processes"]
                for device, mib in row["gpu_vram_mib"].items()
                if mib >= 1024
            }
            models = collections.Counter(
                gpu.get("model") for gpu in manifest["gpus"] if not held or gpu.get("id") in held
            )
            path = (manifest.get("model") or {}).get("path") or "the served model"
            title = f"{served[0].get('id') or Path(path).name} on " + ", ".join(
                f"{count} x {model}" for model, count in models.items()
            )
        blank = self.unnamed()
        if blank:
            rows = [
                [
                    escape(what),
                    "not known"
                    if share is None
                    else f"{share:.1%}" + ("" if amount is None else f" ({amount:.1%} of its amount)"),
                    escape(of),
                    escape(closes),
                ]
                for what, share, amount, of, closes in blank
            ]
            parts.append(
                (
                    "unnamed",
                    "What still has no name",
                    '<p class="sub">Time no cause was found for after every step of the analysis, largest '
                    "first, and what would name it. A step no anchor reaches has names; its size on the "
                    "unprofiled server is not measured.</p>"
                    + self.table(
                        ["time with no name", "share", "of", "what would name it"], rows, numeric=(1,)
                    ),
                )
            )
            self.written.append("What still has no name")
        absent = (
            (
                "<section><h2>Not in this report</h2>"
                + self.table(
                    ["missing", "written by"],
                    [[escape(what), f"<code>{escape(command)}</code>"] for what, command in self.absent],
                )
                + "</section>"
            )
            if self.absent
            else ""
        )
        heading = escape(title or "Profile report")
        return (
            '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1">'
            f'<title>{heading}</title><style>{STYLE}</style></head><body class="viz-root"><main>'
            f"<h1>{heading}</h1>"
            '<p class="sub">'
            + (
                f"{len(self.windows)} profiled window(s): "
                f"{escape(', '.join(window['label'] for window in self.windows))}"
                if self.windows
                else "No profiled window: a run and what was read off it"
            )
            + f"; {sum(len(rows) for rows in self.docs.values())} documents read.</p>"
            "<nav>"
            + "".join(f'<a href="#{anchor}">{escape(name)}</a>' for anchor, name, _ in parts)
            + "</nav>"
            + "".join(
                f'<section id="{anchor}"><h2>{escape(name)}</h2>{body}</section>'
                for anchor, name, body in parts
            )
            + absent
            + f'</main><div id="tip" role="tooltip"></div><script>{SCRIPT}</script></body></html>\n'
        )


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", type=Path, nargs="+", help="artifact directories, or single documents")
    parser.add_argument(
        "--output", type=Path, default=Path("report.html"), help="the HTML file (default: %(default)s)"
    )
    parser.add_argument("--title", help="the page's title; default: the model and devices of the manifest")
    args = parser.parse_args()
    for path in args.paths:
        if not path.exists():
            parser.error(f"not found: {path}")
    report = Report(args.paths)
    if not any(report.docs.values()):
        sys.exit(
            f"render_report: no document of this skill's scripts under {', '.join(map(str, args.paths))}"
        )
    args.output.write_text(report.page(args.title))
    print(
        f"== {args.output}: {args.output.stat().st_size / 1024:.0f} KB, {len(report.windows)} profiled window(s)"
    )
    print(
        "read      " + ", ".join(f"{len(rows)} {kind}" for kind, rows in sorted(report.docs.items()) if rows)
    )
    print("sections  " + ", ".join(report.written))
    for what, command in report.absent:
        print(f"ABSENT    {what}: {command}")


if __name__ == "__main__":
    main()
