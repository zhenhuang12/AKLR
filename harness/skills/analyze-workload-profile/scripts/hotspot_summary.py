USAGE = """The analysis on the issue: hotspot.json as one figure and one short table.

Usage: hotspot_summary.py --hotspot hotspot.json [--metric PATH] [--baseline BASELINE_JSON] --figure FILE.svg
       hotspot_summary.py --hotspot hotspot.json [--metric PATH] [--baseline BASELINE_JSON] [--image URL]
           [--report URL] [--title TEXT] [--top 5]
       hotspot_summary.py --hotspot hotspot.json --metric PATH --ready

Prints the body of the one progress comment the analysis keeps on its issue, the same commands after every
window; the comment is edited in place, never one per window. Every number is read from hotspot.json (and
--baseline): none is to be added by hand.

- --figure writes the figure, an SVG drawn here with no library, and prints nothing but its path. It answers
  one question, where one step's time goes, in the stratum that feeds --metric (a path of InferenceX's
  request_metrics, the metric of the gate that asks for an improvement; without it, the stratum with the
  largest hotspots). Above, a row of figures: the baseline of the metric, one step's time, the share of the
  step the hotspots name, the windows. Below, one bar per hotspot, largest first, in one hue on one baseline:
  the function with its package, file and line, its median share of the step with the time per step, and the
  kernel that carries most of its device time. The smaller hotspots together and what is left of the step are
  grey bars under them; what is left is a figure with no bar when it is longer than the axis of the hotspots.
- --image is where that figure is shown, the URL of the uploaded SVG. The comment is the figure, a
  table of at most --top hotspots (function with its whole path, share of a step, time per step, status) and
  one line naming report.html, the complete report, at --report: the URL of the workflow run whose artifact
  holds it. Without --image the comment carries the table alone.

--ready prints no comment. It answers whether the hotspots are ready for the optimizer: exit 0 and one line
per hotspot that is `confirmed` in the stratum that feeds --metric, when a window with stacks holds that
stratum; else exit 1 and the line that says what is missing (no stratum feeds the metric, no window with
stacks holds it, nothing is confirmed yet). Hotspots of that stratum a later window overturned are listed
either way.

What the figure and the table follow is in references/comment-style.md. The code path of a hotspot, every
kernel and every window stay in hotspot.json and report.html.
"""

import argparse
import html
import json
import re
import sys
import time
from pathlib import Path

INK, SECOND, GRID, AXIS, HUE, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#c2c2c2"
SANS = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"
UNITS = {"tokens_per_second": "tok/s"}
MARK = {"confirmed": "✅ confirmed", "seen once": "⚠️ seen once", "overturned": "❌ overturned"}


def cell(text, limit=90):
    text = " ".join(str(text).split()).replace("|", "/")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def percent(share):
    return f"{100 * share:.1f}%"


def glyphs(x, y, body, size=12, fill=INK, weight=400, family=SANS, anchor="start"):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
        f'font-family="{family}" text-anchor="{anchor}">{html.escape(str(body))}</text>'
    )


def bar(x, y, length, fill):
    length = max(5.0, length)
    return (
        f'<path d="M{x} {y}h{length - 4:.1f}a4 4 0 0 1 4 4v8a4 4 0 0 1 -4 4h-{length - 4:.1f}z" '
        f'fill="{fill}"/>'
    )


class Summary:
    def __init__(self, document, metric, top):
        self.document, self.metric, self.top = document, metric, top
        strata = document.get("strata", [])
        fed = [
            row
            for row in strata
            if row["hotspots"]
            and metric
            and any(
                re.fullmatch(pattern.replace(".", r"\.").replace("*", ".*"), metric)
                for pattern in row["feeds"]
            )
        ]
        self.stratum = (fed or [row for row in strata if row["hotspots"]] or [None])[0]
        self.fed = bool(fed)
        inside = [
            row
            for row in document.get("hotspots", [])
            if self.stratum and row["stratum"] == self.stratum["stratum"] and "overlaps" not in row
        ]
        named = [row for row in inside if row["kind"] == "code"]
        self.rows = [row for row in inside if row["kind"] != "kernel"] if named else inside
        self.basis = self.rows[0]["share_of_step"]["of"] if self.rows else None
        self.rows = [row for row in self.rows if row["share_of_step"]["of"] == self.basis]
        self.shown = self.rows[:top]

    @staticmethod
    def function(row):
        return row["where"].get("function") or re.split(r" \(", row["title"])[0]

    @staticmethod
    def short(symbol):
        name = re.sub(r"^(void|int|bool) ", "", symbol)
        functor = re.search(r"(\w*Functor\w*|\w+_kernel_cuda)", name)
        name = "::".join(re.split(r"[<(]", name, maxsplit=1)[0].split("::")[-1:]) or symbol
        name = re.sub(r"(?:_[A-Z][A-Z0-9]*)+_\d.*$", "", name) or name
        return name + (f" {functor[1]}" if functor else "")

    def heaviest(self, row):
        whole, merged = sum(kernel["gpu_ms"] for kernel in row.get("kernels", [])), {}
        for kernel in row.get("kernels", []) if whole else ():
            entry = merged.setdefault(self.short(kernel["kernel"]), [0.0, 0])
            entry[0] += kernel["gpu_ms"] / whole
            entry[1] += 1
        return max(
            ((name, share, count) for name, (share, count) in merged.items()),
            key=lambda item: item[1],
            default=None,
        )

    def step_ms(self):
        timing = (self.stratum.get("step_ms") or {}).get(
            "unprofiled" if self.basis == "unprofiled step" else "profiled"
        )
        return f"{timing['median']:.1f} ms" if timing else None

    def counts(self):
        timeline = self.document.get("timeline", [])
        profiled = len([row for row in timeline if row["profiled"]])
        return profiled, len((self.document.get("stacks") or {}).get("windows", [])), len(timeline) - profiled

    def tail(self):
        rest = self.rows[self.top :]
        named = sum(row["share_of_step"]["median"] for row in self.rows)
        return (
            [
                (
                    f"{len(rest)} smaller hotspot{'s' if len(rest) != 1 else ''}",
                    sum(row["share_of_step"]["median"] for row in rest),
                )
            ]
            if rest
            else []
        ) + (
            [("Rest of the step, no hotspot", 1 - named)]
            if named < 1 and self.basis != "profiled window"
            else []
        )

    def tiles(self, baseline):
        named = sum(row["share_of_step"]["median"] for row in self.rows)
        profiled, stacks, plain = self.counts()
        timing = self.step_ms()
        return [
            *([("Baseline", *baseline)] if baseline else []),
            *([("One step", timing, f"median of the {self.basis}")] if timing else []),
            (
                "In named hotspots",
                percent(named),
                f"{len(self.rows)} hotspots, {sum(row['status'] == 'confirmed' for row in self.rows)} confirmed",
            ),
            ("Windows", str(profiled + plain), f"{profiled} profiled, {stacks} with stacks, {plain} plain"),
        ]

    def figure(self, baseline=None):
        if not self.rows:
            return None
        name = re.sub(r"^step\[(.*)\]$", r"\1", self.stratum["stratum"])
        bars, tail = [(row, row["share_of_step"]["median"]) for row in self.shown], self.tail()
        scale = 0.1 * (int(10 * max(share for _, share in bars)) + 1)
        width, left, x0, span, right, pitch = 960, 24, 316, 200, 626, 44
        top = 196
        bottom = top + pitch * len(bars) + 30 * len(tail) - 8
        height = bottom + 60
        out = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img">',
            f"<title>Where one {html.escape(name)} step goes, by hotspot</title>",
            f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="8" fill="#ffffff" '
            f'stroke="{GRID}"/>',
            glyphs(left, 34, f"Where one {name} step goes", 17, weight=600),
            glyphs(
                left,
                54,
                cell(
                    f"{self.stratum['stratum']} feeds "
                    + (
                        self.metric
                        if self.fed
                        else ", ".join(self.stratum["feeds"]) or "no request metric known"
                    ),
                    140,
                ),
                12,
                SECOND,
            ),
        ]
        tiles = self.tiles(baseline)
        for index, (head, value, note) in enumerate(tiles):
            x = left + index * (width - 2 * left) / len(tiles)
            if index:
                out.append(f'<line x1="{x - 12:.1f}" y1="76" x2="{x - 12:.1f}" y2="132" stroke="{GRID}"/>')
            out += [
                glyphs(f"{x:.1f}", 86, head, 11, SECOND),
                glyphs(f"{x:.1f}", 112, value, 22, weight=600),
                glyphs(f"{x:.1f}", 130, cell(note, 44), 11, SECOND),
            ]
        out += [
            f'<line x1="{left}" y1="150" x2="{width - left}" y2="150" stroke="{GRID}"/>',
            glyphs(left, 174, "HOTSPOT", 10, SECOND, 600),
            glyphs(x0, 174, f"SHARE OF THE {self.basis.upper()}", 10, SECOND, 600),
            glyphs(right, 174, "MOST OF ITS DEVICE TIME", 10, SECOND, 600),
        ]
        for tick in range(int(round(10 * scale)) + 1):
            x = x0 + span * tick / (10 * scale)
            out += [
                f'<line x1="{x:.1f}" y1="184" x2="{x:.1f}" y2="{bottom}" stroke="{GRID if tick else AXIS}"/>',
                glyphs(f"{x:.1f}", bottom + 14, f"{10 * tick}%", 10, SECOND, anchor="middle"),
            ]
        y = top
        for row, share in bars:
            where, length = row["where"], span * share / scale
            place = (
                f"{where.get('package') or 'unknown'} · {Path(where['file']).name}:{where['line']}"
                if row["kind"] == "code"
                else "host"
                if row["kind"] != "kernel"
                else f"kernel of {where.get('package') or 'an unknown library'}, function not known"
            )
            state = "" if row["status"] == "confirmed" else f" · {row['status']}"
            spent = (row.get("ms_per_step") or {}).get("median")
            out += [
                glyphs(left, y + 12, f"H{row['rank']}", 12, SECOND, 600),
                glyphs(left + 34, y + 12, cell(self.function(row), 34), 12.5, family=MONO, weight=600),
                glyphs(left + 34, y + 28, cell(place + state, 44), 11, SECOND),
                bar(x0, y + 3, length, HUE),
                glyphs(f"{x0 + max(5.0, length) + 8:.1f}", y + 16, percent(share), 12.5, weight=600),
            ]
            if spent:
                out.append(glyphs(f"{x0 + max(5.0, length) + 56:.1f}", y + 16, f"{spent:.1f} ms", 11, SECOND))
            heaviest = self.heaviest(row)
            if heaviest:
                kernel, part, count = heaviest
                out += [
                    glyphs(right, y + 12, cell(kernel, 50), 10.5, family=MONO),
                    glyphs(
                        right,
                        y + 28,
                        f"{100 * part:.0f}% of its device time"
                        + (f", {count} variants" if count > 1 else ""),
                        11,
                        SECOND,
                    ),
                ]
            y += pitch
        for head, share in tail:
            length = span * share / scale if share <= scale else 0
            out += [
                glyphs(left + 34, y + 14, head, 12, SECOND),
                *([bar(x0, y + 3, length, MUTED)] if length else []),
                glyphs(
                    f"{x0 + (max(5.0, length) if length else 0) + 8:.1f}", y + 16, percent(share), 12, SECOND
                ),
            ]
            y += 30
        began = [
            row["started_at_unix"] for row in self.document.get("timeline", []) if row.get("started_at_unix")
        ]
        ended = [
            row.get("ended_at_unix") or row["started_at_unix"]
            for row in self.document.get("timeline", [])
            if row.get("started_at_unix")
        ]
        clock = (
            f"Windows captured {time.strftime('%H:%M', time.gmtime(min(began)))} to "
            f"{time.strftime('%H:%M', time.gmtime(max(ended)))} UTC. "
            if began
            else ""
        )
        out.append(
            glyphs(
                left,
                height - 16,
                clock + "Whole paths, every kernel and every window are in report.html.",
                11,
                SECOND,
            )
        )
        return "\n".join([*out, "</svg>"]) + "\n"

    def table(self):
        lines = ["| | Hotspot | Share of step (%) | ms per step | Status |", "|:--|:--|--:|--:|:--|"]
        for row in self.shown:
            where, part, spent = row["where"], row["share_of_step"], row.get("ms_per_step") or {}
            place = (
                f"`{where['function']}`<br><sub>`{where['file']}:{where['line']}`</sub>"
                if row["kind"] == "code"
                else f"host<br><sub>`{cell(where.get('host'), 60)}`</sub>"
                if where.get("host")
                else f"`{cell(row['title'], 70)}`<br><sub>kernel of {where['package'] or 'an unknown library'}, "
                "function not known</sub>"
                if row["kind"] == "kernel"
                else "host"
            )
            spread = (
                f"<br><sub>{100 * part['min']:.1f} to {100 * part['max']:.1f}</sub>"
                if part["max"] > part["min"]
                else ""
            )
            seen = len(row.get("confirmed_in") or row["windows"])
            lines.append(
                f"| **H{row['rank']}** | {place} | {100 * part['median']:.1f}{spread} | "
                + (f"{spent['median']:.2f}" if spent else "")
                + f" | {MARK.get(row['status'], row['status'])}, "
                f"{seen} window{'s' if seen != 1 else ''} |"
            )
        return lines

    def text(self, title, baseline, report, image=None):
        stacks = self.document.get("stacks") or {}
        profiled, held, plain = self.counts()
        lines = [title, ""]
        if not self.rows:
            return "\n".join([*lines, "No hotspot yet: no profiled window has been analysed."])
        feeds = (
            f"`{self.metric}`"
            if self.fed
            else ", ".join(f"`{name}`" for name in self.stratum["feeds"]) or ("no request metric known")
        )
        lines.append(
            f"`{self.stratum['stratum']}` feeds {feeds}"
            + (f" (no stratum is known to feed `{self.metric}`)" if self.metric and not self.fed else "")
            + (f", baseline {baseline}" if baseline else "")
            + f". Windows: {profiled} profiled, {held} of them with stacks, and {plain} plain."
            + (
                " No window with stacks holds this stratum yet, so no engine function is named."
                if self.stratum["stratum"] in stacks.get("strata_without", [])
                else ""
            )
        )
        if image:
            lines += ["", f"![Where one step of {self.stratum['stratum']} goes, by hotspot]({image})"]
        lines += ["", *self.table(), ""]
        lines.append(
            (
                f"Complete report: `report.html` in the artifact of [this run]({report})."
                if report
                else "Complete report: `report.html` beside `hotspot.json`."
            )
            + " The optimizer reads `hotspot.json` and the traces it lists."
        )
        return "\n".join(lines)

    def ready(self):
        if not self.fed:
            return False, [f"not ready: no stratum with a hotspot is known to feed {self.metric}"]
        name, lines = self.stratum["stratum"], []
        every = [row for row in self.document["hotspots"] if row["stratum"] == name]
        lines += [
            f"overturned: {row['id']} H{row['rank']} {cell(row['title'])}: {row.get('overturned_by')}"
            for row in every
            if row["status"] == "overturned"
        ]
        if name in (self.document.get("stacks") or {}).get("strata_without", []):
            return False, [
                *lines,
                f"not ready: no window with stacks holds {name}, which feeds {self.metric}: "
                "its hotspots are kernels with no engine function",
            ]
        held = [row for row in self.rows if row["status"] == "confirmed"]
        lines += [
            f"ready: {row['id']} H{row['rank']} {cell(row['title'])}, {percent(row['share_of_step']['median'])} "
            f"of the {row['share_of_step']['of']} of {name}, confirmed by {row.get('confirmed_by')}"
            for row in held
        ]
        return bool(held), lines if held else [*lines, f"not ready: no hotspot of {name} is confirmed yet"]


def measured(path, metric):
    document = json.loads(Path(path).read_text())
    node = document.get("request_metrics") or {}
    requests = node.get("requests")
    node = node.get("metrics", node)
    if metric in node:
        node = node[metric]
    else:
        for part in metric.split("."):
            node = node.get(part) if isinstance(node, dict) else None
    return (node, requests) if isinstance(node, (int, float)) else None


def lookup(path, metric):
    found = measured(path, metric)
    if not found:
        return None
    return f"{found[0]:g} in {Path(path).name}" + (
        f" over {found[1]} requests outside profiling" if found[1] else ""
    )


def tile(path, metric):
    found = measured(path, metric)
    if not found:
        return None
    unit = UNITS.get(metric.split(".")[-1])
    return (
        f"{found[0]:.1f}" + (f" {unit}" if unit else ""),
        f"{found[1]} requests outside profiling" if found[1] else Path(path).name,
    )


def main():
    parser = argparse.ArgumentParser(description=USAGE, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hotspot", type=Path, required=True, help="hotspot.json of combine_windows.py")
    parser.add_argument("--metric", help="the gate's metric, a path of InferenceX's request_metrics")
    parser.add_argument(
        "--baseline", type=Path, help="baseline.json or acceptance-baseline.json, for the metric's value"
    )
    parser.add_argument("--figure", type=Path, help="write the figure, an SVG, here and print its path")
    parser.add_argument(
        "--image", help="URL where the figure is shown, such as an issue attachment of the SVG"
    )
    parser.add_argument("--report", help="URL of the workflow run whose artifact holds report.html")
    parser.add_argument("--title", default="**[performance-analyst]** Analysis progress")
    parser.add_argument("--top", type=int, default=5, choices=range(1, 6), help="hotspots shown (at most 5)")
    parser.add_argument(
        "--ready", action="store_true", help="say whether the hotspots are ready for the optimizer"
    )
    args = parser.parse_args()
    if args.ready and not args.metric:
        parser.error("--ready needs --metric")
    for path in (args.hotspot, args.baseline):
        if path and not path.is_file():
            parser.error(f"file not found: {path}")
    summary = Summary(json.loads(args.hotspot.read_text()), args.metric, args.top)
    if args.ready:
        ready, lines = summary.ready()
        print("\n".join(lines))
        sys.exit(0 if ready else 1)
    known = bool(args.baseline and args.metric)
    if args.figure:
        drawn = summary.figure(tile(args.baseline, args.metric) if known else None)
        if drawn is None:
            sys.exit("hotspot_summary: no hotspot yet, so no figure")
        args.figure.write_text(drawn)
        print(args.figure)
        return
    print(
        summary.text(
            args.title, lookup(args.baseline, args.metric) if known else None, args.report, args.image
        )
    )


if __name__ == "__main__":
    main()
