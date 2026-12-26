"""One table over the phases of a sample: every question to hand out or to compare first, the most valuable first.

    overview.py --out overview.md decode=<dir>/ranked.json prefill=<dir>/ranked.json

Questions of two phases compare only by what they could take off a whole request. When a phase does not say how much of
a request it is, the table keeps the phases apart and says so.
"""

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rank import KINDS, code, plain  # noqa: E402

HEAD = [
    "| # | Priority | Question | Phase | Kind | Call site | Contract | At most of the step | At most of a request |",
    "|---|---|---|---|---|---|---|---|---|",
]


def rows_of(phases):
    for phase, said in phases.items():
        for which in KINDS:
            for question in said[which]:
                yield phase, which, question


def overview(phases):
    rows = list(rows_of(phases))
    about = next((said.get("about") for said in phases.values() if said.get("about")), {})
    out = [
        "## What AKLR could take over in this sample: all phases",
        "",
        *[f"- {plain(k)}: {plain(v)}" for k, v in about.items()],
        "",
    ]
    counts = "; ".join(
        f"{p}: {s['suggested']} to hand out (interface reuse {len(s['reuse'])}, kernel needed {len(s['kernel'])}), "
        f"{len(s['check'])} to compare first, on hold {len(s['hold'])}, low gain {len(s['low'])}"
        for p, s in phases.items()
    )
    out += [f"**{counts}**", ""]
    if not rows:
        return (
            "\n".join(
                [*out, "**Nothing to hand out.** That is reported as it is and does not count as a finding."]
            )
            + "\n"
        )
    whole = all(question["gain_bound_of_request"] is not None for _, _, question in rows)
    if whole:
        rows.sort(key=lambda r: (r[2]["priority"], -r[2]["gain_bound_of_request"], r[0], r[2]["id"]))
        out.append("By priority, then by the most each could take off a whole request.")
    else:
        order = list(phases)
        rows.sort(
            key=lambda r: (order.index(r[0]), r[2]["priority"], -r[2]["gain_bound_of_step"], r[2]["id"])
        )
        out.append(
            "This sample does not say how much of a request each phase is, so the phases are not compared and stay apart."
        )
    out += [
        "Every gain is an upper bound and was not measured on a GPU. The report of each phase has the call stack, the "
        "arguments, the wiring, the reason, the cost and the risk of each question.",
        "",
        *HEAD,
    ]
    for n, (phase, which, q) in enumerate(rows, 1):
        request = f"{q['gain_bound_of_request']:.2%}" if q["gain_bound_of_request"] is not None else "—"
        out.append(
            f"| {n} | {q['priority']} | {q['id']} | {phase} | "
            f"{KINDS[which]} | {code(q['call_site']['function'])} | "
            f"{code(q['contract'])} | {q['gain_bound_of_step']:.2%} | {request} |"
        )
    return "\n".join(out) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("phases", nargs="+", help="<phase>=<ranked.json>")
    args = parser.parse_args(argv)
    named = [p.partition("=") for p in args.phases]
    if any(not eq for _, eq, _ in named) or len({p for p, _, _ in named}) != len(named):
        parser.error("give each phase once, as <phase>=<ranked.json>")
    args.out.write_text(overview({p: json.loads(Path(path).read_text()) for p, _, path in named}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
