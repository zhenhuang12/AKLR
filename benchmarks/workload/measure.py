# SPDX-License-Identifier: MIT
"""Measure one or two versions in turn on one machine, and compare them."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

from e2e_perf.runtime import measure_points
from utils.files import utc_now

from workload import changes, served
from workload.session import Session

# The metrics a comparison reports, by their name in the client's result: whether higher is better.
COMPARED_METRICS = {"total_token_throughput": True, "p90_ttft_ms": False, "p90_tpot_ms": False}


def compare(repetitions: list[dict]) -> dict:
    """By concurrency and metric: each version's mean; ``change``, version B's relative to A's; and ``noise``, the
    widest spread between repetitions of one version, relative to its mean. None where it takes more repetitions."""
    values = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for repetition in repetitions:
        for point in repetition["points"]:
            for metric in COMPARED_METRICS:
                values[str(point["conc"])][metric][repetition["version"]].append(point["raw"][metric])
    return {
        conc: {metric: _compare_metric(metric, versions) for metric, versions in metrics.items()}
        for conc, metrics in values.items()
    }


def _compare_metric(metric: str, versions: dict[str, list[float]]) -> dict:
    means = {label: mean(values) for label, values in versions.items()}
    spreads = [
        (max(values) - min(values)) / means[label] for label, values in versions.items() if len(values) > 1
    ]
    return {
        **means,
        "change": means["B"] / means["A"] - 1 if "B" in means else None,
        "noise": max(spreads, default=None),
        "higher_is_better": COMPARED_METRICS[metric],
    }


def unseen_routes(session: Session) -> str | None:
    """Why the second version's new or changed routes were not seen serving it, or None; each is recorded."""
    first, second = session.versions
    sources = changes.between_checkouts(first.checkout, second.checkout)
    lines = session.served_reports[second.label]["routes"]
    routes, unseen = changes.judge(sources, lines, session.plan["framework"]["id"], bool(second.kernels))
    session.results["new_routes"] = routes
    return unseen


def run(session: Session, repeats: int) -> str:
    """Check that the new kernels and routes are served and that the second version keeps what the first one serves,
    then measure A B, B A, A B, ..., each time on a new server."""
    session.results.update(repetitions=[], comparison=None)
    # both of a comparison: what the second version loses is seen only beside what the first one serves
    compared = len(session.versions) > 1
    if invalid := served.check_versions(
        session, [version for version in session.versions if compared or version.kernels]
    ):
        return invalid
    if compared and (lost := served.lost(*(session.served_reports[v.label] for v in session.versions))):
        session.results["error"] = "version B no longer serves: " + "; ".join(lost)
        return "invalid"
    if compared and (unseen := unseen_routes(session)):
        session.results["error"] = f"version B: {unseen}"
        return "invalid"
    repetitions = session.results["repetitions"]
    for repeat in range(repeats):
        for version in session.versions[:: -1 if repeat % 2 else 1]:
            record = {"version": version.label, "started_at": utc_now(), "error": None, "points": []}
            repetitions.append(record)
            out = session.out / "repetitions" / f"{len(repetitions)}-{version.label}"
            with session.server(version, out) as server:
                label = f"version {version.label}, repetition {repeat + 1}"
                measure_points(session.plan, server, session.host, out, record, session.save, label)
            record["finished_at"] = utc_now()
            failed = [f"c{point['conc']}: {point['error']}" for point in record["points"] if point["error"]]
            if failed:
                session.results["error"] = f"version {version.label}: {'; '.join(failed)}"
                return "failed"
            session.results["comparison"] = compare(repetitions)
            session.save()
    _print_comparison(session.results["comparison"])
    return "measured"


def _print_comparison(comparison: dict) -> None:
    for conc, metrics in comparison.items():
        for metric, result in metrics.items():
            values = [f"{label} {result[label]:.2f}" for label in "AB" if label in result]
            values += [f"{key} {result[key]:+.2%}" for key in ("change", "noise") if result[key] is not None]
            print(f"c{conc} {metric}: {', '.join(values)}")
