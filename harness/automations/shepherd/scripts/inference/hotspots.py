"""The diagnosis of a trace: its check, and the end-to-end gain to expect of faster kernels.

python3 hotspots.py check <hotspots.json>
python3 hotspots.py estimate --evidence <directory> <hotspot id>=<speedup> ...
"""

import argparse
import json
from pathlib import Path

TEXTS = ("id", "metric", "where", "why", "call_site", "evidence")
FIELDS = {*TEXTS, "shapes", "dtypes", "calls_per_step", "share", "max_gain", "confidence"}
CONFIDENCES = ("confirmed", "hypothesis")
# For a max_gain that was rounded.
ROUNDING = 0.01


def read(path):
    """The hotspots of a diagnosis. Raises ValueError when it is not one that Shepherd can act on."""
    diagnosis = json.loads(path.read_text())
    if not isinstance(diagnosis.get("complete"), bool) or not isinstance(diagnosis.get("hotspots"), list):
        raise ValueError("a diagnosis has `complete` and `hotspots`")
    if not diagnosis["complete"] and not diagnosis.get("missing"):
        raise ValueError("an incomplete diagnosis names what is missing")
    hotspots = diagnosis["hotspots"]
    for hotspot in hotspots:
        check_hotspot(hotspot)
    if len({hotspot["id"] for hotspot in hotspots}) != len(hotspots):
        raise ValueError("the ids of the hotspots must be unique")
    return hotspots


def check_hotspot(hotspot):
    if absent := FIELDS - set(hotspot):
        raise ValueError(f"a hotspot has no {', '.join(sorted(absent))}")
    for name in TEXTS:
        if not isinstance(hotspot[name], str) or not hotspot[name].strip():
            raise ValueError(f"{name} must be a text: {hotspot[name]!r}")
    if hotspot["confidence"] not in CONFIDENCES:
        raise ValueError(f"confidence must be one of {CONFIDENCES}: {hotspot['confidence']!r}")
    if not 0 < hotspot["share"] < 1:
        raise ValueError(f"share must be a fraction of the total time: {hotspot['share']!r}")
    if not 0 <= hotspot["max_gain"] <= 1 / (1 - hotspot["share"]) - 1 + ROUNDING:
        raise ValueError(f"max_gain is more than removing the hotspot would give: {hotspot['max_gain']!r}")


def estimate_gain(kernels):
    """The gain of the whole from (share of the total time, speedup) of each kernel."""
    saved = sum(share * (1 - 1 / speedup) for share, speedup in kernels)
    return 1 / (1 - saved) - 1


def estimate(evidence, speedups):
    """What the kernels should give end to end, from the request's evidence."""
    files = sorted(evidence.glob("*/results/e2e.json"), key=lambda file: int(file.parents[1].name))
    details = {file: json.loads(file.read_text())["details"] for file in files}
    # Neither a failed run nor the final acceptance has it.
    rounds = {file: round for file, round in details.items() if "noise" in round}
    diagnoses = [file.parent / "diagnosis/hotspots.json" for file in rounds]
    # The newest diagnosis with the hotspot gives its share.
    shares = {
        hotspot["id"]: hotspot["share"]
        for diagnosis in diagnoses
        if diagnosis.is_file()
        for hotspot in read(diagnosis)
    }
    # AKLR serves only the best of several kernels of a hotspot.
    best = dict(sorted(speedups, key=lambda pair: pair[1]))
    gain = estimate_gain([(shares[hotspot], speedup) for hotspot, speedup in best.items()])
    return {"estimate": round(gain, 4)}


def read_speedup(text):
    hotspot, speedup = text.split("=")
    return hotspot, float(speedup)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check").add_argument("file", type=Path)
    estimation = commands.add_parser("estimate")
    estimation.add_argument("--evidence", type=Path, required=True, help="the directory Shepherd reads")
    estimation.add_argument("speedups", nargs="*", type=read_speedup, metavar="hotspot=speedup")
    arguments = parser.parse_args(argv)
    if arguments.command == "check":
        for hotspot in read(arguments.file):
            if not hotspot.get("stack"):
                parser.error(f"{hotspot['id']} has no stack")
    else:
        print(json.dumps(estimate(arguments.evidence, arguments.speedups)))


if __name__ == "__main__":
    main()
