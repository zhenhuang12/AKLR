#!/usr/bin/env bash
# pack.sh <capture> <new output dir> --tree <AKLR checkout> (--campaign <dir> | --evidence-only) [pack.py options]
# The code of the AKLR tree is run, so the tree is named by the caller and never taken from the sample. The sampled
# sglang / vllm and aiter sources are read as text from where <capture>/sources.json says (inside the capture). Without
# that file, or with sources elsewhere, run pack.py and name the directories yourself.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
usage="usage: pack.sh <capture> <new output dir> --tree <AKLR checkout> [pack.py options]"
tree=
rest=()
while [ $# -gt 0 ]; do
  case $1 in
    --tree) [ $# -ge 2 ] || { echo "$usage" >&2; exit 2; }; tree=$2; shift 2 ;;
    --tree=*) tree=${1#--tree=}; shift ;;
    *) rest+=("$1"); shift ;;
  esac
done
if [ ${#rest[@]} -lt 2 ]; then
  echo "$usage" >&2
  exit 2
fi
if [ -z "$tree" ]; then
  echo "pack.sh: --tree <AKLR checkout> is needed: its code is run, so it is never taken from the sample" >&2
  exit 2
fi
capture=${rest[0]}
out=${rest[1]}
listed=$(mktemp)
trap 'rm -f "$listed"' EXIT
python3 -I -B - "$capture" >"$listed" <<'EOF' || exit 2
import json, sys
from pathlib import Path

capture = Path(sys.argv[1]).resolve()
own = capture / "sources.json"
if not own.is_file():
    sys.exit(f"{own} is missing: it names the sampled sources; or run pack.py and name them as arguments")
if not own.resolve().is_relative_to(capture):
    sys.exit(f"{own} leads outside the capture, and is not read")
said = json.loads(own.read_text())


def directory(name, path):
    if not isinstance(path, str) or not path or "\0" in path:
        sys.exit(f"{own} names no {name} sources")
    if not (capture / path).resolve().is_relative_to(capture):
        sys.exit(f"{own} puts the {name} sources at {path!r}, outside the capture: run pack.py and name them yourself")
    return str(capture / path)


framework = "sglang" if said.get("sglang") else "vllm"
values = [directory(framework, said.get(framework)), directory("aiter", said.get("aiter"))]
values.append(str(said.get("aiter_stack", "stack")))
sys.stdout.write("".join(value.replace("\0", "") + "\0" for value in values))
EOF
mapfile -d '' -t found <"$listed"
rm -f "$listed"
exec env PYTHONHASHSEED=0 python3 -B "$here/pack.py" "$capture" "$tree" "${found[0]}" "${found[1]}" "$out" \
  --aiter-stack "${found[2]}" "${rest[@]:2}"
