#!/usr/bin/env bash
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
fail() { echo "SHEPHERD_ERROR $*"; exit 1; }

work=$(mktemp -d)
export INPUT=$work/input OUTPUT=$work/output B=$work/shepherd
mkdir "$INPUT" "$OUTPUT" "$B"
find "$here" -maxdepth 1 -type f -exec cp {} "$INPUT/" \;
python3 "$INPUT/campaign_io.py" carried "$INPUT/specs.json" || fail "the campaigns' specs could not be read"

secret=${SHEPHERD_SECRETS:-/etc/secrets}/${SHEPHERD_MODEL_SECRET:-}
key=$(cat "$secret/ANTHROPIC_API_KEY" 2> /dev/null) url=$(cat "$secret/ANTHROPIC_BASE_URL" 2> /dev/null)
[[ -n $key && -n $url ]] ||
  fail "the secret ${SHEPHERD_MODEL_SECRET:-} is not mounted with ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL"
model=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))[0]["model"])' "$INPUT/specs.json") ||
  fail "the first spec names no model"
export ANTHROPIC_API_KEY=$key ANTHROPIC_BASE_URL=$url
export ANTHROPIC_CUSTOM_HEADERS="Ocp-Apim-Subscription-Key: $key"
export ANTHROPIC_SMALL_FAST_MODEL=$model ANTHROPIC_DEFAULT_HAIKU_MODEL=$model

git config --system --get-all safe.directory 2> /dev/null | grep -qxF '*' ||
  git config --system --add safe.directory '*' || fail "git's system configuration could not be written"

cd "$work" || fail "no work directory"
(
  timeout -k 60s "${TIMEOUT_MINUTES}m" bash "$INPUT/run_campaigns.sh" &
  wait $!; code=$?
  kill -s KILL -- -$! 2> /dev/null
  exit $code
) 2>&1 | while IFS= read -r line || [[ -n $line ]]; do printf 'step | %s\n' "${line:0:2000}"; done
code=${PIPESTATUS[0]}
unset "${!ANTHROPIC_@}"

shopt -s nullglob
for folder in "$OUTPUT"/*/; do
  name=$(basename "$folder") packed=$work/$(basename "$folder").tar.gz
  (cd "$folder" && tar -czf "$packed" -- *) 2> /dev/null || { echo "SHEPHERD_ERROR $name could not be packed"; continue; }
  sum=$(sha256sum "$packed" | cut -d' ' -f1)
  echo "SHEPHERD_RESULT_BEGIN $name $sum $(base64 -w 3000 "$packed" | wc -l)"
  base64 -w 3000 "$packed" | awk -v sum="$sum" '{ printf "SHEPHERD_RESULT %s %d %s\n", sum, NR - 1, $0 }'
  echo "SHEPHERD_RESULT_END $name $sum"
done
echo "SHEPHERD_DONE $code"
exit "$code"
