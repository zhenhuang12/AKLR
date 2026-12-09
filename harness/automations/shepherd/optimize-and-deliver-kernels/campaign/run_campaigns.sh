#!/usr/bin/env bash
set -uo pipefail
DEADLINE=$(( $(date +%s) + ${TIMEOUT_MINUTES%.*} * 60 - 300 ))
export L=/tmp/shepherd
S=$B/workload
mkdir -p "$B/runs" "$S/specs" "$L" "$OUTPUT/workload"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
left_min() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }

python3 "$INPUT/campaign_io.py" specs "$INPUT/specs.json" "$S/specs" > "$S/campaigns.txt" || exit 0
export CARDS MODEL
CARDS=$(wc -l < "$S/campaigns.txt")
MODEL=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))[0]["model"])' "$INPUT/specs.json")

log "bootstrap ($(left_min) min left)"
if ! timeout 45m bash "$INPUT/bootstrap.sh" > "$S/bootstrap.log" 2>&1; then
  tail -c 20000 "$S/bootstrap.log" > "$OUTPUT/workload/bootstrap.log_tail.txt"
  echo '{"stage": "bootstrap"}' > "$OUTPUT/workload/workload.json"
  log "bootstrap failed"; tail -n 25 "$S/bootstrap.log"
  exit 0
fi
grep -E '^(flydsl|install) ' "$S/bootstrap.log"
echo '{"stage": "campaigns"}' > "$OUTPUT/workload/workload.json"
export PATH=$B/home/.local/bin:$PATH AITER_USE_SYSTEM_TRITON=1 AITER_JIT_DIR=$B/aiter-jit GPU_ARCHS=gfx950
export IS_SANDBOX=1
# shellcheck disable=SC1091
source "$B/venv/bin/activate"

stage() {
  local name=$1 start code; shift
  start=$(date +%s)
  "$@"; code=$?
  echo "{\"stage\": \"$name\", \"exit_code\": $code, \"start\": $start, \"end\": $(date +%s)}" >> "$R/stages.jsonl"
  return $code
}

campaign() {
  local c=$1 spec=$S/specs/$1.json
  export R=$B/runs/$c A=$B/clones/$c
  eval "$(python3 "$INPUT/campaign_io.py" env "$spec")"
  # shellcheck disable=SC2153
  export HIP_VISIBLE_DEVICES=$CARD HOME=$B/homes/$c RUN=$R/task REPORT=$R/report.md ENDED=$R/ended
  export START=${START_SHA:-$MAIN_SHA} BASE
  mkdir -p "$HOME" "$R" "$B/clones"
  cp -r "$B/home/.local" "$B/home/.claude" "$B/home/.claude.json" "$HOME/" 2> /dev/null || true
  export FLYDSL_RUNTIME_CACHE_DIR=$L/$c/flydsl TRITON_CACHE_DIR=$L/$c/triton AKLR_KERNEL_CACHE_DIR=$L/$c/aklr-kernels
  export PYTHONPATH=$A TMPDIR=$L/$c/tmp; mkdir -p "$TMPDIR"
  git clone -q "$B/aklr" "$A" && cd "$A" || return
  git config user.name "AKLR shepherd"; git config user.email "shepherd@users.noreply.github.com"
  if [[ -n ${START_FROM:-} ]]; then
    python3 "$INPUT/campaign_io.py" carry "$A" "https://github.com/$REPOSITORY.git" "$START" || return
  fi
  BASE=$(git merge-base "$MAIN_SHA" HEAD) || return
  local prepared; prepared=$(python3 "$INPUT/campaign_io.py" schema "$spec" "$A" "$B/targets/$c") || return
  local -a start=()
  [[ -d $B/targets/$c/starting_kernel ]] && start=(--starting-kernel "$B/targets/$c/starting_kernel")
  # shellcheck disable=SC2153
  [[ $MODE == reoptimize ]] && start+=(--anchor start)
  stage prepare timeout 30m python harness/scripts/forge_task prepare --aklr-root "$A" --schema-file "$prepared" \
    --kernel-backend "$BACKEND" --run-dir "$R/task" "${start[@]}" || return
  local loop_min asked
  loop_min=$(( $(left_min) - 75 )); asked=$(python3 -c "print(int($LOOP_HOURS * 60))")
  (( loop_min > asked )) && loop_min=$asked
  if (( loop_min < 20 )); then echo "no time left for a loop"; echo '{"stage": "no-time"}' >> "$R/stages.jsonl"; return; fi
  export LOOP_MAX_HOURS; LOOP_MAX_HOURS=$(python3 -c "print(round($loop_min / 60, 2))")
  BASH_DEFAULT_TIMEOUT_MS=600000 BASH_MAX_TIMEOUT_MS=1800000 stage agent \
    timeout -k 2m "$(( loop_min + 70 ))m" claude -p "Read $INPUT/campaign.md and do what it says. The campaign's spec is $spec." \
    --model "$MODEL" --dangerously-skip-permissions >> "$R/agent.log" 2>&1
  pkill -KILL -f "$R/task" 2> /dev/null
  git -C "$A" diff --quiet "$START" HEAD -- . ':(exclude)harness/skills/kernel-optimization-book' && return
  (
    unset "${!ANTHROPIC_@}"
    local V=$B/verify/$c
    rm -rf "$V"
    git clone -q "$A" "$V" && cd "$V" && export PYTHONPATH=$V || exit 1
    mapfile -t changed < <(git diff --name-only "$BASE" HEAD -- 'aklr/**/impls/**/*.json')
    stage export-check python -m aklr export check > "$R/export_check.log" 2>&1
    stage validate timeout 60m python -m aklr validate --base "$BASE" "${changed[@]}" > "$R/validate.log" 2>&1
    stage stress timeout 30m python "$R/task/workspace/driver.py" --stress > "$R/stress.log" 2>&1
  )
}

while read -r c; do
  (
    spec=$S/specs/$c.json
    mkdir -p "$OUTPUT/$c" "$B/runs/$c"
    ( campaign "$c" ) >> "$B/runs/$c.log" 2>&1
    eval "$(python3 "$INPUT/campaign_io.py" env "$spec")"
    start=${START_SHA:-$MAIN_SHA}
    python3 "$INPUT/campaign_io.py" result "$spec" "$B/runs/$c" "$B/clones/$c" "$start" \
      > "$OUTPUT/$c/result.json" 2>> "$B/runs/$c.log"
    git -C "$B/clones/$c" format-patch -q --stdout "$start..HEAD" > "$OUTPUT/$c/changes.patch" 2>> "$B/runs/$c.log"
    tail -c 20000 "$B/runs/$c.log" > "$OUTPUT/$c/log_tail.txt"
    log "$c: $(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["stage"])' "$OUTPUT/$c/result.json" 2>&1)"
  ) &
done < "$S/campaigns.txt"
wait
exit 0
