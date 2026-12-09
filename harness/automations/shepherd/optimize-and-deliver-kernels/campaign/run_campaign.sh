#!/usr/bin/env bash
set -uo pipefail
DEADLINE=$(( $(date +%s) + ${TIMEOUT_MINUTES%.*} * 60 - 300 ))
export L=/tmp/shepherd R=$B/run A=$B/clone
spec=$INPUT/spec.json
mkdir -p "$R" "$L/tmp"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
left_min() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }

log "bootstrap ($(left_min) min left)"
if ! timeout 45m bash "$INPUT/bootstrap.sh" > "$R/bootstrap.log" 2>&1; then
  log "bootstrap failed"; tail -n 60 "$R/bootstrap.log"
  exit 1
fi
grep -E '^(flydsl|install) ' "$R/bootstrap.log"
export HOME=$B/home PATH=$B/home/.local/bin:$PATH
export AITER_USE_SYSTEM_TRITON=1 AITER_JIT_DIR=$B/aiter-jit GPU_ARCHS=gfx950 IS_SANDBOX=1
# shellcheck disable=SC1091
source "$B/venv/bin/activate"

stage() {
  local name=$1 start code; shift
  start=$(date +%s)
  "$@"; code=$?
  echo "{\"stage\": \"$name\", \"exit_code\": $code, \"start\": $start, \"end\": $(date +%s)}" >> "$R/stages.jsonl"
  return $code
}

export RUN=$R/task REPORT=$R/report.md ENDED=$R/ended
export START=${START_SHA:-$MAIN_SHA} BASE
export FLYDSL_RUNTIME_CACHE_DIR=$L/flydsl TRITON_CACHE_DIR=$L/triton AKLR_KERNEL_CACHE_DIR=$L/aklr-kernels
export PYTHONPATH=$A TMPDIR=$L/tmp
git clone -q "$B/aklr" "$A" && cd "$A" || exit 1
git config user.name "AKLR shepherd"; git config user.email "shepherd@users.noreply.github.com"
if [[ -n ${START_FROM:-} ]]; then
  python3 "$INPUT/campaign_io.py" carry "$A" "https://github.com/$REPOSITORY.git" "$START" || exit 0
fi
BASE=$(git merge-base "$MAIN_SHA" HEAD) || exit 0
prepared=$(python3 "$INPUT/campaign_io.py" schema "$spec" "$A" "$B/target") || exit 0
start=()
[[ -d $B/target/starting_kernel ]] && start=(--starting-kernel "$B/target/starting_kernel")
# shellcheck disable=SC2153
[[ $MODE == reoptimize ]] && start+=(--anchor start)
stage prepare timeout 30m python harness/scripts/forge_task prepare --aklr-root "$A" --schema-file "$prepared" \
  --kernel-backend "$BACKEND" --run-dir "$R/task" "${start[@]}" || exit 0

loop_min=$(( $(left_min) - 75 )); asked=$(python3 -c "print(int($LOOP_HOURS * 60))")
(( loop_min > asked )) && loop_min=$asked
if (( loop_min < 20 )); then
  log "no time left for a loop"; echo '{"stage": "no-time"}' >> "$R/stages.jsonl"
  exit 0
fi
export LOOP_MAX_HOURS; LOOP_MAX_HOURS=$(python3 -c "print(round($loop_min / 60, 2))")
log "the agent runs the loop for up to $LOOP_MAX_HOURS hours"
BASH_DEFAULT_TIMEOUT_MS=600000 BASH_MAX_TIMEOUT_MS=1800000 stage agent \
  timeout -k 2m "$(( loop_min + 70 ))m" claude -p "Read $INPUT/campaign.md and do what it says. The campaign's spec is $spec." \
  --model "$MODEL" --dangerously-skip-permissions >> "$R/agent.log" 2>&1
pkill -KILL -f "$R/task" 2> /dev/null
git -C "$A" diff --quiet "$START" HEAD -- . ':(exclude)harness/skills/kernel-optimization-book' && exit 0

log "checking what the agent left, in a clone without the model"
unset "${!ANTHROPIC_@}"
V=$B/verify
git clone -q "$A" "$V" && cd "$V" && export PYTHONPATH=$V || exit 0
mapfile -t changed < <(git diff --name-only "$BASE" HEAD -- 'aklr/**/impls/**/*.json')
stage export-check python -m aklr export check > "$R/export_check.log" 2>&1
stage validate timeout 60m python -m aklr validate --base "$BASE" "${changed[@]}" > "$R/validate.log" 2>&1
stage stress timeout 30m python "$R/task/workspace/driver.py" --stress > "$R/stress.log" 2>&1
exit 0
