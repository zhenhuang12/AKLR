#!/usr/bin/env bash
set -uo pipefail
: "${REPOSITORY:?}" "${CARDS:?}" "${IDLE_MINUTES:?}" "${ACCEPT_MINUTES:?}" "${MINUTES:?}" "${SLURM_JOB_ID:?}"
RUNNER_VERSION=2.338.2
RUNNER_SHA256=baebf204307bac6193480852732f0aba2ae97b6c5597c244f4d5558390147c40
LABEL=shepherd-campaign

root=$(mktemp -d /tmp/shepherd-node.XXXXXX)
node=$(hostname -s)-$SLURM_JOB_ID
started=$(date +%s)
log() { echo "[$(date -u +%FT%TZ)] $*"; }
busy() { pgrep -u "$(id -u)" -f Runner.Worker > /dev/null; }
accepts() { [[ ! -e $root/stop ]] && (( $(date +%s) < started + ACCEPT_MINUTES * 60 )); }

draining=$HOME/.shepherd/draining-$SLURM_JOB_ID
# GitHub refuses to remove a runner that runs a campaign, so this removes the ones that only listen.
remove_runners() {
  gh api --paginate "repos/$REPOSITORY/actions/runners" -q ".runners[] | select(.name | startswith(\"$node-\")) | .id" |
    while read -r id; do gh api -X DELETE "repos/$REPOSITORY/actions/runners/$id" > /dev/null 2>&1; done
}

leave() {
  trap - EXIT TERM INT
  touch "$root/stop" "$draining"
  pkill -TERM -u "$(id -u)" -f "$root/" 2> /dev/null
  kill $(jobs -p) 2> /dev/null; wait
  docker ps -aq --filter label=shepherd=campaign | xargs -r docker rm -f > /dev/null 2>&1
  remove_runners
  rm -rf "$root" "$draining"
  log "the node is released"
}
trap leave EXIT
trap 'exit 143' TERM INT

log "node $node for $REPOSITORY: $CARDS cards, idle limit $IDLE_MINUTES min, new campaigns for $ACCEPT_MINUTES min"
curl -fsSL --retry 3 -o "$root/runner.tgz" \
  "https://github.com/actions/runner/releases/download/v$RUNNER_VERSION/actions-runner-linux-x64-$RUNNER_VERSION.tar.gz" &&
  echo "$RUNNER_SHA256  $root/runner.tgz" | sha256sum -c --quiet - || { log "the runner could not be downloaded"; exit 1; }

card() {
  local card=$1 n=0 dir=$root/card$1 config
  while accepts; do
    n=$(( n + 1 ))
    rm -rf "$dir"; mkdir -p "$dir" && tar -xzf "$root/runner.tgz" -C "$dir" || return
    config=$(gh api -X POST "repos/$REPOSITORY/actions/runners/generate-jitconfig" -f "name=$node-$card-$n" \
      -F runner_group_id=1 -f "labels[]=$LABEL" -q .encoded_jit_config) ||
      { log "card $card: no runner registration; trying again in a minute"; sleep 60; continue; }
    log "card $card: runner $node-$card-$n listens"
    (cd "$dir" && SHEPHERD_CARD=$card ACTIONS_RUNNER_INPUT_JITCONFIG=$config exec ./run.sh) > "$root/card$card.log" 2>&1
    log "card $card: runner $node-$card-$n ended with $?"
  done
}
for (( c = 0; c < CARDS; c++ )); do card "$c" & done

idle=0
while (( $(date +%s) < started + MINUTES * 60 - 300 )); do
  sleep 30
  if busy; then idle=0; else idle=$(( idle + 30 )); fi
  if (( idle >= IDLE_MINUTES * 60 )); then log "idle for $IDLE_MINUTES minutes"; break; fi
  if ! accepts && [[ ! -e $draining ]]; then
    log "takes no new campaign; the gate may hold another node"
    touch "$draining"; remove_runners
  fi
  if ! accepts && ! busy; then log "takes no new campaign and runs none"; break; fi
done
