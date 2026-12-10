#!/usr/bin/env bash
# The node job: on each card, claim a waiting registration and run one runner with it, again and again.
# The registrations are the runner-autoscaler's; a claimed one stays in $claimed, and what is there tells
# the autoscaler which runners the node has and, when the node is gone, which to remove from GitHub.
# The node leaves when no campaign has run for IDLE_MINUTES, or when it takes no new one and runs none.
set -uo pipefail
: "${SHEPHERD:?}" "${CARDS:?}" "${IDLE_MINUTES:?}" "${ACCEPT_MINUTES:?}" "${MINUTES:?}" "${SLURM_JOB_ID:?}"
RUNNER_VERSION=2.338.2
RUNNER_SHA256=baebf204307bac6193480852732f0aba2ae97b6c5597c244f4d5558390147c40

waiting=$SHEPHERD/registrations/waiting
claimed=$SHEPHERD/registrations/claimed/$SLURM_JOB_ID
root=$(mktemp -d /tmp/shepherd-node.XXXXXX)
started=$(date +%s)
log() { echo "[$(date -u +%FT%TZ)] $*"; }
busy() { pgrep -u "$(id -u)" -f Runner.Worker > /dev/null; }
accepts() { [[ ! -e $root/stop ]] && (( $(date +%s) < started + ACCEPT_MINUTES * 60 )); }

leave() {
  trap - EXIT TERM INT
  touch "$root/stop"
  pkill -TERM -u "$(id -u)" -f "$root/" 2> /dev/null
  kill $(jobs -p) 2> /dev/null; wait
  docker ps -aq --filter label=shepherd=campaign | xargs -r docker rm -f > /dev/null 2>&1
  rm -rf "$root"
  log "the node is released"
}
trap leave EXIT
trap 'exit 143' TERM INT

log "node $(hostname -s), job $SLURM_JOB_ID: $CARDS cards, idle limit $IDLE_MINUTES min, new campaigns for $ACCEPT_MINUTES min"
mkdir -p "$claimed" && chmod 700 "$claimed" || exit 1
curl -fsSL --retry 3 -o "$root/runner.tgz" \
  "https://github.com/actions/runner/releases/download/v$RUNNER_VERSION/actions-runner-linux-x64-$RUNNER_VERSION.tar.gz" &&
  echo "$RUNNER_SHA256  $root/runner.tgz" | sha256sum -c --quiet - || { log "the runner could not be downloaded"; exit 1; }

card() {
  local card=$1 file name began quick=
  while accepts; do
    name=
    mkdir -p "$claimed"
    for file in "$waiting"/*; do
      # A rename claims it: of the cards and nodes that try, one succeeds.
      [[ -f $file ]] && mv -n "$file" "$claimed/" 2> /dev/null && [[ ! -e $file ]] && name=${file##*/} && break
    done
    if [[ -z $name ]]; then sleep 10; continue; fi
    # A runner that ended at once, as one that cannot start does, is no reason to hold the node.
    [[ -n $quick ]] || touch "$root/claim"
    began=$(date +%s)
    log "card $card: runner $name starts"
    bash "$SHEPHERD/run-card.sh" "$card" "$claimed/$name" "$root" > "$root/card$card.log" 2>&1
    log "card $card: runner $name ended with $?"
    # The dot tells the autoscaler the runner ended: it removes what GitHub still has of it, and the file.
    mv "$claimed/$name" "$claimed/.$name"
    quick=
    if (( $(date +%s) - began < 60 )); then quick=1; sleep 60; fi
  done
}
for (( c = 0; c < CARDS; c++ )); do card "$c" & done

idle=0
while (( $(date +%s) < started + MINUTES * 60 - 300 )); do
  sleep 30
  # A runner that was just claimed has no worker yet: the claim itself restarts the idle time.
  if busy || [[ -e $root/claim ]]; then rm -f "$root/claim"; idle=0; else idle=$(( idle + 30 )); fi
  if (( idle >= IDLE_MINUTES * 60 )); then log "idle for $IDLE_MINUTES minutes"; break; fi
  if ! accepts && ! busy; then log "takes no new campaign and runs none"; break; fi
done
