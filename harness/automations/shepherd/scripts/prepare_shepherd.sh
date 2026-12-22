#!/bin/bash
# Before Shepherd's model starts: stop a repeated request or an outdated wake, else fetch what the model reads.
# A file of its own, because gh-aw installs Python when it finds these commands in a workflow's steps.
set -euo pipefail

inputs=/tmp/gh-aw/agent
export PYTHONPATH=harness/automations/shepherd/scripts

mkdir -p "$inputs"
python3 -m common.runs.delegation admit --by shepherd --issue "$ISSUE" --request "$REQUEST" \
  --continues "$RESUME_RUN" > "$inputs/continuations_left"
if [[ -n $RESUME_RUN ]]; then
  python3 -m common.progress.snapshots results --run "$RESUME_RUN" --directory "$inputs/evidence/results"
fi
