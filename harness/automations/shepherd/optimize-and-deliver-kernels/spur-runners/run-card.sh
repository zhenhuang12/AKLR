#!/usr/bin/env bash
# One runner on one card: it takes one campaign with a one-time registration, and nothing of it remains.
# run-card.sh <card> <registration file> <folder with runner.tgz>
# The runner's HOME is a folder of its own on the node's disk, and its environment holds nothing of the
# account's: no GitHub login, no SSH agent, no Spur variable.
set -uo pipefail
card=${1:?} registration=${2:?} root=${3:?}

home=$(mktemp -d "$root/runner.XXXXXX") || exit 1
trap 'rm -rf "$home"' EXIT
jit=$(< "$registration") && rm -f "$registration" || exit 1
mkdir "$home/runner" && tar -xzf "$root/runner.tgz" -C "$home/runner" || exit 1
cd "$home/runner" || exit 1
env -i PATH=/usr/local/bin:/usr/bin:/bin HOME="$home" SHEPHERD_CARD="$card" \
  ACTIONS_RUNNER_INPUT_JITCONFIG="$jit" ./run.sh
