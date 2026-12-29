#!/bin/bash
# Install AMD's TraceLens for the skill, as TraceLens/ and the virtual environment venv/ in the current directory.
# usage: install_tracelens.sh <commit>
set -euo pipefail

skill=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

# A network failure is often over within a minute. Whoever needs TraceLens would lose its whole run to it.
retry() {
  for seconds in 10 30 60; do
    "$@" && return
    sleep "$seconds"
  done
  "$@"
}

retry git clone --quiet https://github.com/AMD-AGI/TraceLens TraceLens
git -C TraceLens checkout --quiet --detach "$1"
# TraceLens has no specification of this GPU, which its skill needs by name.
cp "$skill/mi355x.json" TraceLens/TraceLens/Agent/Analysis/utils/arch/MI355X.json
python3 -m venv venv
# Its setup.py reads the index of PyTorch, which pip does not repeat.
retry venv/bin/pip install --quiet ./TraceLens
