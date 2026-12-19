#!/usr/bin/env bash
# run.sh [--probe] STAGING STATE INDEX:DEVICES...
# Runs a node's targets side by side, each on its own GPUs, in its own folder, under its own reaper.
# execute.py starts it as the job's unprivileged user with the environment the targets may hold; the model
# key stays in execute.py's forwarder, and ANTHROPIC_API_KEY here is the forwarder's placeholder.
set -uo pipefail
umask 077
started_at=$(date +%s)

die() {
  echo "run.sh: $*" >&2
  exit 1
}

mode=campaign
if [[ ${1:-} == --probe ]]; then
  mode=probe
  shift
fi
(($# >= 3)) || die "usage: run.sh [--probe] STAGING STATE INDEX:DEVICES..."
staging_dir=$1 state_dir=$2
shift 2
pod_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P) || die "cannot find its own folder"
runtime_dir=$(cd "$pod_dir/../runtime" && pwd -P) || die "cannot find the campaign's runtime"
checkpoint_dir=$state_dir/checkpoint
campaign_dirs_file=$state_dir/campaign_dirs
targets_dir=$state_dir/targets
root_dir=$state_dir/logs
reaper=$pod_dir/reap.py
collector=$pod_dir/collect_outputs.py
bash_bin=$(command -v bash) || die "the image has no bash"
python_bin=$(command -v python3) || die "the image has no python3"
[[ -n ${ANTHROPIC_API_KEY:-} && -n ${ANTHROPIC_BASE_URL:-} ]] ||
  die "ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL are not set"
[[ -n ${TASK_PARENT:-} ]] || die "TASK_PARENT is not set"
[[ -f $staging_dir/container.env ]] || die "campaign/container.env is missing"
rm -rf "$staging_dir/out" "$checkpoint_dir" "$targets_dir" "$root_dir" "$campaign_dirs_file"
mkdir -p "$staging_dir/out" "$checkpoint_dir" "$targets_dir" "$root_dir" || die "cannot make its folders"

single=''
spec_count=0
if [[ -f $staging_dir/spec.json ]]; then
  single=1 spec_count=1
else
  while [[ -f $staging_dir/$spec_count/spec.json ]]; do spec_count=$((spec_count + 1)); done
  ((spec_count)) || die "campaign/ has no spec.json and no <n>/spec.json"
fi
spec_path() { if [[ -n $single ]]; then echo "$staging_dir/spec.json"; else echo "$staging_dir/$1/spec.json"; fi; }
artifact_dir() { if [[ -n $single ]]; then echo "$staging_dir/out"; else echo "$staging_dir/out/$1"; fi; }

pod_minutes='' main_sha='' pod_gpus='' container_env=()
while IFS= read -r line || [[ -n $line ]]; do
  [[ $line == *=* ]] || continue
  [[ ${line%%=*} =~ ^[A-Z][A-Z0-9_]*$ ]] || die "campaign/container.env names a variable no campaign takes"
  [[ ${line%%=*} == TIMEOUT_MINUTES ]] && pod_minutes=${line#*=}
  [[ ${line%%=*} == MAIN_SHA ]] && main_sha=${line#*=}
  [[ ${line%%=*} == POD_GPUS ]] && pod_gpus=${line#*=}
  container_env+=("$line")
done < "$staging_dir/container.env"
[[ $pod_minutes =~ ^[1-9][0-9]*$ ]] || die "campaign/container.env gives no TIMEOUT_MINUTES in whole minutes"
[[ $pod_gpus =~ ^[1-9][0-9]*$ ]] || die "campaign/container.env gives no POD_GPUS in whole GPUs"

declare -A seen_index=() used_device=()
indices=() devices=() all_devices=''
for target in "$@"; do
  [[ $target =~ ^(0|[1-9][0-9]*):([0-9]+(,[0-9]+)*)$ ]] || die "$target is not INDEX:DEVICES"
  index=${BASH_REMATCH[1]} list=${BASH_REMATCH[2]}
  ((index < spec_count)) || die "target $index has no spec"
  [[ -z ${seen_index[$index]:-} ]] || die "target $index is given twice"
  seen_index[$index]=1
  for device in ${list//,/ }; do
    ((10#$device < pod_gpus)) || die "the node has no GPU $device"
    [[ -z ${used_device[$device]:-} ]] || die "GPU $device is given to two targets"
    used_device[$device]=1
  done
  indices+=("$index") devices+=("$list") all_devices+=${all_devices:+,}$list
done

campaign_env=()
while IFS= read -r name; do
  [[ $name == TMPDIR ]] || campaign_env+=("$name=${!name}")
done < <(compgen -e)
campaign_env+=("${container_env[@]}")
if [[ $mode == campaign ]] && ((${#indices[@]} > 1)); then
  campaign_env+=("RUNTIME_DIR=$targets_dir/runtime")
fi
probe_paths=()
[[ $mode == probe && -f $state_dir/probe_paths ]] && mapfile -t probe_paths < "$state_dir/probe_paths"

campaign_dirs=()
for slot in "${!indices[@]}"; do
  index=${indices[slot]}
  campaign_dir=$targets_dir/$index
  campaign_dirs+=("$campaign_dir")
  if ! { mkdir -p "$campaign_dir/campaign" "$campaign_dir/pod" "$campaign_dir/out" "$campaign_dir/tmp" &&
    cp -r "$runtime_dir/." "$campaign_dir/campaign/" &&
    cp "$pod_dir/result.py" "$reaper" "$pod_dir/probe.py" "$campaign_dir/pod/" &&
    cp "$(spec_path "$index")" "$campaign_dir/campaign/spec.json"; }; then
    die "could not prepare target $index"
  fi
  restored=$state_dir/restored/$index.tar.gz
  if [[ -f $restored ]] && ! cp "$restored" "$campaign_dir/campaign/checkpoint.tar.gz"; then
    die "could not give target $index its checkpoint"
  fi
done

prefix_logs() { if ((${#indices[@]} > 1)); then sed -u "s/^/$1 | /"; else cat; fi; }
slot_minutes() {
  local seconds=$((started_at + pod_minutes * 60 - $(date +%s)))
  awk -v seconds="$seconds" 'BEGIN { printf "%.6f", seconds / 60 }'
}
run_target() {
  local campaign_dir=$1 target_devices=$2 minutes=$3 label=$4 name entry
  shift 4
  (
    cd / || exit 1
    while IFS= read -r name; do unset "$name" 2> /dev/null; done < <(compgen -e)
    while read -r _ _ name; do unset -f "$name"; done < <(declare -Fx)
    for entry in "${campaign_env[@]}"; do export "${entry?}"; done
    export HOME=$campaign_dir INPUT_DIR=$campaign_dir/campaign OUTPUT_DIR=$campaign_dir/out
    export CAMPAIGN_WORK_DIR=$campaign_dir/b TMPDIR=$campaign_dir/tmp
    export TIMEOUT_MINUTES=$minutes HIP_VISIBLE_DEVICES=$target_devices
    exec "$python_bin" -I -B "$reaper" "$root_dir/$label.ended" "$@"
  )
}
wait_for() {
  local code
  while :; do
    wait "$1"
    code=$?
    kill -0 "$1" 2> /dev/null || return "$code"
  done
}
remove_tree() {
  chmod -R u+w -- "$1" 2> /dev/null
  rm -rf -- "$1"
}

interrupted=''
trap 'interrupted=1' TERM INT HUP
exit_code=0 stop='' stop_log=''
minutes=$(slot_minutes)
((${minutes%.*} > 0)) || stop="the node's time ran out"
if [[ $mode == campaign && -z $stop ]] && ((${#indices[@]} > 1)); then
  run_target "${campaign_dirs[0]}" "$all_devices" "$minutes" bootstrap \
    "$bash_bin" "${campaign_dirs[0]}/campaign/entrypoint.sh" bootstrap > "$root_dir/bootstrap.log" 2>&1 || exit_code=$?
  if [[ ! -f $root_dir/bootstrap.ended ]]; then
    stop="the processes of the node's shared install could not be shown to have ended"
    ((exit_code)) || exit_code=1
  fi
  if ((exit_code)); then
    stop=${stop:-"the node's shared install failed (exit $exit_code)"} stop_log=$root_dir/bootstrap.log
  fi
  minutes=$(slot_minutes)
  ((${minutes%.*} > 0)) || stop=${stop:-"the node's time ran out"}
fi
[[ -n $interrupted ]] && stop=${stop:-"the runner was stopped"}

pids=()
if [[ -z $stop ]]; then
  for slot in "${!indices[@]}"; do
    index=${indices[slot]} campaign_dir=${campaign_dirs[slot]}
    command=("$bash_bin" "$campaign_dir/campaign/entrypoint.sh")
    if [[ $mode == probe ]]; then
      command=("$python_bin" -I -B "$campaign_dir/pod/probe.py" "$campaign_dir/out/probe.json"
        "shepherd-probe-$index-${state_dir##*/}" "${probe_paths[@]}")
    fi
    printf '%s %s\n' "$index" "$campaign_dir" >> "$campaign_dirs_file" || die "cannot record target $index"
    run_target "$campaign_dir" "${devices[slot]}" "$minutes" "$index" "${command[@]}" \
      > >(prefix_logs "$index") 2>&1 &
    pids[slot]=$!
  done
fi

collect_files=()
[[ $mode == probe ]] && collect_files=(--files probe.json)
for slot in "${!indices[@]}"; do
  index=${indices[slot]} campaign_dir=${campaign_dirs[slot]}
  if [[ -n ${pids[slot]:-} ]]; then
    code=0
    wait_for "${pids[slot]}" || code=$?
    ((exit_code)) || exit_code=$code
    if [[ ! -f $root_dir/$index.ended ]]; then
      echo "run.sh: the processes of target $index could not be shown to have ended" >&2
      ((exit_code)) || exit_code=1
    fi
    "$python_bin" -I -B "$collector" collect --from "$campaign_dir/out" --to "$(artifact_dir "$index")" \
      --checkpoint-to "$checkpoint_dir/$index" "${collect_files[@]}" > /dev/null || { ((exit_code)) || exit_code=1; }
  else
    "$python_bin" -I -B "$collector" unstarted --spec "$(spec_path "$index")" --main-sha "$main_sha" \
      --reason "target $index was not started: $stop" --log "$stop_log" --to "$(artifact_dir "$index")"
    ((exit_code)) || exit_code=1
  fi
  id=$("$python_bin" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["id"])' "$(spec_path "$index")")
  [[ $id =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] && remove_tree "$TASK_PARENT/$id"
  remove_tree "$campaign_dir"
done
remove_tree "$targets_dir"
exit "$exit_code"
