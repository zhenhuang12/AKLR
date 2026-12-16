#!/usr/bin/env bash
set -uo pipefail
umask 077

WORKER_UID=65534
LOG_TAIL_BYTES=20000
OUTPUT_MAX_BYTES=$((16 << 20))
READ_SECONDS=60

die() {
  echo "run.sh: $*" >&2
  exit 1
}

allowed_name() {
  local name=$1
  [[ $name =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || return 1
  [[ ${name^^} =~ KEY|TOKEN|SECRET|PASSW|CREDENTIAL|AUTH|COOKIE|PRIVATE ]] && return 1
  case $name in
    PATH | LD_LIBRARY_PATH | LANG | LANGUAGE | TZ | TERM | MAX_JOBS | GPU_ARCHS | CUDA_VISIBLE_DEVICES) return 0 ;;
    PYTHONPATH | PYTHONUNBUFFERED | PYTHONIOENCODING | PYTHONDONTWRITEBYTECODE) return 0 ;;
    VIRTUAL_ENV | CONDA_PREFIX | CONDA_DEFAULT_ENV | CPATH | LIBRARY_PATH | PKG_CONFIG_PATH | CMAKE_PREFIX_PATH) return 0 ;;
    CC | CXX | LC_* | HSA_* | HIP_* | ROCM_* | ROCR_* | HCC_* | AMD_* | MIOPEN_* | RCCL_* | NCCL_*) return 0 ;;
    AITER_* | TORCH_* | PYTORCH_* | TRITON_* | SGLANG_* | VLLM_* | OMP_*) return 0 ;;
    HTTP_PROXY | HTTPS_PROXY | NO_PROXY | http_proxy | https_proxy | no_proxy) return 0 ;;
    SSL_CERT_FILE | SSL_CERT_DIR | REQUESTS_CA_BUNDLE | CURL_CA_BUNDLE) return 0 ;;
  esac
  return 1
}

shepherd_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P) || die "no /root/shepherd"
cd "$shepherd_dir" || die "cannot enter $shepherd_dir"
pod_dir=$shepherd_dir/scripts/workload/pod
campaign_pod_dir=$shepherd_dir/scripts/campaign/pod
profiler_dir=$shepherd_dir/scripts/profiler
staging_dir=$shepherd_dir/campaign
out_dir=$staging_dir/out
uid_file=$shepherd_dir/uid
rm -f "$uid_file"

[[ $(id -u) == 0 ]] || die "runs as root"
rm -rf "$out_dir"
mkdir -p "$out_dir" || die "no $out_dir"

setpriv_bin=$(command -v setpriv) || die "the image has no setpriv"
timeout_bin=$(command -v timeout) || die "the image has no timeout"
python_bin=$(command -v python3) || die "the image has no python3"
reaper=$campaign_pod_dir/reap.py
reader=$campaign_pod_dir/read_output.py
for file in "$pod_dir/run_workload.py" "$reaper" "$reader"; do
  [[ -f $file ]] || die "${file#"$shepherd_dir"/} is missing"
done
[[ -d $profiler_dir ]] || die "scripts/profiler is missing"
for name in spec.json execution.json container.env; do
  [[ -f $staging_dir/$name && ! -L $staging_dir/$name ]] || die "campaign/$name is missing"
done
mapfile -t artifact_names < <("$python_bin" -I -B "$pod_dir/run_workload.py" --artifact-names)
((${#artifact_names[@]})) || die "run_workload.py names no file a stage returns"
gpus=$("$python_bin" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["gpus"])' "$staging_dir/spec.json") ||
  die "campaign/spec.json names no gpus"
[[ $gpus =~ ^[1-9][0-9]*$ ]] || die "campaign/spec.json's gpus '${gpus:0:20}' is not a whole number"
gpu_count=$(find /dev/dri -name 'renderD*' 2> /dev/null | wc -l)
((gpu_count >= gpus)) || die "the pod has $gpu_count GPUs, not the $gpus the workload needs"

declare -A pod_env=()
while IFS= read -r name; do
  pod_env[$name]=${!name}
done < <(compgen -e)
image_environ=${SHEPHERD_IMAGE_ENVIRON:-/proc/1/environ}
if [[ -r $image_environ ]]; then
  while IFS= read -r -d '' entry; do
    [[ $entry == ?*=* ]] && pod_env[${entry%%=*}]=${entry#*=}
  done < "$image_environ"
fi
worker_env=()
for name in "${!pod_env[@]}"; do
  if allowed_name "$name"; then worker_env+=("$name=${pod_env[$name]}"); fi
done
pod_minutes=''
while IFS= read -r line || [[ -n $line ]]; do
  [[ $line == *=* ]] || continue
  [[ ${line%%=*} =~ ^[A-Z][A-Z0-9_]*$ ]] || die "campaign/container.env names a variable no workload takes"
  [[ ${line%%=*} == TIMEOUT_MINUTES ]] && pod_minutes=${line#*=}
  worker_env+=("$line")
done < "$staging_dir/container.env"
[[ $pod_minutes =~ ^[1-9][0-9]*$ ]] || die "campaign/container.env gives no TIMEOUT_MINUTES in whole minutes"
worker_env+=("SGLANG_SET_CPU_AFFINITY=0")

device_group_ids=$WORKER_UID$(find /dev/kfd /dev/dri -type c -printf '%G\n' 2> /dev/null | sort -u | awk '$1 != 0 { printf ",%s", $1 }')
setpriv_args=("--reuid=$WORKER_UID" "--regid=$WORKER_UID" "--groups=$device_group_ids")
setpriv_args+=(--bounding-set=-all --inh-caps=-all --no-new-privs)

run_dropped() {
  local name entry
  cd / || exit 1
  while IFS= read -r name; do unset "$name" 2> /dev/null; done < <(compgen -e)
  while read -r _ _ name; do unset -f "$name"; done < <(declare -Fx)
  for entry in "${worker_env[@]}" "${extra_env[@]}"; do export "${entry?}"; done
  exec "${supervisor[@]}" "$setpriv_bin" "${setpriv_args[@]}" "$@"
}

extra_env=() supervisor=()
effective_uid=$(run_dropped id -u 2> /dev/null)
[[ $effective_uid == "$WORKER_UID" ]] || die "setpriv gave uid '${effective_uid:0:20}', not $WORKER_UID"
if ! { printf '%s\n' "$effective_uid" > "$uid_file.new" && chmod 600 "$uid_file.new" && mv -f "$uid_file.new" "$uid_file"; }; then
  die "could not write $uid_file"
fi

work_dir=$(mktemp -d "${TMPDIR:-/tmp}/shepherd-workload.XXXXXX") || die "no directory for the workload"
root_dir=$(mktemp -d "${TMPDIR:-/tmp}/shepherd-root.XXXXXX") || die "no directory for the workload's log"
if ! { mkdir -p "$work_dir/input" "$work_dir/pod" "$work_dir/out" "$work_dir/w/home" "$work_dir/w/tmp" &&
  cp "$staging_dir/spec.json" "$staging_dir/execution.json" "$work_dir/input/" &&
  cp "$pod_dir/run_workload.py" "$work_dir/pod/" &&
  cp -r "$profiler_dir" "$work_dir/profiler_scripts"; }; then
  die "could not prepare the workload's directory"
fi
chown -R "$WORKER_UID:$WORKER_UID" "$work_dir" || die "could not give the workload its directory"

log=$root_dir/workload.log
extra_env=(
  "HOME=$work_dir/w/home" "INPUT_DIR=$work_dir/input" "OUTPUT_DIR=$work_dir/out" "WORK_DIR=$work_dir/w"
  "PROFILER_SCRIPTS=$work_dir/profiler_scripts" "TMPDIR=$work_dir/w/tmp"
)
supervisor=("$python_bin" -I -B "$reaper" "$root_dir/worker.ended")
(run_dropped "$timeout_bin" -k 120s "${pod_minutes}m" "$python_bin" -B "$work_dir/pod/run_workload.py") 2>&1 |
  tee "$log"
exit_code=${PIPESTATUS[0]}
if [[ ! -f $root_dir/worker.ended ]]; then
  echo "run.sh: the worker's processes could not be shown to have ended" >&2
  ((exit_code)) || exit_code=1
fi
((exit_code == 124)) && echo "run.sh: the worker ran past its ${pod_minutes} minutes" >&2

reader_args=("$setpriv_bin" "--reuid=$WORKER_UID" "--regid=$WORKER_UID" --clear-groups)
reader_args+=(--bounding-set=-all --inh-caps=-all --no-new-privs)
for name in "${artifact_names[@]}"; do
  [[ $name =~ ^[a-z0-9_]+\.[a-z]+$ ]] || die "run_workload.py names '${name:0:40}', not a file name"
  if env -i "PATH=$PATH" "$timeout_bin" "$READ_SECONDS" "${reader_args[@]}" "$python_bin" -I - \
    "$work_dir/out/$name" "$OUTPUT_MAX_BYTES" < "$reader" > "$out_dir/$name.part" 2> /dev/null &&
    (($(stat -c %s "$out_dir/$name.part") <= OUTPUT_MAX_BYTES)); then
    mv -f "$out_dir/$name.part" "$out_dir/$name"
  else
    rm -f "$out_dir/$name.part"
  fi
done
if [[ ! -f $out_dir/result.json ]]; then
  "$python_bin" -I - "$staging_dir/spec.json" "$exit_code" > "$out_dir/result.json" << 'PY'
import json
import sys

spec = json.load(open(sys.argv[1]))
fields = ("id", "issue", "slug", "stage", "suite", "model", "framework", "branch")
result = {name: spec.get(name) for name in fields}
error = f"the worker exited {sys.argv[2]} and returned no result.json"
print(json.dumps({**result, "status": "failed", "error": error, "files": []}))
PY
  ((exit_code)) || exit_code=1
fi
[[ -f $out_dir/log_tail.txt ]] || tail -c "$LOG_TAIL_BYTES" "$log" > "$out_dir/log_tail.txt"
exit "$exit_code"
