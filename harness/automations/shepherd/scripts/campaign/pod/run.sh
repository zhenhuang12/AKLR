#!/usr/bin/env bash
# Run one checked campaign on this GPU node as UID 65534, then take what it returned into <staging>/out.
# Usage: run.sh <staging>, where <staging> holds the spec.json and container.env that manager.py check wrote.
set -uo pipefail
umask 077

CAMPAIGN_UID=65534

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
  esac
  return 1
}

(($# == 1)) || die "usage: run.sh <staging>"
staging_dir=$(cd "$1" && pwd -P) || die "no staging directory $1"
campaign_scripts=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P) || die "no campaign scripts"
pod_dir=$campaign_scripts/pod
runtime_dir=$campaign_scripts/runtime
out_dir=$staging_dir/out

[[ $(id -u) == 0 ]] || die "runs as root"
rm -rf "$out_dir"

setpriv_bin=$(command -v setpriv) || die "the image has no setpriv"
bash_bin=$(command -v bash) || die "the image has no bash"
python_bin=$(command -v python3) || die "the image has no python3"
[[ -n ${ANTHROPIC_API_KEY:-} && -n ${ANTHROPIC_BASE_URL:-} ]] ||
  die "ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL are not set"
spec=$staging_dir/spec.json
[[ -f $spec && -f $staging_dir/container.env ]] || die "$staging_dir has no spec.json and container.env"
minutes='' gpus='' container_env=()
while IFS= read -r line || [[ -n $line ]]; do
  [[ $line == *=* ]] || continue
  [[ ${line%%=*} =~ ^[A-Z][A-Z0-9_]*$ ]] || die "container.env names a variable no campaign takes"
  [[ ${line%%=*} == TIMEOUT_MINUTES ]] && minutes=${line#*=}
  [[ ${line%%=*} == POD_GPUS ]] && gpus=${line#*=}
  container_env+=("$line")
done < "$staging_dir/container.env"
[[ $minutes =~ ^[1-9][0-9]*$ ]] || die "container.env gives no TIMEOUT_MINUTES in whole minutes"
[[ $gpus =~ ^[1-9][0-9]*$ ]] || die "container.env gives no POD_GPUS in whole GPUs"
gpu_count=$(find /dev/dri -name 'renderD*' 2> /dev/null | wc -l)
((gpu_count >= gpus)) || die "the node has $gpu_count GPUs, fewer than the $gpus the target runs on"

declare -A node_env=()
while IFS= read -r name; do
  node_env[$name]=${!name}
done < <(compgen -e)
image_environ=${SHEPHERD_IMAGE_ENVIRON:-/proc/1/environ}
if [[ -r $image_environ ]]; then
  while IFS= read -r -d '' entry; do
    [[ $entry == ?*=* ]] && node_env[${entry%%=*}]=${entry#*=}
  done < "$image_environ"
fi
campaign_env=()
for name in "${!node_env[@]}"; do
  if allowed_name "$name"; then campaign_env+=("$name=${node_env[$name]}"); fi
done
campaign_env+=(
  "${container_env[@]}"
  "HIP_VISIBLE_DEVICES=$(seq -s, 0 $((gpus - 1)))"
  "ANTHROPIC_API_KEY=$ANTHROPIC_API_KEY"
  "ANTHROPIC_BASE_URL=$ANTHROPIC_BASE_URL"
)

device_group_ids=$CAMPAIGN_UID$(find /dev/kfd /dev/dri -type c -printf '%G\n' 2> /dev/null | sort -u | awk '$1 != 0 { printf ",%s", $1 }')
setpriv_args=("--reuid=$CAMPAIGN_UID" "--regid=$CAMPAIGN_UID" "--groups=$device_group_ids")
setpriv_args+=(--bounding-set=-all --inh-caps=-all --no-new-privs)

run_dropped() {
  local name entry
  cd / || exit 1
  while IFS= read -r name; do unset "$name" 2> /dev/null; done < <(compgen -e)
  while read -r _ _ name; do unset -f "$name"; done < <(declare -Fx)
  for entry in "${campaign_env[@]}" "${extra_env[@]}"; do export "${entry?}"; done
  exec "${supervisor[@]}" "$setpriv_bin" "${setpriv_args[@]}" "$@"
}

extra_env=() supervisor=()
effective_uid=$(run_dropped id -u 2> /dev/null)
[[ $effective_uid == "$CAMPAIGN_UID" ]] || die "setpriv gave uid '${effective_uid:0:20}', not $CAMPAIGN_UID"

work_dir=$(mktemp -d "${TMPDIR:-/tmp}/shepherd-campaign.XXXXXX") || die "no directory for the campaign"
root_dir=$(mktemp -d "${TMPDIR:-/tmp}/shepherd-root.XXXXXX") || die "no directory for the campaign's end marker"
if ! { mkdir -p "$work_dir/campaign" "$work_dir/pod" "$work_dir/out" &&
  cp -r "$runtime_dir/." "$work_dir/campaign/" &&
  cp "$pod_dir/result.py" "$pod_dir/reap.py" "$work_dir/pod/" &&
  cp "$spec" "$work_dir/campaign/spec.json"; }; then
  die "could not prepare the campaign"
fi
chown -R "$CAMPAIGN_UID:$CAMPAIGN_UID" "$work_dir" || die "could not give the campaign its directory"

exit_code=0
(
  extra_env=("HOME=$work_dir" "INPUT_DIR=$work_dir/campaign" "OUTPUT_DIR=$work_dir/out")
  extra_env+=("CAMPAIGN_WORK_DIR=$work_dir/b" "TIMEOUT_MINUTES=$minutes")
  supervisor=("$python_bin" -I -B "$pod_dir/reap.py" "$root_dir/campaign.ended")
  run_dropped "$bash_bin" "$work_dir/campaign/entrypoint.sh"
) || exit_code=$?
if [[ ! -f $root_dir/campaign.ended ]]; then
  echo "run.sh: the campaign's processes could not be shown to have ended" >&2
  ((exit_code)) || exit_code=1
fi
cd / || die "cannot leave the campaign"
"$python_bin" -I -B "$pod_dir/collect_outputs.py" collect --uid "$CAMPAIGN_UID" \
  --from "$work_dir/out" --to "$out_dir" || { ((exit_code)) || exit_code=1; }
exit "$exit_code"
