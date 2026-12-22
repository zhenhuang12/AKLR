#!/usr/bin/env bash
# Prepare a GPU node's container for kernel campaigns, as harness/scripts/forge_task/README.md asks: the AITER baseline,
# AKLR, KernelForge and Claude Code in a venv over the image's packages, and the users that run them.
set -euo pipefail
TOOLS=/opt/aklr-kernel
CLAUDE_VERSION=2.1.317
# The automation, which is installed here, and the code that the campaigns clone.
AKLR=$PWD
CODE=$AKLR/$CODE_UNDER_WORK

retry() { for _ in 1 2; do "$@" && return; sleep 20; done; "$@"; }

apt_packages=()
command -v pkill > /dev/null || apt_packages+=(procps)
command -v setpriv > /dev/null || apt_packages+=(util-linux)
if ((${#apt_packages[@]})); then
  retry apt-get update -qq
  retry apt-get install -yqq "${apt_packages[@]}"
fi

mkdir -p "$TOOLS/review_guides"
image_triton=$(python3 -c 'import triton; print(triton.__version__)')
image_site=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
python3 -m venv "$TOOLS/venv"
venv_site=$("$TOOLS/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
echo "import site; site.addsitedir(\"$image_site\")" > "$venv_site/image.pth"
export PATH=$TOOLS/venv/bin:$PATH AITER_USE_SYSTEM_TRITON=1 GPU_ARCHS=gfx950
unset PYTHONHOME
aiter=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["aiter"])' "$CODE/stack.json")
retry pip install -q "amd-aiter @ git+https://github.com/ROCm/aiter.git@$aiter"
python - "$aiter" <<'CHECK'
import json, sys
from importlib.metadata import distribution
installed = json.loads(distribution("amd-aiter").read_text("direct_url.json"))["vcs_info"]["commit_id"]
assert installed == sys.argv[1], f"AITER is at {installed}"
CHECK
retry pip install -q -e "$AKLR" -e "$AKLR/harness/kernelforge" "ruff==0.15.12"
[[ $(python -c 'import triton; print(triton.__version__)') == "$image_triton" ]] ||
  { echo "the image's Triton $image_triton changed"; exit 1; }
python -m kernelforge.cli forge-loop --help > /dev/null
# The tools of the proof and the sanitizers that `aklr validate` runs.
retry bash .github/scripts/install_validation_deps.sh "$TOOLS/validation"

install_claude() { curl -fsSL https://claude.ai/install.sh | HOME=$TOOLS/claude bash -s "$CLAUDE_VERSION"; }
retry install_claude
ln -sf "$(readlink -f "$TOOLS/claude/.local/bin/claude")" /usr/local/bin/claude

flydsl=v$(python -c 'import flydsl; print(flydsl.__version__)')
cp harness/skills/kernel-optimization-book/flydsl/guides.md "$TOOLS/review_guides/"
retry curl -sSfL "https://raw.githubusercontent.com/ROCm/FlyDSL/$flydsl/.claude/skills/kernel-code-cleanup/SKILL.md" \
  -o "$TOOLS/review_guides/flydsl_code_cleanup.md"

# One pair of users for each target a node can hold, with the groups that own the GPU devices.
gpu_groups=()
for device in /dev/kfd /dev/dri/renderD*; do
  group=$(stat -c %g "$device")
  getent group "$group" > /dev/null || groupadd --gid "$group" "gpu-$group"
  gpu_groups+=("$group")
done
for index in {0..7}; do
  for role in agent validator; do
    useradd --no-create-home --groups "$(IFS=,; echo "${gpu_groups[*]}")" "kernel-$role-$index"
  done
done
chmod -R a+rX "$TOOLS" "$AKLR"
# The checkout belongs to the runner's user, and the campaigns' users clone it.
git config --system --add safe.directory "$CODE"
git config --system --add safe.directory "$CODE/.git"

{
  echo "AITER_USE_SYSTEM_TRITON=1"
  echo "VIRTUAL_ENV=$TOOLS/venv"
} >> "$GITHUB_ENV"
printf '%s\n' "$TOOLS/validation/bin" "$TOOLS/venv/bin" >> "$GITHUB_PATH"
