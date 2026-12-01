#!/bin/bash
# =============================================================================
# One-time setup on a fresh Linux GPU machine without Slurm (e.g. a Runpod pod).
# Creates .venv (Python 3.13, as the course wheels require), installs the course dependencies + PyYAML,
# and runs the sanity checks.
#
#   bash setup_runpod.sh
#
# Then:  LOCAL=1 bash smoke_multilevel.sh          (pipeline test, a few minutes)
#        PARALLEL=<n> bash run_multilevel_local.sh  (the experiments)
# =============================================================================

set -e
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

[ -d .venv ] || uv venv --python 3.13
source .venv/bin/activate
uv pip install --find-links wheels "nes-py==9.0.1+cs224f26.4" "gym-super-mario-bros==9.1.0" "gymnasium==1.4.0" \
    "numpy==2.3.5" pillow pyyaml
uv pip install "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126

python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA not available: check the pod's CUDA version (needs a 12.6+ driver)"
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))
PY
python mario_env.py
python ddqn.py
python ml_levels.py

echo ""
CPUS=$(nproc)
if [ -r /sys/fs/cgroup/cpu.max ]; then read -r q p < /sys/fs/cgroup/cpu.max; [ "$q" != max ] && CPUS=$(( q / p )); fi
echo "Container: ${CPUS} CPU cores available (host has $(nproc)); host RAM $(free -g | awk '/Mem:/ {print $2}') GB"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "SETUP OK"
