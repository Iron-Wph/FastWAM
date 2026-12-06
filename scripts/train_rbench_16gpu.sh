#!/usr/bin/env bash
set -euo pipefail

# RBENCH_DATA_ROOT holds the LeRobot task directories.
# RBENCH_FASTWAM_ARTIFACTS holds dataset_stats.json and text/.
# Set RBENCH_ACTION_DIT_PATH and DIFFSYNTH_MODEL_BASE_PATH to local model assets.
# For two 8-GPU nodes, use NNODES=2 GPUS_PER_NODE=8 and a common MASTER_ADDR and RUN_ID.

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

check_environment() {
  "$python_bin" - "$expected_gpus" <<'PY'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import re
import sys

import torch
from packaging.specifiers import SpecifierSet

pins = dict(re.findall(r'^\s*"([\w-]+)==([^"]+)",?\s*$', Path("pyproject.toml").read_text(), re.M))
assert all(name in pins for name in ("torch", "torchvision", "accelerate", "deepspeed"))
mismatches = []
for name, expected in pins.items():
    try:
        actual = torch.__version__ if name == "torch" else version(name)
    except PackageNotFoundError:
        actual = "missing"
    if actual == "missing" or not SpecifierSet(f"=={expected}").contains(actual):
        mismatches.append(name)
        print(f"{name}: installed {actual}; upstream {expected}")
visible = torch.cuda.device_count()
print(f"Python {sys.version.split()[0]}, torch CUDA {torch.version.cuda}, visible GPUs {visible}")
if torch.cuda.is_available():
    print(f"NCCL {torch.cuda.nccl.version()}, BF16 {torch.cuda.is_bf16_supported()}")
    for i in range(visible):
        gpu = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {gpu.name}, {gpu.total_memory / 2**30:.1f} GiB")
if mismatches:
    raise SystemExit("Environment differs from upstream pyproject.toml.")
if visible != int(sys.argv[1]) or not torch.cuda.is_bf16_supported():
    raise SystemExit(f"Expected {sys.argv[1]} visible BF16-capable GPUs on this node.")
import accelerate
import deepspeed
print(f"Imported Accelerate {accelerate.__version__} and DeepSpeed {deepspeed.__version__}.")
PY
}

mode="${1:-start}"
if [[ $# -gt 1 || ! "$mode" =~ ^(start|--check-env|--dry-run)$ ]]; then
  echo "Usage: $0 [--check-env|--dry-run]" >&2
  exit 2
fi
nodes="${NNODES:-1}"
rank="${NODE_RANK:-0}"
expected_gpus="${GPUS_PER_NODE:-16}"
if [[ ! "$nodes" =~ ^[1-9][0-9]*$ || ! "$rank" =~ ^(0|[1-9][0-9]*)$ || ! "$expected_gpus" =~ ^[1-9][0-9]*$ ]]; then
  echo "Set NNODES and GPUS_PER_NODE to positive integers and NODE_RANK to a nonnegative integer." >&2
  exit 2
fi
if (( nodes * expected_gpus != 16 || rank >= nodes )); then
  echo "Expected 16 GPUs in total and NODE_RANK below NNODES." >&2
  exit 2
fi

if [[ "$mode" != --dry-run ]]; then
  python_bin="$(command -v "${FASTWAM_PYTHON:-python}")"
fi
if [[ "$mode" == --check-env ]]; then
  check_environment
  exit
fi

run_id="${RUN_ID:-}"
master="${MASTER_ADDR:-127.0.0.1}"
port="${MASTER_PORT:-29500}"
if (( nodes > 1 )); then
  : "${MASTER_ADDR:?Set MASTER_ADDR to the rank-0 node IP reachable from all nodes.}"
  : "${RUN_ID:?Use the same RUN_ID on every node.}"
fi
run_id="${run_id:-$(date -u +%Y%m%d-%H%M%S)}"
if [[ ! "$run_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ || ! "$port" =~ ^[1-9][0-9]*$ ]] || (( port > 65535 )); then
  echo "Invalid RUN_ID or MASTER_PORT." >&2
  exit 2
fi
session="rbench-fastwam-${run_id}-n${rank}"
output="$repo_root/runs/rbench_official/$run_id"
launcher=(bash scripts/train_zero1.sh "$expected_gpus" task=rbench_official "output_dir=$output")
if [[ "$mode" == --dry-run ]]; then
  printf 'tmux session=%s nodes=%s rank=%s GPUs/node=%s world_size=16 master=%s:%s\n' \
    "$session" "$nodes" "$rank" "$expected_gpus" "$master" "$port"
  printf '%q ' "${launcher[@]}"
  printf '\n'
  exit
fi

for variable in RBENCH_DATA_ROOT RBENCH_FASTWAM_ARTIFACTS RBENCH_ACTION_DIT_PATH DIFFSYNTH_MODEL_BASE_PATH; do
  if [[ -z "${!variable:-}" ]]; then
    echo "Set $variable before starting training." >&2
    exit 2
  fi
done

check_environment
if tmux has-session -t "=$session" 2>/dev/null; then
  echo "tmux session already exists: $session" >&2
  exit 1
fi
mkdir -p "$output"
environment=(
  "PATH=$(dirname "$python_bin"):$PATH"
  "PYTHONPATH=$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
  "DIFFSYNTH_MODEL_BASE_PATH=${DIFFSYNTH_MODEL_BASE_PATH}"
  "DIFFSYNTH_SKIP_DOWNLOAD=true"
  "HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$RBENCH_FASTWAM_ARTIFACTS/hf/datasets}"
  "RBENCH_DATA_ROOT=$RBENCH_DATA_ROOT"
  "RBENCH_FASTWAM_ARTIFACTS=$RBENCH_FASTWAM_ARTIFACTS"
  "RBENCH_ACTION_DIT_PATH=$RBENCH_ACTION_DIT_PATH"
  "NNODES=$nodes" "NODE_RANK=$rank" "MASTER_ADDR=$master" "MASTER_PORT=$port" "RUN_ID=$run_id"
)
for variable in CUDA_VISIBLE_DEVICES NCCL_SOCKET_IFNAME TORCHINDUCTOR_COMPILE_THREADS; do
  if [[ -n "${!variable+x}" ]]; then
    environment+=("$variable=${!variable}")
  fi
done
printf -v launch_line '%q ' env "${environment[@]}" "${launcher[@]}"
printf -v log_path '%q' "$output/node-${rank}.log"
tmux new-session -d -s "$session" -c "$repo_root" bash -c "set -o pipefail; ${launch_line} 2>&1 | tee -a $log_path"
echo "tmux session: $session"
echo "Node log: $output/node-${rank}.log"
