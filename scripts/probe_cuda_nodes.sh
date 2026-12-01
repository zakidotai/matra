#!/usr/bin/env bash
# Submit a 5-minute CUDA probe to specific GPU nodes (from scan_gpu_nodes.sh).
# Usage: bash scripts/probe_cuda_nodes.sh gpu03 icgpu05 ...
set -euo pipefail

SBATCH="${MATRA_SBATCH:-/cm/shared/apps/slurm/current/bin/sbatch}"
EXTRACT_PY="${MATRA_EXTRACT_PYTHON:-/scratch4/mshiel10/mzaki4/envs/matskraft/bin/python}"
ACCOUNT="${MATRA_SLURM_ACCOUNT:-mshiel10_gpu}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="${MATRA_DATA_DIR:-$ROOT/matra_data}/slurm/cuda_probe"
mkdir -p "$OUT_DIR"

partition_for() {
  case "$1" in
    icgpu*) echo ica100 ;;
    gpu*) echo a100 ;;
    l*) echo l40s ;;
    *) echo a100 ;;
  esac
}

if [[ $# -eq 0 ]]; then
  echo "usage: $0 node [node ...]" >&2
  exit 2
fi

for node in "$@"; do
  part=$(partition_for "$node")
  script="$OUT_DIR/probe_${node}.sbatch"
  cat > "$script" <<EOF
#!/bin/bash
#SBATCH --job-name=cuda_probe_${node}
#SBATCH --time=0-00:05
#SBATCH --partition=${part}
#SBATCH --nodes=1
#SBATCH --nodelist=${node}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --account=${ACCOUNT}
#SBATCH --output=${OUT_DIR}/%x.%j.out
#SBATCH --error=${OUT_DIR}/%x.%j.err

set +e
echo "host=\$(hostname) date=\$(date) job=\$SLURM_JOB_ID CUDA_VISIBLE_DEVICES=\$CUDA_VISIBLE_DEVICES"
echo "--- nvidia-smi ---"
nvidia-smi
echo "--- torch ---"
"${EXTRACT_PY}" - <<'PY'
import os, traceback
print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"))
try:
    import torch
    print("torch", torch.__version__)
    print("cuda_available", torch.cuda.is_available())
    print("device_count", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("name", torch.cuda.get_device_name(0))
        x = torch.zeros(1, device="cuda")
        print("alloc_ok", x.device)
except Exception as e:
    traceback.print_exc()
    print("ERROR", type(e).__name__, e)
PY
echo "done \$(date)"
EOF
  chmod +x "$script"
  echo -n "${node} (${part}): "
  "$SBATCH" "$script"
done
