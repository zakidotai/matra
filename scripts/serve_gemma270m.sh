#!/bin/bash
# Serve google/gemma-3-270m-it the same way cemcat does.
# cemcat/scripts/benchmark_mineralogy_cls.py maps gemma3-270m to gemma_cu128
# (vLLM 0.11.2, CUDA 12.8). gemma4_vllm is CUDA 13 and will not start on these A100s.
# Text-only: do not pass --limit-mm-per-prompt.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source /scratch4/mshiel10/mzaki4/vision/peer/scripts/rockfish_env.sh

BASE_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
unset LD_LIBRARY_PATH

ENV_PREFIX="${GEMMA_VLLM_ENV:-${SCRATCH_ENV_ROOT:-/scratch4/mshiel10/mzaki4/envs}/gemma_cu128}"
PORT="${VLLM_PORT:-8000}"
MODEL_ID="${GEMMA_MODEL_ID:-google/gemma-3-270m-it}"
LOG_DIR="${SCRIPT_DIR}/../matra_data/slurm"
mkdir -p "${LOG_DIR}" "${TMPDIR:-/tmp}"

if [[ ! -x "${ENV_PREFIX}/bin/vllm" ]]; then
  echo "vLLM not found at ${ENV_PREFIX}/bin/vllm" >&2
  exit 1
fi

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Same as cemcat/scripts/run_ner_benchmark.sh: conda libstdc++ before the gcc module.
export LD_LIBRARY_PATH="${ENV_PREFIX}/lib${BASE_LD_LIBRARY_PATH:+:${BASE_LD_LIBRARY_PATH}}"

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  mapfile -t FREE_GPUS < <(
    nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader,nounits 2>/dev/null |
      awk -F', ' '$1 ~ /^[0-9]+$/ && $2 ~ /^[0-9]+/ && $3 ~ /^[0-9]+/ {
        free = $2 - $3; if (free >= 4096) print $1, free
      }' |
      sort -k2 -nr | awk '{print $1}'
  )
  if [[ ${#FREE_GPUS[@]} -eq 0 ]]; then
    echo "No GPU with >= 4 GiB free" >&2
    nvidia-smi >&2 || true
    exit 1
  fi
  export CUDA_VISIBLE_DEVICES="${FREE_GPUS[0]}"
fi

SERVE_LOG="${LOG_DIR}/serve_gemma270m_$(hostname -s).log"
echo "Model:   ${MODEL_ID}"
echo "GPUs:    ${CUDA_VISIBLE_DEVICES}"
echo "Env:     ${ENV_PREFIX}"
echo "Port:    ${PORT}"
echo "HF_HOME: ${HF_HOME}"
echo "Log:     ${SERVE_LOG}"

CMD=(
  "${ENV_PREFIX}/bin/vllm" serve "${MODEL_ID}"
  --port "${PORT}"
  --tensor-parallel-size 1
  --max-model-len "${MAX_MODEL_LEN:-16384}"
  --gpu-memory-utilization 0.90
)

if [[ "${1:-}" == "--background" ]]; then
  "${CMD[@]}" > "${SERVE_LOG}" 2>&1 &
  echo $! > "${LOG_DIR}/serve_gemma270m.pid"
  echo "Started PID $(cat "${LOG_DIR}/serve_gemma270m.pid")"
  deadline=$(( SECONDS + ${VLLM_STARTUP_TIMEOUT:-1800} ))
  while (( SECONDS < deadline )); do
    if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      echo "Server ready on port ${PORT}"
      curl -sf "http://127.0.0.1:${PORT}/v1/models"
      echo
      exit 0
    fi
    if ! kill -0 "$(cat "${LOG_DIR}/serve_gemma270m.pid")" 2>/dev/null; then
      echo "Server exited. Tail of ${SERVE_LOG}:" >&2
      tail -n 60 "${SERVE_LOG}" >&2
      exit 1
    fi
    sleep 5
  done
  echo "Timed out waiting for server on port ${PORT}" >&2
  tail -n 40 "${SERVE_LOG}" >&2
  exit 1
fi

"${CMD[@]}" 2>&1 | tee "${SERVE_LOG}"
