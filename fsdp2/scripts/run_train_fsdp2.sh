#!/usr/bin/env bash
set -euo pipefail

project_root="${PROJ_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
fsdp2_root="${project_root}/openpi_musa_patch/fsdp2"
patch_root="${project_root}/openpi_musa_patch"
python_bin="${VENV_PY:-${patch_root}/.venv/bin/python}"
timestamp="$(date +%Y%m%d_%H%M%S)"
log="${fsdp2_root}/logs/train_${timestamp}.log"

export PYTHONPATH="${project_root}:${project_root}/src"
export WANDB_DISABLED=true TORCH_MCCL_ENABLE_MONITORING=0 TORCHADA_FORCE_CUDA_AVAILABLE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export OPENPI_OPTIMIZE="${OPENPI_OPTIMIZE:-0}"
export FSDP2_SKIP_CHECKPOINT="${FSDP2_SKIP_CHECKPOINT:-1}"
export TORCHINDUCTOR_CACHE_DIR="${fsdp2_root}/cache/inductor"
export TRITON_CACHE_DIR="${fsdp2_root}/cache/triton"
export TORCH_EXTENSIONS_DIR="${fsdp2_root}/cache/extensions"

mkdir -p "${fsdp2_root}/logs" "${fsdp2_root}/cache" "${fsdp2_root}/checkpoints" \
    "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}"
cd "${project_root}"

setsid nohup "${python_bin}" -m torch.distributed.run \
    --standalone --nnodes=1 --nproc_per_node="${NPROC:-8}" \
    openpi_musa_patch/fsdp2/scripts/train_pytorch_fsdp2.py pi05_libero \
    --exp-name "${EXP_NAME:-fsdp2_smoke}" \
    --batch-size "${BATCH_SIZE:-512}" \
    --pytorch-weight-path "${WEIGHT_PATH:-/workspace/models/pi05_libero_base}" \
    --num-train-steps "${NUM_STEPS:-2}" \
    --log-interval "${LOG_INTERVAL:-1}" \
    --checkpoint-base-dir "${fsdp2_root}/checkpoints" \
    --no-wandb-enabled > "${log}" 2>&1 < /dev/null &

echo "FSDP2 training launched -> log: ${log}"
