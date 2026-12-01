#!/usr/bin/env bash
set -euo pipefail

project_root="${PROJ_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
patch_root="${project_root}/openpi_musa_patch"
python_bin="${VENV_PY:-${patch_root}/.venv/bin/python}"
timestamp="$(date +%Y%m%d_%H%M%S)"
run_name="${EXP_NAME:-accuracy_${timestamp}}"
run_dir="${ACCURACY_DIR:-${patch_root}/accuracy/${run_name}}"
log="${run_dir}/train.log"

export PYTHONPATH="${project_root}/src"
export WANDB_DISABLED=true TORCH_MCCL_ENABLE_MONITORING=0 TORCHADA_FORCE_CUDA_AVAILABLE=1
export ENABLE_INTRA_NODE_COMM="${ENABLE_INTRA_NODE_COMM:-1}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export OPENPI_OPTIMIZE="${OPENPI_OPTIMIZE:-1}"
export OPENPI_SKIP_CHECKPOINT="${OPENPI_SKIP_CHECKPOINT:-1}"
export LOSS_CSV="${LOSS_CSV:-${run_dir}/loss.csv}"
export TORCHINDUCTOR_CACHE_DIR="${patch_root}/cache/inductor"
export TRITON_CACHE_DIR="${patch_root}/cache/triton"
export TORCH_EXTENSIONS_DIR="${patch_root}/cache/extensions"

mkdir -p "${run_dir}" "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}"
cd "${project_root}"

setsid nohup "${python_bin}" -m torch.distributed.run \
    --standalone --nnodes=1 --nproc_per_node="${NPROC:-8}" \
    openpi_musa_patch/scripts/accuracy_train.py pi05_libero \
    --exp-name "${run_name}" \
    --batch-size "${BATCH_SIZE:-512}" \
    --pytorch-weight-path "${WEIGHT_PATH:-/workspace/models/pi05_libero_base}" \
    --num-train-steps "${NUM_STEPS:-2000}" \
    --log-interval 1 \
    --save-interval 1000000 \
    --checkpoint-base-dir "${run_dir}/checkpoints" \
    --no-wandb-enabled > "${log}" 2>&1 < /dev/null &

echo "accuracy training launched -> log: ${log}"
echo "loss csv: ${LOSS_CSV}"
