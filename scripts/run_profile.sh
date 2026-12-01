#!/usr/bin/env bash
set -euo pipefail

project_root="${PROJ_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
patch_root="${project_root}/openpi_musa_patch"
python_bin="${VENV_PY:-${patch_root}/.venv/bin/python}"
timestamp="$(date +%Y%m%d_%H%M%S)"
run_dir="${patch_root}/profile/run_${timestamp}"
log="${run_dir}/run.log"

export PYTHONPATH="${project_root}/src"
export WANDB_DISABLED=true TORCH_MCCL_ENABLE_MONITORING=0 TORCHADA_FORCE_CUDA_AVAILABLE=1
export ENABLE_INTRA_NODE_COMM="${ENABLE_INTRA_NODE_COMM:-1}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export OPENPI_OPTIMIZE="${OPENPI_OPTIMIZE:-1}"
export PROFILE_START_STEP="${PROFILE_START_STEP:-28}"
export PROFILE_WARMUP_STEPS="${PROFILE_WARMUP_STEPS:-3}"
export PROFILE_ACTIVE_STEPS="${PROFILE_ACTIVE_STEPS:-2}"
export PROFILE_SKIP_CHECKPOINT="${PROFILE_SKIP_CHECKPOINT:-1}"
export PROFILE_OUTPUT="${PROFILE_OUTPUT:-${run_dir}/trace}"
export TORCHINDUCTOR_CACHE_DIR="${patch_root}/cache/inductor"
export TRITON_CACHE_DIR="${patch_root}/cache/triton"
export TORCH_EXTENSIONS_DIR="${patch_root}/cache/extensions"

mkdir -p "${run_dir}" "${run_dir}/checkpoints" \
    "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}"
cd "${project_root}"

setsid nohup "${python_bin}" -m torch.distributed.run \
    --standalone --nnodes=1 --nproc_per_node="${NPROC:-8}" \
    openpi_musa_patch/scripts/profile_train.py pi05_libero \
    --exp-name "${EXP_NAME:-profile_${timestamp}}" \
    --batch-size "${BATCH_SIZE:-512}" \
    --pytorch-weight-path "${WEIGHT_PATH:-/workspace/models/pi05_libero_base}" \
    --num-train-steps "${NUM_STEPS:-30}" \
    --log-interval 100 \
    --save-interval 1000000 \
    --checkpoint-base-dir "${run_dir}/checkpoints" \
    --no-wandb-enabled > "${log}" 2>&1 < /dev/null &

echo "profiling launched -> log: ${log}"
echo "profiling steps: ${PROFILE_START_STEP}-$((PROFILE_START_STEP + PROFILE_ACTIVE_STEPS - 1)) (warmup=${PROFILE_WARMUP_STEPS})"
echo "trace: ${PROFILE_OUTPUT}_rank<N>.json"
