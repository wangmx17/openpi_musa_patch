#!/usr/bin/env bash
set -euo pipefail
patch_root=$(cd "$(dirname "$0")/.." && pwd)
export MUSA_VISIBLE_DEVICES=${MUSA_VISIBLE_DEVICES:-0}
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
exec taskset -c "${PI05_CPU_CORES:-0-7}" python "$patch_root/inference/infer_pi05_musa.py" "$@"
