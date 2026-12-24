#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export CE_ROOT="${CE_ROOT:-$PWD/../STEP2_KUMO}"
export RF_CACHE="${RF_CACHE:-$PWD/../STEP3_FUSION/results}"
export CE_DATA="${CE_DATA:-$PWD/../data/relbench-v1}"
export OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1
unset PYTHONOPTIMIZE
export PYTHONFAULTHANDLER=1 CUDA_LAUNCH_BLOCKING=0 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
py="${RF_PYTHON:-$(command -v python3 || command -v python)}"
mkdir -p refit_results
exec 9>refit_results/run.lock
flock -n 9 || { echo "This directory is busy"; exit 1; }
echo "GPU selection ${RF_GPUS:-auto}, Python $py, logs in refit_results/logs"
"$py" -u dual.py "$@" 2>&1 | tee -a "refit_results/dual_$(date +%Y%m%d_%H%M%S).log"
