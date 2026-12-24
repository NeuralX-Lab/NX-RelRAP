#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export MODE="${MODE:-gate}"
export CE_ROOT="${CE_ROOT:-$PWD/../STEP2_KUMO}"
export RF_CACHE="${RF_CACHE:-$PWD/../STEP3_FUSION/results}"
export RF_REFIT="${RF_REFIT:-$PWD/../STEP4_REFIT/refit_results}"
export CE_DATA="${CE_DATA:-$PWD/../data/relbench-v1}"
export OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1
unset PYTHONOPTIMIZE
export PYTHONFAULTHANDLER=1 CUDA_LAUNCH_BLOCKING=0 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
py="${RF_PYTHON:-$(command -v python3 || command -v python)}"
mkdir -p "results/$MODE"
exec 9>"results/$MODE/run.lock"
flock -n 9 || { echo "Already running $MODE"; exit 1; }
echo "Mode=$MODE RF_CACHE=$RF_CACHE RF_REFIT=$RF_REFIT"
"$py" -u dual.py "$@" 2>&1 | tee -a "results/$MODE/run.log"
