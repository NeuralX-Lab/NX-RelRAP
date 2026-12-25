#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
ROOT="$PWD"
mode="${1:-full}"
case "$mode" in full|cached|gate|export) ;; *) echo 'Usage: bash run.sh [full|cached|gate|export]'; exit 2;; esac
export RF_PYTHON="${RF_PYTHON:-$(command -v python3 || command -v python)}"
abs_path() { "$RF_PYTHON" -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$1"; }
export CE_DATA="$(abs_path "${CE_DATA:-$ROOT/data/relbench-v1}")"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONUTF8=1
unset PYTHONOPTIMIZE
if [[ "$mode" == export ]]; then exec "$RF_PYTHON" export_submission.py --source reference --out-dir "$ROOT/preds"; fi
exec 8>pipeline.lock
flock -n 8 || { echo 'Another pipeline in this directory is running'; exit 1; }
export CE_ROOT="$ROOT/STEP2_KUMO"
source "$ROOT/server_paths.sh"
export RF_HF_HOME="$(abs_path "$RF_HF_HOME")"
export RF_CACHE="$(abs_path "$RF_CACHE")"
export RF_REFIT="$(abs_path "$RF_REFIT")"
export KUMO_CACHE="$(abs_path "${KUMO_CACHE:-$ROOT/protocols}")"
export J30_CACHE="$(abs_path "${J30_CACHE:-$ROOT/step1_assoc_results}")"
FUSION_DIR="$ROOT/STEP3_FUSION"
if [[ "$mode" == full ]]; then
    export J30_CACHE="$ROOT/step1_assoc_results"
    export RF_CACHE="$FUSION_DIR/results"
    export RF_REFIT="$ROOT/STEP4_REFIT/refit_results"
elif [[ "$mode" == cached ]]; then
    export RF_REFIT="$ROOT/STEP4_REFIT/refit_results"
fi
echo "Mode=$mode CE_DATA=$CE_DATA RF_CACHE=$RF_CACHE RF_REFIT=$RF_REFIT"
if [[ "$mode" == full ]]; then
    export RELASSOC_GPU_PRIORITY=1 RELASSOC_GPU_TARGET=0.90 PYTHONUNBUFFERED=1
    export PATH="$(dirname "$RF_PYTHON"):$PATH"
    gpu_ids="${RF_GPUS:-0}"
    export RELASSOC_LGBM_DEVICE=cuda
    "$RF_PYTHON" preflight.py
    echo "STEP1_ASSOCIATION"
    "$RF_PYTHON" prepare_j30.py
    (cd j30_runtime && "$RF_PYTHON" -u compare_j30.py --data-dir "$CE_DATA" --out "$J30_CACHE" --gpu "${gpu_ids%%,*}" --models relassoc --relassoc-cpu-threads 8 --relassoc-memory-target 0.70 --relassoc-lightgbm-device cuda) 2>&1 | tee -a step1_assoc.log
    echo "STEP2_KUMO + STEP3_FUSION"
    bash "$FUSION_DIR/run_dual.sh"
fi
"$RF_PYTHON" check_inputs.py
if [[ "$mode" != gate ]]; then
    echo "STEP4_REFIT"
    bash STEP4_REFIT/run_refit.sh
fi
echo "STEP5_FINALGATE (Wilcoxon Refit Gate + OOF-Fisher Fusion)"
bash STEP5_FINALGATE/run_gate.sh
"$RF_PYTHON" export_submission.py --source STEP5_FINALGATE/results/gate --out-dir "$ROOT/preds"
