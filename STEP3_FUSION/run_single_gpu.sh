#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export CE_ROOT="${CE_ROOT:-$PWD/../STEP2_KUMO}"
export J30_CACHE="${J30_CACHE:-$PWD/../step1_assoc_results}"
export KUMO_CACHE="${KUMO_CACHE:-$PWD/../protocols}"
export CE_DATA="${CE_DATA:-${RELASSOC_DATA:-$PWD/../data/relbench-v1}}"
export HF_HOME="${RF_HF_HOME:-$PWD/../cache/hf_home}"
export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/hub" SENTENCE_TRANSFORMERS_HOME="$HF_HOME/hub"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}" USE_TF=0 USE_FLAX=0
export PYTHONPATH="$CE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
gpu="${RF_GPU:-0}"
gpu_uuid="$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader | tr -d '[:space:]')"
[[ "$gpu_uuid" == GPU-* ]] || exit 1
export CUDA_VISIBLE_DEVICES="$gpu_uuid" PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1
export CE_MEMORY="${CE_MEMORY:-8GB}" CE_THREADS="${CE_THREADS:-1}" RF_ROWS="${RF_ROWS:-4000}" RF_COLS="${RF_COLS:-4}" RF_TMP="${RF_TMP:-$PWD/results/spill}"
unset PYTHONOPTIMIZE
export PYTHONFAULTHANDLER=1 CUDA_LAUNCH_BLOCKING=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
py="${RF_PYTHON:-$(command -v python3 || command -v python)}"
mkdir -p results
exec 9>results/run.lock
flock -n 9 || { echo "This directory is busy"; exit 1; }
echo "GPU $gpu ($gpu_uuid) Python $py"
if [[ -n "${RF_CPUS:-}" ]]; then taskset -c "$RF_CPUS" "$py" -u run12.py "$@" 2>&1 | tee -a "results/run_$(date +%Y%m%d_%H%M%S).log"; else "$py" -u run12.py "$@" 2>&1 | tee -a "results/run_$(date +%Y%m%d_%H%M%S).log"; fi
