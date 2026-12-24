#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export RELASSOC_GPU_PRIORITY=1 RELASSOC_GPU_TARGET=0.90 PYTHONUNBUFFERED=1
DATA="${CE_DATA:-${RELASSOC_DATA:-$PWD/../data/relbench-v1}}"
PY="${RF_PYTHON:-${RELASSOC_PYTHON:-$(command -v python3 || command -v python)}}"
OUT="${J30_CACHE:-$PWD/../step1_assoc_results}"
mkdir -p "$OUT"
echo "Results: $OUT"
echo "Log: $OUT/driver.log"
set +e
"$PY" -u compare_j30.py --data-dir "$DATA" --out "$OUT" --gpu "${RF_GPU:-0}" --models relassoc   --seeds 42 43 44 45 46 --relassoc-cpu-threads 8 --relassoc-memory-target 0.70   --relassoc-lightgbm-device "${RELASSOC_LGBM_DEVICE:-cuda}" 2>&1 | tee "$OUT/driver.log"
rc=${PIPESTATUS[0]}
set -e
echo "$rc" > "$OUT/exitcode"
echo "EXIT=$rc; results=$OUT"
exit "$rc"
