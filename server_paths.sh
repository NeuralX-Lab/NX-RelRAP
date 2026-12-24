# Default local paths for Hugging Face cache and intermediate stage caches.
# Override these environment variables before running `bash run.sh gate` or `bash run.sh cached`.
export RF_HF_HOME="${RF_HF_HOME:-$PWD/cache/hf_home}"
export RF_CACHE="${RF_CACHE:-$PWD/STEP3_FUSION/results}"
export RF_REFIT="${RF_REFIT:-$PWD/STEP4_REFIT/refit_results}"
