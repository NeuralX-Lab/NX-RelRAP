# Reproduction profile for 80.307676%

The version source is the archived STEP1 server package list and GPU log. See server-versions.txt and environment.json. The later stages did not provide a separate complete package snapshot. Use Linux, Python 3.11, PyTorch 2.8.0+cu128, LightGBM 4.6.0 compiled with USE_CUDA=ON, CatBoost 1.2.8 and the matching PyG build. The recorded RTX 5090 driver was 595.112.07. The CUDA runtime used by PyTorch was 12.8.

Run python preflight.py --versions-only to check required versions. The full launcher also fits a one-tree CUDA LightGBM and GPU CatBoost probe per selected card before STEP1. runtime.json records the active interpreter, packages, devices and probe results. Hardware and driver are logged for comparison. A matching environment does not guarantee bitwise equality.

1. STEP1 uses seeds 42 through 46, 8 CPU threads, 70% host and 90% GPU targets, ARPACK FP64 with CUDA sparse products. For eligible low-rank tasks compare 16, 32, 48, 64 below effective rank and the effective rank itself. Use seed 42 and validation AUROC of equally weighted CatBoost and LightGBM prediction ranks. Append J30 after selection. Trial uses 24 GiB and three DuckDB threads.
2. STEP2 uses Kumo v1.0.1, inference seeds 42 through 45, batch cap 256 and the task protocols. Training OOF uses six chunks, at most 80000 rows and four estimators. The two model revisions in environment.json and hashes in weights.sha256 identify the offline verification bundle. They are not an independent record of the historical MiniLM revision.
3. STEP3 filters non-ASSOC statistics at absolute correlation 0.50 with mean native validation logits, removes training proxies at 0.85 and selects 16 columns from the combined pool by training gain and deduplication. Keep the original branch-specific CPU and GPU settings in STEP3 and STEP4. The STEP1 CUDA setting applies only to log-lift.
4. STEP4 uses the internal early-stopping rounds for train and train plus validation refits.
5. STEP5 applies one-sided Wilcoxon p < 0.01 across active branches and five-fold OOF-Fisher fusion. The score in the title identifies the archived reference run.

Use `bash run.sh full` from the extracted repository root for strict end-to-end reproduction (runs `preflight.py` before STEP1). When `HF_HUB_OFFLINE=1`, `preflight.py` also verifies all 14 cached pretrained model files in `weights.sha256` under `RF_HF_HOME`.
