# Relational Retrieval-Augmented Prediction (RelRAP)

RelRAP was proposed by **Neural-X Lab** at the **Institute of AI for Industries, Chinese Academy of Sciences**. It is a brain-inspired approach to retrieval-augmented prediction on structured data.

RelRAP connects information across database tables to predict future outcomes. **It identifies associations directly from historical records without training a separate encoder to learn them.**

<p align="center">
  <img src="./RelRAP.gif" alt="RelRAP Framework" width="850">
</p>

## RelBench results

In our local evaluation, **RelRAP (Neural-X Lab)** achieved a mean test AUROC of **80.3077%** across all 12 binary classification tasks from seven databases in [RelBench v1](https://star-project.stanford.edu/relbench/).

| Task | Test AUROC (%) |
| --- | ---: |
| `rel-amazon/user-churn` | 70.6394 |
| `rel-amazon/item-churn` | 82.8589 |
| `rel-avito/user-visits` | 67.6480 |
| `rel-avito/user-clicks` | 68.0510 |
| `rel-event/user-repeat` | 82.4398 |
| `rel-event/user-ignore` | 90.3727 |
| `rel-f1/driver-dnf` | 84.4279 |
| `rel-f1/driver-top3` | 92.4736 |
| `rel-hm/user-churn` | 70.6376 |
| `rel-stack/user-engagement` | 90.1948 |
| `rel-stack/user-badge` | 88.6278 |
| `rel-trial/study-outcome` | 75.3205 |
| **Mean** | **80.3077** |

## Reproduction

### Pretrained Models

RelRAP uses [NVIDIA Kumo-Relational](https://huggingface.co/nvidia/Kumo-Relational) (v1.0.1) as its pretrained relational foundation model and [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) for text encoding where applicable.

### Reproduction Instructions

Run the commands below from the repository root on Linux with Python 3.11. Both options use the same [RelBench v1 dataset](https://huggingface.co/datasets/stanford-star/relbench-v1) revision. If you already have the data, point `CE_DATA` to its root directory and skip the corresponding download.

```bash
export CE_DATA="$PWD/data/relbench-v1"
export REVISION=21d7284df2a9621c71f21bc4a1a30b7e8effb8dd
```

### Verify the reported scores on CPU

This option evaluates the [saved predictions](reference/locked/) against the labeled test tables. It requires no GPU or model training.

```bash
python -m pip install numpy pandas pyarrow scipy scikit-learn huggingface_hub
hf download stanford-star/relbench-v1 --repo-type dataset \
  --revision "$REVISION" --include 'rel-*/tasks/*/test.parquet' \
  --local-dir "$CE_DATA"
bash run.sh verify
```

The verifier writes the per-task scores to `reference_verified.csv`. The expected mean test AUROC across the 12 tasks is **80.3077%**.

### Reproduce the full experiment on GPU

Use the [reference environment](ENVIRONMENT.md) and [pinned package versions](environment.json). The full run requires an NVIDIA GPU, PyTorch 2.8.0 with CUDA 12.8, a CUDA-enabled build of LightGBM 4.6.0 and the complete dataset.

```bash
hf download stanford-star/relbench-v1 --repo-type dataset \
  --revision "$REVISION" --local-dir "$CE_DATA"
python preflight.py --versions-only
RF_GPUS=0 bash run.sh full
```

## License

RelRAP is available for non-commercial research and educational
purposes only. Commercial use requires prior written permission
from the relevant copyright holders.

See LICENSE for details.

Third-party components remain subject to their respective licenses.
