"""Export official RelBench v1 binary classification submission CSVs from STEP5 predictions.

Usage:
  CE_DATA=/path/to/relbench-v1 python export_submission.py --source reference --out-dir ./preds
  python -m relbench.submit ./preds --out ./relbench_submission --num-workers 1
"""
from pathlib import Path
import argparse
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(ROOT / "reference"), help="Directory containing locked/<slug>/pred.npz (default: ./reference)")
    parser.add_argument("--out-dir", default=str(ROOT / "preds"), help="Output directory for the 12 official <dataset>__<task>.csv files")
    parser.add_argument("--key", default="wilcoxon_refit_gate", choices=("wilcoxon_refit_gate", "early_stopping_baseline", "train_val_refit_all"))
    args = parser.parse_args()

    data_root = Path(os.environ["CE_DATA"])
    src_dir = Path(args.source)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    schema = json.loads((ROOT / "STEP5_FINALGATE" / "schema.json").read_text(encoding="utf-8"))
    tasks = sorted(k.replace("/tasks/", "/") for k in schema if "/tasks/" in k)
    assert len(tasks) == 12

    scored = []
    for task in tasks:
        ds, tk = task.split("/")
        slug = f"{ds}__{tk}"
        key = f"{ds}/tasks/{tk}"
        spec = schema[key]
        entity_col, time_col, target_col = spec["entity_col"], spec["time_col"], spec["target_col"]
        test_pq = data_root / key / "test.parquet"
        pq_cols = pq.read_schema(test_pq).names
        read_cols = [entity_col, time_col] + ([target_col] if target_col in pq_cols else [])
        test_df = pd.read_parquet(test_pq, columns=read_cols)

        with np.load(src_dir / "locked" / slug / "pred.npz", allow_pickle=False) as z:
            probit_pred = z[args.key].astype(np.float64)
        probs = np.clip(ndtr(probit_pred), 1e-7, 1.0 - 1e-7)
        assert probs.shape == (len(test_df),) and np.isfinite(probs).all()
        assert probs.min() >= 0.0 and probs.max() <= 1.0

        csv_path = out_dir / f"{slug}.csv"
        out_df = test_df[[entity_col, time_col]].copy()
        out_df[target_col] = probs
        out_df.to_csv(csv_path, index=False, lineterminator="\n")

        if target_col in pq_cols:
            y_test = test_df[target_col].to_numpy(int)
            written = pd.read_csv(csv_path)[target_col].to_numpy(float)
            sc = float(roc_auc_score(y_test, written) * 100.0)
            scored.append((task, sc))
            print(f"CSV OK {slug:30s} | rows={len(written):7d} | test_auroc={sc:.6f}%")
        else:
            print(f"CSV OK {slug:30s} | rows={len(test_df):7d} | blind test")

    if len(scored) == 12:
        m12 = sum(s for _, s in scored) / 12.0
        m11 = sum(s for t, s in scored if t != "rel-amazon/item-churn") / 11.0
        print(f"\nExported 12 official CSVs -> {out_dir}")
        print(f"CSV Round-Trip Macro-11 (excl. rel-amazon/item-churn) = {m11:.6f}% | Macro-12 = {m12:.6f}%")


if __name__ == "__main__":
    main()
