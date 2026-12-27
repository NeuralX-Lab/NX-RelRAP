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
from scipy.special import ndtr
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent
WILCOXON_ALPHA = 0.01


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

    for task in tasks:
        ds, tk = task.split("/")
        slug = f"{ds}__{tk}"
        key = f"{ds}/tasks/{tk}"
        spec = schema[key]
        entity_col, time_col, target_col = spec["entity_col"], spec["time_col"], spec["target_col"]
        test_pq = data_root / key / "test.parquet"
        # Strictly blind: read only entity and timestamp columns from test.parquet.
        test_df = pd.read_parquet(test_pq, columns=[entity_col, time_col])

        task_dir = src_dir / "locked" / slug
        delta_path = task_dir / "branch_validation_deltas.csv"
        if delta_path.is_file():
            delta_df = pd.read_csv(delta_path)
            assert not delta_df["branch_name"].duplicated().any()
            assert len(delta_df) == 24, (task, len(delta_df))
            np.testing.assert_allclose(
                delta_df["val_auc_full_train_refit"] - delta_df["val_auc_early_stopping"],
                delta_df["val_auc_delta"],
                atol=1e-12,
            )
            d_arr = delta_df["val_auc_delta"].to_numpy(float)
            pval = 1.0 if np.allclose(d_arr, 0.0) else float(wilcoxon(d_arr, alternative="greater")[1])
            expected_decision = "TRAIN_VAL_REFIT_CHOSEN" if pval < WILCOXON_ALPHA else "EARLY_STOPPING_CHOSEN"
            assert (delta_df["task_decision"] == expected_decision).all(), task
            gate_path = task_dir / "gate_decision.json"
            if gate_path.is_file():
                gate_info = json.loads(gate_path.read_text(encoding="utf-8"))
                assert gate_info["decision"] == expected_decision, task

        with np.load(task_dir / "pred.npz", allow_pickle=False) as z:
            probit_pred = z[args.key].astype(np.float64)
            if delta_path.is_file() and args.key == "wilcoxon_refit_gate":
                chosen_ref = z["train_val_refit_all"] if expected_decision == "TRAIN_VAL_REFIT_CHOSEN" else z["early_stopping_baseline"]
                np.testing.assert_allclose(z["wilcoxon_refit_gate"], chosen_ref, atol=0.0)
        probs = np.clip(ndtr(probit_pred), 1e-7, 1.0 - 1e-7)
        assert probs.shape == (len(test_df),) and np.isfinite(probs).all()
        assert probs.min() >= 0.0 and probs.max() <= 1.0

        csv_path = out_dir / f"{slug}.csv"
        out_df = test_df[[entity_col, time_col]].copy()
        out_df[target_col] = probs
        out_df.to_csv(csv_path, index=False, lineterminator="\n")
        print(f"CSV OK {slug:30s} | rows={len(test_df):7d}")

    print(f"\nExported 12 official blind submission CSVs -> {out_dir}")


if __name__ == "__main__":
    main()
