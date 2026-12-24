"""Independently verify all 12 tasks' Wilcoxon refit gate decisions and Test AUROCs.
No model fitting or hyperparameter tuning is performed here.

Usage:
  CE_DATA=/path/to/relbench-v1 python verify.py reference
  CE_DATA=/path/to/relbench-v1 RF_CACHE=/path/to/step3/results RF_REFIT=/path/to/step4/refit_results python verify.py reference --recompute-branches
"""
from pathlib import Path
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import rankdata, wilcoxon
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ["CE_DATA"])
SCHEMA = json.loads((ROOT / "STEP5_FINALGATE" / "schema.json").read_text(encoding="utf-8"))
TASKS = sorted(k.replace("/tasks/", "/") for k in SCHEMA if "/tasks/" in k)
assert len(TASKS) == 12
ALPHA = 0.01


def fast_auc(y_bool: np.ndarray, scores: np.ndarray) -> float:
    pos = int(y_bool.sum())
    neg = len(y_bool) - pos
    return 0.5 if (pos == 0 or neg == 0) else float((rankdata(scores)[y_bool].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", default=str(ROOT / "reference"))
    parser.add_argument("--recompute-branches", action="store_true", help="Also recompute per-branch val AUROCs from raw RF_CACHE and RF_REFIT branch files.")
    args = parser.parse_args()

    folder = Path(args.folder)
    table = pd.read_csv(folder / "scores.csv").set_index("task")
    assert len(table) == 12 and set(table.index) == set(TASKS)

    step3_root = Path(os.environ["RF_CACHE"]) if (args.recompute_branches and "RF_CACHE" in os.environ) else None
    step4_root = Path(os.environ["RF_REFIT"]) if (args.recompute_branches and "RF_REFIT" in os.environ) else None
    if args.recompute_branches and (step3_root is None or step4_root is None):
        raise ValueError("--recompute-branches requires both RF_CACHE and RF_REFIT environment variables.")

    rows = []
    total_active_branches = 0
    for task in TASKS:
        slug = task.replace("/", "__")
        key = task.replace("/", "/tasks/")
        target_col = SCHEMA[key]["target_col"]
        y_test = pd.read_parquet(DATA_DIR / key / "test.parquet", columns=[target_col])[target_col].to_numpy(int)

        task_dir = folder / "locked" / slug
        delta_df = pd.read_csv(task_dir / "branch_validation_deltas.csv")
        assert not delta_df["branch_name"].duplicated().any()
        assert len(delta_df) in (12, 24), (task, len(delta_df))
        np.testing.assert_allclose(
            delta_df["val_auc_full_train_refit"] - delta_df["val_auc_early_stopping"],
            delta_df["val_auc_delta"],
            atol=1e-12,
        )

        if args.recompute_branches:
            y_val = pd.read_parquet(DATA_DIR / key / "val.parquet", columns=[target_col])[target_col].to_numpy(int)
            y_val_bool = y_val == 1
            nv = len(y_val)
            for rec in delta_df.itertuples(index=False):
                v_early = np.load(step3_root / "locked" / slug / f"{rec.branch_name}.npz")["test"][:nv].astype(float)
                v_full = np.load(step4_root / "locked" / slug / "branches" / f"{rec.branch_name}.npz")["test"][:nv].astype(float)
                assert abs(fast_auc(y_val_bool, v_early) - float(rec.val_auc_early_stopping)) < 1e-12, (task, rec.branch_name)
                assert abs(fast_auc(y_val_bool, v_full) - float(rec.val_auc_full_train_refit)) < 1e-12, (task, rec.branch_name)

        _, pval = wilcoxon(delta_df["val_auc_delta"].to_numpy(float), alternative="greater")
        pval = float(pval)
        expected_decision = "TRAIN_VAL_REFIT_CHOSEN" if pval < ALPHA else "EARLY_STOPPING_CHOSEN"
        assert (delta_df["task_decision"] == expected_decision).all(), task
        assert abs(float(table.loc[task, "wilcoxon_pvalue"]) - pval) < 1e-10, task
        assert str(table.loc[task, "decision"]) == expected_decision, task
        total_active_branches += len(delta_df)

        row = {
            "task": task,
            "decision": expected_decision,
            "wilcoxon_pvalue": pval,
        }
        with np.load(task_dir / "pred.npz", allow_pickle=False) as z:
            for col in ("early_stopping_baseline", "train_val_refit_all", "wilcoxon_refit_gate"):
                p = z[col]
                assert p.shape == y_test.shape and np.isfinite(p).all()
                score = float(roc_auc_score(y_test, np.clip(ndtr(p), 1e-7, 1.0 - 1e-7)) * 100.0)
                assert abs(score - float(table.loc[task, col])) < 1e-7, (task, col, score, table.loc[task, col])
                row[col] = score
            chosen_ref = z["train_val_refit_all"] if expected_decision == "TRAIN_VAL_REFIT_CHOSEN" else z["early_stopping_baseline"]
            np.testing.assert_allclose(z["wilcoxon_refit_gate"], chosen_ref, atol=0.0)

        row["gain_vs_early_stopping_pp"] = row["wilcoxon_refit_gate"] - row["early_stopping_baseline"]
        rows.append(row)

    df = pd.DataFrame(rows).set_index("task")
    df.loc["Macro12"] = {
        "decision": f"{int((df['decision'] == 'TRAIN_VAL_REFIT_CHOSEN').sum())}/12_REFIT",
        "wilcoxon_pvalue": np.nan,
        "early_stopping_baseline": df["early_stopping_baseline"].mean(),
        "train_val_refit_all": df["train_val_refit_all"].mean(),
        "wilcoxon_refit_gate": df["wilcoxon_refit_gate"].mean(),
        "gain_vs_early_stopping_pp": df["gain_vs_early_stopping_pp"].mean(),
    }
    print(df.round(6).to_string())
    mode_tag = "with raw STEP3/STEP4 branch recomputation" if args.recompute_branches else "from archived branch deltas"
    print(f"Verified tasks: {len(TASKS)} | active branches audited: {total_active_branches} ({mode_tag})")

    dest = ROOT / ("reference_verified.csv" if folder.resolve() == (ROOT / "reference").resolve() else "rerun_verified.csv")
    df.to_csv(dest, lineterminator="\n")


if __name__ == "__main__":
    main()
