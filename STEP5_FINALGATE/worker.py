"""STEP5_FINALGATE: All-Branch Wilcoxon Refit Gate (alpha = 0.01) + Hierarchical OOF-Fisher Fusion.

Strictly uses validation labels only for gating and fusion (zero test-label leakage,
strictly per-row inductive test inference with zero cross-test-row statistics):
  1. Loads all 24 early-stopping branch checkpoints from STEP3_FUSION and all 24 fixed-round
     refit checkpoints (full-train validation dry-run + train+val refit) from STEP4_REFIT.
  2. For every active branch (all 24 branches, or the 12 standalone branches when residual
     branches are dropped due to low Kumo OOF coverage), computes the validation AUROC delta:
         val_auc_delta = AUROC(val, full_train_refit) - AUROC(val, early_stopping)
  3. Applies a deterministic one-sided paired Wilcoxon signed-rank consistency gate across
     all active branches:
         scipy.stats.wilcoxon(val_auc_deltas, alternative="greater")
     - If wilcoxon_pvalue < 0.01 -> decision = "TRAIN_VAL_REFIT_CHOSEN":
       all active branches adopt STEP4 full-train validation predictions and train+val test
       predictions directly (strictly per-row inductive, zero cross-test-row statistics).
     - Otherwise                 -> decision = "EARLY_STOPPING_CHOSEN":
       all active branches remain on STEP3 early-stopping checkpoints.
  4. Fuses the 4-seed Kumo foundation column with the 5 natural branch groups via
     validation-fitted hierarchical probit group fusion and 5-fold OOF-shrunk non-negative
     Fisher weighting with an EB-shrunk boundary-uncertainty gate.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import ndtr
from scipy.stats import rankdata, wilcoxon
from sklearn.metrics import roc_auc_score as auc

from oof_fisher import h, agg_ce_seeds_rowwise, fit_and_predict_oof_fisher
from tasks import ALL_12_TASKS, seeds_for

WILCOXON_ALPHA = 0.01
BRANCH_GROUPS = ("full_TR_Tree", "full_TR_Net", "full_SA_Tree", "full_SA_Net", "sel32_")


def save_npz(path: Path, **arrays) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            digest.update(buf)
    return digest.hexdigest()


def fast_auc(y_bool: np.ndarray, scores: np.ndarray) -> float:
    pos = int(y_bool.sum())
    neg = len(y_bool) - pos
    if pos == 0 or neg == 0:
        return 0.5
    return float((rankdata(scores)[y_bool].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def fuse_hierarchical_oof_fisher(
    y_val: np.ndarray,
    foundation_col: np.ndarray,
    branch_preds: dict[str, np.ndarray],
    drop_residual_branches: bool,
) -> tuple[np.ndarray, dict]:
    n_val = len(y_val)
    mapped = [h.probit_by_ref(foundation_col[:n_val], foundation_col[n_val:])]
    group_names = ["Foundation_Kumo"]
    for prefix in BRANCH_GROUPS:
        group_cols = {
            name: arr
            for name, arr in branch_preds.items()
            if name.startswith(prefix) and not (drop_residual_branches and "_TR_" in name)
        }
        if not group_cols:
            continue
        x_val, x_test, _ = h.fuse_within_group(
            y_val,
            {k: a[:n_val] for k, a in group_cols.items()},
            {k: a[n_val:] for k, a in group_cols.items()},
            use_probit=True,
        )
        mapped.append(h.probit_by_ref(x_val, x_test))
        group_names.append(prefix.rstrip("_"))
    Z_val, Z_test = [np.column_stack([u[j] for u in mapped]) for j in (0, 1)]
    pred_test, meta = fit_and_predict_oof_fisher(y_val, Z_val, Z_test)
    return pred_test, dict(
        groups=group_names,
        weights=[float(w) for w in meta["weights"]],
        oof_shrinkage_lambda=float(meta["lam_oof"]),
        boundary_gate_alpha=float(meta["gate_a"]),
    )


def run(task: str, check_only: bool) -> None:
    mode = os.environ.get("MODE", "gate")
    slug = task.replace("/", "__")
    out_dir = Path("results") / mode / "locked" / slug
    out_dir.mkdir(exist_ok=True, parents=True)

    step3_root = Path(os.environ["RF_CACHE"])
    step4_root = Path(os.environ.get("RF_REFIT", "../STEP4_REFIT/refit_results"))
    data_root = Path(os.environ["CE_DATA"])

    base_dir = step3_root / "base" / slug
    step3_locked = step3_root / "locked" / slug
    step4_branches = step4_root / "locked" / slug / "branches"

    schema = json.loads(Path("schema.json").read_text(encoding="utf-8"))
    key = task.replace("/", "/tasks/")
    spec = schema[key]
    target_col = spec["target_col"]
    seeds = seeds_for(task)
    if json.loads((step3_locked / "weights.json").read_text(encoding="utf-8"))["seeds"] != seeds:
        raise ValueError("Four-seed STEP3 cache required")

    val_df = pd.read_parquet(data_root / key / "val.parquet", columns=[target_col])
    test_parquet = data_root / key / "test.parquet"
    y_val = val_df[target_col].to_numpy(int)
    y_val_bool = y_val == 1
    n_val = len(y_val)
    n_test = int(pq.read_metadata(test_parquet).num_rows)

    oof_info = np.load(base_dir / "train_0_oof.npz")
    oof_mask = oof_info["mask"].astype(bool)
    drop_residual_branches = bool(oof_mask.mean() < 0.5 and oof_mask.sum() < 50000)

    # Load 4-seed Native + Context-Enhanced Kumo foundation logits
    raw_logits = []
    input_files = [base_dir / "train_0_oof.npz", *sorted(step3_locked.glob("*.npz"))]
    for subdir, width in [("base", 0), ("ratio2", 16)]:
        for split_name in ("val", "test"):
            paths = [step3_root / subdir / slug / f"{split_name}_{width}_{sd}.npy" for sd in seeds]
            input_files.extend(paths)
            raw_logits.append([h.clip_logit(np.load(p)) for p in paths])
    k_val, k_test, ce_val, ce_test = agg_ce_seeds_rowwise(*raw_logits)
    _, _, f_meta = h.fuse_foundation_F(y_val, k_val, k_test, ce_val, ce_test)
    rho = f_meta["rho"] + 0.5 * (1.0 - f_meta["shrink"]) * (f_meta["ce_val_auc"] > f_meta["k_val_auc"])
    a0, b0 = h.zscore_by_ref(k_val, k_test)
    c0, d0 = h.zscore_by_ref(ce_val, ce_test)
    foundation_col = np.concatenate(h.zscore_by_ref((1.0 - rho) * a0 + rho * c0, (1.0 - rho) * b0 + rho * d0))

    # Load all 24 STEP3 early-stopping branch predictions
    early_stopping_pool = {
        p.stem: np.load(p)["test"].astype(float)
        for p in sorted(step3_locked.glob("*.npz"))
        if p.name != "pred.npz"
    }
    assert len(early_stopping_pool) == 24, f"Expected 24 STEP3 branches for {task}, got {len(early_stopping_pool)}"
    assert all(len(a) == n_val + n_test and np.isfinite(a).all() for a in early_stopping_pool.values())

    # Load all 24 STEP4 fixed-round refit predictions: [val_full_train, test_full_train, test_train_val]
    train_val_refit_pool = {}
    branch_rows = []
    active_deltas = []
    for branch_name in sorted(early_stopping_pool):
        refit_path = step4_branches / f"{branch_name}.npz"
        if not refit_path.is_file():
            raise FileNotFoundError(f"Missing STEP4 refit branch file: {refit_path}")
        input_files.append(refit_path)
        arr = np.load(refit_path)["test"].astype(float)
        assert len(arr) == n_val + 2 * n_test and np.isfinite(arr).all(), f"Bad shape in {refit_path}"

        val_early = early_stopping_pool[branch_name][:n_val]
        val_full_train = arr[:n_val]
        test_train_val = arr[n_val + n_test :]

        train_val_refit_pool[branch_name] = np.r_[val_full_train, test_train_val]

        is_active = not (drop_residual_branches and "_TR_" in branch_name)
        auc_early = fast_auc(y_val_bool, val_early)
        auc_full_train = fast_auc(y_val_bool, val_full_train)
        delta = auc_full_train - auc_early
        if is_active:
            active_deltas.append(delta)
            branch_rows.append(
                dict(
                    branch_name=branch_name,
                    val_auc_early_stopping=auc_early,
                    val_auc_full_train_refit=auc_full_train,
                    val_auc_delta=delta,
                )
            )

    print(
        f"{task} | n_val={n_val} n_test={n_test} active_branches={len(active_deltas)} "
        f"drop_residual={drop_residual_branches}",
        flush=True,
    )
    if check_only:
        return

    # Record deterministic SHA-256 content hashes over all STEP3/STEP4 cache inputs, val.parquet, and STEP5 code
    sig = hashlib.sha256()
    for path in input_files + [data_root / key / "val.parquet"]:
        sig.update(f"{path.name}:{sha256_file(path)}\n".encode("utf-8"))
    for py_file in sorted(Path(".").glob("*.py")):
        sig.update(f"{py_file.name}:{sha256_file(py_file)}\n".encode("utf-8"))
    (out_dir / "inputs.sha256").write_text(sig.hexdigest() + "\n", encoding="utf-8", newline="\n")

    # Task-level one-sided paired Wilcoxon signed-rank consistency gate on validation AUROC deltas
    deltas_arr = np.asarray(active_deltas, dtype=float)
    wilcoxon_stat, wilcoxon_pvalue = wilcoxon(deltas_arr, alternative="greater")
    wilcoxon_pvalue = float(wilcoxon_pvalue)
    decision = "TRAIN_VAL_REFIT_CHOSEN" if wilcoxon_pvalue < WILCOXON_ALPHA else "EARLY_STOPPING_CHOSEN"

    for row in branch_rows:
        row["task_wilcoxon_pvalue"] = wilcoxon_pvalue
        row["task_decision"] = decision
    pd.DataFrame(branch_rows).to_csv(out_dir / "branch_validation_deltas.csv", index=False, lineterminator="\n")

    # Hierarchical OOF-Fisher fusion for both candidate pools and final gated selection
    pred_early, report_early = fuse_hierarchical_oof_fisher(
        y_val, foundation_col, early_stopping_pool, drop_residual_branches
    )
    pred_refit, report_refit = fuse_hierarchical_oof_fisher(
        y_val, foundation_col, train_val_refit_pool, drop_residual_branches
    )
    pred_selected = pred_refit if decision == "TRAIN_VAL_REFIT_CHOSEN" else pred_early

    save_npz(
        out_dir / "pred.npz",
        early_stopping_baseline=pred_early,
        train_val_refit_all=pred_refit,
        wilcoxon_refit_gate=pred_selected,
    )

    gate_summary = dict(
        task=task,
        decision=decision,
        wilcoxon_statistic=float(wilcoxon_stat),
        wilcoxon_pvalue=wilcoxon_pvalue,
        alpha=WILCOXON_ALPHA,
        active_branches=int(len(deltas_arr)),
        positive_branches=int(np.sum(deltas_arr > 0)),
        mean_val_delta_pp=float(np.mean(deltas_arr) * 100.0),
        drop_residual_branches=drop_residual_branches,
        seeds=seeds,
        fusion_reports=dict(
            early_stopping_baseline=report_early,
            train_val_refit_all=report_refit,
        ),
    )
    (out_dir / "gate_decision.json").write_text(json.dumps(gate_summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Test labels are read ONLY here (after all predictions are saved) for evaluation reporting
    test_cols = pq.read_schema(test_parquet).names
    if target_col in test_cols:
        y_test = pd.read_parquet(test_parquet, columns=[target_col])[target_col].to_numpy(int)

        def score_probit(p: np.ndarray) -> float:
            return float(100.0 * auc(y_test, np.clip(ndtr(p), 1e-7, 1.0 - 1e-7)))

        score_row = dict(
            task=task,
            decision=decision,
            wilcoxon_pvalue=wilcoxon_pvalue,
            early_stopping_baseline=score_probit(pred_early),
            train_val_refit_all=score_probit(pred_refit),
            wilcoxon_refit_gate=score_probit(pred_selected),
        )
    else:
        score_row = dict(
            task=task,
            decision=decision,
            wilcoxon_pvalue=wilcoxon_pvalue,
            early_stopping_baseline=float("nan"),
            train_val_refit_all=float("nan"),
            wilcoxon_refit_gate=float("nan"),
        )
    (out_dir / "score.json").write_text(json.dumps(score_row, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(score_row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=ALL_12_TASKS)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.task, args.check)
