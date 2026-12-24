"""STEP3_FUSION supervised branches:
  - TR-Tree : Logit-space residual trees (LightGBM, LightGBM-ET, CatBoost*, XGBoost*)
              initialized from Platt-calibrated Native Kumo train OOF logit (`init_score`)
  - TR-Net  : Logit-space bounded residual NNs (SwiGLU-ResNet, TabM-MultiHead, MLP)
              with 1.5*tanh(f(X)) + 0.6*PairwiseRank + 0.4*WeightedBCE and val AUROC early stopping
  - SA-Tree : Standalone trees on X_tab (stats + Attribute ASSOC C/N/T/J)
  - SA-Net  : Standalone NNs on X_tab with hybrid PairwiseRank + WeightedBCE
  - FL      : Graph-structure hybrid group on [X_tab, X_struct (S128)] (residual + standalone)
  (* auto-enabled whenever catboost / xgboost are installed in the environment)
"""
from __future__ import annotations

import gc
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch import nn
import torch.nn.functional as F

from hierarchical_fusion import clip_logit

try:
    from catboost import CatBoostClassifier, Pool as CatPool

    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

try:
    import xgboost as xgb

    HAS_XGBOOST = True
except Exception:
    HAS_XGBOOST = False


# ======================================================================
# 1. Platt calibration on strictly causal train OOF Kumo logits
# ======================================================================
def fit_platt(train_logit: np.ndarray, y_train: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    z = np.asarray(train_logit[mask], dtype=np.float64)
    y = np.asarray(y_train[mask], dtype=int)
    if len(y) < 32 or len(np.unique(y)) < 2 or np.ptp(z) < 1e-8:
        return 1.0, 0.0
    lr = LogisticRegression(C=1e4, max_iter=500)
    lr.fit(z.reshape(-1, 1), y)
    a = float(np.clip(lr.coef_[0, 0], 0.1, 5.0))
    b = float(np.clip(lr.intercept_[0], -5.0, 5.0))
    return a, b


# ======================================================================
# 2. Tree models (LightGBM, LightGBM-ExtraTrees, CatBoost, XGBoost)
# ======================================================================
def _fit_lgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    init_tr: np.ndarray | None,
    init_va: np.ndarray | None,
    init_te: np.ndarray | None,
    extra_trees: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(y_tr)
    num_leaves = 15 if n < 5_000 else (31 if n < 50_000 else 63)
    min_child = 20 if n < 10_000 else 50
    params = dict(
        objective="binary",
        metric="auc",
        learning_rate=0.03,
        num_leaves=num_leaves,
        min_child_samples=min_child,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7 if not extra_trees else 0.6,
        reg_alpha=1.0,
        reg_lambda=5.0,
        extra_trees=extra_trees,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
        deterministic=True,
        force_col_wise=True,
    )
    dtr = lgb.Dataset(X_tr, label=y_tr, init_score=init_tr, free_raw_data=False)
    dva = lgb.Dataset(X_va, label=y_va, init_score=init_va, reference=dtr, free_raw_data=False)
    bst = lgb.train(
        params,
        dtr,
        num_boost_round=1200,
        valid_sets=[dva],
        callbacks=[lgb.early_stopping(60, verbose=False)],
    )
    pv = bst.predict(X_va, raw_score=True, num_iteration=bst.best_iteration)
    pt = bst.predict(X_te, raw_score=True, num_iteration=bst.best_iteration)
    if init_va is not None:
        pv = pv + init_va
        pt = pt + init_te
    return np.asarray(pv, dtype=np.float64), np.asarray(pt, dtype=np.float64)


def _fit_catboost(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    init_tr: np.ndarray | None,
    init_va: np.ndarray | None,
    init_te: np.ndarray | None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    tr_pool = CatPool(X_tr, y_tr, baseline=init_tr)
    va_pool = CatPool(X_va, y_va, baseline=init_va)
    te_pool = CatPool(X_te, baseline=init_te)
    use_gpu = bool(torch.cuda.is_available() and len(y_tr) >= 15_000)
    for task_type in (("GPU", "CPU") if use_gpu else ("CPU",)):
        try:
            model = CatBoostClassifier(
                iterations=1500,
                learning_rate=0.04,
                depth=6,
                l2_leaf_reg=6.0,
                eval_metric="Logloss" if task_type == "GPU" else "AUC",
                random_seed=seed,
                task_type=task_type,
                thread_count=6,
                allow_writing_files=False,
                verbose=False,
                early_stopping_rounds=80,
            )
            model.fit(tr_pool, eval_set=va_pool, use_best_model=True)
            pv = np.asarray(model.predict(va_pool, prediction_type="RawFormulaVal"), dtype=np.float64)
            pt = np.asarray(model.predict(te_pool, prediction_type="RawFormulaVal"), dtype=np.float64)
            return pv, pt
        except Exception:
            if task_type == "CPU":
                raise
    raise RuntimeError("CatBoost fit failed")


def _fit_xgboost(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    init_tr: np.ndarray | None,
    init_va: np.ndarray | None,
    init_te: np.ndarray | None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    dtr = xgb.DMatrix(X_tr, label=y_tr, base_margin=init_tr)
    dva = xgb.DMatrix(X_va, label=y_va, base_margin=init_va)
    dte = xgb.DMatrix(X_te, base_margin=init_te)
    devices = ("cuda", "cpu") if torch.cuda.is_available() else ("cpu",)
    for dev in devices:
        try:
            params = dict(
                objective="binary:logistic",
                eval_metric="auc",
                learning_rate=0.03,
                max_depth=5 if len(y_tr) < 10_000 else 6,
                min_child_weight=10.0,
                subsample=0.8,
                colsample_bytree=0.7,
                reg_alpha=1.0,
                reg_lambda=5.0,
                tree_method="hist",
                device=dev,
                seed=seed,
                nthread=4,
            )
            bst = xgb.train(
                params,
                dtr,
                num_boost_round=1200,
                evals=[(dva, "val")],
                early_stopping_rounds=60,
                verbose_eval=False,
            )
            it = bst.best_iteration + 1
            pv = np.asarray(bst.predict(dva, output_margin=True, iteration_range=(0, it)), dtype=np.float64)
            pt = np.asarray(bst.predict(dte, output_margin=True, iteration_range=(0, it)), dtype=np.float64)
            return pv, pt
        except Exception:
            if dev == "cpu":
                raise
    raise RuntimeError("XGBoost fit failed")


# ======================================================================
# 3. Neural models: SwiGLU-ResNet, TabM-style MultiHead, Residual-MLP
# ======================================================================
class _SwiGLUBlock(nn.Module):
    def __init__(self, d: int, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 2 * d)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        a, b = self.fc1(h).chunk(2, dim=-1)
        h = self.drop(F.silu(a) * b)
        return x + self.fc2(h)


class SwiGLUResNet(nn.Module):
    def __init__(self, d_in: int, d_hidden: int = 128, n_blocks: int = 2, dropout: float = 0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, d_hidden), nn.LayerNorm(d_hidden), nn.SiLU(), nn.Dropout(dropout))
        self.blocks = nn.ModuleList([_SwiGLUBlock(d_hidden, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(d_hidden), nn.Linear(d_hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


class TabMMultiHeadNet(nn.Module):
    """Lightweight TabM-inspired BatchEnsemble (k=8 rank-1 adapter heads sharing trunk)."""

    def __init__(self, d_in: int, d_hidden: int = 128, k: int = 8, dropout: float = 0.2):
        super().__init__()
        self.k = k
        self.r_in = nn.Parameter(torch.ones(k, d_in) + 0.05 * torch.randn(k, d_in))
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.s1 = nn.Parameter(torch.ones(k, d_hidden) + 0.05 * torch.randn(k, d_hidden))
        self.norm1 = nn.LayerNorm(d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_hidden // 2)
        self.s2 = nn.Parameter(torch.ones(k, d_hidden // 2) + 0.05 * torch.randn(k, d_hidden // 2))
        self.norm2 = nn.LayerNorm(d_hidden // 2)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_hidden // 2, 1)
        self.head_scale = nn.Parameter(torch.ones(k, 1))
        self.head_bias = nn.Parameter(torch.zeros(k))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D) -> (B, K, D)
        h = x.unsqueeze(1) * self.r_in.unsqueeze(0)
        h = F.silu(self.norm1(self.fc1(h) * self.s1.unsqueeze(0)))
        h = self.drop(h)
        h = F.silu(self.norm2(self.fc2(h) * self.s2.unsqueeze(0)))
        h = self.drop(h)
        out = self.head(h).squeeze(-1) * self.head_scale.squeeze(-1).unsqueeze(0) + self.head_bias.unsqueeze(0)
        return out.mean(dim=1)


class ResidualMLP(nn.Module):
    def __init__(self, d_in: int, d_hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.LayerNorm(d_hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _hybrid_rank_bce_loss(logits: torch.Tensor, y: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    """Exact V13 loss: 0.6 * PairwiseRankLoss + 0.4 * WeightedBCE (fallback to BCE if 1 class)."""
    bce = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight)
    pos = logits[y > 0.5]
    neg = logits[y <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return bce
    # Subsample pairs cleanly if batch is huge so pairwise matrix stays <= 256x256
    if pos.numel() > 256:
        pos = pos[torch.randperm(pos.numel(), device=logits.device)[:256]]
    if neg.numel() > 256:
        neg = neg[torch.randperm(neg.numel(), device=logits.device)[:256]]
    diff = neg.unsqueeze(0) - pos.unsqueeze(1)  # want pos > neg => neg - pos < 0
    rank_loss = F.softplus(diff).mean()
    return 0.6 * rank_loss + 0.4 * bce


def _fit_torch_net(
    arch: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    init_tr: np.ndarray | None,
    init_va: np.ndarray | None,
    init_te: np.ndarray | None,
    seed: int = 42,
    max_epochs: int = 35,
    patience: int = 6,
    tanh_bound: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    d_in = X_tr.shape[1]
    d_hid = 128 if d_in <= 160 else 192
    if arch == "swiglu":
        model = SwiGLUResNet(d_in, d_hidden=d_hid, n_blocks=2, dropout=0.2).to(device)
    elif arch == "tabm":
        model = TabMMultiHeadNet(d_in, d_hidden=d_hid, k=8, dropout=0.2).to(device)
    else:
        model = ResidualMLP(d_in, d_hidden=d_hid, dropout=0.2).to(device)

    is_res = init_tr is not None
    # Stratified cap at 120K rows if gigantic so NN training stays fast & clean
    n_tr = len(y_tr)
    if n_tr > 120_000:
        rng = np.random.RandomState(seed)
        idx = rng.choice(n_tr, size=120_000, replace=False)
        X_tr_u, y_tr_u = X_tr[idx], y_tr[idx]
        init_tr_u = init_tr[idx] if is_res else None
    else:
        X_tr_u, y_tr_u, init_tr_u = X_tr, y_tr, init_tr

    pos_rate = float(np.clip(y_tr_u.mean(), 1e-4, 1.0 - 1e-4))
    pos_weight = torch.tensor([(1.0 - pos_rate) / pos_rate], device=device, dtype=torch.float32)

    X_tr_t = torch.as_tensor(np.asarray(X_tr_u, dtype=np.float32), device=device)
    y_tr_t = torch.as_tensor(np.asarray(y_tr_u, dtype=np.float32), device=device)
    b_tr_t = torch.as_tensor(np.asarray(init_tr_u, dtype=np.float32), device=device) if is_res else None

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-4)
    batch_size = min(2048, max(64, len(y_tr_u) // 25))

    def infer(X_np: np.ndarray, base_np: np.ndarray | None) -> np.ndarray:
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X_np), 8192):
                xb = torch.as_tensor(X_np[i : i + 8192], device=device, dtype=torch.float32)
                raw = model(xb)
                if base_np is not None:
                    bb = torch.as_tensor(base_np[i : i + 8192], device=device, dtype=torch.float32)
                    raw = bb + tanh_bound * torch.tanh(raw)
                out.append(raw.detach().float().cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    best_auc = -1.0
    best_state = None
    bad = 0
    y_va_int = np.asarray(y_va, dtype=int)

    for _epoch in range(max_epochs):
        model.train()
        perm = torch.randperm(len(y_tr_u), device=device)
        for idx_b in perm.split(batch_size):
            opt.zero_grad(set_to_none=True)
            raw = model(X_tr_t[idx_b])
            logits = (b_tr_t[idx_b] + tanh_bound * torch.tanh(raw)) if is_res else raw
            loss = _hybrid_rank_bce_loss(logits, y_tr_t[idx_b], pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        pv = infer(X_va, init_va)
        auc_v = float(roc_auc_score(y_va_int, pv))
        if auc_v > best_auc + 1e-5:
            best_auc = auc_v
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    pv_best = infer(X_va, init_va)
    pt_best = infer(X_te, init_te)
    del model, X_tr_t, y_tr_t, b_tr_t
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return pv_best, pt_best


# ======================================================================
# 4. Run all 5 Stage-2 groups with per-model disk caching
# ======================================================================
def _run_4branches(
    prefix: str,
    X_tr: np.ndarray,
    X_va: np.ndarray,
    X_te: np.ndarray,
    y_tr_int: np.ndarray,
    y_va_int: np.ndarray,
    k_tr_mask: np.ndarray,
    z_tr_all: np.ndarray,
    z_va: np.ndarray,
    z_te: np.ndarray,
    use_res: bool,
    cache_dir: Path,
    seed: int,
    stop_mask=None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]]]:
    """Train/load the 4 supervised groups (TR-Tree, TR-Net, SA-Tree, SA-Net) on a given feature matrix."""
    if use_res:
        if stop_mask is None: stop_mask=slice(None)
        X_r_va,y_r_va,z_r_va=X_va[stop_mask],y_va_int[stop_mask],z_va[stop_mask]
        X_r_tr = X_tr[k_tr_mask]
        y_r_tr = y_tr_int[k_tr_mask]
        z_r_tr = z_tr_all[k_tr_mask]
    else:
        X_r_tr, y_r_tr, z_r_tr = X_tr, y_tr_int, None

    def cached_run(tag: str, fn):
        p = cache_dir / f"{prefix}_{tag}.npz"
        if p.exists():
            with np.load(p) as z:
                return z["val"].astype(np.float64), z["test"].astype(np.float64)
        pv, pt = fn()
        assert np.isfinite(pv).all() and np.isfinite(pt).all(), tag
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, val=pv, test=pt)
        tmp.replace(p)
        print(f"  [stage2:{prefix}] {tag:16s} stop_auc={roc_auc_score(y_r_va if tag.startswith('TR_') else y_va_int, pv)*100:.4f}%", flush=True)
        return pv, pt

    val_g: dict[str, dict[str, np.ndarray]] = {g: {} for g in ("TR-Tree", "TR-Net", "SA-Tree", "SA-Net")}
    test_g: dict[str, dict[str, np.ndarray]] = {g: {} for g in ("TR-Tree", "TR-Net", "SA-Tree", "SA-Net")}

    if use_res and X_r_tr.shape[1] > 0:
        for nm, fn in [
            ("lgb", lambda: _fit_lgb(X_r_tr, y_r_tr, X_r_va, y_r_va, X_te, z_r_tr, z_r_va, z_te, False, seed)),
            ("lgb_et", lambda: _fit_lgb(X_r_tr, y_r_tr, X_r_va, y_r_va, X_te, z_r_tr, z_r_va, z_te, True, seed + 1)),
        ]:
            val_g["TR-Tree"][nm], test_g["TR-Tree"][nm] = cached_run(f"TR_Tree_{nm}", fn)
        if HAS_CATBOOST:
            val_g["TR-Tree"]["cat"], test_g["TR-Tree"]["cat"] = cached_run(
                "TR_Tree_cat",
                lambda: _fit_catboost(X_r_tr, y_r_tr, X_r_va, y_r_va, X_te, z_r_tr, z_r_va, z_te, seed),
            )
        if HAS_XGBOOST:
            val_g["TR-Tree"]["xgb"], test_g["TR-Tree"]["xgb"] = cached_run(
                "TR_Tree_xgb",
                lambda: _fit_xgboost(X_r_tr, y_r_tr, X_r_va, y_r_va, X_te, z_r_tr, z_r_va, z_te, seed),
            )
        for arch in ("swiglu", "tabm", "mlp"):
            val_g["TR-Net"][arch], test_g["TR-Net"][arch] = cached_run(
                f"TR_Net_{arch}",
                lambda a=arch: _fit_torch_net(a, X_r_tr, y_r_tr, X_r_va, y_r_va, X_te, z_r_tr, z_r_va, z_te, seed),
            )

    if X_tr.shape[1] > 0:
        for nm, fn in [
            ("lgb", lambda: _fit_lgb(X_tr, y_tr_int, X_va, y_va_int, X_te, None, None, None, False, seed)),
            ("lgb_et", lambda: _fit_lgb(X_tr, y_tr_int, X_va, y_va_int, X_te, None, None, None, True, seed + 1)),
        ]:
            val_g["SA-Tree"][nm], test_g["SA-Tree"][nm] = cached_run(f"SA_Tree_{nm}", fn)
        if HAS_CATBOOST:
            val_g["SA-Tree"]["cat"], test_g["SA-Tree"]["cat"] = cached_run(
                "SA_Tree_cat",
                lambda: _fit_catboost(X_tr, y_tr_int, X_va, y_va_int, X_te, None, None, None, seed),
            )
        if HAS_XGBOOST:
            val_g["SA-Tree"]["xgb"], test_g["SA-Tree"]["xgb"] = cached_run(
                "SA_Tree_xgb",
                lambda: _fit_xgboost(X_tr, y_tr_int, X_va, y_va_int, X_te, None, None, None, seed),
            )
        for arch in ("swiglu", "tabm", "mlp"):
            val_g["SA-Net"][arch], test_g["SA-Net"][arch] = cached_run(
                f"SA_Net_{arch}",
                lambda a=arch: _fit_torch_net(a, X_tr, y_tr_int, X_va, y_va_int, X_te, None, None, None, seed),
            )

    return val_g, test_g


