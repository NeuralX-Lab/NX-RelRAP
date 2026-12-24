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

from catboost import CatBoostClassifier, Pool as CatPool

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
def lgb_fit(x,y,base,xt,bt,extra,n,rounds=None,stop=None):
    seed=42+int(extra)
    extra_trees=extra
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

    tr=lgb.Dataset(x,label=y,init_score=base)
    if rounds is None:
        sx,sy,sb=stop
        va=lgb.Dataset(sx,label=sy,init_score=sb,reference=tr)
        model=lgb.train(params,tr,num_boost_round=1200,valid_sets=[va],callbacks=[lgb.early_stopping(60,verbose=False)])
        return int(model.best_iteration)
    model=lgb.train(params,tr,num_boost_round=rounds)
    p=model.predict(xt,raw_score=True)
    return p if bt is None else p+bt

def cat_fit(x,y,base,xt,bt,device,rounds=None,stop=None):
    model=CatBoostClassifier(iterations=rounds or 1500,learning_rate=.04,depth=6,l2_leaf_reg=6.,
        eval_metric="Logloss" if device=="GPU" else "AUC",random_seed=42,task_type=device,
        thread_count=6,allow_writing_files=False,verbose=False)
    data=CatPool(x,y,baseline=base)
    if rounds is None:
        sx,sy,sb=stop
        model.fit(data,eval_set=CatPool(sx,sy,baseline=sb),use_best_model=True,early_stopping_rounds=80)
        return int(model.tree_count_)
    model.fit(data,use_best_model=False)
    # Predict on the raw matrix and add the residual offset exactly once.
    p=model.predict(xt,prediction_type="RawFormulaVal")
    return p if bt is None else p+bt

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


def net_fit(arch,X_tr,y_tr,init_tr,X_te,init_te,rounds=None,stop=None):
    seed=42
    max_epochs=35
    tanh_bound=1.5
    patience=6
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
    X_tr_u,y_tr_u,init_tr_u=X_tr,y_tr,init_tr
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
    best_epoch=0
    bad=0
    for _epoch in range(rounds or max_epochs):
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

        if rounds is None:
            sx,sy,sb=stop
            auc=float(roc_auc_score(sy,infer(sx,sb)))
            if auc>best_auc+1e-5:
                best_epoch=_epoch+1
                best_auc=auc
                bad=0
            else:
                bad+=1
                if bad>=patience:break
    return best_epoch if rounds is None else infer(X_te,init_te)
