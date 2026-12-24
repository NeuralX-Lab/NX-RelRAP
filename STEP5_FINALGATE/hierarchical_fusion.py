"""Reference transforms and validation-only within-group fits."""
from __future__ import annotations

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

GROUP_ORDER = ("F", "TR-Tree", "TR-Net", "SA-Tree", "SA-Net", "FL")


def clip_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def zscore_by_ref(ref: np.ndarray, target: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    r = np.asarray(ref, dtype=np.float64)
    mu = float(np.mean(r))
    sd = float(np.std(r))
    if not np.isfinite(sd) or sd < 1e-8:
        zr = np.zeros_like(r)
        zt = None if target is None else np.zeros_like(np.asarray(target, dtype=np.float64))
        return zr, zt
    zr = (r - mu) / sd
    zt = None if target is None else (np.asarray(target, dtype=np.float64) - mu) / sd
    return zr, zt


def probit_by_ref(ref: np.ndarray, target: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Reference-distribution Probit mapping: u(s) = Phi^{-1}((L + R + 1) / (2 * (n + 1)))."""
    a = np.asarray(ref, dtype=np.float64)
    n = len(a)
    if np.ptp(a) < 1e-12:
        za = np.zeros(n, dtype=np.float64)
        zb = None if target is None else np.zeros(len(target), dtype=np.float64)
        return za, zb
    s = np.sort(a)
    la = np.searchsorted(s, a, side="left")
    ra = np.searchsorted(s, a, side="right")
    za = ndtri((la + ra + 1.0) / (2.0 * (n + 1.0)))
    if target is None:
        return za, None
    b = np.asarray(target, dtype=np.float64)
    lb = np.searchsorted(s, b, side="left")
    rb = np.searchsorted(s, b, side="right")
    zb = ndtri((lb + rb + 1.0) / (2.0 * (n + 1.0)))
    return za, zb


def fast_auc(y_bool: np.ndarray, scores: np.ndarray) -> float:
    p = int(y_bool.sum())
    n = len(y_bool)
    q = n - p
    if p == 0 or q == 0:
        return 0.5
    return float((rankdata(scores)[y_bool].sum() - p * (p + 1) / 2.0) / (p * q))


def hanley_mcneil_shrink(
    y_bool: np.ndarray,
    base_scores: np.ndarray,
    best_scores: np.ndarray,
    base_auc: float,
    best_auc: float,
) -> tuple[float, float, float]:
    """Compute Empirical Bayes shrinkage lambda toward anchor using paired Hanley-McNeil variance."""
    n = len(y_bool)
    h = n / (n + 2000.0)
    delta = best_auc - base_auc
    if delta <= 1e-9:
        return float(h), 0.0, 0.0
    p = int(y_bool.sum())
    q = n - p
    u = float(np.clip(base_auc, 0.5, 0.995))
    var0 = (u * (1.0 - u) + (p - 1) * (u / (2.0 - u) - u * u) + (q - 1) * (2.0 * u * u / (1.0 + u) - u * u)) / (
        p * q
    )
    a, b = base_scores, best_scores
    if n > 50_000:
        idx = np.linspace(0, n - 1, 20_000, dtype=int)
        a, b = a[idx], b[idx]
    corr = float(np.corrcoef(rankdata(a), rankdata(b))[0, 1]) if (np.ptp(a) > 1e-12 and np.ptp(b) > 1e-12) else 0.0
    if not np.isfinite(corr):
        corr = 0.0
    v_delta = max(1e-10, 2.0 * (1.0 - float(np.clip(corr, 0.0, 0.99))) * max(var0, 1e-10))
    lam = float(np.clip((delta * delta) / (delta * delta + 4.0 * v_delta), h, max(h, 0.90)))
    return lam, float(v_delta), float(corr)


def fuse_within_group(
    y_val: np.ndarray,
    val_models: dict[str, np.ndarray],
    test_models: dict[str, np.ndarray],
    prior_multipliers: dict[str, float] | None = None,
    use_probit: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Within-group fusion: Probit (or z-score for logits) + adaptive temperature Softmax."""
    names = [k for k in val_models if val_models[k] is not None and np.isfinite(val_models[k]).all()]
    if not names:
        raise ValueError("Empty model dictionary in fuse_within_group")
    y_bool = np.asarray(y_val, dtype=int) == 1
    n_val = len(y_bool)
    beta = 500.0 * n_val / (n_val + 2000.0)

    if len(names) == 1:
        nm = names[0]
        zv, zt = zscore_by_ref(val_models[nm], test_models[nm])
        auc_v = fast_auc(y_bool, zv)
        meta = dict(
            beta=float(beta),
            models={nm: dict(val_auc=float(auc_v), weight=1.0, prior=float((prior_multipliers or {}).get(nm, 1.0)))},
            group_val_auc=float(auc_v),
        )
        return zv, zt, meta

    aucs = []
    priors = []
    v_list, t_list = [], []
    for nm in names:
        v_raw = np.asarray(val_models[nm], dtype=np.float64)
        t_raw = np.asarray(test_models[nm], dtype=np.float64)
        aucs.append(fast_auc(y_bool, v_raw))
        priors.append(float((prior_multipliers or {}).get(nm, 1.0)))
        if use_probit:
            zv, zt = probit_by_ref(v_raw, t_raw)
        else:
            zv, zt = zscore_by_ref(v_raw, t_raw)
        v_list.append(zv)
        t_list.append(zt)

    aucs_arr = np.asarray(aucs, dtype=np.float64)
    priors_arr = np.asarray(priors, dtype=np.float64)
    exps = priors_arr * np.exp(np.clip(beta * (aucs_arr - aucs_arr.max()), -40.0, 0.0))
    w = exps / np.maximum(exps.sum(), 1e-12)

    v_mix = sum(wi * vi for wi, vi in zip(w, v_list))
    t_mix = sum(wi * ti for wi, ti in zip(w, t_list))
    v_out, t_out = zscore_by_ref(v_mix, t_mix)
    meta = dict(
        beta=float(beta),
        models={
            nm: dict(val_auc=float(a), weight=float(wi), prior=float(pr))
            for nm, a, wi, pr in zip(names, aucs, w, priors)
        },
        group_val_auc=float(fast_auc(y_bool, v_out)),
    )
    return v_out, t_out, meta


def fuse_foundation_F(
    y_val: np.ndarray,
    k_val_logit: np.ndarray,
    k_test_logit: np.ndarray,
    ce_val_logit: np.ndarray | None,
    ce_test_logit: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Stage-1 fusion F = Z((1 - rho) * Z(K) + rho * Z(CE)) with EB shrinkage toward K."""
    zk_v, zk_t = zscore_by_ref(k_val_logit, k_test_logit)
    y_bool = np.asarray(y_val, dtype=int) == 1
    k_auc = fast_auc(y_bool, zk_v)
    if ce_val_logit is None or ce_test_logit is None or np.ptp(ce_val_logit) < 1e-12:
        return zk_v, zk_t, dict(rho_raw=0.0, rho=0.0, shrink=0.0, k_val_auc=k_auc, ce_val_auc=k_auc, f_val_auc=k_auc)

    zce_v, zce_t = zscore_by_ref(ce_val_logit, ce_test_logit)
    ce_auc = fast_auc(y_bool, zce_v)

    best_rho = 0.0
    best_auc = k_auc
    for rho in np.linspace(0.0, 1.0, 41):
        cand = (1.0 - rho) * zk_v + rho * zce_v
        sc = fast_auc(y_bool, cand)
        if sc > best_auc + 1e-12:
            best_auc = sc
            best_rho = float(rho)

    if best_rho <= 1e-12:
        rho_final = 0.0
        lam, v_d, corr = 0.0, 0.0, 1.0
    else:
        best_mix_v = (1.0 - best_rho) * zk_v + best_rho * zce_v
        lam, v_d, corr = hanley_mcneil_shrink(y_bool, zk_v, best_mix_v, k_auc, best_auc)
        rho_final = float(lam * best_rho)

    fv_raw = (1.0 - rho_final) * zk_v + rho_final * zce_v
    ft_raw = (1.0 - rho_final) * zk_t + rho_final * zce_t
    fv, ft = zscore_by_ref(fv_raw, ft_raw)
    return fv, ft, dict(
        k_val_auc=float(k_auc),
        ce_val_auc=float(ce_auc),
        rho_raw=float(best_rho),
        raw_val_auc=float(best_auc),
        shrink=float(lam),
        v_delta=float(v_d),
        corr=float(corr),
        rho=float(rho_final),
        f_val_auc=float(fast_auc(y_bool, fv)),
    )


