import numpy as np
from scipy.optimize import nnls
from sklearn.model_selection import StratifiedKFold
import hierarchical_fusion as h
def agg_ce_seeds_rowwise(
    k_vs: list[np.ndarray],
    k_ts: list[np.ndarray],
    c_vs: list[np.ndarray],
    c_ts: list[np.ndarray],
    margin: float = 3.0,
    beta: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly per-row, causal K-anchored deadzone seed aggregation for CE.

    When CE seeds agree within normal val inter-seed noise (<= margin * sigma_seed_val),
    reduces exactly to equal-weight logit mean. When seeds diverge beyond the 3-sigma
    deadzone on a row (e.g. an ICL context-batch outlier), smoothly downweights the
    seed(s) that deviate most from native K (calibrated by val mu/sigma).
    """
    kv = np.mean(k_vs, axis=0)
    kt = np.mean(k_ts, axis=0)
    if len(c_vs) <= 1:
        return kv, kt, np.mean(c_vs, axis=0), np.mean(c_ts, axis=0)

    Cv = np.stack(c_vs, axis=0)
    Ct = np.stack(c_ts, axis=0)
    sp_v = np.std(Cv, axis=0)
    sp_t = np.std(Ct, axis=0)
    sig_seed_v = float(np.sqrt(np.mean(sp_v * sp_v))) + 1e-8
    gv = np.maximum(0.0, sp_v / sig_seed_v - margin)
    gt = np.maximum(0.0, sp_t / sig_seed_v - margin)

    mu_v = float(np.mean(Cv - kv[None, :]))
    sig_ck = float(np.sqrt(np.mean((Cv - kv[None, :] - mu_v) ** 2))) + 1e-8
    dv = np.abs(Cv - kv[None, :] - mu_v) / sig_ck
    dt = np.abs(Ct - kt[None, :] - mu_v) / sig_ck

    lv = -beta * gv[None, :] * dv
    lv -= lv.max(axis=0, keepdims=True)
    wv = np.exp(lv)
    wv /= wv.sum(axis=0, keepdims=True)

    lt = -beta * gt[None, :] * dt
    lt -= lt.max(axis=0, keepdims=True)
    wt = np.exp(lt)
    wt /= wt.sum(axis=0, keepdims=True)
    return kv, kt, np.sum(wv * Cv, axis=0), np.sum(wt * Ct, axis=0)


def fit_fisher(yb: np.ndarray, Z: np.ndarray, reg: float = 0.05) -> np.ndarray:
    u, v = Z[yb], Z[~yb]
    diff = u.mean(axis=0) - v.mean(axis=0)
    cov = np.cov(u, rowvar=False, bias=True) + np.cov(v, rowvar=False, bias=True)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=np.float64)
    L = np.linalg.cholesky(cov + np.eye(Z.shape[1], dtype=np.float64) * reg)
    w = nnls(L.T, np.linalg.solve(L, diff))[0]
    if w.sum() <= 1e-12:
        w = np.zeros(Z.shape[1], dtype=np.float64)
        w[0] = 1.0
    else:
        w /= w.sum()
    return w


def eb_lam_from_delta(yb: np.ndarray, z0: np.ndarray, z1: np.ndarray, delta: float, k_shrink: float = 4.0, cap: float = 0.90) -> float:
    if delta <= 1e-9:
        return 0.0
    a0 = h.fast_auc(yb, z0)
    n = len(yb)
    p = int(yb.sum())
    q = n - p
    u0 = float(np.clip(a0, 0.5, 0.995))
    var0 = (u0 * (1.0 - u0) + (p - 1) * (u0 / (2.0 - u0) - u0 * u0) + (q - 1) * (2.0 * u0 * u0 / (1.0 + u0) - u0 * u0)) / max(p * q, 1)
    a, b = z0, z1
    if n > 50_000:
        idx = np.linspace(0, n - 1, 20_000, dtype=int)
        a, b = a[idx], b[idx]
    corr = float(np.corrcoef(a, b)[0, 1]) if (np.ptp(a) > 1e-12 and np.ptp(b) > 1e-12) else 0.0
    vd = max(1e-10, 2.0 * (1.0 - float(np.clip(corr, 0.0, 0.99))) * max(var0, 1e-10))
    return float(np.clip((delta * delta) / (delta * delta + k_shrink * vd), 0.0, cap))


def fit_and_predict_oof_fisher(
    y_int: np.ndarray,
    Z_fit: np.ndarray,
    Z_eval: np.ndarray,
    reg: float = 0.05,
) -> tuple[np.ndarray, dict]:
    yb = y_int == 1
    rw = fit_fisher(yb, Z_fit, reg=reg)

    # Inner 5-fold OOF of raw Fisher weights to choose unbiased shrinkage lam* in [0, 1]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_raw = np.zeros(len(y_int), dtype=np.float64)
    for ti, vi in skf.split(Z_fit, y_int):
        oof_raw[vi] = Z_fit[vi] @ fit_fisher(yb[ti], Z_fit[ti], reg=reg)

    lams = np.linspace(0.0, 1.0, 41)
    lam_star = float(max(lams, key=lambda l: h.fast_auc(yb, (1.0 - l) * Z_fit[:, 0] + l * oof_raw)))

    w = lam_star * rw
    w[0] += 1.0 - lam_star
    w /= w.sum()
    bv = Z_fit @ w
    bt = Z_eval @ w

    # FIRE-inspired strictly-bounded 1-parameter boundary-uncertainty gate (EB-shrunk toward 0)
    a_eff = 0.0
    ws = w.copy()
    ws[0] = 0.0
    if ws.sum() > 1e-6:
        ws /= ws.sum()
        dv = (Z_fit @ ws) - Z_fit[:, 0]
        dt = (Z_eval @ ws) - Z_eval[:, 0]
        uv = np.exp(-np.abs(Z_fit[:, 0]))
        ut = np.exp(-np.abs(Z_eval[:, 0]))
        mu_u = float(uv.mean())
        uv_c, ut_c = uv - mu_u, ut - mu_u
        ba = h.fast_auc(yb, bv)
        best_a, best_auc = 0.0, ba
        for a in np.linspace(-0.5, 0.5, 21):
            sc = h.fast_auc(yb, bv + a * uv_c * dv)
            if sc > best_auc + 1e-9:
                best_auc = sc
                best_a = float(a)
        if abs(best_a) > 1e-9:
            lg = eb_lam_from_delta(yb, bv, bv + best_a * uv_c * dv, best_auc - ba, k_shrink=4.0, cap=0.90)
            a_eff = float(lg * best_a)
        pred_eval = bt + a_eff * ut_c * dt
    else:
        pred_eval = bt

    return pred_eval, dict(weights=w, lam_oof=lam_star, gate_a=a_eff)


