"""Frozen clipped S2. The fit receives validation labels only."""
import json
from pathlib import Path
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


def fit_fisher_eb(
    y_bool: np.ndarray,
    Z_val: np.ndarray,
    reg: float = 0.05,
    k_shrink: float = 1.0,
    c_floor: float = 500.0,
    cap: float = 0.98,
) -> tuple[np.ndarray, dict]:
    """Non-negative covariance-aware Fisher-LDA weights shrunk toward anchor F (col 0)."""
    u = Z_val[y_bool]
    v = Z_val[~y_bool]
    diff = u.mean(axis=0) - v.mean(axis=0)
    cov = np.cov(u, rowvar=False, bias=True) + np.cov(v, rowvar=False, bias=True)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    L = np.linalg.cholesky(cov + np.eye(len(diff)) * reg)
    raw = nnls(L.T, np.linalg.solve(L, diff))[0]
    if raw.sum() <= 1e-12:
        raw = np.zeros(len(diff), dtype=np.float64)
        raw[0] = 1.0
    else:
        raw = raw / raw.sum()

    base_auc = h.fast_auc(y_bool, Z_val[:, 0])
    best_auc = h.fast_auc(y_bool, Z_val @ raw)
    n = len(y_bool)
    floor = n / (n + c_floor)
    delta = best_auc - base_auc
    if delta <= 1e-9:
        w = np.zeros(len(raw), dtype=np.float64)
        w[0] = 1.0
        return w, dict(base_auc=base_auc, best_auc=best_auc, lam=0.0, weights=w.tolist())

    p = int(y_bool.sum())
    q = n - p
    u0 = float(np.clip(base_auc, 0.5, 0.995))
    var0 = (u0 * (1.0 - u0) + (p - 1) * (u0 / (2.0 - u0) - u0 * u0) + (q - 1) * (2.0 * u0 * u0 / (1.0 + u0) - u0 * u0)) / (
        p * q
    )
    a, b = Z_val[:, 0], Z_val @ raw
    if n > 50_000:
        idx = np.linspace(0, n - 1, 20_000, dtype=int)
        a, b = a[idx], b[idx]
    corr = float(np.corrcoef(a, b)[0, 1]) if (np.ptp(a) > 1e-12 and np.ptp(b) > 1e-12) else 0.0
    v_delta = max(1e-10, 2.0 * (1.0 - float(np.clip(corr, 0.0, 0.99))) * max(var0, 1e-10))
    lam = float(np.clip((delta * delta) / (delta * delta + k_shrink * v_delta), floor, max(floor, cap)))
    w = lam * raw
    w[0] += 1.0 - lam
    w = w / w.sum()
    return w, dict(base_auc=base_auc, best_auc=best_auc, fit_auc=h.fast_auc(y_bool, Z_val @ w), lam=lam, weights=w.tolist())



def fit_fold(y,b,s,gate,i,j):
    v=y[i]
    groups={}
    for (kind,g),xs in b.items():
     if gate and g.startswith('TR'):continue
     groups.setdefault(g if kind=='full' else 'FL',[]).extend(xs)
    sup=[]
    for group in ['TR-Tree','TR-Net','SA-Tree','SA-Net','FL']:
     if group not in groups:continue
     xs=groups[group]
     av,bv,_=h.fuse_within_group(v,{p:r[i] for p,r in enumerate(xs)},{p:r[j] for p,r in enumerate(xs)})
     sup.append(h.probit_by_ref(av,bv))
    k,ct=s;args=[k[:,i],k[:,j],ct[:,i],ct[:,j]]
    kv,kt,cv,ce=agg_ce_seeds_rowwise(*args,margin=3.)
    _,_,fm=h.fuse_foundation_F(v,kv,kt,cv,ce)
    rho=fm['rho']+.5*(1-fm['shrink'])*(fm['ce_val_auc']>fm['k_val_auc'])
    a,aa=h.zscore_by_ref(kv,kt);q,qq=h.zscore_by_ref(cv,ce)
    f=h.probit_by_ref(*h.zscore_by_ref((1-rho)*a+rho*q,(1-rho)*aa+rho*qq))
    A,B=[np.column_stack([x[l] for x in [f]+sup]) for l in [0,1]]
    w,_=fit_fisher_eb(v,A)
    base=A@w;pred=B@w
    raw_weights=w.tolist()
    ww=w.copy();ww[0]=0;alpha=0;eff=np.full(len(j),w[0])
    if ww.sum()>1e-6:
     ww/=ww.sum();u=np.exp(-abs(A[:,0]));ut=np.exp(-abs(B[:,0]))-u.mean()
     diff=(u-u.mean())*(A@ww-A[:,0]);best=orig=h.fast_auc(v,base)
     for z0 in np.linspace(-.5,.5,21):
      val=h.fast_auc(v,base+z0*diff)
      if val>best+1e-9:alpha=z0;best=val
     if alpha:alpha*=h.hanley_mcneil_shrink(v,base,base+alpha*diff,orig,best)[0]
     pred+=alpha*ut*(B@ww-B[:,0]);eff=w[0]-alpha*ut
    clipped=np.clip(eff,0,1)
    bounded=pred.copy()
    under=eff<0;over=eff>1
    if under.any() or over.any():
     assert abs(ww.sum()-1)<1e-10 and np.all(ww>=0)
     sup_score=B@ww
     np.testing.assert_allclose(pred,eff*B[:,0]+(1-eff)*sup_score,atol=1e-10)
     bounded[under]=sup_score[under]
     bounded[over]=B[over,0]

    meta=dict(groups=['F']+[g for g in ['TR-Tree','TR-Net','SA-Tree','SA-Net','FL'] if g in groups],
              weights=raw_weights,rho=float(rho),alpha=float(alpha),n_clipped=int((under|over).sum()),gate=bool(gate))
    return dict(Native=kt,CE=ce,F=(1-rho)*aa+rho*qq,S2=bounded,w_F=clipped),meta

def predict(root,t,y,seeds,d):
    root=Path(root)
    slug=t.replace('/','__')
    src=root/'locked'/slug
    y=np.asarray(y,bool)
    n=len(y)
    blocks={}
    for path in sorted(src.glob('*.npz')):
        if not path.name.startswith(('full_','sel32_')):continue
        kind,family,model,_=path.stem.split('_',3)
        with np.load(path) as z:
            blocks.setdefault((kind,family+'-'+model),[]).append(z['test'].astype(float))
    expected={(kind,g) for kind in ('full','sel32') for g in ('SA-Tree','SA-Net','TR-Tree','TR-Net')}
    if set(blocks)!=expected or any(len(xs)!=3 for xs in blocks.values()):
        raise ValueError(f'Expected 24 branch caches for {t}, found {list(blocks)}')
    raw=[]
    for folder,width in [('base',0),('ratio2',16)]:
        raw.append([np.concatenate([h.clip_logit(np.load(root/folder/slug/f'{part}_{width}_{seed}.npy'))
                                   for part in ('val','test')]) for seed in seeds])
    s=np.array(raw)
    with np.load(root/'base'/slug/'train_0_oof.npz') as z:
        mask=z['mask'].astype(bool)
    gate=mask.mean()<.5 and mask.sum()<50000
    if not np.isfinite(s).all() or any(x.shape!=(s.shape[-1],) or not np.isfinite(x).all() for xs in blocks.values() for x in xs):
        raise ValueError('Invalid branch prediction length or nonfinite score')
    if min(y.sum(),(~y).sum())<5:raise ValueError('Five stratified folds require five examples per class')
    oof=np.full(n,np.nan)
    scores=[]
    fits=[]
    for i,j in StratifiedKFold(5,shuffle=True,random_state=42).split(y,y):
        result,m=fit_fold(y,blocks,s,gate,i,j)
        oof[j]=result['S2']
        scores.append(100*h.fast_auc(y[j],oof[j]))
        fits.append(m)
    result,m=fit_fold(y,blocks,s,gate,np.arange(n),np.arange(n,s.shape[-1]))
    if not all(np.isfinite(x).all() for x in [oof,*result.values()]):raise ValueError('Nonfinite fusion')
    d.mkdir(exist_ok=True,parents=True)
    tmp=d/'pred.tmp.npz'
    np.savez_compressed(tmp,**result,oof=oof)
    tmp.replace(d/'pred.npz')
    report=dict(task=t,seeds=seeds,fold_auc=scores,cv5=float(np.mean(scores)),folds=fits,final=m)
    (d/'weights.json').write_text(json.dumps(report,indent=2))
    return result,report

def score(t,d,y):
    with np.load(d/'pred.npz') as z:
        row={key:100*h.roc_auc_score(y,z[key]) for key in ('Native','CE','F','S2')}
    row.update(task=t,cv5=json.loads((d/'weights.json').read_text())['cv5'],delta_S2_pp=row['S2']-row['Native'])
    tmp=d/'score.tmp.json'
    tmp.write_text(json.dumps(row,indent=2))
    tmp.replace(d/'score.json')
    print(row,flush=True)
    return row
