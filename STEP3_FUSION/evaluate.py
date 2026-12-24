def split_one(tm,mask,y):
    from sklearn.model_selection import train_test_split
    import numpy as np
    ids=np.flatnonzero(mask)
    if len(ids)==0 or tm[mask].nunique()!=1:raise ValueError('Expected exactly one usable OOF timestamp')
    if np.bincount(y[ids],minlength=2).min()<2:raise ValueError('Insufficient examples in one class')
    train,stop=train_test_split(ids,test_size=.18,random_state=42,stratify=y[ids])
    fit=(tm<tm[mask].iloc[0]).to_numpy(dtype=bool,copy=True)
    fit[train]=True
    fit[stop]=False
    assert all(np.unique(y[ix]).size==2 for ix in (mask&fit,mask&~fit))
    assert np.all(~fit[stop]) and not np.intersect1d(train,stop).size
    return fit
"""Locked evaluation. Only the scorer uses test targets for metrics."""
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from fusion_config import seeds_for,ALL_12_TASKS
import cache_io as cio, hierarchical_fusion as h, fusion
import ratios,stage2_models as s
cfg=dict(sel_width=32,train_quantile=.82,prior=1,strength=1.,assoc_step=2,ce_width=16)
assert s.HAS_CATBOOST
s.HAS_XGBOOST=False
root=Path('results/locked')
def run(t):
    slug=t.replace('/','__')
    base=Path('results/base')/slug
    d=root/slug;d.mkdir(parents=True,exist_ok=True)
    ce=Path('results/ratio2')/slug
    seeds=seeds_for(t)
    if not all((ce/f'{part}_16_{seed}.npy').exists() for seed in seeds for part in ('val','test')):
        ratios.run(t,cfg['assoc_step'],final=True,widths=(cfg['ce_width'],))
    frames=cio.tables(t,['train','val'])
    tr=frames['train'];m=cio.spec(t)
    y=tr[m['target_col']].to_numpy(int)
    v=frames['val'][m['target_col']].to_numpy(int)
    n=len(y);nv=len(v)
    tm=tr[m['time_col']]; fit=(tm<tm.quantile(cfg['train_quantile'])).to_numpy()
    cfg.pop("early_stop",None)
    z=np.load(base/'stage2_feats.npz')
    o=np.load(base/'train_0_oof.npz')
    mask=o['mask'].astype(bool)
    assert np.array_equal(y,o['y'])
    # Preserve time order and require true OOF scores on both sides.
    def valid_split(f):
        return all(np.unique(y[idx]).size==2 for idx in (f&mask,~f&mask))
    if tm[mask].nunique()==1:
        fit=split_one(tm,mask,y)
        cfg['early_stop']='single_time_stratified_seed42_18pct'
    elif not valid_split(fit):
        for cutoff in sorted(tm[mask].unique(),key=lambda x:abs(x-tm.quantile(.82))):
            fit=(tm<cutoff).to_numpy()
            if valid_split(fit):break
        else: raise ValueError("Insufficient two-class OOF history for temporal early stop")
    print("OOF fit/stop",sum(fit&mask),sum(~fit&mask),flush=True)
    k=h.clip_logit(np.where(mask,o['p'],.5))
    a,b=s.fit_platt(k[fit],y[fit],mask[fit]);offset=a*k+b
    def load(folder,w):
        return [np.mean([h.clip_logit(np.load(folder/f'{split}_{w}_{seed}.npy')) for seed in seeds],axis=0) for split in ('val','test')]
    kv,kt=load(base,0);cv,ct=load(ce,16)
    assert (n,nv,len(kt))==(int(z['n_train']),int(z['n_val']),int(z['n_test']))
    target=a*np.r_[kv,kt]+b
    cols={'CE':json.loads((ce/'spec.json').read_text())['cols']}
    assert len(set(cols['CE']))==16 and cols['CE']==json.loads((base/'ce_audit.json').read_text())['cols']
    for kind,width in [('full',None),('sel',cfg['sel_width'])]:
        X=z['X_'+kind][:,:width].copy()
        names=z[kind+'_names'][:width].tolist()
        cols[kind]=names
        prefix=kind+str(width or '')
        hh=hashlib.sha256()
        for data in [X,y,fit,mask,offset,target]:hh.update(memoryview(np.ascontiguousarray(data)).cast("B"))
        hh.update(str(cfg).encode())
        p=d/(prefix+'.sha256')
        if p.exists():assert p.read_text()==hh.hexdigest(),'stale inputs'
        else:p.write_text(hh.hexdigest())
        if (base/'reuse.json').exists():
            import shutil
            prev=Path(json.loads((base/'reuse.json').read_text())['base']).parents[1]/'locked'/slug
            if (prev/p.name).exists() and (prev/p.name).read_text()==hh.hexdigest():
                files=list(prev.glob(prefix+'_*.npz'))
                for f in files:
                    if not (d/f.name).exists():
                        tmp=d/(f.name+'.tmp')
                        shutil.copy2(f,tmp)
                        tmp.replace(d/f.name)
                print('STEP3 matching branches',prefix,len(files),flush=True)
        s._run_4branches(prefix,X[:n][fit],X[:n][~fit],X[n:],y[fit],y[~fit],mask[fit],offset[fit],offset[~fit],target,True,d,42,stop_mask=mask[~fit])
        del X

    (d/'selected.json').write_text(json.dumps(cols,indent=2))
    z.close()
    o.close()
    fusion.predict(Path('results'),t,v,seeds,d)
    print('PREDICTED',t,flush=True)
def score_one(t):
    fusion.score(t,root/t.replace('/','__'),cio.tables(t,['test'])['test'][cio.spec(t)['target_col']].to_numpy(int))
