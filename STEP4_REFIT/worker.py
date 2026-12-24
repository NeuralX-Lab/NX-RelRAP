# STEP4_REFIT | Train-only and Train+Val candidates.
"""Read-only four-seed caches. Fit both protocols before loading test labels."""
import argparse, gc, hashlib, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
import fusion, models
from hierarchical_fusion import clip_logit
from tasks import ALL_12_TASKS,seeds_for
from split import split_one

def save(path,**data):
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**data)
    tmp.replace(path)

def record(path,data):
    tmp=path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)

def holdout(tm,y,mask):
    if tm[mask].nunique()==1:return split_one(tm,mask,y)
    q=tm.quantile(.82)
    for threshold in [q]+sorted(tm[mask].unique(),key=lambda x:abs(x-q)):
        fit=(tm<threshold).to_numpy(dtype=bool)
        if all(np.unique(y[idx]).size==2 for idx in (fit&mask,~fit&mask,fit,~fit)):
            return fit
    raise ValueError('Insufficient two-class training history')

def compare_model(path,kind,name,x,y,offset,n,end,fit,probe_offset):
    # x is ordered eligible training rows, validation, test.
    if path.is_file():return
    best=path.with_suffix('.rounds.json')
    dev='GPU' if int(fit.sum())>=15000 else 'CPU'
    def fit_model(a,b,c,xt=None,bt=None,rounds=None,stop=None):
        if name.startswith('lgb'):
            return models.lgb_fit(a,b,c,xt,bt,name=='lgb_et',int(fit.sum()),rounds,stop)
        if name=='cat':
            return models.cat_fit(a,b,c,xt,bt,dev,rounds,stop)
        return models.net_fit(name,a,b,c,xt,bt,rounds,stop)
    if best.exists():
        info=json.loads(best.read_text())
        rounds=info['rounds']
        dev=info['device']
    else:
        stop=(x[:n][~fit],y[:n][~fit],None if probe_offset is None else probe_offset[~fit])
        rounds=fit_model(x[:n][fit],y[:n][fit],None if probe_offset is None else probe_offset[fit],stop=stop)
        del stop
        if rounds<1:raise RuntimeError('No valid early stop')
        record(best,dict(rounds=rounds,device=dev if name=='cat' else ('CPU' if name.startswith('lgb') else 'GPU'),
                         fit=int(fit.sum()),stop=int((~fit).sum()),train=n,train_val=end))
    print(path.stem,'rounds',rounds,'rows',n,end,flush=True)
    def refit(k):
        result=fit_model(x[:k],y[:k],None if offset is None else offset[:k],x[k:],
                         None if offset is None else offset[k:],rounds)
        if result.shape!=(len(x)-k,) or not np.isfinite(result).all():raise ValueError(path)
        return result
    first=path.with_suffix('.first.npy')
    if not first.exists():
        tmp=first.with_suffix('.tmp.npy')
        np.save(tmp,refit(n))
        tmp.replace(first)
    train=np.load(first)
    both=refit(end)
    save(path,test=np.concatenate([train,both]))
    first.unlink(missing_ok=True)
    gc.collect()
    torch.cuda.empty_cache()

def run(t,check):
    root=Path(os.environ['RF_CACHE']).resolve(strict=True)
    slug=t.replace('/','__')
    key=t.replace('/','/tasks/')
    raw=Path(os.environ['CE_DATA'])/key
    meta=json.loads(Path('schema.json').read_text())[key]
    target,clock=meta['target_col'],meta['time_col']
    base=root/'base'/slug
    ce=root/'ratio2'/slug
    old=root/'locked'/slug
    out=Path('refit_results/locked')/slug
    src=out/'branches'
    seeds=seeds_for(t)
    tr=pd.read_parquet(raw/'train.parquet',columns=[clock,target])
    y=tr[target].to_numpy(int)
    v=pd.read_parquet(raw/'val.parquet',columns=[target])[target].to_numpy(int)
    n=len(y);nv=len(v);end=n+nv
    with np.load(base/'train_0_oof.npz') as z:
        mask=z['mask'].astype(bool)
        if not np.array_equal(y,z['y']):raise ValueError('OOF labels or row order mismatch')
        k=clip_logit(np.where(mask,z['p'],.5))
    fit=holdout(tr[clock],y,mask)
    del tr
    feat=base/'stage2_feats.npz'
    z=np.load(feat,allow_pickle=False)
    nt=int(z['n_test'])
    if (int(z['n_train']),int(z['n_val']))!=(n,nv):raise ValueError('Feature lengths')
    paths=[feat,base/'train_0_oof.npz',raw/'train.parquet',raw/'val.parquet',ce/'spec.json',old/'score.json']
    spec_ce=json.loads((ce/'spec.json').read_text())
    if spec_ce.get('policy')!='corr50_free16_v1' or len(set(spec_ce['cols']))!=16:raise ValueError('Invalid CE16')
    logits=[]
    for folder,w in [(base,0),(ce,16)]:
        for split,size in [('val',nv),('test',nt)]:
            values=[]
            for seed in seeds:
                path=folder/f'{split}_{w}_{seed}.npy'
                paths.append(path)
                x=np.load(path)
                if x.shape!=(size,) or not np.isfinite(x).all():raise ValueError(path)
                values.append(clip_logit(x))
            if w==0:logits.append(np.mean(values,axis=0))
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    print(t,'train, val, test',n,nv,nt,'OOF',int(mask.sum()),'GPU',torch.cuda.get_device_name(0),flush=True)
    if check:return
    src.mkdir(parents=True,exist_ok=True)
    sig=hashlib.sha256()
    for p in paths:
        st=p.stat()
        sig.update(str((str(p.resolve()),st.st_size,st.st_mtime_ns)).encode())
    for p in sorted(Path('.').glob('*.py')):sig.update(p.read_bytes())
    stamp=out/'inputs.sha256'
    if stamp.exists() and stamp.read_text()!=sig.hexdigest():raise RuntimeError('Changed inputs, use a fresh refit directory')
    stamp.write_text(sig.hexdigest())
    if (base/'reuse.json').exists():
        import shutil
        oldbase=Path(json.loads((base/'reuse.json').read_text())['base'])
        src3=oldbase.parents[1]
        src4=src3.parents[1]/'STEP4_REFIT'
        prior=src4/'refit_results/locked'/slug
        prior_stamp=prior/'inputs.sha256'
        if prior_stamp.exists():
            sig0=hashlib.sha256()
            oldpaths=[src3/q.relative_to(root) if q.is_relative_to(root) else q for q in paths]
            for q in oldpaths:
                st=q.stat()
                sig0.update(str((str(q.resolve()),st.st_size,st.st_mtime_ns)).encode())
            for q in sorted(Path('.').glob('*.py')):
                sig0.update((Path('worker.py.original') if (q.name=='worker.py' and Path('worker.py.original').exists()) else q).read_bytes())
            if prior_stamp.read_text().strip()==sig0.hexdigest():
                count=0
                for f in (prior/'branches').glob('*.npz'):
                    info=f.with_suffix('.rounds.json')
                    if not info.exists():continue
                    for q in [info,f]:
                        if not (src/q.name).exists():
                            tmp=src/(q.name+'.tmp')
                            shutil.copy2(q,tmp)
                            tmp.replace(src/q.name)
                    count+=1
                print('STEP4 matching branches',count,flush=True)
    # Only true OOF training rows are valid residual examples. Freeze calibration across refits.
    a0,b0=models.fit_platt(k[fit],y[fit],mask[fit])
    a,b=models.fit_platt(k,y,mask)
    probe=a0*k[mask]+b0
    offsets=a*np.concatenate([k[mask],*logits])+b
    yall=np.r_[y,v]
    for prefix,matrix in [('sel32','X_sel'),('full','X_full')]:
        X=z[matrix]
        if prefix=='sel32':X=X[:,:32]
        if len(X)!=end+nt:raise ValueError('Row mismatch')
        for kind in ['TR','SA']:
            residual=kind=='TR'
            if residual:
                xx=np.concatenate([X[:n][mask],X[n:]])
                yy=np.r_[y[mask],v]
                nn=int(mask.sum())
                ff=fit[mask]
            else:
                xx,yy,nn,ff=X,yall,n,fit
            for name in ['lgb','lgb_et','cat','swiglu','tabm','mlp']:
                family='Tree' if name in ('lgb','lgb_et','cat') else 'Net'
                path=src/f'{prefix}_{kind}_{family}_{name}.npz'
                compare_model(path,kind,name,xx,yy,offsets if residual else None,nn,nn+nv,ff,probe if residual else None)
            del xx,yy
        del X
        gc.collect()
    z.close()
    # One joint query with two test blocks. Only train-only validation scores are references.
    preds,report=fusion.predict(root,t,v,seeds,out)
    for key0 in ['Native','CE','F','w_F']:
        np.testing.assert_allclose(preds[key0][:nt],preds[key0][nt:],atol=1e-9)
    test=pd.read_parquet(raw/'test.parquet',columns=[target])[target].to_numpy(int)
    def auc(x):return float(100*roc_auc_score(test,x))
    train=auc(preds['S2'][:nt])
    both=auc(preds['S2'][nt:])
    prev=float(json.loads((old/'score.json').read_text())['S2'])
    row=dict(task=t,Native=auc(preds['Native'][:nt]),CE=auc(preds['CE'][:nt]),F=auc(preds['F'][:nt]),old_S2=prev,
             train=train,train_val=both,train_gain=train-prev,train_val_gain=both-prev,delta=both-train,cv5=report['cv5'])
    branches=[]
    for path in sorted(src.glob('*.npz')):
        with np.load(path) as f:pr=f['test']
        branches.append(dict(model=path.stem,**json.loads(path.with_suffix('.rounds.json').read_text()),
            val_auc=float(100*roc_auc_score(v,pr[:nv])),train_auc=auc(pr[nv:nv+nt]),train_val_auc=auc(pr[nv+nt:])))
    pd.DataFrame(branches).to_csv(out/'branches.csv',index=False)
    record(out/'score.json',row)
    print(row,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=ALL_12_TASKS)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    run(args.task,args.check)
