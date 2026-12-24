from pathlib import Path
import numpy as np
import json

def select(X, names, merit, groups, n, nv, folder, seeds, dedup):
    # Only native validation logits enter this filter. Ranking uses training gain.
    logits=[]
    for seed in seeds:
        p=np.load(folder/f'val_0_{seed}.npy').astype(float)
        if p.shape!=(nv,) or not np.isfinite(p).all() or p.min()<0 or p.max()>1:
            raise ValueError(('invalid CE0',seed,p.shape))
        p=np.clip(p,1e-6,1-1e-6)
        logits.append(np.log(p/(1-p)))
    k=np.mean(logits,axis=0)
    k-=k.mean()
    if np.linalg.norm(k)<1e-12:raise ValueError('Constant validation CE0')
    k/=np.linalg.norm(k)
    stat=[i for i,a in enumerate(names) if not a.startswith('ASSOC.')]
    score={}
    for start in range(0,len(stat),16):
        ids=stat[start:start+16]
        v=X[n:n+nv,ids].astype(float)
        if not np.isfinite(v).all():raise ValueError('Nonfinite validation feature')
        v-=v.mean(0)
        norm=np.linalg.norm(v,axis=0)
        r=np.divide(k@v,norm,out=np.zeros(len(ids)),where=norm>1e-12)
        score.update(zip(ids,map(float,r)))
    blocked=[i for i in stat if abs(score[i])>=.5]
    proxy={}
    if blocked:
        # Same deterministic training subsample as pool_v3._dedup_select.
        rows=np.linspace(0,n-1,min(n,15000),dtype=int)
        z=X[np.ix_(rows,stat)].astype(float)
        z-=z.mean(0)
        z/=np.maximum(np.linalg.norm(z,axis=0),1e-12)
        idx={j:i for i,j in enumerate(stat)}
        for start in range(0,len(blocked),64):
            chunk=blocked[start:start+64]
            a=np.abs(z.T@z[:,[idx[j] for j in chunk]])
            for pos in np.flatnonzero(a.max(1)>=.85):
                i=stat[pos]
                if i not in blocked:proxy[i]=chunk[int(a[pos].argmax())]
    ban=set(blocked)|set(proxy)
    candidates=[int(i) for i in np.argsort(-merit,kind='stable') if i not in ban]
    cols=dedup(X[:n],candidates,merit,groups,k=16,corr_thresh=.85)
    if len(cols)!=16 or len(set(names[i] for i in cols))!=16 or ban.intersection(cols):
        raise ValueError('Insufficient distinct eligible CE columns')
    report=dict(policy='corr50_free16_v1',seeds=seeds,threshold=.5,proxy_threshold=.85,
        cols=[names[i] for i in cols],assoc=sum(names[i].startswith('ASSOC.') for i in cols),
        blocked=[names[i] for i in blocked],proxy={names[i]:names[j] for i,j in proxy.items()},
        corr={names[i]:r for i,r in score.items()})
    (folder/'ce_audit.json').write_text(json.dumps(report,indent=2))
    print('CE16',report['cols'],'ASSOC',report['assoc'],'blocked',len(blocked),'proxy',len(proxy),flush=True)
    return cols
