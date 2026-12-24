import os,sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
root=Path('work/ce')
data=Path(os.environ['CE_DATA'])
kumo=Path(os.environ['KUMO_CACHE'])
def read(f):return json.loads(f.read_text(encoding='utf8'))
schema=read(root/'schema.json')
tasks=[k.replace('/tasks/','/') for k in schema if '/tasks/' in k]
splits=('train','val','test')
def spec(t):return schema[t.replace('/','/tasks/')]
def tables(t,parts=splits):
 m=spec(t)
 return {s:pd.read_parquet(data/t.replace('/','/tasks/')/(s+'.parquet'),columns=[m[k] for k in ('entity_col','time_col','target_col')]) for s in parts}
def reference(t):
 d=kumo/t.replace('/','__')
 r=read(d/'report.json');protocol=read(d/'protocol.json')
 expected=read(Path('work/official.json'))[t]
 assert r['task']==protocol['task']==t and r['full_test'] and r['rows']==expected['rows']
 assert abs(r['auroc']-expected['auroc'])<1e-8
 assert hashlib.sha256((d/'predictions.csv').read_bytes().replace(b'\r\n',b'\n')).hexdigest()==expected['csv_sha256'],(t,'different Kumo archive')
 assert protocol['official_files_sha256']['main.py']=='44a2823144dbe32cd5d5b63badb2ba6f5092fd5294c2595096648e3b72c51a81'
 return r['auroc']
def ns_series(values):
    return pd.DatetimeIndex(pd.to_datetime(values,utc=True)).as_unit('ns').asi8

def atom(value):
    """Typed PK normalization: integral numeric FKs match integral numeric PKs.
    String '1' remains distinct from integer1; null never becomes a node key.
    """
    if isinstance(value,(bool,np.bool_)):return ['b',bool(value)]
    if isinstance(value,(int,np.integer)):return ['i',str(int(value))]
    if isinstance(value,(float,np.floating)):
        assert np.isfinite(value)
        return ['i',str(int(value))] if float(value).is_integer() else ['f',float(value).hex()]
    if isinstance(value,str):return ['s',value]
    raise ValueError('Unsupported PK/FK type: '+str(type(value)))

def nodekey(table,value):
    return json.dumps([table,'PK',atom(value)],separators=(',',':'),ensure_ascii=False)

def query_hash(frame,entity,clock):
    h=hashlib.sha256()
    times=ns_series(frame[clock])
    for entity_value,date in zip(frame[entity],times):
        h.update(json.dumps([atom(entity_value),int(date)],separators=(',',':'),ensure_ascii=False).encode())
        h.update(b'\n')
    return h.hexdigest()
def location(t):
 slug=t.replace('/','__')
 base=Path(os.environ['J30_CACHE'])/slug/'relassoc'/'_task_run'
 hits=[p for p in base.rglob('feature_cache') if p.parent.name==slug and (p.parent/'features.json').is_file()]
 if len(hits)!=1:raise FileNotFoundError(f'{t}: expected one active J30 feature_cache in {base}, found {hits}')
 return hits[0]

def j30(t,frames):
 path=location(t);receipt=read(path.parent/'features.json')
 meta=receipt['meta'];m=spec(t)
 blocks=['structure','category','numeric','temporal','joint']
 assert receipt['task']==t and meta['block_widths']['joint']==30
 result={}
 for s,f in frames.items():
  q=meta['structure_receipt']['splits'][s]
  assert len(f)==q['rows'] and query_hash(f,m['entity_col'],m['time_col'])==q['query_sha256'],(t,s,'query order')
  assert np.array_equal(np.load(path/f'labels_{s}.npy'),f[m['target_col']].to_numpy()),(t,s,'label mismatch')
  x=np.load(path/f'joined_{s}.npy',mmap_mode='r')
  assert x.shape==(len(f),meta['total_width']) and x.dtype==np.float32
  start=0
  for b in blocks:
   lo,hi=meta['block_slices'][b];assert lo==start and hi-lo==meta['block_widths'][b]
   h=hashlib.sha256()
   for i in range(0,len(x),65536):
    v=x[i:i+65536,lo:hi]
    assert np.isfinite(v).all()
    h.update(v.tobytes())
   assert h.hexdigest()==receipt['blocks'][s][b]['sha256'],(t,s,b,'cache SHA256 mismatch')
   start=hi
  assert start==x.shape[1]
  result[s]=x
 print('verified',path,meta['block_widths'],flush=True)
 return result

def save(t,mode,f,p):
 m=spec(t)
 dest=Path(str(root/t)+'_'+mode+'.npz');dest.parent.mkdir(parents=True,exist_ok=True)
 tmp=dest.with_suffix('.tmp.npz')
 keys_hash=pd.util.hash_pandas_object(f[[m['entity_col'],m['time_col']]],index=False).values
 assert len(p)==len(f) and np.isfinite(p).all()
 np.savez_compressed(tmp,keys=keys_hash,p=p,y=f[m['target_col']].to_numpy())
 tmp.replace(dest)
