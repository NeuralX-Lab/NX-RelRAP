"""STEP3_FUSION worker for KUMO inference, feature construction and supervised fusion."""
import argparse,sys,os,hashlib,json,subprocess
from pathlib import Path
from fusion_config import dataset_path,_load_env,ALL_12_TASKS,seeds_for,prepare_task_features
import evaluate as ev
import torch
def preflight(t):
    cio,schema,excluded,data,kumo,roots=_load_env()
    slug=t.replace('/','__')
    folder=Path('results/base')/slug
    protocol=kumo/slug/'protocol.json'
    args=list(cio.read(protocol)['official_argv'][1:])
    ds,task=t.split('/')
    assert args[args.index('--task')+1]==task
    assert (data/ds).is_dir(),data/ds
    args[args.index('--dataset')+1]=str(dataset_path(t))
    b=args.index('--batch_size')+1
    args[b]=str(min(int(args[b]),256))
    frames=cio.tables(t)
    original=hashlib.sha256()
    latest=hashlib.sha256()
    class Both:
        def update(self,b):original.update(b);latest.update(b)
    digest=Both()
    # The estimator grouping can affect predictions. Keep cache checks mode-specific.
    est_chunk = max(0, int(os.getenv("RF_ESTIMATOR_CHUNK", "0")))
    digest.update(f"RF_ESTIMATOR_CHUNK={est_chunk}\n".encode("ascii"))
    for code in sorted(Path('.').glob('*.py'))+[Path('work/cache_io.py')]:
        latest.update(code.read_bytes())
        prev=code.with_suffix('.py.original')
        if code.name!='corr_select.py':original.update((prev if prev.exists() else code).read_bytes())
    import numpy as np
    for root in roots:
        hits=[x for x in (root/slug).rglob("feature_cache") if not any(part.startswith("_previous_") for part in x.relative_to(root / slug).parts) and (x.parent/"features.json").is_file() and (x/"joined_train.npy").exists()]
        if hits:break
    if len(hits)!=1:raise ValueError(f"{slug} missing or ambiguous J30 cache: {hits}")
    cache=hits[0]
    receipt=cio.read(cache.parent/"features.json")["meta"]
    if ds in ("rel-event","rel-trial") and receipt.get("table_policy") != "schema_v2":
        raise ValueError(f"{t}: old table policy in {cache}. Rebuild STEP1 with run.sh full")
    blocks=receipt["block_slices"]
    if blocks["joint"][1]-blocks["joint"][0]!=30:raise ValueError("J30 required")
    digest.update((cache.parent/"features.json").read_bytes())
    for part,frame in frames.items():
        path=cache/f"joined_{part}.npy"
        stat=path.stat()
        digest.update(str((path.resolve(),stat.st_size,stat.st_mtime_ns)).encode())
        mat=np.load(path,mmap_mode="r")
        assert mat.shape[0]==len(frame) and mat.shape[1]>=max(b[1] for b in blocks.values())
        if "structure_receipt" in receipt:
            meta=cio.spec(t)
            assert cio.query_hash(frame,meta["entity_col"],meta["time_col"])==receipt["structure_receipt"]["splits"][part]["query_sha256"]
    print("J30",cache,blocks,flush=True)
    for f in frames.values():digest.update(ev.pd.util.hash_pandas_object(f,index=False).values.tobytes())
    digest.update(json.dumps([args,schema,excluded],sort_keys=True).encode())
    for path in sorted((data/ds).rglob('*.parquet')):
        stat=path.stat()
        digest.update(str((path,stat.st_size,stat.st_mtime_ns)).encode())
    print(t,'OK',list(map(len,frames.values())),flush=True)
    return folder,frames,args,latest.hexdigest(),original.hexdigest()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    parser.add_argument('task',choices=ALL_12_TASKS)
    args=parser.parse_args()
    assert __debug__
    if not torch.cuda.is_available():raise RuntimeError('CUDA 0 required')
    import sdm,relbench,keys_graph
    cio,schema,excluded,data,kumo,roots=_load_env()
    t=args.task
    print("Native and CE inference seeds",seeds_for(t),flush=True)
    folder,frames,argv,digest,legacy=preflight(t)
    if args.check:return
    folder.mkdir(parents=True,exist_ok=True)
    stamp=folder/'data.sha256'
    if stamp.exists():
        if stamp.read_text()!=digest: raise RuntimeError('Changed inputs. Extract into a fresh directory.')
    else:
        if any(folder.iterdir()):raise RuntimeError('Unverified cache '+str(folder))
        stamp.write_text(digest)
    import shutil,numpy as np,gc
    slug=t.replace('/','__')
    files=['train_0_oof.npz']+[f'{p}_0_{seed}.npy' for p in ['val','test'] for seed in seeds_for(t)]
    old=None
    if os.getenv('RF_PREVIOUS'):
        old=Path(os.environ['RF_PREVIOUS'])/'STEP3_FUSION/results/base'/slug
        if (old/'data.sha256').exists() and (old/'data.sha256').read_text().strip()!=legacy:
            print('Previous inputs differ. Recompute native + OOF',old,flush=True)
            old=None
        if old and (old/'data.sha256').exists() and all((old/f).exists() for f in files):
            for f in files:
                if not (folder/f).exists():
                    tmp=folder/(f+'.tmp')
                    shutil.copy2(old/f,tmp)
                    tmp.replace(folder/f)
            print('Reused native KUMO and OOF',t,flush=True)
        else:old=None
    if not all((folder/f).exists() for f in files):
        subprocess.run([sys.executable,'-X','faulthandler','-u','infer_kumo_ce.py',*argv,'--folder',str(folder),
            '--widths','0','--seeds',*map(str,seeds_for(t)),'--train_oof','--train_oof_chunks','6','--train_oof_max_rows','80000',
            '--train_oof_estimators','4'],check=True)
    if not all((folder/f).exists() for f in ('ce_selected.npz','stage2_feats.npz','pool_summary.json','ce_audit.json')):
        prepare_task_features(task_name=t,frames=frames,schema=schema,data_dir=data,excluded_map=excluded,
            j30_cache_dir=roots,out_folder=folder,query_hash_fn=cio.query_hash,
            threads=int(os.getenv('CE_THREADS','1')),memory_limit=os.getenv('CE_MEMORY','12GB'))
    del frames
    gc.collect()
    (folder/'reuse.json').unlink(missing_ok=True)
    if old:
        import zipfile
        def fingerprint(path):
            h=hashlib.sha256()
            with zipfile.ZipFile(path) as z:
                for name in sorted(z.namelist()):
                    h.update(name.encode())
                    with z.open(name) as f:
                        for b in iter(lambda:f.read(2**20),b''):h.update(b)
            return h.digest()
        matches=all(fingerprint(folder/f)==fingerprint(old/f) for f in ['stage2_feats.npz','train_0_oof.npz']) if (old/'stage2_feats.npz').exists() else False
        if matches and all(np.array_equal(np.load(folder/f),np.load(old/f)) for f in files[1:]):
            (folder/'reuse.json').write_text(json.dumps({'base':str(old.resolve()),'digest':legacy}))
            print('Identical stage2 matrices and CE0. Eligible for branch reuse.',flush=True)
        else: print('No matching old matrices. Fitting branches.',flush=True)
    ev.run(t)
if __name__=='__main__': main()
