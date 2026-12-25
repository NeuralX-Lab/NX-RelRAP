"""Run the frozen schedule or replay explicit branch caches in a separate output directory."""
import argparse,sys,os,subprocess,json
from pathlib import Path
import pandas as pd
from fusion_config import ALL_12_TASKS,seeds_for

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tasks',nargs='+',choices=ALL_12_TASKS,default=ALL_12_TASKS)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--replay-map',type=Path,help='JSON mapping task to cache root with locked, base and ratio2')
    args=parser.parse_args()
    if args.replay_map:
        import fusion,cache_io
        mapping=json.loads(args.replay_map.read_text(encoding='utf-8-sig'))
        if '--tasks' not in sys.argv:args.tasks=list(mapping)
    out=Path('replay' if args.replay_map else 'results')
    out.mkdir(exist_ok=True)
    rows=[]
    for t in args.tasks:
        if t not in ALL_12_TASKS:raise ValueError(t)
        print('START',t,flush=True)
        d=out/'locked'/t.replace('/','__')
        if args.replay_map:
            def labels(split):
                return cache_io.tables(t,[split])[split][cache_io.spec(t)['target_col']].to_numpy(int)
            fusion.predict(mapping[t],t,labels('val'),seeds_for(t),d)
        else:
            for attempt in range(3):
                rc=subprocess.call([sys.executable,'-X','faulthandler','-u','worker.py',t]+(['--check'] if args.check else []))
                if not rc:break
                if rc!=-11 or attempt==2:raise SystemExit(f'{t} failed (rc={rc})')
                print('SIGSEGV, retrying from saved files',flush=True)
            if args.check:continue
        meta=json.loads((d/'weights.json').read_text())
        rows.append(dict(task=t,cv5=float(meta['cv5'])))
        df=pd.DataFrame(rows).set_index('task')
        df.to_csv(out/'val_cv5.csv')
        print('Completed',len(df),'of',len(args.tasks),'mean val cv5',df['cv5'].mean(),flush=True)
if __name__=='__main__':main()
