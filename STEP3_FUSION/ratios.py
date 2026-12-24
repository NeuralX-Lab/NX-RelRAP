from pathlib import Path
import numpy as np,sys,subprocess,hashlib,json
from fusion_config import dataset_path,_load_env,SMALL_5,seeds_for
def run(t,step,final=False,widths=(8,16)):
    cio,_,_,data,kumo,_=_load_env()
    slug=t.replace('/','__')
    d=Path('results/base')/slug
    z=np.load(d/'ce_selected.npz')
    names=z['names'].tolist()
    audit=json.loads((d/'ce_audit.json').read_text())
    if len(names)!=16 or names!=audit['cols']:raise ValueError(t)
    cols=list(range(16))
    x=z['x'][:,cols]
    folder=Path('results')/f'ratio{step}'/slug
    folder.mkdir(parents=True,exist_ok=True)
    argv=list(cio.read(kumo/slug/'protocol.json')['official_argv'][1:])
    ds=t.split('/')[0]
    path=dataset_path(t)
    argv[argv.index('--dataset')+1]=str(path)
    b=argv.index('--batch_size')+1
    argv[b]=str(min(int(argv[b]),256))
    spec=dict(policy='corr50_free16_v1',argv=argv,cols=[names[j] for j in cols],hash=hashlib.sha256(x.tobytes()+Path('infer_kumo_ce.py').read_bytes()).hexdigest())
    print('Actual CE16 hop2 columns', [x for x in spec['cols'] if x.startswith('hop2.')],flush=True)
    p=folder/'spec.json' 
    if p.exists(): assert json.loads(p.read_text())==spec
    else: p.write_text(json.dumps(spec))
    np.savez_compressed(folder/'ce_selected.npz',x=x,names=spec['cols'])
    if (d/'reuse.json').exists() and tuple(widths)==(16,):
        import shutil
        prev=Path(json.loads((d/'reuse.json').read_text())['base']).parents[1]/'ratio2'/slug
        if (prev/'spec.json').is_file():
            orig=json.loads((prev/'spec.json').read_text())
            if all(orig.get(k)==spec[k] for k in ('argv','cols','hash')):
                for split in ('val','test'):
                    for seed in seeds_for(t):
                        name=f'{split}_16_{seed}.npy'
                        if not (prev/name).is_file() or (folder/name).exists():continue
                        tmp=folder/(name+'.tmp')
                        shutil.copy2(prev/name,tmp)
                        tmp.replace(folder/name)
                if all((folder/f'{q}_16_{sd}.npy').exists() for q in ('val','test') for sd in seeds_for(t)):
                    print('Reused identical CE16',t,flush=True)
                    return
    subprocess.run([sys.executable,'-u','infer_kumo_ce.py',*argv,'--folder',str(folder),'--widths',*map(str,widths),'--seeds',*map(str,seeds_for(t)),*([] if final else ['--validation_only'])],check=True)
