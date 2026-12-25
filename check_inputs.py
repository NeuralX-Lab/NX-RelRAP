import os,sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent/'STEP5_FINALGATE'))
from tasks import ALL_12_TASKS,seeds_for
root=Path(os.environ['RF_CACHE'])
assert len(set(ALL_12_TASKS))==12
for t in ALL_12_TASKS:
    s=t.replace('/','__')
    d=root/'locked'/s
    seeds=seeds_for(t)
    assert json.loads((d/'weights.json').read_text())['seeds']==seeds==[42,43,44,45],t
    assert (d/'weights.json').exists() and (d/'pred.npz').exists() and len(list(d.glob('*.npz')))==25,t
    spec=json.loads((root/'ratio2'/s/'spec.json').read_text())
    assert spec['policy']=='corr50_free16_v1' and len(set(spec['cols']))==16 and spec['cols']==json.loads((root/'base'/s/'ce_audit.json').read_text())['cols'],t
    with np.load(root/'base'/s/'stage2_feats.npz') as z:
        assert len(z['sel_names'])==32
        n=int(z['n_train'])
        for sub,w in [('base',0),('ratio2',16)]:
            for split in ('val','test'):
                for sd in seeds:
                    f=root/sub/s/f'{split}_{w}_{sd}.npy'
                    assert np.load(f,mmap_mode='r').shape==(int(z['n_'+split]),),f
    with np.load(root/'base'/s/'train_0_oof.npz') as z:assert len(z['mask'])==len(z['y'])==n
    print(t,'OK')

