"""Fail before expensive training if an offline model or LFS object is missing."""
from pathlib import Path
import os,sys


def check(root,repo,ref,files):
    folder=root/'hub'/('models--'+repo.replace('/','--'))
    rev=(folder/'refs'/ref).read_text().strip()
    snap=folder/'snapshots'/rev
    for name in files:
        path=snap/name
        with path.open('rb') as f:head=f.read(100)
        if not head or head.startswith(b'version https://git-lfs.github.com/spec/'):
            raise RuntimeError(f'Missing model data in {path}. Run git lfs pull.')
    print('Offline files verified',repo,rev,flush=True)


if __name__=='__main__':
    home=Path(os.environ['RF_HF_HOME'])
    if 'text' not in sys.argv[1:]:
        check(home,'nvidia/Kumo-Relational','v1.0.1',['classifier.pt','config.json'])
    if 'text' in sys.argv[1:] and os.environ.get('MINILM_PATH'):
        home=Path(os.environ['MINILM_PATH'])
        if not home.is_dir():raise FileNotFoundError(home)
    else:
        check(home,'sentence-transformers/all-MiniLM-L6-v2','main',
              ['config.json','model.safetensors','modules.json','tokenizer.json',
               'tokenizer_config.json','1_Pooling/config.json','sentence_bert_config.json'])
