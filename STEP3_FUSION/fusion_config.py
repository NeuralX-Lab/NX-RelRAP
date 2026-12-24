"""Shared task list and STEP2_KUMO paths for run12.py."""
import os,sys
from pathlib import Path
sys.path.insert(0,"work")
from pool_v3 import prepare_task_features
ALL_12_TASKS = [
    # 5 fast tasks first so progress & metrics appear immediately
    "rel-f1/driver-top3",
    "rel-f1/driver-dnf",
    "rel-event/user-repeat",
    "rel-event/user-ignore",
    "rel-trial/study-outcome",
    # 7 large tasks
    "rel-avito/user-visits",
    "rel-avito/user-clicks",
    "rel-hm/user-churn",
    "rel-stack/user-engagement",
    "rel-stack/user-badge",
    "rel-amazon/item-churn",
    "rel-amazon/user-churn",
]

SMALL_5 = set(ALL_12_TASKS[:5])


def _load_env():
    """Load schema, unavailable map, data/kumo/j30 paths from STEP2_KUMO environment."""
    import cache_io as cio

    schema = cio.schema
    unavail_path = cio.root / "unavailable.json"
    excluded_map = cio.read(unavail_path) if unavail_path.exists() else {}
    j30_env = os.environ["J30_CACHE"]
    j30_dirs = [Path(p) for p in j30_env.split(os.pathsep) if p]
    return cio, schema, excluded_map, Path(os.environ["CE_DATA"]), Path(os.environ["KUMO_CACHE"]), j30_dirs


def seeds_for(t):
    return [42, 43, 44, 45]

def dataset_path(task):
    """Build a RelBench view over the original Parquet files, without editing CE_DATA."""
    import json,hashlib
    ds,name=task.split('/')
    data=Path(os.environ['CE_DATA']).resolve(strict=True)
    sch=Path('work/ce/schema.json')
    schema=json.loads(sch.read_text(encoding='utf-8'))
    task_key=ds+'/tasks/'+name
    files=[Path('db')]+[Path('tasks')/name/(split+'.parquet') for split in ('train','val','test')]
    raw=data/ds
    for f in files:
        (raw/f).resolve(strict=True)
    # Do not trust a stale STEP2_KUMO input directory pointing at a different dataset.
    parent=Path(os.getenv('CE_ROOT','../STEP2_KUMO'))/'work/input'/ds
    def same(a,b):
        if not a.exists():return False
        if a.samefile(b):return True
        if not a.is_dir() or not b.is_dir():return False
        files=list(b.glob('*.parquet'))
        return bool(files) and all((a/f.name).is_file() and (a/f.name).samefile(f) for f in files)
    def valid(d):
        return (d/'manifest.yaml').is_file() and (d/'tasks'/name/'manifest.yaml').is_file() and all(
            same(d/f,raw/f) for f in files)
    if valid(parent):return parent.resolve()
    if valid(raw):return raw.resolve()
    token=hashlib.sha256(str(data).encode()+sch.read_bytes()).hexdigest()[:16]
    d=Path('work/relbench_input')/token/ds
    for folder,key in ((d,ds),(d/'tasks'/name,task_key)):
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/'manifest.yaml'
        content=json.dumps(schema[key],ensure_ascii=False)
        if not path.exists():
            tmp=path.with_suffix('.tmp')
            tmp.write_text(content,encoding='utf-8')
            tmp.replace(path)
        if path.read_text(encoding='utf-8')!=content:raise RuntimeError(f'Inconsistent manifest: {path}')
    for f in files:
        dest=d/f
        if not dest.exists():
            source=(raw/f).resolve(strict=True)
            try:dest.symlink_to(source,target_is_directory=source.is_dir())
            except OSError:
                if source.is_dir():
                    dest.mkdir()
                    for pq in source.glob("*.parquet"):(dest/pq.name).hardlink_to(pq)
                else: dest.hardlink_to(source)
    if not valid(d):raise RuntimeError(f'Input view differs from source: {d}')
    return d.resolve()

def verify_inputs(tasks):
    import relbench
    for t in dict.fromkeys(tasks):
        d=dataset_path(t)
        obj=relbench.load_dataset(str(d))
        obj.load_task(t.split('/')[1])
        print('RelBench OK',t,d,flush=True)
