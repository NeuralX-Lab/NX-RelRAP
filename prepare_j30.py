"""Preserve the original source. Apply only the earlier trial memory override in a working copy."""
from pathlib import Path
import shutil
root=Path(__file__).resolve().parent
work=root/'j30_runtime'
shutil.copytree(root/'STEP1_ASSOCIATION',work,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','cache'))
p=work/'association/relbench_v1_j30_gpu_tuned.py'
s=p.read_text(encoding='utf8')
start=s.index('def j30_build_matrix(')
pos=s.index('    records, parts = [], []',start)
assert 'duckdb.connect(' in s[start:pos] and '2200MB' in s[start:pos]
s=s[:pos]+"""    if task == 'rel-trial/study-outcome':
        db.execute("SET memory_limit='24GiB'")
        db.execute("SET threads=3")
"""+s[pos:]
compile(s,str(p),'exec')
p.write_text(s,encoding='utf8')

