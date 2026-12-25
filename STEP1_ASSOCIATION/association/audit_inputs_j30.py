"""Compare every physical database field to the actual C/N/J candidate routes."""
import csv,json,sys
from pathlib import Path
from types import SimpleNamespace
import pyarrow.parquet as pq
import pandas as pd
import relbench_v1_j30_gpu_tuned as model
import server_port_numeric_time as n
import server_port_categories as c

def audit(task,root,manifest):
    ds,name=task.split('/')
    spec=manifest[ds+'/tasks/'+name]
    if spec.get('remove_columns'):raise ValueError('Unexpected task-hidden fields')
    dates=[]
    for s in model.SPLITS:
        path=root/ds/'tasks'/name/(s+'.parquet')
        cols=pq.read_schema(path).names
        req={spec['entity_col'],spec['time_col']}|(set() if s=='test' else {spec['target_col']})
        if not req<=set(cols):raise ValueError(str(path))
        date=pd.read_parquet(path,columns=[spec['time_col']]).iloc[:,0]
        if date.isna().any() or len(date)==0:raise ValueError('Bad time column')
        dates.append((date.min(),date.max()))
    if not dates[0][1]<dates[1][0] or not dates[1][1]<dates[2][0]:raise ValueError('Split overlap')
    graph=SimpleNamespace(SCHEMAS=n.SCHEMAS,TASKS=n.TASKS,CONFIG={'forbidden_graph_fields':n.FORBIDDEN_GRAPH_FIELDS})
    _,files,paths,_=n.attribute_sources(n,graph,ds,name,root)
    nums=n.attribute_fields(n,graph,ds,files,paths)['numeric']
    _,_,cat_paths,cats,_=c.category_metadata(task,root)
    _,_,j=model.j30_source_fields(task,root,{'numeric':{'bin_boundaries':{'.'.join(k):[] for k in nums}}})
    joint=dict(j)
    for table,m in manifest[ds]['tables'].items():
        schema=pq.read_schema(files[table])
        for col in schema.names:
            k=(table,col)
            blocks=[]
            if col==m['pkey']:blocks.append('PK')
            if col in m['fkeys']:blocks.append('FK')
            if col==m['time_col']:blocks.append('clock')
            if k in cats:blocks.append('C')
            if k in nums:blocks.append('N')
            if not blocks and col in ('RevisionGUID','Unnamed: 0'):blocks.append('row identifier')
            if not blocks and col in n.FORBIDDEN_GRAPH_FIELDS:blocks.append('prohibited')
            jkey='.'.join(k)
            eligible=jkey in joint
            issue=''
            if not blocks:issue='unmapped'
            if k in cats and k in nums:issue='both C and N'
            if (k in cats or k in nums) and not eligible:
                issue='missing J'
            route=cat_paths.get(table,[]) if k in cats else paths.get(table,[])
            if (k in cats or k in nums) and (not route or (m['time_col'] and any(not r.cutoffs for r in route))):
                issue='missing dated route'
            yield [task,table,col,str(schema.field(col).type),'+'.join(blocks),int(eligible),m['time_col'] or 'static',issue]
        for t,f in set(cats)|set(nums):
            if t==table and f not in schema.names:raise ValueError(f'Missing {t}.{f}')

if __name__=='__main__':
    root,output=map(Path,sys.argv[1:3])
    manifest=json.loads((Path(__file__).resolve().parents[1]/'schema.json').read_text())
    problems=0
    with output.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['task','table','field','dtype','role','J_candidate','clock','note'])
        for key in sys.argv[3:] or model.TASK_SPECS:
            try:
                rows=list(audit(key,root,manifest))
                w.writerows(rows)
                flags=[x for x in rows if x[-1]]
                problems+=len(flags)
                print('[audit]',key,len(rows),'columns',len(flags),'flags',flush=True)
            except Exception as exc:
                problems+=1
                print('[audit]',key,repr(exc),flush=True)
                w.writerow([key,'','','','','','',repr(exc)])
    if problems:sys.exit(1)
