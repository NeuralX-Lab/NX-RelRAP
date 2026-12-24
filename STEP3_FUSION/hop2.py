"""Schema paths through dated facts. No targets or prediction scores are inputs."""
from pathlib import Path
import tempfile
import duckdb
import numpy as np

def ident(name):
    return '"' + name.replace('"','""') + '"'

def literal(path):
    return "'" + Path(path).as_posix().replace("'","''") + "'"

def paths(tables, entity, excluded):
    direct = {t for t,m in tables.items() if t not in excluded and m.get('time_col')
              and entity in m.get('fkeys',{}).values()}
    for t in sorted(direct):
        a=tables[t]
        for fk,ref in sorted(a['fkeys'].items()):
            if ref!=entity:continue
            for key,other in sorted(a['fkeys'].items()):
                if other in (entity,t) or other in excluded:continue
                b=tables[other]
                if not b.get('time_col') and b.get('pkey'):
                    yield 'dim',t,fk,key,other,b['pkey']
            if not a.get('pkey'):continue
            for other,b in sorted(tables.items()):
                if other in direct or other in excluded or other==entity or not b.get('time_col'):continue
                for key,parent in sorted(b.get('fkeys',{}).items()):
                    if parent==t:
                        yield 'timed',t,fk,a['pkey'],other,key

def fields(src, meta, key, role, ds, name):
    counts={'num':0,'cat':0,'list':0}
    for col,typ in zip(src.columns,map(str,src.types)):
        if col in (meta.get('time_col'),meta.get('pkey'),key):continue
        r=role(ds,name,col)
        if r=='identity' or typ.startswith(('TIMESTAMP','DATE','TIME','STRUCT','MAP','UNION')):continue
        if typ.endswith('[]'):
            if typ not in ('VARCHAR[]','INTEGER[]','BIGINT[]','SMALLINT[]'):continue
            kind='list'
        elif col in meta.get('fkeys',{}) or r=='category' or col.lower().endswith(('id','_no','_code','type')) or typ=='VARCHAR':
            kind='cat'
        elif typ.startswith(('INT','BIGINT','SMALLINT','TINYINT','UBIGINT','UINTEGER','BOOLEAN','DOUBLE','FLOAT','DECIMAL','HUGEINT')):
            kind='num'
        else:continue
        if counts[kind] >= {'num':6,'cat':8,'list':3}[kind]:continue
        counts[kind]+=1
        yield col,kind

def add_hop2(db,tables,entity,excluded,ds,folder,role,horizon,rows,pack,spill,store):
    plan=list(paths(tables,entity,excluded))
    if not plan:return
    n=db.execute('select count(*) from q').fetchone()[0]
    buckets=min(64,max(1,(n+49999)//50000))
    db.execute(f'create temp table hop_q as select i,e,ts,hash(e)%{buckets} as part from q')
    db.execute('create temp table hop_users as select e,part,max(ts) as last_ts from hop_q group by e,part')
    for mode,t,fk,k,other,key in plan:
        a,b=tables[t],tables[other]
        src=db.read_parquet(str(folder/(other+'.parquet')))
        cols=list(fields(src,b,key,role,ds,other))
        if not cols and mode=='dim':continue
        prefix=f'hop2.{t}.{other}.{fk}.{k}.{key}'
        print('HOP2',mode,prefix,cols,'buckets',buckets,flush=True)
        obs='epoch_ns(a.'+ident(a['time_col'])+')'
        if mode=='timed':
            second='epoch_ns(b.'+ident(b['time_col'])+')'
            obs=f'greatest({obs},{second})'
            valid=f'and b.{ident(b["time_col"])} is not null'
        else:valid=''
        project=[]
        metrics={}
        recent=f'(obs >= ts - {4*int(horizon)})'
        lists=[]
        if mode=='timed':
            metrics.update(count='count(*)',recent_count=f'count(*) filter(where {recent})')
        for j,(col,kind) in enumerate(cols):
            x=f'c{j}'
            raw='b.'+ident(col)
            if kind=='num':
                project.append(f'cast({raw} as double) as {x}')
                for op in (['mean','max','sum'] if mode=='timed' else ['mean','max']):
                    fn='avg' if op=='mean' else op
                    metrics[col+'.'+op]=f'{fn}({x})'
                    if op!='max':metrics[col+'.recent_'+op]=f'{fn}({x}) filter(where {recent})'
            elif kind=='cat':
                project.append(f'case when {raw} is not null then hash({raw}) end as {x}')
                metrics[col+'.nunique']=f'count(distinct {x})'
                metrics[col+'.recent_nunique']=f'count(distinct {x}) filter(where {recent})'
            else:
                # Keep list elements separate from ordinary aggregates so price and event counts never multiply.
                project.append(f'list_transform(list_distinct({raw}), v -> hash(v)) as {x}')
                lists.append((x,col))
        extra=''.join(', '+p for p in project)
        sql=f"""select u.part,u.e,{obs} as obs{extra}
                from read_parquet({literal(folder/(t+'.parquet'))}) a
                join hop_users u on a.{ident(fk)}=u.e
                join read_parquet({literal(folder/(other+'.parquet'))}) b on a.{ident(k)}=b.{ident(key)}
                where a.{ident(a['time_col'])} is not null {valid} and {obs}<u.last_ts"""
        # Partition once per path. Only the current entity bucket and batch are scanned during aggregation.
        with tempfile.TemporaryDirectory(dir=spill) as tmp:
            dest=Path(tmp)/'events'
            try:
                db.execute(f"COPY ({sql}) TO {literal(dest)} (FORMAT PARQUET, PARTITION_BY (part), COMPRESSION ZSTD)")
            except duckdb.OutOfMemoryException:
                # Discard any partial output logically. Only read files from the fallback directory.
                db.execute("set threads=1")
                dest=Path(tmp)/'sliced'
                print('HOP2 join retry by bucket',prefix,flush=True)
                for part in range(buckets):
                    out=dest/f'part={part}'/'slice.parquet'
                    out.parent.mkdir(parents=True,exist_ok=True)
                    db.execute(f"COPY (select * exclude(part) from ({sql} and u.part={part}) s) TO {literal(out)} (FORMAT PARQUET, COMPRESSION ZSTD)")
            for directory in sorted(dest.glob('part=*')):
                part=int(directory.name.split('=')[1])
                scan=literal(directory/'*.parquet')
                ids=db.execute(f'select i from hop_q where part={part} order by i').fetchnumpy()['i']
                lo,size,width=0,rows,pack
                while lo<len(ids):
                    hi=min(lo+size,len(ids))
                    try:
                        db.execute(f"""create temp table hop_hist as
                          select q.i,q.ts,j.* from hop_q q join read_parquet({scan}, hive_partitioning=false) j
                          on q.e=j.e and j.obs<q.ts
                          where q.part={part} and q.i between {int(ids[lo])} and {int(ids[hi-1])}""")
                        items=list(metrics.items())
                        for start in range(0,len(items),width):
                            batch=items[start:start+width]
                            expr=','.join(f'{formula} as a{j}' for j,(_,formula) in enumerate(batch))
                            frame=db.execute(f'select i,{expr} from hop_hist group by i').df()
                            store(prefix,[keyname for keyname,_ in batch],frame)
                        for x,col in lists:
                            frame=db.execute(f"""select i,count(distinct val) as total,
                                count(distinct val) filter(where {recent}) as recent_n
                                from (select i,obs,ts,unnest({x}) as val from hop_hist) l group by i""").df()
                            store(prefix,[col+'.nunique',col+'.recent_nunique'],frame)
                    except duckdb.OutOfMemoryException:
                        if size==width==1:raise
                        size,width=max(1,size//2),max(1,width//2)
                        db.execute('set threads=1')
                        print('HOP2 retry',prefix,part,lo,size,width,flush=True)
                        continue
                    finally:
                        db.execute('drop table if exists hop_hist')
                    lo=hi
                print('HOP2 done',prefix,part+1,'/',buckets,flush=True)
    db.execute('drop table hop_users')
    db.execute('drop table hop_q')
