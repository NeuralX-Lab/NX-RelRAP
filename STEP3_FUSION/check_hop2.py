import tempfile,duckdb
from pathlib import Path
from hop2 import add_hop2,literal
def check():
    db=duckdb.connect()
    db.execute('set threads=1')
    tables={
        'fact':dict(pkey='pk',time_col='at1',fkeys={'uid':'users','pid':'dim'}),
        'dim':dict(pkey='id',time_col=None,fkeys={}),
        'child':dict(pkey=None,time_col='at2',fkeys={'parent':'fact'}),
        'blocked':dict(pkey=None,time_col='at2',fkeys={'parent':'fact'})}
    with tempfile.TemporaryDirectory() as td:
        folder=Path(td)
        for name,sql in {
          'fact':"select * from (values (1,10,7,make_timestamp(1)),(2,10,8,make_timestamp(8)),(3,10,9,make_timestamp(10)),(4,10,9,NULL),(5,10,9,make_timestamp(11))) x(pk,uid,pid,at1)",
          'dim':"select * from (values (7,10,['a','b','b',NULL]),(8,20,['b','c']),(9,999,['fake'])) x(id,price,category)",
          'child':"select * from (values (1,1,make_timestamp(2)),(2,2,make_timestamp(9)),(3,4,make_timestamp(1)),(1,8,make_timestamp(10)),(4,16,make_timestamp(1)),(1,32,NULL),(5,64,make_timestamp(3))) x(parent,clicks,at2)"
        }.items():
            db.execute(f"copy ({sql}) to {literal(folder/(name+'.parquet'))} (format parquet)")
        db.execute("""create table q as select * from (values
          (0,10,10000),(1,10,8000),(2,12,10000),(3,10,12000),(4,10,1000)) x(i,e,ts)
          union all select i,i+100,10000 from range(5,50003) r(i)""")
        for rows,pack in [(15000,1),(30000,6)]:
            got={}
            def store(prefix,names,df):
                for j,n in enumerate(names):
                    for i,v in zip(df.i,df.iloc[:,j+1]):
                        if i<5:got[i,n]=v
            add_hop2(db,tables,'users',{'blocked'},'test',folder,lambda *_:None,1000,rows,pack,folder,store)
            for k,expected in {'price.mean':15,'price.max':20,'price.recent_mean':20,'category.nunique':3,
              'category.recent_nunique':2,'count':2,'recent_count':1,'clicks.sum':3,'clicks.recent_sum':2}.items():
                assert got[0,k]==expected,(k,got)
            assert got[1,'price.mean']==10 and got[1,'clicks.sum']==1
            assert got[3,'clicks.sum']==79 and got[3,'category.nunique']==4
            assert not any(i in (2,4) for i,_ in got)
    print('PASS strict cutoffs, nulls, lists, exclusion, partitions, recent window and multiple queries')
if __name__=='__main__':check()
