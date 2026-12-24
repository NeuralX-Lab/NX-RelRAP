"""Adapt the pinned v1 Parquets (schema stored in manifests) to RelBench v1 objects."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

def _to_naive_ns(ser):
    ts=pd.to_datetime(ser)
    if getattr(ts.dt,"tz",None) is not None:
        ts=ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return ts.astype("datetime64[ns]")

def load_frames(root, database, task_name):
    schema=json.loads(Path(__file__).with_name("schema.json").read_text())
    ds=schema[database]
    spec=schema[f"{database}/tasks/{task_name}"]
    if spec.get("remove_columns"):
        raise ValueError("Unexpected hidden columns in pinned v1 task")
    tables={}
    index={}
    for name,meta in ds["tables"].items():
        frame=pd.read_parquet(root/database/"db"/f"{name}.parquet")
        time=meta["time_col"]
        if time:
            frame[time]=_to_naive_ns(frame[time])
            frame=frame.loc[frame[time]<=pd.Timestamp(ds["test_timestamp"])].sort_values(time).reset_index(drop=True)
        key=meta["pkey"]
        if key:
            index[name]=pd.Index(frame[key])
            if not index[name].is_unique:raise ValueError(f"Duplicate primary key in {name}")
            frame[key]=np.arange(len(frame))
        tables[name]=frame
    for name,frame in tables.items():
        for col,parent in ds["tables"][name]["fkeys"].items():
            idx=index[parent].get_indexer(frame[col])
            frame[col]=pd.arrays.IntegerArray(idx,idx<0)
    splits={}
    for split in ("train","val","test"):
        df=pd.read_parquet(root/database/"tasks"/task_name/f"{split}.parquet")
        col=spec["entity_col"]
        ids=index[spec["entity_table"]].get_indexer(df[col])
        if (ids<0).any():raise ValueError(f"{split}: query entities absent from the official cutoff graph")
        df[col]=ids
        tc=spec["time_col"]
        df[tc]=_to_naive_ns(df[tc])
        splits[split]=df
    return ds,spec,tables,splits

def bind(dataset,task,root,database,task_name):
    from rb_inputs import install
    install()
    from relbench.base import Database,Table
    ds,spec,frames,splits=load_frames(root,database,task_name)
    tables={}
    for name,df in frames.items():
        m=ds["tables"][name]
        tables[name]=Table(df,m["fkeys"],m["pkey"],m["time_col"])
    db=Database(tables)
    dataset.validate_and_correct_db(db)
    dataset.get_db=lambda:db
    task.dataset=dataset
    task.entity_col=spec["entity_col"]
    task.entity_table=spec["entity_table"]
    task.target_col=spec["target_col"]
    @lru_cache(None)
    def get_table(split,mask_input_cols=None):
        col,tc=spec["entity_col"],spec["time_col"]
        masked=(split=="test") if mask_input_cols is None else mask_input_cols
        df=splits[split][[tc,col]] if masked else splits[split]
        return Table(df,{col:spec["entity_table"]},None,tc)
    task.get_table=get_table
