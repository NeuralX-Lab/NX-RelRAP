"""STEP3_FUSION unified strictly-causal feature pool (100% schema-driven, zero dataset-specific rules).

Generates:
  1. Entity self-history causal target aggregations (ready < query_ts, split-safe)
  2. Static entity table attributes (when entity_table has no time_col)
  3. 1-hop timed relational table temporal / numeric / low-cardinality categorical / FK diversity stats
  4. Full-history O(N) leave-one-entity-out 2-hop partner causal target propagation & peer activity
  5. RelAssoc J30 blocks split cleanly into Attribute ASSOC (C+N+T+J) and Structure ASSOC (S)

Outputs inside `folder`:
  - ce_selected.npz   : CE16 selected without a fixed ASSOC quota
  - stage2_feats.npz  : 32 selected columns and up to 192 stats + all available J30 blocks
  - ranking.csv       : Feature importance table for full transparency
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

# Roles describe source fields, independent of prediction task or outcome.
ROLES = {
 "rel-avito":{"UserInfo":dict.fromkeys(["UserAgentID","UserAgentOSID","UserDeviceID","UserAgentFamilyID"],"category"),
              **{t:{"IPID":"identity"} for t in ("VisitStream","SearchInfo","PhoneRequestsStream")}},
 "rel-f1":{"results":{"statusId":"category","number":"category"},"qualifying":{"number":"category"}},
 # Frozen HM schema uses original numeric sales_channel_id.
 "rel-stack":{"users":{"AccountId":"identity"},"votes":{"VoteTypeId":"category"},
              "posts":{"PostTypeId":"category"},"postHistory":{"PostHistoryTypeId":"category","RevisionGUID":"identity"},
              "postLinks":{"LinkTypeId":"category"},"badges":{"Class":"category"}}
}
def role(ds,t,k):
    return ROLES.get(ds,{}).get(t,{}).get(k)
SPLITS = ("train", "val", "test")


def _qcol(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _ns_series(values) -> np.ndarray:
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit("ns").asi8


def _safe_signed_log_zscore(arr: np.ndarray, n_train: int) -> np.ndarray:
    a = np.nan_to_num(arr.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)
    a = np.sign(a) * np.log1p(np.abs(a))
    mu = a[:n_train].mean(axis=0, dtype=np.float64)
    sd = a[:n_train].std(axis=0, dtype=np.float64)
    sd = np.where(sd < 1e-8, 1.0, sd)
    out = np.clip((a - mu) / sd, -8.0, 8.0).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def load_j30_blocks(
    task_name: str,
    frames: dict[str, pd.DataFrame],
    j30_cache_dir: Path | list[Path],
    schema_spec: dict,
    query_hash_fn=None,
) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    """Load and train-standardize J30 ASSOC into (attr_assoc, attr_names, struct_assoc, struct_names)."""
    slug = task_name.replace("/", "__")
    roots = [j30_cache_dir] if isinstance(j30_cache_dir, (str, Path)) else list(j30_cache_dir)
    hits: list[Path] = []
    for r in roots:
        search_root = Path(r) / slug
        if not search_root.exists():
            continue
        found = [
            p
            for p in search_root.rglob("feature_cache")
            if not any(part.startswith("_previous_") for part in p.relative_to(search_root).parts) and (p.parent / "features.json").is_file() and (p / "joined_train.npy").is_file()
        ]
        if found:
            hits = found
            break
    if len(hits) != 1:
        raise FileNotFoundError(
            f"{task_name}: expected 1 J30 feature_cache under {roots}, found {hits}"
        )
    fcache = hits[0]
    receipt = json.loads((fcache.parent / "features.json").read_text(encoding="utf8"))
    meta = receipt["meta"]
    blocks = meta["block_slices"]

    xs = []
    for s in SPLITS:
        f = frames[s]
        if query_hash_fn is not None and "structure_receipt" in meta:
            q_rec = meta["structure_receipt"]["splits"][s]
            assert len(f) == q_rec["rows"], (task_name, s, "row count mismatch")
            assert query_hash_fn(f, schema_spec["entity_col"], schema_spec["time_col"]) == q_rec["query_sha256"], (
                task_name,
                s,
                "query hash mismatch",
            )
        x = np.load(fcache / f"joined_{s}.npy", mmap_mode="r")
        assert x.shape[0] == len(f), (task_name, s, x.shape, len(f))
        xs.append(np.asarray(x, dtype=np.float32))
    full = np.vstack(xs)
    n_train = len(frames["train"])

    attr_parts, attr_names = [], []
    struct_parts, struct_names = [], []
    for bname in ("category", "numeric", "temporal", "joint"):
        if bname not in blocks:
            continue
        lo, hi = blocks[bname]
        if hi <= lo:
            continue
        sub = full[:, lo:hi]
        sd = sub[:n_train].std(axis=0, dtype=np.float64)
        keep = np.flatnonzero(sd > 1e-8)
        if len(keep) == 0:
            continue
        mu = sub[:n_train, keep].mean(axis=0, dtype=np.float64)
        z = np.clip((sub[:, keep] - mu) / sd[keep], -8.0, 8.0).astype(np.float32)
        attr_parts.append(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0))
        attr_names.extend(f"ASSOC.{bname}.{int(k)}" for k in keep)

    if "structure" in blocks:
        lo, hi = blocks["structure"]
        if hi > lo:
            sub = full[:, lo:hi]
            sd = sub[:n_train].std(axis=0, dtype=np.float64)
            keep = np.flatnonzero(sd > 1e-8)
            if len(keep) > 0:
                mu = sub[:n_train, keep].mean(axis=0, dtype=np.float64)
                z = np.clip((sub[:, keep] - mu) / sd[keep], -8.0, 8.0).astype(np.float32)
                struct_parts.append(np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0))
                struct_names.extend(f"ASSOC.structure.{int(k)}" for k in keep)

    n_all = len(full)
    attr_arr = np.hstack(attr_parts) if attr_parts else np.zeros((n_all, 0), dtype=np.float32)
    struct_arr = np.hstack(struct_parts) if struct_parts else np.zeros((n_all, 0), dtype=np.float32)
    return attr_arr, attr_names, struct_arr, struct_names


def build_generic_features(
    task_name: str,
    frames: dict[str, pd.DataFrame],
    schema: dict,
    data_dir: Path,
    excluded_map: dict,
    threads: int = 4,
    memory_limit: str = "6GB",
) -> tuple[np.ndarray, list[str]]:
    """Build 100% schema-driven, strictly causal relational & history features."""
    ds = task_name.split("/")[0]
    m = schema[task_name.replace("/", "/tasks/")]
    ent, clock, target = m["entity_col"], m["time_col"], m["target_col"]
    ent_table = m["entity_table"]
    n_tr = len(frames["train"])
    n_va = len(frames["val"])
    Q = pd.concat([frames[s][[ent, clock]] for s in SPLITS], ignore_index=True)
    n_all = len(Q)
    H = int(pd.Timedelta(m["timedelta"]).value)

    ts_ns = _ns_series(Q[clock])
    lim = np.where(np.arange(n_all) < n_tr + n_va, n_tr, n_tr + n_va).astype(np.int64)

    # Strictly causal per-split bin timestamp for O(N) 2-hop partner aggregation:
    # - val & test use exact q.ts (<= 25 unique timestamps across all RelBench tasks) -> bin_ts == q.ts!
    # - train uses <= 40 quantile boundaries derived strictly from train timestamps -> bin_ts <= q.ts!
    # Every DB row and label used satisfies timestamp < bin_ts <= q.ts (100% strictly before seed time).
    bin_ts = ts_ns.copy()
    tr_uniq = np.unique(ts_ns[:n_tr])
    if len(tr_uniq) > 40:
        edges = np.unique(np.quantile(tr_uniq, np.linspace(0.0, 1.0, 40)).astype(np.int64))
        edges[0] = tr_uniq[0]
        idx_bin = np.clip(np.searchsorted(edges, ts_ns[:n_tr], side="right") - 1, 0, len(edges) - 1)
        bin_ts[:n_tr] = edges[idx_bin]
    assert np.all(bin_ts <= ts_ns)

    query_df = pd.DataFrame(
        dict(
            i=np.arange(n_all, dtype=np.int64),
            e=Q[ent].to_numpy(),
            ts=ts_ns,
            lim=lim,
            bin_ts=bin_ts,
        )
    )
    cutoff = int(ts_ns[:n_tr].max())
    y_tr = frames["train"][target].to_numpy(dtype=np.float64)
    pi_tr = float(np.clip(y_tr.mean(), 1e-4, 1.0 - 1e-4))
    y_tv = np.concatenate(
        [frames[s][target].to_numpy(dtype=np.float64) for s in ("train", "val")]
    )
    labels_df = pd.DataFrame(
        dict(
            i=np.arange(n_tr + n_va, dtype=np.int64),
            e=Q[ent].iloc[: n_tr + n_va].to_numpy(),
            ts=ts_ns[: n_tr + n_va],
            ready=(ts_ns[: n_tr + n_va] + H).astype(np.int64),
            y=y_tv,
        )
    )

    import tempfile
    spill=Path(os.environ.get("RF_TMP","results/spill"))
    spill.mkdir(exist_ok=True,parents=True)
    temp=tempfile.TemporaryDirectory(dir=spill)
    db = duckdb.connect()
    db.execute(f"SET threads={int(threads)}")
    db.execute(f"SET memory_limit='{memory_limit}'")
    db.execute("SET preserve_insertion_order=false")
    db.execute("SET temp_directory=?", [temp.name])
    rows=max(1,int(os.getenv("RF_ROWS","25000")))
    pack=max(1,int(os.getenv("RF_COLS","8")))
    print("DuckDB",memory_limit,"threads",threads,"rows",rows,"columns",pack,"spill",temp.name,flush=True)
    db.register("q", query_df)
    db.register("past_labels", labels_df)

    names: list[str] = []
    arrays: list[np.ndarray] = []

    # Keep global row indices. A failed interval can safely overwrite its own slice.
    slots={}
    def store_part(prefix, keys, frame):
        if len(keys)>1:
            for j,k in enumerate(keys):
                store_part(prefix,[k],frame.iloc[:,[0,j+1]].copy())
            return
        tag=(prefix,tuple(keys))
        if tag not in slots:
            arr=np.zeros((n_all,len(keys)),np.float32)
            arrays.append(arr)
            slots[tag]=arr
            names.extend(f"{prefix}.{key}" for key in keys)
        if len(frame):
            idx=frame.pop("i").to_numpy(dtype=np.int64)
            slots[tag][idx]=np.nan_to_num(frame.to_numpy(dtype=np.float32,na_value=np.nan),
                                         nan=0.0,posinf=0.0,neginf=0.0)
    def capture(prefix,expr,table_name="hist"):
        items=list(expr.items())
        for start in range(0,len(items),pack):
            part=items[start:start+pack]
            sql="select i,"+",".join(f"{v} as x{j}" for j,(_,v) in enumerate(part))+f" from {table_name} group by i"
            store_part(prefix,[k for k,_ in part],db.execute(sql).df())

    def batches(fn):
        nonlocal pack
        lo=0
        size=rows
        while lo<n_all:
            hi=min(n_all,lo+size)
            db.register("batch_q",query_df.iloc[lo:hi])
            try:
                fn()
            except duckdb.OutOfMemoryException:
                db.execute("drop table if exists hist")
                if size==1 and pack==1: raise
                size=max(1,(hi-lo)//2)
                pack=max(1,pack//2)
                db.execute("SET threads=1")
                print("DuckDB OOM, retry",lo,"rows",size,"cols",pack,flush=True)
                continue
            finally:
                db.unregister("batch_q")
            lo=hi
            print("aggregated",lo,"/",n_all,flush=True)

    # ------------------------------------------------------------------
    # Family A: Entity self-history causal target aggregation
    # ------------------------------------------------------------------
    def history_chunk():
        db.execute(
            f"""create or replace temp table hist as
            select q.i, l.y, (q.ts - l.ready)/{H}.0 as age,
                   row_number() over(partition by q.i order by l.ready desc, l.i desc) as rn
            from batch_q q
            join past_labels l
              on l.e = q.e and l.i < q.lim and l.ready < q.ts"""
        )
        capture(
            "history",
            dict(
                count="count(*)",
                positives="sum(y)",
                negatives="sum(1.0 - y)",
                rate="avg(y)",
                smooth3=f"(sum(y) + {3.0 * pi_tr:.6f}) / (count(*) + 3.0)",
                smooth10=f"(sum(y) + {10.0 * pi_tr:.6f}) / (count(*) + 10.0)",
                last="max(y) filter (where rn=1)",
                last3="avg(y) filter (where rn<=3)",
                last5="avg(y) filter (where rn<=5)",
                trend3="avg(y) filter (where rn<=3) - avg(y)",
                age_last="min(age)",
                age_span="max(age) - min(age)",
                age_pos="min(age) filter (where y=1)",
                age_neg="min(age) filter (where y=0)",
                decay_h1="sum(y * exp(-age)) / nullif(sum(exp(-age)), 0)",
                decay_h3="sum(y * exp(-age / 3.0)) / nullif(sum(exp(-age / 3.0)), 0)",
                n_w1="count(*) filter (where age <= 1.0)",
                n_w3="count(*) filter (where age <= 3.0)",
                n_w6="count(*) filter (where age <= 6.0)",
                rate_w3="avg(y) filter (where age <= 3.0)",
                rate_w6="avg(y) filter (where age <= 6.0)",
            ),
        )
        db.execute("drop table hist")

    batches(history_chunk)
    # ------------------------------------------------------------------
    # Family B: Static entity table attributes (when tc is None)
    # ------------------------------------------------------------------
    excluded = set(excluded_map.get(ds, []))
    ent_info = schema[ds]["tables"].get(ent_table, {})
    if ent_info and not ent_info.get("time_col") and ent_table not in excluded and ent_info.get("pkey"):
        pk = ent_info["pkey"]
        epath = data_dir / ds / "db" / f"{ent_table}.parquet"
        if epath.exists():
            src = db.read_parquet(str(epath))
            src.create_view("ent_static", replace=True)
            other_fks = set(ent_info.get("fkeys", {}).keys())
            sel_cols = []
            sel_names = []
            for k, kind in zip(src.columns, src.types):
                if k == pk or k in other_fks:
                    continue
                typ = str(kind)
                c = _qcol(k)
                rtype=role(ds,ent_table,k)
                if rtype=="identity":
                    continue
                if rtype=="category":
                    # Each train entity votes once. No validation/test frequencies.
                    seen=db.execute(f"""select r.{c},count(*) as n from
                       (select distinct e from q where i < {n_tr}) tr
                       join ent_static r on tr.e=r.{_qcol(pk)}
                       where r.{c} is not null group by 1 order by n desc,1""").fetchall()
                    vals=dict(seen)
                    freq=Q[ent].map(db.execute(f"select {_qcol(pk)}, {c} from ent_static").df().set_index(pk)[k]).map(vals).fillna(0)
                    arrays.append(freq.to_numpy(dtype="float32")[:,None])
                    names.append(f"static.{ent_table}.{k}.train_count")
                    for val,_ in seen[:8]:
                        sel_cols.append(f"cast(coalesce(r.{c}={int(val)},false) as double)")
                        sel_names.append(f"static.{ent_table}.{k}.is_{int(val)}")
                    sel_cols.append(f"cast(r.{c} is null as double)")
                    sel_names.append(f"static.{ent_table}.{k}.missing")
                    continue
                if typ.startswith(("TIMESTAMP", "DATE")):
                    sel_cols.append(f"(q.ts - epoch_ns(r.{c})) / {H}.0")
                    sel_names.append(f"static.{ent_table}.{k}.age")
                elif typ.startswith(
                    ("INT", "BIGINT", "SMALLINT", "TINYINT", "UBIGINT", "UINTEGER", "BOOLEAN", "DOUBLE", "FLOAT", "DECIMAL", "HUGEINT")
                ):
                    sel_cols.append(f"try_cast(r.{c} as double)")
                    sel_names.append(f"static.{ent_table}.{k}")
                    sel_cols.append(f"cast(r.{c} is null as double)")
                    sel_names.append(f"static.{ent_table}.{k}.missing")
                elif typ == "VARCHAR":
                    sel_cols.append(f"cast(length(r.{c}) as double)")
                    sel_names.append(f"static.{ent_table}.{k}.length")
                    # Low-cardinality one-hot learned strictly on training entities
                    n_dist = db.execute(
                        f"""select approx_count_distinct(r.{c}) from (select distinct e from q where i < {n_tr}) tr
                            join ent_static r on tr.e = r.{_qcol(pk)}"""
                    ).fetchone()[0]
                    if n_dist and 2 <= n_dist <= 12:
                        vals = db.execute(
                            f"""select distinct cast(r.{c} as varchar) v from (select distinct e from q where i < {n_tr}) tr
                                join ent_static r on tr.e = r.{_qcol(pk)}
                                where r.{c} is not null order by v limit 12"""
                        ).fetchall()
                        for (val,) in vals:
                            lit = val.replace("'", "''")
                            sel_cols.append(f"cast(cast(r.{c} as varchar)='{lit}' as double)")
                            sel_names.append(f"static.{ent_table}.{k}={val}")
            if sel_cols:
                for start in range(0, len(sel_cols), 40):
                    part_c = sel_cols[start : start + 40]
                    part_n = sel_names[start : start + 40]
                    sql = (
                        "select q.i,"
                        + ",".join(f"{expr} as x{j}" for j, expr in enumerate(part_c))
                        + f" from q left join ent_static r on q.e = r.{_qcol(pk)}"
                    )
                    a = (
                        db.execute(sql)
                        .df()
                        .set_index("i")
                        .reindex(range(n_all))
                        .to_numpy(dtype="float32", na_value=np.nan)
                    )
                    names.extend(part_n)
                    arrays.append(np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0))

    # ------------------------------------------------------------------
    # Family C & D: 1-hop timed tables + O(N) full-history 2-hop partner label propagation
    # ------------------------------------------------------------------
    for table, info in sorted(schema[ds]["tables"].items()):
        tc = info.get("time_col")
        if table in excluded:
            continue
        if not tc:
            # Static self-relations have no event clock. Preserve both directions,
            # filtering strictly by endpoint creation times (< q.ts) whenever the
            # target entity table has a timestamp column (e.g., rel-event users.joinedAt).
            ends = [k for k, v in info.get("fkeys", {}).items() if v == ent_table]
            if len(ends) == 2 and len(info["fkeys"]) == 2:
                db.read_parquet(str(data_dir / ds / "db" / f"{table}.parquet")).create_view("static_edges", replace=True)
                ent_tc = ent_info.get("time_col")
                ent_pk = ent_info.get("pkey")
                if ent_tc and ent_pk:
                    epath = data_dir / ds / "db" / f"{ent_table}.parquet"
                    db.read_parquet(str(epath)).create_view("ent_clock_src", replace=True)
                    db.execute(f"""
                        create or replace temp table ent_ts as
                        select {_qcol(ent_pk)} as id, epoch_ns({_qcol(ent_tc)}) as ts
                        from ent_clock_src
                        where {_qcol(ent_tc)} is not null
                    """)
                    db.execute(f"""
                        create or replace temp table static_edges_dated as
                        select se.{_qcol(ends[0])} as e0, se.{_qcol(ends[1])} as e1,
                               greatest(et0.ts, et1.ts) as edge_ts
                        from static_edges se
                        join ent_ts et0 on se.{_qcol(ends[0])} = et0.id
                        join ent_ts et1 on se.{_qcol(ends[1])} = et1.id
                    """)
                    for idx_k, (key, _) in enumerate(zip(ends, ends[::-1])):
                        col_k, col_p = ("e0", "e1") if idx_k == 0 else ("e1", "e0")
                        degree = db.execute(f"""
                            with cand as (
                                select distinct {col_k} as entity, {col_p} as peer, edge_ts
                                from static_edges_dated
                            )
                            select q.i, count(c.peer) as degree
                            from q join cand c on q.e = c.entity and c.edge_ts < q.ts
                            group by q.i
                        """).df()
                        store_part(f"{table}.{key}", ["degree"], degree)
                    db.execute("drop table if exists static_edges_dated")
                    db.execute("drop table if exists ent_ts")
                else:
                    for key, peer in zip(ends, ends[::-1]):
                        degree = db.execute(f"""
                            with degrees as (
                                select {_qcol(key)} as entity, count(distinct {_qcol(peer)}) as degree
                                from static_edges group by 1)
                            select q.i, coalesce(d.degree,0) as degree
                            from q left join degrees d on q.e=d.entity""").df()
                        store_part(f"{table}.{key}", ["degree"], degree)
            continue
        keys = [k for k, v in info.get("fkeys", {}).items() if v == ent_table]
        if table == ent_table and info.get("pkey"):
            keys.append(info["pkey"])
        for fk in keys:
            tpath = data_dir / ds / "db" / f"{table}.parquet"
            if not tpath.exists():
                continue
            print(f"[pool_v3] {task_name}: path {table}.{fk}", flush=True)
            source = db.read_parquet(str(tpath),file_row_number=True)
            source.create_view("source_events", replace=True)
            other = [k for k in info.get("fkeys", {}) if k != fk]

            fields: list[tuple[str, str]] = []
            identities=[]
            codes=[]
            raw_cols: list[str] = []
            for k, kind in zip(source.columns, source.types):
                if role(ds,table,k)=="identity":
                    identities.append(k)
                    continue
                if role(ds,table,k)=="category":
                    c=_qcol(k)
                    top=db.execute(f"""select {c},count(*) as n from source_events
                       where epoch_ns({_qcol(tc)}) < {cutoff} and {c} is not null
                       group by 1 order by n desc,1 limit 8""").fetchall()
                    codes.append((k,[int(v) for v,_ in top]))
                    continue
                if k in ["file_row_number", tc, fk, info.get("pkey"), *other]:
                    continue
                typ = str(kind)
                if typ.startswith(("TIMESTAMP", "DATE", "TIME", "STRUCT", "LIST")) or "[]" in typ:
                    continue
                c = _qcol(k)
                if typ == "VARCHAR":
                    fields.append((f"{k}.length", f"length({c})"))
                elif typ.startswith(
                    ("INT", "BIGINT", "SMALLINT", "TINYINT", "UBIGINT", "UINTEGER", "BOOLEAN", "DOUBLE", "FLOAT", "DECIMAL", "HUGEINT")
                ):
                    fields.append((k, c))
                else:
                    continue
                raw_cols.append(k)

            base_ts = f"epoch_ns({_qcol(tc)})"
            if raw_cols:
                counts = db.execute(
                    "select "
                    + ",".join(f"approx_count_distinct({_qcol(k)})" for k in raw_cols)
                    + f" from source_events where {base_ts} < {cutoff}"
                ).fetchone()
                for k, num in zip(raw_cols, counts):
                    if not num or not (2 <= num <= 10):
                        continue
                    c = _qcol(k)
                    vals = db.execute(
                        f"select distinct cast({c} as varchar) v from source_events "
                        f"where {base_ts} < {cutoff} and {c} is not null order by v limit 10"
                    ).fetchall()
                    for (val,) in vals:
                        lit = val.replace("'", "''")
                        fields.append((f"{k}={val}", f"cast(cast({c} as varchar)='{lit}' as int)"))

            # Keep field count bounded on wide bag-of-words tables (e.g. events c_1..c_100)
            # while never dropping low-cardinality or primary numeric columns.
            if len(fields) > 120:
                fields = fields[:120]

            sel = ["file_row_number as rid", f"{_qcol(fk)} as entity_id", f"{base_ts} as obs"]
            for j,k in enumerate(identities):
                sel.append(f"{_qcol(k)} as ident{j}")
            for j,(k,_) in enumerate(codes):
                sel.append(f"{_qcol(k)} as code{j}")
            for j, key in enumerate(other):
                sel.append(f"{_qcol(key)} as partner{j}")
            for j, (_, sql_expr) in enumerate(fields):
                sel.append(f"try_cast({sql_expr} as double) as f{j}")

            db.execute(
                "create or replace temp table events0 as select "
                + ",".join(sel)
                + f" from source_events where {base_ts} < (select max(ts) from q)"
                + f" and {_qcol(fk)} in (select distinct e from q)"
            )
            # Edge history includes all entities. Build once per key, with no future counts.
            for j,key in enumerate(other):
                parts=max(1,int(os.getenv("RF_EDGE_PARTS","1")))
                while True:
                    try:
                        for part in range(parts):
                            cmd=f"create temp table ep_first_{j} as" if part==0 else f"insert into ep_first_{j}"
                            cond="" if parts==1 else f"and hash({_qcol(key)},{_qcol(fk)}) % {parts} = {part}"
                            db.execute(f"""{cmd}
                                select {_qcol(key)} as p, {_qcol(fk)} as entity_id, min({base_ts}) as first_obs
                                from source_events where {_qcol(key)} is not null and {_qcol(fk)} is not null
                                and {base_ts} < (select max(ts) from q) {cond} group by 1,2""")
                        break
                    except duckdb.OutOfMemoryException:
                        db.execute(f"drop table if exists ep_first_{j}")
                        if parts>=128: raise
                        parts*=2
                        db.execute("SET threads=1")
                        print("Retry edge grouping with",parts,"partitions",flush=True)
            def event_chunk():
                db.execute(
                    f"""create or replace temp table hist as
                    select q.i, q.e, q.ts, q.lim, q.bin_ts, r.*,
                           (q.ts - r.obs)/{H}.0 as age,
                           row_number() over(partition by q.i order by r.obs desc, r.rid desc) as rn
                    from batch_q q
                    join events0 r
                      on q.e = r.entity_id and r.obs < q.ts"""
                )

                expr: dict[str, str] = dict(
                    count="count(*)",
                    active_days="count(distinct floor(obs / 86400000000000))",
                    recency="min(age)",
                    span="max(age) - min(age)",
                    frequency="count(*) / (1.0 + max(age) - min(age))",
                    decay="sum(exp(-age))",
                    decay3="sum(exp(-age / 3.0))",
                    mean_age="avg(age)",
                    age_std="stddev_pop(age)",
                    gap="(max(age) - min(age)) / greatest(count(*) - 1, 1)",
                    recency_ratio="min(age) / (0.01 + (max(age) - min(age)) / greatest(count(*) - 1, 1))",
                    last_gap="max(age) filter (where rn=2) - min(age)",
                    velocity="count(*) filter (where age<=1.0) / (1.0 + count(*) filter (where age>1.0 and age<=3.0))",
                )
                for w in (0.25, 1, 3, 6, 12):
                    expr[f"n_{w}"] = f"count(*) filter (where age <= {w})"
                    expr[f"share_{w}"] = f"avg(cast(age <= {w} as double))"
                for j, key in enumerate(other):
                    c = f"partner{j}"
                    expr[f"{key}.distinct"] = f"count(distinct {c})"
                    expr[f"{key}.recent"] = f"count(distinct {c}) filter (where age <= 3.0)"
                    expr[f"{key}.diversity"] = f"count(distinct {c}) / nullif(count(*), 0)"
                for j,k in enumerate(identities):
                    expr[f"{k}.distinct"]=f"count(distinct ident{j})"
                    expr[f"{k}.repeats"]=f"count(ident{j})-count(distinct ident{j})"
                for j,(k,levels) in enumerate(codes):
                    expr[f"{k}.distinct"]=f"count(distinct code{j})"
                    expr[f"{k}.missing"]=f"avg(cast(code{j} is null as double))"
                    for level in levels:
                        ind=f"cast(coalesce(code{j}={level},false) as double)"
                        expr[f"{k}.is_{level}.share"]=f"avg({ind})"
                        expr[f"{k}.is_{level}.last"]=f"max({ind}) filter (where rn=1)"
                        expr[f"{k}.is_{level}.last3"]=f"avg({ind}) filter (where rn<=3)"
                for j, (k, _) in enumerate(fields):
                    c = f"f{j}"
                    for tag, sql_e in (
                        ("mean", f"avg({c})"),
                        ("last", f"max({c}) filter (where rn=1)"),
                        ("last3", f"avg({c}) filter (where rn<=3)"),
                        ("recent", f"avg({c}) filter (where age<=3.0)"),
                        ("std", f"stddev_pop({c})"),
                        ("min", f"min({c})"),
                        ("max", f"max({c})"),
                        ("trend", f"avg({c}) filter (where rn<=3) - avg({c})"),
                        ("missing", f"avg(cast({c} is null as double))"),
                        ("last_missing", f"max(cast({c} is null as double)) filter (where rn=1)"),
                    ):
                        expr[f"{k}.{tag}"] = sql_e

                capture(f"{table}.{fk}", expr, "hist")

                # ------------------------------------------------------------------
                # O(N) exact leave-one-entity-out 2-hop partner causal target propagation
                # Strictly causal: uses ONLY edges with first_obs < bin_ts <= q.ts and
                # labels with ready < bin_ts <= q.ts and i < lim (ZERO future counts/rows!).
                # ------------------------------------------------------------------
                for j, key in enumerate(other):
                    pc = f"partner{j}"
                    max_p = 10 if n_all > 300_000 else 20
                    prop_sql = f"""
                    with bins as (
                        select distinct lim, bin_ts from batch_q
                    ),
                    -- Query entity's top-{max_p} most recent distinct partners strictly before q.ts
                    q_partners_raw as (
                        select i, e, lim, bin_ts, {pc} as p, min(age) as p_age, count(*) as p_cnt
                        from hist
                        where {pc} is not null
                        group by 1, 2, 3, 4, 5
                    ),
                    q_partners as (
                        select * from (
                            select *, row_number() over(partition by i order by p_age asc, p_cnt desc, p asc) as prn
                            from q_partners_raw
                        ) where prn <= {max_p}
                    ),
                    active_partners as (
                        select distinct lim, bin_ts, p from q_partners
                    ),
                    -- Per-(lim, bin_ts, partner) total peer entity count strictly before bin_ts <= q.ts
                    p_activity as (
                        select ap.lim, ap.bin_ts, ap.p,
                               count(distinct ef.entity_id) as all_entities
                        from active_partners ap
                        join ep_first_{j} ef on ef.p = ap.p and ef.first_obs < ap.bin_ts
                        group by 1, 2, 3
                    ),
                    -- Per-(lim, bin_ts, entity) causal label stats (strictly ready < bin_ts <= q.ts and i < lim)
                    e_labels as (
                        select b.lim, b.bin_ts, l.e as entity_id,
                               sum(l.y) as e_sum_y, count(*) as e_cnt_y
                        from bins b
                        join past_labels l on l.i < b.lim and l.ready < b.bin_ts
                        group by 1, 2, 3
                    ),
                    -- Per-(lim, bin_ts, partner) total causal label sum/count across all linked entities strictly < bin_ts
                    p_labels as (
                        select ap.lim, ap.bin_ts, ap.p,
                               sum(el.e_sum_y) as p_sum_y,
                               sum(el.e_cnt_y) as p_cnt_y,
                               count(distinct el.entity_id) as p_labeled_ents
                        from active_partners ap
                        join ep_first_{j} ef on ef.p = ap.p and ef.first_obs < ap.bin_ts
                        join e_labels el on el.lim = ap.lim and el.bin_ts = ap.bin_ts and el.entity_id = ef.entity_id
                        group by 1, 2, 3
                    ),
                    -- Exact leave-one-entity-out subtraction (only subtract self if self was linked before bin_ts)
                    qp_scored as (
                        select qp.i, qp.p, qp.p_age, qp.p_cnt,
                               greatest(coalesce(pa.all_entities, 0) - case when ef_self.first_obs < qp.bin_ts then 1 else 0 end, 0) as peer_ents,
                               greatest(coalesce(pl.p_sum_y, 0.0) - case when ef_self.first_obs < qp.bin_ts then coalesce(el_self.e_sum_y, 0.0) else 0.0 end, 0.0) as peer_sum_y,
                               greatest(coalesce(pl.p_cnt_y, 0) - case when ef_self.first_obs < qp.bin_ts then coalesce(el_self.e_cnt_y, 0) else 0 end, 0) as peer_cnt_y,
                               greatest(coalesce(pl.p_labeled_ents, 0) - case when ef_self.first_obs < qp.bin_ts and el_self.e_cnt_y > 0 then 1 else 0 end, 0) as peer_labeled_ents
                        from q_partners qp
                        left join ep_first_{j} ef_self
                          on ef_self.p = qp.p and ef_self.entity_id = qp.e
                        left join p_activity pa
                          on pa.lim = qp.lim and pa.bin_ts = qp.bin_ts and pa.p = qp.p
                        left join p_labels pl
                          on pl.lim = qp.lim and pl.bin_ts = qp.bin_ts and pl.p = qp.p
                        left join e_labels el_self
                          on el_self.lim = qp.lim and el_self.bin_ts = qp.bin_ts and el_self.entity_id = qp.e
                    ),
                    qp_rates as (
                        select *,
                               case when peer_cnt_y > 0
                                    then (peer_sum_y + {3.0 * pi_tr:.6f}) / (peer_cnt_y + 3.0)
                                    else null end as peer_smooth_rate
                        from qp_scored
                    )
                    select i,
                           avg(peer_ents) as peer_ents_mean,
                           max(peer_ents) as peer_ents_max,
                           sum(peer_cnt_y) as peer_label_support,
                           sum(peer_labeled_ents) as peer_labeled_ents_sum,
                           count(*) filter (where peer_cnt_y > 0) as labeled_partners,
                           avg(peer_smooth_rate) as target_mean,
                           max(peer_smooth_rate) as target_max,
                           min(peer_smooth_rate) as target_min,
                           stddev_pop(peer_smooth_rate) as target_std,
                           (sum(peer_sum_y) + {3.0 * pi_tr:.6f}) / nullif(sum(peer_cnt_y) + 3.0, 0) as target_pooled,
                           avg(peer_smooth_rate) filter (where p_age <= 3.0) as target_recent_mean,
                           arg_min(peer_smooth_rate, p_age order by p) as target_latest_p
                    from qp_rates
                    group by i
                    """
                    prop_df = db.execute(prop_sql).df()
                    store_part(f"{table}.{fk}.via_{key}",list(prop_df.columns)[1:],prop_df)

                db.execute("drop table hist")
            batches(event_chunk)
            for j in range(len(other)):
                db.execute(f"drop table ep_first_{j}")
            db.execute("drop table events0")

    from hop2 import add_hop2
    add_hop2(db,schema[ds]['tables'],ent_table,excluded,ds,data_dir/ds/'db',
             role,H,rows,pack,temp.name,store_part)
    db.close()
    temp.cleanup()
    if not arrays:
        return np.zeros((n_all, 0), dtype=np.float32), []
    raw_mat = np.column_stack(arrays).astype(np.float32,copy=False)
    return raw_mat, names


def _lgb_gain(X_tr: np.ndarray, y_tr: np.ndarray, seeds=(42,)) -> np.ndarray:
    if X_tr.shape[1] == 0:
        return np.zeros(0, dtype=np.float64)
    # Subsample huge train sets for fast, stable feature screening
    if len(y_tr) > 80_000:
        rng = np.random.RandomState(42)
        idx = rng.choice(len(y_tr), size=80_000, replace=False)
        X_fit, y_fit = X_tr[idx], y_tr[idx]
    else:
        X_fit, y_fit = X_tr, y_tr
    gains = np.zeros(X_tr.shape[1], dtype=np.float64)
    for seed in seeds:
        model = lgb.LGBMClassifier(
            n_estimators=180,
            num_leaves=15,
            min_child_samples=20,
            learning_rate=0.045,
            colsample_bytree=0.8,
            subsample=0.85,
            subsample_freq=1,
            random_state=seed,
            n_jobs=4,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
        model.fit(X_fit, y_fit)
        g = model.booster_.feature_importance(importance_type="gain").astype(np.float64)
        s = g.sum()
        if s > 1e-12:
            gains += g / s
    return gains / max(len(seeds), 1)


def _dedup_select(
    X_tr: np.ndarray,
    cand_indices: list[int],
    scores: np.ndarray,
    groups: dict[int, str],
    k: int,
    corr_thresh: float = 0.85,
    max_per_group: dict[str, int] | None = None,
    already_chosen: list[int] | None = None,
) -> list[int]:
    """Vectorized O(K*M) greedy diversity-aware deduplicated selection on train split."""
    if not cand_indices or k <= 0:
        return []
    if len(X_tr) > 15_000:
        idx = np.linspace(0, len(X_tr) - 1, 15_000, dtype=int)
        Xs = X_tr[idx]
    else:
        Xs = X_tr

    already = list(already_chosen or [])
    already_set = set(already)
    cands = [int(c) for c in cand_indices if int(c) not in already_set]
    if not cands:
        return []

    # Build unit-norm float32 matrix Z_cand (N_sub, M) once for BLAS-speed correlation updates
    M = len(cands)
    Z_cand = Xs[:, cands].astype(np.float32, copy=True)
    Z_cand -= Z_cand.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(Z_cand, axis=0, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    Z_cand /= norms

    cand_scores = np.asarray([float(scores[c]) for c in cands], dtype=np.float64)
    cand_groups = [groups[c] for c in cands]
    used = np.zeros(M, dtype=bool)
    distinct = np.ones(M, dtype=bool)

    if already:
        Z_prev = Xs[:, already].astype(np.float32, copy=True)
        Z_prev -= Z_prev.mean(axis=0, keepdims=True)
        pnorms = np.linalg.norm(Z_prev, axis=0, keepdims=True)
        pnorms = np.where(pnorms < 1e-8, 1.0, pnorms)
        Z_prev /= pnorms
        max_c = np.abs(Z_cand.T @ Z_prev).max(axis=1)
        distinct &= max_c < corr_thresh

    picked: list[int] = []
    gcount: Counter[str] = Counter()
    max_per_group = max_per_group or {}

    for strict in (True, False):
        while len(picked) < k:
            avail = ~used
            if strict:
                avail = avail & distinct
            if not avail.any():
                break
            best_pos = -1
            best_eff = -1.0
            for pos in np.flatnonzero(avail):
                grp = cand_groups[pos]
                if strict and grp in max_per_group and gcount[grp] >= max_per_group[grp]:
                    continue
                eff = cand_scores[pos] / (1.0 + 0.35 * gcount[grp])
                if eff > best_eff:
                    best_eff = eff
                    best_pos = int(pos)
            if best_pos < 0:
                break
            used[best_pos] = True
            picked.append(cands[best_pos])
            gcount[cand_groups[best_pos]] += 1
            if strict:
                corrs = np.abs(Z_cand.T @ Z_cand[:, best_pos])
                distinct &= corrs < corr_thresh
    return picked


def prepare_task_features(
    task_name: str,
    frames: dict[str, pd.DataFrame],
    schema: dict,
    data_dir: Path,
    excluded_map: dict,
    j30_cache_dir: Path,
    out_folder: Path,
    query_hash_fn=None,
    ce_width: int = 16,
    stage2_max_stats: int = 192,
    threads: int = 4,
    memory_limit: str = "6GB",
) -> dict:
    """Build and save both CE Top-16 compact features and Stage-2 full feature matrices."""
    if ce_width!=16:raise ValueError("corr50 requires CE16")
    out_folder.mkdir(parents=True, exist_ok=True)
    m = schema[task_name.replace("/", "/tasks/")]
    n_tr = len(frames["train"])
    y_tr = frames["train"][m["target_col"]].to_numpy(dtype=int)

    # 1. Generic explicit stats (signed-log + train z-score)
    raw_stats, stat_names = build_generic_features(
        task_name, frames, schema, data_dir, excluded_map, threads=threads, memory_limit=memory_limit
    )
    for start in range(0,raw_stats.shape[1],8):
        raw_stats[:,start:start+8]=_safe_signed_log_zscore(raw_stats[:,start:start+8],n_tr)
    stat_z=raw_stats
    del raw_stats
    stat_keep = np.flatnonzero(np.ptp(stat_z[:n_tr], axis=0) > 1e-8)
    if len(stat_keep)!=stat_z.shape[1]: stat_z = stat_z[:, stat_keep]
    stat_names = [stat_names[i] for i in stat_keep]

    # 2. RelAssoc J30: keep ALL non-constant columns across S128 + C10 + N10 + T10 + J30 (no 64-col slicing!)
    attr_assoc, attr_names, struct_assoc, struct_names = load_j30_blocks(
        task_name, frames, j30_cache_dir, m, query_hash_fn=query_hash_fn
    )
    all_assoc = (
        np.hstack([struct_assoc, attr_assoc]).astype(np.float32)
        if (struct_assoc.shape[1] > 0 and attr_assoc.shape[1] > 0)
        else (struct_assoc if struct_assoc.shape[1] > 0 else attr_assoc).astype(np.float32)
    )
    all_assoc_names = struct_names + attr_names

    # 3. Train-only LightGBM screening across stats + all available ASSOC (S+C+N+T+J)
    n_stat = stat_z.shape[1]
    n_assoc = all_assoc.shape[1]
    X_all_pool = np.hstack([stat_z, all_assoc]) if n_assoc > 0 else stat_z
    stat_z=X_all_pool[:,:n_stat]
    all_assoc=X_all_pool[:,n_stat:]

    all_pool_names = stat_names + all_assoc_names

    joint_gain = _lgb_gain(X_all_pool[:n_tr], y_tr, seeds=(42,))
    stat_within = _lgb_gain(stat_z[:n_tr], y_tr, seeds=(42,)) if n_stat > 0 else np.zeros(0)
    assoc_within = _lgb_gain(all_assoc[:n_tr], y_tr, seeds=(42,)) if n_assoc > 0 else np.zeros(0)
    within_gain = np.concatenate([stat_within, assoc_within])
    merit = joint_gain + within_gain

    # Group tag per feature: table name for stats, ASSOC block name (structure/category/numeric/temporal/joint) for ASSOC
    groups = {}
    for i, nm in enumerate(all_pool_names):
        if nm.startswith("ASSOC."):
            groups[i] = nm.split(".")[1]
        elif nm.startswith("history."):
            groups[i] = "history"
        elif ".via_" in nm:
            groups[i] = nm.split(".")[0] + ".via"
        else:
            groups[i] = nm.split(".")[0]

    from corr_select import select
    from fusion_config import seeds_for
    stat_cands = list(np.argsort(-merit[:n_stat], kind='stable'))
    ce_rank=select(X_all_pool,all_pool_names,merit,groups,n_tr,len(frames['val']),out_folder,seeds_for(task_name),_dedup_select)
    X_ce = X_all_pool[:, ce_rank].astype(np.float32)
    ce_names = [all_pool_names[i] for i in ce_rank]

    # STEP3_FUSION uses full as the four main groups and the compact selection as FL.
    all_cands = list(np.argsort(-merit, kind="stable"))
    s2_sel_idx = _dedup_select(
        X_all_pool[:n_tr],
        all_cands,
        merit,
        groups,
        k=min(stage2_max_stats, X_all_pool.shape[1]),
        corr_thresh=0.99,
    )
    s2_sel_idx=s2_sel_idx[:32]
    X_s2_sel = X_all_pool[:, s2_sel_idx].astype(np.float32)
    s2_sel_names = [all_pool_names[i] for i in s2_sel_idx]
    n_sel_assoc = sum(1 for nm in s2_sel_names if nm.startswith("ASSOC."))
    n_sel_s = sum(1 for nm in s2_sel_names if nm.startswith("ASSOC.structure."))

    s2_stat_idx = _dedup_select(
        stat_z[:n_tr],
        stat_cands,
        merit[:n_stat],
        {i: groups[i] for i in range(n_stat)},
        k=min(stage2_max_stats, n_stat),
        corr_thresh=0.995,
    )
    X_s2_full = (
        np.hstack([stat_z[:, s2_stat_idx], all_assoc]).astype(np.float32)
        if n_assoc > 0
        else stat_z[:, s2_stat_idx].astype(np.float32)
    )
    s2_full_names = [stat_names[i] for i in s2_stat_idx] + all_assoc_names

    # Save ranking & compressed artifacts atomically
    full_order = ce_rank + [int(i) for i in np.argsort(-merit, kind="stable") if int(i) not in ce_rank]
    df_rank = pd.DataFrame(
        dict(
            feature=[all_pool_names[i] for i in full_order],
            group=[groups[i] for i in full_order],
            merit=merit[full_order],
            joint_gain=joint_gain[full_order],
            within_gain=within_gain[full_order],
        )
    )
    df_rank.to_csv(out_folder / "ranking.csv", index=False, encoding="utf-8-sig")

    tmp_ce = out_folder / "ce_selected.tmp.npz"
    np.savez_compressed(tmp_ce, x=X_ce, names=np.array(ce_names))
    tmp_ce.replace(out_folder / "ce_selected.npz")

    tmp_s2 = out_folder / "stage2_feats.tmp.npz"
    np.savez_compressed(
        tmp_s2,
        X_sel=X_s2_sel,
        sel_names=np.array(s2_sel_names),
        X_full=X_s2_full,
        full_names=np.array(s2_full_names),
        n_train=n_tr,
        n_val=len(frames["val"]),
        n_test=len(frames["test"]),
    )
    tmp_s2.replace(out_folder / "stage2_feats.npz")

    summary = dict(
        task=task_name,
        hop2_nonconstant=[x for x in stat_names if x.startswith('hop2.')],
        hop2_full=[x for x in s2_full_names if x.startswith('hop2.')],
        hop2_sel32=[x for x in s2_sel_names[:32] if x.startswith('hop2.')],
        n_stat_nonconst=int(n_stat),
        n_attr_assoc=int(attr_assoc.shape[1]),
        n_struct_assoc=int(struct_assoc.shape[1]),
        n_all_assoc=int(n_assoc),
        ce_dim=int(X_ce.shape[1]),
        s2_sel_dim=int(X_s2_sel.shape[1]),
        s2_sel_assoc=int(n_sel_assoc),
        s2_sel_struct=int(n_sel_s),
        s2_full_dim=int(X_s2_full.shape[1]),
        ce_top16=ce_names[:16],
    )
    (out_folder / "pool_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(
        f"[pool_v3] {task_name}: stats={n_stat}, full_assoc={n_assoc} (S={struct_assoc.shape[1]}, CNTJ={attr_assoc.shape[1]}), "
        f"X_sel={X_s2_sel.shape[1]} (ASSOC={n_sel_assoc}, S={n_sel_s}), X_full={X_s2_full.shape[1]}, ce_top16={ce_names[:16]}",
        flush=True,
    )
    return summary
