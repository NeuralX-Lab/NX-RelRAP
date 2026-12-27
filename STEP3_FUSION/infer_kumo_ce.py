# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""STEP2_KUMO inference engine launched by STEP3_FUSION:
  - Runs matched Native Kumo (width=0) and Context-Enriched Kumo (e.g. width=16) on val & test
  - Generates strictly-causal chronological Train OOF predictions for Native Kumo (width=0)
    so Stage-2 residual models train on full `train` in logit space (never on `val`!)
  - Reuses a single KumoRelational model instance across widths/seeds via model.clear() for speed.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import relbench
import torch

pa.set_cpu_count(1)
torch.set_num_threads(2)
torch.set_num_interop_threads(1)

import sdm

# Host graph patch (used in STEP2_KUMO to avoid cuDF/GPU graph segfaults on large tables)
try:
    import keys_graph as host_graph

    host_graph.install()
except ImportError:
    host_graph = None

for _kname in ("rmsnorm_cast", "segment_multi_reduce"):
    _mod = importlib.import_module("sdm._kernels." + _kname)
    setattr(_mod, "_triton_" + _kname, None)

_reduce_mod = importlib.import_module("sdm._kernels.segment_multi_reduce")
_raw_reduce = _reduce_mod._eager_segment_multi_reduce


def _tiled_reduce(src, index, edge_attr, offsets, edge_type=None):
    if index.numel() * src.shape[1] <= 8_000_000:
        return _raw_reduce(src, index, edge_attr, offsets, edge_type)
    out = src.new_empty((offsets.numel() - 1, 5, src.shape[1]))
    step = max(1, min(128, 8_000_000 // max(1, index.numel())))
    for j in range(0, src.shape[1], step):
        out[:, :, j : j + step] = _raw_reduce(
            src[:, j : j + step], index, edge_attr[:, j : j + step], offsets, edge_type
        )
    return out


_reduce_mod._eager_segment_multi_reduce = _tiled_reduce


def _ns_series(values) -> np.ndarray:
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit("ns").asi8


def positive_column(names):
    keys={str(k).lower():k for k in names}
    pos=[keys[k] for k in ('1','1.0','true') if k in keys]
    neg=[keys[k] for k in ('0','0.0','false') if k in keys]
    if len(pos)==len(neg)==1 and len(keys)==2:
        return pos[0]
    raise ValueError(f"Unexpected binary prediction columns {names!r}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--context_size", type=int, default=10_000)
    parser.add_argument("--context_mode", choices=("last", "rnd"), default="last")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_test_steps", type=int, default=None)
    parser.add_argument("--num_neighbors", type=int, nargs="*", default=[16, 16])
    parser.add_argument("--num_estimators", type=int, default=8)
    parser.add_argument("--num_lags", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--text_dim", type=int, default=0)
    parser.add_argument("--folder", type=str, required=True)
    parser.add_argument("--widths", type=int, nargs="+", default=[0, 16])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    parser.add_argument("--train_oof", action="store_true", help="Compute strictly-causal train OOF for width=0")
    parser.add_argument("--train_oof_chunks", type=int, default=6)
    parser.add_argument("--train_oof_max_rows", type=int, default=80_000)
    parser.add_argument("--train_oof_estimators", type=int, default=4)
    parser.add_argument("--validation_only", action="store_true")
    args = parser.parse_args()

    folder = Path(args.folder)
    folder.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[infer_kumo_ce] task={Path(args.dataset).name}/{args.task} device={device} widths={args.widths} seeds={args.seeds}", flush=True)

    dataset = relbench.load_dataset(args.dataset)
    task = dataset.load_task(args.task)
    db = task.get_db(upto_test_timestamp=False)
    data = sdm.RelationalData(
        tables={
            name: sdm.TableTensor.from_pandas(
                df=table.df,
                stypes=sdm.infer_stypes(
                    table.df.head(10_000),
                    overrides={
                        cast(str, table.pkey_col): "id",
                        **dict.fromkeys(table.fkey_col_to_pkey_table, "id"),
                    },
                    text=("infer" if args.text_dim > 0 and name == task.entity_table else "drop"),
                    unsupported="drop",
                ),
            )
            for name, table in db.table_dict.items()
        },
        relationships=[
            {
                "left_table": left_table,
                "left_column": left_column,
                "right_table": right_table,
                "right_column": cast(str, db.table_dict[right_table].pkey_col),
            }
            for left_table, table in db.table_dict.items()
            for left_column, right_table in table.fkey_col_to_pkey_table.items()
        ],
    )

    dfs = [task.get_table(split, mask_input_cols=(split == "test")).df for split in ("train", "val", "test")]
    n, nv, nt = map(len, dfs)
    df = pd.concat(dfs, ignore_index=True)
    clock, entity, target = task.time_col, task.entity_col, task.target_col
    stamp = _ns_series(df[clock])
    ready = stamp + int(pd.Timedelta(task.timedelta).value)

    # Strictly causal lag features (never use val labels for val queries or test labels anywhere)
    lag = np.full((len(df), args.num_lags), np.nan)
    values = df[target].to_numpy()
    for ids in df.groupby(entity, sort=False).indices.values():
        for train_end, row_end in [(n, n + nv), (n + nv, len(df))]:
            idx = ids[ids < train_end]
            idx = idx[np.argsort(ready[idx], kind="stable")]
            qidx = ids[(ids >= (0 if train_end == n else n + nv)) & (ids < row_end)]
            for i in qidx:
                j = ready[idx].searchsorted(stamp[i], side="left")
                v = values[idx[max(0, j - args.num_lags) : j]][::-1]
                lag[i, : len(v)] = v
    for j in range(args.num_lags):
        df[f"{target}_lag_{j + 1}"] = pd.Series(lag[:, j]).astype("Int64").astype(object)

    # Load compact CE features if any width > 0 is requested
    X_ce = None
    if any(w > 0 for w in args.widths):
        with np.load(folder / "ce_selected.npz") as z:
            X_ce = z["x"]
        assert X_ce.shape[0] == len(df), (X_ce.shape, len(df))

    if args.text_dim > 0:
        from text import embed_text

        ent_tbl = db.table_dict[task.entity_table]
        ent_df = ent_tbl.df
        ent_pk = cast(str, ent_tbl.pkey_col)
        eval_mask_np = ent_df[ent_pk].isin(df[task.entity_col]).to_numpy()
        # Fit PCA strictly on training entities whose entity timestamp (if any)
        # precedes the maximum training query timestamp (never val/test entities).
        fit_mask_np = ent_df[ent_pk].isin(df.iloc[:n][task.entity_col]).to_numpy()
        if ent_tbl.time_col is not None:
            ent_ts_ns = _ns_series(ent_df[ent_tbl.time_col])
            train_max_ns = int(stamp[:n].max())
            fit_mask_np = fit_mask_np & (ent_ts_ns != np.iinfo(np.int64).min) & (ent_ts_ns < train_max_ns)

        data.tables[task.entity_table] = embed_text(  # type: ignore
            table=data.tables[task.entity_table],
            text_model="sentence-transformers/all-MiniLM-L6-v2",
            text_dim=args.text_dim,
            mask=torch.from_numpy(eval_mask_np),
            fit_mask=torch.from_numpy(fit_mask_np),
            device=device,
        )

    sampler = data.sampler(
        time_columns={
            name: table.time_col for name, table in db.table_dict.items() if table.time_col is not None
        }
    )
    kwargs: dict[str, Any] = {
        "task_link": {
            "task_column": task.entity_col,
            "table": task.entity_table,
            "table_column": cast(str, db.table_dict[task.entity_table].pkey_col),
        },
        "num_neighbors": args.num_neighbors,
        "task_time_column": task.time_col,
    }

    if not set(np.unique(values[:n])).issubset({0,1}):
        raise ValueError("Expected binary train labels")
    model = sdm.models.KumoRelational(task="classification", device=device)

    def predict_block(context, query, seed: int, n_est: int, oof=False) -> np.ndarray:
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        num_estimators = n_est
        if len(context) > args.context_size:
            width = args.context_size * num_estimators
            if args.context_mode == "last" and len(context) > width:
                order = context.datetime.reshape(-1).argsort(descending=True)
                context = context[order[:width]]
            repeats = math.ceil(width / len(context))
            perm = torch.cat([torch.randperm(len(context)) for _ in range(repeats)])
            context = context[perm[:width]]
            if num_estimators > 1:
                context = context.unflatten(0, (num_estimators, args.context_size))
                num_estimators = None

        def _run_one(sub_ctx, sub_n_est, sub_num_estimators):
            model.clear()
            ctx_t, rel_t = sampler(sub_ctx, **kwargs).to(device)
            with torch.amp.autocast(device.type, torch.float16, enabled=(device.type == "cuda")):
                model.fit(
                    x=ctx_t.drop_columns(task.target_col),
                    y=ctx_t[task.target_col],
                    related_tables=rel_t,
                    num_estimators=sub_num_estimators,
                )
            del ctx_t, rel_t
            parts = []
            with torch.no_grad(), torch.amp.autocast(device.type, torch.float16, enabled=(device.type == "cuda")):
                for batch in query.split(args.batch_size, -2):
                    x = batch.drop_columns(target)
                    if sub_num_estimators is None:
                        x = x.expand(sub_n_est, *x.size())
                    pred = model.predict(*sampler(x, **kwargs).to(device))
                    if oof and len(pred.column_names)==1:
                        print("OOF block skipped: sampled context returned one class",pred.column_names,flush=True)
                        return None
                    key=positive_column(pred.column_names)
                    score=pred[key].numerical.squeeze(-1)
                    a = score.detach().float().cpu().flatten().numpy()
                    parts.append(a)
            model.clear()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return np.concatenate(parts)

        est_chunk = int(os.getenv("RF_ESTIMATOR_CHUNK", "0"))
        if est_chunk <= 0 or n_est <= est_chunk:
            return _run_one(context, n_est, num_estimators)

        logit_sum = None
        weight_sum = 0
        for s0 in range(0, n_est, est_chunk):
            s1 = min(n_est, s0 + est_chunk)
            sub_k = s1 - s0
            if num_estimators is None:
                sub_ctx = context[s0] if sub_k == 1 else context[s0:s1]
                sub_num = 1 if sub_k == 1 else None
            else:
                sub_ctx = context
                sub_num = sub_k
            p_sub = _run_one(sub_ctx, sub_k, sub_num)
            if p_sub is None:
                return None
            p_clip = np.clip(p_sub.astype(np.float64), 1e-6, 1.0 - 1e-6)
            lg = np.log(p_clip / (1.0 - p_clip))
            logit_sum = lg * sub_k if logit_sum is None else (logit_sum + lg * sub_k)
            weight_sum += sub_k
        return (1.0 / (1.0 + np.exp(-(logit_sum / weight_sum)))).astype(np.float32)

    def build_tt(end: int, start_mask: int, width: int):
        eff_w = 0 if width == 0 else min(width, X_ce.shape[1])
        cols = [f"ce_{j}" for j in range(eff_w)]
        frame = df.iloc[:end].copy()
        if start_mask < end:
            frame.loc[start_mask:, target] = values[0]
        frame[target] = frame[target].astype(np.int64)
        for j, k in enumerate(cols):
            frame[k] = X_ce[:end, j]
        return sdm.TableTensor.from_pandas(
            df=frame,
            stypes={
                entity: "id",
                clock: "datetime",
                target: "categorical",
                **dict.fromkeys(cols, "numerical"),
                **{f"{target}_lag_{i + 1}": "categorical" for i in range(args.num_lags)},
            },
        )

    # ------------------------------------------------------------------
    # 1. Strictly-causal chronological Train OOF for Native Kumo (width=0)
    # ------------------------------------------------------------------
    oof_path = folder / "train_0_oof.npz"
    if args.train_oof and not oof_path.exists():
        print(f"[infer_kumo_ce] Computing strictly-causal train OOF (chunks={args.train_oof_chunks})...", flush=True)
        tt_tr = build_tt(n, n, 0)
        tr_stamp = stamp[:n]
        tr_ready = ready[:n]
        uniq_tr = np.unique(tr_stamp)

        # Find unique timestamps that have >= 32 strictly mature prior training rows
        elig_ts = [t_val for t_val in uniq_tr if int((tr_ready < t_val).sum()) >= 32]
        oof_scores = np.full(n, np.nan, dtype=np.float64)
        oof_mask = np.zeros(n, dtype=bool)

        if len(elig_ts) > 0:
            # Partition eligible timestamps into <= train_oof_chunks contiguous chronological blocks
            n_chunks = min(args.train_oof_chunks, len(elig_ts))
            ts_blocks = np.array_split(elig_ts, n_chunks)
            # Determine optional per-chunk query cap for huge tables
            total_elig_rows = int(np.isin(tr_stamp, elig_ts).sum())
            keep_prob = min(1.0, args.train_oof_max_rows / max(total_elig_rows, 1))
            rng = np.random.RandomState(42)

            for bi, ts_blk in enumerate(ts_blocks):
                t_min = int(ts_blk[0])
                ctx_ids = np.flatnonzero(tr_ready < t_min)
                if len(np.unique(values[ctx_ids]))!=2:
                    print("Skip single-class chronological OOF context",bi,len(ctx_ids),flush=True)
                    continue
                q_ids = np.flatnonzero(np.isin(tr_stamp, ts_blk))
                if keep_prob < 1.0 and len(q_ids) > 1000:
                    n_take = max(1000, int(round(len(q_ids) * keep_prob)))
                    q_ids = np.sort(rng.choice(q_ids, size=min(n_take, len(q_ids)), replace=False))
                assert tr_ready[ctx_ids].max() < tr_stamp[q_ids].min()
                # Ensure query labels are dummy-masked when passed to predict
                q_tt = tt_tr[torch.from_numpy(q_ids)]
                pred_b = predict_block(
                    tt_tr[torch.from_numpy(ctx_ids)],
                    q_tt,
                    seed=args.seeds[0],
                    n_est=min(args.num_estimators, args.train_oof_estimators),oof=True,
                )
                if pred_b is None: continue
                oof_scores[q_ids] = pred_b
                oof_mask[q_ids] = True
                print(
                    f"  [train_oof] block {bi + 1}/{len(ts_blocks)}: ctx={len(ctx_ids)} q={len(q_ids)} std={pred_b.std():.4f}",
                    flush=True,
                )
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        tmp = oof_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, p=oof_scores, mask=oof_mask, y=values[:n].astype(int))
        tmp.replace(oof_path)
        del tt_tr
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 2. Val & Test inference across requested widths & seeds
    # ------------------------------------------------------------------
    for split, start, end in [("val", n, n + nv), ("test", n + nv, len(df))]:
        if args.validation_only and split != "val":
            continue
        sets: dict[bytes, list[int]] = {}
        for at in np.unique(stamp[start:end]):
            eligible = np.flatnonzero(ready[:start] < at)
            assert len(eligible) > 0, (split, at)
            sets.setdefault(eligible.tobytes(), []).extend(np.flatnonzero(stamp[start:end] == at))
        print(f"[infer_kumo_ce] {split}: context_groups={len(sets)} rows={end - start}", flush=True)

        for width in args.widths:
            needed = [seed for seed in args.seeds if not (folder / f"{split}_{width}_{seed}.npy").exists()]
            if not needed:
                continue
            tt = build_tt(end, start, width)
            for seed in needed:
                path = folder / f"{split}_{width}_{seed}.npy"
                scores = np.full(end - start, np.nan, dtype=np.float64)
                for encoded, rows in sets.items():
                    ids = np.frombuffer(encoded, dtype=np.int64).copy()
                    r_arr = np.sort(np.asarray(rows, dtype=np.int64))
                    assert ready[ids].max() < stamp[start + r_arr].min()
                    scores[r_arr] = predict_block(
                        tt[torch.from_numpy(ids)],
                        tt[torch.from_numpy(start + r_arr)],
                        seed=seed,
                        n_est=args.num_estimators,
                    )
                assert np.isfinite(scores).all() and scores.min() >= 0.0 and scores.max() <= 1.0
                tmp = path.with_suffix(".tmp.npy")
                np.save(tmp, scores)
                tmp.replace(path)
                print(f"committed {split} w={width} seed={seed} n={len(scores)} std={scores.std():.4f}", flush=True)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            del tt
            gc.collect()


if __name__ == "__main__":
    main()
