"""Process-local graph input adapters. No changes to site-packages or model code."""
import numpy as np
import pandas as pd
import torch
import torch_frame as tf
from torch_frame.data import dataset, mapper
from torch_frame.data.stats import StatType

_original_stats = dataset.compute_col_stats
_original_forward = mapper.EmbeddingTensorMapper.forward


def column_stats(ser, stype, sep=None, time_format=None):
    # Only scalar numerical features. Preserve categoricals, labels and keys.
    if stype == tf.numerical and pd.api.types.is_numeric_dtype(ser.dtype):
        if pd.api.types.is_bool_dtype(ser.dtype):
            print(f"[input] numeric bool {ser.name!r} -> 0/1 for statistics", flush=True)
            ser = ser.astype("float64")
        a = ser.dropna().to_numpy()
        if a.dtype.kind in "iuf" and a.size:
            # Already flat: avoid torch_frame 0.2.3's repeated hstack on scalars.
            a = a[np.isfinite(a)]
            if a.size:
                return {StatType.MEAN: a.mean().item(), StatType.STD: a.std().item(),
                        StatType.QUANTILES: np.quantile(a, [0,.25,.5,.75,1]).tolist()}
    return _original_stats(ser, stype, sep=sep, time_format=time_format)


def stream_text(self, ser, *, device=None):
    if (self.embedder is None or not self.batch_size or not len(ser)
            or (device is not None and torch.device(device).type != "cpu")):
        return _original_forward(self, ser, device=device)
    total, bs = len(ser), self.batch_size
    out = None
    with torch.no_grad():
        for start in range(0, total, bs):
            end = min(total, start + bs)
            block = self.embedder(ser.iloc[start:end].astype(str).tolist())
            if block.ndim != 2 or block.shape[0] != end-start:
                raise ValueError(f"Bad text batch {start}:{end} {block.shape}")
            if out is None:
                out = torch.empty((total, block.shape[1]), dtype=block.dtype, device="cpu")
                print(f"[input] {ser.name}: {total} x {out.shape[1]} on CPU, batch={bs}", flush=True)
            if block.shape[1] != out.shape[1] or block.dtype != out.dtype:
                raise ValueError("Inconsistent embedding dimensions or dtype")
            out[start:end].copy_(block)
            del block
            if end == total or (start // bs + 1) % 500 == 0:
                print(f"[input] {ser.name}: {end}/{total}", flush=True)
    return mapper.MultiEmbeddingTensor(num_rows=total, num_cols=1, values=out,
                                      offset=torch.tensor([0, out.shape[1]],device="cpu"))


def install():
    dataset.compute_col_stats = column_stats
    mapper.EmbeddingTensorMapper.forward = stream_text
    print("[input-v2] flat numeric stats, CPU text buffer, offline GloVe", flush=True)
