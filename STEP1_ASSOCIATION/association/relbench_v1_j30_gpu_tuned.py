"""Official RelBench v1 Unified + J30 with GPU acceleration.

Run from the pinned official raw Parquets, with S/C/N/T and the original
four-band, 30-dimensional Joint Snapshot ASSOC. CUDA runs structural ASSOC,
C/N/T/J ASSOC log-ratios, sparse products for the exact SVD and projections.
ARPACK's iteration controller, DuckDB, Parquet I/O, sparse indexing,
standardization and final metrics use the CPU.

Fit CatBoost on CUDA. LightGBM defaults to OpenCL on Windows and CUDA on Linux.
Run with an explicitly GPU-enabled LightGBM build. Windows example, with the
official OpenCL-enabled 4.6.0 wheel in an isolated package directory:

    python -m pip install --only-binary=:all: --no-deps --target ./lgbm_opencl lightgbm==4.6.0
    python relbench_v1_j30_gpu.py --data-dir /path/to/relbench_v1 --work-dir ./j30_gpu_run --lightgbm-package-dir ./lgbm_opencl --no-ablation

On Linux use a LightGBM build with USE_CUDA=ON and omit --lightgbm-package-dir
if that build is installed in the Python environment. Windows OpenCL runs
LightGBM histograms on the GPU. CatBoost's validation AUC is computed on the
CPU. An unavailable requested LightGBM GPU backend fails during startup.
Use --lightgbm-device cpu only when you intend to use CPU for that head.

Use --gpu-index for CUDA device selection and --opencl-platform-id plus
--opencl-device-id for LightGBM OpenCL selection. Omit --data-dir to download
the pinned official Parquets. Default evaluation is 12 tasks and 10 seeds.
"""
from pathlib import Path
import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from statistics import mean, stdev
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter, sleep, time_ns

SPLITS = ("train", "val", "test")
HEADS = ("CatBoost", "LightGBM")
BLOCKS = ("structure", "category", "numeric", "temporal", "joint")
REPOSITORY = "stanford-star/relbench-v1"
REVISION = "21d7284df2a9621c71f21bc4a1a30b7e8effb8dd"

GLOBAL_HALF_LIFE_DAYS = 180.0
GLOBAL_STRUCTURE_MAX_DIM = 128
GLOBAL_AUX_MAX_DIM = 10
SMALL_RANK_CANDIDATES = (16, 32, 48, 64)
LOOKBACK_WINDOW_FORMULA = "A = min(Delta, L_50 / 2), r = (L_50 / A)^(1/3), W = (A / 4, A, A * r, A * r^2)"
DEFAULT_SEEDS = tuple(range(42, 52))
ABLATION_BLOCKS = ("S", "S+C", "S+C+N", "S+C+N+T", "S+C+N+T+J30")

# Single global CatBoost + LightGBM configuration shared identically across ALL 12 tasks.
UNIFIED_HEADS = {
    "CatBoost": {
        "iterations": 600,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 5.0,
        "border_count": 128,
        "random_strength": 1.0,
    },
    "LightGBM": {
        "n_estimators": 600,
        "num_leaves": 15,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "min_child_samples": 50,
        "reg_lambda": 5.0,
    },
}

# Official RelBench v1 task schema metadata (entity key, timestamp column, target column, official horizon Delta in days).
TASK_SPECS = {
    "rel-f1/driver-dnf":         {"entity": "driverId",    "clock": "date",      "target": "did_not_finish", "horizon_days": 30.0},
    "rel-f1/driver-top3":        {"entity": "driverId",    "clock": "date",      "target": "qualifying",     "horizon_days": 30.0},
    "rel-event/user-ignore":     {"entity": "user",        "clock": "timestamp", "target": "target",         "horizon_days": 7.0},
    "rel-event/user-repeat":     {"entity": "user",        "clock": "timestamp", "target": "target",         "horizon_days": 7.0},
    "rel-avito/user-clicks":     {"entity": "UserID",      "clock": "timestamp", "target": "num_click",      "horizon_days": 4.0},
    "rel-avito/user-visits":     {"entity": "UserID",      "clock": "timestamp", "target": "num_click",      "horizon_days": 4.0},
    "rel-stack/user-engagement": {"entity": "OwnerUserId", "clock": "timestamp", "target": "contribution",   "horizon_days": 90.0},
    "rel-stack/user-badge":      {"entity": "UserId",      "clock": "timestamp", "target": "WillGetBadge",   "horizon_days": 90.0},
    "rel-amazon/item-churn":     {"entity": "product_id",  "clock": "timestamp", "target": "churn",          "horizon_days": 90.0},
    "rel-hm/user-churn":         {"entity": "customer_id", "clock": "timestamp", "target": "churn",          "horizon_days": 7.0},
    "rel-amazon/user-churn":     {"entity": "customer_id", "clock": "timestamp", "target": "churn",          "horizon_days": 90.0},
    "rel-trial/study-outcome":   {"entity": "nct_id",      "clock": "timestamp", "target": "outcome",        "horizon_days": 365.0},
}

# Event channels used to measure age strictly before the last training query.
DB_EVENT_CLOCKS = {
    "rel-avito":  [("SearchInfo", "SearchDate"), ("VisitStream", "ViewDate"), ("PhoneRequestsStream", "PhoneRequestDate")],
    "rel-event":  [("events", "start_time"), ("event_interest", "timestamp")],
    "rel-hm":     [("transactions", "t_dat")],
    "rel-f1":     [("results", "date"), ("qualifying", "date"), ("standings", "date")],
    "rel-stack":  [("posts", "CreationDate"), ("comments", "CreationDate"), ("votes", "CreationDate"), ("badges", "Date"), ("postHistory", "CreationDate")],
    "rel-amazon": [("review", "review_time")],
    "rel-trial":  [("conditions_studies", "date"), ("facilities_studies", "date"), ("interventions_studies", "date"), ("sponsors_studies", "date")],
}


def dump(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def file_digest(path, algorithm="sha256"):
    with path.open("rb") as src:
        if algorithm == "sha256":
            return hashlib.file_digest(src, "sha256").hexdigest()
        digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
        for chunk in iter(lambda: src.read(4 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def collect_hardware_info(cpu_threads):
    """Collect full server/workstation hardware and software telemetry for paper reporting."""
    from importlib.metadata import version as pkg_version
    info = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": sys.version.replace("\n", " "),
        "cpu_logical_cores": os.cpu_count(),
        "cpu_physical_cores": None,
        "cpu_model": None,
        "ram_total_gib": None,
        "gpu_available": False,
        "gpu_count": 0,
        "gpu_models": [],
        "cuda_version": None,
        "nvidia_driver": None,
        "cpu_threads_per_head": cpu_threads,
        "packages": {},
    }
    for pkg in ("numpy", "scipy", "pyarrow", "pandas", "duckdb", "scikit-learn", "catboost", "lightgbm", "torch"):
        try:
            info["packages"][pkg] = pkg_version(pkg)
        except Exception:
            info["packages"][pkg] = None

    try:
        import psutil
        info["cpu_physical_cores"] = psutil.cpu_count(logical=False)
        info["ram_total_gib"] = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except Exception:
        pass
    if os.name == "posix" and Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
        if info["ram_total_gib"] is None and Path("/proc/meminfo").is_file():
            for line in Path("/proc/meminfo").read_text(encoding="utf8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    info["ram_total_gib"] = round(kb / (1024 ** 2), 2)
                    break
    elif os.name == "nt":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True, timeout=5
            ).strip()
            if out:
                info["cpu_model"] = out.splitlines()[0].strip()
        except Exception:
            pass

    try:
        import torch
        if torch.cuda.is_available():
            info["gpu_available"] = True
            info["gpu_count"] = int(torch.cuda.device_count())
            info["cuda_version"] = str(torch.version.cuda)
            for idx in range(info["gpu_count"]):
                props = torch.cuda.get_device_properties(idx)
                info["gpu_models"].append({
                    "index": idx,
                    "name": props.name,
                    "vram_gib": round(props.total_memory / (1024 ** 3), 2),
                })
    except Exception:
        pass
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader"],
            text=True, timeout=5
        ).strip()
        if smi:
            first = smi.splitlines()[0].split(",")
            info["nvidia_driver"] = first[0].strip()
            if not info["gpu_models"]:
                info["gpu_models"] = [{"name": line.split(",")[1].strip(), "vram": line.split(",")[2].strip()} for line in smi.splitlines()]
                info["gpu_count"] = len(info["gpu_models"])
    except Exception:
        pass
    return info


def get_peak_rss_gib():
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(rss / (1024 ** 2 if sys.platform.startswith("linux") else 1024 ** 3), 3)
    except Exception:
        try:
            import psutil
            return round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3), 3)
        except Exception:
            return None


def get_peak_gpu_mib():
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    except Exception:
        pass
    return 0.0


def reset_gpu_peak():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def compute_causal_lookback_windows(task, data_root):
    """Use the pre-cutoff median event age L_50 to derive four lookbacks in days."""
    import duckdb
    import pandas as pd

    ds, name = task.split("/")
    spec = TASK_SPECS[task]
    delta = float(spec["horizon_days"])

    train_pq = data_root / ds / "tasks" / name / "train.parquet"
    ts = pd.read_parquet(train_pq, columns=[spec["clock"]])[spec["clock"]]
    cutoff_ts = pd.to_datetime(ts, utc=True).max()
    cutoff_iso = cutoff_ts.strftime("%Y-%m-%d %H:%M:%S")
    cutoff_epoch = cutoff_ts.timestamp()

    con = duckdb.connect(config=duckdb_budget())
    try:
        union_parts = []
        for tbl, col in DB_EVENT_CLOCKS[ds]:
            pq_path = data_root / ds / "db" / f"{tbl}.parquet"
            if not pq_path.is_file():
                continue
            p_sql = str(pq_path).replace("\\", "/")
            union_parts.append(
                f'SELECT ({cutoff_epoch:.17g} - EPOCH(CAST("{col}" AS TIMESTAMP))) / 86400.0 AS age_days '
                f"FROM read_parquet('{p_sql}') "
                f'WHERE "{col}" IS NOT NULL AND CAST("{col}" AS TIMESTAMP) < TIMESTAMP \'{cutoff_iso}\''
            )
        sql = f"SELECT QUANTILE_CONT(age_days, 0.50), QUANTILE_CONT(age_days, 0.95), COUNT(*) FROM ({' UNION ALL '.join(union_parts)})"
        p50, p95, n_events = con.execute(sql).fetchone()
    finally:
        con.close()

    if p50 is None or p50 <= 0.0:
        raise ValueError(f"Cannot estimate a positive pre-cutoff median event age for {task}")
    span_days = float(p50)
    anchor = min(delta, span_days / 2.0)
    step = (span_days / anchor) ** (1.0 / 3.0)
    windows = (anchor / 4.0, anchor, anchor * step, anchor * step ** 2)
    meta = {
        "database": ds,
        "horizon_days": delta,
        "train_cutoff": cutoff_ts.isoformat(),
        "pre_cutoff_events": int(n_events),
        "age_p50_days": round(float(p50), 2),
        "age_p95_days": round(float(p95), 2),
        "window_span_days": span_days,
        "window_anchor_days": anchor,
        "windows_days": list(windows),
    }
    return windows, meta


def download_one(root, key, receipt):
    import requests
    dest = root / key
    size, algorithm, expected = receipt["size"], receipt["algorithm"], receipt["digest"]
    if dest.is_file() and dest.stat().st_size == size and file_digest(dest, algorithm) == expected:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    from urllib.parse import quote
    url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/{quote(key)}"
    with NamedTemporaryFile(dir=dest.parent, suffix=".download", delete=False) as initial:
        tmp = Path(initial.name)
    try:
        for attempt in range(5):
            try:
                start = tmp.stat().st_size
                headers = {"Accept-Encoding": "identity"}
                if start:
                    headers["Range"] = f"bytes={start}-"
                with requests.get(url, params={"download": "true", "retry": attempt}, headers=headers, stream=True, timeout=(25, 180)) as response:
                    response.raise_for_status()
                    append = response.status_code == 206
                    if append and not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                        raise OSError(f"Unexpected HTTP range for {key}")
                    with tmp.open("ab" if append else "wb") as f:
                        for chunk in response.iter_content(4 << 20):
                            f.write(chunk)
                if tmp.stat().st_size != size:
                    raise OSError(f"Incomplete official download: {key}")
                if file_digest(tmp, algorithm) != expected:
                    tmp.write_bytes(b"")
                    raise OSError(f"Checksum mismatch for official file: {key}")
                tmp.replace(dest)
                return
            except (requests.RequestException, OSError):
                if attempt == 4:
                    raise
                if tmp.exists() and tmp.stat().st_size >= size:
                    tmp.write_bytes(b"")
                sleep(2 ** attempt)
    finally:
        tmp.unlink(missing_ok=True)


def prepare_dataset(task, root, use_local_dir, done):
    ds, name = task.split("/")
    for prefix in (f"{ds}/db/", f"{ds}/tasks/{name}/"):
        if prefix in done:
            continue
        count = 0
        for key, receipt in PUBLIC_FILES.items():
            if not key.startswith(prefix):
                continue
            count += 1
            if use_local_dir:
                p = root / key
                if not p.is_file():
                    raise FileNotFoundError(f"Missing official Parquet file: {p}")
            else:
                download_one(root, key, receipt)
        if not count:
            raise ValueError(f"No public data listed for {prefix}")
        done.add(prefix)


def apply_unified_overrides(task, windows, half_life_days):
    """Apply unified zero-per-task-tuning overrides to all three embedded Rel-CSP modules."""
    import server_port_structure as sps
    import server_port_numeric_time as spnt
    import server_port_categories as spc

    rec = sps.STRUCTURE_RECIPES[task]
    rec["spec"]["half_life_days"] = float(half_life_days)
    rec["spec"]["fit_rank"] = GLOBAL_STRUCTURE_MAX_DIM
    rec["spec"]["requested_keep_dims"] = GLOBAL_STRUCTURE_MAX_DIM
    rec["spec"]["keep_dims"] = GLOBAL_STRUCTURE_MAX_DIM
    rec["width"] = GLOBAL_STRUCTURE_MAX_DIM

    spc.CATEGORY_SCHEMAS[task]["half"] = float(half_life_days)

    old_cut, _, _ = spnt.FEATURE_CONFIG[task]
    spnt.FEATURE_CONFIG[task] = (old_cut, float(half_life_days), tuple(float(w) for w in windows))


# GPU primitives shared by the embedded graph, numeric/temporal, and category modules.
# DuckDB, host sparse assembly and the ARPACK controller still use the CPU.
# Soft budgets leave room for external allocations, native workspaces and the OS.
MEMORY_TARGET = 0.70
RESOURCE_STAGE = "startup"

# Tasks whose feature stage exceeded five minutes in the supplied baseline.
LARGE_TASKS = frozenset({
    "rel-amazon/item-churn", "rel-amazon/user-churn", "rel-hm/user-churn",
    "rel-stack/user-badge", "rel-stack/user-engagement", "rel-avito/user-clicks",
    "rel-avito/user-visits", "rel-event/user-ignore",
})
TUNE_ACTIVE = False

def duckdb_budget(original_threads=None, original_limit=None):
    import psutil
    vm = psutil.virtual_memory()
    reserve = vm.total * (1 - MEMORY_TARGET)
    # DuckDB shares RAM with SciPy, Arrow and Python. Leave half the headroom to them.
    room = max(0, vm.available - reserve)
    if room < 256 * 2**20:
        # Another process may already occupy the soft target. Keep this query small.
        room = min(256 * 2**20, vm.available // 4)
    threads = min(8, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
    return {"threads": threads, "memory_limit": f"{min(24576, max(1, int(room / (2 * 2**20))))}MiB"}

# Keep the host and CUDA budgets independent. Leave workspace for cuSPARSE.
GPU_PRIORITY = os.getenv("RELASSOC_GPU_PRIORITY", "1") != "0"
GPU_TARGET = float(os.getenv("RELASSOC_GPU_TARGET", "0.90"))
if not 0.5 <= GPU_TARGET <= 0.95:
    raise ValueError("RELASSOC_GPU_TARGET must be between 0.50 and 0.95")


def cache_room():
    import torch
    if not GPU_PRIORITY or GPU_DEVICE is None:
        return 0
    free, total = torch.cuda.mem_get_info(GPU_DEVICE)
    return max(0, free - max(2 << 30, int(total * (1 - GPU_TARGET))))


from contextlib import contextmanager

@contextmanager
def sample_resources(path):
    import threading
    import psutil
    import torch

    stop = threading.Event()
    proc = psutil.Process()
    gpu = GPU_DEVICE
    start = perf_counter()
    def record():
        try:
            with path.open("x", newline="", encoding="utf8") as f:
                writer = csv.writer(f)
                writer.writerow(["elapsed_s", "stage", "process_rss_gib", "host_available_gib",
                                 "device_used_gib", "device_total_gib", "device_compute_util_pct"])
                get_util = getattr(torch.cuda, "utilization", None)
                while True:
                    free, total = torch.cuda.mem_get_info(gpu)
                    util = None
                    if get_util is not None:
                        try:
                            util = get_util(gpu)
                        except (AttributeError, ImportError, RuntimeError, OSError, AssertionError):
                            get_util = None
                    writer.writerow([round(perf_counter()-start, 3), RESOURCE_STAGE,
                                     round(proc.memory_info().rss / 2**30, 3),
                                     round(psutil.virtual_memory().available / 2**30, 3),
                                     round((total-free) / 2**30, 3), round(total / 2**30, 3), util])
                    f.flush()
                    if stop.wait(1):
                        break
        except Exception as exc:
            print(f"Resource sampling stopped: {exc}", file=sys.stderr, flush=True)
    thread = threading.Thread(target=record, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()

GPU_CONFIG = {}
GPU_DEVICE = None


def cuda_tensor(values, dtype=None):
    import torch

    return torch.tensor(values, dtype=dtype, device=GPU_DEVICE)


def cuda_positive_log_lift(weight, total_mass, denominator, *, separate_logs=False):
    """Compute the positive log-ratio in fp64 on CUDA, using bounded edge batches."""
    import numpy as np
    import torch

    weight = np.asarray(weight)
    size = len(weight)
    out = np.empty(size, dtype=np.float64)
    count = np.asarray(total_mass)
    divisor = np.asarray(denominator)
    with torch.no_grad():
        for start in range(0, size, 1_000_000):
            end = min(start + 1_000_000, size)
            w = cuda_tensor(weight[start:end], torch.float64)
            n = cuda_tensor(count[start:end] if count.ndim else count, torch.float64)
            d = cuda_tensor(divisor[start:end] if divisor.ndim else divisor, torch.float64)
            value = torch.log(w) + torch.log(n) - torch.log(d) if separate_logs else torch.log(w * n / d)
            out[start:end] = value.clamp_min_(0).cpu().numpy()
    return out


class CudaCSR:
    """Use CUDA CSR products, keeping large matrices on host and uploading row blocks."""

    def __init__(self, matrix, dtype):
        import numpy as np
        import torch

        self.matrix = matrix.tocsr(copy=False)
        self.shape = matrix.shape
        self.dtype = np.dtype(dtype)
        self.torch_dtype = torch.float64 if self.dtype == np.float64 else torch.float32
        free, _ = torch.cuda.mem_get_info(GPU_DEVICE)
        room = cache_room()
        entry_bytes = self.dtype.itemsize + self.matrix.indices.dtype.itemsize
        size = entry_bytes * matrix.nnz + self.matrix.indptr.nbytes
        # Use GPU_TARGET headroom aggressively when GPU_PRIORITY is active, with safe OOM fallback.
        resident_limit = max(min(free // 3, 3 << 30), room // 2) if GPU_PRIORITY else min(free // 3, 3 << 30)
        self.resident = None
        if size <= resident_limit:
            try:
                self.resident = self._upload(self.matrix)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
        block_bytes = min(max(room // 4, 128 << 20), 1 << 30) if GPU_PRIORITY else min(free // 10, 128 << 20)
        self.edges_per_block = max(1, block_bytes // entry_bytes)

    def _upload(self, csr):
        import numpy as np
        import torch

        idx_dtype = np.int64 if (csr.indptr.dtype == np.int64 or csr.indices.dtype == np.int64) else np.int32
        return torch.sparse_csr_tensor(
            cuda_tensor(csr.indptr.astype(idx_dtype, copy=False)),
            cuda_tensor(csr.indices.astype(idx_dtype, copy=False)),
            cuda_tensor(csr.data, self.torch_dtype),
            size=csr.shape, device=GPU_DEVICE, check_invariants=False,
        )

    def _chunks(self):
        import numpy as np
        from scipy.sparse import csr_matrix

        first, n_rows = 0, self.shape[0]
        ptr = self.matrix.indptr
        while first < n_rows:
            start = int(ptr[first])
            bound = np.searchsorted(ptr, start + self.edges_per_block, side="right") - 1
            last = min(n_rows, first + 65_536, max(first + 1, int(bound)))
            finish = int(ptr[last])
            part = csr_matrix((self.matrix.data[start:finish], self.matrix.indices[start:finish],
                               ptr[first:last + 1] - start),
                              shape=(last - first, self.shape[1]), copy=False)
            yield first, last, part
            first = last

    def _apply_tensor(self, operand, transpose, destination):
        import torch

        if self.resident is not None:
            try:
                lhs = self.resident.transpose(0, 1) if transpose else self.resident
                destination[...] = torch.sparse.mm(lhs, operand).cpu().numpy()
                return
            except RuntimeError as exc:
                msg = str(exc).lower()
                if not isinstance(exc, torch.OutOfMemoryError) and "out of memory" not in msg and "insufficient resources" not in msg:
                    raise
                self.resident = None
                torch.cuda.empty_cache()
        if transpose:
            total = torch.zeros(destination.shape, device=GPU_DEVICE, dtype=self.torch_dtype)
            for first, last, block in self._chunks():
                local = self._upload(block)
                total.add_(torch.sparse.mm(local.transpose(0, 1), operand[first:last]))
            destination[...] = total.cpu().numpy()
        else:
            for first, last, block in self._chunks():
                local = self._upload(block)
                destination[first:last] = torch.sparse.mm(local, operand).cpu().numpy()

    def apply(self, rhs, *, transpose=False):
        import numpy as np
        import torch

        rhs = np.asarray(rhs, dtype=self.dtype)
        vector = rhs.ndim == 1
        rhs = rhs.reshape(-1, 1) if vector else rhs
        rows = self.shape[1] if transpose else self.shape[0]
        result = np.zeros((rows, rhs.shape[1]), dtype=self.dtype)
        if self.matrix.nnz:
            free, _ = torch.cuda.mem_get_info(GPU_DEVICE)
            lanes = max(1, min(32, free // max(1, 8 * max(self.shape) * self.dtype.itemsize)))
            with torch.no_grad():
                for first in range(0, rhs.shape[1], lanes):
                    last = min(first + lanes, rhs.shape[1])
                    x = cuda_tensor(np.ascontiguousarray(rhs[:, first:last]), self.torch_dtype)
                    self._apply_tensor(x, transpose, result[:, first:last])
        return result[:, 0] if vector else result

    def gram(self, rhs, *, left=False):
        """Apply P Pᵀ or Pᵀ P, avoiding a host round-trip when the CSR fits."""
        import numpy as np
        import torch

        rhs = np.asarray(rhs, dtype=self.dtype)
        if self.resident is None or rhs.ndim != 1:
            return self.apply(self.apply(rhs, transpose=left), transpose=not left)
        try:
            with torch.no_grad():
                x = cuda_tensor(rhs.reshape(-1, 1), self.torch_dtype)
                p, pt = self.resident, self.resident.transpose(0, 1)
                first, second = (pt, p) if left else (p, pt)
                return torch.sparse.mm(second, torch.sparse.mm(first, x)).cpu().numpy().ravel()
        except RuntimeError as exc:
            msg = str(exc).lower()
            if not isinstance(exc, torch.OutOfMemoryError) and "out of memory" not in msg and "insufficient resources" not in msg:
                raise
            self.resident = None
            torch.cuda.empty_cache()
            return self.apply(self.apply(rhs, transpose=left), transpose=not left)

    def operator(self):
        from scipy.sparse.linalg import LinearOperator

        return LinearOperator(
            self.shape, matvec=self.apply, matmat=self.apply,
            rmatvec=lambda rhs: self.apply(rhs, transpose=True),
            rmatmat=lambda rhs: self.apply(rhs, transpose=True), dtype=self.dtype,
        )


def cuda_spmm(matrix, rhs, *, transpose=False):
    import numpy as np

    dtype = np.result_type(matrix.dtype, np.asarray(rhs).dtype, np.float32)
    return CudaCSR(matrix, dtype).apply(rhs, transpose=transpose)


def cuda_dense_eigh(matrix):
    import torch

    with torch.no_grad():
        values, vectors = torch.linalg.eigh(cuda_tensor(matrix, torch.float64))
        return values.cpu().numpy(), vectors.cpu().numpy()


def cuda_dense_right_gram(blocks, width):
    """Keep the small Gram accumulator on the GPU while reading sparse row blocks."""
    import torch

    with torch.no_grad():
        gram = torch.zeros((width, width), dtype=torch.float64, device=GPU_DEVICE)
        for block in blocks:
            row_step = max(1, min(16_384, 2_000_000 // max(1, width)))
            for first in range(0, block.shape[0], row_step):
                last = min(block.shape[0], first + row_step)
                tile = cuda_tensor(block[first:last].toarray(), torch.float64)
                gram.addmm_(tile.T, tile)
        return gram.cpu().numpy()


SVD_LOG_DIR = None


def recover_svd(matrix, p, u0, s0, v0, seed, tolerance, initial):
    """Recover via the smaller symmetric problem, checking both equations on CPU."""
    import numpy as np
    from scipy import sparse
    from scipy.sparse.linalg import eigsh, LinearOperator
    from threadpoolctl import threadpool_limits, threadpool_info
    m,n = matrix.shape
    k = len(s0)
    wide = m <= n
    dim = min(m,n)
    folder = None
    if SVD_LOG_DIR is not None:
        try:
            folder = SVD_LOG_DIR / f"svd_{RESOURCE_STAGE}_{time_ns()}"
            folder.mkdir(parents=True)
            print("SVD diagnostics",folder,flush=True)
            (folder/"initial.json").write_text(json.dumps(dict(shape=[m,n],nnz=int(matrix.nnz),
                seed=seed,tolerance=tolerance,spectrum=s0.tolist(),initial=initial,pools=threadpool_info()),indent=2))
            sparse.save_npz(folder/"train.npz",matrix,compressed=False)
        except OSError as ex:
            print("SVD diagnostic write failed",ex,flush=True)
            folder=None
    A=matrix.astype(np.float64,copy=False)
    def gram(x):
        result=np.zeros((k,k),dtype=np.float64)
        for start in range(0,len(x),32768):
            part=np.ascontiguousarray(x[start:start+32768])
            result+=part.T@part
        return result
    def check(label,u,s,v):
        den=max(s[0],np.finfo(float).tiny)
        left=np.array([np.linalg.norm(A@v[:,i]-s[i]*u[:,i])/den for i in range(k)])
        right=np.array([np.linalg.norm(A.T@u[:,i]-s[i]*v[:,i])/den for i in range(k)])
        gu,gv=gram(u),gram(v)
        ou=np.linalg.norm(gu-np.eye(k),2)
        ov=np.linalg.norm(gv-np.eye(k),2)
        worst=float(np.max([left.max(),right.max(),ou,ov]))
        print("SVD_CPU_CHECK",label,"left",left.max(),"right",right.max(),"orth",ou,ov,flush=True)
        if folder:
            try:
                np.savez(folder/(label+".npz"),left=left,right=right,gram_u=gu,gram_v=gv,s=s)
            except OSError as ex:print("SVD diagnostics",ex,flush=True)
        return worst,left,right,ou,ov
    with threadpool_limits(limits=1,user_api="blas"):
        check("original",u0,s0,v0)
        for backend in ("gpu_vector","cpu_vector"):
            def product(x,transpose):
                if backend=="gpu_vector":
                    return p.apply(x,transpose=transpose)
                return (A.T if transpose else A)@x
            def normal(x):
                return product(product(x,wide),not wide)
            try:
                print("SVD_RETRY",backend,dim,k,flush=True)
                op=LinearOperator((dim,dim),matvec=normal,dtype=np.float64)
                eig,q=eigsh(op,k=k,which="LM",tol=tolerance**2,
                            v0=np.random.default_rng(seed).standard_normal(dim))
                eig=eig[::-1].copy()
                if not np.isfinite(eig).all() or eig[-1]<=0:
                    print("Invalid eigenvalues",eig,flush=True)
                    continue
                s=np.sqrt(eig)
                q=np.asfortranarray(q[:,::-1])
                z=np.empty((max(m,n),k),dtype=np.float64,order="F")
                for i in range(k):
                    z[:,i]=product(q[:,i],wide)/s[i]
                u,v=(q,z) if wide else (z,q)
                worst,left,right,ou,ov=check(backend,u,s,v)
                if np.isfinite(worst) and worst<=1e-7:
                    return u,s,v,left,right,ou,ov,worst,backend
                del u,v,q,z
            except (RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
                print("SVD_RETRY_ERROR",backend,repr(exc),flush=True)
    raise ArithmeticError(f"ARPACK retries failed CPU verification for {matrix.shape}, diagnostics={folder}")


def _tsqr_inplace(matrix, block_rows=65_536):
    """In-place blocked thin QR. Never pass a multi-million-row matrix to one LAPACK QR call."""
    import numpy as np

    n_rows, k = matrix.shape
    step = max(int(block_rows), k)
    if n_rows <= step + k:
        q, r = np.linalg.qr(matrix, mode="reduced")
        matrix[...] = q
        return matrix, r, 1
    spans = []
    first = 0
    while first < n_rows:
        last = min(first + step, n_rows)
        if n_rows - last < k:
            last = n_rows
        spans.append((first, last))
        first = last
    r_blocks = []
    for first, last in spans:
        q_b, r_b = np.linalg.qr(matrix[first:last], mode="reduced")
        matrix[first:last] = q_b
        r_blocks.append(r_b)
    r_stack = np.vstack(r_blocks)
    q_top, r_final, _ = _tsqr_inplace(r_stack, block_rows=step)
    for idx, (first, last) in enumerate(spans):
        matrix[first:last] = matrix[first:last] @ q_top[idx * k:(idx + 1) * k]
    return matrix, r_final, len(spans)


def _matmul_right_inplace(matrix, right, block_rows=65_536):
    for first in range(0, matrix.shape[0], block_rows):
        last = min(first + block_rows, matrix.shape[0])
        matrix[first:last] = matrix[first:last] @ right
    return matrix


def _orth_error(matrix, block_rows=65_536):
    import numpy as np

    k = matrix.shape[1]
    gram = np.zeros((k, k), dtype=np.float64)
    for first in range(0, matrix.shape[0], block_rows):
        chunk = matrix[first:min(first + block_rows, matrix.shape[0])]
        gram += chunk.T @ chunk
    return float(np.linalg.norm(gram - np.eye(k), ord=2))


def _tsqr_basis(vectors):
    """Two-level thin QR (kept for compatibility). Never pass a multi-million-row basis to one QR call."""
    import numpy as np

    out = np.ascontiguousarray(vectors, dtype=np.float64).copy()
    out, _, n_blocks = _tsqr_inplace(out)
    err = _orth_error(out)
    print("JOINT_TSQR", vectors.shape, "blocks", n_blocks, "orthogonality", err, flush=True)
    if not np.isfinite(err) or err > 1e-7:
        raise ArithmeticError(f"TSQR orthogonality error {err}")
    return out


def _arpack_tsqr(p, k, tolerance, v0):
    """ARPACK eigsh on the smaller Gram operator + two-sided blocked TSQR + tiny k x k SVD."""
    import numpy as np
    from scipy.sparse.linalg import eigsh, LinearOperator

    m, n = p.shape
    wide = m <= n
    d = min(m, n)
    gram = LinearOperator(
        (d, d),
        matvec=lambda rhs: p.gram(np.asarray(rhs, dtype=np.float64).ravel(), left=wide),
        matmat=lambda rhs: p.gram(rhs, left=wide),
        dtype=np.float64,
    )
    _, vectors = eigsh(gram, k=k, which="LM", tol=tolerance ** 2, v0=v0)
    if wide:
        u_q, _, u_blocks = _tsqr_inplace(np.ascontiguousarray(vectors, dtype=np.float64))
        del vectors
        u_err = _orth_error(u_q)
        print("JOINT_TSQR", u_q.shape, "blocks", u_blocks, "orthogonality", u_err, flush=True)
        if not np.isfinite(u_err) or u_err > 1e-7:
            raise ArithmeticError(f"TSQR U orthogonality error {u_err}")
        v_q = p.apply(u_q, transpose=True)
        v_q, r_v, v_blocks = _tsqr_inplace(v_q)
        v_err = _orth_error(v_q)
        print("JOINT_TSQR", v_q.shape, "blocks", v_blocks, "orthogonality", v_err, flush=True)
        if not np.isfinite(v_err) or v_err > 1e-7:
            raise ArithmeticError(f"TSQR V orthogonality error {v_err}")
        uh_s, s, vh_s = np.linalg.svd(r_v.T, full_matrices=False)
        u = _matmul_right_inplace(u_q, uh_s)
        v = _matmul_right_inplace(v_q, vh_s.T)
    else:
        v_q, _, v_blocks = _tsqr_inplace(np.ascontiguousarray(vectors, dtype=np.float64))
        del vectors
        v_err = _orth_error(v_q)
        print("JOINT_TSQR", v_q.shape, "blocks", v_blocks, "orthogonality", v_err, flush=True)
        if not np.isfinite(v_err) or v_err > 1e-7:
            raise ArithmeticError(f"TSQR V orthogonality error {v_err}")
        u_q = p.apply(v_q, transpose=False)
        u_q, r_u, u_blocks = _tsqr_inplace(u_q)
        u_err = _orth_error(u_q)
        print("JOINT_TSQR", u_q.shape, "blocks", u_blocks, "orthogonality", u_err, flush=True)
        if not np.isfinite(u_err) or u_err > 1e-7:
            raise ArithmeticError(f"TSQR U orthogonality error {u_err}")
        uh_s, s, vh_s = np.linalg.svd(r_u, full_matrices=False)
        u = _matmul_right_inplace(u_q, uh_s)
        v = _matmul_right_inplace(v_q, vh_s.T)
    return u, s, v


def cuda_exact_top_svd(matrix, rank, seed=42, tolerance=1e-10, *, joint_tsqr=True):
    """Retain ARPACK and the residual checks; use eigsh + two-sided blocked TSQR on CUDA."""
    import numpy as np
    import torch

    torch.cuda.empty_cache()
    p = CudaCSR(matrix, np.float64)
    try:
        small = min(p.shape)
        if rank < 1 or rank >= small:
            raise ValueError(f"Invalid sparse SVD rank {rank} for {p.shape}")
        v0 = np.random.default_rng(seed).standard_normal(small)
        u, s, v = _arpack_tsqr(p, rank, tolerance, v0)
        denominator = max(float(s[0]), np.finfo(np.float64).tiny)
        left = np.array([np.linalg.norm(p.apply(v[:, i]) - u[:, i] * s[i]) / denominator for i in range(rank)])
        right = np.array([np.linalg.norm(p.apply(u[:, i], transpose=True) - v[:, i] * s[i]) / denominator
                          for i in range(rank)])
        orth_u = _orth_error(u)
        orth_v = _orth_error(v)
        residual = float(np.max([left.max(), right.max(), orth_u, orth_v]))
        solver = "scipy ARPACK eigsh + blocked TSQR with PyTorch CUDA FP64 sparse products"
        if joint_tsqr:
            print("JOINT_TSQR_VERIFY", rank, "left", left.max(), "right", right.max(),
                  "orth_u", orth_u, "orth_v", orth_v, flush=True)
        if not np.isfinite(residual) or residual > 1e-7:
            initial = dict(maximum=residual, left=left.tolist(), right=right.tolist(),
                           orth_u=float(orth_u), orth_v=float(orth_v), resident=p.resident is not None)
            print("SVD_INITIAL_FAILURE", initial, flush=True)
            u, s, v, left, right, orth_u, orth_v, residual, backend = recover_svd(
                matrix, p, u, s, v, seed, tolerance, initial)
            solver = "ARPACK eigsh FP64 " + backend + " with independent CPU verification"
        maxabs = np.full(rank, -1.0, dtype=np.float64)
        signs = np.ones(rank, dtype=np.float64)
        for first in range(0, v.shape[0], 65_536):
            chunk = v[first:min(first + 65_536, v.shape[0])]
            idx = np.argmax(np.abs(chunk), axis=0)
            vals = chunk[idx, np.arange(rank)]
            mags = np.abs(vals)
            take = mags > maxabs
            maxabs[take] = mags[take]
            signs[take] = np.where(vals[take] < 0, -1.0, 1.0)
        for first in range(0, v.shape[0], 65_536):
            v[first:min(first + 65_536, v.shape[0])] *= signs
        resident = p.resident is not None
        return v.astype(np.float32), s.astype(np.float32), {
            "solver": solver, "solver_tolerance": tolerance,
            "seed": seed, "relative_residual_max": residual, "left_residuals": left.tolist(),
            "right_residuals": right.tolist(), "orthogonality_u": float(orth_u),
            "orthogonality_v": float(orth_v), "matrix_shape": list(matrix.shape), "matrix_nnz": int(matrix.nnz),
            "cuda_csr_resident": resident,
        }
    finally:
        p.resident = None
        torch.cuda.empty_cache()


GPU_MATH = {
    "cache_room": cache_room,
    "duckdb_budget": duckdb_budget, "MEMORY_TARGET_VALUE": lambda: MEMORY_TARGET if TUNE_ACTIVE else None,
    "CudaCSR": CudaCSR, "cuda_spmm": cuda_spmm, "cuda_positive_log_lift": cuda_positive_log_lift,
    "cuda_dense_eigh": cuda_dense_eigh, "cuda_dense_right_gram": cuda_dense_right_gram,
    "cuda_exact_top_svd": cuda_exact_top_svd,
}


def catboost_gpu_options():
    return {"task_type": "GPU", "devices": str(GPU_CONFIG["torch_gpu_index"]), "metric_period": 1}


def lightgbm_gpu_options():
    return GPU_CONFIG["lightgbm_options"]


def configure_j30_gpu(args, parser):
    global GPU_CONFIG, GPU_DEVICE

    import numpy as np
    import torch

    if args.lightgbm_package_dir is not None:
        package_dir = args.lightgbm_package_dir.resolve()
        if not (package_dir / "lightgbm" / "__init__.py").is_file():
            parser.error(f"No LightGBM package in {package_dir}")
        sys.path.insert(0, str(package_dir))

    import catboost
    import lightgbm

    if not torch.cuda.is_available() or not 0 <= args.gpu_index < torch.cuda.device_count():
        parser.error("A CUDA-enabled PyTorch environment and a visible --gpu-index are required.")
    torch.cuda.set_device(args.gpu_index)
    GPU_DEVICE = torch.device(f"cuda:{args.gpu_index}")
    requested = args.lightgbm_device or ("gpu" if platform.system() == "Windows" else "cuda")
    candidates = (("gpu", "cuda") if platform.system() == "Windows" else ("cuda", "gpu")) if requested == "auto" else (requested,)
    rng = np.random.default_rng(42)
    probe_features = rng.normal(size=(1024, 8)).astype(np.float32)
    probe_labels = (probe_features[:, 0] > 0).astype(np.int32)
    backend = None
    params = {}
    last_exc = None
    for cand in candidates:
        cand_params = {"device_type": cand}
        if cand == "gpu":
            cand_params.update(gpu_platform_id=args.opencl_platform_id, gpu_device_id=args.opencl_device_id,
                               gpu_use_dp=True)
        elif cand == "cuda":
            cand_params.update(gpu_device_id=args.gpu_index)
        if cand == "cpu":
            backend, params = cand, cand_params
            break
        try:
            lightgbm.LGBMClassifier(n_estimators=1, n_jobs=2, verbosity=-1, **cand_params).fit(probe_features, probe_labels)
            backend, params = cand, cand_params
            break
        except lightgbm.basic.LightGBMError as exc:
            last_exc = exc
    if backend is None:
        parser.error(
            f"LightGBM {lightgbm.__version__} cannot initialize GPU backend ({requested}): {last_exc}\n"
            "On Linux build/install LightGBM with USE_CUDA=ON (or OpenCL USE_GPU=ON), or pass "
            "--lightgbm-package-dir pointing to a GPU-enabled LightGBM package. "
            "CPU fallback is disabled by default; pass --lightgbm-device cpu only if you explicitly intend CPU."
        )
    GPU_CONFIG = {
        "torch_gpu_index": args.gpu_index,
        "cuda_device_name": torch.cuda.get_device_name(args.gpu_index),
        "catboost": {"device": "GPU", "version": catboost.__version__, "auc_eval_device": "CPU"},
        "lightgbm": {"version": lightgbm.__version__, "package": lightgbm.__file__, "device": backend},
        "lightgbm_options": params,
        "svd_sparse_products": "CUDA FP64",
        "svd_iteration_controller": "CPU ARPACK",
        "assoc_log_ratio": "CUDA FP64",
    }
    print(f"CUDA GPU: {GPU_CONFIG['cuda_device_name']} | CatBoost: GPU "
          f"| LightGBM {lightgbm.__version__}: {backend} | SVD sparse products: CUDA", flush=True)


def select_structure_width(task, data_root, raw_struct_paths, aux_paths_by_split, effective_rank, cpu_threads):
    """Select a structural prefix by validation ensemble AUROC with seed 42."""
    import numpy as np
    import pandas as pd
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier, early_stopping, log_evaluation
    from server_port_structure import classifier_structure

    spec = TASK_SPECS[task]
    ds, name = task.split("/")
    yt = pd.read_parquet(data_root / ds / "tasks" / name / "train.parquet", columns=[spec["target"]])[spec["target"]].to_numpy(np.int64)
    yv = pd.read_parquet(data_root / ds / "tasks" / name / "val.parquet", columns=[spec["target"]])[spec["target"]].to_numpy(np.int64)
    weights = (len(yt) / (2.0 * np.bincount(yt, minlength=2)))[yt]

    raw_tr = np.load(raw_struct_paths["train"], mmap_mode="r", allow_pickle=False)
    raw_va = np.load(raw_struct_paths["val"], mmap_mode="r", allow_pickle=False)
    aux_tr = np.concatenate([np.load(p, mmap_mode="r", allow_pickle=False) for p in aux_paths_by_split["train"]], axis=1)
    aux_va = np.concatenate([np.load(p, mmap_mode="r", allow_pickle=False) for p in aux_paths_by_split["val"]], axis=1)

    candidates = sorted({w for w in SMALL_RANK_CANDIDATES if w < effective_rank} | {effective_rank})
    best_w, best_auc = effective_rank, -1.0
    sweep_log = {}
    for w in candidates:
        s_tr = classifier_structure(np.asarray(raw_tr), effective_rank, w)
        s_va = classifier_structure(np.asarray(raw_va), effective_rank, w)
        x_tr = np.concatenate([s_tr, aux_tr], axis=1)
        x_va = np.concatenate([s_va, aux_va], axis=1)

        cb = CatBoostClassifier(**UNIFIED_HEADS["CatBoost"], random_seed=42, **catboost_gpu_options(), thread_count=cpu_threads,
                                loss_function="Logloss", eval_metric="AUC", verbose=False, allow_writing_files=False)
        cb.fit(x_tr, yt, sample_weight=weights, eval_set=(x_va, yv), early_stopping_rounds=40, use_best_model=True, verbose=False)
        p_cb = cb.predict_proba(x_va)[:, 1]

        lg = LGBMClassifier(**UNIFIED_HEADS["LightGBM"], **lightgbm_gpu_options(), random_state=42, n_jobs=cpu_threads, verbosity=-1, objective="binary", metric="auc")
        lg.fit(x_tr, yt, sample_weight=weights, eval_set=[(x_va, yv)], eval_metric="auc",
               callbacks=[early_stopping(40, first_metric_only=True, verbose=False), log_evaluation(0)])
        p_lg = lg.predict_proba(x_va)[:, 1]

        joint = 0.5 * (rankdata(p_cb, method="average") / len(yv) + rankdata(p_lg, method="average") / len(yv))
        auc = float(roc_auc_score(yv, joint))
        sweep_log[str(w)] = round(auc, 6)
        if auc > best_auc:
            best_auc, best_w = auc, w
        del cb, lg, x_tr, x_va, s_tr, s_va

    print(f"  [Validation width selection] {task}: r_S={effective_rank} -> val sweep {sweep_log} -> selected d_S={best_w}", flush=True)
    return int(best_w), sweep_log


# The structural, categorical, numeric and temporal blocks above use the original
# Unified recipe. J30 is fitted separately and appended after the S width is chosen.
J30_WIDTH = 30
J30_STREAM_ROWS = 500_000
J30_BATCH_ROWS = 16_384


def j30_source_fields(task, data_root, numeric_metadata):
    """Return the eligible attributes and causal event channels of the joint block."""
    from types import SimpleNamespace
    import server_port_numeric_time as numeric

    dataset, name = task.split("/")
    reference = SimpleNamespace(**{key: getattr(numeric, key) for key in (
        "existing_sources", "field_specs", "Source",
    )})
    graph = SimpleNamespace(SCHEMAS=numeric.SCHEMAS, TASKS=numeric.TASKS,
                            CONFIG={"forbidden_graph_fields": numeric.FORBIDDEN_GRAPH_FIELDS})
    root, files, routes, _ = numeric.attribute_sources(reference, graph, dataset, name, data_root)
    fields = numeric.attribute_fields(reference, graph, dataset, files, routes)
    # C and J use exactly the same categorical expressions and route objects.
    import server_port_categories as cat
    _, _, c_routes, c_fields, _ = cat.category_metadata(task, data_root)
    event_tables, channels, _, _ = numeric.source_spec(task)
    bins = numeric_metadata["numeric"]["bin_boundaries"]
    tables = set(files) | set(event_tables) | {root[0]}

    def observations():
        for (table, field), expr in c_fields.items():
            yield f"{table}.{field}", (expr, c_routes[table])
        for (table, field), expr in fields["numeric"].items():
            key = f"{table}.{field}"
            if key in bins:
                yield key, (numeric.bucket_sql(expr, bins[key]), routes[table])
        for channel, sql in channels.items():
            yield f"event:{channel}", sql

    return root, tables, observations()


def j30_attribute_observations(routes, expr, root_clock):
    parts = []
    for route in routes:
        clocks = [f"CAST({value} AS TIMESTAMP_NS)" for value in route.cutoffs]
        if root_clock:
            clocks.append("r.root_time")
        available = f"greatest({','.join(clocks)})" if clocks else "TIMESTAMP_NS '-infinity'"
        valid = " AND ".join(f"{value} IS NOT NULL" for value in clocks) or "TRUE"
        observed = f"CAST({route.decay_at} AS TIMESTAMP_NS)" if route.decay_at else "NULL::TIMESTAMP_NS"
        weight = 0.25 if route.depth == 2 else 1.0
        parts.append(f"""SELECT r.entity, CAST({expr} AS VARCHAR) AS value,
                 {available} AS available_at, {observed} AS event_time, {weight}::DOUBLE AS weight
            FROM {route.relation} JOIN roots r ON {route.entity} = r.entity WHERE {valid}""")
    return " UNION ALL ".join(parts)


def j30_band_sql(horizon_days, cutoff):
    seconds = int(round(horizon_days * 86_400))
    return f"""CASE WHEN o.event_time IS NULL THEN 3
         WHEN o.event_time > {cutoff} - INTERVAL '{seconds} seconds' THEN 0
         WHEN o.event_time > {cutoff} - INTERVAL '{2 * seconds} seconds' THEN 1
         ELSE 2 END"""


def j30_field_in_memory(db, sql, horizon_days, train_day, row_mass, global_mass):
    band = j30_band_sql(horizon_days, "d.cutoff")
    db.execute(f"""CREATE OR REPLACE TEMP TABLE normalized AS
        WITH obs AS ({sql}), grouped AS (
            SELECT d.day, o.entity, o.value, {band} AS band, sum(o.weight) AS frequency
            FROM obs o JOIN dates d ON o.available_at < d.cutoff
            WHERE o.value IS NOT NULL AND (o.event_time IS NULL OR o.event_time < d.cutoff)
            GROUP BY d.day, o.entity, o.value, band
        ) SELECT day, entity, value, band,
                 frequency / sum(frequency) OVER (PARTITION BY day, entity, band) AS weight
          FROM grouped""")
    db.execute("""CREATE OR REPLACE TEMP TABLE margins AS
        SELECT day, band, value, sum(weight) AS mass FROM normalized GROUP BY day, band, value""")
    by_day = db.execute("SELECT day, sum(mass) AS mass FROM margins GROUP BY day").fetchnumpy()
    global_mass[by_day["day"]] += by_day["mass"]
    context = db.execute("""SELECT q.row_id, sum(n.weight) AS mass
        FROM normalized n JOIN queries q USING(day, entity) GROUP BY q.row_id""").fetchnumpy()
    row_mass[context["row_id"]] += context["mass"]
    db.execute("""CREATE OR REPLACE TEMP TABLE dictionary AS
        SELECT band, value, (row_number() OVER (ORDER BY band,value)-1)::INTEGER AS token
        FROM (SELECT DISTINCT band, value FROM margins WHERE day <= ?)""", [train_day])
    width = db.execute("SELECT count(*) FROM dictionary").fetchone()[0]
    edges = db.execute("""SELECT q.row_id::INTEGER AS row_id, k.token, n.weight, m.mass
        FROM normalized n JOIN queries q USING(day, entity)
        JOIN dictionary k USING(band,value) JOIN margins m USING(day,band,value)""").fetchnumpy()
    db.execute("DROP TABLE IF EXISTS normalized")
    db.execute("DROP TABLE IF EXISTS margins")
    db.execute("DROP TABLE IF EXISTS dictionary")
    return width, edges


def j30_field_spooled(db, sql, horizon_days, train_day, dates, row_mass, global_mass, dest):
    """Keep one query-date/field edge array in memory at a time."""
    import numpy as np

    last = dates[-1].isoformat()
    db.execute(f"""CREATE OR REPLACE TEMP TABLE visible_observations AS
        SELECT * FROM ({sql}) o WHERE value IS NOT NULL AND available_at < ?::TIMESTAMP_NS
        AND (event_time IS NULL OR event_time < ?::TIMESTAMP_NS)""", [last, last])
    db.execute("""CREATE OR REPLACE TEMP TABLE value_ids AS
        SELECT value, (row_number() OVER (ORDER BY value)-1)::INTEGER AS value_id
        FROM (SELECT DISTINCT value FROM visible_observations)""")
    width = db.execute("SELECT count(*) FROM value_ids").fetchone()[0]
    db.execute("""CREATE OR REPLACE TEMP TABLE observations AS
        SELECT entity, value_id, available_at, event_time, weight
        FROM visible_observations JOIN value_ids USING(value)""")
    db.execute("DROP TABLE visible_observations")
    db.execute("DROP TABLE value_ids")
    band = j30_band_sql(horizon_days, "p.cutoff")
    known = np.zeros(4 * width, dtype=bool)
    paths = []
    for day, cutoff in enumerate(dates):
        db.execute(f"""CREATE OR REPLACE TEMP TABLE normalized AS
            WITH p AS (SELECT ?::TIMESTAMP_NS AS cutoff), grouped AS (
                SELECT o.entity, o.value_id, {band} AS band, sum(o.weight) AS frequency
                FROM observations o, p WHERE o.available_at < p.cutoff
                AND (o.event_time IS NULL OR o.event_time < p.cutoff)
                GROUP BY o.entity, o.value_id, band
            ) SELECT entity, (band * {width} + value_id)::INTEGER AS token,
                     frequency / sum(frequency) OVER (PARTITION BY entity, band) AS weight
              FROM grouped""", [cutoff.isoformat()])
        db.execute("""CREATE OR REPLACE TEMP TABLE margins AS
            SELECT token, sum(weight) AS mass FROM normalized GROUP BY token""")
        margins = db.execute("SELECT token, mass FROM margins").fetchnumpy()
        global_mass[day] += margins["mass"].sum()
        if day <= train_day:
            known[margins["token"]] = True
        context = db.execute("""SELECT q.row_id, sum(n.weight) AS mass FROM normalized n
            JOIN queries q USING(entity) WHERE q.day = ? GROUP BY q.row_id""", [day]).fetchnumpy()
        row_mass[context["row_id"]] += context["mass"]
        edges = db.execute("""SELECT q.row_id::INTEGER AS row_id, n.token, n.weight, m.mass
            FROM normalized n JOIN queries q USING(entity) JOIN margins m USING(token)
            WHERE q.day = ?""", [day]).fetchnumpy()
        if len(edges["row_id"]):
            path = dest / f"edges_{day}.npz"
            np.savez(path, **edges)
            paths.append(path)
    token_map = np.cumsum(known, dtype=np.int32) - 1
    token_map[~known] = -1
    return int(known.sum()), paths, token_map


def j30_assoc(queries, tokens, weight, mass, row_mass, global_mass, row_day):
    import numpy as np

    values = cuda_positive_log_lift(weight, global_mass[row_day[queries]], row_mass[queries] * mass)
    keep = values > 0
    return queries[keep], tokens[keep], values[keep].astype(np.float32)


def j30_build_matrix(task, root, meta, frames, dest, *, force_spool=False):
    """Build sparse rows in Parquet order, with dictionaries learned on training snapshots."""
    import duckdb
    import numpy as np
    import pandas as pd
    from scipy import sparse
    from server_port_numeric_time import sql_name

    horizon = TASK_SPECS[task]["horizon_days"]
    queries = pd.concat(frames, ignore_index=True)
    dates = pd.DatetimeIndex(queries.cutoff.unique()).sort_values()
    queries["day"] = dates.get_indexer(queries.cutoff).astype(np.int32)
    queries["row_id"] = np.arange(len(queries), dtype=np.int32)
    row_day = queries["day"].to_numpy()
    n_train = len(frames[0])
    train_day = int(dates.get_loc(frames[0]["cutoff"].max()))
    if queries.duplicated(["day", "entity"]).any() or queries["day"].iloc[n_train:].min() <= train_day:
        raise ValueError(f"{task}: duplicate query or evaluation date not after training dates")

    row_mass = np.zeros(len(queries), dtype=np.float64)
    global_mass = np.zeros(len(dates), dtype=np.float64)
    (table, key, clock), tables, fields = j30_source_fields(task, root, meta)
    data = root / task.split("/", 1)[0] / "db"
    spool = force_spool or len(queries) > J30_STREAM_ROWS
    work_db = dest / "joint.duckdb"
    db = duckdb.connect(str(work_db) if spool else ":memory:", config={
        **duckdb_budget(4 if spool else 3, "3600MB" if spool else "2200MB"),
        "temp_directory": str(dest / "duckdb_temp"), "preserve_insertion_order": False,
    })
    records, parts = [], []
    offset = 0
    try:
        for name in sorted(tables):
            db.read_parquet(str(data / f"{name}.parquet")).create_view(name)
        root_time = sql_name(clock) if clock else "NULL::TIMESTAMP_NS"
        db.execute(f"""CREATE TEMP TABLE roots AS SELECT {sql_name(key)} AS entity,
                   CAST({root_time} AS TIMESTAMP_NS) AS root_time FROM {sql_name(table)}""")
        db.register("dates", pd.DataFrame({"day": np.arange(len(dates), dtype=np.int32), "cutoff": dates}))
        db.register("queries", queries[["row_id", "entity", "day"]])
        for field, source in fields:
            timer = perf_counter()
            if isinstance(source, str):
                visible = "greatest(e.available_at, r.root_time)" if clock else "e.available_at"
                valid = "AND r.root_time IS NOT NULL" if clock else ""
                sql = f"""SELECT e.entity, 'event' AS value, CAST({visible} AS TIMESTAMP_NS) AS available_at,
                    CAST(e.available_at AS TIMESTAMP_NS) AS event_time, 1.0::DOUBLE AS weight
                    FROM ({source}) e JOIN roots r USING(entity) WHERE e.available_at IS NOT NULL {valid}"""
            else:
                expression, routes = source
                sql = j30_attribute_observations(routes, expression, clock)
            if spool:
                field_dir = dest / f"field_{len(records):03d}"
                field_dir.mkdir()
                width, edge_paths, tokens = j30_field_spooled(
                    db, sql, horizon, train_day, dates, row_mass, global_mass, field_dir,
                )
                if width:
                    np.save(field_dir / "tokens.npy", tokens, allow_pickle=False)
                    parts.append((field_dir, edge_paths, width))
                else:
                    for path in edge_paths:
                        path.unlink()
            else:
                width, edges = j30_field_in_memory(db, sql, horizon, train_day, row_mass, global_mass)
                parts.append((edges, offset))
            records.append({"field": field, "vocabulary": width})
            print(f"[{task}] J30 {field}: {width} columns, {perf_counter()-timer:.2f}s", flush=True)
            offset += width
    finally:
        db.close()
        work_db.unlink(missing_ok=True)
    if np.any(global_mass[row_day] < row_mass - 1e-7):
        raise ArithmeticError(f"{task}: a J30 query exceeds its snapshot's total mass")

    if spool:
        matrix = j30_join_spooled(parts, row_mass, global_mass, row_day, offset, dest)
    else:
        indices, tokens, values = [], [], []
        for edge, start in parts:
            u, c, v = j30_assoc(edge["row_id"], edge["token"] + start, edge["weight"], edge["mass"],
                                row_mass, global_mass, row_day)
            indices.append(u)
            tokens.append(c)
            values.append(v)
        matrix = (sparse.csr_matrix((np.concatenate(values), (np.concatenate(indices), np.concatenate(tokens))),
                                    shape=(len(queries), offset)) if parts else
                  sparse.csr_matrix((len(queries), offset), dtype=np.float32))
    return matrix, {"matrix_shape": list(matrix.shape), "matrix_nnz": int(matrix.nnz),
                    "spooled": spool, "horizon_days": horizon,
                    "boundaries_days": [horizon, 2 * horizon], "fields": records}


def j30_csr_rows(matrix, first, last):
    """Create a contiguous CSR row view without copying its data or column indices."""
    from scipy import sparse

    start, end = int(matrix.indptr[first]), int(matrix.indptr[last])
    return sparse.csr_matrix((matrix.data[start:end], matrix.indices[start:end],
                              matrix.indptr[first:last + 1] - start),
                             shape=(last - first, matrix.shape[1]), copy=False)


def j30_join_spooled(parts, row_mass, global_mass, row_day, width, dest):
    import numpy as np
    from scipy import sparse

    n_rows = len(row_day)
    matrices = []
    for field_dir, edges, field_width in parts:
        lookup = np.load(field_dir / "tokens.npy", mmap_mode="r", allow_pickle=False)
        indices, columns, values = [], [], []
        for path in edges:
            with np.load(path, allow_pickle=False) as data:
                mapped = lookup[data["token"]]
                keep = mapped >= 0
                u, c, v = j30_assoc(data["row_id"][keep], mapped[keep], data["weight"][keep],
                                    data["mass"][keep], row_mass, global_mass, row_day)
            path.unlink()
            if len(v):
                indices.append(u)
                columns.append(c)
                values.append(v)
        del lookup
        (field_dir / "tokens.npy").unlink()
        matrix = (sparse.csr_matrix((np.concatenate(values), (np.concatenate(indices), np.concatenate(columns))),
                                    shape=(n_rows, field_width)) if indices else
                  sparse.csr_matrix((n_rows, field_width), dtype=np.float32))
        del indices, columns, values
        for name in ("data", "indices", "indptr"):
            np.save(field_dir / f"{name}.npy", getattr(matrix, name), allow_pickle=False)
        del matrix
        data, indices, pointers = (np.load(field_dir / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                                    for name in ("data", "indices", "indptr"))
        matrices.append(sparse.csr_matrix((data, indices, pointers), shape=(n_rows, field_width), copy=False))

    if not matrices:
        return sparse.csr_matrix((n_rows, width), dtype=np.float32)
    nnz = sum(matrix.nnz for matrix in matrices)
    if nnz == 0:
        return sparse.csr_matrix((n_rows, width), dtype=np.float32)
    index_type = np.int32 if max(nnz, width, n_rows) <= np.iinfo(np.int32).max else np.int64
    data = np.lib.format.open_memmap(dest / "joint_values.npy", "w+", dtype=np.float32, shape=(nnz,))
    indices = np.lib.format.open_memmap(dest / "joint_indices.npy", "w+", dtype=index_type, shape=(nnz,))
    pointers = np.lib.format.open_memmap(dest / "joint_indptr.npy", "w+", dtype=index_type, shape=(n_rows + 1,))
    position = 0
    for first in range(0, n_rows, J30_BATCH_ROWS):
        last = min(first + J30_BATCH_ROWS, n_rows)
        block = sparse.hstack([j30_csr_rows(item, first, last) for item in matrices], format="csr")
        end = position + block.nnz
        data[position:end], indices[position:end] = block.data, block.indices
        pointers[first:last + 1] = block.indptr.astype(index_type, copy=False) + position
        position = end
    if position != nnz:
        raise ArithmeticError("J30 sparse spill size does not match the assembled matrix")
    for arr in (data, indices, pointers):
        arr.flush()
    del matrices
    for field_dir, _, _ in parts:
        for name in ("data", "indices", "indptr"):
            (field_dir / f"{name}.npy").unlink()
    return sparse.csr_matrix((data, indices, pointers), shape=(n_rows, width), copy=False)


def j30_spooled_projection(matrix, n_train, dest):
    """Fit the same verified SVD using CUDA products on resident or streamed CSR."""
    import numpy as np
    from sklearn.preprocessing import StandardScaler

    rank = min(J30_WIDTH, min(n_train, matrix.shape[1]) - 1)
    if rank <= 0 or int(matrix.indptr[n_train]) == 0:
        return None, {"rank": 0}
    train = j30_csr_rows(matrix, 0, n_train)
    basis, singular, info = cuda_exact_top_svd(train, rank, seed=42, tolerance=1e-10, joint_tsqr=True)
    weights = np.maximum(singular, np.float32(1e-12)) ** np.float32(-0.2)
    scaler = StandardScaler()
    for first in range(0, n_train, J30_BATCH_ROWS):
        block = j30_csr_rows(matrix, first, min(first + J30_BATCH_ROWS, n_train))
        scaler.partial_fit(cuda_spmm(block, basis) * weights)
    state = (basis, weights, scaler.mean_.astype(np.float32), scaler.scale_.astype(np.float32))
    return state, {**info, "rank": rank, "singular_values": singular.tolist()}


def build_joint_features(task, data_root, out, numeric_receipt, structure_receipt, *, force_spool=False):
    """Construct the 30-D joint snapshot block from official raw tables and fresh bin edges."""
    import numpy as np
    import pandas as pd
    import server_port_numeric_time as numeric
    from server_port_structure import get_graph
    from threadpoolctl import threadpool_limits

    dataset, name = task.split("/")
    spec = TASK_SPECS[task]
    frames = []
    graph = get_graph()
    out.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        frame = pd.read_parquet(data_root / dataset / "tasks" / name / f"{split}.parquet",
                                columns=[spec["entity"], spec["clock"]])
        receipt = structure_receipt["splits"][split]
        if len(frame) != receipt["rows"] or graph.row_hash(frame, spec) != receipt["query_sha256"]:
            raise ValueError(f"{task}/{split}: J30 query order disagrees with the structural block")
        frame = frame.set_axis(["entity", "cutoff"], axis=1)
        frame["cutoff"] = pd.to_datetime(frame["cutoff"], utc=True).dt.tz_localize(None)
        frames.append(frame)
    meta = json.loads(numeric_receipt.read_text(encoding="utf-8"))
    paths = []
    with TemporaryDirectory(prefix="j30_matrix_", dir=out) as work, threadpool_limits(limits=3):
        work = Path(work)
        matrix, details = j30_build_matrix(task, data_root, meta, frames, work, force_spool=force_spool)
        n_train = len(frames[0])
        if details["spooled"]:
            state, projection = j30_spooled_projection(matrix, n_train, work)
        else:
            state, projection = numeric.fit_projection(matrix[:n_train], numeric.exact_top_svd, width=J30_WIDTH)
        cursor = 0
        for split, frame in zip(SPLITS, frames, strict=True):
            path = out / f"joint_{split}.npy"
            data = np.lib.format.open_memmap(path, "w+", dtype=np.float32, shape=(len(frame), J30_WIDTH))
            for first in range(0, len(frame), J30_BATCH_ROWS):
                last = min(first + J30_BATCH_ROWS, len(frame))
                batch = numeric.apply_projection(j30_csr_rows(matrix, cursor + first, cursor + last),
                                                 state, width=J30_WIDTH)
                if not np.isfinite(batch).all():
                    raise ArithmeticError(f"{task}/{split}: nonfinite J30 features")
                data[first:last] = batch
            data.flush()
            del data
            cursor += len(frame)
            paths.append(path)
        del matrix
    dump(out / "joint_metadata.json", {**details, "width": J30_WIDTH, "projection": projection,
                                       "source_order": "input parquet"})
    return paths


def build_features_unified(task, root, out, half_life_days, cpu_threads, *,
                           structure_device="auto", structure_gpu_batch_rows=512):
    import numpy as np
    import pyarrow.parquet as pq
    from server_port_categories import build_categories
    from server_port_numeric_time import build_numeric_time
    from server_port_structure import build_structure, classifier_structure

    ds, name = task.split("/")
    global RESOURCE_STAGE
    RESOURCE_STAGE = "lookback"
    timings = {}

    t0 = perf_counter()
    windows, window_meta = compute_causal_lookback_windows(task, root)
    timings["lookback_window_formula_seconds"] = perf_counter() - t0
    apply_unified_overrides(task, windows, half_life_days)
    print(f"  {task}: Delta={window_meta['horizon_days']}d, L_50={window_meta['window_span_days']:.2f}d -> W={[round(w, 4) for w in windows]}", flush=True)

    RESOURCE_STAGE = "structure"
    reset_gpu_peak()
    t0 = perf_counter()
    structures = build_structure(task, root, out / "structure", device_request=structure_device,
                                 gpu_batch_rows=structure_gpu_batch_rows)
    timings["structure_seconds"] = perf_counter() - t0
    peak_gpu_mib = get_peak_gpu_mib()
    struct_receipt = json.loads((out / "structure" / "structure_receipt.json").read_text(encoding="utf8"))
    effective_rank = int(struct_receipt["rank"])

    t0 = perf_counter()
    RESOURCE_STAGE = "category"
    from server_port_categories import category_metadata
    _, _, c_routes, c_fields, _ = category_metadata(task,root)
    categories = build_categories(task, root, out / "category")
    timings["category_seconds"] = perf_counter() - t0
    gc.collect()

    t0 = perf_counter()
    RESOURCE_STAGE = "numeric_temporal"
    nums, times = build_numeric_time(task, root, out / "numeric_time")
    timings["numeric_and_temporal_seconds"] = perf_counter() - t0
    n_meta=json.loads((out/"numeric_time"/"numeric_time_metadata.json").read_text(encoding="utf8"))["numeric"]
    cn_audit={"category":[f"{t}.{f}" for t,f in c_fields],
              "numeric_candidates":n_meta["candidate_fields"],
              "numeric_with_train_bins":list(n_meta["bin_boundaries"]),
              "numeric_without_train_bins":sorted(set(n_meta["candidate_fields"])-set(n_meta["bin_boundaries"])),
              "category_cutoffs":{t:[list(r.cutoffs) for r in c_routes[t]] for t,f in c_fields}}
    gc.collect()

    width_sweep = None
    if ds == "rel-f1" or effective_rank < GLOBAL_STRUCTURE_MAX_DIM:
        aux_by_split = {s: (categories[s], nums[i], times[i]) for i, s in enumerate(SPLITS)}
        t0 = perf_counter()
        RESOURCE_STAGE = "width_selection"
        d_s, width_sweep = select_structure_width(task, root, structures, aux_by_split, effective_rank, cpu_threads)
        timings["structure_width_val_selection_seconds"] = perf_counter() - t0
        if d_s != effective_rank:
            for s in SPLITS:
                raw_arr = np.load(structures[s], mmap_mode="r", allow_pickle=False)
                sliced_path = out / "structure" / f"structure_{s}_d{d_s}.npy"
                out_arr = np.lib.format.open_memmap(sliced_path, mode="w+", dtype=np.float32, shape=(len(raw_arr), d_s))
                for j in range(0, len(raw_arr), 65536):
                    out_arr[j:j + 65536] = classifier_structure(np.asarray(raw_arr[j:j + 65536]), effective_rank, d_s)
                out_arr.flush()
                del out_arr, raw_arr
                structures[s] = sliced_path
    else:
        d_s = GLOBAL_STRUCTURE_MAX_DIM

    t0 = perf_counter()
    RESOURCE_STAGE = "joint"
    joints = build_joint_features(task, root, out / "joint",
                                  out / "numeric_time" / "numeric_time_metadata.json", struct_receipt)
    timings["joint_snapshot_seconds"] = perf_counter() - t0
    gc.collect()

    joint_meta=json.loads((out/"joint"/"joint_metadata.json").read_text(encoding="utf8"))
    joint_names={rec["field"] for rec in joint_meta["fields"]}
    required=set(cn_audit["category"]) | set(cn_audit["numeric_with_train_bins"])
    if required-joint_names:
        raise RuntimeError(f"J30 missing C/N fields: {sorted(required-joint_names)}")
    cn_audit["joint_fields"]=joint_meta["fields"]
    RESOURCE_STAGE = "assemble"
    paths = []
    audit = {}
    block_widths = None
    block_slices = None
    total_feature_bytes = 0
    for i, s in enumerate(SPLITS):
        parts = [np.load(p, mmap_mode="r", allow_pickle=False) for p in (structures[s], categories[s], nums[i], times[i], joints[i])]
        rows = pq.ParquetFile(root / ds / "tasks" / name / f"{s}.parquet").metadata.num_rows
        cur_widths = tuple(int(p.shape[1]) for p in parts)
        if i == 0:
            block_widths = cur_widths
            if (cur_widths[0] != d_s or cur_widths[-1] != J30_WIDTH
                    or any(w > GLOBAL_AUX_MAX_DIM for w in cur_widths[1:-1])):
                raise ValueError(f"{task}: unexpected block widths {cur_widths}")
            offsets = [0]
            for w in cur_widths:
                offsets.append(offsets[-1] + w)
            block_slices = {b: (offsets[k], offsets[k + 1]) for k, b in enumerate(BLOCKS)}
        elif cur_widths != block_widths:
            raise ValueError(f"{task}/{s}: width mismatch {cur_widths} vs {block_widths}")

        audit[s] = {}
        for block, arr, width in zip(BLOCKS, parts, cur_widths):
            if arr.shape != (rows, width) or arr.dtype != np.float32:
                raise ValueError(f"{task}/{s}/{block}: bad shape or dtype {arr.shape}, {arr.dtype}")
            h = hashlib.sha256()
            for j in range(0, rows, 65536):
                seg = np.ascontiguousarray(arr[j:j + 65536])
                if not np.isfinite(seg).all():
                    raise ValueError(f"Nonfinite {task}/{s}/{block}")
                h.update(seg.tobytes())
            audit[s][block] = {"shape": list(arr.shape), "sha256": h.hexdigest()}

        path = out / f"joined_{s}.npy"
        a = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(rows, sum(cur_widths)))
        for j in range(0, rows, 65536):
            a[j:j + 65536] = np.concatenate([p[j:j + 65536] for p in parts], axis=1)
        a.flush()
        total_feature_bytes += path.stat().st_size
        del a
        paths.append(path)

    meta_out = {
        "table_policy": "schema_v2",
        "window_meta": window_meta,
        "effective_structure_rank": effective_rank,
        "selected_structure_width": d_s,
        "structure_width_validation": width_sweep,
        "block_widths": dict(zip(BLOCKS, block_widths)),
        "cn_inputs": cn_audit,
        "block_slices": block_slices,
        "total_width": sum(block_widths),
        "feature_memmap_mib": round(total_feature_bytes / (1024 ** 2), 2),
        "peak_gpu_mib": peak_gpu_mib,
        "peak_rss_gib": get_peak_rss_gib(),
        "structure_receipt": struct_receipt,
    }
    return paths, audit, timings, meta_out


def count_lgbm_nodes(model):
    dump_d = model.booster_.dump_model()
    trees = dump_d.get("tree_info", [])
    leaves = 0
    splits = 0
    for t in trees:
        stack = [t["tree_structure"]]
        while stack:
            node = stack.pop()
            if "split_index" not in node:
                leaves += 1
            else:
                splits += 1
                stack.append(node["left_child"])
                stack.append(node["right_child"])
    return len(trees), leaves, splits


def count_catboost_nodes(model, depth):
    n_trees = int(model.tree_count_)
    return n_trees, n_trees * (1 << depth), n_trees * depth


def train_and_evaluate(task, data_root, paths, output, seeds, cpu_threads, col_indices=None, tag="full",
                       *, labels_by_split=None, head_options=None):
    import numpy as np
    import pandas as pd
    from scipy.stats import rankdata
    from sklearn.metrics import average_precision_score, roc_auc_score
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier, early_stopping, log_evaluation

    spec = TASK_SPECS[task]
    ds, name = task.split("/")
    raw_x = [np.load(p, mmap_mode="r", allow_pickle=False) for p in paths]
    if col_indices is not None:
        x = [np.ascontiguousarray(arr[:, col_indices]) for arr in raw_x]
    else:
        x = raw_x

    if labels_by_split is None:
        labels_by_split = {}
    if head_options is None:
        head_options = UNIFIED_HEADS

    def labels(split):
        if split not in labels_by_split:
            frame = pd.read_parquet(data_root / ds / "tasks" / name / f"{split}.parquet", columns=[spec["target"]])
            labels_by_split[split] = frame[spec["target"]].to_numpy(np.int64)
        return labels_by_split[split]

    yt, yv = labels("train"), labels("val")
    weights = (len(yt) / (2.0 * np.bincount(yt, minlength=2)))[yt]
    fits = {}

    for seed in seeds:
        for head in HEADS:
            name_key = f"{tag}_{head}_{seed}" if tag != "full" else f"{head}_{seed}"
            hp = head_options[head]
            t0 = perf_counter()
            if head == "CatBoost":
                m = CatBoostClassifier(
                    **hp, random_seed=seed, **catboost_gpu_options(), thread_count=cpu_threads,
                    loss_function="Logloss", eval_metric="AUC", verbose=False, allow_writing_files=False,
                )
                m.fit(x[0], yt, sample_weight=weights, eval_set=(x[1], yv), early_stopping_rounds=40, use_best_model=True, verbose=False)
                n_trees, n_leaves, n_splits = count_catboost_nodes(m, hp["depth"])
                best = n_trees
                model_bytes = 0
                if tag == "full" and seed == seeds[0]:
                    tmp_m = output / f"_tmp_cb_{seed}.cbm"
                    m.save_model(str(tmp_m))
                    model_bytes = tmp_m.stat().st_size
                    tmp_m.unlink(missing_ok=True)
            else:
                m = LGBMClassifier(
                    **hp, **lightgbm_gpu_options(), random_state=seed, n_jobs=cpu_threads, verbosity=-1, objective="binary", metric="auc",
                )
                m.fit(
                    x[0], yt, sample_weight=weights, eval_set=[(x[1], yv)], eval_metric="auc",
                    callbacks=[early_stopping(40, first_metric_only=True, verbose=False), log_evaluation(0)],
                )
                n_trees, n_leaves, n_splits = count_lgbm_nodes(m)
                best = int(m.best_iteration_)
                model_bytes = 0
                if tag == "full" and seed == seeds[0]:
                    tmp_m = output / f"_tmp_lg_{seed}.txt"
                    m.booster_.save_model(str(tmp_m))
                    model_bytes = tmp_m.stat().st_size
                    tmp_m.unlink(missing_ok=True)

            fit_seconds = perf_counter() - t0
            t0 = perf_counter()
            vp = m.predict_proba(x[1])[:, 1].astype(np.float32)
            val_done=perf_counter()
            pred = m.predict_proba(x[2])[:, 1].astype(np.float32)
            test_done = perf_counter()
            pred_seconds = test_done - t0
            if not np.isfinite(pred).all() or not np.isfinite(vp).all():
                raise ValueError(f"Nonfinite predictions from {task}/{name_key}")
            np.save(output / f"{name_key}.npy", pred, allow_pickle=False)
            np.save(output / f"val_{name_key}.npy", vp, allow_pickle=False)
            fits[name_key] = {
                "fit_seconds": fit_seconds,
                "predict_seconds": pred_seconds,
                "val_predict_seconds": val_done-t0,
                "test_predict_seconds": test_done-val_done,
                "iterations": best,
                "trees": n_trees,
                "leaves": n_leaves,
                "splits": n_splits,
                "supervised_params": n_leaves + 2 * n_splits,
                "serialized_bytes_seed0": model_bytes,
            }
            del m
        if tag == "full":
            dump(output / "fit_receipt.json", fits)

    ye = labels("test")
    rows = []
    for split, y, prefix in [("val", yv, "val_"), ("test", ye, "")]:
        for seed in seeds:
            key_pref = f"{tag}_" if tag != "full" else ""
            preds = [np.load(output / f"{prefix}{key_pref}{h}_{seed}.npy") for h in HEADS]
            joint = np.mean([rankdata(p, method="average") / len(y) for p in preds], axis=0)
            for h, p in zip((*HEADS, "CatBoost+LightGBM"), (*preds, joint)):
                rows.append({
                    "task": task,
                    "ablation": tag,
                    "seed": seed,
                    "split": split,
                    "head": h,
                    "auroc": float(roc_auc_score(y, p)),
                    "ap": float(average_precision_score(y, p)),
                })
    return rows, fits


def write_paper_tables(run_dir, summary, hw_info, task_records):
    lines = ["# RelBench v1 Unified + J30 GPU Run Summary\n"]
    lines.append("## 1. Server & Hardware Configuration\n")
    lines.append(f"- **OS**: {hw_info.get('os')}")
    lines.append(f"- **CPU**: {hw_info.get('cpu_model') or hw_info.get('processor')} ({hw_info.get('cpu_physical_cores')} physical / {hw_info.get('cpu_logical_cores')} logical cores; {hw_info.get('cpu_threads_per_head')} threads/head)")
    lines.append(f"- **RAM**: {hw_info.get('ram_total_gib')} GiB")
    lines.append(f"- **GPU**: {hw_info.get('gpu_models')} (CUDA {hw_info.get('cuda_version')}, driver {hw_info.get('nvidia_driver')})")
    lines.append(f"- **Software**: Python {hw_info.get('python').split()[0]}, NumPy {hw_info['packages'].get('numpy')}, SciPy {hw_info['packages'].get('scipy')}, DuckDB {hw_info['packages'].get('duckdb')}, CatBoost {hw_info['packages'].get('catboost')}, LightGBM {hw_info['packages'].get('lightgbm')}\n")

    lines.append("## 2. Closed-Form 4-Window Lookback Schedule (Derived from Official Horizon & Causal L_50)\n")
    lines.append(f"`{LOOKBACK_WINDOW_FORMULA}`\n")
    lines.append("| Database | Horizon Delta (d) | Causal L_50 (d) | Formula Windows W (d) |")
    lines.append("|---|---:|---:|---|")
    seen_db = set()
    for rec in task_records:
        wm = rec["meta"]["window_meta"]
        if wm["database"] in seen_db:
            continue
        seen_db.add(wm["database"])
        lines.append(f"| {wm['database']} | {wm['horizon_days']:g} | {wm['window_span_days']:.2f} | {', '.join(f'{w:g}' for w in wm['windows_days'])} |")

    lines.append("\n## 3. Official Accuracy, Runtime, Memory, and Model Parameter Count (CatBoost + LightGBM)\n")
    lines.append("| Task | Dims (S/C/N/T/J=Tot) | Test AUROC (%) | Test AP (%) | Feat (s) | 1-Seed Fit (s) | 1-Seed E2E (s) | All-Seed E2E (s) | GBDT Params (mean/seed) | Process lifetime RSS through features (GiB) | Structure PyTorch peak (MiB) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    tot_feat = tot_fit1 = tot_e2e1 = tot_e2e_all = 0.0
    for rec in task_records:
        t = rec["task"]
        bw = rec["meta"]["block_widths"]
        dim_s = f"{bw['structure']}/{bw['category']}/{bw['numeric']}/{bw['temporal']}/{bw['joint']}={rec['meta']['total_width']}"
        st = summary["CatBoost+LightGBM"]["by_task"][t]
        auroc_s = f"{st['mean']*100:.2f} ± {(st['seed_sd'] or 0)*100:.2f}"
        ap_s = f"{st['ap_mean']*100:.2f}"
        tm = rec["timing"]
        f_s = tm["all_features_and_checks_seconds"]
        fit1 = rec["fit_summary"]["one_seed_fit_seconds"]
        pred1 = rec["fit_summary"]["one_seed_pred_seconds"]
        e2e1 = f_s + fit1 + pred1
        e2e_all = f_s + rec["fit_summary"]["all_seeds_fit_and_pred_seconds"]
        tot_feat += f_s; tot_fit1 += fit1; tot_e2e1 += e2e1; tot_e2e_all += e2e_all
        gp = rec["param_stats"]["mean_total_gbdt_params_per_seed"]
        lines.append(f"| {t} | {dim_s} | {auroc_s} | {ap_s} | {f_s:.1f} | {fit1:.2f} | {e2e1:.1f} | {e2e_all:.1f} | {gp:,.0f} | {rec['meta']['peak_rss_gib']} | {rec['meta']['peak_gpu_mib']} |")
    macro = summary["CatBoost+LightGBM"]["macro_test_auroc"] * 100
    lines.append(f"| **Total / Macro Mean** | — | **{macro:.2f}%** | — | **{tot_feat/3600:.2f} h** | **{tot_fit1/60:.1f} min** | **{tot_e2e1/3600:.2f} h** | **{tot_e2e_all/3600:.2f} h** | — | — | — |")

    (run_dir / "paper_tables.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def retain_feature_cache(scratch, task_out, paths, labels_by_split):
    """Publish the existing memmaps on the same filesystem after the timed run."""
    import numpy as np

    staging = scratch / "feature_cache"
    staging.mkdir()
    for split, path in zip(SPLITS, paths, strict=True):
        np.save(staging / f"labels_{split}.npy", labels_by_split[split], allow_pickle=False)
        path.replace(staging / f"joined_{split}.npy")
    staging.replace(task_out / "feature_cache")


def test_auroc_by_seed(rows, seeds):
    scores = {r["seed"]: r["auroc"] for r in rows
              if r["head"] == "CatBoost+LightGBM" and r["split"] == "test"}
    if not set(seeds) <= scores.keys():
        raise ValueError(f"Missing full set of test scores for seeds {seeds}")
    return {seed: scores[seed] for seed in seeds}


def run_cached_ablation(source, output_root, tasks, seeds, cpu_threads):
    import numpy as np

    source = source.resolve()
    ready = source / "feature_cache_ready.json"
    if not ready.is_file():
        raise FileNotFoundError(f"No completed feature cache in {source}. Use a main run from this script version.")
    cached_tasks = json.loads(ready.read_text(encoding="utf8"))["tasks"]
    original = json.loads((source / "provenance.json").read_text(encoding="utf8"))
    if original.get("field_protocol") != "cn-reviewed-joint30" or original.get("joint_snapshot",{}).get("width")!=J30_WIDTH:
        raise ValueError("Expected fresh C/N and J30 feature cache")
    compute = original.get("compute")
    if not compute or any(compute[key] != GPU_CONFIG[key] for key in (
        "torch_gpu_index", "cuda_device_name", "catboost", "lightgbm_options",
    )) or compute["lightgbm"]["version"] != GPU_CONFIG["lightgbm"]["version"]:
        raise ValueError("Use a completed GPU run with the same device and model package settings for paired ablation.")
    blocks = BLOCKS
    ablation_labels = ABLATION_BLOCKS[:len(blocks)]
    tasks = tasks or cached_tasks
    seeds = seeds or original["seeds"]
    cpu_threads = cpu_threads or original["hardware"]["cpu_threads_per_head"]
    if not set(tasks) <= set(cached_tasks):
        raise ValueError(f"Tasks missing from the source run: {sorted(set(tasks) - set(cached_tasks))}")
    if not set(seeds) <= set(original["seeds"]):
        raise ValueError("Ablation seeds must be among the source-run seeds so the full-model comparison uses the same seeds")

    run = (output_root or source / "ablations").resolve() / f"ablation-{time_ns()}"
    run.mkdir(parents=True)
    dump(run / "provenance.json", {"source_run": str(source), "tasks": tasks, "seeds": seeds,
                                   "cpu_threads_per_head": cpu_threads, "unified_heads": original["unified_heads"]})
    summary = {}
    for task in tasks:
        slug = task.replace("/", "__")
        task_source = source / slug
        feature_dir = task_source / "feature_cache"
        task_out = run / slug
        task_out.mkdir()
        meta = json.loads((task_source / "features.json").read_text(encoding="utf8"))["meta"]
        full = json.loads((task_source / "scores.json").read_text(encoding="utf8"))
        paths = [feature_dir / f"joined_{s}.npy" for s in SPLITS]
        label_paths = [feature_dir / f"labels_{s}.npy" for s in SPLITS]
        for path in (*paths, *label_paths):
            if not path.is_file():
                raise FileNotFoundError(f"Missing cached array: {path}")
        labels_by_split = {s: np.load(p, allow_pickle=False) for s, p in zip(SPLITS, label_paths, strict=True)}
        paired = {ablation_labels[-1]: test_auroc_by_seed(full, seeds)}
        for label, last_block in zip(ablation_labels[:-1], blocks[:-1], strict=True):
            end = meta["block_slices"][last_block][1]
            rows, _ = train_and_evaluate(
                task, None, paths, task_out, seeds, cpu_threads, col_indices=slice(0, end),
                tag=label.replace("+", "_"), labels_by_split=labels_by_split, head_options=original["unified_heads"],
            )
            paired[label] = test_auroc_by_seed(rows, seeds)
            dump(task_out / f"{label.replace('+', '_')}_scores.json", rows)
        summary[task] = {}
        for label in ablation_labels:
            values = list(paired[label].values())
            summary[task][label] = {"mean": mean(values), "seed_sd": stdev(values) if len(values) > 1 else None,
                                    "by_seed": paired[label]}
        dump(run / "ablation_summary.json", summary)
        print(f"[{task}] Test AUROC | " + " | ".join(f"{k}={summary[task][k]['mean']*100:.2f}%" for k in ablation_labels), flush=True)

    lines = ["# Cached Block Ablation (Test AUROC %, CatBoost + LightGBM)", "",
             "| Task | " + " | ".join(ablation_labels) + " |", "|---|" + "---:|" * len(ablation_labels)]
    for task, groups in summary.items():
        cells = []
        for group in groups.values():
            sd = group["seed_sd"]
            cells.append(f"{group['mean']*100:.2f}" + (f" ± {sd*100:.2f}" if sd is not None else ""))
        lines.append(f"| {task} | " + " | ".join(cells) + " |")
    macro = [mean(groups[label]["mean"] for groups in summary.values()) * 100 for label in ablation_labels]
    lines.append("| **Macro Mean** | " + " | ".join(f"**{value:.2f}**" for value in macro) + " |")
    (run / "ablation_tables.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print(f"Ablation artifacts: {run}", flush=True)


def main():
    global MEMORY_TARGET, RESOURCE_STAGE, TUNE_ACTIVE, SVD_LOG_DIR
    ap = argparse.ArgumentParser(description="Official RelBench v1 Unified + J30 with CUDA feature and GPU training paths")
    ap.add_argument("--work-dir", type=Path, help="Output directory for a main run, or an optional ablation output directory.")
    ap.add_argument("--data-dir", type=Path, default=None, help="Optional pre-downloaded official RelBench v1 root directory.")
    ap.add_argument("--tasks", nargs="+", choices=tuple(TASK_SPECS))
    ap.add_argument("--seeds", nargs="+", type=int, help="Main-run seeds (default: 42 through 51).")
    ap.add_argument("--cpu-threads", type=int, help="CPU threads per head (main run default: 4).")
    ap.add_argument("--half-life-days", type=float)
    ap.add_argument("--structure-device", choices=("auto", "cuda", "cpu"), help="Structure device (default: cuda). CUDA mode requires GPU execution for structural ASSOC.")
    ap.add_argument("--structure-gpu-batch-rows", type=int, help="Initial CUDA ASSOC batch cap, 1–4096 (default: 1024 for long-running tasks on cards with at least 24 GiB, otherwise original task defaults).")
    ap.add_argument("--gpu-index", type=int, default=0, help="CUDA device index (default: 0).")
    ap.add_argument("--lightgbm-device", choices=("auto", "gpu", "cuda", "cpu"),
                    help="LightGBM backend. Default: OpenCL gpu on Windows, cuda on Linux; auto tries cuda/gpu (never CPU).")
    ap.add_argument("--lightgbm-package-dir", type=Path, help="Directory containing an isolated LightGBM package.")
    ap.add_argument("--opencl-platform-id", type=int, default=0, help="OpenCL platform ID for LightGBM (default: 0).")
    ap.add_argument("--opencl-device-id", type=int, default=0, help="LightGBM device on that OpenCL platform (default: 0).")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--ablation-from", type=Path, help="Run block ablations from a completed main-run cache.")
    mode.add_argument("--no-ablation", action="store_true", help="Stop after the main benchmark and keep its feature cache.")
    ap.add_argument("--ablation-seeds", nargs="+", type=int, help="Seed subset for cached ablation (default: all source-run seeds).")
    ap.add_argument("--memory-target", type=float, default=0.70,
                    help="Soft memory budget fraction for host RAM (0.60 to 0.80).")
    args = ap.parse_args()
    if not 0.60 <= args.memory_target <= 0.80:
        ap.error("--memory-target must be between 0.60 and 0.80")
    MEMORY_TARGET = args.memory_target
    configure_j30_gpu(args, ap)
    print("J30 / J30 CSR + ARPACK FP64", "GPU_PRIORITY", GPU_PRIORITY,
          "CUDA cache target", GPU_TARGET, "host target", MEMORY_TARGET, flush=True)
    if args.ablation_from:
        if args.seeds or args.data_dir or args.half_life_days is not None or args.structure_device or args.structure_gpu_batch_rows is not None:
            ap.error("--ablation-from reads the source-run data and settings. Use --ablation-seeds for a seed subset.")
        run_cached_ablation(args.ablation_from, args.work_dir, args.tasks, args.ablation_seeds, args.cpu_threads)
        return
    if args.work_dir is None:
        ap.error("--work-dir is required for the main run")
    if args.ablation_seeds is not None:
        ap.error("--ablation-seeds requires --ablation-from")
    args.tasks = args.tasks or list(TASK_SPECS)
    args.seeds = args.seeds or DEFAULT_SEEDS
    args.cpu_threads = args.cpu_threads if args.cpu_threads is not None else 8
    args.half_life_days = args.half_life_days if args.half_life_days is not None else GLOBAL_HALF_LIFE_DAYS
    args.structure_device = args.structure_device or "cuda"
    if args.structure_gpu_batch_rows is not None and not 1 <= args.structure_gpu_batch_rows <= 4096:
        ap.error("--structure-gpu-batch-rows must be between 1 and 4096")
    import torch
    large_card = torch.cuda.get_device_properties(GPU_DEVICE).total_memory >= 24 * 2**30
    structure_batch_by_task = {
        task: args.structure_gpu_batch_rows or (2048 if GPU_PRIORITY and large_card and task in LARGE_TASKS else (128 if task.startswith("rel-amazon/") else 512))
        for task in args.tasks
    }

    root = args.work_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    use_local_dir = args.data_dir is not None
    data = args.data_dir.resolve() if use_local_dir else (root / "official-v1" / REVISION)

    run = root / f"relbench-v1-j30-gpu-{time_ns()}"
    run.mkdir(parents=True, exist_ok=True)

    hw_info = collect_hardware_info(args.cpu_threads)
    if args.structure_device == "cuda" and not hw_info["gpu_available"]:
        ap.error("--structure-device cuda requires a visible CUDA GPU")
    provenance = {
        "kind": "RelBench v1 Unified + J30 GPU",
        "compute": GPU_CONFIG,
        "joint_snapshot": {"width": J30_WIDTH, "dated_boundaries_in_horizons": [1, 2],
                           "static_band": True, "event_channels": True,
                           "vocabulary_and_projection_fit": "train_only"},
        "repo": REPOSITORY,
        "revision": REVISION,
        "data_root": str(data),
        "global_half_life_days": args.half_life_days,
        "global_structure_max_dim": GLOBAL_STRUCTURE_MAX_DIM,
        "global_aux_max_dim": GLOBAL_AUX_MAX_DIM,
        "structure_device": args.structure_device,
        "structure_gpu_batch_rows": structure_batch_by_task,
        "memory_budget_fraction": MEMORY_TARGET,
        "gpu_priority": GPU_PRIORITY, "gpu_cache_target": GPU_TARGET,
        "csr_policy": "J30: 3 GiB resident cap, 128 MiB streaming cap",
        "relassoc_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "tuned_tasks": sorted(set(args.tasks) & LARGE_TASKS),
        "resource_samples": "per-task resources_1s.csv; device-wide GPU counters",
        "lookback_window_formula": LOOKBACK_WINDOW_FORMULA,
        "lookback_span_percentile": 50,
        "unified_heads": UNIFIED_HEADS,
        "seeds": args.seeds,
        "tasks": args.tasks,
        "field_protocol": "cn-reviewed-joint30",
        "ablation_after_benchmark": not args.no_ablation,
        "hardware": hw_info,
    }
    dump(run / "provenance.json", provenance)
    dump(run / "hardware.json", hw_info)
    print(f"=== RelBench v1 Unified + J30 GPU Run: {run} ===", flush=True)
    print(f"CPU: {hw_info.get('cpu_model') or hw_info.get('processor')} | RAM: {hw_info.get('ram_total_gib')} GiB | GPU: {hw_info.get('gpu_models')}", flush=True)

    done = set()
    all_rows = []
    task_records = []
    for task in args.tasks:
        TUNE_ACTIVE = task in LARGE_TASKS
        SVD_LOG_DIR = run / task.replace("/", "__") / "diagnostics"
        task_out = run / task.replace("/", "__")
        task_out.mkdir(parents=True, exist_ok=True)
        t0 = perf_counter()
        prepare_dataset(task, data, use_local_dir, done)
        dl_sec = perf_counter() - t0

        print(f"\n[{task}] Building features...", flush=True)
        RESOURCE_STAGE = "features"
        with sample_resources(task_out / "resources_1s.csv"), TemporaryDirectory(prefix="feature-work-", dir=task_out) as tmp:
            scratch = Path(tmp)
            t_feat = perf_counter()
            xs, audit, timing, meta_out = build_features_unified(
                task, data, scratch, args.half_life_days, args.cpu_threads,
                structure_device=args.structure_device, structure_gpu_batch_rows=structure_batch_by_task[task],
            )
            timing["input_download_or_verification_seconds"] = dl_sec
            timing["all_features_and_checks_seconds"] = perf_counter() - t_feat

            for src_file in (scratch / "structure" / "structure_receipt.json",
                             scratch / "numeric_time" / "numeric_time_metadata.json",
                             scratch / "joint" / "joint_metadata.json"):
                if src_file.is_file():
                    shutil.copyfile(src_file, task_out / src_file.name)

            nt_meta = {}
            if (task_out / "numeric_time_metadata.json").is_file():
                nt_meta = json.loads((task_out / "numeric_time_metadata.json").read_text(encoding="utf8"))
            s_vocab = int(meta_out["structure_receipt"].get("train_vocab_cols", 0))
            t_vocab = int(nt_meta.get("plan_a", {}).get("snapshots", {}).get("0", {}).get("shape", [0, 0])[1])
            bw = meta_out["block_widths"]
            j_vocab = json.loads((task_out / "joint_metadata.json").read_text(encoding="utf8"))["matrix_shape"][1]

            feat_receipt = {"task": task, "meta": meta_out, "blocks": audit, "timing": timing}
            dump(task_out / "features.json", feat_receipt)

            print(f"[{task}] Fitting unified CatBoost + LightGBM ({len(args.seeds)} seeds)...", flush=True)
            RESOURCE_STAGE = "training"
            labels_by_split = {}
            rows, fits = train_and_evaluate(task, data, xs, task_out, args.seeds, args.cpu_threads,
                                            tag="full", labels_by_split=labels_by_split)
            all_rows.extend(rows)
            dump(task_out / "scores.json", rows)

            cb_fits = [fits[f"CatBoost_{sd}"] for sd in args.seeds]
            lg_fits = [fits[f"LightGBM_{sd}"] for sd in args.seeds]
            fit_summary = {
                "one_seed_fit_seconds": mean(c["fit_seconds"] + l["fit_seconds"] for c, l in zip(cb_fits, lg_fits)),
                "one_seed_pred_seconds": mean(c["predict_seconds"] + l["predict_seconds"] for c, l in zip(cb_fits, lg_fits)),
                "all_seeds_fit_and_pred_seconds": sum(c["fit_seconds"] + c["predict_seconds"] + l["fit_seconds"] + l["predict_seconds"] for c, l in zip(cb_fits, lg_fits)),
            }
            param_stats = {
                "task": task,
                "unsupervised_basis": {
                    "structure_vocab_cols": s_vocab,
                    "structure_basis_floats": s_vocab * bw["structure"],
                    "temporal_vocab_cols": t_vocab,
                    "temporal_basis_floats": t_vocab * bw["temporal"],
                    "joint_vocab_cols": j_vocab,
                    "joint_basis_floats": j_vocab * bw["joint"],
                    "feature_memmap_mib": meta_out["feature_memmap_mib"],
                },
                "supervised_gbdt_mean_per_seed": {
                    "catboost_trees": round(mean(c["trees"] for c in cb_fits), 1),
                    "catboost_leaves": round(mean(c["leaves"] for c in cb_fits), 1),
                    "catboost_splits": round(mean(c["splits"] for c in cb_fits), 1),
                    "catboost_params": round(mean(c["supervised_params"] for c in cb_fits), 1),
                    "lightgbm_trees": round(mean(l["trees"] for l in lg_fits), 1),
                    "lightgbm_leaves": round(mean(l["leaves"] for l in lg_fits), 1),
                    "lightgbm_splits": round(mean(l["splits"] for l in lg_fits), 1),
                    "lightgbm_params": round(mean(l["supervised_params"] for l in lg_fits), 1),
                    "serialized_model_mib_seed0": round((cb_fits[0]["serialized_bytes_seed0"] + lg_fits[0]["serialized_bytes_seed0"]) / (1024 ** 2), 3),
                },
                "mean_total_gbdt_params_per_seed": round(mean(c["supervised_params"] + l["supervised_params"] for c, l in zip(cb_fits, lg_fits)), 1),
            }
            dump(task_out / "param_stats.json", param_stats)

            RESOURCE_STAGE = "cache_write"
            retain_feature_cache(scratch, task_out, xs, labels_by_split)
            del labels_by_split

            test_cb_lg = mean(r["auroc"] for r in rows if r["head"] == "CatBoost+LightGBM" and r["split"] == "test")
            val_cb_lg = mean(r["auroc"] for r in rows if r["head"] == "CatBoost+LightGBM" and r["split"] == "val")
            print(f"[{task}] DONE | Val={val_cb_lg*100:.2f}% | Test={test_cb_lg*100:.2f}% | Feat={timing['all_features_and_checks_seconds']:.1f}s | 1-seed fit={fit_summary['one_seed_fit_seconds']:.2f}s | GBDT params={param_stats['mean_total_gbdt_params_per_seed']:,.0f}", flush=True)

            task_records.append({
                "task": task,
                "meta": meta_out,
                "timing": timing,
                "fit_summary": fit_summary,
                "param_stats": param_stats,
            })

    if all_rows:
        with (run / "scores.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)

        summary = {}
        for h in (*HEADS, "CatBoost+LightGBM"):
            by_task = {}
            for task in args.tasks:
                t_aucs = [r["auroc"] for r in all_rows if r["task"] == task and r["head"] == h and r["split"] == "test"]
                v_aucs = [r["auroc"] for r in all_rows if r["task"] == task and r["head"] == h and r["split"] == "val"]
                t_aps = [r["ap"] for r in all_rows if r["task"] == task and r["head"] == h and r["split"] == "test"]
                by_task[task] = {
                    "mean": mean(t_aucs),
                    "seed_sd": stdev(t_aucs) if len(t_aucs) > 1 else None,
                    "val_mean": mean(v_aucs),
                    "ap_mean": mean(t_aps),
                }
            summary[h] = {
                "by_task": by_task,
                "macro_test_auroc": mean(x["mean"] for x in by_task.values()),
                "macro_val_auroc": mean(x["val_mean"] for x in by_task.values()),
                "macro_test_ap": mean(x["ap_mean"] for x in by_task.values()),
            }
        dump(run / "summary.json", summary)
        dump(run / "param_stats_all.json", [r["param_stats"] for r in task_records])
        write_paper_tables(run, summary, hw_info, task_records)
        dump(run / "feature_cache_ready.json", {"tasks": args.tasks})

    print(f"\n=== Completed timed main benchmark: {run} ===", flush=True)
    print(f"Summary JSON : {run / 'summary.json'}", flush=True)
    print(f"Paper Tables : {run / 'paper_tables.md'}", flush=True)
    if not args.no_ablation:
        print("\n=== Starting cached ablation ===", flush=True)
        run_cached_ablation(run, None, None, None, None)


PUBLIC_FILES = {'rel-amazon/db/customer.parquet': {'size': 27098530,
                                    'algorithm': 'sha256',
                                    'digest': 'b45076392619a3e68c8fe32b0b1b71f11d20b4ba9bf496b0226937fe962a333c'},
 'rel-amazon/db/product.parquet': {'size': 206232478,
                                   'algorithm': 'sha256',
                                   'digest': '5420ce6202d2e3488985b40d83e11b14992cb20462a8e2deadc3a89c0aa95141'},
 'rel-amazon/db/review.parquet': {'size': 7201695122,
                                  'algorithm': 'sha256',
                                  'digest': '47babb4b585bd81d784b39321d06bfd9fdc9083fba56c2580fe6ca15f93c5f92'},
 'rel-amazon/tasks/item-churn/test.parquet': {'size': 966682,
                                              'algorithm': 'sha256',
                                              'digest': '0848695534fbf90f1b88a4a9af00be8cf22ee4d6bcc9cc655a10d457c7721c1b'},
 'rel-amazon/tasks/item-churn/train.parquet': {'size': 11051484,
                                               'algorithm': 'sha256',
                                               'digest': '7d184ccd5682e5032c3ad8220886eb7d3a4efdec14f5d81bdd26514d9c512dcc'},
 'rel-amazon/tasks/item-churn/val.parquet': {'size': 1011283,
                                             'algorithm': 'sha256',
                                             'digest': '832c75f07e1de852b29ea97a4f470649cf929a1b8a7aa500b8b30eb0bff7556a'},
 'rel-amazon/tasks/user-churn/test.parquet': {'size': 1738967,
                                              'algorithm': 'sha256',
                                              'digest': 'a7d86fe285525dddc44289d4f49bc9001a60e34c390ee92a3573bf0753bc6f5e'},
 'rel-amazon/tasks/user-churn/train.parquet': {'size': 20962875,
                                               'algorithm': 'sha256',
                                               'digest': '5c36bdc532cf4abe63a9ce037d45f272996e6c908ecf7c471b1ba841785eae7c'},
 'rel-amazon/tasks/user-churn/val.parquet': {'size': 1979497,
                                             'algorithm': 'sha256',
                                             'digest': 'e311618033a8107d6b372c1be31c6354071aba3ed24eefabd1bdaec45fb8f842'},
 'rel-avito/db/AdsInfo.parquet': {'size': 205698705,
                                  'algorithm': 'sha256',
                                  'digest': 'ffd766192c219a2a9cf333e2759abc20a92a0bbaf48536aa19b1e4fb03c5ba9a'},
 'rel-avito/db/Category.parquet': {'size': 3775,
                                   'algorithm': 'sha256',
                                   'digest': '58f3d864dd71ea4661653e3115bc6a955c35bb5b112ed991adb27eb110db973f'},
 'rel-avito/db/Location.parquet': {'size': 44642,
                                   'algorithm': 'sha256',
                                   'digest': 'eb3fe4a95036447cb60411ff2a032d20339462bfcdc8f80c4f290cd4f38ec5fd'},
 'rel-avito/db/PhoneRequestsStream.parquet': {'size': 5385901,
                                              'algorithm': 'sha256',
                                              'digest': '54a6ab65bdcf404d373dd908c11e7e2dcf7d9f335ee6a63b928dc273a459208b'},
 'rel-avito/db/SearchInfo.parquet': {'size': 41237079,
                                     'algorithm': 'sha256',
                                     'digest': '1d0da34769df4185e49f0b533e42749319807d84897e081334399511009662e9'},
 'rel-avito/db/SearchStream.parquet': {'size': 93574840,
                                       'algorithm': 'sha256',
                                       'digest': '89484ac87d387c7c02c7518a8095ef0556f6399613d8047adc2c5da03218ccb3'},
 'rel-avito/db/UserInfo.parquet': {'size': 967239,
                                   'algorithm': 'sha256',
                                   'digest': '745096781fe34ca879d95fdb3624cd14c38c4f6e7f0cf941c0fd6641457b4327'},
 'rel-avito/db/VisitStream.parquet': {'size': 77298046,
                                      'algorithm': 'sha256',
                                      'digest': '1dc90e699a6310b1f06e31fb864ddfd13e905531897f83b8246aab5441d62eb8'},
 'rel-avito/tasks/user-clicks/test.parquet': {'size': 290700,
                                              'algorithm': 'sha256',
                                              'digest': '53be592fc010b23625cb8caeebfa03c39c0d5caf66e75c2da34177accf5eacfe'},
 'rel-avito/tasks/user-clicks/train.parquet': {'size': 260615,
                                               'algorithm': 'sha256',
                                               'digest': '01ac72ecd38a38a77d43d6f45de21ce1b10462b7ac9f60bb03e3c9fae8909ce3'},
 'rel-avito/tasks/user-clicks/val.parquet': {'size': 128883,
                                             'algorithm': 'sha256',
                                             'digest': 'd4fa7ea3325eeae45aee94e2261e7a8e234962e7995a41b618676a24da15f5b9'},
 'rel-avito/tasks/user-visits/test.parquet': {'size': 221778,
                                              'algorithm': 'sha256',
                                              'digest': 'aa9d4e66387bd564f849492ac843b3febc8eaa973a5cd6563b916077c84893a3'},
 'rel-avito/tasks/user-visits/train.parquet': {'size': 362167,
                                               'algorithm': 'sha256',
                                               'digest': '7b4fc3a5b0ef01aa84073e394af3b38d54207d4a086818b5f6fb0751ce94071b'},
 'rel-avito/tasks/user-visits/val.parquet': {'size': 182467,
                                             'algorithm': 'sha256',
                                             'digest': 'f793c5835225b785c80a06e211f3dee73f307227afec0626ad979eac3b91c935'},
 'rel-event/db/event_attendees.parquet': {'size': 1135796,
                                          'algorithm': 'sha256',
                                          'digest': '7b32cf71a518ac9065bb0a31f58edf110c72853bd4bd4cad48ac06d95184b27c'},
 'rel-event/db/event_interest.parquet': {'size': 155136,
                                         'algorithm': 'sha256',
                                         'digest': 'fbce09555916c915d38a14a7701f182042219431254c62b85718a6b25a04cb90'},
 'rel-event/db/events.parquet': {'size': 114480441,
                                 'algorithm': 'sha256',
                                 'digest': '3c9da41a9d48bec1bcbcde7bca1bf2565a94b746619d98a56aa33f6c56dfb3f0'},
 'rel-event/db/user_friends.parquet': {'size': 2109524,
                                       'algorithm': 'sha256',
                                       'digest': 'ebbfa7b3d44357db1e594adae7087512123dc3e041576f1bbf8ffb47c812a6c9'},
 'rel-event/db/users.parquet': {'size': 774582,
                                'algorithm': 'sha256',
                                'digest': '5228f18d331e1fe656a1d0d446b4bb8284db4e79a316e09c6e4c786f310f5dc0'},
 'rel-event/tasks/user-ignore/test.parquet': {'size': 13274,
                                              'algorithm': 'sha256',
                                              'digest': '7a7db1d805328d8de8d09ed82513e3516ee2893ed41f2f0adda5651bb71b8d5b'},
 'rel-event/tasks/user-ignore/train.parquet': {'size': 74248,
                                               'algorithm': 'sha256',
                                               'digest': '862084002e142b96e83d717b7d46ffbbf773213fc1c6ed12884261c44e4b65bd'},
 'rel-event/tasks/user-ignore/val.parquet': {'size': 13618,
                                             'algorithm': 'sha256',
                                             'digest': '0e674289e40faa7712d1b1bc33b65ca1d7b9b6f79ebaa49ac4f47f9740dff233'},
 'rel-event/tasks/user-repeat/test.parquet': {'size': 3707,
                                              'algorithm': 'sha256',
                                              'digest': '17781f298630559dd45c6410a5236e6d1ed799fed60cf81b3c3e63bb8ae4294b'},
 'rel-event/tasks/user-repeat/train.parquet': {'size': 11560,
                                               'algorithm': 'sha256',
                                               'digest': '3a57ded35fe9b10082e3faa1a8c17a91270c475758a2b2d451f354fed4576c09'},
 'rel-event/tasks/user-repeat/val.parquet': {'size': 3851,
                                             'algorithm': 'sha256',
                                             'digest': '08165d7b8a1ba76c73d7eb5472217885927669647bc19dad457c06b2798a0464'},
 'rel-f1/db/circuits.parquet': {'size': 10623,
                                'algorithm': 'sha256',
                                'digest': '29fb93df62628920c0a64651052d04c2728eeea7ef33c40d6f7aaccb6c7f0c27'},
 'rel-f1/db/constructor_results.parquet': {'size': 113911,
                                           'algorithm': 'sha256',
                                           'digest': '9a494cfacd27945f2330a96090eca1b4edcc6ad297ae405582b6bb9db9c255da'},
 'rel-f1/db/constructor_standings.parquet': {'size': 143374,
                                             'algorithm': 'sha256',
                                             'digest': 'db807b2330e75a077def66e12288931cdb1bdf3c07ed9b66d85a435148a2931f'},
 'rel-f1/db/constructors.parquet': {'size': 8477,
                                    'algorithm': 'sha256',
                                    'digest': '7c142c0b72ec1addf452211aad9db7c6634b5485338d47544c563b9c5801ead5'},
 'rel-f1/db/drivers.parquet': {'size': 38814,
                               'algorithm': 'sha256',
                               'digest': 'd09e98acbb33993167a5b73144259a06c16a57ca2af66889ec3f06a34bd88475'},
 'rel-f1/db/qualifying.parquet': {'size': 101467,
                                  'algorithm': 'sha256',
                                  'digest': '8da1d1f670d139a96c26a633a38e872909e7733c4c3dbcc3821503f3e93680eb'},
 'rel-f1/db/races.parquet': {'size': 24868,
                             'algorithm': 'sha256',
                             'digest': '65411ff4f44c9d0af59be72c5fc55fb02fcdfd7aa0106e58309a2928dc04b71b'},
 'rel-f1/db/results.parquet': {'size': 438901,
                               'algorithm': 'sha256',
                               'digest': '33baa4732c7360500f9cefb9a0b1653ef216f33c54d95c7de4738a2199e23f6f'},
 'rel-f1/db/standings.parquet': {'size': 344321,
                                 'algorithm': 'sha256',
                                 'digest': '18b17906cdd403def543d05a4947ef432a8c0206040a6e23bc6727ecd3ef2cdd'},
 'rel-f1/tasks/driver-dnf/test.parquet': {'size': 3190,
                                          'algorithm': 'sha256',
                                          'digest': '3f982f9218530b82bd165767b45b113171e474eb73dea44b084b42bb27e10032'},
 'rel-f1/tasks/driver-dnf/train.parquet': {'size': 20861,
                                           'algorithm': 'sha256',
                                           'digest': '0618d6f84083715611b8c1d85bee390d9705b79ba700cce71d2d0b1d6e8de80e'},
 'rel-f1/tasks/driver-dnf/val.parquet': {'size': 3198,
                                         'algorithm': 'sha256',
                                         'digest': 'e520b025e267de66a211883e7a6853153afc00a21ed569fef69a036f05e59a6b'},
 'rel-f1/tasks/driver-top3/test.parquet': {'size': 3238,
                                           'algorithm': 'sha256',
                                           'digest': '267ba330f19b15c2f357681d9c35a4f8558830f6a39a657381785dc0ec31a9b8'},
 'rel-f1/tasks/driver-top3/train.parquet': {'size': 4521,
                                            'algorithm': 'sha256',
                                            'digest': 'c7bb11ee6c9d79b686f526dd9882575c624c0f4574f727a3d6863730ff5894dc'},
 'rel-f1/tasks/driver-top3/val.parquet': {'size': 3249,
                                          'algorithm': 'sha256',
                                          'digest': 'a26e12a96eab8fd67024e07850ca69ee39361fc73e8ae67a145f880f57678251'},
 'rel-hm/db/article.parquet': {'size': 6344990,
                               'algorithm': 'sha256',
                               'digest': 'e119bbe9d882d1cbb6488e578b0e74a76e135b3cf51523dd6eb19ba306e53000'},
 'rel-hm/db/customer.parquet': {'size': 89777474,
                                'algorithm': 'sha256',
                                'digest': '531a89244a2dbb31008fe897eec5d262e1b25179d7b97dbd6dfcc6e7caa8e462'},
 'rel-hm/db/transactions.parquet': {'size': 91593833,
                                    'algorithm': 'sha256',
                                    'digest': '6d3d83a378467a02beba8e9855d2fdb6df8e8e87d4cac53c81b94a363af9559a'},
 'rel-hm/tasks/user-churn/test.parquet': {'size': 466867,
                                          'algorithm': 'sha256',
                                          'digest': 'dec07e46e479540a5d21f8f1edc2d6fb983e08196f57daf49385ee142379f248'},
 'rel-hm/tasks/user-churn/train.parquet': {'size': 17225190,
                                           'algorithm': 'sha256',
                                           'digest': 'b883a46a271db7ada278055cc490c1ab39700d1fb842db5583e1ed3bab7e81fd'},
 'rel-hm/tasks/user-churn/val.parquet': {'size': 479197,
                                         'algorithm': 'sha256',
                                         'digest': '7cbc759a34467e801c6fc71521ade8330f1080a1b23de492f088a9c32efaead4'},
 'rel-stack/db/badges.parquet': {'size': 9578357,
                                 'algorithm': 'sha256',
                                 'digest': '14d75037870632795cda368fd6516adb1e0fa24fcbdad8e21011f8f81d0c8bb6'},
 'rel-stack/db/comments.parquet': {'size': 127191660,
                                   'algorithm': 'sha256',
                                   'digest': 'a31d0e7faf17298f3eddab6a13463be05ac60a0bc1cdbc84cafc45bdcbf80f94'},
 'rel-stack/db/postHistory.parquet': {'size': 559529290,
                                      'algorithm': 'sha256',
                                      'digest': 'ceb2680328d30b2e5ce57572dcc659446556450481fadab4e6384a35979ec8ec'},
 'rel-stack/db/postLinks.parquet': {'size': 2307604,
                                    'algorithm': 'sha256',
                                    'digest': 'a3b6f7fcd52115004bed2e077a842e3e625c19cec838daed77941990195ce40d'},
 'rel-stack/db/posts.parquet': {'size': 311060383,
                                'algorithm': 'sha256',
                                'digest': 'a49e3c5e55e45212230c6ad290bb352930e9a4dc4a3a9882b36121a0566fbd3b'},
 'rel-stack/db/users.parquet': {'size': 20422011,
                                'algorithm': 'sha256',
                                'digest': '6326edcecdc02f0364114a12d8ea602b01e9b23798f3a71ca6d884030712e96f'},
 'rel-stack/db/votes.parquet': {'size': 13593311,
                                'algorithm': 'sha256',
                                'digest': 'f2f90de004bfc41f187e8c43dab472e227480914261acf63af7d4c57e06f8e99'},
 'rel-stack/tasks/user-badge/test.parquet': {'size': 1313573,
                                             'algorithm': 'sha256',
                                             'digest': 'f66c3f1a82e79692ebcb561821f5164d9c05c7cd4da9447f3ed051badb4fe420'},
 'rel-stack/tasks/user-badge/train.parquet': {'size': 12964269,
                                              'algorithm': 'sha256',
                                              'digest': '12b77e739b5f894b68b1a00cf5516fd78fd426a20724079f6e4d8943b2638401'},
 'rel-stack/tasks/user-badge/val.parquet': {'size': 1282349,
                                            'algorithm': 'sha256',
                                            'digest': '1626ceabbd134573e217e59888422cdd8d0bc94c49824758e3c815271c5d2054'},
 'rel-stack/tasks/user-engagement/test.parquet': {'size': 539918,
                                                  'algorithm': 'sha256',
                                                  'digest': '35489c874bcba4b6b7d4f01fb9db5eb41d9018ed893eabb8db9e0ce45063eeb3'},
 'rel-stack/tasks/user-engagement/train.parquet': {'size': 3502266,
                                                   'algorithm': 'sha256',
                                                   'digest': 'ed0c58e472ddb0b57753552252cf60e1ee3876ef6dd09c4381e27912b23fd678'},
 'rel-stack/tasks/user-engagement/val.parquet': {'size': 525803,
                                                 'algorithm': 'sha256',
                                                 'digest': 'b637e88ae1ef457c488d2cb09d93dfe05e22313540b0f6f7db6ddc28aaca7144'},
 'rel-trial/db/conditions.parquet': {'size': 84126,
                                     'algorithm': 'sha256',
                                     'digest': 'c6feddc073a5808f22561941d2da67c35fbede34df5c4012161f13fe73bad311'},
 'rel-trial/db/conditions_studies.parquet': {'size': 4446528,
                                             'algorithm': 'sha256',
                                             'digest': 'b9d4518962b64e2abf3699c404333d57d0ac7ba5d2dcf16fdd4769a47cfb5dc1'},
 'rel-trial/db/designs.parquet': {'size': 8075650,
                                  'algorithm': 'sha256',
                                  'digest': '8a7f4267afa815ecc9b1bfc37139beffdef7d10fede4caa5a00e5a0d9b93c427'},
 'rel-trial/db/drop_withdrawals.parquet': {'size': 4580061,
                                           'algorithm': 'sha256',
                                           'digest': '11c1546cd2f4c0d6dfaff93d998845a72d23d9fccdd4bcd7856392c863dcca4c'},
 'rel-trial/db/eligibilities.parquet': {'size': 195919050,
                                        'algorithm': 'sha256',
                                        'digest': 'd599b207f37f2aa99e7dcdf7d07410c899e3fa4d4c805c361005464700e72514'},
 'rel-trial/db/facilities.parquet': {'size': 15147193,
                                     'algorithm': 'sha256',
                                     'digest': '4b214d93990481874b86d78938b3fdc84680db3cd6ee6e54d56c67a4787dceee'},
 'rel-trial/db/facilities_studies.parquet': {'size': 17131756,
                                             'algorithm': 'sha256',
                                             'digest': '9095867fc5b18b6114ac940fc966894b7df2dda376d4e9294f5639f474cc5b3b'},
 'rel-trial/db/interventions.parquet': {'size': 69954,
                                        'algorithm': 'sha256',
                                        'digest': '77603a9692d68c22084d96e2a380eaf1faf9fa61e88e925fb0c0d2651e427aee'},
 'rel-trial/db/interventions_studies.parquet': {'size': 2124734,
                                                'algorithm': 'sha256',
                                                'digest': '541dc25a29c43a8e334b0d5996c545dfff939a5e4daf01fe2a6f1cc8a1da4533'},
 'rel-trial/db/outcome_analyses.parquet': {'size': 12321386,
                                           'algorithm': 'sha256',
                                           'digest': '12a4f8d57c3701668bd04c0f51d8a29799175927f2d49726914d6d1c98be9147'},
 'rel-trial/db/outcomes.parquet': {'size': 90583448,
                                   'algorithm': 'sha256',
                                   'digest': 'd5b6149cecfdf28f65c7e8c2b9277d95f5af831a795e41c18bc252abeff0666c'},
 'rel-trial/db/reported_event_totals.parquet': {'size': 4134338,
                                                'algorithm': 'sha256',
                                                'digest': '84143d6ed8c142c4a32697eecaad5e5d988a8437f73ebaebf868fb326ca33cf1'},
 'rel-trial/db/sponsors.parquet': {'size': 1541923,
                                   'algorithm': 'sha256',
                                   'digest': '8490c115bdcabcc8f6e79cf26413e4db83bccd344158f1375e27e134de10307c'},
 'rel-trial/db/sponsors_studies.parquet': {'size': 4901191,
                                           'algorithm': 'sha256',
                                           'digest': '9d89cf918252a0bfd449aa6a8ea41fb95e139ca181b54d9361789b4b9290e020'},
 'rel-trial/db/studies.parquet': {'size': 312608243,
                                  'algorithm': 'sha256',
                                  'digest': 'f3e43811026e7ca85a8ea35c05a80b5a1bec6463850705167cad3a44c03f1841'},
 'rel-trial/tasks/study-outcome/test.parquet': {'size': 7174,
                                                'algorithm': 'sha256',
                                                'digest': 'f9bba4dc7de9ead33fb1778f840030bc3e98680ac51423392ef72228bcfd3051'},
 'rel-trial/tasks/study-outcome/train.parquet': {'size': 77106,
                                                 'algorithm': 'sha256',
                                                 'digest': '6db0a18f948930d257d072242cb60df3f089131629ac386fc387bbe97f5de287'},
 'rel-trial/tasks/study-outcome/val.parquet': {'size': 7922,
                                               'algorithm': 'sha256',
                                               'digest': 'd4e80a8839f718a713816469b96a36111c17e45f402560b2f261f723c12f4032'}}


def register_source(name, source):
    import types
    module=types.ModuleType(name)
    module.__file__=__file__
    module.__dict__.update(GPU_MATH)
    module.GPU_MATH = GPU_MATH
    sys.modules[name]=module
    exec(compile(source, __file__+'::'+name, 'exec'),module.__dict__)
    if name in ("server_port_numeric_time", "server_port_categories"):
        module.exact_top_svd = cuda_exact_top_svd

register_source("server_port_structure", r'''"""Rebuild the frozen v1 structural embedding from raw relational tables."""
import json
from pathlib import Path
import sys
import types
import numpy as np
from threadpoolctl import threadpool_limits

STRUCTURE_RECIPES = {'rel-amazon/item-churn': {'spec': {'half_life_days': 180.0,
                                    'k': 2,
                                    'fit_rank': 512,
                                    'keep_dims': 512,
                                    'requested_keep_dims': 512,
                                    'svd_seed': 42,
                                    'power': 0.8,
                                    'halfnorm': True},
                           'cutoffs': {'train': '2015-07-02T00:00:00+00:00',
                                       'val': '2015-10-01T00:00:00+00:00',
                                       'test': '2016-01-01T00:00:00+00:00'},
                           'width': 128,
                           'queries': {'train': {'query_sha256': 'ea6514df82cf1c19574f6512fab22b88019cf6c2ff95b29a83e9f1beea803dd3',
                                                 'rows': 2536014},
                                       'val': {'query_sha256': '44588cc887f378d80518f3a206e6796986ca6d74bcf2e5c49397bc6dfbf3a097',
                                               'rows': 177689},
                                       'test': {'query_sha256': 'e6d479f598d640ed0abb0924a6a43e5d1445f76b3701486eab4b4169811c0052',
                                                'rows': 166842}},
                           'nodes_nnz': {'train': (13225933, 43478912),
                                         'val': (14179872, 47294668),
                                         'test': (14993843, 50550552)}},
 'rel-amazon/user-churn': {'spec': {'half_life_days': 180.0,
                                    'k': 2,
                                    'fit_rank': 512,
                                    'keep_dims': 512,
                                    'requested_keep_dims': 512,
                                    'svd_seed': 42,
                                    'power': 0.8,
                                    'halfnorm': True},
                           'cutoffs': {'train': '2015-07-02T00:00:00+00:00',
                                       'val': '2015-10-01T00:00:00+00:00',
                                       'test': '2016-01-01T00:00:00+00:00'},
                           'width': 128,
                           'queries': {'train': {'query_sha256': '668b166f81582cbfd7d9c8604878947b53739653b204ccdad136685fb99d4227',
                                                 'rows': 4708383},
                                       'val': {'query_sha256': '4421c442a3da41b7f1554afcec635edc849650c03c237201313b518108f863d8',
                                               'rows': 409792},
                                       'test': {'query_sha256': '132588d9ae129f5960786271f8344c49ded12b5d7d813be71e9eca0656c048a0',
                                                'rows': 351885}},
                           'nodes_nnz': {'train': (13225933, 43478912),
                                         'val': (14179872, 47294668),
                                         'test': (14993843, 50550552)}},
 'rel-avito/user-clicks': {'spec': {'half_life_days': 180.0,
                                    'k': 2,
                                    'fit_rank': 256,
                                    'keep_dims': 256,
                                    'requested_keep_dims': 256,
                                    'svd_seed': 42,
                                    'power': 0.8,
                                    'halfnorm': True},
                           'cutoffs': {'train': '2015-05-04',
                                       'val': '2015-05-08',
                                       'test': '2015-05-14'},
                           'width': 128,
                           'queries': {'train': {'query_sha256': '8661136432c51176bd4cec5c2076857f421dac161de534ad76b96a5c123444ae',
                                                 'rows': 59454},
                                       'val': {'query_sha256': 'fc3f6ba5c8336e01923bec448bfccc265e3171b1ef0073ab42fd66f5a71d81f0',
                                               'rows': 21183},
                                       'test': {'query_sha256': '6b6b276e798cc792f4f75413c7d308f99a9e41ad5ba5b16356419a4823fcdc74',
                                                'rows': 47996}},
                           'nodes_nnz': {'train': (12182940, 49863590),
                                         'val': (15675194, 64743534),
                                         'test': (20679111, 86108918)}},
 'rel-avito/user-visits': {'spec': {'half_life_days': 180.0,
                                    'k': 2,
                                    'fit_rank': 256,
                                    'keep_dims': 256,
                                    'requested_keep_dims': 256,
                                    'svd_seed': 42,
                                    'power': 0.8,
                                    'halfnorm': True},
                           'cutoffs': {'train': '2015-05-04',
                                       'val': '2015-05-08',
                                       'test': '2015-05-14'},
                           'width': 128,
                           'queries': {'train': {'query_sha256': 'ce3484b477ad9e84bb01af12dcb139ddef08a2f7351f8aeb1dc1403a358d9cd2',
                                                 'rows': 86619},
                                       'val': {'query_sha256': '539afd5f9b7304e54c8cdfe12c45d4051797fa205176292967145d773764bbe3',
                                               'rows': 29979},
                                       'test': {'query_sha256': 'f514d9502dfa2eb5ac7226e295dbf854871d088519fec45450d8090b14f09cd7',
                                                'rows': 36129}},
                           'nodes_nnz': {'train': (12182940, 49863590),
                                         'val': (15675194, 64743534),
                                         'test': (20679111, 86108918)}},
 'rel-event/user-ignore': {'spec': {'half_life_days': 180.0,
                                    'k': 2,
                                    'fit_rank': 384,
                                    'keep_dims': 384,
                                    'requested_keep_dims': 384,
                                    'svd_seed': 42,
                                    'power': 0.8,
                                    'halfnorm': True},
                           'cutoffs': {'train': '2012-11-14T00:00:00+00:00',
                                       'val': '2012-11-21T00:00:00+00:00',
                                       'test': '2012-11-29T00:00:00+00:00'},
                           'width': 128,
                           'queries': {'train': {'query_sha256': '18839d60f7adb230065e016b1cf3e52bc9faa8cc0edad746f5bb96d054f70d9d',
                                                 'rows': 19239},
                                       'val': {'query_sha256': '53151966fc1d4aacd26b8189658c64508de779d3c0dbacfe6dbfd73c338df636',
                                               'rows': 2013},
                                       'test': {'query_sha256': '93260132242865189c67cfd7ad8679f0ae7eb739861c72c8629e2b02890396e5',
                                                'rows': 1958}},
                           'nodes_nnz': {'train': (39433046, 70704690),
                                         'val': (40446920, 74458972),
                                         'test': (41329403, 77524722)}},
 'rel-event/user-repeat': {'spec': {'half_life_days': 180.0,
                                    'k': 2,
                                    'fit_rank': 384,
                                    'keep_dims': 384,
                                    'requested_keep_dims': 384,
                                    'svd_seed': 42,
                                    'power': 0.8,
                                    'halfnorm': True},
                           'cutoffs': {'train': '2012-11-14T00:00:00+00:00',
                                       'val': '2012-11-21T00:00:00+00:00',
                                       'test': '2012-11-29T00:00:00+00:00'},
                           'width': 128,
                           'queries': {'train': {'query_sha256': '239005eae7e6ce28dc08a1ef383e56158fb4ea3ed6ec231c8710255b489a6586',
                                                 'rows': 3842},
                                       'val': {'query_sha256': 'cbb612fcbf12722b3295e0095e4e023f06adc36e7853e1cb32c07f9ee0f8afc0',
                                               'rows': 268},
                                       'test': {'query_sha256': 'b1ed79e881b9754b4f6b6c8aeb342ad6ab012ad027955c7308477d1da4483e47',
                                                'rows': 246}},
                           'nodes_nnz': {'train': (39433046, 70704690),
                                         'val': (40446920, 74458972),
                                         'test': (41329403, 77524722)}},
 'rel-f1/driver-dnf': {'spec': {'half_life_days': 360.0,
                                'k': 2,
                                'fit_rank': 128,
                                'keep_dims': 128,
                                'requested_keep_dims': 128,
                                'svd_seed': 42,
                                'power': 0.8,
                                'halfnorm': True},
                       'cutoffs': {'train': '2004-10-03T00:00:00+00:00',
                                   'val': '2005-03-02T00:00:00+00:00',
                                   'test': '2010-03-02T00:00:00+00:00'},
                       'width': 48,
                       'queries': {'train': {'query_sha256': '9cf8e75ad37c69636cea34fd42abda5e81df2261d3697a5f622f208347bff08f',
                                             'rows': 11411},
                                   'val': {'query_sha256': 'a76231e4b8165fd8fdeff7a0b5b8cdf7b1e2a6b62a72b25efcdee7c28650ca5d',
                                           'rows': 566},
                                   'test': {'query_sha256': '4650168b26da7d4e5786275dddb508d8bd45f50a234a1f33340581ff140e8007',
                                            'rows': 702}},
                       'nodes_nnz': {'train': (66209, 300032),
                                     'val': (66381, 300876),
                                     'test': (74063, 338842)}},
 'rel-f1/driver-top3': {'spec': {'half_life_days': 360.0,
                                 'k': 2,
                                 'fit_rank': 128,
                                 'keep_dims': 92,
                                 'requested_keep_dims': 128,
                                 'svd_seed': 42,
                                 'power': 0.8,
                                 'halfnorm': True},
                        'cutoffs': {'train': '2004-10-03T00:00:00+00:00',
                                    'val': '2005-03-02T00:00:00+00:00',
                                    'test': '2010-03-02T00:00:00+00:00'},
                        'width': 32,
                        'queries': {'train': {'query_sha256': '6d3aea3319c1397f6982a8e30a85e53d944ad8111fa1b319a9f9a473ae42ac7a',
                                              'rows': 1353},
                                    'val': {'query_sha256': 'fffe7a597c5e7265494ecdaf052b59585c1135a5e23eb42cb3c35e31a2bec8b0',
                                            'rows': 588},
                                    'test': {'query_sha256': '6b1aa78da812224e17bc6d01b1d37b7c56baecb962559fd88f94a1001957d0e4',
                                             'rows': 726}},
                        'nodes_nnz': {'train': (66209, 300032),
                                      'val': (66381, 300876),
                                      'test': (74063, 338842)}},
 'rel-hm/user-churn': {'spec': {'half_life_days': 180.0,
                                'k': 2,
                                'fit_rank': 512,
                                'keep_dims': 512,
                                'requested_keep_dims': 512,
                                'svd_seed': 42,
                                'power': 0.8,
                                'halfnorm': True},
                       'cutoffs': {'train': '2020-08-31T00:00:00+00:00',
                                   'val': '2020-09-07T00:00:00+00:00',
                                   'test': '2020-09-14T00:00:00+00:00'},
                       'width': 128,
                       'queries': {'train': {'query_sha256': '4176fb81540d7415742cd55127a8826aa1cce942d4fbb43c6d116755976e599f',
                                             'rows': 3832692},
                                   'val': {'query_sha256': '01be1ab72b0cb6399eceb39a7a997428d1c048c1af958dd561c6cb38b7848086',
                                           'rows': 76556},
                                   'test': {'query_sha256': 'dec487117046c0173af2bf07bc6050141c69f00acd503e97acd7135b9ba184e6',
                                            'rows': 74575}},
                       'nodes_nnz': {'train': (16094796, 58469096),
                                     'val': (16361293, 59535084),
                                     'test': (16634868, 60629384)}},
 'rel-stack/user-badge': {'spec': {'half_life_days': 180.0,
                                   'k': 2,
                                   'fit_rank': 512,
                                   'keep_dims': 512,
                                   'requested_keep_dims': 512,
                                   'svd_seed': 42,
                                   'power': 0.8,
                                   'halfnorm': True},
                          'cutoffs': {'train': '2020-07-02',
                                      'val': '2020-10-01',
                                      'test': '2021-01-01'},
                          'width': 128,
                          'queries': {'train': {'query_sha256': 'ce4f2b9ae460a6e0bce8a194197ae7fec18cb3b4bf151c4b93cd5de0ca272b57',
                                                'rows': 3386276},
                                      'val': {'query_sha256': 'a68f90b39257fbd602c33ea892657621b41c1d4c81d6f94651291952a6a268d3',
                                              'rows': 247398},
                                      'test': {'query_sha256': 'cfb1ddf2623ba2f50f7d8b9a9179a0982d02aa81d47a37067390854ae3455e61',
                                               'rows': 255360}},
                          'nodes_nnz': {'train': (4084562, 10922894),
                                        'val': (4207745, 11283868),
                                        'test': (4325324, 11625286)}},
 'rel-stack/user-engagement': {'spec': {'half_life_days': 180.0,
                                        'k': 2,
                                        'fit_rank': 512,
                                        'keep_dims': 512,
                                        'requested_keep_dims': 512,
                                        'svd_seed': 42,
                                        'power': 0.8,
                                        'halfnorm': True},
                               'cutoffs': {'train': '2020-07-02',
                                           'val': '2020-10-01',
                                           'test': '2021-01-01'},
                               'width': 128,
                               'queries': {'train': {'query_sha256': 'a3e176d9f61e06ea7f63dd24e56f06f6a42317ffa2122c3999ebfdb2d0623cdf',
                                                     'rows': 1360850},
                                           'val': {'query_sha256': '99a4c9bb6a7aa9e95379a678aafccba26a275cc1e1855d54aa4bcb2ca34d4a26',
                                                   'rows': 85838},
                                           'test': {'query_sha256': '05aa49fc09a20b784fd8a67192c57e58ed8fca62581fe14279c70ffd43bdc1fc',
                                                    'rows': 88137}},
                               'nodes_nnz': {'train': (4084562, 10922894),
                                             'val': (4207745, 11283868),
                                             'test': (4325324, 11625286)}},
 'rel-trial/study-outcome': {'spec': {'half_life_days': 360.0,
                                      'k': 2,
                                      'fit_rank': 512,
                                      'keep_dims': 512,
                                      'requested_keep_dims': 512,
                                      'svd_seed': 42,
                                      'power': 0.8,
                                      'halfnorm': True},
                             'cutoffs': {'train': '2019-01-01',
                                         'val': '2020-01-01',
                                         'test': '2021-01-01'},
                             'width': 128,
                             'queries': {'train': {'query_sha256': '3a433f7f87afe6f99d25c1351c4763135693db54fc5e863a7920f84a61e49e6c',
                                                   'rows': 11994},
                                         'val': {'query_sha256': '00ef4dd95b44be2c954249337655d51b257481b55da29b0728a040202be86fcd',
                                                 'rows': 960},
                                         'test': {'query_sha256': '7cb1c8b66e0946687e2879d9eaa4075e9db21fdb0208e12a6a1ec327ad140799',
                                                  'rows': 825}},
                             'nodes_nnz': {'train': (4900643, 13651228),
                                           'val': (5192601, 14535860),
                                           'test': (5455326, 15325140)}}}

GRAPH_SOURCE = r''' + "'''" + r'''"""Structural graph and exact sparse ASSOC projection kernels."""
from __future__ import annotations
import sys
import traceback

from pathlib import Path

# RelBench files: DATA_ROOT / dataset / db|tasks / ...
DATA_ROOT = Path(".")  # Set to the selected raw dataset directory before construction.



DIMENSION_SELECTION_SEED = 42
RESULT_SCHEMA = 2
FEATURE_RECIPE_VERSION = 3
CACHE_ROOT = None
SEEDS = list(range(42, 52))
HALFNORM_ALPHA = 0.5
SVD_SEED = 42
SVD_TOLERANCE = 1e-10

# Fixed thread counts help reproduce the SVD on the same machine/library versions.
SVD_CACHE_GIB = 0       # 0=use available RAM within RSS/reserve limits; excess blocks spill
SVD_BLOCK_MIB = 256     # target sparse block workspace size, not a total cache limit
SVD_THREADS = 1
HEAD_THREADS = 4
TRAIN_DEVICE = "auto"  # "auto", "cuda", or "cpu"
GRAPH_DEVICE = "auto"  # "auto", "cuda", or "cpu"; left-space SVD always uses CPU.
RESERVE_RAM_GIB = 24
RSS_CAP_GIB = 150
ASSOC_BATCH_ROWS = 0     # 0 resolves from estimated CPU/GPU memory
MAX_ASSOC_NNZ = 0        # 0=no aggregate NNZ cap for disk-backed blocks; RAM/disk guards remain active

# Keep prior V3 time8 formulas and MLP scaling policies by default.
USE_V3_TIME8 = True
USE_TASK_SPECIFIC_MLP_SCALING = True

# Optional subsequent tuning (run tune.py only after baseline k/d experiments).
HEAD_DEPTHS = {'MLP3': [1, 2, 3], 'XGBoost': [3, 5, 7],
               'LightGBM': [3, 5, 7], 'CatBoost': [4, 6, 8]}
ROUND_MULTIPLIERS = [0.5, 1.0, 2.0]
ALPHA_VALUES = [0.0, 0.25, 0.5, 0.75, 1.0]
RANK_CAP_BY_PREFIX = {'rel-avito': 256, 'rel-event': 384}

def requested_svd_rank(task):
    base=128 if task.startswith('rel-f1/') else 512
    return min(base,RANK_CAP_BY_PREFIX.get(task.split('/')[0],base))

import numpy as np
from scipy.sparse.linalg import svds

def exact_top_svd(matrix, rank, seed=42, tolerance=1e-10):
    P=matrix.astype(np.float64,copy=True)
    small=min(P.shape)
    if rank < 1 or rank >= small:raise ValueError(('Invalid SVD rank',P.shape,rank))
    v0=np.random.default_rng(seed).standard_normal(small)
    u,s,vh=svds(P,k=rank,which='LM',tol=tolerance,v0=v0,return_singular_vectors=True)
    order=np.argsort(s)[::-1];s=s[order];u=u[:,order];v=vh[order,:].T
    scale=max(float(s[0]),np.finfo(np.float64).tiny)
    res_left=np.linalg.norm(P@v-u*s[None,:],axis=0)/scale
    res_right=np.linalg.norm(P.T@u-v*s[None,:],axis=0)/scale
    orth_u=np.linalg.norm(u.T@u-np.eye(rank),ord=2)
    orth_v=np.linalg.norm(v.T@v-np.eye(rank),ord=2)
    residual=float(max(res_left.max(),res_right.max(),orth_u,orth_v))
    if not np.isfinite(residual) or residual>1e-7:raise ArithmeticError(('SVD verification failed',residual))
    maxpos=np.argmax(np.abs(v),axis=0)
    signs=np.where(v[maxpos,np.arange(rank)]<0,-1.,1.)
    v*=signs[None,:]
    return v.astype(np.float32),s.astype(np.float32),{'solver':'scipy.sparse.linalg.svds/ARPACK','solver_tolerance':tolerance,'seed':seed,'relative_residual_max':residual,'left_residuals':res_left.tolist(),'right_residuals':res_right.tolist(),'orthogonality_u':float(orth_u),'orthogonality_v':float(orth_v),'matrix_shape':list(P.shape),'matrix_nnz':int(P.nnz)}

import time
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator,eigsh

from contextlib import contextmanager


class HybridMemoryPool:
    """Share available RAM between sparse TRAIN blocks and dense right-basis tiles."""
    def __init__(self, root, guard=None, workspace_bytes=0):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.guard=guard;self.workspace_bytes=int(workspace_bytes)
        requested_cache=float(CONFIG.get('svd_cache_gib',0))
        self.limit=max(1,int(requested_cache*2**30)) if requested_cache>0 else 0
        self.cached={};self.resident=0;self.peak_resident=0;self.counter=0
        self.disk_bytes=0;self.disk_peak=0;self.disk_reads=0;self.disk_writes=0
        self.last_check=0.
        self.sample_at=-float('inf');self.sample_room=0;self.sample_resident=0

    def family_rss(self):
        process=psutil.Process();rss=process.memory_info().rss
        for child in process.children(recursive=True):
            try:rss+=child.memory_info().rss
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
        return rss

    def headroom(self):
        # Avoid enumerating child processes for every tiny basis tile.
        now=time.monotonic()
        if now-self.sample_at>=.25:
            reserve=float(CONFIG['reserve_ram_gib'])*2**30
            cap=float(CONFIG['rss_cap_gib'])*2**30
            self.sample_room=min(cap-self.family_rss(),psutil.virtual_memory().available-reserve)
            self.sample_resident=self.resident;self.sample_at=now
        growth=max(0,self.resident-self.sample_resident)
        return int(self.sample_room-growth-self.workspace_bytes)

    def trim(self):
        # Release our own cache before invoking the existing hard resource checks.
        while self.cached and (self.headroom()<0 or (self.limit and self.resident>self.limit)):
            victim=min(self.cached.values(),key=lambda item:item.priority)
            victim.spill()

    def admit(self, block, arrays):
        size=sum(value.nbytes for value in arrays.values())
        self.trim()
        def fits():
            return (not self.limit or self.resident+size<=self.limit) and self.headroom()>=0
        # arrays already exist in RSS here; reserve covers construction temporaries.
        # Right-basis tiles may replace sparse blocks once Lanczos has completed.
        while not fits():
            victims=[item for item in self.cached.values() if item.priority<block.priority]
            if not victims:break
            victims[0].spill()
        if not fits():return False
        self.cached[id(block)]=block;self.resident+=size
        self.peak_resident=max(self.peak_resident,self.resident)
        block.arrays=arrays
        return True

    def forget(self, block):
        if self.cached.pop(id(block),None) is not None:
            self.resident-=block.nbytes
            self.sample_at=-float('inf')

    def make_room(self,size,priority):
        self.trim()
        def fits():
            return (not self.limit or self.resident+size<=self.limit) and self.headroom()>=size
        while not fits():
            victims=[item for item in self.cached.values() if item.priority<priority]
            if not victims:break
            victims[0].spill()
        return fits()

    def check_disk(self, additional):
        reserve=float(CONFIG.get('disk_reserve_gib',20))*2**30
        if psutil.disk_usage(str(self.root)).free<additional+reserve:
            raise OSError(28,'Insufficient disk space for hybrid SVD spill: '+str(self.root))
        if self.disk_bytes+additional>float(CONFIG.get('new_disk_cap_gib',128))*2**30:
            raise OSError(28,'Hybrid SVD scratch exceeds new_disk_cap_gib; increase it only with enough disk space')

    def checkpoint(self,force=False):
        if not force and time.monotonic()-self.last_check<.5:return
        self.last_check=time.monotonic()
        if force:self.sample_at=-float('inf')
        self.trim()
        if self.guard is not None:self.guard.check()
        else:
            if self.family_rss()>float(CONFIG['rss_cap_gib'])*2**30:
                raise MemoryError('Hybrid SVD RSS exceeds rss_cap_gib')
            if psutil.virtual_memory().available<float(CONFIG['reserve_ram_gib'])*2**30:
                raise MemoryError('Hybrid SVD available RAM below reserve_ram_gib')

    def reserve_workspace(self,amount):
        self.workspace_bytes=int(amount);self.trim()
        if self.headroom()<0:
            raise MemoryError('Not enough RAM for minimum SVD workspace after releasing the cache: '
                f'workspace={self.workspace_bytes/2**30:.3f}GiB. Reduce rank or use more RAM.')
        self.checkpoint(force=True)

    def stats(self):
        return dict(cache_limit_gib=self.limit/2**30,cache_resident_gib=self.resident/2**30,
            cache_peak_gib=self.peak_resident/2**30,workspace_reserve_gib=self.workspace_bytes/2**30,
            spill_peak_gib=self.disk_peak/2**30,spill_reads=self.disk_reads,spill_writes=self.disk_writes)


class HybridArrayBlock:
    """An owned RAM block, or bounded .npy mappings closed after each operation."""
    def __init__(self,pool,arrays=None,shape=None,priority=0):
        self.pool=pool;self.priority=priority;self.arrays=None;self.paths={};self.shapes={}
        self.dirty=True;self.nbytes=0
        pool.counter+=1;self.prefix=pool.root/('block_%08d'%pool.counter)
        if arrays is None:
            self.shapes={'values':(tuple(shape),np.dtype(np.float64))}
            self.nbytes=int(np.prod(shape))*8
        else:
            self.shapes={key:(value.shape,value.dtype) for key,value in arrays.items()}
            self.nbytes=sum(value.nbytes for value in arrays.values())
            if not pool.admit(self,arrays):self.persist(arrays)

    def persist(self,arrays):
        self.pool.check_disk(self.nbytes if not self.paths else 0)
        first=not self.paths
        for name,value in arrays.items():
            path=Path(str(self.prefix)+'_'+name+'.npy');np.save(path,value);self.paths[name]=path
        if first:
            self.pool.disk_bytes+=self.nbytes;self.pool.disk_peak=max(self.pool.disk_peak,self.pool.disk_bytes)
        self.pool.disk_writes+=1;self.dirty=False

    def spill(self):
        if self.arrays is None:return
        if self.dirty or not self.paths:self.persist(self.arrays)
        self.pool.forget(self);self.arrays=None

    @contextmanager
    def open(self,write=False):
        if self.arrays is not None:
            if write:self.dirty=True
            yield self.arrays
            return
        if not self.paths:
            # New zero tile. Try RAM first; create a disk tile only if it does not fit.
            if self.pool.make_room(self.nbytes,self.priority):
                try:arrays={name:np.zeros(shape,dtype=dtype) for name,(shape,dtype) in self.shapes.items()}
                except MemoryError:arrays=None
                if arrays is not None:
                    if self.pool.admit(self,arrays):
                        self.dirty=True
                        yield arrays
                        return
                    self.persist(arrays);del arrays
            if not self.paths:
                self.pool.check_disk(self.nbytes)
                for name,(shape,dtype) in self.shapes.items():
                    path=Path(str(self.prefix)+'_'+name+'.npy')
                    value=np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=shape)
                    value[:]=0;value.flush();value._mmap.close();self.paths[name]=path
                self.pool.disk_bytes+=self.nbytes
                self.pool.disk_peak=max(self.pool.disk_peak,self.pool.disk_bytes)
                self.pool.disk_writes+=1;self.dirty=False
        # As graph/solver memory is freed, promote spilled hot blocks back into RAM.
        if self.pool.make_room(self.nbytes,self.priority):
            try:arrays={name:np.load(path) for name,path in self.paths.items()}
            except MemoryError:arrays=None
            if arrays is not None:
                self.pool.disk_reads+=1
                if self.pool.admit(self,arrays):
                    if write:self.dirty=True
                    yield arrays
                    return
                del arrays
        mapped={name:np.load(path,mmap_mode='r+' if write else 'r') for name,path in self.paths.items()}
        self.pool.disk_reads+=1
        try:yield mapped
        finally:
            for value in mapped.values():
                if write:value.flush()
                value._mmap.close()

    def discard(self):
        self.pool.forget(self);self.arrays=None
        if self.paths:
            for path in self.paths.values():path.unlink(missing_ok=True)
            self.pool.disk_bytes-=self.nbytes;self.paths={}


class HybridTrainMatrix:
    """Row-block CSR with local columns; no complete CSR/CSC allocation."""
    def __init__(self,shape,pool):
        self.shape=tuple(shape);self.pool=pool;self.blocks=[];self.nnz=0
        self.dtype=np.dtype(np.float64)

    def append(self,matrix,columns,start):
        # Bound both sparse work and dense B.T @ weights temporaries.
        budget=max(1024,int(float(CONFIG.get('svd_block_mib',256))*2**20))
        max_nnz=max(1,budget//32)
        rank=max(1,int(CONFIG.get('svd_dim',512)))
        max_rows=max(1,budget//(rank*32))
        def add_piece(piece,row_start):
            used,inverse=np.unique(piece.indices,return_inverse=True)
            arrays=dict(data=piece.data.copy(),indices=inverse.astype(np.int32),
                indptr=piece.indptr.copy(),cols=np.asarray(columns)[used].copy())
            block=HybridArrayBlock(self.pool,arrays)
            self.blocks.append((row_start,row_start+piece.shape[0],block));self.nnz+=int(piece.nnz)
            del arrays,used,inverse
            self.pool.checkpoint()
        begin=0
        while begin<matrix.shape[0]:
            lo=int(matrix.indptr[begin]);hi=int(matrix.indptr[begin+1])
            if hi-lo>max_nnz:
                # A hub row can exceed the block target: split its contexts too.
                for offset in range(lo,hi,max_nnz):
                    stop=min(offset+max_nnz,hi)
                    piece=sp.csr_matrix((matrix.data[offset:stop],matrix.indices[offset:stop],
                        np.asarray([0,stop-offset],dtype=np.int64)),shape=(1,matrix.shape[1]),copy=False)
                    add_piece(piece,start+begin)
                del piece;begin+=1;continue
            end=max(begin+1,int(np.searchsorted(matrix.indptr,int(matrix.indptr[begin])+max_nnz,side='right')-1))
            end=min(end,matrix.shape[0],begin+max_rows)
            piece=matrix[begin:end].tocsr()
            add_piece(piece,start+begin)
            del piece;begin=end

    @contextmanager
    def open(self,block):
        with block.open() as arrays:
            cols=arrays['cols'];matrix=sp.csr_matrix((arrays['data'],arrays['indices'],arrays['indptr']),
                shape=(len(arrays['indptr'])-1,len(cols)),copy=False)
            try:yield matrix,cols
            finally:del matrix,cols

    def _prepare_cuda(self):
        import torch
        self._device_blocks=[]
        if not self.nnz:
            return
        torch.cuda.empty_cache()
        reserve=24*(self.shape[0]+self.shape[1])+16*self.shape[0]+(512<<20)
        if cache_room() <= reserve:
            print("GPU_STRUCTURE_CACHE disabled",cache_room(),reserve,flush=True)
            return
        staged=[]
        n_cached=0
        can_cache=True
        for start,end,block in self.blocks:
            if can_cache:
                with self.open(block) as (matrix,cols):
                    if not matrix.nnz:continue
                    est=24*matrix.nnz+8*len(cols)+matrix.indptr.nbytes
                    if cache_room() >= reserve+est:
                        try:
                            runner=CudaCSR(matrix,np.float64)
                            if runner.resident is not None:
                                p=runner.resident
                                ids=torch.tensor(cols,dtype=torch.long,device=p.device)
                                staged.append((start,end,p,p.transpose(0,1),ids,None))
                                n_cached+=1
                                self.pool.checkpoint()
                                continue
                        except RuntimeError as exc:
                            if not _cuda_assoc_resource_error(exc,torch):raise
                            torch.cuda.empty_cache()
                    can_cache=False
            staged.append((start,end,None,None,None,block))
            self.pool.checkpoint()
        if n_cached==0:
            print("GPU_STRUCTURE_CACHE disabled",cache_room(),reserve,flush=True)
            return
        self._device_blocks=staged
        print("GPU_STRUCTURE_CACHE ready",n_cached,"/",len(staged),"blocks",self.nnz,"nnz",flush=True)

    def _device_gram(self,vector):
        import torch
        device=next(item[2].device for item in self._device_blocks if item[2] is not None)
        with torch.no_grad():
            x=torch.tensor(np.ascontiguousarray(vector).reshape(-1,1),device=device,dtype=torch.float64)
            context=torch.zeros((self.shape[1],1),device=device,dtype=torch.float64)
            out=torch.zeros_like(x)
            for start,end,p,pt,ids,block in self._device_blocks:
                if p is not None:
                    context.index_add_(0,ids,torch.sparse.mm(pt,x[start:end]))
                else:
                    with self.open(block) as (matrix,cols):
                        if not matrix.nnz:continue
                        runner=CudaCSR(matrix,np.float64)
                        local_ids=torch.tensor(cols,dtype=torch.long,device=device)
                        if runner.resident is not None:
                            context.index_add_(0,local_ids,torch.sparse.mm(runner.resident.transpose(0,1),x[start:end]))
                        else:
                            part=runner.apply(vector[start:end],transpose=True)
                            context.index_add_(0,local_ids,torch.tensor(part.reshape(-1,1),device=device,dtype=torch.float64))
            for start,end,p,pt,ids,block in self._device_blocks:
                if p is not None:
                    out[start:end].add_(torch.sparse.mm(p,context.index_select(0,ids)))
                else:
                    with self.open(block) as (matrix,cols):
                        if not matrix.nnz:continue
                        runner=CudaCSR(matrix,np.float64)
                        local_ids=torch.tensor(cols,dtype=torch.long,device=device)
                        if runner.resident is not None:
                            out[start:end].add_(torch.sparse.mm(runner.resident,context.index_select(0,local_ids)))
                        else:
                            ctx_host=context.index_select(0,local_ids).cpu().numpy().ravel()
                            part=runner.apply(ctx_host,transpose=False)
                            out[start:end].add_(torch.tensor(part.reshape(-1,1),device=device,dtype=torch.float64))
            return out.cpu().numpy().ravel()

    def gram_matvec(self,vector):
        import torch
        try:
            if not hasattr(self,"_device_blocks"):self._prepare_cuda()
            if self._device_blocks:
                result=self._device_gram(vector)
                if not getattr(self,"_cache_checked",False):
                    reference=self._host_gram(vector)
                    err=np.linalg.norm(result-reference)/max(np.linalg.norm(reference),1e-300)
                    print("GPU_STRUCTURE_CACHE first relative error",err,flush=True)
                    if not np.isfinite(err) or err>1e-10:
                        self._device_blocks=[]
                        print("GPU_STRUCTURE_CACHE mismatch, reverting to J30",flush=True)
                        return reference
                    self._cache_checked=True
                self.pool.checkpoint()
                return result
        except RuntimeError as exc:
            if not _cuda_assoc_resource_error(exc,torch):raise
            self._device_blocks=[]
            print("GPU_STRUCTURE_CACHE insufficient workspace, reverting to J30",flush=True)
            self._cache_checked=False
        return self._host_gram(vector)

    def _host_gram(self,vector):
        x=np.asarray(vector,np.float64).reshape(self.shape[0]);context=np.zeros(self.shape[1],np.float64)
        for start,end,block in self.blocks:
            with self.open(block) as (matrix,cols):context[cols]+=cuda_spmm(matrix,x[start:end],transpose=True)
            self.pool.checkpoint()
        out=np.zeros(self.shape[0],np.float64)
        for start,end,block in self.blocks:
            with self.open(block) as (matrix,cols):out[start:end]+=cuda_spmm(matrix,context[cols])
            self.pool.checkpoint()
        return out


def materialize_train(store,train_mask,work_dir):
    """Load TRAIN into available RAM first, spilling only blocks that do not fit."""
    mask=np.asarray(train_mask,bool);rows=int(mask.sum());cols=store.shape[1]
    rank=max(1,int(CONFIG['svd_dim']));blockbytes=int(float(CONFIG.get('svd_block_mib',256))*2**20)
    ncv=min(rows,max(2*rank+1,20))
    workspace=max(512*2**20,8*rows*(ncv+rank+12)+24*cols+4*blockbytes)
    pool=HybridMemoryPool(Path(work_dir)/'hybrid',store.guard,workspace)
    pool.reserve_workspace(workspace)
    result=HybridTrainMatrix((rows,cols),pool);offset=0
    for rec in store.records:
        chosen=mask[rec['start']:rec['end']]
        if not chosen.any():continue
        with np.load(rec['path']) as arrays:
            matrix=sp.csr_matrix((arrays['data'],arrays['indices'],arrays['indptr']),
                shape=(rec['end']-rec['start'],len(arrays['cols'])))[chosen]
            result.append(matrix,arrays['cols'],offset);offset+=matrix.shape[0]
        del matrix
    if offset!=rows:raise ValueError(('Hybrid TRAIN row mismatch',offset,rows))
    print('HYBRID_TRAIN_ASSOC',result.shape,'nnz',result.nnz,'blocks',len(result.blocks),pool.stats(),flush=True)
    return result


class ImplicitRightBasis:
    """Precompute V=P.T @ weights in RAM-first context tiles, then project by tile."""
    def __init__(self,shape,pool,tile_rows):
        self.shape=tuple(shape);self.pool=pool;self.tile_rows=int(tile_rows);self.tiles={}

    def tile(self,index):
        index=int(index)
        if index not in self.tiles:
            rows=min(self.tile_rows,self.shape[0]-index*self.tile_rows)
            self.tiles[index]=HybridArrayBlock(self.pool,shape=(rows,self.shape[1]),priority=1)
        return self.tiles[index]

    def project(self,query,columns,known,chunk=4096):
        columns=np.asarray(columns);selected=np.flatnonzero(known)
        out=np.zeros((query.shape[0],self.shape[1]),np.float64)
        if len(selected)==0 or not query.nnz:return out.astype(np.float32)
        if np.any(columns[selected]<0) or np.any(columns[selected]>=self.shape[0]):
            raise ValueError('Known projection column outside TRAIN context')
        # Batch many tiles into one large GPU SpMM instead of thousands of tiny per-tile GPU syncs.
        col_batch=max(self.tile_rows,262_144)
        if len(selected)==query.shape[1] and len(selected)<=col_batch:
            v_batch=np.zeros((query.shape[1],self.shape[1]),np.float64)
            tile_ids=columns//self.tile_rows
            order=np.argsort(tile_ids,kind='stable');tile_sorted=tile_ids[order]
            boundaries=np.r_[0,np.flatnonzero(np.diff(tile_sorted))+1,len(order)]
            for left,right in zip(boundaries[:-1],boundaries[1:]):
                index=int(tile_sorted[left]);block=self.tiles.get(index)
                if block is None:continue
                pos=order[left:right];local=columns[pos]-index*self.tile_rows
                with block.open() as arrays:v_batch[pos]=arrays['values'][local]
            out+=cuda_spmm(query,v_batch)
            self.pool.checkpoint()
            return out.astype(np.float32)
        tile_ids=columns[selected]//self.tile_rows
        order=np.argsort(tile_ids,kind='stable');selected=selected[order];tile_ids=tile_ids[order]
        csc_query=query.tocsc()
        for bstart in range(0,len(selected),col_batch):
            bend=min(bstart+col_batch,len(selected))
            b_sel=selected[bstart:bend];b_tiles=tile_ids[bstart:bend]
            v_batch=np.zeros((len(b_sel),self.shape[1]),np.float64)
            boundaries=np.r_[0,np.flatnonzero(np.diff(b_tiles))+1,len(b_tiles)]
            for left,right in zip(boundaries[:-1],boundaries[1:]):
                index=int(b_tiles[left]);block=self.tiles.get(index)
                if block is None:continue
                local=columns[b_sel[left:right]]-index*self.tile_rows
                with block.open() as arrays:v_batch[left:right]=arrays['values'][local]
            out+=cuda_spmm(csc_query[:,b_sel].tocsr(),v_batch)
            del v_batch
            self.pool.checkpoint()
        del csc_query
        return out.astype(np.float32)

    def close(self):
        for block in self.tiles.values():block.discard()
        self.tiles.clear()


def solve_implicit(P,rank,seed,work_dir,tol=1e-10,sign_chunk=4096,keep_limit=None):
    """Exact left-space Lanczos, with bounded blocks and a RAM-first tiled V."""
    started=time.monotonic();rows,cols=P.shape;k=min(rank,rows,cols)
    if k<1:raise ValueError(('Empty structural SVD',P.shape,rank))
    ncv=min(rows,max(2*k+1,20));blockbytes=int(float(CONFIG.get('svd_block_mib',256))*2**20)
    tile_rows=max(1,min(int(sign_chunk),blockbytes//max(8*k*4,1)))
    workspace=max(512*2**20,8*rows*(ncv+k+12)+24*cols+4*blockbytes+tile_rows*k*32)
    if not isinstance(P,HybridTrainMatrix):
        pool=HybridMemoryPool(Path(work_dir)/'hybrid',workspace_bytes=workspace)
        pool.reserve_workspace(workspace)
        original=P;P=HybridTrainMatrix(original.shape,pool)
        P.append(original,np.arange(cols,dtype=np.int64),0)
    pool=P.pool;pool.reserve_workspace(workspace);count=[0]
    def matvec(x):
        count[0]+=1
        if count[0]%100==0:
            print('HYBRID_ARPACK_MATVEC',count[0],'elapsed',round(time.monotonic()-started,1),pool.stats(),flush=True)
        return P.gram_matvec(x)
    op=LinearOperator((rows,rows),matvec=matvec,rmatvec=matvec,dtype=np.float64)
    if k>=rows and rows<=4096:
        pool.reserve_workspace(workspace+rows*rows*16)
        gram=np.empty((rows,rows),np.float64);unit=np.zeros(rows,np.float64)
        for index in range(rows):
            unit[index]=1;gram[:,index]=matvec(unit);unit[index]=0
        values,u=cuda_dense_eigh((gram+gram.T)*.5);values=values[-k:];u=u[:,-k:]
        del gram,unit;solver_name='full dense symmetric Gram eigh from blocked operator'
        pool.reserve_workspace(workspace)
    elif k>=min(rows,cols):
        raise ValueError(('Full-rank SVD needs a dense small Gram; matrix too large',P.shape,k))
    else:
        values,u=eigsh(op,k=k,which='LM',tol=tol,ncv=ncv,v0=np.random.default_rng(seed).standard_normal(rows))
        solver_name='left-space ARPACK eigsh(P P^T), hybrid blocks'
    order=np.argsort(values)[::-1];values=np.maximum(values[order],0);u=u[:,order];s=np.sqrt(values)
    keep=np.flatnonzero(s>max(float(s[0])*1e-12,1e-12))
    if keep_limit is not None:keep=keep[:keep_limit]
    s=s[keep];u=u[:,keep];k=len(s)
    if not k:raise ValueError('No positive singular directions')
    residual=[]
    for index in sorted({0,k//2,k-1}):
        r=matvec(u[:,index])-s[index]**2*u[:,index]
        residual.append(dict(index=int(index),relative_to_lambda_max=float(np.linalg.norm(r)/max(s[0]**2,1e-30)),
            relative_to_own_eigenvalue=float(np.linalg.norm(r)/max(s[index]**2,1e-30))))
    if max(item['relative_to_lambda_max'] for item in residual)>1e-7:
        raise ArithmeticError(('Lanczos residual too large',residual))
    P._device_blocks=[]
    torch.cuda.empty_cache()
    weights=u/s[None,:];basis=ImplicitRightBasis((cols,k),pool,tile_rows)
    print('HYBRID_RIGHT_BASIS_BEGIN','shape',basis.shape,'tile_rows',tile_rows,flush=True)
    col_batch=max(tile_rows,262_144)
    for start,end,block in P.blocks:
        with P.open(block) as (matrix,context_cols):
            ids=context_cols//tile_rows
            if len(context_cols)<=col_batch:
                # One GPU SpMM per row-block instead of thousands of tiny per-tile GPU syncs.
                contrib_all=cuda_spmm(matrix,weights[start:end],transpose=True)
                boundaries=np.r_[0,np.flatnonzero(np.diff(ids))+1,len(ids)]
                for left,right in zip(boundaries[:-1],boundaries[1:]):
                    if left==right:continue
                    index=int(ids[left]);positions=context_cols[left:right]-index*tile_rows
                    with basis.tile(index).open(write=True) as arrays:arrays['values'][positions]+=contrib_all[left:right]
                del contrib_all
                pool.checkpoint()
            else:
                csc=matrix.tocsc()
                for cstart in range(0,len(context_cols),col_batch):
                    cend=min(cstart+col_batch,len(context_cols))
                    contrib_chunk=cuda_spmm(csc[:,cstart:cend],weights[start:end],transpose=True)
                    sub_ids=ids[cstart:cend];sub_cols=context_cols[cstart:cend]
                    boundaries=np.r_[0,np.flatnonzero(np.diff(sub_ids))+1,len(sub_ids)]
                    for left,right in zip(boundaries[:-1],boundaries[1:]):
                        if left==right:continue
                        index=int(sub_ids[left]);positions=sub_cols[left:right]-index*tile_rows
                        with basis.tile(index).open(write=True) as arrays:arrays['values'][positions]+=contrib_chunk[left:right]
                    del contrib_chunk
                    pool.checkpoint()
                del csc
        # No future pass needs this TRAIN block; give its RAM/disk to V immediately.
        block.discard();pool.checkpoint()
    maxabs=np.zeros(k,np.float64);sign=np.ones(k,np.float64)
    for index in sorted(basis.tiles):
        with basis.tiles[index].open() as arrays:
            values=arrays['values'];ix=np.argmax(np.abs(values),axis=0);mag=np.abs(values[ix,np.arange(k)])
            take=mag>maxabs;sign[take]=np.where(values[ix[take],np.flatnonzero(take)]<0,-1.,1.);maxabs[take]=mag[take]
        pool.checkpoint()
    for index in sorted(basis.tiles):
        with basis.tiles[index].open(write=True) as arrays:arrays['values']*=sign[None,:]
        pool.checkpoint()
    work_dir=Path(work_dir);work_dir.mkdir(parents=True,exist_ok=True)
    # Preserve the original audit artifact, without retaining TRAIN CSR/CSC.
    weights*=sign[None,:];np.save(work_dir/'left_weights.npy',weights)
    pool.reserve_workspace(max(256*2**20,4*blockbytes+tile_rows*k*32))
    meta=dict(svd_method=solver_name+', tiled right basis',requested_rank=int(rank),effective_rank=k,
        tolerance=tol,seed=int(seed),svd_fit_rows=int(rows),columns=int(cols),nnz=int(P.nnz),
        sampled_eigenpair_residuals=residual,matvecs=int(count[0]),
        left_weights_path=str(work_dir/'left_weights.npy'),elapsed_seconds=time.monotonic()-started,
        singular_values=s.tolist(),hybrid_storage=pool.stats(),right_basis_tile_rows=tile_rows)
    print('HYBRID_SVD_COMPLETE',pool.stats(),flush=True)
    return basis,s.astype(np.float32),meta


import os

# =====================================================================
# ★★★★★ 用户只需修改这一个CONFIG区域，每项都写明了怎么调 ★★★★★
# =====================================================================
CONFIG = {
    'data_root': './data',                 # 原始输入根目录；唯一数据依赖，不是旧缓存
    'calculation': 'full',                 # full=所有TRAIN记录；latest=每实体最新TRAIN记录
    # 每个任务自己的参数在这里改，不拿Trial的一套参数套在所有数据集上。
    # cutoffs=None：只读官方划分的日期，TRAIN取该split最大查询日期、VAL/TEST取该split最小查询日期作为图截止日，绝不筛训练行。
    # F1同样只建三张图（不再逐场建图），VAL/TEST共用TRAIN投影。
    # 这是可执行默认值，不声称下面12组都是已验证的历史最佳。
    # k 必须 >= 2：k=1 时每个实体只连到自己的直接上下文，实体之间不共享上下文，
    # ASSOC 行两两正交 ⇒ Gram 退化成单位矩阵 ⇒ 奇异值全等于 1 ⇒ SVD 基不唯一，
    # 下游分数变成实现细节（换请求rank/换LAPACK/换实现就变）。validate_config 会直接拒绝 k<2；谱形会完整写进 raw_plan.json 的 singular_values，需要时自行核查。
    'task_parameters': {
        'rel-f1/driver-dnf': dict(half_life_days=360., k=2, svd_dim=128, cutoffs=None),
        'rel-f1/driver-top3': dict(half_life_days=360., k=2, svd_dim=128, cutoffs=None),
        'rel-trial/study-outcome': dict(half_life_days=360., k=8, svd_dim=128,
            cutoffs=dict(train='2019-01-01',val='2020-01-01',test='2021-01-01')),
        'rel-event/user-ignore': dict(half_life_days=180., k=8, svd_dim=128, cutoffs=None),
        'rel-event/user-repeat': dict(half_life_days=180., k=4, svd_dim=128, cutoffs=None),
        'rel-stack/user-engagement': dict(half_life_days=180., k=4, svd_dim=128,
            cutoffs=dict(train='2020-07-02',val='2020-10-01',test='2021-01-01')),
        'rel-stack/user-badge': dict(half_life_days=180., k=4, svd_dim=128,
            cutoffs=dict(train='2020-07-02',val='2020-10-01',test='2021-01-01')),
        'rel-avito/user-visits': dict(half_life_days=180., k=2, svd_dim=128,
            cutoffs=dict(train='2015-05-04',val='2015-05-08',test='2015-05-14')),
        'rel-avito/user-clicks': dict(half_life_days=180., k=2, svd_dim=128,
            cutoffs=dict(train='2015-05-04',val='2015-05-08',test='2015-05-14')),
        'rel-hm/user-churn': dict(half_life_days=180., k=4, svd_dim=128, cutoffs=None),
        'rel-amazon/item-churn': dict(half_life_days=180., k=4, svd_dim=128, cutoffs=None),
        'rel-amazon/user-churn': dict(half_life_days=180., k=4, svd_dim=128, cutoffs=None),
    },
    'svd_power': 0.8,                     # z=P V Σ^(power-1)；常用.5/.8/1.0
    'keep_dims': None,                    # None=严格 Kaiser(σ>1) 自动定维；给整数=强制该维度
                                          # Kaiser 只是"高于平均特征值"的启发式：行L2后 trace/rank=1，
                                          # 所以 σ>1 就是"高于平均"。谱衰减慢时它偏小——
                                          # top3(k=2) Kaiser=16，但实测最优在 20(k=1基座)/64(k=2基座)。
                                          # 要用实测最优就显式给值，例如 --set keep_dims=20
    'seed': 42,                          # 固定 init、ARPACK 的 v0、属性SVD；不能用TEST挑seed
    'device': 'cuda',                     # 默认CUDA；改cpu才走CPU。稀疏乘法/训练/预测按此设备执行；IO/索引必然CPU。
    # 大内存服务器配置：单任务进程组最多150GiB，额外保留24GiB系统可用内存（192GiB机器留 18GiB 余量）。
    # 磁盘容量与RAM无关；运行前请独立确认 --out 所在分区的剩余空间。
    # 原参数的6GiB/24GiB是资源保护限制，并非图算法的必要限制。
    'threads': 2, 'rss_cap_gib': 26, 'reserve_ram_gib': 2,
    # 20GiB只用于原始建图阶段；训练/回放按模型、预测文件的实际规模估算新写入空间。
    'disk_reserve_gib': 20, 'new_disk_cap_gib': 128,
    'stage_seconds': 21600, 'total_seconds': 86400,
    'read_batch_rows': 100000,
    'assoc_batch_rows': 2048, 'aux_batch_rows': 2048,   # 每批实体数；过小会产生海量碎片 npz
    'max_nodes': 50000000, 'max_graph_nnz': 200000000,
    # 磁盘分块的整图非零元总数不等于内存中单批的非零元数。
    # 0 不设置整图计数上限；正整数为用户显式硬上限，逐批检查。
    'max_assoc_nnz': 0,
    'max_assoc_batch_nnz': 0,  # 0 按安全 RAM 自动估算单批上限
    'svd_cache_gib': 0, 'svd_block_mib': 256,
    'forbidden_graph_fields': ['outcome','num_click','contribution','WillGetBadge','target','churn','did_not_finish',
                               'IsClick','p_value','p_value_modifier','overall_status'],
}
# =====================================================================
# 参数区结束。每次完整计算从原始表开始；全量/最新仅在监督训练处切换。
# =====================================================================
for _var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_var]=str(CONFIG['threads'])
import argparse,copy,hashlib,json,math
# torch.use_deterministic_algorithms(True) 在 CUDA>=10.2 上要求 cuBLAS 预分配工作区，
# 否则 nn.Linear 的前向会直接抛 RuntimeError。必须在 import torch 之前设置。
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import pandas as pd
import psutil
import pyarrow.parquet as pq
from sklearn.preprocessing import StandardScaler
SOURCE=Path(__file__).resolve();SPLITS=('train','val','test');GIB=2**30

def resources(output):
    return dict(output=str(output),device=CONFIG['device'],resources=dict(
        stage='prepare',
        threads=CONFIG['threads'],family_rss_gib=CONFIG['rss_cap_gib'],reserve_ram_gib=CONFIG['reserve_ram_gib'],
        disk_reserve_gib=CONFIG['disk_reserve_gib'],max_new_disk_gib=CONFIG['new_disk_cap_gib'],
        stage_seconds=CONFIG['stage_seconds'],total_seconds=CONFIG['total_seconds'],
        max_nodes=CONFIG['max_nodes'],max_graph_nnz=CONFIG['max_graph_nnz'],
        max_assoc_nnz=CONFIG['max_assoc_nnz'],
        max_assoc_batch_nnz=CONFIG.get('max_assoc_batch_nnz',0) or resolve_assoc_batch_nnz_limit()))

TASKS = {
 'rel-f1/driver-dnf':dict(entity='driverId',target='did_not_finish',clock='date',table='drivers'),
 'rel-f1/driver-top3':dict(entity='driverId',target='qualifying',clock='date',table='drivers'),
 'rel-trial/study-outcome':dict(entity='nct_id',target='outcome',clock='timestamp',table='studies'),
 'rel-event/user-ignore':dict(entity='user',target='target',clock='timestamp',table='users'),
 'rel-event/user-repeat':dict(entity='user',target='target',clock='timestamp',table='users'),
 'rel-avito/user-visits':dict(entity='UserID',target='num_click',clock='timestamp',table='UserInfo'),
 'rel-avito/user-clicks':dict(entity='UserID',target='num_click',clock='timestamp',table='UserInfo'),
 'rel-stack/user-engagement':dict(entity='OwnerUserId',target='contribution',clock='timestamp',table='users'),
 'rel-stack/user-badge':dict(entity='UserId',target='WillGetBadge',clock='timestamp',table='users'),
 'rel-hm/user-churn':dict(entity='customer_id',target='churn',clock='timestamp',table='customer'),
 'rel-amazon/item-churn':dict(entity='product_id',target='churn',clock='timestamp',table='product'),
 'rel-amazon/user-churn':dict(entity='customer_id',target='churn',clock='timestamp',table='customer'),
}
SCHEMAS = {'rel-trial': {'studies': ('nct_id', 'start_date', {}),
               # S128 builds one train graph at max(train.ts). The 4 post-outcome
               # result tables (outcomes, outcome_analyses, drop_withdrawals,
               # reported_event_totals) have 0 rows < q.ts per study, so including
               # them in a single train-end snapshot leaks 473k future outcome rows
               # into earlier training studies. Per-query blocks (C/N/T/J) keep
               # all tables open and strictly filter row_time < q.ts.
               'designs': ('id', 'date', {'nct_id': 'studies'}),
               'eligibilities': ('id', 'date', {'nct_id': 'studies'}),
               'interventions': ('intervention_id', None, {}),
               'conditions': ('condition_id', None, {}),
               'facilities': ('facility_id', None, {}),
               'sponsors': ('sponsor_id', None, {}),
               'interventions_studies': ('id',
                                         'date',
                                         {'nct_id': 'studies', 'intervention_id': 'interventions'}),
               'conditions_studies': ('id', 'date', {'nct_id': 'studies', 'condition_id': 'conditions'}),
               'facilities_studies': ('id', 'date', {'nct_id': 'studies', 'facility_id': 'facilities'}),
               'sponsors_studies': ('id', 'date', {'nct_id': 'studies', 'sponsor_id': 'sponsors'})},
 'rel-stack': {'comments': ('Id', 'CreationDate', {'UserId': 'users', 'PostId': 'posts'}),
               'badges': ('Id', 'Date', {'UserId': 'users'}),
               'postLinks': ('Id', 'CreationDate', {'PostId': 'posts', 'RelatedPostId': 'posts'}),
               'postHistory': ('Id', 'CreationDate', {'PostId': 'posts', 'UserId': 'users'}),
               'votes': ('Id', 'CreationDate', {'PostId': 'posts', 'UserId': 'users'}),
               'users': ('Id', 'CreationDate', {}),
               'posts': ('Id', 'CreationDate', {'OwnerUserId': 'users', 'ParentId': 'posts'})},
 'rel-avito': {'AdsInfo': ('AdID', None, {'LocationID': 'Location', 'CategoryID': 'Category'}),
               'Category': ('CategoryID', None, {}),
               'Location': ('LocationID', None, {}),
               'PhoneRequestsStream': (None, 'PhoneRequestDate', {'UserID': 'UserInfo', 'AdID': 'AdsInfo'}),
               'SearchInfo': ('SearchID',
                              'SearchDate',
                              {'UserID': 'UserInfo', 'LocationID': 'Location', 'CategoryID': 'Category'}),
               'SearchStream': (None, 'SearchDate', {'SearchID': 'SearchInfo', 'AdID': 'AdsInfo'}),
               'UserInfo': ('UserID', None, {}),
               'VisitStream': (None, 'ViewDate', {'UserID': 'UserInfo', 'AdID': 'AdsInfo'})}}
SCHEMAS.update({
 'rel-event': {
    'users': ('user_id','joinedAt',{}),
    'events': ('event_id','start_time',{'user_id':'users'}),
    'event_attendees': (None,'start_time',{'event':'events','user_id':'users'}),
    'event_interest': (None,'timestamp',{'event':'events','user':'users'}),
    'user_friends': (None,None,{'user':'users','friend':'users'})},
 'rel-amazon': {
    'product': ('product_id',None,{}), 'customer': ('customer_id',None,{}),
    'review': (None,'review_time',{'customer_id':'customer','product_id':'product'})},
 'rel-hm': {
    'article': ('article_id',None,{}), 'customer': ('customer_id',None,{}),
    'transactions': (None,'t_dat',{'customer_id':'customer','article_id':'article'})},
 'rel-f1': {
    'drivers': ('driverId',None,{}),
    'races': ('raceId','date',{'circuitId':'circuits'}), 'circuits': ('circuitId',None,{}),
    'results': ('resultId','date',{'raceId':'races','driverId':'drivers','constructorId':'constructors'}),
    'standings': ('driverStandingsId','date',{'raceId':'races','driverId':'drivers'}),
    'constructors': ('constructorId',None,{}),
    'constructor_results': ('constructorResultsId','date',{'raceId':'races','constructorId':'constructors'}),
    'constructor_standings': ('constructorStandingsId','date',{'raceId':'races','constructorId':'constructors'}),
    'qualifying': ('qualifyId','date',{'raceId':'races','driverId':'drivers','constructorId':'constructors'})}
})

def _standardize_features(features: np.ndarray) -> np.ndarray:
    """Standardize finite features without fabricating random fallback values."""
    clean = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    if clean.shape[0] <= 1:
        return clean.astype(np.float32)
    return StandardScaler().fit_transform(clean).astype(np.float32)

def _minimal_relation_columns(path: Path) -> list[str]:
    """Read only keys, timestamps and compact categorical attributes, never free text."""
    names = list(pq.ParquetFile(path).schema.names)
    key_tokens = ('id', 'key', 'user', 'owner', 'author', 'friend', 'driver', 'race', 'study', 'event', 'customer', 'product', 'article', 'ad', 'search', 'location', 'category')
    time_tokens = ('timestamp', 'created', 'updated', 'date', 'time', '_dat')
    attribute_tokens = ('type', 'category', 'class', 'status', 'gender', 'country', 'locale', 'brand', 'phase', 'source', 'verified', 'channel', 'nationality', 'role', 'state', 'allocation', 'model', 'purpose', 'mask')
    columns = [name for name in names if any((token in name.lower() for token in key_tokens + time_tokens + attribute_tokens))]
    return columns or names[:1]

def _universal_topk_rows(matrix: sp.csr_matrix, topk: int) -> sp.csr_matrix:
    """Only for the auxiliary temporal projection; never used by global association scores."""
    matrix = matrix.tocsr()
    if topk <= 0 or matrix.nnz == 0:
        return matrix
    row_sizes = np.diff(matrix.indptr)
    if row_sizes.size == 0 or int(row_sizes.max()) <= topk:
        return matrix
    keep = np.ones(matrix.nnz, dtype=bool)
    for row in np.flatnonzero(row_sizes > topk):
        start, stop = (matrix.indptr[row], matrix.indptr[row + 1])
        keep[start:stop] = False
        selected = start + np.argpartition(matrix.data[start:stop], -topk)[-topk:]
        keep[selected] = True
    indptr = np.empty(matrix.shape[0] + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(np.minimum(row_sizes, topk), out=indptr[1:])
    return sp.csr_matrix((matrix.data[keep], matrix.indices[keep], indptr), shape=matrix.shape)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)

def read_bytes(path):
    # Windows原子替换的JSON必须允许FILE_SHARE_DELETE，观察者不阻塞写者。
    if os.name!='nt':return Path(path).read_bytes()
    import ctypes
    from ctypes import wintypes
    dll=ctypes.WinDLL('kernel32',use_last_error=True)
    dll.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    dll.CreateFileW.restype=wintypes.HANDLE
    dll.ReadFile.argtypes=[wintypes.HANDLE,wintypes.LPVOID,wintypes.DWORD,ctypes.POINTER(wintypes.DWORD),wintypes.LPVOID]
    dll.ReadFile.restype=wintypes.BOOL;dll.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=dll.CreateFileW(str(Path(path).resolve()),0x80000000,7,None,3,0x80,None)
    if handle==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
    chunks=[]
    try:
        while True:
            buf=ctypes.create_string_buffer(65536);n=wintypes.DWORD()
            if not dll.ReadFile(handle,buf,len(buf),ctypes.byref(n),None):raise ctypes.WinError(ctypes.get_last_error())
            if not n.value:break
            chunks.append(buf.raw[:n.value])
    finally:dll.CloseHandle(handle)
    return b''.join(chunks)

def read(path):return json.loads(read_bytes(path).decode('utf-8-sig'))

def stamp(value):
    return int(pd.Timestamp(value).tz_localize('UTC').value) if pd.Timestamp(value).tzinfo is None else int(pd.Timestamp(value).tz_convert('UTC').value)

def ns_series(values):
    return pd.DatetimeIndex(pd.to_datetime(values,utc=True)).as_unit('ns').asi8

def atom(value):
    """Typed PK normalization: integral numeric FKs match integral numeric PKs.
    String '1' remains distinct from integer1; null never becomes a node key.
    """
    if isinstance(value,(bool,np.bool_)):return ['b',bool(value)]
    if isinstance(value,(int,np.integer)):return ['i',str(int(value))]
    if isinstance(value,(float,np.floating)):
        assert np.isfinite(value)
        return ['i',str(int(value))] if float(value).is_integer() else ['f',float(value).hex()]
    if isinstance(value,str):return ['s',value]
    raise ValueError('Unsupported PK/FK type: '+str(type(value)))

def nodekey(table,value):
    return json.dumps([table,'PK',atom(value)],separators=(',',':'),ensure_ascii=False)

def query_hash(frame,entity,clock):
    h=hashlib.sha256()
    times=ns_series(frame[clock])
    for entity_value,date in zip(frame[entity],times):
        h.update(json.dumps([atom(entity_value),int(date)],separators=(',',':'),ensure_ascii=False).encode())
        h.update(b'\n')
    return h.hexdigest()

class Guard:
    def __init__(self,config):
        self.config=config;self.started=time.monotonic();self.peak=0
        self.cuda_batch_rows=int(CONFIG.get('cuda_assoc_batch_rows',CONFIG['assoc_batch_rows']))
        self.last_disk_scan=-float('inf');self.last_check=-float('inf')
        self.total_deadline=float(os.environ.get('ASSOC_REFERENCE_TOTAL_DEADLINE',time.time()+config['resources']['total_seconds']))
    def check(self):
        # psutil 遍历子进程有开销；内层循环频繁调用时最多每 0.5 秒做一次完整检查。
        tick=time.monotonic()
        if tick-self.last_check<0.5:return
        self.last_check=tick
        r=self.config['resources'];p=psutil.Process();rss=p.memory_info().rss
        for child in p.children(recursive=True):
            try:rss+=child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):pass
        self.peak=max(self.peak,rss)
        if rss>=r['family_rss_gib']*GIB:
            raise MemoryError(f'RSS={rss/GIB:.2f}GiB exceeds configured family cap={r["family_rss_gib"]}GiB; '
                f'peak={self.peak/GIB:.2f}GiB. Adjust rss_cap_gib only with sufficient host RAM.')
        if psutil.virtual_memory().available<r['reserve_ram_gib']*GIB:
            raise MemoryError(f'Available RAM below reserve_ram_gib={r["reserve_ram_gib"]}GiB')
        assert time.monotonic()-self.started<r['stage_seconds'] and time.time()<self.total_deadline,'Finite wall budget'
        # Do not recursively stat EVERY ASSOC block at EVERY guard call: O(number_of_files^2).
        # The memory and deadline checks above continue to run on every invocation.
        now=time.monotonic()
        if now-self.last_disk_scan>=15.0:
            out=Path(self.config['output']);parent=out if out.exists() else out.parent
            free=psutil.disk_usage(str(parent)).free
            required=float(r['disk_reserve_gib'])*GIB
            if free<required:
                raise OSError(28,f'磁盘空间不足: path={parent}, 当前可用={free/GIB:.4f}GiB, '
                    f'建图要求={required/GIB:.4f}GiB')
            if out.exists():
                size=0
                for artifact in out.rglob('*'):
                    try:
                        if artifact.is_file():size+=artifact.stat().st_size
                    except FileNotFoundError:
                        pass
                assert size<r['max_new_disk_gib']*GIB,'New disk cap'
            self.last_disk_scan=now

_CUDA_SPARSE_CACHE={}
def _cuda_sparse(matrix,persistent=False):
    """Convert CSR to CUDA sparse. Only share the current graph's T; never retain SVD blocks."""
    import torch
    key=id(matrix)
    if persistent:
        cached=_CUDA_SPARSE_CACHE.get(key)
        if cached is not None and cached[0] is matrix:return cached[1]
    coo=matrix.tocoo()
    indices=torch.from_numpy(np.vstack([coo.row,coo.col]).astype(np.int64)).to('cuda')
    values=torch.from_numpy(np.asarray(coo.data,np.float32)).to('cuda')
    tensor=torch.sparse_coo_tensor(indices,values,size=matrix.shape,device='cuda').coalesce()
    if persistent:_CUDA_SPARSE_CACHE[key]=(matrix,tensor)
    return tensor

def _cuda_assoc_resource_error(error,torch):
    message=str(error).lower()
    return isinstance(error,torch.OutOfMemoryError) or any(marker in message for marker in (
        'out of memory','insufficient resources','cusparse_status_insufficient_resources',
        'cusparse_status_alloc_failed','cuda_error_out_of_memory','cudaerroroutofmemory',
    ))

def assoc_rows(t,nodes,k,batch,n_active,guard):
    if CONFIG['device']!='cuda' or len(nodes)==0:
        return _assoc_rows_core(t,nodes,k,batch,n_active,guard,None)
    import torch
    cpu_batch=batch
    batch=min(batch,guard.cuda_batch_rows,len(nodes))
    try:
        tg=_cuda_sparse(t,persistent=True)
    except RuntimeError as error:
        if CONFIG.get('require_cuda') or not _cuda_assoc_resource_error(error,torch):
            raise
        reason=str(error).splitlines()[0]
        tg=None
    while tg is not None:
        try:
            return _assoc_rows_core(t,nodes,k,batch,n_active,guard,tg)
        except RuntimeError as error:
            if not _cuda_assoc_resource_error(error,torch):
                raise
            if batch==1 and CONFIG.get('require_cuda'):
                raise RuntimeError('CUDA ASSOC exhausted workspace with a one-row batch') from error
            reason=str(error).splitlines()[0]
        torch.cuda.empty_cache()
        if batch==1:
            break
        next_batch=max(1,batch//2)
        guard.cuda_batch_rows=next_batch
        print(f'CUDA SpGEMM workspace: batch {batch} -> {next_batch} for subsequent blocks ({reason})',flush=True)
        batch=next_batch
    del tg
    _CUDA_SPARSE_CACHE.clear()
    torch.cuda.empty_cache()
    print(f'CUDA ASSOC workspace: switching this block to CPU CSR ({reason})',flush=True)
    return _assoc_rows_core(t,nodes,k,cpu_batch,n_active,guard,None)

def _assoc_rows_core(t,nodes,k,batch,n_active,guard,tg):
    pieces=[];nnz=0
    for begin in range(0,len(nodes),batch):
        guard.check();chosen=np.asarray(nodes[begin:begin+batch],np.int64);valid=chosen>=0
        if tg is not None:
            import torch
            row=np.flatnonzero(valid).astype(np.int64); col=chosen[valid].astype(np.int64)
            if len(row):
                current=torch.sparse_coo_tensor(torch.from_numpy(np.vstack([row,col])).to('cuda'),torch.ones(len(row),device='cuda'),(len(chosen),t.shape[0]),device='cuda').coalesce()
                cooccur=torch.sparse_coo_tensor(torch.empty((2,0),dtype=torch.int64,device='cuda'),torch.empty((0,),device='cuda'),(len(chosen),t.shape[0]),device='cuda').coalesce()
                for _ in range(k):
                    current=torch.sparse.mm(current,tg).coalesce();cooccur=(cooccur+current).coalesce()
                    if current._nnz()>guard.config['resources']['max_assoc_batch_nnz']:raise RuntimeError('Cooccurrence batch NNZ limit (CUDA)')
                co=cooccur.coalesce();crow=co.indices()[0].detach().cpu().numpy();ccol=co.indices()[1].detach().cpu().numpy();cdata=co.values().detach().cpu().numpy().astype(np.float64)
                del co,cooccur,current
                x=sp.coo_matrix((cdata,(crow,ccol)),shape=(len(chosen),t.shape[0])).tocsr()
            else:x=sp.csr_matrix((len(chosen),t.shape[0]))
        else:
            current=sp.csr_matrix((np.ones(valid.sum()),(np.flatnonzero(valid),chosen[valid])),shape=(len(chosen),t.shape[0]))
            cooccur=sp.csr_matrix(current.shape,dtype=np.float64)
            for _ in range(k):
                current=(current@t).tocsr();cooccur=cooccur+current
                assert current.nnz<=guard.config['resources']['max_assoc_batch_nnz'],'Cooccurrence batch NNZ limit'
        if tg is None:x=cooccur.tocoo()
        else:x=x.tocoo()
        # float32 下溢会产生显式 0.0（CUDA 分支来自 co.values()，.coalesce() 不会剔除），
        # 必须先清理再断言，否则断言会被数值下溢误伤。
        x.eliminate_zeros()
        assert np.all(x.data>0)
        # T=A diag(1/colsum) 是列随机矩阵，因此每个 T^d 的列和为 1，
        # C=sum(d=1..k) T^d 的每个活跃列边际 c_v 都等于 k。
        # 标准 log-lift 为 log(C_uv * Z / (r_u*c_v))，其中 Z=k*N_act、c_v=k；
        # 分子和分母里的 k 互相约掉，得到：
        #   ASSOC = max(0, log C_uv + log N_act - log r_u)
        # 所以这里不显式再除以 c_v，直接使用 C 和 N_act 是等价且正确的。
        data=np.asarray(x.data,np.float64)
        row_sum=np.bincount(x.row,weights=data,minlength=len(chosen))
        row_sum=np.maximum(row_sum,np.finfo(np.float64).tiny)
        x.data=cuda_positive_log_lift(data,max(int(n_active),1),row_sum[x.row],separate_logs=True)
        x=x.tocsr();norm=np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
        inv=np.divide(1.,norm,out=np.zeros_like(norm),where=norm>0)
        x=(sp.diags(inv)@x).tocsr();x.eliminate_zeros();pieces.append(x);nnz+=x.nnz
        assert nnz<=guard.config['resources']['max_assoc_batch_nnz'],'Stored ASSOC NNZ limit'
    return sp.vstack(pieces,format='csr') if pieces else sp.csr_matrix((0,t.shape[0]))

def latest(frame,entity,clock):
    order=frame.reset_index(drop=True).assign(_clock=ns_series(frame[clock])).sort_values('_clock',kind='stable')
    return np.sort(order.drop_duplicates(entity,keep='last').index.to_numpy(np.int64))

def training_svd(store, train_mask, rank, seed, keep_limit=None):
    """Fit only training-query rows; transform val/test using the same basis.

    使用当前图引擎的正数值秩筛选，投影维度受请求上限约束。
    """
    started = time.perf_counter()
    n_train = int(train_mask.sum())

    def _empty(reason):
        """没有可用 TRAIN 行时也要把 components/singular 设成合法的空阵，调用方无条件读它们。"""
        store.components = ImplicitRightBasis((store.shape[1], 0), None, 4096)
        store.singular = np.zeros(0, np.float32)
        return None, {"svd_seconds": time.perf_counter() - started, "effective_rank": 0,
                      "svd_method": reason, "svd_fit_rows": n_train,
                      "rank_rule": "positive numerical rank bounded by requested width"}

    if n_train == 0 or store.nnz == 0:
        return _empty('empty_input')
    P = _materialize_train(store, train_mask)
    if P.nnz == 0:
        # store 有非零但全在 VAL/TEST 行；TRAIN 子阵为空，不能进入 SVD。
        return _empty('empty_train_rows')
    # 只保留精确 Lanczos（ARPACK）一条路径。
    # 原先按 n^3 与 2e4*nnz 分流到 Dual Gram：小图快约 4 倍（7ms vs 30ms，都是毫秒级），
    # 大图 O(n^3)/O(n^2) 根本跑不动；而两条路径在近简并处会给出不同的合法基，
    # 反而让规模相近的两个任务结果不可比。统一一条路径更省心也更可复现。
    components, singular, meta = solve_implicit(P, rank, seed, CONFIG['streamed_work_dir'],
                                              tol=CONFIG['svd_tolerance'], keep_limit=keep_limit)
    store.components = components
    store.singular = np.asarray(singular, np.float32)
    return None, meta

def _materialize_train(store, train_mask):
    return materialize_train(store, train_mask, CONFIG['streamed_work_dir'])

def row_hash(frame,p):
    return query_hash(frame,p['entity'],p['clock'])

TREE_HEADS=('XGBoost','LightGBM','CatBoost')

# ================== 原始数据 -> 三图 -> 全部特征 ==================
TOKENS=('type','class','status','category','gender','country','brand','phase','purpose','mask','role','verified','channel','allocation','model')

def build_frames(dataset,cutoff,guard,keep_target=None):
    """按 cutoff 读取原始表。keep_target: 该表不按 clock 裁剪。

    训练阶段保留全局目标实体结构是本实验口径，不能因为训练图覆盖更晚
    的实体就删除或重建。事件关系表仍按 cutoff 严格过滤。
    """
    frames={};schema=SCHEMAS[dataset];files={}
    for name,(pk,clock,fks) in schema.items():
        path=Path(CONFIG['data_root'])/dataset/'db'/(name+'.parquet')
        assert path.exists(),f'缺少原始表: {path}'
        files[str(path.resolve())]=sha(path)
        wanted=set(_minimal_relation_columns(path))|set(fks)|{pk,clock}
        available=pq.ParquetFile(path).schema_arrow.names
        columns=[c for c in available if c in wanted and c not in CONFIG['forbidden_graph_fields']]
        assert set(fks)|({pk} if pk else set())|({clock} if clock else set())<=set(columns),(name,'必需的原始PK/FK/时间字段缺失')
        pieces=[];offset=0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=CONFIG['read_batch_rows'],columns=columns):
            guard.check();frame=batch.to_pandas();ordinal=np.arange(offset,offset+len(frame));offset+=len(frame)
            if clock:
                timevalues=pd.DatetimeIndex(pd.to_datetime(frame[clock],utc=True,errors='coerce'))
                if name!=keep_target:
                    mask=(~timevalues.isna())&(timevalues.as_unit('ns').asi8<int(cutoff)*10**9)
                    frame=frame.loc[mask].copy();frame[clock]=timevalues[mask];ordinal=ordinal[mask]
                else:
                    frame[clock]=timevalues
            if pk is None:frame['__original_ordinal__']=ordinal
            pieces.append(frame)
        frames[name]=pd.concat(pieces,ignore_index=True) if pieces else pd.DataFrame(columns=columns)
        if pk is not None:assert frames[name][pk].notna().all() and frames[name][pk].is_unique,(name,'PK必须唯一')
        guard.check()
    return frames,files

class LazyNodeKeys:
    """Create lossless original node JSON keys only for ASSOC context columns actually used.

    Holding a serialized Python string for EVERY review row unnecessarily consumed
    several GiB on large Amazon graphs. Keys are generated on demand, unchanged.
    """
    def __init__(self,frames,schema,names,offsets,width,dataset):
        from bisect import bisect_right
        self.frames=frames;self.schema=schema;self.names=names
        self.starts=[offsets[name] for name in names];self.width=width
        self.dataset=dataset;self.digests={};self._bisect=bisect_right

    def __len__(self):return self.width

    def __getitem__(self,position):
        ix=int(position)
        if not 0<=ix<self.width:raise IndexError(ix)
        n=self._bisect(self.starts,ix)-1
        table=self.names[n];local=ix-self.starts[n];pk=self.schema[table][0]
        if pk is not None:return nodekey(table,self.frames[table][pk].iat[local])
        if table not in self.digests:
            path=Path(CONFIG['data_root'])/self.dataset/'db'/(table+'.parquet')
            self.digests[table]=sha(path)
        ordinal=int(self.frames[table]['__original_ordinal__'].iat[local])
        return json.dumps([table,'anonymous',self.digests[table],ordinal])

def build_adjacency(frames,schema,cutoff,guard):
    names=sorted(schema)
    offsets={};indexes={};width=0
    for name in names:
        pk,clock,_=schema[name];f=frames[name];offsets[name]=width;width+=len(f)
        if pk:indexes[name]=pd.Index(f[pk])
    upper=sum(len(frames[name])*len(schema[name][2])*2 for name in names)
    assert width<=CONFIG['max_nodes'] and upper<=CONFIG['max_graph_nnz'],'原始图超过声明节点/边预算'
    index_type=np.int32 if width<=np.iinfo(np.int32).max else np.int64
    # 3 compact fixed-size arrays; no giant list of Python keys/COO fragments.
    # CSR construction still needs temporary memory, so preflight both limits.
    predicted=upper*(2*np.dtype(index_type).itemsize+4)*2
    r=guard.config['resources']
    available=psutil.virtual_memory().available-r['reserve_ram_gib']*GIB
    ownroom=r['family_rss_gib']*GIB-psutil.Process().memory_info().rss
    assert predicted<min(available,ownroom),('构图预计内存超过配置上限',predicted,available,ownroom)
    rr=np.empty(upper,dtype=index_type);cc=np.empty(upper,dtype=index_type);ww=np.empty(upper,dtype=np.float32)
    used=0
    for name in names:
        pk,clock,fks=schema[name];f=frames[name]
        seconds=pd.DatetimeIndex(f[clock]).as_unit('s').asi8 if clock else None
        row_ok=None
        if clock is None and any(schema[parent][1] is not None for parent in fks.values()):
            # 子表没有时间戳（如 rel-event 的 user_friends），而父表有时间戳（users.joinedAt）：
            # 一条静态关系行只有在所有带时间父端点都满足 psec < cutoff（且非 NaT）时才可见，
            # 否则即使另一端已存在，也不能产生指向未来邻居的半边或度数。
            row_ok=np.ones(len(f),dtype=bool)
            for fk_chk,parent_chk in fks.items():
                pclock=schema[parent_chk][1]
                if pclock is None:continue
                vals=f[fk_chk]
                valid_fk=vals.notna().to_numpy()
                dest_chk=np.full(len(f),-1,dtype=np.int64)
                if valid_fk.any():
                    dest_chk[valid_fk]=indexes[parent_chk].get_indexer(vals.iloc[np.flatnonzero(valid_fk)])
                ok_fk=dest_chk>=0
                if ok_fk.any():
                    psec_all=pd.DatetimeIndex(pd.to_datetime(frames[parent_chk][pclock],utc=True,errors='coerce')).as_unit('s').asi8
                    psec_hit=psec_all[dest_chk[ok_fk]]
                    ok_fk[ok_fk]=(psec_hit!=np.iinfo(np.int64).min)&(psec_hit<int(cutoff))
                row_ok&=ok_fk
        for fk,parent in fks.items():
            valid_mask=f[fk].notna().to_numpy()
            if row_ok is not None:
                valid_mask=valid_mask&row_ok
            source=np.flatnonzero(valid_mask)
            dest=indexes[parent].get_indexer(f[fk].iloc[source])
            known=dest>=0
            source=source[known];dest=dest[known]
            count=len(source)
            if not count:continue
            # 先转 float 再相减：NaT(int64 最小值)不会整数溢出；晚于 cutoff 的目标表行权重封顶为 1。
            weights=(np.maximum(np.exp(-np.log(2.)*np.maximum(cutoff-seconds[source].astype(np.float64),0.)/
                (CONFIG['half_life_days']*86400)),np.finfo(np.float32).tiny).astype(np.float32)
                if clock else np.ones(count,np.float32))
            start=used;middle=start+count;stop=middle+count
            rr[start:middle]=offsets[name]+source;cc[start:middle]=offsets[parent]+dest
            rr[middle:stop]=offsets[parent]+dest;cc[middle:stop]=offsets[name]+source
            ww[start:middle]=weights;ww[middle:stop]=weights
            used=stop;guard.check()
    a=sp.csr_matrix((ww[:used],(rr[:used],cc[:used])),shape=(width,width),dtype=np.float32)
    a.sum_duplicates();a.eliminate_zeros()
    del rr,cc,ww
    keys=LazyNodeKeys(frames,schema,names,offsets,width,CONFIG['dataset'])
    return a,indexes,offsets,keys

def _standardize_f32(matrix,mean,scale):
    """(x-mean)/scale，全程 float32；scale<=0 的列输出 0。

    TRAIN 与 VAL/TEST 必须走同一个函数，否则同一条属性在两个 split 上会有不同的舍入。
    """
    x=np.asarray(matrix,np.float32)
    mean=np.asarray(mean,np.float32);scale=np.asarray(scale,np.float32)
    ok=scale>0
    safe=np.where(ok,scale,np.float32(1.0))
    return np.divide(x-mean,safe,out=np.zeros_like(x),where=ok[None,:]).astype(np.float32)

class BlockStore:
    """按记录分块持有 TRAIN 的 ASSOC 块；只提供 _materialize_train/training_svd 需要的字段。

    原 forward/transpose（随机 SVD 的流式 matvec）在改成精确 ARPACK 后已无人调用，已删除。
    """
    def __init__(self,records,rows,columns,guard):
        self.records=records;self.shape=(rows,columns);self.guard=guard
        self.nnz=sum(r['nnz'] for r in records);self.name='portable_native_SVD'
        self.components=None;self.singular=None

def check_stored_assoc_nnz(nnz,limit,split):
    """Only explicit positive limits constrain disk-backed aggregate NNZ."""
    if limit<0:raise ValueError('max_assoc_nnz must be non-negative')
    if limit and nnz>limit:
        raise RuntimeError(f'ASSOC aggregate NNZ limit exceeded before writing batch: '
            f'split={split}, nnz={nnz}, limit={limit}. '
            'Use --max-assoc-nnz 0 for disk-backed storage without an aggregate count cap, '
            'or choose a larger positive limit. RAM and disk guards remain active. '
            'The output is incomplete; inspect it and retry with a new --output-root.')

def build_all_features(out):
    assert not out.exists(),'新计算必须使用新目录，不覆盖已有实验';out.mkdir(parents=True)
    c=resources(out);guard=Guard(c);dataset=CONFIG['dataset'];task=CONFIG['task'];spec=TASKS[dataset+'/'+task];schema=SCHEMAS[dataset]
    target=spec['table']
    split_paths={s:Path(CONFIG['data_root'])/dataset/'tasks'/task/(s+'.parquet') for s in SPLITS}
    frames={s:pd.read_parquet(path,columns=[spec['entity'],spec['clock']]) for s,path in split_paths.items()}
    train_query_cutoff=CONFIG.get('train_query_cutoff')
    if train_query_cutoff is not None:
        train_seconds=pd.DatetimeIndex(pd.to_datetime(frames['train'][spec['clock']],utc=True)).as_unit('s').asi8
        frames['train']=frames['train'].loc[train_seconds<=int(train_query_cutoff)].reset_index(drop=True)
        if len(frames['train'])==0:raise ValueError(('Part1 train feature rows are empty',CONFIG['dataset'],CONFIG['task']))
    fit_ids=frames['train'][spec['entity']].drop_duplicates().to_numpy()
    union=pd.Index(pd.concat([frames[s][spec['entity']] for s in SPLITS],ignore_index=True).drop_duplicates())
    # TRAIN实体先排，保持拟合人口明确；TEST这里只取ID和日期，不取标签。
    current_basis=None;old_keys=None;effective_keep=None;svdmeta=None;feature_hashes={};input_hashes={str(p.resolve()):sha(p) for p in split_paths.values()}
    jobs=[];feature_arrays={}
    for split in SPLITS:
        # 统一三图口径：每个 split 一张图，cutoff 见 resolve_cutoffs。
        # F1 不再按比赛日期逐场建图 —— 同一实体不同预测时点的结构特征来自同一快照，
        # 差异只由 time8 承载；这既消除 split 内未来泄漏，也把 21 张图降到 3 张。
        jobs.append((split,split,stamp(CONFIG['cutoffs'][split])//10**9,np.arange(len(frames[split]))))
    graph_schedule=[]
    for split,job,cutoff,query_rows in jobs:
        guard.started=time.monotonic()
        print('BUILD',job,pd.Timestamp(cutoff,unit='s',tz='UTC').isoformat(),flush=True)
        past,raw_hashes=build_frames(dataset,cutoff,guard,target);input_hashes.update(raw_hashes)
        a,indexes,offsets,keys=build_adjacency(past,schema,cutoff,guard)
        # T = A diag(1/列和)：列随机。于是 1^T T = 1^T，C=sum_d T^d 的每一列列和都等于 k，
        # 列边际是解析常数，不需要跑 k 次全图稀疏传播。
        colsum=np.asarray(a.sum(0),np.float64).ravel()
        inv_col=np.divide(1.,colsum,out=np.zeros_like(colsum),where=colsum>0)
        t=(a@sp.diags(inv_col)).tocsr()
        # 活跃列 = 列和>0 的节点数；列随机下 c_v 恒等于 k，所以只要这个计数。
        n_active=int(np.count_nonzero(colsum>0))
        ck_mass=float(CONFIG['k'])*float(n_active)
        records=[];column_seen=np.zeros(t.shape[1],bool);stored_nnz=0;blockdir=out/job;blockdir.mkdir()
        # 只算本 split 实际用到的目标实体行；列随机 T 下全图列边际恒为 k（解析得到），
        # 所以 log-lift 的数学口径不变，只是不再为 union 里其他 split 的实体白算。
        split_entities=frames[split].iloc[query_rows][spec['entity']].to_numpy()
        raw_pos=np.unique(indexes[target].get_indexer(split_entities))
        raw_pos=raw_pos[raw_pos>=0]
        nodes=raw_pos+offsets[target]
        node_entities=indexes[target][raw_pos] if len(raw_pos) else np.empty(0)
        assert len(nodes)>0,('本 split 没有任何目标实体',split)
        begin=0
        block_rows=CONFIG['assoc_batch_rows']
        while begin<len(nodes):
            end=min(begin+block_rows,len(nodes))
            try:
                p=assoc_rows(t,nodes[begin:end],CONFIG['k'],block_rows,n_active,guard).astype(np.float32)
            except (RuntimeError, AssertionError) as error:
                if end-begin<=1 or 'NNZ limit' not in str(error):
                    raise
                block_rows=max(1,(end-begin)//2)
                continue
            p.eliminate_zeros()
            next_nnz=stored_nnz+int(p.nnz)
            check_stored_assoc_nnz(next_nnz,CONFIG['max_assoc_nnz'],split)
            cols,ix=np.unique(p.indices,return_inverse=True);path=blockdir/('ASSOC_'+str(begin)+'.npz')
            np.savez_compressed(path,data=p.data,indices=ix.astype(np.int32),indptr=p.indptr,cols=cols)
            records.append(dict(start=begin,end=end,path=str(path.resolve()),nnz=p.nnz));column_seen[cols]=True
            stored_nnz=next_nnz;guard.check()
            begin=end
        print('STORED_ASSOC',split,'nnz',stored_nnz,'aggregate_limit',CONFIG['max_assoc_nnz'],
            'batch_limit',guard.config['resources']['max_assoc_batch_nnz'],flush=True)
        columns=np.flatnonzero(column_seen);del column_seen
        if split=='train':
            # 压缩纯零列再做精确 Lanczos SVD，不剪掉任何正共现。
            for rec in records:
                with np.load(rec['path']) as z:data=z['data'];ind=z['indices'];ptr=z['indptr'];cols=z['cols']
                targetpath=Path(rec['path']).with_name('compact_'+Path(rec['path']).name)
                np.savez_compressed(targetpath,data=data,indices=ind,indptr=ptr,cols=np.searchsorted(columns,cols))
                # Remove only this new run's superseded scratch file (not prior runs/cache).
                Path(rec['path']).unlink();rec['path']=str(targetpath)
            mask=np.isin(np.asarray(node_entities),np.asarray(fit_ids))
            store=BlockStore(records,len(nodes),len(columns),guard);_unused_embedding,svdmeta=training_svd(store,np.asarray(mask),CONFIG['svd_dim'],CONFIG['seed'],CONFIG['keep_dims'])
            current_basis=store.components;singular=store.singular.astype(np.float32);old_keys={keys[col]:i for i,col in enumerate(columns)}
            # Kaiser 截断后的实际维度 = #{lambda>1}（上限 svd_dim）。写进独立的
            # keep_dims，不改写 svd_dim，这样 raw_plan.json 里的 fit_rank 仍然记录
            # 用户请求的维度，两者可区分。
            # 用局部变量记录实际保留维度，不回写 CONFIG['keep_dims']：
            # 否则 resume 时 portable_config 会把这个整数当作用户请求值继承给后续任务。
            effective_keep=int(len(singular))
            feature_arrays={s:np.zeros((len(frames[s]),effective_keep),np.float32) for s in SPLITS}
            np.savez(out/'TRAIN_basis.npz',left_weights_path=np.asarray(str(Path(CONFIG['streamed_work_dir'])/'left_weights.npy')),singular=singular)
            save(out/'TRAIN_context_keys.json',[keys[col] for col in columns])
            # 记录恢复后的raw列，供TRAIN和未来图统一投影。
            for rec in records:rec['compact_train']=True
        assert effective_keep is not None,'TRAIN 必须先建基（当前 job=%s）'%job
        z_local=np.zeros((len(nodes),effective_keep),np.float32)
        for rec in records:
            with np.load(rec['path']) as block:p=sp.csr_matrix((block['data'],block['indices'],block['indptr']),shape=(rec['end']-rec['start'],len(block['cols'])));cols=block['cols']
            if split=='train':mapped=cols;known=np.ones(len(cols),bool)
            else:mapped=np.array([old_keys.get(keys[col],-1) for col in cols]);known=mapped>=0
            if known.any():z_local[rec['start']:rec['end']]=current_basis.project(p,mapped,known)
            guard.check()
        z_local*=np.maximum(np.asarray(singular,np.float32),np.finfo(np.float32).tiny)[None,:]**np.float32(CONFIG['svd_power']-1.)
        z=np.zeros((len(union),effective_keep),np.float32)
        upos=union.get_indexer(node_entities);okpos=upos>=0
        if okpos.any():z[upos[okpos]]=z_local[okpos]
        # 原表示公式固定保留，不另设一个未经讨论的归一化开关。
        norm=np.linalg.norm(z,axis=1,keepdims=True);z=np.divide(z,np.sqrt(norm),out=np.zeros_like(z),where=norm>1e-12)
        query_entities=frames[split].iloc[query_rows][spec['entity']]
        feature_arrays[split][query_rows]=z[union.get_indexer(query_entities)]
        graph_record=dict(split=split,job=job,cutoff=pd.Timestamp(cutoff,unit='s',tz='UTC').isoformat(),
            query_rows=len(query_rows),nodes=a.shape[0],nnz=a.nnz,full_raw_Ck_mass=ck_mass,no_I=True,
            column_stochastic=True,active_columns=n_active,assoc_device=CONFIG['device'],
            no_positive_C_pruning=True,common_TRAIN_basis=True)
        graph_schedule.append(graph_record);save(out/(job+'_graph.json'),graph_record)
        # The one persistent CUDA adjacency tensor is graph-scoped; later snapshots must
        # not retain all old graph copies in both host RAM and device VRAM.
        _CUDA_SPARSE_CACHE.clear()
        del a,t,past,keys,indexes,offsets,nodes,z
        if split=='train':del store
    if current_basis is not None and hasattr(current_basis,'close'):current_basis.close()
    for split in SPLITS:
        path=out/(split+'_features.npy');np.save(path,feature_arrays[split]);feature_hashes[str(path.resolve())]=sha(path)
        save(out/(split+'_query.json'),dict(query_sha256=row_hash(frames[split],spec),rows=len(frames[split])))
    scientific=dict(half_life_days=CONFIG['half_life_days'],k=CONFIG['k'],fit_rank=CONFIG['svd_dim'],keep_dims=effective_keep,requested_keep_dims=CONFIG['keep_dims'],svd_seed=CONFIG['seed'],power=CONFIG['svd_power'],halfnorm=True)
    save(out/'raw_plan.json',dict(config=dict(splits={s:str(p.resolve()) for s,p in split_paths.items()},cutoffs=CONFIG['cutoffs']),
        graph_schedule=graph_schedule,scientific=scientific,svd=svdmeta,input_hashes=input_hashes,source_sha256=sha(SOURCE),
        training_rows_filtered_by_date=False,TRAIN_graph_may_postdate_earlier_TRAIN_queries=True,
        historical_best_raw_reproduction_verified=False,feature_layout='structure_assoc'))
    save(out/'complete.json',dict(source_sha256=sha(SOURCE),files=feature_hashes|{str((out/n).resolve()):sha(out/n) for n in ['raw_plan.json','train_query.json','val_query.json','test_query.json']},TEST_targets_read=False))
    return out

def apply_overrides(overrides):
    for item in overrides:
        assert '=' in item,'--set格式必须为键=值'
        key,value=item.split('=',1);parts=key.split('.');node=CONFIG
        for part in parts[:-1]:
            assert part in node and isinstance(node[part],dict),f'未知配置路径: {key}'
            node=node[part]
        assert parts[-1] in node,f'未知参数: {key}'
        try:value=json.loads(value)
        except json.JSONDecodeError:pass
        node[parts[-1]]=value

def select_task(task,overrides=()):
    assert task in TASKS,task
    CONFIG['dataset'],CONFIG['task']=task.split('/')
    CONFIG['keep_dims']=None
    CONFIG.update(copy.deepcopy(CONFIG['task_parameters'][task]))
    # --set覆盖已选任务的默认值；直接改代码则改顶部task_parameters对应那一行。
    apply_overrides(overrides)
    validate_config()

def resolve_cutoffs():
    """每个 split 一张图，cutoff 取"预测该 split 时可用的最后时点"。

    TRAIN 用该 split 的最大查询日期（训练期标签全部可见，用满历史）；
    VAL / TEST 用该 split 的**最小**查询日期 —— 等价于官方 split 边界，
    保证 split 内任何一行都不会看到同 split 里更晚的记录，消除未来泄漏。
    （原先 F1 是"每场比赛一张图"，VAL/TEST 会建 21 张；改用统一的三图口径。）
    """
    if CONFIG['cutoffs'] is not None:return
    result={};spec=TASKS[CONFIG['dataset']+'/'+CONFIG['task']]
    for split in SPLITS:
        path=Path(CONFIG['data_root'])/CONFIG['dataset']/'tasks'/CONFIG['task']/(split+'.parquet')
        chosen=None
        for batch in pq.ParquetFile(path).iter_batches(batch_size=CONFIG['read_batch_rows'],columns=[spec['clock']]):
            dates=pd.to_datetime(batch.column(0).to_pandas(),utc=True)
            assert dates.notna().all(),'查询日期缺失，不猜测截止日'
            value=dates.max() if split=='train' else dates.min()
            if chosen is None:chosen=value
            elif split=='train':chosen=max(chosen,value)
            else:chosen=min(chosen,value)
        assert chosen is not None,('官方划分为空',split)
        result[split]=chosen.isoformat()
    CONFIG['cutoffs']=result



def validate_config():
    assert CONFIG['dataset']+'/'+CONFIG['task'] in TASKS
    assert CONFIG['calculation'] in ('full','latest')
    assert CONFIG['half_life_days']>0 and CONFIG['k']>=1
    assert CONFIG['k']>=2,'k=1 会让 ASSOC 行两两正交、Gram 退化成单位阵、所有奇异值都是 1，'\
        '此时 SVD 基不唯一，分数属于实现而非方法；请把该任务的 k 设为 >=2'
    assert CONFIG['svd_dim']>=1
    assert CONFIG['keep_dims'] is None or (isinstance(CONFIG['keep_dims'],int) and 1<=CONFIG['keep_dims']<=CONFIG['svd_dim']),\
        'keep_dims 必须为 None 或 1..svd_dim 的整数（要更大维度请同步调大 svd_dim）'
    if CONFIG['cutoffs'] is not None:
        assert set(CONFIG['cutoffs'])==set(SPLITS) and stamp(CONFIG['cutoffs']['train'])<=stamp(CONFIG['cutoffs']['val'])<=stamp(CONFIG['cutoffs']['test']),'cutoff 必须单调不减：train<=val<=test（允许相等，避免官方划分边界同日时误报）'
    assert CONFIG['device'] in ('cpu','cuda')
    assert CONFIG['max_assoc_nnz']>=0 and CONFIG.get('max_assoc_batch_nnz',0)>=0


def estimate_task_memory(task,requested_rank):
    dataset,name=task.split('/');schema=association.SCHEMAS[dataset];root=Path(DATA_ROOT)/dataset
    rows={table:pq.ParquetFile(root/'db'/(table+'.parquet')).metadata.num_rows for table in schema}
    nodes=sum(rows.values())
    upper=sum(rows[table]*len(schema[table][2])*2 for table in schema)
    split_rows={split:pq.ParquetFile(root/'tasks'/name/(split+'.parquet')).metadata.num_rows for split in SPLITS}
    adjacency_working=upper*(2*4+4)*2
    svd_working=split_rows['train']*requested_rank*8*4
    feature_working=sum(split_rows.values())*(requested_rank+18)*4
    peak_estimate=GIB+1.5*adjacency_working+svd_working+feature_working
    memory=psutil.virtual_memory();available=memory.available;total=memory.total
    effective_reserve=min(RESERVE_RAM_GIB,max(2.,total/GIB*.15))
    effective_cap=min(RSS_CAP_GIB,total/GIB-effective_reserve)
    gpu_graph=upper*(2*8+4)/GIB
    if torch.cuda.is_available():
        prop=torch.cuda.get_device_properties(0);gpu_name=prop.name;gpu_total=prop.total_memory/GIB
        gpu_free=torch.cuda.mem_get_info()[0]/GIB
    else:
        gpu_name='unavailable';gpu_total=0.;gpu_free=0.
    gpu_safe=max(0.,min(gpu_total*.75,gpu_free-1.0))
    gpu_core=2*gpu_graph+2.0 if torch.cuda.is_available() else 0.
    gpu_batch=1
    for candidate in (1,2,4,8,16,32,64,128,256,512):
        if gpu_core+candidate*.02<=gpu_safe:gpu_batch=candidate
    gpu_estimate=max(gpu_core+gpu_batch*.02,3.0) if torch.cuda.is_available() else 0.
    return {'task':task,'nodes':nodes,'upper_edges':upper,'train_rows':split_rows['train'],
            'requested_rank':requested_rank,'adjacency_working_gib':adjacency_working/GIB,
            'svd_working_gib':svd_working/GIB,'feature_working_gib':feature_working/GIB,
            'estimated_peak_gib':peak_estimate/GIB,'rss_cap_gib':RSS_CAP_GIB,'effective_rss_cap_gib':effective_cap,
            'host_total_gib':total/GIB,'effective_reserve_gib':effective_reserve,
            'available_now_gib':available/GIB,'safe_available_gib':max(0.,available/GIB-effective_reserve),
            'graph_device_request':GRAPH_DEVICE,'train_device_request':TRAIN_DEVICE,
            'gpu_name':gpu_name,'gpu_total_gib':gpu_total,'gpu_free_gib':gpu_free,'gpu_safe_gib':gpu_safe,
            'estimated_cuda_peak_gib':gpu_estimate,'suggested_cuda_batch':gpu_batch,
            'assoc_batch_rows':ASSOC_BATCH_ROWS}


def resolve_assoc_batch_nnz_limit():
    """RAM-derived limit for in-memory batches, never for disk-backed aggregate NNZ."""
    memory=psutil.virtual_memory();total=memory.total/GIB;available=memory.available/GIB
    reserve=min(RESERVE_RAM_GIB,max(2.,total*.15))
    cap=min(RSS_CAP_GIB,total-reserve)
    usable=max(0.,min(cap,available-reserve)*.70)
    return int(min(10_000_000_000,max(100_000_000,usable*GIB/12.0)))

import torch
association = sys.modules[__name__]
''' + "'''" + r'''

def get_graph():
    name = '_relbench_v1_standalone_structure'
    if name not in sys.modules:
        module = types.ModuleType(name)
        module.__file__ = __file__
        module.__dict__.update(GPU_MATH)
        sys.modules[name] = module
        try:
            exec(compile(GRAPH_SOURCE, '<archived_structural_assoc>', 'exec'), module.__dict__)
            module.exact_top_svd = cuda_exact_top_svd
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name]


def classifier_structure(raw, rank, width):
    """Recover the original amplitude, truncate, then apply the classifier's halfnorm."""
    data = np.asarray(raw[:, :rank], dtype=np.float32)
    recovered = data[:, :width] * np.linalg.norm(data, axis=1, keepdims=True)
    norm = np.linalg.norm(recovered, axis=1, keepdims=True)
    return np.divide(recovered, np.sqrt(norm), out=np.zeros_like(recovered), where=norm > 1e-12)


def legacy_structure_fit(store, train_mask, rank, seed, keep_limit=None):
    """Original implicit projection for the four archives built before tiled right bases."""
    from scipy import sparse
    from scipy.sparse.linalg import LinearOperator, eigsh
    train_blocks = []
    for record in store.records:
        mask = train_mask[record['start']:record['end']]
        with np.load(record['path']) as a:
            block = sparse.csr_matrix((a['data'], a['cols'][a['indices']], a['indptr']),
                                      shape=(len(mask), store.shape[1]))
            train_blocks.append(block[mask])
    train = sparse.vstack(train_blocks,format='csr')
    train_blocks.clear()
    rows, cols = train.shape
    k = min(rank, rows, cols)
    if k == rows:
        gram = cuda_dense_right_gram((train.T.tocsr(),), rows)
        values, vectors = cuda_dense_eigh(gram)
    else:
        gpu_train = CudaCSR(train, np.float64)

        def gram_dot(x):
            return gpu_train.gram(x, left=True)
        op = LinearOperator((rows, rows), matvec=gram_dot, dtype=np.float64)
        values, vectors = eigsh(op, k=k, which='LM', tol=1e-10,
                                ncv=min(rows,max(2*k+1,20)),v0=np.random.default_rng(seed).standard_normal(rows))
    order = np.argsort(values)[::-1]
    sigma = np.sqrt(np.maximum(values[order], 0.0))
    keep = np.flatnonzero(sigma > max(sigma[0]*1e-12, 1e-12))[:keep_limit]
    weights = vectors[:,order[keep]] / sigma[keep]
    sigma = sigma[keep]
    del vectors
    if k != rows:
        del op, gpu_train
    col_train = train.tocsc()
    maxabs, sign = np.zeros(len(sigma)), np.ones(len(sigma))
    for j in range(0,cols,4096):
        tile = cuda_spmm(col_train[:,j:j+4096],weights,transpose=True)
        arg = np.argmax(abs(tile),axis=0)
        extrema = tile[arg,np.arange(len(sigma))]
        mask = abs(extrema)>maxabs
        maxabs[mask], sign[mask] = abs(extrema[mask]), np.sign(extrema[mask])
    weights *= sign

    class ImplicitProjection:
        def project(self, query, columns, known):
            selected = np.flatnonzero(known)
            result = np.zeros((query.shape[0],len(sigma)), np.float64)
            for j in range(0,len(selected),4096):
                ix = selected[j:j+4096]
                overlap = query[:,ix] @ col_train[:,columns[ix]].T
                result += cuda_spmm(overlap,weights)
            return result.astype(np.float32)

    store.components = ImplicitProjection()
    store.singular = sigma.astype(np.float32)
    return None, {'svd_method':'implicit right basis','effective_rank':len(sigma)}


def build_structure(task, data_root, output_dir, *, verify_local=False, device_request='auto', gpu_batch_rows=512):
    """Build in the supplied task tables' native row order. Archive checks are opt-in."""
    import tempfile
    graph = get_graph()
    data_root, output_dir = Path(data_root), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    recipe = STRUCTURE_RECIPES[task]
    cfg = recipe['spec']
    graph.DATA_ROOT = data_root
    device = ('cuda' if graph.torch.cuda.is_available() else 'cpu') if device_request=='auto' else device_request
    if device=='cuda' and not graph.torch.cuda.is_available():
        raise RuntimeError('Structural ASSOC requires a visible CUDA GPU')
    if device=='cuda':
        print(f'[{task}] Structural ASSOC on CUDA (initial batch cap: {gpu_batch_rows})',flush=True)
    target = MEMORY_TARGET_VALUE()
    graph.RSS_CAP_GIB = 150 if target is None else graph.psutil.virtual_memory().total / 2**30 * target
    graph.GRAPH_DEVICE = device
    graph.select_task(task)
    if not hasattr(graph, '_tiled_training_svd'):
        graph._tiled_training_svd = graph.training_svd
    implicit = task.startswith('rel-f1/') or task in ('rel-avito/user-visits','rel-trial/study-outcome')
    graph.training_svd = legacy_structure_fit if implicit else graph._tiled_training_svd
    memory = graph.estimate_task_memory(task, cfg['fit_rank'])
    paths = {s: output_dir / f'structure_{s}.npy' for s in graph.SPLITS}
    with tempfile.TemporaryDirectory(prefix='structure_build_', dir=output_dir) as tmp:
        scratch = Path(tmp)
        graph.CONFIG.update(data_root=str(data_root), device=device, threads=graph.SVD_THREADS,
                            half_life_days=cfg['half_life_days'], k=cfg['k'], svd_dim=cfg['fit_rank'],
                            keep_dims=cfg['requested_keep_dims'], seed=cfg['svd_seed'], svd_power=cfg['power'],
                            cutoffs=None, train_query_cutoff=None,
                            reserve_ram_gib=float(__import__('os').environ['RELCSP_RESERVE_RAM_GIB']) if 'RELCSP_RESERVE_RAM_GIB' in __import__('os').environ else memory['effective_reserve_gib'],
                            disk_reserve_gib=float(__import__('os').environ['RELCSP_DISK_RESERVE_GIB']) if 'RELCSP_DISK_RESERVE_GIB' in __import__('os').environ else graph.CONFIG.get('disk_reserve_gib', 20.0),
                            rss_cap_gib=memory['effective_rss_cap_gib'],
                            assoc_batch_rows=max(512, gpu_batch_rows), cuda_assoc_batch_rows=gpu_batch_rows, require_cuda=device_request=='cuda',
                            # Server jobs may run unattended past the historical workstation deadline.
                            # RAM and actual free disk checks still apply to every batch/spill.
                            stage_seconds=float('inf'), total_seconds=float('inf'),
                            max_assoc_nnz=0, svd_tolerance=graph.SVD_TOLERANCE,
                            streamed_work_dir=str(scratch / 'solver'))
        graph.resolve_cutoffs()
        graph.validate_config()
        try:
            with threadpool_limits(limits=graph.SVD_THREADS):
                graph.build_all_features(scratch / 'raw')
            raw_root = scratch / 'raw'
            plan = json.loads((raw_root / 'raw_plan.json').read_text(encoding='utf-8'))
            if verify_local and (plan['scientific'] != cfg or plan['config']['cutoffs'] != recipe['cutoffs']):
                raise ValueError(f'{task}: reconstructed graph rank/config differs: {plan["scientific"]} vs {cfg}')
            rank = plan['scientific']['keep_dims']
            out_width = min(recipe['width'], rank)
            train_stat = json.loads((raw_root / 'train_graph.json').read_text(encoding='utf-8'))
            manifest = {'task':task,'source_order':'input parquet','cutoffs':plan['config']['cutoffs'],
                        'rank':rank,'classifier_width':out_width,'graph_device':device,
                        'cuda_assoc_initial_batch_rows':gpu_batch_rows if device=='cuda' else None,
                        'train_vocab_cols':int(plan.get('svd',{}).get('cols', train_stat.get('active_columns', 0))),
                        'n_fit':int(plan.get('svd',{}).get('rows', 0)),'splits':{}}
            for split in graph.SPLITS:
                query = json.loads((raw_root / f'{split}_query.json').read_text(encoding='utf-8'))
                stat = json.loads((raw_root / f'{split}_graph.json').read_text(encoding='utf-8'))
                if verify_local and (query != recipe['queries'][split] or
                                     (stat['nodes'], stat['nnz']) != recipe['nodes_nnz'][split]):
                    raise ValueError(f'{task}/{split}: data/query order or structural graph topology differs from local archive.')
                manifest['splits'][split] = {**query,'nodes':stat['nodes'],'nnz':stat['nnz']}
                source = np.load(raw_root / f'{split}_features.npy', mmap_mode='r', allow_pickle=False)
                if source.shape != (query['rows'],rank):
                    raise ValueError(f'{task}/{split}: structural matrix disagrees with split dimensions.')
                dest = np.lib.format.open_memmap(scratch / paths[split].name, mode='w+',
                                                 dtype=np.float32, shape=(len(source),out_width))
                for begin in range(0,len(source),65536):
                    chunk = slice(begin,begin+65536)
                    dest[chunk] = classifier_structure(source[chunk],rank,out_width)
                del source, dest
            for file in paths.values():
                (scratch / file.name).replace(file)
            receipt = scratch / 'structure_receipt.json'
            receipt.write_text(json.dumps(manifest,indent=2),encoding='utf8')
            receipt.replace(output_dir / receipt.name)
        finally:
            graph._CUDA_SPARSE_CACHE.clear()
            if device == 'cuda':
                graph.torch.cuda.empty_cache()
    return paths
''')

register_source("server_port_numeric_time", r'''"""Exact archival query-date numeric and binned Plan A ASSOC over RelBench v1 Parquet tables."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.types as types
from scipy import sparse
from scipy.sparse.linalg import svds
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits



QUANTILES = (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875)


def fit_token_edges(db, field):
    quantiles = ", ".join(map(str, QUANTILES))
    sql = f"""
        SELECT approx_count_distinct(v), min(v), max(v), quantile_cont(v,[{quantiles}])
        FROM (SELECT {field} AS v FROM history WHERE observed_at < train_cutoff)
        WHERE isfinite(v)
    """
    approx_unique, low, high, quantile_edges = db.execute(sql).fetchone()
    if low is None:
        return None
    if low == high:
        return []
    if approx_unique <= 16:
        unique_rows = db.execute(f"""
            SELECT DISTINCT {field} FROM history WHERE observed_at < train_cutoff AND isfinite({field})
            ORDER BY {field} LIMIT 17
        """).fetchall()
        if len(unique_rows) <= 16:
            values = [row[0] for row in unique_rows]
            return [(a + b) / 2 for a, b in zip(values, values[1:])]
    edges = sorted({float(v) for v in quantile_edges if v < high})
    return edges or [float(low)]


@dataclass(frozen=True)
class Source:
    table: str
    relation: str
    alias: str
    entity: str
    observed: str | None
    root_key: str | None = None


CATEGORY_CODES = {
    ("rel-f1", "results"): {"constructorId", "number", "statusId"},
    ("rel-f1", "qualifying"): {"constructorId", "number"},
    ("rel-f1", "races"): {"circuitId"},
    ("rel-avito", "UserInfo"): {"UserAgentID", "UserAgentOSID", "UserDeviceID", "UserAgentFamilyID"},
    ("rel-avito", "SearchInfo"): {"IPID", "LocationID", "CategoryID", "IsUserLoggedOn"},
    ("rel-avito", "VisitStream"): {"IPID"},
    ("rel-avito", "PhoneRequestsStream"): {"IPID"},
    ("rel-avito", "AdsInfo"): {"LocationID", "CategoryID", "IsContext"},
    ("rel-avito", "Category"): {"Level", "ParentCategoryID", "SubcategoryID"},
    ("rel-stack", "posts"): {"PostTypeId"},
    ("rel-stack", "postHistory"): {"PostHistoryTypeId"},
    ("rel-stack", "votes"): {"VoteTypeId"},
    ("rel-stack", "badges"): {"Class"},
    ("rel-hm", "transactions"): {"sales_channel_id"},
}


def existing_sources(association, dataset, task):
    schema = association.SCHEMAS[dataset]
    target = association.TASKS[f"{dataset}/{task}"]["table"]
    pk, timestamp, _ = schema[target]
    direct = [Source(target, f"{sql_name(target)} e", "e", f"e.{sql_name(pk)}",
                     f"e.{sql_name(timestamp)}" if timestamp else None)]
    excluded = {}
    for table, (_, clock, refs) in schema.items():
        links = [key for key, parent in refs.items() if parent == target]
        if not links:
            continue
        direct.extend(Source(table, f"{sql_name(table)} e", "e", f"e.{sql_name(key)}",
                             f"e.{sql_name(clock)}" if clock else None, key) for key in links)
    return (direct, []), (), excluded


def field_specs(association, dataset, source, files):
    pk, clock, refs = association.SCHEMAS[dataset][source.table]
    codes = CATEGORY_CODES.get((dataset, source.table), set())
    fields, skipped = {}, {}
    for field in pq.read_schema(files[source.table]):
        name, dtype = field.name, field.type
        if name in association.CONFIG["forbidden_graph_fields"]:
            skipped[name] = "Target or prohibited field"
        elif name in {pk, clock, source.root_key, "Unnamed: 0", "RevisionGUID"}:
            skipped[name] = "Key, timestamp or row identifier"
        elif name in set(refs) - codes:
            skipped[name] = "Relationship key"
        else:
            expression = f"{source.alias}.{sql_name(name)}"
            if types.is_list(dtype) or types.is_large_list(dtype):
                fields[name] = ("list", expression)
            elif (name in codes or types.is_string(dtype) or types.is_large_string(dtype)
                  or types.is_boolean(dtype) or types.is_dictionary(dtype)
                  or (dataset == "rel-hm" and source.table == "article" and name.endswith(("_no", "_id", "_code")))):
                fields[name] = ("categorical", expression)
            elif types.is_integer(dtype) or types.is_floating(dtype) or types.is_decimal(dtype):
                fields[name] = ("numeric", expression)
            elif types.is_timestamp(dtype) or types.is_date(dtype):
                fields[name] = ("numeric", f"epoch({expression})")
            else:
                raise ValueError((source.table, name, str(dtype)))
    return fields, skipped


def exact_top_svd(matrix, rank, seed=42, tolerance=1e-10):
    P=matrix.astype(np.float64,copy=True)
    small=min(P.shape)
    if rank < 1 or rank >= small:raise ValueError(('Invalid SVD rank',P.shape,rank))
    v0=np.random.default_rng(seed).standard_normal(small)
    u,s,vh=svds(P,k=rank,which='LM',tol=tolerance,v0=v0,return_singular_vectors=True)
    order=np.argsort(s)[::-1];s=s[order];u=u[:,order];v=vh[order,:].T
    scale=max(float(s[0]),np.finfo(np.float64).tiny)
    res_left=np.linalg.norm(P@v-u*s[None,:],axis=0)/scale
    res_right=np.linalg.norm(P.T@u-v*s[None,:],axis=0)/scale
    orth_u=np.linalg.norm(u.T@u-np.eye(rank),ord=2)
    orth_v=np.linalg.norm(v.T@v-np.eye(rank),ord=2)
    residual=float(max(res_left.max(),res_right.max(),orth_u,orth_v))
    if not np.isfinite(residual) or residual>1e-7:raise ArithmeticError(('SVD verification failed',residual))
    maxpos=np.argmax(np.abs(v),axis=0)
    signs=np.where(v[maxpos,np.arange(rank)]<0,-1.,1.)
    v*=signs[None,:]
    return v.astype(np.float32),s.astype(np.float32),{'solver':'scipy.sparse.linalg.svds/ARPACK','solver_tolerance':tolerance,'seed':seed,'relative_residual_max':residual,'left_residuals':res_left.tolist(),'right_residuals':res_right.tolist(),'orthogonality_u':float(orth_u),'orthogonality_v':float(orth_v),'matrix_shape':list(P.shape),'matrix_nnz':int(P.nnz)}


def snapshot_assoc(counts, column_mass, row_snapshot):
    row_mass = np.asarray(counts.sum(axis=1, dtype=np.float64)).ravel()
    global_mass = column_mass.sum(axis=1)
    result = counts.tocoo(copy=True)
    snapshots = row_snapshot[result.row]
    denominator = row_mass[result.row] * column_mass[snapshots, result.col]
    assert np.all(denominator > 0), "A query edge is missing from its visible snapshot"
    result.data = cuda_positive_log_lift(result.data, global_mass[snapshots], denominator).astype(np.float32)
    result = result.tocsr()
    result.eliminate_zeros()
    return result


def event(table, actor, clock):
    return f"SELECT {actor} AS entity, {clock} AS available_at FROM {table}"


STACK_LINKS = """
    SELECT c.UserId AS entity, c.PostId AS context, GREATEST(c.CreationDate,p.CreationDate) AS available_at
    FROM comments c JOIN posts p ON p.Id=c.PostId
    WHERE c.CreationDate IS NOT NULL AND p.CreationDate IS NOT NULL
    UNION ALL
    SELECT v.UserId, v.PostId, GREATEST(CAST(v.CreationDate AS DATE)+INTERVAL '1 day'-INTERVAL '1 microsecond',p.CreationDate)
    FROM votes v JOIN posts p ON p.Id=v.PostId
    WHERE v.CreationDate IS NOT NULL AND p.CreationDate IS NOT NULL
"""


AD_LINKS = """
    SELECT UserID AS entity, AdID AS context, ViewDate AS available_at FROM VisitStream
    UNION ALL SELECT UserID, AdID, PhoneRequestDate FROM PhoneRequestsStream
"""


def source_spec(task):
    dataset, name = task.split("/")
    if dataset == "rel-f1":
        tables = ("results", "qualifying", "standings")
        channels = {t: event(t, "driverId", "date") for t in tables}
        links = "SELECT driverId AS entity, constructorId AS context, date AS available_at FROM results"
        return tables, channels, links, None
    if dataset == "rel-event":
        # Use the database clock, without inferring an RSVP response time.
        tables = ("events", "event_interest", "event_attendees")
        channels = {"organized": event("events", "user_id", "start_time"),
                    "expressed_interest": event("event_interest", '"user"', '"timestamp"'),
                    "attendance": event("event_attendees", "user_id", "start_time")}
        return tables, channels, None, None
    if dataset == "rel-trial":
        tables = ("conditions_studies", "facilities_studies", "interventions_studies",
                  "outcomes", "sponsors_studies", "outcome_analyses", "drop_withdrawals", "reported_event_totals")
        return tables, {t:event(t, "nct_id", '"date"') for t in tables}, None, None
    if dataset == "rel-avito":
        tables = ("SearchInfo", "VisitStream", "PhoneRequestsStream")
        channels = {"search": event("SearchInfo", "UserID", "SearchDate"),
                    "visit": event("VisitStream", "UserID", "ViewDate"),
                    "phone": event("PhoneRequestsStream", "UserID", "PhoneRequestDate")}
        return tables, channels, AD_LINKS, None
    if dataset == "rel-stack":
        tables = ("posts", "comments", "postHistory", "votes", "badges")
        channels = {
            "question": event("posts", "OwnerUserId", "CreationDate") + " WHERE PostTypeId=1",
            "answer": event("posts", "OwnerUserId", "CreationDate") + " WHERE PostTypeId=2",
            "comment": event("comments", "UserId", "CreationDate"),
            "edit_history": event('"postHistory"', "UserId", "CreationDate"),
            "received_vote": event("votes v JOIN posts p ON p.Id=v.PostId", "p.OwnerUserId",
                                   "GREATEST(CAST(v.CreationDate AS DATE)+INTERVAL '1 day'-INTERVAL '1 microsecond',p.CreationDate)")
                             + " WHERE v.CreationDate IS NOT NULL AND p.CreationDate IS NOT NULL",
            "badge": event("badges", "UserId", "Date"),
        }
        return tables, channels, STACK_LINKS, None
    if dataset == "rel-hm":
        channels = {f"sales_channel_{c}": event("transactions", "customer_id", "t_dat") + f" WHERE sales_channel_id={c}"
                    for c in (1, 2)}
        links = "SELECT customer_id AS entity, article_id AS context, t_dat AS available_at FROM transactions"
        return ("transactions",), channels, links, None
    if dataset == "rel-amazon":
        actor, other = ("customer_id", "product_id") if name == "user-churn" else ("product_id", "customer_id")
        channels = {n: event("review", actor, "review_time") + f" WHERE {predicate}" for n, predicate in (
            ("low_rating", "rating IN (1,2)"), ("neutral_rating", "rating=3"), ("high_rating", "rating IN (4,5)"))}
        links = f"SELECT {actor} AS entity, {other} AS context, review_time AS available_at FROM review"
        return ("review",), channels, links, None
    raise ValueError(task)


WIDTH = 10


SECONDS_PER_DAY = 86400


ADDITIONAL_CATEGORY_CODES = {
    ("rel-stack", "users"): {"AccountId"},
    ("rel-hm", "customer"): {"FN", "Active", "postal_code", "club_member_status", "fashion_news_frequency"},
    ("rel-avito", "Location"): {"Level", "RegionID", "CityID"},
    ("rel-avito", "SearchStream"): {"ObjectType"},
    ("rel-stack", "postLinks"): {"LinkTypeId"},
}


@dataclass(frozen=True)
class AttributeRoute:
    table: str
    relation: str
    entity: str
    cutoffs: tuple
    decay_at: str | None
    root_key: str | None = None
    depth: int = 0

    @property
    def alias(self):
        return "e"


def make_route(schema, anchor, target_key, parents=()):
    """Follow many-to-one foreign keys with the final attribute source aliased e."""
    tables = (anchor, *(parent for _, parent in parents))
    aliases = (*[f"s{i}" for i in range(len(tables) - 1)], "e")
    relation = f"{sql_name(anchor)} {aliases[0]}"
    for i, (fk, parent) in enumerate(parents):
        pk = schema[parent][0]
        relation += (f" JOIN {sql_name(parent)} {aliases[i+1]}"
                     f" ON {aliases[i]}.{sql_name(fk)} = {aliases[i+1]}.{sql_name(pk)}")
    clocks = tuple(f"{a}.{sql_name(schema[table][1])}" for a, table in zip(aliases, tables) if schema[table][1])
    anchor_clock = schema[anchor][1]
    return AttributeRoute(tables[-1], relation, f"{aliases[0]}.{sql_name(target_key)}", clocks,
                          f"{aliases[0]}.{sql_name(anchor_clock)}" if anchor_clock else None,
                          target_key if not parents else None, len(parents))


def sql_name(name):
    return '"' + name.replace('"', '""') + '"'


def snapshots_db(data_root, dataset, tables, scratch):
    db = duckdb.connect(config={**duckdb_budget(4, "3GB"), "temp_directory": str(scratch)})
    for table in tables:
        db.read_parquet(str(data_root / dataset / "db" / f"{table}.parquet")).create_view(table)
    return db


def set_cutoff(db, cutoff):
    db.execute("SET VARIABLE snapshot = ?", [pd.Timestamp(cutoff).tz_localize(None).to_pydatetime()])


def causal_filter(clock, alias):
    return f"{alias}.{sql_name(clock)} < getvariable('snapshot')" if clock else "TRUE"


def fit_projection(assoc, exact_top_svd, *, legacy_attribute=False, width=WIDTH):
    rank = min(width, min(assoc.shape) - 1)
    if rank <= 0 or not assoc.nnz:
        return None, {"rank": 0, "matrix_shape": list(assoc.shape)}
    basis, singular, metadata = exact_top_svd(assoc, rank, seed=42, tolerance=1e-10)
    weights = np.maximum(singular, np.float32(1e-12)) ** np.float32(-0.2)
    values = cuda_spmm(assoc, basis)
    if legacy_attribute:
        std = values.std(axis=0)
        null = (~np.isfinite(std)) | (std <= max(float(std.max()) * 1e-12, 1e-15))
        basis[:, null] = 0
        values[:, null] = 0
    values *= weights
    scaler = StandardScaler().fit(values)
    mean = scaler.mean_.astype(np.float32)
    scale = scaler.scale_.astype(np.float32)
    if legacy_attribute:
        near = scale < np.float32(1e-4)
        basis[:, near] = 0
        mean[near], scale[near] = 0, 1
    return (basis, weights, mean, scale), {**metadata, "rank": rank, "singular_values": singular.tolist()}


def apply_projection(assoc, state, *, width=WIDTH):
    out = np.zeros((assoc.shape[0], width), dtype=np.float32)
    if state is not None:
        basis, weights, mean, scale = state
        out[:, :len(weights)] = (cuda_spmm(assoc, basis) * weights - mean) / scale
    return out


def bucket_sql(expression, edges):
    value = f"TRY_CAST({expression} AS DOUBLE)"
    cases = " ".join(f"WHEN {value} <= {edge:.17g} THEN {i}" for i, edge in enumerate(edges))
    bucket = f"CASE {cases} ELSE {len(edges)} END" if edges else "0"
    return f"CASE WHEN isfinite({value}) THEN ({bucket}) END"


def fit_bins(values, quantiles):
    values = values[np.isfinite(values)]
    unique = np.unique(values)
    if not unique.size:
        return None
    if unique.size <= 16:
        return ((unique[:-1] + unique[1:]) / 2).tolist()
    edges = sorted({float(x) for x in np.quantile(values, quantiles) if x < unique[-1]})
    return edges or [float(unique[0])]


def attribute_sources(reference, graph, dataset, name, data_root):
    task = f"{dataset}/{name}"
    schema = graph.SCHEMAS[dataset]
    root = graph.TASKS[task]["table"]
    pk, clock, outgoing = schema[root]
    if outgoing:
        raise ValueError(f"{task}: target has outgoing paths that require separate verification")
    files = {table: data_root / dataset / "db" / f"{table}.parquet" for table in schema}
    paths, _, excluded = reference.existing_sources(graph, dataset, name)
    direct = paths[0]
    path_map = defaultdict(list)
    root_times = (f"e.{sql_name(clock)}",) if clock else ()
    path_map[root].append(AttributeRoute(root, f"{sql_name(root)} e", f"e.{sql_name(pk)}", root_times, None))

    def add_ancestors(anchor, key, parent_path=()):
        route = make_route(schema, anchor, key, parent_path)
        path_map[route.table].append(route)
        # These are the two existing parent-enrichment passes. They add parent
        # context to each observed event, without traversing other users.
        if len(parent_path) == 2:
            return
        for fk, parent in schema[route.table][2].items():
            if parent == root or not schema[parent][0]:
                continue
            add_ancestors(anchor, key, (*parent_path, (fk, parent)))

    for source in direct:
        if source.table != root:
            add_ancestors(source.table, source.root_key)
    if dataset == "rel-avito":
        # Both the search and the historical impression must precede the query.
        relation = '"SearchInfo" s JOIN "SearchStream" e ON s."SearchID"=e."SearchID"'
        path_map["SearchStream"].append(AttributeRoute("SearchStream", relation, 's."UserID"',
                                                       ('s."SearchDate"', 'e."SearchDate"'),
                                                       's."SearchDate"', depth=1))
    if dataset == "rel-f1":
        for table in ("constructor_results", "constructor_standings"):
            # An observed race result identifies both the race and the driver's
            # constructor. Match both keys to the dated constructor record.
            relation = (f'"results" s JOIN {sql_name(table)} e ON s."raceId"=e."raceId" '
                        'AND s."constructorId"=e."constructorId"')
            path_map[table].append(AttributeRoute(table, relation, 's."driverId"',
                                                 ('s."date"', 'e."date"'), 's."date"', depth=1))
    if dataset == "rel-stack":
        for fk in ("PostId", "RelatedPostId"):
            relation = f'"posts" s JOIN "postLinks" e ON s."Id"=e.{sql_name(fk)}'
            path_map["postLinks"].append(AttributeRoute("postLinks", relation, 's."OwnerUserId"',
                                                       ('s."CreationDate"', 'e."CreationDate"'),
                                                       'e."CreationDate"', depth=1))
    # Every table on a route must be an input view, including intermediary tables.
    return (root, pk, clock), files, path_map, excluded


def attribute_fields(reference, graph, dataset, files, paths):
    fields = {"categorical": {}, "numeric": {}}
    for table, sources in paths.items():
        source = sources[0]
        declared, _ = reference.field_specs(graph, dataset, source, files)
        physical = pq.ParquetFile(files[table]).schema_arrow.names
        for field in physical:
            if field not in declared:
                continue
            kind, expr = declared[field]
            if field in ADDITIONAL_CATEGORY_CODES.get((dataset, table), ()):
                kind = "categorical"
            key = table, field
            if kind in {"categorical", "list"}:
                fields["categorical"][key] = f"unnest(list_distinct({expr}))" if kind == "list" else expr
            elif kind == "numeric":
                fields["numeric"][key] = expr
    return fields


def fit_attribute_labels(db, reference, fields, schema, event_bins):
    labels = {"categorical": {}, "numeric": {}}
    boundaries = {}
    for (table, field), expr in fields["categorical"].items():
        labels["categorical"][table, field] = f"CAST({expr} AS VARCHAR)"
    for (table, field), expr in fields["numeric"].items():
        if event_bins is not None and (table, field) in event_bins:
            edges = event_bins[table, field]
        else:
            clock = schema[table][1]
            db.execute(f"""CREATE OR REPLACE TEMP VIEW history AS
                SELECT TRY_CAST({expr} AS DOUBLE) AS x, getvariable('snapshot') - INTERVAL '1 second' AS observed_at,
                       getvariable('snapshot') AS train_cutoff
                FROM {sql_name(table)} e WHERE {causal_filter(clock, 'e')}""")
            edges = reference.fit_token_edges(db, "x")
        if edges is not None:
            labels["numeric"][table, field] = f"CAST(({bucket_sql(expr, edges)}) AS VARCHAR)"
            boundaries[f"{table}.{field}"] = edges
    return labels, boundaries


def raw_plan_a(db, channel_sql, root, pk, clock, windows):
    counts = ", ".join(f"ln(1 + count(*) FILTER (WHERE h.available_at >= "
                      f"getvariable('snapshot') - to_seconds({window * SECONDS_PER_DAY:.17g}))) AS n{i}"
                      for i, window in enumerate(windows))
    db.execute(f"""CREATE OR REPLACE TEMP TABLE temporal_stats AS
        SELECT h.entity,
           ln(1 + (epoch(getvariable('snapshot'))-epoch(max(h.available_at)))/86400.) AS recency,
           ln(1 + (epoch(getvariable('snapshot'))-epoch(min(h.available_at)))/86400.) AS tenure,
           {counts}, ln(1 + count(*)) AS total
        FROM ({channel_sql}) h JOIN {sql_name(root)} r ON h.entity = r.{sql_name(pk)}
        WHERE h.available_at < getvariable('snapshot') AND {causal_filter(clock, 'r')}
        GROUP BY h.entity""")


def iter_plan_snapshots(db, frame, channels, root, pk, clock, windows):
    for index, (cutoff, queries) in enumerate(frame.groupby("timestamp", sort=True)):
        set_cutoff(db, cutoff)
        db.register("temporal_queries", queries[["entity"]].assign(row_id=queries.index.astype(np.int32)))
        for channel, query in channels.items():
            raw_plan_a(db, query, root, pk, clock, windows)
            yield index, cutoff, channel
        db.unregister("temporal_queries")


def fit_plan_bins(db, frame, channels, root, pk, clock, windows, quantiles):
    names = ("recency", "tenure", *(f"n{i}" for i in range(len(windows))), "total")
    values = defaultdict(list)
    for _, _, channel in iter_plan_snapshots(db, frame, channels, root, pk, clock, windows):
        rows = db.execute("SELECT s.* EXCLUDE(entity) FROM temporal_stats s JOIN temporal_queries USING(entity)").fetchnumpy()
        for field in names:
            values[channel, field].append(rows[field])
    return {key: fit_bins(np.concatenate(rows), quantiles) for key, rows in values.items()}


def plan_snapshot_assoc(db, frame, channels, root, pk, clock, windows, boundaries):
    offsets = {}
    width = 0
    for key, edges in boundaries.items():
        if edges is not None:
            offsets[key] = width
            width += len(edges) + 1
    dates_count = frame["timestamp"].nunique()
    masses = np.zeros((dates_count, width), dtype=np.float64)
    snapshots = np.empty(len(frame), dtype=np.int32)
    rows, cols = [], []
    for index, _, channel in iter_plan_snapshots(db, frame, channels, root, pk, clock, windows):
        if channel == next(iter(channels)):
            indices = db.execute("SELECT row_id FROM temporal_queries").fetchnumpy()["row_id"]
            snapshots[indices] = index
        for key, start in offsets.items():
            field_channel, field = key
            if field_channel != channel:
                continue
            bucket = bucket_sql(f"s.{sql_name(field)}", boundaries[key])
            bins = db.execute(f"SELECT {bucket} AS bin, count(*) AS mass FROM temporal_stats s GROUP BY bin").fetchnumpy()
            masses[index, start + bins["bin"]] = bins["mass"]
            tokens = db.execute(f"""SELECT q.row_id, ({bucket}+{start})::INT AS token FROM temporal_stats s
                JOIN temporal_queries q USING(entity)""").fetchnumpy()
            rows.append(tokens["row_id"])
            cols.append(tokens["token"])
    if not rows:
        return sparse.csr_matrix((len(frame), 0), dtype=np.float32), masses.sum(1).tolist()
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    matrix = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(frame), width))
    return snapshot_assoc(matrix, masses, snapshots), masses.sum(1).tolist()


def build_plan_a(reference, graph, data_root, task, frames, windows, scratch):
    dataset, _ = task.split("/")
    root = graph.TASKS[task]["table"]
    pk, clock, _ = graph.SCHEMAS[dataset][root]
    tables, channels, _, reason = source_spec(task)
    if not channels:
        return None, {"status": "blocked_missing_event_availability", "reason": reason}
    metadata = {"status": "ready", "channels": channels, "windows_days": windows, "snapshots": {}}
    outputs = []
    with snapshots_db(data_root, dataset, set(tables) | {root}, scratch) as db:
        boundaries = fit_plan_bins(db, frames[0], channels, root, pk, clock, windows, reference.QUANTILES)
        metadata["bin_boundaries"] = {".".join(key): edges for key, edges in boundaries.items()}
        for split, frame in enumerate(frames):
            print(task, "Plan A snapshot", split, frame["timestamp"].nunique(), flush=True)
            assoc, masses = plan_snapshot_assoc(db, frame, channels, root, pk, clock, windows, boundaries)
            if split == 0:
                state, metadata["svd"] = fit_projection(assoc, graph.exact_top_svd)
            outputs.append(apply_projection(assoc, state))
            metadata["snapshots"][split] = {"mass": masses, "shape": list(assoc.shape), "nnz": int(assoc.nnz)}
    return outputs, metadata


def _timestamps(values):
    dates = pd.DatetimeIndex(values)
    return dates.as_unit("ns").tz_localize(None)


def _dated_edges(routes, expression, root_clock):
    parts = []
    for route in routes:
        clocks = [f"CAST({col} AS TIMESTAMP_NS)" for col in route.cutoffs]
        if root_clock:
            clocks.append("r.root_time")
        visible = "greatest(" + ", ".join(clocks) + ")" if clocks else "TIMESTAMP_NS '-infinity'"
        where = " AND ".join(f"{clock} IS NOT NULL" for clock in clocks) or "TRUE"
        decay = f"epoch({route.decay_at})" if route.decay_at else "NULL::DOUBLE"
        weight = 0.25 if route.depth == 2 else 1.0
        parts.append(f"""
            SELECT r.root_index, CAST({expression} AS INTEGER) AS token,
                   {visible} AS available, {decay} AS decay, {weight} AS weight
            FROM {route.relation}
            JOIN causal_roots r ON {route.entity} = r.entity
            WHERE {where}
        """)
    return " UNION ALL ".join(parts)


def _additions(db, routes, expression, root_clock, half_life_seconds):
    edges = _dated_edges(routes, expression, root_clock)
    rel = db.execute(f"""
        SELECT c.snapshot, root_index, token, decay IS NOT NULL AS dynamic,
               sum(CASE WHEN decay IS NULL THEN weight ELSE
                   weight * pow(2., -greatest(epoch(c.cutoff) - decay, 0.) / {half_life_seconds:.17g})
               END) AS mass
        FROM (SELECT * FROM ({edges}) e WHERE token IS NOT NULL) e
        ASOF JOIN causal_cutoffs c ON e.available < c.cutoff
        GROUP BY c.snapshot, root_index, token, dynamic
        ORDER BY c.snapshot
    """)
    return rel.to_arrow_reader(65_536) if hasattr(rel, "to_arrow_reader") else rel.fetch_record_batch(65_536)


def _collect_field(db, routes, expression, root_clock, half_life_seconds, dates,
                   query_roots, by_date, row_ends, counts):
    """Add each qualified edge at its first snapshot and carry its mass forward."""
    shape = (db.execute("SELECT count(*) FROM causal_roots").fetchone()[0], counts.shape[1])
    has_decay = any(route.decay_at for route in routes)
    dynamic = np.zeros(shape, dtype=np.float64) if has_decay else None
    static = np.zeros(shape, dtype=np.float64) if any(not route.decay_at for route in routes) else None
    dynamic_mass = np.zeros(shape[1], dtype=np.float64)
    static_mass = np.zeros_like(dynamic_mass)
    column_mass = np.zeros((len(dates), shape[1]), dtype=np.float64)
    factors = np.exp2(-np.diff(dates.asi8) / (1e9 * half_life_seconds))
    additions = iter(_additions(db, routes, expression, root_clock, half_life_seconds))
    batch = next(additions, None)
    while batch is not None and len(batch) == 0:
        batch = next(additions, None)
    start = 0
    snapshot_ids = batch.column(0).to_numpy() if batch is not None else np.empty(0, dtype=np.int64)

    for snapshot in range(len(dates)):
        if snapshot and has_decay:
            dynamic *= factors[snapshot - 1]
            dynamic_mass *= factors[snapshot - 1]
        while batch is not None and snapshot_ids[start] == snapshot:
            stop = np.searchsorted(snapshot_ids, snapshot, side="right")
            piece = batch.slice(start, stop - start)
            root, token, is_dynamic, mass = (col.to_numpy(zero_copy_only=False) for col in piece.columns[1:])
            if has_decay:
                np.add.at(dynamic, (root[is_dynamic], token[is_dynamic]), mass[is_dynamic])
                dynamic_mass += np.bincount(token[is_dynamic], weights=mass[is_dynamic], minlength=shape[1])
            if static is not None:
                fixed = ~is_dynamic
                np.add.at(static, (root[fixed], token[fixed]), mass[fixed])
                static_mass += np.bincount(token[fixed], weights=mass[fixed], minlength=shape[1])
            start = stop
            if start == len(batch):
                batch = next(additions, None)
                while batch is not None and len(batch) == 0:
                    batch = next(additions, None)
                start = 0
                if batch is not None:
                    snapshot_ids = batch.column(0).to_numpy()

        column_mass[snapshot] = static_mass + dynamic_mass
        rows = by_date[row_ends[snapshot]:row_ends[snapshot + 1]]
        roots = query_roots[rows]
        valid = roots >= 0
        values = np.zeros((len(rows), shape[1]), dtype=np.float64)
        if dynamic is not None:
            values[valid] = dynamic[roots[valid]]
        if static is not None:
            values[valid] += static[roots[valid]]
        counts[rows] = values
    if batch is not None:
        raise ValueError("Numeric edge aggregation returned an unknown snapshot")
    return column_mass


def _sparse_assoc(counts, query_snapshots, known, column_mass, total_mass):
    rows, tokens = np.nonzero(counts[:, known])
    snapshots = query_snapshots[rows]
    row_mass = counts.sum(axis=1)
    denominator = row_mass[rows] * column_mass[snapshots, tokens]
    if not np.all(denominator > 0):
        raise ValueError("A numeric edge is missing from its visible-graph marginals")
    association = cuda_positive_log_lift(counts[rows, known[tokens]], total_mass[snapshots], denominator)
    positive = association > 0
    return sparse.csr_matrix(
        (association[positive].astype(np.float32), (rows[positive], tokens[positive])),
        shape=(len(counts), len(known)),
    )


def build_causal_numeric(reference, graph, data_root, task, frames, train_cutoff,
                         half_life, scratch, event_bins=None, *, projector=None):
    """Use strict query clocks and frozen bins; optionally stream ASSOC to a projector."""
    dataset, name = task.split("/")
    (root, pk, clock), files, routes, _ = attribute_sources(reference, graph, dataset, name, data_root)
    specs = attribute_fields(reference, graph, dataset, files, routes)
    schema = graph.SCHEMAS[dataset]
    sizes = [len(frame) for frame in frames]
    ends = np.cumsum([0, *sizes])
    query_times = _timestamps(pd.concat([frame["timestamp"] for frame in frames], ignore_index=True))
    if query_times.hasnans:
        raise ValueError(f"{task}: query clock contains missing timestamps")
    train_date = _timestamps([train_cutoff])[0]
    dates = query_times.append(pd.DatetimeIndex([train_date])).unique().sort_values()
    shot_by_row = dates.get_indexer(query_times)
    by_date = np.argsort(shot_by_row, kind="stable")
    date_ends = np.concatenate(([0], np.cumsum(np.bincount(shot_by_row, minlength=len(dates)))))
    fit_snapshot = dates.get_loc(train_date)
    metadata = {
        "clock": "strict_query_timestamp",
        "vocabulary_cutoff": str(train_cutoff),
        "train_query_rows": sizes[0],
        "snapshots": len(dates),
    }
    with snapshots_db(data_root, dataset, files, scratch) as db:
        set_cutoff(db, train_date)
        labels, boundaries = fit_attribute_labels(db, reference, {"categorical": {}, "numeric": specs["numeric"]},
                                                  schema, event_bins)
        fields = labels["numeric"]
        metadata.update(fields=list(boundaries), bin_boundaries=boundaries,
                        candidate_fields=[f"{t}.{f}" for t,f in specs["numeric"]])
        if not fields or not ends[-1]:
            metadata["svd"] = {"rank": 0, "matrix_shape": [sizes[0], 0]}
            if projector is not None:
                projector.fit(task, sparse.csr_matrix((sizes[0], 0), dtype=np.float32))
                for split, size in zip(("train", "val", "test"), sizes):
                    projector.write(task, split, sparse.csr_matrix((size, 0), dtype=np.float32))
                return None, metadata
            return [np.zeros((size, WIDTH), dtype=np.float32) for size in sizes], metadata

        root_clock = f"CAST({sql_name(clock)} AS TIMESTAMP_NS)" if clock else "NULL::TIMESTAMP_NS"
        db.execute(f"""CREATE TEMP TABLE causal_roots AS
            SELECT {sql_name(pk)} AS entity, (row_number() OVER () - 1)::BIGINT AS root_index,
                   {root_clock} AS root_time FROM {sql_name(root)}""")
        roots = pd.Index(db.execute("SELECT entity FROM causal_roots ORDER BY root_index").fetchnumpy()["entity"])
        query_roots = np.concatenate([roots.get_indexer(frame["entity"]) for frame in frames])
        del roots
        db.register("causal_cutoffs", pd.DataFrame({"cutoff": dates, "snapshot": np.arange(len(dates))}))
        widths = [len(boundaries[f"{table}.{field}"]) + 1 for table, field in fields]
        offsets = np.cumsum([0, *widths])
        with TemporaryDirectory(prefix="numeric_counts_", dir=scratch) as storage:
            counts = np.memmap(Path(storage) / "counts.bin", mode="w+", dtype=np.float64,
                               shape=(int(ends[-1]), int(offsets[-1])))
            try:
                full_mass = np.zeros((len(dates), int(offsets[-1])), dtype=np.float64)
                for index, ((table, field), expression) in enumerate(fields.items()):
                    columns = slice(offsets[index], offsets[index + 1])
                    print(task, "causal numeric", f"{index + 1}/{len(fields)}", f"{table}.{field}", flush=True)
                    full_mass[:, columns] = _collect_field(
                        db, routes[table], expression, clock, half_life * SECONDS_PER_DAY,
                        dates, query_roots, by_date, date_ends, counts[:, columns],
                    )
                # Held-out tokens still contribute to the full row and graph mass.
                total_mass = full_mass.sum(axis=1)
                # The diagnostic sorts labels as strings within each training field.
                known = np.array([
                    int(offset + token) for width, offset in zip(widths, offsets)
                    for token in sorted(range(width), key=str) if full_mass[fit_snapshot, offset + token] > 0
                ], dtype=np.int64)
                column_mass = full_mass[:, known]

                def assocs(start, stop):
                    for first in range(start, stop, 65_536):
                        rows = slice(first, min(first + 65_536, stop))
                        yield _sparse_assoc(counts[rows], shot_by_row[rows], known, column_mass, total_mass)

                if sizes[0]:
                    train_assoc = sparse.vstack(list(assocs(0, sizes[0])), format="csr")
                else:
                    train_assoc = sparse.csr_matrix((0, len(known)), dtype=np.float32)
                print(task, "causal numeric SVD", train_assoc.shape, train_assoc.nnz, flush=True)
                if projector is not None:
                    metadata["svd"] = projector.fit(task, train_assoc)
                    del train_assoc
                    for split, start, stop in zip(("train", "val", "test"), ends, ends[1:]):
                        pos = 0
                        for assoc in assocs(start, stop):
                            projector.write(task, split, assoc, start=pos)
                            pos += assoc.shape[0]
                        assert pos == stop - start
                    return None, metadata
                projection, metadata["svd"] = fit_projection(train_assoc, graph.exact_top_svd, legacy_attribute=True)
                del train_assoc
                outputs = [np.empty((size, WIDTH), dtype=np.float32) for size in sizes]
                for start, stop, output in zip(ends, ends[1:], outputs):
                    pos = 0
                    for assoc in assocs(start, stop):
                        size = assoc.shape[0]
                        output[pos:pos + size] = apply_projection(assoc, projection)
                        pos += size
            finally:
                counts._mmap.close()
    return outputs, metadata


SCHEMAS = {'rel-trial': {'studies': ('nct_id', 'start_date', {}),
               'outcomes': ('id', 'date', {'nct_id': 'studies'}),
               'outcome_analyses': ('id',
                                    'date',
                                    {'nct_id': 'studies',
                                     'outcome_id': 'outcomes'}),
               'drop_withdrawals': ('id', 'date', {'nct_id': 'studies'}),
               'reported_event_totals': ('id', 'date', {'nct_id': 'studies'}),
               'designs': ('id', 'date', {'nct_id': 'studies'}),
               'eligibilities': ('id', 'date', {'nct_id': 'studies'}),
               'interventions': ('intervention_id', None, {}),
               'conditions': ('condition_id', None, {}),
               'facilities': ('facility_id', None, {}),
               'sponsors': ('sponsor_id', None, {}),
               'interventions_studies': ('id',
                                         'date',
                                         {'nct_id': 'studies',
                                          'intervention_id': 'interventions'}),
               'conditions_studies': ('id',
                                      'date',
                                      {'nct_id': 'studies',
                                       'condition_id': 'conditions'}),
               'facilities_studies': ('id',
                                      'date',
                                      {'nct_id': 'studies',
                                       'facility_id': 'facilities'}),
               'sponsors_studies': ('id',
                                    'date',
                                    {'nct_id': 'studies',
                                     'sponsor_id': 'sponsors'})},
 'rel-stack': {'comments': ('Id',
                            'CreationDate',
                            {'UserId': 'users', 'PostId': 'posts'}),
               'badges': ('Id', 'Date', {'UserId': 'users'}),
               'postLinks': ('Id',
                             'CreationDate',
                             {'PostId': 'posts', 'RelatedPostId': 'posts'}),
               'postHistory': ('Id',
                               'CreationDate',
                               {'PostId': 'posts', 'UserId': 'users'}),
               'votes': ('Id',
                         'CreationDate',
                         {'PostId': 'posts', 'UserId': 'users'}),
               'users': ('Id', 'CreationDate', {}),
               'posts': ('Id',
                         'CreationDate',
                         {'OwnerUserId': 'users', 'ParentId': 'posts'})},
 'rel-avito': {'AdsInfo': ('AdID',
                           None,
                           {'LocationID': 'Location',
                            'CategoryID': 'Category'}),
               'Category': ('CategoryID', None, {}),
               'Location': ('LocationID', None, {}),
               'PhoneRequestsStream': (None,
                                       'PhoneRequestDate',
                                       {'UserID': 'UserInfo',
                                        'AdID': 'AdsInfo'}),
               'SearchInfo': ('SearchID',
                              'SearchDate',
                              {'UserID': 'UserInfo',
                               'LocationID': 'Location',
                               'CategoryID': 'Category'}),
               'SearchStream': (None,
                                'SearchDate',
                                {'SearchID': 'SearchInfo', 'AdID': 'AdsInfo'}),
               'UserInfo': ('UserID', None, {}),
               'VisitStream': (None,
                               'ViewDate',
                               {'UserID': 'UserInfo', 'AdID': 'AdsInfo'})}}


SCHEMAS.update({
 'rel-event': {
    'users': ('user_id','joinedAt',{}),
    'events': ('event_id','start_time',{'user_id':'users'}),
    'event_attendees': (None,'start_time',{'event':'events','user_id':'users'}),
    'event_interest': (None,'timestamp',{'event':'events','user':'users'}),
    'user_friends': (None,None,{'user':'users','friend':'users'})},
 'rel-amazon': {
    'product': ('product_id',None,{}), 'customer': ('customer_id',None,{}),
    'review': (None,'review_time',{'customer_id':'customer','product_id':'product'})},
 'rel-hm': {
    'article': ('article_id',None,{}), 'customer': ('customer_id',None,{}),
    'transactions': (None,'t_dat',{'customer_id':'customer','article_id':'article'})},
 'rel-f1': {
    'drivers': ('driverId',None,{}),
    'races': ('raceId','date',{'circuitId':'circuits'}), 'circuits': ('circuitId',None,{}),
    'results': ('resultId','date',{'raceId':'races','driverId':'drivers','constructorId':'constructors'}),
    'standings': ('driverStandingsId','date',{'raceId':'races','driverId':'drivers'}),
    'constructors': ('constructorId',None,{}),
    'constructor_results': ('constructorResultsId','date',{'raceId':'races','constructorId':'constructors'}),
    'constructor_standings': ('constructorStandingsId','date',{'raceId':'races','constructorId':'constructors'}),
    'qualifying': ('qualifyId','date',{'raceId':'races','driverId':'drivers','constructorId':'constructors'})}
})

TASKS = {'rel-f1/driver-dnf': {'entity': 'driverId',
                       'target': 'did_not_finish',
                       'clock': 'date',
                       'table': 'drivers'},
 'rel-f1/driver-top3': {'entity': 'driverId',
                        'target': 'qualifying',
                        'clock': 'date',
                        'table': 'drivers'},
 'rel-trial/study-outcome': {'entity': 'nct_id',
                             'target': 'outcome',
                             'clock': 'timestamp',
                             'table': 'studies'},
 'rel-event/user-ignore': {'entity': 'user',
                           'target': 'target',
                           'clock': 'timestamp',
                           'table': 'users'},
 'rel-event/user-repeat': {'entity': 'user',
                           'target': 'target',
                           'clock': 'timestamp',
                           'table': 'users'},
 'rel-avito/user-visits': {'entity': 'UserID',
                           'target': 'num_click',
                           'clock': 'timestamp',
                           'table': 'UserInfo'},
 'rel-avito/user-clicks': {'entity': 'UserID',
                           'target': 'num_click',
                           'clock': 'timestamp',
                           'table': 'UserInfo'},
 'rel-stack/user-engagement': {'entity': 'OwnerUserId',
                               'target': 'contribution',
                               'clock': 'timestamp',
                               'table': 'users'},
 'rel-stack/user-badge': {'entity': 'UserId',
                          'target': 'WillGetBadge',
                          'clock': 'timestamp',
                          'table': 'users'},
 'rel-hm/user-churn': {'entity': 'customer_id',
                       'target': 'churn',
                       'clock': 'timestamp',
                       'table': 'customer'},
 'rel-amazon/item-churn': {'entity': 'product_id',
                           'target': 'churn',
                           'clock': 'timestamp',
                           'table': 'product'},
 'rel-amazon/user-churn': {'entity': 'customer_id',
                           'target': 'churn',
                           'clock': 'timestamp',
                           'table': 'customer'}}


FEATURE_CONFIG = {'rel-f1/driver-dnf': ('2004-10-03T00:00:00+00:00',
                       360.0,
                       (1.0, 7.0, 30.0, 180.0)),
 'rel-f1/driver-top3': ('2004-10-03T00:00:00+00:00',
                        360.0,
                        (1.0, 7.0, 30.0, 180.0)),
 'rel-trial/study-outcome': ('2019-01-01', 360.0, (30.0, 180.0, 365.0, 730.0)),
 'rel-event/user-ignore': ('2012-11-14T00:00:00+00:00',
                           180.0,
                           (1.0, 7.0, 30.0)),
 'rel-event/user-repeat': ('2012-11-14T00:00:00+00:00',
                           180.0,
                           (1.0, 7.0, 30.0)),
 'rel-avito/user-visits': ('2015-05-04', 180.0, (0.25, 1.0, 3.0, 7.0)),
 'rel-avito/user-clicks': ('2015-05-04', 180.0, (0.25, 1.0, 3.0, 7.0)),
 'rel-stack/user-engagement': ('2020-07-02', 180.0, (7.0, 30.0, 90.0, 365.0)),
 'rel-stack/user-badge': ('2020-07-02', 180.0, (7.0, 30.0, 90.0, 365.0)),
 'rel-hm/user-churn': ('2020-08-31T00:00:00+00:00',
                       180.0,
                       (1.0, 7.0, 30.0, 90.0)),
 'rel-amazon/item-churn': ('2015-07-02T00:00:00+00:00',
                           180.0,
                           (30.0, 90.0, 180.0, 365.0)),
 'rel-amazon/user-churn': ('2015-07-02T00:00:00+00:00',
                           180.0,
                           (30.0, 90.0, 180.0, 365.0))}


FORBIDDEN_GRAPH_FIELDS = ['outcome',
 'num_click',
 'contribution',
 'WillGetBadge',
 'target',
 'churn',
 'did_not_finish']



def build_numeric_time(task, data_root, output_dir):
    """Build both blocks from raw tables. Return (numeric paths, Plan A paths) in split order."""
    data_root, output_dir = Path(data_root), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = TASKS[task]
    dataset, name = task.split("/")
    _, half_life, windows = FEATURE_CONFIG[task]
    splits = ("train", "val", "test")
    frames = [pd.read_parquet(data_root / dataset / "tasks" / name / (split + ".parquet"),
                              columns=[meta["entity"], meta["clock"]])
              .rename(columns={meta["entity"]: "entity", meta["clock"]: "timestamp"}) for split in splits]
    cutoff = pd.to_datetime(frames[0]["timestamp"], utc=True).max().isoformat()
    reference = SimpleNamespace(QUANTILES=QUANTILES, fit_token_edges=fit_token_edges,
                                existing_sources=existing_sources, field_specs=field_specs,
                                Source=Source)
    graph = SimpleNamespace(SCHEMAS=SCHEMAS, TASKS=TASKS,
                            CONFIG={"forbidden_graph_fields":FORBIDDEN_GRAPH_FIELDS}, exact_top_svd=exact_top_svd)
    def save(arrays, prefix):
        paths = []
        for split, matrix in zip(splits, arrays):
            path = output_dir / f"{prefix}_{split}.npy"
            temporary = path.with_suffix(".partial.npy")
            np.save(temporary, matrix, allow_pickle=False)
            temporary.replace(path)
            paths.append(path)
        return paths
    with TemporaryDirectory(prefix="numeric_and_plan_", dir=output_dir) as scratch, threadpool_limits(limits=4):
        # Recompute training-only bin edges on exactly the source tables and cutoff used by the archived vocabulary.
        numeric, numeric_meta = build_causal_numeric(reference, graph, data_root, task, frames, cutoff,
                                                       half_life, scratch)
        train_active = np.any(numeric[0] != 0, axis=0)
        for split, matrix in zip(splits,numeric):
            if not np.isfinite(matrix).all() or np.any(matrix[:, ~train_active] != 0):
                raise ValueError(f"{task} {split}: unexpected numeric value outside the training-active columns")
        numeric_meta["active_columns"] = np.flatnonzero(train_active).tolist()
        numeric_paths = save((matrix[:, train_active].copy(order="C") for matrix in numeric), "numeric")
        del numeric
        temporal, temporal_meta = build_plan_a(reference, graph, data_root, task, frames, windows, scratch)
        if temporal is None or any(m.shape != (len(f),10) or not np.isfinite(m).all()
                                   for m, f in zip(temporal,frames)):
            raise ValueError(f"{task}: unexpected Plan A matrix")
        plan_paths = save(temporal,"plan_a")
    receipt = output_dir / "numeric_time_metadata.json"
    tmp = receipt.with_suffix(".partial.json")
    tmp.write_text(json.dumps({"numeric":numeric_meta,"plan_a":temporal_meta}, indent=2), encoding="utf-8")
    tmp.replace(receipt)
    return numeric_paths, plan_paths

''')

register_source("server_port_categories", r'''"""Full-field query-date categorical ASSOC, rebuilt directly from the original RelBench tables."""
from dataclasses import dataclass
from pathlib import Path
import json
import duckdb
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import eigsh, LinearOperator, svds
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

WIDTH = 10
SECONDS_PER_DAY = 86400
SPLITS = ('train','val','test')


CATEGORY_SCHEMAS = {'rel-f1/driver-dnf': {'root': ('drivers', 'driverId', None), 'tables': ['drivers', 'races', 'circuits', 'results', 'standings', 'constructors', 'constructor_results', 'constructor_standings', 'qualifying'], 'entity': 'driverId', 'clock': 'date', 'half': 360.0, 'routes': {'drivers': [{'table': 'drivers', 'relation': '"drivers" e', 'entity': 'e."driverId"', 'cutoffs': (), 'decay_at': None, 'root_key': None, 'depth': 0}], 'results': [{'table': 'results', 'relation': '"results" e', 'entity': 'e."driverId"', 'cutoffs': ('e."date"',), 'decay_at': 'e."date"', 'root_key': 'driverId', 'depth': 0}], 'races': [{'table': 'races', 'relation': '"results" s0 JOIN "races" e ON s0."raceId" = e."raceId"', 'entity': 's0."driverId"', 'cutoffs': ('s0."date"', 'e."date"'), 'decay_at': 's0."date"', 'root_key': None, 'depth': 1}, {'table': 'races', 'relation': '"standings" s0 JOIN "races" e ON s0."raceId" = e."raceId"', 'entity': 's0."driverId"', 'cutoffs': ('s0."date"', 'e."date"'), 'decay_at': 's0."date"', 'root_key': None, 'depth': 1}, {'table': 'races', 'relation': '"qualifying" s0 JOIN "races" e ON s0."raceId" = e."raceId"', 'entity': 's0."driverId"', 'cutoffs': ('s0."date"', 'e."date"'), 'decay_at': 's0."date"', 'root_key': None, 'depth': 1}], 'circuits': [{'table': 'circuits', 'relation': '"results" s0 JOIN "races" s1 ON s0."raceId" = s1."raceId" JOIN "circuits" e ON s1."circuitId" = e."circuitId"', 'entity': 's0."driverId"', 'cutoffs': ('s0."date"', 's1."date"'), 'decay_at': 's0."date"', 'root_key': None, 'depth': 2}, {'table': 'circuits', 'relation': '"standings" s0 JOIN "races" s1 ON s0."raceId" = s1."raceId" JOIN "circuits" e ON s1."circuitId" = e."circuitId"', 'entity': 's0."driverId"', 'cutoffs': ('s0."date"', 's1."date"'), 'decay_at': 's0."date"', 'root_key': None, 'depth': 2}, {'table': 'circuits', 'relation': '"qualifying" s0 JOIN "races" s1 ON s0."raceId" = s1."raceId" JOIN "circuits" e ON s1."circuitId" = e."circuitId"', 'entity': 's0."driverId"', 'cutoffs': ('s0."date"', 's1."date"'), 'decay_at': 's0."date"', 'root_key': None, 'depth': 2}], 'constructors': [{'table': 'constructors', 'relation': '"results" s0 JOIN "constructors" e ON s0."constructorId" = e."constructorId"', 'entity': 's0."driverId"', 'cutoffs': ('s0."date"',), 'decay_at': 's0."date"', 'root_key': None, 'depth': 1}, {'table': 'constructors', 'relation': '"qualifying" s0 JOIN "constructors" e ON s0."constructorId" = e."constructorId"', 'entity': 's0."driverId"', 'cutoffs': ('s0."date"',), 'decay_at': 's0."date"', 'root_key': None, 'depth': 1}], 'standings': [{'table': 'standings', 'relation': '"standings" e', 'entity': 'e."driverId"', 'cutoffs': ('e."date"',), 'decay_at': 'e."date"', 'root_key': 'driverId', 'depth': 0}], 'qualifying': [{'table': 'qualifying', 'relation': '"qualifying" e', 'entity': 'e."driverId"', 'cutoffs': ('e."date"',), 'decay_at': 'e."date"', 'root_key': 'driverId', 'depth': 0}], 'constructor_results': [{'table': 'constructor_results', 'relation': '"results" s JOIN "constructor_results" e ON s."raceId"=e."raceId" AND s."constructorId"=e."constructorId"', 'entity': 's."driverId"', 'cutoffs': ('s."date"', 'e."date"'), 'decay_at': 's."date"', 'root_key': None, 'depth': 1}], 'constructor_standings': [{'table': 'constructor_standings', 'relation': '"results" s JOIN "constructor_standings" e ON s."raceId"=e."raceId" AND s."constructorId"=e."constructorId"', 'entity': 's."driverId"', 'cutoffs': ('s."date"', 'e."date"'), 'decay_at': 's."date"', 'root_key': None, 'depth': 1}]}, 'fields': [['drivers', 'driverRef', 'e."driverRef"'], ['drivers', 'code', 'e."code"'], ['drivers', 'forename', 'e."forename"'], ['drivers', 'surname', 'e."surname"'], ['drivers', 'nationality', 'e."nationality"'], ['results', 'constructorId', 'e."constructorId"'], ['results', 'number', 'e."number"'], ['results', 'statusId', 'e."statusId"'], ['races', 'circuitId', 'e."circuitId"'], ['races', 'name', 'e."name"'], ['races', 'time', 'e."time"'], ['circuits', 'circuitRef', 'e."circuitRef"'], ['circuits', 'name', 'e."name"'], ['circuits', 'location', 'e."location"'], ['circuits', 'country', 'e."country"'], ['constructors', 'constructorRef', 'e."constructorRef"'], ['constructors', 'name', 'e."name"'], ['constructors', 'nationality', 'e."nationality"'], ['qualifying', 'constructorId', 'e."constructorId"'], ['qualifying', 'number', 'e."number"']]}, 'rel-f1/driver-top3': {'root': ('drivers', 'driverId', None), 'tables': ['drivers', 'races', 'circuits', 'results', 'standings', 'constructors', 'constructor_results', 'constructor_standings', 'qualifying'], 'entity': 'driverId', 'clock': 'date', 'half': 360.0, 'routes': {'drivers': [{'table': 'drivers', 'relation': '"drivers" e', 'entity': 'e."driverId"', 'cutoffs': (), 'decay_at': None, 'root_key': None, 'depth': 0}], 'results': [{'table': 'results', 'relation': '"results" e', 'entity': 'e."driverId"', 'cutoffs': ('e."date"',), 'decay_at': 'e."date"', 'root_key': 'driverId', 'depth': 0}], 'races': [{'table': 'races', 'relation': '"results" s0 JOIN "races" e ON s0."raceId" = e."raceId"', 'entity': 's0."driverId"', 'cutoffs': ('s0."date"', 'e."date"'), 'decay_at': 's0."date"', 'root_key': None, 'depth': 1}, {'table': 'races', 'relation': '"standings" s0 JOIN "races" e ON s0."raceId" = e."raceId"', 'entity': 's0."driverId"', 'cutoffs': ('s0."date"', 'e."date"'), 'decay_at': 's0."date"', 'root_key': None, 'depth': 1}, {'table': 'races', 'relation': '"qualifying" s0 JOIN "races" e ON s0."raceId" = e."raceId"', 'entity': 's0."driverId"', 'cutoffs': ('s0."date"', 'e."date"'), 'decay_at': 's0."date"', 'root_key': None, 'depth': 1}], 'circuits': [{'table': 'circuits', 'relation': '"results" s0 JOIN "races" s1 ON s0."raceId" = s1."raceId" JOIN "circuits" e ON s1."circuitId" = e."circuitId"', 'entity': 's0."driverId"', 'cutoffs': ('s0."date"', 's1."date"'), 'decay_at': 's0."date"', 'root_key': None, 'depth': 2}, {'table': 'circuits', 'relation': '"standings" s0 JOIN "races" s1 ON s0."raceId" = s1."raceId" JOIN "circuits" e ON s1."circuitId" = e."circuitId"', 'entity': 's0."driverId"', 'cutoffs': ('s0."date"', 's1."date"'), 'decay_at': 's0."date"', 'root_key': None, 'depth': 2}, {'table': 'circuits', 'relation': '"qualifying" s0 JOIN "races" s1 ON s0."raceId" = s1."raceId" JOIN "circuits" e ON s1."circuitId" = e."circuitId"', 'entity': 's0."driverId"', 'cutoffs': ('s0."date"', 's1."date"'), 'decay_at': 's0."date"', 'root_key': None, 'depth': 2}], 'constructors': [{'table': 'constructors', 'relation': '"results" s0 JOIN "constructors" e ON s0."constructorId" = e."constructorId"', 'entity': 's0."driverId"', 'cutoffs': ('s0."date"',), 'decay_at': 's0."date"', 'root_key': None, 'depth': 1}, {'table': 'constructors', 'relation': '"qualifying" s0 JOIN "constructors" e ON s0."constructorId" = e."constructorId"', 'entity': 's0."driverId"', 'cutoffs': ('s0."date"',), 'decay_at': 's0."date"', 'root_key': None, 'depth': 1}], 'standings': [{'table': 'standings', 'relation': '"standings" e', 'entity': 'e."driverId"', 'cutoffs': ('e."date"',), 'decay_at': 'e."date"', 'root_key': 'driverId', 'depth': 0}], 'qualifying': [{'table': 'qualifying', 'relation': '"qualifying" e', 'entity': 'e."driverId"', 'cutoffs': ('e."date"',), 'decay_at': 'e."date"', 'root_key': 'driverId', 'depth': 0}], 'constructor_results': [{'table': 'constructor_results', 'relation': '"results" s JOIN "constructor_results" e ON s."raceId"=e."raceId" AND s."constructorId"=e."constructorId"', 'entity': 's."driverId"', 'cutoffs': ('s."date"', 'e."date"'), 'decay_at': 's."date"', 'root_key': None, 'depth': 1}], 'constructor_standings': [{'table': 'constructor_standings', 'relation': '"results" s JOIN "constructor_standings" e ON s."raceId"=e."raceId" AND s."constructorId"=e."constructorId"', 'entity': 's."driverId"', 'cutoffs': ('s."date"', 'e."date"'), 'decay_at': 's."date"', 'root_key': None, 'depth': 1}]}, 'fields': [['drivers', 'driverRef', 'e."driverRef"'], ['drivers', 'code', 'e."code"'], ['drivers', 'forename', 'e."forename"'], ['drivers', 'surname', 'e."surname"'], ['drivers', 'nationality', 'e."nationality"'], ['results', 'constructorId', 'e."constructorId"'], ['results', 'number', 'e."number"'], ['results', 'statusId', 'e."statusId"'], ['races', 'circuitId', 'e."circuitId"'], ['races', 'name', 'e."name"'], ['races', 'time', 'e."time"'], ['circuits', 'circuitRef', 'e."circuitRef"'], ['circuits', 'name', 'e."name"'], ['circuits', 'location', 'e."location"'], ['circuits', 'country', 'e."country"'], ['constructors', 'constructorRef', 'e."constructorRef"'], ['constructors', 'name', 'e."name"'], ['constructors', 'nationality', 'e."nationality"'], ['qualifying', 'constructorId', 'e."constructorId"'], ['qualifying', 'number', 'e."number"']]}, 'rel-trial/study-outcome': {'root': ('studies', 'nct_id', 'start_date'), 'tables': ['studies', 'outcomes', 'outcome_analyses', 'drop_withdrawals', 'reported_event_totals', 'designs', 'eligibilities', 'interventions', 'conditions', 'facilities', 'sponsors', 'interventions_studies', 'conditions_studies', 'facilities_studies', 'sponsors_studies'], 'entity': 'nct_id', 'clock': 'timestamp', 'half': 360.0, 'routes': {'studies': [{'table': 'studies', 'relation': '"studies" e', 'entity': 'e."nct_id"', 'cutoffs': ('e."start_date"',), 'decay_at': None, 'root_key': None, 'depth': 0}], 'designs': [{'table': 'designs', 'relation': '"designs" e', 'entity': 'e."nct_id"', 'cutoffs': ('e."date"',), 'decay_at': 'e."date"', 'root_key': 'nct_id', 'depth': 0}], 'eligibilities': [{'table': 'eligibilities', 'relation': '"eligibilities" e', 'entity': 'e."nct_id"', 'cutoffs': ('e."date"',), 'decay_at': 'e."date"', 'root_key': 'nct_id', 'depth': 0}], 'interventions_studies': [{'table': 'interventions_studies', 'relation': '"interventions_studies" e', 'entity': 'e."nct_id"', 'cutoffs': ('e."date"',), 'decay_at': 'e."date"', 'root_key': 'nct_id', 'depth': 0}], 'interventions': [{'table': 'interventions', 'relation': '"interventions_studies" s0 JOIN "interventions" e ON s0."intervention_id" = e."intervention_id"', 'entity': 's0."nct_id"', 'cutoffs': ('s0."date"',), 'decay_at': 's0."date"', 'root_key': None, 'depth': 1}], 'conditions_studies': [{'table': 'conditions_studies', 'relation': '"conditions_studies" e', 'entity': 'e."nct_id"', 'cutoffs': ('e."date"',), 'decay_at': 'e."date"', 'root_key': 'nct_id', 'depth': 0}], 'conditions': [{'table': 'conditions', 'relation': '"conditions_studies" s0 JOIN "conditions" e ON s0."condition_id" = e."condition_id"', 'entity': 's0."nct_id"', 'cutoffs': ('s0."date"',), 'decay_at': 's0."date"', 'root_key': None, 'depth': 1}], 'facilities_studies': [{'table': 'facilities_studies', 'relation': '"facilities_studies" e', 'entity': 'e."nct_id"', 'cutoffs': ('e."date"',), 'decay_at': 'e."date"', 'root_key': 'nct_id', 'depth': 0}], 'facilities': [{'table': 'facilities', 'relation': '"facilities_studies" s0 JOIN "facilities" e ON s0."facility_id" = e."facility_id"', 'entity': 's0."nct_id"', 'cutoffs': ('s0."date"',), 'decay_at': 's0."date"', 'root_key': None, 'depth': 1}], 'sponsors_studies': [{'table': 'sponsors_studies', 'relation': '"sponsors_studies" e', 'entity': 'e."nct_id"', 'cutoffs': ('e."date"',), 'decay_at': 'e."date"', 'root_key': 'nct_id', 'depth': 0}], 'sponsors': [{'table': 'sponsors', 'relation': '"sponsors_studies" s0 JOIN "sponsors" e ON s0."sponsor_id" = e."sponsor_id"', 'entity': 's0."nct_id"', 'cutoffs': ('s0."date"',), 'decay_at': 's0."date"', 'root_key': None, 'depth': 1}]}, 'fields': [['studies', 'study_type', 'e."study_type"'], ['studies', 'acronym', 'e."acronym"'], ['studies', 'phase', 'e."phase"'], ['studies', 'source', 'e."source"'], ['studies', 'has_dmc', 'e."has_dmc"'], ['studies', 'is_fda_regulated_drug', 'e."is_fda_regulated_drug"'], ['studies', 'is_fda_regulated_device', 'e."is_fda_regulated_device"'], ['studies', 'is_unapproved_device', 'e."is_unapproved_device"'], ['studies', 'is_ppsd', 'e."is_ppsd"'], ['studies', 'is_us_export', 'e."is_us_export"'], ['studies', 'biospec_retention', 'e."biospec_retention"'], ['studies', 'source_class', 'e."source_class"'], ['studies', 'plan_to_share_ipd', 'e."plan_to_share_ipd"'], ['designs', 'allocation', 'e."allocation"'], ['designs', 'intervention_model', 'e."intervention_model"'], ['designs', 'observational_model', 'e."observational_model"'], ['designs', 'primary_purpose', 'e."primary_purpose"'], ['designs', 'time_perspective', 'e."time_perspective"'], ['designs', 'masking', 'e."masking"'], ['designs', 'masking_description', 'e."masking_description"'], ['designs', 'intervention_model_description', 'e."intervention_model_description"'], ['designs', 'subject_masked', 'e."subject_masked"'], ['designs', 'caregiver_masked', 'e."caregiver_masked"'], ['designs', 'investigator_masked', 'e."investigator_masked"'], ['designs', 'outcomes_assessor_masked', 'e."outcomes_assessor_masked"'], ['eligibilities', 'sampling_method', 'e."sampling_method"'], ['eligibilities', 'gender', 'e."gender"'], ['eligibilities', 'minimum_age', 'e."minimum_age"'], ['eligibilities', 'maximum_age', 'e."maximum_age"'], ['eligibilities', 'healthy_volunteers', 'e."healthy_volunteers"'], ['eligibilities', 'gender_description', 'e."gender_description"'], ['eligibilities', 'gender_based', 'e."gender_based"'], ['eligibilities', 'adult', 'e."adult"'], ['eligibilities', 'child', 'e."child"'], ['eligibilities', 'older_adult', 'e."older_adult"'], ['interventions', 'mesh_term', 'e."mesh_term"'], ['conditions', 'mesh_term', 'e."mesh_term"'], ['facilities', 'name', 'e."name"'], ['facilities', 'city', 'e."city"'], ['facilities', 'state', 'e."state"'], ['facilities', 'zip', 'e."zip"'], ['facilities', 'country', 'e."country"'], ['sponsors_studies', 'lead_or_collaborator', 'e."lead_or_collaborator"'], ['sponsors', 'name', 'e."name"'], ['sponsors', 'agency_class', 'e."agency_class"']]}, 'rel-event/user-ignore': {'root': ('users', 'user_id', 'joinedAt'), 'tables': ['users', 'events', 'event_attendees', 'event_interest', 'user_friends'], 'entity': 'user', 'clock': 'timestamp', 'half': 180.0, 'routes': {'users': [{'table': 'users', 'relation': '"users" e', 'entity': 'e."user_id"', 'cutoffs': ('e."joinedAt"',), 'decay_at': None, 'root_key': None, 'depth': 0}], 'events': [{'table': 'events', 'relation': '"events" e', 'entity': 'e."user_id"', 'cutoffs': ('e."start_time"',), 'decay_at': 'e."start_time"', 'root_key': 'user_id', 'depth': 0}, {'table': 'events', 'relation': '"event_interest" s0 JOIN "events" e ON s0."event" = e."event_id"', 'entity': 's0."user"', 'cutoffs': ('s0."timestamp"', 'e."start_time"'), 'decay_at': 's0."timestamp"', 'root_key': None, 'depth': 1}], 'event_interest': [{'table': 'event_interest', 'relation': '"event_interest" e', 'entity': 'e."user"', 'cutoffs': ('e."timestamp"',), 'decay_at': 'e."timestamp"', 'root_key': 'user', 'depth': 0}], 'event_attendees': [{'table': 'event_attendees', 'relation': '"event_attendees" e', 'entity': 'e."user_id"', 'cutoffs': ('e."start_time"',), 'decay_at': 'e."start_time"', 'root_key': 'user_id', 'depth': 0}]}, 'fields': [['users', 'locale', 'e."locale"'], ['users', 'gender', 'e."gender"'], ['users', 'location', 'e."location"'], ['events', 'city', 'e."city"'], ['events', 'state', 'e."state"'], ['events', 'zip', 'e."zip"'], ['events', 'country', 'e."country"'], ['event_attendees', 'status', 'e."status"']]}, 'rel-event/user-repeat': {'root': ('users', 'user_id', 'joinedAt'), 'tables': ['users', 'events', 'event_attendees', 'event_interest', 'user_friends'], 'entity': 'user', 'clock': 'timestamp', 'half': 180.0, 'routes': {'users': [{'table': 'users', 'relation': '"users" e', 'entity': 'e."user_id"', 'cutoffs': ('e."joinedAt"',), 'decay_at': None, 'root_key': None, 'depth': 0}], 'events': [{'table': 'events', 'relation': '"events" e', 'entity': 'e."user_id"', 'cutoffs': ('e."start_time"',), 'decay_at': 'e."start_time"', 'root_key': 'user_id', 'depth': 0}, {'table': 'events', 'relation': '"event_interest" s0 JOIN "events" e ON s0."event" = e."event_id"', 'entity': 's0."user"', 'cutoffs': ('s0."timestamp"', 'e."start_time"'), 'decay_at': 's0."timestamp"', 'root_key': None, 'depth': 1}], 'event_interest': [{'table': 'event_interest', 'relation': '"event_interest" e', 'entity': 'e."user"', 'cutoffs': ('e."timestamp"',), 'decay_at': 'e."timestamp"', 'root_key': 'user', 'depth': 0}], 'event_attendees': [{'table': 'event_attendees', 'relation': '"event_attendees" e', 'entity': 'e."user_id"', 'cutoffs': ('e."start_time"',), 'decay_at': 'e."start_time"', 'root_key': 'user_id', 'depth': 0}]}, 'fields': [['users', 'locale', 'e."locale"'], ['users', 'gender', 'e."gender"'], ['users', 'location', 'e."location"'], ['events', 'city', 'e."city"'], ['events', 'state', 'e."state"'], ['events', 'zip', 'e."zip"'], ['events', 'country', 'e."country"'], ['event_attendees', 'status', 'e."status"']]}, 'rel-avito/user-visits': {'root': ('UserInfo', 'UserID', None), 'tables': ['AdsInfo', 'Category', 'Location', 'PhoneRequestsStream', 'SearchInfo', 'SearchStream', 'UserInfo', 'VisitStream'], 'entity': 'UserID', 'clock': 'timestamp', 'half': 180.0, 'routes': {'UserInfo': [{'table': 'UserInfo', 'relation': '"UserInfo" e', 'entity': 'e."UserID"', 'cutoffs': (), 'decay_at': None, 'root_key': None, 'depth': 0}], 'PhoneRequestsStream': [{'table': 'PhoneRequestsStream', 'relation': '"PhoneRequestsStream" e', 'entity': 'e."UserID"', 'cutoffs': ('e."PhoneRequestDate"',), 'decay_at': 'e."PhoneRequestDate"', 'root_key': 'UserID', 'depth': 0}], 'AdsInfo': [{'table': 'AdsInfo', 'relation': '"PhoneRequestsStream" s0 JOIN "AdsInfo" e ON s0."AdID" = e."AdID"', 'entity': 's0."UserID"', 'cutoffs': ('s0."PhoneRequestDate"',), 'decay_at': 's0."PhoneRequestDate"', 'root_key': None, 'depth': 1}, {'table': 'AdsInfo', 'relation': '"VisitStream" s0 JOIN "AdsInfo" e ON s0."AdID" = e."AdID"', 'entity': 's0."UserID"', 'cutoffs': ('s0."ViewDate"',), 'decay_at': 's0."ViewDate"', 'root_key': None, 'depth': 1}], 'Location': [{'table': 'Location', 'relation': '"PhoneRequestsStream" s0 JOIN "AdsInfo" s1 ON s0."AdID" = s1."AdID" JOIN "Location" e ON s1."LocationID" = e."LocationID"', 'entity': 's0."UserID"', 'cutoffs': ('s0."PhoneRequestDate"',), 'decay_at': 's0."PhoneRequestDate"', 'root_key': None, 'depth': 2}, {'table': 'Location', 'relation': '"SearchInfo" s0 JOIN "Location" e ON s0."LocationID" = e."LocationID"', 'entity': 's0."UserID"', 'cutoffs': ('s0."SearchDate"',), 'decay_at': 's0."SearchDate"', 'root_key': None, 'depth': 1}, {'table': 'Location', 'relation': '"VisitStream" s0 JOIN "AdsInfo" s1 ON s0."AdID" = s1."AdID" JOIN "Location" e ON s1."LocationID" = e."LocationID"', 'entity': 's0."UserID"', 'cutoffs': ('s0."ViewDate"',), 'decay_at': 's0."ViewDate"', 'root_key': None, 'depth': 2}], 'Category': [{'table': 'Category', 'relation': '"PhoneRequestsStream" s0 JOIN "AdsInfo" s1 ON s0."AdID" = s1."AdID" JOIN "Category" e ON s1."CategoryID" = e."CategoryID"', 'entity': 's0."UserID"', 'cutoffs': ('s0."PhoneRequestDate"',), 'decay_at': 's0."PhoneRequestDate"', 'root_key': None, 'depth': 2}, {'table': 'Category', 'relation': '"SearchInfo" s0 JOIN "Category" e ON s0."CategoryID" = e."CategoryID"', 'entity': 's0."UserID"', 'cutoffs': ('s0."SearchDate"',), 'decay_at': 's0."SearchDate"', 'root_key': None, 'depth': 1}, {'table': 'Category', 'relation': '"VisitStream" s0 JOIN "AdsInfo" s1 ON s0."AdID" = s1."AdID" JOIN "Category" e ON s1."CategoryID" = e."CategoryID"', 'entity': 's0."UserID"', 'cutoffs': ('s0."ViewDate"',), 'decay_at': 's0."ViewDate"', 'root_key': None, 'depth': 2}], 'SearchInfo': [{'table': 'SearchInfo', 'relation': '"SearchInfo" e', 'entity': 'e."UserID"', 'cutoffs': ('e."SearchDate"',), 'decay_at': 'e."SearchDate"', 'root_key': 'UserID', 'depth': 0}], 'VisitStream': [{'table': 'VisitStream', 'relation': '"VisitStream" e', 'entity': 'e."UserID"', 'cutoffs': ('e."ViewDate"',), 'decay_at': 'e."ViewDate"', 'root_key': 'UserID', 'depth': 0}], 'SearchStream': [{'table': 'SearchStream', 'relation': '"SearchInfo" s JOIN "SearchStream" e ON s."SearchID"=e."SearchID"', 'entity': 's."UserID"', 'cutoffs': ('s."SearchDate"', 'e."SearchDate"'), 'decay_at': 's."SearchDate"', 'root_key': None, 'depth': 1}]}, 'fields': [['UserInfo', 'UserAgentID', 'e."UserAgentID"'], ['UserInfo', 'UserAgentOSID', 'e."UserAgentOSID"'], ['UserInfo', 'UserDeviceID', 'e."UserDeviceID"'], ['UserInfo', 'UserAgentFamilyID', 'e."UserAgentFamilyID"'], ['PhoneRequestsStream', 'IPID', 'e."IPID"'], ['AdsInfo', 'LocationID', 'e."LocationID"'], ['AdsInfo', 'CategoryID', 'e."CategoryID"'], ['AdsInfo', 'IsContext', 'e."IsContext"'], ['Location', 'Level', 'e."Level"'], ['Location', 'RegionID', 'e."RegionID"'], ['Location', 'CityID', 'e."CityID"'], ['Category', 'Level', 'e."Level"'], ['Category', 'ParentCategoryID', 'e."ParentCategoryID"'], ['Category', 'SubcategoryID', 'e."SubcategoryID"'], ['SearchInfo', 'IPID', 'e."IPID"'], ['SearchInfo', 'IsUserLoggedOn', 'e."IsUserLoggedOn"'], ['SearchInfo', 'SearchQuery', 'e."SearchQuery"'], ['SearchInfo', 'LocationID', 'e."LocationID"'], ['SearchInfo', 'CategoryID', 'e."CategoryID"'], ['VisitStream', 'IPID', 'e."IPID"'], ['SearchStream', 'ObjectType', 'e."ObjectType"']]}, 'rel-avito/user-clicks': {'root': ('UserInfo', 'UserID', None), 'tables': ['AdsInfo', 'Category', 'Location', 'PhoneRequestsStream', 'SearchInfo', 'SearchStream', 'UserInfo', 'VisitStream'], 'entity': 'UserID', 'clock': 'timestamp', 'half': 180.0, 'routes': {'UserInfo': [{'table': 'UserInfo', 'relation': '"UserInfo" e', 'entity': 'e."UserID"', 'cutoffs': (), 'decay_at': None, 'root_key': None, 'depth': 0}], 'PhoneRequestsStream': [{'table': 'PhoneRequestsStream', 'relation': '"PhoneRequestsStream" e', 'entity': 'e."UserID"', 'cutoffs': ('e."PhoneRequestDate"',), 'decay_at': 'e."PhoneRequestDate"', 'root_key': 'UserID', 'depth': 0}], 'AdsInfo': [{'table': 'AdsInfo', 'relation': '"PhoneRequestsStream" s0 JOIN "AdsInfo" e ON s0."AdID" = e."AdID"', 'entity': 's0."UserID"', 'cutoffs': ('s0."PhoneRequestDate"',), 'decay_at': 's0."PhoneRequestDate"', 'root_key': None, 'depth': 1}, {'table': 'AdsInfo', 'relation': '"VisitStream" s0 JOIN "AdsInfo" e ON s0."AdID" = e."AdID"', 'entity': 's0."UserID"', 'cutoffs': ('s0."ViewDate"',), 'decay_at': 's0."ViewDate"', 'root_key': None, 'depth': 1}], 'Location': [{'table': 'Location', 'relation': '"PhoneRequestsStream" s0 JOIN "AdsInfo" s1 ON s0."AdID" = s1."AdID" JOIN "Location" e ON s1."LocationID" = e."LocationID"', 'entity': 's0."UserID"', 'cutoffs': ('s0."PhoneRequestDate"',), 'decay_at': 's0."PhoneRequestDate"', 'root_key': None, 'depth': 2}, {'table': 'Location', 'relation': '"SearchInfo" s0 JOIN "Location" e ON s0."LocationID" = e."LocationID"', 'entity': 's0."UserID"', 'cutoffs': ('s0."SearchDate"',), 'decay_at': 's0."SearchDate"', 'root_key': None, 'depth': 1}, {'table': 'Location', 'relation': '"VisitStream" s0 JOIN "AdsInfo" s1 ON s0."AdID" = s1."AdID" JOIN "Location" e ON s1."LocationID" = e."LocationID"', 'entity': 's0."UserID"', 'cutoffs': ('s0."ViewDate"',), 'decay_at': 's0."ViewDate"', 'root_key': None, 'depth': 2}], 'Category': [{'table': 'Category', 'relation': '"PhoneRequestsStream" s0 JOIN "AdsInfo" s1 ON s0."AdID" = s1."AdID" JOIN "Category" e ON s1."CategoryID" = e."CategoryID"', 'entity': 's0."UserID"', 'cutoffs': ('s0."PhoneRequestDate"',), 'decay_at': 's0."PhoneRequestDate"', 'root_key': None, 'depth': 2}, {'table': 'Category', 'relation': '"SearchInfo" s0 JOIN "Category" e ON s0."CategoryID" = e."CategoryID"', 'entity': 's0."UserID"', 'cutoffs': ('s0."SearchDate"',), 'decay_at': 's0."SearchDate"', 'root_key': None, 'depth': 1}, {'table': 'Category', 'relation': '"VisitStream" s0 JOIN "AdsInfo" s1 ON s0."AdID" = s1."AdID" JOIN "Category" e ON s1."CategoryID" = e."CategoryID"', 'entity': 's0."UserID"', 'cutoffs': ('s0."ViewDate"',), 'decay_at': 's0."ViewDate"', 'root_key': None, 'depth': 2}], 'SearchInfo': [{'table': 'SearchInfo', 'relation': '"SearchInfo" e', 'entity': 'e."UserID"', 'cutoffs': ('e."SearchDate"',), 'decay_at': 'e."SearchDate"', 'root_key': 'UserID', 'depth': 0}], 'VisitStream': [{'table': 'VisitStream', 'relation': '"VisitStream" e', 'entity': 'e."UserID"', 'cutoffs': ('e."ViewDate"',), 'decay_at': 'e."ViewDate"', 'root_key': 'UserID', 'depth': 0}], 'SearchStream': [{'table': 'SearchStream', 'relation': '"SearchInfo" s JOIN "SearchStream" e ON s."SearchID"=e."SearchID"', 'entity': 's."UserID"', 'cutoffs': ('s."SearchDate"', 'e."SearchDate"'), 'decay_at': 's."SearchDate"', 'root_key': None, 'depth': 1}]}, 'fields': [['UserInfo', 'UserAgentID', 'e."UserAgentID"'], ['UserInfo', 'UserAgentOSID', 'e."UserAgentOSID"'], ['UserInfo', 'UserDeviceID', 'e."UserDeviceID"'], ['UserInfo', 'UserAgentFamilyID', 'e."UserAgentFamilyID"'], ['PhoneRequestsStream', 'IPID', 'e."IPID"'], ['AdsInfo', 'LocationID', 'e."LocationID"'], ['AdsInfo', 'CategoryID', 'e."CategoryID"'], ['AdsInfo', 'IsContext', 'e."IsContext"'], ['Location', 'Level', 'e."Level"'], ['Location', 'RegionID', 'e."RegionID"'], ['Location', 'CityID', 'e."CityID"'], ['Category', 'Level', 'e."Level"'], ['Category', 'ParentCategoryID', 'e."ParentCategoryID"'], ['Category', 'SubcategoryID', 'e."SubcategoryID"'], ['SearchInfo', 'IPID', 'e."IPID"'], ['SearchInfo', 'IsUserLoggedOn', 'e."IsUserLoggedOn"'], ['SearchInfo', 'SearchQuery', 'e."SearchQuery"'], ['SearchInfo', 'LocationID', 'e."LocationID"'], ['SearchInfo', 'CategoryID', 'e."CategoryID"'], ['VisitStream', 'IPID', 'e."IPID"'], ['SearchStream', 'ObjectType', 'e."ObjectType"']]}, 'rel-stack/user-engagement': {'root': ('users', 'Id', 'CreationDate'), 'tables': ['comments', 'badges', 'postLinks', 'postHistory', 'votes', 'users', 'posts'], 'entity': 'OwnerUserId', 'clock': 'timestamp', 'half': 180.0, 'routes': {'users': [{'table': 'users', 'relation': '"users" e', 'entity': 'e."Id"', 'cutoffs': ('e."CreationDate"',), 'decay_at': None, 'root_key': None, 'depth': 0}], 'comments': [{'table': 'comments', 'relation': '"comments" e', 'entity': 'e."UserId"', 'cutoffs': ('e."CreationDate"',), 'decay_at': 'e."CreationDate"', 'root_key': 'UserId', 'depth': 0}], 'posts': [{'table': 'posts', 'relation': '"comments" s0 JOIN "posts" e ON s0."PostId" = e."Id"', 'entity': 's0."UserId"', 'cutoffs': ('s0."CreationDate"', 'e."CreationDate"'), 'decay_at': 's0."CreationDate"', 'root_key': None, 'depth': 1}, {'table': 'posts', 'relation': '"comments" s0 JOIN "posts" s1 ON s0."PostId" = s1."Id" JOIN "posts" e ON s1."ParentId" = e."Id"', 'entity': 's0."UserId"', 'cutoffs': ('s0."CreationDate"', 's1."CreationDate"', 'e."CreationDate"'), 'decay_at': 's0."CreationDate"', 'root_key': None, 'depth': 2}, {'table': 'posts', 'relation': '"postHistory" s0 JOIN "posts" e ON s0."PostId" = e."Id"', 'entity': 's0."UserId"', 'cutoffs': ('s0."CreationDate"', 'e."CreationDate"'), 'decay_at': 's0."CreationDate"', 'root_key': None, 'depth': 1}, {'table': 'posts', 'relation': '"postHistory" s0 JOIN "posts" s1 ON s0."PostId" = s1."Id" JOIN "posts" e ON s1."ParentId" = e."Id"', 'entity': 's0."UserId"', 'cutoffs': ('s0."CreationDate"', 's1."CreationDate"', 'e."CreationDate"'), 'decay_at': 's0."CreationDate"', 'root_key': None, 'depth': 2}, {'table': 'posts', 'relation': '"votes" s0 JOIN "posts" e ON s0."PostId" = e."Id"', 'entity': 's0."UserId"', 'cutoffs': ('s0."CreationDate"', 'e."CreationDate"'), 'decay_at': 's0."CreationDate"', 'root_key': None, 'depth': 1}, {'table': 'posts', 'relation': '"votes" s0 JOIN "posts" s1 ON s0."PostId" = s1."Id" JOIN "posts" e ON s1."ParentId" = e."Id"', 'entity': 's0."UserId"', 'cutoffs': ('s0."CreationDate"', 's1."CreationDate"', 'e."CreationDate"'), 'decay_at': 's0."CreationDate"', 'root_key': None, 'depth': 2}, {'table': 'posts', 'relation': '"posts" e', 'entity': 'e."OwnerUserId"', 'cutoffs': ('e."CreationDate"',), 'decay_at': 'e."CreationDate"', 'root_key': 'OwnerUserId', 'depth': 0}, {'table': 'posts', 'relation': '"posts" s0 JOIN "posts" e ON s0."ParentId" = e."Id"', 'entity': 's0."OwnerUserId"', 'cutoffs': ('s0."CreationDate"', 'e."CreationDate"'), 'decay_at': 's0."CreationDate"', 'root_key': None, 'depth': 1}, {'table': 'posts', 'relation': '"posts" s0 JOIN "posts" s1 ON s0."ParentId" = s1."Id" JOIN "posts" e ON s1."ParentId" = e."Id"', 'entity': 's0."OwnerUserId"', 'cutoffs': ('s0."CreationDate"', 's1."CreationDate"', 'e."CreationDate"'), 'decay_at': 's0."CreationDate"', 'root_key': None, 'depth': 2}], 'badges': [{'table': 'badges', 'relation': '"badges" e', 'entity': 'e."UserId"', 'cutoffs': ('e."Date"',), 'decay_at': 'e."Date"', 'root_key': 'UserId', 'depth': 0}], 'postHistory': [{'table': 'postHistory', 'relation': '"postHistory" e', 'entity': 'e."UserId"', 'cutoffs': ('e."CreationDate"',), 'decay_at': 'e."CreationDate"', 'root_key': 'UserId', 'depth': 0}], 'votes': [{'table': 'votes', 'relation': '"votes" e', 'entity': 'e."UserId"', 'cutoffs': ('e."CreationDate"',), 'decay_at': 'e."CreationDate"', 'root_key': 'UserId', 'depth': 0}], 'postLinks': [{'table': 'postLinks', 'relation': '"posts" s JOIN "postLinks" e ON s."Id"=e."PostId"', 'entity': 's."OwnerUserId"', 'cutoffs': ('s."CreationDate"', 'e."CreationDate"'), 'decay_at': 'e."CreationDate"', 'root_key': None, 'depth': 1}, {'table': 'postLinks', 'relation': '"posts" s JOIN "postLinks" e ON s."Id"=e."RelatedPostId"', 'entity': 's."OwnerUserId"', 'cutoffs': ('s."CreationDate"', 'e."CreationDate"'), 'decay_at': 'e."CreationDate"', 'root_key': None, 'depth': 1}]}, 'fields': [['posts', 'PostTypeId', 'e."PostTypeId"'], ['badges', 'Class', 'e."Class"'], ['badges', 'Name', 'e."Name"'], ['badges', 'TagBased', 'e."TagBased"'], ['postHistory', 'PostHistoryTypeId', 'e."PostHistoryTypeId"'], ['postHistory', 'ContentLicense', 'e."ContentLicense"'], ['votes', 'VoteTypeId', 'e."VoteTypeId"'], ['postLinks', 'LinkTypeId', 'e."LinkTypeId"']]}, 'rel-amazon/item-churn': {'root': ('product', 'product_id', None), 'tables': ['product', 'customer', 'review'], 'entity': 'product_id', 'clock': 'timestamp', 'half': 180.0, 'routes': {'product': [{'table': 'product', 'relation': '"product" e', 'entity': 'e."product_id"', 'cutoffs': (), 'decay_at': None, 'root_key': None, 'depth': 0}], 'review': [{'table': 'review', 'relation': '"review" e', 'entity': 'e."product_id"', 'cutoffs': ('e."review_time"',), 'decay_at': 'e."review_time"', 'root_key': 'product_id', 'depth': 0}], 'customer': [{'table': 'customer', 'relation': '"review" s0 JOIN "customer" e ON s0."customer_id" = e."customer_id"', 'entity': 's0."product_id"', 'cutoffs': ('s0."review_time"',), 'decay_at': 's0."review_time"', 'root_key': None, 'depth': 1}]}, 'fields': [['product', 'category', 'unnest(list_distinct(e."category"))'], ['product', 'brand', 'e."brand"'], ['review', 'verified', 'e."verified"']]}, 'rel-stack/user-badge': {'root': ('users', 'Id', 'CreationDate'), 'tables': ['comments', 'badges', 'postLinks', 'postHistory', 'votes', 'users', 'posts'], 'entity': 'UserId', 'clock': 'timestamp', 'half': 180.0, 'routes': {'users': [{'table': 'users', 'relation': '"users" e', 'entity': 'e."Id"', 'cutoffs': ('e."CreationDate"',), 'decay_at': None, 'root_key': None, 'depth': 0}], 'comments': [{'table': 'comments', 'relation': '"comments" e', 'entity': 'e."UserId"', 'cutoffs': ('e."CreationDate"',), 'decay_at': 'e."CreationDate"', 'root_key': 'UserId', 'depth': 0}], 'posts': [{'table': 'posts', 'relation': '"comments" s0 JOIN "posts" e ON s0."PostId" = e."Id"', 'entity': 's0."UserId"', 'cutoffs': ('s0."CreationDate"', 'e."CreationDate"'), 'decay_at': 's0."CreationDate"', 'root_key': None, 'depth': 1}, {'table': 'posts', 'relation': '"comments" s0 JOIN "posts" s1 ON s0."PostId" = s1."Id" JOIN "posts" e ON s1."ParentId" = e."Id"', 'entity': 's0."UserId"', 'cutoffs': ('s0."CreationDate"', 's1."CreationDate"', 'e."CreationDate"'), 'decay_at': 's0."CreationDate"', 'root_key': None, 'depth': 2}, {'table': 'posts', 'relation': '"postHistory" s0 JOIN "posts" e ON s0."PostId" = e."Id"', 'entity': 's0."UserId"', 'cutoffs': ('s0."CreationDate"', 'e."CreationDate"'), 'decay_at': 's0."CreationDate"', 'root_key': None, 'depth': 1}, {'table': 'posts', 'relation': '"postHistory" s0 JOIN "posts" s1 ON s0."PostId" = s1."Id" JOIN "posts" e ON s1."ParentId" = e."Id"', 'entity': 's0."UserId"', 'cutoffs': ('s0."CreationDate"', 's1."CreationDate"', 'e."CreationDate"'), 'decay_at': 's0."CreationDate"', 'root_key': None, 'depth': 2}, {'table': 'posts', 'relation': '"votes" s0 JOIN "posts" e ON s0."PostId" = e."Id"', 'entity': 's0."UserId"', 'cutoffs': ('s0."CreationDate"', 'e."CreationDate"'), 'decay_at': 's0."CreationDate"', 'root_key': None, 'depth': 1}, {'table': 'posts', 'relation': '"votes" s0 JOIN "posts" s1 ON s0."PostId" = s1."Id" JOIN "posts" e ON s1."ParentId" = e."Id"', 'entity': 's0."UserId"', 'cutoffs': ('s0."CreationDate"', 's1."CreationDate"', 'e."CreationDate"'), 'decay_at': 's0."CreationDate"', 'root_key': None, 'depth': 2}, {'table': 'posts', 'relation': '"posts" e', 'entity': 'e."OwnerUserId"', 'cutoffs': ('e."CreationDate"',), 'decay_at': 'e."CreationDate"', 'root_key': 'OwnerUserId', 'depth': 0}, {'table': 'posts', 'relation': '"posts" s0 JOIN "posts" e ON s0."ParentId" = e."Id"', 'entity': 's0."OwnerUserId"', 'cutoffs': ('s0."CreationDate"', 'e."CreationDate"'), 'decay_at': 's0."CreationDate"', 'root_key': None, 'depth': 1}, {'table': 'posts', 'relation': '"posts" s0 JOIN "posts" s1 ON s0."ParentId" = s1."Id" JOIN "posts" e ON s1."ParentId" = e."Id"', 'entity': 's0."OwnerUserId"', 'cutoffs': ('s0."CreationDate"', 's1."CreationDate"', 'e."CreationDate"'), 'decay_at': 's0."CreationDate"', 'root_key': None, 'depth': 2}], 'badges': [{'table': 'badges', 'relation': '"badges" e', 'entity': 'e."UserId"', 'cutoffs': ('e."Date"',), 'decay_at': 'e."Date"', 'root_key': 'UserId', 'depth': 0}], 'postHistory': [{'table': 'postHistory', 'relation': '"postHistory" e', 'entity': 'e."UserId"', 'cutoffs': ('e."CreationDate"',), 'decay_at': 'e."CreationDate"', 'root_key': 'UserId', 'depth': 0}], 'votes': [{'table': 'votes', 'relation': '"votes" e', 'entity': 'e."UserId"', 'cutoffs': ('e."CreationDate"',), 'decay_at': 'e."CreationDate"', 'root_key': 'UserId', 'depth': 0}], 'postLinks': [{'table': 'postLinks', 'relation': '"posts" s JOIN "postLinks" e ON s."Id"=e."PostId"', 'entity': 's."OwnerUserId"', 'cutoffs': ('s."CreationDate"', 'e."CreationDate"'), 'decay_at': 'e."CreationDate"', 'root_key': None, 'depth': 1}, {'table': 'postLinks', 'relation': '"posts" s JOIN "postLinks" e ON s."Id"=e."RelatedPostId"', 'entity': 's."OwnerUserId"', 'cutoffs': ('s."CreationDate"', 'e."CreationDate"'), 'decay_at': 'e."CreationDate"', 'root_key': None, 'depth': 1}]}, 'fields': [['posts', 'PostTypeId', 'e."PostTypeId"'], ['badges', 'Class', 'e."Class"'], ['badges', 'Name', 'e."Name"'], ['badges', 'TagBased', 'e."TagBased"'], ['postHistory', 'PostHistoryTypeId', 'e."PostHistoryTypeId"'], ['postHistory', 'ContentLicense', 'e."ContentLicense"'], ['votes', 'VoteTypeId', 'e."VoteTypeId"'], ['postLinks', 'LinkTypeId', 'e."LinkTypeId"']]}, 'rel-hm/user-churn': {'root': ('customer', 'customer_id', None), 'tables': ['article', 'customer', 'transactions'], 'entity': 'customer_id', 'clock': 'timestamp', 'half': 180.0, 'routes': {'customer': [{'table': 'customer', 'relation': '"customer" e', 'entity': 'e."customer_id"', 'cutoffs': (), 'decay_at': None, 'root_key': None, 'depth': 0}], 'transactions': [{'table': 'transactions', 'relation': '"transactions" e', 'entity': 'e."customer_id"', 'cutoffs': ('e."t_dat"',), 'decay_at': 'e."t_dat"', 'root_key': 'customer_id', 'depth': 0}], 'article': [{'table': 'article', 'relation': '"transactions" s0 JOIN "article" e ON s0."article_id" = e."article_id"', 'entity': 's0."customer_id"', 'cutoffs': ('s0."t_dat"',), 'decay_at': 's0."t_dat"', 'root_key': None, 'depth': 1}]}, 'fields': [['transactions', 'sales_channel_id', 'e."sales_channel_id"'], ['article', 'product_code', 'e."product_code"'], ['article', 'prod_name', 'e."prod_name"'], ['article', 'product_type_no', 'e."product_type_no"'], ['article', 'product_type_name', 'e."product_type_name"'], ['article', 'product_group_name', 'e."product_group_name"'], ['article', 'graphical_appearance_no', 'e."graphical_appearance_no"'], ['article', 'graphical_appearance_name', 'e."graphical_appearance_name"'], ['article', 'colour_group_code', 'e."colour_group_code"'], ['article', 'colour_group_name', 'e."colour_group_name"'], ['article', 'perceived_colour_value_id', 'e."perceived_colour_value_id"'], ['article', 'perceived_colour_value_name', 'e."perceived_colour_value_name"'], ['article', 'perceived_colour_master_id', 'e."perceived_colour_master_id"'], ['article', 'perceived_colour_master_name', 'e."perceived_colour_master_name"'], ['article', 'department_no', 'e."department_no"'], ['article', 'department_name', 'e."department_name"'], ['article', 'index_code', 'e."index_code"'], ['article', 'index_name', 'e."index_name"'], ['article', 'index_group_no', 'e."index_group_no"'], ['article', 'index_group_name', 'e."index_group_name"'], ['article', 'section_no', 'e."section_no"'], ['article', 'section_name', 'e."section_name"'], ['article', 'garment_group_no', 'e."garment_group_no"'], ['article', 'garment_group_name', 'e."garment_group_name"']]}, 'rel-amazon/user-churn': {'root': ('customer', 'customer_id', None), 'tables': ['product', 'customer', 'review'], 'entity': 'customer_id', 'clock': 'timestamp', 'half': 180.0, 'routes': {'customer': [{'table': 'customer', 'relation': '"customer" e', 'entity': 'e."customer_id"', 'cutoffs': (), 'decay_at': None, 'root_key': None, 'depth': 0}], 'review': [{'table': 'review', 'relation': '"review" e', 'entity': 'e."customer_id"', 'cutoffs': ('e."review_time"',), 'decay_at': 'e."review_time"', 'root_key': 'customer_id', 'depth': 0}], 'product': [{'table': 'product', 'relation': '"review" s0 JOIN "product" e ON s0."product_id" = e."product_id"', 'entity': 's0."customer_id"', 'cutoffs': ('s0."review_time"',), 'decay_at': 's0."review_time"', 'root_key': None, 'depth': 1}]}, 'fields': [['review', 'verified', 'e."verified"'], ['product', 'category', 'unnest(list_distinct(e."category"))'], ['product', 'brand', 'e."brand"']]}}

@dataclass(frozen=True)
class AttributeRoute:
    table: str
    relation: str
    entity: str
    cutoffs: tuple
    decay_at: str | None
    root_key: str | None = None
    depth: int = 0

    @property
    def alias(self):
        return "e"


def sql_name(name):
    return '"' + name.replace('"', '""') + '"'


def snapshots_db(data_root, dataset, tables, scratch):
    db = duckdb.connect(config={**duckdb_budget(4, "3GB"), "temp_directory": str(scratch)})
    for table in tables:
        db.read_parquet(str(data_root / dataset / "db" / f"{table}.parquet")).create_view(table)
    return db


def set_cutoff(db, cutoff):
    db.execute("SET VARIABLE snapshot = ?", [pd.Timestamp(cutoff).tz_localize(None).to_pydatetime()])


def causal_filter(clock, alias):
    return f"{alias}.{sql_name(clock)} < getvariable('snapshot')" if clock else "TRUE"


def snapshot_assoc(counts, column_mass, row_snapshot):
    row_mass = np.asarray(counts.sum(axis=1, dtype=np.float64)).ravel()
    global_mass = column_mass.sum(axis=1)
    result = counts.tocoo(copy=True)
    snapshots = row_snapshot[result.row]
    denominator = row_mass[result.row] * column_mass[snapshots, result.col]
    assert np.all(denominator > 0), "A query edge is missing from its visible snapshot"
    result.data = cuda_positive_log_lift(result.data, global_mass[snapshots], denominator).astype(np.float32)
    result = result.tocsr()
    result.eliminate_zeros()
    return result


def attribute_edge_query(table, expr, paths, half_life):
    parts = []
    for path in paths[table]:
        # (I + 0.5P)^2 yields weights 1, 1 and 0.25 for 0, 1 and 2 parent links.
        weight = "0.25" if path.depth == 2 else "1.0"
        if path.decay_at:
            weight += (f" * pow(2., -greatest(epoch(getvariable('snapshot'))-epoch({path.decay_at}),0.)"
                       f"/{half_life * SECONDS_PER_DAY:.17g})")
        where = " AND ".join(f"{clock} < getvariable('snapshot')" for clock in path.cutoffs) or "TRUE"
        parts.append(f"SELECT {path.entity} AS entity, {expr} AS label, {weight} AS w "
                     f"FROM {path.relation} WHERE {where}")
    return " UNION ALL ".join(parts)


def attribute_snapshot(db, labels, paths, half_life, n_rows):
    keys, masses, rows, cols, values = [], [], [], [], []
    for (table, field), expression in labels.items():
        edge_query = attribute_edge_query(table, expression, paths, half_life)
        db.execute(f"""CREATE OR REPLACE TEMP VIEW token_edges AS
            SELECT e.entity, e.label, e.w FROM ({edge_query}) e
            JOIN visible_root r USING (entity) WHERE e.label IS NOT NULL""")
        db.execute(f"""CREATE OR REPLACE TEMP TABLE token_mass AS
            SELECT label, (row_number() OVER (ORDER BY label)-1+{len(keys)})::INT AS token, mass
            FROM (SELECT label, sum(w::DOUBLE) AS mass FROM token_edges GROUP BY label)""")
        tokens = db.execute("SELECT label, mass FROM token_mass ORDER BY token").fetchnumpy()
        keys.extend((table, field, label) for label in tokens["label"])
        masses.extend(tokens["mass"])
        entries = db.execute("""SELECT q.row_id, m.token, sum(e.w::DOUBLE)::FLOAT AS weight
             FROM token_edges e JOIN query_root q USING (entity) JOIN token_mass m USING (label)
             GROUP BY q.row_id, m.token""").fetchnumpy()
        rows.append(entries["row_id"])
        cols.append(entries["token"])
        values.append(entries["weight"])
    if not rows:
        return sparse.csr_matrix((n_rows, 0), dtype=np.float32), keys
    counts = sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                               shape=(n_rows, len(keys)))
    assoc = snapshot_assoc(counts, np.asarray(masses)[None, :], np.zeros(n_rows, dtype=np.int32))
    return assoc, keys


def align_vocab(assoc, keys, training_vocab):
    col_ids = np.array([training_vocab.get(key, -1) for key in keys], dtype=np.int32)
    coo = assoc.tocoo()
    mapped = col_ids[coo.col]
    ok = mapped >= 0
    return sparse.csr_matrix((coo.data[ok], (coo.row[ok], mapped[ok])),
                             shape=(assoc.shape[0], len(training_vocab)))


def exact_top_svd(matrix, rank, seed=42, tolerance=1e-10):
    P=matrix.astype(np.float64,copy=True)
    small=min(P.shape)
    if rank < 1 or rank >= small:raise ValueError(('Invalid SVD rank',P.shape,rank))
    v0=np.random.default_rng(seed).standard_normal(small)
    u,s,vh=svds(P,k=rank,which='LM',tol=tolerance,v0=v0,return_singular_vectors=True)
    order=np.argsort(s)[::-1];s=s[order];u=u[:,order];v=vh[order,:].T
    scale=max(float(s[0]),np.finfo(np.float64).tiny)
    res_left=np.linalg.norm(P@v-u*s[None,:],axis=0)/scale
    res_right=np.linalg.norm(P.T@u-v*s[None,:],axis=0)/scale
    orth_u=np.linalg.norm(u.T@u-np.eye(rank),ord=2)
    orth_v=np.linalg.norm(v.T@v-np.eye(rank),ord=2)
    residual=float(max(res_left.max(),res_right.max(),orth_u,orth_v))
    if not np.isfinite(residual) or residual>1e-7:raise ArithmeticError(('SVD verification failed',residual))
    maxpos=np.argmax(np.abs(v),axis=0)
    signs=np.where(v[maxpos,np.arange(rank)]<0,-1.,1.)
    v*=signs[None,:]
    return v.astype(np.float32),s.astype(np.float32),{'solver':'scipy.sparse.linalg.svds/ARPACK','solver_tolerance':tolerance,'seed':seed,'relative_residual_max':residual,'left_residuals':res_left.tolist(),'right_residuals':res_right.tolist(),'orthogonality_u':float(orth_u),'orthogonality_v':float(orth_v),'matrix_shape':list(P.shape),'matrix_nnz':int(P.nnz)}


def fit_projection(assoc, exact_top_svd, *, legacy_attribute=False, width=WIDTH):
    rank = min(width, min(assoc.shape) - 1)
    if rank <= 0 or not assoc.nnz:
        return None, {"rank": 0, "matrix_shape": list(assoc.shape)}
    basis, singular, metadata = exact_top_svd(assoc, rank, seed=42, tolerance=1e-10)
    weights = np.maximum(singular, np.float32(1e-12)) ** np.float32(-0.2)
    values = cuda_spmm(assoc, basis)
    if legacy_attribute:
        std = values.std(axis=0)
        null = (~np.isfinite(std)) | (std <= max(float(std.max()) * 1e-12, 1e-15))
        basis[:, null] = 0
        values[:, null] = 0
    values *= weights
    scaler = StandardScaler().fit(values)
    mean = scaler.mean_.astype(np.float32)
    scale = scaler.scale_.astype(np.float32)
    if legacy_attribute:
        near = scale < np.float32(1e-4)
        basis[:, near] = 0
        mean[near], scale[near] = 0, 1
    return (basis, weights, mean, scale), {**metadata, "rank": rank, "singular_values": singular.tolist()}


def apply_projection(assoc, state, *, width=WIDTH):
    out = np.zeros((assoc.shape[0], width), dtype=np.float32)
    if state is not None:
        basis, weights, mean, scale = state
        out[:, :len(weights)] = (cuda_spmm(assoc, basis) * weights - mean) / scale
    return out


@dataclass
class Field:
    name: str
    keys: np.ndarray
    counts: sparse.csr_matrix
    mass: np.ndarray


def load_field(db, routes, expr, root_clock, dates, nrows, half_life):
    # Reuse the archived cutoff and decay expressions. Root creation is an
    # additional cutoff on every route because the margins use visible roots.
    pieces = []
    for route in routes:
        clocks = list(route.cutoffs) + (["r.root_time"] if root_clock else [])
        start = f"greatest({','.join(clocks)})" if clocks else "TIMESTAMP_NS '-infinity'"
        nonnull = " AND ".join(f"{col} IS NOT NULL" for col in clocks) or "TRUE"
        decay = f"epoch({route.decay_at})" if route.decay_at else "NULL::DOUBLE"
        weight = "0.25" if route.depth == 2 else "1.0"
        pieces.append(f"""SELECT r.entity, CAST({expr} AS VARCHAR) AS token, {start} AS available,
                {decay} AS decay, {weight}::DOUBLE AS weight
            FROM {route.relation} JOIN causal_roots r ON {route.entity}=r.entity WHERE {nonnull}""")
    raw = " UNION ALL ".join(pieces)
    db.execute(f"""CREATE OR REPLACE TEMP TABLE edges AS SELECT e.entity,e.token,e.decay,e.weight,
            d.day,e.available FROM ({raw}) e ASOF JOIN query_dates d ON e.available < d.cutoff
            WHERE e.token IS NOT NULL""")
    db.execute("""CREATE OR REPLACE TEMP TABLE mapping AS SELECT token,
        (row_number() OVER (ORDER BY token)-1)::INTEGER tid FROM (SELECT DISTINCT token FROM edges)""")
    keys = db.execute("SELECT token FROM mapping ORDER BY tid").fetchnumpy()["token"]
    db.execute("""CREATE OR REPLACE TEMP TABLE numbered AS SELECT e.entity,m.tid,e.decay,e.weight,
            e.day,e.available FROM edges e JOIN mapping m USING(token)""")
    delay = f"pow(2.,-greatest(epoch(d.cutoff)-e.decay,0.)/{half_life:.17g})"
    additions = db.execute(f"""SELECT e.day,e.tid,e.decay IS NOT NULL moving,
            sum(e.weight * CASE WHEN e.decay IS NULL THEN 1. ELSE {delay} END) w
        FROM numbered e JOIN query_dates d USING(day)
        GROUP BY e.day,e.tid,moving ORDER BY e.day""").fetchnumpy()
    mass = np.zeros((len(dates),len(keys)),np.float64)
    fixed = np.zeros(len(keys),np.float64)
    moving = fixed.copy()
    days = additions["day"]
    boundaries = np.searchsorted(days,np.arange(len(dates)+1))
    for i in range(len(dates)):
        if i:
            moving *= np.exp2(-(dates[i]-dates[i-1]).total_seconds()/half_life)
        sl = slice(boundaries[i],boundaries[i+1])
        tid, dyn, amount = (additions[k][sl] for k in ("tid","moving","w"))
        moving[tid[dyn]] += amount[dyn]
        fixed[tid[~dyn]] += amount[~dyn]
        mass[i] = fixed+moving
    q = db.execute(f"""SELECT d.row_id,e.tid,
        sum(e.weight * CASE WHEN e.decay IS NULL THEN 1. ELSE {delay} END)::FLOAT w
        FROM numbered e JOIN queries d ON d.entity=e.entity AND e.available<d.cutoff
        GROUP BY d.row_id,e.tid""").fetchnumpy()
    counts = sparse.csr_matrix((q["w"],(q["row_id"],q["tid"])),shape=(nrows,len(keys)),dtype=np.float32)
    return keys,counts,mass


def count_fields(db, fields, routes, half_life, n_rows):
    """Use the same edges, token masses and float32 query counts as attribute_snapshot."""
    blocks = []
    for (table, field), expression in fields.items():
        edges = attribute_edge_query(table, f"CAST({expression} AS VARCHAR)", routes, half_life)
        db.execute(f"""CREATE OR REPLACE TEMP VIEW token_edges AS
            SELECT e.entity, e.label, e.w FROM ({edges}) e
            JOIN visible_root r USING(entity) WHERE e.label IS NOT NULL""")
        db.execute("""CREATE OR REPLACE TEMP TABLE token_mass AS
            SELECT label,(row_number() OVER (ORDER BY label)-1)::INT token,mass
            FROM (SELECT label,sum(w::DOUBLE) mass FROM token_edges GROUP BY label)""")
        tokens = db.sql("SELECT label,mass FROM token_mass ORDER BY token").fetchnumpy()
        entries = db.sql("""SELECT q.row_id,m.token,sum(e.w::DOUBLE)::FLOAT AS weight
            FROM token_edges e JOIN query_root q USING(entity) JOIN token_mass m USING(label)
            GROUP BY q.row_id,m.token""").fetchnumpy()
        counts = sparse.csr_matrix((entries["weight"], (entries["row_id"], entries["token"])),
                                   shape=(n_rows, len(tokens["label"])), dtype=np.float32)
        keys = [(table, field, label) for label in tokens["label"]]
        blocks.append((".".join([table, field]), counts, keys, tokens["mass"]))
    return blocks


def as_assoc(blocks, fields):
    kept = [(mat, keys, mass) for field, mat, keys, mass in blocks if field in fields]
    counts = sparse.hstack([mat for mat, _, _ in kept], format="csr")
    mass = np.concatenate([mass for _, _, mass in kept])
    keys = [key for _, keys, _ in kept for key in keys]
    return snapshot_assoc(counts, mass[None, :], np.zeros(counts.shape[0], dtype=np.int32)), keys


def set_visible_root(db, root, pk, clock, cutoff):
    set_cutoff(db, cutoff)
    db.execute(f"""CREATE OR REPLACE TEMP TABLE visible_root AS
        SELECT r.{sql_name(pk)} AS entity FROM {sql_name(root)} r
        WHERE {causal_filter(clock, 'r')}""")


def write_json(path, obj):
    temp=path.with_suffix(".partial.json")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    temp.replace(path)


def field_relation(routes, expr, root_clock, half_life, epoch):
    branches=[]
    for path in routes:
        clocks=[f"cast({c} as timestamp_ns)" for c in path.cutoffs]
        if root_clock:
            clocks.append("r.root_time")
        observable="greatest("+",".join(clocks)+")" if clocks else "TIMESTAMP_NS '-infinity'"
        present=" AND ".join(c+" IS NOT NULL" for c in clocks) or "TRUE"
        weight="0.25" if path.depth==2 else "1.0"
        if path.decay_at:
            weight+=f" * pow(2.,(epoch({path.decay_at})-{epoch:.17g})/{half_life*86400.:.17g})"
        branches.append(f"""SELECT r.rid,{observable} AS observable,cast({expr} AS VARCHAR) AS label,{weight} AS mass
            FROM {path.relation} JOIN roots r ON r.entity={path.entity} WHERE {present}""")
    return " UNION ALL ".join(branches)


def create_daily_assoc(item, tag, kept):
    folder=item.base/("_assoc_"+tag)
    folder.mkdir(exist_ok=True)
    field_dirs=[item.cache/name for name in kept]
    known_groups=[np.load(d/"known.npy") for d in field_dirs]
    for shot,_ in enumerate(item.batches):
        dest=folder/f"shot_{shot}"
        if (dest/"complete.json").exists():
            continue
        dest.mkdir(exist_ok=True)
        mass=[np.load(dr/f"{shot}.mass.npy") for dr in field_dirs]
        blocks=[sparse.load_npz(dr/f"{shot}.npz") for dr in field_dirs]
        # Row and graph marginals include held-out tokens before projection.
        row_mass=sum(np.asarray(block.sum(axis=1,dtype=np.float64)).ravel() for block in blocks)
        total=sum(float(m.sum()) for m in mass)
        pieces=[]
        for block, full, known in zip(blocks,mass,known_groups):
            co=block[:,known].tocoo()
            data=co.data.astype(np.float64)
            denom=row_mass[co.row]*full[known[co.col]]
            assert (denom>0).all()
            co.data=cuda_positive_log_lift(data,total,denom).astype(np.float32)
            co.eliminate_zeros()
            pieces.append(co.tocsr())
        assoc=sparse.hstack(pieces,format="csr")
        for key in ("indices","indptr","data"):
            np.save(dest/(key+".npy"),getattr(assoc,key))
        write_json(dest/"complete.json",{"shape":list(assoc.shape),"nnz":assoc.nnz,
                                         "full_population_total_mass":total})
    return folder


def load_shot(folder, shot):
    path=folder/f"shot_{shot}"
    meta=json.loads((path/"complete.json").read_text())
    arrays=[np.load(path/(k+".npy"),mmap_mode="r") for k in ("data","indices","indptr")]
    return sparse.csr_matrix(tuple(arrays),shape=tuple(meta["shape"]),copy=False)



def category_frames(task, data_root):
    cfg = CATEGORY_SCHEMAS[task]
    ds, name = task.split('/')
    ent, clock = cfg['entity'], cfg['clock']
    return [pd.read_parquet(data_root / ds / 'tasks' / name / (s+'.parquet'), columns=[ent,clock])
            .rename(columns={ent:'entity',clock:'timestamp'}).reset_index(drop=True) for s in SPLITS]


def category_metadata(task, data_root):
    cfg = CATEGORY_SCHEMAS[task]
    ds = task.split('/')[0]
    files = {t:data_root/ds/'db'/(t+'.parquet') for t in cfg['tables']}
    paths = {t:[AttributeRoute(**p) for p in group] for t,group in cfg['routes'].items()}
    fields = {(t,f):expr for t,f,expr in cfg['fields']}
    # Reuse N's actual parquet schema, typed expressions and dated routes.
    import server_port_numeric_time as num
    from types import SimpleNamespace
    g=SimpleNamespace(SCHEMAS=num.SCHEMAS, TASKS=num.TASKS,
                      CONFIG={"forbidden_graph_fields":num.FORBIDDEN_GRAPH_FIELDS})
    _, db_files, inferred_paths, _ = num.attribute_sources(num,g,ds,task.split("/")[1],data_root)
    declared = num.attribute_fields(num,g,ds,db_files,inferred_paths)
    for k,expr in declared["categorical"].items():
        if k not in fields:
            fields[k]=expr
            paths.setdefault(k[0],inferred_paths[k[0]])
    files.update(db_files)
    return cfg['root'], files, paths, fields, cfg['half']


def save_category(output, split, array):
    if array.ndim != 2 or array.shape[1] > WIDTH or not np.isfinite(array).all():
        raise ValueError(f'Invalid categorical matrix {split}: {array.shape}')
    path=output/f'categorical_{split}.npy'
    tmp=path.with_suffix('.partial.npy')
    np.save(tmp,array,allow_pickle=False)
    tmp.replace(path)


def compact_categories(task,data_root,output):
    ds = task.split('/')[0]
    (root,pk,clock),files,paths,fields,half_life = category_metadata(task,data_root)
    frames = category_frames(task,data_root)
    cutoffs = [frames[0].timestamp.max()]
    query = pd.concat(frames,ignore_index=True).rename(columns={"timestamp":"cutoff"})
    query["cutoff"] = pd.to_datetime(query.cutoff,utc=True).dt.tz_localize(None)
    assert not query.duplicated(["entity","cutoff"]).any()
    query["row_id"] = np.arange(len(query))
    dates = pd.DatetimeIndex(sorted(set(query.cutoff) | {pd.Timestamp(cutoffs[0]).tz_localize(None)}))
    row_day = dates.get_indexer(query.cutoff)
    last = dates.get_loc(pd.Timestamp(cutoffs[0]).tz_localize(None))
    assert last==dates.get_loc(query.cutoff.iloc[:len(frames[0])].max())
    query["day"] = row_day
    date_table = pd.DataFrame({"day":np.arange(len(dates)),"cutoff":dates})
    blocks = []
    with snapshots_db(data_root,ds,files,output) as db:
        db.register("queries",query)
        db.register("query_dates",date_table)
        root_time = sql_name(clock) if clock else "NULL::TIMESTAMP_NS"
        db.execute(f"CREATE TEMP TABLE causal_roots AS SELECT {sql_name(pk)} entity,{root_time} root_time FROM {sql_name(root)}")
        visible = db.sql("SELECT d.row_id FROM queries d JOIN causal_roots r ON d.entity=r.entity " +
                         ("WHERE r.root_time<d.cutoff " if clock else "") + "ORDER BY d.row_id").fetchnumpy()["row_id"]
        ntrain = len(frames[0])
        fit_rows = visible[visible<ntrain]
        for key,expr in fields.items():
            field = ".".join(key)
            keys,counts,mass = load_field(db,paths[key[0]],expr,clock,dates,len(query),half_life*86400.)
            blocks.append(Field(field,keys,counts,mass))
            print(task,field,len(keys),counts.nnz,flush=True)
        full_counts = sparse.hstack([b.counts for b in blocks],format="csr")
        full_mass = np.hstack([b.mass for b in blocks])
        known = np.flatnonzero(full_mass[last]>0)
        assoc = snapshot_assoc(full_counts,full_mass,row_day)[:,known].tocsr()
        state,svd = fit_projection(assoc[fit_rows], exact_top_svd, legacy_attribute=True)
        if state is None or svd['rank'] != WIDTH:
            raise ValueError((task,svd))
        vectors = apply_projection(assoc,state)
        for split,mat in zip(SPLITS,np.split(vectors,np.cumsum([len(f) for f in frames])[:-1])):
            save_category(output,split,mat)



def temporal_categories(task,data_root,output):
    ds = task.split('/')[0]
    frames = category_frames(task,data_root)
    (root,pk,clock),files,paths,fields,half = category_metadata(task,data_root)
    labels = {k:f'CAST({v} AS VARCHAR)' for k,v in fields.items()}
    group_names = ('rel-avito/user-clicks','rel-avito/user-visits') if ds=='rel-avito' else (task,)
    queries = {t:frames if t==task else category_frames(t,data_root) for t in group_names}
    with snapshots_db(data_root,ds,files,output) as db:
        for ix,(split,frame) in enumerate(zip(SPLITS,frames)):
            matrices,indices,fitted=[],[],[]
            dates=sorted(set(day for t in group_names for day in queries[t][ix].timestamp.unique()))
            for day in dates:
                groups=[queries[t][ix].loc[queries[t][ix].timestamp.eq(day)] for t in group_names]
                group=groups[group_names.index(task)]
                users=pd.Index(pd.unique(pd.concat([g.entity for g in groups],ignore_index=True)))
                set_visible_root(db,root,pk,clock,day)
                db.register('query_root',pd.DataFrame({'entity':users,'row_id':np.arange(len(users),dtype=np.int32)}))
                visible=np.zeros(len(users),dtype=bool)
                visible[db.sql('SELECT q.row_id FROM query_root q JOIN visible_root r USING(entity)').fetchnumpy()['row_id']]=True
                if task=='rel-event/user-ignore':
                    block,keys=attribute_snapshot(db,labels,paths,half,len(users))
                else:
                    counts=count_fields(db,fields,paths,half,len(users))
                    block,keys=as_assoc(counts,tuple('.'.join(key) for key in fields))
                sub=users.get_indexer(group.entity)
                if (sub<0).any():
                    raise ValueError('Query keys missing from dated batch')
                matrices.append((block[sub],keys))
                indices.extend(group.index.tolist())
                fitted.extend(group.index[visible[sub]].tolist())
                db.unregister('query_root')
            if split=='train':
                vocab={key:i for i,key in enumerate(matrices[-1][1])}
            joined=sparse.vstack([align_vocab(m,k,vocab) for m,k in matrices],format='csr')[np.argsort(indices)]
            if split=='train':
                state,svd=fit_projection(joined[np.sort(np.asarray(fitted,dtype=np.int64))],exact_top_svd,legacy_attribute=True)
                if state is None or svd['rank']!=WIDTH:
                    raise ValueError((task,svd))
            save_category(output,split,apply_projection(joined,state))


class DailyCategory:
    def __init__(self, task, data_root, output):
        self.task = task
        self.base = output
        self.cache = self.base/'_counts'
        self.cache.mkdir(parents=True,exist_ok=True)
        self.frames = category_frames(task,data_root)
        (rt,pk,clock),files,self.routes,self.fields,self.half=category_metadata(task,data_root)
        self.clock=clock
        self.train_date=pd.Timestamp(self.frames[0].timestamp.max()).tz_localize(None)
        self.db=duckdb.connect(config={**duckdb_budget(3, "2500MB"),"temp_directory":str(self.cache/"ducktmp")})
        for table,path in files.items():
            self.db.read_parquet(str(path)).create_view(table)
        roots=pd.read_parquet(files[rt],columns=[pk]+([clock] if clock else []))
        self.entities=pd.Index(roots[pk])
        assert self.entities.is_unique
        self.root_count=len(roots)
        self.roots=roots.rename(columns={pk:"entity",clock:"root_time"})
        if not clock:
            self.roots["root_time"]=pd.NaT
        self.roots["rid"]=np.arange(len(roots),dtype=np.int32)
        self.db.register("roots",self.roots)
        self.batches=[]
        for split,frame in zip(SPLITS,self.frames):
            for day,g in frame.groupby("timestamp",sort=True):
                idx=self.entities.get_indexer(g.entity)
                visible=idx>=0
                if clock:
                    valid=np.flatnonzero(visible)
                    visible[valid]&=(self.roots.root_time.iloc[idx[valid]].to_numpy()<day.to_datetime64())
                self.batches.append((day,split,idx,g.index.to_numpy(),visible))
        self.batches.sort(key=lambda b:b[0])
        self.days=pd.DatetimeIndex([b[0] for b in self.batches])
        assert self.days.is_unique
        self.train_shot=self.days.get_loc(self.train_date)
        cuts=pd.DataFrame({"qtime":self.days,"shot":np.arange(len(self.days),dtype=np.int32)})
        self.db.register("query_dates",cuts)

    def prepare_field(self,key,expr):
        name=".".join(key)
        field_dir=self.cache/name
        field_dir.mkdir(exist_ok=True)
        if (field_dir/"complete.json").exists():
            return
        table,_=key
        routes=self.routes[table]
        dynamic=bool(routes[0].decay_at)
        assert all(bool(r.decay_at)==dynamic for r in routes)
        epoch=self.train_date.timestamp()
        nodes=self.root_count
        q=field_relation(routes,expr,self.clock,self.half,epoch)
        self.db.execute(f"""CREATE OR REPLACE TEMP TABLE increments AS
           SELECT d.shot,e.rid,e.label,sum(e.mass::DOUBLE) mass
           FROM (SELECT * FROM ({q}) WHERE label IS NOT NULL) e
           ASOF JOIN query_dates d ON e.observable<d.qtime GROUP BY 1,2,3""")
        self.db.execute("""CREATE OR REPLACE TEMP TABLE vocab AS SELECT label,min(shot) first_shot,
            (row_number() OVER(ORDER BY label)-1)::INTEGER token FROM increments GROUP BY label""")
        first=np.asarray(self.db.sql("select first_shot from vocab order by token").fetchnumpy()["first_shot"])
        known=np.flatnonzero(first<=self.train_shot)
        np.save(field_dir/"known.npy",known.astype(np.int32))
        self.db.execute("""CREATE OR REPLACE TEMP TABLE numbered AS SELECT shot,rid,token,mass
             FROM increments INNER JOIN vocab USING(label) ORDER BY shot""")
        self.db.execute("DROP TABLE increments")
        state=sparse.csr_matrix((nodes,len(first)),dtype=np.float64)
        pop=np.zeros(len(first),np.float64)
        for shot,(date,split,idx,_,_) in enumerate(self.batches):
            pieces=self.db.sql(f"SELECT rid,token,mass FROM numbered WHERE shot={shot}").fetchnumpy()
            add=sparse.csr_matrix((pieces["mass"],(pieces["rid"],pieces["token"])),shape=state.shape)
            del pieces
            state=state+add
            pop+=np.asarray(add.sum(axis=0)).ravel()
            factor=np.exp2((self.train_date-date).total_seconds()/(self.half*86400.)) if dynamic else 1.
            count=state[np.maximum(idx,0)].multiply(factor).astype(np.float32)
            if (idx<0).any():
                count=sparse.diags((idx>=0).astype(np.float32))@count
            sparse.save_npz(field_dir/f"{shot}.npz",count,compressed=False)
            np.save(field_dir/f"{shot}.mass.npy",pop*factor)
        self.db.execute("DROP TABLE numbered")
        self.db.execute("DROP TABLE vocab")
        write_json(field_dir/"complete.json",{"field":name,"training_cardinality":len(known),"union_cardinality":len(first)})
        print(self.task,"field",name,"complete",flush=True)

    def prep(self):
        for k,v in self.fields.items():
            self.prepare_field(k,v)

def fit_and_save(item, folder, kept, tag, *, cap=10, output=None):
    output=item.base/tag if output is None else output
    output.mkdir(parents=True,exist_ok=True)
    train=[(i,b[4]) for i,b in enumerate(item.batches) if b[1]=="train"]
    width=sum(len(np.load(item.cache/name/'known.npy',mmap_mode='r')) for name in kept)
    count=int(sum(mask.sum() for _,mask in train))
    def trainings():
        for i,visible in train:
            if not visible.any():
                continue
            block=load_shot(folder,i)
            if not visible.all():
                block=block[visible]
            yield block

    # Cache immutable training blocks up to dynamic GPU headroom (not capped at 4 GiB).
    import torch as _cat_torch
    _cat_torch.cuda.empty_cache()
    cat_cache_budget=max(4<<30, int(cache_room()*0.75)) if cache_room()>0 else (4<<30)
    cached={}
    cache_bytes=0
    def multiply(v):
        nonlocal cache_bytes
        import torch
        out=np.zeros((width,)+v.shape[1:],dtype=np.float64)
        for i,visible in train:
            if not visible.any():continue
            runner=cached.get(i)
            if runner is None:
                block=load_shot(folder,i)
                if not visible.all():block=block[visible]
                runner=CudaCSR(block,np.float64)
                size=block.nnz*(8+block.indices.dtype.itemsize)+block.indptr.nbytes
                if cache_bytes+size <= cat_cache_budget and runner.resident is not None and cache_room()>16*(width+block.shape[0])*rank:
                    cache_bytes+=size
                    cached[i]=runner
            try:
                out+=runner.gram(v)
            except RuntimeError as exc:
                if not isinstance(exc,torch.OutOfMemoryError) and "insufficient resources" not in str(exc).lower():raise
                cached.clear()
                cache_bytes=0
                runner.resident=None
                torch.cuda.empty_cache()
                out+=runner.gram(v)
        return out

    rng=np.random.default_rng(42)
    rank=min(cap, width-1, count-1)
    if width<=2000:
        gram=cuda_dense_right_gram(trainings(),width)
        vals,vectors=cuda_dense_eigh(gram)
        vals,vectors=vals[-rank:],vectors[:,-rank:]
    else:
        operator=LinearOperator((width,width),matvec=multiply,matmat=multiply,dtype=np.float64)
        vals,vectors=eigsh(operator,k=rank,which="LA",tol=1e-10,v0=rng.normal(size=width))
    order=np.argsort(vals)[::-1]
    eig=vals[order]
    v=vectors[:,order]
    residual=np.linalg.norm(multiply(v)-v*eig,axis=0)/np.maximum(np.abs(eig), eig[0]*np.finfo(np.float64).eps)
    print("CATEGORY_GRAM",width,count,"cached blocks",len(cached),"max residual",max(residual),flush=True)
    cached.clear()
    _cat_torch.cuda.empty_cache()
    if not np.isfinite(residual).all() or max(residual)>=1e-7:
        print("CATEGORY_RECHECK per column",residual.tolist(),flush=True)
        def cpu_multiply(x):
            x64=np.asarray(x,dtype=np.float64)
            is_1d=x64.ndim==1
            if is_1d:x64=x64[:,None]
            acc=np.zeros_like(x64,dtype=np.float64)
            for block in trainings():
                a=block.astype(np.float64,copy=False)
                for col in range(x64.shape[1]):
                    acc[:,col]+=a.T@(a@x64[:,col])
            return acc[:,0] if is_1d else acc
        checked=cpu_multiply(v)
        residual=np.linalg.norm(checked-v*eig,axis=0)/np.maximum(np.abs(eig),eig[0]*np.finfo(np.float64).eps)
        print("CATEGORY_CPU_CHECK",residual.tolist(),flush=True)
        if not np.isfinite(residual).all() or max(residual)>=1e-7:
            print("CATEGORY_CPU_REFINE starting deterministic float64 eigsh",flush=True)
            cpu_op=LinearOperator((width,width),matvec=cpu_multiply,matmat=cpu_multiply,dtype=np.float64)
            ncv_refine=min(width,max(2*rank+1,4*rank))
            v0_init=v[:,0].copy() if (v.shape[1]>0 and np.isfinite(v[:,0]).all() and np.linalg.norm(v[:,0])>0) else rng.normal(size=width)
            vals,vectors=eigsh(cpu_op,k=rank,which="LA",tol=1e-12,ncv=ncv_refine,maxiter=max(width*10,5000),v0=v0_init)
            order=np.argsort(vals)[::-1]
            eig=vals[order]
            v=vectors[:,order]
            checked=cpu_multiply(v)
            residual=np.linalg.norm(checked-v*eig,axis=0)/np.maximum(np.abs(eig),eig[0]*np.finfo(np.float64).eps)
            print("CATEGORY_CPU_REFINE_CHECK",residual.tolist(),flush=True)
        if not np.isfinite(residual).all() or max(residual)>=1e-7:
            raise ArithmeticError(("Category Gram residual",residual.tolist(),"eig",eig.tolist(),"width",width,"count",count))
    orient=np.where(v[np.argmax(abs(v),axis=0),np.arange(v.shape[1])]<0,-1.,1.)
    v=(v*orient).astype(np.float32)
    s=np.sqrt(np.maximum(eig,0)).astype(np.float32)
    weights=s**np.float32(-.2) if (s>0).all() else np.maximum(s,np.float32(1e-12))**np.float32(-.2)
    scaler=StandardScaler()
    nnz=0
    for matrix in trainings():
        scaler.partial_fit(cuda_spmm(matrix,v)*weights)
        nnz+=matrix.nnz
    mean=scaler.mean_.astype(np.float32)
    scale=scaler.scale_.astype(np.float32)
    raw_std=np.sqrt(scaler.var_)/weights
    null=raw_std<=max(float(raw_std.max())*1e-12,1e-15)
    near=(scale<np.float32(1e-4))|null
    v[:,near]=0
    mean[near],scale[near]=0,1
    hashes={}
    for split,frame in zip(SPLITS,item.frames):
        path=output/f"categorical_{split}.npy"
        tmp=output/f"categorical_{split}.partial.npy"
        out=np.lib.format.open_memmap(tmp,mode="w+",dtype="float32",shape=(len(frame),rank))
        for i,(_,group_name,_,rows,_) in enumerate(item.batches):
            if split==group_name:
                value=(cuda_spmm(load_shot(folder,i),v)*weights-mean)/scale
                assert np.isfinite(value).all()
                out[rows]=value
        out.flush()
        del out
        tmp.replace(path)



def build_categories(task, data_root, output_dir):
    """Return the three freshly reconstructed category arrays as split-to-Path mappings."""
    data_root,output=Path(data_root),Path(output_dir)
    output.mkdir(parents=True,exist_ok=True)
    ds=task.split('/')[0]
    with threadpool_limits(limits=4 if ds in ('rel-event','rel-avito') else 3):
        if ds in ('rel-f1','rel-trial'):
            compact_categories(task,data_root,output)
        elif ds in ('rel-event','rel-avito'):
            temporal_categories(task,data_root,output)
        else:
            category=DailyCategory(task,data_root,output)
            try:
                category.prep()
            finally:
                category.db.close()
            kept=tuple('.'.join(k) for k in category.fields)
            assoc=create_daily_assoc(category,'all',kept)
            fit_and_save(category,assoc,kept,'all',output=output)
    return {s:output/f'categorical_{s}.npy' for s in SPLITS}
''')


if __name__ == '__main__':
    main()
