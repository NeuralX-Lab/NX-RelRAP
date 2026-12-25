"""STEP1_ASSOCIATION driver (feature-only). Builds 5-view J30 association features without test evaluation."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
TASKS = (
    "rel-f1/driver-dnf rel-f1/driver-top3 rel-event/user-ignore rel-event/user-repeat "
    "rel-avito/user-clicks rel-avito/user-visits rel-stack/user-engagement rel-stack/user-badge "
    "rel-amazon/item-churn rel-hm/user-churn rel-amazon/user-churn rel-trial/study-outcome"
).split()
MODELS = ["relassoc"]
HEARTBEAT_SECONDS = 60


def relassoc_command(task_key, data_dir, work_dir, args):
    cmd = [
        sys.executable,
        str(ROOT / "association/relbench_v1_j30_gpu_tuned.py"),
        "--work-dir", str(work_dir),
        "--data-dir", str(data_dir),
        "--tasks", task_key,
        "--cpu-threads", str(args.relassoc_cpu_threads),
        "--structure-device", args.relassoc_structure_device,
        "--gpu-index", "0",
        "--lightgbm-device", args.relassoc_lightgbm_device,
        "--memory-target", str(args.relassoc_memory_target),
    ]
    if args.relassoc_lightgbm_package_dir is not None:
        cmd.extend(["--lightgbm-package-dir", str(args.relassoc_lightgbm_package_dir.resolve())])
    return cmd


def write_json_atomic(path, payload):
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf8")
    tmp.replace(path)


def write_csv(path, rows, empty_header=None):
    if not rows and not empty_header:
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r)) if rows else empty_header
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def verify(root, tasks, verified=None):
    if verified is None:
        verified = set()
    receipts = json.loads((ROOT / "v1-files.json").read_text(encoding="utf8"))
    for key, info in receipts.items():
        if not any(
            key.startswith(ds + "/db/") or key.startswith(f"{ds}/tasks/{t}/")
            for ds, t in (v.split("/") for v in tasks)
        ):
            continue
        if key in verified:
            continue
        p = root / key
        if not p.is_file():
            raise FileNotFoundError(f"Missing official file: {p}")
        if key.endswith("/test.parquet"):
            import pyarrow.parquet as pq
            schema_cols = set(pq.read_schema(p).names)
            task_manifest = json.loads((ROOT / "schema.json").read_text(encoding="utf8"))[key.rsplit("/test.parquet", 1)[0]]
            if task_manifest["target_col"] not in schema_cols:
                verified.add(key)
                continue
        if p.stat().st_size != info["size"]:
            raise ValueError(f"Incorrect size: {p}")
        sha = info["algorithm"] == "sha256"
        h = hashlib.sha256() if sha else hashlib.sha1(f"blob {info['size']}\0".encode())
        with p.open("rb") as f:
            for buf in iter(lambda: f.read(8 << 20), b""):
                h.update(buf)
        if h.hexdigest() != info["digest"]:
            raise ValueError(f"Incorrect digest: {p}")
        verified.add(key)


def stop_process(proc):
    def send(force):
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL if force else signal.SIGTERM)
            elif force:
                proc.kill()
            else:
                proc.terminate()
        except ProcessLookupError:
            pass

    send(False)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        send(True)
        proc.wait()
    else:
        if os.name == "posix":
            send(True)


def run_step(cmd, env, cwd, log_path, timeout_seconds=None):
    if log_path.exists():
        log_path.rename(cwd / f"run.previous.{time.time_ns()}.log")
    with log_path.open("w", encoding="utf8") as log:
        start = time.perf_counter()
        try:
            proc = subprocess.Popen(
                cmd, env=dict(env, PYTHONUNBUFFERED="1"), cwd=cwd, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=(os.name == "posix"),
            )
        except OSError as exc:
            print(f"Unable to launch feature builder: {exc}", file=log)
            return 1, time.perf_counter() - start, str(exc)
        print(f"  PID {proc.pid} | {log_path}", flush=True)
        last_size = 0

        def shutdown(signum, _frame):
            raise SystemExit(128 + signum)

        old_handlers = {}
        if os.name == "posix":
            for signum in (signal.SIGTERM, signal.SIGHUP):
                old_handlers[signum] = signal.signal(signum, shutdown)
        try:
            while True:
                elapsed = time.perf_counter() - start
                wait_for = HEARTBEAT_SECONDS
                if timeout_seconds is not None:
                    wait_for = min(wait_for, max(0.0, timeout_seconds - elapsed))
                try:
                    code = proc.wait(timeout=wait_for)
                    return code, time.perf_counter() - start, f"Feature builder exited with code {code}"
                except subprocess.TimeoutExpired:
                    elapsed = time.perf_counter() - start
                    if timeout_seconds is not None and elapsed >= timeout_seconds:
                        stop_process(proc)
                        reason = f"Job exceeded the configured limit of {timeout_seconds / 60:g} min"
                        print(reason, file=log, flush=True)
                        return 124, time.perf_counter() - start, reason
                    size = log_path.stat().st_size
                    print(f"  PID {proc.pid} still running after {elapsed / 60:.1f} min | "
                          f"log +{size - last_size} bytes | {log_path}", flush=True)
                    last_size = size
        except (KeyboardInterrupt, SystemExit):
            stop_process(proc)
            raise
        finally:
            for signum, handler in old_handlers.items():
                signal.signal(signum, handler)


def parquet_num_rows(path):
    import pyarrow.parquet as pq
    return pq.read_metadata(path).num_rows


def load_completed_features(association_base, task_key):
    done_path = association_base / "feature_done.json"
    if not done_path.is_file():
        return None
    try:
        info = json.loads(done_path.read_text(encoding="utf8"))
        if info.get("task") != task_key:
            return None
        cache_dir = Path(info["feature_cache"])
        if not all((cache_dir / f"joined_{s}.npy").is_file() for s in ("train", "val", "test")):
            return None
        if not (cache_dir.parent / "features.json").is_file():
            return None
        return info
    except Exception:
        return None


def collect_relassoc_features(association_work, task_key, root, task_base_dir):
    task_slug = task_key.replace("/", "__")
    ds, task_name = task_key.split("/")
    run_dirs = sorted(association_work.glob("relbench-v1-j30-gpu-*"))
    if not run_dirs:
        raise FileNotFoundError(f"No relbench-v1-j30-gpu-* directory under {association_work}")
    task_out = run_dirs[-1] / task_slug
    feat = json.loads((task_out / "features.json").read_text(encoding="utf8"))
    meta = feat["meta"]
    if meta["block_widths"]["joint"] != 30:
        raise ValueError("Expected J30 results")
    cache_dir = task_out / "feature_cache"
    for split in ("train", "val", "test"):
        if not (cache_dir / f"joined_{split}.npy").is_file():
            raise FileNotFoundError(f"Missing feature cache array: {cache_dir / f'joined_{split}.npy'}")
    write_json_atomic(task_base_dir / "cn_inputs.json", meta["cn_inputs"])
    timing = feat["timing"]
    summary = {
        "model": "relassoc",
        "task": task_key,
        "setup_s": float(timing["all_features_and_checks_seconds"]),
        "total_width": int(meta["total_width"]),
        "structure_width": int(meta["block_widths"]["structure"]),
        "category_width": int(meta["block_widths"]["category"]),
        "numeric_width": int(meta["block_widths"]["numeric"]),
        "temporal_width": int(meta["block_widths"]["temporal"]),
        "joint_width": int(meta["block_widths"]["joint"]),
        "peak_rss_gib": float(meta.get("peak_rss_gib") or 0.0),
        "peak_gpu_mib": float(meta.get("peak_gpu_mib") or 0.0),
        "test_n": int(parquet_num_rows(root / ds / "tasks" / task_name / "test.parquet")),
        "feature_cache": str(cache_dir.resolve()),
    }
    write_json_atomic(task_base_dir / "feature_done.json", summary)
    return summary


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data-dir", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--gpu", type=int, default=0)
    a.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    a.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    a.add_argument("--seeds", nargs="+", type=int, default=[42], help="Accepted for CLI compatibility (unused; feature-only).")
    a.add_argument("--relassoc-lightgbm-device", choices=["auto", "cuda", "gpu", "cpu"], default="auto")
    a.add_argument("--relassoc-cpu-threads", type=int, default=8)
    a.add_argument("--relassoc-memory-target", type=float, default=0.70)
    a.add_argument("--relassoc-structure-device", choices=["auto", "cuda", "cpu"], default="cuda")
    a.add_argument("--relassoc-lightgbm-package-dir", type=Path, default=None)
    a.add_argument("--job-timeout-minutes", type=float, default=None)
    a.add_argument("--plan", action="store_true")
    args = a.parse_args()
    timeout_seconds = None
    if args.job_timeout_minutes is not None:
        if not math.isfinite(args.job_timeout_minutes) or args.job_timeout_minutes <= 0:
            a.error("--job-timeout-minutes must be finite and greater than zero")
        timeout_seconds = args.job_timeout_minutes * 60

    tasks = list(dict.fromkeys(args.tasks))
    if args.plan:
        for k in tasks:
            print("relassoc", k, relassoc_command(k, args.data_dir, Path("OUT") / k.replace("/", "__") / "relassoc" / "_task_run", args))
        return

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "cn-reviewed-joint30-v3.json"
    if not marker.exists() and any(out.iterdir()):
        raise SystemExit("Existing non-v3 directory: refusing to mix protocols.")
    write_json_atomic(marker, {"protocol": "cn-reviewed-joint30-v3", "models": MODELS, "feature_only": True})
    root = args.data_dir.resolve()

    print("[cn-reviewed-joint30-v3] feature-only association builder", flush=True)
    report = out / "field_audit.csv"
    audit = subprocess.run([sys.executable, "-B", str(ROOT / "association/audit_inputs_j30.py"), str(root), str(report), *tasks])
    if audit.returncode:
        print(f"[warning] Check field audit in {report}. Continuing with per-task verification.", flush=True)

    for name, metadata_cmd in (
        ("packages.txt", [sys.executable, "-m", "pip", "freeze"]),
        ("gpu.txt", ["nvidia-smi"]),
    ):
        try:
            output = subprocess.check_output(metadata_cmd, stderr=subprocess.STDOUT)
            (out / name).write_bytes(output)
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"[warning] Could not capture {name}: {exc}", flush=True)

    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        RB_DATA=str(root),
        WANDB_MODE="disabled",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    )

    verified = set()
    done_rows = {}
    failures = []
    for key in tasks:
        task_slug = key.replace("/", "__")
        association_base = out / task_slug / "relassoc"
        completed = load_completed_features(association_base, key)
        if completed is not None:
            done_rows[key] = completed
            print(f"[skip] relassoc {key} (feature cache ready)", flush=True)
            continue
        try:
            verify(root, [key], verified)
        except (OSError, ValueError) as exc:
            failures.append({"task": key, "exit_code": 1, "wall_s": 0.0, "reason": f"Data validation: {exc}"})
            print(f"[failed] relassoc {key}: Data validation: {exc}", flush=True)
            continue

        association_work = association_base / "_task_run"
        if association_work.exists():
            association_work.rename(association_base / f"_previous_{time.time_ns()}")
        association_work.mkdir(parents=True, exist_ok=True)
        cmd = relassoc_command(key, root, association_work, args)
        write_json_atomic(association_base / "command.json", cmd)
        print("relassoc", key, flush=True)
        code, elapsed, reason = run_step(cmd, env, association_base, association_base / "run.log", timeout_seconds)
        if code:
            failures.append({"task": key, "exit_code": code, "wall_s": elapsed, "reason": reason})
            print(f"[failed] relassoc {key}: {reason}", flush=True)
            continue
        try:
            summary = collect_relassoc_features(association_work, key, root, association_base)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures.append({"task": key, "exit_code": 1, "wall_s": elapsed, "reason": f"Feature collection: {type(exc).__name__}: {exc}"})
            print(f"[failed] relassoc {key}: Feature collection: {exc}", flush=True)
            continue
        done_rows[key] = summary
        write_csv(out / "features_summary.csv", [done_rows[t] for t in tasks if t in done_rows])

    if done_rows:
        write_csv(out / "features_summary.csv", [done_rows[t] for t in tasks if t in done_rows])
    if failures:
        write_csv(out / "failures.csv", failures, ["task", "exit_code", "wall_s", "reason"])
        sys.exit(f"{len(failures)} failed tasks. See failures.csv and run.log")
    elif (out / "failures.csv").is_file():
        (out / "failures.csv").unlink()


if __name__ == "__main__":
    main()
