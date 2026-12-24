"""STEP1_ASSOCIATION driver. The pipeline selects RelAssoc with J30."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
TASKS = (
    "rel-f1/driver-dnf rel-f1/driver-top3 rel-event/user-ignore rel-event/user-repeat "
    "rel-avito/user-clicks rel-avito/user-visits rel-stack/user-engagement rel-stack/user-badge "
    "rel-amazon/item-churn rel-hm/user-churn rel-amazon/user-churn rel-trial/study-outcome"
).split()
MODELS = ["hgt", "graphsage", "relgnn", "relassoc"]
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
RELGT_IMPL = "relarena-0.1.5"


def legacy_relgt(row):
    return row["model"] == "relgt" and row.get("implementation") != RELGT_IMPL


def command(model, ds, task, seed, cache, job):
    args = ["--dataset", ds, "--task", task, "--seed", str(seed)]
    if model == "relgt":
        return [sys.executable, "-P", "-s", "-B", "-X", "faulthandler",
                str(ROOT / "compare.py"), "--trace-relgt", str(ROOT / "upstream/run_relgt.py"), *args, "--out-dir", str(job)]
    return [sys.executable, str(ROOT / "gnn/gnn_node.py"), *args, "--cache_dir", str(cache)]


def relassoc_command(task_key, seeds, data_dir, work_dir, args):
    cmd = [
        sys.executable,
        str(ROOT / "association/relbench_v1_j30_gpu_tuned.py"),
        "--work-dir", str(work_dir),
        "--data-dir", str(data_dir),
        "--tasks", task_key,
        "--seeds", *[str(s) for s in seeds],
        "--cpu-threads", str(args.relassoc_cpu_threads),
        "--structure-device", args.relassoc_structure_device,
        "--gpu-index", "0",
        "--lightgbm-device", args.relassoc_lightgbm_device,
        "--memory-target", str(args.relassoc_memory_target),
        "--no-ablation",
    ]
    if args.relassoc_lightgbm_package_dir is not None:
        cmd.extend(["--lightgbm-package-dir", str(args.relassoc_lightgbm_package_dir.resolve())])
    return cmd


def write_json_atomic(path, payload):
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    tmp.replace(path)


def write_csv(path, rows, empty_header=None):
    if not rows and not empty_header:
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r)) if rows else empty_header
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def verify(root, tasks, verified=None):
    if verified is None:
        verified = set()
    receipts = json.loads((ROOT / "v1-files.json").read_text())
    for key, info in receipts.items():
        if not any(
            key.startswith(ds + "/db/") or key.startswith(f"{ds}/tasks/{t}/")
            for ds, t in (v.split("/") for v in tasks)
        ):
            continue
        if key in verified:
            continue
        p = root / key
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


def read_metrics(path):
    metrics = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(metrics, dict):
        raise ValueError("metrics.json must contain an object")
    for name in ("test_auroc", "test_ap", "train_s", "parameters_trainable"):
        value = metrics.get(name)
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid or missing metric: {name}")
        if name in ("test_auroc", "test_ap") and value > 1:
            raise ValueError(f"Metric outside [0, 1]: {name}")
    return metrics


HEARTBEAT_SECONDS = 60


def stop_training(proc):
    """Stop the current job and its workers without stopping the sweep."""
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
            send(True)  # The leader may have exited before its workers.


def run_training(cmd, env, cwd, log_path, timeout_seconds=None):
    trace = env.get("RB_MODEL") == "relgt"
    if log_path.exists():
        log_path.rename(cwd / f"run.previous.{time.time_ns()}.log")
    with log_path.open("w", encoding="utf8") as log:
        if trace:
            print(time.asctime(), cmd, file=log, flush=True)
        start = time.perf_counter()
        try:
            proc = subprocess.Popen(
                cmd, env=dict(env, PYTHONUNBUFFERED="1"), cwd=cwd, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=(os.name == "posix"),
            )
        except OSError as exc:
            print(f"Unable to launch training: {exc}", file=log)
            return 1, time.perf_counter() - start, str(exc)
        print(f"  PID {proc.pid} | {log_path}", flush=True)
        def snapshot(status):
            if not trace:
                return
            info = dict(time=time.asctime(), pid=proc.pid, elapsed=round(time.perf_counter()-start,2), status=status)
            try:
                info["process"] = [line for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines()
                                   if line.startswith(("VmRSS:", "VmHWM:", "State:", "Threads:"))]
            except OSError:
                pass
            try:
                info["gpu"] = subprocess.check_output(["nvidia-smi","--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader"], text=True,timeout=3,stderr=subprocess.STDOUT).strip()
            except (OSError,subprocess.SubprocessError) as exc:
                info["gpu_error"]=str(exc)
            try:
                with (cwd/"diagnostics.jsonl").open("a",encoding="utf8") as dest:
                    print(json.dumps(info),file=dest)
            except OSError as exc:
                print(exc,flush=True)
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
                wait_for = 20 if trace else HEARTBEAT_SECONDS
                if timeout_seconds is not None:
                    wait_for = min(wait_for, max(0.0, timeout_seconds - elapsed))
                try:
                    code = proc.wait(timeout=wait_for)
                    runtime = time.perf_counter() - start
                    if trace:
                        print(f"[exit] code={code} seconds={runtime:.2f}",file=log,flush=True)
                        snapshot(f"exit {code}")
                    return code, runtime, f"Trainer exited with code {code}"
                except subprocess.TimeoutExpired:
                    elapsed = time.perf_counter() - start
                    if timeout_seconds is not None and elapsed >= timeout_seconds:
                        stop_training(proc)
                        reason = f"Job exceeded the configured limit of {timeout_seconds / 60:g} min"
                        print(reason, file=log, flush=True)
                        snapshot("timeout")
                        return 124, time.perf_counter() - start, reason
                    snapshot("running")
                    size = log_path.stat().st_size
                    print(f"  PID {proc.pid} still running after {elapsed / 60:.1f} min | "
                          f"log +{size - last_size} bytes | {log_path}", flush=True)
                    last_size = size
        except (KeyboardInterrupt, SystemExit):
            stop_training(proc)
            raise
        finally:
            for signum, handler in old_handlers.items():
                signal.signal(signum, handler)


def record_failure(out, failures, model, task, seeds, code, elapsed, reason):
    for seed in seeds:
        failures[(model, task, seed)] = dict(
            model=model, task=task, seed=seed, exit_code=code, wall_s=elapsed, reason=reason
        )
    write_csv(out / "failures.csv", list(failures.values()))
    print(f"[failed] {model} {task} seeds={seeds}: {reason}. Continuing.", flush=True)


def load_completed_job(job, model, key, seed, existing_runs_map):
    metrics_path = job / "metrics.json"
    result_path = job / "result.json"
    if not metrics_path.is_file():
        return None
    try:
        metrics = read_metrics(metrics_path)
        if result_path.is_file():
            res = json.loads(result_path.read_text())
            if (res.get("model"),res.get("task"),int(res.get("seed",-1))) != (model,key,int(seed)):
                return None
            if not all(res.get(k)==v for k,v in metrics.items() if k in ("test_auroc","test_ap","train_s","parameters_trainable")):
                return None
            if "e2e_s" in res and "test_auroc" in res:
                res.setdefault("amortized_e2e_s", res["e2e_s"])
                return res
        prev = existing_runs_map.get((model, key, int(seed)))
        if prev and "e2e_s" in prev:
            e2e_s = float(prev["e2e_s"])
        else:
            e2e_s = float(
                metrics.get("setup_s", 0.0)
                + metrics.get("train_s", 0.0)
                + metrics.get("validation_infer_s", 0.0)
                + metrics.get("test_infer_s", 0.0)
            )
        row = dict(model=model, task=key, seed=seed, e2e_s=e2e_s, **metrics)
        row.setdefault("amortized_e2e_s", e2e_s)
        return row
    except Exception:
        return None


def cleanup_stale_tmp(job):
    if not job.exists():
        return
    for item in job.iterdir():
        if item.is_dir() and item.name.startswith("tmp"):
            shutil.rmtree(item, ignore_errors=True)


def load_existing_csv_rows(path):
    if not path.is_file():
        return []
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def parse_existing_runs(out):
    existing = {}
    for row in load_existing_csv_rows(out / "runs.csv"):
        try:
            key = (row["model"], row["task"], int(row["seed"]))
        except Exception:
            continue
        parsed = {}
        for k, v in row.items():
            if v == "":
                continue
            if k in ("model", "task"):
                parsed[k] = v
            elif k in ("seed", "epochs", "parameters_total", "parameters_trainable", "test_n"):
                parsed[k] = int(float(v))
            else:
                try:
                    parsed[k] = float(v)
                except ValueError:
                    parsed[k] = v
        existing[key] = parsed
    return existing


def parse_existing_failures(out):
    existing = {}
    for row in load_existing_csv_rows(out / "failures.csv"):
        try:
            key = (row["model"], row["task"], int(row["seed"]))
            existing[key] = {
                "model": row["model"],
                "task": row["task"],
                "seed": int(row["seed"]),
                "exit_code": int(row["exit_code"]),
                "wall_s": float(row["wall_s"]),
                "reason": row.get("reason", ""),
            }
        except Exception:
            continue
    return existing


def parquet_num_rows(path):
    import pyarrow.parquet as pq
    return pq.read_metadata(path).num_rows


def collect_relassoc_results(association_work, task_key, seeds, all_requested_seeds, root, task_base_dir):
    task_slug = task_key.replace("/", "__")
    ds, task_name = task_key.split("/")
    run_dirs = sorted(association_work.glob("relbench-v1-j30-gpu-*"))
    if not run_dirs:
        raise FileNotFoundError(f"No relbench-v1-j30-gpu-* directory under {association_work}")
    task_out = run_dirs[-1] / task_slug
    feat = json.loads((task_out / "features.json").read_text(encoding="utf8"))
    scores = json.loads((task_out / "scores.json").read_text(encoding="utf8"))
    fits = json.loads((task_out / "fit_receipt.json").read_text(encoding="utf8"))
    meta = feat["meta"]
    if meta["block_widths"]["joint"]!=30:
        raise ValueError("Expected J30 results")
    write_json_atomic(task_base_dir / "cn_inputs.json", meta["cn_inputs"])
    timing = feat["timing"]
    feat_s = float(timing["all_features_and_checks_seconds"])
    test_n = int(parquet_num_rows(root / ds / "tasks" / task_name / "test.parquet"))
    n_amort = max(1, len(all_requested_seeds))

    rows = []
    for seed in seeds:
        cb = fits[f"CatBoost_{seed}"]
        lg = fits[f"LightGBM_{seed}"]
        val_row = next(
            r for r in scores
            if int(r["seed"]) == seed and r["head"] == "CatBoost+LightGBM" and r["split"] == "val"
        )
        test_row = next(
            r for r in scores
            if int(r["seed"]) == seed and r["head"] == "CatBoost+LightGBM" and r["split"] == "test"
        )
        cb_test = next(
            r for r in scores
            if int(r["seed"]) == seed and r["head"] == "CatBoost" and r["split"] == "test"
        )
        lg_test = next(
            r for r in scores
            if int(r["seed"]) == seed and r["head"] == "LightGBM" and r["split"] == "test"
        )
        fit_s = float(cb["fit_seconds"] + lg["fit_seconds"])
        pred_s = float(cb["predict_seconds"] + lg["predict_seconds"])
        e2e_1seed = feat_s + fit_s + pred_s
        amortized_e2e = feat_s / n_amort + fit_s + pred_s
        params = int(cb["supervised_params"] + lg["supervised_params"])
        metrics = {
            "inference_timer": "separate-v1",
            "setup_s": feat_s,
            "train_s": fit_s,
            "validation_infer_s": float(cb["val_predict_seconds"]+lg["val_predict_seconds"]),
            "test_infer_s": float(cb["test_predict_seconds"]+lg["test_predict_seconds"]),
            "epochs": int(cb["iterations"]),
            "mean_epoch_train_s": fit_s,
            "parameters_total": params,
            "parameters_trainable": params,
            "trainer_process_peak_rss_gib": float(meta.get("peak_rss_gib") or 0.0),
            "pytorch_peak_allocated_mib": float(meta.get("peak_gpu_mib") or 0.0),
            "val_auroc": float(val_row["auroc"]),
            "test_auroc": float(test_row["auroc"]),
            "test_ap": float(test_row["ap"]),
            "test_n": test_n,
        }
        job = task_base_dir / str(seed)
        job.mkdir(parents=True, exist_ok=True)
        write_json_atomic(job / "metrics.json", metrics)
        write_json_atomic(
            job / "args.json",
            {
                "dataset": ds,
                "task": task_name,
                "seed": seed,
                "model": "relassoc",
                "catboost_test_auroc": float(cb_test["auroc"]),
                "lightgbm_test_auroc": float(lg_test["auroc"]),
                "feature_seconds": feat_s,
                "amortized_e2e_s": amortized_e2e,
                "association_task_out": str(task_out),
            },
        )
        res = dict(model="relassoc", task=task_key, seed=seed, e2e_s=e2e_1seed, amortized_e2e_s=amortized_e2e, **metrics)
        write_json_atomic(job / "result.json", res)
        rows.append(res)
    return rows


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data-dir", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--gpu", type=int, default=0)
    a.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    a.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    a.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    a.add_argument("--relassoc-lightgbm-device", choices=["auto", "cuda", "gpu", "cpu"], default="auto")
    a.add_argument("--relassoc-cpu-threads", type=int, default=8)
    a.add_argument("--relassoc-memory-target", type=float, default=0.70)
    a.add_argument("--relassoc-structure-device", choices=["auto", "cuda", "cpu"], default="cuda")
    a.add_argument("--relassoc-lightgbm-package-dir", type=Path, default=None)
    a.add_argument("--job-timeout-minutes", type=float, default=None,
                   help="Optional wall-time limit per model job; continue after a timeout")
    a.add_argument("--plan", action="store_true")
    args = a.parse_args()
    timeout_seconds = None
    if args.job_timeout_minutes is not None:
        if not math.isfinite(args.job_timeout_minutes) or args.job_timeout_minutes <= 0:
            a.error("--job-timeout-minutes must be finite and greater than zero")
        timeout_seconds = args.job_timeout_minutes * 60

    tasks = list(dict.fromkeys(args.tasks))
    models = list(dict.fromkeys(args.models))
    seeds = list(dict.fromkeys(args.seeds))

    phases = [group for group in ([m for m in models if m != "relgt"],
                                  [m for m in models if m == "relgt"]) if group]
    schedule = [(k, group) for group in phases for k in tasks]
    if args.plan:
        for k, group in schedule:
            for m in group:
                if m == "relassoc":
                    print(m, k, seeds, relassoc_command(k, seeds, args.data_dir, Path("OUT") / k.replace("/", "__") / "relassoc" / "_task_run", args))
                else:
                    for s in seeds:
                        print(m, k, s, command(m, *k.split("/"), s, "CACHE", "JOB"))
        return

    if not (ROOT/"rb_inputs.py").is_file():
        raise SystemExit("Missing rb_inputs.py. Extract the whole input patch beside compare.py.")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    marker=out/"cn-reviewed-joint30-v3.json"
    if not marker.exists() and any(out.iterdir()):
        raise SystemExit("Existing non-v3 directory: refusing to mix protocols.")
    write_json_atomic(marker, {"protocol":"cn-reviewed-joint30-v3","models":MODELS})
    root = args.data_dir.resolve()

    print("[cn-reviewed-joint30-v3] offline inputs / no RelGT", flush=True)
    report=out/"field_audit.csv"
    audit=subprocess.run([sys.executable,"-B",str(ROOT/"association/audit_inputs_j30.py"),str(root),str(report),*tasks])
    if audit.returncode:
        print(f"[warning] Check field audit in {report}. Continuing with per-task verification.",flush=True)
    existing_runs = parse_existing_runs(out)
    rows_by_key = dict(existing_runs)
    fail_by_key = parse_existing_failures(out)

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
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
        PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    )

    verified = set()
    for key, active_models in schedule:
        if key == tasks[0]:
            print("[phase]", *active_models, flush=True)
        task_slug = key.replace("/", "__")
        missing = {}
        for model in active_models:
            missing[model] = []
            for seed in seeds:
                job_key = (model, key, seed)
                job = out / task_slug / model / str(seed)
                if job_key in fail_by_key and not (job_key in existing_runs and (job / "result.json").is_file()):
                    completed = None
                else:
                    completed = load_completed_job(job, model, key, seed, existing_runs)
                if completed and legacy_relgt(completed):
                    completed["implementation"] = completed.get("implementation") or "legacy-unversioned"
                    print(f"[warning] relgt {key} {seed} kept as {completed['implementation']}; "
                          "excluded from RelArena averages", flush=True)
                if completed is None:
                    missing[model].append(seed)
                    rows_by_key.pop(job_key, None)
                else:
                    fail_by_key.pop(job_key, None)
                    rows_by_key[job_key] = completed
                    print(f"[skip] {model} {key} {seed} (already completed)", flush=True)

        if not any(missing.values()):
            continue
        try:
            verify(root, [key], verified)
        except (OSError, ValueError) as exc:
            for model, pending in missing.items():
                if pending:
                    record_failure(out, fail_by_key, model, key, pending, 1, 0, f"Data validation: {exc}")
            continue

        for model, missing_seeds in missing.items():
            if not missing_seeds:
                continue
            if model == "relassoc":
                association_base = out / task_slug / "relassoc"
                association_work = association_base / "_task_run"
                if association_work.exists():
                    association_work.rename(association_base / f"_previous_{time.time_ns()}")
                association_work.mkdir(parents=True, exist_ok=True)
                cmd = relassoc_command(key, missing_seeds, root, association_work, args)
                write_json_atomic(association_base / "command.json", cmd)
                print("relassoc", key, missing_seeds, flush=True)
                log_path = association_base / "run.log"
                code, elapsed, reason = run_training(cmd, env, association_base, log_path, timeout_seconds)
                if code:
                    record_failure(out, fail_by_key, model, key, missing_seeds, code, elapsed, reason)
                    continue
                try:
                    association_rows = collect_relassoc_results(association_work, key, missing_seeds, seeds, root, association_base)
                except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
                    record_failure(out, fail_by_key, model, key, missing_seeds, 1, elapsed,
                                   f"Result collection: {type(exc).__name__}: {exc}")
                    continue
                for res in association_rows:
                    rkey = ("relassoc", key, int(res["seed"]))
                    rows_by_key[rkey] = res
                    fail_by_key.pop(rkey, None)
                write_csv(out / "runs.csv", list(rows_by_key.values()))
                write_csv(out / "failures.csv", list(fail_by_key.values()),
                          ["model","task","seed","exit_code","wall_s","reason"])
                continue

            for seed in missing_seeds:
                job = out / task_slug / model / str(seed)
                job.mkdir(parents=True, exist_ok=True)
                cleanup_stale_tmp(job)
                print(model, key, seed, flush=True)
                metrics_path = job / "metrics.json"
                prior_metrics = metrics_path.stat() if metrics_path.exists() else None
                with tempfile.TemporaryDirectory(dir=job) as cache:
                    cmd = command(
                        model, *key.split("/"), seed, cache, job,
                    )
                    write_json_atomic(job / "command.json", cmd)
                    job_env = dict(
                        env, RB_MODEL=model, RB_JOB=str(job),
                        PYTHONHASHSEED=str(seed), PYTHONFAULTHANDLER="1",
                    )
                    if model == "relgt":
                        job_env.pop("PYTHONPATH", None)
                    code, elapsed, reason = run_training(cmd, job_env, job, job / "run.log", timeout_seconds)
                    if code == -11:
                        print(f"[SIGSEGV] {model} {key} {seed}: retry once in a fresh process", flush=True)
                        with tempfile.TemporaryDirectory(dir=job) as retry_cache:
                            cmd = command(model, *key.split("/"), seed, retry_cache, job)
                            write_json_atomic(job / "command.json", cmd)
                            prior_metrics = metrics_path.stat() if metrics_path.exists() else None
                            code, elapsed, reason = run_training(cmd, job_env, job, job / "run.log", timeout_seconds)
                if code:
                    record_failure(out, fail_by_key, model, key, [seed], code, elapsed, reason)
                    continue
                try:
                    if prior_metrics is not None and metrics_path.stat() == prior_metrics:
                        raise ValueError("Trainer did not update metrics.json")
                    metrics = read_metrics(metrics_path)
                except (OSError, ValueError) as exc:
                    record_failure(out, fail_by_key, model, key, [seed], 1, elapsed,
                                   f"Result collection: {exc}")
                    continue
                res = dict(model=model, task=key, seed=seed, e2e_s=elapsed, amortized_e2e_s=elapsed, **metrics)
                write_json_atomic(job / "result.json", res)
                rows_by_key[(model, key, seed)] = res
                fail_by_key.pop((model, key, seed), None)
                write_csv(out / "runs.csv", list(rows_by_key.values()))
                write_csv(out / "failures.csv", list(fail_by_key.values()),
                          ["model","task","seed","exit_code","wall_s","reason"])

    rows = list(rows_by_key.values())
    for row in rows:
        if legacy_relgt(row) and not row.get("implementation"):
            row["implementation"] = "legacy-unversioned"
    write_csv(out / "runs.csv", rows)
    rows = [row for row in rows if not legacy_relgt(row)]

    if fail_by_key:
        write_csv(out / "failures.csv", list(fail_by_key.values()))
    elif (out / "failures.csv").is_file():
        (out / "failures.csv").unlink()

    grouped = []
    for model, key in dict.fromkeys((r["model"], r["task"]) for r in rows):
        batch = [r for r in rows if (r["model"], r["task"]) == (model, key)]
        record = dict(model=model, task=key, completed_seeds=len(batch), expected_seeds=len(seeds))
        if model == "relgt":
            record["implementation"] = RELGT_IMPL
        for metric in ["test_auroc", "test_ap", "train_s", "e2e_s", "amortized_e2e_s", "parameters_trainable"]:
            values = [float(r[metric]) for r in batch if metric in r]
            record[metric + "_mean"] = statistics.mean(values) if values else None
            record[metric + "_sd"] = statistics.stdev(values) if len(values) > 1 else None
        grouped.append(record)
    write_csv(out / "by_task.csv", grouped, ["model", "task", "completed_seeds", "expected_seeds",
              "implementation"] + [name + suffix for name in ("test_auroc", "test_ap", "train_s",
              "e2e_s", "amortized_e2e_s", "parameters_trainable") for suffix in ("_mean", "_sd")])

    summary = []
    for model in models:
        group = [r for r in rows if r["model"] == model and r["task"] in tasks and int(r["seed"]) in seeds]
        if len(group) != len(tasks) * len(seeds):
            continue
        summary.append(
            dict(
                model=model,
                tasks=len(tasks),
                seeds=len(seeds),
                macro_test_auroc=statistics.mean(float(r["test_auroc"]) for r in group),
                macro_test_ap=statistics.mean(float(r["test_ap"]) for r in group),
                train_s_per_seed=sum(float(r["train_s"]) for r in group) / len(seeds),
                e2e_s_per_seed=sum(float(r["e2e_s"]) for r in group) / len(seeds),
                amortized_e2e_s_per_seed=sum(float(r.get("amortized_e2e_s", r["e2e_s"])) for r in group) / len(seeds),
            )
        )
    write_csv(out / "summary.csv", summary, ["model", "tasks", "seeds", "macro_test_auroc",
                         "macro_test_ap", "train_s_per_seed", "e2e_s_per_seed", "amortized_e2e_s_per_seed"])

    current_fails = [f for f in fail_by_key.values() if f["task"] in tasks and f["model"] in models and int(f["seed"]) in seeds]
    if current_fails:
        sys.exit(f"{len(current_fails)} failed runs. See failures.csv and run.log")


def trace_relgt():
    import runpy, threading, faulthandler, traceback
    sys.argv = sys.argv[2:]
    owner = threading.get_ident()
    done = threading.Event()
    print("[start]", time.asctime(), sys.version, sys.argv, flush=True)
    faulthandler.enable(all_threads=True)
    faulthandler.dump_traceback_later(120, repeat=True)
    def sample():
        while not done.wait(10):
            frame = sys._current_frames().get(owner)
            if frame is None:
                return
            stack = traceback.extract_stack(frame)
            del frame
            stages = [f"{f.name}:{f.lineno}" for f in stack if f.name in
                      ("fit","predict","train_epoch","infer","forward","run_experiment","collect","backward","train_supervised")]
            print("[sample]",time.asctime(), " > ".join(stages), " | ",
                  " > ".join(f"{Path(f.filename).name}:{f.lineno}:{f.name}" for f in stack[-5:]),flush=True)
    threading.Thread(target=sample,daemon=True).start()
    try:
        runpy.run_path(sys.argv[0],run_name="__main__")
    except BaseException as exc:
        print("[exception]",time.asctime(),repr(exc),flush=True)
        torch = sys.modules.get("torch")
        if "out of memory" in str(exc).lower() and torch is not None:
            try:
                print(torch.cuda.memory_summary(),flush=True)
            except Exception as err:
                print(err,flush=True)
        raise
    finally:
        done.set()
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--trace-relgt"]:
        trace_relgt()
    else:
        main()
