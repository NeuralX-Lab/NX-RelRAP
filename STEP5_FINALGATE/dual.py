"""STEP5_FINALGATE task runner and score aggregator."""
import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tasks import ALL_12_TASKS

MODE = os.environ.get("MODE", "gate")
OUT = Path("results") / MODE
ORDER = [ALL_12_TASKS[i] for i in (11, 8, 10, 9, 7, 6, 5, 4, 3, 2, 0, 1)]


def execute_task(task: str, check: bool) -> tuple[str, int]:
    slug = task.replace("/", "__")
    log_path = OUT / "logs" / f"{slug}.log"
    cmd = [sys.executable, "-X", "faulthandler", "-u", "worker.py", task]
    if check:
        cmd.append("--check")
    with log_path.open("w", encoding="utf-8", newline="\n") as stream:
        proc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT)
    return task, proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", choices=ALL_12_TASKS, default=None)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("STEP5_WORKERS", "4")))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    tasks = list(dict.fromkeys(args.tasks or ORDER))
    if args.tasks is None and (len(tasks) != 12 or set(tasks) != set(ALL_12_TASKS)):
        raise RuntimeError("Incomplete task queue")

    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    print(f"STEP5_FINALGATE | mode={MODE} | tasks={len(tasks)} | workers={args.workers}", flush=True)

    done = {}
    failures = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(execute_task, t, args.check): t for t in tasks}
        for fut in as_completed(futs):
            task, rc = fut.result()
            if rc != 0:
                failures.append(task)
                print(f"FAILED {task} (rc={rc})", flush=True)
                continue
            if not args.check:
                d = OUT / "locked" / task.replace("/", "__")
                info = json.loads((d / "gate_decision.json").read_text(encoding="utf-8"))
                if info["task"] != task or not (d / "pred.npz").is_file():
                    failures.append(task)
                    print(f"MISMATCH {task}", flush=True)
                    continue
                row = {
                    "task": info["task"],
                    "decision": info["decision"],
                    "wilcoxon_pvalue": info["wilcoxon_pvalue"],
                    "active_branches": info["active_branches"],
                    "positive_branches": info["positive_branches"],
                    "mean_val_delta_pp": info["mean_val_delta_pp"],
                }
                done[task] = row
                print(
                    f"OK {task:26s} | {row['decision']:22s} | p={row['wilcoxon_pvalue']:.5f} | "
                    f"pos={row['positive_branches']}/{row['active_branches']} | "
                    f"mean_val_delta={row['mean_val_delta_pp']:+.4f}pp",
                    flush=True,
                )
            else:
                print(f"CHECK OK {task}", flush=True)

    if not args.check and done:
        ordered_tasks = sorted(done)
        fieldnames = [
            "task",
            "decision",
            "wilcoxon_pvalue",
            "active_branches",
            "positive_branches",
            "mean_val_delta_pp",
        ]
        tmp = OUT / "decisions.tmp.csv"
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
            w.writeheader()
            for t in ordered_tasks:
                w.writerow(done[t])
        tmp.replace(OUT / "decisions.csv")
        n_refit = sum(1 for t in ordered_tasks if done[t]["decision"] == "TRAIN_VAL_REFIT_CHOSEN")
        print(
            f"Completed {len(done)}/{len(tasks)} | TRAIN_VAL_REFIT_CHOSEN={n_refit}/{len(done)} | "
            f"EARLY_STOPPING_CHOSEN={len(done) - n_refit}/{len(done)}",
            flush=True,
        )

    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
