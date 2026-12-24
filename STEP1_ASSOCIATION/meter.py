import json
import os
import resource
from pathlib import Path
from time import perf_counter as clock
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

def measured(fn, times, phase):
    def run(*args, **kwargs):
        torch.cuda.synchronize()
        t = clock()
        result = fn(*args, **kwargs)
        torch.cuda.synchronize()
        times[phase(*args, **kwargs)].append(clock()-t)
        return result
    return run

def finish(model, task, times, setup, val, pred, config):
    y = task.get_table("test", mask_input_cols=False).df[task.target_col].to_numpy()
    pred = np.asarray(pred).reshape(-1)
    if len(y) != len(pred) or not np.all((pred >= 0) & (pred <= 1)):
        raise ValueError("Incomplete or invalid test probabilities")
    out = Path(os.environ["RB_JOB"])
    data = dict(setup_s=setup, train_s=sum(times["train"]), validation_infer_s=sum(times["val"]),
                test_infer_s=sum(times["test"]),epochs=len(times["train"]),
                mean_epoch_train_s=float(np.mean(times["train"])),
                parameters_total=sum(p.numel() for p in model.parameters()),
                parameters_trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                trainer_process_peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                pytorch_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                val_auroc=float(val["roc_auc"]),test_auroc=roc_auc_score(y,pred),
                test_ap=average_precision_score(y,pred),test_n=len(y))
    for name, payload in (("metrics.json", data), ("args.json", config)):
        dest = out / name
        tmp = out / f".{name}.tmp"
        tmp.write_text(json.dumps(payload, indent=2, default=str))
        tmp.replace(dest)
