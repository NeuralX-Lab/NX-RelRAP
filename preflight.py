"""Strict runtime & environment verification before end-to-end reproduction (STEP1 -> STEP5)."""
import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
cfg = json.loads((root / "environment.json").read_text(encoding="utf-8"))
versions_only = "--versions-only" in sys.argv

actual = {}
errors = []

if sys.version_info[:2] != (3, 11):
    errors.append(f"python: expected 3.11, found {platform.python_version()}")

lgbm_dev = os.getenv("RELASSOC_LGBM_DEVICE", "cuda").lower()
if lgbm_dev != "cuda":
    errors.append(f"RELASSOC_LGBM_DEVICE: expected 'cuda', found {lgbm_dev!r}")

for name, want in cfg["versions"].items():
    try:
        actual[name] = md.version(name)
    except md.PackageNotFoundError:
        actual[name] = None
    if name in cfg["required"] and actual[name] != want:
        errors.append(f"{name}: expected {want}, found {actual[name]}")

if os.getenv("HF_HUB_OFFLINE") == "1" and not versions_only:
    hf_home = Path(os.getenv("RF_HF_HOME", str(root / "cache" / "hf_home")))
    weights_file = root / "weights.sha256"
    if weights_file.is_file():
        for line in weights_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            expected_sha, rel = line.split("  ", 1)
            target = hf_home / rel
            if not target.is_file():
                errors.append(f"offline weight missing: {target}")
            else:
                got_sha = hashlib.sha256(target.read_bytes()).hexdigest()
                if got_sha != expected_sha:
                    errors.append(f"offline weight checksum mismatch: {rel}")

report = dict(
    python=sys.version,
    executable=sys.executable,
    platform=platform.platform(),
    versions=actual,
    errors=errors,
    settings={
        k: os.getenv(k)
        for k in ("CE_DATA", "RF_GPUS", "RF_HF_HOME", "HF_HUB_OFFLINE", "CUDA_VISIBLE_DEVICES", "RELASSOC_LGBM_DEVICE")
    },
)


def save() -> None:
    if not versions_only:
        Path("runtime.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


save()
if errors:
    sys.exit("Strict environment check failed:\n" + "\n".join(f"  - {e}" for e in errors))

if versions_only:
    print("Required package versions and Python 3.11 match environment.json")
    sys.exit(0)

sys.path.insert(0, str(root / "STEP3_FUSION"))
from rf_devices import devices

report["gpu"] = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,name,uuid,driver_version", "--format=csv"],
    text=True,
)
print(report["gpu"], flush=True)
report["selected"] = devices()
report["passed"] = []
save()

for gpu in report["selected"]:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import torch, numpy as np, lightgbm as lgb, catboost as cb
import duckdb, relbench, pyg_lib, sentence_transformers, torchmetrics
if torch.version.cuda != '12.8' or not torch.cuda.is_available():
    raise RuntimeError(f'Expected CUDA 12.8 PyTorch, got cuda={torch.version.cuda} available={torch.cuda.is_available()}')
x = np.random.default_rng(42).normal(size=(1024, 8)).astype('float32')
y = (x[:, 0] > 0).astype('int32')
lgb.LGBMClassifier(n_estimators=1, n_jobs=2, verbosity=-1, device_type='cuda', gpu_device_id=0).fit(x, y)
cb.CatBoostClassifier(iterations=1, task_type='GPU', devices='0', allow_writing_files=False, verbose=False).fit(x, y)
print(torch.cuda.get_device_name(0), 'STEP1 LightGBM CUDA and CatBoost GPU probe passed')
""",
        ],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu),
        check=True,
    )
    report["passed"].append(gpu)
    save()
